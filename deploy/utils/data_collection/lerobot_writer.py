# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Small local-only adapter around the bundled, unmodified LeRobot v2.1 API."""
from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path
import re

import numpy as np

LEROBOT_COMMIT = "a445d9c9da6bea99a8972daa4fe1fdd053d711d2"
RESERVED = {"index", "frame_index", "episode_index", "task_index", "timestamp", "task"}
NUMERIC_DTYPES = {"float32", "float64", "int32", "int64", "uint8", "uint16", "uint32", "bool"}


def _official_dataset():
    from lerobot.common.datasets import lerobot_dataset

    vendor = Path(__file__).resolve().parents[3] / "external_dependencies/lerobot"
    if not Path(lerobot_dataset.__file__).resolve().is_relative_to(vendor):
        raise RuntimeError("Use run_collection.sh: LeRobot must load from the bundled source")
    if lerobot_dataset.CODEBASE_VERSION != "v2.1":
        raise RuntimeError("Expected the pinned official LeRobot v2.1 dataset API")
    return lerobot_dataset.LeRobotDataset


def _features(features):
    if not isinstance(features, dict) or not features:
        raise ValueError("features must be a nonempty dictionary")
    result = copy.deepcopy(features)
    for name, spec in result.items():
        if (not isinstance(name, str) or name in RESERVED
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name)):
            raise ValueError(f"Invalid or reserved feature name: {name!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid feature specification: {name}")
        shape = spec.get("shape")
        if (not isinstance(shape, (list, tuple)) or len(shape) != 1
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError(f"Numeric features must declare a positive vector width: {name}")
        spec["shape"] = tuple(shape)
        dtype = spec.get("dtype")
        if dtype not in NUMERIC_DTYPES:
            raise ValueError(f"Only numeric collection features are supported: {name} ({dtype!r})")
        spec.setdefault("names", None)
    return result


class LocalDatasetWriter:
    """Create a new dataset; explicitly save or discard every pending episode.

    Frames contain exactly the user features as numpy arrays. Official indices,
    nominal timestamps and the task are supplied here. Numeric data must be
    finite; a missing extension uses a finite placeholder and its validity mask.
    """

    def __init__(self, root: Path, task: str, features: dict, metadata: dict, fps=50):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a nonempty string")
        if type(fps) is not int or fps <= 0:
            raise ValueError("fps must be a positive integer")
        self.features = _features(features)
        self.root = Path(root).expanduser().absolute()
        self.task = task
        self._pending = 0
        self._closed = False
        self._failed = False
        self._lock = None
        self.dataset = None
        info = dict(metadata)
        info["dataset_writer"] = {
            "implementation": "official LeRobotDataset.create/add_frame/save_episode",
            "commit": LEROBOT_COMMIT, "format": "v2.1", "use_videos": False,
            "repo_id": "local/" + self.root.name, "fps": fps,
            "missing_values": "finite placeholder plus validity mask; NaN/Inf rejected",
        }
        metadata_json = json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        dataset_class = _official_dataset()
        self.root.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.root.parent / ("." + self.root.name + ".collection.lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        self._lock = os.fdopen(descriptor, "a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.root.exists() or self.root.is_symlink():
                raise FileExistsError(f"Dataset already exists; choose a new directory: {self.root}")
            # Official create uses mkdir(exist_ok=False), retaining the no-overwrite guarantee.
            self.dataset = dataset_class.create(
                repo_id=info["dataset_writer"]["repo_id"], fps=fps, root=self.root,
                robot_type="unitree_g1", features=self.features,
                use_videos=False, video_backend="pyav",
            )
            (self.root / "meta/data_collection.json").write_text(metadata_json, encoding="utf-8")
        except BaseException:
            self._release_lock()
            raise

    @property
    def pending_frames(self):
        return self._pending

    def _ready(self):
        if self._closed:
            raise RuntimeError("Dataset writer is closed")
        if self._failed:
            raise RuntimeError("Previous save failed; inspect the dataset and start a new directory")

    def add_frame(self, frame: dict):
        self._ready()
        if set(frame) != set(self.features):
            raise ValueError("Frame fields must exactly match declared features")
        values = {}
        for key, spec in self.features.items():
            value = frame[key]
            dtype = np.dtype(spec["dtype"])
            if (not isinstance(value, np.ndarray) or value.shape != spec["shape"]
                    or value.dtype != dtype):
                raise ValueError(f"Frame shape/dtype mismatch: {key}; expected {dtype} {spec['shape']}")
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite feature {key}; use a finite placeholder and a validity mask")
            values[key] = value.copy()
        values["task"] = self.task
        self.dataset.add_frame(values)
        self._pending += 1

    def save_episode(self):
        self._ready()
        if not self._pending:
            raise ValueError("Cannot save an empty episode")
        result = {"episode_index": self.dataset.meta.total_episodes, "length": self._pending}
        try:
            self.dataset.save_episode()
        except BaseException as error:
            self._failed = True
            (self.root / "meta/COLLECTION_ERROR.txt").write_text(
                f"Official save_episode failed: {type(error).__name__}: {error}\n"
                "This dataset may be incomplete. Inspect it before use; recording cannot resume.\n",
                encoding="utf-8",
            )
            raise
        self._pending = 0
        return result

    def discard_episode(self):
        if self._closed:
            raise RuntimeError("Dataset writer is closed")
        self.dataset.clear_episode_buffer()
        self._pending = 0

    def _release_lock(self):
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def close(self):
        if self._closed:
            return
        pending = self._pending
        self._closed = True
        self._release_lock()
        if pending:
            raise RuntimeError(f"{pending} unsaved frames: call save_episode() or discard_episode() before close()")
