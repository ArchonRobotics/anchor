#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Verify the locked collection runtime and round-trip with the official reader."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys
import tempfile

import numpy as np

from deploy.utils.data_collection.lerobot_writer import LEROBOT_COMMIT, NUMERIC_DTYPES, LocalDatasetWriter


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_environment():
    root = Path(__file__).resolve().parents[1]
    lock = root / "requirements-collection.lock"
    expected = dict(re.findall(r"^([a-zA-Z0-9_.-]+)==([^\s\\]+)", lock.read_text(), flags=re.M))
    normalize = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    installed = {normalize(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()}
    for name, version in expected.items():
        assert installed.get(normalize(name)) == version, (name, version, installed.get(normalize(name)))
    unexpected = set(installed) - {normalize(name) for name in expected}
    assert not unexpected, f"Unexpected packages in collection environment: {sorted(unexpected)}"
    assert platform.python_version() == "3.10.19", platform.python_version()
    vendor = root / "external_dependencies/lerobot"
    provenance = json.loads((vendor / "SOURCE_PROVENANCE.json").read_text())
    assert provenance["commit"] == LEROBOT_COMMIT
    present = {str(p.relative_to(vendor)) for p in vendor.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.name != "SOURCE_PROVENANCE.json"}
    assert present == set(provenance["files_sha256"]), "Unexpected or missing vendored source files"
    for relative, digest in provenance["files_sha256"].items():
        assert sha256(vendor / relative) == digest, f"Modified upstream source: {relative}"
    from lerobot.common.datasets import lerobot_dataset
    import torch
    assert Path(lerobot_dataset.__file__).resolve().is_relative_to(vendor)
    assert lerobot_dataset.CODEBASE_VERSION == "v2.1"
    assert torch.version.cuda is None, "Collection must use the locked CPU build"
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": dict(sorted(installed.items())), "package_count": len(installed),
            "lock_sha256": sha256(lock), "lerobot_commit": LEROBOT_COMMIT,
            "lerobot_format": lerobot_dataset.CODEBASE_VERSION,
            "upstream_files_verified": len(provenance["files_sha256"]),
            "upstream_provenance_sha256": sha256(vendor / "SOURCE_PROVENANCE.json")}


def expect_error(kind, fn):
    try:
        fn()
    except kind:
        return
    raise AssertionError(f"Expected {kind.__name__}")


def official_round_trip():
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from examples.lerobot_body_example import FEATURES, example_frame

    with tempfile.TemporaryDirectory(prefix="anchor-collection-check-") as temp:
        root = Path(temp) / "dataset"
        task = "验证本体与 motion token / Verify body and motion token"
        for dtype in ("image", "video"):
            unsupported = {"observation.state": {"dtype": dtype, "shape": (29,), "names": None}}
            expect_error(ValueError, lambda: LocalDatasetWriter(root, task, unsupported, {}))
        assert not root.exists()
        writer = LocalDatasetWriter(root, task, FEATURES, {"validation": "synthetic body/token"})
        try:
            expect_error(BlockingIOError, lambda: LocalDatasetWriter(root, task, FEATURES, {}))
            expect_error(ValueError, writer.save_episode)
            invalid = example_frame(0)
            invalid["observation.state"][0] = np.nan
            expect_error(ValueError, lambda: writer.add_frame(invalid))
            invalid = example_frame(0)
            invalid["action"] = np.zeros(63, dtype=np.float32)
            expect_error(ValueError, lambda: writer.add_frame(invalid))
            for index in (0, 1):
                writer.add_frame(example_frame(index))
            assert writer.pending_frames == 2
            assert writer.save_episode() == {"episode_index": 0, "length": 2}
            writer.add_frame(example_frame(5))
            writer.discard_episode()
            assert writer.pending_frames == 0
            writer.add_frame(example_frame(2))
            assert writer.save_episode() == {"episode_index": 1, "length": 1}
        finally:
            if writer.pending_frames:
                writer.discard_episode()
            writer.close()
        expect_error(FileExistsError, lambda: LocalDatasetWriter(root, task, FEATURES, {}))
        dataset = LeRobotDataset("local/dataset", root=root, download_videos=False, video_backend="pyav")
        assert len(dataset) == 3 and dataset.num_episodes == 2
        assert dataset.meta.info["codebase_version"] == "v2.1"
        assert dataset.meta.camera_keys == []
        assert dataset.meta.tasks == {0: task}
        assert dataset.meta.info["total_videos"] == 0
        assert dataset.episode_data_index["from"].tolist() == [0, 2]
        assert dataset.episode_data_index["to"].tolist() == [2, 3]
        for index in range(3):
            row = dataset[index]
            assert row["index"].item() == index
            assert row["episode_index"].item() == (0 if index < 2 else 1)
            assert row["frame_index"].item() == (index if index < 2 else 0)
            assert row["task_index"].item() == 0 and row["task"] == task
            np.testing.assert_allclose(row["timestamp"].item(), .02 if index == 1 else 0, atol=1e-7)
            for key, value in example_frame(index).items():
                np.testing.assert_array_equal(row[key].numpy(), value)
        for key in FEATURES:
            expected = np.stack([example_frame(i)[key] for i in range(3)])
            np.testing.assert_allclose(dataset.meta.stats[key]["mean"], expected.mean(axis=0), atol=1e-7)
            np.testing.assert_allclose(dataset.meta.stats[key]["std"], expected.std(axis=0), atol=1e-7)
            np.testing.assert_array_equal(dataset.meta.stats[key]["count"], [3])
        for stats in dataset.meta.stats.values():
            assert all(np.isfinite(value).all() for value in stats.values())
        assert len(list(root.glob("data/*/*.parquet"))) == 2
        meta = json.loads((root / "meta/data_collection.json").read_text())
        assert meta["dataset_writer"]["commit"] == LEROBOT_COMMIT
        return {"reader": "official lerobot.common.datasets.lerobot_dataset.LeRobotDataset",
                "episodes": 2, "frames": 3, "fps": 50, "body_state_width": 29, "motion_token_width": 64,
                "checks": ["exclusive lock", "refuse overwrite", "reject NaN", "reject shape mismatch",
                           "reject nonnumeric features", "discard episode", "indices", "episode boundaries",
                           "task", "timestamp", "body/token values", "finite aggregate stats"],
                "features": {key: {"dtype": spec["dtype"], "shape": list(spec["shape"])}
                             for key, spec in dataset.features.items()}}


def verify_recording(root, source_stream=None):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.common.datasets.utils import get_hf_features_from_features
    from deploy.utils.data_collection.pico_collection import DropFrame, FrameBuilder

    metadata = json.loads((root / "meta/data_collection.json").read_text())
    run = json.loads((root / "meta/collection_report.json").read_text())
    writer = metadata["dataset_writer"]
    assert writer["commit"] == LEROBOT_COMMIT and writer["format"] == "v2.1"
    assert writer["use_videos"] is False and writer["fps"] == 50
    dataset = LeRobotDataset(writer["repo_id"], root=root, download_videos=False, video_backend="pyav")
    assert dataset.fps == 50 and len(dataset) > 0 and dataset.meta.camera_keys == []
    assert run["passed"] is True and run["rows"] == len(dataset)
    assert dataset.hf_dataset.features == get_hf_features_from_features(dataset.features)
    builder = FrameBuilder(metadata["robot_config"], include_hold=metadata["include_hold"])
    identity = builder.metadata["feedback_collection"]
    for key in ("identity", "identity_sha256"):
        assert metadata["feedback_collection"][key] == identity[key], f"Changed identity: {key}"
    for key, spec in builder.features.items():
        for field in ("dtype", "names"):
            assert dataset.features[key][field] == spec[field], (key, field)
        assert tuple(dataset.features[key]["shape"]) == tuple(spec["shape"]), key
    # The upstream torch transform casts Python float scalars to float32. Read
    # Arrow's declared dtypes for exact float64 and int64 storage verification.
    raw = dataset.hf_dataset.with_format(None)
    columns = {}
    for key, spec in dataset.features.items():
        assert spec["dtype"] in NUMERIC_DTYPES, f"Nonnumeric recording feature: {key}"
        array = np.asarray(raw[key], dtype=spec["dtype"]).reshape(len(dataset), *spec["shape"])
        assert np.isfinite(array).all(), f"Nonfinite recording: {key}"
        columns[key] = array
        stats = dataset.meta.stats[key]
        assert all(np.isfinite(v).all() for v in stats.values()), f"Nonfinite stats: {key}"
        assert stats["count"].item() == len(dataset), key
        for stat, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
            np.testing.assert_allclose(stats[stat], fn(array, axis=0), rtol=1e-5, atol=1e-5,
                                       err_msg=f"Wrong {stat}: {key}")
    np.testing.assert_array_equal(columns["index"].ravel(), np.arange(len(dataset)))
    assert dataset.meta.tasks == {0: metadata["task"]}
    assert not columns["task_index"].any()
    ticks = columns["observation.feedback_v1.control_tick"].ravel()
    assert len(set(ticks.tolist())) == len(dataset), "Repeated policy ticks"
    lengths = []
    for episode, (start, end) in enumerate(zip(dataset.episode_data_index["from"].tolist(),
                                              dataset.episode_data_index["to"].tolist())):
        length = end - start
        lengths.append(length)
        assert length == dataset.meta.episodes[episode]["length"]
        assert (columns["episode_index"][start:end] == episode).all()
        np.testing.assert_array_equal(columns["frame_index"][start:end].ravel(), np.arange(length))
        np.testing.assert_allclose(columns["timestamp"][start:end].ravel(), np.arange(length) / 50, atol=1e-4)
        assert (np.diff(ticks[start:end]) == 1).all(), "Tick gap inside episode"
        intervals = np.diff(columns["observation.collection.state_time_monotonic_ns"][start:end].ravel())
        assert ((intervals > 0) & (intervals <= 40_000_000)).all(), "Clock gap inside episode"
        assert dataset[start]["task"] == metadata["task"]
    assert lengths == [episode["length"] for episode in run["episodes"]]
    decoder = columns["observation.feedback_v1.decoder_input"]
    for key, a, b in (("action", 0, 64), ("action.motion_token", 0, 64),
                      ("observation.sparse", 64, 388), ("observation.raw_proprio", 388, 1318)):
        np.testing.assert_array_equal(columns[key], decoder[:, a:b], err_msg=key)
    result = {"status": "PASS", "frames": len(dataset), "episodes": dataset.num_episodes,
              "episode_lengths": lengths, "fps": dataset.fps, "action_shape": [64],
              "model_session_identity": identity["identity"], "identity_sha256": identity["identity_sha256"],
              "numeric_columns_checked": len(columns), "all_stats_recomputed": True,
              "metadata_sha256": sha256(root / "meta/data_collection.json"),
              "parquet_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted(root.glob("data/*/*.parquet"))},
              "reader_precision_note": "Official v2.1 torch transform downcasts float64 scalars; exact comparisons use its raw Arrow columns. int64 timestamps remain exact."}
    if source_stream is not None:
        source_hash = sha256(source_stream)
        assert run.get("replay_sha256", source_hash) == source_hash
        ignored = {"observation.collection.receive_time_monotonic_ns", "observation.collection.receive_time_unix_ns",
                   "observation.feedback_v1.receive_age_ms"}
        compared = sorted(set(builder.features) - ignored)
        positions = {int(tick): index for index, tick in enumerate(ticks)}
        matched, accepted, rejected = [], 0, {}
        config_seen = False
        with source_stream.open() as stream:
            for line_number, line in enumerate(stream, 1):
                record = json.loads(line)
                if record["topic"] == "robot_config":
                    builder.check_config(record["data"])
                    config_seen = True
                    continue
                assert config_seen and record["topic"] == "g1_debug"
                try:
                    expected, context = builder.build(record["data"], line_number * 20_000_000, 0)
                except DropFrame as error:
                    rejected[str(error)] = rejected.get(str(error), 0) + 1
                    continue
                accepted += 1
                if context.control_tick not in positions:
                    continue
                index = positions[context.control_tick]
                for key in compared:
                    np.testing.assert_array_equal(columns[key][index], expected[key],
                                                   err_msg=f"Source mismatch at tick {context.control_tick}: {key}")
                matched.append(context.control_tick)
        np.testing.assert_array_equal(matched, ticks)
        if run["termination"] == "replay_eof":
            assert accepted == len(dataset), "Recorded replay omitted accepted source rows"
        result["source_comparison"] = {"sha256": source_hash, "accepted_frames": accepted,
                                       "matched_frames": len(matched), "rejected": rejected,
                                       "exact_columns": compared, "ignored_collector_clock_columns": sorted(ignored)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dataset", type=Path, help="Also validate a recorded dataset with the official reader")
    parser.add_argument("--source-stream", type=Path, help="Compare every recorded core value with its source JSONL tick")
    args = parser.parse_args()
    report = {"status": "FAIL"}
    try:
        if not __debug__:
            raise RuntimeError("Validation requires assertions; do not run Python with -O or -OO")
        if args.source_stream and not args.dataset:
            raise ValueError("--source-stream requires --dataset")
        report["environment"] = verify_environment()
        report["round_trip"] = official_round_trip()
        if args.dataset:
            report["actual_recording"] = verify_recording(args.dataset, args.source_stream)
        report["status"] = "PASS"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if report["status"] != "PASS":
        print(f"FAIL: {report['error']}", file=sys.stderr)
        return 1
    print("PASS: pinned collection environment; official LeRobot v2.1 body-state + 64D motion-token round trip")
    if args.dataset:
        print(f"PASS: official reader validated {report['actual_recording']['frames']} recorded frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
