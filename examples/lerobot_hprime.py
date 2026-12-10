#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Record/export prepared H-prime targets with the collection environment.

One input clip becomes one episode. No models, robot state or tokens are invented.
Input is the output of prepare_pico.py (or an equivalent calibrated adapter),
not raw Pico joints. Source time is the prepared 50 Hz timeline, not device time.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deploy.utils.data_collection.lerobot_writer import LocalDatasetWriter, _official_dataset
from scripts.replay_motion import load_motion

SCHEMA = "anchor_hprime_collection_v1"
POINTS = ["pelvis", "left_hand", "right_hand", "left_foot", "right_foot"]
FEATURES = {
    "observation.hprime_position": {"dtype": "float32", "shape": (15,)},
    "observation.hprime_quaternion": {"dtype": "float32", "shape": (20,)},
    "observation.source_frame": {"dtype": "int64", "shape": (1,)},
    "observation.source_time_ns": {"dtype": "int64", "shape": (1,)},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(tracks, provenance_files, output, task, frame):
    if frame not in ("global", "relocate") or not tracks or len(tracks) != len(provenance_files):
        raise ValueError("Supply one provenance JSON per clip and global/relocate replay frame")
    clips, sources = [], []
    for track, provenance_file in zip(tracks, provenance_files):
        if Path(track).suffix.lower() != ".npz":
            raise ValueError("Use prepared H-prime NPZ, not executable pickle files")
        position, quaternion = load_motion(Path(track))
        provenance = json.loads(Path(provenance_file).read_text())
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("Provenance must describe preparation/calibration in a nonempty JSON object")
        track_sha = sha(track)
        if provenance.get("hprime_sha256", track_sha) != track_sha:
            raise ValueError("Provenance H-prime hash does not match input")
        clips.append((position, quaternion))
        sources.append({"name": Path(track).name, "sha256": track_sha, "frames": len(position),
                        "provenance_sha256": sha(provenance_file), "provenance": provenance})
    metadata = {"schema": SCHEMA, "representation": "calibrated_hprime_vr5", "point_order": POINTS,
                "position_unit": "m", "quaternion_order": "wxyz", "fps": 50,
                "coordinates": "prepared H-prime world reference; no additional scaling",
                "replay_frame": frame, "sources": sources,
                "clock": "per-episode prepared timeline: source_frame * 20000000 ns; not device time",
                "source_kind": "prepared_recording", "contains_robot_state": False,
                "contains_tokens": False, "episode_policy": "one continuous input clip per episode"}
    writer = LocalDatasetWriter(output, task, FEATURES, metadata)
    try:
        for position, quaternion in clips:
            for i in range(len(position)):
                writer.add_frame({"observation.hprime_position": position[i].reshape(15),
                                  "observation.hprime_quaternion": quaternion[i].reshape(20),
                                  "observation.source_frame": np.array([i], dtype=np.int64),
                                  "observation.source_time_ns": np.array([i * 20_000_000], dtype=np.int64)})
            writer.save_episode()
    finally:
        # On failure, keep already saved episodes but never claim a complete recording.
        if writer.pending_frames:
            writer.discard_episode()
        writer.close()
    result = {"passed": True, "episodes": len(clips), "frames": sum(len(p) for p, _ in clips)}
    (Path(output) / "meta/collection_report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def export(dataset_root, output):
    dataset_root, output = Path(dataset_root).resolve(), Path(output).resolve()
    metadata = json.loads((dataset_root / "meta/data_collection.json").read_text())
    if (metadata.get("schema") != SCHEMA or metadata.get("point_order") != POINTS
            or metadata.get("quaternion_order") != "wxyz" or metadata.get("position_unit") != "m"
            or metadata.get("fps") != 50 or metadata.get("replay_frame") not in ("global", "relocate")):
        raise ValueError("Unsupported H-prime schema, point order, units, clock or replay frame")
    receipt = json.loads((dataset_root / "meta/collection_report.json").read_text())
    if receipt.get("passed") is not True:
        raise ValueError("Recording did not finish successfully")
    dataset = _official_dataset()(metadata["dataset_writer"]["repo_id"], root=dataset_root,
                                  download_videos=False, video_backend="pyav")
    if (not len(dataset) or dataset.fps != 50 or receipt.get("frames") != len(dataset)
            or receipt.get("episodes") != dataset.num_episodes
            or len(metadata["sources"]) != dataset.num_episodes):
        raise ValueError("Dataset length/episode count disagrees with collection metadata")
    for key, feature in FEATURES.items():
        actual = dataset.features[key]
        if tuple(actual["shape"]) != feature["shape"] or actual["dtype"] != feature["dtype"]:
            raise ValueError(f"Unexpected H-prime feature: {key}")
    output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "replay_frame": metadata["replay_frame"], "episodes": [], "frames": 0}
    try:
        cursor = 0
        for episode, source in enumerate(metadata["sources"]):
            count = dataset.meta.episodes[episode]["length"]
            if count <= 0 or count != source["frames"]:
                raise ValueError("Episode length differs from prepared source")
            positions, quaternions = [], []
            for i in range(count):
                row = dataset[cursor]
                if (int(row["episode_index"]) != episode or int(row["frame_index"]) != i
                        or int(row["observation.source_frame"]) != i
                        or int(row["observation.source_time_ns"]) != i * 20_000_000):
                    raise ValueError("Discontinuous or reordered H-prime episode; never bridge gaps")
                positions.append(row["observation.hprime_position"].numpy().reshape(5, 3))
                quaternions.append(row["observation.hprime_quaternion"].numpy().reshape(5, 4))
                cursor += 1
            path = output / f"episode_{episode:06d}.npz"
            np.savez_compressed(path, position=np.stack(positions), quaternion=np.stack(quaternions),
                                fps=np.array(50.))
            load_motion(path)  # Reject nonfinite targets and non-unit quaternions before replay.
            report["episodes"].append({"episode_index": episode, "file": path.name, "frames": count,
                                       "sha256": sha(path), "source": source})
            report["frames"] += count
        if cursor != len(dataset):
            raise ValueError("Unaccounted dataset rows")
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("record", help="One prepared H-prime clip per episode")
    collect.add_argument("tracks", type=Path, nargs="+")
    collect.add_argument("--provenance", type=Path, nargs="+", required=True,
                         help="One preparation/calibration JSON per input clip, in the same order")
    collect.add_argument("--frame", choices=("global", "relocate"), required=True)
    collect.add_argument("--task", required=True)
    collect.add_argument("--output", type=Path, required=True)
    extract = commands.add_parser("export", help="Validate and export each episode as H-prime NPZ")
    extract.add_argument("dataset", type=Path)
    extract.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "record":
        result = record(args.tracks, args.provenance, args.output, args.task, args.frame)
    else:
        result = export(args.dataset, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
