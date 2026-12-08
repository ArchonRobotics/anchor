# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Export a complete, validated offline sim2sim trace to numeric LeRobot v2.1."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .lerobot_writer import LocalDatasetWriter, _official_dataset

SCHEMA = "anchor_sim2sim_collection_v1"
FPS = 50
DIAGNOSTICS = {"feedback_reconstructed_near": 180, "feedback_selected_near": 180, "feedback_error": 144}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_source(run_dir, *, include_settle=False):
    """Validate the recorded contract before creating any dataset directory."""
    run_dir = Path(run_dir).expanduser().resolve()
    receipt_path, trace_path = run_dir / "acceptance.json", run_dir / "trace.npz"
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    require(receipt.get("schema") == "anchor_release_sim2sim_v1" and receipt.get("passed") is True
            and "error" not in receipt, "Source simulation did not pass acceptance and cleanup")
    require(receipt.get("trace_schema") == "anchor_sim2sim_trace_v2",
            "Requires trace v2; rerun sim2sim to record real q_target, torque and simulation time")
    require(receipt.get("policy_hz") == FPS and receipt.get("physics_hz") == 200,
            "Expected 50 Hz policy and 200 Hz physics")
    require(receipt.get("simulator") in ("mujoco", "isaacsim")
            and receipt.get("reference_frame") in ("global", "relocate"), "Invalid simulation identity")
    counts = [receipt.get(key) for key in ("warmup_ticks", "requested_motion_ticks", "completed_ticks",
                                         "completed_motion_ticks", "recorded_state_samples")]
    require(all(type(value) is int and value >= 0 for value in counts), "Invalid source tick counts")
    warmup, motion, count, completed_motion, recorded = counts
    require(motion > 0 and count == recorded == warmup + motion and completed_motion == motion,
            "Incomplete simulation trace")
    errors = receipt.get("numeric_max_abs_error", {})
    require({"token", "fixed_token_action", "end_to_end_action"} <= errors.keys()
            and all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1e-4
                    for value in errors.values()), "Source numerical validation failed or is missing")
    require(receipt.get("numeric_validation", {}).get("samples") == (count + 9) // 10
            and receipt.get("numeric_atol") == 1e-4 and receipt.get("numeric_rtol") == 0,
            "Unexpected source numerical validation coverage")
    hashes = receipt.get("sha256", {})
    require(bool(hashes) and all(re.fullmatch(r"[0-9a-f]{64}", value or "") for value in hashes.values())
            and re.fullmatch(r"[0-9a-f]{64}", receipt.get("track_sha256", "")), "Missing source provenance")
    trace_hash = sha256(trace_path)
    require(trace_hash == receipt.get("trace_sha256"), "Trace SHA256 does not match acceptance receipt")
    engine = receipt["engine"]
    architecture = receipt.get("obs_architecture")
    require(architecture in ("legacy", "feedback"), "Unknown observation architecture")
    width = 994 if architecture == "legacy" else 1319
    require(engine.get("decoder_width") == width, "Decoder width disagrees with architecture")
    require(engine.get("backend") in ("onnxruntime_cpu", "tensorrt"), "Missing inference backend")
    joints = receipt.get("joint_names", [])
    require(len(joints) == 29 and len(set(joints)) == 29
            and all(isinstance(name, str) and name for name in joints), "Expected 29 unique joint names")
    to_policy = np.asarray(engine["mujoco_to_isaaclab"])
    to_hardware = np.asarray(engine["isaaclab_to_mujoco"])
    for mapping in (to_policy, to_hardware):
        require(mapping.dtype.kind in "iu" and mapping.shape == (29,)
                and sorted(mapping.tolist()) == list(range(29)), "Invalid action joint permutation")
    require(np.array_equal(to_policy[to_hardware], np.arange(29)), "Joint permutations are not inverses")
    action_names = [joints[index] for index in to_policy]
    diagnostic = bool(engine.get("feedback_diagnostics"))
    require(not diagnostic or architecture == "feedback", "Legacy policy cannot declare feedback diagnostics")
    shapes = {"qpos": (36,), "qvel": (35,), "action": (29,), "clipped_action": (29,), "token": (64,),
              "encoder_input": (327,), "decoder_input": (width,), "q_target": (29,),
              "target_positions": (5, 3), "robot_positions": (5, 3), "torque": (29,), "state_torque": (29,),
              "source_frame": (), "simulation_time_ns": (), "control_tick": ()}
    if diagnostic:
        shapes.update({key: (size,) for key, size in DIAGNOSTICS.items()})
    with np.load(trace_path, allow_pickle=False) as archive:
        require(set(archive.files) == set(shapes), "Trace fields do not match the declared model contract")
        trace = {key: archive[key] for key in shapes}
    for key, shape in shapes.items():
        array = trace[key]
        integer = key in ("source_frame", "simulation_time_ns", "control_tick")
        require(array.shape == (count, *shape) and array.dtype in
                ([np.dtype("int64")] if integer else [np.dtype("float32"), np.dtype("float64")])
                and np.isfinite(array).all(), f"Invalid trace shape/dtype/values: {key}")
    np.testing.assert_array_equal(trace["control_tick"], np.arange(count))
    np.testing.assert_array_equal(trace["simulation_time_ns"], np.arange(count) * 20_000_000)
    np.testing.assert_array_equal(trace["source_frame"], np.r_[np.full(warmup, -1), np.arange(motion)])
    np.testing.assert_allclose(np.linalg.norm(trace["qpos"][:, 3:7], axis=1), 1, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(trace["state_torque"][0], np.zeros(29))
    np.testing.assert_array_equal(trace["state_torque"][1:], trace["torque"][:-1])
    decoder = trace["decoder_input"].astype(np.float32)
    encoder = trace["encoder_input"].astype(np.float32)
    np.testing.assert_array_equal(trace["token"].astype(np.float32), decoder[:, :64])
    np.testing.assert_array_equal(encoder[:, :3], np.zeros((count, 3)))
    sparse = encoder[:, 3:]
    if architecture == "feedback":
        np.testing.assert_array_equal(sparse, decoder[:, 64:388])
        require(receipt.get("error_source") in ("reference", "reconstructed"), "Missing feedback error source")
        np.testing.assert_array_equal(decoder[:, -1], np.full(count, int(receipt["error_source"] == "reference")))
        proprio = decoder[:, 388:1318]
    else:
        proprio = decoder[:, 64:]
    defaults, scales = (np.asarray(engine[key], dtype=np.float64) for key in ("default_angles", "action_scale"))
    require(defaults.shape == scales.shape == (29,) and np.isfinite(defaults).all()
            and np.isfinite(scales).all(), "Invalid deployment action parameters")
    np.testing.assert_allclose(trace["q_target"], defaults + trace["clipped_action"][:, to_hardware] * scales,
                               rtol=1e-12, atol=1e-12, err_msg="q_target differs from the actual policy action")
    for actual, expected in ((proprio[:, 27:30], trace["qvel"][:, 3:6]),
                             (proprio[:, 291:320], (trace["qpos"][:, 7:] - defaults)[:, to_policy]),
                             (proprio[:, 581:610], trace["qvel"][:, 6:][:, to_policy])):
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-6,
                                   err_msg="Proprioception and physical state are not from the same tick")
    np.testing.assert_array_equal(proprio[0, 871:900], np.zeros(29))
    np.testing.assert_array_equal(proprio[1:, 871:900], trace["clipped_action"][:-1].astype(np.float32))
    columns, features = {}, {}

    def add(name, values, dtype="float32", names=None):
        array = np.asarray(values, dtype=dtype).reshape(count, -1)
        require(np.isfinite(array).all(), f"Overflow converting feature: {name}")
        columns[name] = array[0 if include_settle else warmup:]
        features[name] = {"dtype": dtype, "shape": (array.shape[1],), "names": names}

    for name in ("action", "action.motion_token"):
        add(name, decoder[:, :64], names=[f"motion_token_{index}" for index in range(64)])
    for name, values in (("state", trace["qpos"][:, 7:]), ("velocity", trace["qvel"][:, 6:]),
                         ("applied_torque", trace["state_torque"])):
        add("observation." + name, values, "float64", joints)
    for name, values in (("root_position", trace["qpos"][:, :3]), ("root_quaternion", trace["qpos"][:, 3:7]),
                         ("root_linear_velocity", trace["qvel"][:, :3]),
                         ("root_angular_velocity", trace["qvel"][:, 3:6]),
                         ("reference_positions", trace["target_positions"]), ("robot_positions", trace["robot_positions"])):
        add("observation." + name, values, "float64")
    for name, values in (("raw_proprio", proprio), ("sparse", sparse),
                         ("policy.encoder_input", encoder), ("policy.decoder_input", decoder)):
        add("observation." + name, values)
    for name, key in (("raw_action", "action"), ("clipped_action", "clipped_action")):
        add("action.policy." + name, trace[key], names=action_names)
    for name, key in (("q_target", "q_target"), ("last_substep_torque", "torque")):
        add("action.policy." + name, trace[key], "float64", joints)
    for key in ("control_tick", "source_frame", "simulation_time_ns"):
        add("observation.collection." + key, trace[key], "int64")
    if diagnostic:
        for key in DIAGNOSTICS:
            add("observation.feedback_v1." + key.removeprefix("feedback_"), trace[key])
    metadata = {
        "schema": SCHEMA, "source_directory": str(run_dir), "source_receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        "source_trace_sha256": trace_hash, "source_acceptance": receipt, "include_settle": include_settle,
        "joint_names": joints, "action_joint_names": action_names,
        "action": "64D motion token copied from the exact decoder input; 29D policy and motor targets have separate columns",
        "state": "Physical state before inference; joint position/velocity and q_target use hardware order. Policy raw/clipped action uses IsaacLab order",
        "torque": "observation.applied_torque is the last explicit PD command at state sampling; action.policy.last_substep_torque is the last command in the following four physics substeps. Neither is a measured effort sensor",
        "units": {"joint_position": "rad", "joint_velocity": "rad/s", "torque": "N*m", "position": "m",
                  "root_quaternion": "wxyz; body to world", "root_linear_velocity": "m/s; world frame; pelvis origin",
                  "root_angular_velocity": "rad/s; body frame"},
        "tracking_positions": "Five VR tracking points from C++ FK diagnostics. global uses world coordinates; relocate uses world-oriented coordinates with the robot pelvis translated to the origin and the reference anchored per input packet. These are not always absolute simulator positions",
        "timestamp": "LeRobot timestamp=frame_index/50 resets each episode; simulation_time_ns and control_tick remain continuous from simulation start; source_frame=-1 means settling",
        "synchronization": "One accepted policy tick per row; no interpolation, gaps, or repeated source frames after settling",
        "proprioception": "930D actual decoder input history: angular velocity 30, relative joint positions 290, joint velocities 290, previous clipped actions 290, gravity 30",
        "feature_scope": "Offline simulation numeric state/token/action and available feedback diagnostics; no camera, accelerometer, motor error or realtime Pico stream",
    }
    return features, columns, metadata


def verify_dataset(root, features, columns, task, episode_lengths):
    from lerobot.common.datasets.utils import get_hf_features_from_features

    dataset = _official_dataset()("local/" + Path(root).name, root=root, download_videos=False, video_backend="pyav")
    count = len(next(iter(columns.values())))
    require(len(dataset) == count and dataset.num_episodes == len(episode_lengths), "Dataset frame/episode count mismatch")
    require(dataset.fps == FPS and dataset.meta.info["codebase_version"] == "v2.1"
            and not dataset.meta.camera_keys and dataset.meta.info["total_videos"] == 0, "Unexpected dataset format")
    require(dataset.meta.tasks == {0: task}, "Dataset task mismatch")
    require(dataset.hf_dataset.features == get_hf_features_from_features(dataset.features),
            "Arrow storage types do not match declared LeRobot features")
    # The official torch transform downcasts float64 scalars; Arrow retains the declared storage precision.
    raw = dataset.hf_dataset.with_format(None)
    expected = dict(columns)
    expected.update({"index": np.arange(count, dtype=np.int64)[:, None],
                     "task_index": np.zeros((count, 1), dtype=np.int64),
                     "episode_index": np.repeat(np.arange(len(episode_lengths)), episode_lengths)[:, None],
                     "frame_index": np.concatenate([np.arange(length) for length in episode_lengths])[:, None]})
    expected["timestamp"] = (expected["frame_index"] / FPS).astype(np.float32)
    require(set(dataset.features) == set(expected), "Unexpected dataset columns")
    for key, values in expected.items():
        spec = dataset.features[key]
        if key in features:
            require(spec["dtype"] == features[key]["dtype"] and tuple(spec["shape"]) == features[key]["shape"]
                    and spec["names"] == features[key]["names"], f"Changed feature declaration: {key}")
        array = np.asarray(raw[key], dtype=spec["dtype"]).reshape(count, -1)
        np.testing.assert_array_equal(array, values, err_msg=f"Stored values differ: {key}")
        stats = dataset.meta.stats[key]
        require(all(np.isfinite(value).all() for value in stats.values()) and stats["count"].item() == count,
                f"Invalid aggregate statistics: {key}")
        for name, function in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
            np.testing.assert_allclose(stats[name], function(array, axis=0), rtol=1e-5, atol=1e-5,
                                       err_msg=f"Wrong {name}: {key}")
    ends = np.cumsum(episode_lengths)
    np.testing.assert_array_equal(dataset.episode_data_index["from"], np.r_[0, ends[:-1]])
    np.testing.assert_array_equal(dataset.episode_data_index["to"], ends)
    for episode, length in enumerate(episode_lengths):
        require(dataset.meta.episodes[episode]["length"] == length, "Episode metadata length mismatch")
        require(dataset[int(ends[episode] - length)]["task"] == task, "Official reader task mismatch")
    return {"reader": "official LeRobotDataset; exact raw Arrow column comparison", "frames": count,
            "episodes": len(episode_lengths), "episode_lengths": episode_lengths, "fps": FPS,
            "numeric_columns_checked": len(expected), "all_stats_recomputed": True,
            "reader_precision_note": "The official v2.1 torch transform downcasts float64 scalars; exact comparisons use raw Arrow columns. int64 timestamps remain exact.",
            "parquet_sha256": {str(path.relative_to(root)): sha256(path) for path in sorted(Path(root).glob("data/*/*.parquet"))}}


def export_simulation(run_dir, output, task, *, episode_seconds=60., include_settle=False):
    require(isinstance(task, str) and bool(task.strip()), "--task must be nonempty")
    require(math.isfinite(episode_seconds) and episode_seconds >= 1 / FPS,
            "--episode-seconds must be finite and at least 0.02")
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Dataset already exists; choose a new directory: {output}")
    features, columns, metadata = load_source(run_dir, include_settle=include_settle)
    count = len(next(iter(columns.values())))
    maximum = round(episode_seconds * FPS)
    lengths = [min(maximum, count - start) for start in range(0, count, maximum)]
    metadata.update(task=task, episode_seconds=episode_seconds, episode_max_frames=maximum)
    report = {"schema": SCHEMA, "passed": False, "source_receipt_sha256": metadata["source_receipt_sha256"],
              "source_trace_sha256": metadata["source_trace_sha256"]}
    print(f"[Collection] Writing {count} validated frames in {len(lengths)} episodes...", flush=True)
    writer = LocalDatasetWriter(output, task, features, metadata, fps=FPS)
    try:
        try:
            offset = 0
            for length in lengths:
                for index in range(offset, offset + length):
                    writer.add_frame({key: values[index] for key, values in columns.items()})
                writer.save_episode()
                offset += length
        finally:
            if writer.pending_frames:
                writer.discard_episode()
            writer.close()
        print("[Collection] Checking all values and statistics with the official LeRobot reader...", flush=True)
        report.update(verify_dataset(output, features, columns, task, lengths), passed=True)
        report["metadata_sha256"] = sha256(output / "meta/data_collection.json")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "meta/collection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
