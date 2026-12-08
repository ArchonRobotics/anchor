#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""MuJoCo / Isaac Sim closed loop using the release C++ production math/engines."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACK = ROOT / "data/offline/pico/467934a8f194d951980b/hprime.npz"
sys.path.insert(0, str(ROOT / "deploy/scripts"))
from select_policy import add_policy_arguments, resolve_policy
from offline_decoder_recipe import add_recipe_argument, resolve_recipe, recipe_arguments, validate_recipe_metadata
from model_runtime_defaults import GRAPH_REQUIRED_RECIPE, identity_paths as default_identity_paths, contract_path
sys.path.insert(0, str(ROOT / "scripts"))
from isaac_bridge import IsaacBridge, apply_state
from verify_native_cpu import validate_required_graph, validate_graph_completion


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def receive(process, timeout=180):
    if not select.select([process.stdout], [], [], timeout)[0]:
        raise TimeoutError("C++ inference did not respond; see controller.log")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"C++ inference exited ({process.poll()}); see controller.log")
    return json.loads(line)


def summarize_timings(samples, fps, playback_loop_elapsed_s):
    """Rates count completed ticks over the entire playback loop's wall time.

    The denominator includes bookkeeping and any interrupted partial tick;
    it excludes initialization, deferred validation and cleanup. Stage samples
    describe completed ticks only and retain their original timing boundaries.
    """
    count = len(samples["tick"])
    result = {"completed_ticks": count, "completed_simulation_s": count/fps,
              "playback_loop_elapsed_s": playback_loop_elapsed_s,
              "rate_basis": "completed_ticks / playback_loop_elapsed_s"}
    if not samples["tick"]:
        return result
    summary = {name: {"mean_ms": float(np.mean(values)*1000),
                      "p50_ms": float(np.percentile(values, 50)*1000),
                      "p95_ms": float(np.percentile(values, 95)*1000),
                      "p99_ms": float(np.percentile(values, 99)*1000),
                      "max_ms": float(max(values)*1000)}
               for name, values in samples.items()}
    return {**result, "budget_ms": 1000/fps,
            "work_over_budget_ticks": sum(value > 1/fps for value in samples["work"]),
            "effective_policy_hz": count/playback_loop_elapsed_s,
            "simulation_to_wall_ratio": count/fps/playback_loop_elapsed_s,
            "stages": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path, nargs="?",
                        default=DEFAULT_TRACK,
                        help="50 Hz H-prime NPZ; default: supplied 12.92-second Pico compact demo")
    parser.add_argument("--scale-folder", type=Path, help="Offline scaler folder; requires saved full SOMA source")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "tensorrt"), default="cpu")
    parser.add_argument("--simulator", choices=("mujoco", "isaacsim"), default="mujoco")
    parser.add_argument("--isaac-python", default=os.environ.get("ISAAC_SIM_PYTHON"),
                        help="Isaac Sim 5.1 Python interpreter or python.sh (separate from release Python)")
    parser.add_argument("--isaac-asset", type=Path, default=os.environ.get("ISAAC_G1_ASSET"),
                        help="Anchor G1 BrainCo URDF (with meshes), or its converted USD")
    parser.add_argument("--frame", "--sparse-reference-frame", choices=("global", "relocate"), default="global")
    add_policy_arguments(parser)
    add_recipe_argument(parser)
    parser.add_argument("--require-cuda-graph", action="store_true",
                        help="Require both TensorRT engines to remain Graph ready throughout the loop")
    parser.add_argument("--seconds", type=float, default=0, help="0 replays the full take")
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument("--viewer", action="store_true", help="Open the selected simulator window and pace at 50 Hz")
    parser.add_argument("--viewer-quality", choices=("fast", "full"), default="fast",
                        help="fast disables window shadows/reflections; full retains them")
    parser.add_argument("--collection-stream", type=Path, help="Write actual inference/state JSONL for offline LeRobot collection QA")
    parser.add_argument("--lerobot-output", type=Path, help="Export a successful run to a new local LeRobot v2.1 dataset")
    parser.add_argument("--task", help="Task description for --lerobot-output")
    parser.add_argument("--episode-seconds", type=float, default=60, help="Maximum LeRobot episode duration in simulation seconds")
    parser.add_argument("--include-settle", action="store_true", help="Include explicitly marked preparation ticks in LeRobot output")
    args = parser.parse_args()
    if args.require_cuda_graph and args.backend != "tensorrt":
        parser.error("--require-cuda-graph requires --backend tensorrt")
    if args.backend == "cpu" and args.feedback_decoder_recipe is not None:
        parser.error("--feedback-decoder-recipe requires --backend tensorrt")
    if (not all(math.isfinite(v) for v in (args.seconds, args.settle_seconds, args.episode_seconds))
            or args.seconds < 0 or args.settle_seconds < 0 or args.episode_seconds < .02):
        parser.error("durations must be finite and nonnegative; --episode-seconds must be at least 0.02")
    if args.lerobot_output:
        if not args.task or not args.task.strip():
            parser.error("--lerobot-output requires a nonempty --task")
        args.lerobot_output = args.lerobot_output.expanduser().absolute()
        if args.lerobot_output.exists() or args.lerobot_output.is_symlink():
            parser.error("LeRobot output already exists; choose a new dataset directory")
        if args.output.resolve().is_relative_to(args.lerobot_output.resolve()):
            parser.error("The simulation output must not be inside the LeRobot dataset directory")
        if not (ROOT / ".venv_collect/bin/python").is_file():
            parser.error("Run bash scripts/setup_collection.sh before requesting LeRobot output")
    elif args.task or args.include_settle or args.episode_seconds != 60:
        parser.error("--task, --episode-seconds and --include-settle require --lerobot-output")
    if args.simulator == "isaacsim":
        if not args.isaac_python or not args.isaac_asset:
            parser.error("Isaac Sim requires --isaac-python and --isaac-asset (or ISAAC_SIM_PYTHON / ISAAC_G1_ASSET)")
        args.isaac_asset = args.isaac_asset.expanduser().resolve()
        if not args.isaac_asset.is_file() or args.isaac_asset.suffix.lower() not in (".urdf", ".usd", ".usda", ".usdc"):
            parser.error(f"Isaac G1 asset is missing or unsupported: {args.isaac_asset}")
        if args.collection_stream:
            parser.error("Use --lerobot-output for Isaac Sim; --collection-stream requires the MuJoCo IMU schema")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    policy = resolve_policy(args.checkpoint, args.obs_config, args.obs_architecture, args.error_source)
    prefix, enc, dec = policy["checkpoint"], policy["encoder"], policy["decoder"]
    args.error_source = policy["error_source"] or None
    feedback = policy["architecture"] == "feedback"
    if args.collection_stream and not feedback:
        parser.error("--collection-stream requires feedback diagnostics")
    fk = ROOT / "_assets/feedback_fk/g1_29dof_validated_v1.xml"
    scene = ROOT / "_assets/g1_brainco_fk_matched/scene.xml"
    binary = ROOT / ("deploy/target/release/anchor_offline_policy" +
                     ("_trt" if args.backend == "tensorrt" else ""))
    from scripts.replay_motion import load_motion
    positions, orientations = load_motion(args.track, args.scale_folder)
    fps = 50.
    count = min(len(positions), int(round(args.seconds*fps))) if args.seconds else len(positions)
    if count < 1:
        raise ValueError("At least one motion tick must be replayed")
    warmup = int(round(args.settle_seconds*fps))
    from verify_environment import verify_artifacts
    artifacts = verify_artifacts(include_default_model=prefix == ROOT / "policy/anchor_1_release_v0")
    sys.path.insert(0, str(ROOT / "deploy/scripts"))
    from bind_feedback_runtime import bind_config
    runtime_config = bind_config(policy["config"], output / "runtime_config",
                                 encoder_backend="tensorrt", checkpoint=prefix, repo_root=ROOT)
    model = mujoco.MjModel.from_xml_path(str(scene))
    if (model.nq, model.nv, model.nu) != (36, 35, 29):
        raise ValueError("Expected matched floating-base G1 with 29 actuators")
    model.opt.timestep = .005
    data = mujoco.MjData(model)
    # Production DDS publishes the floating base as lowstate IMU; the XML's
    # named "imu" site is the secondary torso IMU, after the waist joints.
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    encoder = ort.InferenceSession(str(enc), options, providers=["CPUExecutionProvider"])
    decoder = ort.InferenceSession(str(dec), options, providers=["CPUExecutionProvider"])
    diagnostic_shapes = ({"feedback_reconstructed_near": (180,), "feedback_selected_near": (180,),
                          "feedback_error": (144,)} if feedback and len(decoder.get_outputs()) > 1 else {})
    decoder_selection = resolve_recipe(args.backend, bool(diagnostic_shapes), args.feedback_decoder_recipe,
        models={"encoder": enc, "decoder": dec}, contract=contract_path(prefix))
    args.require_cuda_graph = args.require_cuda_graph or decoder_selection == GRAPH_REQUIRED_RECIPE
    if args.require_cuda_graph and not diagnostic_shapes:
        raise ValueError("--require-cuda-graph requires a diagnostic feedback model")
    traces = {key: [] for key in ("qpos", "qvel", "action", "clipped_action", "token", "encoder_input", "decoder_input",
                                  "q_target", "target_positions", "robot_positions", "source_frame", "torque",
                                  "state_torque", "simulation_time_ns", "control_tick", *diagnostic_shapes)}
    if args.require_cuda_graph:
        traces.update(graph_encoder_nodes=[], graph_decoder_nodes=[])
    maxima = {"token": 0., "fixed_token_action": 0., "end_to_end_action": 0.}
    validation_samples = []
    report = {"schema": "anchor_release_sim2sim_v1", "passed": False,
              "trace_schema": "anchor_sim2sim_trace_v2",
              "joint_names": [model.joint(i).name for i in range(1, model.njnt)],
              "simulator": args.simulator,
              "backend_requested": args.backend, "cuda_graph_required": args.require_cuda_graph, "decoder_recipe": decoder_selection, "reference_frame": args.frame, "error_source": args.error_source,
              "obs_architecture": policy["architecture"], "checkpoint": str(prefix),
              "obs_config": str(policy["config"]),
              "physics_hz": 200, "policy_hz": 50, "warmup_ticks": warmup,
              "requested_motion_ticks": count, "input_window": "offline [k-1,k,k+1,k+2,k+3]",
              "tether": False, "sim2real_tested": False, "dds_transport_tested": False,
              "pelvis_height_gate": False,
              "viewer": args.viewer,
              "viewer_quality": args.viewer_quality if args.viewer and args.simulator == "mujoco" else None,
              "artifacts": artifacts,
              "sha256": {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): digest(p) for p in
                         (binary, enc, dec, policy["config"], fk, scene, scene.parent / "brainco_matched.xml",
                          *default_identity_paths().values())},
              "track_sha256": digest(args.track),
              "scale_folder": str(args.scale_folder.resolve()) if args.scale_folder else None,
              "scaler_sha256": digest(args.scale_folder / "scaler_v6.json") if args.scale_folder else None, "mujoco": mujoco.__version__, "python_ort": ort.__version__}
    process = None
    collection = None
    viewer = None
    isaac = None
    timings = {name: [] for name in ("request_and_cpp", "validation_queue", "recording", "physics",
                                     "viewer_update", "viewer_sync", "sleep", "work", "tick")}
    pacing_resets = 0
    playback_loop_started = None
    playback_loop_elapsed_s = 0.
    started = time.monotonic()
    try:
        with (output / "controller.log").open("w") as log:
            process = subprocess.Popen([str(binary), str(enc), str(dec), str(fk),
                                        str(runtime_config), args.frame] +
                                       ([args.error_source] if feedback else []) + recipe_arguments(decoder_selection) +
                                       (["--require-cuda-graph"] if args.require_cuda_graph else []),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                       text=True, bufsize=1, cwd=ROOT)
            meta = receive(process, timeout=600)
            report["engine"] = meta
            validate_recipe_metadata(meta, decoder_selection)
            if args.require_cuda_graph:
                validate_required_graph(meta.get("cuda_graph"))
            expected_backend = "onnxruntime_cpu" if args.backend == "cpu" else "tensorrt"
            if meta["backend"] != expected_backend:
                raise ValueError("Unexpected C++ inference backend")
            if meta.get("onnxruntime") != "1.16.3":
                raise ValueError("Incorrect C++ ONNX Runtime")
            if (meta.get("deployment_contract") != ("anchor_feedback_v1" if feedback else "")
                    or meta.get("decoder_width") != policy["decoder_width"]
                    or meta.get("feedback_diagnostics") != bool(diagnostic_shapes)
                    or (feedback and meta.get("error_source") != args.error_source)):
                raise ValueError("C++ adapter did not select the requested policy contract")
            for key in ("default_angles", "kp", "kd"):
                values = np.asarray(meta[key])
                if values.shape != (29,) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid C++ motor parameters: {key}")
            data.qpos[7:] = meta["default_angles"]
            kp, kd = np.array(meta["kp"]), np.array(meta["kd"])
            mujoco.mj_forward(model, data)
            if args.simulator == "isaacsim":
                # MjData only stores the common state layout here; all integration is PhysX.
                data.qpos[2] = .76  # gear_sonic G1_MODEL_BRAINCO_CFG initial pelvis height.
                isaac = IsaacBridge(args.isaac_python, output, dict(
                    asset=str(args.isaac_asset), output=str(output), viewer=args.viewer,
                    joint_names=[model.joint(i).name for i in range(1, model.njnt)],
                    torque_limits=model.actuator_ctrlrange.tolist(), qpos=data.qpos.tolist()))
                apply_state(data, isaac.initial, 0)
                report["isaac"] = {k: v for k, v in isaac.initial.items()
                                    if k not in ("qpos", "qvel", "torque", "time", "physics_steps")}
                print("[Isaac Sim] Initialization complete; starting motion playback", flush=True)
            if args.viewer and args.simulator == "mujoco":
                from mujoco.viewer import launch_passive
                # Keep GUI controls and mouse perturbations out of the policy's physics state.
                display_model = mujoco.MjModel.from_xml_path(str(scene))
                if args.viewer_quality == "fast":
                    display_model.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT |
                                                       mujoco.mjtDisableBit.mjDSBL_CONSTRAINT |
                                                       mujoco.mjtDisableBit.mjDSBL_SENSOR)
                display_data = mujoco.MjData(display_model)
                display_data.qpos[:] = data.qpos
                mujoco.mj_forward(display_model, display_data)
                viewer = launch_passive(display_model, display_data, show_left_ui=False, show_right_ui=False)
                with viewer.lock():
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.4, 135, -12
                    viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], .65]
                    if args.viewer_quality == "fast":
                        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                viewer.sync()
            if args.collection_stream:
                from deploy.utils.data_collection.sim_collection import SimulationCollectionStream
                collection = SimulationCollectionStream(args.collection_stream, ROOT, model, meta, runtime_config,
                                                        args.error_source, args.frame, report["track_sha256"], policy)
            viewer_deadline = time.monotonic()
            playback_loop_started = viewer_deadline
            for tick in range(warmup+count):
                tick_started = time.monotonic()
                if viewer is not None and not viewer.is_running():
                    raise RuntimeError("Viewer closed before the full motion completed")
                source = max(0, tick-warmup)
                indices = np.clip(np.arange(source-1, source+4), 0, len(positions)-1)
                if tick < warmup:
                    indices[:] = 0
                request = {"root_pos": data.qpos[:3].tolist(),
                           "root_quat": data.qpos[3:7].tolist(),
                           "ang_vel": data.qvel[3:6].tolist(),
                           "q": data.qpos[7:].tolist(), "dq": data.qvel[6:].tolist(),
                           "positions": positions[indices].reshape(25, 3).tolist(),
                           "orientations": orientations[indices].reshape(25, 4).tolist()}
                process.stdin.write(json.dumps(request, allow_nan=False)+"\n")
                process.stdin.flush()
                response = receive(process, timeout=30)
                if args.require_cuda_graph:
                    validate_required_graph(response.get("cuda_graph"), meta["cuda_graph"])
                shapes = {"encoder_input": (327,), "decoder_input": (policy["decoder_width"],), "token": (64,),
                          "action": (29,), "clipped_action": (29,), "q_target": (29,), "target_positions": (5, 3),
                          "robot_positions": (5, 3), **diagnostic_shapes}
                for key, shape in shapes.items():
                    value = np.asarray(response[key])
                    if value.shape != shape or not np.isfinite(value).all():
                        raise RuntimeError(f"C++ {key} has invalid shape or nonfinite values at tick {tick}")
                inference_done = time.monotonic()
                if tick % 10 == 0:
                    validation_samples.append(response)
                check_done = time.monotonic()
                for key in ("action", "clipped_action", "token", "encoder_input", "decoder_input", "q_target",
                            "target_positions", "robot_positions", *diagnostic_shapes):
                    traces[key].append(response[key])
                if collection:
                    collection.append(tick, data, response, tick >= warmup)
                if args.require_cuda_graph:
                    for role in ("encoder", "decoder"):
                        traces[f"graph_{role}_nodes"].append(response["cuda_graph"][role]["nodes"])
                traces["qpos"].append(data.qpos.copy())
                traces["qvel"].append(data.qvel.copy())
                traces["state_torque"].append(data.ctrl.copy())
                traces["simulation_time_ns"].append(round(data.time*1e9))
                traces["control_tick"].append(tick)
                traces["source_frame"].append(source if tick >= warmup else -1)
                target = np.asarray(response["q_target"])
                recording_done = time.monotonic()
                if isaac is not None:
                    isaac.step(target, kp, kd, data)
                else:
                    for _ in range(4):
                        torque = kp*(target-data.qpos[7:])-kd*data.qvel[6:]
                        data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                        mujoco.mj_step(model, data)
                        for warning in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                        mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL):
                            if data.warning[warning].number:
                                raise RuntimeError(f"MuJoCo numerical warning {warning} at tick {tick}")
                traces["torque"].append(data.ctrl.copy())
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise RuntimeError(f"Nonfinite physics state at tick {tick}")
                # Floorwork and inversions are valid; pelvis height is diagnostic only.
                physics_done = time.monotonic()
                viewer_updated = physics_done
                viewer_synced = physics_done
                if viewer is not None:
                    with viewer.lock():
                        display_data.qpos[:] = data.qpos
                        display_data.qvel[:] = data.qvel
                        display_data.time = data.time
                        viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], .65]
                        viewer.user_scn.ngeom = 0
                        for position in response["target_positions"]:
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],
                                               mujoco.mjtGeom.mjGEOM_SPHERE, [.025]*3,
                                               position, np.eye(3).ravel(), [.1, .9, .2, .75])
                            viewer.user_scn.ngeom += 1
                    viewer_updated = time.monotonic()
                    viewer.sync(state_only=True)
                    viewer_synced = time.monotonic()
                if args.viewer:
                    viewer_deadline += 1/fps
                    remaining = viewer_deadline - time.monotonic()
                    if remaining < -1/fps:
                        # Do not fast-forward a backlog after a long desktop stall.
                        viewer_deadline = time.monotonic()
                        pacing_resets += 1
                        remaining = 0.
                    time.sleep(max(0., remaining))
                tick_done = time.monotonic()
                for name, duration in (("request_and_cpp", inference_done-tick_started),
                                       ("validation_queue", check_done-inference_done),
                                       ("recording", recording_done-check_done),
                                       ("physics", physics_done-recording_done),
                                       ("viewer_update", viewer_updated-physics_done),
                                       ("viewer_sync", viewer_synced-viewer_updated),
                                       ("sleep", tick_done-viewer_synced),
                                       ("work", viewer_synced-tick_started), ("tick", tick_done-tick_started)):
                    timings[name].append(duration)
            validation_started = time.monotonic()
            playback_loop_elapsed_s = validation_started - playback_loop_started
            playback_loop_started = None
            if args.require_cuda_graph:
                process.stdin.close()
                report["graph_completion"] = validate_graph_completion(
                    receive(process, timeout=30), meta["cuda_graph"], len(timings["tick"]))
                if process.wait(timeout=5) != 0:
                    raise RuntimeError("Required Graph helper exited unsuccessfully after completion")
            if viewer is not None:
                print("Motion finished; verifying numerical results...", flush=True)
            for response in validation_samples:
                e = np.asarray(response["encoder_input"], np.float32)[None]
                d = np.asarray(response["decoder_input"], np.float32)[None]
                token = encoder.run(None, {"obs_dict": e})[0]
                outputs = decoder.run(None, {"obs_dict": d})
                action = outputs[0]
                end = d.copy()
                end[:, :64] = token
                end_outputs = decoder.run(None, {"obs_dict": end})
                end_action = end_outputs[0]
                if token.shape != (1, 64) or not np.isfinite(token).all():
                    raise RuntimeError("Python ORT encoder returned malformed or nonfinite output")
                for values in (outputs, end_outputs):
                    for descriptor, value in zip(decoder.get_outputs(), values):
                        expected_shape = (1, *(diagnostic_shapes.get(descriptor.name, (29,))))
                        if value.shape != expected_shape or not np.isfinite(value).all():
                            raise RuntimeError(f"Python ORT {descriptor.name} returned malformed or nonfinite output")
                for key, error in (("token", np.abs(token-np.asarray(response["token"])).max()),
                                   ("fixed_token_action", np.abs(action-np.asarray(response["action"])).max()),
                                   ("end_to_end_action", np.abs(end_action-np.asarray(response["action"])).max())):
                    maxima[key] = max(maxima[key], float(error))
                for name, actual, end_actual in zip([value.name for value in decoder.get_outputs()], outputs, end_outputs):
                    if name in diagnostic_shapes:
                        for label, values in (("fixed_", actual), ("e2e_", end_actual)):
                            error = float(np.abs(values-np.asarray(response[name])).max())
                            maxima[label+name] = max(maxima.get(label+name, 0.), error)
            report["numeric_validation"] = {"placement": "after_simulation", "samples": len(validation_samples),
                                            "elapsed_s": time.monotonic()-validation_started}
            report["numeric_max_abs_error"] = maxima
            report["numeric_atol"] = 1e-4
            report["numeric_rtol"] = 0
            if any(error > 1e-4 for error in maxima.values()):
                raise RuntimeError(f"C++ versus Python ORT numerical mismatch: {maxima}")
            report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
    finally:
        if playback_loop_started is not None:
            playback_loop_elapsed_s = time.monotonic() - playback_loop_started
        if viewer is not None:
            try:
                viewer.close()
                # close() requests exit; let the render thread finish before GLFW shuts down.
                close_deadline = time.monotonic() + 5
                while viewer.m is not None:
                    if time.monotonic() >= close_deadline:
                        raise RuntimeError("MuJoCo viewer did not finish closing")
                    time.sleep(.01)
            except Exception as error:
                report.update(passed=False, error=f"Viewer cleanup failed: {error}")
        if collection:
            collection.close()
        if isaac is not None:
            try:
                isaac.close()
            except Exception as error:
                report.update(passed=False, error=report.get("error", f"Isaac cleanup failed: {error}"))
        if process is not None:
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    report.update(passed=False, error=report.get("error", "C++ process closed its input unexpectedly"))
            try:
                code = process.wait(timeout=5)
                if code and report["passed"]:
                    report.update(passed=False, error=f"C++ process exited {code}")
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                report.update(passed=False, error="C++ process did not exit on EOF")
        arrays = {key: np.asarray(value) for key, value in traces.items()}
        np.savez_compressed(output / "trace.npz", **arrays)
        report["trace_sha256"] = digest(output / "trace.npz")
        report["completed_ticks"] = len(timings["tick"])
        report["completed_motion_ticks"] = max(0, report["completed_ticks"] - warmup)
        # A failing tick can leave its pre-step state in the diagnostic trace.
        report["recorded_state_samples"] = len(arrays["qpos"])
        if len(arrays["qpos"]):
            report["pelvis_z_min_m"] = float(arrays["qpos"][:, 2].min())
            report["pelvis_z_max_m"] = float(arrays["qpos"][:, 2].max())
            errors = np.linalg.norm(arrays["target_positions"]-arrays["robot_positions"], axis=-1)
            report["tracking_vr5_mean_m"] = float(errors.mean())
            report["tracking_vr5_p95_m"] = float(np.quantile(errors, .95))
            report["root_xy_travel_m"] = float(np.linalg.norm(arrays["qpos"][-1, :2]-arrays["qpos"][0, :2]))
            q = arrays["qpos"][:, 3:7]
            report["pelvis_tilt_max_deg"] = float(np.degrees(np.arccos(
                np.clip(1-2*(q[:, 1]**2+q[:, 2]**2), -1, 1))).max())
        report["numeric_max_abs_error"] = maxima
        report["elapsed_s"] = time.monotonic()-started
        report["timing"] = summarize_timings(timings, fps, playback_loop_elapsed_s)
        report["timing"]["pacing_resets"] = pacing_resets
        (output / "acceptance.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({k: v for k, v in report.items() if k not in ("engine", "sha256", "isaac")}, indent=2))
        print(f"Full receipt: {output / 'acceptance.json'}")
    if report["passed"] and args.lerobot_output:
        command = [str(ROOT / "run_collection.sh"), str(ROOT / "scripts/export_sim2sim.py"), str(output),
                   "--output", str(args.lerobot_output), "--task", args.task,
                   "--episode-seconds", str(args.episode_seconds)]
        if args.include_settle:
            command.append("--include-settle")
        print(f"[Collection] Exporting validated simulation to LeRobot: {args.lerobot_output}", flush=True)
        export_receipt = {"passed": False, "dataset": str(args.lerobot_output),
                          "source_receipt_sha256": digest(output / "acceptance.json"),
                          "source_trace_sha256": report["trace_sha256"]}
        try:
            subprocess.run(command, cwd=ROOT, check=True)
            export_receipt["passed"] = True
        except (OSError, subprocess.CalledProcessError) as error:
            export_receipt["error"] = str(error)
            print(f"[Collection] FAILED: {error}. Simulation receipt is retained; inspect the dataset report.", file=sys.stderr)
        (output / "collection_export.json").write_text(json.dumps(export_receipt, indent=2)+"\n")
        if not export_receipt["passed"]:
            return 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
