#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Exercise the shared deployment lifecycle and standing FK in CPU MuJoCo.

This uses the C++ offline adapter, not DDS, the production scheduler or a robot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np

from sim2sim import ROOT, digest, receive
from replay_motion import load_motion
from deploy.utils.mujoco_sim.unitree_sdk2py_bridge import ElasticBand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=0, help="0 uses the full motion")
    parser.add_argument("--frame", choices=("relocate", "global"), default="relocate")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error("seconds must be finite and nonnegative")
    position, quaternion = load_motion(args.track)
    count = min(len(position), round(args.seconds * 50)) if args.seconds else len(position)
    if count < 4:
        parser.error("at least four motion frames are required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / "deploy/scripts"))
    from bind_feedback_runtime import bind_config
    from select_policy import resolve_policy
    policy = resolve_policy(repo_root=ROOT)
    config = bind_config(policy["config"], output / "runtime_config",
                         encoder_backend="tensorrt", checkpoint=policy["checkpoint"], repo_root=ROOT)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "_assets/g1_brainco_fk_matched/scene.xml"))
    model.opt.timestep = .005
    data = mujoco.MjData(model)
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    binary = ROOT / "deploy/target/release/anchor_offline_policy"
    report = {"passed": False, "schema": "anchor_shared_lifecycle_mujoco_v1",
              "dds_transport_tested": False, "production_scheduler_tested": False,
              "sim2real_tested": False, "backend": "onnxruntime_cpu", "frame": args.frame,
              "track_sha256": digest(args.track), "binary_sha256": digest(binary),
              "physics_hz": 200, "control_hz": 50, "events": [],
              "initial_support": "production ElasticBand during PD/WAIT and first 10 policy ticks"}
    trace = {name: [] for name in ("qpos", "qvel", "state", "reference", "source_frame")}
    process = None
    try:
        with (output / "controller.log").open("w") as log:
            process = subprocess.Popen([str(binary), str(policy["encoder"]), str(policy["decoder"]),
                                        str(ROOT / "_assets/feedback_fk/g1_29dof_validated_v1.xml"),
                                        str(config), args.frame, "reconstructed"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                       text=True, bufsize=1, cwd=ROOT)
            meta = receive(process)
            if not meta.get("managed_lifecycle_supported"):
                raise RuntimeError("Rebuild the CPU adapter with lifecycle support")
            data.qpos[7:] = meta["default_angles"]
            mujoco.mj_forward(model, data)
            band = ElasticBand(anchor_height=float(data.qpos[2]))
            policy_ticks, source_frame, stage = 0, 0, "initial"
            paused_at = eof_at = None
            previous_state = None
            previous_reference = None
            start_policy_tick = None
            preparation_counts = []
            final_standing = []
            for tick in range(count + 900):
                action = None
                if tick == 0:
                    action = "start"  # Must be rejected while PD preparation is active.
                elif tick == 200:
                    action, stage = "start", "first_motion"
                elif stage == "first_motion" and source_frame >= count // 2:
                    action, stage, paused_at = "pause", "paused", tick
                elif stage == "paused" and tick - paused_at >= 100:
                    action, stage = "start", "remaining_motion"
                elif stage == "remaining_motion" and source_frame >= count:
                    action, stage, eof_at = "eof", "final_standing", tick
                elif stage == "final_standing" and tick - eof_at >= 150:
                    action, stage = "stop", "finished"
                index = min(source_frame, count - 1)
                indices = np.clip(np.arange(index - 1, index + 4), 0, len(position) - 1)
                request = {"root_pos": data.qpos[:3].tolist(), "root_quat": data.qpos[3:7].tolist(),
                           "ang_vel": data.qvel[3:6].tolist(), "q": data.qpos[7:].tolist(),
                           "dq": data.qvel[6:].tolist(), "positions": position[indices].reshape(25, 3).tolist(),
                           "orientations": quaternion[indices].reshape(25, 4).tolist(),
                           "managed_lifecycle": True, "source_valid": True}
                if action:
                    request["control_action"] = action
                process.stdin.write(json.dumps(request, allow_nan=False)+"\n")
                process.stdin.flush()
                response = receive(process, timeout=30)
                state = response["lifecycle_state"]
                if action == "start" and response["control_result"]["accepted"]:
                    start_policy_tick = policy_ticks
                if state != previous_state or action:
                    report["events"].append({"tick": tick, "state": state, "action": action,
                                             "source_frame": source_frame, "result": response.get("control_result")})
                previous_state = state
                if tick == 0 and response["control_result"]["accepted"]:
                    raise RuntimeError("Start during INIT was accepted")
                if action and tick != 0 and not response["control_result"]["accepted"]:
                    raise RuntimeError(f"{action} was rejected: {response['control_result']}")
                if stage in {"paused", "final_standing"} and (
                        state != "STANDING" or response["requested_run"]
                        or response["reference_state"] != "standing"):
                    raise RuntimeError("Pause/EOF did not latch canonical standing")
                if response["reference_state"] == "human":
                    if stage not in {"first_motion", "remaining_motion"}:
                        raise RuntimeError("Human data resumed without a new start request")
                    if start_policy_tick is None or policy_ticks - start_policy_tick < 50:
                        raise RuntimeError("Human input bypassed 50 successful standing policy ticks")
                    if previous_reference != "human":
                        preparation_counts.append(policy_ticks - start_policy_tick)
                    source_frame += 1
                previous_reference = response["reference_state"]
                target = np.asarray(response["q_target"])
                kp, kd = np.asarray(response.get("kp", meta["kp"])), np.asarray(response.get("kd", meta["kd"]))
                if target.shape != (29,) or not np.isfinite(target).all():
                    raise RuntimeError("Malformed/nonfinite motor target")
                support = state != "STOPPED" and (not response["policy_executed"] or policy_ticks < 10)
                if response["policy_executed"]:
                    policy_ticks += 1
                if not support and "support_released_tick" not in report:
                    report["support_released_tick"] = tick
                for _ in range(4):
                    data.xfrc_applied[pelvis] = band.Advance(np.r_[data.qpos[:7], data.qvel[:6]]) if support else 0
                    torque = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
                    data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                    mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or data.qpos[2] < .35:
                    raise RuntimeError(f"Unstable physics at tick {tick}: pelvis z={data.qpos[2]}")
                trace["qpos"].append(data.qpos.copy())
                trace["qvel"].append(data.qvel.copy())
                trace["state"].append(state)
                trace["reference"].append(response["reference_state"])
                trace["source_frame"].append(source_frame)
                if stage == "final_standing" and tick - eof_at >= 100:
                    q = data.qpos[3:7]
                    tilt = np.arccos(np.clip(1 - 2*(q[1]**2+q[2]**2), -1, 1))
                    final_standing.append([data.qpos[2], tilt, np.linalg.norm(data.qvel[:3])])
                if stage == "finished":
                    if state != "STOPPED" or np.any(kp) or not np.all(kd == 8):
                        raise RuntimeError("Stop did not select damping")
                    break
            else:
                raise RuntimeError("Lifecycle did not complete within its tick budget")
            final = np.asarray(final_standing)
            report["completed_motion_frames"] = source_frame
            report["preparation_policy_ticks_before_each_motion"] = preparation_counts
            report["final_standing"] = {"samples": len(final), "pelvis_z_min_m": float(final[:, 0].min()),
                                        "tilt_max_deg": float(np.degrees(final[:, 1]).max()),
                                        "base_speed_max_m_s": float(final[:, 2].max())}
            report["standing_gate"] = {"pelvis_z_min_m": .65, "tilt_max_deg": 15., "base_speed_max_m_s": .3}
            if len(preparation_counts) != 2 or source_frame != count or len(final) != 50 or (final[:, 0] < .65).any() or (
                    final[:, 1] > np.deg2rad(15)).any() or (final[:, 2] > .3).any():
                raise RuntimeError("Final standing gate failed; inspect lifecycle trace")
            report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
    finally:
        if process is not None:
            process.stdin.close()
            try:
                code = process.wait(timeout=5)
                if code:
                    report.update(passed=False, error=f"C++ exited {code}")
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                report.update(passed=False, error="C++ did not exit after EOF")
            process.stdout.close()
        np.savez_compressed(output / "trace.npz", **{k: np.asarray(v) for k, v in trace.items()})
        (output / "acceptance.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
