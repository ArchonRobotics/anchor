#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Run the managed planner in a real local simulator; save movement and lifecycle evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from scripts import teleop
from deploy.utils.mujoco_sim.remote_view import request_state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", choices=("mujoco", "isaacsim"), required=True)
    parser.add_argument("--planner-file", type=Path, required=True)
    parser.add_argument("--planner-backend", choices=("motionbricks-tensorrt", "motionbricks-onnxruntime"),
                        default="motionbricks-tensorrt")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--isaac-python")
    parser.add_argument("--isaac-asset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3., help="Wall seconds per direction, minimum 1")
    parser.add_argument("--speed", type=float, choices=(.2, .3, .4, .5, .6, .7, .8), default=.2,
                        help="Planner speed command in m/s, applied once after each START")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be finite and at least 1")
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.planner_file.resolve(strict=True)
    report = dict(passed=False, simulator=args.simulator, planner_backend=args.planner_backend,
                  command_speed_mps=args.speed,
                  planner_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), directions=[])
    command = [sys.executable, str(teleop.ROOT / "scripts/teleop.py"), "start", "--mode", "sim",
               "--controller-mode", "planner", "--simulator", args.simulator, "--headless",
               "--planner-file", str(model), "--planner-backend", args.planner_backend]
    for name in ("checkpoint", "isaac_python", "isaac_asset"):
        value = getattr(args, name)
        if value is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    samples, record, child = [], None, None
    try:
        with (args.output / "supervisor.log").open("w") as log:
            child = subprocess.Popen(command, cwd=teleop.ROOT, stdin=subprocess.PIPE,
                                     stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError(f"Supervisor exited {child.returncode}; inspect supervisor.log")
            if teleop.REGISTRY.exists():
                candidate = teleop.load_record()
                if candidate["supervisor"]["pid"] == child.pid:
                    record = candidate
                    if record["phase"] == "READY_FOR_PLANNER":
                        break
            time.sleep(.2)
        else:
            raise TimeoutError("Planner supervisor did not become ready")
        report.update(logs=record["logs"], checkpoint=record["checkpoint"], session=record["session"])
        previous_time = None

        def snapshot(stage):
            nonlocal previous_time
            if child.poll() is not None:
                raise RuntimeError("Supervisor exited during rollout")
            packet = request_state(teleop.VIEW, timeout_ms=1000, session=record["simulation_session"])
            if packet["support_enabled"] or (previous_time is not None and packet["sim_time"] <= previous_time):
                raise RuntimeError("Support enabled or simulator clock stalled")
            previous_time = packet["sim_time"]
            height, tilt = teleop.snapshot_pose(packet)
            samples.append(dict(stage=stage, wall_time=time.monotonic(), sim_time=packet["sim_time"],
                                qpos=packet["qpos"], height=height, tilt_deg=tilt))
            return packet["qpos"][:3]

        def observe(stage, seconds, key=None):
            begin = time.monotonic()
            while time.monotonic() - begin < seconds:
                if key:
                    child.stdin.write(key); child.stdin.flush()
                snapshot(stage)
                time.sleep(.1)

        with teleop.control_client() as client:
            def control(action):
                status = teleop.owned_status(record, client)
                reply = client.command(action, status=status)
                if not reply["accepted"]:
                    raise RuntimeError(f"{action} rejected: {reply['reason']}")

            def wait_state(state):
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    if teleop.owned_status(record, client)["state"] == state:
                        return
                    snapshot("waiting_" + state)
                    time.sleep(.1)
                raise TimeoutError("Controller did not reach " + state)

            for direction, key, axis, sign in (("left", b"1,", 1, 1), ("right", b"1.", 1, -1),
                                               ("forward", b"1w", 0, 1), ("backward", b"1s", 0, -1)):
                control("start"); wait_state("TRACKING")
                # START resets the input speed to 0.2; never repeat speed keys with directions.
                child.stdin.write(b"0" * round((args.speed - .2) / .1)); child.stdin.flush()
                observe(direction + "_idle", 1.)
                start = snapshot(direction + "_start")
                start_time = samples[-1]["sim_time"]
                observe(direction, args.seconds, key)
                end = snapshot(direction + "_end")
                duration = samples[-1]["sim_time"] - start_time
                child.stdin.write(b"r"); child.stdin.flush()
                observe(direction + "_stop", 2.)
                displacement = [b-a for a, b in zip(start, end)]
                report["directions"].append(dict(direction=direction, displacement=displacement,
                    sim_seconds=duration, mean_axis_speed_mps=sign * displacement[axis] / duration))
                control("pause"); wait_state("STANDING")
                observe(direction + "_pause", 1.)
                if sign * displacement[axis] < .05:
                    raise RuntimeError(f"Insufficient {direction} motion: {displacement}")
            report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
    finally:
        if child is not None:
            try:
                if child.poll() is None:
                    current = teleop.load_record()
                    if current["supervisor"]["pid"] != child.pid:
                        raise RuntimeError("Registry changed; refusing to stop a different session")
                    teleop.stop()
                child.wait(timeout=90)
                if child.returncode:
                    raise RuntimeError(f"Supervisor exit code {child.returncode}")
                report["clean_exit"] = True
            except Exception as error:
                report.update(passed=False, cleanup_error=str(error))
            finally:
                child.stdin.close()
        (args.output / "trace.json").write_text(json.dumps(samples, indent=2) + "\n")
        (args.output / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
