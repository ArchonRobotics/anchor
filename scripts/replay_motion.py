#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Terminal H-prime playback with the deployment controller's standing lifecycle."""
from __future__ import annotations

import argparse
import json
from ipaddress import IPv4Address
from pathlib import Path
import select
import sys
import time

import numpy as np

from deploy.utils.teleop.control_client import ControlClient, ControlError


def load_motion(path: Path, scale_folder: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if float(data["fps"]) != 50.:
                raise ValueError("Prepared H-prime NPZ must be 50 Hz")
            position = np.asarray(data["position"], dtype=np.float32)
            quaternion = np.asarray(data["quaternion"], dtype=np.float32)
            if scale_folder is not None:
                from deploy.utils.motion_lib.offline_calibration import load_scale_config, map_source_motion, scale_config_digest
                required = {"source_soma_position", "source_soma_quaternion", "source_fps", "source_skeleton_json"}
                if not required.issubset(data.files):
                    raise ValueError("Scale selection requires full saved SOMA source; regenerate this motion, never rescale VR-5/H-prime")
                source = json.loads(str(data["source_skeleton_json"].item()))
                config = load_scale_config(scale_folder, source)
                # Prepared offline clips need no MuJoCo on the robot when the
                # selected calibration is exactly the one used at conversion.
                cached = str(data["prepared_scaler_sha256"].item()) if "prepared_scaler_sha256" in data else None
                if cached != scale_config_digest(config):
                    mapped, _ = map_source_motion(data["source_soma_position"], data["source_soma_quaternion"],
                                                 float(data["source_fps"]), config)
                    position, quaternion = mapped["position"], mapped["quaternion"]
    elif path.suffix.lower() == ".pkl":
        if scale_folder is not None:
            raise ValueError("Scale selection requires NPZ with full saved SOMA source")
        # PKL is executable Python serialization; only use your own trusted files.
        from deploy.scripts.human_scaled_zmq_replay import load_human_scaled
        position, quaternion = load_human_scaled(path)
    else:
        raise ValueError("Use a prepared hprime.npz or a trusted H-prime .pkl")
    if (position.ndim != 3 or position.shape[1:] != (5, 3) or len(position) == 0
            or quaternion.shape != (len(position), 5, 4)):
        raise ValueError("Expected nonempty position[N,5,3] and WXYZ quaternion[N,5,4]")
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError("Motion contains nonfinite values")
    if not np.allclose(np.linalg.norm(quaternion, axis=-1), 1., atol=1e-4, rtol=0):
        raise ValueError("Motion quaternions must be normalized WXYZ")
    return position, quaternion


class MotionReplay:
    """One controller request and one monotonically numbered pose stream."""
    def __init__(self, position, quaternion, client, publisher, *, follow_session=None):
        from deploy.scripts.human_scaled_zmq_replay import window_source_indices
        self.window_source_indices = window_source_indices
        self.position, self.quaternion = position, quaternion
        self.client, self.publisher = client, publisher
        self.state, self.frame, self.wire_frame = "READY", 0, 0
        self.controller_session = None
        self.last_poll = float("-inf")
        self.follow_session = follow_session
        if follow_session is not None:
            status = client.status()
            if (status["controller_session"] != follow_session or status["requested_run"]
                    or status["state"] != "STANDING"):
                raise ControlError("Offline source must bind to its prepared, idle controller session")
            self.controller_session = follow_session

    def start(self):
        status = self.client.status()
        if status["requested_run"] or status["state"] not in {"READY", "STANDING"}:
            raise ControlError("Controller is not idle and ready; pause it before starting this motion")
        if status.get("offline_selection_required") and not status.get("offline_armed"):
            if status["state"] != "STANDING":
                raise ControlError("Prepare policy standing before starting offline playback")
            reply = self.client.command("arm_offline", status=status)
            if not reply["accepted"]:
                raise ControlError(f"Offline readiness rejected: {reply['reason']}")
            status = self.client.status()
        reply = self.client.command("start", status=status)
        if reply["accepted"]:
            if self.state == "DONE":
                self.frame = 0
            self.controller_session = reply["controller_session"]
            self.state, self.last_poll = "PREPARING", float("-inf")
        return reply

    def pause(self, *, eof=False, owned_only=False, status=None):
        # Stop publication even if the request cannot be acknowledged: the
        # receiver's source watchdog is the independent fallback.
        self.state = "DONE" if eof else "PAUSED"
        if (owned_only or eof) and self.controller_session is None:
            return None
        status = self.client.status() if status is None else status
        if (owned_only or eof) and status["controller_session"] != self.controller_session:
            raise ControlError("Controller restarted; old playback cannot pause the new session")
        return self.client.command("eof" if eof else "pause", status=status)

    def step(self, now):
        if self.follow_session is not None:
            # The controller owns keyboard/remote START and PAUSE. Never issue
            # START here, attach to a restarted controller, or resume an old cursor.
            status = self.client.status()
            if status["controller_session"] != self.follow_session:
                raise ControlError("Controller restarted; refusing to attach offline playback")
            if not status["requested_run"] or status["state"] in {"INIT", "READY", "STANDING", "STOPPED"}:
                if self.state != "DONE":
                    self.state = "READY"
                self.frame = 0
                return None
            if status["state"] in {"PREPARING", "WAIT_SOURCE"}:
                self.state, self.frame = "PREPARING", 0
                if status["state"] == "PREPARING":
                    return None
            elif status["state"] == "TRACKING" and self.state != "FINISHING":
                self.state = "PLAYING"
            self.last_poll = now
        if self.state == "FINISHING":
            return self.pause(eof=True, status=status if self.follow_session is not None else None)
        if self.state not in {"PREPARING", "PLAYING"}:
            return None
        if now - self.last_poll >= .1:
            status = self.client.status()
            self.last_poll = now
            if (status["controller_session"] != self.controller_session
                    or not status["requested_run"]
                    or status["state"] in {"INIT", "READY", "STANDING", "STOPPED"}):
                self.state = "PAUSED"
                return status
            if status["state"] == "TRACKING":
                self.state = "PLAYING"
        indices = self.window_source_indices(self.frame, len(self.position))
        self.publisher.send(self.position[indices], self.quaternion[indices],
                            self.wire_frame + np.arange(5, dtype=np.int64))
        self.wire_frame += 1
        if self.state == "PLAYING":
            if self.frame == len(self.position) - 1:
                # Publish the final window for one full source interval, then
                # explicitly request canonical standing instead of looping it.
                self.state = "FINISHING"
            else:
                self.frame += 1
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("--scale-folder", type=Path, help="Folder with matching scaler_v6.json; remap saved full SOMA source")
    parser.add_argument("--control-endpoint", default="tcp://127.0.0.1:5559")
    parser.add_argument("--zmq-bind-ip", type=IPv4Address, default="0.0.0.0",
                        help="Local IPv4 address for pose PUB (standalone default: all interfaces)")
    parser.add_argument("--port", type=int, default=5556, help="Pose PUB port")
    parser.add_argument("--follow-controller-session", help="Supervisor-owned mode: follow this prepared controller's START/PAUSE; restart at frame zero")
    args = parser.parse_args()
    position, quaternion = load_motion(args.motion, args.scale_folder)
    from deploy.utils.teleop.sparse_human import SparseV5WindowPublisher
    client = ControlClient(args.control_endpoint, timeout_ms=100)
    publisher = SparseV5WindowPublisher(port=args.port, bind_ip=str(args.zmq_bind_ip))
    replay = MotionReplay(position, quaternion, client, publisher, follow_session=args.follow_controller_session)
    print(f"Loaded {args.motion}: {len(position)} frames at 50 Hz", flush=True)
    if args.follow_controller_session:
        print("[Offline] ready; controller A/R2 starts from frame zero, B/L1 ends playback; EOF returns to standing.", flush=True)
    else:
        print("Commands (press Enter): prepare, start, pause, rewind, status, quit. "
              "EOF returns to policy standing; quit pauses without stopping the controller.", flush=True)
    deadline = time.monotonic()
    previous_state = replay.state
    try:
        while True:
            if not args.follow_controller_session and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    break
                command = line.strip().lower()
                try:
                    if command == "quit":
                        break
                    if command == "prepare":
                        print(client.command("prepare"), flush=True)
                    elif command == "start":
                        if replay.state in {"PREPARING", "PLAYING", "FINISHING"}:
                            print("Already running; pause before issuing a new start", flush=True)
                        else:
                            print(replay.start(), flush=True)
                    elif command in {"pause", "rewind"}:
                        print(replay.pause(), flush=True)
                        if command == "rewind":
                            replay.frame = 0
                    elif command == "status":
                        print(client.status(), flush=True)
                    elif command:
                        print("Expected prepare, start, pause, rewind, status or quit", flush=True)
                except ControlError as error:
                    replay.state = "PAUSED"
                    print(f"Control unavailable; playback stopped: {error}", flush=True)
            now = time.monotonic()
            if now < deadline:
                time.sleep(min(.005, deadline - now))
                continue
            deadline += .02
            if deadline < now - .02:
                deadline = now + .02
            try:
                reply = replay.step(now)
                if reply is not None:
                    print(reply, flush=True)
            except ControlError as error:
                replay.state = "PAUSED"
                if args.follow_controller_session:
                    raise  # Supervisor shuts down; recovery must not silently resume a run.
                print(f"Control unavailable; playback stopped: {error}", flush=True)
            if replay.state != previous_state:
                print(f"{replay.state}: source frame {replay.frame}/{len(position)-1}", flush=True)
                previous_state = replay.state
    except KeyboardInterrupt:
        pass
    finally:
        try:
            reply = replay.pause(owned_only=True)
            if reply is not None:
                print(reply, flush=True)
        except ControlError as error:
            print(f"Pause not acknowledged; pose publication has stopped: {error}", file=sys.stderr)
        publisher.close()
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
