#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Supervise one local teleoperation session; software STOP is not a hardware emergency stop."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import select
import socket
import subprocess
import sys
import time
import termios
import tty
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy/scripts"))
from select_policy import add_policy_arguments, resolve_policy
from model_runtime_defaults import resolve_policy_recipe
from validate_feedback_engine import DECODER_RECIPES
REGISTRY = ROOT / "reports/teleop_session.json"
BINARY = ROOT / "deploy/target/release/anchor_g1_controller"
POSE_BIND_IP = "127.0.0.1"
POSE_PORT = 5556
CONTROL = "tcp://127.0.0.1:5559"
VIEW = "tcp://127.0.0.1:5560"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
# Allow both engine acceptance phases (2 hours each), plus controller startup.
STARTUP_SECONDS = 15000.
STOP_SECONDS = 3.
INTERRUPT_SECONDS = 5.
# A missed UI status reply is distinct from the native motor/control watchdogs.
# Only read-only queries are retried; no operator command crosses this window.
OFFLINE_STATUS_GRACE_SECONDS = 2.


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": int(pid), "starttime": int(fields[19]),
                "pgid": int(fields[2]), "sid": int(fields[3])}
    except (OSError, ValueError, IndexError):
        return None


def same_process(process):
    current = identity(process["pid"])
    return current is not None and current == process


def group_members(record, process, *, verify=True):
    """Only the launcher's new session, with its inherited random ownership marker."""
    if record["boot_id"] != BOOT_ID:
        raise RuntimeError("Registry belongs to another boot; refusing to signal its PIDs")
    leader = identity(process["pid"])
    if leader is not None and leader != process:
        raise RuntimeError("PID was reused; refusing to signal this process group")
    members = []
    marker = f"ANCHOR_TELEOP_SESSION={record['session']}".encode()
    for entry in Path("/proc").glob("[0-9]*"):
        member = identity(int(entry.name))
        if member is None or member["pgid"] != process["pgid"]:
            continue
        if not verify:
            members.append(member)
            continue
        try:
            owned = marker in (entry / "environ").read_bytes().split(b"\0")
        except OSError as error:
            if identity(member["pid"]) is None:
                continue  # A dying process can revoke /proc/environ before becoming a zombie.
            raise RuntimeError("Cannot verify process group environment; no signal sent") from error
        if member["sid"] != process["sid"] or not owned or member["starttime"] < process["starttime"]:
            if identity(member["pid"]) is None:
                continue
            raise RuntimeError("Process group ownership cannot be verified; no signal sent")
        members.append(member)
    return members


def signal_group(record, process, sig):
    if group_members(record, process):
        try:
            os.killpg(process["pgid"], sig)
        except ProcessLookupError:
            pass


def recover_unregistered_groups(record):
    """Recover a child launched just before its supervisor could publish the PID."""
    if record["boot_id"] != BOOT_ID:
        raise RuntimeError("Registry belongs to another boot")
    marker = f"ANCHOR_TELEOP_SESSION={record['session']}".encode()
    known = {p["pgid"] for p in record["children"].values()}
    recovered = {}
    for entry in Path("/proc").glob("[0-9]*"):
        process = identity(int(entry.name))
        if (process is None or process["pgid"] in known or process["sid"] != process["pgid"]
                or process["sid"] == record["supervisor"]["sid"]
                or process["starttime"] < record["supervisor"]["starttime"]):
            continue
        try:
            if marker not in (entry / "environ").read_bytes().split(b"\0"):
                continue
        except OSError:
            continue
        previous = recovered.get(process["pgid"])
        if previous is None or process["starttime"] < previous["starttime"]:
            recovered[process["pgid"]] = process
    for pgid, process in recovered.items():
        group_members(record, process)  # Verify every group member before adopting it.
        record["children"][f"recovered_{pgid}"] = process


def owns_listener(process, port, *, executable=None):
    if not same_process(process):
        return False
    try:
        if executable is not None and Path(f"/proc/{process['pid']}/exe").resolve(strict=True) != executable.resolve():
            return False
        inodes = set()
        for name in ("tcp", "tcp6"):
            for line in Path(f"/proc/net/{name}").read_text().splitlines()[1:]:
                fields = line.split()
                if fields[3] == "0A" and int(fields[1].split(":")[-1], 16) == port:
                    inodes.add(f"socket:[{fields[9]}]")
        return any(os.readlink(fd) in inodes for fd in Path(f"/proc/{process['pid']}/fd").iterdir())
    except (OSError, ValueError, IndexError):
        return False


def load_record():
    record = json.loads(REGISTRY.read_text())
    if record.get("schema") != "anchor_teleop_session_v1" or record.get("root") != str(ROOT):
        raise RuntimeError("Unrecognized teleop registry; refusing to use its PIDs")
    return record


def save_record(record):
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    temporary = REGISTRY.with_name(f".{REGISTRY.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, indent=2)+"\n")
    temporary.replace(REGISTRY)


@contextmanager
def session_lock(suffix, *, wait=False, timeout=15.):
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.with_suffix(suffix).open("a") as handle:
        deadline = time.monotonic() + (timeout if wait else 0)
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Another teleop start/cleanup holds the session lock") from error
                time.sleep(.05)
        yield


def control_client():
    from deploy.utils.teleop.control_client import ControlClient
    return ControlClient(CONTROL, timeout_ms=200)


def owned_status(record, client):
    process = record["children"].get("controller")
    if process is None or not owns_listener(process, 5559, executable=BINARY):
        raise RuntimeError("The local control listener does not belong to this native controller")
    status = client.status()
    expected = record.get("controller_session")
    if expected and status["controller_session"] != expected:
        raise RuntimeError("Controller session changed; refusing to command the new session")
    return status


def request_stop(record):
    if not record.get("controller_session"):
        return False
    try:
        with control_client() as client:
            status = owned_status(record, client)
            reply = client.command("stop", status=status)
            return reply["accepted"] or reply["state"] == "STOPPED"
    except Exception as error:
        print(f"STOP request unavailable: {error}; using only verified own-process signals.", flush=True)
        return False


def wait_exit(record, process, seconds):
    deadline = time.monotonic()+seconds
    # Exit observation sends no signal; dying processes can make environ unreadable.
    while group_members(record, process, verify=False):
        if time.monotonic() >= deadline:
            return False
        time.sleep(.05)
    return True


def shutdown(record):
    """STOP/damping first. Never silently escalate a software stop to SIGKILL."""
    recover_unregistered_groups(record)
    record["phase"] = "STOPPING"
    save_record(record)
    controller = record["children"].get("controller")
    if controller and group_members(record, controller):
        sent = request_stop(record)
        if not sent or not wait_exit(record, controller, STOP_SECONDS):
            signal_group(record, controller, signal.SIGINT)
        if not wait_exit(record, controller, INTERRUPT_SECONDS):
            raise RuntimeError("Controller did not exit. Use the hardware emergency stop / disable actuators now; "
                               "software STOP is not a hardware emergency stop. After disabling, use stop --force.")
    recovered = [name for name in record["children"] if name.startswith("recovered_")]
    # Let known parents close their own workers before recovering orphan groups.
    for name in ["collection", "pico", "pnl", "offline", "simulation"] + recovered:
        process = record["children"].get(name)
        if process is None:
            continue
        signal_group(record, process, signal.SIGINT)
        grace = 30. if name in {"collection", "simulation"} else INTERRUPT_SECONDS
        if not wait_exit(record, process, grace):
            raise RuntimeError(f"Own {name} process did not exit; no automatic SIGKILL was sent")
    if record.get("lerobot_output") and "collection" in record["children"]:
        receipt = Path(record["lerobot_output"]) / "meta/collection_report.json"
        if not receipt.is_file() or json.loads(receipt.read_text()).get("passed") is not True:
            raise RuntimeError(f"Processes stopped, but live collection did not pass; inspect {receipt}")
    record["phase"] = "STOPPED"
    save_record(record)


def staged_offline(args):
    """Share manual standing and motion selection between hardware and MuJoCo."""
    return (args.controller_mode == "offline" and
            (args.mode == "real" or getattr(args, "simulator", "mujoco") == "mujoco"))


def validate_start(args):
    args.controller_mode = getattr(args, "controller_mode", "teleop")
    args.teleop_source = getattr(args, "teleop_source", "pico")
    if args.controller_mode in {"planner", "hybrid"}:
        if not args.planner_file:
            raise ValueError("Planner mode requires --planner-file")
        args.planner_file = args.planner_file.expanduser().resolve()
        for suffix in ("", ".targets.npy", ".locomotion.json", ".tuning.json"):
            if not Path(str(args.planner_file) + suffix).is_file():
                raise ValueError(f"Missing planner resource: {args.planner_file}{suffix}")
    elif getattr(args, "planner_file", None):
        raise ValueError("--planner-file requires --controller-mode planner")
    if args.controller_mode == "offline":
        from scripts.replay_motion import load_motion
        args.scale_folder = getattr(args, "scale_folder", None)
        if args.scale_folder is not None:
            args.scale_folder = args.scale_folder.expanduser().resolve()
        library = getattr(args, "motion_library", None)
        key = getattr(args, "motion", None)
        if key and not library:
            raise ValueError("--motion requires --motion-library")
        if library:
            from scripts.offline_library import load_library, verify_motion, select_motion, list_motions
            if getattr(args, "motion_file", None):
                raise ValueError("Use --motion-library or --motion-file, not both")
            args.motion_library = library.expanduser().resolve()
            args.offline_motions = load_library(args.motion_library)
            # Check all choices before taking robot ownership; no scaling of prepared H-prime.
            for motion in args.offline_motions:
                positions, _ = load_motion(verify_motion(motion), args.scale_folder)
                if len(positions) != motion.frames:
                    raise ValueError(f"Frame count mismatch for motion {motion.id}")
            args.motion_file = verify_motion(select_motion(args.offline_motions, key)) if key else None
            if args.motion_file is None and (getattr(args, "validate_only", False) or not staged_offline(args)):
                if not sys.stdin.isatty():
                    raise ValueError("Select a motion with --motion ID; an interactive menu requires a terminal")
                list_motions(args.offline_motions, sys.stderr)
                key = input("Enter a motion ID, name or slug, then press Enter (Ctrl+C to cancel): ").strip()
                if key.isdigit(): key = key.zfill(2)
                args.motion_file = verify_motion(select_motion(args.offline_motions, key))
        else:
            from scripts.offline_library import default_track
            args.motion_file = (getattr(args, "motion_file", None) or default_track()).expanduser().resolve()
        if args.motion_file is not None:
            if args.motion_file.suffix.lower() != ".npz":
                raise ValueError("Offline deployment requires a prepared 50 Hz H-prime NPZ")
            load_motion(args.motion_file, args.scale_folder)
        if staged_offline(args) and not getattr(args, "validate_only", False) and not sys.stdin.isatty():
            raise ValueError("Offline replay requires a terminal for manual standing and motion selection")
    elif getattr(args, "motion_file", None):
        raise ValueError("--motion-file requires --controller-mode offline")
    if args.controller_mode != "offline" and (getattr(args, "motion_library", None) or getattr(args, "motion", None)):
        raise ValueError("--motion-library/--motion require --controller-mode offline")
    if args.controller_mode != "offline" and getattr(args, "scale_folder", None) is not None:
        raise ValueError("--scale-folder requires --controller-mode offline")
    if args.simulator == "isaacsim":
        if args.mode == "real":
            raise ValueError("Isaac Sim requires --mode sim or sim-rt; it cannot run in real mode")
        if not args.isaac_python or not args.isaac_asset:
            raise ValueError("Isaac Sim requires --isaac-python and --isaac-asset (or ISAAC_SIM_PYTHON / ISAAC_G1_ASSET)")
        # Resolving a venv's Python symlink would launch the system interpreter.
        args.isaac_python = Path(args.isaac_python).expanduser().absolute()
        args.isaac_asset = Path(args.isaac_asset).expanduser().resolve()
        if not args.isaac_python.is_file() or not os.access(args.isaac_python, os.X_OK):
            raise ValueError("Isaac Python must be an executable interpreter or python.sh")
        if not args.isaac_asset.is_file() or args.isaac_asset.suffix.lower() not in {".urdf", ".usd", ".usda", ".usdc"}:
            raise ValueError("Isaac asset must be an existing G1 BrainCo URDF or USD")
    if args.mode == "real":
        if not args.interface or args.interface in {"lo", "lo0", "sim", "real", "127.0.0.1"} or args.interface.startswith("-"):
            raise ValueError("Real mode requires --interface ROBOT_IFACE (an explicit non-loopback network interface)")
        if args.interface not in {name for _, name in socket.if_nameindex()}:
            raise ValueError(f"Network interface does not exist: {args.interface}")
    elif args.interface not in (None, "lo", "sim"):
        raise ValueError("Simulation always uses lo; robot network interfaces are forbidden")
    policy = resolve_policy(args.checkpoint, args.obs_config, args.obs_architecture, args.error_source, ROOT)
    args.checkpoint, args.obs_config = policy["checkpoint"], policy["config"]
    args.obs_architecture, args.error_source = policy["architecture"], policy["error_source"] or None
    if args.controller_mode in {"planner", "hybrid"}:
        tuning = json.loads(Path(str(args.planner_file) + ".tuning.json").read_text())
        if (tuning.get("idle_stand_hold", False) or tuning.get("heading_lead_bleed", False)) and (
                args.obs_architecture != "feedback" or args.error_source != "reference" or
                args.sparse_reference_frame != "relocate"):
            raise ValueError("Planner idle stand/heading bleed requires feedback reference + relocate")
    args.feedback_decoder_recipe = resolve_policy_recipe(policy, args.feedback_decoder_recipe)
    if not math.isfinite(args.episode_seconds) or args.episode_seconds < .02:
        raise ValueError("--episode-seconds must be finite and at least 0.02")
    if args.lerobot_output:
        if policy["architecture"] != "feedback":
            raise ValueError("Live LeRobot collection requires the feedback diagnostics contract; legacy supports offline sim2sim export")
        if not args.task or not args.task.strip():
            raise ValueError("--lerobot-output requires a nonempty --task")
        args.lerobot_output = args.lerobot_output.expanduser().absolute()
        if args.lerobot_output.exists() or args.lerobot_output.is_symlink():
            raise ValueError("LeRobot output must be a new directory")
        if not (ROOT / ".venv_collect/bin/python").is_file():
            raise ValueError("Run bash scripts/setup_collection.sh before requesting LeRobot output")
    elif args.task or args.episode_seconds != 60:
        raise ValueError("--task and --episode-seconds require --lerobot-output")
    if args.motion_data is not None:
        args.motion_data = args.motion_data.expanduser().resolve()
    # Offline acceptance validates models/engines, without opening live sources.
    # Operator calibration remains mandatory when starting a live session.
    if args.controller_mode in {"planner", "offline"} or getattr(args, "validate_only", False):
        return
    try:
        from deploy.utils.teleop.sparse_human import HumanToHPrimeMapper
        from deploy.utils.teleop.pico_body import validate_pico_operator_calibration
        mapper = HumanToHPrimeMapper.from_json(args.scaler_config)
        if args.teleop_source == "pnl":
            from deploy.utils.teleop.sparse_human_calibration import validate_pns_root_scale_reference
            validate_pns_root_scale_reference(mapper.config)
            metadata = mapper.config["source_skeleton"]
            if metadata.get("facing_direction") != args.facing_direction:
                raise ValueError("PNL facing direction differs from the operator calibration")
            # The live publisher compares these captured bone lengths to incoming packets.
            import numpy as np
            bones = np.asarray(metadata.get("nonroot_bone_lengths_cm"), dtype=float)
            if bones.shape != (58,) or not np.isfinite(bones).all() or np.any(bones <= 0):
                raise ValueError("PNL calibration requires 58 finite positive bone lengths")
            return
        metadata = validate_pico_operator_calibration(mapper.config)
        args.pico_smpl_fk = metadata["smpl_fk"]
        args.pico_calibration = dict(metadata, config_path=str(args.scaler_config),
                                    config_sha256=hashlib.sha256(args.scaler_config.read_bytes()).hexdigest())
    except Exception as error:
        raise ValueError(f"Calibrate before starting the controller: ./run.sh scripts/teleop.py calibrate "
                         f"--teleop-source {args.teleop_source} --scaler-config {args.scaler_config} ({error})") from error


def reserve_port(port):
    guard = socket.socket()
    try:
        # Ignore old TIME_WAIT sockets, then keep the reservation exclusive.
        guard.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        guard.bind((POSE_BIND_IP if port == POSE_PORT else "0.0.0.0", port))
        guard.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    except OSError:
        guard.close()
        raise RuntimeError(f"Port {port} is already in use; refusing to interfere with another session")
    return guard


def snapshot_pose(reply):
    qpos, qvel = reply.get("qpos", []), reply.get("qvel", [])
    if (len(qpos) < 7 or not qvel or any(type(v) not in (int, float) or not math.isfinite(v) for v in qpos+qvel)
            or not math.isfinite(reply.get("sim_time", float("nan")))):
        raise RuntimeError("Invalid/nonfinite simulation snapshot")
    w, x, y, z = qpos[3:7]
    norm = w*w+x*x+y*y+z*z
    if not .9 <= norm <= 1.1:
        raise RuntimeError("Invalid root quaternion")
    tilt = math.degrees(math.acos(max(-1., min(1., 1-2*(x*x+y*y)/norm))))
    if qpos[2] <= .5 or tilt >= 20:
        raise RuntimeError(f"Simulation is not standing: root_z={qpos[2]:.3f}m tilt={tilt:.2f}deg")
    return qpos[2], tilt


def teleop_source_command(args):
    command = [sys.executable, str(ROOT / "deploy/scripts/human_scaled_zmq_streamer.py"),
               "--scaler-config", str(args.scaler_config), "--hand", "none",
               "--zmq-bind-ip", POSE_BIND_IP]
    if getattr(args, "teleop_source", "pico") == "pnl":
        return "pnl", command + ["--source", "axis", "--udp-port", str(args.udp_port),
                                "--source-ip", args.source_ip,
                                "--facing-direction", args.facing_direction], b"[PNL Sparse] checks passed;"
    if args.controller_mode == "hybrid":
        command += ["--hybrid-controls"]
    command += ["--no-triggers", "--source", "pico", "--pico-frame", "openxr",
                "--smpl-fk" if args.pico_smpl_fk else "--no-smpl-fk", "--control-endpoint", CONTROL]
    if args.pico_global == "kinematic":
        command.append("--kinematic-global")
    return "pico", command, b"[PICO Sparse] checks passed;"


def deployment_command(args):
    """Shared deployment arguments for validation-only and actual startup."""
    command = ["bash", str(ROOT / "deploy/deploy.sh"), args.mode]
    if args.mode == "real":
        command.append(args.interface)
    command.append("--publish-sparse-diagnostics")
    if args.mode != "real":
        command.extend(("--simulation-backend", args.simulator))
    for option in ("checkpoint", "obs_config", "obs_architecture", "motion_data", "sparse_reference_frame", "error_source", "feedback_decoder_recipe"):
        value = getattr(args, option)
        if value is not None:
            command.extend(("--" + option.replace("_", "-"), str(value)))
    if args.controller_mode in {"planner", "hybrid"}:
        command.extend(("--controller-mode", args.controller_mode, "--planner-file", str(args.planner_file),
                        "--planner-backend", args.planner_backend))
    elif args.controller_mode == "offline":
        command.extend(("--controller-mode", "offline"))
    return command


class OfflineTerminal:
    """Single owner of the offline terminal; menu keys never reach C++."""
    def __init__(self):
        if not sys.stdin.isatty():
            raise ValueError("Offline replay requires an interactive terminal")
        self.fd = sys.stdin.fileno()
        self.previous = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def close(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.previous)

    def discard(self):
        termios.tcflush(self.fd, termios.TCIFLUSH)

    def read(self):
        if not select.select([self.fd], [], [], .1)[0]:
            return ""
        raw = os.read(self.fd, 1024)
        if not raw:
            raise InterruptedError("Terminal disconnected")
        keys = raw.decode("utf-8", errors="ignore")
        if any(key in keys for key in ("x", "X", "\x03", "\x04")):
            raise InterruptedError("Operator stopped offline replay")
        return keys


class Supervisor:
    def __init__(self, args):
        # Preserve callers which construct the supervisor with a minimal Namespace.
        for name, value in (("controller_mode", "teleop"), ("motion_file", None), ("motion_library", None), ("motion", None), ("offline_motions", None), ("scale_folder", None), ("planner_file", None), ("planner_backend", "motionbricks-tensorrt"), ("simulator", "mujoco"), ("isaac_python", None), ("isaac_asset", None),
                            ("feedback_decoder_recipe", None), ("teleop_source", "pico"), ("pico_smpl_fk", True), ("pico_calibration", None),
                            ("pico_global", "raw" if args.sparse_reference_frame == "relocate" else "kinematic"),
                            ("headless", False), ("lerobot_output", None), ("task", None), ("episode_seconds", 60.)):
            if not hasattr(args, name):
                setattr(args, name, value)
        self.args, self.stopping, self.processes = args, False, {}
        self.offline_terminal = None
        self.retiring_offline = False
        self.offline_sequence = 0
        self.startup_log_offset = 0
        token = uuid.uuid4().hex
        self.logs = ROOT / "reports" / (time.strftime("teleop_%Y%m%d_%H%M%S_")+token[:8])
        self.record = {"schema": "anchor_teleop_session_v1", "root": str(ROOT), "session": token,
                       "boot_id": BOOT_ID, "supervisor": identity(os.getpid()), "mode": args.mode,
                       "interface": args.interface if args.mode == "real" else "lo",
                       "controller_mode": args.controller_mode,
                       "motion_file": str(args.motion_file) if args.motion_file else None,
                       "scale_folder": str(args.scale_folder) if args.scale_folder else None,
                       "offline_scaler_sha256": hashlib.sha256((args.scale_folder / "scaler_v6.json").read_bytes()).hexdigest() if args.scale_folder else None,
                       "planner_file": str(args.planner_file) if args.planner_file else None,
                       "planner_backend": args.planner_backend if args.controller_mode in {"planner", "hybrid"} else None,
                       "error_source": args.error_source,
                       "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                       "obs_config": str(args.obs_config) if args.obs_config else None,
                       "obs_architecture": args.obs_architecture,
                       "reference_frame": args.sparse_reference_frame,
                       "feedback_decoder_recipe": args.feedback_decoder_recipe,
                       "pico_global": args.pico_global if args.controller_mode in {"teleop", "hybrid"} else None,
                       "pico_calibration": args.pico_calibration,
                       "teleop_source": args.teleop_source,
                       "simulator": args.simulator if args.mode != "real" else None,
                       "lerobot_output": str(args.lerobot_output) if args.lerobot_output else None,
                       "children": {}, "controller_session": None, "phase": "STARTING", "logs": str(self.logs)}

    def stage(self, name):
        self.record["phase"] = name
        save_record(self.record)
        print(f"[{name}] Logs: {self.logs}", flush=True)

    def control_event(self, name, **details):
        self.logs.mkdir(parents=True, exist_ok=True)
        event = dict(event=name, time_unix=time.time(), phase=self.record["phase"], **details)
        with (self.logs / "supervisor_events.jsonl").open("a") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")

    def offline_status(self, client):
        """Bounded recovery of status transport; never retry a movement command."""
        from deploy.utils.teleop.control_client import ControlTimeout
        started = None
        attempts = 0
        while True:
            self.check()
            if started is not None and time.monotonic() - started >= OFFLINE_STATUS_GRACE_SECONDS:
                self.control_event("status_unavailable", attempts=attempts,
                                   elapsed_seconds=time.monotonic()-started)
                raise ControlTimeout("Controller status unavailable throughout the offline recovery window")
            try:
                status = owned_status(self.record, client)
            except ControlTimeout as error:
                attempts += 1
                if started is None:
                    started = time.monotonic()
                    self.control_event("status_timeout", detail=str(error))
                    self.offline_terminal.discard()
                    print("[Offline] Status reply delayed; terminal keys locked while reconnecting. X / Ctrl+C stops.", flush=True)
                # Keep STOP responsive and consume, never queue, other keys.
                self.offline_terminal.read()
                continue
            recovered = started is not None
            if recovered:
                self.offline_terminal.discard()
                self.control_event("status_recovered", attempts=attempts,
                                   elapsed_seconds=time.monotonic()-started, state=status["state"])
                print("[Offline] Status connection recovered; queued keys discarded. Use a fresh key press.", flush=True)
            return status, recovered

    def check(self):
        if self.stopping:
            raise InterruptedError("Stop requested")
        for name, process in self.processes.items():
            if process.poll() is not None:
                if name == "offline" and self.retiring_offline:
                    continue  # Its playback permission was revoked before retirement.
                if name == "offline" and self.record["phase"] == "READY_FOR_OFFLINE":
                    # STOP closes REP before controller damping finishes; the source can time out first.
                    controller = self.processes.get("controller")
                    if controller is not None:
                        try:
                            if controller.wait(timeout=STOP_SECONDS) == 0:
                                raise InterruptedError("Controller stopped normally")
                        except subprocess.TimeoutExpired:
                            pass
                if (name == "controller" and self.args.controller_mode in {"planner", "offline", "hybrid"} and
                        self.record["phase"] in {"READY_FOR_PLANNER", "READY_FOR_OFFLINE", "READY_FOR_STAND", "SELECTING_MOTION", "SWITCHING_MOTION", "WAITING_OFFLINE_READY", "READY_FOR_HYBRID"} and process.returncode == 0):
                    raise InterruptedError("Controller stopped normally")
                raise RuntimeError(f"{name} exited ({process.returncode}); see {self.logs / (name+'.log')}")

    def spawn(self, name, argv):
        self.check()
        with (self.logs / (name+".log")).open("wb") as log:
            process = subprocess.Popen(argv, cwd=ROOT,
                                       stdin=None if name == "controller" and not staged_offline(self.args) else subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUNBUFFERED": "1", "ANCHOR_TELEOP_SESSION": self.record["session"],
                                            **({"MUJOCO_GL": "disable"} if name == "simulation" else {})},
                                       start_new_session=True)
        self.processes[name] = process
        info = identity(process.pid)
        if info is None:
            raise RuntimeError(f"{name} exited before its process identity could be recorded")
        self.record["children"][name] = info
        save_record(self.record)

    def show_startup_progress(self):
        path = self.logs / "controller.log"
        if not path.exists():
            return
        with path.open("rb") as stream:
            stream.seek(self.startup_log_offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.startup_log_offset += len(line)
                if line.startswith((b"[Deployment", b"[Feedback")):
                    print(line.decode("utf-8", errors="replace").rstrip(), flush=True)

    def wait_state(self, client, state, timeout):
        from deploy.utils.teleop.control_client import ControlError
        started = time.monotonic()
        deadline = started+timeout
        next_progress = started+10
        while time.monotonic() < deadline:
            self.show_startup_progress()
            now = time.monotonic()
            if now >= next_progress:
                print(f"[Deployment] Waiting for {state}: {now-started:.1f}s elapsed; log: {self.logs / 'controller.log'}", flush=True)
                next_progress = now+10
            self.check()
            process = self.record["children"]["controller"]
            if owns_listener(process, 5559, executable=BINARY):
                try:
                    status = owned_status(self.record, client)
                except ControlError:
                    time.sleep(.1)
                    continue
                if not self.record["controller_session"]:
                    self.record["controller_session"] = status["controller_session"]
                    save_record(self.record)
                if status["state"] == state and (state == "TRACKING" or not status["requested_run"]):
                    return status
                if status["state"] in {"STOPPED", "TRACKING"}:
                    raise RuntimeError(f"Unexpected controller state while preparing: {status['state']}")
            time.sleep(.1)
        raise TimeoutError(f"Controller did not reach {state} within {timeout:g}s; inspect controller.log")

    def wait_offline_stand(self, client, status):
        if status.get("offline_selection_required") is not True:
            raise RuntimeError("Controller lacks staged offline replay support; rebuild deployment code before starting")
        self.offline_terminal.discard()
        self.stage("READY_FOR_STAND")
        print("[Offline] Preparation pose ready. Press S or ] / Unitree R2 to enter policy standing. X / Ctrl+C stops.", flush=True)
        while True:
            self.check()
            status, _ = self.offline_status(client)
            if status["state"] == "STANDING" and not status["requested_run"]:
                return status
            if status["state"] not in {"READY", "PREPARING"}:
                raise RuntimeError(f"Unexpected state before offline standing: {status['state']}")
            keys = self.offline_terminal.read()
            if status["state"] == "READY" and any(key in keys for key in ("s", "S", "]")):
                reply = client.command("prepare", status=status)
                if not reply["accepted"]:
                    print(f"[Offline] Standing request rejected: {reply['reason']}; press again when ready.", flush=True)

    def select_offline_motion(self, client):
        from scripts.offline_library import list_motions, select_motion, verify_motion
        from scripts.replay_motion import load_motion
        if self.args.motion_file is None:
            self.stage("SELECTING_MOTION")
            self.offline_terminal.discard()
            list_motions(self.args.offline_motions, sys.stdout)
            print("Enter a motion ID, then press Enter (X / Ctrl+C to stop): ", end="", flush=True)
            digits = ""
            selected = None
            while selected is None:
                self.check()
                status, recovered = self.offline_status(client)
                if status["state"] != "STANDING" or status["requested_run"] or status.get("offline_armed"):
                    raise RuntimeError("Controller must remain standing with playback locked during selection")
                if recovered:
                    digits = ""
                    print("Enter a motion ID again, then press Enter: ", end="", flush=True)
                for key in self.offline_terminal.read():
                    if key in "\r\n":
                        print(flush=True)
                        try:
                            selected = select_motion(self.args.offline_motions, digits.zfill(2))
                        except ValueError:
                            digits = ""
                            print("Invalid motion ID. Enter a displayed ID, then press Enter: ", end="", flush=True)
                            continue
                        break  # Do not reuse pasted keys as playback commands.
                    elif key in "\x7f\b":
                        if digits:
                            digits = digits[:-1]
                            print("\b \b", end="", flush=True)
                    elif key in "0123456789" and len(digits) < 2:
                        digits += key
                        print(key, end="", flush=True)
            self.args.motion_file = verify_motion(selected)
            print(f"[Offline] Selected {selected.id}: {selected.name}", flush=True)
        load_motion(self.args.motion_file, self.args.scale_folder)
        self.record["motion_file"] = str(self.args.motion_file)
        self.record["motion_sha256"] = hashlib.sha256(self.args.motion_file.read_bytes()).hexdigest()
        self.record.setdefault("offline_selections", []).append({
            "sequence": self.offline_sequence, "motion_file": self.record["motion_file"],
            "sha256": self.record["motion_sha256"], "time_unix": time.time()})
        save_record(self.record)
        print(f"[Offline] Loaded motion: {self.args.motion_file}", flush=True)

    def start_offline_source(self):
        self.spawn("offline", [sys.executable, str(ROOT / "scripts/replay_motion.py"),
                   str(self.args.motion_file), "--control-endpoint", CONTROL,
                   "--zmq-bind-ip", POSE_BIND_IP,
                   "--follow-controller-session", self.record["controller_session"],
                   *(["--scale-folder", str(self.args.scale_folder)] if self.args.scale_folder else [])])
        self.stage("WAITING_OFFLINE_READY")
        deadline = time.monotonic() + 30
        while True:
            self.check()
            log = self.logs / "offline.log"
            if log.exists() and "[Offline] ready;" in log.read_text():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Offline source did not become ready; inspect offline.log")
            if self.offline_terminal is not None:
                self.offline_terminal.read()  # STOP is live; other loading-time keys are discarded.
            else:
                time.sleep(.1)
        with control_client() as client:
            status = self.offline_status(client)[0] if self.offline_terminal is not None else owned_status(self.record, client)
            reply = client.command("arm_offline", status=status)
            if not reply["accepted"]:
                raise RuntimeError(f"Offline playback readiness rejected: {reply['reason']}")
        if self.offline_terminal is not None:
            self.offline_terminal.discard()

    def retire_offline_source(self):
        """Stop only the old publisher, after native disarm; preserve the controller."""
        process = self.processes.get("offline")
        child = self.record["children"].get("offline")
        if process is None or child is None:
            raise RuntimeError("Offline publisher identity is missing")
        self.retiring_offline = True
        try:
            signal_group(self.record, child, signal.SIGINT)
            deadline = time.monotonic() + INTERRUPT_SECONDS
            while group_members(self.record, child, verify=False):
                self.check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("Old offline publisher did not exit; refusing to load another motion")
                self.offline_terminal.read()
            process.wait(timeout=1.)
            self.processes.pop("offline")
            self.record["children"].pop("offline")
            previous_log = self.logs / f"offline_{self.offline_sequence:03}.log"
            if (self.logs / "offline.log").exists():
                (self.logs / "offline.log").rename(previous_log)
            self.control_event("offline_source_retired", sequence=self.offline_sequence,
                               exit_code=process.returncode, log=previous_log.name)
            self.offline_sequence += 1
            save_record(self.record)
        finally:
            self.retiring_offline = False

    def switch_offline_motion(self, client, status):
        if not self.args.offline_motions:
            print("[Offline] N requires a motion library; --motion-file selects a single recording.", flush=True)
            return
        if status.get("offline_reselection_supported") is not True:
            print("[Offline] Rebuild deployment code before using N to switch motions.", flush=True)
            return
        reply = client.command("disarm_offline", status=status)
        if not reply["accepted"]:
            print(f"[Offline] Motion switch rejected: {reply['reason']}; press N again when ready.", flush=True)
            return
        self.stage("SWITCHING_MOTION")
        self.offline_terminal.discard()
        print("[Offline] Ending the current motion; waiting for policy standing before selection.", flush=True)
        self.retire_offline_source()
        deadline = time.monotonic() + 30
        while True:
            status, _ = self.offline_status(client)
            if status["state"] != "STANDING" or status["requested_run"] or status.get("offline_armed") is not False:
                raise RuntimeError("Offline selection lock was lost; refusing to replace the motion")
            if status.get("offline_selection_ready") is True:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Standing preparation did not finish before motion selection")
            self.offline_terminal.read()
        self.args.motion_file = None
        self.select_offline_motion(client)
        self.start_offline_source()
        self.stage("READY_FOR_OFFLINE")
        self.show_offline_controls()

    def show_offline_controls(self):
        print("[Offline] Ready to play. Press A / Unitree R2 to start from frame zero; B / L1 returns to standing. EOF returns to standing. X / Ctrl+C stops.", flush=True)
        if self.offline_terminal is not None and self.args.offline_motions:
            print("[Offline] Press N to return to standing and select another motion in this session.", flush=True)

    def poll_offline_keys(self, client):
        keys = self.offline_terminal.read()
        action = "select" if any(key in keys for key in ("n", "N")) else "pause" if any(key in keys for key in ("b", "B", "o", "O")) else "start" if any(key in keys for key in ("a", "A")) else None
        if action:
            status, recovered = self.offline_status(client)
            if recovered:
                return  # The key which preceded a transport loss is not a new authorization.
            if action == "select":
                self.switch_offline_motion(client, status)
                return
            reply = client.command(action, status=status)
            if not reply["accepted"]:
                print(f"[Offline] {action} rejected: {reply['reason']}; press again when ready.", flush=True)

    def sim_state(self, *, support=None):
        from deploy.utils.mujoco_sim.remote_view import request_state
        members = group_members(self.record, self.record["children"]["simulation"])
        if not any(owns_listener(member, 5560) for member in members):
            raise TimeoutError("Own simulation snapshot server is not ready")
        reply = request_state(VIEW, support, timeout_ms=300, session=self.record.get("simulation_session"))
        session = self.record.get("simulation_session")
        if session and reply["session"] != session:
            raise RuntimeError("Simulation session changed")
        self.record["simulation_session"] = reply["session"]
        return reply

    def release_sim_support(self):
        self.stage("CHECKING_UNSUPPORTED_SIM_STAND")
        first = self.sim_state(support=False)
        if first["support_enabled"]:
            raise RuntimeError("Simulation did not release virtual support")
        initial_time = previous_time = first["sim_time"]
        started = time.monotonic()
        snapshot_pose(first)
        while time.monotonic()-started < 5:
            self.check()
            time.sleep(.1)
            reply = self.sim_state()
            snapshot_pose(reply)
            if reply["support_enabled"] or reply["sim_time"] <= previous_time:
                raise RuntimeError("Simulation support returned or its clock stopped")
            previous_time = reply["sim_time"]
            if time.monotonic()-started >= 2 and previous_time-initial_time >= 2:
                return
        raise TimeoutError("Simulation did not cover two seconds of unsupported standing")

    def run(self):
        self.logs.mkdir(parents=True)
        previous_handlers = {sig: signal.signal(sig, lambda *_: setattr(self, "stopping", True))
                             for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        pose_guard = None
        failed = False
        try:
            self.stage("PREFLIGHT")
            print(f"Feedback error source: {self.args.error_source}", flush=True)
            if staged_offline(self.args):
                self.offline_terminal = OfflineTerminal()
            pose_guard = reserve_port(POSE_PORT)
            for port in (5557, 5559) + (() if self.args.mode == "real" else (5560,)):
                reserve_port(port).close()
            if self.args.controller_mode in {"teleop", "hybrid"}:
                pose_guard.close()
                pose_guard = None
                source_name, source_command, ready_marker = teleop_source_command(self.args)
                self.spawn(source_name, source_command)
                self.stage("WAITING_" + source_name.upper() + "_CHECKS")
                deadline = time.monotonic()+90
                while True:
                    self.check()
                    with (self.logs / (source_name + ".log")).open("rb") as log:
                        log.seek(max(0, os.fstat(log.fileno()).st_size-65536))
                        ready = ready_marker in log.read()
                    if ready:
                        self.check()
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{source_name} did not pass startup checks within 90s; controller has not started; inspect {source_name}.log")
                    time.sleep(.1)
            if self.args.mode != "real":
                if self.args.simulator == "isaacsim":
                    simulation = [sys.executable, str(ROOT / "scripts/isaac_sim_live.py"),
                                  "--isaac-python", str(self.args.isaac_python), "--isaac-asset", str(self.args.isaac_asset),
                                  "--output", str(self.logs / "isaac_runtime")]
                    if self.args.headless:
                        simulation.append("--headless")
                else:
                    simulation = [sys.executable, str(ROOT / "deploy/scripts/run_sim_loop.py"),
                                  "--interface", "sim", "--no-enable-onscreen", "--no-enable-offscreen",
                                  "--remote-view-port", "5560", "--elastic-band-height", "0.85"]
                self.spawn("simulation", simulation)
                started = time.monotonic()
                deadline = started + (180 if self.args.simulator == "isaacsim" else 30)
                next_progress = started + 10
                while True:
                    self.check()
                    if time.monotonic() >= next_progress:
                        print(f"[Simulation] Waiting for {self.args.simulator}: {time.monotonic()-started:.0f}s; log: {self.logs / 'simulation.log'}", flush=True)
                        next_progress += 10
                    try:
                        reply = self.sim_state()
                        if not reply["support_enabled"]:
                            raise RuntimeError("New simulation must begin with virtual support enabled")
                        break
                    except TimeoutError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(.1)
            command = deployment_command(self.args)
            self.spawn("controller", command)
            self.stage("WAITING_CONTROLLER_READY")
            with control_client() as client:
                status = self.wait_state(client, "READY", STARTUP_SECONDS)
                self.check()
                if staged_offline(self.args):
                    self.wait_offline_stand(client, status)
                elif not (self.args.mode == "real" and self.args.controller_mode in {"teleop", "hybrid"}):
                    reply = client.command("prepare", status=status)
                    if not reply["accepted"]:
                        raise RuntimeError(f"Controller preparation rejected: {reply['reason']}")
                    self.stage("PREPARING_POLICY_STAND")
                    self.wait_state(client, "STANDING", 30.)
            if self.args.mode != "real":
                self.release_sim_support()
            if staged_offline(self.args):
                with control_client() as client:
                    self.select_offline_motion(client)
            if pose_guard is not None:
                pose_guard.close()
                pose_guard = None
            if self.args.controller_mode == "offline":
                self.start_offline_source()
            if self.args.lerobot_output:
                self.spawn("collection", [str(ROOT / "run_collection.sh"), str(ROOT / "scripts/record_pico.py"),
                           "--output", str(self.args.lerobot_output), "--task", self.args.task,
                           "--episode-seconds", str(self.args.episode_seconds), "--startup-timeout", "900"])
                self.stage("WAITING_COLLECTION_READY")
                deadline = time.monotonic() + 60
                metadata = self.args.lerobot_output / "meta/data_collection.json"
                while not metadata.is_file():
                    self.check()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Collection did not receive controller configuration; inspect collection.log")
                    time.sleep(.1)
                print(f"[Collection] Ready; live tracking will be recorded to {self.args.lerobot_output}", flush=True)
            self.stage({"planner": "READY_FOR_PLANNER", "offline": "READY_FOR_OFFLINE"}.get(
                self.args.controller_mode, "READY_FOR_STAND" if self.args.mode == "real" else
                "READY_FOR_HYBRID" if self.args.controller_mode == "hybrid" else "READY_FOR_A"))
            if self.args.controller_mode == "hybrid":
                pico = self.args.teleop_source == "pico"
                if self.args.mode == "real":
                    stand = "S / ] or Pico A+B+X+Y" if pico else "S / ]"
                    print(f"Press {stand} to stand. Wait for a steady stance before choosing an input.", flush=True)
                switch = "M or Pico A+X" if pico else "M"
                start = "Enter or Pico left Menu" if pico else "Enter"
                print("The robot holds its stance until you choose an input.\n"
                      f"  {switch}  — start teleoperation or switch modes\n"
                      f"  {start}  — start Planner from the initial stance\n"
                      "O pauses, Enter resumes. X / Ctrl+C stops the session.\n"
                      "Planner keys: W/S forward/back, A/D strafe, comma/period turn and advance, Q/E turn in place.", flush=True)
                if pico:
                    print("Left Menu pauses or resumes. A+B+X+Y stops the session once standing preparation has begun.\n"
                          "Planner: center both sticks first. A+B / X+Y change gait, left stick moves, right stick turns. "
                          "Pause to change devices. Triggers are unassigned.", flush=True)
            elif self.args.controller_mode == "planner":
                print("Enter 启动/暂停 planner；1/2 慢走/行走；W/S 前后，A/D 左右平移，,/. 转向并前进；Q/E 按住原地转向；9/0 选择 0.3/0.4/0.5 m/s（mode 2 为 0.5 m/s）；R 停步；O 暂停；X 停止。方向键需持续输入，500ms 无新输入回 IDLE。宇树 R2 启动慢走模式，L1 回站立；左摇杆移动，右摇杆转向；开始后先回中摇杆。", flush=True)
            elif self.args.controller_mode == "offline":
                self.show_offline_controls()
            elif self.args.teleop_source == "pnl":
                print("PNL 输入已就绪：真机先停在预备姿态；终端 ] 或 S 进入策略站立，确认站稳后 Enter 开始/暂停遥操。宇树 Start 第一次站立、再次按下跟随；O / 宇树 A 暂停回站立；X / Select / Ctrl+C 阻尼退出。", flush=True)
            else:
                print("真机先停在预备姿态：终端 ] 或 S 进入策略站立；站稳后松开右手 A/B，再按 A 跟随；B 回到策略站立。Ctrl+C 或 teleop.py stop 阻尼退出。", flush=True)
            while True:
                self.check()
                if self.offline_terminal is not None:
                    with control_client() as client:
                        self.poll_offline_keys(client)
                else:
                    time.sleep(.2)
        except InterruptedError:
            pass
        except Exception as error:
            failed = True
            self.record["error"] = str(error)
            self.record["error_phase"] = self.record["phase"]
            self.record["error_time_unix"] = time.time()
            print(f"TELEOP ERROR: {error}", file=sys.stderr, flush=True)
        finally:
            if self.offline_terminal is not None:
                try:
                    self.offline_terminal.close()
                except (OSError, termios.error):
                    pass  # A disconnected terminal must not prevent damping cleanup.
            if pose_guard is not None:
                pose_guard.close()
            try:
                with session_lock(".cleanup.lock", wait=True, timeout=90.):
                    shutdown(self.record)
                    collector = self.processes.get("collection")
                    if collector is not None and collector.poll() != 0:
                        raise RuntimeError(f"Collection process exited {collector.returncode}; inspect collection.log")
            except Exception as error:
                failed = True
                self.record.update(phase="STOP_FAILED", error=str(error))
                save_record(self.record)
                print(f"STOP FAILED: {error}", file=sys.stderr, flush=True)
            for sig, previous in previous_handlers.items():
                signal.signal(sig, previous)
        return 1 if failed else 0


def force_stop(record):
    """Operator has disabled hardware: kill only this session, without damping waits."""
    if record["boot_id"] != BOOT_ID:
        raise RuntimeError("Registry belongs to another boot; no process was signaled")
    print("FORCE: use only AFTER hardware emergency stop / actuator disable. SIGKILL provides no damping.", flush=True)
    supervisor = record["supervisor"]
    if same_process(supervisor):
        os.kill(supervisor["pid"], signal.SIGKILL)
    current = load_record()
    if current["session"] != record["session"]:
        raise RuntimeError("A new supervisor session replaced the registry; refusing to stop it")
    recover_unregistered_groups(current)
    for process in current["children"].values():
        signal_group(current, process, signal.SIGKILL)
    deadline = time.monotonic()+2
    while same_process(supervisor) or any(group_members(current, process, verify=False)
                                          for process in current["children"].values()):
        if time.monotonic() >= deadline:
            raise RuntimeError("Own processes remain after SIGKILL; hardware must remain disabled")
        time.sleep(.02)
    # Start claims this same lock, so an old cleanup cannot overwrite a new registry.
    with session_lock(".cleanup.lock", wait=True, timeout=1.):
        latest = load_record()
        if latest["session"] == record["session"]:
            latest["children"] = current["children"]
            latest["phase"] = "FORCE_STOPPED"
            save_record(latest)
    print("本次自有进程已强制结束；此操作不提供阻尼，共享 XRoboToolkit 服务保持运行。", flush=True)
    return 0


def stop(force=False):
    record = load_record()
    if record["boot_id"] != BOOT_ID:
        raise RuntimeError("Registry belongs to another boot; no process was signaled")
    if force:
        return force_stop(record)
    request_stop(record)
    supervisor = record["supervisor"]
    session = record["session"]
    if same_process(supervisor):
        os.kill(supervisor["pid"], signal.SIGTERM)
    def cleanup():
        with session_lock(".cleanup.lock", wait=True, timeout=90.):
            current = load_record()
            if current["session"] != session:
                raise RuntimeError("A new supervisor session replaced the registry; refusing to stop it")
            try:
                shutdown(current)
            except Exception as error:
                current.update(phase="STOP_FAILED", error=str(error))
                save_record(current)
                raise
    try:
        cleanup()
    except TimeoutError:
        raise RuntimeError("Cleanup is stuck. Use hardware emergency stop/actuator disable, then stop --force")
    deadline = time.monotonic()+3
    while same_process(supervisor) and time.monotonic() < deadline:
        time.sleep(.05)
    if same_process(supervisor):
        raise RuntimeError("Children stopped, but supervisor did not exit; inspect status before restarting")
    print("本次控制器、PICO、仿真与监督进程已退出；共享 XRoboToolkit 服务保持运行。", flush=True)
    return 0


def require_idle_session():
    if REGISTRY.exists():
        old = load_record()
        if old["boot_id"] == BOOT_ID:
            recover_unregistered_groups(old)
        if old["boot_id"] == BOOT_ID and (same_process(old["supervisor"]) or
                any(group_members(old, process) for process in old["children"].values())):
            raise RuntimeError("Previous session still has live processes; use status/stop before starting or calibrating")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("start", help="Foreground supervisor; Ctrl+C follows the damping stop path")
    start.add_argument("--validate-only", action="store_true",
                       help="Validate resources, engines and runtime configuration, then exit without starting any session processes")
    start.add_argument("--mode", choices=("real", "sim", "sim-rt"), default="real")
    start.add_argument("--controller-mode", choices=("teleop", "planner", "offline", "hybrid"), default="teleop")
    start.add_argument("--motion-file", type=Path, help="Offline 50 Hz H-prime NPZ (default without a library: Single-Knee Kneel)")
    start.add_argument("--motion-library", type=Path, help="Reviewed offline library; real replay selects after manual standing")
    start.add_argument("--motion", help="Preselect a library motion by ID, English name or slug")
    start.add_argument("--scale-folder", type=Path, help="Offline calibration folder containing scaler_v6.json; remap saved SOMA source")
    start.add_argument("--planner-file", type=Path, help="MotionBricks ONNX with matching targets and locomotion sidecars")
    start.add_argument("--planner-backend", choices=("motionbricks-tensorrt", "motionbricks-onnxruntime"), default="motionbricks-tensorrt")
    start.add_argument("--interface", help="Required real robot interface; simulation always uses lo")
    start.add_argument("--simulator", choices=("mujoco", "isaacsim"), default="mujoco")
    start.add_argument("--isaac-python", default=os.environ.get("ISAAC_SIM_PYTHON"))
    start.add_argument("--isaac-asset", type=Path, default=os.environ.get("ISAAC_G1_ASSET"))
    start.add_argument("--headless", action="store_true", help="Do not open the Isaac window")
    start.add_argument("--lerobot-output", type=Path, help="Collect live feedback policy data into a new LeRobot v2.1 dataset")
    start.add_argument("--task", help="Task label for --lerobot-output")
    start.add_argument("--episode-seconds", type=float, default=60)
    add_policy_arguments(start)
    start.add_argument("--sparse-reference-frame", "--frame", choices=("global", "relocate"),
                       help="Reference frame (default: sim/sim-rt=global, real=relocate); global requires robot root localization")
    start.add_argument("--motion-data", type=Path, help="Reference motion directory passed to deploy.sh")
    start.add_argument("--scaler-config", type=Path,
                       help="Current operator's live calibration (default: config/pico.json; no bundled fallback)")
    start.add_argument("--teleop-source", choices=("pico", "pnl"), default="pico")
    start.add_argument("--udp-port", type=int, default=7012)
    start.add_argument("--source-ip", default="")
    start.add_argument("--facing-direction", choices=("Maya", "Mujoco"), default="Maya")
    start.add_argument("--pico-global", choices=("raw", "kinematic"),
                       help="PICO source translation: relocate defaults to upstream raw; global defaults to kinematic floor placement")
    start.add_argument("--feedback-decoder-recipe", choices=DECODER_RECIPES,
                       help="Diagnostic decoder recipe (default: model identity profile, otherwise V5)")
    calibrate = actions.add_parser("calibrate", help="Capture the current operator's skeleton before any controller startup")
    calibrate.add_argument("--scaler-config", type=Path, help="Destination operator profile (config/pico.json or config/pnl.json)")
    calibrate.add_argument("--teleop-source", choices=("pico", "pnl"), default="pico")
    calibrate.add_argument("--udp-port", type=int, default=7012)
    calibrate.add_argument("--source-ip", default="")
    calibrate.add_argument("--facing-direction", choices=("Maya", "Mujoco"), default="Maya")
    calibrate.add_argument("--pico-skeleton", choices=("smpl-fk", "raw"), default="smpl-fk",
                           help="Upstream default: fixed SMPL-FK; raw calibrates the operator's device bone lengths")
    calibrate.add_argument("--duration", type=float, default=3., help="Seconds to hold still for live capture")
    stop_parser = actions.add_parser("stop", help="STOP/damping, then close only this session's processes")
    stop_parser.add_argument("--force", action="store_true", help="ONLY after hardware emergency stop/actuator disable: kill stuck OWN processes; provides no damping")
    actions.add_parser("status", help="Show registry and verified process liveness")
    args = parser.parse_args(argv)
    try:
        if args.action == "stop":
            return stop(args.force)
        if args.action == "status":
            record = load_record()
            record["supervisor_alive"] = record["boot_id"] == BOOT_ID and same_process(record["supervisor"])
            record["live_processes"] = {name: group_members(record, process) for name, process in record["children"].items()}
            if record.get("controller_session"):
                try:
                    with control_client() as client:
                        record["controller_status"] = owned_status(record, client)
                except Exception as error:
                    record["controller_status_error"] = str(error)
            print(json.dumps(record, indent=2))
            return 0
        if args.action == "calibrate":
            if args.scaler_config is None:
                args.scaler_config = ROOT / "config" / (args.teleop_source + ".json")
            with session_lock(".lock"), session_lock(".cleanup.lock", wait=True):
                require_idle_session()
                if args.teleop_source == "pnl":
                    return subprocess.run([sys.executable, str(ROOT / "deploy/scripts/generate_mocap_scaler_config.py"),
                        "--source", "mocap",
                        "--output", str(args.scaler_config.expanduser().resolve()),
                        "--duration", str(args.duration), "--udp-port", str(args.udp_port),
                        "--source-ip", args.source_ip, "--facing-direction", args.facing_direction], cwd=ROOT).returncode
                from deploy.scripts.generate_pico_scaler_config import main as capture
                return capture(["--source", "live",
                                "--output", str(args.scaler_config.expanduser().resolve()),
                                "--pico-frame", "openxr", "--duration", str(args.duration),
                                "--smpl-fk" if args.pico_skeleton == "smpl-fk" else "--no-smpl-fk"])
        if args.sparse_reference_frame is None:
            args.sparse_reference_frame = "relocate" if args.mode == "real" else "global"
        if args.pico_global is None:
            args.pico_global = "raw" if args.sparse_reference_frame == "relocate" else "kinematic"
        if args.scaler_config is None:
            args.scaler_config = ROOT / "config" / (args.teleop_source + ".json")
        args.scaler_config = args.scaler_config.expanduser().resolve()
        validate_start(args)
        with session_lock(".lock"):
            with session_lock(".cleanup.lock", wait=True):
                require_idle_session()
                if args.validate_only:
                    command = deployment_command(args) + ["--validate-only"]
                    return subprocess.run(command, cwd=ROOT, check=False).returncode
                supervisor = Supervisor(args)
                save_record(supervisor.record)
            return supervisor.run()
    except (Exception, KeyboardInterrupt) as error:
        print(f"TELEOP ERROR: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
