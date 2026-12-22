# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""CPU-only supervisor checks, including real isolated fake processes and Unix signals."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import uuid

from scripts import teleop


FAKE = r'''
import os, signal, sys, time
from pathlib import Path
name, log, ignore, ready = sys.argv[1:]
if name == "controller": time.sleep(float(os.environ.get("ANCHOR_TEST_STARTUP_DELAY", "0")))
if os.environ.get("ANCHOR_TEST_LISTENER_FILE"):
    import socket
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    Path(os.environ["ANCHOR_TEST_LISTENER_FILE"]).write_text(str(listener.getsockname()[1]))
def event(text):
    with open(log, "a") as stream: stream.write(name+":"+text+"\n")
def stop(sig, frame):
    event("SIGINT" if sig == signal.SIGINT else "STOP")
    if ignore == "yes": return
    if name == "controller": event("damping")
    event("exit")
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGUSR1, stop)
if name == "pico": print("[PICO Sparse] checks passed; fake CPU source", flush=True)
Path(ready).touch()
while True: time.sleep(.01)
'''


class TeleopTests(unittest.TestCase):
    def test_validate_only_bypasses_supervisor_and_propagates_failure(self):
        from contextlib import nullcontext
        for returncode in (0, 37):
            with patch.object(teleop, "validate_start"), \
                 patch.object(teleop, "session_lock", side_effect=lambda *a, **k: nullcontext()), \
                 patch.object(teleop, "require_idle_session"), \
                 patch.object(teleop, "Supervisor") as supervisor, \
                 patch.object(teleop, "save_record") as save, \
                 patch.object(teleop.subprocess, "run", return_value=Mock(returncode=returncode)) as run:
                result=teleop.main(["start", "--mode", "real", "--interface", "eth_robot",
                                   "--controller-mode", "offline", "--validate-only"])
                self.assertEqual(result,returncode)
                supervisor.assert_not_called(); save.assert_not_called()
                command=run.call_args.args[0]
                self.assertEqual(command[:4],["bash",str(teleop.ROOT/"deploy/deploy.sh"),"real","eth_robot"])
                self.assertEqual(command[-1],"--validate-only")
                self.assertIn("relocate",command)

    def test_pnl_validate_only_never_constructs_live_supervisor(self):
        from contextlib import nullcontext
        with patch.object(teleop, "validate_start") as validate, \
             patch.object(teleop, "session_lock", side_effect=lambda *a, **k: nullcontext()), \
             patch.object(teleop, "require_idle_session"), \
             patch.object(teleop, "Supervisor") as supervisor, \
             patch.object(teleop, "save_record") as save, \
             patch.object(teleop.subprocess, "run", return_value=Mock(returncode=0)) as run:
            self.assertEqual(teleop.main(["start", "--mode", "real", "--interface", "eth_robot",
                                         "--teleop-source", "pnl", "--validate-only"]), 0)
        args = validate.call_args.args[0]
        self.assertEqual(args.scaler_config, teleop.ROOT / "config/pnl.json")
        name, command, marker = teleop.teleop_source_command(args)
        self.assertEqual(name, "pnl")
        self.assertEqual(command[command.index("--source")+1], "axis")
        self.assertEqual(command[command.index("--zmq-bind-ip") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--facing-direction")+1], "Maya")
        self.assertNotIn("--control-endpoint", command)
        self.assertEqual(marker, b"[PNL Sparse] checks passed;")
        self.assertEqual(run.call_args.args[0][-1], "--validate-only")
        supervisor.assert_not_called(); save.assert_not_called()

    def test_pnl_calibration_without_name_uses_default_profile_and_propagates_result(self):
        from contextlib import nullcontext
        for returncode in (0, 23):
            with patch.object(teleop, "session_lock", side_effect=lambda *a, **k: nullcontext()), \
                 patch.object(teleop, "require_idle_session"), \
                 patch.object(teleop, "Supervisor") as supervisor, \
                 patch.object(teleop.subprocess, "run", return_value=Mock(returncode=returncode)) as run:
                self.assertEqual(teleop.main(["calibrate", "--teleop-source", "pnl"]), returncode)
            command = run.call_args.args[0]
            self.assertNotIn("--operator", command)
            self.assertEqual(command[command.index("--output") + 1], str(teleop.ROOT / "config/pnl.json"))
            self.assertEqual(command[command.index("--source") + 1], "mocap")
            self.assertEqual(command[command.index("--facing-direction") + 1], "Maya")
            supervisor.assert_not_called()

    def test_pnl_source_failure_prevents_controller_start(self):
        supervisor = self.supervisor()
        supervisor.args.teleop_source = "pnl"
        supervisor.args.udp_port, supervisor.args.source_ip, supervisor.args.facing_direction = 7012, "", "Maya"
        spawned = []
        def spawn(name, command):
            spawned.append(name)
        with patch.object(supervisor, "spawn", side_effect=spawn), \
             patch.object(supervisor, "check", side_effect=RuntimeError("PNL source failed")), \
             patch.object(teleop, "reserve_port", return_value=Mock()), \
             patch.object(teleop, "shutdown"), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(supervisor.run(), 1)
        self.assertEqual(spawned, ["pnl"])

    def test_only_managed_pose_port_is_reserved_on_loopback(self):
        for port, address in ((5556, "127.0.0.1"), (5557, "0.0.0.0"), (5559, "0.0.0.0"), (5560, "0.0.0.0")):
            with self.subTest(port=port), patch.object(teleop.socket, "socket") as make_socket:
                guard = teleop.reserve_port(port)
                guard.bind.assert_called_once_with((address, port))
                self.assertIs(guard, make_socket.return_value)

    def test_port_guard_reuses_closed_session_but_rejects_live_listener(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.listen()
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                teleop.reserve_port(port)
            with socket.create_connection(("127.0.0.1", port)) as client:
                accepted, _ = listener.accept()
                accepted.close()
                self.assertEqual(client.recv(1), b"")
        with teleop.reserve_port(port):
            with socket.socket() as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                with self.assertRaises(OSError):
                    other.bind(("0.0.0.0", port))

    def test_offline_exit_during_controller_damping_is_not_a_session_failure(self):
        supervisor = self.supervisor()
        supervisor.args.controller_mode = "offline"
        supervisor.record["phase"] = "READY_FOR_OFFLINE"
        controller = Mock(poll=Mock(return_value=None), wait=Mock(return_value=0))
        supervisor.processes = {"controller": controller, "offline": Mock(poll=Mock(return_value=1), returncode=1)}
        with self.assertRaises(InterruptedError):
            supervisor.check()
        for outcome in (1, subprocess.TimeoutExpired("controller", teleop.STOP_SECONDS)):
            controller.wait.side_effect = outcome if isinstance(outcome, Exception) else None
            controller.wait.return_value = outcome
            with self.assertRaisesRegex(RuntimeError, "offline exited"):
                supervisor.check()

    def test_planner_rollout_rejects_unsupported_speed_before_starting(self):
        from scripts import verify_planner_sim
        for speed in ("nan", "inf", "0.1", "0.2", "0.25", "0.6", "0.9"):
            with self.subTest(speed=speed), patch.object(subprocess, "Popen") as spawn, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    verify_planner_sim.main(["--simulator", "mujoco", "--planner-file", "unused.onnx",
                                             "--output", "unused-output", "--speed", speed])
                spawn.assert_not_called()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.registry = self.directory / "teleop_session.json"
        self.path_patch = patch.object(teleop, "REGISTRY", self.registry)
        self.path_patch.start()
        self.processes = []
        self.record = {"schema": "anchor_teleop_session_v1", "root": str(teleop.ROOT),
                       "session": uuid.uuid4().hex, "boot_id": teleop.BOOT_ID,
                       "supervisor": {"pid": 99999999, "starttime": 1, "pgid": 1, "sid": 1},
                       "controller_session": "native-session", "children": {}, "phase": "READY_FOR_A"}
        self.events = self.directory / "events"

    def tearDown(self):
        if self.registry.exists():
            record = json.loads(self.registry.read_text())
            if record.get("schema") == "anchor_teleop_session_v1":
                for process in record.get("children", {}).values():
                    try:
                        teleop.signal_group(record, process, signal.SIGKILL)
                    except RuntimeError:
                        pass  # Tests deliberately write mismatched identities to prove refusal.
        for process in self.processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)
        self.path_patch.stop()
        self.tmp.cleanup()

    def fake(self, name, *, ignore=False, owned=True, listen=False):
        ready = self.directory / (name+".ready")
        process = subprocess.Popen([sys.executable, "-c", FAKE, name, str(self.events),
                                    "yes" if ignore else "no", str(ready)],
                                   env={**os.environ, "ANCHOR_TELEOP_SESSION": self.record["session"] if owned else "unrelated",
                                        **({"ANCHOR_TEST_LISTENER_FILE": str(self.directory/"port")} if listen else {})},
                                   start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes.append(process)
        deadline = time.monotonic()+3
        while not ready.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                self.fail("Fake process failed to start")
            time.sleep(.01)
        if owned:
            self.record["children"][name] = teleop.identity(process.pid)
        return process

    def test_actual_stop_damps_controller_before_signaling_pico_or_sim(self):
        controller = self.fake("controller")
        self.fake("pico")
        self.fake("offline")
        self.fake("simulation")
        other = self.fake("unrelated", owned=False)
        def stop_request(record):
            with self.events.open("a") as stream:
                stream.write("client:STOP\n")
            os.kill(controller.pid, signal.SIGUSR1)
            return True
        with patch.object(teleop, "request_stop", side_effect=stop_request):
            teleop.shutdown(self.record)
        events = self.events.read_text().splitlines()
        self.assertLess(events.index("client:STOP"), events.index("controller:damping"))
        self.assertLess(events.index("controller:exit"), events.index("pico:SIGINT"))
        self.assertLess(events.index("pico:exit"), events.index("simulation:SIGINT"))
        self.assertLess(events.index("controller:exit"), events.index("offline:SIGINT"))
        self.assertLess(events.index("offline:exit"), events.index("simulation:SIGINT"))
        self.assertIsNone(other.poll())
        self.assertEqual(teleop.load_record()["phase"], "STOPPED")

    def test_actual_sigint_fallback_still_damps_before_other_children(self):
        self.fake("controller")
        self.fake("pico")
        with patch.object(teleop, "request_stop", return_value=False):
            teleop.shutdown(self.record)
        events = self.events.read_text().splitlines()
        self.assertLess(events.index("controller:SIGINT"), events.index("controller:damping"))
        self.assertLess(events.index("controller:exit"), events.index("pico:SIGINT"))

    def run_fake_supervisor_stop(self, force):
        harness = self.directory/"supervisor.py"
        harness.write_text(f'''
import argparse, sys, time
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, {str(teleop.ROOT)!r})
from scripts import teleop
teleop.REGISTRY = Path({str(self.registry)!r})
teleop.reserve_port = lambda port: Mock()
client = Mock(command=lambda *a, **k: {{"accepted": True}})
teleop.control_client = lambda: Mock(__enter__=Mock(return_value=client), __exit__=Mock(return_value=False))
class FakeSupervisor(teleop.Supervisor):
    def spawn(self, name, argv):
        super().spawn(name, [sys.executable, "-c", {FAKE!r}, name, {str(self.events)!r}, {"yes" if force else "no"!r}, {str(self.directory)!r}+"/"+name+".ready"])
    def wait_state(self, client, state, timeout):
        # Mirror real READY: the fake must install its stop handlers first.
        ready = Path({str(self.directory / "controller.ready")!r})
        deadline = time.monotonic() + min(timeout, 3.)
        while not ready.exists():
            if self.processes["controller"].poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Fake controller did not install stop handlers")
            time.sleep(.01)
        self.record["controller_session"] = "fake-native"
        return {{"state": state, "requested_run": False}}
    def check(self):
        super().check()
        if {force!r} and self.record["phase"] == "READY_FOR_STAND" and not hasattr(self, "held"):
            self.held = teleop.session_lock(".cleanup.lock")
            self.held.__enter__()
            Path({str(self.directory/"lock-held")!r}).touch()
args = argparse.Namespace(mode="real", interface="fake-test-only", scaler_config=Path("unused"), error_source="reconstructed", checkpoint=None, obs_config=None, obs_architecture="auto", motion_data=None, sparse_reference_frame="relocate")
supervisor = FakeSupervisor(args)
supervisor.logs = Path({str(self.directory / "logs")!r})
with teleop.session_lock(".lock"):
    raise SystemExit(supervisor.run())
''')
        supervisor = subprocess.Popen([sys.executable, str(harness)], start_new_session=True,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes.append(supervisor)
        deadline = time.monotonic()+5
        while True:
            if (self.registry.exists() and json.loads(self.registry.read_text())["phase"] == "READY_FOR_STAND"
                    and (not force or (self.directory/"lock-held").exists())):
                break
            if supervisor.poll() is not None or time.monotonic() > deadline:
                self.fail("Fake supervisor did not reach READY_FOR_STAND")
            time.sleep(.02)
        started = time.monotonic()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(teleop.stop(force), 0)
        self.assertEqual(supervisor.wait(timeout=3), -signal.SIGKILL if force else 0)
        self.assertEqual(teleop.load_record()["phase"], "FORCE_STOPPED" if force else "STOPPED")
        if force:
            self.assertLess(time.monotonic()-started, 1.5)
            self.assertFalse(self.events.exists())
        else:
            events = self.events.read_text().splitlines()
            self.assertLess(events.index("controller:damping"), events.index("controller:exit"))
            self.assertLess(events.index("controller:exit"), events.index("pico:SIGINT"))

    def test_actual_foreground_supervisor_stops_via_external_stop_command(self):
        with patch.dict(os.environ, {"ANCHOR_TEST_STARTUP_DELAY": "0.5"}):
            self.run_fake_supervisor_stop(force=False)

    def test_actual_force_kills_stuck_own_supervisor_and_children_without_damping_wait(self):
        unrelated = self.fake("training", owned=False)
        self.run_fake_supervisor_stop(force=True)
        self.assertIsNone(unrelated.poll())

    def test_force_recovers_actual_child_created_before_registry_publish(self):
        # This is the Popen-success / save_record interruption window.
        child = self.fake("controller", ignore=True)
        self.record["children"].clear()
        unrelated = self.fake("training", owned=False)
        teleop.save_record(self.record)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(teleop.stop(force=True), 0)
        self.assertEqual(child.wait(timeout=2), -signal.SIGKILL)
        recovered = teleop.load_record()["children"]
        self.assertEqual({p["pid"] for p in recovered.values()}, {child.pid})
        self.assertIsNone(unrelated.poll())

    def test_start_refuses_an_unregistered_child_of_a_dead_supervisor(self):
        child = self.fake("controller", ignore=True)
        self.record["children"].clear()
        teleop.save_record(self.record)
        with patch.object(teleop, "validate_start"), patch.object(teleop, "Supervisor") as supervisor, \
                redirect_stderr(io.StringIO()):
            self.assertEqual(teleop.main(["start", "--mode", "sim"]), 1)
        supervisor.assert_not_called()
        self.assertIsNone(child.poll())

    def test_stuck_controller_default_fails_without_kill_force_only_cleans_owned(self):
        controller = self.fake("controller", ignore=True)
        pico = self.fake("pico")
        unrelated = self.fake("training", owned=False)
        with patch.object(teleop, "request_stop", return_value=False), \
                patch.object(teleop, "INTERRUPT_SECONDS", .1):
            with self.assertRaisesRegex(RuntimeError, "hardware emergency stop"):
                teleop.shutdown(self.record)
            self.assertIsNone(controller.poll())
            self.assertIsNone(pico.poll())
            teleop.save_record(self.record)
            with redirect_stdout(io.StringIO()):
                teleop.stop(force=True)
        self.assertEqual(controller.wait(timeout=2), -signal.SIGKILL)
        self.assertEqual(pico.wait(timeout=2), -signal.SIGKILL)
        self.assertIsNone(unrelated.poll())

    def test_actual_pid_reuse_marker_and_boot_guards_refuse_even_force(self):
        process = self.fake("controller", ignore=True)
        for bad in ("starttime", "session", "boot_id"):
            record = copy.deepcopy(self.record)
            if bad == "starttime":
                record["children"]["controller"]["starttime"] += 1
            else:
                record[bad] = "wrong"
            teleop.save_record(record)
            with self.subTest(bad=bad), self.assertRaises(RuntimeError), redirect_stdout(io.StringIO()), \
                    patch.object(teleop, "request_stop") as request:
                teleop.stop(force=True)
            request.assert_not_called()
            self.assertIsNone(process.poll())

    def test_foreign_control_session_never_receives_stop(self):
        self.record["children"]["controller"] = {"pid": 123}
        client = Mock()
        client.status.return_value = {"controller_session": "unrelated", "state": "READY"}
        manager = Mock()
        manager.__enter__ = Mock(return_value=client)
        manager.__exit__ = Mock(return_value=False)
        with patch.object(teleop, "owns_listener", return_value=True), \
                patch.object(teleop, "control_client", return_value=manager), redirect_stdout(io.StringIO()):
            self.assertFalse(teleop.request_stop(self.record))
        client.command.assert_not_called()
        with patch.object(teleop, "owns_listener", return_value=False):
            with self.assertRaises(RuntimeError):
                teleop.owned_status(self.record, client)
        self.assertEqual(client.status.call_count, 1)

    def test_actual_listener_inode_and_executable_must_belong_to_child(self):
        controller = self.fake("controller", listen=True)
        other = self.fake("other", owned=False)
        process = self.record["children"]["controller"]
        port = int((self.directory/"port").read_text())
        self.assertTrue(teleop.owns_listener(process, port, executable=Path(sys.executable)))
        self.assertFalse(teleop.owns_listener(process, port, executable=teleop.BINARY))
        self.assertFalse(teleop.owns_listener(teleop.identity(other.pid), port))
        self.assertIsNone(controller.poll())

    def test_stop_does_not_cross_into_a_replacement_registry_session(self):
        replacement = dict(self.record, session="new")
        for force in (False, True):
            with patch.object(teleop, "load_record", side_effect=[self.record, replacement]), \
                    patch.object(teleop, "request_stop", return_value=False), \
                    patch.object(teleop, "same_process", return_value=False), \
                    patch.object(teleop, "shutdown") as shutdown, \
                    patch.object(teleop, "signal_group") as signals, redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "new supervisor session"):
                    teleop.stop(force)
            shutdown.assert_not_called()
            signals.assert_not_called()

    def test_second_start_cannot_acquire_an_active_session_lock(self):
        with teleop.session_lock(".lock"), patch.object(teleop, "validate_start"), \
                patch.object(teleop, "Supervisor") as supervisor, redirect_stderr(io.StringIO()):
            self.assertEqual(teleop.main(["start", "--mode", "sim"]), 1)
        supervisor.assert_not_called()

    def test_start_cannot_publish_registry_while_old_cleanup_holds_lock(self):
        teleop.save_record(self.record)
        before = self.registry.read_bytes()
        with teleop.session_lock(".cleanup.lock"), patch.object(teleop, "validate_start"), \
                patch.object(teleop, "Supervisor") as supervisor, \
                patch.object(teleop.time, "monotonic", side_effect=range(0, 100, 20)), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(teleop.main(["start", "--mode", "sim"]), 1)
        supervisor.assert_not_called()
        self.assertEqual(self.registry.read_bytes(), before)

    def test_real_loopback_and_sim_robot_interfaces_are_rejected_before_launch(self):
        for args in (["start"], ["start", "--interface", "lo"],
                     ["start", "--mode", "sim", "--interface", "eth0"]):
            with self.subTest(args=args), patch.object(teleop, "Supervisor") as supervisor, redirect_stderr(io.StringIO()):
                self.assertEqual(teleop.main(args), 1)
                supervisor.assert_not_called()

    def test_missing_calibration_fails_before_controller_launch(self):
        mapper = Mock()
        mapper.HumanToHPrimeMapper.from_json.side_effect = FileNotFoundError("profile absent")
        with patch.dict("sys.modules", {"deploy.utils.teleop.sparse_human": mapper}), \
                patch.object(teleop, "Supervisor") as supervisor, redirect_stderr(io.StringIO()) as output:
            self.assertEqual(teleop.main(["start", "--mode", "sim", "--scaler-config", str(self.directory/"absent.json")]), 1)
        self.assertIn("Calibrate before starting", output.getvalue())
        supervisor.assert_not_called()

    def test_hybrid_offline_acceptance_needs_resources_but_not_operator_calibration(self):
        args = self.supervisor(mode="sim").args
        args.interface = None
        args.controller_mode = "hybrid"
        args.validate_only = True
        args.planner_file = self.directory / "planner.onnx"
        for suffix in ("", ".targets.npy", ".locomotion.json", ".tuning.json"):
            Path(str(args.planner_file)+suffix).write_text("{}")
        mapper = Mock()
        mapper.HumanToHPrimeMapper.from_json.side_effect = FileNotFoundError("profile absent")
        with patch.dict("sys.modules", {"deploy.utils.teleop.sparse_human": mapper}):
            teleop.validate_start(args)
            mapper.HumanToHPrimeMapper.from_json.assert_not_called()
            args.validate_only = False
            with self.assertRaisesRegex(ValueError, "Calibrate before starting"):
                teleop.validate_start(args)
            args.validate_only = True
            args.planner_file.unlink()
            with self.assertRaisesRegex(ValueError, "Missing planner resource"):
                teleop.validate_start(args)

    def test_profile_selection_preserves_local_and_explicit_overrides(self):
        config = self.directory / "config"
        config.mkdir()
        bundled, local = config / "pico_smpl_fk.json", config / "pico.json"
        bundled.write_text("bundled profile")
        def selected(extra=()):
            with patch.object(teleop, "ROOT", self.directory), \
                    patch.object(teleop, "validate_start", side_effect=ValueError("stop before launching")) as validate, \
                    patch.object(teleop, "Supervisor") as supervisor, redirect_stderr(io.StringIO()):
                self.assertEqual(teleop.main(["start", "--mode", "sim", *extra]), 1)
                supervisor.assert_not_called()
                return validate.call_args.args[0].scaler_config
        self.assertEqual(selected(), local, "a missing operator profile must not fall back to the bundled skeleton")
        local.write_text("operator override, even if invalid")
        self.assertEqual(selected(), local)
        missing = config / "explicit-missing.json"
        self.assertEqual(selected(["--scaler-config", str(missing)]), missing)
        self.assertEqual(local.read_text(), "operator override, even if invalid")
        local.unlink()
        local.symlink_to(missing)
        self.assertEqual(selected(), missing, "a broken local override must fail validation, not silently fall back")

    def test_bundled_profile_matches_current_smpl_fk_geometry(self):
        from deploy.utils.teleop.sparse_human import HumanToHPrimeMapper
        from deploy.utils.teleop.pico_smpl_fk import smpl_rest_offsets_pico
        from deploy.utils.teleop.pico_body import validate_pico_profile_against_config
        mapper = HumanToHPrimeMapper.from_json(teleop.ROOT / "config/pico_smpl_fk.json")
        metadata = mapper.config["source_skeleton"]
        self.assertEqual(metadata["schema"], "pico_smpl_24_v1")
        self.assertEqual(metadata["pico_frame"], "openxr")
        self.assertIs(metadata["smpl_fk"], True)
        report = validate_pico_profile_against_config(smpl_rest_offsets_pico(), mapper.config)
        self.assertTrue(report["ok"], report)

    def operator_profile(self, *, smpl_fk=True):
        config = json.loads((teleop.ROOT / "config/pico_smpl_fk.json").read_text())
        config["source_skeleton"].update(operator="operator-test", capture_source="live",
                                         calibrated_at="2026-11-13T00:00:00+00:00", smpl_fk=smpl_fk)
        path = self.directory / "operator.json"
        path.write_text(json.dumps(config))
        return path

    def test_operator_profile_requires_capture_and_complete_skeleton_before_launch(self):
        args = self.supervisor(mode="sim").args
        args.interface = None
        args.scaler_config = self.operator_profile(smpl_fk=False)
        valid = json.loads(args.scaler_config.read_text())
        teleop.validate_start(args)
        self.assertIs(args.pico_smpl_fk, False)
        self.assertEqual(args.pico_calibration["operator"], "operator-test")  # Existing profiles remain valid.
        valid["source_skeleton"].pop("operator")
        args.scaler_config.write_text(json.dumps(valid))
        teleop.validate_start(args)
        self.assertNotIn("operator", args.pico_calibration)
        for key, value in (("config_version", "v5"), ("retarget_version", "v5"), ("scale_mode", "pelvis_relative")):
            invalid = copy.deepcopy(valid)
            invalid[key] = value
            args.scaler_config.write_text(json.dumps(invalid))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "human scale/SOMA v6"):
                teleop.validate_start(args)
        for key, value in (("calibrated_at", None), ("capture_source", "synthetic"), ("sample_count", 1),
                           ("fingerprint_sha256", ""), ("nonroot_bone_lengths_m", [1.]*23),
                           ("nonroot_local_offsets_m", []), ("smpl_fk", None)):
            invalid = copy.deepcopy(valid)
            invalid["source_skeleton"][key] = value
            args.scaler_config.write_text(json.dumps(invalid))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Calibrate before starting"):
                teleop.validate_start(args)

    def test_manual_calibration_captures_operator_and_selects_matching_live_mode(self):
        import numpy as np
        from deploy.scripts import generate_pico_scaler_config as generator
        from deploy.scripts.human_scaled_zmq_streamer import _pico_startup_checks
        from deploy.utils.teleop.pico_body_source import synthetic_body_pose
        from deploy.utils.teleop.pico_smpl_fk import smpl_fk_frames
        from deploy.utils.teleop.sparse_human import HumanToHPrimeMapper
        pose = synthetic_body_pose(0., motion=False)
        positions, quaternions = (np.repeat(pose[None, :, :3], 8, axis=0),
                                  np.repeat(pose[None, :, 3:], 8, axis=0))
        path = self.directory / "captured.json"
        for mode in ("smpl-fk", "raw"):
            source = Mock()
            with patch.object(generator, "build_source", return_value=source), \
                    patch.object(generator, "_collect", return_value=(positions, quaternions)), \
                    patch.object(teleop, "Supervisor") as supervisor, redirect_stdout(io.StringIO()):
                self.assertEqual(teleop.main(["calibrate", "--pico-skeleton", mode,
                                             "--scaler-config", str(path)]), 0)
            supervisor.assert_not_called()
            source.start.assert_called_once()
            source.stop.assert_called_once()
            args = self.supervisor(mode="sim").args
            args.interface, args.scaler_config = None, path
            teleop.validate_start(args)
            self.assertNotIn("operator", args.pico_calibration)
            self.assertTrue(args.pico_calibration["calibrated_at"])
            self.assertEqual(args.pico_calibration["capture_source"], "live")
            self.assertEqual(args.pico_calibration["sample_count"], 8)
            self.assertEqual(args.pico_smpl_fk, mode == "smpl-fk")
            live_positions = smpl_fk_frames(positions, quaternions) if args.pico_smpl_fk else positions
            checks = argparse.Namespace(skip_skeleton_profile_check=False, world_yaw_deg=None,
                                        no_align_yaw=False, pico_frame="openxr")
            mapper = HumanToHPrimeMapper.from_json(path)
            with redirect_stdout(io.StringIO()):
                self.assertTrue(np.isfinite(_pico_startup_checks(live_positions, quaternions, checks, mapper)))
                with self.assertRaisesRegex(RuntimeError, "does not match the scaler profile"):
                    _pico_startup_checks(live_positions * 1.2, quaternions, checks, mapper)
        self.fake("controller")
        teleop.save_record(self.record)
        with patch.object(generator, "main") as capture, redirect_stderr(io.StringIO()):
            self.assertEqual(teleop.main(["calibrate"]), 1)
        capture.assert_not_called()

    def test_cli_feedback_source_defaults_and_override(self):
        for options, expected in (([], None), (["--error-source", "reference"], "reference")):
            with patch.object(teleop, "validate_start", side_effect=ValueError("stop before launch")) as validate, \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(teleop.main(["start", "--mode", "sim", *options]), 1)
            self.assertEqual(validate.call_args.args[0].error_source, expected)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            teleop.main(["start", "--mode", "sim", "--error-source", "invalid"])

    def test_cli_reference_frame_defaults_choices_and_alias(self):
        for mode in ("sim", "sim-rt", "real"):
            for options, expected in (([], "relocate" if mode == "real" else "global"),
                                      (["--frame", "global"], "global"),
                                      (["--sparse-reference-frame", "relocate"], "relocate")):
                with self.subTest(mode=mode, options=options), \
                        patch.object(teleop, "validate_start", side_effect=ValueError("stop before launch")) as validate, \
                        redirect_stderr(io.StringIO()):
                    self.assertEqual(teleop.main(["start", "--mode", mode, *options]), 1)
                self.assertEqual(validate.call_args.args[0].sparse_reference_frame, expected)
                self.assertEqual(validate.call_args.args[0].pico_global, "raw" if expected == "relocate" else "kinematic")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            teleop.main(["start", "--frame", "invalid"])

    def supervisor(self, mode="real", error_source="reconstructed", frame="relocate"):
        args = argparse.Namespace(mode=mode, interface="eth0", scaler_config=self.directory/"pico.json", error_source=error_source,
                                  checkpoint=None, obs_config=None, obs_architecture="auto", motion_data=None,
                                  sparse_reference_frame=frame)
        supervisor = teleop.Supervisor(args)
        supervisor.logs = self.directory / "logs"
        return supervisor

    def test_preparation_and_pico_checks_precede_ready_for_a(self):
        supervisor = self.supervisor(error_source="reference", frame="global")
        self.assertEqual(supervisor.record["reference_frame"], "global")
        supervisor.args.checkpoint = Path("/models/custom/model_step_059000")
        supervisor.args.obs_config = Path("/models/custom/observation_config.yaml")
        supervisor.args.obs_architecture = "feedback"
        supervisor.args.pico_smpl_fk = False
        supervisor.args.pico_global = "raw"
        supervisor.args.feedback_decoder_recipe = teleop.DECODER_RECIPES[1]
        self.assertEqual(supervisor.record["error_source"], "reference")
        steps = []
        def spawn(name, argv):
            steps.append(name)
            if name == "controller":
                self.assertEqual(argv[argv.index("--error-source")+1], "reference")
                self.assertEqual(argv[-2:], ["--feedback-decoder-recipe", teleop.DECODER_RECIPES[1]])
                self.assertEqual(argv[argv.index("--checkpoint")+1], str(supervisor.args.checkpoint))
                self.assertEqual(argv[argv.index("--obs-config")+1], str(supervisor.args.obs_config))
                self.assertEqual(argv[argv.index("--obs-architecture")+1], "feedback")
                self.assertEqual(argv[argv.index("--sparse-reference-frame")+1], "global")
            if name == "pico":
                self.assertIn("--no-smpl-fk", argv)
                self.assertEqual(argv[argv.index("--zmq-bind-ip") + 1], "127.0.0.1")
                self.assertNotIn("--smpl-fk", argv)
                self.assertNotIn("--kinematic-global", argv)
                self.assertEqual(argv[argv.index("--scaler-config")+1], str(supervisor.args.scaler_config))
                (supervisor.logs/"pico.log").write_text("[PICO Sparse] checks passed; building five-frame live windows\n")
            supervisor.processes[name] = Mock(poll=lambda: None)
        def wait_state(client, state, timeout):
            steps.append(state)
            return {"state": state, "requested_run": False}
        def check():
            if supervisor.record["phase"] == "READY_FOR_STAND":
                raise InterruptedError()
        client = Mock()
        client.command.side_effect = lambda action, **kw: steps.append(action.upper()) or {"accepted": True}
        manager = Mock(__enter__=Mock(return_value=client), __exit__=Mock(return_value=False))
        with patch.object(supervisor, "spawn", side_effect=spawn), \
                patch.object(supervisor, "wait_state", side_effect=wait_state), \
                patch.object(supervisor, "check", side_effect=check), \
                patch.object(teleop, "control_client", return_value=manager), \
                patch.object(teleop, "reserve_port", return_value=Mock()), \
                patch.object(teleop, "shutdown") as shutdown, redirect_stdout(io.StringIO()):
            self.assertEqual(supervisor.run(), 0)
        self.assertEqual(steps, ["pico", "controller", "READY"])
        client.command.assert_not_called()
        shutdown.assert_called_once()

    def test_hybrid_simulation_waits_for_standing_before_releasing_support(self):
        for source in ("pico", "pnl"):
            with self.subTest(source=source):
                supervisor = self.supervisor(mode="sim")
                supervisor.logs = self.directory / source
                args = supervisor.args
                args.controller_mode, args.teleop_source = "hybrid", source
                args.planner_file = self.directory / "planner.onnx"
                args.udp_port, args.source_ip, args.facing_direction = 7012, "127.0.0.1", "+X"
                steps = []

                def spawn(name, argv):
                    if name == source:
                        self.assertEqual(argv[argv.index("--zmq-bind-ip") + 1], "127.0.0.1")
                        (supervisor.logs / (name + ".log")).write_bytes(teleop.teleop_source_command(args)[2])

                def check():
                    if supervisor.record["phase"] == "READY_FOR_HYBRID":
                        raise InterruptedError()

                client = Mock()
                client.command.side_effect = lambda action, **kw: steps.append(action) or {"accepted": True}
                manager = Mock(__enter__=Mock(return_value=client), __exit__=Mock(return_value=False))
                with patch.object(supervisor, "spawn", side_effect=spawn), \
                        patch.object(supervisor, "wait_state", side_effect=lambda client, state, timeout: steps.append(state) or {}), \
                        patch.object(supervisor, "sim_state", return_value={"support_enabled": True}), \
                        patch.object(supervisor, "release_sim_support", side_effect=lambda: steps.append("release")), \
                        patch.object(supervisor, "check", side_effect=check), \
                        patch.object(teleop, "control_client", return_value=manager), \
                        patch.object(teleop, "reserve_port", return_value=Mock()), \
                        patch.object(teleop, "shutdown"), redirect_stdout(io.StringIO()):
                    self.assertEqual(supervisor.run(), 0)
                self.assertEqual(steps, ["READY", "prepare", "STANDING", "release"])

    def test_planner_prepares_both_simulators_without_starting_pico(self):
        for simulator in ("mujoco", "isaacsim"):
            supervisor = self.supervisor(mode="sim")
            supervisor.logs = self.directory / simulator
            supervisor.args.controller_mode = "planner"
            supervisor.args.simulator = simulator
            supervisor.args.planner_file = self.directory / "planner.onnx"
            calls = []
            def check():
                if supervisor.record["phase"] == "READY_FOR_PLANNER":
                    raise InterruptedError()
            client = Mock(command=lambda *a, **kw: {"accepted": True})
            manager = Mock(__enter__=Mock(return_value=client), __exit__=Mock(return_value=False))
            with patch.object(supervisor, "spawn", side_effect=lambda name, argv: calls.append((name, argv))), \
                    patch.object(supervisor, "wait_state", return_value={"requested_run": False}), \
                    patch.object(supervisor, "sim_state", return_value={"support_enabled": True}), \
                    patch.object(supervisor, "release_sim_support") as release, \
                    patch.object(supervisor, "check", side_effect=check), \
                    patch.object(teleop, "control_client", return_value=manager), \
                    patch.object(teleop, "reserve_port", return_value=Mock()), \
                    patch.object(teleop, "shutdown"), redirect_stdout(io.StringIO()):
                self.assertEqual(supervisor.run(), 0)
            self.assertEqual([name for name, _ in calls], ["simulation", "controller"])
            self.assertIn("--planner-file", calls[-1][1])
            release.assert_called_once()

    def test_planner_validation_requires_resources_but_not_pico_calibration(self):
        args = self.supervisor(mode="sim").args
        args.interface = None
        args.controller_mode = "planner"
        args.planner_file = self.directory / "planner.onnx"
        for suffix in ("", ".targets.npy", ".locomotion.json", ".tuning.json"):
            Path(str(args.planner_file) + suffix).write_text("{}")
        self.assertFalse(args.scaler_config.exists())
        teleop.validate_start(args)
        Path(str(args.planner_file) + ".targets.npy").unlink()
        with self.assertRaisesRegex(ValueError, "Missing planner resource"):
            teleop.validate_start(args)
        args.mode = "real"
        with self.assertRaisesRegex(ValueError, "Missing planner resource"):
            teleop.validate_start(args)
        Path(str(args.planner_file) + ".targets.npy").touch()
        args.interface = "robot-test-interface"
        with patch.object(teleop.socket, "if_nameindex", return_value=[(7, args.interface)]):
            teleop.validate_start(args)

    def test_planner_hold_rejects_incompatible_frames_before_launch(self):
        args = self.supervisor(mode="sim", error_source="reference").args
        args.interface, args.controller_mode = None, "planner"
        args.planner_file = self.directory / "planner.onnx"
        for suffix in ("", ".targets.npy", ".locomotion.json", ".tuning.json"):
            Path(str(args.planner_file) + suffix).write_text("{}")
        Path(str(args.planner_file) + ".tuning.json").write_text('{"idle_stand_hold": true}')
        for frame, feedback in (("global", "reference"), ("relocate", "reconstructed")):
            args.sparse_reference_frame, args.error_source = frame, feedback
            policy = dict(checkpoint=Path("model"), config=Path("obs.yaml"),
                          architecture="feedback", error_source=feedback)
            with patch.object(teleop, "resolve_policy", return_value=policy):
                with self.assertRaisesRegex(ValueError, "reference \+ relocate"):
                    teleop.validate_start(args)

    def test_offline_validates_motion_before_launch_and_needs_no_pico(self):
        import numpy as np
        args = self.supervisor(mode="sim").args
        args.interface, args.controller_mode = None, "offline"
        args.motion_file = self.directory / "motion.npz"
        np.savez(args.motion_file, fps=50., position=np.zeros((3, 5, 3)),
                 quaternion=np.tile([1., 0, 0, 0], (3, 5, 1)))
        self.assertFalse(args.scaler_config.exists())
        policy = dict(checkpoint=Path("model"), config=Path("obs.yaml"), architecture="feedback", error_source="reconstructed")
        with patch.object(teleop, "resolve_policy", return_value=policy), patch.object(teleop.sys.stdin, "isatty", return_value=True):
            teleop.validate_start(args)
            args.mode, args.interface = "real", "robot-test-interface"
            with patch.object(teleop.socket, "if_nameindex", return_value=[(7, args.interface)]), patch.object(teleop.sys.stdin, "isatty", return_value=True):
                teleop.validate_start(args)
        args.motion_file.write_bytes(b"invalid motion")
        with self.assertRaises(ValueError):
            teleop.validate_start(args)
        args.controller_mode = "teleop"
        with self.assertRaisesRegex(ValueError, "requires --controller-mode offline"):
            teleop.validate_start(args)

    def test_mujoco_offline_defers_menu_and_requires_terminal(self):
        args = self.supervisor(mode="sim").args
        args.interface, args.controller_mode = None, "offline"
        args.simulator = "mujoco"
        args.motion_library = teleop.ROOT / "data/offline/anchor_1_release_v0"
        args.motion_file = None
        args.motion = None
        policy = dict(checkpoint=Path("model"), config=Path("obs.yaml"), architecture="feedback", error_source="reference")
        with patch.object(teleop, "resolve_policy", return_value=policy), \
                patch.object(teleop.sys.stdin, "isatty", return_value=True), patch("builtins.input") as prompt:
            teleop.validate_start(args)
        prompt.assert_not_called()
        self.assertIsNone(args.motion_file)
        with patch.object(teleop.sys.stdin, "isatty", return_value=False):
            with self.assertRaisesRegex(ValueError, "requires a terminal"):
                teleop.validate_start(args)
        args.validate_only = True
        with patch.object(teleop, "resolve_policy", return_value=policy), \
                patch.object(teleop.sys.stdin, "isatty", return_value=True), \
                patch("builtins.input", return_value="04") as prompt, redirect_stderr(io.StringIO()):
            teleop.validate_start(args)
        prompt.assert_called_once()
        self.assertEqual(args.motion_file.parent.name, "04_squat")

    def test_isaac_offline_keeps_prelaunch_selection_without_manual_stand_gate(self):
        args = self.supervisor(mode="sim").args
        args.interface, args.controller_mode, args.simulator = None, "offline", "isaacsim"
        args.isaac_python = Path(sys.executable)
        args.isaac_asset = self.directory / "robot.urdf"
        args.isaac_asset.touch()
        args.motion_library = teleop.ROOT / "data/offline/anchor_1_release_v0"
        args.motion_file, args.motion = None, None
        policy = dict(checkpoint=Path("model"), config=Path("obs.yaml"), architecture="feedback", error_source="reference")
        with patch.object(teleop, "resolve_policy", return_value=policy), \
                patch.object(teleop.sys.stdin, "isatty", return_value=True), \
                patch("builtins.input", return_value="04") as prompt, redirect_stderr(io.StringIO()):
            teleop.validate_start(args)
        prompt.assert_called_once()
        self.assertEqual(args.motion_file.parent.name, "04_squat")
        self.assertFalse(teleop.staged_offline(args))

    def test_offline_source_starts_only_after_standing_and_binds_own_session(self):
        for mode in ("sim", "real"):
            supervisor = self.supervisor(mode=mode)
            supervisor.logs = self.directory / mode
            supervisor.args.controller_mode = "offline"
            supervisor.args.motion_file = self.directory / "selected.npz"
            supervisor.args.scale_folder = self.directory / "selected_scale" if mode == "sim" else None
            supervisor.record["controller_session"] = "own-session"
            calls = []
            def spawn(name, argv):
                calls.append((name, argv))
                if name == "offline":
                    self.assertEqual(calls[-2][0], "SELECTING_MOTION")
                    self.assertIn(str(supervisor.args.motion_file), argv)
                    self.assertEqual(argv[argv.index("--zmq-bind-ip") + 1], "127.0.0.1")
                    i = argv.index("--follow-controller-session")
                    self.assertEqual(argv[i+1], "own-session")
                    if supervisor.args.scale_folder:
                        self.assertEqual(argv[-2:], ["--scale-folder", str(supervisor.args.scale_folder)])
                    else:
                        self.assertNotIn("--scale-folder", argv)
                    (supervisor.logs / "offline.log").write_text("[Offline] ready;\n")
            def check():
                if supervisor.record["phase"] == "READY_FOR_OFFLINE":
                    raise InterruptedError()
            client = Mock(command=Mock(return_value={"accepted": True}))
            manager = Mock(__enter__=Mock(return_value=client), __exit__=Mock(return_value=False))
            with patch.object(supervisor, "spawn", side_effect=spawn), \
                    patch.object(supervisor, "wait_state", side_effect=lambda client, state, timeout: calls.append((state, [])) or {}), \
                    patch.object(supervisor, "wait_offline_stand", side_effect=lambda *a: calls.append(("STANDING", []))), \
                    patch.object(supervisor, "select_offline_motion", side_effect=lambda *a: calls.append(("SELECTING_MOTION", []))), \
                    patch.object(teleop, "OfflineTerminal"), \
                    patch.object(teleop, "owned_status", return_value={"state": "STANDING", "requested_run": False}), \
                    patch.object(supervisor, "sim_state", return_value={"support_enabled": True}), \
                    patch.object(supervisor, "release_sim_support", side_effect=lambda: calls.append(("UNSUPPORTED_STANDING", []))), \
                    patch.object(supervisor, "check", side_effect=check), \
                    patch.object(teleop, "control_client", return_value=manager), \
                    patch.object(teleop, "reserve_port", return_value=Mock()), \
                    patch.object(teleop, "shutdown"), redirect_stdout(io.StringIO()):
                self.assertEqual(supervisor.run(), 0)
            names = [name for name, _ in calls]
            self.assertNotIn("pico", names)
            self.assertLess(names.index("STANDING"), names.index("SELECTING_MOTION"))
            if mode == "sim":
                self.assertLess(names.index("STANDING"), names.index("UNSUPPORTED_STANDING"))
                self.assertLess(names.index("UNSUPPORTED_STANDING"), names.index("SELECTING_MOTION"))
            self.assertNotIn("prepare", [call.args[0] for call in client.command.call_args_list])
            command = next(argv for name, argv in calls if name == "controller")
            self.assertEqual(command[-2:], ["--controller-mode", "offline"])

    def test_real_offline_waits_for_manual_stand_before_menu(self):
        supervisor = self.supervisor()
        supervisor.offline_terminal = Mock(read=Mock(side_effect=["", "A", "S", ""]))
        ready = {"state": "READY", "requested_run": False, "offline_selection_required": True}
        preparing = {**ready, "state": "PREPARING", "requested_run": True}
        standing = {**ready, "state": "STANDING"}
        client = Mock(command=Mock(return_value={"accepted": True}))
        with patch.object(teleop, "owned_status", side_effect=[ready, ready, ready, preparing, standing]), \
                patch.object(supervisor, "check"), redirect_stdout(io.StringIO()):
            self.assertEqual(supervisor.wait_offline_stand(client, ready), standing)
        client.command.assert_called_once_with("prepare", status=ready)
        self.assertEqual(supervisor.record["phase"], "READY_FOR_STAND")
        with self.assertRaisesRegex(RuntimeError, "rebuild"):
            supervisor.wait_offline_stand(client, {"state": "READY"})

    def test_offline_menu_enter_selects_only_and_drops_pasted_start(self):
        import hashlib
        import numpy as np
        from scripts.offline_library import Motion
        supervisor = self.supervisor()
        file = self.directory / "selected.npz"
        np.savez(file, fps=50., position=np.zeros((3, 5, 3)), quaternion=np.tile([1., 0, 0, 0], (3, 5, 1)))
        supervisor.args.offline_motions = [Motion("09", "Squat", "squat", file, 3, 50, hashlib.sha256(file.read_bytes()).hexdigest())]
        supervisor.offline_terminal = Mock(read=Mock(side_effect=["99\n", "09\nA"]))
        client = Mock()
        standing = {"state": "STANDING", "requested_run": False, "offline_armed": False}
        with patch.object(teleop, "owned_status", return_value=standing), patch.object(supervisor, "check"), redirect_stdout(io.StringIO()) as output:
            supervisor.select_offline_motion(client)
        self.assertEqual(supervisor.args.motion_file, file)
        self.assertIn("Invalid motion ID", output.getvalue())
        self.assertEqual(supervisor.record["motion_file"], str(file))
        client.command.assert_not_called()
        supervisor.offline_terminal.read.return_value = "\n"
        supervisor.offline_terminal.read.side_effect = None
        supervisor.poll_offline_keys(client)
        client.command.assert_not_called()

    def test_offline_menu_rejects_controller_change_and_keyboard_pause_wins(self):
        supervisor = self.supervisor()
        supervisor.args.offline_motions = []
        supervisor.offline_terminal = Mock(read=Mock(return_value="AB"))
        client = Mock(command=Mock(return_value={"accepted": True}))
        with patch.object(teleop, "owned_status", return_value={"state": "TRACKING", "requested_run": True}), \
                patch.object(supervisor, "check"), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "remain standing"):
                supervisor.select_offline_motion(client)
            supervisor.poll_offline_keys(client)
        self.assertEqual(client.command.call_args.args[0], "pause")

    def test_offline_terminal_uses_separate_input_and_restores_terminal(self):
        import pty
        import termios
        master, slave = pty.openpty()
        try:
            with os.fdopen(os.dup(slave), "r") as stream, patch.object(teleop.sys, "stdin", stream):
                before = termios.tcgetattr(slave)
                terminal = teleop.OfflineTerminal()
                try:
                    os.write(master, b"09\n")
                    self.assertEqual(terminal.read(), "09\n")
                    os.write(master, b"X")
                    with self.assertRaises(InterruptedError):
                        terminal.read()
                finally:
                    terminal.close()
                self.assertEqual(termios.tcgetattr(slave), before)
        finally:
            os.close(master)
            os.close(slave)

    def test_offline_switch_disarms_retires_settles_selects_then_rearms_without_start(self):
        supervisor = self.supervisor()
        supervisor.args.offline_motions = [Mock()]
        supervisor.args.motion_file = self.directory/"old.npz"
        supervisor.offline_terminal = Mock(read=Mock(return_value="A"))
        tracking = {"state": "TRACKING", "requested_run": True, "offline_reselection_supported": True}
        settling = {"state": "STANDING", "requested_run": False, "offline_armed": False, "offline_selection_ready": False}
        ready = {**settling, "offline_selection_ready": True}
        order = []
        client = Mock(command=Mock(side_effect=lambda action, **kw: order.append(action) or {"accepted": True}))
        def select(c):
            self.assertIsNone(supervisor.args.motion_file)
            self.assertIs(c, client)
            order.append("select")
            supervisor.args.motion_file = self.directory/"new.npz"
        with patch.object(supervisor, "retire_offline_source", side_effect=lambda: order.append("retire")), \
                patch.object(supervisor, "offline_status", side_effect=[(settling, False), (ready, False)]), \
                patch.object(supervisor, "select_offline_motion", side_effect=select), \
                patch.object(supervisor, "start_offline_source", side_effect=lambda: order.append("new_source")), \
                redirect_stdout(io.StringIO()):
            supervisor.switch_offline_motion(client, tracking)
        self.assertEqual(order, ["disarm_offline", "retire", "select", "new_source"])
        self.assertEqual(supervisor.record["phase"], "READY_FOR_OFFLINE")
        client.command.assert_called_once_with("disarm_offline", status=tracking)
        supervisor.offline_terminal.read.assert_called_once()

    def test_offline_switch_key_wins_over_start_and_rejection_keeps_existing_source(self):
        supervisor = self.supervisor()
        supervisor.args.offline_motions = [Mock()]
        supervisor.offline_terminal = Mock(read=Mock(return_value="NA"))
        status = {"state": "STANDING", "offline_reselection_supported": True}
        client = Mock(command=Mock(return_value={"accepted": False, "reason": "stale_revision"}))
        with patch.object(supervisor, "offline_status", return_value=(status, False)), \
                patch.object(supervisor, "retire_offline_source") as retire, \
                patch.object(supervisor, "start_offline_source") as start, redirect_stdout(io.StringIO()):
            supervisor.poll_offline_keys(client)
            retire.assert_not_called(); start.assert_not_called()
        client.command.assert_called_once_with("disarm_offline", status=status)

    def test_offline_retirement_signals_only_publisher_and_archives_log(self):
        controller, source = self.fake("controller"), self.fake("offline")
        supervisor = self.supervisor()
        supervisor.record = self.record
        supervisor.processes = {"controller": controller, "offline": source}
        supervisor.logs.mkdir()
        (supervisor.logs/"offline.log").write_text("previous recording log")
        supervisor.offline_terminal = Mock(read=Mock(side_effect=lambda: time.sleep(.01)))
        supervisor.retire_offline_source()
        self.assertIsNone(controller.poll())
        self.assertEqual(source.returncode, 0)
        self.assertNotIn("offline", supervisor.processes)
        self.assertNotIn("offline", supervisor.record["children"])
        self.assertEqual((supervisor.logs/"offline_000.log").read_text(), "previous recording log")
        self.assertEqual(supervisor.offline_sequence, 1)
        self.assertNotIn("controller:SIGINT", self.events.read_text())

    def test_offline_retirement_timeout_does_not_spawn_replacement_or_kill_controller(self):
        controller, source = self.fake("controller"), self.fake("offline", ignore=True)
        supervisor = self.supervisor()
        supervisor.record = self.record
        supervisor.processes = {"controller": controller, "offline": source}
        supervisor.offline_terminal = Mock(read=Mock(side_effect=lambda: time.sleep(.01)))
        with patch.object(teleop, "INTERRUPT_SECONDS", .1):
            with self.assertRaisesRegex(TimeoutError, "refusing to load another"):
                supervisor.retire_offline_source()
        self.assertIsNone(controller.poll()); self.assertIsNone(source.poll())
        self.assertIn("offline", supervisor.record["children"])
        self.assertFalse(supervisor.retiring_offline)

    def test_offline_menu_recovers_delayed_real_status_without_movement_commands(self):
        import hashlib
        import numpy as np
        from test_control_client import FakeController
        from deploy.utils.teleop.control_client import ControlClient
        from scripts.offline_library import Motion
        supervisor = self.supervisor()
        file = self.directory / "selected.npz"
        np.savez(file, fps=50., position=np.zeros((3, 5, 3)), quaternion=np.tile([1., 0, 0, 0], (3, 5, 1)))
        supervisor.args.offline_motions = [Motion("09", "Squat", "squat", file, 3, 50, hashlib.sha256(file.read_bytes()).hexdigest())]
        supervisor.offline_terminal = Mock(read=Mock(return_value="09\nA"))
        server = FakeController()
        try:
            server.state = "STANDING"
            server.delay_once("status", .65)  # Longer than both old status and STOP-query deadlines.
            supervisor.record["controller_session"] = server.session
            supervisor.record["children"]["controller"] = {"pid": 999999999, "pgid": 999999999, "sid": 999999999, "starttime": 1}
            with ControlClient(server.endpoint, timeout_ms=200) as client, \
                    patch.object(teleop, "owns_listener", return_value=True), \
                    patch.object(supervisor, "check"), redirect_stdout(io.StringIO()):
                supervisor.select_offline_motion(client)
            self.assertEqual(supervisor.args.motion_file, file)
            self.assertEqual(server.action_names(), [])
            events = [json.loads(line) for line in (supervisor.logs/"supervisor_events.jsonl").read_text().splitlines()]
            self.assertEqual([event["event"] for event in events], ["status_timeout", "status_recovered"])
            self.assertEqual(events[-1]["phase"], "SELECTING_MOTION")
            self.assertGreaterEqual(supervisor.offline_terminal.discard.call_count, 3)
        finally:
            server.close()

    def test_offline_status_permanent_loss_is_bounded_and_stop_remains_responsive(self):
        from deploy.utils.teleop.control_client import ControlTimeout
        supervisor = self.supervisor()
        supervisor.offline_terminal = Mock(read=Mock(side_effect=lambda: time.sleep(.01)))
        client = Mock()
        with patch.object(teleop, "owned_status", side_effect=ControlTimeout("delayed")), \
                patch.object(supervisor, "check"), patch.object(teleop, "OFFLINE_STATUS_GRACE_SECONDS", .15), \
                redirect_stdout(io.StringIO()):
            started = time.monotonic()
            with self.assertRaisesRegex(ControlTimeout, "recovery window"):
                supervisor.offline_status(client)
            self.assertLess(time.monotonic()-started, .7)
            supervisor.offline_terminal.read.side_effect = InterruptedError("operator STOP")
            with self.assertRaises(InterruptedError):
                supervisor.offline_status(client)
        client.command.assert_not_called()
        events = [json.loads(line)["event"] for line in (supervisor.logs/"supervisor_events.jsonl").read_text().splitlines()]
        self.assertIn("status_unavailable", events)

    def test_offline_recovery_drops_start_key_and_requires_fresh_press(self):
        from deploy.utils.teleop.control_client import ControlTimeout
        supervisor = self.supervisor()
        supervisor.offline_terminal = Mock(read=Mock(side_effect=["A", "09\nA", "A"]))
        standing = {"state": "STANDING", "requested_run": False, "offline_armed": True}
        client = Mock(command=Mock(return_value={"accepted": True}))
        with patch.object(teleop, "owned_status", side_effect=[ControlTimeout("delayed"), standing, standing]), \
                patch.object(supervisor, "check"), redirect_stdout(io.StringIO()):
            supervisor.poll_offline_keys(client)
            client.command.assert_not_called()
            supervisor.poll_offline_keys(client)
        client.command.assert_called_once_with("start", status=standing)

    def test_offline_recovery_does_not_hide_invalid_or_foreign_status(self):
        from deploy.utils.teleop.control_client import ControlTimeout, ControlError
        for failure in (RuntimeError("Controller session changed"), ControlError("Invalid reply")):
            supervisor = self.supervisor()
            supervisor.offline_terminal = Mock(read=Mock(return_value=""))
            client = Mock()
            with patch.object(teleop, "owned_status", side_effect=[ControlTimeout("delayed"), failure]), \
                    patch.object(supervisor, "check"), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(type(failure), str(failure)):
                    supervisor.offline_status(client)
            client.command.assert_not_called()

    def test_startup_progress_is_forwarded_once_and_waits_for_complete_lines(self):
        supervisor = self.supervisor()
        supervisor.logs.mkdir()
        log = supervisor.logs / "controller.log"
        log.write_bytes(b"unrelated native log\n[Feedback validation] START hashing\n[Deployment] partial")
        with redirect_stdout(io.StringIO()) as output:
            supervisor.show_startup_progress()
            supervisor.show_startup_progress()
            with log.open("ab") as stream:
                stream.write(b" line\n")
            supervisor.show_startup_progress()
        self.assertEqual(output.getvalue(), "[Feedback validation] START hashing\n[Deployment] partial line\n")

    def test_isaac_uses_production_controls_and_starts_collector_after_pico_checks(self):
        supervisor = self.supervisor(mode="sim", frame="global")
        supervisor.args.simulator = "isaacsim"
        supervisor.args.isaac_python = "/isaac/python.sh"
        supervisor.args.isaac_asset = "/assets/g1.usd"
        supervisor.args.headless = True
        supervisor.args.lerobot_output = self.directory / "dataset"
        supervisor.args.task = "live Pico test"
        calls = {}

        def spawn(name, argv):
            calls[name] = argv
            if name == "pico":
                (supervisor.logs / "pico.log").write_text("[PICO Sparse] checks passed;\n")
            if name == "collection":
                metadata = supervisor.args.lerobot_output / "meta/data_collection.json"
                metadata.parent.mkdir(parents=True)
                metadata.write_text("{}")

        def check():
            if supervisor.record["phase"] == "READY_FOR_A":
                raise InterruptedError()

        manager = Mock(__enter__=Mock(return_value=Mock(command=lambda *a, **k: {"accepted": True})),
                       __exit__=Mock(return_value=False))
        with patch.object(supervisor, "spawn", side_effect=spawn), \
                patch.object(supervisor, "check", side_effect=check), \
                patch.object(supervisor, "sim_state", return_value={"support_enabled": True}), \
                patch.object(supervisor, "release_sim_support") as release, \
                patch.object(supervisor, "wait_state", return_value={}), \
                patch.object(teleop, "control_client", return_value=manager), \
                patch.object(teleop, "reserve_port", return_value=Mock()), \
                patch.object(teleop, "shutdown"), redirect_stdout(io.StringIO()):
            self.assertEqual(supervisor.run(), 0)
        self.assertEqual(list(calls), ["pico", "simulation", "controller", "collection"])
        self.assertIn("--smpl-fk", calls["pico"])
        self.assertIn("--kinematic-global", calls["pico"])
        self.assertNotIn("--no-smpl-fk", calls["pico"])
        self.assertIn(str(teleop.ROOT / "scripts/isaac_sim_live.py"), calls["simulation"])
        self.assertIn("--headless", calls["simulation"])
        self.assertIn("/isaac/python.sh", calls["simulation"])
        self.assertEqual(calls["controller"][2], "sim")
        self.assertEqual(calls["controller"][calls["controller"].index("--simulation-backend")+1], "isaacsim")
        self.assertIn("live Pico test", calls["collection"])
        release.assert_called_once()

    def test_isaac_cannot_launch_real_hardware_or_without_its_environment(self):
        for options in (["--simulator", "isaacsim", "--mode", "real"],
                        ["--simulator", "isaacsim", "--mode", "sim", "--isaac-python", "", "--isaac-asset", "/missing.usd"]):
            with self.subTest(options=options), patch.object(teleop, "Supervisor") as supervisor, \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(teleop.main(["start", *options]), 1)
                supervisor.assert_not_called()

    def test_isaac_keeps_virtual_environment_interpreter_symlink(self):
        args = self.supervisor(mode="sim").args
        args.interface = None
        args.simulator = "isaacsim"
        args.isaac_python = self.directory / "isaac-python"
        args.isaac_python.symlink_to(sys.executable)
        args.isaac_asset = self.directory / "robot.usda"
        args.isaac_asset.write_text("asset path validation fixture")
        args.scaler_config = self.operator_profile()
        teleop.validate_start(args)
        self.assertEqual(args.isaac_python, self.directory / "isaac-python")
        self.assertTrue(args.isaac_python.is_symlink())

    def test_shutdown_reports_collection_failure_after_closing_other_children(self):
        self.record["lerobot_output"] = str(self.directory / "dataset")
        self.fake("collection")
        self.fake("simulation")
        with self.assertRaisesRegex(RuntimeError, "collection did not pass"):
            teleop.shutdown(self.record)
        self.assertTrue(all(process.poll() == 0 for process in self.processes))

    def test_pico_failure_after_spawn_never_claims_ready_and_cleans_children(self):
        supervisor = self.supervisor()
        def spawn(name, argv):
            supervisor.processes[name] = Mock(poll=lambda: 1 if name == "pico" else None, returncode=1)
        manager = Mock(__enter__=Mock(return_value=Mock(command=lambda *a, **k: {"accepted": True})),
                       __exit__=Mock(return_value=False))
        with patch.object(supervisor, "spawn", side_effect=spawn), \
                patch.object(supervisor, "wait_state", return_value={}), \
                patch.object(teleop, "control_client", return_value=manager), \
                patch.object(teleop, "reserve_port", return_value=Mock()), \
                patch.object(teleop, "shutdown") as shutdown, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(supervisor.run(), 1)
        self.assertNotEqual(supervisor.record["phase"], "READY_FOR_A")
        self.assertNotIn("controller", supervisor.processes)
        shutdown.assert_called_once()

    def test_support_release_requires_finite_upright_two_second_motion(self):
        for fault in (None, "low", "tilt", "nan", "stopped", "supported"):
            with self.subTest(fault=fault):
                supervisor = self.supervisor("sim")
                now = [0.]
                samples = []
                def snapshot(**kwargs):
                    qpos = [0., 0., .78, 1., 0., 0., 0.]
                    if fault == "low": qpos[2] = .4
                    if fault == "tilt": qpos[3:7] = [.5, .5, .5, .5]
                    if fault == "nan": qpos[2] = float("nan")
                    samples.append(kwargs)
                    return {"qpos": qpos, "qvel": [0.]*6, "sim_time": 0. if fault == "stopped" else now[0],
                            "support_enabled": fault == "supported"}
                with patch.object(supervisor, "sim_state", side_effect=snapshot), \
                        patch.object(teleop.time, "monotonic", side_effect=lambda: now[0]), \
                        patch.object(teleop.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0]+seconds)), \
                        redirect_stdout(io.StringIO()):
                    if fault is None:
                        supervisor.release_sim_support()
                        self.assertGreaterEqual(now[0], 2.)
                    else:
                        with self.assertRaises(RuntimeError): supervisor.release_sim_support()
                self.assertEqual(samples[0], {"support": False})


if __name__ == "__main__":
    unittest.main()
