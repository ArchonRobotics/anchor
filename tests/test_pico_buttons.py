# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Pico button edges and independent threads with FakeSDK and local FakeREP."""
import time
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deploy.utils.teleop.pico_body_source import LivePicoSource, PicoButtonController, PicoButtonEdges
from deploy.utils.teleop.pico_body_source import ensure_robotics_service_running, _robotics_service_pid
from deploy.scripts.human_scaled_zmq_streamer import _pico_pose_publication_allowed
from test_control_client import FakeController


class FakeSDK:
    def __init__(self):
        self.a = self.b = False
        self.error = False
        self.packet_live = self.body_live = True
        self.stamp = 1

    def get_A_button(self):
        if self.error:
            raise RuntimeError("SDK disconnected")
        return self.a

    def get_B_button(self):
        return self.b

    def get_time_stamp_ns(self):
        if self.packet_live:
            self.stamp += 1
        return self.stamp


class FakeSource(LivePicoSource):
    def __init__(self):
        super().__init__(start_robotics_service=False, read_triggers=False)
        self._xrt = FakeSDK()

    def latest(self):
        return SimpleNamespace(received_monotonic=time.monotonic() if self._xrt.body_live else 0.)


def wait_for(predicate, timeout=2.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Timed out waiting for the independent control thread")


class ButtonEdgeTests(unittest.TestCase):
    def test_source_exit_disarms_buttons_before_waiting_for_body(self):
        source = LivePicoSource(start_robotics_service=False)
        stopped = []
        source._buttons = SimpleNamespace(stop=lambda: stopped.append("buttons"))
        source._thread = SimpleNamespace(join=lambda timeout: stopped.append("body"),
                                         is_alive=lambda: False)
        source._xrt = SimpleNamespace(close=lambda: stopped.append("sdk"))
        source.stop()
        self.assertEqual(stopped, ["buttons", "body", "sdk"])
        source.stop()
        self.assertEqual(stopped.count("sdk"), 1, "SDK deinitialization must happen exactly once")

    def test_sdk_remains_open_until_body_reader_has_stopped(self):
        source = LivePicoSource(start_robotics_service=False)
        closed = []
        source._xrt = SimpleNamespace(close=lambda: closed.append(True))
        source._thread = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
        with self.assertRaisesRegex(RuntimeError, "body thread did not finish"):
            source.stop()
        self.assertEqual(closed, [], "closing underneath an SDK getter would race teardown")
        source._thread.is_alive = lambda: False
        source.stop()
        self.assertEqual(closed, [True])

    def test_calibration_closes_sdk_when_body_startup_fails(self):
        from deploy.scripts import generate_pico_scaler_config as calibration
        events = []
        def fail_body_wait():
            raise RuntimeError("body startup failed")
        sdk = SimpleNamespace(init=lambda: events.append("init"),
                              close=lambda: events.append("close"),
                              is_body_data_available=fail_body_wait)
        source = LivePicoSource(start_robotics_service=False)
        with patch.dict("sys.modules", {"xrobotoolkit_sdk": sdk}), \
             patch.object(calibration, "build_source", return_value=source), \
             patch("sys.argv", ["generate_pico_scaler_config.py", "--output", "/unused/profile.json"]):
            with self.assertRaisesRegex(RuntimeError, "body startup failed"):
                calibration.main()
        self.assertEqual(events, ["init", "close"])
        source.stop()
        self.assertEqual(events, ["init", "close"])

    def test_hand_sdk_owner_closes_on_exit_and_failed_socket_start(self):
        from deploy.utils.teleop.pico_hand import PicoHandPublisher
        for failure in (None, "init", "bind"):
            with self.subTest(failure=failure):
                events = []
                def event(name):
                    events.append(name)
                    if name == failure:
                        raise RuntimeError(name + " failed")
                sdk = SimpleNamespace(init=lambda: event("init"), close=lambda: event("close"))
                sock = SimpleNamespace(setsockopt=lambda *args: None,
                                       bind=lambda *args: event("bind"),
                                       close=lambda: event("socket close"))
                ctx = SimpleNamespace(socket=lambda *args: sock, term=lambda: event("context close"))
                fake_zmq = SimpleNamespace(Context=lambda: ctx, PUB=1, LINGER=2)
                publisher = PicoHandPublisher(sdk=sdk)
                publisher.stop_event.set()
                with patch.dict("sys.modules", {"zmq": fake_zmq}):
                    publisher._run()
                publisher.stop()
                if failure == "init":
                    self.assertEqual(events, ["init"], "do not deinitialize a failed init")
                else:
                    self.assertEqual(events, ["init", "bind", "socket close", "context close", "close"])
                self.assertEqual(publisher.error is not None, failure is not None)

    def test_release_long_press_priority_and_readiness(self):
        edges = PicoButtonEdges()
        self.assertIsNone(edges.update(True, False, can_start=True), "initially held A cannot start")
        edges.update(False, False, can_start=True)
        self.assertEqual(edges.update(True, False, can_start=True), "start")
        for _ in range(20):
            self.assertIsNone(edges.update(True, False, can_start=True))
        edges.update(False, False, can_start=True)
        self.assertEqual(edges.update(True, True, can_start=True), "pause")
        self.assertIsNone(edges.update(True, False, can_start=True), "releasing B cannot re-arm held A")
        edges.update(False, False, can_start=False)
        self.assertIsNone(edges.update(True, False, can_start=False))
        self.assertIsNone(edges.update(True, False, can_start=True), "readiness cannot revive an old press")
        edges.update(False, False, valid=False)
        self.assertIsNone(edges.update(True, False, can_start=True))


class ServiceStartupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = self.root / "runService.sh"
        self.script.write_text("exit 0\n")
        self.binary = self.root / "RoboticsServiceProcess"
        self.binary.write_text("fake service executable\n")
        self.binary.chmod(0o755)

    def test_exact_executable_identity_and_existing_service_reuse(self):
        unrelated = self.root / "other" / self.binary.name
        unrelated.parent.mkdir()
        unrelated.write_text("unrelated process with same name")
        entries = []
        for pid, target in (("101", unrelated), ("102", self.binary)):
            entry = self.root / pid / "exe"
            entry.parent.mkdir()
            entry.symlink_to(target)
            entries.append(entry)
        with patch.object(Path, "glob", return_value=entries[:1]):
            self.assertIsNone(_robotics_service_pid(self.binary))
        with patch.object(Path, "glob", return_value=entries), \
             patch("deploy.utils.teleop.pico_body_source.subprocess.Popen") as launch:
            self.assertEqual(ensure_robotics_service_running(str(self.script)), 102)
            launch.assert_not_called()

    def test_launch_waits_for_expected_process_and_isolates_shared_service(self):
        with patch("deploy.utils.teleop.pico_body_source._robotics_service_pid", side_effect=[None, None, 42]), \
             patch("deploy.utils.teleop.pico_body_source.subprocess.Popen") as launch, \
             patch("deploy.utils.teleop.pico_body_source.time.sleep"), \
             patch.dict("os.environ", {"HTTPS_PROXY": "http://invalid-proxy", "PICO_TEST": "kept",
                                       "ANCHOR_TELEOP_SESSION": "producer-session"}):
            launch.return_value.poll.return_value = 0
            self.assertEqual(ensure_robotics_service_running(str(self.script)), 42)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], ["bash", str(self.script)])
            self.assertNotIn("HTTPS_PROXY", launch.call_args.kwargs["env"])
            self.assertNotIn("ANCHOR_TELEOP_SESSION", launch.call_args.kwargs["env"])
            self.assertEqual(launch.call_args.kwargs["env"]["PICO_TEST"], "kept")
            self.assertTrue(launch.call_args.kwargs["start_new_session"])

    def test_inaccessible_service_candidate_blocks_duplicate_start(self):
        entry = self.root / "103" / "exe"
        entry.parent.mkdir()
        comm = entry.parent / "comm"
        original_resolve = Path.resolve
        def resolve(path, *args, **kwargs):
            if path == entry:
                raise PermissionError("another user's executable")
            return original_resolve(path, *args, **kwargs)
        with patch.object(Path, "glob", return_value=[entry]), \
             patch.object(Path, "resolve", autospec=True, side_effect=resolve), \
             patch("deploy.utils.teleop.pico_body_source.subprocess.Popen") as launch:
            comm.write_text("unrelated\n")
            self.assertIsNone(_robotics_service_pid(self.binary))
            comm.write_text(self.binary.name[:15] + "\n")
            with self.assertRaisesRegex(RuntimeError, "pid=103.*permission denied"):
                ensure_robotics_service_running(str(self.script))
            launch.assert_not_called()

    def test_missing_failed_and_nonstarting_service_are_rejected(self):
        with patch("deploy.utils.teleop.pico_body_source.subprocess.Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                ensure_robotics_service_running(str(self.root / "missing.sh"))
            launch.assert_not_called()
        for exit_code in (1, 0):
            with self.subTest(exit_code=exit_code), \
                 patch("deploy.utils.teleop.pico_body_source._robotics_service_pid", return_value=None), \
                 patch("deploy.utils.teleop.pico_body_source.subprocess.Popen") as launch:
                launch.return_value.poll.return_value = exit_code
                with self.assertRaisesRegex(RuntimeError, "did not start"):
                    ensure_robotics_service_running(str(self.script), timeout_s=0)

    def test_live_source_ensures_service_before_sdk_initialization(self):
        events = []
        def fake_init():
            events.append("sdk")
            raise RuntimeError("stop before device access")
        source = LivePicoSource()
        sdk = SimpleNamespace(init=fake_init, close=lambda: events.append("unexpected close"))
        with patch.dict("sys.modules", {"xrobotoolkit_sdk": sdk}), \
             patch("deploy.utils.teleop.pico_body_source.ensure_robotics_service_running",
                   side_effect=lambda path: events.append("service")):
            with self.assertRaisesRegex(RuntimeError, "stop before device access"):
                source.start()
            source.stop()
        self.assertEqual(events, ["service", "sdk"])


class ButtonThreadTests(unittest.TestCase):
    def setUp(self):
        self.server = FakeController()
        self.source = FakeSource()
        self.messages = []
        self.buttons = PicoButtonController(self.source, self.server.endpoint,
                                            timeout_ms=50, report=self.messages.append)

    def tearDown(self):
        self.buttons.stop()
        self.server.close()

    def start(self, *, ready=True):
        self.buttons.set_ready(ready)
        self.buttons.start()
        wait_for(lambda: bool(self.server.requests))
        time.sleep(.08)

    def release(self):
        self.source._xrt.a = self.source._xrt.b = False
        time.sleep(.08)

    def press_a(self, expected_starts):
        self.source._xrt.a = True
        wait_for(lambda: self.server.action_names().count("start") == expected_starts)

    def publish_if_allowed(self, sent):
        if _pico_pose_publication_allowed(self.buttons, body_ready=self.source._xrt.body_live):
            sent.append(self.source.latest())

    def test_initial_hold_long_press_simultaneous_and_no_triggers(self):
        self.source._xrt.a = True
        self.start()
        self.assertEqual(self.source._controller_inputs(), (0., 0., 0., 0.))
        self.assertEqual(self.server.action_names(), [])
        self.release()
        self.press_a(1)
        time.sleep(.25)
        self.assertEqual(self.server.action_names(), ["start"])
        self.release()
        self.source._xrt.a = self.source._xrt.b = True
        wait_for(lambda: self.server.action_names() == ["start", "pause"])
        time.sleep(.1)
        self.assertEqual(self.server.action_names(), ["start", "pause"])

    def test_body_stall_and_calibration_do_not_block_pause(self):
        self.start()
        self.press_a(1)
        self.source._xrt.body_live = False
        self.buttons.set_ready(False)
        wait_for(lambda: self.server.action_names() == ["start", "pause"])
        self.release()
        self.source._xrt.b = True
        wait_for(lambda: self.server.action_names() == ["start", "pause", "pause"])
        time.sleep(.1)
        self.assertEqual(self.server.action_names().count("pause"), 2, "held B sends one manual pause")
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.release()
        self.source._xrt.a = True
        time.sleep(.1)
        self.source._xrt.body_live = True
        self.buttons.set_ready(True)
        time.sleep(.1)
        self.assertEqual(self.server.action_names(), ["start", "pause", "pause"])
        self.release()
        self.press_a(2)

    def test_sdk_error_and_packet_reconnect_require_new_press(self):
        self.start()
        self.source._xrt.error = True
        time.sleep(.08)
        self.source._xrt.a = True
        self.source._xrt.error = False
        self.buttons.set_ready(True)
        time.sleep(.1)
        self.assertEqual(self.server.action_names(), [])
        self.release()
        self.press_a(1)
        self.source._xrt.packet_live = False
        time.sleep(.35)
        wait_for(lambda: self.server.action_names() == ["start", "pause"])
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.source._xrt.packet_live = True
        time.sleep(.1)
        self.assertEqual(self.server.action_names(), ["start", "pause"])
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.release()
        self.press_a(2)
        wait_for(lambda: self.buttons.pose_publication_allowed)
        self.source._xrt.error = True
        wait_for(lambda: self.server.action_names().count("pause") == 2)
        self.source._xrt.error = False
        self.buttons.set_ready(True)
        time.sleep(.1)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.release()
        self.press_a(3)

    def test_controller_restart_and_timeout_do_not_replay_start(self):
        self.start()
        self.press_a(1)
        wait_for(lambda: self.buttons.pose_publication_allowed)
        self.server.restart()
        time.sleep(.35)
        self.assertEqual(self.server.action_names(), ["start"])
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertNotIn("pause", self.server.action_names(), "a new session must not be automatically paused")
        self.release()
        self.press_a(2)
        self.release()
        self.server.delay_once("status", .15)
        wait_for(lambda: any("no START is queued" in message for message in self.messages))
        self.source._xrt.a = True
        wait_for(lambda: self.server.action_names().count("pause") == 1)
        self.assertEqual(self.server.action_names().count("start"), 2)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.release()
        self.press_a(3)

    def test_pose_gate_keeps_body_readiness_independent_and_nonlive_unchanged(self):
        self.start(ready=False)
        sent = []
        self.publish_if_allowed(sent)
        self.assertEqual(sent, [], "healthy control without A must not publish poses")
        self.assertTrue(self.buttons._body_ready(), "validation can finish while the publication gate is closed")
        self.assertTrue(_pico_pose_publication_allowed(None, body_ready=False), "nonlive input has no button gate")
        self.release()
        self.press_a(1)
        wait_for(lambda: self.buttons.pose_publication_allowed)
        self.publish_if_allowed(sent)
        self.assertEqual(len(sent), 1)

    def test_short_and_long_control_loss_stop_pose_until_pause_ack_and_new_a(self):
        self.start()
        self.press_a(1)
        wait_for(lambda: self.buttons.pose_publication_allowed)
        sent = []
        starts = 1
        for pauses, outage in enumerate((.15, .7), start=1):
            with self.subTest(outage=outage):
                self.publish_if_allowed(sent)
                count = len(sent)
                self.server.delay_once("status", outage)
                wait_for(lambda: not self.buttons.control_available)
                self.publish_if_allowed(sent)
                self.assertEqual(len(sent), count, "control outage must close the actual sender gate")
                self.assertTrue(self.buttons._body_ready(), "body remains live during control-only loss")
                wait_for(lambda: self.server.action_names().count("pause") == pauses)
                wait_for(lambda: self.buttons.control_available)
                self.publish_if_allowed(sent)
                self.assertEqual(len(sent), count, "connection recovery must not reopen pose publication")
                self.assertEqual(self.server.action_names().count("start"), starts)
                self.assertFalse(self.server.requested, "old run must be paused even for a short outage")
                self.release()
                starts += 1
                self.press_a(starts)
                wait_for(lambda: self.buttons.pose_publication_allowed)

    def test_body_readiness_loss_closes_publication_and_requires_new_a(self):
        self.start()
        self.press_a(1)
        wait_for(lambda: self.buttons.pose_publication_allowed)
        self.buttons.set_ready(False)
        self.assertFalse(self.buttons.pose_publication_allowed,
                         "a validation failure must immediately revoke the old A authorization")
        wait_for(lambda: self.server.action_names().count("pause") == 1)
        self.buttons.set_ready(True)
        time.sleep(.1)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertFalse(self.server.requested)
        self.release()
        self.press_a(2)
        wait_for(lambda: self.buttons.pose_publication_allowed)

    def test_body_loss_during_start_ack_cannot_restore_authorization(self):
        self.start()
        self.server.delay_once("start", .04)
        self.press_a(1)
        self.buttons.set_ready(False)
        self.buttons.set_ready(True)
        wait_for(lambda: self.server.action_names().count("pause") == 1)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertFalse(self.server.requested)
        self.release()
        self.press_a(2)
        wait_for(lambda: self.buttons.pose_publication_allowed)

    def test_already_requested_is_not_a_new_pose_authorization(self):
        with self.server.lock:
            self.server.state, self.server.requested = "PREPARING", True
        self.start()
        self.source._xrt.a = True
        wait_for(lambda: any("already_requested" in message for message in self.messages))
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertEqual(self.server.action_names(), [], "initial connection cannot pause another run automatically")
        self.release()
        self.source._xrt.b = True
        wait_for(lambda: self.server.action_names() == ["pause"])
        self.release()
        self.press_a(1)
        wait_for(lambda: self.buttons.pose_publication_allowed)

    def test_successful_transport_retry_still_requires_reauthorization(self):
        self.start()
        self.server.delay_once("start", .075)
        self.press_a(1)
        wait_for(lambda: self.server.action_names().count("pause") == 1)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertTrue(any("duplicate" in message for message in self.messages))
        self.release()
        self.press_a(2)
        wait_for(lambda: self.buttons.pose_publication_allowed)



class HybridChordTests(unittest.TestCase):
    def test_chords_release_and_stop_precedence(self):
        from deploy.utils.teleop.pico_body_source import PicoModeButtons
        e = PicoModeButtons()
        def tick(buttons=(), t=0., running=True, valid=True):
            return e.update(*[name in buttons for name in ("a","b","x","y","menu")],
                            now=t, valid=valid, running=running)
        self.assertIsNone(tick(("a","x"),0.))
        self.assertIsNone(tick(("a","x"),1.)) # Held at connection cannot start.
        tick((),1.1)
        self.assertIsNone(tick(("a","x"),1.2))
        self.assertEqual(tick(("a","b","x","y"),1.21),"stop")
        self.assertIsNone(tick(("a","b","x","y"),2.))
        tick((),2.1)
        tick(("a","x"),2.2)
        self.assertEqual(tick(("a","x"),2.4),"switch_mode")
        self.assertIsNone(tick(("a","x"),2.8))
        tick((),3.)
        self.assertEqual(tick(("menu",),3.1),"toggle_pause")
        self.assertIsNone(tick((),3.2)) # Release never resumes.
        self.assertEqual(tick(("menu",),3.3),"toggle_pause")
        tick((),4.)
        self.assertEqual(tick(("a","b","x","y"),4.1,running=False),"prepare")

    def test_clock_loss_disarms_mode_and_gait(self):
        from deploy.utils.teleop.pico_body_source import PicoModeButtons
        e = PicoModeButtons()
        self.assertIsNone(e.update(False,False,False,False,False,now=0,valid=True,running=True))
        e.update(True,True,False,False,False,now=.1,valid=True,running=True)
        self.assertEqual(e.update(True,True,False,False,False,now=.3,valid=True,running=True),"gait_next")
        e.update(False,False,False,False,False,now=.4,valid=False,running=True)
        self.assertIsNone(e.update(True,False,True,False,False,now=.5,valid=True,running=True))
        self.assertIsNone(e.update(True,False,True,False,False,now=1.,valid=True,running=True))


class FakeHybridController(FakeController):
    def __init__(self):
        self.input_mode, self.mode_epoch = 'planner', 0
        super().__init__()

    def _reply(self, request):
        action = request.get('action')
        if action in {'prepare', 'switch_mode', 'toggle_pause', 'planner_input'}:
            if action == 'prepare':
                self.state, self.requested = 'STANDING', False
            elif action == 'switch_mode':
                self.input_mode = 'teleop' if self.input_mode == 'planner' else 'planner'
                self.mode_epoch += 1
                self.state, self.requested = 'TRACKING', True
            elif action == 'toggle_pause':
                self.requested = not self.requested
                self.state = 'TRACKING' if self.requested else 'STANDING'
            self.actions.append(request.copy())
            if action != 'planner_input':
                self.revision += 1
            reply = super()._reply({'v': 1, 'action': 'status'})
            reply['id'] = request['id']
        else:
            reply = super()._reply(request)
        reply.update(mode_switching=True, input_mode=self.input_mode, mode_epoch=self.mode_epoch)
        return reply


class HybridThreadTests(unittest.TestCase):
    def setUp(self):
        from deploy.utils.teleop.pico_body_source import HybridPicoController
        self.server = FakeHybridController()
        self.source = FakeSource()
        sdk = self.source._xrt
        sdk.x = sdk.y = sdk.menu = False
        sdk.get_X_button = lambda: sdk.x
        sdk.get_Y_button = lambda: sdk.y
        sdk.get_left_menu_button = lambda: sdk.menu
        sdk.get_left_axis = lambda: (0., 0.)
        sdk.get_right_axis = lambda: (0., 0.)
        self.messages = []
        self.buttons = HybridPicoController(self.source, self.server.endpoint, timeout_ms=100,
                                            report=self.messages.append)
        self.buttons.set_ready(True)
        self.buttons.start()
        wait_for(lambda: self.buttons.control_available)
        time.sleep(.08)

    def tearDown(self):
        self.buttons.stop()
        self.server.close()

    def release(self):
        sdk = self.source._xrt
        sdk.a = sdk.b = sdk.x = sdk.y = sdk.menu = False
        time.sleep(.08)

    def stand(self):
        sdk = self.source._xrt
        sdk.a = sdk.b = sdk.x = sdk.y = True
        wait_for(lambda: 'prepare' in self.server.action_names())
        self.release()

    def pose(self):
        self.stand()
        self.source._xrt.a = self.source._xrt.x = True
        wait_for(lambda: self.buttons.pose_publication_allowed)
        self.release()

    def start_planner(self):
        self.stand()
        self.source._xrt.menu = True
        wait_for(lambda: 'planner_input' in self.server.action_names())
        self.release()

    def test_standing_does_not_send_planner_or_pose_input(self):
        self.stand()
        sdk = self.source._xrt
        sdk.get_left_axis = lambda: (0., 1.)
        sdk.a = sdk.b = True
        time.sleep(.15)
        self.release()
        self.assertEqual(self.server.action_names(), ['prepare'])
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertEqual(self.server.state, 'STANDING')

    def test_mode_menu_and_body_loss(self):
        self.pose()
        self.source._xrt.menu = True
        wait_for(lambda: self.server.state == 'STANDING')
        self.release()
        self.assertFalse(self.server.requested, 'Menu release must not resume')
        self.source._xrt.menu = True
        wait_for(lambda: self.buttons.pose_publication_allowed)
        self.release()
        self.source._xrt.body_live = False
        wait_for(lambda: not self.server.requested)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.source._xrt.body_live = True
        time.sleep(.15)
        self.assertFalse(self.server.requested, 'Body recovery must not resume')

    def test_planner_works_without_body_but_packet_loss_pauses(self):
        self.start_planner()
        self.source._xrt.body_live = False
        time.sleep(.15)
        self.assertTrue(self.server.requested)
        self.assertIn('planner_input', self.server.action_names())
        self.source._xrt.packet_live = False
        wait_for(lambda: not self.server.requested)
        self.source._xrt.packet_live = True
        time.sleep(.15)
        self.assertFalse(self.server.requested, 'Packet recovery must not resume')

    def test_all_four_stop_does_not_wait_for_body(self):
        self.stand()
        self.source._xrt.body_live = False
        sdk = self.source._xrt
        sdk.a = sdk.b = sdk.x = sdk.y = True
        wait_for(lambda: self.server.state == 'STOPPED')
        self.assertIn('stop', self.server.action_names())

    def test_transport_recovery_revokes_pose_permission(self):
        self.pose()
        self.source._xrt.error = True
        wait_for(lambda: not self.buttons.control_available)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.source._xrt.error = False
        wait_for(lambda: not self.server.requested)
        self.assertFalse(self.buttons.pose_publication_allowed)
        self.assertIn('pause', self.server.action_names())

    def test_successful_planner_transport_retry_requires_resume(self):
        self.start_planner()
        self.server.delay_once('planner_input', .15)
        wait_for(lambda: not self.server.requested)
        time.sleep(.15)
        self.assertIn('pause', self.server.action_names())
        self.assertFalse(self.server.requested)


if __name__ == '__main__':
    unittest.main()
