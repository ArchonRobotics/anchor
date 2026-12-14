# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Offline playback must explicitly return the shared controller to standing."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_motion import MotionReplay, load_motion, ControlError


class Client:
    def __init__(self):
        self.calls = []
        self.state, self.session, self.requested = "READY", "controller-1", False

    def status(self):
        return {"accepted": True, "state": self.state, "controller_session": self.session,
                "requested_run": self.requested}

    def command(self, action, *, status=None):
        self.calls.append(action)
        self.state = "PREPARING" if action == "start" else "STANDING"
        self.requested = action == "start"
        return self.status()


class Publisher:
    def __init__(self):
        self.windows = []

    def send(self, position, quaternion, indices):
        self.windows.append((position.copy(), indices.copy()))


class MotionReplayTests(unittest.TestCase):
    def test_pose_publisher_binds_loopback_and_preserves_borrowed_socket(self):
        import zmq
        from deploy.utils.teleop.sparse_human import SparseV5WindowPublisher

        owner = SparseV5WindowPublisher(port=0, bind_ip="127.0.0.1", settle_seconds=0)
        self.addCleanup(owner.close)
        endpoint = owner.socket.getsockopt_string(zmq.LAST_ENDPOINT)
        self.assertRegex(endpoint, r"^tcp://127[.]0[.]0[.]1:[1-9][0-9]*$")
        borrowed = SparseV5WindowPublisher(port=0, bind_ip="192.0.2.1", socket=owner.socket, settle_seconds=0)
        self.assertIs(borrowed.socket, owner.socket)
        borrowed.close()
        self.assertEqual(owner.socket.getsockopt_string(zmq.LAST_ENDPOINT), endpoint)

    def test_standalone_offline_requires_standing_then_arms_before_fresh_start(self):
        class GatedClient(Client):
            def __init__(self):
                super().__init__()
                self.armed = False
            def status(self):
                return {**super().status(), "offline_selection_required": True, "offline_armed": self.armed}
            def command(self, action, *, status=None):
                if action == "arm_offline":
                    self.calls.append(action)
                    self.armed = True
                    return self.status()
                return super().command(action, status=status)
        client = GatedClient()
        replay = MotionReplay(*self.motion(), client, Publisher())
        with self.assertRaisesRegex(ControlError, "Prepare policy standing"):
            replay.start()
        self.assertEqual(client.calls, [])
        client.state = "STANDING"
        replay.start()
        self.assertEqual(client.calls, ["arm_offline", "start"])

    def motion(self, length=4):
        position = np.zeros((length, 5, 3), dtype=np.float32)
        position[:, :, 0] = np.arange(length)[:, None]
        quaternion = np.tile([1., 0, 0, 0], (length, 5, 1)).astype(np.float32)
        return position, quaternion

    def test_prepare_then_complete_requests_eof_once_and_stops_publication(self):
        client, publisher = Client(), Publisher()
        replay = MotionReplay(*self.motion(), client, publisher)
        replay.start()
        replay.step(0.)
        replay.step(.02)
        self.assertEqual(replay.frame, 0, "Preparation must not consume the motion")
        client.state = "TRACKING"
        for now in (.1, .12, .14, .16):
            replay.step(now)
        self.assertEqual(replay.state, "FINISHING")
        replay.step(.18)
        for now in (.2, 1., 2.):
            replay.step(now)
        self.assertEqual(client.calls, ["start", "eof"])
        self.assertEqual(replay.state, "DONE")
        self.assertEqual(len(publisher.windows), 6)
        np.testing.assert_array_equal(publisher.windows[0][0][:, 0, 0], [0, 0, 1, 2, 3])
        np.testing.assert_array_equal(publisher.windows[-1][0][:, 0, 0], [2, 3, 3, 3, 3])
        for index, (_, wire) in enumerate(publisher.windows):
            np.testing.assert_array_equal(wire, np.arange(5) + index)

    def test_pause_preserves_cursor_and_does_not_resume_from_status_or_pose(self):
        client, publisher = Client(), Publisher()
        replay = MotionReplay(*self.motion(), client, publisher)
        replay.start()
        client.state = "TRACKING"
        replay.step(0.)
        replay.pause()
        for now in (.1, .2, 1.):
            replay.step(now)
        self.assertEqual(replay.frame, 1)
        self.assertEqual(len(publisher.windows), 1)
        replay.start()
        client.state = "TRACKING"
        replay.step(1.1)
        self.assertEqual(replay.frame, 2)
        self.assertEqual(client.calls, ["start", "pause", "start"])

    def test_controller_pause_or_restart_cancels_local_playback(self):
        for restart in (False, True):
            with self.subTest(restart=restart):
                client, publisher = Client(), Publisher()
                replay = MotionReplay(*self.motion(), client, publisher)
                replay.start()
                client.state = "TRACKING"
                replay.step(0.)
                if restart:
                    client.session = "controller-2"
                else:
                    client.requested, client.state = False, "STANDING"
                replay.step(.11)
                client.requested, client.state = True, "TRACKING"
                replay.step(.22)
                self.assertEqual(replay.state, "PAUSED")
                self.assertEqual(len(publisher.windows), 1)

    def test_new_file_cannot_attach_to_an_existing_execution_request(self):
        client, publisher = Client(), Publisher()
        replay = MotionReplay(*self.motion(), client, publisher)
        client.state, client.requested = "TRACKING", True
        with self.assertRaises(ControlError):
            replay.start()
        self.assertEqual(client.calls, [])
        self.assertEqual(replay.state, "READY")

    def test_automatic_eof_and_cleanup_cannot_pause_restarted_controller(self):
        for eof in (False, True):
            with self.subTest(eof=eof):
                client, publisher = Client(), Publisher()
                replay = MotionReplay(*self.motion(), client, publisher)
                replay.start()
                client.session = "controller-2"
                with self.assertRaises(ControlError):
                    replay.pause(eof=eof, owned_only=True)
                self.assertEqual(client.calls, ["start"])
        client = Client()
        replay = MotionReplay(*self.motion(), client, Publisher())
        self.assertIsNone(replay.pause(owned_only=True))
        self.assertEqual(client.calls, [])

    def test_prepared_npz_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hprime.npz"
            p, q = self.motion()
            np.savez(path, position=p, quaternion=q, fps=50.)
            loaded = load_motion(path)
            np.testing.assert_array_equal(loaded[0], p)
            for changes in ({"fps": 60.}, {"quaternion": q * 0}, {"position": p * np.nan},
                            {"position": p[:0], "quaternion": q[:0]}):
                np.savez(path, **({"position": p, "quaternion": q, "fps": 50.} | changes))
                with self.assertRaises(ValueError):
                    load_motion(path)

    def test_supervised_playback_waits_for_operator_and_restarts_from_zero(self):
        client, publisher = Client(), Publisher()
        client.state = "STANDING"
        replay = MotionReplay(*self.motion(), client, publisher, follow_session=client.session)
        replay.step(0.)
        self.assertFalse(publisher.windows)
        client.state, client.requested = "PREPARING", True  # A or R2 in the controller.
        replay.step(.02)
        self.assertFalse(publisher.windows)
        client.state = "WAIT_SOURCE"
        replay.step(.04)
        self.assertEqual(replay.frame, 0)
        client.state = "TRACKING"
        replay.step(.06)
        replay.step(.08)
        self.assertEqual(replay.frame, 2)
        client.state, client.requested = "STANDING", False  # B or L1.
        replay.step(.10)
        self.assertEqual(replay.frame, 0)
        self.assertEqual(len(publisher.windows), 3)
        client.state, client.requested = "PREPARING", True
        replay.step(.12)
        client.state = "TRACKING"
        for now in (.14, .16, .18, .20):
            replay.step(now)
        np.testing.assert_array_equal(publisher.windows[3][0][:, 0, 0], [0, 0, 1, 2, 3])
        replay.step(.22)
        self.assertEqual(client.calls, ["eof"], "Only operator actions may START this mode")
        self.assertEqual(client.state, "STANDING")
        replay.step(.24)
        client.state, client.requested = "PREPARING", True
        replay.step(.26)
        client.state = "TRACKING"
        replay.step(.28)
        self.assertEqual(replay.frame, 1)

    def test_supervised_binding_rejects_active_or_replaced_sessions(self):
        client = Client()
        for state, requested, session in (("READY", False, client.session),
                                           ("TRACKING", True, client.session),
                                           ("STANDING", False, "wrong-session")):
            client.state, client.requested = state, requested
            with self.assertRaises(ControlError):
                MotionReplay(*self.motion(), client, Publisher(), follow_session=session)
        client.state, client.requested = "STANDING", False
        publisher = Publisher()
        replay = MotionReplay(*self.motion(), client, publisher, follow_session=client.session)
        client.session = "replacement"
        with self.assertRaises(ControlError):
            replay.step(0.)
        self.assertFalse(publisher.windows)
        self.assertEqual(client.calls, [])

    def test_supervised_new_preparation_cannot_send_stale_eof_or_cursor(self):
        client = Client()
        client.state = "STANDING"
        replay = MotionReplay(*self.motion(length=1), client, Publisher(), follow_session=client.session)
        client.state, client.requested = "TRACKING", True
        replay.step(0.)
        self.assertEqual(replay.state, "FINISHING")
        # A rapid PAUSE/START may happen between two producer polls.
        client.state = "PREPARING"
        replay.step(.02)
        self.assertEqual(replay.state, "PREPARING")
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
