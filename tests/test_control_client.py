# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Real local REQ/REP tests; no robot, DDS or Pico service is involved."""
from collections import OrderedDict
from contextlib import redirect_stdout
import io
import threading
import time
import unittest
from unittest.mock import patch
import uuid

import zmq

from deploy.utils.teleop.control_client import ControlClient, ControlError, ControlTimeout


class FakeController:
    """Small contract peer, including deduplication and controller restarts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.requests, self.actions = [], []
        self.session = str(uuid.uuid4())
        self.revision, self.seq = 0, 0
        self.state, self.requested = "READY", False
        self.seen, self.issued = OrderedDict(), OrderedDict()
        self.delays = {}
        self.bad_reply = False
        self._stop, self._ready = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self._ready.wait(2):
            raise RuntimeError("Fake REP did not bind")

    def restart(self):
        with self.lock:
            self.session = str(uuid.uuid4())
            self.revision, self.seq = 0, 0
            self.state, self.requested = "READY", False
            self.seen.clear()
            self.issued.clear()

    def delay_once(self, action, seconds):
        with self.lock:
            self.delays[action] = seconds

    def action_names(self):
        with self.lock:
            return [request["action"] for request in self.actions]

    def _reply(self, request):
        accepted, reason, duplicate = True, "ok", False
        action, identity = request.get("action"), request.get("id")
        if action != "status":
            if identity in self.seen:
                old, accepted, reason = self.seen[identity]
                if old != request:
                    accepted, reason = False, "id_conflict"
                else:
                    duplicate = True
            else:
                if request["controller_session"] != self.session:
                    accepted, reason = False, "session_mismatch"
                elif action == "start" and request["revision"] != self.revision:
                    accepted, reason = False, "revision_mismatch"
                elif action == "start" and time.monotonic()-self.issued.get(request["status_seq"], 0) > 1:
                    accepted, reason = False, "stale_status"
                elif action == "start" and self.state in {"INIT", "STOPPED"}:
                    accepted, reason = False, "invalid_state"
                if accepted:
                    if action == "start" and self.requested:
                        reason = "already_requested"
                    else:
                        self.actions.append(request.copy())
                        self.revision += 1
                        self.requested = action == "start"
                        reason = "start_requested" if action == "start" else "stop_requested" if action == "stop" else "pause_requested"
                        self.state = "PREPARING" if action == "start" else "STOPPED" if action == "stop" else "STANDING"
                self.seen[identity] = (request.copy(), accepted, reason)
                while len(self.seen) > 128:
                    self.seen.popitem(last=False)
        self.seq += 1
        self.issued[self.seq] = time.monotonic()
        while len(self.issued) > 128:
            self.issued.popitem(last=False)
        reply = dict(v=1, controller_session=self.session, revision=self.revision,
                     status_seq=self.seq, state=self.state, requested_run=self.requested,
                     source_ready=True, accepted=accepted, reason=reason,
                     id=identity, duplicate=duplicate)
        if self.bad_reply:
            self.bad_reply = False
            reply["accepted"] = "true"
        return reply

    def _run(self):
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"tcp://127.0.0.1:{port}"
        self._ready.set()
        try:
            while not self._stop.is_set():
                if not socket.poll(20):
                    continue
                request = socket.recv_json()
                with self.lock:
                    self.requests.append(request)
                    reply = self._reply(request)
                    delay = self.delays.pop(request["action"], 0)
                self._stop.wait(delay)
                socket.send_json(reply)
        finally:
            socket.close(linger=0)
            context.term()

    def close(self):
        self._stop.set()
        self.thread.join(2)
        if self.thread.is_alive():
            raise RuntimeError("Fake REP did not exit")


class ControlClientTests(unittest.TestCase):
    def setUp(self):
        self.server = FakeController()
        self.client = ControlClient(self.server.endpoint, timeout_ms=100)

    def tearDown(self):
        self.client.close()
        self.server.close()

    def test_status_command_and_exact_contract(self):
        reply = self.client.command("start")
        self.assertTrue(reply["accepted"])
        self.assertEqual(reply["state"], "PREPARING")
        request = self.server.requests[-1]
        self.assertEqual(set(request), {"v", "action", "id", "controller_session", "revision", "status_seq"})
        client_id, sequence = request["id"].split(":")
        uuid.UUID(client_id)
        self.assertEqual(sequence, "1")
        self.assertEqual(self.server.requests[0], {"v": 1, "action": "status"})
        self.assertTrue(self.client.command("pause")["accepted"])
        self.assertEqual(self.client.command("stop")["state"], "STOPPED")
        self.assertFalse(self.client.command("start")["accepted"])
        self.assertEqual(self.server.action_names(), ["start", "pause", "stop"])

    def test_timeout_retry_uses_same_id_and_cannot_restart_after_pause(self):
        self.server.delay_once("start", .15)
        reply = self.client.command("start")
        self.assertTrue(reply["accepted"])
        self.assertTrue(reply["duplicate"])
        starts = [r for r in self.server.requests if r["action"] == "start"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[0], starts[1])
        with ControlClient(self.server.endpoint) as other:
            other.command("pause")
        duplicate = self.client.retry_last()
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["requested_run"])
        self.assertEqual(self.server.action_names(), ["start", "pause"])

    def test_new_session_rejects_old_start_without_new_id_retry(self):
        status = self.client.status()
        self.server.restart()
        reply = self.client.command("start", status=status)
        self.assertFalse(reply["accepted"])
        self.assertEqual(reply["reason"], "session_mismatch")
        self.assertEqual(len([r for r in self.server.requests if r["action"] == "start"]), 1)
        self.assertEqual(self.server.action_names(), [])
        self.assertTrue(self.client.command("start")["accepted"], "a new explicit request may use fresh status")

    def test_status_timeout_does_not_queue_a_late_start(self):
        self.server.delay_once("status", .15)
        with self.assertRaises(ControlTimeout):
            self.client.command("start")
        time.sleep(.1)
        self.assertEqual(self.client.status()["state"], "READY")
        self.assertEqual(self.server.action_names(), [])
        self.assertTrue(all(r["action"] == "status" for r in self.server.requests))

    def test_stale_status_bad_reply_and_thread_ownership(self):
        with ControlClient("invalid-endpoint") as invalid:
            with self.assertRaises(ControlError):
                invalid.status()
        status = self.client.status()
        with patch("deploy.utils.teleop.control_client.START_STATUS_MAX_AGE_S", 0.):
            with self.assertRaisesRegex(ControlError, "expired"):
                self.client.command("start", status=status)
        with patch("deploy.utils.teleop.control_client.START_STATUS_MAX_AGE_S", 0.):
            with self.assertRaisesRegex(ControlError, "expired"):
                self.client.command("prepare", status=status)
        with self.server.lock:
            self.server.bad_reply = True
        with self.assertRaisesRegex(ControlError, "accepted"):
            self.client.status()
        self.assertEqual(self.client.status()["state"], "READY")
        errors = []
        def cross_thread():
            try:
                self.client.status()
            except ControlError as error:
                errors.append(str(error))
        worker = threading.Thread(target=cross_thread)
        worker.start()
        worker.join()
        self.assertIn("one thread", errors[0])

    def test_cli_ack_does_not_claim_standing(self):
        from scripts.control import main
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["start", "--endpoint", self.server.endpoint])
        self.assertEqual(code, 0)
        self.assertIn("state=PREPARING", output.getvalue())
        self.assertIn("not a completed movement or verified standing pose", output.getvalue())


if __name__ == "__main__":
    unittest.main()
