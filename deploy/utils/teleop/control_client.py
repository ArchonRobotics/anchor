# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Single-threaded client for the controller's JSON-v1 REQ/REP control port.

An accepted request is not a claim that the robot is standing or has completed
a transition. Read the returned controller state. Transport retries preserve
the exact command ID and body; they never create another START permission.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import threading
import time
import uuid

import zmq


DEFAULT_CONTROL_ENDPOINT = "tcp://127.0.0.1:5559"
MAX_MESSAGE_BYTES = 2048
MAX_STATUS_RECORDS = 128
START_STATUS_MAX_AGE_S = .75  # Controller permits one second; leave transport margin.
STATES = {"INIT", "READY", "PREPARING", "WAIT_SOURCE", "TRACKING", "STANDING", "STOPPED"}
ACTIONS = {"start", "prepare", "pause", "eof", "stop", "switch_mode", "toggle_pause", "planner_input", "arm_offline", "disarm_offline"}


class ControlError(RuntimeError):
    """The caller must obtain status before deciding what to do next."""


class ControlTimeout(ControlError):
    """A request may have reached the controller even when its reply was lost."""


class ControlClient:
    """Own a REQ socket in the creating thread; no background queue is kept.

    ``command`` obtains fresh status unless supplied with a still-known status
    returned by this client. One transport retry uses the identical ID/body.
    A rejected START is returned unchanged and is never automatically retried
    with a new status or ID. A new call is a new explicit operator request.
    """

    def __init__(self, endpoint=DEFAULT_CONTROL_ENDPOINT, timeout_ms=100):
        if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms <= 0:
            raise ValueError("timeout_ms must be a positive integer")
        self.endpoint, self.timeout_ms = str(endpoint), timeout_ms
        self._owner = threading.get_ident()
        self._context = zmq.Context()
        self._socket = None
        self._closed = False
        self._client_id = str(uuid.uuid4())
        self._sequence = 0
        self._statuses = OrderedDict()
        self._last_command = None
        self.transport_epoch = 0

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise ControlError("ControlClient and its REQ socket must stay in one thread")
        if self._closed:
            raise ControlError("ControlClient is closed")

    def _drop_socket(self):
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        self._statuses.clear()
        self.transport_epoch += 1

    def _connect(self):
        if self._socket is None:
            sock = self._context.socket(zmq.REQ)
            try:
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.SNDHWM, 1)
                sock.setsockopt(zmq.RCVHWM, 1)
                sock.setsockopt(zmq.IMMEDIATE, 1)
                sock.setsockopt(zmq.MAXMSGSIZE, MAX_MESSAGE_BYTES)
                sock.connect(self.endpoint)
            except zmq.ZMQError:
                sock.close(linger=0)
                raise
            self._socket = sock

    @staticmethod
    def _validate_reply(reply, expected_id):
        if not isinstance(reply, dict):
            raise ControlError("Controller reply is not an object")
        integer_fields = ("v", "revision", "status_seq")
        if any(type(reply.get(key)) is not int or reply[key] < 0 for key in integer_fields):
            raise ControlError("Controller reply has invalid version/revision/status_seq")
        if reply["v"] != 1 or reply.get("state") not in STATES:
            raise ControlError("Unsupported controller protocol or state")
        if not isinstance(reply.get("controller_session"), str) or not reply["controller_session"]:
            raise ControlError("Controller reply has no session")
        for key in ("accepted", "requested_run", "source_ready", "duplicate"):
            if type(reply.get(key)) is not bool:
                raise ControlError(f"Controller reply has invalid {key}")
        if not isinstance(reply.get("reason"), str) or reply.get("id") != expected_id:
            raise ControlError("Controller reply has invalid reason or request ID")

    def _exchange(self, payload):
        self._check_owner()
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > MAX_MESSAGE_BYTES:
            raise ControlError("Control message exceeds 2048 bytes")
        deadline = time.monotonic() + self.timeout_ms/1000

        def remaining_ms():
            return max(0, int((deadline-time.monotonic())*1000))

        try:
            self._connect()
            if not self._socket.poll(remaining_ms(), zmq.POLLOUT):
                raise ControlTimeout("Controller unavailable; request was not sent")
            self._socket.send(raw, flags=zmq.NOBLOCK)
            if not self._socket.poll(remaining_ms(), zmq.POLLIN):
                raise ControlTimeout("Controller reply timed out; request outcome is unknown")
            data = self._socket.recv(flags=zmq.NOBLOCK)
            if self._socket.getsockopt(zmq.RCVMORE) or len(data) > MAX_MESSAGE_BYTES:
                raise ControlError("Controller reply must be one bounded JSON message")
            reply = json.loads(data)
            self._validate_reply(reply, payload.get("id"))
        except (ControlError, zmq.ZMQError, ValueError, UnicodeError) as error:
            self._drop_socket()
            if isinstance(error, ControlError):
                raise
            raise ControlError(f"Invalid control exchange: {error}") from error
        key = (reply["controller_session"], reply["revision"], reply["status_seq"])
        self._statuses[key] = time.monotonic()
        while len(self._statuses) > MAX_STATUS_RECORDS:
            self._statuses.popitem(last=False)
        return reply

    def status(self):
        return self._exchange({"v": 1, "action": "status"})

    def _send_command(self, payload):
        # At most two attempts. Never refresh status, change the body, or mint
        # another ID in this retry path, including after a controller restart.
        for attempt in range(2):
            try:
                return self._exchange(payload)
            except ControlTimeout:
                if attempt:
                    raise

    def command(self, action, *, status=None, planner_input=None):
        self._check_owner()
        if action not in ACTIONS:
            raise ValueError(f"Unknown control action: {action}")
        status = self.status() if status is None else status
        key = (status.get("controller_session"), status.get("revision"), status.get("status_seq"))
        received = self._statuses.get(key)
        if received is None:
            raise ControlError("Status is unknown or invalidated by a transport loss; query status again")
        if action in {"start", "prepare", "switch_mode", "toggle_pause", "planner_input", "arm_offline", "disarm_offline"} and time.monotonic()-received > START_STATUS_MAX_AGE_S:
            raise ControlError("START status expired; press START again after obtaining status")
        if self._sequence >= (1 << 63)-1:
            raise ControlError("Control request sequence exhausted; create a new client")
        self._sequence += 1
        payload = {"v": 1, "action": action, "id": f"{self._client_id}:{self._sequence}",
                   "controller_session": key[0], "revision": key[1], "status_seq": key[2]}
        if action == "planner_input":
            payload["input"] = planner_input
        self._last_command = payload
        return self._send_command(payload)

    def retry_last(self):
        """Explicitly resend the last command verbatim, never as a new START."""
        self._check_owner()
        if self._last_command is None:
            raise ControlError("There is no previous command")
        return self._send_command(self._last_command)

    def close(self):
        if self._closed:
            return
        self._check_owner()
        self._drop_socket()
        self._context.term()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def describe_reply(action, reply):
    decision = "ACCEPTED" if reply["accepted"] else "REJECTED"
    return (f"{decision} {action}: {reply['reason']}; state={reply['state']}; "
            f"requested_run={reply['requested_run']}; source_ready={reply['source_ready']}; "
            f"id={reply['id']}; duplicate={reply['duplicate']}. "
            "Acceptance acknowledges the request, not a completed movement or verified standing pose.")
