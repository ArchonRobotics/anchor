# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""The gimbal's CAN bus, carried over ZMQ to a simulated mechanism.

The point of this module is that *nothing above it changes*. ``HeadGimbal`` talks
to :class:`~deploy.head.dm3507.DM3507Motor` objects, which talk to whatever
satisfies the :class:`~deploy.head.dm3507.CanBus` protocol; swapping
:class:`~deploy.head.dm3507.EbyteSerialCAN` for :class:`ZmqCanBus` moves the
motors into MuJoCo without the control loop, the setpoint generator, the soft
limits, the arming sequence, the watchdog or ``gimbal_config.json`` knowing. What
crosses the socket is the same ``(can_id, payload)`` the serial bridge puts on the
wire -- the same MIT command frames, the same feedback frames, the same register
reads -- so a take that behaves in simulation is driving the mechanism through the
identical code path it will on the robot.

The split lands where the real one does: everything down to the CAN frame runs in
the bridge process, and the motor's own inner loop (the MIT position-velocity-
torque law) runs on the far side, at the far side's rate, against the far side's
encoder. On hardware that far side is a DM3507; here it is
:class:`deploy.utils.mujoco_sim.heads.MujocoGimbalBus`.

DEALER/ROUTER rather than PAIR or REQ/REP: the bridge fires both axes' commands
before collecting either reply, so the transport has to be asynchronous in both
directions, and either end must survive the other restarting.
"""

from __future__ import annotations

import struct
from typing import Callable, Optional

import zmq

from deploy.head.dm3507 import EbyteFrameParser

__all__ = ["CAN_BUS_HOST", "CAN_BUS_PORT", "CanFrameServer", "ZmqCanBus", "zmq_bus_factory"]

# Localhost default for the simulated CAN bus. Distinct from the head bridge's
# own 5564/5565 because this is a different wire entirely -- those two carry
# operator-level yaw/pitch in degrees, this one carries CAN frames.
CAN_BUS_HOST = "localhost"
CAN_BUS_PORT = 5566

_HEADER = struct.Struct("<I")


def _encode(can_id: int, payload: bytes) -> bytes:
    return _HEADER.pack(can_id) + bytes(payload)


def _decode(frame: bytes) -> Optional[tuple[int, bytes]]:
    if len(frame) < _HEADER.size:
        return None
    return _HEADER.unpack_from(frame)[0], frame[_HEADER.size :]


class ZmqCanBus:
    """A :class:`~deploy.head.dm3507.CanBus` whose motors live in another process."""

    def __init__(self, host: str = CAN_BUS_HOST, port: int = CAN_BUS_PORT) -> None:
        self._context = zmq.Context()
        self.socket = self._context.socket(zmq.DEALER)
        # Never block the control loop on a full queue, and never deliver a
        # backlog of stale commands to a sim that was paused: a bus drops frames,
        # it does not buffer them.
        self.socket.setsockopt(zmq.SNDHWM, 64)
        self.socket.setsockopt(zmq.RCVHWM, 64)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{host}:{port}")
        # The desync guard reads ``parser.dropped_bytes``. There is no serial
        # framing here to lose, so this stays at zero for the life of the bus --
        # which is the truthful answer, not a stub.
        self.parser = EbyteFrameParser()
        self.endpoint = f"tcp://{host}:{port}"
        self.closed = False

    def send_frame(self, can_id: int, payload: bytes) -> None:
        try:
            self.socket.send(_encode(can_id, payload), zmq.NOBLOCK)
        except zmq.Again:
            pass  # a full queue is a dropped frame, exactly as on a real bus

    def poll(self, timeout: float) -> Optional[tuple[int, bytes]]:
        milliseconds = max(0, int(timeout * 1000))
        if not self.socket.poll(milliseconds, zmq.POLLIN):
            return None
        return _decode(self.socket.recv())

    def receive_frame(self, timeout: float = 0.25) -> tuple[int, bytes]:
        frame = self.poll(timeout)
        if frame is None:
            raise TimeoutError(
                f"no CAN frame from the simulated bus at {self.endpoint}. "
                f"Is run_sim_loop.py running with --head gimbal --head-source bridge?"
            )
        return frame

    def drain_receive_queue(self) -> None:
        while self.socket.poll(0, zmq.POLLIN):
            self.socket.recv()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.socket.close()
        self._context.term()


def zmq_bus_factory(host: str = CAN_BUS_HOST, port: int = CAN_BUS_PORT):
    """``bus_factory`` for :class:`~deploy.head.gimbal.HeadGimbal`."""

    def factory(_config):
        return ZmqCanBus(host=host, port=port)

    return factory


class CanFrameServer:
    """The mechanism's end of the wire: answers CAN frames for whoever is bus master.

    Owns no motors of its own -- it hands each frame to ``handle`` and ships back
    whatever that queued, so the frame protocol stays in one place
    (:class:`deploy.head.sim.SimulatedGimbalBus`) and this stays transport.
    """

    def __init__(self, port: int = CAN_BUS_PORT, host: str = "*") -> None:
        self._context = zmq.Context()
        self.socket = self._context.socket(zmq.ROUTER)
        self.socket.setsockopt(zmq.SNDHWM, 64)
        self.socket.setsockopt(zmq.RCVHWM, 64)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(f"tcp://{host}:{port}")
        self._master: Optional[bytes] = None
        self.frames_in = 0
        self.frames_out = 0

    @property
    def master_seen(self) -> bool:
        """Has a bus master ever spoken? False means nothing is driving the head."""
        return self._master is not None

    def service(
        self,
        handle: Callable[[int, bytes], None],
        drain_replies: Callable[[], list[tuple[int, bytes]]],
    ) -> int:
        """Answer every frame waiting right now. Returns how many arrived.

        Called once per simulation step: the mechanism answers at its own rate,
        which is what a motor does.
        """
        received = 0
        while self.socket.poll(0, zmq.POLLIN):
            identity, body = self.socket.recv_multipart()
            self._master = identity
            frame = _decode(body)
            if frame is None:
                continue
            handle(frame[0], frame[1])
            received += 1
        self.frames_in += received
        if self._master is None:
            drain_replies()  # nobody to answer; do not let replies pile up
            return received
        for can_id, payload in drain_replies():
            try:
                self.socket.send_multipart([self._master, _encode(can_id, payload)], zmq.NOBLOCK)
                self.frames_out += 1
            except zmq.Again:
                pass
        return received

    def close(self) -> None:
        self.socket.close()
        self._context.term()
