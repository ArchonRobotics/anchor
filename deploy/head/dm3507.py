# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""DM-J3507 motors over one Ebyte EID091-A701-SC serial-CAN bridge.

Minimal port of the standalone head program's transport layer
(``external_dependencies/g1_head_hand_standalone/head/dm3507_ebyte.py``), kept to
the **standard library only** -- raw ``termios``/``select``/``os``, no pyserial,
matching how the rest of this repo talks to serial devices.

The Ebyte adapter runs in Classic-CAN protocol mode (``MODE=2``): every UART
record is exactly 13 bytes -- frame-info, four-byte big-endian CAN ID, eight
padded data bytes. There are no delimiters, so a single lost byte would desync
the stream forever; :class:`EbyteFrameParser` resynchronises and counts what it
had to discard, and the control loop treats a nonzero count as a fault rather
than a statistic (a desync means the position feedback cannot be trusted).

One bus instance is shared by both motors. ``acquire_hardware_lock()`` uses the
**same lock path as the standalone program on purpose**, so the two are mutually
exclusive on ``/dev/g1_can_uart``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import math
import os
import select
import struct
import termios
import time
from typing import IO, Final, Protocol

__all__ = [
    "CAN_SFF_MASK",
    "CanBus",
    "DM3507Motor",
    "EBYTE_RECORD_SIZE",
    "EbyteFrameParser",
    "EbyteSerialCAN",
    "HARDWARE_LOCK_PATH",
    "MotorConfig",
    "MotorFeedback",
    "MotorParameters",
    "acquire_hardware_lock",
    "float_to_uint",
    "open_hardware_lock",
    "pack_ebyte_record",
    "uint_to_float",
    "unpack_ebyte_record",
]

CAN_SFF_MASK: Final = 0x7FF
EBYTE_RECORD_SIZE: Final = 13

# Deliberately identical to the standalone program's lock. Two processes driving
# the same CAN bridge would interleave frames, desync the parser, and could land
# contradictory MIT commands on the motors.
HARDWARE_LOCK_PATH: Final = "/tmp/dm3507_ebyte_singlecan.lock"

RID_MASTER_ID: Final = 0x07
RID_CAN_ID: Final = 0x08
RID_CONTROL_MODE: Final = 0x0A
RID_P_MAX: Final = 0x15
RID_V_MAX: Final = 0x16
RID_T_MAX: Final = 0x17
RID_CAN_BAUD: Final = 0x23
RID_SUB_VERSION: Final = 0x24

CONTROL_MODE_MIT: Final = 1
CAN_BAUD_CODE_1MBIT: Final = 4

MIT_KP_MIN: Final = 0.0
MIT_KP_MAX: Final = 500.0
MIT_KD_MIN: Final = 0.0
MIT_KD_MAX: Final = 5.0
CMD_ENABLE: Final = 0xFC
CMD_DISABLE: Final = 0xFD

BROADCAST_ID: Final = 0x7FF
CMD_REQUEST_FEEDBACK: Final = 0xCC
CMD_READ_REGISTER: Final = 0x33


def open_hardware_lock(path: str = HARDWARE_LOCK_PATH) -> IO[str]:
    """Take the shared bus lock and return the holder. Close it to release.

    Use this when the lock must outlive a ``with`` block -- a long-running
    service holds it for its whole lifetime so no other program can take the bus
    during a reconnect.
    """
    lock_file = open(path, "w", encoding="ascii")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_file.close()
        raise RuntimeError(
            f"another DM3507 program already holds {path}; the CAN bridge is in "
            "use. Stop whatever has it -- a running `run_head_bridge`, a "
            "`g1ctl` command, or the standalone head program "
            "(`sudo systemctl stop g1-head-web`)"
        ) from error
    return lock_file


@contextmanager
def acquire_hardware_lock(path: str = HARDWARE_LOCK_PATH):
    """Prevent two local programs from commanding the shared serial bridge."""
    lock_file = open_hardware_lock(path)
    try:
        yield
    finally:
        lock_file.close()


def _validate_standard_id(can_id: int) -> None:
    if not 0 <= can_id <= CAN_SFF_MASK:
        raise ValueError(f"CAN ID must be in 0x000..0x7ff, got 0x{can_id:x}")


def pack_ebyte_record(can_id: int, payload: bytes) -> bytes:
    """Encode one Classic-CAN standard data frame for Ebyte protocol mode."""
    _validate_standard_id(can_id)
    if len(payload) > 8:
        raise ValueError("Classic CAN payload cannot exceed 8 bytes")
    frame_info = len(payload)  # FF/RTR/EDL/BRS are all zero; low nibble is DLC.
    return bytes((frame_info,)) + can_id.to_bytes(4, "big") + payload.ljust(8, b"\x00")


def unpack_ebyte_record(record: bytes) -> tuple[int, bytes]:
    if len(record) != EBYTE_RECORD_SIZE:
        raise ValueError(f"Expected {EBYTE_RECORD_SIZE} bytes, got {len(record)}")
    frame_info = record[0]
    if frame_info & 0xF0:
        raise ValueError("Only Classic-CAN standard data frames are supported")
    dlc = frame_info & 0x0F
    if dlc > 8:
        raise ValueError(f"Invalid Classic-CAN DLC {dlc}")
    can_id = int.from_bytes(record[1:5], "big")
    _validate_standard_id(can_id)
    return can_id, record[5 : 5 + dlc]


class EbyteFrameParser:
    """Recover fixed Ebyte records from partial, combined, or misaligned reads."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.dropped_bytes = 0

    @staticmethod
    def _plausible_prefix(buffer: bytearray) -> bool:
        if len(buffer) < EBYTE_RECORD_SIZE:
            return False
        info = buffer[0]
        # Classic-CAN standard data frames only, DLC 0..8.
        if info & 0xF0 or (info & 0x0F) > 8:
            return False
        # A standard 11-bit ID encoded big-endian must begin 00 00 00..07.
        return buffer[1] == 0 and buffer[2] == 0 and buffer[3] <= 0x07

    def feed(self, data: bytes) -> None:
        self.buffer.extend(data)

    def clear(self) -> None:
        self.buffer.clear()

    def pop(self) -> tuple[int, bytes] | None:
        while len(self.buffer) >= EBYTE_RECORD_SIZE:
            if not self._plausible_prefix(self.buffer):
                del self.buffer[0]
                self.dropped_bytes += 1
                continue
            record = bytes(self.buffer[:EBYTE_RECORD_SIZE])
            del self.buffer[:EBYTE_RECORD_SIZE]
            return unpack_ebyte_record(record)
        return None


class CanBus(Protocol):
    """What the controller needs from a bus. Lets a fake stand in for the wire.

    :class:`EbyteSerialCAN` is the real implementation;
    :class:`deploy.head.gimbal.FakeCanBus` is the simulated one used by
    ``--sim`` and by the tests, so both exercise the same control loop.
    """

    parser: EbyteFrameParser

    def send_frame(self, can_id: int, payload: bytes) -> None: ...

    def receive_frame(self, timeout: float = ...) -> tuple[int, bytes]: ...

    def poll(self, timeout: float) -> tuple[int, bytes] | None: ...

    def drain_receive_queue(self) -> None: ...

    def close(self) -> None: ...


def _baud_constant(baud: int) -> int:
    value = getattr(termios, f"B{baud}", None)
    if value is None:
        raise ValueError(f"Host termios does not support UART baud {baud}")
    return int(value)


class EbyteSerialCAN:
    """Single owner of an Ebyte USB serial-CAN bridge."""

    def __init__(
        self,
        device: str,
        uart_baud: int,
        minimum_tx_spacing_s: float = 0.001,
    ) -> None:
        if minimum_tx_spacing_s < 0:
            raise ValueError("minimum_tx_spacing_s cannot be negative")
        self.device = device
        self.uart_baud = uart_baud
        # Budget note: at 200 Hz the period is 5 ms and two axes cost two frames,
        # so a 1 ms spacing pushes the second TX to t=1 ms and leaves ~4 ms to
        # receive. A third node on this bus would leave ~3 ms -- this spacing is
        # the hard ceiling on how many motors the loop can carry.
        self.minimum_tx_spacing_s = minimum_tx_spacing_s
        self._last_tx_at: float | None = None
        self.parser = EbyteFrameParser()
        self.rx_frames = 0
        self.tx_frames = 0
        self.fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            self._configure_serial()
            termios.tcflush(self.fd, termios.TCIOFLUSH)
        except Exception:
            os.close(self.fd)
            raise

    def _configure_serial(self) -> None:
        baud = _baud_constant(self.uart_baud)
        attrs = termios.tcgetattr(self.fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CLOCAL | termios.CREAD | termios.CS8
        attrs[3] = 0
        attrs[4] = baud
        attrs[5] = baud
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)

    def fileno(self) -> int:
        return self.fd

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def _write_all(self, data: bytes, timeout: float = 0.1) -> None:
        view = memoryview(data)
        deadline = time.monotonic() + timeout
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out writing to Ebyte serial bridge")
            _, writable, _ = select.select((), (self.fd,), (), remaining)
            if not writable:
                continue
            try:
                count = os.write(self.fd, view)
            except BlockingIOError:
                continue
            if count <= 0:
                raise OSError("Ebyte serial bridge accepted zero output bytes")
            view = view[count:]

    def send_frame(self, can_id: int, payload: bytes) -> None:
        if self._last_tx_at is not None:
            delay = self.minimum_tx_spacing_s - (time.monotonic() - self._last_tx_at)
            if delay > 0:
                time.sleep(delay)
        self._write_all(pack_ebyte_record(can_id, payload))
        self._last_tx_at = time.monotonic()
        self.tx_frames += 1

    def receive_frame(self, timeout: float = 0.25) -> tuple[int, bytes]:
        deadline = time.monotonic() + timeout
        while True:
            parsed = self.parser.pop()
            if parsed is not None:
                self.rx_frames += 1
                return parsed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("No CAN frame received from Ebyte serial bridge")
            readable, _, _ = select.select((self.fd,), (), (), remaining)
            if not readable:
                continue
            chunk = os.read(self.fd, 4096)
            if not chunk:
                raise OSError("Ebyte serial bridge disconnected")
            self.parser.feed(chunk)

    def poll(self, timeout: float) -> tuple[int, bytes] | None:
        """Next frame, or ``None`` if none arrived in time.

        The control loop uses this instead of ``select`` on :meth:`fileno` so a
        simulated bus can stand in without owning a file descriptor.
        """
        try:
            return self.receive_frame(timeout)
        except TimeoutError:
            return None

    def drain_receive_queue(self) -> None:
        self.parser.clear()
        while select.select((self.fd,), (), (), 0)[0]:
            chunk = os.read(self.fd, 4096)
            if not chunk:
                raise OSError("Ebyte serial bridge disconnected")


def uint_to_float(value: int, minimum: float, maximum: float, bits: int) -> float:
    return value * (maximum - minimum) / ((1 << bits) - 1) + minimum


def float_to_uint(value: float, minimum: float, maximum: float, bits: int) -> int:
    if not math.isfinite(value):
        raise ValueError("MIT command values must be finite")
    if not minimum <= value <= maximum:
        raise ValueError(f"MIT command value {value} is outside [{minimum}, {maximum}]")
    return int((value - minimum) * ((1 << bits) - 1) / (maximum - minimum))


@dataclass(frozen=True)
class MotorConfig:
    interface: str
    can_id: int
    master_id: int
    p_max: float = 12.566
    v_max: float = 50.0
    t_max: float = 5.0

    def __post_init__(self) -> None:
        _validate_standard_id(self.can_id)
        _validate_standard_id(self.master_id)


@dataclass(frozen=True)
class MotorFeedback:
    motor_id: int
    error: int
    position: float
    velocity: float
    torque: float
    mos_temperature: int
    rotor_temperature: int


@dataclass(frozen=True)
class MotorParameters:
    can_id: int
    master_id: int
    control_mode: int
    p_max: float
    v_max: float
    t_max: float
    can_baud_code: int
    sub_version: int


class DM3507Motor:
    """One DM3507 node on a shared Ebyte CAN bus."""

    def __init__(self, bus: CanBus, config: MotorConfig) -> None:
        self.bus = bus
        self.config = config

    @property
    def mit_control_id(self) -> int:
        return self.config.can_id

    def matches_feedback(self, can_id: int, payload: bytes) -> bool:
        """Whether a received frame is this motor's status report.

        NOTE: only the **low nibble** of the CAN id is compared, because that is
        all the DM firmware puts in ``payload[0]``. Safe for ids 1 and 2; a future
        node on this bus must not collide there (id 17 would alias with id 1).
        """
        return (
            can_id == self.config.master_id
            and len(payload) == 8
            and (payload[0] & 0x0F) == (self.config.can_id & 0x0F)
        )

    def send_frame(self, can_id: int, payload: bytes) -> None:
        self.bus.send_frame(can_id, payload)

    def request_feedback(self, timeout: float = 0.25) -> MotorFeedback:
        self.bus.drain_receive_queue()
        self.send_frame(
            BROADCAST_ID,
            bytes(
                (
                    self.config.can_id & 0xFF,
                    (self.config.can_id >> 8) & 0xFF,
                    CMD_REQUEST_FEEDBACK,
                    0,
                )
            ),
        )
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"No status from motor 0x{self.config.can_id:02x}")
            can_id, payload = self.bus.receive_frame(remaining)
            if self.matches_feedback(can_id, payload):
                return self.decode_feedback(payload)

    def read_register(self, register_id: int, timeout: float = 0.25) -> bytes:
        request = bytes(
            (
                self.config.can_id & 0xFF,
                (self.config.can_id >> 8) & 0xFF,
                CMD_READ_REGISTER,
                register_id,
                0,
                0,
                0,
                0,
            )
        )
        self.send_frame(BROADCAST_ID, request)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"No register 0x{register_id:02x} response from motor "
                    f"0x{self.config.can_id:02x}"
                )
            can_id, payload = self.bus.receive_frame(remaining)
            if (
                can_id == self.config.master_id
                and len(payload) == 8
                and payload[0] == (self.config.can_id & 0xFF)
                and payload[1] == ((self.config.can_id >> 8) & 0xFF)
                and payload[2] == CMD_READ_REGISTER
                and payload[3] == register_id
            ):
                return payload[4:8]

    def read_parameters(self) -> MotorParameters:
        def read_uint(register_id: int) -> int:
            return int.from_bytes(self.read_register(register_id), "little", signed=False)

        def read_float(register_id: int) -> float:
            return struct.unpack("<f", self.read_register(register_id))[0]

        return MotorParameters(
            master_id=read_uint(RID_MASTER_ID),
            can_id=read_uint(RID_CAN_ID),
            control_mode=read_uint(RID_CONTROL_MODE),
            p_max=read_float(RID_P_MAX),
            v_max=read_float(RID_V_MAX),
            t_max=read_float(RID_T_MAX),
            can_baud_code=read_uint(RID_CAN_BAUD),
            sub_version=read_uint(RID_SUB_VERSION),
        )

    def encode_mit_command(
        self,
        position_rad: float,
        velocity_rad_s: float,
        kp: float,
        kd: float,
        torque_nm: float,
    ) -> bytes:
        position = float_to_uint(position_rad, -self.config.p_max, self.config.p_max, 16)
        velocity = float_to_uint(velocity_rad_s, -self.config.v_max, self.config.v_max, 12)
        kp_uint = float_to_uint(kp, MIT_KP_MIN, MIT_KP_MAX, 12)
        kd_uint = float_to_uint(kd, MIT_KD_MIN, MIT_KD_MAX, 12)
        torque = float_to_uint(torque_nm, -self.config.t_max, self.config.t_max, 12)
        return bytes(
            (
                (position >> 8) & 0xFF,
                position & 0xFF,
                (velocity >> 4) & 0xFF,
                ((velocity & 0x0F) << 4) | ((kp_uint >> 8) & 0x0F),
                kp_uint & 0xFF,
                (kd_uint >> 4) & 0xFF,
                ((kd_uint & 0x0F) << 4) | ((torque >> 8) & 0x0F),
                torque & 0xFF,
            )
        )

    def decode_mit_command(self, payload: bytes) -> tuple[float, float, float, float, float]:
        """Inverse of :meth:`encode_mit_command`. Used by the simulated bus."""
        if len(payload) != 8:
            raise ValueError(f"Expected 8 MIT command bytes, got {len(payload)}")
        position = (payload[0] << 8) | payload[1]
        velocity = (payload[2] << 4) | (payload[3] >> 4)
        kp_uint = ((payload[3] & 0x0F) << 8) | payload[4]
        kd_uint = (payload[5] << 4) | (payload[6] >> 4)
        torque = ((payload[6] & 0x0F) << 8) | payload[7]
        return (
            uint_to_float(position, -self.config.p_max, self.config.p_max, 16),
            uint_to_float(velocity, -self.config.v_max, self.config.v_max, 12),
            uint_to_float(kp_uint, MIT_KP_MIN, MIT_KP_MAX, 12),
            uint_to_float(kd_uint, MIT_KD_MIN, MIT_KD_MAX, 12),
            uint_to_float(torque, -self.config.t_max, self.config.t_max, 12),
        )

    def send_mit_command(
        self,
        position_rad: float,
        velocity_rad_s: float,
        kp: float,
        kd: float,
        torque_nm: float,
    ) -> None:
        self.send_frame(
            self.mit_control_id,
            self.encode_mit_command(position_rad, velocity_rad_s, kp, kd, torque_nm),
        )

    def enable_mit_mode(self) -> None:
        self.send_frame(self.mit_control_id, b"\xff" * 7 + bytes((CMD_ENABLE,)))

    def disable_mit_mode(self) -> None:
        self.send_frame(self.mit_control_id, b"\xff" * 7 + bytes((CMD_DISABLE,)))

    def encode_feedback(self, feedback: MotorFeedback) -> bytes:
        """Build the 8-byte status payload a real motor would send back."""
        position = float_to_uint(feedback.position, -self.config.p_max, self.config.p_max, 16)
        velocity = float_to_uint(feedback.velocity, -self.config.v_max, self.config.v_max, 12)
        torque = float_to_uint(feedback.torque, -self.config.t_max, self.config.t_max, 12)
        return bytes(
            (
                ((feedback.error & 0x0F) << 4) | (feedback.motor_id & 0x0F),
                (position >> 8) & 0xFF,
                position & 0xFF,
                (velocity >> 4) & 0xFF,
                ((velocity & 0x0F) << 4) | ((torque >> 8) & 0x0F),
                torque & 0xFF,
                feedback.mos_temperature & 0xFF,
                feedback.rotor_temperature & 0xFF,
            )
        )

    def decode_feedback(self, payload: bytes) -> MotorFeedback:
        if len(payload) != 8:
            raise ValueError(f"Expected 8 feedback bytes, got {len(payload)}")
        position_raw = (payload[1] << 8) | payload[2]
        velocity_raw = (payload[3] << 4) | (payload[4] >> 4)
        torque_raw = ((payload[4] & 0x0F) << 8) | payload[5]
        return MotorFeedback(
            motor_id=payload[0] & 0x0F,
            error=payload[0] >> 4,
            position=uint_to_float(position_raw, -self.config.p_max, self.config.p_max, 16),
            velocity=uint_to_float(velocity_raw, -self.config.v_max, self.config.v_max, 12),
            torque=uint_to_float(torque_raw, -self.config.t_max, self.config.t_max, 12),
            mos_temperature=payload[6],
            rotor_temperature=payload[7],
        )
