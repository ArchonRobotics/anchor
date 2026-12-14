# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""A simulated CAN bus carrying two DM3507 motors.

Stands in for :class:`~deploy.head.dm3507.EbyteSerialCAN` so ``--sim`` and
the tests run the **real** control loop -- the same 200 Hz timing, the same
setpoint generator, the same guards. This is deliberately unlike
``run_revo2_bridge.py --sim``, which reimplements the control path in a second
function that can drift from the hardware one.

Every guard in :class:`~deploy.head.gimbal.HeadGimbal` has a matching
injection knob here, so "sim is green" means the guards are wired up, not merely
present.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import struct
from typing import Callable, Optional

from deploy.head.dm3507 import (
    BROADCAST_ID,
    CAN_BAUD_CODE_1MBIT,
    CMD_DISABLE,
    CMD_ENABLE,
    CMD_READ_REGISTER,
    CMD_REQUEST_FEEDBACK,
    CONTROL_MODE_MIT,
    RID_CAN_BAUD,
    RID_CAN_ID,
    RID_CONTROL_MODE,
    RID_MASTER_ID,
    RID_P_MAX,
    RID_SUB_VERSION,
    RID_T_MAX,
    RID_V_MAX,
    DM3507Motor,
    EbyteFrameParser,
    MotorConfig,
    MotorFeedback,
)

__all__ = ["SimulatedGimbalBus", "SimulatedMotor"]

_STRUCT_FLOAT_REGISTERS = {RID_P_MAX: "p_max", RID_V_MAX: "v_max", RID_T_MAX: "t_max"}


@dataclass
class SimulatedMotor:
    """One first-order DM3507. Public fields double as fault-injection knobs."""

    config: MotorConfig
    position: float = 0.0  # raw rad, as the encoder would report
    velocity: float = 0.0
    torque: float = 0.0
    enabled: bool = False
    mos_temperature: int = 30
    rotor_temperature: int = 30

    # The mechanism's hard stops, in raw rad. ``None`` is a free axis, which is
    # what every test that is not about the stops wants. Set both to give the
    # simulated head the thing deploy.head.auto_zero goes looking for -- and
    # the thing a runaway command would wind into.
    stop_min_rad: float | None = None
    stop_max_rad: float | None = None

    # Injection knobs, one per guard.
    lag_tau_s: float = 0.005  # raise to trip the tracking-error guard
    position_bias_rad: float = 0.0  # offset the report to cross a soft limit
    motor_state_override: int | None = None  # force the reported state nibble
    silent: bool = False  # stop replying, to trip the feedback timeout
    control_mode: int = CONTROL_MODE_MIT  # break to fail parameter verification
    can_baud_code: int = CAN_BAUD_CODE_1MBIT
    reported_can_id: int | None = None  # what the id register says, vs. what answers
    reported_master_id: int | None = None  # which master id the feedback is sent to

    # Swaps the first-order model for a real plant: called with the decoded MIT
    # command and this motor's enable state, returning the (position, velocity,
    # torque) its encoder would now report, all in raw motor coordinates. Used
    # by the MuJoCo-backed bus, where the mechanism is rigid-body physics rather
    # than a lag; None keeps the model this class is named for.
    plant: Optional[
        Callable[[float, float, float, float, float, bool], tuple[float, float, float]]
    ] = None

    _commanded: float | None = None

    @property
    def state_nibble(self) -> int:
        if self.motor_state_override is not None:
            return self.motor_state_override
        return 1 if self.enabled else 0

    def command(
        self,
        position_rad: float,
        dt_s: float,
        velocity_rad_s: float = 0.0,
        kp: float = 0.0,
        kd: float = 0.0,
        torque_nm: float = 0.0,
    ) -> None:
        """Apply one MIT command. Extra terms are ignored by the first-order model."""
        self._commanded = position_rad
        if self.plant is not None:
            self.position, self.velocity, self.torque = self.plant(
                position_rad, velocity_rad_s, kp, kd, torque_nm, self.enabled
            )
            return
        if not self.enabled:
            return
        blend = 1.0 if self.lag_tau_s <= 0 else min(1.0, dt_s / self.lag_tau_s)
        previous = self.position
        self.position += (position_rad - self.position) * blend
        # A mechanism on its stop does not move, however hard it is asked to.
        # The velocity below therefore falls out at zero all by itself, which is
        # what a stalled axis reports.
        if self.stop_min_rad is not None:
            self.position = max(self.position, self.stop_min_rad)
        if self.stop_max_rad is not None:
            self.position = min(self.position, self.stop_max_rad)
        self.velocity = (self.position - previous) / dt_s if dt_s > 0 else 0.0

    def feedback(self) -> MotorFeedback:
        return MotorFeedback(
            motor_id=self.config.can_id & 0x0F,
            error=self.state_nibble,
            position=self.position + self.position_bias_rad,
            velocity=self.velocity,
            torque=self.torque,
            mos_temperature=self.mos_temperature,
            rotor_temperature=self.rotor_temperature,
        )


class SimulatedGimbalBus:
    """A :class:`~deploy.head.dm3507.CanBus` backed by simulated motors."""

    def __init__(
        self,
        motor_configs: dict[str, MotorConfig],
        zero_by_name: dict[str, float] | None = None,
        step_s: float = 0.005,
        plant_by_name: dict[str, Callable] | None = None,
    ) -> None:
        zero_by_name = zero_by_name or {}
        plant_by_name = plant_by_name or {}
        self.motors: dict[int, SimulatedMotor] = {}
        self.by_name: dict[str, SimulatedMotor] = {}
        for name, config in motor_configs.items():
            motor = SimulatedMotor(
                config=config,
                position=zero_by_name.get(name, 0.0),
                plant=plant_by_name.get(name),
            )
            self.motors[config.can_id] = motor
            self.by_name[name] = motor
        self._codecs = {
            config.can_id: DM3507Motor(self, config) for config in motor_configs.values()
        }
        self.step_s = step_s
        self.parser = EbyteFrameParser()
        self.sent: list[tuple[int, bytes]] = []
        self.inject_dropped_bytes = 0  # knob for the framing-desync guard
        self._replies: deque[tuple[int, bytes]] = deque()
        self.closed = False

    # -- CanBus surface -----------------------------------------------------

    def send_frame(self, can_id: int, payload: bytes) -> None:
        self.sent.append((can_id, bytes(payload)))
        if can_id == BROADCAST_ID:
            self._handle_broadcast(payload)
            return
        motor = self.motors.get(can_id)
        if motor is None:
            return
        if payload[:7] == b"\xff" * 7 and payload[7:] == bytes((CMD_ENABLE,)):
            motor.enabled = True
            return
        if payload[:7] == b"\xff" * 7 and payload[7:] == bytes((CMD_DISABLE,)):
            motor.enabled = False
            motor.velocity = 0.0
            return
        position, velocity, kp, kd, torque = self._codecs[can_id].decode_mit_command(payload)
        motor.command(position, self.step_s, velocity, kp, kd, torque)
        # A real DM3507 answers every MIT frame with its status; the control loop
        # relies on that and never asks separately while it is tracking.
        self._queue_feedback(motor)

    def poll(self, timeout: float) -> tuple[int, bytes] | None:
        if self._replies:
            if self.inject_dropped_bytes > 0:
                # A real desync shows up as the parser discarding bytes *while*
                # the loop is collecting, which is the only moment the guard can
                # observe the count change.
                self.inject_dropped_bytes -= 1
                self.parser.dropped_bytes += 1
            return self._replies.popleft()
        return None

    def receive_frame(self, timeout: float = 0.25) -> tuple[int, bytes]:
        frame = self.poll(timeout)
        if frame is None:
            raise TimeoutError("no CAN frame from the simulated bus")
        return frame

    def drain_receive_queue(self) -> None:
        self._replies.clear()
        self.parser.clear()

    def take_replies(self) -> list[tuple[int, bytes]]:
        """Everything queued for the master, emptied. For a bus served over a socket."""
        replies = list(self._replies)
        self._replies.clear()
        return replies

    def close(self) -> None:
        self.closed = True

    # -- internals ----------------------------------------------------------

    def _handle_broadcast(self, payload: bytes) -> None:
        can_id = payload[0] | (payload[1] << 8)
        motor = self.motors.get(can_id)
        if motor is None:
            return
        command = payload[2]
        if command == CMD_REQUEST_FEEDBACK:
            self._queue_feedback(motor)
        elif command == CMD_READ_REGISTER:
            self._queue_register(motor, payload[3])

    def _queue_feedback(self, motor: SimulatedMotor) -> None:
        if motor.silent:
            return
        master = (
            motor.reported_master_id
            if motor.reported_master_id is not None
            else motor.config.master_id
        )
        payload = self._codecs[motor.config.can_id].encode_feedback(motor.feedback())
        self._replies.append((master, payload))

    def _queue_register(self, motor: SimulatedMotor, register_id: int) -> None:
        if motor.silent:
            return
        value = self._register_value(motor, register_id)
        payload = (
            bytes(
                (
                    motor.config.can_id & 0xFF,
                    (motor.config.can_id >> 8) & 0xFF,
                    CMD_READ_REGISTER,
                    register_id,
                )
            )
            + value
        )
        self._replies.append((motor.config.master_id, payload))

    def _register_value(self, motor: SimulatedMotor, register_id: int) -> bytes:
        if register_id in _STRUCT_FLOAT_REGISTERS:
            return struct.pack("<f", getattr(motor.config, _STRUCT_FLOAT_REGISTERS[register_id]))
        integers = {
            RID_MASTER_ID: motor.config.master_id,
            RID_CAN_ID: (
                motor.config.can_id if motor.reported_can_id is None else motor.reported_can_id
            ),
            RID_CONTROL_MODE: motor.control_mode,
            RID_CAN_BAUD: motor.can_baud_code,
            RID_SUB_VERSION: 1,
        }
        return int(integers.get(register_id, 0)).to_bytes(4, "little")


def simulated_bus_factory(step_s: float | None = None):
    """``bus_factory`` for :class:`~deploy.head.gimbal.HeadGimbal`.

    Seeds each simulated encoder at its configured zero, so the head starts level
    and the startup pose check passes.
    """

    def factory(config):
        return SimulatedGimbalBus(
            motor_configs={name: axis.motor for name, axis in config.axes.items()},
            zero_by_name={name: (axis.zero_raw_rad or 0.0) for name, axis in config.axes.items()},
            step_s=step_s if step_s is not None else 1.0 / config.control_rate_hz,
        )

    return factory
