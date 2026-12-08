# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Two-axis head gimbal: config, axis mapping, and the 200 Hz control loop.

Port of the standalone head program's control layer (``gimbal_controller.py`` +
``gimbal_runtime.py``), reduced to what a headless service needs. Deliberately
**not** ported: the quintic point-to-point profile (the service takes a
continuous target stream, which the tracking setpoint covers) and the
UUID-token + heartbeat lease (that existed because a browser tab can close; a
service with a single command stream uses a watchdog instead -- see
:class:`HeadGimbal`). The one-off operations that *were* left behind at first --
zero capture and Ebyte baud configuration -- now live in
:mod:`deploy.head.g1ctl` and :mod:`deploy.head.ebyte_config`, so nothing
here depends on the standalone program any more.

``gimbal_config.json`` (schema 2) holds the per-robot zero offsets, which are the
only record of the mechanism's alignment: there must be exactly one copy, and it
is read verbatim.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace as dataclass_replace
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator

from deploy.head.dm3507 import (
    CAN_BAUD_CODE_1MBIT,
    CONTROL_MODE_MIT,
    CanBus,
    DM3507Motor,
    EbyteSerialCAN,
    MotorConfig,
    MotorFeedback,
    open_hardware_lock,
)
from deploy.head.retarget import clamp_to_limits

__all__ = [
    "AxisConfig",
    "DEFAULT_CONFIG_PATH",
    "GimbalConfig",
    "HeadGimbal",
    "HeadState",
    "LEGACY_CONFIG_PATH",
    "LIMITS_ZERO_KEY",
    "advance_tracking_setpoint",
    "disable_all",
    "limits_measured_at_zero",
    "load_gimbal_config",
    "open_bus",
    "save_axis_limits",
    "save_zero_and_limits",
    "save_zero_offsets",
    "verify_motor_parameters",
]

# Per-robot calibration, owned by this module (written by `g1ctl.py zero`). It
# lives in $HOME rather than in the checkout for the same reason ~/.machine.json
# does: it describes *this* mechanism, so it must survive a re-clone and must
# never be committed. $HOME is also writable without sudo, which is what lets
# zero capture run as an ordinary command.
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "deploy" / "head" / "gimbal_config.json"

# Where the calibration used to live, inside the standalone head program's deploy
# tree. Kept only so a robot that has not been migrated yet gets told exactly
# what to run instead of a bare "file not found".

AXIS_NAMES = ("yaw", "pitch")

# Per-axis note left by `g1ctl.py limits`: the zero its soft limits were measured
# against. Not read by the loader -- limits work the same whether it is there or
# not -- but `g1ctl.py zero` compares it with a freshly captured zero, because
# moving the zero moves every limit with it without changing a number in the file.
LIMITS_ZERO_KEY = "limits_measured_at_zero_rad"

# How far outside a soft limit the mechanism may be *found* and still be armed.
# Releasing the axes hands them back at zero torque, and the head then settles on
# its pitch hard stop -- about +36.4 deg against a +34 soft limit, so a released
# head comes to rest *outside* its own limit as a matter of course (see
# head/README.md, "pitch 上限是 34°"). Refusing there makes `g1ctl zero` a routine
# step after every hand-back, which is the one thing it must not be: soft limits
# are joint degrees, so each fresh zero slides all four of them without changing
# a number in the file. Inside this band the bridge arms holding where the
# mechanism rests and walks the setpoint back in under the normal rate limits.
# Outside it, gravity cannot be the explanation and a stale zero can be.
TURN_RAD = 2 * math.pi

RECOVERY_MARGIN_DEG = 20.0
RECOVERY_MARGIN_RAD = math.radians(RECOVERY_MARGIN_DEG)

# Runtime headroom on the *measured* angle once the setpoint is back inside the
# limits. Separate from the band above and deliberately tight: this one catches
# the mechanism being somewhere nothing commanded it to be.
TRACKING_LIMIT_MARGIN_RAD = math.radians(2)

STATE_STARTING = "STARTING"
STATE_READY = "READY"
STATE_TRACKING = "TRACKING"
STATE_HOLDING = "HOLDING"
STATE_FAULT = "FAULT"
STATE_STOPPED = "STOPPED"

_STATE_CODES = {
    STATE_STARTING: 0,
    STATE_READY: 1,
    STATE_TRACKING: 2,
    STATE_HOLDING: 3,
    STATE_FAULT: 4,
    STATE_STOPPED: 5,
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxisConfig:
    name: str
    motor: MotorConfig
    zero_raw_rad: float | None
    sign: int
    minimum_rad: float
    maximum_rad: float
    kp: float
    kd: float
    max_speed_rad_s: float

    @property
    def limits_deg(self) -> tuple[float, float]:
        """``(min, max)`` in degrees -- schema 2 keeps these independent."""
        return math.degrees(self.minimum_rad), math.degrees(self.maximum_rad)

    def require_calibrated(self) -> float:
        if self.zero_raw_rad is None:
            raise RuntimeError(
                f"{self.name} zero is not calibrated; align the mechanism and run "
                "`python -m deploy.head.g1ctl zero --confirm-aligned`"
            )
        return self.zero_raw_rad

    def raw_to_joint(self, raw_position_rad: float) -> float:
        return self.sign * (raw_position_rad - self.require_calibrated())

    def joint_to_raw(self, joint_position_rad: float) -> float:
        raw = self.require_calibrated() + self.sign * joint_position_rad
        if not -self.motor.p_max <= raw <= self.motor.p_max:
            raise RuntimeError(
                f"{self.name} target maps to raw position {raw:.3f} rad outside "
                f"[-{self.motor.p_max:.3f}, {self.motor.p_max:.3f}]; the software "
                "zero is too close to a position wrap boundary"
            )
        return raw

    def aligned_to(self, raw_position_rad: float) -> "AxisConfig":
        """This axis with its zero moved into the turn the motor reports in.

        The DM3507 carries a multi-turn position over +-2 turns and rebuilds it
        from the single-turn encoder at every power-up, so the turn it comes back
        in is not necessarily the one the zero was captured in. A head sitting
        straight then reads +359.4 deg instead of -0.6, and the startup pose
        check refuses to arm over what looks like a stale zero -- which is how
        re-zeroing became the field workaround for a power cycle.

        The mechanism travels far less than a turn (its hard stops are ~130 deg
        apart), so which turn the reading belongs to is unambiguous: this is a
        lossless correction, not a guess. Getting it wrong is not cosmetic --
        :meth:`joint_to_raw` would command a position a whole turn away and wind
        the axis into its hard stop.

        The calibration file is left alone. Its zero is still right, modulo the
        turn this re-bases.
        """
        if self.zero_raw_rad is None:
            return self
        turns = round((raw_position_rad - self.zero_raw_rad) / TURN_RAD)
        if turns == 0:
            return self
        return dataclass_replace(self, zero_raw_rad=self.zero_raw_rad + turns * TURN_RAD)

    def within_recovery_band(self, joint_rad: float) -> bool:
        """Is a *measured* pose close enough to the soft limits to arm from?

        Asked of where the mechanism was found, never of a command -- commands
        are clamped. See :data:`RECOVERY_MARGIN_DEG` for why this is not the
        soft limit itself.
        """
        return (
            self.minimum_rad - RECOVERY_MARGIN_RAD
            <= joint_rad
            <= self.maximum_rad + RECOVERY_MARGIN_RAD
        )

    def validate_target(self, target_rad: float) -> None:
        """Raise if a target is out of range. Commands are clamped before this."""
        if not math.isfinite(target_rad):
            raise ValueError(f"{self.name} target must be finite")
        if not self.minimum_rad <= target_rad <= self.maximum_rad:
            raise ValueError(
                f"{self.name} target {math.degrees(target_rad):.2f} deg is outside "
                f"[{math.degrees(self.minimum_rad):.1f}, "
                f"{math.degrees(self.maximum_rad):.1f}] deg"
            )
        self.joint_to_raw(target_rad)


@dataclass(frozen=True)
class GimbalConfig:
    path: Path
    serial_device: str
    uart_baud: int
    minimum_tx_spacing_s: float
    axes: dict[str, AxisConfig]
    control_rate_hz: float
    feedback_timeout_s: float
    max_tracking_error_rad: float
    max_live_acceleration_rad_s2: float
    tracking_gain: float
    max_mos_temperature_c: int
    max_rotor_temperature_c: int

    @property
    def yaw_limits_deg(self) -> tuple[float, float]:
        return self.axes["yaw"].limits_deg

    @property
    def pitch_limits_deg(self) -> tuple[float, float]:
        return self.axes["pitch"].limits_deg


def align_zeros_to_reported_turn(
    config: GimbalConfig, feedback: dict[str, MotorFeedback]
) -> tuple[GimbalConfig, str]:
    """``config`` with every axis zero moved into the turn its motor reports in.

    Returns the config and a note naming the axes that moved -- empty when
    nothing did, which is the ordinary case. See :meth:`AxisConfig.aligned_to`.
    """
    axes = {name: axis.aligned_to(feedback[name].position) for name, axis in config.axes.items()}
    moved = [name for name, axis in axes.items() if axis is not config.axes[name]]
    if not moved:
        return config, ""
    note = ", ".join(
        f"{name} zero re-based {(axes[name].zero_raw_rad - config.axes[name].zero_raw_rad) / TURN_RAD:+.0f} turn"
        for name in moved
    )
    return dataclass_replace(config, axes=axes), note


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def load_gimbal_config(
    path: Path | str = DEFAULT_CONFIG_PATH,
    device: str | None = None,
    tracking_gain: float = 20.0,
) -> GimbalConfig:
    """Load the schema-2 ``gimbal_config.json`` this robot was calibrated with.

    ``device`` overrides ``transport.device``. The standalone version this was
    ported from read a ``G1_CAN_UART_PORT`` env var from inside this function;
    that hidden global is resolved by the caller instead (see
    ``run_head_bridge.main``).
    """
    path = Path(path)
    if not path.exists():
        hint = "Supply this robot's calibrated schema-2 config via DEPLOY_GIMBAL_CONFIG."
        raise FileNotFoundError(f"{path} not found. {hint}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 2:
        raise ValueError(f"{path}: unsupported gimbal configuration schema")

    transport = document["transport"]
    if transport.get("type") != "ebyte_serial":
        raise ValueError("transport.type must be ebyte_serial")
    serial_device = device or str(transport["device"])
    if not serial_device.startswith("/dev/"):
        raise ValueError("transport.device must be an absolute /dev path")
    uart_baud = int(transport["uart_baud"])
    if uart_baud not in (115200, 230400, 460800, 500000, 576000, 921600, 1000000):
        raise ValueError("transport.uart_baud is not a supported host serial rate")
    spacing_s = (
        _finite(transport.get("minimum_tx_spacing_us", 1000), "minimum_tx_spacing_us") / 1_000_000.0
    )
    if not 0.0002 <= spacing_s <= 0.01:
        raise ValueError("transport.minimum_tx_spacing_us must be in [200, 10000]")

    axes: dict[str, AxisConfig] = {}
    for name in AXIS_NAMES:
        raw_axis = document["axes"][name]
        sign = int(raw_axis["sign"])
        if sign not in (-1, 1):
            raise ValueError(f"{name}.sign must be +1 or -1")
        zero_value = raw_axis.get("zero_raw_rad")
        zero = None if zero_value is None else _finite(zero_value, f"{name}.zero_raw_rad")
        minimum = math.radians(_finite(raw_axis["min_deg"], f"{name}.min_deg"))
        maximum = math.radians(_finite(raw_axis["max_deg"], f"{name}.max_deg"))
        if minimum >= maximum:
            raise ValueError(f"{name} minimum angle must be smaller than maximum angle")
        kp = _finite(raw_axis["kp"], f"{name}.kp")
        kd = _finite(raw_axis["kd"], f"{name}.kd")
        max_speed = math.radians(_finite(raw_axis["max_speed_deg_s"], f"{name}.max_speed_deg_s"))
        if not 0 < kp <= 10:
            raise ValueError(f"{name}.kp must be greater than 0 and no more than 10")
        if not 0 < kd <= 1:
            raise ValueError(f"{name}.kd must be greater than 0 and no more than 1")
        if max_speed <= 0:
            raise ValueError(f"{name}.max_speed_deg_s must be positive")

        motor = MotorConfig(
            interface=str(raw_axis["interface"]),
            can_id=int(raw_axis["can_id"]),
            master_id=int(raw_axis["master_id"]),
        )
        if zero is not None and not -motor.p_max <= zero <= motor.p_max:
            raise ValueError(f"{name}.zero_raw_rad is outside the motor position range")
        axes[name] = AxisConfig(
            name=name,
            motor=motor,
            zero_raw_rad=zero,
            sign=sign,
            minimum_rad=minimum,
            maximum_rad=maximum,
            kp=kp,
            kd=kd,
            max_speed_rad_s=max_speed,
        )

    rate = _finite(document["control_rate_hz"], "control_rate_hz")
    timeout = _finite(document["feedback_timeout_s"], "feedback_timeout_s")
    max_accel = math.radians(
        _finite(
            document.get("max_live_acceleration_deg_s2", 360.0),
            "max_live_acceleration_deg_s2",
        )
    )
    if not 20 <= rate <= 500:
        raise ValueError("control_rate_hz must be in [20, 500]")
    if not 0.02 <= timeout <= 1:
        raise ValueError("feedback_timeout_s must be in [0.02, 1.0]")
    if max_accel <= 0:
        raise ValueError("max_live_acceleration_deg_s2 must be positive")
    if tracking_gain <= 0:
        raise ValueError("tracking_gain must be positive")

    # Cross-axis checks the standalone never made. DM firmware only reports the
    # low nibble of a motor's CAN id in its feedback (see
    # DM3507Motor.matches_feedback), so two axes whose ids differ only above that
    # nibble would have their feedback swapped -- and the tracking-error guard
    # would then compare the wrong pair and read healthy while an axis runs away.
    if len({axis.motor.can_id & 0x0F for axis in axes.values()}) != len(axes):
        raise ValueError("axes must have CAN IDs that differ in their low nibble")
    if len({axis.motor.master_id for axis in axes.values()}) != len(axes):
        raise ValueError("axes must have distinct master IDs")

    # A config can validate field-by-field and still be unrunnable: every axis
    # costs one frame per tick and frames are spaced by minimum_tx_spacing_us.
    # Keep transmit under half the period so there is time left to receive.
    transmit_s = len(axes) * spacing_s
    if transmit_s > 0.5 / rate:
        raise ValueError(
            f"transmit budget exceeded: {len(axes)} axes x "
            f"{spacing_s * 1e6:.0f} us = {transmit_s * 1e3:.2f} ms of the "
            f"{1e3 / rate:.2f} ms period at {rate:.0f} Hz; lower control_rate_hz "
            f"or minimum_tx_spacing_us"
        )

    return GimbalConfig(
        path=path,
        serial_device=serial_device,
        uart_baud=uart_baud,
        minimum_tx_spacing_s=spacing_s,
        axes=axes,
        control_rate_hz=rate,
        feedback_timeout_s=timeout,
        max_tracking_error_rad=math.radians(
            _finite(document["max_tracking_error_deg"], "max_tracking_error_deg")
        ),
        max_live_acceleration_rad_s2=max_accel,
        tracking_gain=tracking_gain,
        max_mos_temperature_c=int(document["max_mos_temperature_c"]),
        max_rotor_temperature_c=int(document["max_rotor_temperature_c"]),
    )


# ---------------------------------------------------------------------------
# Setpoint generation
# ---------------------------------------------------------------------------


def advance_tracking_setpoint(
    position_rad: float,
    velocity_rad_s: float,
    target_rad: float,
    max_speed_rad_s: float,
    max_acceleration_rad_s2: float,
    dt_s: float,
    tracking_gain: float = 20.0,
) -> tuple[float, float]:
    """Advance a continuous setpoint without restarting at zero velocity.

    The command stream is asynchronous and slower than the 200 Hz loop, so the
    setpoint is interpolated rather than stepped; the speed and acceleration
    bounds applied here are themselves a safety property.

    ``tracking_gain`` sets a following-error floor of ``v / gain`` at steady
    speed -- at 230 deg/s with the default gain of 20 the setpoint trails the
    target by ~11.5 deg no matter how high the acceleration limit is. Raise the
    gain (and the acceleration limit) if a take needs tighter tracking.
    """
    if dt_s <= 0 or max_speed_rad_s <= 0 or max_acceleration_rad_s2 <= 0:
        raise ValueError("tracking time, speed and acceleration must be positive")
    error = target_rad - position_rad
    if abs(error) < math.radians(0.01) and abs(velocity_rad_s) < math.radians(0.1):
        return target_rad, 0.0

    # The braking bound guarantees there is enough distance to stop at the target.
    braking_speed = math.sqrt(2.0 * max_acceleration_rad_s2 * abs(error))
    proportional_speed = tracking_gain * abs(error)
    target_speed = math.copysign(min(max_speed_rad_s, braking_speed, proportional_speed), error)
    velocity_step = max_acceleration_rad_s2 * dt_s
    velocity = velocity_rad_s + max(
        -velocity_step, min(velocity_step, target_speed - velocity_rad_s)
    )
    position = position_rad + velocity * dt_s
    if (target_rad - position_rad) * (target_rad - position) <= 0:
        return target_rad, 0.0
    return position, velocity


# ---------------------------------------------------------------------------
# State snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadState:
    """Thread-safe snapshot of the gimbal, for both the API and the ZMQ topic."""

    state: str
    message: str
    connected: bool
    enabled: bool
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    target_yaw_deg: float | None = None
    target_pitch_deg: float | None = None
    yaw_velocity_deg_s: float | None = None
    pitch_velocity_deg_s: float | None = None
    temperatures_c: tuple[int, int, int, int] | None = None
    motor_error: tuple[int, int] | None = None
    command_age_s: float = float("inf")
    updated_at: float = 0.0

    @property
    def state_code(self) -> int:
        return _STATE_CODES.get(self.state, -1)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class HeadGimbal:
    """Owns the CAN bus on one thread; accepts targets, publishes state.

    Lifecycle, which the watchdog replaces the standalone program's browser
    lease with:

    - :meth:`start` opens the bus, verifies the motors, **disables both axes**
      and reports ``READY``. Nothing moves until a target arrives.
    - A head found resting outside a soft limit still arms, as long as it is
      within :data:`RECOVERY_MARGIN_DEG`; the setpoint walks back inside.
    - The first :meth:`set_target` holds the measured position, enables MIT mode,
      then begins tracking -- so enabling never produces a jump. State ``ACTIVE``.
    - Going ``command_timeout_s`` without a new target disables both axes and
      returns to ``READY``. A quiet command stream is normal, not a fault; the
      next target re-enables.
    - Any guard tripping disables, drops the bus and reports ``FAULT`` with the
      reason; the worker then retries the connection so the service self-heals.
    """

    def __init__(
        self,
        config: GimbalConfig,
        command_timeout_s: float = 0.5,
        hold_timeout_s: float = 2.0,
        bus_factory: Callable[[GimbalConfig], CanBus] | None = None,
        time_fn: Callable[[], float] = time.monotonic,
        reconnect_delay_s: float = 2.0,
        take_hardware_lock: bool = True,
    ) -> None:
        if hold_timeout_s < command_timeout_s:
            raise ValueError("hold_timeout_s must be at least command_timeout_s")
        self.config = config
        self.command_timeout_s = command_timeout_s
        self.hold_timeout_s = hold_timeout_s
        self._bus_factory = bus_factory or _open_serial_bus
        self._time = time_fn
        self._reconnect_delay_s = reconnect_delay_s
        self._take_hardware_lock = take_hardware_lock
        self._lock_file = None

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._target: dict[str, float] | None = None
        self._last_command_at = 0.0
        self._setpoint: dict[str, float] | None = None
        self._setpoint_velocity: dict[str, float] | None = None
        self._enabled = False
        self._snapshot = HeadState(
            state=STATE_STARTING,
            message="not started",
            connected=False,
            enabled=False,
            updated_at=time.time(),
        )

    # -- public API ---------------------------------------------------------

    def acquire_bus(self) -> None:
        """Take the shared bus lock now, raising if another program holds it.

        Callable before :meth:`start` so a service can fail on a busy bus before
        it binds any socket. Idempotent.
        """
        if self._take_hardware_lock and self._lock_file is None:
            self._lock_file = open_hardware_lock()

    def start(self) -> None:
        """Take the bus lock, then spawn the control thread.

        The lock is acquired here, on the caller's thread, so a busy bus fails
        synchronously -- before the service binds any socket -- and is held for
        the whole process lifetime. The standalone program re-takes it on every
        reconnect, which leaves a window on each fault where another program can
        steal the bus mid-recovery; only the serial fd is reopened here.
        """
        if self._thread and self._thread.is_alive():
            return
        self.acquire_bus()
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="HeadGimbal", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None

    def __enter__(self) -> HeadGimbal:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def set_target(self, yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
        """Command a head pose. Returns the value after clamping.

        Out-of-range input is saturated at the soft limit -- never rejected,
        never scaled -- by the single safety gate in
        :func:`deploy.head.retarget.clamp_to_limits`.
        """
        if not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg)):
            raise ValueError("head target must be finite")
        yaw, pitch = clamp_to_limits(
            float(yaw_deg),
            float(pitch_deg),
            yaw_limits_deg=self.config.yaw_limits_deg,
            pitch_limits_deg=self.config.pitch_limits_deg,
        )
        yaw, pitch = float(yaw), float(pitch)
        with self._lock:
            self._target = {"yaw": math.radians(yaw), "pitch": math.radians(pitch)}
            self._last_command_at = self._time()
        return yaw, pitch

    def release(self) -> None:
        """Drop the target so the next tick disables both axes. Not a fault.

        The equivalent of the dashboard's stop button: an immediate, deliberate
        hand-back that skips the watchdog's hold stage.
        """
        with self._lock:
            self._target = None

    def state(self) -> HeadState:
        with self._lock:
            snapshot = self._snapshot
            last = self._last_command_at
            has_target = self._target is not None
        age = self._time() - last if has_target else float("inf")
        return _replace_age(snapshot, age)

    # -- worker -------------------------------------------------------------

    def _worker(self) -> None:
        while not self._stop.is_set():
            motors: dict[str, DM3507Motor] | None = None
            bus: CanBus | None = None
            try:
                bus = self._bus_factory(self.config)
                motors = {
                    name: DM3507Motor(bus, self.config.axes[name].motor) for name in AXIS_NAMES
                }
                self._connect(motors)
                self._run(motors)
            except Exception as error:  # noqa: BLE001 -- reported through the snapshot
                self._set_state(STATE_FAULT, str(error), connected=False, enabled=False)
            finally:
                if motors is not None:
                    disable_all(motors)
                if bus is not None:
                    bus.close()
                self._enabled = False
                with self._lock:
                    self._setpoint = self._setpoint_velocity = None
            if self._stop.is_set():
                break
            self._stop.wait(self._reconnect_delay_s)
        self._set_state(STATE_STOPPED, "head gimbal stopped", connected=False, enabled=False)

    def _connect(self, motors: dict[str, DM3507Motor]) -> None:
        """Verify the motors and park them disabled. Never moves the mechanism."""
        disable_all(motors)
        verify_motor_parameters(self.config, motors)

        feedback = self._read_all(motors)
        if any(item.error != 0 for item in feedback.values()):
            raise RuntimeError("motors did not report the disabled state after a disable")

        # Before anything reads an angle: a power cycle can bring the multi-turn
        # counter back in a different turn than the zero was captured in, which
        # makes a level head read 359 deg. Re-base the zero onto the reported
        # turn, so every check below -- and every command after them -- is about
        # the mechanism rather than about the counter.
        self.config, turn_note = align_zeros_to_reported_turn(self.config, feedback)

        # Startup pose sanity. A zero captured before the head was re-mounted
        # offsets every angle by a constant, and nothing else in the guard set
        # would notice: the raw range is +-4*pi, so a wrong-by-degrees zero is
        # legal everywhere. Reading a resting pose far outside the soft limits is
        # the one cheap symptom, and it is worth refusing to arm over. "Far" is
        # RECOVERY_MARGIN_DEG, not the limit itself -- a released head rests on
        # its pitch hard stop, which is already outside the soft limit.
        for name in AXIS_NAMES:
            axis = self.config.axes[name]
            resting = axis.raw_to_joint(feedback[name].position)
            if not axis.within_recovery_band(resting):
                low, high = axis.limits_deg
                raise RuntimeError(
                    f"{name} rests at {math.degrees(resting):.1f} deg, more than "
                    f"{RECOVERY_MARGIN_DEG:.0f} deg outside [{low:.0f}, {high:.0f}] -- "
                    "gravity alone cannot leave it there, so either the mechanism was "
                    f"moved by hand or the software zero in {self.config.path} is "
                    "stale. Push it back inside by hand, or re-run "
                    "`python -m deploy.head.g1ctl zero --confirm-aligned`"
                )

        self._publish(feedback, None)
        self._set_state(
            STATE_READY,
            "connected, axes disabled, waiting for a target"
            + (f" ({turn_note})" if turn_note else ""),
            connected=True,
            enabled=False,
        )

    def _run(self, motors: dict[str, DM3507Motor]) -> None:
        period = 1.0 / self.config.control_rate_hz
        last_feedback_at = {name: self._time() for name in AXIS_NAMES}
        latest = self._read_all(motors)
        next_tick = self._time()
        last_idle_poll = 0.0

        while not self._stop.is_set():
            next_tick = max(next_tick + period, self._time())
            latest, last_idle_poll = self._tick(
                motors, latest, last_feedback_at, next_tick, last_idle_poll
            )

    def _tick(
        self,
        motors: dict[str, DM3507Motor],
        latest: dict[str, MotorFeedback],
        last_feedback_at: dict[str, float],
        next_tick: float,
        last_idle_poll: float,
    ) -> tuple[dict[str, MotorFeedback], float]:
        """One control iteration. Tests drive this directly, without a thread."""
        now = self._time()
        with self._lock:
            target = self._target
            command_age = now - self._last_command_at
            setpoint = dict(self._setpoint) if self._setpoint else None

        # Stage 2: the command stream is properly gone -- disable. Not a fault.
        if self._enabled and (target is None or command_age > self.hold_timeout_s):
            disable_all(motors)
            self._enabled = False
            with self._lock:
                self._setpoint = self._setpoint_velocity = None
                # Drop the stale target too. Keeping it would re-arm the axes on
                # the very next tick and leave the watchdog flapping
                # disable/enable forever; re-arming must take a *fresh* command.
                self._target = None
            latest = self._read_all(motors)
            self._publish(latest, None)
            self._set_state(
                STATE_READY,
                f"no target for {command_age:.2f} s, axes disabled",
                connected=True,
                enabled=False,
            )
            return latest, now

        # Stage 1: a hiccup in the command stream. Freeze the target at the
        # current setpoint and stay enabled -- the setpoint then decelerates to
        # zero on its own. Disabling here instead would turn one dropped ZMQ
        # frame into a head that drops: pitch has sign -1 and gravity behind it,
        # and a disabled axis is a zero-torque axis.
        holding = self._enabled and command_age > self.command_timeout_s
        if holding and setpoint is not None:
            target = setpoint

        if target is None:
            if now - last_idle_poll >= 0.2:
                latest = self._read_all(motors)
                if any(item.error != 0 for item in latest.values()):
                    raise RuntimeError("a motor became enabled while idle")
                self._publish(latest, None)
                last_idle_poll = now
                # A successful poll IS fresh feedback. Without stamping it here,
                # idling for a few seconds leaves these timestamps stale and the
                # very first command trips a false feedback timeout.
                self._stamp(last_feedback_at)
            self._stop.wait(0.02)
            return latest, last_idle_poll

        if not self._enabled:
            latest = self._enable_holding_current_pose(motors)
            self._stamp(last_feedback_at)

        desired, velocity = self._advance(target)
        _send_position_commands(self.config, motors, desired, velocity)
        latest = self._collect_until(motors, latest, last_feedback_at, next_tick)

        now = self._time()
        stale = [
            name
            for name in AXIS_NAMES
            if now - last_feedback_at[name] > self.config.feedback_timeout_s
        ]
        if stale:
            raise TimeoutError(f"feedback timeout on {', '.join(stale)}")
        self._validate(desired, latest)
        self._publish(latest, desired)
        if holding:
            self._set_state(
                STATE_HOLDING,
                f"no target for {command_age:.2f} s, holding position",
                connected=True,
                enabled=True,
            )
        else:
            self._set_state(STATE_TRACKING, "tracking", connected=True, enabled=True)
        return latest, last_idle_poll

    def _enable_holding_current_pose(
        self, motors: dict[str, DM3507Motor]
    ) -> dict[str, MotorFeedback]:
        """Hold where the mechanism already is, then enable. Order matters.

        The starting pose may be outside a soft limit -- that is where a released
        head rests -- so this admits the same band :meth:`_connect` does. Holding
        it there is the whole point: commanding the limit instead would be a step
        input of however far out the head had fallen. ``_advance`` walks the
        setpoint back inside from here.
        """
        latest = self._read_all(motors)
        start = {
            name: self.config.axes[name].raw_to_joint(latest[name].position) for name in AXIS_NAMES
        }
        for name in AXIS_NAMES:
            axis = self.config.axes[name]
            if not axis.within_recovery_band(start[name]):
                raise RuntimeError(
                    f"{name} starts at {math.degrees(start[name]):.1f} deg, more than "
                    f"{RECOVERY_MARGIN_DEG:.0f} deg outside its software limits"
                )
        zero = {name: 0.0 for name in AXIS_NAMES}
        _send_position_commands(self.config, motors, start, zero)
        for _ in range(5):
            for motor in motors.values():
                motor.enable_mit_mode()
            time.sleep(0.002)
        latest = self._read_all(motors)
        self._validate(start, latest)
        with self._lock:
            self._setpoint = dict(start)
            self._setpoint_velocity = dict(zero)
        self._enabled = True
        return latest

    def _advance(self, target: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        period = 1.0 / self.config.control_rate_hz
        with self._lock:
            position = dict(self._setpoint or {})
            velocity = dict(self._setpoint_velocity or {})
        desired: dict[str, float] = {}
        speeds: dict[str, float] = {}
        for name in AXIS_NAMES:
            axis = self.config.axes[name]
            step, speed = advance_tracking_setpoint(
                position[name],
                velocity[name],
                target[name],
                axis.max_speed_rad_s,
                self.config.max_live_acceleration_rad_s2,
                period,
                self.config.tracking_gain,
            )
            # The setpoint can start outside a soft limit, because the axes
            # arm holding wherever the mechanism was found. Ratchet inward
            # instead of snapping to the limit: the bound is the soft limit, or
            # where the setpoint already is if that is further out. Targets are
            # always clamped, so every step moves inward and the bound follows
            # it in. With the setpoint inside the limits -- normal operation --
            # this is exactly the plain clamp it replaces.
            low = min(axis.minimum_rad, position[name])
            high = max(axis.maximum_rad, position[name])
            if step <= low:
                step, speed = low, 0.0
            elif step >= high:
                step, speed = high, 0.0
            desired[name] = step
            speeds[name] = speed
        with self._lock:
            self._setpoint = dict(desired)
            self._setpoint_velocity = dict(speeds)
        return desired, speeds

    def _collect_until(
        self,
        motors: dict[str, DM3507Motor],
        latest: dict[str, MotorFeedback],
        last_feedback_at: dict[str, float],
        deadline: float,
    ) -> dict[str, MotorFeedback]:
        bus = motors["yaw"].bus
        dropped_before = bus.parser.dropped_bytes
        by_master = {motor.config.master_id: name for name, motor in motors.items()}
        latest = dict(latest)
        while True:
            remaining = deadline - self._time()
            if remaining <= 0:
                return latest
            frame = bus.poll(remaining)
            if frame is None:
                return latest
            can_id, payload = frame
            name = by_master.get(can_id)
            if name is None or not motors[name].matches_feedback(can_id, payload):
                continue
            latest[name] = motors[name].decode_feedback(payload)
            last_feedback_at[name] = self._time()
            if bus.parser.dropped_bytes != dropped_before:
                raise RuntimeError("Ebyte serial framing lost synchronization")

    def _stamp(self, last_feedback_at: dict[str, float]) -> None:
        """Mark every axis as having just reported. Call after a `_read_all`."""
        now = self._time()
        for name in AXIS_NAMES:
            last_feedback_at[name] = now

    def _read_all(self, motors: dict[str, DM3507Motor]) -> dict[str, MotorFeedback]:
        return {
            name: motors[name].request_feedback(self.config.feedback_timeout_s)
            for name in AXIS_NAMES
        }

    def _validate(self, desired: dict[str, float], feedback: dict[str, MotorFeedback]) -> None:
        for name in AXIS_NAMES:
            axis = self.config.axes[name]
            item = feedback[name]
            if item.error != 1:
                raise RuntimeError(f"{name} left the enabled state (state={item.error:X})")
            if item.mos_temperature >= self.config.max_mos_temperature_c:
                raise RuntimeError(
                    f"{name} MOS temperature limit reached ({item.mos_temperature} C)"
                )
            if item.rotor_temperature >= self.config.max_rotor_temperature_c:
                raise RuntimeError(
                    f"{name} rotor temperature limit reached ({item.rotor_temperature} C)"
                )
            actual = axis.raw_to_joint(item.position)
            # Widened by the setpoint, which is still outside the limits while it
            # walks back in from a recovery start. This guard is about the
            # mechanism being somewhere nothing asked it to be, and the setpoint
            # is inside the limits in normal operation -- where this is the same
            # fixed band as before.
            low = min(axis.minimum_rad, desired[name]) - TRACKING_LIMIT_MARGIN_RAD
            high = max(axis.maximum_rad, desired[name]) + TRACKING_LIMIT_MARGIN_RAD
            if not low <= actual <= high:
                raise RuntimeError(
                    f"{name} at {math.degrees(actual):+.1f} deg crossed its software limit"
                )
            error = desired[name] - actual
            if abs(error) > self.config.max_tracking_error_rad:
                raise RuntimeError(
                    f"{name} tracking error {math.degrees(error):+.1f} deg exceeds "
                    f"{math.degrees(self.config.max_tracking_error_rad):.1f} deg"
                )

    # -- snapshot bookkeeping ----------------------------------------------

    def _set_state(self, state: str, message: str, *, connected: bool, enabled: bool) -> None:
        with self._lock:
            self._snapshot = _replace(
                self._snapshot,
                state=state,
                message=message,
                connected=connected,
                enabled=enabled,
                updated_at=time.time(),
            )

    def _publish(
        self, feedback: dict[str, MotorFeedback], desired: dict[str, float] | None
    ) -> None:
        yaw_axis, pitch_axis = self.config.axes["yaw"], self.config.axes["pitch"]
        yaw, pitch = feedback["yaw"], feedback["pitch"]
        with self._lock:
            self._snapshot = _replace(
                self._snapshot,
                yaw_deg=math.degrees(yaw_axis.raw_to_joint(yaw.position)),
                pitch_deg=math.degrees(pitch_axis.raw_to_joint(pitch.position)),
                target_yaw_deg=(math.degrees(desired["yaw"]) if desired else None),
                target_pitch_deg=(math.degrees(desired["pitch"]) if desired else None),
                yaw_velocity_deg_s=math.degrees(yaw_axis.sign * yaw.velocity),
                pitch_velocity_deg_s=math.degrees(pitch_axis.sign * pitch.velocity),
                temperatures_c=(
                    yaw.mos_temperature,
                    yaw.rotor_temperature,
                    pitch.mos_temperature,
                    pitch.rotor_temperature,
                ),
                motor_error=(yaw.error, pitch.error),
                updated_at=time.time(),
            )


def _replace(snapshot: HeadState, **changes: Any) -> HeadState:
    values = snapshot.__dict__.copy()
    values.update(changes)
    return HeadState(**values)


def _replace_age(snapshot: HeadState, age: float) -> HeadState:
    return _replace(snapshot, command_age_s=age)


def _open_serial_bus(config: GimbalConfig) -> CanBus:
    return EbyteSerialCAN(config.serial_device, config.uart_baud, config.minimum_tx_spacing_s)


def verify_motor_parameters(config: GimbalConfig, motors: dict[str, DM3507Motor]) -> None:
    """Check every axis's identity, control mode and CAN rate against the config.

    Shared by the control loop's connect path and the command-line tools, so a
    motor swapped onto the wrong CAN id cannot be caught by one and missed by
    the other. Reads registers only -- it never enables or moves anything.
    """
    for name in AXIS_NAMES:
        axis = config.axes[name]
        params = motors[name].read_parameters()
        if params.can_id != axis.motor.can_id or params.master_id != axis.motor.master_id:
            raise RuntimeError(f"{name} CAN ID or Master ID does not match the configuration")
        if params.control_mode != CONTROL_MODE_MIT:
            raise RuntimeError(
                f"{name} motor is in mode {params.control_mode}; expected MIT mode 1"
            )
        if params.can_baud_code != CAN_BAUD_CODE_1MBIT:
            raise RuntimeError(f"{name} motor is not configured for 1 Mbit/s")


@contextmanager
def open_bus(
    config: GimbalConfig,
    bus_factory: Callable[[GimbalConfig], CanBus] | None = None,
    take_hardware_lock: bool = True,
) -> Iterator[dict[str, DM3507Motor]]:
    """Hold the shared bus lock and the serial port for one short-lived command.

    The lock is the same ``/tmp`` flock :class:`HeadGimbal` takes, so a running
    bridge and a command-line tool cannot both drive the bus -- whichever loses
    gets an error naming the holder instead of interleaved CAN frames.

    Deliberately does *not* disable the motors on the way out: a caller that
    enabled anything is responsible for parking it, and a read-only caller must
    not perturb a state it never touched.
    """
    lock = open_hardware_lock() if take_hardware_lock else None
    bus = (bus_factory or _open_serial_bus)(config)
    try:
        yield {name: DM3507Motor(bus, config.axes[name].motor) for name in AXIS_NAMES}
    finally:
        bus.close()
        if lock is not None:
            lock.close()


def _open_for_edit(path: Path) -> dict:
    """Read the config as a document to be edited in place, not as a parsed object.

    Read-modify-write of what is on disk, not of a parsed :class:`GimbalConfig`:
    every other key -- limits, gains, transport -- has to survive untouched, and
    re-serialising a parsed object would silently drop anything this module does
    not model.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 2:
        raise ValueError(f"{path}: refusing to write into an unsupported schema")
    for name in AXIS_NAMES:
        if name not in document.get("axes", {}):
            raise ValueError(f"{path}: no {name} axis to write into")
    return document


def _replace_checked(path: Path, document: dict) -> None:
    """Atomically install ``document`` -- but only once it is known to load.

    The calibration is the one file whose corruption takes the head out of
    service, so the new text is parsed while it is still the temporary file:
    a computed value that :func:`load_gimbal_config` would reject never reaches
    ``path`` at all, and an interrupted write leaves the previous calibration
    intact rather than a truncated file.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    try:
        load_gimbal_config(temporary)
    except (OSError, ValueError, KeyError, TypeError) as error:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"refusing to write {path}: the result would not load ({error})"
        ) from error
    os.replace(temporary, path)


def save_zero_offsets(path: Path, raw_positions: dict[str, float]) -> None:
    """Write captured raw encoder positions into the config's zero fields."""
    document = _open_for_edit(path)
    for name in AXIS_NAMES:
        document["axes"][name]["zero_raw_rad"] = round(float(raw_positions[name]), 9)
    _replace_checked(path, document)


def save_axis_limits(
    path: Path,
    limits: dict[str, tuple[float, float]],
    measured_at_zero_rad: dict[str, float] | None = None,
) -> None:
    """Write measured soft limits into the config's ``min_deg``/``max_deg``.

    Also stamps, per axis, the zero those limits were measured against. Soft
    limits are joint degrees, so they only mean anything relative to a zero:
    re-capturing the zero shifts every one of them without changing a number in
    the file. That is the one way this calibration goes wrong silently, so
    ``g1ctl zero`` reads the stamp back and says so.
    """
    document = _open_for_edit(path)
    for name in AXIS_NAMES:
        if name not in limits:
            continue
        minimum, maximum = (float(value) for value in limits[name])
        document["axes"][name]["min_deg"] = round(minimum, 3)
        document["axes"][name]["max_deg"] = round(maximum, 3)
        if measured_at_zero_rad is not None and measured_at_zero_rad.get(name) is not None:
            document["axes"][name][LIMITS_ZERO_KEY] = round(float(measured_at_zero_rad[name]), 9)
    _replace_checked(path, document)


def save_zero_and_limits(
    path: Path,
    raw_positions: dict[str, float],
    limits: dict[str, tuple[float, float]],
) -> None:
    """Write both halves of a calibration in a single atomic replace.

    The zero and the soft limits are one measurement whenever they are derived
    from the same set of hard stops (:mod:`deploy.head.auto_zero`), and
    writing them as two replaces would leave a window -- however short, and
    permanently if the process dies in it -- where the file carries a new zero
    with limits measured against the old one. That is the exact inconsistency
    :data:`LIMITS_ZERO_KEY` exists to detect after the fact; here it simply
    cannot happen. The stamp is written from ``raw_positions`` because these
    limits were, by construction, measured against them.
    """
    document = _open_for_edit(path)
    for name in AXIS_NAMES:
        zero = round(float(raw_positions[name]), 9)
        minimum, maximum = (float(value) for value in limits[name])
        document["axes"][name]["zero_raw_rad"] = zero
        document["axes"][name]["min_deg"] = round(minimum, 3)
        document["axes"][name]["max_deg"] = round(maximum, 3)
        document["axes"][name][LIMITS_ZERO_KEY] = zero
    _replace_checked(path, document)


def limits_measured_at_zero(path: Path) -> dict[str, float | None]:
    """Per axis, the zero its soft limits were measured against -- or ``None``.

    ``None`` for an axis whose limits predate :mod:`deploy.head.limit_calibration`
    (or were hand-edited): unstamped means unknown, never "matches".
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    stamped: dict[str, float | None] = {}
    for name in AXIS_NAMES:
        value = document.get("axes", {}).get(name, {}).get(LIMITS_ZERO_KEY)
        stamped[name] = None if value is None else float(value)
    return stamped


def disable_all(motors: dict[str, DM3507Motor], count: int = 5) -> None:
    for _ in range(count):
        for motor in motors.values():
            try:
                motor.disable_mit_mode()
            except OSError:
                pass
        time.sleep(0.002)


def _send_position_commands(
    config: GimbalConfig,
    motors: dict[str, DM3507Motor],
    position: dict[str, float],
    velocity: dict[str, float],
) -> None:
    for name in AXIS_NAMES:
        axis = config.axes[name]
        motors[name].send_mit_command(
            position_rad=axis.joint_to_raw(position[name]),
            velocity_rad_s=axis.sign * velocity[name],
            kp=axis.kp,
            kd=axis.kd,
            torque_nm=0.0,
        )


def default_config_path() -> Path:
    """``--config`` default, overridable by ``DEPLOY_GIMBAL_CONFIG``."""
    return Path(os.environ.get("DEPLOY_GIMBAL_CONFIG", str(DEFAULT_CONFIG_PATH)))
