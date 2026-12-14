# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Heads the simulated robot can wear, and where their commands come from.

The stock G1 scenes carry the head as fixed geometry on ``torso_link`` -- there is
nothing to drive and nothing to register. The Archon robot instead mounts a
two-axis (yaw, pitch) gimbal head, whose MuJoCo model lives in
``g1_archon/scene_43dof_brainco_gimbal_head.xml``: the same 29 body motors and
the same BrainCo Revo2 hands as ``--hand revo2``, plus two DM3507 head motors
appended *after* the fingers, so every existing actuator and qpos index is
unchanged and only the tail of each array grows.

This mirrors :mod:`deploy.utils.mujoco_sim.hands`: a ``HeadSpec`` carries the
scene to compile, the joints the two motor slots drive, what each may exert, and
where commands arrive from. Commands are the ``head_gimbal_command`` topic that
``deploy/head/run_head_bridge.py`` already consumes on the real robot, so
pointing the sim at whatever drives the real head (the operator dashboard, a
retargeted BVH track) needs no new wire format -- exactly the trick
``Revo2CommandSubscriber`` plays for the fingers.

Because the gimbal scene *is* a BrainCo-hand scene, ``--head gimbal`` only makes
sense with ``--hand revo2``; asking for anything else is rejected rather than
left to fail later as a missing finger joint.

Nothing here imports mujoco, so ``configs.py`` stays importable without it (the
sibling ``hands.py`` keeps the same property).
"""

from dataclasses import dataclass
import pathlib
from typing import Optional

import numpy as np
import zmq

from deploy.head.can_over_zmq import CAN_BUS_PORT
from deploy.utils.mujoco_sim.hands import ROBOT_MODEL_ROOT

# Defaults of the head bridge's command socket (see run_head_bridge.py). The
# publisher binds; every consumer, this one included, connects.
HEAD_COMMAND_HOST = "localhost"
HEAD_COMMAND_PORT = 5565


@dataclass(frozen=True)
class HeadSpec:
    """A head the simulated robot can wear."""

    joints: tuple[str, ...] = ()
    """Joint each motor slot drives, ordered as the command vector is.

    Empty for a head that is fixed geometry, which is also what makes
    ``num_head_dof`` zero and every head code path a no-op.
    """

    axis_names: tuple[str, ...] = ()
    """What ``gimbal_config.json`` calls each joint, parallel to ``joints``.

    Only the bridge-driven path needs it: that is where MuJoCo joints have to be
    matched up with the calibrated axes the real mechanism is described by.
    """

    command_source: str = "none"
    """``"zmq"`` for the head bridge's command topic, ``"none"`` for fixed geometry."""

    scene_xml: Optional[str] = None
    """Scene to compile instead of the config's, relative to the repo root.

    ``None`` keeps whatever ``ROBOT_SCENE`` the hand (or the YAML) already named.
    """

    effort_limits: tuple[float, ...] = ()
    """Torque ceiling of each head actuator, in **MuJoCo actuator order**.

    Appended to ``motor_effort_limit_list`` -- the head actuators come last in the
    model, after both hands, which is what makes appending the whole change.
    """

    kp: float = 0.0
    """Proportional gain for head position control, N.m/rad."""

    kd: float = 0.0
    """Derivative gain for head position control, N.m.s/rad."""


HEADS: dict[str, HeadSpec] = {
    # The stock G1 head: a mesh bolted to torso_link, no joints, no actuators.
    "fixed": HeadSpec(),
    # Slot order is the wire's: deploy/head/wire.py packs head_target as
    # [yaw, pitch] and retarget.py defines yaw positive to the left, pitch
    # positive downward -- which is what the model's axis="0 0 1" / axis="0 1 0"
    # already produce, so no sign flip belongs anywhere on this path.
    "gimbal": HeadSpec(
        joints=("head_yaw_joint", "head_pitch_joint"),
        axis_names=("yaw", "pitch"),
        command_source="zmq",
        scene_xml=f"{ROBOT_MODEL_ROOT}/g1_archon/scene_43dof_brainco_gimbal_head.xml",
        # The ctrlrange each <motor> declares, which is the DM3507's t_max.
        effort_limits=(5.0, 5.0),
        # Only --head-source command uses these; under --head-source bridge the
        # DM3507's own kp/kd out of gimbal_config.json are what act, and these are
        # not in the loop at all.
        #
        # Each head joint carries J = 1.00e-2 kg.m^2, measured off the model's own
        # mass matrix. The 1e-2 armature is now essentially all of it: the MJCF's
        # link masses are 0.01 kg PLACEHOLDERS until the parts are weighed, so the
        # shells contribute ~1e-5. Critical damping is 2*sqrt(kp*J) = 1.41 and the
        # head_motor class already contributes 0.05, which is where kd = 1.6 comes
        # from. Re-measured at the config's 200 Hz against a base frozen dof by dof
        # (a welded torso is not enough -- the weld has finite stiffness and the
        # unheld legs make it buzz, which a 0.01 kg.m^2 head reads as real torque):
        # droop below 1e-5 deg holding zero, no overshoot on a step to the pitch
        # stop, 66 ms 10-90% rise.
        #
        # ⚠ Those numbers are FLATTERED by the placeholder masses. Pitch now hangs
        # 0.0017 N.m of weight off its axis against the class's 0.02 frictionloss,
        # so a RELEASED head does not move at all -- measured 0.000 deg from +10
        # over 3 s, where the real one falls onto its +36.4 stop and the bridge has
        # to arm off it. Nothing on this path depends on that, but a hand-back or a
        # recovery validated in simulation is validating the wrong mechanism until
        # the head is weighed and these masses are real.
        kp=50.0,
        kd=1.6,
    ),
}

HEAD_NAMES = tuple(HEADS)


def resolve_gimbal_config_path(configured: str = "") -> pathlib.Path:
    """Where the simulated mechanism reads its calibration, or say so and stop.

    Resolved at config time, before anything opens a MuJoCo window: raising this
    once the passive viewer is up orphans its GL thread and the process dies in
    the driver with a segfault instead of printing the message.
    """
    from deploy.head.gimbal import default_config_path

    path = pathlib.Path(configured) if configured else default_config_path()
    if not path.exists():
        raise FileNotFoundError(
            f"--head-source bridge needs the gimbal calibration at {path}, which does "
            f"not exist. It is written by `python -m deploy.head.g1ctl zero`; pass "
            f"--head-gimbal-config, set DEPLOY_GIMBAL_CONFIG, or point at "
            f"deploy/tests/gimbal_config_sample.json to try it out."
        )
    return path


def get_head_spec(head: str) -> HeadSpec:
    """Look up a head by its ``--head`` name."""
    if head not in HEADS:
        raise ValueError(f"Invalid head: {head}, please use one of: {', '.join(HEAD_NAMES)}")
    return HEADS[head]


def override_head_model(
    wbc_config: dict,
    head: str,
    hand: str,
    head_source: str = "command",
    gimbal_config: str = "",
) -> dict:
    """Fit ``wbc_config`` to ``head``, leaving the fixed head's config untouched.

    Runs *after* ``override_hand_model`` and overrides the scene it chose: the
    gimbal model is that same BrainCo-hand robot with a head added, so the hand's
    finger limits and gains carry over untouched and only the two head actuators
    are new.
    """
    spec = get_head_spec(head)
    if spec.scene_xml is None:
        return wbc_config
    if hand != "revo2":
        raise ValueError(
            f"--head {head} needs --hand revo2: the gimbal head model wears BrainCo "
            f"Revo2 hands, and --hand {hand} would leave the sim looking for "
            f"{hand} finger joints the scene does not have."
        )
    if len(spec.effort_limits) != len(spec.joints):
        raise ValueError(
            f"Head {head} declares {len(spec.effort_limits)} effort limits for "
            f"{len(spec.joints)} joints"
        )

    # The head actuators come after both hands, so the whole splice is an append.
    wbc_config["motor_effort_limit_list"] = list(wbc_config["motor_effort_limit_list"]) + list(
        spec.effort_limits
    )
    wbc_config["ROBOT_SCENE"] = spec.scene_xml
    wbc_config["NUM_HEAD_MOTORS"] = len(spec.joints)
    wbc_config["HEAD_MOTOR_KP"] = spec.kp
    wbc_config["HEAD_MOTOR_KD"] = spec.kd
    if head_source == "bridge":
        # Fail here, at CLI-parse time, rather than half way through building a sim.
        wbc_config["HEAD_GIMBAL_CONFIG"] = str(resolve_gimbal_config_path(gimbal_config))
    return wbc_config


class HeadCommandSubscriber:
    """Latest head target from whatever drives ``head_gimbal_command``.

    Conflating, so a sim running slower than the publisher always reads the newest
    target instead of working through a backlog -- the same policy
    ``Revo2CommandSubscriber`` uses for the fingers.
    """

    def __init__(self, host: str, port: int):
        from deploy.head.wire import COMMAND_TOPIC

        self._context = zmq.Context()
        self.socket = self._context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, COMMAND_TOPIC)
        self.socket.connect(f"tcp://{host}:{port}")
        print(
            f"[Gimbal Head] Listening for head targets on tcp://{host}:{port} "
            f"(topic: {COMMAND_TOPIC})"
        )

    def latest(self) -> Optional[tuple[np.ndarray, bool]]:
        """Newest ``([yaw, pitch] in radians, engaged)``, or ``None`` if none arrived.

        Degrees are the wire's unit everywhere on the head path (gimbal_config.json,
        retarget.py, the dashboard); radians start here, where MuJoCo does.
        """
        from deploy.head.wire import unpack_head_command

        latest = None
        while True:
            try:
                raw = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return latest
            command = unpack_head_command(raw)
            if command is not None:
                latest = (
                    np.radians([command.yaw_deg, command.pitch_deg]).astype(float),
                    bool(command.engage),
                )

    def close(self) -> None:
        self.socket.close()
        self._context.term()


class MujocoGimbalBus:
    """The head mechanism, answering CAN frames from a real ``run_head_bridge``.

    This is the other half of :mod:`deploy.head.can_over_zmq`: the bridge runs
    its true 200 Hz loop, its soft limits, its arming sequence and its watchdog,
    and puts MIT command frames on a socket instead of a serial port; this class
    is what a DM3507 pair would do with them. The frame protocol itself is not
    reimplemented -- ``SimulatedGimbalBus`` already speaks it, and is reused with
    its first-order model swapped for MuJoCo through the motor ``plant`` hook.

    The motor's inner loop runs **here**, once per simulation step, against the
    live MuJoCo encoder -- which is where it runs on hardware too, and why a
    lagging socket degrades tracking rather than silently changing the control
    law. ``gimbal_config.json`` is read verbatim, so the zero offsets, the axis
    signs and the per-axis kp/kd under test are the ones the robot will use.
    """

    def __init__(self, config, axis_names: tuple[str, ...], port: int = CAN_BUS_PORT):
        from deploy.head.can_over_zmq import CanFrameServer
        from deploy.head.sim import SimulatedGimbalBus

        self.config = config
        self.axis_names = axis_names
        self.axes = [config.axes[name] for name in axis_names]
        # An uncalibrated axis simulates around zero, the same fallback
        # ``simulated_bus_factory`` makes, so the sim is usable before the
        # mechanism this config describes has ever been zeroed.
        self.zeros = np.array([axis.zero_raw_rad or 0.0 for axis in self.axes], dtype=float)
        self.signs = np.array([axis.sign for axis in self.axes], dtype=float)
        self.torque_limits = np.array([axis.motor.t_max for axis in self.axes], dtype=float)

        self._position = self.zeros.copy()  # raw motor coordinates
        self._velocity = np.zeros(len(self.axes))
        self._torque = np.zeros(len(self.axes))
        self._command = np.zeros((len(self.axes), 5))  # p_des, v_des, kp, kd, tau_ff

        self._bus = SimulatedGimbalBus(
            motor_configs={name: config.axes[name].motor for name in axis_names},
            zero_by_name={name: (config.axes[name].zero_raw_rad or 0.0) for name in axis_names},
            step_s=1.0 / config.control_rate_hz,
            plant_by_name={name: self._make_plant(slot) for slot, name in enumerate(axis_names)},
        )
        self._motors = [self._bus.by_name[name] for name in axis_names]
        self._server = CanFrameServer(port=port)
        self.port = port
        print(
            f"[Gimbal Head] Serving the head's CAN bus on tcp://*:{port} "
            f"({', '.join(axis_names)}); drive it with "
            f"`python -m deploy.head.run_head_bridge --mujoco`"
        )

    # -- the motor's own inner loop ----------------------------------------- #

    def _make_plant(self, slot: int):
        """Latch one axis's MIT command and report what its encoder reads now.

        Latching rather than integrating is the faithful part: a DM3507 keeps
        applying the last command it was given until a new frame arrives, at its
        own rate, so the torque is computed in :meth:`torques` against fresh
        state and not once per frame against stale state.
        """

        def plant(position_rad, velocity_rad_s, kp, kd, torque_nm, _enabled):
            self._command[slot] = (position_rad, velocity_rad_s, kp, kd, torque_nm)
            return self._position[slot], self._velocity[slot], self._torque[slot]

        return plant

    def update_state(self, joint_position, joint_velocity) -> None:
        """Hand the mechanism this step's MuJoCo state, in joint coordinates."""
        # raw = zero + sign * joint, which is AxisConfig.joint_to_raw inverted --
        # the same mapping the bridge applies on the way out, so a mis-set sign or
        # a stale zero shows up in simulation exactly as it would on the robot.
        self._position = self.zeros + self.signs * np.asarray(joint_position, dtype=float)
        self._velocity = self.signs * np.asarray(joint_velocity, dtype=float)
        # Push it into the motors as well, not only into the MIT reply path. A
        # real encoder answers whoever asks; ours is asked two ways, and only one
        # of them goes through the plant hook -- a *broadcast feedback request*
        # (StopProbe.arm, `g1ctl status`, the bridge's idle poll) is answered
        # straight from SimulatedMotor.position. Leaving that seeded at the
        # configured zero made every such read report a head sitting at zero
        # wherever it actually was, which is how `auto-zero` came to capture a
        # hold pose 36 deg away from the mechanism and abort on its own push
        # guard the moment a real measurement arrived.
        for slot, motor in enumerate(self._motors):
            motor.position = float(self._position[slot])
            motor.velocity = float(self._velocity[slot])
            motor.torque = float(self._torque[slot])

    def service(self) -> None:
        """Answer every CAN frame waiting. Call after :meth:`update_state`."""
        self._server.service(self._bus.send_frame, self._bus.take_replies)

    def torques(self) -> np.ndarray:
        """This step's joint torques, from the DM3507's MIT law.

        ``tau = tau_ff + kp (p_des - p) + kd (v_des - v)``, clipped to the motor's
        ``t_max`` and zero on a disabled axis -- which is why releasing the head
        drops it here as it does on the bench.
        """
        desired, velocity, kp, kd, feedforward = self._command.T
        raw = feedforward + kp * (desired - self._position) + kd * (velocity - self._velocity)
        raw = np.where(
            [motor.enabled for motor in self._motors],
            np.clip(raw, -self.torque_limits, self.torque_limits),
            0.0,
        )
        self._torque = raw
        return self.signs * raw

    @property
    def bus_master_seen(self) -> bool:
        """Has a bridge ever put a frame on this bus?"""
        return self._server.master_seen

    def close(self) -> None:
        self._server.close()
