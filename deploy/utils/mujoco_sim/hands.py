# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Dexterous hands the simulated robot can wear, and where their commands come from.

The G1 scene ships with Unitree **Dex3** hands (``g1/scene_43dof.xml``: 29 body
motors plus 7 per hand). The robot the team collects data with instead wears
**BrainCo Revo2** hands, whose articulated MuJoCo model lives in a separate asset,
``g1_with_brainco_hand/scene_41dof_brainco.xml`` -- 29 body motors plus 6 per hand,
with the distal phalanges coupled to their proximal joints by ``<equality>`` rather
than actuated.

The two hands differ in more than joint count, so a ``HandSpec`` carries everything
the sim needs to wear one:

* which scene to compile,
* how many motors a hand has,
* which joint each motor slot drives (``slot_joints``, in the *hand's own* wire
  order) and what each finger actuator may exert (``finger_effort_limits``, in
  *MuJoCo actuator* order -- the two orders differ for Revo2, see below),
* and where finger commands arrive from (``command_source``).

Dex3 commands ride DDS ``HandCmd_`` on ``rt/dex3/{left,right}/cmd``, published by
the C++ deploy and carrying their own per-motor gains. Revo2 has no such driver --
the hands are driven from Python by ``run_revo2_bridge.py``, which publishes finger
commands on the ZMQ ``revo2`` topic. ``Revo2CommandSubscriber`` reads that same
topic, so pointing the sim at a running bridge needs no new wire format.

Nothing here imports mujoco, so ``configs.py`` stays importable without it.
"""

from dataclasses import dataclass
import json
from typing import Optional

import numpy as np
import zmq

# Wire format shared by every deploy ZMQ topic: an ASCII topic prefix, then a
# NUL-padded JSON header, then the little-endian payload the header describes.
HEADER_SIZE = 1280

# Robot models live outside git under ``_assets/``; this is the in-tree symlink.
ROBOT_MODEL_ROOT = "deploy/data/robot_model/model_data"

_DTYPES = {
    "f32": np.float32,
    "f64": np.float64,
    "i32": np.int32,
    "i64": np.int64,
    "bool": bool,
}

# Fields carrying normalized [0, 1] finger positions, most preferred first.
# ``run_revo2_bridge`` publishes the commanded positions as
# ``revo2_full_hand_action``; ``revo2_vla_bridge`` publishes only measured
# ``revo2_state``, so accepting either lets the sim follow whichever bridge is up.
_REVO2_COMMAND_FIELDS = ("revo2_full_hand_action", "revo2_state")


@dataclass(frozen=True)
class HandSpec:
    """A dexterous hand the simulated robot can wear."""

    motors_per_hand: int
    """Actuated finger motors on one hand."""

    slot_joints: tuple[str, ...]
    """Joint each motor slot drives, without the ``left_``/``right_`` prefix.

    Ordered as the hand's own command vector is, which is what makes this the
    slot mapping and not merely a list of names.
    """

    command_source: str
    """``"dds"`` for a Unitree ``HandCmd_`` driver, ``"zmq"`` for the Revo2 bridge."""

    scene_xml: Optional[str] = None
    """Scene to compile instead of the config's, relative to the repo root.

    ``None`` keeps whatever ``ROBOT_SCENE`` the WBC YAML already names.
    """

    finger_effort_limits: tuple[float, ...] = ()
    """Torque ceiling of one hand's finger actuators, in **MuJoCo actuator order**.

    Only consulted when ``scene_xml`` replaces the scene, since that is the only
    case where the config's ``motor_effort_limit_list`` no longer fits the model.
    """

    kp: float = 0.0
    """Proportional gain for finger position control (``"zmq"`` source only).

    The ``"dds"`` source carries per-motor gains in the command message itself.
    """

    kd: float = 0.0
    """Derivative gain for finger position control (``"zmq"`` source only)."""


HANDS: dict[str, HandSpec] = {
    # The stock scene. Its joints are already named left_hand_*/right_hand_*, and
    # listing them here in njnt order reproduces exactly the indices the previous
    # substring match produced.
    "dex3": HandSpec(
        motors_per_hand=7,
        slot_joints=(
            "hand_thumb_0_joint",
            "hand_thumb_1_joint",
            "hand_thumb_2_joint",
            "hand_middle_0_joint",
            "hand_middle_1_joint",
            "hand_index_0_joint",
            "hand_index_1_joint",
        ),
        command_source="dds",
    ),
    # Slot order is the Revo2 SDK's motor order -- thumb flexion first, then thumb
    # rotation -- matching what scripts/replay_odom.py already replays recorded
    # revo2_state with. Note this is NOT the order the actuators appear in the XML
    # (which lists thumb_metacarpal before thumb_proximal); finger_effort_limits
    # below follows the actuator order instead.
    "revo2": HandSpec(
        motors_per_hand=6,
        slot_joints=(
            "thumb_proximal_joint",
            "thumb_metacarpal_joint",
            "index_proximal_joint",
            "middle_proximal_joint",
            "ring_proximal_joint",
            "pinky_proximal_joint",
        ),
        command_source="zmq",
        scene_xml=f"{ROBOT_MODEL_ROOT}/g1_with_brainco_hand/scene_41dof_brainco.xml",
        # thumb_metacarpal, thumb_proximal, index, middle, ring, pinky -- the
        # ctrlrange each <motor> declares in g1_29dof_brainco_hand.xml.
        finger_effort_limits=(0.5, 1.1, 2.0, 2.0, 2.0, 2.0),
        # Each finger joint is dominated by its armature (J = 1e-2 kg.m^2, against
        # ~1e-5 of link inertia), so kp = 10 puts the natural frequency at
        # sqrt(kp/J) = 31.6 rad/s and critical damping at 2*J*w = 0.632. The
        # finger_motor class already contributes damping 0.05, leaving kd = 0.58
        # for zeta = 1 -- measured flat, within 1% of every commanded partial
        # grasp. (kd = 0.2 is zeta = 0.4 and overshoots 11-23%; a full close hides
        # that, because there the fingers run into each other long before the
        # controller settles.) kp is bounded below by stiction rather than by
        # speed: the deadband is frictionloss/kp = 0.01 rad, and kp = 5 doubles it
        # to a visible 1.4% of a finger's travel.
        kp=10.0,
        kd=0.58,
    ),
}

HAND_NAMES = tuple(HANDS)


def get_hand_spec(hand: str) -> HandSpec:
    """Look up a hand by its ``--hand`` name."""
    if hand not in HANDS:
        raise ValueError(f"Invalid hand: {hand}, please use one of: {', '.join(HAND_NAMES)}")
    return HANDS[hand]


def override_hand_model(wbc_config: dict, hand: str) -> dict:
    """Fit ``wbc_config`` to ``hand``, leaving the default hand's config untouched."""
    spec = get_hand_spec(hand)
    if spec.scene_xml is None:
        return wbc_config

    num_body_motors = wbc_config["NUM_MOTORS"]
    num_hand_motors = wbc_config.get("NUM_HAND_MOTORS", 0)
    effort_limits = wbc_config["motor_effort_limit_list"]
    expected_limits = num_body_motors + 2 * num_hand_motors
    if len(effort_limits) != expected_limits:
        raise ValueError(
            f"Cannot fit the {hand} hand model: expected {expected_limits} effort "
            f"limits, got {len(effort_limits)}"
        )
    if len(spec.finger_effort_limits) != spec.motors_per_hand:
        raise ValueError(
            f"Hand {hand} declares {len(spec.finger_effort_limits)} finger effort "
            f"limits for {spec.motors_per_hand} motors"
        )

    # Actuators run body-through-left-wrist, left hand, right arm, right hand, so
    # swapping the hands out is a matter of splicing the two hand blocks. The body
    # limits stay at the config's values, which the WBC was tuned against, rather
    # than the new model's own ctrlrange -- the two disagree, and the BrainCo asset
    # is the tighter of the pair on the ankles and waist (35 vs 50 N.m). Setting
    # them here is only half the job, because every actuator is ctrllimited and so
    # MuJoCo clamps to the model's ctrlrange as well; DefaultEnv.init_scene widens
    # that to match. See _relax_body_ctrlrange there.
    right_arm_dofs = 7
    left_body_dofs = num_body_motors - right_arm_dofs
    right_arm_start = left_body_dofs + num_hand_motors
    wbc_config["motor_effort_limit_list"] = (
        effort_limits[:left_body_dofs]
        + list(spec.finger_effort_limits)
        + effort_limits[right_arm_start : right_arm_start + right_arm_dofs]
        + list(spec.finger_effort_limits)
    )
    wbc_config["ROBOT_SCENE"] = spec.scene_xml
    wbc_config["NUM_HAND_MOTORS"] = spec.motors_per_hand
    wbc_config["NUM_HAND_JOINTS"] = spec.motors_per_hand
    wbc_config["HAND_MOTOR_KP"] = spec.kp
    wbc_config["HAND_MOTOR_KD"] = spec.kd
    return wbc_config


def _unpack_revo2_command(raw: bytes, num_values: int) -> Optional[np.ndarray]:
    """Read normalized finger positions out of one ``revo2`` topic message.

    Walks the header's field list by name rather than assuming a layout, so the
    same reader handles every protocol version the bridges publish.
    """
    topic = b"revo2"
    if not raw.startswith(topic) or len(raw) < len(topic) + HEADER_SIZE:
        return None
    header_bytes = raw[len(topic) : len(topic) + HEADER_SIZE]
    null_index = header_bytes.find(b"\x00")
    if null_index > 0:
        header_bytes = header_bytes[:null_index]
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None

    found: dict[str, np.ndarray] = {}
    offset = len(topic) + HEADER_SIZE
    for field in header.get("fields", []):
        dtype = _DTYPES.get(field["dtype"], np.float32)
        shape = tuple(field["shape"])
        n_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if field["name"] in _REVO2_COMMAND_FIELDS:
            values = np.frombuffer(raw[offset : offset + n_bytes], dtype=dtype)
            if values.size == num_values:
                found[field["name"]] = values.astype(np.float32)
        offset += n_bytes

    for name in _REVO2_COMMAND_FIELDS:
        if name in found:
            return found[name]
    return None


class Revo2CommandSubscriber:
    """Latest finger command from a ``run_revo2_bridge.py`` publisher.

    Conflating, so a sim running slower than the bridge always reads the newest
    command instead of working through a backlog.
    """

    def __init__(self, host: str, port: int, num_values: int):
        self._num_values = num_values
        self._context = zmq.Context()
        self.socket = self._context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "revo2")
        self.socket.connect(f"tcp://{host}:{port}")
        print(f"[Revo2 Hands] Listening for finger commands on tcp://{host}:{port} (topic: revo2)")

    def latest(self) -> Optional[np.ndarray]:
        """Newest command as ``float32[num_values]``, or ``None`` if none arrived."""
        command = None
        while True:
            try:
                raw = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return command
            parsed = _unpack_revo2_command(raw, self._num_values)
            if parsed is not None:
                command = parsed

    def close(self) -> None:
        self.socket.close()
        self._context.term()
