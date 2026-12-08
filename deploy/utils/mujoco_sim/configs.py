# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic/utils/mujoco_sim/configs.py
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

"""Configuration for the standalone G1 body MuJoCo simulation."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal, Optional

import yaml

from deploy.utils.network.network_utils import resolve_interface

WBC_VERSIONS = ["g1_29dof_default"]
MUJOCO_ROBOT_MODELS = ["auto", "dex3", "brainco"]
MATCHED_BRAINCO_SCENE = "_assets/g1_brainco_fk_matched/scene.xml"

def override_wbc_config(
    wbc_config: dict, config: "BaseConfig", missed_keys_only: bool = False
) -> dict:
    """Override WBC YAML values with dataclass values."""
    key_to_value = {
        "INTERFACE": config.interface,
        "ENV_TYPE": config.env_type,
        "VERSION": config.wbc_version,
        "SIMULATOR": config.simulator,
        "SIMULATE_DT": 1 / float(config.sim_frequency),
        "ENABLE_OFFSCREEN": config.enable_offscreen,
        "ENABLE_ONSCREEN": config.enable_onscreen,
        "ELASTIC_BAND_HEIGHT": getattr(config, "elastic_band_height", 1.0),
        "enable_waist": config.enable_waist,
        "verbose": config.verbose,
        "SHOW_SPARSE_MARKERS": getattr(config, "show_sparse_markers", False),
        "SPARSE_DEBUG_ZMQ_HOST": getattr(config, "sparse_debug_zmq_host", "localhost"),
        "SPARSE_DEBUG_ZMQ_PORT": getattr(config, "sparse_debug_zmq_port", 5557),
    }

    if missed_keys_only:
        for key in key_to_value:
            if key not in wbc_config:
                wbc_config[key] = key_to_value[key]
    else:
        for key in key_to_value:
            wbc_config[key] = key_to_value[key]

    # Sim-to-real KD gap: waist pitch (index 14) is over-damped in sim;
    # reduce KD by 10 on the real robot to avoid sluggish response
    if config.env_type == "real":
        wbc_config["MOTOR_KD"][14] = wbc_config["MOTOR_KD"][14] - 10

    return wbc_config

def override_mujoco_robot_model(wbc_config: dict, robot_model: str) -> dict:
    """Select a MuJoCo-only robot geometry without changing the WBC version."""
    if robot_model == "dex3":
        return wbc_config
    if robot_model != "brainco":
        raise ValueError(
            f"Invalid mujoco_robot_model: {robot_model}, please use one of: "
            f"{', '.join(MUJOCO_ROBOT_MODELS)}"
        )

    num_body_motors = wbc_config["NUM_MOTORS"]
    num_hand_motors = wbc_config.get("NUM_HAND_MOTORS", 0)
    effort_limits = wbc_config["motor_effort_limit_list"]
    expected_limits = num_body_motors + 2 * num_hand_motors
    if len(effort_limits) != expected_limits:
        raise ValueError(
            "Cannot select the fixed BrainCo hand model: expected "
            f"{expected_limits} effort limits, got {len(effort_limits)}"
        )

    # The legacy 43-DoF actuator order is body-through-left-wrist, left hand,
    # right arm, right hand. Keep only the 29 body limits for the fixed hands.
    right_arm_dofs = 7
    left_body_dofs = num_body_motors - right_arm_dofs
    right_arm_start = left_body_dofs + num_hand_motors
    wbc_config["motor_effort_limit_list"] = (
        effort_limits[:left_body_dofs]
        + effort_limits[right_arm_start : right_arm_start + right_arm_dofs]
    )
    wbc_config["ROBOT_SCENE"] = MATCHED_BRAINCO_SCENE
    wbc_config["NUM_HAND_MOTORS"] = 0
    wbc_config["NUM_HAND_JOINTS"] = 0
    return wbc_config

@dataclass
class BaseConfig:
    """Core configuration consumed by the G1 MuJoCo loop."""

    # WBC Configuration
    wbc_version: Literal[tuple(WBC_VERSIONS)] = "g1_29dof_default"
    """Version of the whole body controller."""

    # System Configuration
    interface: str = "sim"
    """Interface to use for the control loop. [sim, real, lo, enxe8ea6a9c4e09]"""

    simulator: str = "mujoco"
    """Simulator to use."""

    sim_frequency: int = 200
    """Frequency of the simulation loop."""

    # Robot Configuration
    enable_waist: bool = True
    """Whether to include waist joints in IK."""

    verbose: bool = True
    """Whether to print verbose output."""

    enable_offscreen: bool = False
    """Whether to enable offscreen rendering."""

    enable_onscreen: bool = True
    """Whether to enable onscreen rendering."""

    env_name: str = "default"
    """Environment name."""


    def __post_init__(self):
        self.interface, self.env_type = resolve_interface(self.interface)

    def load_wbc_yaml(self) -> dict:
        """Load and merge wbc yaml with dataclass overrides"""
        import deploy

        deploy_path = Path(os.path.dirname(deploy.__file__))
        configs_dir = deploy_path / "utils" / "mujoco_sim" / "wbc_configs"

        if self.wbc_version == "g1_29dof_default":
            config_path = str(configs_dir / "g1_29dof_default.yaml")
        else:
            raise ValueError(
                f"Invalid wbc_version: {self.wbc_version}, please use one of: " f"g1_29dof_default"
            )

        with open(config_path) as file:
            wbc_config = yaml.load(file, Loader=yaml.FullLoader)

        wbc_config = override_wbc_config(wbc_config, self)
        mujoco_robot_model = getattr(self, "mujoco_robot_model", "dex3")
        if mujoco_robot_model == "auto":
            mujoco_robot_model = "brainco"
        wbc_config = override_mujoco_robot_model(wbc_config, mujoco_robot_model)
        scene = getattr(self, "mujoco_scene", None)
        if scene is not None:
            # Scene selection does not infer or replace the selected motor layout.
            wbc_config["ROBOT_SCENE"] = str(scene.expanduser().resolve(strict=True))

        return wbc_config

@dataclass
class SimLoopConfig(BaseConfig):
    """Config for running the simulation loop."""

    mujoco_robot_model: Literal["auto", "dex3", "brainco"] = "auto"
    """auto/brainco select the matched scene; dex3 selects the stock hand model."""

    mujoco_scene: Optional[Path] = None
    """Explicit scene override for run_sim_loop; omitted preserves the selected robot scene."""

    viewer_context: Literal["native", "egl"] = "native"
    """Onscreen GLFW context API; EGL requires graphics libraries matching the installed driver."""

    remote_view_port: Optional[int] = None
    """Serve simulation snapshots/support control on 127.0.0.1; forward this port over SSH."""

    elastic_band_height: float = 1.0
    """Virtual suspension anchor Z in meters; pelvis settles slightly below it under gravity."""

    mp_start_method: str = "spawn"
    """Multiprocessing start method"""

    show_sparse_markers: bool = False
    """Show current Sparse Human target and robot five-point frames onscreen."""

    sparse_debug_zmq_host: str = "localhost"
    """Host of the controller g1_debug ZMQ publisher used by sparse markers."""

    sparse_debug_zmq_port: int = 5557
    """Port of the controller g1_debug ZMQ publisher used by sparse markers."""

    verbose: bool = False
    """Verbose output, override the base config verbose"""
