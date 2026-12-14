# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic/scripts/run_sim_loop.py
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

"""Entry point for running a MuJoCo simulation loop with the G1 robot model.

Parses a YAML-based WBC config via tyro CLI and launches the simulator with
optional onscreen or offscreen rendering.
"""

import tyro

from deploy.utils.mujoco_sim.simulator_factory import SimulatorFactory, init_channel
from deploy.utils.mujoco_sim.configs import SimLoopConfig

ArgsConfig = SimLoopConfig


def main(config: ArgsConfig):
    if config.interface not in {"lo", "lo0", "127.0.0.1"}:
        raise ValueError("MuJoCo must use --interface sim (loopback); robot network interfaces are forbidden")
    if config.remote_view_port is not None:
        if config.mujoco_robot_model not in {"auto", "brainco"} or config.mujoco_scene is not None:
            raise ValueError("Remote view requires the bundled matched BrainCo scene")
        if not 1 <= config.remote_view_port <= 65535:
            raise ValueError("Remote view port must be between 1 and 65535")
    wbc_config = config.load_wbc_yaml()
    print(f"Using MuJoCo scene: {wbc_config['ROBOT_SCENE']}")
    # NOTE: we will override the interface to local if it is not specified
    wbc_config["ENV_NAME"] = config.env_name

    if config.viewer_context == "egl" and wbc_config.get("ENABLE_ONSCREEN", True):
        import glfw

        if not glfw.init():
            raise RuntimeError("GLFW initialization failed for the EGL viewer")
        glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.EGL_CONTEXT_API)

    init_channel(config=wbc_config)
    simulator = SimulatorFactory.create_simulator(
        env_name=config.env_name,
        config=wbc_config,
        onscreen=wbc_config.get("ENABLE_ONSCREEN", True),
        offscreen=wbc_config.get("ENABLE_OFFSCREEN", False),
        enable_image_publish=False,
    )
    if config.remote_view_port is not None:
        from deploy.utils.mujoco_sim.remote_view import SimViewServer
        try:
            simulator.sim_env.remote_view = SimViewServer(simulator.sim_env.mj_model, config.remote_view_port)
        except Exception:
            simulator.close()
            raise
    # Start simulator as independent process
    SimulatorFactory.start_simulator(
        simulator,
        as_thread=False,
        enable_image_publish=False,
        mp_start_method=config.mp_start_method,
    )


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    main(config)
