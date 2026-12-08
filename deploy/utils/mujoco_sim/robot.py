# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic/utils/mujoco_sim/robot.py
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

"""Legacy robot config container (deprecated -- prefer robot_model package)."""


# TODO: This class and associated configs should be deleted and instead use the robot_model package
class Robot:
    def __init__(self, config):
        self.ROBOT_TYPE = config["ROBOT_TYPE"]
        self.MOTOR2JOINT = config["MOTOR2JOINT"]
        self.JOINT2MOTOR = config["JOINT2MOTOR"]
        self.UNITREE_LEGGED_CONST = config["UNITREE_LEGGED_CONST"]
        self.MOTOR_KP = config["MOTOR_KP"]
        self.MOTOR_KD = config["MOTOR_KD"]
        # Only the hands driven without per-motor gains on the wire use these.
        self.HAND_MOTOR_KP = config.get("HAND_MOTOR_KP", 0.0)
        self.HAND_MOTOR_KD = config.get("HAND_MOTOR_KD", 0.0)

        self.WeakMotorJointIndex = config["WeakMotorJointIndex"]
        self.NUM_MOTORS = config["NUM_MOTORS"]
        self.NUM_JOINTS = config["NUM_JOINTS"]
        self.NUM_HAND_MOTORS = config.get("NUM_HAND_MOTORS", 0)  # only 43dof has hand
        self.NUM_HAND_JOINTS = config.get("NUM_HAND_JOINTS", 0)
        self.DEFAULT_DOF_ANGLES = config["DEFAULT_DOF_ANGLES"]
        self.DEFAULT_MOTOR_ANGLES = config["DEFAULT_MOTOR_ANGLES"]
        self.USE_SENSOR = config["USE_SENSOR"]
        self.MOTOR_EFFORT_LIMIT_LIST = config["motor_effort_limit_list"]
