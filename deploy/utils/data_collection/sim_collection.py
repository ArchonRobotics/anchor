# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Export actual offline C++ inference and MuJoCo observations for collection QA.

Simulation time is explicit; these packets are not real-device timestamps.
"""
import hashlib
import json
import uuid

import mujoco
import numpy as np

from deploy.scripts.model_runtime_defaults import contract_path


class SimulationCollectionStream:
    def __init__(self, path, root, model, engine, runtime_config, source, frame, track_sha, policy):
        self.model = model
        self.session = "offline-mujoco-"+uuid.uuid4().hex
        self.source = 1 if source == "reference" else 0
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, 30)]
        joints = {key: engine[key] for key in ("default_angles", "action_scale", "kp", "kd", "mujoco_to_isaaclab", "isaaclab_to_mujoco")}
        joints.update(joint_order="hardware_mujoco", joint_names=joint_names,
                      action_joint_names=[joint_names[i] for i in engine["mujoco_to_isaaclab"]])
        self.config = {
            "producer_kind": "offline_mujoco", "control_frequency": 50,
            "policy_state_schema": "anchor_policy_state_v1", "policy_state_schema_version": 1,
            "policy_state_same_tick_available": True, "policy_state_clock_id": self.session,
            "policy_state_clock_semantics": "state/publish/inference use virtual simulation time; Unix ns fields are 0 (not available)",
            "policy_state_joint_metadata_json": json.dumps(joints),
            "policy_state_acceleration_semantics": "simulated local proper acceleration; base origin and named torso imu site",
            "feedback_diagnostics_available": True, "feedback_diagnostics_schema_version": 1,
            "feedback_diagnostics_schema": "anchor_feedback_diagnostics_v1",
            "feedback_diagnostics_outputs": "feedback_reconstructed_near:180,feedback_selected_near:180,feedback_error:144",
            "feedback_deployment_session_id": self.session,
            "feedback_decoder_onnx_sha256": sha(policy["decoder"]),
            "feedback_encoder_onnx_sha256": sha(policy["encoder"]),
            "feedback_contract_sha256": sha(contract_path(policy["checkpoint"])),
            "feedback_observation_config_sha256": sha(runtime_config),
            "reference_fk_model_sha256": sha(root / "_assets/feedback_fk/g1_29dof_validated_v1.xml"),
            "error_source": source, "sparse_reference_frame": frame,
            "encoder_file": str(policy["encoder"]), "is_using_encoder": True,
            "deployment_contract": engine["deployment_contract"], "backend": engine["backend"],
            "track_sha256": track_sha,
        }
        self.file = path.open("x")
        self.write("robot_config", self.config)

    def write(self, topic, packet):
        self.file.write(json.dumps({"topic": topic, "data": packet}, allow_nan=False, separators=(",", ":"))+"\n")

    def append(self, tick, data, response, live):
        # Floating-base linear qacc is in world axes; rotate specific force
        # into its local frame. Keep the named torso sensor's own convention.
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        base_accel = rotation.reshape(3, 3).T @ (data.qacc[:3]-self.model.opt.gravity)
        stamp = round(data.time*1e9)
        packet = {
            "control_loop_type": "cpp_offline", "index": tick,
            "policy_state_schema_version": 1, "policy_state_same_tick": True,
            "state_time_monotonic_ns": stamp, "publish_time_monotonic_ns": stamp,
            "state_time_unix_ns": 0, "publish_time_unix_ns": 0,
            "body_q": data.qpos[7:].tolist(), "body_dq": data.qvel[6:].tolist(),
            "motor_torque": data.actuator_force.tolist(), "motor_error": [0]*29,
            "base_quat": data.qpos[3:7].tolist(), "base_ang_vel": data.qvel[3:6].tolist(),
            "base_accel": base_accel.tolist(),
            "body_torso_quat": data.sensor("imu_quat").data.tolist(),
            "body_torso_ang_vel": data.sensor("imu_gyro").data.tolist(),
            "body_torso_accel": data.sensor("imu_acc").data.tolist(),
            "token_state": response["token"], "feedback_state_index": [tick],
            "feedback_schema_version": [1], "feedback_diagnostics_valid": [1],
            "feedback_control_tick": [tick], "feedback_error_source": [self.source],
            "feedback_inference_time_s": [data.time],
            "feedback_deployment_session_id": self.session,
            "feedback_decoder_input": response["decoder_input"],
            "feedback_raw_action": response["action"], "feedback_clipped_action": response["clipped_action"],
            "feedback_q_target": response["q_target"],
            "sparse_has_live_window": [int(live)],
            **{key: response[key] for key in ("feedback_reconstructed_near", "feedback_selected_near", "feedback_error")},
        }
        self.write("g1_debug", packet)

    def close(self):
        self.file.close()
