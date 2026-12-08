# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warp as wp


import soma_retargeter.utils.io_utils as io_utils
import soma_retargeter.utils.pose_utils as pose_utils

from soma_retargeter.animation.skeleton import Skeleton, SkeletonInstance
from soma_retargeter.animation.animation_buffer import AnimationBuffer


class HumanToRobotScaler:
    """
    Scale and map human motion to robot-aligned effectors.
    """
    def __init__(self, skeleton: Skeleton, human_height, config_file, scale_mode: str | None = None):
        config = io_utils.load_json(config_file)
        self.robot_type = config['robot_type']
        self.skeleton = skeleton
        self.scale_mode = scale_mode or config.get('scale_mode', 'pelvis_relative')
        segment_modes = (
            'parent_relative_segment',
            'parent_relative_segment_anchor',
            'parent_relative_segment_anchor_root_oriented',
            'parent_relative_segment_pelvis_anchor',
            'parent_relative_segment_anchor_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative_aligned',
        )
        pelvis_relative_segment_modes = (
            'parent_relative_segment_anchor_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative_aligned',
        )
        aligned_pelvis_relative_segment_modes = (
            'parent_relative_segment_anchor_arm_pelvis_relative_aligned',
        )
        if self.scale_mode not in ('pelvis_relative', 'parent_relative', *segment_modes):
            raise ValueError(f"[ERROR]: Unknown scale_mode [{self.scale_mode}].")

        ratio = human_height / config['human_height_assumption']
        raw_joint_scales = dict(config.get('joint_scales', {}))
        joint_scales = dict(raw_joint_scales)
        for key in joint_scales.keys():
            joint_scales[key] *= ratio
        self.human_root_name = config.get('human_root_name', 'Hips')
        raw_root_scale = config.get('root_scale', raw_joint_scales.get(self.human_root_name, 1.0))
        self.root_scale = float(raw_root_scale) * ratio
        if self.human_root_name not in joint_scales:
            joint_scales[self.human_root_name] = self.root_scale

        segment_transforms = config.get('joint_segment_transforms', {})
        segment_scales = {
            name: float(entry.get('scale', 1.0)) * ratio
            for name, entry in segment_transforms.items()
        }
        segment_align_quats = {
            name: wp.normalize(wp.quat(*entry.get('align_quat', [0.0, 0.0, 0.0, 1.0])))
            for name, entry in segment_transforms.items()
        }
        segment_mode_ids = {}
        segment_anchor_offsets = {}
        for name, entry in segment_transforms.items():
            mode = entry.get('mode', 'align_scale')
            if mode == 'align_scale':
                segment_mode_ids[name] = 0
            elif mode == 'fixed_anchor':
                segment_mode_ids[name] = (
                    2 if self.scale_mode == 'parent_relative_segment_anchor_root_oriented'
                    else 1
                )
            elif mode == 'fixed_pelvis_anchor':
                segment_mode_ids[name] = 3
            else:
                raise ValueError(f"[ERROR]: Unknown segment transform mode [{mode}] for joint [{name}].")
            segment_anchor_offsets[name] = wp.vec3(*entry.get('anchor_offset', [0.0, 0.0, 0.0]))
        pelvis_relative_joint_scales = {
            name: float(value) * ratio
            for name, value in config.get('pelvis_relative_joint_scales', {}).items()
        }
        pelvis_relative_joint_align_quats = {
            name: wp.normalize(wp.quat(*value))
            for name, value in config.get('pelvis_relative_joint_align_quats', {}).items()
        }
        pelvis_relative_scale_joints = set(config.get('pelvis_relative_scale_joints', []))
        pelvis_relative_scale_joints.update(pelvis_relative_joint_scales.keys())

        joint_offsets = {}
        joint_offset_data = config['joint_offsets']
        for joint_name, entry in joint_offset_data.items():
            t_offset, q_offset = entry
            joint_offsets[joint_name] = wp.transform(
                wp.vec3(*t_offset),
                wp.normalize(wp.quat(*q_offset)))

        joint_offsets["LeftToeBase"] = joint_offsets["LeftToe"]
        joint_offsets["RightToeBase"] = joint_offsets["RightToe"]

        joint_parents = config['joint_parents']
        if self.scale_mode in segment_modes:
            mapped_scale_keys = {self.human_root_name: self.root_scale}
            mapped_scale_keys.update({
                name: segment_scales[name]
                for name in segment_scales.keys()
                if name in self.skeleton.joint_names
            })
            mapped_scale_keys.update({
                name: pelvis_relative_joint_scales[name]
                for name in pelvis_relative_scale_joints
                if name in pelvis_relative_joint_scales and name in self.skeleton.joint_names
            })
            self.mapped_joints = self._topologically_order_mapped_joints(mapped_scale_keys, joint_parents)
        elif self.scale_mode == 'parent_relative':
            self.mapped_joints = self._topologically_order_mapped_joints(joint_scales, joint_parents)
        else:
            self.mapped_joints = [name for name in self.skeleton.joint_names if name in joint_scales.keys()]
        self.mapped_joint_indices = wp.array([self.skeleton.joint_index(name) for name in self.mapped_joints], dtype=wp.int32)
        self.mapped_joint_scales = wp.array([
            joint_scales.get(name, self.root_scale if name == self.human_root_name else segment_scales.get(name, 1.0))
            for name in self.mapped_joints
        ], dtype=wp.float32)
        self.mapped_joint_offsets = wp.array([joint_offsets[name] for name in self.mapped_joints], dtype=wp.transform)

        self.mapped_joint_parents = [
            -1 if not joint_parents.get(name, "") or joint_parents[name] not in self.mapped_joints
            else self.mapped_joints.index(joint_parents[name])
            for name in self.mapped_joints]
        self.mapped_joint_parent_indices = wp.array(self.mapped_joint_parents, dtype=wp.int32)
        self.mapped_joint_segment_scales = wp.array([
            self.root_scale if self.mapped_joint_parents[i] < 0 else segment_scales.get(name, 1.0)
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.float32)
        self.mapped_joint_segment_align_quats = wp.array([
            wp.quat(0.0, 0.0, 0.0, 1.0) if self.mapped_joint_parents[i] < 0
            else segment_align_quats.get(name, wp.quat(0.0, 0.0, 0.0, 1.0))
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.quat)
        self.mapped_joint_segment_modes = wp.array([
            0 if self.mapped_joint_parents[i] < 0 else segment_mode_ids.get(name, 0)
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.int32)
        self.mapped_joint_segment_anchor_offsets = wp.array([
            wp.vec3(0.0, 0.0, 0.0) if self.mapped_joint_parents[i] < 0
            else segment_anchor_offsets.get(name, wp.vec3(0.0, 0.0, 0.0))
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.vec3)
        self.mapped_joint_pelvis_relative_modes = wp.array([
            2 if (
                self.scale_mode in aligned_pelvis_relative_segment_modes
                and self.mapped_joint_parents[i] >= 0
                and name in pelvis_relative_scale_joints
                and name in pelvis_relative_joint_scales
                and name in pelvis_relative_joint_align_quats
            ) else 1 if (
                self.scale_mode in pelvis_relative_segment_modes
                and self.mapped_joint_parents[i] >= 0
                and name in pelvis_relative_scale_joints
                and name in pelvis_relative_joint_scales
            ) else 0
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.int32)
        self.mapped_joint_pelvis_relative_scales = wp.array([
            pelvis_relative_joint_scales.get(name, self.root_scale if self.mapped_joint_parents[i] < 0 else 1.0)
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.float32)
        self.mapped_joint_pelvis_relative_align_quats = wp.array([
            wp.quat(0.0, 0.0, 0.0, 1.0) if self.mapped_joint_parents[i] < 0
            else pelvis_relative_joint_align_quats.get(name, wp.quat(0.0, 0.0, 0.0, 1.0))
            for i, name in enumerate(self.mapped_joints)
        ], dtype=wp.quat)

    def _topologically_order_mapped_joints(self, joint_scales: dict, joint_parents: dict):
        mapped_set = {name for name in self.skeleton.joint_names if name in joint_scales.keys()}
        ordered = []
        visiting = set()
        visited = set()

        def visit(name):
            if name in visited:
                return
            if name in visiting:
                raise ValueError(f"[ERROR]: Cycle detected in joint_parents at [{name}].")
            visiting.add(name)
            parent = joint_parents.get(name, "")
            if parent and parent in mapped_set:
                visit(parent)
            visiting.remove(name)
            visited.add(name)
            ordered.append(name)

        for name in self.skeleton.joint_names:
            if name in mapped_set:
                visit(name)

        return ordered

    def effector_names(self):
        """
        Return the list of mapped joint names used as effectors.

        Returns:
            list[str]: Names of joints for which effectors are computed.
        """
        return self.mapped_joints

    def compute_effectors_from_skeleton(self, skeleton_instance: SkeletonInstance, scale_animation: bool):
        """
        Compute scaled effectors from a single skeleton instance.

        The method computes global joint transforms from the skeleton instance,
        then applies per-joint scaling and offsets to produce effector
        transforms in world space.

        Args:
            skeleton_instance: SkeletonInstance whose skeleton must match the scaler's ``skeleton``.
            scale_animation: Whether to apply per-joint scaling when computing
                effectors. If False, only height scaling is applied.

        Returns:
            np.ndarray: Array of effector transforms (one per mapped joint) in the
            layout ``(num_mapped_joints, wp.transform)``.

        Raises:
            ValueError: If ``skeleton_instance.skeleton`` does not match the scaler's ``skeleton``.
        """
        if skeleton_instance.skeleton != self.skeleton:
            raise ValueError("[ERROR]: SkeletonInstance.skeleton is not equal to self.skeleton.")

        @wp.kernel
        def compute_global_pose_kernel(
            in_num_joints     : wp.int32,
            in_root_tx        : wp.transform,
            in_parent_indices : wp.array(dtype=wp.int32),
            in_local_pose     : wp.array(dtype=wp.transform),
            out_result        : wp.array(dtype=wp.transform)
        ):
            pose_utils.wp_compute_global_pose(in_num_joints, in_root_tx, in_parent_indices, in_local_pose, out_result)

        @wp.kernel
        def compute_scaled_effectors_pelvis_relative_kernel(
            in_num_mapped_joints    : wp.int32,
            in_global_pose          : wp.array(dtype=wp.transform),
            in_mapped_joint_indices : wp.array(dtype=wp.int32),
            in_mapped_joint_scales  : wp.array(dtype=wp.float32),
            in_mapped_joint_offsets : wp.array(dtype=wp.transform),
            in_scale_animation      : wp.bool,
            out_result              : wp.array(dtype=wp.transform)
        ):
            HumanToRobotScaler.wp_compute_scaled_effectors_pelvis_relative(
                in_num_mapped_joints, in_global_pose, in_mapped_joint_indices,
                in_mapped_joint_scales, in_mapped_joint_offsets, in_scale_animation, out_result)

        @wp.kernel
        def compute_scaled_effectors_parent_relative_kernel(
            in_num_mapped_joints     : wp.int32,
            in_global_pose           : wp.array(dtype=wp.transform),
            in_mapped_joint_indices  : wp.array(dtype=wp.int32),
            in_mapped_joint_parents  : wp.array(dtype=wp.int32),
            in_mapped_joint_scales   : wp.array(dtype=wp.float32),
            in_mapped_joint_offsets  : wp.array(dtype=wp.transform),
            in_scale_animation       : wp.bool,
            out_result               : wp.array(dtype=wp.transform)
        ):
            HumanToRobotScaler.wp_compute_scaled_effectors_parent_relative(
                in_num_mapped_joints, in_global_pose, in_mapped_joint_indices, in_mapped_joint_parents,
                in_mapped_joint_scales, in_mapped_joint_offsets, in_scale_animation, out_result)

        @wp.kernel
        def compute_scaled_effectors_parent_relative_segment_kernel(
            in_num_mapped_joints           : wp.int32,
            in_global_pose                 : wp.array(dtype=wp.transform),
            in_mapped_joint_indices        : wp.array(dtype=wp.int32),
            in_mapped_joint_parents        : wp.array(dtype=wp.int32),
            in_mapped_joint_segment_scales : wp.array(dtype=wp.float32),
            in_mapped_joint_align_quats    : wp.array(dtype=wp.quat),
            in_mapped_joint_segment_modes  : wp.array(dtype=wp.int32),
            in_mapped_joint_anchor_offsets : wp.array(dtype=wp.vec3),
            in_mapped_joint_pelvis_modes   : wp.array(dtype=wp.int32),
            in_mapped_joint_pelvis_scales  : wp.array(dtype=wp.float32),
            in_mapped_joint_pelvis_align_quats : wp.array(dtype=wp.quat),
            in_mapped_joint_offsets        : wp.array(dtype=wp.transform),
            in_scale_animation             : wp.bool,
            out_result                     : wp.array(dtype=wp.transform)
        ):
            HumanToRobotScaler.wp_compute_scaled_effectors_parent_relative_segment(
                in_num_mapped_joints, in_global_pose, in_mapped_joint_indices, in_mapped_joint_parents,
                in_mapped_joint_segment_scales, in_mapped_joint_align_quats,
                in_mapped_joint_segment_modes, in_mapped_joint_anchor_offsets,
                in_mapped_joint_pelvis_modes, in_mapped_joint_pelvis_scales,
                in_mapped_joint_pelvis_align_quats,
                in_mapped_joint_offsets, in_scale_animation, out_result)

        wp_global_pose = wp.array([wp.transform_identity()] * skeleton_instance.num_joints, dtype=wp.transform)
        wp.launch(
            compute_global_pose_kernel,
            dim=1,
            inputs=[
                skeleton_instance.num_joints,
                skeleton_instance.xform,
                wp.array(skeleton_instance.parent_indices, dtype=wp.int32),
                wp.array(skeleton_instance.local_transforms, dtype=wp.transform)],
                outputs=[wp_global_pose])

        wp_effectors = wp.array([wp.transform_identity()] * len(self.mapped_joint_indices), dtype=wp.transform)
        if self.scale_mode in (
            'parent_relative_segment',
            'parent_relative_segment_anchor',
            'parent_relative_segment_anchor_root_oriented',
            'parent_relative_segment_pelvis_anchor',
            'parent_relative_segment_anchor_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative_aligned',
        ):
            wp.launch(
                compute_scaled_effectors_parent_relative_segment_kernel,
                dim=1,
                inputs=[
                    len(self.mapped_joint_indices),
                    wp_global_pose,
                    self.mapped_joint_indices,
                    self.mapped_joint_parent_indices,
                    self.mapped_joint_segment_scales,
                    self.mapped_joint_segment_align_quats,
                    self.mapped_joint_segment_modes,
                    self.mapped_joint_segment_anchor_offsets,
                    self.mapped_joint_pelvis_relative_modes,
                    self.mapped_joint_pelvis_relative_scales,
                    self.mapped_joint_pelvis_relative_align_quats,
                    self.mapped_joint_offsets,
                    scale_animation
                ],
                outputs=[wp_effectors])
        elif self.scale_mode == 'parent_relative':
            wp.launch(
                compute_scaled_effectors_parent_relative_kernel,
                dim=1,
                inputs=[
                    len(self.mapped_joint_indices),
                    wp_global_pose,
                    self.mapped_joint_indices,
                    self.mapped_joint_parent_indices,
                    self.mapped_joint_scales,
                    self.mapped_joint_offsets,
                    scale_animation
                ],
                outputs=[wp_effectors])
        else:
            wp.launch(
                compute_scaled_effectors_pelvis_relative_kernel,
                dim=1,
                inputs=[
                    len(self.mapped_joint_indices),
                    wp_global_pose,
                    self.mapped_joint_indices,
                    self.mapped_joint_scales,
                    self.mapped_joint_offsets,
                    scale_animation
                ],
                outputs=[wp_effectors])

        return wp_effectors.numpy()

    def compute_effectors_from_buffer(self, animation_buffer: AnimationBuffer, scale_animation: bool, xform: wp.transform = wp.transform_identity()):
        """
        Compute scaled effectors for all frames in an animation buffer.

        This is a batched variant of ``compute_effectors_from_skeleton`` that
        operates over all frames in an AnimationBuffer.

        Args:
            animation_buffer: AnimationBuffer whose skeleton must match the scaler's ``skeleton``.
            scale_animation: Whether to apply per-joint scaling when computing
                effectors. If False, only height scaling is applied.
            xform: Optional root transform applied to all frames before global
                pose computation.

        Returns:
            np.ndarray: Array of transforms of shape ``(num_frames, num_mapped_joints, wp.transform)``.

        Raises:
            ValueError: If ``animation_buffer.skeleton`` does not match the scaler's ``skeleton``.
        """
        if animation_buffer.skeleton != self.skeleton:
            raise ValueError("[ERROR]: AnimationBuffer.skeleton is not equal to self.skeleton.")

        @wp.kernel
        def batched_compute_global_pose_kernel(
            in_num_joints     : wp.int32,
            in_root_tx        : wp.transform,
            in_parent_indices : wp.array(dtype=wp.int32),
            in_local_pose     : wp.array2d(dtype=wp.transform),
            out_result        : wp.array2d(dtype=wp.transform)
        ):
            frame_idx = wp.tid()
            pose_utils.wp_compute_global_pose(
                in_num_joints, in_root_tx, in_parent_indices, in_local_pose[frame_idx], out_result[frame_idx])

        @wp.kernel
        def batched_compute_scaled_effectors_pelvis_relative_2d_kernel(
            in_num_mapped_joints    : wp.int32,
            in_global_pose          : wp.array2d(dtype=wp.transform),
            in_mapped_joint_indices : wp.array(dtype=wp.int32),
            in_mapped_joint_scales  : wp.array(dtype=wp.float32),
            in_mapped_joint_offsets : wp.array(dtype=wp.transform),
            in_scale_animation      : wp.bool,
            out_result              : wp.array2d(dtype=wp.transform)
        ):
            frame_idx = wp.tid()
            HumanToRobotScaler.wp_compute_scaled_effectors_pelvis_relative(
               in_num_mapped_joints, in_global_pose[frame_idx], in_mapped_joint_indices,
               in_mapped_joint_scales, in_mapped_joint_offsets, in_scale_animation, out_result[frame_idx])

        @wp.kernel
        def batched_compute_scaled_effectors_parent_relative_2d_kernel(
            in_num_mapped_joints     : wp.int32,
            in_global_pose           : wp.array2d(dtype=wp.transform),
            in_mapped_joint_indices  : wp.array(dtype=wp.int32),
            in_mapped_joint_parents  : wp.array(dtype=wp.int32),
            in_mapped_joint_scales   : wp.array(dtype=wp.float32),
            in_mapped_joint_offsets  : wp.array(dtype=wp.transform),
            in_scale_animation       : wp.bool,
            out_result               : wp.array2d(dtype=wp.transform)
        ):
            frame_idx = wp.tid()
            HumanToRobotScaler.wp_compute_scaled_effectors_parent_relative(
               in_num_mapped_joints, in_global_pose[frame_idx], in_mapped_joint_indices,
               in_mapped_joint_parents, in_mapped_joint_scales, in_mapped_joint_offsets,
               in_scale_animation, out_result[frame_idx])

        @wp.kernel
        def batched_compute_scaled_effectors_parent_relative_segment_2d_kernel(
            in_num_mapped_joints           : wp.int32,
            in_global_pose                 : wp.array2d(dtype=wp.transform),
            in_mapped_joint_indices        : wp.array(dtype=wp.int32),
            in_mapped_joint_parents        : wp.array(dtype=wp.int32),
            in_mapped_joint_segment_scales : wp.array(dtype=wp.float32),
            in_mapped_joint_align_quats    : wp.array(dtype=wp.quat),
            in_mapped_joint_segment_modes  : wp.array(dtype=wp.int32),
            in_mapped_joint_anchor_offsets : wp.array(dtype=wp.vec3),
            in_mapped_joint_pelvis_modes   : wp.array(dtype=wp.int32),
            in_mapped_joint_pelvis_scales  : wp.array(dtype=wp.float32),
            in_mapped_joint_pelvis_align_quats : wp.array(dtype=wp.quat),
            in_mapped_joint_offsets        : wp.array(dtype=wp.transform),
            in_scale_animation             : wp.bool,
            out_result                     : wp.array2d(dtype=wp.transform)
        ):
            frame_idx = wp.tid()
            HumanToRobotScaler.wp_compute_scaled_effectors_parent_relative_segment(
               in_num_mapped_joints, in_global_pose[frame_idx], in_mapped_joint_indices,
               in_mapped_joint_parents, in_mapped_joint_segment_scales,
               in_mapped_joint_align_quats, in_mapped_joint_segment_modes,
               in_mapped_joint_anchor_offsets,
               in_mapped_joint_pelvis_modes, in_mapped_joint_pelvis_scales,
               in_mapped_joint_pelvis_align_quats,
               in_mapped_joint_offsets,
               in_scale_animation, out_result[frame_idx])

        wp_global_poses = wp.empty(shape=(animation_buffer.num_frames, self.skeleton.num_joints), dtype=wp.transform)
        wp.launch(
            batched_compute_global_pose_kernel,
            dim=animation_buffer.num_frames,
            inputs=[
                self.skeleton.num_joints,
                xform,
                wp.array(self.skeleton.parent_indices, dtype=wp.int32),
                wp.array2d(animation_buffer.local_transforms, dtype=wp.transform)],
                outputs=[wp_global_poses])

        wp_effectors = wp.empty(shape=(animation_buffer.num_frames, len(self.mapped_joint_indices)), dtype=wp.transform)
        if self.scale_mode in (
            'parent_relative_segment',
            'parent_relative_segment_anchor',
            'parent_relative_segment_anchor_root_oriented',
            'parent_relative_segment_pelvis_anchor',
            'parent_relative_segment_anchor_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_leg_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative',
            'parent_relative_segment_anchor_arm_pelvis_relative_aligned',
        ):
            wp.launch(
                batched_compute_scaled_effectors_parent_relative_segment_2d_kernel,
                dim=animation_buffer.num_frames,
                inputs=[
                    len(self.mapped_joint_indices),
                    wp_global_poses,
                    self.mapped_joint_indices,
                    self.mapped_joint_parent_indices,
                    self.mapped_joint_segment_scales,
                    self.mapped_joint_segment_align_quats,
                    self.mapped_joint_segment_modes,
                    self.mapped_joint_segment_anchor_offsets,
                    self.mapped_joint_pelvis_relative_modes,
                    self.mapped_joint_pelvis_relative_scales,
                    self.mapped_joint_pelvis_relative_align_quats,
                    self.mapped_joint_offsets,
                    scale_animation
                ],
                outputs=[wp_effectors])
        elif self.scale_mode == 'parent_relative':
            wp.launch(
                batched_compute_scaled_effectors_parent_relative_2d_kernel,
                dim=animation_buffer.num_frames,
                inputs=[
                    len(self.mapped_joint_indices),
                    wp_global_poses,
                    self.mapped_joint_indices,
                    self.mapped_joint_parent_indices,
                    self.mapped_joint_scales,
                    self.mapped_joint_offsets,
                    scale_animation
                ],
                outputs=[wp_effectors])
        else:
            wp.launch(
                batched_compute_scaled_effectors_pelvis_relative_2d_kernel,
                dim=animation_buffer.num_frames,
                inputs=[
                    len(self.mapped_joint_indices),
                    wp_global_poses,
                    self.mapped_joint_indices,
                    self.mapped_joint_scales,
                    self.mapped_joint_offsets,
                    scale_animation
                ],
                outputs=[wp_effectors])

        return wp_effectors.numpy()

    def create_scaled_skeleton(self, skeleton_instance: SkeletonInstance):
        """
        Create a scaled Skeleton from a skeleton instance.

        This method computes scaled global effectors from the input skeleton
        instance, converts them to local transforms based on the mapped joint
        hierarchy, and returns a new Skeleton containing only the mapped joints.

        Args:
            skeleton_instance: SkeletonInstance to be converted into a scaled skeleton.

        Returns:
            Skeleton: A new skeleton with joints, parents, and local transforms
            derived from the mapped joints and their scaled effectors.
        """
        global_tx = self.compute_effectors_from_skeleton(skeleton_instance, True)

        num_joints = len(self.mapped_joints)
        wp_local_tx = wp.array([wp.transform_identity()] * num_joints, dtype=wp.transform)

        wp.launch(
            pose_utils.compute_local_pose_kernel,
            dim=1,
            inputs=[
                num_joints,
                skeleton_instance.xform,
                wp.array(self.mapped_joint_parents, dtype=wp.int32),
                wp.array(global_tx, dtype=wp.transform)],
            outputs=[wp_local_tx])

        return Skeleton(
            num_joints,
            self.mapped_joints,
            self.mapped_joint_parents,
            wp_local_tx.numpy())

    @wp.func
    def wp_apply_joint_offset(
        in_pose_q  : wp.quat,
        in_scaled_p: wp.vec3,
        in_offset  : wp.transform
    ):
        q = wp.mul(in_pose_q, in_offset.q)
        t = in_scaled_p + wp.quat_rotate(q, in_offset.p)
        return wp.transform(t, q)

    @wp.func
    def wp_compute_scaled_effectors_pelvis_relative(
        in_num_mapped_joints    : wp.int32,
        in_global_pose          : wp.array(dtype=wp.transform),
        in_mapped_joint_indices : wp.array(dtype=wp.int32),
        in_mapped_joint_scales  : wp.array(dtype=wp.float32),
        in_mapped_joint_offsets : wp.array(dtype=wp.transform),
        in_scale_animation      : wp.bool,
        out_result              : wp.array(dtype=wp.transform)
    ):
        root_t = in_global_pose[in_mapped_joint_indices[0]].p

        scale = wp.where(in_scale_animation, wp.vec3(in_mapped_joint_scales[0]), wp.vec3(1.0, 1.0, in_mapped_joint_scales[0]))
        scaled_root_t = wp.cw_mul(root_t, scale)

        for i in range(in_num_mapped_joints):
            idx = in_mapped_joint_indices[i]
            pose_tx = in_global_pose[idx]
            offset_tx = in_mapped_joint_offsets[i]

            scale = wp.where(in_scale_animation, wp.vec3(in_mapped_joint_scales[i]), wp.vec3(1.0, 1.0, in_mapped_joint_scales[i])) #joint scale的具体使用
            geocentric_scaled_t = wp.cw_mul((pose_tx.p - root_t), scale) #joint scale作用于 link相对root的位移
            scaled_p = geocentric_scaled_t + scaled_root_t

            out_result[i] = HumanToRobotScaler.wp_apply_joint_offset(pose_tx.q, scaled_p, offset_tx)

    @wp.func
    def wp_compute_scaled_effectors_parent_relative(
        in_num_mapped_joints     : wp.int32,
        in_global_pose           : wp.array(dtype=wp.transform),
        in_mapped_joint_indices  : wp.array(dtype=wp.int32),
        in_mapped_joint_parents  : wp.array(dtype=wp.int32),
        in_mapped_joint_scales   : wp.array(dtype=wp.float32),
        in_mapped_joint_offsets  : wp.array(dtype=wp.transform),
        in_scale_animation       : wp.bool,
        out_result               : wp.array(dtype=wp.transform)
    ):
        for i in range(in_num_mapped_joints):
            idx = in_mapped_joint_indices[i]
            pose_tx = in_global_pose[idx]
            parent = in_mapped_joint_parents[i]

            scale = wp.where(in_scale_animation, wp.vec3(in_mapped_joint_scales[i]), wp.vec3(1.0, 1.0, in_mapped_joint_scales[i]))
            if parent < 0:
                scaled_p = wp.cw_mul(pose_tx.p, scale)
            else:
                parent_idx = in_mapped_joint_indices[parent]
                parent_pose_tx = in_global_pose[parent_idx]
                parent_scaled_p = out_result[parent].p
                scaled_p = parent_scaled_p + wp.cw_mul(pose_tx.p - parent_pose_tx.p, scale)

            # First pass stores the un-offset scaled joint position so children
            # can build from the scaled parent position.
            out_result[i] = wp.transform(scaled_p, pose_tx.q)

        for i in range(in_num_mapped_joints):
            idx = in_mapped_joint_indices[i]
            pose_tx = in_global_pose[idx]
            offset_tx = in_mapped_joint_offsets[i]
            scaled_p = out_result[i].p
            out_result[i] = HumanToRobotScaler.wp_apply_joint_offset(pose_tx.q, scaled_p, offset_tx)

    @wp.func
    def wp_compute_scaled_effectors_parent_relative_segment(
        in_num_mapped_joints           : wp.int32,
        in_global_pose                 : wp.array(dtype=wp.transform),
        in_mapped_joint_indices        : wp.array(dtype=wp.int32),
        in_mapped_joint_parents        : wp.array(dtype=wp.int32),
        in_mapped_joint_segment_scales : wp.array(dtype=wp.float32),
        in_mapped_joint_align_quats    : wp.array(dtype=wp.quat),
        in_mapped_joint_segment_modes  : wp.array(dtype=wp.int32),
        in_mapped_joint_anchor_offsets : wp.array(dtype=wp.vec3),
        in_mapped_joint_pelvis_modes   : wp.array(dtype=wp.int32),
        in_mapped_joint_pelvis_scales  : wp.array(dtype=wp.float32),
        in_mapped_joint_pelvis_align_quats : wp.array(dtype=wp.quat),
        in_mapped_joint_offsets        : wp.array(dtype=wp.transform),
        in_scale_animation             : wp.bool,
        out_result                     : wp.array(dtype=wp.transform)
    ):
        for i in range(in_num_mapped_joints):
            idx = in_mapped_joint_indices[i]
            pose_tx = in_global_pose[idx]
            parent = in_mapped_joint_parents[i]

            segment_scale = wp.where(in_scale_animation, in_mapped_joint_segment_scales[i], 1.0)
            if parent < 0:
                root_scale = wp.where(in_scale_animation, wp.vec3(in_mapped_joint_segment_scales[i]), wp.vec3(1.0, 1.0, in_mapped_joint_segment_scales[i]))
                scaled_p = wp.cw_mul(pose_tx.p, root_scale)
            else:
                parent_idx = in_mapped_joint_indices[parent]
                parent_pose_tx = in_global_pose[parent_idx]
                parent_scaled_p = out_result[parent].p
                if in_mapped_joint_pelvis_modes[i] == 1 or in_mapped_joint_pelvis_modes[i] == 2:
                    root_idx = in_mapped_joint_indices[0]
                    root_pose_tx = in_global_pose[root_idx]
                    root_scaled_p = out_result[0].p
                    pelvis_scale = wp.where(
                        in_scale_animation,
                        wp.vec3(in_mapped_joint_pelvis_scales[i]),
                        wp.vec3(1.0, 1.0, in_mapped_joint_pelvis_scales[i]))
                    pelvis_delta = wp.cw_mul(pose_tx.p - root_pose_tx.p, pelvis_scale)
                    if in_mapped_joint_pelvis_modes[i] == 2:
                        pelvis_delta = wp.quat_rotate(
                            in_mapped_joint_pelvis_align_quats[i],
                            pelvis_delta)
                    scaled_p = root_scaled_p + pelvis_delta
                elif in_mapped_joint_segment_modes[i] == 1:
                    scaled_p = parent_scaled_p + wp.quat_rotate(
                        parent_pose_tx.q,
                        in_mapped_joint_anchor_offsets[i])
                elif in_mapped_joint_segment_modes[i] == 2:
                    root_idx = in_mapped_joint_indices[0]
                    root_pose_tx = in_global_pose[root_idx]
                    scaled_p = parent_scaled_p + wp.quat_rotate(
                        root_pose_tx.q,
                        in_mapped_joint_anchor_offsets[i])
                elif in_mapped_joint_segment_modes[i] == 3:
                    root_idx = in_mapped_joint_indices[0]
                    root_pose_tx = in_global_pose[root_idx]
                    root_scaled_p = out_result[0].p
                    scaled_p = root_scaled_p + wp.quat_rotate(
                        root_pose_tx.q,
                        in_mapped_joint_anchor_offsets[i])
                else:
                    delta_world = pose_tx.p - parent_pose_tx.p
                    delta_local = wp.quat_rotate(wp.quat_inverse(parent_pose_tx.q), delta_world)
                    aligned_local = wp.quat_rotate(
                        in_mapped_joint_align_quats[i],
                        wp.mul(delta_local, segment_scale))
                    scaled_p = parent_scaled_p + wp.quat_rotate(parent_pose_tx.q, aligned_local)

            # Store un-offset positions so child segments do not inherit link
            # anchor residuals from their parents.
            out_result[i] = wp.transform(scaled_p, pose_tx.q)

        for i in range(in_num_mapped_joints):
            idx = in_mapped_joint_indices[i]
            pose_tx = in_global_pose[idx]
            offset_tx = in_mapped_joint_offsets[i]
            scaled_p = out_result[i].p
            out_result[i] = HumanToRobotScaler.wp_apply_joint_offset(pose_tx.q, scaled_p, offset_tx)

    @wp.func
    def wp_compute_scaled_effectors(
        in_num_mapped_joints    : wp.int32,
        in_global_pose          : wp.array(dtype=wp.transform),
        in_mapped_joint_indices : wp.array(dtype=wp.int32),
        in_mapped_joint_scales  : wp.array(dtype=wp.float32),
        in_mapped_joint_offsets : wp.array(dtype=wp.transform),
        in_scale_animation      : wp.bool,
        out_result              : wp.array(dtype=wp.transform)
    ):
        HumanToRobotScaler.wp_compute_scaled_effectors_pelvis_relative(
            in_num_mapped_joints,
            in_global_pose,
            in_mapped_joint_indices,
            in_mapped_joint_scales,
            in_mapped_joint_offsets,
            in_scale_animation,
            out_result)
