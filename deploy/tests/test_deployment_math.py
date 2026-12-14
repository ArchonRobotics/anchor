# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Check replay timing and rotation conventions without starting a device."""
import unittest

import numpy as np
import torch

from deploy.utils.geometry import (
    QuaternionCoeffOrder, angle_axis_to_quaternion, quaternion_to_angle_axis,
)
from deploy.utils.interpolation import interpolate_pose, slerp
from deploy.scripts.human_scaled_zmq_replay_pico import _resample_track


class DeploymentMathTests(unittest.TestCase):
    def test_slerp_uses_shortest_arc_and_preserves_endpoints(self):
        start = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
        angle = torch.tensor(np.pi / 2, dtype=torch.float32)
        end = -torch.tensor([torch.cos(angle / 2), 0., 0., torch.sin(angle / 2)]).repeat(3, 1)
        blend = torch.tensor([0., .5, 1.])
        expected = torch.zeros_like(start)
        expected[:, 0] = torch.cos(blend * angle / 2)
        expected[:, 3] = torch.sin(blend * angle / 2)
        torch.testing.assert_close(slerp(start, end, blend), expected, rtol=0, atol=1e-6)

    def test_pose_resampling_and_quaternion_orders(self):
        angles = torch.tensor([[0., 0., 0.], [0., 0., .8], [0., 0., 1.6]])
        quaternions = angle_axis_to_quaternion(angles)
        output = interpolate_pose(quaternions, 25, 50, rot_type="quat")
        expected_angles = torch.zeros((5, 3))
        expected_angles[:, 2] = torch.arange(5) * .4
        torch.testing.assert_close(output, angle_axis_to_quaternion(expected_angles), rtol=0, atol=1e-6)
        positions = torch.tensor([[0., 1., 2.], [1., 2., 3.], [2., 3., 4.]])
        expected_positions = torch.arange(5)[:, None] * .5 + positions[0]
        torch.testing.assert_close(interpolate_pose(positions, 25, 50, interpolation_type="linear"),
                                   expected_positions, rtol=0, atol=0)
        for order in QuaternionCoeffOrder:
            converted = angle_axis_to_quaternion(angles, order=order)
            torch.testing.assert_close(quaternion_to_angle_axis(converted, order=order), angles,
                                       rtol=0, atol=1e-6)

    def test_pico_device_time_resampling(self):
        times = np.array([0., .01, .04])
        positions = np.zeros((3, 5, 3), np.float32)
        positions[:, :, 0] = times[:, None]
        angles = np.zeros((3, 5, 3), np.float32)
        angles[:, :, 2] = times[:, None] * 20
        quaternions = angle_axis_to_quaternion(torch.from_numpy(angles)).numpy()
        sampled_position, sampled_quaternion = _resample_track(positions, quaternions, times, 50)
        expected_times = np.array([0., .02, .04])
        np.testing.assert_allclose(sampled_position[:, :, 0], np.tile(expected_times[:, None], (1, 5)),
                                   rtol=0, atol=1e-8)
        expected_angles = np.zeros_like(angles)
        expected_angles[:, :, 2] = expected_times[:, None] * 20
        np.testing.assert_allclose(sampled_quaternion,
                                   angle_axis_to_quaternion(torch.from_numpy(expected_angles)).numpy(),
                                   rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
