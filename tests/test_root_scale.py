# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Installed NumPy runtime tests; no headset, MocapApi, GPU or control process."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from deploy.utils.teleop import sparse_human_calibration as calibration
from deploy.utils.teleop import pico_body


class RootScaleTests(unittest.TestCase):
    def test_pns_uses_fixed_ground_offset_and_rejects_old_or_tampered_config(self):
        height = .9
        scale = float(calibration._g1_position("Hips")[2]) / (height + .078)
        good = {"root_scale": scale, "joint_scales": {"Hips": scale}, "source_skeleton": {
            "schema": "axis_pns_59_v1", "root_height_reference": "foot_minus_fixed_78mm_v1",
            "root_to_foot_height_m": height, "root_ground_offset_m": .078}}
        calibration.validate_pns_root_scale_reference(good)
        for key, value in (("root_height_reference", "foot_v0"), ("root_ground_offset_m", 0.),
                           ("root_to_foot_height_m", float("nan")), ("schema", "pico_smpl_24_v1")):
            bad = copy.deepcopy(good); bad["source_skeleton"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                calibration.validate_pns_root_scale_reference(bad)
        bad = copy.deepcopy(good); bad["root_scale"] *= 1.01
        with self.assertRaises(ValueError): calibration.validate_pns_root_scale_reference(bad)

    def test_pnl_capture_without_name_keeps_capture_metadata_and_scale(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from deploy.scripts import generate_mocap_scaler_config as generator
        from deploy.utils.teleop.constants import BVH_JOINT_NAMES
        offsets = np.tile([1., 0., 0.], (59, 1))
        offsets[0] = [0., 100., 0.]
        for index, name in enumerate(BVH_JOINT_NAMES):
            if name in calibration._PNS_CANONICAL_OFFSET_DIRECTIONS:
                direction = np.array(calibration._PNS_CANONICAL_OFFSET_DIRECTIONS[name])
                offsets[index] = direction / np.linalg.norm(direction) * 20.
        profile = calibration.profile_from_axis_samples(
            np.repeat(offsets[None], 8, axis=0), joint_names=BVH_JOINT_NAMES)
        expected = calibration.generate_v6_scaler_config(profile, facing_direction="Maya")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pnl.json"
            argv = ["calibrate", "--source", "mocap", "--output", str(output)]
            with patch("sys.argv", argv), \
                 patch.object(generator, "_capture_axis_profile", return_value=profile), \
                 redirect_stdout(io.StringIO()):
                generator.run(generator.parse_args())
            captured = json.loads(output.read_text())
        metadata = captured["source_skeleton"]
        self.assertNotIn("operator", metadata)
        self.assertEqual(metadata["capture_source"], "live")
        self.assertTrue(metadata["calibrated_at"])
        self.assertEqual(metadata["sample_count"], 8)
        self.assertEqual(metadata["fingerprint_sha256"], profile.fingerprint)
        self.assertEqual(captured["root_scale"], expected["root_scale"])
        self.assertEqual(captured["joint_scales"], expected["joint_scales"])
        calibration.validate_pns_root_scale_reference(captured)

    def test_pico_lowest_toe_affects_only_root_scale_and_keeps_live_fourteen_links(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "config/pico_smpl_fk.json").read_text())
        metadata = config["source_skeleton"]
        offsets = np.vstack([np.zeros((1, 3)), metadata["nonroot_local_offsets_m"]])
        yaw = -pico_body.rest_pose_forward_yaw(offsets, transform="openxr")
        position, rotation = pico_body.pico_rest_pose_from_offsets(offsets, world_yaw_rad=yaw)
        from deploy.utils.teleop.sparse_human import _quat_mul_xyzw
        reference = _quat_mul_xyzw(pico_body.yaw_quaternion_xyzw(yaw),
                                  pico_body.frame_transform_quaternion_xyzw("openxr"))
        def generate(points):
            return calibration.generate_v6_scaler_config_from_rest_pose(points, rotation,
                offset_reference_quaternion=reference,
                skipped_source_chain=pico_body.PICO_SKIPPED_SOURCE_CHAIN, source_skeleton=metadata)
        original = generate(position)
        lower = copy.deepcopy(position); lower["LeftToeBase"][2] -= .1
        changed = generate(lower)
        self.assertLess(changed["root_scale"], original["root_scale"])
        for name, scale in original["joint_scales"].items():
            if name != "Hips": self.assertEqual(scale, changed["joint_scales"][name])
        calibration.validate_pico_root_scale_reference(changed)
        bad = copy.deepcopy(changed); bad["source_skeleton"].pop("root_height_reference")
        with self.assertRaises(ValueError): calibration.validate_pico_root_scale_reference(bad)
        no_toes = {k:v for k,v in position.items() if "ToeBase" not in k}
        with self.assertRaises(ValueError): generate(no_toes)
        xyz = np.zeros((24, 3)); quat = np.tile([0., 0., 0., 1.], (24, 1))
        self.assertEqual(len(pico_body.pico_global_to_soma_global(xyz, quat)[0]), 14)
        self.assertEqual(len(pico_body.pico_global_to_soma_global(xyz, quat, include_toes=True)[0]), 16)


if __name__ == "__main__": unittest.main()
