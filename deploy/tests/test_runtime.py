# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Offline checks for the extracted runtime; no SDK service or robot is started."""
from pathlib import Path
import importlib
import hashlib
import platform
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import mujoco

from deploy.utils.teleop.constants import SMPL_PARENT_INDICES
from deploy.utils.teleop.pico_body import split_body_poses
from deploy.utils.teleop.pico_body_source import load_pico_body_npz, synthetic_body_pose
from deploy.utils.teleop.pico_smpl_fk import smpl_fk_positions, smpl_rest_joints
from deploy.utils.teleop.viz_geometry import _MINIMAL_SCENE, _draw_world_axes

ROOT = Path(__file__).resolve().parents[2]


class RuntimeTests(unittest.TestCase):
    def test_entrypoints_resolve_inside_release(self):
        for name in ("human_scaled_zmq_streamer", "human_scaled_zmq_replay_pico",
                     "generate_pico_scaler_config", "generate_mocap_scaler_config", "run_sim_loop"):
            module = importlib.import_module("deploy.scripts." + name)
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(ROOT))

    def test_pico_and_pnl_cli_only(self):
        from deploy.scripts.human_scaled_zmq_streamer import parse_args
        for source in ("axis", "pico"):
            args = parse_args(["--source", source, "--scaler-config", "operator.json"])
            self.assertEqual(args.source, source)

    def test_smpl_fk_preserves_root_and_fixed_bones(self):
        positions, quaternions = split_body_poses(synthetic_body_pose(0.3))
        fk = smpl_fk_positions(positions, quaternions)
        rest = smpl_rest_joints()
        np.testing.assert_array_equal(fk[0], positions[0])
        for joint, parent in enumerate(SMPL_PARENT_INDICES):
            if parent >= 0:
                self.assertAlmostEqual(np.linalg.norm(fk[joint] - fk[parent]),
                                       np.linalg.norm(rest[joint] - rest[parent]), places=9)

    def test_raw_capture_uses_body_clock_and_rejects_duplicates(self):
        poses = np.stack([synthetic_body_pose(0), synthetic_body_pose(0.02)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            np.savez(path, raw_body=poses, raw_body_timestamp_ns=[1000000000, 1020000000],
                     timestamp_ns=[1000000000, 1900000000])
            loaded, times, _, _ = load_pico_body_npz(path)
            np.testing.assert_array_equal(loaded, poses)
            np.testing.assert_allclose(times, [0, .02], atol=1e-10)
            np.savez(path, raw_body=poses, raw_body_timestamp_ns=[1000000000, 1000000000])
            with self.assertRaisesRegex(ValueError, "strictly"):
                load_pico_body_npz(path)
            np.savez(path, raw_body=poses, raw_body_timestamp_ns=[1000000000])
            with self.assertRaisesRegex(ValueError, "one device timestamp"):
                load_pico_body_npz(path)

    def test_pico_recording_rejects_object_arrays(self):
        poses = np.stack([synthetic_body_pose(0), synthetic_body_pose(.02)]).astype(object)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "untrusted.npz"
            np.savez(path, raw_body=poses, raw_body_timestamp_ns=[1000000000, 1020000000])
            with self.assertRaisesRegex(ValueError, "Object arrays cannot be loaded"):
                load_pico_body_npz(path)

    def test_preview_helpers_without_recording_tools(self):
        model = mujoco.MjModel.from_xml_string(_MINIMAL_SCENE)
        scene = mujoco.MjvScene(model, maxgeom=32)
        _draw_world_axes(scene)
        self.assertEqual(scene.ngeom, 3)

    def test_python_dds_matches_cpp_native_library(self):
        from cyclonedds.internal import DDS
        loaded = Path(DDS._dll_handle._name).resolve()
        expected = ROOT / "deploy/thirdparty/unitree_sdk2/thirdparty/lib" / platform.machine() / "libddsc.so"
        self.assertTrue(loaded.is_relative_to(ROOT))
        self.assertEqual(hashlib.sha256(loaded.read_bytes()).hexdigest(),
                         hashlib.sha256(expected.read_bytes()).hexdigest())
        headers = ROOT / "deploy/thirdparty/unitree_sdk2/thirdparty/include/dds"
        self.assertIn('#define DDS_VERSION "0.10.2"', (headers / "version.h").read_text())
        self.assertNotIn('#define DDS_HAS_SHM', (headers / "features.h").read_text())

    def test_sparse_marker_subscription_can_be_enabled(self):
        from deploy.utils.mujoco_sim.configs import SimLoopConfig
        from deploy.utils.mujoco_sim.sparse_marker_visualizer import SparseMarkerVisualizer
        config = SimLoopConfig(show_sparse_markers=True).load_wbc_yaml()
        self.assertTrue(config["SHOW_SPARSE_MARKERS"])
        marker = SparseMarkerVisualizer(host="127.0.0.1", port=5599)
        marker.close()

    def test_viewer_context_is_explicit_and_configured_before_simulator(self):
        import glfw
        import tyro
        from deploy.scripts import run_sim_loop
        from deploy.utils.mujoco_sim.configs import SimLoopConfig
        self.assertEqual(SimLoopConfig().viewer_context, "native")
        for api, onscreen in (("native", True), ("egl", True), ("egl", False)):
            with self.subTest(api=api, onscreen=onscreen):
                config = tyro.cli(SimLoopConfig, args=["--viewer-context", api])
                config.enable_onscreen = onscreen
                calls = []
                with patch.object(glfw, "init", side_effect=lambda: calls.append("glfw") or True), \
                     patch.object(glfw, "window_hint") as hint, \
                     patch.object(run_sim_loop, "init_channel", side_effect=lambda **kw: calls.append("channel")), \
                     patch.object(run_sim_loop.SimulatorFactory, "create_simulator", side_effect=lambda **kw: calls.append("create")), \
                     patch.object(run_sim_loop.SimulatorFactory, "start_simulator", side_effect=lambda *a, **kw: calls.append("run")):
                    run_sim_loop.main(config)
                if api == "egl" and onscreen:
                    hint.assert_called_once_with(glfw.CONTEXT_CREATION_API, glfw.EGL_CONTEXT_API)
                    self.assertEqual(calls, ["glfw", "channel", "create", "run"])
                else:
                    hint.assert_not_called()
                    self.assertEqual(calls, ["channel", "create", "run"])

    def test_egl_initialization_failure_does_not_start_simulator_or_dds(self):
        import glfw
        from deploy.scripts import run_sim_loop
        from deploy.utils.mujoco_sim.configs import SimLoopConfig
        with patch.object(glfw, "init", return_value=False), \
             patch.object(run_sim_loop, "init_channel") as channel, \
             patch.object(run_sim_loop.SimulatorFactory, "create_simulator") as create:
            with self.assertRaisesRegex(RuntimeError, "GLFW initialization failed"):
                run_sim_loop.main(SimLoopConfig(viewer_context="egl"))
        channel.assert_not_called()
        create.assert_not_called()

    def test_vendor_sdks_load_after_relocation(self):
        import cyclonedds
        import xrobotoolkit_sdk
        extension = Path(xrobotoolkit_sdk.__file__)
        with tempfile.TemporaryDirectory(prefix="anchor_sdk_relocation_") as tmp:
            relocated = Path(tmp)
            shutil.copy2(extension, relocated)
            shutil.copytree(extension.parent / "xrobotoolkit_sdk_native", relocated / "xrobotoolkit_sdk_native")
            shutil.copytree(Path(cyclonedds.__file__).parent, relocated / "cyclonedds")
            code = (
                "import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
                "import xrobotoolkit_sdk; from cyclonedds.internal import DDS; "
                "root=Path(sys.argv[1]); "
                "assert Path(DDS._dll_handle._name).resolve().is_relative_to(root); "
                "maps=Path('/proc/self/maps').read_text().splitlines(); "
                "sdk=[line for line in maps if 'libPXREARobotSDK.so' in line]; "
                "assert sdk and all(str(root) in line for line in sdk), sdk"
            )
            env = os.environ.copy()
            for key in ("LD_LIBRARY_PATH", "PYTHONPATH", "CYCLONEDDS_HOME"):
                env.pop(key, None)
            subprocess.run([sys.executable, "-S", "-c", code, tmp], env=env,
                           cwd=tmp, check=True, capture_output=True, timeout=20)

    def test_unitree_native_crc_is_packaged(self):
        from unitree_sdk2py.utils.crc import CRC
        crc = CRC()
        values = [0, 1, 0xffffffff, 0x12345678]
        self.assertEqual(crc._crc_ctypes(values), crc._crc_py(values))

    def test_matched_mujoco_assets_are_self_contained(self):
        path = ROOT / "_assets/g1_brainco_fk_matched/scene.xml"
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertGreaterEqual(model.nu, 29)
        self.assertTrue(np.isfinite(data.qpos).all())


if __name__ == "__main__":
    unittest.main()
