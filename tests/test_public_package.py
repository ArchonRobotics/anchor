# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Publication boundary checks, including files not used at runtime."""
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("public_package", ROOT/"scripts/package_release.py")
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class PublicPackageTests(unittest.TestCase):
    def test_actual_source_tree_matches_reviewed_manifest(self):
        entries = package.approved_entries(ROOT)
        self.assertFalse(any(name.startswith(".git/") or name.endswith((".onnx", ".so"))
                             for name in entries))
        from scripts.offline_library import load_library, verify_motion
        motions = load_library(ROOT / package.OFFLINE_LIBRARY)
        self.assertEqual(len(motions), 9)
        self.assertEqual({name for name in entries if name.endswith(".npz")},
                         {motion.path.relative_to(ROOT).as_posix() for motion in motions})
        for motion in motions:
            verify_motion(motion)

    def test_removed_implementation_rejected_in_cpp_config_and_python(self):
        token = "perceptive_" + "elevation_receiver"
        for name in ("deploy/include/unexpected.hpp", "config/extra.yaml", "deploy/new.py"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "terrain implementation"):
                package.validate_contents(name, ("# " + token).encode())
        with self.assertRaisesRegex(ValueError, "terrain implementation path"):
            package.validate_name("deploy/config/perceptive/extra.yaml")

    def make_tree(self, root):
        for name in (package.MANIFEST, "config/pico_smpl_fk.json", "deploy/CMakeLists.txt", "deploy/utils/interpolation.py",
                     "scripts/record_pico.py", "scripts/sim2sim.py", "examples/lerobot_body_example.py"):
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}" if name.endswith(".json") else "")
        self.approve(root)

    def approve(self, root):
        (root/package.MANIFEST).write_text(json.dumps({"schema": "anchor_public_files_v1",
                                                     "entries": package.source_entries(root)}))

    def test_new_unapproved_file_cannot_silently_ship(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            package.approved_entries(root)
            (root/"deploy/new_module.py").write_text("print('unreviewed')\n")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.approved_entries(root)

    @unittest.skipUnless(shutil.which("git"), "git is needed to check publication ignore rules")
    def test_git_excludes_runtime_resources_but_keeps_source_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(ROOT/".gitignore", root/".gitignore")
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            private = ["data/hprime.npz", "reports/environment.json", "artifacts/debug.npz",
                       "data/offline/personal/hprime.npz", "data/offline/anchor_1_release_v0/private.json",
                       "data/offline/anchor_1_release_v0/01_bend_touch_floor/scaler_v6.json",
                       "data/offline/anchor_1_release_v0/01_bend_touch_floor/extra.npz",
                       "data/offline/anchor_1_release_v0/14_unreviewed/hprime.npz",
                       "policy/anchor_1_release_v0/decoder.trt.lock", ".aws/credentials",
                       "config/pico.json", "config/pnl.json", "deploy/logs/teleop_latency.csv",
                       "deploy/data/robot_model/model_data/g1/g1_29dof_brainco.xml",
                       "policy/custom/model_step_000042_decoder.onnx",
                       "policy/anchor_1_release_v0/decoder.onnx", "policy/anchor_1_release_v0/numeric_fixture.npz",
                       "_assets/robot.xml", "artifacts/isaac/robot.urdf", "policy/anchor_1_release_v0/model.pt",
                       "policy/anchor_1_release_v0/model.safetensors", "robot.usd", "lib/libddsc.so.0"]
            public = ["policy/anchor_1_release_v0/model_manifest.json", "policy/anchor_1_release_v0/observation_config.yaml",
                      "scripts/teleop.py", "tests/test_teleop.py", "requirements.lock"]
            library = ROOT / package.OFFLINE_LIBRARY
            motions = json.loads((library / "manifest.json").read_text())["motions"]
            public += [str(package.OFFLINE_LIBRARY / name) for name in
                       ["README.md", "README.zh.md", "manifest.json"] + [motion["file"] for motion in motions]]
            result = subprocess.run(["git", "check-ignore", "--stdin"], cwd=root,
                                    input="\n".join(private + public) + "\n",
                                    text=True, capture_output=True, check=True)
            self.assertEqual(result.stdout.splitlines(), private)

    def test_offline_library_requires_review_and_other_recordings_remain_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            original = package.approved_entries(root)
            private = root / "data/offline/personal/hprime.npz"
            private.parent.mkdir(parents=True)
            private.write_bytes(b"local recording")
            self.assertEqual(package.approved_entries(root), original)
            recording = root / package.OFFLINE_LIBRARY / "01_bend_touch_floor/hprime.npz"
            recording.parent.mkdir(parents=True)
            recording.write_bytes(b"example recording")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.approved_entries(root)
            self.approve(root)
            self.assertIn(recording.relative_to(root).as_posix(), package.approved_entries(root))
            (recording.parent / "unreviewed.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.approved_entries(root)

    def test_git_tracking_rejects_runtime_even_if_ignored_by_packager(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            package.audit_git_tracking(root)
            (root / "old.onnx").write_bytes(b"runtime artifact")
            subprocess.run(["git", "add", "old.onnx"], cwd=root, check=True)
            with self.assertRaisesRegex(ValueError, "outside the reviewed source package"):
                package.audit_git_tracking(root)

    def test_optional_validation_data_does_not_change_source_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            before = package.approved_entries(root)
            (root/"validation").mkdir()
            (root/"validation/hprime.npz").write_bytes(b"explicit validation input")
            self.assertEqual(package.approved_entries(root), before)

    def test_controller_runtime_logs_do_not_change_source_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            before = package.approved_entries(root)
            logs = root/"deploy/logs"
            logs.mkdir()
            (logs/"teleop_latency.csv").write_text("tick,latency_ms\n1,0.2\n")
            self.assertEqual(package.approved_entries(root), before)
            (root/"deploy/new_logs.py").write_text("# unreviewed source\n")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.approved_entries(root)

    def test_private_workspace_directories_never_enter_public_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            before = package.approved_entries(root)
            for directory in (".agents", ".aws", ".codex", "deploy/.aws"):
                path = root/directory
                path.mkdir(parents=True)
                (path/"private.txt").write_text("private local configuration")
            self.assertEqual(package.approved_entries(root), before)

    def test_development_tools_do_not_enter_source_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            before = package.approved_entries(root)
            development = root / "develop"
            development.mkdir()
            (development / "prepare_gvhmr.py").write_text("# internal conversion pipeline\n")
            self.assertEqual(package.approved_entries(root), before)
            self.assertNotIn("develop", before)
            with self.assertRaisesRegex(ValueError, "outside the public boundary"):
                package.validate_name("develop/prepare_gvhmr.py")

    def test_local_tensorrt_caches_are_excluded_but_weights_need_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            model = root/"policy/anchor_1_release_v0"
            model.mkdir(parents=True)
            self.approve(root)
            before = package.approved_entries(root)
            for name in ("encoder.trt", "decoder.trt.lock", "decoder.trt.meta.json",
                         "encoder.engine", "decoder.engine.lock"):
                (model/name).write_bytes(b"machine-specific cache")
            self.assertEqual(package.approved_entries(root), before)
            (model/"encoder.onnx").write_bytes(b"new weights")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.approved_entries(root)

    def test_calibration_profiles_are_local_but_other_configs_need_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            before = package.approved_entries(root)
            for name in ("pico.json", "pnl.json"):
                (root/"config"/name).write_text('{"user_height": 1.75}')
            self.assertEqual(package.approved_entries(root), before)
            (root/"config/new_runtime.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                package.approved_entries(root)

    def test_training_source_rejected_even_if_added_to_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            path = root/"external_dependencies/lerobot/lerobot/common/policies/act/modeling_act.py"
            path.parent.mkdir(parents=True)
            path.write_text("# unwanted trainer\n")
            self.approve(root)
            with self.assertRaisesRegex(ValueError, "Training or legacy"):
                package.approved_entries(root)

    def test_noitom_sdk_is_excluded_and_cannot_be_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            (root/"external_dependencies").mkdir()
            self.approve(root)
            before = package.approved_entries(root)
            for name in ("setup.py", "mocap_api/mocap_api.py", "mocap_api/lib/libMocapApi.so"):
                path = root/package.PRIVATE_SDK/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"vendor SDK")
            self.assertEqual(package.approved_entries(root), before)
            for name in (package.PRIVATE_SDK, package.PRIVATE_SDK + "/mocap_api/mocap_api.py"):
                with self.assertRaisesRegex(ValueError, "excluded SDK"):
                    package.validate_name(name)

    def test_legacy_import_and_private_metadata_rejected(self):
        for source in (b"from gear_sonic.utils import x\n", b"import gear_sonic_deploy\n"):
            with self.assertRaisesRegex(ValueError, "Legacy Python dependency"):
                package.validate_contents("deploy/runtime.py", source)
        for value in ({"original_training_curriculum": {}}, {"source": "/cpfs01/private/config.yaml"}):
            with self.assertRaisesRegex(ValueError, "Private"):
                package.validate_contents("policy/anchor_1_release_v0/contract.json", json.dumps(value).encode())

    def test_portable_policy_metadata_rejects_training_details_even_when_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            model = root/"policy/anchor_1_release_v0"
            model.mkdir(parents=True)
            paths = [model/name for name in ("feedback_contract.json", "numeric_manifest.json")]
            public = {"global_step": 20000, "step_unit": "wm_joint_updates", "joint_updates": 20000,
                      "PPO_global_step": None, "checkpoint_kind": "wm_actor_only"}
            for path in paths:
                path.write_text(json.dumps(public))
            self.approve(root)
            package.approved_entries(root)
            private = ({"wm_training_recipe": {"actor_lr": 0.0001}},
                       {"s0_actor_export": {"full_training_resume": True}},
                       {"native_counters": {"critic_optimizer_steps": 100}},
                       {"frozen_parent_curriculum": {"teacher_probability": 0.5}},
                       {"source": "/mnt/nas/private/config.yaml"},
                       {"release_stage": "internal-preview"},
                       {"model_derivation": {"details": []}},
                       {"source": "C:/Users/example/test.json"},
                       {"source": "/home/example/models/config.json"})
            for path in paths:
                for value in private:
                    with self.subTest(file=path.name, field=next(iter(value))):
                        path.write_text(json.dumps({"metadata": [value]}))
                        with self.assertRaisesRegex(ValueError, "Private"):
                            package.approved_entries(root)
                path.write_text(json.dumps(public))

    def test_source_archive_omits_host_identity_and_preserves_executability(self):
        for mode, expected in [(0o664, 0o644), (0o775, 0o755)]:
            item = tarfile.TarInfo("release/example")
            item.uid = item.gid = item.mtime = 123
            item.uname, item.gname, item.mode = "local", "team", mode
            info = package.portable_header(item)
            self.assertEqual((info.uid, info.gid, info.mtime), (0, 0, 0))
            self.assertEqual((info.uname, info.gname, info.mode), ("", "", expected))

    def test_archive_rejects_injected_source_and_wrong_member_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"invalid.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo("release/train.py")
                data = b"# unexpected"
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "membership"):
                package.audit_archive(path, {}, {}, False)
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo("release/deploy/runtime.py")
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            with self.assertRaisesRegex(ValueError, "entry type"):
                package.audit_archive(path, {"deploy/runtime.py": {"type": "file"}}, {}, False)

    def test_symlink_cannot_escape_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            (root/"deploy/leak").symlink_to("/etc/hosts")
            self.approve(root)
            with self.assertRaisesRegex(ValueError, "escapes"):
                package.approved_entries(root)


if __name__ == "__main__":
    unittest.main()
