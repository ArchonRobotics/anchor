# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Policy selection and visible validation progress without robot/GPU resources."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/scripts"))
from select_policy import resolve_policy
import validate_feedback_engine as validation
from bind_feedback_runtime import bind_config
REAL_STARTUP_IDENTITY = validation.startup_identity
import initialize_machine_identity as provisioning


class SelectionTests(unittest.TestCase):
    def test_unsupported_contract_is_rejected_by_all_python_entrypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = folder / "observation_config.yaml"
            checkpoint = folder / "model_step_000001"
            unsupported = "unsupported_contract"
            config.write_text(f"deployment_contract: {unsupported}\n")
            for check in (
                lambda: resolve_policy(checkpoint, config=config),
                lambda: bind_config(config, folder / "bound", checkpoint=checkpoint),
                lambda: validation.load_package(config, checkpoint, folder),
            ):
                with self.assertRaisesRegex(ValueError, "Unsupported deployment contract"):
                    check()
            # Removing the YAML marker must not turn a unsupported model into a legacy pass.
            config.write_text("# legacy YAML without a contract\n")
            Path(str(checkpoint) + "_feedback_contract.json").write_text(
                json.dumps({"deployment_contract": unsupported}))
            with self.assertRaisesRegex(ValueError, "Unsupported deployment contract"):
                validation.load_package(config, checkpoint, folder)
            self.assertFalse((folder / "bound").exists())

    def test_default_feedback_and_architecture_mismatch(self):
        # Resolve the default from a minimal package, independent of downloaded weights.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "policy/anchor_1_release_v0"
            folder.mkdir(parents=True)
            (folder / "observation_config.yaml").write_text(
                "deployment_contract: anchor_feedback_v1\nerror_source: reference\n")
            for role in ("encoder", "decoder"):
                (folder / (role + ".onnx")).touch()
            policy = resolve_policy(repo_root=root)
            self.assertEqual(policy["checkpoint"], folder)
            self.assertEqual(policy["encoder"], folder / "encoder.onnx")
            self.assertEqual(policy["decoder"], folder / "decoder.onnx")
            self.assertEqual((policy["architecture"], policy["decoder_width"], policy["error_source"]),
                             ("feedback", 1319, "reference"))
            self.assertEqual(resolve_policy(error_source="reconstructed", repo_root=root)["error_source"],
                             "reconstructed")
            with self.assertRaisesRegex(ValueError, "conflicts"):
                resolve_policy(policy["checkpoint"], architecture="legacy", repo_root=root)

    def test_portable_and_legacy_fallback_do_not_hide_explicit_missing_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for role in ("encoder", "decoder"):
                (folder / (role + ".onnx")).touch()
            policy = resolve_policy(folder, architecture="legacy", repo_root=ROOT)
            self.assertEqual(policy["config"], ROOT / "config/observation_sparse_994.yaml")
            self.assertEqual(policy["decoder_width"], 994)
            self.assertEqual(policy["error_source"], "")
            with self.assertRaises(FileNotFoundError):
                resolve_policy(folder, folder / "observation_config.yaml", "legacy", repo_root=ROOT)
            (folder / "observation_config.yaml").write_text("deployment_contract: anchor_feedback_v1\nerror_source: reference\n")
            self.assertEqual(resolve_policy(folder)["error_source"], "reference")
            (folder / "decoder.onnx").unlink()
            with self.assertRaisesRegex(ValueError, "Model file not found"):
                resolve_policy(folder)


class AcceptanceCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runner = self.root / "runner"
        self.runner.write_text("binary")
        self.config = self.root / "source.yaml"
        self.config.write_text("source config")
        self.bound = self.root / "bound.yaml"
        self.bound.write_text("bound config")
        self.package = dict(config=self.bound, source_config=self.config, decoder_recipe="v5")
        self.paths = dict(runner=self.runner, config=self.bound, source_config=self.config)
        self.binding = dict(machine=dict(mac="mac", serial="nx"), runtime="runtime1")
        self.receipt_path = self.root / "receipt/acceptance.json"
        self.receipt_path.parent.mkdir()
        self.output = self.root / "cache"
        self.calls = 0
        recipe = patch.object(validation, "package_recipe", side_effect=lambda package: package["decoder_recipe"])
        recipe.start()
        self.addCleanup(recipe.stop)
        for name, value in (("control_processes", []), ("startup_identity", self.binding),
                            ("acceptance_identity_paths", self.paths), ("receipt_matches_current", True)):
            patched = patch.object(validation, name, return_value=value)
            setattr(self, name, patched.start())
            self.addCleanup(patched.stop)
        patched = patch.object(validation, "_validate_locked", side_effect=self.full_validation)
        self.full = patched.start()
        self.addCleanup(patched.stop)
        patched = patch.object(validation, "progress")
        patched.start()
        self.addCleanup(patched.stop)

    def full_validation(self, *args):
        self.calls += 1
        self.receipt_path = self.root / f"receipt_{self.calls}" / "acceptance.json"
        self.receipt_path.parent.mkdir()
        receipt = dict(passed=True, compile_recipe=self.package["decoder_recipe"],
                       run_directory=str(self.receipt_path.parent), identity={
            key: dict(path=str(p.resolve()), sha256=validation.sha256(p)) for key, p in self.paths.items()})
        validation.write_json(self.receipt_path, receipt)
        return receipt

    def run_validation(self, interface="eth0", switch=None):
        return validation.validate(self.package, self.runner, self.output, self.root, switch, interface)

    def test_first_pass_writes_binding_second_pass_skips_native_work(self):
        first = self.run_validation()
        self.assertEqual(self.run_validation(), first)
        self.assertEqual(self.calls, 1)
        self.assertTrue(bool(list((self.output / "startup_acceptance").glob("*.json"))))
        # The receipt API expects the source YAML while comparing the exact bound YAML too.
        self.assertEqual(self.receipt_matches_current.call_args.args[0]["config"], self.config)

    def test_machine_runtime_model_code_config_and_evidence_changes_revalidate(self):
        self.run_validation()
        self.startup_identity.return_value = dict(self.binding, machine=dict(mac="other", serial="nx"))
        self.run_validation()
        self.startup_identity.return_value = dict(self.binding, machine=dict(mac="other", serial="other"))
        self.run_validation()
        self.startup_identity.return_value = dict(self.binding, runtime="runtime2")
        self.run_validation()
        self.assertEqual(self.calls, 4)
        for path in (self.runner, self.config, self.bound):
            path.write_text(path.read_text() + "changed")
            before = self.calls
            self.run_validation()
            self.assertEqual(self.calls, before + 1)
        self.receipt_matches_current.return_value = False  # Changed engine/FK/recipe/numeric evidence.
        before = self.calls
        self.run_validation()
        self.assertEqual(self.calls, before + 1)

    def test_model_bytes_and_recipe_have_separate_records_and_require_acceptance(self):
        model = self.root / "decoder.onnx"
        model.write_bytes(b"weights A")
        self.paths["decoder_onnx"] = model
        first = self.run_validation()
        model.write_bytes(b"weights B")
        self.run_validation()
        self.assertEqual(self.calls, 2)
        model.write_bytes(b"weights A")
        self.assertEqual(self.run_validation(), first)
        self.assertEqual(self.calls, 2)
        self.package["decoder_recipe"] = "new recipe"
        self.run_validation()
        self.assertEqual(self.calls, 3)
        self.package["decoder_recipe"] = "v5"
        self.assertEqual(self.run_validation(), first)
        self.assertEqual(self.calls, 3)

    def test_failed_receipt_is_never_certified(self):
        self.full.side_effect = lambda *args: dict(passed=False, identity={}, run_directory=str(self.root))
        with self.assertRaisesRegex(ValueError, "did not certify"):
            self.run_validation()
        self.assertFalse((self.output / "startup_acceptance").exists())

    def test_corrupt_missing_receipts_and_missing_identity_revalidate(self):
        self.run_validation()
        cache = next((self.output / "startup_acceptance").glob("*.json"))
        cache.write_text("{broken")
        self.run_validation()
        self.receipt_path.unlink()
        self.run_validation()
        self.assertEqual(self.calls, 3)
        self.startup_identity.side_effect = ValueError("NX serial unavailable")
        self.run_validation()
        self.assertEqual(self.calls, 4)

    def test_force_validation_switch_and_failures_cannot_create_a_pass(self):
        self.run_validation(interface=None)
        self.run_validation(switch=self.root / "peer")
        self.assertEqual(self.calls, 2)
        self.startup_identity.assert_not_called()
        self.assertFalse((self.output / "startup_acceptance").exists())
        self.full.side_effect = ValueError("numeric failure")
        with self.assertRaisesRegex(ValueError, "numeric failure"):
            self.run_validation()
        self.assertFalse((self.output / "startup_acceptance").exists())

    def test_runtime_changes_during_validation_refuse_launch(self):
        self.startup_identity.side_effect = [self.binding, dict(self.binding, runtime="changed")]
        with self.assertRaisesRegex(ValueError, "changed during acceptance"):
            self.run_validation()
        self.assertFalse((self.output / "startup_acceptance").exists())

    def test_active_controller_refuses_even_a_cache_hit(self):
        self.run_validation()
        self.control_processes.return_value = ["controller"]
        with self.assertRaisesRegex(ValueError, "Controller is running"):
            self.run_validation()
        self.assertEqual(self.calls, 1)

    def test_machine_identity_requires_nic_and_serial_and_strips_device_tree_nul(self):
        def read(path, *args, **kwargs):
            return "02:12:34:56:78:90\n" if path.name == "address" else "NX123\x00"
        with patch.object(Path, "exists", return_value=True), patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "read_text", read):
            identity = validation.machine_identity("eth0")
            self.assertEqual(identity["serial_sha256"], validation.hashlib.sha256(b"NX123").hexdigest())
            self.assertNotIn("NX123", str(identity))
            def missing_serial(path, *args, **kwargs):
                if path.name == "address": return "02:12:34:56:78:90"
                raise FileNotFoundError(path)
            with patch.object(Path, "read_text", missing_serial):
                with self.assertRaisesRegex(ValueError, "serial number unavailable"):
                    validation.machine_identity("eth0")
        for name in ("lo", "../eth0", "", ".."):
            with self.assertRaises(ValueError):
                validation.machine_identity(name)

    def test_auto_interface_and_dmi_serial_fallback_reject_placeholders(self):
        def read(path, *args, **kwargs):
            if path.name == "address": return "02:12:34:56:78:90"
            if path.name == "product_serial": return "To be filled by O.E.M."
            if path.name == "board_serial": return "BOARD123"
            raise FileNotFoundError(path)
        with patch.object(Path, "iterdir", return_value=iter([Path("/sys/class/net/eth0")])), \
             patch.object(Path, "exists", return_value=True), patch.object(Path, "read_text", read):
            identity = validation.machine_identity("auto")
            self.assertEqual(identity["serial_sha256"], validation.hashlib.sha256(b"BOARD123").hexdigest())
            self.assertEqual(identity["serial_source"], "/sys/class/dmi/id/board_serial")
        with patch.object(Path, "iterdir", return_value=iter([])):
            with self.assertRaisesRegex(ValueError, "No physical NIC"):
                validation.machine_identity("auto")

    def test_runtime_probe_binds_actual_library_bytes_and_rejects_unresolved_dependencies(self):
        library = self.root / "libnvinfer.so"
        library.write_bytes(b"accepted runtime")
        probe = dict(schema="anchor_feedback_runtime_identity_v1", GPU_uuid="1" * 32, libraries=[str(library)])
        responses = [SimpleNamespace(stdout=json.dumps(probe)), SimpleNamespace(stdout='{"onnxruntime":"1.16.3"}'),
                     SimpleNamespace(stdout=f"libnvinfer.so => {library} (0x123)\n")]
        # Exercise the real probe, not the wrapper's test double.
        with patch.object(validation, "machine_identity", return_value=self.binding["machine"]), \
             patch.object(validation.subprocess, "run", side_effect=responses):
            first = REAL_STARTUP_IDENTITY("eth0", self.runner, self.root)
        library.write_bytes(b"updated runtime")
        with patch.object(validation, "machine_identity", return_value=self.binding["machine"]), \
             patch.object(validation.subprocess, "run", side_effect=responses):
            second = REAL_STARTUP_IDENTITY("eth0", self.runner, self.root)
        self.assertNotEqual(first, second)
        responses[-1] = SimpleNamespace(stdout="libnvinfer.so => not found\n")
        with patch.object(validation, "machine_identity", return_value=self.binding["machine"]), \
             patch.object(validation.subprocess, "run", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "unresolved shared libraries"):
                REAL_STARTUP_IDENTITY("eth0", self.runner, self.root)


class ProvisionedIdentityTests(unittest.TestCase):
    def test_initialize_then_read_without_privilege_and_no_pass_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "machine-identity"
            mac = "02:12:34:56:78:90"
            machine = dict(mac_sha256=validation.hashlib.sha256(mac.encode()).hexdigest(),
                           serial_sha256="a" * 64, serial_source="/sys/class/dmi/id/product_serial")
            with patch.object(provisioning.os, "geteuid", return_value=0), \
                 patch.object(provisioning, "MACHINE_IDENTITY_DIRECTORY", root), \
                 patch.object(provisioning, "machine_identity", return_value=machine) as read_hardware, \
                 patch.object(provisioning, "host_id_hash", return_value="host"), \
                 patch.object(provisioning, "check_identity_permissions"):
                path = provisioning.initialize("eth0")
                read_hardware.assert_called_once_with("eth0", allow_provisioned=False)
            record = json.loads(path.read_text())
            self.assertNotIn("passed", record)  # Provisioning never substitutes for numerical acceptance.
            self.assertEqual(path.stat().st_mode & 0o777, 0o644)
            with patch.object(validation, "MACHINE_IDENTITY_DIRECTORY", root), \
                 patch.object(validation, "host_id_hash", return_value="host"), \
                 patch.object(validation, "check_identity_permissions"):
                self.assertEqual(validation.provisioned_machine_identity(mac), machine)
                with patch.object(validation, "host_id_hash", return_value="different-host"):
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        validation.provisioned_machine_identity(mac)
                record["machine"]["mac_sha256"] = "b" * 64
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    validation.provisioned_machine_identity(mac)
                path.write_text("{corrupt")
                with self.assertRaises(ValueError):
                    validation.provisioned_machine_identity(mac)

    def test_unprivileged_initialization_is_refused(self):
        with patch.object(provisioning.os, "geteuid", return_value=1000), \
             patch.object(provisioning, "machine_identity") as read:
            with self.assertRaisesRegex(ValueError, "sudo"):
                provisioning.initialize("auto")
            read.assert_not_called()

    def test_identity_permissions_reject_writable_user_owned_or_symlinked_evidence(self):
        for uid, mode, symlink in [(1000, 0o100644, False), (0, 0o100666, False), (0, 0o100644, True)]:
            with patch.object(Path, "lstat", return_value=SimpleNamespace(st_uid=uid, st_mode=mode)), \
                 patch.object(Path, "is_symlink", return_value=symlink):
                with self.assertRaises(ValueError):
                    validation.check_identity_permissions(Path("/var/lib/anchor/id.json"))
        with patch.object(Path, "lstat", return_value=SimpleNamespace(st_uid=0, st_mode=0o100644)), \
             patch.object(Path, "is_symlink", return_value=False):
            validation.check_identity_permissions(Path("/var/lib/anchor/id.json"))

    def test_readable_serial_takes_priority_and_missing_serial_uses_provisioning(self):
        def read(path, *args, **kwargs):
            if path.name == "address": return "02:12:34:56:78:90"
            raise PermissionError(path)
        provisioned = {"serial_sha256": "old"}
        with patch.object(Path, "exists", return_value=True), patch.object(Path, "read_text", read), \
             patch.object(validation, "provisioned_machine_identity", return_value=provisioned) as stored:
            self.assertEqual(validation.machine_identity("eth0"), provisioned)
            with self.assertRaisesRegex(ValueError, "initialize once with sudo"):
                validation.machine_identity("eth0", allow_provisioned=False)
            stored.assert_called_once()
            with patch.object(Path, "read_text", lambda p: "02:12:34:56:78:90" if p.name == "address" else "NEW_SN"):
                live = validation.machine_identity("eth0")
                self.assertNotEqual(live, provisioned)
                stored.assert_called_once()


class ProgressTests(unittest.TestCase):
    def test_heartbeat_completion_failure_and_stdout_is_clean(self):
        error_output, output, heartbeat = io.StringIO(), io.StringIO(), threading.Event()
        original = validation.progress
        def record(message):
            original(message)
            if message.startswith("WAIT"):
                heartbeat.set()
        with redirect_stderr(error_output), redirect_stdout(output), patch.object(validation, "progress", record):
            with validation.progress_stage("slow hash", interval=.01):
                self.assertTrue(heartbeat.wait(1))
            with self.assertRaisesRegex(ValueError, "bad hash"):
                with validation.progress_stage("bad package"):
                    raise ValueError("bad hash")
        self.assertEqual(output.getvalue(), "")
        for text in ("START slow hash", "WAIT slow hash", "DONE slow hash", "FAILED bad package"):
            self.assertIn(text, error_output.getvalue())

    def test_native_worker_failure_keeps_log_and_refuses_success(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(validation, "control_processes", return_value=[]):
            log = Path(tmp) / "worker.log"
            with redirect_stderr(io.StringIO()) as output:
                with self.assertRaisesRegex(ValueError, "Production API numeric runner failed"):
                    validation.run_api([sys.executable, "-c", "print('native failure'); raise SystemExit(7)"], log)
            self.assertIn("native failure", log.read_text())
            self.assertIn("FAILED Production API", output.getvalue())


if __name__ == "__main__":
    unittest.main()
