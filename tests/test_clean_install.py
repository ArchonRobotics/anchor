# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from assemble_release import assemble, selected_entries
import test_public_package as fixtures
package = fixtures.package


class CleanInstallTests(unittest.TestCase):
    def test_optional_dependencies_do_not_leak_into_a_default_bundle(self):
        root = Path(__file__).resolve().parents[1]
        entries = json.loads((root / package.RESOURCES).read_text())["entries"]
        entries["data/offline/local/hprime.npz"] = {"group": "motion"}
        default = selected_entries(root, entries)
        self.assertIn("_assets/deploy", default)
        self.assertIn("policy/anchor_1_release_v0/encoder.onnx", default)
        self.assertFalse(any(k.startswith(("data/", "artifacts/", "deploy/thirdparty/",
                                           "external_dependencies/")) for k in default))
        with self.assertRaisesRegex(ValueError, "sdk-arch"):
            selected_entries(root, entries, with_pico=True)
        extended = selected_entries(root, entries, sdk_arch="x86_64", with_pico=True,
                                    with_collection=True, with_planner=True)
        self.assertTrue(set(default) < set(extended))
        self.assertIn("artifacts/planner/motionbricks/NOTICE.txt", extended)
        self.assertIn("external_dependencies/lerobot/LICENSE", extended)
        self.assertFalse(any("/aarch64/" in k or "/._" in k for k in extended))

    def test_default_model_manifest_rejects_mixed_resource_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, resources = base/"source", base/"resources"
            source.mkdir(); resources.mkdir()
            fixtures.PublicPackageTests().make_tree(source)
            model = "policy/anchor_1_release_v0"
            data = b"selected model"
            identity = {"type": "file", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            (resources/model).mkdir(parents=True)
            (resources/model/"decoder.onnx").write_bytes(data)
            (source/model).mkdir(parents=True)
            manifest = source/model/"model_manifest.json"
            manifest.write_text(json.dumps({"files": {"decoder.onnx": identity}}))
            (source/package.RESOURCES).write_text(json.dumps({"schema": "anchor_runtime_resources_v1", "entries": {
                f"{model}/decoder.onnx": identity}}))
            fixtures.PublicPackageTests().approve(source)
            assemble(source, resources, base/"good")
            manifest.write_text(json.dumps({"files": {"decoder.onnx": dict(identity, sha256="0"*64)}}))
            fixtures.PublicPackageTests().approve(source)
            with self.assertRaisesRegex(ValueError, "Mixed model package: anchor_1_release_v0/decoder.onnx"):
                assemble(source, resources, base/"mixed")
            self.assertFalse((base/"mixed").exists())

    def test_clean_install_ignores_unlisted_old_files_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, resources, output = (base/name for name in ("source", "resources", "output"))
            source.mkdir(); resources.mkdir()
            fixtures.PublicPackageTests().make_tree(source)
            data = b"known resource"
            (resources/"asset.bin").write_bytes(data)
            (resources/"obsolete.py").write_text("# must never be copied")
            info = {"schema": "anchor_runtime_resources_v1", "entries": {
                "asset.bin": {"type": "file", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}}
            (source/package.RESOURCES).write_text(json.dumps(info))
            fixtures.PublicPackageTests().approve(source)
            assemble(source, resources, output)
            self.assertEqual((output/"asset.bin").read_bytes(), data)
            self.assertFalse((output/"obsolete.py").exists())
            with self.assertRaisesRegex(ValueError, "new directory"):
                assemble(source, resources, output)
            (resources/"asset.bin").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                assemble(source, resources, base/"bad")
            self.assertFalse((base/"bad").exists())
            (resources/"asset.bin").unlink()
            (resources/"asset.bin").symlink_to(source/package.MANIFEST)
            with self.assertRaisesRegex(ValueError, "escapes"):
                assemble(source, resources, base/"escape")


if __name__ == "__main__":
    unittest.main()
