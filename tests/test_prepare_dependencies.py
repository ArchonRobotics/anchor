# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Check SDK selection and failure behavior without network, GPUs or hardware."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_dependencies as sdk


def entry(content):
    return {"type": "file", "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


class DependencyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.root.mkdir()
        self.source = self.root.parent / "source"
        self.source.mkdir()

    def test_host_and_optional_input_filter(self):
        for arch in sdk.ORT:
            basic = sdk.sdk_entries(ROOT, arch, False)
            pico = sdk.sdk_entries(ROOT, arch, True)
            self.assertLess(set(basic), set(pico))
            self.assertTrue(all(n.startswith(sdk.PICO) for n in set(pico) - set(basic)))
            self.assertFalse(any(n.startswith(sdk.PICO) for n in basic))
            self.assertFalse(any("/._" in n or "/setup_" in n for n in pico))
            self.assertEqual(sdk.DDS_LIB in basic, arch == "x86_64")
            self.assertIn(sdk.UNITREE + f"thirdparty/lib/{arch}/libddsc.so", basic)
            wrong = "/aarch64/" if arch == "x86_64" else "/x86_64/"
            self.assertFalse(any(wrong in n for n in pico))
            self.assertEqual(any(n.startswith(sdk.NATIVE) for n in basic), arch == "x86_64")

    def test_tracked_sdk_files_match_provenance(self):
        platform = json.loads((ROOT / "config/runtime_resources.json").read_text())["entries"]
        for source in json.loads((ROOT / "external_dependencies/SDK_SOURCES.json").read_text()):
            for name, digest in source["files_sha256"].items():
                path = f"external_dependencies/{source['directory']}/{name}"
                actual = platform[path]["sha256"] if path in platform else sdk.resources.digest(ROOT / path)
                self.assertEqual(actual, digest, path)

    def test_bad_implicit_link_is_rejected(self):
        manifest = json.loads((ROOT / "config/runtime_resources.json").read_text())
        manifest["entries"][sdk.NATIVE + "lib"]["target"] = "../../../other"
        (self.root / "config").mkdir()
        (self.root / "config/runtime_resources.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Unexpected SDK link"):
            sdk.sdk_entries(self.root, "x86_64", False)

    def test_offline_import_verifies_before_install_and_reuses_existing_files(self):
        entries = {"sdk/a": entry(b"abc"), "sdk/b": entry(b"def"),
                   "sdk/current": {"type": "symlink", "target": "b"}}
        (self.source / "sdk").mkdir()
        (self.source / "sdk/a").write_bytes(b"abc")
        (self.source / "sdk/b").write_bytes(b"bad")
        with patch.object(sdk, "sdk_entries", return_value=entries), \
             patch.object(sdk, "stage_downloads", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Missing installed"):
                sdk.prepare(self.root, "x86_64", check=True)
            self.assertEqual(list(self.root.iterdir()), [])
            with self.assertRaisesRegex(ValueError, "SHA256"):
                sdk.prepare(self.root, "x86_64", source_dir=self.source)
            self.assertFalse((self.root / "sdk/a").exists())
            (self.source / "sdk/b").write_bytes(b"def")
            self.assertEqual(sdk.prepare(self.root, "x86_64", source_dir=self.source), 3)
            self.assertEqual((self.root / "sdk/current").read_bytes(), b"def")
            self.assertEqual(sdk.prepare(self.root, "x86_64"), 0)
            self.assertEqual(sdk.prepare(self.root, "x86_64", check=True), 0)
            (self.root / "sdk/b").write_bytes(b"local")
            with self.assertRaisesRegex(ValueError, "Existing file differs"):
                sdk.prepare(self.root, "x86_64", source_dir=self.source)
            self.assertEqual((self.root / "sdk/b").read_bytes(), b"local")

    def test_no_install_through_parent_symlink(self):
        (self.root / "sdk").symlink_to(self.source)
        with patch.object(sdk, "sdk_entries", return_value={"sdk/a": entry(b"abc")}):
            with self.assertRaisesRegex(ValueError, "symlink"):
                sdk.prepare(self.root, "x86_64")
        self.assertFalse((self.source / "a").exists())

    def test_unexpected_tar_link_cannot_supply_a_header(self):
        def download(path, *args):
            with tarfile.open(path, "w:gz") as tar:
                member = tarfile.TarInfo("cyclonedds-0.10.2/header")
                member.type, member.linkname = tarfile.SYMTYPE, "../../other"
                tar.addfile(member)
                extra = tarfile.TarInfo("../escape")
                extra.size = 3
                tar.addfile(extra, io.BytesIO(b"bad"))

        with patch.object(sdk, "download", side_effect=download):
            with self.assertRaisesRegex(ValueError, "Unexpected SDK archive member"):
                sdk.stage_downloads(self.root, {sdk.DDS + "header": entry(b"bad")}, "x86_64")
        self.assertFalse((self.root.parent / "escape").exists())

    def test_missing_shared_link_target_still_rolls_back_assets(self):
        entries = {sdk.resources.LINK: {"type": "symlink", "target": sdk.resources.LINK_TARGET}}
        with self.assertRaisesRegex(ValueError, "shared deploy link"):
            sdk.resources.install(self.root, self.source, entries)
        self.assertFalse((self.root / sdk.resources.LINK).is_symlink())


if __name__ == "__main__":
    unittest.main()
