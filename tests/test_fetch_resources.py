# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_resources as fetch


class ResourceRestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "repo"
        self.model = self.root / "policy/model"
        self.model.mkdir(parents=True)
        (self.root / "config").mkdir()
        self.source = self.base / "source"
        self.source.mkdir()
        self.names = ["encoder.onnx", "decoder.onnx", "numeric_fixture.npz"]
        files = {}
        for name in self.names + ["observation_config.yaml"]:
            data = (name + " accepted content").encode()
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            target = self.source if name in self.names else self.model
            (target / name).write_bytes(data)
        (self.model / "model_manifest.json").write_text(json.dumps({"files": files}))
        self.catalog = {"schema": "anchor_resource_downloads_v1", "default_group": "model", "groups": {
            "model": {"status": "available", "model_manifest": "policy/model/model_manifest.json",
                      "download_files": self.names, "huggingface": None},
            "assets": {"status": "pending_publication"}}}
        self.save_catalog()

    def save_catalog(self):
        (self.root / fetch.CATALOG).write_text(json.dumps(self.catalog))

    def assert_no_downloads(self):
        self.assertTrue(all(not (self.model / name).exists() for name in self.names))
        self.assertFalse(list(self.model.glob(".anchor-resource-*")))

    def test_restore_idempotent_and_preserves_source_owned_metadata(self):
        metadata = (self.model / "observation_config.yaml").read_bytes()
        (self.source / "observation_config.yaml").write_text("stale NAS metadata is not installed")
        report = fetch.restore(self.root, source_dir=self.source)
        self.assertTrue(report["passed"])
        self.assertCountEqual(report["installed"], self.names)
        self.assertEqual((self.model / "observation_config.yaml").read_bytes(), metadata)
        self.assertEqual(fetch.restore(self.root)["installed"], [])
        self.assertTrue(fetch.restore(self.root, verify_only=True)["passed"])

    def test_tampered_or_incomplete_source_installs_nothing(self):
        bad = self.source / self.names[-1]
        bad.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            fetch.restore(self.root, source_dir=self.source)
        self.assert_no_downloads()
        bad.unlink()
        with self.assertRaisesRegex(ValueError, "Missing source"):
            fetch.restore(self.root, source_dir=self.source)
        self.assert_no_downloads()

    def test_destination_conflict_and_bad_source_metadata_are_not_overwritten(self):
        target = self.model / self.names[0]
        target.write_bytes(b"another model")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            fetch.restore(self.root, source_dir=self.source)
        self.assertEqual(target.read_bytes(), b"another model")
        target.unlink()
        config = self.model / "observation_config.yaml"
        config.write_bytes(b"changed configuration")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            fetch.restore(self.root, source_dir=self.source)
        self.assert_no_downloads()

    def test_symlink_sources_destinations_and_manifest_are_rejected(self):
        source = self.source / self.names[0]
        data = source.read_bytes()
        source.unlink()
        elsewhere = self.base / "outside"
        elsewhere.write_bytes(data)
        source.symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "symlink"):
            fetch.restore(self.root, source_dir=self.source)
        self.assert_no_downloads()
        source.unlink(); source.write_bytes(data)
        (self.model / self.names[0]).symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "symlink"):
            fetch.restore(self.root, source_dir=self.source)
        (self.model / self.names[0]).unlink()
        mf = self.model / "model_manifest.json"
        text = mf.read_text(); mf.unlink()
        elsewhere.write_text(text); mf.symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "symlink"):
            fetch.restore(self.root, source_dir=self.source)

    def test_unsafe_paths_are_rejected(self):
        for path in ("../outside", "/outside", "./file", "a//b", "a/../b", "a\\b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                fetch.relative_path(path)
        self.catalog["groups"]["model"]["model_manifest"] = "../outside"
        self.save_catalog()
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            fetch.restore(self.root, source_dir=self.source)

    def test_unpublished_assets_and_missing_configuration_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "not published"):
            fetch.restore(self.root, group="assets")
        with self.assertRaisesRegex(ValueError, "Resources are missing"):
            fetch.restore(self.root)
        with self.assertRaisesRegex(ValueError, "owner/repository"):
            fetch.restore(self.root, huggingface=True)
        with self.assertRaisesRegex(ValueError, "Missing resource"):
            fetch.restore(self.root, verify_only=True)
        self.assert_no_downloads()

    def test_huggingface_requires_pinned_revision_and_verifies_downloaded_bytes(self):
        with self.assertRaisesRegex(ValueError, "40-character"):
            fetch.restore(self.root, hf_repo="owner/model", hf_revision="main")
        downloaded = []
        def download(**kwargs):
            downloaded.append(kwargs)
            return str(self.source / Path(kwargs["filename"]).name)
        fake = mock.Mock(hf_hub_download=download)
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake}):
            report = fetch.restore(self.root, hf_repo="owner/model", hf_revision="a"*40,
                                   hf_subdir="policy/model")
        self.assertTrue(report["passed"])
        self.assertEqual(len(downloaded), 3)
        self.assertEqual(downloaded[0]["revision"], "a"*40)
        self.assertTrue(all(x["filename"].startswith("policy/model/") for x in downloaded))
        self.assertTrue(all("token" not in x for x in downloaded))

    def test_publish_failure_rolls_back_new_files_and_preserves_existing(self):
        existing = self.model / self.names[0]
        existing.write_bytes((self.source / self.names[0]).read_bytes())
        original = fetch.os.link
        calls = []
        def link(source, destination):
            calls.append(destination)
            if len(calls) == 2:
                raise OSError("simulated write failure")
            return original(source, destination)
        with mock.patch.object(fetch.os, "link", side_effect=link):
            with self.assertRaisesRegex(OSError, "write failure"):
                fetch.restore(self.root, source_dir=self.source)
        self.assertTrue(existing.is_file())
        self.assertFalse((self.model / self.names[1]).exists())
        self.assertFalse((self.model / self.names[2]).exists())
        self.assertFalse(list(self.model.glob(".anchor-resource-*")))


if __name__ == "__main__":
    unittest.main()
