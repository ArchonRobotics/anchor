# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Exercise the collection source installer without a network or collection venv."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import prepare_lerobot as sources


def spec(data):
    return {"type": "file", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class PrepareLeRobotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.destination = self.root / sources.PREFIX
        self.checkout = Path(temp.name) / "checkout"
        names = ["LICENSE", "lerobot/common/datasets/card_template.md"]
        names.extend(f"lerobot/module{i}.py" for i in range(15))
        self.blobs = {name: name.encode() for name in names}
        files = {name: spec(data) for name, data in self.blobs.items()}
        files[sources.RECEIPT] = spec(sources.provenance(files))
        entries = {sources.PREFIX + name: info for name, info in files.items()}
        (self.root / "config").mkdir(parents=True)
        (self.root / "config/runtime_resources.json").write_text(json.dumps({"entries": entries}))
        offline = mock.patch.dict(os.environ, {"UV_OFFLINE": "0"})
        offline.start()
        self.addCleanup(offline.stop)

    def test_real_catalog_matches_generated_receipt(self):
        files = sources.catalog(sources.ROOT)
        receipt = json.loads(sources.provenance(files))
        self.assertEqual(len(receipt["files_sha256"]), 17)
        self.assertIn("lerobot/common/datasets/lerobot_dataset.py", receipt["files_sha256"])
        self.assertEqual(receipt["commit"], sources.REVISION)

    def test_download_once_and_refuse_tampering(self):
        with mock.patch.object(sources, "download", side_effect=lambda name, limit: self.blobs[name]) as fetch:
            sources.prepare(self.root)
            self.assertEqual(fetch.call_count, 17)
            fetch.reset_mock()
            sources.prepare(self.root)
            (self.destination / "LICENSE").write_bytes(b"MODIFY!")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                sources.prepare(self.root)
            self.assertEqual((self.destination / "LICENSE").read_bytes(), b"MODIFY!")
            fetch.assert_not_called()

    def test_download_uses_pinned_revision_and_caps_response(self):
        with mock.patch.object(sources, "urlopen", return_value=io.BytesIO(b"oversize")) as request:
            self.assertEqual(sources.download("LICENSE", 3), b"over")
            request.assert_called_once_with(
                f"https://raw.githubusercontent.com/huggingface/lerobot/{sources.REVISION}/LICENSE", timeout=25
            )

    def test_failed_fetch_never_publishes_partial_install(self):
        with mock.patch.object(sources, "download", return_value=b"invalid"):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                sources.prepare(self.root)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_offline_install_and_verify_only(self):
        for name, data in self.blobs.items():
            path = self.checkout / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (self.checkout / "extra.py").touch()
        (self.checkout / sources.RECEIPT).write_text("untrusted")
        with mock.patch.object(sources, "download") as fetch:
            with self.assertRaises(ValueError):
                sources.prepare(self.root, verify_only=True)
            os.environ["UV_OFFLINE"] = "1"
            with self.assertRaises(ValueError):
                sources.prepare(self.root)
            sources.prepare(self.root, source_dir=self.checkout)
            self.assertFalse((self.destination / "extra.py").exists())
            sources.prepare(self.root, verify_only=True)
            (self.destination / sources.RECEIPT).write_text("{}")
            with self.assertRaisesRegex(ValueError, "SOURCE_PROVENANCE"):
                sources.prepare(self.root, verify_only=True)
            fetch.assert_not_called()

    def test_reject_symlinked_parent(self):
        self.checkout.mkdir()
        self.destination.parent.symlink_to(self.checkout, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "local LeRobot directory"):
            sources.prepare(self.root)
        self.assertEqual(list(self.checkout.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
