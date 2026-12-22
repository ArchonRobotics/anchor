# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_planner_profile import MODEL, prepare


class PlannerProfileTest(unittest.TestCase):
    def test_resource_identity_and_existing_file_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "artifacts/planner/motionbricks"
            config = root / "deploy/config/planner/current"
            source.mkdir(parents=True)
            config.mkdir(parents=True)
            (root / "config").mkdir()
            expected = {}
            for name in (MODEL, MODEL + ".targets.npy"):
                (source / name).write_bytes(name.encode())
                expected[name] = hashlib.sha256(name.encode()).hexdigest()
            (root / "config/planner_v52.json").write_text(json.dumps({"files": expected}))
            (config / "locomotion.json").write_text('{"turning_reference": true}')
            (config / "tuning.json").write_text('{"idle_stand_hold": true}')
            output = root / "candidate"
            (source / MODEL).write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                prepare(root, output)
            self.assertFalse(output.exists())
            (source / MODEL).write_bytes(MODEL.encode())
            self.assertEqual(prepare(root, output), output / MODEL)
            self.assertEqual(len(list(output.iterdir())), 4)
            prepare(root, output)  # Identical resources may be reused.
            (output / (MODEL + ".tuning.json")).write_text("user settings")
            with self.assertRaises(FileExistsError):
                prepare(root, output)
            self.assertEqual((output / (MODEL + ".tuning.json")).read_text(), "user settings")


if __name__ == "__main__":
    unittest.main()
