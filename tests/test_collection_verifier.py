# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""A failed validation must replace an earlier PASS receipt."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / ".venv_collect/bin/python").exists(), "Install the collection environment first")
class VerificationFailureTests(unittest.TestCase):
    def test_failed_run_replaces_old_pass_and_rejects_optimization(self):
        with tempfile.TemporaryDirectory(prefix="anchor-verifier-failure-") as temp:
            report = Path(temp) / "report.json"
            for flags, error in (([], "FileNotFoundError"), (["-O"], "do not run Python with -O")):
                with self.subTest(flags=flags):
                    report.write_text(json.dumps({"status": "PASS", "old_receipt": True}))
                    result = subprocess.run(
                        [str(ROOT / "run_collection.sh"), *flags, "scripts/verify_collection.py",
                         "--dataset", str(Path(temp) / "does_not_exist"), "--report", str(report)],
                        cwd=ROOT, text=True, capture_output=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    receipt = json.loads(report.read_text())
                    self.assertEqual(receipt["status"], "FAIL")
                    self.assertIn(error, receipt["error"])
                    self.assertNotIn("old_receipt", receipt)


if __name__ == "__main__":
    unittest.main()
