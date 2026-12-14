# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Noitom is required only when its input or explicit verification is selected."""
import importlib.metadata
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_environment
from deploy.scripts.mocap_zmq_streamer import AxisStudioStream


class OptionalNoitomTests(unittest.TestCase):
    def test_default_verifier_does_not_require_noitom(self):
        expected = dict(line.split("==") for line in (ROOT / "requirements.lock").read_text().splitlines()
                        if line and not line.startswith("#"))
        expected.update({"unitree-sdk2py": "1.0.1", "xrobotoolkit-sdk": "1.0.2"})
        dds = ModuleType("cyclonedds")
        dds.internal = ModuleType("cyclonedds.internal")
        dds.internal.DDS = SimpleNamespace(_dll_handle=SimpleNamespace(_name="/test/libddsc.so"))

        def version(name):
            if name == "mocap-api":
                raise importlib.metadata.PackageNotFoundError(name)
            return expected[name]

        with patch.object(verify_environment.sys, "version_info", (3, 10)), \
             patch.object(verify_environment.importlib.metadata, "version", side_effect=version) as versions, \
             patch.object(verify_environment.importlib, "import_module") as imports, \
             patch.object(verify_environment, "sha", return_value="same-library"), \
             patch.dict(sys.modules, {"cyclonedds": dds, "cyclonedds.internal": dds.internal}):
            result = verify_environment.verify_versions()
            self.assertNotIn("mocap-api", result)
            self.assertNotIn("mocap-api", [call.args[0] for call in versions.call_args_list])
            self.assertNotIn("mocap_api", [call.args[0] for call in imports.call_args_list])
            self.assertNotIn("xrobotoolkit-sdk", result)
            self.assertNotIn("xrobotoolkit_sdk", [call.args[0] for call in imports.call_args_list])
            self.assertEqual(verify_environment.verify_versions(with_pico=True)["xrobotoolkit-sdk"], "1.0.2")
            imports.assert_any_call("xrobotoolkit_sdk")
            with self.assertRaises(importlib.metadata.PackageNotFoundError):
                verify_environment.verify_versions(with_noitom=True)

    def test_pnl_start_reports_missing_sdk_before_opening_transport(self):
        stream = AxisStudioStream()
        with patch.dict(sys.modules, {"mocap_api": None}):
            with self.assertRaisesRegex(RuntimeError, "docs/noitom_sdk.md"):
                stream.start()
        self.assertFalse(stream._running)
        self.assertIsNone(stream._app)
        self.assertIsNone(stream._relay)


if __name__ == "__main__":
    unittest.main()
