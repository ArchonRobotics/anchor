# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Exercise preflight selection using local fixtures without robot processes."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.offline_library import main


class Terminal(io.StringIO):
    def isatty(self):
        return True


class OfflineLibraryTests(unittest.TestCase):
    def test_released_examples_contain_only_motion_arrays_and_format_metadata(self):
        from scripts.offline_library import DEFAULT_LIBRARY, load_library, verify_motion
        required = {"position.npy", "quaternion.npy", "fps.npy", "h_prime_position.npy",
                    "h_prime_quaternion.npy"}
        for motion in load_library(DEFAULT_LIBRARY):
            with self.subTest(motion=motion.id), zipfile.ZipFile(verify_motion(motion)) as archive:
                names = archive.namelist()
                self.assertEqual(len(names), len(set(names)))
                self.assertTrue(required <= set(names) <= required | {"source.npy", "source_fps.npy"})

    def test_default_track_matches_quick_start(self):
        from scripts.offline_library import default_track, DEFAULT_LIBRARY
        self.assertEqual(default_track(), DEFAULT_LIBRARY / "07_single_knee_kneel/hprime.npz")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="anchor motion library ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.entries = []
        for number, name, slug in ((1, "俯身摸地", "bend_touch_floor"), (2, "挥手", "wave")):
            relative = f"{number:02}_{slug}/hprime.npz"
            path = self.root / relative
            path.parent.mkdir()
            payload = f"prepared recording {number}".encode()
            path.write_bytes(payload)
            self.entries.append({"id": f"{number:02}", "name": name, "slug": slug,
                                 "file": relative, "frames": 823, "fps": 50,
                                 "sha256": hashlib.sha256(payload).hexdigest()})
        self.document = {"schema": "anchor_offline_library_v1", "motions": self.entries}
        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.document, ensure_ascii=False), encoding="utf-8")

    def run_command(self, *args, stdin=None):
        output, errors = io.StringIO(), io.StringIO()
        result = main(["--library", str(self.root), *args],
                      stdin=io.StringIO() if stdin is None else stdin,
                      stdout=output, stderr=errors)
        return result, output.getvalue(), errors.getvalue()

    def test_list_reports_names_duration_and_selection_keys(self):
        status, output, errors = self.run_command("--list")
        self.assertEqual((status, errors), (0, ""))
        self.assertIn("01  俯身摸地  16.46s  bend_touch_floor", output)
        self.assertIn("02  挥手", output)

    def test_each_exact_key_resolves_to_only_one_absolute_path(self):
        for key in ("01", "俯身摸地", "bend_touch_floor"):
            with self.subTest(key=key):
                status, output, errors = self.run_command("--motion", key)
                self.assertEqual((status, errors), (0, ""))
                self.assertEqual(output, str(self.root / self.entries[0]["file"]) + "\n")

    def test_interactive_menu_is_on_stderr_and_does_not_autoselect(self):
        status, output, errors = self.run_command(stdin=Terminal("02\n"))
        self.assertEqual(status, 0)
        self.assertEqual(output, str(self.root / self.entries[1]["file"]) + "\n")
        self.assertIn("Enter a motion ID, name or slug, then press Enter", errors)
        self.assertIn("俯身摸地", errors)
        for source in (io.StringIO("01\n"), Terminal(""), Terminal("\n")):
            with self.subTest(source=source):
                status, output, errors = self.run_command(stdin=source)
                self.assertEqual((status, output), (2, ""))
                self.assertTrue(errors)

    def test_unknown_key_and_sha_mismatch_do_not_return_a_path(self):
        self.assertEqual(self.run_command("--motion", "missing")[:2], (2, ""))
        (self.root / self.entries[0]["file"]).write_bytes(b"changed")
        status, output, errors = self.run_command("--motion", "01")
        self.assertEqual((status, output), (2, ""))
        self.assertIn("SHA-256 mismatch", errors)
        self.assertEqual(self.run_command("--motion", "02")[0], 0)
        self.assertEqual(self.run_command("--check-all")[0], 2)

    def test_check_all_verifies_every_file_and_detects_missing_recording(self):
        status, output, errors = self.run_command("--check-all")
        self.assertEqual((status, errors), (0, ""))
        self.assertIn("Verified 2 motions", output)
        (self.root / self.entries[1]["file"]).unlink()
        status, output, errors = self.run_command("--check-all")
        self.assertEqual((status, output), (2, ""))
        self.assertIn("Motion file not found", errors)

    def test_rejects_invalid_metadata_and_ambiguous_selection_keys(self):
        original = dict(self.entries[1])
        for field, value in (("id", "01"), ("name", "bend_touch_floor"),
                             ("name", "name\ncommand"), ("slug", " wave"),
                             ("frames", 0), ("frames", True), ("fps", 60),
                             ("fps", True), ("sha256", "bad"), ("file", self.entries[0]["file"])):
            with self.subTest(field=field, value=value):
                self.entries[1] = {**original, field: value}
                self.write_manifest()
                self.assertEqual(self.run_command("--list")[:2], (2, ""))
        self.entries[1] = original

    def test_rejects_absolute_traversal_and_symlink_escape_paths(self):
        original = self.entries[0]["file"]
        outside = self.root.parent / f"{self.root.name}-outside.npz"
        outside.write_bytes(b"outside")
        self.addCleanup(outside.unlink)
        (self.root / "escape.npz").symlink_to(outside)
        for path in (str(outside), "../outside.npz", "nested/../../outside.npz", "escape.npz", "folder\\escape.npz"):
            with self.subTest(path=path):
                self.entries[0]["file"] = path
                self.write_manifest()
                self.assertEqual(self.run_command("--list")[:2], (2, ""))
        self.entries[0]["file"] = original

    def test_rejects_invalid_manifest_shape_and_duplicate_json_keys(self):
        for document in ([], {}, {"schema": "old", "motions": self.entries},
                         {"schema": "anchor_offline_library_v1", "motions": []},
                         {"schema": "anchor_offline_library_v1", "motions": [None]}):
            with self.subTest(document=document):
                self.document = document
                self.write_manifest()
                self.assertEqual(self.run_command("--list")[:2], (2, ""))
        (self.root / "manifest.json").write_text('{"schema":"a","schema":"b"}')
        self.assertIn("Duplicate JSON key", self.run_command("--list")[2])


if __name__ == "__main__":
    unittest.main()
