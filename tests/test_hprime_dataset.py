# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Official LeRobot round trips and malformed-input rejection; run_collection.sh."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from examples.lerobot_hprime import export, record


class HprimeDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.p = np.arange(45, dtype=np.float32).reshape(3, 5, 3) / 100
        self.q = np.zeros((3, 5, 4), np.float32)
        self.q[:, :, 0] = 1
        self.track = self.root / "input.npz"
        self.save()
        self.provenance = self.root / "preparation.json"
        self.provenance.write_text(json.dumps({"synthetic": True, "calibration": "test fixture"}))
        self.dataset = self.root / "dataset"

    def tearDown(self):
        self.temp.cleanup()

    def save(self, fps=50.):
        np.savez(self.track, position=self.p, quaternion=self.q, fps=np.array(fps))

    def collect(self, twice=False):
        return record([self.track] * (2 if twice else 1), [self.provenance] * (2 if twice else 1),
                      self.dataset, "Synthetic H-prime test", "global")

    def mutate_column(self, name, values):
        path = self.dataset / "data/chunk-000/episode_000000.parquet"
        table = pq.read_table(path)
        index = table.schema.get_field_index(name)
        table = table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type))
        pq.write_table(table, path)

    def test_two_episodes_round_trip_exactly_without_joining(self):
        self.collect(twice=True)
        result = export(self.dataset, self.root / "export")
        self.assertEqual(result["frames"], 6)
        self.assertEqual(len(result["episodes"]), 2)
        for episode in result["episodes"]:
            with np.load(self.root / "export" / episode["file"]) as data:
                np.testing.assert_array_equal(data["position"], self.p)
                np.testing.assert_array_equal(data["quaternion"], self.q)
                self.assertEqual(float(data["fps"]), 50.)

    def test_existing_dataset_and_export_are_not_overwritten(self):
        self.collect()
        with self.assertRaises(FileExistsError):
            self.collect()
        output = self.root / "export"
        export(self.dataset, output)
        with self.assertRaises(FileExistsError):
            export(self.dataset, output)

    def test_invalid_targets_fps_and_provenance_rejected_before_writing(self):
        for kind in ("nan", "quaternion", "shape", "fps", "hash"):
            with self.subTest(kind=kind):
                p, q = self.p.copy(), self.q.copy()
                if kind == "nan":
                    self.p[0, 0, 0] = np.nan
                elif kind == "quaternion":
                    self.q[0, 0] = 0
                elif kind == "shape":
                    self.p = self.p[:, :4]
                elif kind == "hash":
                    self.provenance.write_text('{"hprime_sha256":"wrong"}')
                self.save(30. if kind == "fps" else 50.)
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertFalse(self.dataset.exists())
                self.p, self.q = p, q

    def test_recorded_time_gap_rejected(self):
        self.collect()
        self.mutate_column("observation.source_time_ns", [0, 40_000_000, 60_000_000])
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            export(self.dataset, self.root / "export")
        self.assertFalse(json.loads((self.root / "export/export.json").read_text())["passed"])

    def test_saved_invalid_quaternion_rejected(self):
        self.collect()
        self.mutate_column("observation.hprime_quaternion", [[0.] * 20] * 3)
        with self.assertRaisesRegex(ValueError, "normalized"):
            export(self.dataset, self.root / "export")

    def test_incomplete_recording_rejected(self):
        self.collect()
        (self.dataset / "meta/collection_report.json").write_text('{"passed":false}')
        with self.assertRaisesRegex(ValueError, "did not finish"):
            export(self.dataset, self.root / "export")


if __name__ == "__main__":
    unittest.main()
