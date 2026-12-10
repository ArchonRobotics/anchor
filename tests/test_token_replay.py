# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Decoder-only replay must not demand that a saved token be re-encodable."""
from types import SimpleNamespace
import unittest

import numpy as np

from examples.replay_lerobot import OUTPUTS, replay_observations


class Decoder:
    def get_inputs(self):
        return [SimpleNamespace(name="obs_dict")]

    def run(self, names, inputs):
        d = inputs["obs_dict"]
        return [d[:, :29].copy(), np.tile(d[:, :1], (1, 180)),
                np.tile(d[:, :1], (1, 180)), np.tile(d[:, :1], (1, 144))]


class DifferentEncoder(Decoder):
    def run(self, names, inputs):
        return [np.full((1, 64), 99., np.float32)]


def recording():
    d = np.zeros((2, 1319), np.float32)
    d[0, :64], d[1, :64] = .5, .8
    columns = {"observation.feedback_v1.decoder_input": d}
    for key, start, end in (("action", 0, 64), ("action.motion_token", 0, 64),
                           ("observation.sparse", 64, 388), ("observation.raw_proprio", 388, 1318),
                           ("observation.feedback_v1.error_source", 1318, 1319)):
        columns[key] = d[:, start:end].copy()
    values = [Decoder().run(None, {"obs_dict": row[None]}) for row in d]
    for index, key in enumerate(OUTPUTS.values()):
        columns[key] = np.concatenate([row[index] for row in values])
    columns["action.feedback_v1.clipped_action"] = np.clip(columns["action.feedback_v1.raw_action"], -20, 20)
    return columns


class TokenReplayTests(unittest.TestCase):
    def test_external_token_replays_without_encoder(self):
        stored = recording()
        _, errors = replay_observations(stored, Decoder(), None, "reconstructed")
        self.assertNotIn("encoder_token", errors)
        self.assertTrue(all(value == 0 for value in errors.values()))
        with self.assertRaises(AssertionError):
            replay_observations(stored, Decoder(), DifferentEncoder(), "reconstructed")

    def test_reference_recording_is_not_silently_relabelled(self):
        with self.assertRaisesRegex(ValueError, "requires reconstructed"):
            replay_observations(recording(), Decoder(), None, "reference")

    def test_source_bit_and_duplicate_token_corruption_are_rejected(self):
        for key in ("action.motion_token", "observation.feedback_v1.error_source"):
            with self.subTest(key=key):
                stored = recording()
                stored[key][0, 0] = 1
                with self.assertRaises(AssertionError):
                    replay_observations(stored, Decoder(), None, "reconstructed")

    def test_truncated_and_nonfinite_inputs_are_rejected(self):
        for value in (np.zeros((1, 64), np.float32), np.full((2, 64), np.nan, np.float32)):
            stored = recording()
            stored["action"] = value
            with self.assertRaises(ValueError):
                replay_observations(stored, Decoder(), None, "reconstructed")

    def test_corrupt_recorded_output_is_not_accepted(self):
        stored = recording()
        stored["action.feedback_v1.raw_action"][0, 0] += .1
        with self.assertRaises(AssertionError):
            replay_observations(stored, Decoder(), None, "reconstructed")


if __name__ == "__main__":
    unittest.main()
