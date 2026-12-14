#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Synthetic numeric-extension factory; no sensor, SDK or device I/O.

Use --extension examples.collection_extension:make_adapter with record_pico.py.
Copy this module for a real adapter, replacing sample() with a prepared sensor
snapshot and updating metadata, source timestamps and missing-value handling.
"""
import numpy as np


class ExampleExtension:
    features = {
        "observation.extension.example.value": {"dtype": "float32", "shape": (1,), "names": ["synthetic_tick"]},
        "observation.extension.example.valid": {"dtype": "bool", "shape": (1,), "names": ["valid"]},
        "observation.extension.example.source_monotonic_ns": {"dtype": "int64", "shape": (1,), "names": ["source_monotonic_ns"]},
    }
    metadata = {
        "synthetic": True,
        "source": "policy control_tick cast to float32; no physical sensor",
        "units": {"value": "policy ticks", "source_monotonic_ns": "ns"},
        "clock": "producer monotonic; see robot_config.policy_state_clock_id",
        "validity": "True only means this synthetic value is present, not a valid hardware measurement",
    }

    def sample(self, context):
        return {
            "observation.extension.example.value": np.array([context.control_tick], dtype=np.float32),
            "observation.extension.example.valid": np.array([True], dtype=np.bool_),
            "observation.extension.example.source_monotonic_ns": np.array([context.source_monotonic_ns], dtype=np.int64),
        }

    def close(self):
        pass


def make_adapter():
    return ExampleExtension()
