# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Dependency-free ABI for optional same-inference feedback diagnostics."""
from __future__ import annotations

SCHEMA = "anchor_feedback_diagnostics_v1"
OUTPUT_WIDTHS = {"feedback_reconstructed_near": 180, "feedback_selected_near": 180,
                 "feedback_error": 144}
MODES = ("reference", "reconstructed")
ATOL = 1e-4


def contract():
    return dict(schema=SCHEMA, dtype="float32", outputs=dict(OUTPUT_WIDTHS),
                near_shape=[4, 45], near_order="frame_major", coordinate_frame="full_pelvis_body",
                rotation="first_two_rows", error_shape=[4, 36],
                error_fields=[dict(name="position_error", width=12),
                              dict(name="orientation_error", width=24)], same_inference=True)


def validate_contract(value):
    if value is not None and value != contract():
        raise ValueError("Unsupported feedback diagnostics contract")
    return value is not None


def array_names():
    return {mode: {output: mode + "_native_" + output for output in OUTPUT_WIDTHS} for mode in MODES}


def manifest():
    return dict(schema=SCHEMA, outputs=dict(OUTPUT_WIDTHS), array_names=array_names(), atol=ATOL, rtol=0.)
