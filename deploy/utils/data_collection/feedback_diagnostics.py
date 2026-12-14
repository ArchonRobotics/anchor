# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Versioned, fail-closed recording of same-inference feedback diagnostics.

This module needs neither a robot model nor CUDA.  A dataset's feature set and
deployment identity are fixed from ``robot_config`` before its first episode.
Old action-only models do not opt in and retain their existing dataset schema.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Mapping

import numpy as np

from deploy.utils.feedback_diagnostics_schema import OUTPUT_WIDTHS, SCHEMA


VERSION = 1
MAX_RECEIVE_AGE_S = 0.1
OUTPUTS = ",".join(f"{name}:{width}" for name, width in OUTPUT_WIDTHS.items())

# (wire key, dataset column, width, dtype).  These keys are an explicit save
# whitelist: adding an arbitrary g1_debug key never changes a dataset's schema.
FIELDS = (
    ("feedback_schema_version", "observation.feedback_v1.schema_version", 1, "int64"),
    ("feedback_diagnostics_valid", "observation.feedback_v1.valid", 1, "int64"),
    ("feedback_control_tick", "observation.feedback_v1.control_tick", 1, "int64"),
    ("feedback_error_source", "observation.feedback_v1.error_source", 1, "int64"),
    ("feedback_inference_time_s", "observation.feedback_v1.inference_time_s", 1, "float64"),
    ("feedback_reconstructed_near", "observation.feedback_v1.reconstructed_near", OUTPUT_WIDTHS["feedback_reconstructed_near"], "float32"),
    ("feedback_selected_near", "observation.feedback_v1.selected_near", OUTPUT_WIDTHS["feedback_selected_near"], "float32"),
    ("feedback_error", "observation.feedback_v1.error", OUTPUT_WIDTHS["feedback_error"], "float32"),
    ("feedback_decoder_input", "observation.feedback_v1.decoder_input", 1319, "float32"),
    ("feedback_raw_action", "action.feedback_v1.raw_action", 29, "float32"),
    ("feedback_clipped_action", "action.feedback_v1.clipped_action", 29, "float32"),
    ("feedback_q_target", "action.feedback_v1.q_target", 29, "float32"),
)
RECEIVE_AGE_COLUMN = "observation.feedback_v1.receive_age_ms"
STATUS_COLUMN = "observation.feedback_v1.status"
STATUS = {
    "valid": 0,
    "missing": 1,
    "stale": 2,
    "duplicate_or_reordered_tick": 3,
    "producer_invalid": 4,
    "malformed": 5,
    "identity_mismatch": 6,
}


def get_feedback_features() -> dict:
    features = {
        column: {"dtype": dtype, "shape": (width,), "names": wire}
        for wire, column, width, dtype in FIELDS
    }
    features[RECEIVE_AGE_COLUMN] = {
        "dtype": "float64", "shape": (1,), "names": ["receive_age_ms"]
    }
    features[STATUS_COLUMN] = {
        "dtype": "int64", "shape": (1,), "names": ["status"]
    }
    return features


def get_feedback_modality_config() -> dict:
    result = {"state": {}, "action": {}}
    for column, spec in get_feedback_features().items():
        group = "action" if column.startswith("action.") else "state"
        result[group][column.split(".", 1)[1]] = {
            "start": 0, "end": spec["shape"][0], "original_key": column
        }
    return result


def _binding(config: Mapping) -> dict:
    # Preserve file hashes and the process identity supplied by deployment.
    # Paths alone are insufficient because NAS sync can replace their contents.
    keys = (
        "feedback_deployment_session_id", "model_path", "encoder_file", "is_using_encoder",
        "deployment_contract", "deployment_manifest", "obs_config_path",
        "error_source", "sparse_reference_frame", "reference_fk_model",
        "reference_fk_model_sha256", "feedback_decoder_onnx_sha256",
        "feedback_encoder_onnx_sha256", "feedback_contract_sha256",
        "feedback_observation_config_sha256", "action_clip_value",
    )
    return {key: config[key] for key in keys if key in config}


def feedback_collection_metadata(config: Mapping) -> dict | None:
    """Resolve an immutable schema; legacy configs do not opt in implicitly."""
    available = config.get("feedback_diagnostics_available", False)
    if available is not True:
        if available is not False and available is not None:
            raise ValueError("feedback_diagnostics_available must be a boolean")
        return None
    if (type(config.get("feedback_diagnostics_schema_version")) is not int
            or config["feedback_diagnostics_schema_version"] != VERSION
            or config.get("feedback_diagnostics_schema") != SCHEMA
            or config.get("feedback_diagnostics_outputs") != OUTPUTS):
        raise ValueError("Unsupported feedback diagnostics capability; start a compatible exporter")
    session_id = config.get("feedback_deployment_session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("Feedback diagnostics require a deployment session identity")
    if config.get("error_source") not in ("reference", "reconstructed"):
        raise ValueError("Feedback diagnostics require an explicit error_source")
    for key in ("feedback_decoder_onnx_sha256",
                "feedback_contract_sha256", "feedback_observation_config_sha256",
                "reference_fk_model_sha256"):
        if not isinstance(config.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", config[key]):
            raise ValueError(f"Feedback diagnostics require a validated {key}")
    # External-token deployment may omit its encoder.  A startup mode flag is
    # not proof that no encoder is loaded: VLA can start with local encoding off
    # and switch back later.  A real encoder path always requires its digest.
    encoder_path = config.get("encoder_file")
    encoder_absent = encoder_path in (None, "", "none")
    external_only = encoder_absent and config.get("is_using_encoder") is False
    encoder_sha = config.get("feedback_encoder_onnx_sha256")
    if not (external_only and encoder_sha in (None, "")):
        if not isinstance(encoder_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", encoder_sha):
            raise ValueError("Feedback diagnostics require a validated feedback_encoder_onnx_sha256")
    identity = _binding(config)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "identity": identity,
        "identity_sha256": hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()).hexdigest(),
        "fields": [
            {"wire_key": key, "column": column, "width": width, "dtype": dtype}
            for key, column, width, dtype in FIELDS
        ],
        "source": "g1_debug; one atomic successful decoder inference, no recomputation",
        "error_source_values": {"reconstructed": 0, "reference": 1},
        "near_layout": {
            "shape": [4, 45], "order": "frame_major, same four-frame order as decoder input",
            "per_frame": "positions[5,3] followed by first-two-row rotations[5,6]",
            "point_order": ["pelvis", "left_wrist", "right_wrist", "left_ankle", "right_ankle"],
            "coordinate_frame": "full_pelvis_body", "position_unit": "metres",
        },
        "error_layout": {
            "shape": [4, 36], "order": "frame_major, same four-frame order as decoder input",
            "per_frame": "end-effector position errors[4,3] then relative rotations[4,6]",
        },
        "decoder_input_layout": {"token": [0, 64], "sparse": [64, 388],
                                 "raw_proprio": [388, 1318], "error_source": [1318, 1319]},
        "action_layout": {
            "raw_action": "same tick raw decoder output, IsaacLab joint order",
            "clipped_action": "same tick clipped policy action, IsaacLab joint order",
            "q_target": "same tick final motor target including smoothing, hardware/MuJoCo joint order",
            "legacy_action_wbc": "unchanged; prior action mapped to a whole-body joint target",
        },
        "timestamp": "feedback_inference_time_s is producer monotonic completion time in seconds, not latency",
        "receive_age": "local monotonic time since this exact g1_debug packet was received",
        "max_receive_age_ms": MAX_RECEIVE_AGE_S * 1000,
        "missing_sentinel": "NaN float payload; absent integer metadata=-1; valid=0",
        "status_values": STATUS,
        "sampling": "latest g1_debug sample at collector rate; repeated/out-of-order ticks invalidated",
        "schema_policy": "fixed for the dataset; switching deployment requires a new dataset",
    }


def validate_feedback_resume(existing_features: Mapping, incoming_features: Mapping,
                             existing_config: Mapping, incoming_config: Mapping) -> None:
    """Reject cross-schema/model/session resume before any dataset file changes."""
    def selected(features):
        return {key: {"dtype": value["dtype"], "shape": list(value["shape"])}
                for key, value in features.items()
                if ".feedback_v1." in key}

    old, new = selected(existing_features), selected(incoming_features)
    if not old and not new:
        return  # Preserve legacy resume behaviour.
    if old != new:
        raise ValueError("Feedback collection schema changed; use a new dataset name")
    before, after = existing_config.get("feedback_collection"), incoming_config.get("feedback_collection")
    if (not isinstance(before, dict) or not isinstance(after, dict)
            or before.get("schema") != SCHEMA or after.get("schema") != SCHEMA
            or before.get("version") != VERSION or after.get("version") != VERSION
            or not before.get("identity") or before.get("identity") != after.get("identity")
            or before.get("identity_sha256") != after.get("identity_sha256")):
        raise ValueError("Feedback deployment identity changed; use a new dataset name")


def _vector(value, width: int, dtype: str) -> np.ndarray:
    # The wire contract is a flat array.  A [4,45] matrix with 180 elements is
    # not interchangeable: accepting it would hide a producer layout change.
    array = np.asarray(value)
    if array.ndim != 1 or array.shape[0] != width or array.dtype.kind not in "iuf":
        raise ValueError("Wrong feedback vector shape or dtype")
    if not np.isfinite(array).all():
        raise ValueError("Non-finite feedback vector")
    if dtype == "int64":
        if not np.equal(array, np.floor(array)).all() or np.abs(array).max() > 2**53:
            raise ValueError("Invalid feedback integer")
    with np.errstate(over="ignore", invalid="ignore"):
        cast = np.array(array, dtype=dtype, copy=True)
    if not np.isfinite(cast).all():
        raise ValueError("Feedback vector exceeds recording dtype")
    return cast


@dataclass
class FeedbackDiagnosticsRecorder:
    metadata: dict
    last_tick: int = -1
    last_inference_time_s: float = -math.inf
    status: str = "missing"

    def _empty(self, status: str, age_ms: float) -> dict:
        self.status = status
        frame = {
            column: np.full(width, -1 if dtype == "int64" else np.nan, dtype=dtype)
            for _, column, width, dtype in FIELDS
        }
        frame["observation.feedback_v1.schema_version"][:] = VERSION
        frame["observation.feedback_v1.valid"][:] = 0
        frame[RECEIVE_AGE_COLUMN] = np.array([age_ms], dtype=np.float64)
        frame[STATUS_COLUMN] = np.array([STATUS[status]], dtype=np.int64)
        return frame

    def frame(self, message: Mapping | None, received_monotonic: float | None,
              now_monotonic: float) -> dict:
        """Consume at most one row per inference tick; never reuse old payload."""
        if message is None or received_monotonic is None:
            return self._empty("missing", math.nan)
        age = now_monotonic - received_monotonic
        if not math.isfinite(age) or age < 0 or age > MAX_RECEIVE_AGE_S:
            return self._empty("stale", age * 1000)
        try:
            version = _vector(message["feedback_schema_version"], 1, "int64").item()
            valid = _vector(message["feedback_diagnostics_valid"], 1, "int64").item()
            tick = _vector(message["feedback_control_tick"], 1, "int64").item()
            if version != VERSION or valid not in (0, 1) or tick < 0:
                raise ValueError("Wrong feedback schema or scalar metadata")
        except (KeyError, TypeError, ValueError, OverflowError):
            return self._empty("malformed", age * 1000)
        if message.get("feedback_deployment_session_id") != self.metadata["identity"]["feedback_deployment_session_id"]:
            return self._empty("identity_mismatch", age * 1000)
        if tick <= self.last_tick:
            return self._empty("duplicate_or_reordered_tick", age * 1000)
        # Consume invalid/malformed ticks too: a subsequent partial copy of the
        # same producer tick must not later become a plausible fresh sample.
        self.last_tick = tick
        if not valid:
            return self._empty("producer_invalid", age * 1000)
        try:
            frame = {
                column: _vector(message[key], width, dtype)
                for key, column, width, dtype in FIELDS
            }
            source = frame["observation.feedback_v1.error_source"].item()
            expected = 1 if self.metadata["identity"]["error_source"] == "reference" else 0
            inference_time = frame["observation.feedback_v1.inference_time_s"].item()
            if (source != expected or frame["observation.feedback_v1.decoder_input"][-1] != source
                    or inference_time < 0 or inference_time <= self.last_inference_time_s):
                raise ValueError("Inconsistent feedback source or inference time")
        except (KeyError, TypeError, ValueError, OverflowError):
            return self._empty("malformed", age * 1000)
        self.last_inference_time_s = inference_time
        self.status = "valid"
        frame[RECEIVE_AGE_COLUMN] = np.array([age * 1000], dtype=np.float64)
        frame[STATUS_COLUMN] = np.array([STATUS["valid"]], dtype=np.int64)
        return frame
