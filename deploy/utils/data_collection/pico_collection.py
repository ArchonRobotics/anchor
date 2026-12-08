# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Same-policy-tick body state and motion-token recording contract."""
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .feedback_diagnostics import (
    FeedbackDiagnosticsRecorder, feedback_collection_metadata, get_feedback_features,
)
from .lerobot_writer import NUMERIC_DTYPES

SCHEMA = "anchor_pico_collection_v1"
BODY_FIELDS = {
    "body_q": ("observation.state", 29, "float32"),
    "body_dq": ("observation.velocity", 29, "float32"),
    "motor_torque": ("observation.effort", 29, "float32"),
    "motor_error": ("observation.motor_error", 29, "int64"),
    "base_quat": ("observation.imu_quaternion", 4, "float32"),
    "base_ang_vel": ("observation.imu_angular_velocity", 3, "float32"),
    "base_accel": ("observation.imu_acceleration", 3, "float32"),
    "body_torso_quat": ("observation.torso_imu_quaternion", 4, "float32"),
    "body_torso_ang_vel": ("observation.torso_imu_angular_velocity", 3, "float32"),
    "body_torso_accel": ("observation.torso_imu_acceleration", 3, "float32"),
}
TIME_KEYS = ("state_time_unix_ns", "state_time_monotonic_ns",
             "publish_time_unix_ns", "publish_time_monotonic_ns")


class DropFrame(ValueError):
    """The packet cannot become a training row; terminate the current segment."""


def vector(value, width, dtype="float32"):
    array = np.asarray(value)
    if array.shape != (width,) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise DropFrame(f"Expected finite numeric vector[{width}]")
    if dtype == "int64" and (np.any(array != np.floor(array)) or np.any(np.abs(array) >= 2**53)):
        raise DropFrame("Invalid integer vector")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.array(array, dtype=dtype, copy=True)
    if not np.isfinite(result).all():
        raise DropFrame("Value overflows recording dtype")
    return result


def integer(value, name):
    if type(value) is not int or not 0 <= value < 2**63:
        raise DropFrame(f"{name} must be a nonnegative int64")
    return value


def feature(width, dtype="float32", names=None):
    return {"dtype": dtype, "shape": (width,), "names": names}


def collection_contract(config):
    if (config.get("policy_state_schema") != "anchor_policy_state_v1"
            or type(config.get("policy_state_schema_version")) is not int
            or config["policy_state_schema_version"] != 1
            or config.get("policy_state_same_tick_available") is not True):
        raise ValueError("Rebuild the release controller and enable --publish-sparse-diagnostics")
    if config.get("control_frequency") != 50:
        raise ValueError("This collection contract requires the release's 50 Hz policy")
    if not isinstance(config.get("policy_state_clock_id"), str) or config["policy_state_clock_id"] in ("", "0"):
        raise ValueError("Missing producer clock identity")
    feedback = feedback_collection_metadata(config)
    if feedback is None:
        raise ValueError("A feedback decoder with same-inference diagnostics is required")
    joints = json.loads(config["policy_state_joint_metadata_json"])
    for key in ("joint_names", "action_joint_names"):
        names = joints.get(key)
        if (not isinstance(names, list) or len(names) != 29 or len(set(names)) != 29
                or not all(isinstance(name, str) and name for name in names)):
            raise ValueError(f"Expected 29 unique names in {key}")
    result = {column: feature(width, dtype, joints["joint_names"] if width == 29 else None)
              for column, width, dtype in BODY_FIELDS.values()}
    result.update(get_feedback_features())
    token_names = [f"motion_token_{i}" for i in range(64)]
    result.update({
        "action": feature(64, names=token_names),
        "action.motion_token": feature(64, names=token_names),
        "observation.raw_proprio": feature(930),
        "observation.sparse": feature(324),
        "observation.collection.state_index": feature(1, "int64"),
        "observation.collection.live_window": feature(1, "int64"),
        "observation.collection.receive_time_unix_ns": feature(1, "int64"),
        "observation.collection.receive_time_monotonic_ns": feature(1, "int64"),
        **{f"observation.collection.{key}": feature(1, "int64") for key in TIME_KEYS},
    })
    for name in ("raw_action", "clipped_action"):
        result[f"action.feedback_v1.{name}"]["names"] = joints["action_joint_names"]
    result["action.feedback_v1.q_target"]["names"] = joints["joint_names"]
    metadata = {
        "schema": SCHEMA, "robot_config": dict(config), "feedback_collection": feedback,
        "joint_metadata": joints,
        "action": "64D motion token copied from the exact decoder input; not the 29D motor action",
        "proprioception": "Measured body/IMU snapshot used on the same policy tick; individual DDS sensors need not sample simultaneously",
        "units": {"joint_position": "rad", "joint_velocity": "rad/s", "effort": "N*m",
                  "gyro": "rad/s", "acceleration": "m/s^2; see producer acceleration semantics",
                  "quaternion": "wxyz", "imu_axes": "see producer_kind and producer acceleration semantics"},
        "acceleration_semantics": config.get("policy_state_acceleration_semantics", "Not declared by producer; do not infer gravity/frame/availability"),
        "timestamp": "LeRobot timestamp=frame_index/50; actual producer/receiver times are separate int64 ns columns",
        "synchronization": "One successful inference per row; gaps/invalid packets end episodes, no interpolation or repeated rows",
        "clock": "Monotonic clocks may only be compared within the identified producer clock domain; receive clock is collector-local",
        "receive_age": "Collector processing delay after recv; excludes transport and socket queue delay, not a device synchronization metric",
        "pico_input": "Pico-derived token and sparse decoder input; raw Pico skeleton is not recorded or claimed to be synchronized",
        "feature_scope": "Body state, 64D motion token, decoder diagnostics, and optional numeric vectors",
    }
    return result, metadata


@dataclass(frozen=True)
class SampleContext:
    """Adapter timestamps: the receive clock is on the collector host."""
    control_tick: int
    state_index: int
    source_monotonic_ns: int
    source_unix_ns: int
    receive_monotonic_ns: int
    receive_unix_ns: int
    source_clock_id: str


class FrameBuilder:
    def __init__(self, config, *, include_hold=False):
        self.features, self.metadata = collection_contract(config)
        self.config = dict(config)
        self.feedback = FeedbackDiagnosticsRecorder(self.metadata["feedback_collection"])
        self.include_hold = include_hold

    def check_config(self, config):
        # The producer re-sends immutable config. A new session/model starts a
        # new dataset, even if shapes happen to match.
        if dict(config) != self.config:
            raise ValueError("Deployment identity/configuration changed; create a new dataset")

    def build(self, message, receive_monotonic_ns, receive_unix_ns, *, processing_monotonic_ns=None):
        if not isinstance(message, Mapping):
            raise DropFrame("State packet is not a map")
        if message.get("feedback_deployment_session_id") != self.config["feedback_deployment_session_id"]:
            raise ValueError("Deployment session changed; create a new dataset")
        if (type(message.get("policy_state_schema_version")) is not int
                or message["policy_state_schema_version"] != 1
                or message.get("policy_state_same_tick") is not True):
            raise DropFrame("State and inference are not a validated same-tick snapshot")
        try:
            index = integer(message["index"], "index")
            if vector(message["feedback_state_index"], 1, "int64")[0] != index:
                raise DropFrame("State/inference index mismatch")
            clock = {key: integer(message[key], key) for key in TIME_KEYS}
            delay = clock["publish_time_monotonic_ns"] - clock["state_time_monotonic_ns"]
            if not 0 <= delay <= 100_000_000:
                raise DropFrame("Producer state-to-publication age exceeds 100 ms")
            received = receive_monotonic_ns / 1e9
            processed = received if processing_monotonic_ns is None else processing_monotonic_ns / 1e9
            frame = self.feedback.frame(message, received, processed)
            if self.feedback.status != "valid":
                raise DropFrame(self.feedback.status)
            frame.update({column: vector(message[wire], width, dtype)
                          for wire, (column, width, dtype) in BODY_FIELDS.items()})
            for key in ("observation.imu_quaternion", "observation.torso_imu_quaternion"):
                if abs(float(np.linalg.norm(frame[key])) - 1) > .02:
                    raise DropFrame(f"Non-unit quaternion: {key}")
            live = vector(message["sparse_has_live_window"], 1, "int64")[0]
            if live not in (0, 1):
                raise DropFrame("Invalid live-window flag")
            if live == 0 and not self.include_hold:
                raise DropFrame("hold_window")
            decoder = frame["observation.feedback_v1.decoder_input"]
            frame.update({"action": decoder[:64].copy(), "action.motion_token": decoder[:64].copy(),
                          "observation.sparse": decoder[64:388].copy(),
                          "observation.raw_proprio": decoder[388:1318].copy()})
            scalars = {"state_index": index, "live_window": int(live), **clock,
                       "receive_time_monotonic_ns": integer(receive_monotonic_ns, "receive_monotonic_ns"),
                       "receive_time_unix_ns": integer(receive_unix_ns, "receive_unix_ns")}
            frame.update({f"observation.collection.{key}": np.array([value], dtype=np.int64)
                          for key, value in scalars.items()})
            context = SampleContext(
                int(frame["observation.feedback_v1.control_tick"][0]), index,
                clock["state_time_monotonic_ns"], clock["state_time_unix_ns"],
                receive_monotonic_ns, receive_unix_ns, self.config["policy_state_clock_id"],
            )
            return frame, context
        except (KeyError, TypeError, OverflowError) as error:
            raise DropFrame(f"Malformed snapshot: {error}") from error


def load_extensions(specs, features):
    """Opt-in local factories; adapters must declare a fixed namespaced schema."""
    adapters = []
    combined = dict(features)
    try:
        for spec in specs:
            module, name = spec.rsplit(":", 1)
            adapter = getattr(importlib.import_module(module), name)()
            adapters.append(adapter)
            declared = adapter.features
            if not isinstance(declared, dict) or not declared:
                raise ValueError("Extension.features must be a nonempty dict")
            for key, value in declared.items():
                if key in combined or not key.startswith(("observation.extension.", "action.extension.")):
                    raise ValueError(f"Extension must not override a core field: {key}")
                if value["dtype"] not in NUMERIC_DTYPES or len(value["shape"]) != 1:
                    raise ValueError("Extensions must declare numeric vectors")
                combined[key] = value
        return adapters, combined
    except BaseException:
        for adapter in adapters:
            adapter.close()
        raise


def add_extensions(frame, context, adapters):
    for adapter in adapters:
        values = adapter.sample(context)
        if set(values) != set(adapter.features):
            raise DropFrame("Extension returned missing or undeclared fields")
        for key, spec in adapter.features.items():
            array = values[key]
            expected_dtype = np.dtype(spec["dtype"])
            if (not isinstance(array, np.ndarray) or array.shape != tuple(spec["shape"])
                    or array.dtype != expected_dtype):
                raise DropFrame(f"Extension shape/dtype mismatch: {key}")
            # LeRobot v2.1 statistics are not NaN-aware. Missing extension
            # sensors use finite placeholders plus an explicit valid=0 mask.
            if array.dtype.kind == "f" and not np.isfinite(array).all():
                raise DropFrame(f"Nonfinite extension sample: {key}")
            frame[key] = array.copy()
    return frame
