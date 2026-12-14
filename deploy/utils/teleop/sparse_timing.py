# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""V5 timing metadata. Device clocks identify samples; only host monotonic is sent."""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
import uuid

import numpy as np


def monotonic_clock_id() -> int:
    """Identify a Linux boot AND time namespace; zero means unknown/remote.

    FNV-1a is also implemented by the receiver. No host-name or IP heuristics.
    """
    try:
        domain = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        domain += ":" + os.readlink("/proc/self/ns/time")
    except OSError:
        return 0
    value = 14695981039346656037
    for byte in domain.encode():
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value & ((1 << 63) - 1)


class SparseSampleClock:
    """Preserve a sample's identity/time when a sender repeats its last pose."""

    def __init__(self) -> None:
        self.process_id = uuid.uuid4().int & ((1 << 63) - 1)
        self.clock_id = monotonic_clock_id()
        self.session = -1
        self.reset()

    def reset(self) -> None:
        self.session += 1
        self.source_sequence = None
        self.sample_id = -1
        self.sample_time = None

    def observe(self, source_sequence=None, sample_time=None) -> tuple[int, float]:
        stamp = time.monotonic() if sample_time is None else float(sample_time)
        if not math.isfinite(stamp) or stamp < 0:
            raise ValueError("sample time must be finite, nonnegative monotonic seconds")
        if source_sequence is None or source_sequence != self.source_sequence:
            if self.sample_time is not None and stamp <= self.sample_time:
                raise ValueError("new samples must advance monotonic time")
            self.source_sequence = source_sequence
            self.sample_id += 1
            self.sample_time = stamp
        return self.sample_id, self.sample_time

    def fields(self, sample_ids, sample_times) -> dict:
        return dict(
            sparse_sample_id=np.asarray(sample_ids, dtype=np.int64),
            sparse_sample_time=np.asarray(sample_times, dtype=np.float64),
            sparse_session_id=np.asarray([self.process_id, self.session], dtype=np.int64),
            sparse_clock_id=np.asarray([self.clock_id], dtype=np.int64),
        )


def validate_sparse_timing(fields: dict) -> dict:
    specs = {"sparse_sample_id": (np.int64, (5,)),
             "sparse_sample_time": (np.float64, (5,)),
             "sparse_session_id": (np.int64, (2,)),
             "sparse_clock_id": (np.int64, (1,))}
    if set(fields) != set(specs):
        raise ValueError("V5 timing requires sample IDs, times, session and clock ID together")
    result = {}
    for key, (dtype, shape) in specs.items():
        value = np.asarray(fields[key], dtype=dtype)
        if value.shape != shape or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError(f"invalid {key}: expected nonnegative finite {shape}")
        result[key] = np.ascontiguousarray(value)
    ids, stamps = result["sparse_sample_id"], result["sparse_sample_time"]
    di, dt = np.diff(ids), np.diff(stamps)
    if np.any(di < 0) or np.any(dt < 0) or np.any((di == 0) != (dt == 0)):
        raise ValueError("sample IDs and times must advance together; repeats keep both unchanged")
    return result
