# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Copy simulator WirelessController messages into the native 40-byte LowState field."""
import math
import struct
import threading
import time


class SimWirelessInput:
    MAX_AGE = .5
    # PAUSE plus held START blocks a reconnect-with-START-held edge in both
    # the teleop (A/Start) and planner/offline (L1/R2) button layouts.
    STALE = struct.pack("<2BH5f16x", 0xFE, 0xEF, (1 << 1) | (1 << 2) | (1 << 4) | (1 << 8), 0., 0., 0., 0., 0.)

    def __init__(self):
        self.lock = threading.Lock()
        self.packet, self.received_at = bytes(40), None

    def receive(self, message):
        try:
            axes = [float(getattr(message, name)) for name in ("lx", "rx", "ry", "ly")]
            if (type(message.keys) is not int or not 0 <= message.keys <= 65535
                    or not all(math.isfinite(v) and abs(v) <= 1. for v in axes)):
                raise ValueError("Invalid simulator remote packet")
            packet = struct.pack("<2BH5f16x", 0xFE, 0xEF, message.keys, *axes[:3], 0., axes[3])
        except (AttributeError, TypeError, ValueError, OverflowError):
            packet = self.STALE
        with self.lock:
            self.packet, self.received_at = packet, time.monotonic()

    def read(self):
        with self.lock:
            if self.received_at is not None and time.monotonic() - self.received_at >= self.MAX_AGE:
                return self.STALE
            return self.packet
