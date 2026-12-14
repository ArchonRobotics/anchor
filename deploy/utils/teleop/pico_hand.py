# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Independent PICO trigger reader and single-frame ``hand`` ZMQ protocol.

The XRoboToolkit PC service must already be running. No body API is used.
Freshness follows the SDK packet clock, not host polling or body timestamps.
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
import uuid


class PicoTriggerReader:
    def __init__(self, sdk, timeout=0.5):
        self.sdk = sdk
        self.timeout = timeout
        self.stamp = None
        self.updated = None
        self.values = (0.0, 0.0)

    def read(self):
        now = time.monotonic()
        try:
            stamp = int(self.sdk.get_time_stamp_ns())
            if stamp and stamp != self.stamp:
                values = (float(self.sdk.get_left_trigger()), float(self.sdk.get_right_trigger()))
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                    raise ValueError("Invalid PICO trigger")
                self.values = values
                self.stamp, self.updated = stamp, now
            valid = self.updated is not None and now - self.updated < self.timeout
        except Exception:
            self.updated = None
            valid = False
        age = now - self.updated if self.updated is not None else None
        return self.values, valid, age


def unpack_hand(raw):
    """Validate the versioned hand JSON packet; malformed input is ignored."""
    try:
        if not raw.startswith(b"hand "):
            return None
        p = json.loads(raw[5:])
        if p['version'] != 1 or type(p['valid']) is not bool:
            return None
        if not isinstance(p['session'], str) or not p['session']:
            return None
        if type(p['sequence']) is not int or p['sequence'] < 0:
            return None
        for name in ('left_trigger', 'right_trigger', 'timestamp_realtime'):
            if type(p[name]) not in (int, float) or not math.isfinite(p[name]):
                return None
        if not all(0 <= p[k] <= 1 for k in ('left_trigger', 'right_trigger')):
            return None
        age = p['sample_age_s']
        if p['valid'] and (type(age) not in (int, float) or not math.isfinite(age) or age < 0):
            return None
        return p
    except (ValueError, KeyError, TypeError, UnicodeError):
        return None


class HandInputGate:
    """Reject stale/duplicate input using sample age and a local receive deadline."""
    def __init__(self, timeout=0.5):
        self.timeout = timeout
        self.session = None
        self.sequence = -1
        self.deadline = 0.0
        self.values = (0.0, 0.0)

    def accept(self, raw, now):
        p = unpack_hand(raw)
        if p is None:
            return
        if p['session'] == self.session and p['sequence'] <= self.sequence:
            return
        self.session, self.sequence = p['session'], p['sequence']
        if not p['valid'] or p['sample_age_s'] >= self.timeout:
            self.deadline = 0.0
            return
        self.deadline = now + self.timeout - p['sample_age_s']
        self.values = (p['left_trigger'], p['right_trigger'])

    def valid(self, now):
        return now < self.deadline


class PicoHandPublisher:
    """Publish hand plus queued pose/root packets on one worker-owned PUB socket."""
    def __init__(self, port=5556, hz=30.0, timeout=0.5, sdk=None, *, bind_ip="*"):
        self.bind_ip = bind_ip
        self.port, self.hz, self.timeout = port, hz, timeout
        self.sdk = sdk
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = None
        self.outgoing = queue.Queue(maxsize=256)

    def start(self):
        self.thread = threading.Thread(target=self._run, name='pico-hand', daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            self.stop_event.set()
            raise RuntimeError('PICO hand SDK initialization timed out')
        if self.error:
            raise RuntimeError(f'PICO hand startup failed: {self.error}')

    def _run(self):
        ctx = sock = None
        sdk_initialized = False
        try:
            import zmq
            sdk = self.sdk
            if sdk is None:
                import xrobotoolkit_sdk as sdk
            sdk.init()
            sdk_initialized = True
            reader = PicoTriggerReader(sdk, self.timeout)
            ctx = zmq.Context()
            sock = ctx.socket(zmq.PUB)
            sock.setsockopt(zmq.LINGER, 0)
            sock.bind(f'tcp://{self.bind_ip}:{self.port}')
            self.ready.set()
            session, sequence = uuid.uuid4().hex, 0
            next_hand = time.monotonic()
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= next_hand:
                    values, valid, age = reader.read()
                    packet = dict(version=1, session=session, sequence=sequence,
                                  timestamp_realtime=time.time(), sample_age_s=age,
                                  valid=valid, left_trigger=values[0], right_trigger=values[1])
                    sock.send(b'hand ' + json.dumps(packet, allow_nan=False).encode())
                    sequence += 1
                    next_hand = now + 1.0 / self.hz
                try:
                    frames = self.outgoing.get(timeout=max(0, next_hand - time.monotonic()))
                except queue.Empty:
                    continue
                sock.send_multipart(frames)
        except Exception as error:
            self.error = error
            print(f'[PICO hand] publisher stopped: {error}', flush=True)
        finally:
            self.ready.set()
            if sock is not None:
                sock.close()
            if ctx is not None:
                ctx.term()
            if sdk_initialized:
                sdk.close()

    def send(self, data):
        self.send_multipart([data])

    def send_multipart(self, frames):
        """Socket-like producer API; only the worker touches the real PUB socket."""
        if self.error is not None:
            raise RuntimeError(f"PICO/shared publisher failed: {self.error}")
        frames = [bytes(frame) for frame in frames]
        try:
            self.outgoing.put_nowait(frames)
        except queue.Full:
            # Bound latency if producers outrun the socket; drop the oldest packet.
            try:
                self.outgoing.get_nowait()
            except queue.Empty:
                pass
            self.outgoing.put_nowait(frames)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
