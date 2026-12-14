#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Read R3-1 Bluetooth input; optionally forward it to simulation DDS on lo only."""
import argparse
import json
import math
import os
import re
import select
import struct
import subprocess
import time

# Packet layout independently checked on R3-1; protocol reference:
# https://github.com/legion1581/unitree_ui/blob/main/docs/remote-control.md
NOTIFY_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
CCCD_UUID = "00002902-0000-1000-8000-00805f9b34fb"
PACKET = struct.Struct("<4fH2B")


def notification_handles(description):
    entries = [(int(h, 16), u.lower()) for h, u in
               re.findall(r"handle = (0x[0-9a-f]+), uuid = ([0-9a-f-]+)", description.lower())]
    matches = [i for i, (_, uuid) in enumerate(entries) if uuid == NOTIFY_UUID]
    if len(matches) != 1:
        raise ValueError("Expected exactly one R3-1 FFE1 notification characteristic")
    index = matches[0]
    if index + 1 >= len(entries) or entries[index + 1][1] != CCCD_UUID:
        raise ValueError("Missing notification descriptor after FFE1")
    return entries[index][0], entries[index + 1][0]


def decode_packet(data, *, ignore_right_stick=False):
    if len(data) != PACKET.size:
        raise ValueError(f"Expected {PACKET.size}-byte R3-1 input, got {len(data)}")
    lx, rx, ry, ly, keys, battery, _ = PACKET.unpack(data)
    if ignore_right_stick:
        rx = ry = 0.
    if not all(math.isfinite(v) and abs(v) <= 1. for v in (lx, rx, ry, ly)):
        raise ValueError(f"Invalid stick input lx/rx/ry/ly={(lx, rx, ry, ly)}; calibrate the remote before use")
    return dict(keys=keys, lx=lx, ly=ly, rx=rx, ry=ry), battery


class SimInputGuard:
    """Hold both simulated button layouts paused until the operator releases the remote."""

    PAUSE = (1 << 1) | (1 << 8)  # L1 for Planner/offline, A for teleoperation.
    STOP = 1 << 3  # Select
    DEADZONE = .05  # ManagedPlannerInput
    NEUTRAL_SECONDS = .5

    def __init__(self):
        self.recovering = False
        self.neutral_since = None
        self.last_neutral = None

    def _pause(self, keys):
        self.neutral_since = None
        return dict(keys=self.PAUSE | (keys & self.STOP), lx=0., rx=0., ry=0., ly=0.)

    def reject(self, data):
        self.recovering = True
        # Only a complete frame has a trustworthy button offset. Never forward
        # a start button or an axis from a rejected packet.
        keys = PACKET.unpack(data)[4] if len(data) == PACKET.size else 0
        return self._pause(keys)

    def recover(self, values, now):
        if values["keys"] or any(abs(values[k]) >= self.DEADZONE for k in ("lx", "rx", "ry", "ly")):
            return self._pause(values["keys"])

        # A gap long enough to expire SimWirelessInput is not time at rest.
        if self.neutral_since is None or now - self.last_neutral >= self.NEUTRAL_SECONDS:
            self.neutral_since = now
        self.last_neutral = now
        if now - self.neutral_since >= self.NEUTRAL_SECONDS:
            # Release PAUSE. WirelessControlEdges still needs a fresh start press.
            self.recovering = False
        return dict(keys=self.PAUSE if self.recovering else 0, lx=0., rx=0., ry=0., ly=0.)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True, help="Bluetooth address of your R3-1")
    parser.add_argument("--publish-sim", action="store_true", help="Publish rt/wirelesscontroller on lo; otherwise only display input")
    parser.add_argument("--ignore-right-stick", action="store_true", help="Explicitly zero both right-stick axes for limited testing with a damaged remote")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", args.address):
        parser.error("--address must be a Bluetooth MAC address")
    base = ["gatttool", "-b", args.address, "-t", "public"]
    result = subprocess.run(base + ["--char-desc"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(f"Bluetooth discovery failed: {result.stdout.strip()}")
    notify, descriptor = notification_handles(result.stdout)
    publisher = process = None
    try:
        if args.publish_sim:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
            from unitree_sdk2py.idl.default import unitree_go_msg_dds__WirelessController_
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
            ChannelFactoryInitialize(0, "lo")
            publisher = ChannelPublisher("rt/wirelesscontroller", WirelessController_)
            publisher.Init()
        process = subprocess.Popen(["stdbuf", "-oL"] + base + ["--char-write-req", "-a", hex(descriptor),
                                   "-n", "0100", "--listen"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print("Listening to R3-1; " + ("simulation DDS: lo" if publisher else "input monitor only"), flush=True)
        if args.ignore_right_stick:
            print("Right stick disabled: rx=ry=0; turning is not covered by this test", flush=True)
        guard = SimInputGuard()
        pending, count, last_keys, last_print = b"", 0, None, 0.
        deadline = time.monotonic() + 15
        while True:
            if not select.select([process.stdout], [], [], .2)[0]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Remote input stopped; no automatic reconnect or replay")
                continue
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"Bluetooth connection ended ({process.wait()})")
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                match = re.search(rb"Notification handle = (0x[0-9a-fA-F]+) value: *(.*)", line)
                if match is None or int(match[1], 16) != notify:
                    continue
                now = time.monotonic()
                deadline = now + 1.
                count += 1
                was_recovering = guard.recovering
                data = b""
                try:
                    data = bytes.fromhex(match[2].decode("ascii"))
                    values, battery = decode_packet(data, ignore_right_stick=args.ignore_right_stick)
                except ValueError as error:
                    if not was_recovering:
                        print(json.dumps(dict(packets=count, invalid_packet=data.hex(), error=str(error))), flush=True)
                    if publisher is None:
                        continue
                    values, battery = guard.reject(data), None
                else:
                    if was_recovering:
                        values = guard.recover(values, now)
                if publisher is not None:
                    message = unitree_go_msg_dds__WirelessController_()
                    for key, value in values.items():
                        setattr(message, key, value)
                    publisher.Write(message)
                    if guard.recovering and not was_recovering:
                        print("Pause requested. Center both sticks and release all buttons for 0.5 s.", flush=True)
                    elif was_recovering and not guard.recovering:
                        print("Remote ready. Press R2 again to resume Planner.", flush=True)
                if values["keys"] != last_keys or now - last_print >= .5:
                    print(json.dumps(dict(packets=count, battery=battery, **values)), flush=True)
                    last_keys, last_print = values["keys"], now
            if len(pending) > 65536:
                raise ValueError("Unexpected Bluetooth output without line boundaries")
    except KeyboardInterrupt:
        return 0
    finally:
        if publisher is not None:
            publisher.Close()
        if process is not None:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
