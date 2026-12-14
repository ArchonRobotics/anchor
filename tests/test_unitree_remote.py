# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Exercise the R3-1 simulation bridge without Bluetooth, DDS or a simulator."""
import io
import struct
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import unitree_remote as remote

R2, START, STOP = 1 << 4, 1 << 2, 1 << 3
PAUSE = (1 << 1) | (1 << 8)  # L1 for Planner, A for teleoperation.
REPORTED = [(-1.148718, .838435, 0., 0.), (1.006277, 0., 0., -.673938)]


def packet(lx=0., rx=0., ry=0., ly=0., *, keys=0):
    return struct.pack("<4fH2B", lx, rx, ry, ly, keys, 100, 0).hex(" ")


def stopped(keys=PAUSE):
    return dict(keys=keys, lx=0., rx=0., ry=0., ly=0.)


class RemoteBridgeTests(unittest.TestCase):
    def run_bridge(self, samples, publish=True):
        descriptors = (f"handle = 0x0023, uuid = {remote.NOTIFY_UUID}\n"
                       f"handle = 0x0024, uuid = {remote.CCCD_UUID}\n")
        discovery = SimpleNamespace(returncode=0, stdout=descriptors)
        process = Mock()
        process.poll.return_value = None
        publisher = Mock()
        sdk = {
            "unitree_sdk2py.core.channel": SimpleNamespace(
                ChannelFactoryInitialize=Mock(), ChannelPublisher=Mock(return_value=publisher)),
            "unitree_sdk2py.idl.default": SimpleNamespace(unitree_go_msg_dds__WirelessController_=SimpleNamespace),
            "unitree_sdk2py.idl.unitree_go.msg.dds_": SimpleNamespace(WirelessController_=object),
        }
        argv = ["--address", "00:00:00:00:00:00"]
        if publish:
            argv.append("--publish-sim")
        chunk = "".join(f"Notification handle = 0x0023 value: {data}\n" for _, data in samples)
        clock = Mock(side_effect=[0.] + [t for t, _ in samples])
        log = io.StringIO()
        with (patch.dict(sys.modules, sdk),
              patch.object(remote.subprocess, "run", return_value=discovery),
              patch.object(remote.subprocess, "Popen", return_value=process),
              patch.object(remote.select, "select", return_value=([1], [], [])),
              patch.object(remote.os, "read", side_effect=[chunk.encode(), KeyboardInterrupt()]),
              patch.object(remote, "time", SimpleNamespace(monotonic=clock)),
              redirect_stdout(log)):
            self.assertEqual(remote.main(argv), 0)
        process.terminate.assert_called_once()
        if publish:
            sdk["unitree_sdk2py.core.channel"].ChannelFactoryInitialize.assert_called_once_with(0, "lo")
            publisher.Close.assert_called_once()
        return [vars(call.args[0]) for call in publisher.Write.call_args_list], log.getvalue()

    def test_bad_sample_pauses_until_release_then_fresh_r2(self):
        for axes in REPORTED:
            with self.subTest(axes=axes):
                samples = [
                    (0., packet(lx=-1., ly=1.)), (.1, packet(*axes, keys=R2)),
                    (.4, packet(keys=R2)), (.8, packet(keys=R2)),
                    (1., packet()), (1.25, packet(lx=.02)), (1.49, packet()),
                    (1.5, packet()), (1.6, packet()), (1.7, packet(keys=R2)), (1.8, packet(ly=.75)),
                ]
                sent, _ = self.run_bridge(samples)
                self.assertEqual(sent[0], dict(stopped(0), lx=-1., ly=1.))
                self.assertEqual(sent[1:7], [stopped()] * 6)
                self.assertEqual(sent[7:], [stopped(0), stopped(0), stopped(R2), dict(stopped(0), ly=.75)])

    def test_recovery_requires_continuous_valid_neutral_input(self):
        for interruption in [packet(lx=.05), packet(keys=START), packet(keys=1),
                             packet(rx=float("nan")), packet(ry=float("inf")), "ab", "a", "xx"]:
            with self.subTest(interruption=interruption):
                sent, _ = self.run_bridge([
                    (0., packet(1.1)), (.1, packet()), (.4, packet()), (.5, interruption),
                    (.75, packet()), (1., packet()), (1.25, packet()),
                ])
                self.assertEqual(sent, [stopped()] * 6 + [stopped(0)])

    def test_gap_cannot_count_as_centered_samples(self):
        sent, _ = self.run_bridge([
            (0., packet(-2.)), (.1, packet()), (.75, packet()), (1., packet()), (1.25, packet()),
        ])
        self.assertEqual(sent, [stopped()] * 4 + [stopped(0)])

    def test_stop_survives_bad_axes_and_recovery(self):
        sent, _ = self.run_bridge([
            (0., packet(-2., keys=STOP | R2)), (.1, packet()),
            (.4, packet(ly=.5, keys=STOP | START)), (.7, packet()), (1., packet()),
        ])
        self.assertEqual(sent, [stopped(PAUSE | STOP), stopped(), stopped(PAUSE | STOP),
                                stopped(), stopped()])

    def test_monitor_logs_error_and_continues(self):
        sent, log = self.run_bridge([(0., packet(*REPORTED[0])), (.1, packet(keys=R2))], publish=False)
        self.assertEqual(sent, [])
        self.assertIn("invalid_packet", log)
        self.assertIn('"keys": 16', log)
