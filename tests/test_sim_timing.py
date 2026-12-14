# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Timing acceptance must not turn missing or delayed telemetry into a PASS."""
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import check_sim_timing as timing


class TimingAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.start = 10_000_000_000
        self.end = self.start + 10_000_000_000
        self.config = {"producer_kind": "mujoco_dds_bridge", "control_frequency": 50,
                       "policy_state_schema": "anchor_policy_state_v1", "policy_state_schema_version": 1,
                       "policy_state_same_tick_available": True, "policy_state_clock_id": "123",
                       "feedback_deployment_session_id": "session"}
        self.policy = [{"index": i, "publish_ns": self.start+i*20_000_000,
                        "state_ns": self.start+i*20_000_000-5_000_000, "session": "session"}
                       for i in range(501)]
        self.dds = [(self.start+i*5_000_000, 10000+i*5) for i in range(2001)]

    def report(self, policy=None, dds=None, configs=None, errors=()):
        return timing.summarize(self.policy if policy is None else policy,
                                self.dds if dds is None else dds,
                                [self.config] if configs is None else configs,
                                self.start, self.end, "123", errors)

    def test_full_window_passes_and_measurements_have_explicit_scope(self):
        r = self.report()
        self.assertTrue(r["passed"], r["failures"])
        self.assertEqual(r["simulation_to_wall_ratio"], 1.)
        self.assertEqual(r["policy_hz"], 50.)
        self.assertEqual(r["pipeline_ms"]["p99"], 5.)
        self.assertEqual(r["publish_interval_ms"]["max"], 20.)
        self.assertEqual(r["intervals_over_20ms"], 0)
        self.assertEqual(r["scope"], "timing_only")
        self.assertFalse(r["commands_sent"])

    def test_pipeline_tail_and_single_command_budget_violation_fail(self):
        for latencies in ([24]*10, [20, 35, 50, 65, 80, 95, 100]):
            policy = copy.deepcopy(self.policy)
            for p, latency in zip(policy[10:], latencies):
                p["state_ns"] = p["publish_ns"]-latency*1_000_000
            r = self.report(policy=policy)
            self.assertFalse(r["passed"])
        self.assertEqual(r["pipeline_at_or_over_100ms"], 1)

    def test_ordinary_jitter_is_counted_but_100ms_publish_gap_fails(self):
        policy = copy.deepcopy(self.policy)
        for i in range(1, len(policy)-1, 2):
            policy[i]["publish_ns"] += 1_000_000
            policy[i]["state_ns"] += 1_000_000
        r = self.report(policy=policy)
        self.assertTrue(r["passed"], r["failures"])
        self.assertGreater(r["intervals_over_20ms"], 0)
        # Four quick steps recover average rate, while one gap reaches 100 ms.
        policy = copy.deepcopy(self.policy)
        for i, shift in ((50, 80), (51, 61), (52, 42), (53, 23), (54, 4)):
            policy[i] = dict(self.policy[i], publish_ns=self.policy[i]["publish_ns"]+shift*1_000_000,
                             state_ns=self.policy[i]["state_ns"]+shift*1_000_000)
        r = self.report(policy=policy)
        self.assertFalse(r["passed"])
        self.assertEqual(r["intervals_at_or_over_100ms"], 1)

    def test_dropped_duplicates_and_reordered_policy_samples_never_pass(self):
        cases = [self.policy[:20]+self.policy[21:],
                 self.policy[:20]+[self.policy[19]]+self.policy[20:],
                 self.policy[:20]+[self.policy[21], self.policy[20]]+self.policy[22:]]
        for policy in cases:
            with self.subTest(kind=len(policy)):
                self.assertFalse(self.report(policy=policy)["passed"])

    def test_no_data_short_coverage_and_large_dds_gaps_fail(self):
        for policy, dds in (([], self.dds), (self.policy, []),
                            (self.policy[100:], self.dds), (self.policy[:-100], self.dds),
                            (self.policy, self.dds[:400]+self.dds[421:]),
                            (self.policy, [self.dds[0], self.dds[-1]])):
            with self.subTest(policy=len(policy), dds=len(dds)):
                self.assertFalse(self.report(policy=policy, dds=dds)["passed"])

    def test_dds_sample_loss_does_not_bias_the_simulation_clock(self):
        dds = [item for i, item in enumerate(self.dds) if i % 100 != 50]
        r = self.report(dds=dds)
        self.assertTrue(r["passed"], r["failures"])
        self.assertEqual(r["simulation_to_wall_ratio"], 1.)
        self.assertEqual(r["estimated_missing_dds_steps"], 20)
        self.assertLess(r["dds_received_hz"], 200)

    def test_slow_simulation_and_slow_policy_fail_independently(self):
        slow = [(stamp, 10000+round(i*4.4)) for i, (stamp, _) in enumerate(self.dds)]
        r = self.report(dds=slow)
        self.assertAlmostEqual(r["simulation_to_wall_ratio"], .88)
        self.assertFalse(r["passed"])
        policy = [dict(p, index=i, publish_ns=self.start+i*21_000_000,
                       state_ns=self.start+i*21_000_000-5_000_000)
                  for i, p in enumerate(self.policy[:477])]
        self.assertFalse(self.report(policy=policy)["passed"])

    def test_clock_reset_session_change_remote_config_and_bad_frames_fail(self):
        dds = self.dds.copy(); dds[500] = (dds[500][0], 0)
        self.assertFalse(self.report(dds=dds)["passed"])
        policy = copy.deepcopy(self.policy); policy[100]["session"] = "new"
        self.assertFalse(self.report(policy=policy)["passed"])
        for field, value in (("policy_state_clock_id", "remote"), ("producer_kind", "unitree_dds"),
                             ("feedback_deployment_session_id", "other")):
            self.assertFalse(self.report(configs=[dict(self.config, **{field: value})])["passed"])
        self.assertFalse(self.report(errors=[(self.start+1, "nonfinite policy")])["passed"])
        self.assertTrue(self.report(errors=[(self.start-1, "not yet ready")])["passed"])
        self.assertFalse(self.report(errors=[(self.end+1, "late malformed packet")])["passed"])

    def test_wire_parser_rejects_missing_invalid_or_nonfinite_policy(self):
        packet = {name: [0.]*width for name, width in timing.VECTORS.items()}
        packet.update(policy_state_schema_version=1, policy_state_same_tick=True,
                      feedback_diagnostics_valid=[1.], feedback_state_index=[0.], index=0,
                      state_time_monotonic_ns=self.start, publish_time_monotonic_ns=self.start+5_000_000,
                      feedback_deployment_session_id="session")
        self.assertEqual(timing.policy_sample(packet)["session"], "session")
        for field, value in (("policy_state_same_tick", False), ("feedback_diagnostics_valid", [0.]),
                             ("feedback_raw_action", [float("nan")]*29),
                             ("feedback_state_index", [1.]), ("state_time_monotonic_ns", -1),
                             ("publish_time_monotonic_ns", self.start-1), ("index", True),
                             ("token_state", [1.]*64)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                timing.policy_sample(dict(packet, **{field: value}))

    def test_no_data_cli_writes_failure_receipt_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"timing.json"
            with patch.object(timing, "collect", side_effect=ValueError("No valid policy/config/DDS")), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = timing.main(["--seconds", "2", "--output", str(path)])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(path.read_text())["passed"])

    def test_collector_is_bounded_read_only_and_closes_resources_on_failure(self):
        for connection_error in (False, True):
            with self.subTest(connection_error=connection_error):
                socket = Mock()
                socket.poll.return_value = False
                if connection_error:
                    socket.connect.side_effect = ValueError("bad endpoint")
                context = Mock()
                context.socket.return_value = socket
                zmq = Mock(SUB=1, LINGER=2, RCVHWM=3, SUBSCRIBE=4)
                zmq.Context.return_value = context
                channel = Mock()
                subscriber = channel.ChannelSubscriber.return_value
                modules = {"zmq": zmq, "msgpack": Mock(UnpackException=ValueError),
                           "unitree_sdk2py.core.channel": channel,
                           "unitree_sdk2py.idl.unitree_hg.msg.dds_": Mock(),
                           "deploy.utils.teleop.sparse_timing": Mock(monotonic_clock_id=lambda: 123)}
                with patch.dict("sys.modules", modules), \
                        patch.object(timing.time, "monotonic_ns", side_effect=range(0, 20_000_000_000, 100_000_000)), \
                        self.assertRaisesRegex(ValueError, "bad endpoint" if connection_error else "Not ready within 5 seconds"):
                    timing.collect(2, "tcp://127.0.0.1:5557")
                socket.close.assert_called_once()
                context.term.assert_called_once()
                if not connection_error:
                    channel.ChannelFactoryInitialize.assert_called_once_with(0, "lo")
                    subscriber.Close.assert_called_once()
                    self.assertEqual(subscriber.Init.call_args.args[1], 64)
                    self.assertEqual([call.args[0] for call in socket.setsockopt.call_args_list], [2, 3, 4, 4])
                channel.ChannelPublisher.assert_not_called()


if __name__ == "__main__":
    unittest.main()
