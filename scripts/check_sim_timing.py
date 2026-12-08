#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Read-only, on-simulator-host timing acceptance; no controller commands or GPU work."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VECTORS = {"body_q": 29, "body_dq": 29, "base_quat": 4, "base_ang_vel": 3,
           "token_state": 64, "feedback_decoder_input": 1319, "feedback_raw_action": 29,
           "feedback_clipped_action": 29, "feedback_q_target": 29, "feedback_error": 144,
           "feedback_reconstructed_near": 180, "feedback_selected_near": 180}
LIMITS = {"sim_to_wall_min": .98, "sim_to_wall_max": 1.02, "policy_hz_min": 49.,
          "pipeline_p99_ms_max": 20., "publish_gap_ms_exclusive_max": 100.,
          "window_edge_gap_ms_max": 100.}


def policy_sample(message: dict) -> dict:
    if (message.get("policy_state_schema_version") != 1
            or message.get("policy_state_same_tick") is not True
            or message.get("feedback_diagnostics_valid") != [1]):
        raise ValueError("Missing valid same-tick policy diagnostics; enable --publish-sparse-diagnostics")
    result = {}
    for source, target in (("index", "index"), ("state_time_monotonic_ns", "state_ns"),
                           ("publish_time_monotonic_ns", "publish_ns")):
        value = message.get(source)
        if type(value) is not int or value < 0 or value >= 2**63:
            raise ValueError(f"Invalid integer {source}")
        result[target] = value
    if result["state_ns"] <= 0 or result["publish_ns"] < result["state_ns"]:
        raise ValueError("Invalid state/publish timestamp ordering")
    if message.get("feedback_state_index") != [result["index"]]:
        raise ValueError("Policy diagnostics refer to another state index")
    session = message.get("feedback_deployment_session_id")
    if not isinstance(session, str) or not session:
        raise ValueError("Missing deployment session")
    for field, width in VECTORS.items():
        values = message.get(field)
        if (not isinstance(values, list) or len(values) != width
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
            raise ValueError(f"Expected finite {field}[{width}]")
    if message["token_state"] != message["feedback_decoder_input"][:64]:
        raise ValueError("Token and decoder input are not from the same policy tick")
    result["session"] = session
    return result


def validate_config(config: dict, clock_id: str) -> None:
    if (config.get("producer_kind") != "mujoco_dds_bridge"
            or config.get("policy_state_schema") != "anchor_policy_state_v1"
            or config.get("policy_state_schema_version") != 1
            or config.get("policy_state_same_tick_available") is not True
            or config.get("control_frequency") != 50):
        raise ValueError("Expected the 50 Hz simulation controller with same-tick diagnostics")
    if clock_id == "0" or config.get("policy_state_clock_id") != clock_id:
        raise ValueError("Run this probe on the simulator/controller host in the same time namespace")
    if not config.get("feedback_deployment_session_id"):
        raise ValueError("Config has no deployment session")


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"samples": len(ordered), **{
        label: ordered[max(0, math.ceil(fraction * len(ordered))-1)]
        for label, fraction in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.))}}


def summarize(policy: list[dict], dds: list[tuple[int, int]], configs: list[dict],
              start_ns: int, end_ns: int, clock_id: str, errors=()) -> dict:
    """Evaluate the complete requested window, never silently dropping bad samples."""
    # A final poll can finish just after the deadline; its bad packet must not disappear.
    failures = [error for received, error in errors if received >= start_ns]
    frames = [p for p in policy if start_ns <= p["publish_ns"] <= end_ns]
    states = [(received, tick) for received, tick in dds if start_ns <= received <= end_ns]
    report = {"schema": "anchor_sim_timing_v1", "passed": False, "scope": "timing_only",
              "managed_tracking_or_standing": "not inferred from debug; verify A/B separately",
              "read_only": True, "interface": "lo", "dds_domain": 0,
              "architecture": platform.machine(), "local_clock_id": clock_id,
              "requested_seconds": (end_ns-start_ns)/1e9, "thresholds": LIMITS.copy(),
              "policy_samples": len(frames), "dds_samples": len(states), "failures": failures,
              "quantiles": "nearest rank", "commands_sent": False,
              "measurement_limits": [
                  "State timestamp is host state assembly, not sensor acquisition; pipeline is state assembly to serialization, not inference-only.",
                  "Publish gaps are compared with the unchanged 100 ms command budget; the writer's internal command timestamp is not observed.",
                  "Timing acceptance is not an overall balance, hardware safety, or real-time scheduling guarantee."]}
    for config in configs:
        try:
            validate_config(config, clock_id)
        except ValueError as error:
            failures.append(str(error))
    if not configs:
        failures.append("No robot_config received")
    if len(frames) < 2 or len(states) < 2:
        failures.append("No usable policy or DDS timing window")
        return report
    seconds = (end_ns-start_ns)/1e9
    if len(frames) < math.floor(49*seconds):
        failures.append("Too few samples for a complete 50 Hz policy window")
    sessions = {p["session"] for p in frames} | {c.get("feedback_deployment_session_id") for c in configs}
    if len(sessions) != 1:
        failures.append("Controller session changed or config/session mismatch")
    report["deployment_sessions"] = sorted(str(s) for s in sessions)
    indices = [b["index"]-a["index"] for a, b in zip(frames, frames[1:])]
    report["missing_policy_indices"] = sum(max(0, delta-1) for delta in indices)
    if any(delta != 1 for delta in indices):
        failures.append("Missing, duplicate, or reordered policy index; tail timing is incomplete")
    publish_gaps = [(b["publish_ns"]-a["publish_ns"])/1e6 for a, b in zip(frames, frames[1:])]
    state_gaps = [b["state_ns"]-a["state_ns"] for a, b in zip(frames, frames[1:])]
    dds_gaps = [b[0]-a[0] for a, b in zip(states, states[1:])]
    tick_gaps = [b[1]-a[1] for a, b in zip(states, states[1:])]
    if any(x <= 0 for x in publish_gaps + state_gaps + dds_gaps + tick_gaps):
        failures.append("Non-increasing policy or DDS clock; restart/reset/reordering invalidates the window")
        return report
    report["estimated_missing_dds_steps"] = sum(max(0, round(gap/5)-1) for gap in tick_gaps)
    report["dds_receive_interval_ms"] = distribution([gap/1e6 for gap in dds_gaps])
    if max(dds_gaps) >= 100_000_000:
        failures.append("DDS observation gap reaches 100 ms; clock coverage is insufficient")
    edges = {"policy_start_ms": (frames[0]["publish_ns"]-start_ns)/1e6,
             "policy_end_ms": (end_ns-frames[-1]["publish_ns"])/1e6,
             "dds_start_ms": (states[0][0]-start_ns)/1e6,
             "dds_end_ms": (end_ns-states[-1][0])/1e6}
    report["window_edge_gaps"] = edges
    if any(gap >= LIMITS["window_edge_gap_ms_max"] for gap in edges.values()):
        failures.append("Data does not cover the full requested window")
    pipeline = [(p["publish_ns"]-p["state_ns"])/1e6 for p in frames]
    if any(x < 0 or not math.isfinite(x) for x in pipeline):
        failures.append("Invalid pipeline latency")
        return report
    wall_span = (states[-1][0]-states[0][0])/1e9
    sim_span = (states[-1][1]-states[0][1])/1000
    policy_hz = (frames[-1]["index"]-frames[0]["index"])/((frames[-1]["publish_ns"]-frames[0]["publish_ns"])/1e9)
    report.update(simulation_to_wall_ratio=sim_span/wall_span, simulation_seconds=sim_span,
                  dds_wall_span_seconds=wall_span, dds_received_hz=(len(states)-1)/wall_span,
                  policy_hz=policy_hz, pipeline_ms=distribution(pipeline),
                  publish_interval_ms=distribution(publish_gaps),
                  intervals_over_20ms=sum(x > 20 for x in publish_gaps),
                  intervals_at_or_over_100ms=sum(x >= 100 for x in publish_gaps),
                  pipeline_at_or_over_100ms=sum(x >= 100 for x in pipeline))
    if not LIMITS["sim_to_wall_min"] <= sim_span/wall_span <= LIMITS["sim_to_wall_max"]:
        failures.append("Simulation/wall ratio outside 0.98..1.02")
    if policy_hz < LIMITS["policy_hz_min"]:
        failures.append("Policy rate below 49 Hz")
    if report["pipeline_ms"]["p99"] > LIMITS["pipeline_p99_ms_max"]:
        failures.append("Pipeline P99 exceeds the 20 ms policy budget")
    if max(publish_gaps) >= LIMITS["publish_gap_ms_exclusive_max"] or max(pipeline) >= 100:
        failures.append("Observed publication/pipeline reaches the 100 ms command-budget reference")
    report["passed"] = not failures
    return report


def collect(seconds: float, endpoint: str) -> dict:
    import msgpack
    import zmq
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from deploy.utils.teleop.sparse_timing import monotonic_clock_id

    clock_id = str(monotonic_clock_id())
    policy, dds, configs, errors = [], [], [], []
    with ExitStack() as cleanup:
        context = zmq.Context()
        cleanup.callback(context.term)
        socket = context.socket(zmq.SUB)
        cleanup.callback(socket.close)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVHWM, 10000)
        for topic in (b"g1_debug", b"robot_config"):
            socket.setsockopt(zmq.SUBSCRIBE, topic)
        socket.connect(endpoint)  # Deliberately no CONFLATE: gaps must remain visible.
        ChannelFactoryInitialize(0, "lo")
        subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        cleanup.callback(subscriber.Close)
        subscriber.Init(lambda message: dds.append((time.monotonic_ns(), int(message.tick))), 64)
        ready_deadline = time.monotonic_ns() + 5_000_000_000
        start_ns = end_ns = None
        while time.monotonic_ns() < (end_ns or ready_deadline):
            if socket.poll(50):
                raw = socket.recv()
                received = time.monotonic_ns()
                topic = b"robot_config" if raw.startswith(b"robot_config") else b"g1_debug"
                try:
                    message = msgpack.unpackb(raw[len(topic):], raw=False)
                    if not isinstance(message, dict):
                        raise ValueError("Expected a telemetry map")
                    if topic == b"robot_config":
                        validate_config(message, clock_id)
                        configs.append(message)
                    else:
                        sample = policy_sample(message)
                        if sample["publish_ns"] > received:
                            raise ValueError("Producer timestamp is ahead of the local monotonic clock")
                        policy.append(sample)
                except (ValueError, TypeError, KeyError, msgpack.UnpackException) as error:
                    errors.append((received, str(error)))
            now = time.monotonic_ns()
            if (start_ns is None and configs and policy and dds
                    and 0 <= now-policy[-1]["publish_ns"] <= 100_000_000
                    and now-dds[-1][0] <= 100_000_000):
                start_ns = policy[-1]["publish_ns"]
                end_ns = start_ns + int(seconds*1e9)
                print(f"Sampling {seconds:g}s of local policy and simulation clocks...", file=sys.stderr)
        if start_ns is None:
            detail = errors[-1][1] if errors else "No valid policy/config/DDS combination"
            raise ValueError("Not ready within 5 seconds: " + detail)
        return summarize(policy, dds, configs, start_ns, end_ns, clock_id, errors)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15., help="Measured duration after at most 5s readiness wait (minimum 2s)")
    parser.add_argument("--debug-endpoint", default="tcp://127.0.0.1:5557")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or not 2 <= args.seconds <= 3600:
        parser.error("--seconds must be finite and between 2 and 3600")
    try:
        report = collect(args.seconds, args.debug_endpoint)
    except (Exception, KeyboardInterrupt) as error:
        report = {"schema": "anchor_sim_timing_v1", "passed": False, "scope": "timing_only",
                  "read_only": True, "commands_sent": False,
                  "failures": [f"{type(error).__name__}: {error}"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
