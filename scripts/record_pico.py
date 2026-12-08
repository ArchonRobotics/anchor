#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Record same-tick body state and decoder data to a local LeRobot v2.1 dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import msgpack
import zmq

from deploy.utils.data_collection.pico_collection import (
    DropFrame, FrameBuilder, add_extensions, load_extensions,
)


def source_messages(args):
    """Yield (topic, packet, collector monotonic ns, collector Unix ns)."""
    if args.replay:
        with args.replay.open() as stream:
            for line in stream:
                if len(line) > 2_000_000:
                    raise ValueError("Replay record exceeds 2 MB")
                item = json.loads(line)
                if item.get("topic") not in ("robot_config", "g1_debug") or not isinstance(item.get("data"), dict):
                    raise ValueError("Expected JSONL {topic: robot_config|g1_debug, data: object}")
                yield item["topic"], item["data"], time.monotonic_ns(), time.time_ns()
        return
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    try:
        socket.setsockopt(zmq.RCVHWM, 10000)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.MAXMSGSIZE, 2_000_000)
        # Do not conflate: skipped inference ticks are real data loss.
        for topic in (b"robot_config", b"g1_debug"):
            socket.setsockopt(zmq.SUBSCRIBE, topic)
        socket.connect(f"tcp://{args.host}:{args.port}")
        while True:
            if not socket.poll(100):
                yield None, None, time.monotonic_ns(), time.time_ns()
                continue
            raw = socket.recv()
            mono, unix = time.monotonic_ns(), time.time_ns()
            topic = next((p for p in (b"robot_config", b"g1_debug") if raw.startswith(p)), None)
            if topic is None:
                raise ValueError("Unexpected state topic")
            packet = msgpack.unpackb(raw[len(topic):], raw=False, strict_map_key=True)
            if not isinstance(packet, dict):
                raise ValueError("State message is not a map")
            yield topic.decode(), packet, mono, unix
    finally:
        socket.close()
        context.term()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New local dataset directory; never overwritten")
    parser.add_argument("--task", required=True, help="Task description attached to every episode")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5557)
    parser.add_argument("--duration", type=float, default=0, help="Wall seconds after first accepted row; 0 until Ctrl+C/EOF")
    parser.add_argument("--episode-seconds", type=float, default=60, help="Maximum contiguous rows per episode at 50 Hz")
    parser.add_argument("--startup-timeout", type=float, default=60, help="Seconds to first valid live inference")
    parser.add_argument("--idle-timeout", type=float, default=5, help="Live transport silence timeout after first row")
    parser.add_argument("--include-hold", action="store_true", help="Also save explicitly marked startup/exit hold ticks")
    parser.add_argument("--replay", type=Path, help="Offline JSONL produced by sim2sim.py --collection-stream")
    parser.add_argument("--extension", action="append", default=[], metavar="MODULE:FACTORY",
                        help="Opt-in local numeric-vector adapter; can be repeated")
    args = parser.parse_args(argv)
    if (not all(math.isfinite(v) for v in (args.duration, args.episode_seconds, args.startup_timeout, args.idle_timeout))
            or not args.task.strip() or not 1 <= args.port <= 65535 or args.duration < 0
            or args.episode_seconds < .02 or args.startup_timeout <= 0 or args.idle_timeout <= 0):
        parser.error("Task, port and durations must be valid")
    if args.output.exists():
        parser.error("Output already exists; choose a new dataset directory")
    if args.replay and not args.replay.is_file():
        parser.error("Replay JSONL does not exist")
    from deploy.utils.data_collection.lerobot_writer import LocalDatasetWriter

    source = source_messages(args)
    writer = builder = None
    adapters = []
    report = {"schema": "anchor_collection_run_v1", "passed": False, "rows": 0, "episodes": [],
              "input": "offline_mujoco_replay" if args.replay else "live_zmq",
              "hardware_tested": False, "extensions": args.extension,
              "include_hold": args.include_hold, "rejected": {}, "termination": ""}
    if args.replay:
        report["replay_sha256"] = hashlib.sha256(args.replay.read_bytes()).hexdigest()
    rejected = Counter()
    started = time.monotonic()
    first_row_at = last_packet_at = None
    previous = None
    event_file = None
    stop_reason = None

    def request_stop(number, _frame):
        nonlocal stop_reason
        # Defer shutdown until an in-progress official save finishes.
        stop_reason = signal.Signals(number).name

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGINT, signal.SIGTERM)}

    def event(kind, **values):
        if event_file:
            event_file.write(json.dumps({"event": kind, "time_unix_ns": time.time_ns(), **values}, allow_nan=False)+"\n")
            event_file.flush()

    def finish_episode(reason):
        nonlocal previous
        if writer is not None and writer.pending_frames:
            receipt = writer.save_episode()
            report["episodes"].append({**receipt, "end_reason": reason})
            event("episode_saved", **report["episodes"][-1])
            print(f"Saved episode {receipt['episode_index']}: {receipt['length']} frames ({reason})", flush=True)
        previous = None

    try:
        print("Waiting for robot_config and a valid same-tick policy snapshot...", flush=True)
        for topic, packet, mono, unix in source:
            now = time.monotonic()
            if stop_reason:
                report["termination"] = stop_reason
                break
            if first_row_at is None and now-started > args.startup_timeout:
                raise TimeoutError("No valid live inference; check diagnostics, streaming mode and Pico input")
            if first_row_at is not None and args.duration and now-first_row_at >= args.duration:
                report["termination"] = "duration"
                break
            if topic is None:
                if first_row_at is not None and now-last_packet_at > args.idle_timeout:
                    raise TimeoutError("Controller stream disconnected or stopped publishing")
                continue
            if topic == "robot_config":
                if builder is not None:
                    builder.check_config(packet)
                    continue
                builder = FrameBuilder(packet, include_hold=args.include_hold)
                adapters, features = load_extensions(args.extension, builder.features)
                metadata = builder.metadata | {"input": report["input"], "task": args.task,
                                               "include_hold": args.include_hold,
                                               "extensions": [{"factory": spec, "metadata": adapter.metadata}
                                                              for spec, adapter in zip(args.extension, adapters)]}
                writer = LocalDatasetWriter(args.output.resolve(), args.task, features, metadata, fps=50)
                event_file = (args.output / "meta/collection_events.jsonl").open("a")
                event("dataset_created", input=report["input"])
                continue
            if builder is None:
                continue
            last_packet_at = now
            try:
                frame, current = builder.build(packet, mono, unix, processing_monotonic_ns=time.monotonic_ns())
                frame = add_extensions(frame, current, adapters)
            except DropFrame as error:
                reason = str(error)
                rejected[reason] += 1
                finish_episode(f"invalid_packet: {reason}")
                continue
            if previous is not None:
                delta = current.control_tick - previous.control_tick
                elapsed_ns = current.source_monotonic_ns - previous.source_monotonic_ns
                if delta != 1 or not 0 < elapsed_ns <= 40_000_000:
                    event("discontinuity", previous_tick=previous.control_tick, current_tick=current.control_tick,
                          missing_ticks=max(0, delta-1), interval_ns=elapsed_ns)
                    finish_episode("tick_or_clock_gap")
            if first_row_at is None:
                first_row_at = now
                print(f"Recording to {args.output.resolve()} (Ctrl+C saves the current episode)", flush=True)
            writer.add_frame(frame)
            report["rows"] += 1
            previous = current
            if writer.pending_frames >= max(1, round(args.episode_seconds*50)):
                finish_episode("episode_limit")
        if not report["termination"]:
            report["termination"] = "replay_eof"
        finish_episode(report["termination"])
        if not report["rows"]:
            raise RuntimeError("No valid samples were recorded")
        report["passed"] = True
    except KeyboardInterrupt:
        report["termination"] = "keyboard_interrupt"
        finish_episode("keyboard_interrupt")
        report["passed"] = report["rows"] > 0
        if not report["passed"]:
            report["error"] = "Stopped without a valid sample"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["termination"] = "error"
        # Preserve already validated rows; never add a malformed frame to them.
        try:
            finish_episode("error")
        except Exception as save_error:
            report["save_error"] = f"{type(save_error).__name__}: {save_error}"
    finally:
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
        source.close()
        for adapter in adapters:
            try:
                adapter.close()
            except Exception as error:
                report.update(passed=False, cleanup_error=str(error))
        if writer is not None:
            try:
                if writer.pending_frames:
                    writer.discard_episode()
                writer.close()
            except Exception as error:
                report.update(passed=False, cleanup_error=str(error))
        if event_file:
            event_file.close()
        report["rejected"] = dict(rejected)
        report["elapsed_s"] = time.monotonic()-started
        if writer is not None:
            (args.output / "meta/collection_report.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
