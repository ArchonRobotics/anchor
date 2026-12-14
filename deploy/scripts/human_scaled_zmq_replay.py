#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Replay H-prime sidecars through the Sparse Human v5 ZMQ protocol.

Run from ``release/`` after starting deploy and switching it to ZMQ input::

    python deploy/scripts/human_scaled_zmq_replay.py \
      data/eval_benchmark_0729/human_scaled/<motion>.pkl

Pass one or more PKL files, or a directory whose direct ``*.pkl`` children form
a lexically sorted playlist. Press ``r`` to publish/hold the first window,
``space`` to play, ``n`` to select the next motion, and ``q`` to quit. The
original BVH/SMPL replay scripts and their protocol-v3 defaults are intentionally
not modified.
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import time
import tty
from pathlib import Path

import joblib
import numpy as np

from deploy.utils.interpolation import interpolate_pose
from deploy.utils.motion_lib.human_scaled import (
    validate_and_select_human_scaled_vr5,
)
from deploy.utils.teleop.sparse_human import (
    SPARSE_WINDOW_FRAMES,
    SparseV5WindowPublisher,
    SparseReplayCausalStream,
    pack_sparse_v5_window,
)


TARGET_FPS = 50.0
WINDOW_FRAMES = SPARSE_WINDOW_FRAMES


def resolve_motion_paths(inputs: list[Path] | Path) -> list[Path]:
    """Expand explicit PKLs and directories into a stable, de-duplicated playlist."""
    if isinstance(inputs, Path):
        inputs = [inputs]

    motions: list[Path] = []
    seen: set[Path] = set()
    for entry in inputs:
        if entry.is_dir():
            candidates = sorted(entry.glob("*.pkl"))
            if not candidates:
                raise ValueError(f"No PKL motions found directly under directory: {entry}")
        elif entry.is_file():
            if entry.suffix.lower() != ".pkl":
                raise ValueError(f"Motion must be a .pkl file: {entry}")
            candidates = [entry]
        else:
            raise FileNotFoundError(f"Motion path does not exist: {entry}")

        for candidate in candidates:
            identity = candidate.resolve()
            if identity not in seen:
                motions.append(candidate)
                seen.add(identity)

    if not motions:
        raise ValueError("No motions selected")
    return motions


def load_human_scaled(path: Path, target_fps: float = TARGET_FPS) -> tuple[np.ndarray, np.ndarray]:
    """Strictly validate and resample H-prime VR-5 tracks to deploy rate."""
    record = joblib.load(path)
    source_frames = int(np.asarray(record.get("ik_target_pos", [])).shape[0])
    source_fps = float(record.get("fps", 0.0))
    position, quaternion = validate_and_select_human_scaled_vr5(
        record,
        expected_num_frames=source_frames,
        expected_fps=source_fps,
        source=str(path),
    )
    if abs(source_fps - target_fps) > 1e-6:
        position = interpolate_pose(
            position.reshape(source_frames, -1),
            source_fps=source_fps,
            target_fps=target_fps,
            interpolation_type="linear",
        ).reshape(-1, 5, 3)
        quaternion = interpolate_pose(
            quaternion.reshape(source_frames, -1),
            source_fps=source_fps,
            target_fps=target_fps,
            interpolation_type="slerp",
            rot_type="quat",
        ).reshape(-1, 5, 4)
    return position.cpu().numpy().astype(np.float32), quaternion.cpu().numpy().astype(np.float32)


def window_source_indices(playhead: int, length: int) -> np.ndarray:
    """Source frames for one packet: the anchor, then current + three futures.

    The receiver observes the newest four frames and anchors them on the one
    before, so ``playhead`` keeps meaning "current target" only if the window
    starts one frame earlier.
    """
    return np.clip(playhead - 1 + np.arange(WINDOW_FRAMES, dtype=np.int64), 0, length - 1)


def build_sparse_packet(
    position: np.ndarray,
    quaternion_wxyz: np.ndarray,
    playhead: int,
    wire_frame: int,
    *,
    topic: str,
) -> bytes:
    """Pack a self-contained anchor+current+future H-prime window as protocol v5."""
    source_indices = window_source_indices(playhead, len(position))
    return pack_sparse_v5_window(
        position[source_indices],
        quaternion_wxyz[source_indices],
        wire_frame + np.arange(WINDOW_FRAMES, dtype=np.int64),
        topic=topic,
    )


def _read_key() -> str | None:
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    return sys.stdin.read(1) if ready else None


def run(args: argparse.Namespace) -> None:
    motions = resolve_motion_paths(args.motion)
    motion_index = 0
    position, quaternion = load_human_scaled(motions[motion_index], args.fps)
    print(
        f"Loaded [{motion_index + 1}/{len(motions)}] {motions[motion_index]}: "
        f"{len(position)} frames at {args.fps:g} Hz"
    )

    replay_stream = SparseReplayCausalStream() if getattr(args, "sparse_timing_mode", "legacy") == "buffered" else None
    publisher = SparseV5WindowPublisher(port=args.port, topic=args.topic)
    print(f"Publishing protocol v5 on tcp://*:{args.port}, topic={args.topic!r}")
    print("Controls: r=ready/hold first window, SPACE=play, n=next motion, q=quit")

    state = "READY" if args.auto_play else "IDLE"
    playhead = 0
    wire_frame = 0
    started_at = time.monotonic() + args.settle if args.auto_play else 0.0
    next_tick = time.monotonic()
    old_terminal = None
    if sys.stdin.isatty():
        old_terminal = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    try:
        while True:
            key = _read_key() if sys.stdin.isatty() else None
            if key in {"q", "Q"}:
                break
            if key in {"n", "N"}:
                next_index = (motion_index + 1) % len(motions)
                try:
                    next_position, next_quaternion = load_human_scaled(
                        motions[next_index], args.fps
                    )
                except Exception as error:
                    print(f"FAILED to load [{next_index + 1}/{len(motions)}]: {error}")
                else:
                    motion_index = next_index
                    position, quaternion = next_position, next_quaternion
                    state, playhead, wire_frame = "READY", 0, 0
                    started_at = (
                        time.monotonic() + args.settle if args.auto_play else 0.0
                    )
                    print(
                        f"READY [{motion_index + 1}/{len(motions)}] "
                        f"{motions[motion_index]}: {len(position)} frames; "
                        "holding the first sparse window"
                    )
            if key in {"r", "R"}:
                state, playhead, wire_frame = "READY", 0, 0
                started_at = time.monotonic() + args.settle if args.auto_play else 0.0
                print(
                    f"READY [{motion_index + 1}/{len(motions)}] "
                    f"{motions[motion_index]}: holding the first sparse window"
                )
            if key == " " and state in {"READY", "DONE"}:
                if state == "DONE":
                    wire_frame = 0
                state, playhead, started_at = "PLAYING", 0, time.monotonic()
                print("PLAYING")
            if args.auto_play and state == "READY" and time.monotonic() >= started_at:
                state, playhead, started_at = "PLAYING", 0, time.monotonic()
                print("PLAYING")

            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.005))
                continue
            next_tick += 1.0 / args.fps
            if now - next_tick > 0.5:
                next_tick = now

            if state == "IDLE":
                continue
            if state == "PLAYING":
                playhead = min(int((now - started_at) * args.fps), len(position) - 1)
                if playhead == len(position) - 1:
                    state = "DONE"
                    print("DONE: holding the final sparse window")

            if replay_stream is not None:
                replay_stream.send(publisher, position, quaternion, playhead, wire_frame, state, now)
            else:
                source_indices = window_source_indices(playhead, len(position))
                publisher.send(
                    position[source_indices],
                    quaternion[source_indices],
                    wire_frame + np.arange(WINDOW_FRAMES, dtype=np.int64),
                )
            wire_frame += 1
    finally:
        if old_terminal is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_terminal)
        publisher.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "motion",
        type=Path,
        nargs="+",
        help="one or more H-prime PKLs, or directories expanded as sorted playlists",
    )
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--topic", default="pose")
    parser.add_argument("--fps", type=float, default=TARGET_FPS)
    parser.add_argument("--auto-play", action="store_true", help="play after --settle seconds")
    parser.add_argument("--settle", type=float, default=3.0)
    parser.add_argument("--sparse-timing-mode", choices=("legacy", "buffered"), default="legacy",
                        help="buffered simulates causal live acquisition with V5 timing metadata")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
