#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Export a passed offline sim2sim run to a new LeRobot v2.1 dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from deploy.utils.data_collection.sim_dataset import export_simulation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing acceptance.json and trace.npz (trace v2)")
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory; never overwrite")
    parser.add_argument("--task", required=True, help="Task label stored with every episode")
    parser.add_argument("--episode-seconds", type=float, default=60, help="Maximum episode duration, rounded to 50 Hz ticks")
    parser.add_argument("--include-settle", action="store_true", help="Also record settling ticks with source_frame=-1")
    args = parser.parse_args(argv)
    print(f"[Collection] Validating simulation receipt and trace: {args.run_dir}", flush=True)
    try:
        report = export_simulation(args.run_dir, args.output, args.task,
                                   episode_seconds=args.episode_seconds, include_settle=args.include_settle)
    except Exception as error:
        print(f"[Collection] FAILED: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"[Collection] LeRobot dataset verified: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
