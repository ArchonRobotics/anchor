#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Materialize the current planner profile beside the installed release resources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mmm_v6_g1_fp32_trt103.onnx"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare(root, output):
    source = root / "artifacts/planner/motionbricks"
    config = root / "deploy/config/planner/current"
    expected = json.loads((root / "config/planner_v52.json").read_text())["files"]
    files = {MODEL: source / MODEL, MODEL + ".targets.npy": source / (MODEL + ".targets.npy"),
             MODEL + ".locomotion.json": config / "locomotion.json",
             MODEL + ".tuning.json": config / "tuning.json"}
    # Check all inputs and destinations before writing anything. Keep the
    # installed release profile and existing machine-specific engines intact.
    for name, path in files.items():
        checksum = digest(path)
        if name in (MODEL, MODEL + ".targets.npy") and checksum != expected[name]:
            raise ValueError("Release resource mismatch: " + str(path))
        destination = output / name
        if destination.exists() and digest(destination) != checksum:
            raise FileExistsError("Profile differs; choose a fresh --output-dir: " + str(destination))
    output.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        destination = output / name
        if not destination.exists():
            shutil.copyfile(path, destination)
    return output / MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/planner/current")
    args = parser.parse_args()
    print(prepare(ROOT, args.output_dir.resolve()))


if __name__ == "__main__":
    main()
