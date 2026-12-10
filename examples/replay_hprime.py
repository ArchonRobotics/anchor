#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Replay a LeRobot H-prime recording through fresh CPU/MuJoCo simulations.

Export uses the separate collection environment. Each episode starts a fresh
simulation; existing observation assembly, Encoder and Decoder run in sim2sim.
No hardware/DDS commands are sent. This does not replay recorded robot states.
"""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--model", type=Path, default=ROOT / "policy/anchor_1_release_v0")
    parser.add_argument("--error-source", choices=("reference", "reconstructed"), default="reference")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "mode": "hprime_fresh_mujoco_rollout", "encoder_executed": False,
              "controller_started": False, "physics_replayed": False, "hardware_tested": False,
              "error_source": args.error_source, "episodes": []}
    try:
        exported = output / "hprime"
        subprocess.run([str(ROOT / "run_collection.sh"), "examples/lerobot_hprime.py", "export",
                        str(args.dataset.resolve()), "--output", str(exported)], cwd=ROOT, check=True)
        manifest = json.loads((exported / "export.json").read_text())
        if manifest["passed"] is not True:
            raise ValueError("H-prime export failed")
        report["replay_frame"] = manifest["replay_frame"]
        for episode in manifest["episodes"]:
            run = output / f"episode_{episode['episode_index']:06d}"
            subprocess.run([str(ROOT / "run.sh"), "scripts/sim2sim.py", str(exported / episode["file"]),
                            "--output", str(run), "--checkpoint", str(args.model.resolve()),
                            "--frame", manifest["replay_frame"], "--error-source", args.error_source],
                           cwd=ROOT, check=True)
            acceptance = json.loads((run / "acceptance.json").read_text())
            if acceptance["passed"] is not True:
                raise ValueError(f"Simulation failed for episode {episode['episode_index']}")
            report["episodes"].append({"episode_index": episode["episode_index"], "frames": episode["frames"],
                                       "acceptance": str(run.relative_to(output) / "acceptance.json")})
        report.update(passed=True, frames=manifest["frames"], encoder_executed=True, physics_replayed=True)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
