#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Write a tiny synthetic LeRobot dataset with body state and a 64D motion token."""
import argparse
from pathlib import Path

import numpy as np

from deploy.utils.data_collection.lerobot_writer import LocalDatasetWriter

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (29,),
                          "names": [f"example_joint_{i}" for i in range(29)]},
    "action": {"dtype": "float32", "shape": (64,),
               "names": [f"motion_token_{i}" for i in range(64)]},
}


def example_frame(index):
    return {"observation.state": np.full(29, index * .01, dtype=np.float32),
            "action": np.linspace(-1, 1, 64, dtype=np.float32) + np.float32(index * .001)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--frames", type=int, default=5)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    writer = LocalDatasetWriter(
        args.output, "Synthetic body and motion-token format example", FEATURES,
        {"schema": "anchor_body_token_example_v1", "synthetic": True,
         "action": "64D motion token; synthetic values are not recorded policy output",
         "joint_order": "example indices only; not a calibrated hardware recording",
         "units": {"observation.state": "rad"}},
    )
    try:
        for index in range(args.frames):
            writer.add_frame(example_frame(index))
        receipt = writer.save_episode()
        print(f"Saved {receipt['length']} synthetic body/token frames to {args.output}")
    finally:
        if writer.pending_frames:
            writer.discard_episode()
        writer.close()


if __name__ == "__main__":
    main()
