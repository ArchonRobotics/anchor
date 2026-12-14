#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Render a recorded sim2sim trace without repeating policy inference."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as archive:
        qpos = archive["qpos"]
        targets = archive["target_positions"]
    model = mujoco.MjModel.from_xml_path(str(ROOT / "_assets/g1_brainco_fk_matched/scene.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.4, 135, -12
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 720))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the video writer")
    samples = np.linspace(0, max(0, len(qpos)-1), 8, dtype=int)
    pictures = []
    try:
        with mujoco.Renderer(model, height=720, width=960) as renderer:
            for tick in sorted(set(range(0, len(qpos), 2)) | set(samples)):
                data.qpos[:] = qpos[tick]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [data.qpos[0], data.qpos[1], .65]
                renderer.update_scene(data, camera=camera)
                for target in targets[tick]:
                    scene = renderer.scene
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                       [.025]*3, target, np.eye(3).ravel(), [.1, .9, .2, .75])
                    scene.ngeom += 1
                frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(frame, f"t={tick/50:.2f}s  pelvis z={qpos[tick,2]:.3f}m", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
                if tick % 2 == 0:
                    writer.write(frame)
                if tick in samples:
                    pictures.append(cv2.resize(frame, (480, 360)))
    finally:
        writer.release()
    if len(pictures) == 8:
        contact = np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])])
        cv2.imwrite(str(args.output.with_suffix(".png")), contact)
    print(args.output)


if __name__ == "__main__":
    main()
