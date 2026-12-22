# Current planner simulation candidate

This profile ports the MotionBricks changes from `hotfix/planner@8de8c59`:
measured entry, stable idle hold, heading lead decay, relaxed arms and compact
full-lift in-place steps. The MotionBricks ONNX and target bank remain identical
to the public release. Root/velocity spring implementations have been removed.

The new hold/heading path requires **feedback policy + reference + relocate**.
The default public profile and global/reconstructed entry points remain separate.
This candidate uses `policy/anchor_1_release_v0`, not the internal test policy.

After installing release resources and building with a matching TensorRT SDK:

```bash
export TensorRT_ROOT="$PWD/.deps/tensorrt-10.3"
./run.sh scripts/prepare_planner_profile.py
bash scripts/mujoco/anchor_1_release_v0_reference_planner.sh \
  --frame relocate \
  --planner-file artifacts/planner/current/mmm_v6_g1_fp32_trt103.onnx
```

Wait for `READY_FOR_PLANNER`, then press Enter. W/S move forward/backward,
A/D move laterally, Q/E turn in place, comma/period turn while moving forward.
Hold direction keys; 500 ms without repeated input clears the command.
R returns to idle; O pauses; X exits. The viewer can be opened separately with
`./run.sh scripts/view_sim.py`.

`command_yaw_limits=true` enables limits for keyboard, Pico axes and managed
Unitree input: 0.6 rad/s in place, 0.2 rad/s while translating, with 0.5 rad/s²
command acceleration. Old profiles retain their existing input mapping.
These are command limits, not guaranteed physical angular velocities.

In-place cycle guidance has weight 1.0. The adjusted cycle both conditions the
model and guides its generated joint/root trajectory, with separate arm guidance.
It is not a replacement tracking policy or a direct motor-command generator.

Automated headless acceptance covers four translations, both in-place turns,
both moving turns, idle/stop/pause/restart and shutdown:

```bash
./run.sh scripts/verify_planner_sim.py --simulator mujoco \
  --checkpoint policy/anchor_1_release_v0 --frame relocate --error-source reference \
  --planner-file artifacts/planner/current/mmm_v6_g1_fp32_trt103.onnx \
  --speed 0.3 --seconds 4 --output reports/planner_current_sim
```

Use a fresh output directory for each run. Reports include actual simulator
displacement, heading change, root height and tilt. Robot validation is separate.
The helper refuses conflicting output files and does not overwrite the installed
release resource package; no resource catalog revision is published by this change.
