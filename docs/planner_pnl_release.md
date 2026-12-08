# Planner V52 and PNL integration

[English](planner_pnl_release.md) · [中文](planner_pnl_release.zh.md) · [Documentation](index.md)

2026-11-30: Planner and PNL/Pico root scaling were aligned with LHM-Robot commit `ed82b991f227556614f8248e1a6217e20d3e6ad9`. The model remains `anchor_1_release_v0`, with reference feedback, relocate coordinates on hardware, and V7.

See the [operating guide](quickstart.md) for calibration, launch and stop commands. This page records integration configuration and validation evidence.

## Planner

The matching profile is `20261125_v52_compact_inplace_turn`. Place the four ONNX, targets, locomotion and tuning files listed in `config/planner_v52.json` under `artifacts/planner/motionbricks/`. The tuning source copy is `deploy/config/planner/v52_compact_inplace_turn.json`; deployment checks its presence and validity. The default model is `mmm_v6_g1_fp32_trt103.onnx`. Compile the engine on each target.

The integration includes reference looping, continuous turning, progress retiming and foot-separation projection on the final blended reference. Keyboard commands use the same V52 algorithm: slow-walk speeds 0.3/0.4/0.5 m/s, moving-turn limit 0.25 rad/s, in-place turn limit 0.4 rad/s, turn acceleration 0.5 rad/s², and 0.5 s input timeout. Anchor session ownership, START/PAUSE/STOP, button-release and stick-centering guards remain active.

## PNL / Pico

```bash
# Receive skeleton data for calibration only; repeat after changing operators.
./run.sh scripts/teleop.py calibrate --teleop-source pnl \
  --udp-port 7012 --facing-direction Maya

# Validate resources, engines and runtime without creating a control session or starting motors.
bash scripts/real/anchor_1_release_v0_reference_pnl.sh NETWORK_INTERFACE --validate-only
bash scripts/real/anchor_1_release_v0_reference_planner.sh NETWORK_INTERFACE --validate-only
```

PNL defaults to `config/pnl.json` and Pico to `config/pico.json`; neither profile is distributed in Git. Use `--scaler-config PATH` for another current-operator profile. Obtain SDKs separately under their licenses: MocapApi for PNL, XRoboToolkit for Pico. PNL uses `--source axis`, validates the 59-joint order and bone lengths, then waits for a five-frame mapped window before the supervisor can start the controller. The current entry supports Planner/teleoperation switching within one session. PNL needs no Pico buttons: terminal `]`/`S` or Unitree Start enters policy standing and Planner IDLE; `M` switches between PNL tracking and Planner; `O` or Unitree A pauses; Enter resumes the selected mode; `X`/Ctrl+C or Unitree Select stops. Release buttons before the first connection. Pico combinations and Menu behavior are in the [operating guide](quickstart.md). `_pnl.sh` also has mujoco/isaac_sim and reconstructed variants.

Removing `--validate-only` starts a control session. This integration validation did not perform that step and does not replace live wear, latency or physical-motion testing.

Root scaling follows the source version:

- PNL: static G1 root height / (human Hips-to-lowest-Foot height + 0.078 m).
- Pico: static G1 root height / human Hips-to-lowest-Foot/ToeBase height.
- The correction is applied during static calibration. The 14-link H′ and five-point policy inputs are unchanged; no additional per-frame root translation is applied.
- Missing reference tags, inconsistent values or skeleton mismatch reject old profiles. Recalibrate rather than editing metadata alone.

See [validation groups](validation.md) for general checks. Validate the target environment and live input separately.
