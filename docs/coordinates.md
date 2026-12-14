# Coordinates and calibration

[English](coordinates.md) · [中文](coordinates.zh.md) · [Documentation](index.md)

## Global and relocate

`--frame` selects how reference positions are aligned with the robot. Both modes use the same policy and five target points: pelvis, left hand, right hand, left foot and right foot.

| Frame | Position reference | Typical use |
| --- | --- | --- |
| `global` | Align the reference and robot at the session origin, then retain displacement in that world frame | Simulation, or hardware with robot root localization |
| `relocate` | Recenter the reference at the previous sparse sample's pelvis and evaluate robot FK at a virtual root at the origin | Hardware teleoperation and locally aligned tracking |

The generic simulation default is `global`; hardware defaults to `relocate`. The live-input simulation examples explicitly choose `relocate` to match hardware. Hardware `global` needs an independent robot root-position input; headset position alone cannot supply it.

Input, feedback and frame are separate choices. Switching PN-Link/Pico ↔ Planner preserves the selected frame and feedback source. Changing either requires restarting the session. See [Configuration](configuration.md) for options.

## When to calibrate

| Input | Calibration |
| --- | --- |
| PN-Link | Calibrate before each session; the capture overwrites `config/pnl.json` |
| Pico | Complete headset body calibration and capture the current operator into `config/pico.json`; repeat after operator, skeleton or device-calibration changes |
| Planner / supplied offline motions | No operator calibration |

Follow [PN-Link](pnl.md) or [Pico](pico.md) for capture commands and checks. Calibration scales and maps the source skeleton into the robot-compatible reference, called **H′**. Prepared offline H′ recordings already include this mapping.
