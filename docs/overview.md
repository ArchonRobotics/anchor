# Overview and model

[English](overview.md) · [中文](overview.zh.md) · [Documentation](index.md)

Anchor 1 tracks five-point motion references with a whole-body controller for Unitree G1. This repository covers inference, simulation, teleoperation and numeric demonstration collection.

## Current model and configuration

Model: **`anchor_1_release_v0`**, installed at `policy/anchor_1_release_v0/`.

| Setting | Default | Supported values |
| --- | --- | --- |
| Feedback source (`--error-source`) | `reference` | `reference`, `reconstructed` |
| Hardware frame (`--frame`) | `relocate` | `relocate`, `global` |
| Simulation frame (`--frame`) | `global` | `global`, `relocate` |

Live simulation examples explicitly select `relocate`. Hardware `global` requires an independent robot root-localization input; see [Coordinates and calibration](coordinates.md). The offline library contains nine prepared H′ motions included in Git.

The encoder produces motion tokens; the decoder combines them with robot state and tracking feedback to produce joint actions. [Model inputs and outputs](deploy_models.md) describes the numerical interface. [Resources](resources.md) installs the matching model, Planner and robot assets; keep their configurations and contracts together.

## Choose an input

| Input | What you provide | Start here |
| --- | --- | --- |
| Offline replay | A prepared motion | [Quick start](quickstart.md) |
| Planner | Walking direction and gait commands | [Planner](planner.md) |
| PNL | Calibrated Axis Studio skeleton stream | [PNL](pnl.md) |
| Pico | Calibrated headset body tracking and controller commands | [Pico](pico.md) |

The PNL/Pico shortcuts support [switching to Planner in one session](mode_switching.md). Planner generates references; Anchor's policy tracks them. Neither Planner nor offline replay needs human calibration.

Research context: [project page](https://www.archon.tech/research/anchor1), [paper](https://arxiv.org/abs/2611.00193). Package terms and attribution: [LICENSE](../LICENSE), [NOTICE](../NOTICE) and the [model card](../policy/anchor_1_release_v0/README.md).
