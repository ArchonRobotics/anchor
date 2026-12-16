# Anchor 1 Documentation

[English](index.md) · [中文](index.zh.md)

```{include} _templates/anchor-links.html
```

## First-time setup

Read [Installation](installation.md) and [Download Resources](resources.md), then follow [Quick Start](quickstart.md) to run your first simulated motion.

## 🌍 Built with Anchor 1

| Project | How it uses Anchor 1 in simulation |
| --- | --- |
| 🤖 [ATLAS](https://atlas-humanoid.github.io/) | Evaluates Anchor 1 alongside five other trackers on cabinet opening and apple picking in Isaac Lab. [Table 6](https://arxiv.org/html/2611.39194v1#A3.T6) |
| 🎮 [Skydive-Humanoid](https://github.com/ShengqianChen/Skydive-Humanoid) | Uses Anchor 1 to track whole-body motion as a browser-controlled G1 picks up a can. [Watch the demo](https://shengqianchen.github.io/Skydive-Humanoid/) |
| 🧠 [Humanoid-Use Agent](https://github.com/QiuQiuCave/Humanoid-Use-Agent) | Lets a multimodal agent send five-point targets to Anchor 1 for a G1 kitchen task. [Try the replay](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/main/docs/anchor.md) |
| 🥽 [EMR](https://github.com/Beat-in-our-hearts/EMR) | Streams an operator’s motion to Anchor 1 for whole-body teleoperation in MuJoCo. [Setup guide](https://github.com/Beat-in-our-hearts/EMR/blob/main/docs/TELEOP.md) |

## Find your task

| What you want to do | Guide |
| --- | --- |
| Replay and switch prepared motions | [Offline replay](offline_replay.md) |
| Walk using keys or a gamepad | [Planner](planner.md) |
| Calibrate and start motion capture | [PN-Link teleoperation](pnl.md) |
| Connect a headset and use its buttons | [Pico teleoperation](pico.md) |
| Switch live tracking and Planner | [Switching modes](mode_switching.md) |
| Record numerical demonstrations | [Data collection](data_collection.md) |
| Replay H′ in MuJoCo or check Decoder outputs with recorded tokens | [Teleoperation replay](teleop_replay.md) |
| Integrate custom sensors or storage | [API integration guide](integration.md) |

## How to read these docs

Read **Getting Started** in order. Pick an input under **User Guide**; each input guide covers preparation, simulation deployment and hardware deployment in that order. Use **Reference** for interfaces, coordinates and configuration. Switch languages at the top of each page and use sidebar search to find a command or topic.

[Repository introduction](overview.md)

```{toctree}
:hidden:
:maxdepth: 1
:caption: Getting Started

Overview and Model <overview>
Installation <installation>
Download Resources <resources>
Quick Start <quickstart>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: User Guide

Offline Replay <offline_replay>
Motion Library <motion_library>
Planner <planner>
Noitom <pnl>
Pico Teleoperation <pico>
Switching Modes <mode_switching>
Prepare a Hardware Session <hardware>
Isaac Sim Setup and Replay <isaac_sim2sim>
Data Collection <data_collection>
Teleoperation Replay <teleop_replay>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

Model Inputs and Outputs <deploy_models>
Coordinates and Calibration <coordinates>
Configuration <configuration>
Control States and Protocol <control_flow>
Data Formats and APIs <integration>
Dependencies <dependencies>
Noitom SDK <noitom_sdk>
References and Citation <references>
```

```{toctree}
:hidden:

index.zh
```
