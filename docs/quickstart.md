# Quick start: offline replay

[English](quickstart.md) · [中文](quickstart.zh.md) · [Documentation](index.md)

## Before you start

Complete [installation](installation.md) and [resource download](resources.md). The nine prepared motions are included in Git. Offline replay needs neither a headset nor human calibration.

MuJoCo and hardware use the same sequence: **preparation pose → manual standing → select a motion → start playback**. You can change motions without restarting the controller. This walkthrough uses MuJoCo.

## Start MuJoCo

From the repository root, run:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh
```

The launcher validates the model, builds or reuses local engines, and starts the simulation. Wait for `READY_FOR_STAND`; do not launch another controller while it is starting.

Open a second terminal in the same repository to view the simulation:

```bash
./run.sh scripts/view_sim.py
```

Keep the first terminal open: all playback keys and motion selections go to the **launch terminal**, not the viewer.

## Stand, select and play

1. At `READY_FOR_STAND`, press **S** (or **]**) in the launch terminal to enter standing.
2. After the simulated support is released and standing is checked, `SELECTING_MOTION` displays the [nine-motion menu](motion_library.md).
3. Type an ID, for example **07** for **Single-Knee Kneel** (6.16 seconds), then press **Enter**.
4. At `READY_FOR_OFFLINE`, press **A** to start the motion from frame zero.

Enter confirms the selection; it does not start playback. Each motion requires a separate start keypress.

| Key / event | Result |
| --- | --- |
| **S** / **]** at `READY_FOR_STAND` | Enter standing |
| **ID + Enter** in the menu | Select and load a motion |
| **A** at `READY_FOR_OFFLINE` | Start the selected motion from frame zero |
| **B** or end of the recording | Return to standing |
| **N** | Return to standing and open the motion menu |
| **X** / **Ctrl+C** | Stop the session |

To try another motion, press **N**, enter its ID and press **Enter**, then press **A** after `READY_FOR_OFFLINE`. The controller stays running through the switch. Motions do not play as an automatic sequence. Closing the viewer alone does not stop the session.

To skip the initial menu, append `--motion 07` to the launch command. You still press **S** to stand and **A** to play; **N** remains available for switching.

## Feedback and hardware

This example uses `anchor_1_release_v0`, **`reference`** feedback against the recorded targets, and global simulation coordinates. For **`reconstructed`** feedback against token-reconstructed targets, replace `_reference_` with `_reconstruct_` in the script name. Stop the current session before changing feedback or coordinates.

For hardware preparation, validation and the launch command with your robot interface, follow [Offline replay](offline_replay.md). The standing, selection, playback and switching sequence is the same; simulation completion does not establish hardware acceptance.

## Choose your next task

| Goal | Continue with |
| --- | --- |
| Inspect the recordings or replay on hardware | [Motion library](motion_library.md) · [Offline replay](offline_replay.md) |
| Walk with keyboard or gamepad | [Planner](planner.md) |
| Use a motion-capture suit | [PN-Link teleoperation](pnl.md) |
| Use a headset and controllers | [Pico teleoperation](pico.md) |
| Switch live tracking and walking | [Switching modes](mode_switching.md) |
| Try Isaac or another coordinate frame | [Isaac Sim](isaac_sim2sim.md) · [Coordinates](coordinates.md) |
