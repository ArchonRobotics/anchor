# Offline replay

[English](offline_replay.md) · [中文](offline_replay.zh.md) · [Documentation](index.md)

Replay prepared H′ recordings through the controller. These motions are already mapped and need no human calibration. For your first MuJoCo session, follow [Quick start](quickstart.md); MuJoCo and hardware share the manual standing, selection and playback sequence below.

## Prepare and browse the motion library

Complete [installation](installation.md) and [resource download](resources.md), then try simulation before hardware deployment. Run commands from the repository root.

The default library, `data/offline/anchor_1_release_v0/`, contains nine prepared motions. See the [motion library](motion_library.md) for their IDs, names and durations. Do not rescale these recordings with `--scale-folder`.

List the motions without starting a controller or specifying a robot interface:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh --list-motions
```

## Choose the feedback source

**`reference` (default)** computes feedback against the recorded H′ targets. **`reconstructed`** uses targets reconstructed from the motion token. Both replay the same recording and use the same controls. For reconstructed feedback, replace `_reference_` with `_reconstruct_` in the selected simulation or hardware script name, including validation commands. Stop the current session before changing feedback.

## Simulation deployment

Start MuJoCo with the motion menu, without a robot network-interface argument:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh
```

To preselect **07 — Single-Knee Kneel**, use this instead:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh --motion 07
```

Open the viewer in another terminal:

```bash
./run.sh scripts/view_sim.py
```

Wait for `READY_FOR_STAND`, then press **S / ]** in the launch terminal to stand. With the menu entry, choose an ID and press Enter; preselection skips that menu. At `READY_FOR_OFFLINE`, press **A** to play. Press **N** to choose another motion in either entry. Full controls are below.

These examples use global simulation coordinates. Add `--frame relocate` to use the same frame as hardware; see [Coordinates and calibration](coordinates.md). Closing the viewer does not stop the session.

## Hardware deployment

Complete [hardware preparation](hardware.md). `ROBOT_IFACE` is the network interface connecting the controller host to the robot's control network, for example `enP8p1s0`; use the name for your actual connection. The examples use **`reference` feedback** and **07 — Single-Knee Kneel**.

### Validate without starting control

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE --motion 07 --validate-only
```

This checks the selected entry and its engines without starting the controller. If you omit `--motion`, validation first asks you to choose a recording.

### Start with the motion menu

After validation and onsite preparation, start an interactive session:

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE
```

The controller enters the preparation pose and waits for your standing request. The motion menu opens after standing preparation.

### Preselect a motion (optional)

Append `--motion 07` to skip the first menu:

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE --motion 07
```

You can also use `--motion 'Single-Knee Kneel'`. Preselection still requires manual standing and playback; **N remains available to select another motion**.

For reconstructed feedback, the corresponding hardware example is:

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_offline.sh ROBOT_IFACE --motion 07
```

## Stand, play and switch motions

Use the launch terminal for keyboard input. MuJoCo and hardware require an interactive terminal; Unitree remote buttons apply only to hardware.

1. Wait for `READY_FOR_STAND`, then request standing.
2. At `SELECTING_MOTION`, enter an ID and press Enter. Preselected motions skip this menu.
3. Wait for `READY_FOR_OFFLINE`, then press the playback key.

| Action | Terminal | Unitree remote |
| --- | --- | --- |
| Enter standing at `READY_FOR_STAND` | **S** / **]** | **R2** |
| Select a motion in the menu | **ID + Enter** | — |
| Play the selected motion from frame zero | **A** | **R2** |
| End playback and return to standing | **B** | **L1** |
| Return to standing and open the motion menu | **N** | — |
| Stop the session with damping shutdown | **X** / **Ctrl+C** | — |

Enter only confirms the selection. Release the playback button and press it again after readiness. End of the recording also returns to standing; motions do not run as an automatic sequence.

To switch, press **N** while waiting to play or during playback. Select the next ID and press Enter, wait for `READY_FOR_OFFLINE`, then press **A** / **R2**. The controller stays running through the switch. This also works when the session was started with `--motion 07`.

**B / L1 keeps the standing policy active. X / Ctrl+C ends control with damping; it does not hold a standing posture.**

`Status reply delayed` means the local status query is reconnecting. Ordinary keys are discarded during recovery; re-enter the motion ID or press the intended key after recovery. Continued loss of status replies ends the session.
