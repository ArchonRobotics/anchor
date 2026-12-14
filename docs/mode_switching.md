# Switching between teleoperation and Planner

[English](mode_switching.md) · [中文](mode_switching.zh.md) · [Documentation](index.md)

Start a [PN-Link](pnl.md) or [Pico](pico.md) session to switch between that teleoperation input and Planner without restarting the controller. Changing the model or moving to offline replay requires stopping the session.

Switching input retains the feedback source selected at launch: **`reference`** (default) or **`reconstructed`**. To change feedback, stop and relaunch with the corresponding PN-Link or Pico entry.

## Session states

- **Hardware** waits at `READY_FOR_STAND`. Press **S**, **]** or Pico **A+B+X+Y** to request standing.
- **MuJoCo** prepares standing automatically and displays `READY_FOR_HYBRID`.

Both paths hold **`STANDING`** until you choose an input. Planner movement commands and incoming body poses have no effect during this hold.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 90, "rankSpacing": 55}}}%%
flowchart TB
    Hardware["Hardware<br/>READY_FOR_STAND"] -->|Request standing| Standing["STANDING<br/>Choose an input"]
    Sim["MuJoCo<br/>Automatic standing"] -->|READY_FOR_HYBRID| Standing
    subgraph Running["Active session"]
        Planner["Planner<br/>IDLE / movement"] <-->|M / Pico A+X| Teleop["PN-Link / Pico<br/>Teleoperation"]
    end
    Standing -->|M / Pico A+X| Teleop
    Standing -->|Enter / Pico left Menu| Planner
    Running <--> Paused["Paused<br/>Policy standing"]
    Standing -->|STOP| Stopped
    Running -->|STOP| Stopped["Stopped<br/>Damping shutdown"]
    Paused -->|STOP| Stopped
```

| State | Behavior |
| --- | --- |
| Initial standing | Hold the standing policy with both inputs inactive |
| Planner IDLE | Planner is active and ready for a movement command |
| Teleoperation | Follow the selected PN-Link or Pico body input |
| Paused | Keep the standing policy active and reject movement until explicitly resumed |
| Stopped | Exit with damping, without holding standing; run the launcher again to restart |

## Switch, pause and stop

Use the **launch terminal** or, for Pico sessions, the controllers:

| Action | Terminal | Pico |
| --- | --- | --- |
| Prepare standing on hardware | **S / ]** at `READY_FOR_STAND` | **A+B+X+Y** before policy startup |
| Start teleoperation from standing | **M** | **A+X** |
| Start Planner from standing | **Enter** | **Left Menu** |
| Switch Planner ↔ teleoperation | **M** | **A+X** |
| Pause | **O** | **Left Menu** |
| Resume the selected mode | **Enter** | **Left Menu** again |
| Stop with damping shutdown | **X / Ctrl+C** | **A+B+X+Y** after policy startup, including while paused |

Release button combinations before pressing again. **In MuJoCo, standing is already prepared at `READY_FOR_HYBRID`, so the four-button combination stops the session.** Enter cannot skip hardware standing preparation.

Returning to Planner or resuming it clears movement commands; Pico gait resets to IDLE. Center the sticks, then select a gait and send a new movement command. See [Pico buttons and gait controls](pico.md#controller-buttons-and-planner-movement) or [Planner keyboard controls](planner.md#controls).

After a pause, press **Enter** to resume the mode that was active before the pause.

## First switching test

1. Request standing on hardware or wait for `READY_FOR_HYBRID` in MuJoCo.
2. Confirm standing, align the operator with the robot and press **M / Pico A+X** to begin teleoperation.
3. Press **M / Pico A+X** again to switch to Planner IDLE.
4. Select a gait and send a movement command. Try **O / left Menu** to pause and **Enter / left Menu** to resume.

If the pose check rejects entry, align the body, check [coordinates and calibration](coordinates.md), and request the transition again. After a detected input interruption, restoring data does not resume tracking automatically; explicitly resume once the input is ready.
