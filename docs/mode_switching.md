# Switching between teleoperation and Planner

[English](mode_switching.md) · [中文](mode_switching.zh.md) · [Documentation](index.md)

Start a [PNL](pnl.md) or [Pico](pico.md) session to switch between that teleoperation input and Planner without restarting the controller. Changing the model or moving to offline replay requires stopping the session.

Switching input retains the feedback source selected at launch: **`reference`** (default) or **`reconstructed`**. To change feedback, stop and relaunch with the corresponding PNL or Pico entry.

## Session states

- **Hardware:** the launch terminal shows `READY_FOR_STAND` in the preparation pose. Request standing to enter Planner IDLE.
- **MuJoCo:** standing is prepared automatically. At `READY_FOR_HYBRID`, the session is already in Planner IDLE.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 90, "rankSpacing": 55}}}%%
flowchart TB
    Hardware["Hardware<br/>READY_FOR_STAND"] -->|Request standing| Planner
    Sim["MuJoCo<br/>Automatic standing"] -->|READY_FOR_HYBRID| Planner
    subgraph Running["Active session"]
        Planner["Planner<br/>IDLE / movement"] <-->|M / Pico A+X| Teleop["PNL / Pico<br/>Teleoperation"]
    end
    Running <--> Paused["Paused<br/>Policy standing"]
    Running -->|STOP| Stopped["Stopped<br/>Damping shutdown"]
    Paused -->|STOP| Stopped
```

| State | Behavior |
| --- | --- |
| Planner IDLE | No movement command; ready to accept Planner movement input |
| Teleoperation | Follow the selected PNL or Pico body input |
| Paused | Keep the standing policy active and reject movement until explicitly resumed |
| Stopped | Exit with damping, without holding standing; run the launcher again to restart |

## Switch, pause and stop

Use the **launch terminal** or, for Pico sessions, the controllers:

| Action | Terminal | Pico |
| --- | --- | --- |
| Prepare standing on hardware | **S / ]** at `READY_FOR_STAND` | **A+B+X+Y** before policy startup |
| Switch Planner ↔ teleoperation | **M** | **A+X** |
| Pause | **O** | **Left Menu** |
| Resume the selected mode | **Enter** | **Left Menu** again |
| Stop with damping shutdown | **X / Ctrl+C** | **A+B+X+Y** after policy startup, including while paused |

Release button combinations before pressing again. **In MuJoCo, standing is already prepared at `READY_FOR_HYBRID`, so the four-button combination stops the session.** Enter cannot skip hardware standing preparation.

Returning to Planner or resuming it clears movement commands; Pico gait resets to IDLE. Center the sticks, then select a gait and send a new movement command. See [Pico buttons and gait controls](pico.md#controller-buttons-and-planner-movement) or [Planner keyboard controls](planner.md#controls).

In a PNL/Pico session, Enter **resumes** the selected mode. The standalone Planner launcher's Enter start/pause toggle does not apply here.

## First switching test

1. Enter Planner IDLE: request standing on hardware, or wait for `READY_FOR_HYBRID` in MuJoCo.
2. Confirm standing, align the operator with the robot and press **M / Pico A+X** to begin teleoperation.
3. Press **M / Pico A+X** again to return to Planner IDLE.
4. Select a gait and send a movement command. Try **O / left Menu** to pause and **Enter / left Menu** to resume.

If the pose check rejects entry, align the body, check [coordinates and calibration](coordinates.md), and request the transition again. After a detected input interruption, restoring data does not resume tracking automatically; explicitly resume once the input is ready.
