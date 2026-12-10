# Pico teleoperation

[English](pico.md) · [中文](pico.zh.md) · [Documentation](index.md)

Complete [installation](installation.md) and [resource download](resources.md), then try simulation before hardware deployment. Run commands from the repository root.

These controls apply to this repository's `anchor_1_release_v0_reference_teleop.sh` session. If using another UI, confirm that it invokes this entry point; sharing the headset receiver does not imply the same control bindings.

## Pico receiver service

The deployment host needs the **XRoboToolkit receiver** before the headset can connect. This service does not start robot control or motors.
Calibration starts or reuses it automatically. To connect the headset before running calibration, start it separately:

```bash
# Run from the repository root on the deployment host.
mkdir -p reports
./run.sh -c 'from deploy.utils.teleop.pico_body_source import ensure_robotics_service_running, DEFAULT_ROBOTICS_SERVICE; print(ensure_robotics_service_running(DEFAULT_ROBOTICS_SERVICE))' > reports/pico_service.log 2>&1

# The headset connection listener should be LISTEN on port 63901.
ss -lntp | grep ':63901'
tail -n 20 reports/pico_service.log
```

The helper reuses an existing service and removes proxy variables that interfere with the listener. Do not repeatedly launch the vendor script. The default service directory is `/opt/apps/roboticsservice/`; inspect the log if port 63901 is not listening. A listening port alone does not prove headset connection or valid body tracking.

Put the headset and host on mutually reachable networks, refresh the XRoboToolkit device list, connect to the host IP, complete headset-side full-body calibration and enable body data. Confirm `WORKING`, then run operator calibration below. Alternatively, run calibration first and connect while it waits for data (default timeout: 120 seconds).

## Operator calibration

End any managed session first, and avoid another skeleton streamer/calibration process using the SDK. Calibration only captures the operator profile; it needs no controller, Planner or data-collection process. Face forward and stand naturally with relaxed arms; no T-pose is required:

```bash
./run.sh scripts/teleop.py calibrate --teleop-source pico --duration 3
```

The default `config/pico.json` stores the current live capture; no name is required. Default `--pico-skeleton smpl-fk` uses a fixed SMPL-FK skeleton,
not a fit of personal raw bone lengths. Choose `--pico-skeleton raw` at calibration only if raw geometry is intended;
startup selects the matching input from the file. A bundled generic profile is not a substitute for live calibration.

## Choose the feedback source

The examples use **`reference` (default)**, computing feedback against the calibrated, mapped Pico targets. **`reconstructed`** uses targets reconstructed from the motion token. Receiver setup, operator calibration and controller buttons are the same. To use reconstructed feedback, replace `_reference_` with `_reconstruct_` in the selected simulation or hardware script name. Stop the current session before changing feedback.

## Simulation deployment

Connect the headset and complete calibration on the simulation host, then start MuJoCo without a robot network-interface argument:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_teleop.sh --frame relocate
```

This example uses `relocate`, matching hardware coordinates. To choose global coordinates, use `--frame global`; see [Coordinates and calibration](coordinates.md).

Open the viewer in another terminal:

```bash
./run.sh scripts/view_sim.py
```

Simulation automatically prepares policy standing and releases virtual support. At `READY_FOR_HYBRID`, the selected mode is Planner IDLE. Release the buttons, then press **A+X** to start Pico tracking; press **A+X** again to return to Planner. You can also use **M** in the launch terminal. Standing preparation has already completed, so **A+B+X+Y stops the session** at this point. Closing the viewer does not stop the session.

## Hardware deployment

Complete [hardware preparation](hardware.md). `ROBOT_IFACE` is the network interface connecting the controller host to the robot's control network, for example `enP8p1s0`; use the name for your actual connection.

Validate without starting control:

```bash
bash scripts/real/anchor_1_release_v0_reference_teleop.sh ROBOT_IFACE --validate-only
```

Then start the session:

```bash
bash scripts/real/anchor_1_release_v0_reference_teleop.sh ROBOT_IFACE
```

To select `reconstructed`, use this instead:

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_teleop.sh ROBOT_IFACE
```

If using `--scaler-config`, pass the same current profile to either command. Use the matching feedback entry for validation and startup. Switching to Planner retains the selected feedback source.

Hardware waits at `READY_FOR_STAND`. Release all buttons, then press **A+B+X+Y** (or terminal **S / ]**) to prepare policy standing and enter Planner IDLE. Confirm standing, then press **A+X** to start Pico tracking. Hardware requires this explicit standing request; simulation prepares standing automatically.

## Controller buttons and Planner movement

After standing preparation, both simulation and hardware use **A+X** to switch Pico tracking ↔ Planner and **left Menu** to pause/resume.

**A/B are on the right controller; X/Y are on the left. Menu means the left Menu button.**

| Control | Phase / action |
| --- | --- |
| A+B+X+Y before policy startup | Prepare standing and enter Planner IDLE |
| A+B+X+Y after policy startup, including pause | STOP with damping shutdown; rerun the launcher to restart |
| A+X after policy startup | Switch Planner ↔ full-body teleoperation |
| Left Menu | Pause; another press resumes the selected mode. Release never resumes. |
| Left stick | Planner forward/backward and lateral movement; IDLE does not walk |
| Right horizontal stick | Planner turning |
| A+B | Next gait: IDLE → slow walk → walk; capped at walk |
| X+Y | Previous gait: walk → slow walk → IDLE; capped at IDLE |
| Individual A/B/X/Y | No standalone start/stop or mode-switch action |
| Triggers and grips | Unassigned; default deployment does not initialize or publish hand control |
| Right Menu, stick clicks, right vertical stick | No robot action assigned here; headset system behavior may still apply |

| Planner gait | Target translation speed |
| --- | --- |
| IDLE | No walking |
| Slow walk | 0.3 m/s |
| Walk | 0.5 m/s |

Press A+B twice from IDLE to select walk, **releasing between presses**. These are command targets, not guaranteed actual speeds; this Pico entry point has no running gait. Switching/resuming Planner clears movement and resets Pico gait to IDLE. Center the sticks before choosing a gait and moving. The first direction device used after resume owns movement until the next pause; devices are not summed.

For the session diagram, terminal controls and the difference between IDLE, pause and STOP, see [Switching modes](mode_switching.md). Keyboard movement controls are listed in [Planner controls](planner.md#controls).

Turning uses the same mapping and filtering as the standalone Planner Unitree right stick, with the same gain while stationary or translating. The v52 MotionBricks turn reference is capped at 0.8 rad/s; 0.3/0.5 m/s are translation presets, not angular speeds. Center the left stick for in-place turning. Centering the right stick retains the short Unitree filter decay; pause/input loss clears commands.

Pico translation uses the Unitree axis filter and eight direction bins, with hysteresis at direction boundaries. Commands ramp at 1 m/s² and publish every 200 ms. A direction change greater than 60° brakes along the previous direction to zero, holds for at least 200 ms, then starts toward the latest stick intent. Braking the command from 0.5 m/s takes about 0.5 s; this does not establish measured robot braking performance. Centering the stick also decelerates. IDLE, pause, STOP, input loss and mode changes clear the transition immediately. This translation shaping applies only to Pico; keyboard and Unitree translation retain their existing behavior.

`[Pico planner input]` logs the server-accepted, deadzoned axes, gait, output speed/direction/facing and transition phase (`move`, `brake`, `settle`, `neutral`) approximately every 200 ms. `t_ms` is local monotonic time in milliseconds, not wall-clock time. `[Hybrid planner]` logs enable/disable and input loss.
