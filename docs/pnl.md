# PNL teleoperation

[English](pnl.md) · [中文](pnl.zh.md) · [Documentation](index.md)

Complete [installation](installation.md) and [resource download](resources.md), then try simulation before hardware deployment. Run commands from the repository root.

Install the separate [Noitom SDK](noitom_sdk.md). PNL uses terminal controls and does not require Pico controllers.

## Axis Studio BVH broadcast settings

In Axis Studio, open **Settings → BVH Data Broadcast**, enable skeleton output and configure:

| Setting | Value |
| --- | --- |
| BVH rotation order | **ZXY** |
| Displacement | **Enabled** |
| Protocol | **UDP** |
| Local IP | The Axis Studio computer's network address that can reach the receiving host |
| Target IP | The host running PNL calibration and teleoperation: the simulation PC or the robot's controller host |
| Target port | **7012** |

Keep only the intended receiver in the target-address list for this session. Use the actual addresses on your network.

## Calibrate the current operator

Before each PNL teleoperation session, stop any existing session and calibrate the operator in Axis Studio. Check its Avatar before capturing the repository's operator calibration.

### Required Avatar checks

| Check | What to look for |
| --- | --- |
| Toe direction | With the operator's toes pointing forward, the Avatar's toes should also point forward, without turning inward or outward. |
| Upper- and lower-body alignment | With the operator standing upright and facing forward, the Avatar's upper and lower body should both face the same forward direction. |
| Thigh and shin alignment | With the operator standing naturally and toes pointing forward, the Avatar's thighs and shins should not twist inward or outward. |

### Common calibration problems

| Symptom | Check and adjustment |
| --- | --- |
| Unstable single-knee kneeling | Have the operator kneel on one knee and check the Avatar's lower-body bone lengths. Adjust them if the grounded knee or foot floats above the floor. |
| Unable to reach the floor when bending | Check whether the Avatar can reach the floor when the operator does. If it cannot, adjust the bone lengths in Axis Studio. |
| Sliding feet or stumbling while walking | Check the Avatar for drift or distorted walking motion. |

### Stable posture for manipulation

If task motions tend to cause unwanted forward steps, stumbling or forward tipping, keep the lower body in a stable stance:

- Stand with the feet slightly apart, knees slightly bent and hips shifted back a little.
- Slow down upper-body motions that cause larger disturbances, such as suddenly raising both hands or reaching forward.

### Capture operator calibration

Once the Avatar checks pass, stand naturally and run the three-second capture below. Use the same operator, UDP port and `Maya` facing convention for calibration and startup. `ZXY` above is the BVH rotation order; it does not replace the `--facing-direction Maya` argument.

```bash
./run.sh scripts/teleop.py calibrate --teleop-source pnl \
  --udp-port 7012 --facing-direction Maya --duration 3
```

Calibration does not start the controller. Each calibration overwrites `config/pnl.json`, which the launch commands below read by default.

## Choose the feedback source

**`reference` (default)** computes feedback against the calibrated, mapped PNL targets. **`reconstructed`** uses targets reconstructed from the motion token. Both use the same operator calibration and Axis Studio settings. To use reconstructed feedback, replace `_reference_` with `_reconstruct_` in the selected simulation or hardware script name. Stop the current session before changing feedback.

## Simulation deployment

After calibration, start MuJoCo without a robot network-interface argument:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_pnl.sh \
  --frame relocate --udp-port 7012 --facing-direction Maya
```

This example uses `relocate`, matching hardware coordinates. The same entry also supports `--frame global`; see [Coordinates and calibration](coordinates.md).

Open the viewer in another terminal:

```bash
./run.sh scripts/view_sim.py
```

Simulation automatically prepares policy standing and releases virtual support. At `READY_FOR_HYBRID`, the selected mode is Planner IDLE. Press **M** in the launch terminal to start PNL tracking; press **M** again to return to Planner. Closing the viewer does not stop the session.

## Hardware deployment

Complete [hardware preparation](hardware.md). `ROBOT_IFACE` is the network interface connecting the controller host to the robot's control network, for example `enP8p1s0`; use the name for your actual connection.

Validate without starting control:

```bash
bash scripts/real/anchor_1_release_v0_reference_pnl.sh ROBOT_IFACE \
  --udp-port 7012 --facing-direction Maya --validate-only
```

Then start the session:

```bash
bash scripts/real/anchor_1_release_v0_reference_pnl.sh ROBOT_IFACE \
  --udp-port 7012 --facing-direction Maya
```

To select `reconstructed`, use this instead:

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_pnl.sh ROBOT_IFACE \
  --udp-port 7012 --facing-direction Maya
```

Keep the same port and facing convention used during calibration. Use the matching feedback entry for validation and startup. Switching to Planner within the session retains the selected feedback source.

The launcher checks calibration and body input, then waits at `READY_FOR_STAND`. Press **S / ]** to prepare policy standing and enter Planner IDLE. After confirming standing, press **M** to switch to PNL tracking. Unlike simulation, hardware waits for this explicit standing request; Enter cannot skip preparation.

## Controls and mode switching

Use the launch terminal for controls in both simulation and hardware:

| Key | Action |
| --- | --- |
| **S / ]** at `READY_FOR_STAND` | Prepare standing on hardware; simulation prepares it automatically |
| **M** | Switch PNL tracking ↔ Planner |
| **O** | Pause and return to policy standing |
| **Enter** | Resume the selected mode |
| **X / Ctrl+C** | Stop the session with damping shutdown |

Planner movement keys are listed in [Planner controls](planner.md#controls). For transitions and input readiness, see [Switching modes](mode_switching.md).
