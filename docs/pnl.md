# Noitom PN-Link teleoperation

[English](pnl.md) · [中文](pnl.zh.md) · [Documentation](index.md)

<figure id="single-take-teleoperation-demo" class="teleop-demo">
  <video controls playsinline preload="none" width="400" height="226"
         aria-label="Single-take Noitom PN-Link teleoperation demo"
         poster="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-preview.gif"
         src="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-full.mp4"></video>
  <figcaption><a href="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-full.mp4">Single-take Noitom PN-Link teleoperation demo (1:56)</a></figcaption>
</figure>

Complete [installation](installation.md) and [resource download](resources.md), then try simulation before hardware deployment. Run commands from the repository root.

Install the separate [Noitom SDK](noitom_sdk.md). PN-Link uses terminal controls and does not require Pico controllers.

## Put on PN-Link

Check sensor placement against the front, side and back views before starting Axis Studio calibration.

| Front | Side | Back |
| --- | --- | --- |
| ![Front](_static/teleoperation/pn-link-front.jpg) | ![Side](_static/teleoperation/pn-link-side.jpg) | ![Back](_static/teleoperation/pn-link-back.jpg) |

1. With the arms extended, align the sensors on the back of the hand, wrist and upper arm in a straight, level line. When standing naturally, these sensors and the outer-thigh sensor should lie in the same vertical plane.
2. Align the back and waist sensors vertically.
3. Place the shin sensors slightly toward the inside of each leg, at equal heights when standing naturally.

**Do not change sensor placement casually. Misalignment affects calibration and teleoperation; recalibrate after a sensor moves.**

| Arm, back and waist alignment | Shin sensor placement |
| --- | --- |
| ![Arm, back and waist alignment](_static/teleoperation/pn-link-arm-alignment.png) | ![Shin sensor placement](_static/teleoperation/pn-link-shins.png) |

## Axis Studio BVH broadcast settings

In Axis Studio, open **Settings → BVH Data Broadcast**, enable skeleton output and configure:

| Setting | Value |
| --- | --- |
| BVH rotation order | **ZXY** |
| Displacement | **Enabled** |
| Protocol | **UDP** |
| Local IP | The Axis Studio computer's network address that can reach the receiving host |
| Target IP | The host running PN-Link calibration and teleoperation: the simulation PC or the robot's controller host |
| Target port | **7012** |

Keep only the intended receiver in the target-address list for this session. Use the actual addresses on your network.

## Calibrate the current operator

Before each PN-Link teleoperation session, stop any existing session and calibrate the operator in Axis Studio. Check its Avatar before capturing the repository's operator calibration.

### Static and dynamic calibration in Axis Studio

Complete device calibration in Axis Studio before capturing the Anchor operator profile below.

1. **Static calibration:** stand naturally or sit as prompted by the software. Remain still until this stage finishes.
2. **Dynamic calibration:** follow the virtual character through the prompted movements. The table shows the tutorial sequence; follow the prompts in your installed software.

![Static calibration: standing or seated](_static/teleoperation/pn-link-static.jpg)

| Sequence and action | Example software prompt |
| --- | --- |
| 1. Join the hands in front of the waist (V-pose) | ![Join the hands in front of the waist (V-pose)](_static/teleoperation/pn-link-v-pose.jpg) |
| 2. Join the hands in front of the chest (B-pose) | ![Join the hands in front of the chest (B-pose)](_static/teleoperation/pn-link-b-pose.jpg) |
| 3. Make the prompted OK hand gesture (P-pose) | ![Make the prompted OK hand gesture (P-pose)](_static/teleoperation/pn-link-p-pose.jpg) |
| 4. Extend both arms horizontally (T-pose) | ![Extend both arms horizontally (T-pose)](_static/teleoperation/pn-link-t-pose.jpg) |
| 5. Stand naturally (A-pose) | ![Stand naturally (A-pose)](_static/teleoperation/pn-link-a-pose.jpg) |
| 6. Walk naturally 3–4 steps forward and backward | ![Walk naturally 3–4 steps forward and backward](_static/teleoperation/pn-link-walk.jpg) |

Keep the feet and legs facing forward while walking, without turning the toes inward or outward. Return to the starting position and wait for successful calibration before moving again. The calibrated Avatar should match the operator without body distortion.

![Normal Avatar posture after calibration](_static/teleoperation/pn-link-calibrated.jpg)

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

**If the Avatar develops twisted legs, upper-body drift or a floating body after calibration or during teleoperation, pause robot motion, check sensor placement and recalibrate. Confirm that the Avatar matches the operator, then recapture the Anchor operator profile before restarting.** The images below show abnormal examples.

| Abnormal example 1 | Abnormal example 2 |
| --- | --- |
| ![Abnormal example 1](_static/teleoperation/pn-link-abnormal-1.jpg) | ![Abnormal example 2](_static/teleoperation/pn-link-abnormal-2.jpg) |

| Abnormal example 3 | Abnormal example 4 |
| --- | --- |
| ![Abnormal example 3](_static/teleoperation/pn-link-abnormal-3.jpg) | ![Abnormal example 4](_static/teleoperation/pn-link-abnormal-4.jpg) |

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

**`reference` (default)** computes feedback against the calibrated, mapped PN-Link targets. **`reconstructed`** uses targets reconstructed from the motion token. Both use the same operator calibration and Axis Studio settings. To use reconstructed feedback, replace `_reference_` with `_reconstruct_` in the selected simulation or hardware script name. Stop the current session before changing feedback.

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

MuJoCo prepares standing automatically and releases virtual support. At `READY_FOR_HYBRID`, the robot holds `STANDING` with both inputs inactive. Press **M** for PN-Link tracking or **Enter** for Planner. Closing the viewer does not stop the session.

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

After the calibration and body input checks, the terminal shows `READY_FOR_STAND`. Press **S** or **]** to stand. The robot holds its stance until you choose an input. Once it is steady, press **M** to follow PN-Link or **Enter** to start Planner.

## Controls and mode switching

Use the launch terminal for controls in both simulation and hardware:

| Key | Action |
| --- | --- |
| **S / ]** at `READY_FOR_STAND` | Prepare standing on hardware; simulation prepares it automatically |
| **M** | Start PN-Link tracking from the initial stance, then switch between PN-Link and Planner |
| **O** | Pause and return to policy standing |
| **Enter** | Start Planner from the initial stance or resume the paused mode |
| **X / Ctrl+C** | Stop the session with damping shutdown |

Planner movement keys are listed in [Planner controls](planner.md#controls). For transitions and input readiness, see [Switching modes](mode_switching.md).

The suit fitting and Axis Studio calibration illustrations are adapted from the *Noitom Teleoperation Tutorial*. See the [image credits](_static/ASSET_CREDITS.txt).
