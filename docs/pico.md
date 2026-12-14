# Pico teleoperation

[English](pico.md) · [中文](pico.zh.md) · [Documentation](index.md)

<figure id="single-take-teleoperation-demo" class="teleop-demo">
  <video controls playsinline preload="none" width="400" height="226"
         aria-label="Single-take Pico teleoperation demo"
         poster="https://archonrobotics.github.io/Anchor1/teleop-pico-input-preview.gif"
         src="https://archonrobotics.github.io/Anchor1/teleop-pico-input-full.mp4"></video>
  <figcaption><a href="https://archonrobotics.github.io/Anchor1/teleop-pico-input-full.mp4">Single-take Pico teleoperation demo (0:55)</a></figcaption>
</figure>

Complete [installation](installation.md) and [resource download](resources.md), then try simulation before hardware deployment. Run commands from the repository root.

These controls apply to this repository's `anchor_1_release_v0_reference_teleop.sh` session. If using another UI, confirm that it invokes this entry point; sharing the headset receiver does not imply the same control bindings.

## Put on the five trackers

**We strongly recommend using all five trackers with Thigh enhancement mode enabled.** Anchor 1 is designed to follow your lower-body movements closely. Using fewer trackers can reduce the accuracy of pose estimates and make teleoperation less precise.

This tutorial uses two thigh trackers, two ankle trackers and one waist tracker.

| Front | Back |
| --- | --- |
| ![Front](_static/teleoperation/pico-front.jpg) | ![Back](_static/teleoperation/pico-back.jpg) |

1. Fit the left and right thigh and ankle trackers on their corresponding sides. Match the height and orientation of each pair, and secure the straps.
2. Place the waist tracker at the center of the back, matching the software's waist-position setting.
3. Keep trackers clear of clothing and prevent them from rotating or slipping during movement. **Do not reposition trackers after calibration; recalibrate if their placement changes.**

| Thigh and ankle placement | Waist placement |
| --- | --- |
| ![Thigh and ankle placement](_static/teleoperation/pico-leg-trackers.png) | ![Waist placement](_static/teleoperation/pico-waist-tracker.png) |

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

## Body calibration in the headset

Complete this stage in the Pico software. It does not replace the Anchor operator calibration in the next section. Check body tracking first, then capture the Anchor profile.

### Settings before calibration

After putting on all five trackers, select **5 trackers (5 个追踪器)** and **Thigh enhancement mode (大腿增强模式)**. Set **Waist wearing position (腰部佩戴位置)** to **Directly behind (正后方)**. Confirm that the displayed tracker count and connection status match the physical setup. The screenshots show the tutorial's software version; labels may differ in your version.

| Five trackers and thigh enhancement | Waist position: directly behind |
| --- | --- |
| ![Five trackers and thigh enhancement](_static/teleoperation/pico-five-trackers.jpg) | ![Waist position: directly behind](_static/teleoperation/pico-waist-setting.jpg) |

### Follow the dynamic calibration prompts

Start dynamic calibration and follow the virtual character or on-screen instructions. Keep the body upright and the trackers unobstructed. The tutorial shows standing naturally, then looking down at the ankle trackers; follow the prompts in your installed software.

| Standing: software prompt | Standing: operator example |
| --- | --- |
| ![Standing: software prompt](_static/teleoperation/pico-stand-prompt.jpg) | ![Standing: operator example](_static/teleoperation/pico-stand.jpg) |

| Look at ankle trackers: software prompt | Look at ankle trackers: operator example |
| --- | --- |
| ![Look at ankle trackers: software prompt](_static/teleoperation/pico-look-down-prompt.jpg) | ![Look at ankle trackers: operator example](_static/teleoperation/pico-look-down.jpg) |

### Calibrate the floor

Check the Avatar after calibration. If it floats above or sinks into the floor, first check the floor height in the headset's safety boundary, then use the software's floor-adjustment function.

| Incorrect: above the floor | Incorrect: below the floor |
| --- | --- |
| ![Incorrect: above the floor](_static/teleoperation/pico-above-floor.jpg) | ![Incorrect: below the floor](_static/teleoperation/pico-below-floor.jpg) |

In the illustrated interface, choose **Manually reset floor (手动重置地面)**, follow the adjustment prompt and select **Next (下一步)**. **Repeat body calibration after adjusting the floor.** Confirm that the Avatar matches the operator and the feet are at the correct height before continuing with Anchor operator calibration and teleoperation.

| Manually reset the floor | Example floor-calibration pose |
| --- | --- |
| ![Manually reset the floor](_static/teleoperation/pico-reset-floor.jpg) | ![Example floor-calibration pose](_static/teleoperation/pico-floor-pose.jpg) |

![Normal Avatar after calibration](_static/teleoperation/pico-calibrated.jpg)

### Checks before teleoperation

1. **Tracking:** confirm that all trackers are connected, have sufficient battery charge, are calibrated and use the tracking mode required by the receiving software. If calibration status is displayed, check that it is valid.
2. **Placement:** check for loose straps, shifted trackers or clothing covering sensors. Recalibrate after any placement change.
3. **Motion mapping:** in a clear space, stand naturally and slowly make small knee bends, leg lifts and turns. Check that the Avatar's left/right sides and movement directions match the operator, with no obvious floating feet, floor penetration or persistent leg twisting.
4. **Robot state:** keep the robot in a safe state while checking mapping directions with small, slow movements before enabling robot motion.

### Tracking problems and stable posture

If the legs are misaligned or twisted, the Avatar moves differently from the operator, the body drifts or tracking suddenly deteriorates, **pause robot motion immediately**. Check tracker placement, connections and floor settings, then recalibrate. Confirm that the Avatar matches the operator and tracking is normal before recapturing the Anchor profile and restarting with the steps on this page. The images below show abnormal examples.

| Abnormal example 1 | Abnormal example 2 |
| --- | --- |
| ![Abnormal example 1](_static/teleoperation/pico-abnormal-1.jpg) | ![Abnormal example 2](_static/teleoperation/pico-abnormal-2.jpg) |

| Abnormal example 3 | Abnormal example 4 |
| --- | --- |
| ![Abnormal example 3](_static/teleoperation/pico-abnormal-3.jpg) | ![Abnormal example 4](_static/teleoperation/pico-abnormal-4.jpg) |

Keep the trackers fixed and unobstructed, and move smoothly within a range that lets you stand stably. Before deep squats, large turns or strides, check the mapping while the robot is not moving, then increase the motion range gradually. Pause immediately and check/recalibrate if the Avatar no longer matches the operator or tracking becomes limited or unavailable.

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

MuJoCo prepares standing automatically and releases virtual support. At `READY_FOR_HYBRID`, the robot holds `STANDING` with both inputs inactive. Release the buttons, then press **A+X** for Pico tracking or **left Menu** for Planner. **A+B+X+Y stops the session** at this point. Closing the viewer does not stop the session.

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

Hardware waits at `READY_FOR_STAND`. Release all buttons, then press **A+B+X+Y** (or **S** or **]** in the terminal) to stand. Release the buttons again. The robot holds its stance until you choose an input. Once it is steady, press **A+X** for Pico tracking or **left Menu** for Planner.

## Controller buttons and Planner movement

The same controls apply in simulation and on hardware. From the initial stance, the terminal equivalents of **A+X** and **left Menu** are **M** and **Enter**.

**A/B are on the right controller; X/Y are on the left. Menu means the left Menu button.**

| Control | Phase / action |
| --- | --- |
| A+B+X+Y before policy startup | Prepare standing and wait for an input choice |
| A+B+X+Y after policy startup, including pause | STOP with damping shutdown; rerun the launcher to restart |
| A+X | Start Pico tracking from the initial stance, then switch between tracking and Planner |
| Left Menu | Start Planner from the initial stance. During operation, press to pause or resume the selected mode. |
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

### Turning and changing direction

Center the left stick and move the right stick horizontally to turn in place. The right stick also steers while walking. The slow walk and walk settings change only the translation speed.

Pico maps the left stick to eight directions. When the requested direction changes by more than 60°, Planner ramps the current velocity command down to zero, waits at least 0.2 seconds, then accelerates in the latest direction. Centering the left stick also slows the command gradually. Selecting IDLE, pausing or switching modes clears any pending direction change.

The tracker fitting, headset calibration and troubleshooting illustrations are adapted from the *Pico Teleoperation Tutorial*. See the [image credits](_static/ASSET_CREDITS.txt).
