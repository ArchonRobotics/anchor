---
orphan: true
---

# PICO test: calibrate the skeleton before teleoperation

[English](pico_test.md) · [中文](pico_test.zh.md) · [Documentation](index.md)

> The release PNL/Pico shortcuts now use one-session mode switching. See the [mode-switching guide](mode_switching.md) for M / A+X, Menu and four-button controls. Legacy A/B controls below apply only to standalone `teleop` mode.



This procedure uses anchor_1_release_v0, reference feedback, V7, SMPL FK and SOMA v6. Live sim2sim and real deployment use the same native controller and PICO producer. `scripts/sim2sim.py` validates recorded motion; it does not accept a live headset. Start with simulation and complete target-machine dependency/numerical validation before hardware control.

If the headset cannot discover the host, follow [receiver startup and checks](pico.md#pico-receiver-service). Calibration also starts the receiver automatically; robot control is not required.

## Install on an x86 NVIDIA PC

Follow [Installation](installation.md), then [Pico receiver and calibration](pico.md). The standalone simulation experiment below uses its own A/B controls. For the release shortcuts with Planner switching, use [Pico teleoperation](pico.md).

## Calibrate before deployment

Complete headset tracking calibration for the current operator. With no managed session running, capture the deployment profile:

```bash
./run.sh scripts/teleop.py calibrate --scaler-config config/pico.json
```

Stand facing forward with arms relaxed. The default countdown and capture each last three seconds. The file must contain live calibration metadata, bone lengths/offsets and fingerprint. Recalibrate after changing the operator or headset calibration. The default fixed `smpl-fk` mode matches upstream; `--pico-skeleton raw` instead calibrates personal raw geometry. Teleop reads this mode from the profile. It never substitutes the bundled profile for a missing calibration.

## Start simulation and prepare the policy

```bash
./run.sh scripts/teleop.py start --mode sim --simulator mujoco \
  --frame relocate --pico-global raw --scaler-config config/pico.json \
  --error-source reference
# Another terminal, after the simulation state service starts:
__GLX_VENDOR_LIBRARY_NAME=nvidia ./run.sh scripts/view_sim.py --viewer-context egl
```

The supervisor first validates the profile and current live skeleton, then starts simulation/controller and prepares policy standing. Wait for `READY_FOR_A`, release A/B, and press A to track; B returns to standing. A is never queued while control is unavailable. Relocate defaults to upstream raw source translation; global defaults to kinematic floor placement. These source options are independent of the skeleton mode. The current model uses V7 `feedback_copy178_batch1_opt1_r1` consistently through target acceptance and controller startup. Use `--error-source reconstructed` to validate the other feedback source explicitly. For collection, append `--lerobot-output data/demos/pico_take_001 --task "Live Pico test"`. This is a procedure to run, not a claim of completed live-operator testing with this model.

Test no following before A, correct left/right and body direction, gentle arm/turn/squat motions, B while the operator continues moving, new A to resume, and tracking loss/recovery in simulation. Keep Pico/controller logs and `control.py status`. A body stall revokes authorization at about 300 ms; the controller's separate 500 ms timeout starts at its last valid pose.

```bash
./run.sh scripts/teleop.py stop
```

STOP performs damping shutdown, not a standing hold. Closing the viewer alone does not stop control. On hardware, controller takeover/default-angle PD can move the robot before A; maintain physical support and the hardware emergency stop.

### Viewer troubleshooting

If the window stutters with high CPU usage and the renderer reports `llvmpipe` / `swrast`, it is using software rendering. Add `--viewer-context egl` to select GLFW EGL before window creation; the default `native` preserves existing behavior. EGL alone does not guarantee GPU rendering: NVIDIA userspace graphics libraries must match the loaded kernel driver version shown by `nvidia-smi`. No additional library path is needed when matching libraries are installed system-wide. For separately prepared local libraries, set paths only for this simulation process:

```bash
# 580.82.09 is an example for this PC; use a prepared directory matching your driver.
graphics_dir="$PWD/.deps/nvidia-graphics-580.82.09"
LD_LIBRARY_PATH="$graphics_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
__EGL_VENDOR_LIBRARY_FILENAMES="$graphics_dir/10_nvidia.json" \
./run.sh deploy/scripts/run_sim_loop.py --viewer-context egl \
  --interface sim --mujoco-robot-model brainco --show-sparse-markers
```

The manifest's `ICD.library_path` must point to `libEGL_nvidia.so.0` inside that directory. This machine-specific graphics directory is excluded from the public package. These environment variables affect only the launched process and do not install or modify system drivers. Verify the actual OpenGL renderer or loaded libraries to confirm NVIDIA GPU rendering.
