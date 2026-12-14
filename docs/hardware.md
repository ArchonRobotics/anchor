# Prepare a hardware session

[English](hardware.md) · [中文](hardware.zh.md) · [Documentation](index.md)

These steps apply to offline replay, Planner, PN-Link and Pico. First complete the simulation section of your input guide: [offline replay](offline_replay.md#simulation-deployment), [Planner](planner.md#simulation-deployment), [PN-Link](pnl.md#simulation-deployment) or [Pico](pico.md#simulation-deployment).

Normal hardware startup takes control and can move the robot before tracking begins. Arrange onsite support and emergency stop before launching. **`--validate-only` checks resources and inference without sending motor commands.**

## Complete installation and build

Complete [installation](installation.md) and [resource download](resources.md) on the host that will run the controller. If the deployment binary has not been built, run this from the repository root after installing the dependencies:

```bash
bash scripts/build_cpp.sh production
```

## Select the host and interface

Connect to the deployment host and enter the repository root. Replace `ROBOT_USER`, `ROBOT_HOST` and `/path/to/anchor` with your user, address and checkout path. Skip SSH if already on that host.

```bash
ssh ROBOT_USER@ROBOT_HOST
cd /path/to/anchor
ip -br link
```

For example, if you use the account `operator` on `robot.example.org` and cloned the repository into `~/code/anchor`, run `ssh operator@robot.example.org`, then `cd ~/code/anchor`.

Replace `ROBOT_IFACE` in the commands below with the interface connected to the robot's control network, for example `enP8p1s0`. Use `ip -br link` to check available names and confirm which interface is physically connected to that network. Use the interface name from your own host.

Use only one control session at a time. Stop any existing session using the stop entry from the checkout that started it.

## Check realtime scheduling permission

Run these checks as the user who will start the controller, in the same login session:

```bash
ulimit -r
chrt -f 10 true
```

`ulimit -r` shows the current realtime-priority limit. `chrt -f 10 true` checks whether that user can use the scheduling priority required by the hardware launcher; success exits without output and does not start robot control.

If it reports `Operation not permitted`, configure realtime scheduling permission for the deployment user, log in again and repeat the check before launching. **Passing offline validation does not establish realtime scheduling permission.**

## Offline validation without motor commands

**Choose one command for the input you intend to use.** These examples select `reference` feedback. For `reconstructed`, replace `_reference_` with `_reconstruct_` in the selected command. Use the same feedback source for validation and launch.

**Planner**

```bash
bash scripts/real/anchor_1_release_v0_reference_planner.sh ROBOT_IFACE --validate-only
```

**PN-Link**

```bash
bash scripts/real/anchor_1_release_v0_reference_pnl.sh ROBOT_IFACE --validate-only
```

**Pico**

```bash
bash scripts/real/anchor_1_release_v0_reference_teleop.sh ROBOT_IFACE --validate-only
```

**Offline replay — motion 07, Single-Knee Kneel**

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE --motion 07 --validate-only
```

Validation checks resources, model numerics, target engines and runtime configuration, then exits without a control session, live input or motor commands. The offline replay command checks the selected data without playing it.

**PN-Link/Pico operator calibration is not required for `--validate-only`.** Calibration and live body input are checked when starting the actual teleoperation session.

Run validation on each deployment host. The first TensorRT engine build can take time; later runs reuse matching caches. Wait for completion, and keep the printed logs and receipt paths if it fails.

## Start the selected input

After the checks pass, follow the hardware section of your input guide:

| Input | Before startup | Startup and controls |
| --- | --- | --- |
| Offline replay | No operator calibration for the supplied motion library | [Offline replay](offline_replay.md#hardware-deployment) |
| Planner | No operator calibration | [Planner](planner.md#hardware-deployment) |
| PN-Link | Calibrate the current operator before each session | [PN-Link](pnl.md#hardware-deployment) |
| Pico | Connect the receiver/headset and complete current operator calibration | [Pico](pico.md#hardware-deployment) |

Those guides cover standing preparation, starting input and stopping the session.
