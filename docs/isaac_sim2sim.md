# Isaac Sim sim2sim

[English](isaac_sim2sim.md) · [中文](isaac_sim2sim.zh.md) · [Documentation](index.md)

Isaac Sim is an optional simulation backend. The default [quick start](quickstart.md) uses MuJoCo and does not require an Isaac Sim installation. MuJoCo and hardware instructions are grouped by input in [Offline replay](offline_replay.md), [Planner](planner.md), [PNL](pnl.md) and [Pico](pico.md).

This entry replays prepared 50 Hz H′ motion in Isaac Sim 5.1 / PhysX using the deployment package's `anchor_offline_policy` C++ inference, FK, observations, history and PD parameters. Model selection, reference/reconstructed feedback and global/relocate coordinates match MuJoCo. No training repository or network definitions are imported. Per-tick `scripts/sim2sim_isaac.sh` validation uses no DDS; production offline/Planner/teleop entries use local loopback DDS.

## anchor_1_release_v0 production shortcuts

Prepare a separate Isaac Python and BrainCo URDF/meshes following [environment and assets](#environment-and-assets), then install the controller environment and build production following [Installation](installation.md). Choose one entry from the repository root:

```bash
export ISAAC_SIM_PYTHON="$PWD/.venv_isaac/bin/python"
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
# Choose ONE launch command: reference (default), or reconstructed.
bash scripts/isaac_sim/anchor_1_release_v0_reference_offline.sh --motion-file data/offline/anchor_1_release_v0/04_squat/hprime.npz
bash scripts/isaac_sim/anchor_1_release_v0_reconstruct_offline.sh --motion-file data/offline/anchor_1_release_v0/04_squat/hprime.npz
```

`reference` computes feedback against the recorded targets; `reconstructed` uses targets reconstructed from the motion token. Both commands select the same model and retain the playback controls and frame setting. Stop the session before changing feedback. The corresponding Planner, PNL and Pico shortcuts use the same naming.

Alternatively pass `--isaac-python PATH --isaac-asset PATH`. A window opens by default; `--headless` disables it. Entries select anchor_1_release_v0, V7 and global; override coordinates with `--frame relocate`. Offline loads one H′ NPZ and automatically prepares standing: wait for `READY_FOR_OFFLINE`, press A to play or B to return to standing. To choose another motion, stop and relaunch with a different recording. Stop with Ctrl+C or `./run.sh scripts/teleop.py stop`; inspect with `./run.sh scripts/teleop.py status`. Replace `_offline.sh` with `_planner.sh` / `_teleop.sh` / `_pnl.sh` and omit motion selection to change input. Prepare the Planner resources and, for live input, current Pico/PNL calibration using the corresponding input guide.

These are current-model revalidation entries. Older-model Isaac results are not current-model passes; see [recorded acceptance scope](anchor_1_release_v0_validation.md).

## Live Pico wear testing

This standalone live entry reuses `teleop.py`, Pico calibration, the production C++ controller and A/B controls, with Isaac as simulator. Prepare XRoboToolkit and Pico calibration first. Run from the repository root:

```bash
# Rebuild after C++ changes; run setup_collection if collection is not installed.
bash scripts/build_cpp.sh production
bash scripts/setup_collection.sh

export ISAAC_SIM_PYTHON="$PWD/.venv_isaac/bin/python"
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
./run.sh scripts/teleop.py start --mode sim --simulator isaacsim \
  --frame relocate --error-source reference \
  --lerobot-output data/demos/pico_isaac_take_001 --task "Live Pico motion tracking"
```

This explicitly uses `--error-source reference`, computing feedback against calibrated Pico targets. Replace it with `--error-source reconstructed` for reconstructed targets; calibration and controls stay the same.

The default is windowed; add `--headless` for no display. The environment variables can be replaced by `--isaac-python` and `--isaac-asset`. DDS is fixed to `lo` / domain 0; this entry rejects `--mode real` and robot interfaces. Run one local simulation/controller session at a time.

Wait for `READY_FOR_A`. The launcher validates the model, prepares policy standing, removes virtual root support, checks at least two seconds of unsupported standing, connects Pico and waits for the optional collector to receive controller configuration. Release A/B, then right-hand **A** starts tracking and **B** returns to policy standing; resuming needs a new A press. Stop with Ctrl+C or use another terminal:

```bash
./run.sh scripts/teleop.py status
./run.sh scripts/teleop.py stop
```

Omit `--lerobot-output` and `--task` if not collecting; `--episode-seconds` defaults to 60. Live collection uses `record_pico.py` and `anchor_pico_collection_v1`, currently requiring a feedback diagnostic contract. Legacy models can run live simulation but use the offline export below. Preparation/pause hold frames are excluded by default, and missing Pico frames are not synthesized. The collector records valid same-tick data and saves the current episode on exit. Check `passed`, row counts and discard reasons in `meta/collection_report.json`.

Each 5 ms Isaac substep applies the latest DDS command as `tau_ff + kp*(q_target-q) + kd*(dq_target-dq)`, clipped to motor limits. Commands older than 250 ms trigger damping. Global uses the actual simulated pelvis world position without optical mocap; relocate matches the hardware default. Collection identifies its source as `isaacsim_dds_bridge`: IMU acceleration is the 5 ms difference of PhysX link-origin velocity, converted to local proper acceleration by `Rᵀ(a−g)`; torque is the last-substep PD command. Hardware fault codes are not simulated. These are not real sensor readings.

Session logs are under `reports/teleop_*/`: `simulation.log`, `controller.log`, `pico.log` and optional `collection.log`. On exit, `isaac_runtime/live_receipt.json` records assets, rates and cleanup. Nominal physics is 200 Hz; rendering/load affect wall-clock rate, so inspect receipts. Live camera capture is not implemented.

Validate live Isaac/Pico wear and collection independently for the current model; older-model wear results do not establish this scope.

## Environment and assets

Keep deployment Python separate from Isaac Sim Python. They communicate through local subprocesses, avoiding Python/ONNX Runtime/CUDA library conflicts. Example environment:

```bash
export ISAAC_SIM_PYTHON="$PWD/.venv_isaac/bin/python"
"$ISAAC_SIM_PYTHON" -c 'import importlib.metadata; print(importlib.metadata.version("isaacsim"))'
# 5.1.0.0
```

You may instead point to `python.sh` in a separate Isaac Sim 5.1 installation. Complete NVIDIA license acceptance yourself in an interactive terminal; the launcher does not accept it automatically. Window/RTX initialization needs working NVIDIA Vulkan graphics drivers; `--backend cpu` selects policy inference only.

Assets must match Anchor G1 BrainCo joint layout and physical parameters. The default converts URDF to USD; a fixed USD is not distributed with source:

```bash
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
```

Keep `robot_description/meshes/g1` and `robot_description/meshes/g1_brainco` together. `package://robot_description/...` resolves from URDF ancestors. Conversion writes only inside the output directory, preserving source URDF/meshes. Local validation assets use the ignored `artifacts/isaac` directory:

```bash
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
```

Expected URDF SHA256: `bd009a59d0ac5f6afd283920e75d19400a68816e20253c2309f603432fb7c8fc`, identifying the G1 BrainCo asset used by this deployment. Assets and external models are not committed with source.

You can pass a converted `.usd/.usda/.usdc` with `--isaac-asset /absolute/path/robot.usd`. It must use meters, Z-up, a floating pelvis, exactly 29 named body joints and accessible referenced assets. When reusing conversion output, retain `isaac_robot.usd` and its `configuration/` directory. Receipts record dependency inventories and hashes.

## Run offline validation

Run from the repository root with a new output directory each time. Default is headless; `--viewer` opens Isaac. Replace `data/offline/anchor_1_release_v0/04_squat/hprime.npz` with another prepared H′ file if needed.

```bash
# Current model: global + reference
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --checkpoint policy/anchor_1_release_v0 --obs-architecture feedback \
  --error-source reference --frame global --seconds 10 \
  --output reports/isaac_release_global_reference

# Same model: relocate + reference, using a separate output directory.
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --checkpoint policy/anchor_1_release_v0 --error-source reference \
  --frame relocate --seconds 10 --viewer \
  --output reports/isaac_release_relocate_reference
```

Use `--isaac-python PATH --isaac-asset PATH` instead of the environment variables if preferred. This script is equivalent to `./run.sh scripts/sim2sim.py ... --simulator isaacsim`; the general default physics backend remains MuJoCo. See [configuration options](configuration.md). `--backend tensorrt` reuses production C++ inference and requires its build and model acceptance first.

The numerical replay examples above select `reference`. To use reconstructed feedback, replace `--error-source reference` with `--error-source reconstructed` and use a new output directory. The same option applies to the replay-and-collection command below.

## Export to LeRobot

Isaac and MuJoCo offline replay can directly export local **LeRobot v2.1** numerical datasets for legacy 994D and feedback 1319D models. The pinned official writer/reader runs in the separate collection environment; do not install LeRobot/Torch into Isaac or deployment Python.

```bash
# Run once if the collection environment is not installed.
bash scripts/setup_collection.sh

# Run physics replay, numerical acceptance, LeRobot export and official-reader validation.
# Use ISAAC_SIM_PYTHON / ISAAC_G1_ASSET as configured above.
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --backend tensorrt --frame global --error-source reference --seconds 10 \
  --output reports/isaac_record_001 \
  --lerobot-output data/demos/isaac_record_001 \
  --task "Reference motion tracking" --episode-seconds 60
```

Legacy models use the same collection arguments with `--checkpoint ... --obs-architecture legacy` and no `--error-source`. CPU inference is the default; `--backend tensorrt` selects production inference.

| Argument | Meaning |
| --- | --- |
| `--lerobot-output PATH` | New dataset directory; no overwrite or resume |
| `--task TEXT` | Required episode task description |
| `--episode-seconds N` | At most `round(N×50)` rows per episode; default 60 s, minimum 0.02 s |
| `--include-settle` | Include preparation explicitly; default exports motion only, with preparation ticks separately marked |

Export starts only after complete simulation, normal exit and numerical acceptance. Simulation writes `acceptance.json`; export writes `collection_export.json`. Both must have `passed=true`. Export failure makes the command return nonzero but preserves simulation receipts/traces. After fixing the collection environment, retry export separately:

```bash
./run_collection.sh scripts/export_sim2sim.py reports/isaac_record_001 \
  --output data/demos/isaac_record_retry \
  --task "Reference motion tracking" --episode-seconds 60
```

Standalone export accepts only current `anchor_sim2sim_trace_v2`: actual `q_target`, previous-substep PD torque at state sampling, integer simulation time and control-tick indices, with SHA256 binding trace and receipt. Older traces missing these fields require replay; do not guess targets or synthesize state.

This is offline numerical collection; live Pico uses the entry above. Dataset schema is `anchor_sim2sim_collection_v1`, distinct from `anchor_pico_collection_v1`. Each architecture records its actual decoder width; feedback diagnostics exist only when supplied by the model. `action` is the **64D motion token**, not 29D motor targets. Unmeasured IMU acceleration, torso sensors, hardware fault codes and camera images are not fabricated.

Main numerical columns follow. Full dtypes, shapes and joint names are in dataset `meta/info.json`:

| Column | Content |
| --- | --- |
| `action`, `action.motion_token` | Actual 64D token used in this inference, float32 |
| `observation.state`, `observation.velocity` | Pre-inference 29 joints in hardware order: rad, rad/s |
| `observation.root_position`, `observation.root_quaternion` | World pelvis position in meters and WXYZ orientation |
| `observation.root_linear_velocity`, `observation.root_angular_velocity` | World linear velocity m/s; body angular velocity rad/s |
| `observation.applied_torque` | PD command torque Nm from the last substep before state sampling, not a sensor reading |
| `observation.raw_proprio`, `observation.sparse` | Actual 930D proprioceptive history and 324D sparse reference, float32 |
| `observation.policy.encoder_input`, `observation.policy.decoder_input` | Complete inputs; decoder width 994D or 1319D by model |
| `action.policy.raw_action`, `action.policy.clipped_action` | Current 29D output and clipped output in IsaacLab order |
| `action.policy.q_target` | Actual 29D hardware-order PD joint target in rad |
| `action.policy.last_substep_torque` | Command torque Nm on the last of this tick's four substeps |
| `observation.reference_positions`, `observation.robot_positions` | Current VR-5 targets/robot points flattened to 15D |
| `observation.collection.control_tick`, `source_frame`, `simulation_time_ns` | Same-prefix int64 control tick, source frame and simulation time ns |
| `observation.feedback_v1.*` | Actual reconstruction, selected-target and error diagnostics; absent for old models |

State, observations, token and targets in each row share one control tick. `source_frame=-1` marks preparation. Standard LeRobot `timestamp` starts at zero per episode and advances at 50 Hz; `observation.collection.simulation_time_ns` preserves full-run time, typically starting at 2 s after default preparation removal. Episode splitting does not reset robot/policy history. Tracking points use policy visualization coordinates: relocate uses pelvis origin and resets the reference anchor each tick. Do not directly subtract them from `root_position`, which always uses actual world coordinates.

`meta/data_collection.json` stores model, frame mode, assets and source receipt/trace hashes. `meta/collection_report.json` records official-reader column round-trips, episode boundaries, timing and statistics. Require `passed=true` there too. Read in the collection environment:

```bash
./run_collection.sh - <<'PY'
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
root = Path("data/demos/isaac_record_001")
dataset = LeRobotDataset("local/" + root.name, root=root,
                         download_videos=False, video_backend="pyav")
print(len(dataset), dataset.num_episodes, dataset[0]["action"].shape)
# Official v2.1 Torch transforms reduce float64 precision; inspect raw Arrow columns.
raw = dataset.hf_dataset.with_format(None)
print(raw[0]["observation.collection.simulation_time_ns"])
PY
```

## Behavior and acceptance

Policy runs at 50 Hz with four 5 ms PhysX substeps per tick. Each substep recomputes/clips deployment PD torque from measured state. Joint names map Isaac order to hardware order; WXYZ orientation and body angular velocity enter the same C++ interface. Isaac uses actual simulated root pose, so global needs no external optical localization.

Initial pelvis height 0.76 m, self-collision, rotor inertia, joint velocity limits and 8/4 solver iterations match Anchor's BrainCo configuration. Ground static/dynamic friction is 1, restitution is 0 and random disturbances are disabled. Deployment uses explicit PD while training uses implicit actuators. PhysX and MuJoCo also solve contacts differently, so trajectories need not match pointwise. This is single-robot CPU PhysX, not a full reproduction of training.

Outputs include:

- `acceptance.json`: actual model, source/frame, Isaac version, asset/dependency hashes, joint mapping, physics/inference rates, numerical comparison, completed ticks and timing.
- `trace.npz`: actual qpos/qvel, token64, actions, observations, torques and feedback diagnostics.
- `controller.log`, `isaac.log`: full C++/Isaac logs; initialization prints an English wait message every ten seconds.

`passed=true` requires complete replay, finite state, enabled runtime thresholds, C++/Python ORT error ≤ `1e-4`, and normal cleanup. Early window closure, physics pause, worker disconnect or timeout fails. General replay disables pelvis-height fall threshold by default; a program pass is not proof all motions are stable. Inspect tracking error and posture. Fixed simulation steps do not imply wall-clock real-time performance; inspect receipt `timing`.

`--collection-stream` is the older MuJoCo IMU/feedback JSONL interface. Isaac collection uses `--lerobot-output` or `export_sim2sim.py`. Live PICO→Isaac uses `teleop.py`; camera capture is not implemented. `--viewer-quality` affects only MuJoCo viewing.





## Vulkan startup failures

For `Failed to create any GPU devices`, check that the NVIDIA Vulkan ICD can load `libGLX_nvidia.so.0` and matching dependencies. A working `nvidia-smi` does not prove Vulkan works. A previous driver installation with `--no-opengl-files` omitted Vulkan/RTX graphics libraries; GPU selection or `VK_ICD_FILENAMES` cannot supply missing libraries. Install full graphics components matching the loaded kernel driver; do not mix versions.

Use packages matching the current machine; do not reuse an old host's fixed-version repair paths.

References: [NVIDIA 580.82.09 components](https://download.nvidia.com/XFree86/Linux-x86_64/580.82.09/README/installedcomponents.html), [Omniverse Linux troubleshooting](https://docs.omniverse.nvidia.com/dev-guide/latest/linux-troubleshooting.html), [Isaac Sim 5.1 URDF import](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/importer_exporter/import_urdf.html).
