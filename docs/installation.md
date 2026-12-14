# Installation

[English](installation.md) · [中文](installation.zh.md) · [Documentation](index.md)

## Get the source

```bash
git clone https://github.com/ArchonRobotics/anchor.git
cd anchor
```

Run deployment commands from the cloned code repository. The default model is `anchor_1_release_v0`.

## Prepare resources

Install the [Policy, Planner and Assets](resources.md) on the target host. Choose the setup below for that host. The [dependency guide](dependencies.md) lists SDK sources, offline import and optional inputs.

## Linux x86_64 PC

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and a compatible NVIDIA driver. On Ubuntu 22.04, install the build tools and libraries, then build and check the runtime.

```bash
sudo apt-get install git curl ca-certificates python3 build-essential cmake pkg-config \
  libeigen3-dev libzmq3-dev cppzmq-dev libmsgpack-dev nlohmann-json3-dev \
  zlib1g-dev libgoogle-glog-dev libgflags-dev
bash scripts/setup.sh
./run.sh scripts/install_tensorrt_sdk.py
bash scripts/build_cpp.sh production
./run.sh scripts/verify_environment.py --backend tensorrt --output reports/environment_trt.json
```

For Pico, use `bash scripts/setup.sh --with-pico` and add `--with-pico` to the environment check. Install the [receiver](pico.md) separately.

The setup script restores the native dependencies, creates a Python 3.10 environment in `.venv` and runs CPU checks. The remaining commands install the PC TensorRT SDK, build the GPU controller and check inference. `./run.sh` selects the local interpreter. The first GPU check may compile engines.

## G1 onboard computer (Linux aarch64)

Use a compatible JetPack 6.2 installation with CUDA 12.6 and matching TensorRT 10.3 or 10.7 headers and libraries. Check the installed system first. If imaging is necessary, back up your data and verify the target drive before following the [platform guide](https://nvlabs.github.io/GR00T-WholeBodyControl/references/jetpack6.html). Writing an image erases the target drive.

Install the system build packages above, `python3.10-venv` and `python3.10-dev`. The onboard installer also requires a local [ARM wheelhouse](dependencies.md) with checksums. Run the following commands on the onboard computer for replay, Planner or PN-Link.

```bash
python3 scripts/prepare_dependencies.py
bash scripts/setup_robot.sh --check --without-pico
export ONBOARD_WHEELHOUSE=/path/to/arm64-wheels
bash scripts/setup_robot.sh --without-pico
```

For Pico, install the ARM receiver first. Add `--with-pico` to `prepare_dependencies.py` and omit `--without-pico` from both onboard commands. The preflight checks system SDKs. The full installer builds the controller and validates inference without starting motor control.

```{warning}
Before operating the robot, clear the area and have a safety operator ready to trigger an emergency stop. Use this software at your own risk. The authors and contributors are not responsible for damage, injury or loss caused by its use or misuse.
```

## Prepare your input

The default simulation and offline replay use **MuJoCo**, included in the deployment environment. Follow [Quick start](quickstart.md) after the build; Isaac Sim and the collection environment are not required. For other inputs, prepare the corresponding resources below.

| Task | Additional preparation |
| --- | --- |
| Prepared offline replay | None beyond the deployment environment; no operator calibration |
| Planner | Planner archive and target engine acceptance; no operator calibration |
| PN-Link | [Noitom SDK](noitom_sdk.md), Axis Studio and [live calibration](pnl.md) |
| Pico | Platform-matching XRoboToolkit receiver and bindings, headset setup and [live calibration](pico.md) |

## Optional features

Install these only when you need the corresponding feature:

| Feature | When to use it | Additional preparation |
| --- | --- | --- |
| Isaac Sim | Run replay or teleoperation in the PhysX simulation backend | [Separate Isaac environment and assets](isaac_sim2sim.md) |
| Data collection | Save robot state, reference targets and policy inputs/outputs as LeRobot datasets | [Separate collection environment](data_collection.md) |

Neither is required for MuJoCo replay or normal hardware Planner/teleoperation.

Continue to [Quick start](quickstart.md). Before hardware use, complete [target validation](hardware.md) and the selected input guide. Environment installation and offline acceptance do not start a live control session.
