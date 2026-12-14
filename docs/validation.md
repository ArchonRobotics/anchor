# Validation

[English](validation.md) · [中文](validation.zh.md) · [Documentation](index.md)

## What the checks cover

Run each group from the repository root. Record the source revision, model, platform, runtime and result for each group. Mark a group as untested if its prerequisites are missing.

Source checks cover the code and its packaging. CPU and TensorRT checks compare outputs against fixed numerical fixtures. A closed-loop simulation tests the selected motion, feedback mode and coordinate frame. Hardware validation with `--validate-only` sends no motor commands. Any assessment of physical stability requires a separate, supervised [hardware session](hardware.md).

## Source checks

Use a C++20 compiler and allow local socket connections. This group requires no model weights, vendor SDK or GPU.

```bash
uv venv --python 3.10 .venv_source
uv pip install --python .venv_source/bin/python -r requirements-source.txt
.venv_source/bin/python scripts/check_source.py
```

The checks cover the source inventory, syntax, optional dependencies, model interfaces, session management, offline replay, Planner preparation and C++ tests with simulated inputs. Skipped tests fail this check.

## CPU and model checks

Complete [Installation](installation.md) and [Download Resources](resources.md) first. Use the deployment environment for the following checks.

```bash
bash scripts/build_cpp.sh cpu
./run.sh scripts/verify_native_cpu.py --output reports/native_cpu.json
./run.sh examples/offline_inference.py
./run.sh -m unittest discover -s deploy/scripts -p test_public_metadata.py -v
./run.sh -m unittest discover -s deploy/tests -v
./run.sh -m unittest discover -s tests -p test_robot_setup.py -v
./run.sh -m unittest discover -s tests -p test_teleop.py -v
./run.sh -m unittest discover -s tests -p test_motion_replay.py -v
./run.sh -m unittest discover -s tests -p test_xml_metadata.py -v
./run.sh -m unittest discover -s tests -p test_sim2sim.py -v
./run.sh -m unittest discover -s tests -p test_isaac_bridge.py -v
./run.sh -m unittest discover -s tests -p test_remote_sim_view.py -v
```

The encoder tokens must match the fixture bit for bit. Actions and diagnostics use `atol=1e-4` and `rtol=0`. If a check fails, verify the configuration, FK file, model hashes and ONNX metadata before changing any fixture.

## TensorRT on the target machine

```bash
bash scripts/build_cpp.sh production -DBUILD_TESTS=ON
ctest --test-dir deploy/build-production --output-on-failure
./run.sh deploy/scripts/validate_feedback_engine.py \
  --config policy/anchor_1_release_v0/observation_config.yaml --checkpoint policy/anchor_1_release_v0 \
  --encoder-backend tensorrt --feedback-decoder-recipe feedback_copy178_batch1_opt1_r1 \
  --output-dir reports/target_trt
```

Check the receipt for both feedback sources, engine build and cache reload, CUDA Graph replay, fallback and reinitialization. Repeat the check after changing the model, runtime or engine recipe.

## Closed-loop simulation

Run the bundled squat motion in MuJoCo using `reference` feedback and `relocate` coordinates.

```bash
./run.sh scripts/sim2sim.py data/offline/anchor_1_release_v0/04_squat/hprime.npz --error-source reference --frame relocate --seconds 10 --output reports/mujoco_case
```

For reconstructed feedback, select `--error-source reconstructed` and a new output directory. For interactive motion selection, see [Offline replay](offline_replay.md). To test Isaac Sim separately, follow [Isaac Sim setup](isaac_sim2sim.md) and set `ISAAC_SIM_PYTHON` and `ISAAC_G1_ASSET` first.

```bash
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz --seconds 10 --output reports/isaac_case
```

## Optional collection tests

Complete [Data collection setup](data_collection.md) before running the collection and replay tests.

```bash
./run_collection.sh scripts/verify_collection.py
./run_collection.sh -m unittest discover -s tests -p test_collection_cli.py -v
./run_collection.sh -m unittest discover -s tests -p test_sim_dataset.py -v
./run_collection.sh -m unittest discover -s tests -p test_hprime_dataset.py -v
./run.sh -m unittest discover -s tests -p test_token_replay.py -v
```
