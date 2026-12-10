# Validation groups

[English](validation.md) · [中文](validation.zh.md) · [Documentation](index.md)

Run all commands from the source/installation root. Report each group separately: source tests do not establish model, GPU, simulation or hardware acceptance.


## Recorded scope

Current-model records cover native CPU numerics, target TensorRT numerics and CUDA Graph lifecycle, and single-motion MuJoCo closed loops in global/relocate. Formal hardware entries have also passed validation-only checks without motor commands. These establish their stated scope, not acceptance of every motion, live operator or physical walking scenario.

Run the relevant groups independently on your target and retain model, source, runtime and receipt identities. Detailed historical receipts remain in repository maintainer records rather than the normal operating guide.

## Source-only gate (no weights, SDK or GPU)

```bash
uv venv --python 3.10 .venv_source
uv pip install --python .venv_source/bin/python -r requirements-source.txt
.venv_source/bin/python scripts/check_source.py
```

This covers source boundaries, source/configuration scanning, Python/Bash syntax, optional Noitom dependencies, unknown-contract rejection, start/stop/orphan sessions, offline comparison/replay, Planner preparation and C++ CPU fake tests. It needs C++20 and local sockets, but does not start robot control. Any unittest skip fails the gate. CI packages the source, extracts into a fresh directory without Git history and repeats checks to expose hidden local dependencies.

## CPU, model and simulation unit tests

Restore resources and create the PC `.venv` following the README first:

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

Unknown contracts must be rejected before inference. Fixture tokens must be bit-exact; action/diagnostics use `atol=1e-4, rtol=0`. XML, resource SHAs, input/output widths and ONNX metadata must pass. Do not regenerate fixtures to erase failures.

## Production C++ / TensorRT

```bash
bash scripts/build_cpp.sh production -DBUILD_TESTS=ON
ctest --test-dir deploy/build-production --output-on-failure
./run.sh deploy/scripts/validate_feedback_engine.py \
  --config policy/anchor_1_release_v0/observation_config.yaml --checkpoint policy/anchor_1_release_v0 \
  --encoder-backend tensorrt --feedback-decoder-recipe feedback_copy178_batch1_opt1_r1 \
  --output-dir reports/target_trt
```

This explicitly selects V7 for the current model; old-model V5 results are not a substitute. See [recorded scope](#recorded-scope).

Optional canonical builds also require the full CUDA 12 compiler and cuBLASLt headers; the minimal SDK includes ordinary TensorRT runtime requirements only. Set `CUDAToolkit_ROOT`, `CMAKE_CUDA_COMPILER` and `ANCHOR_CUBLASLT_INCLUDE_DIR` using the target toolchain, then build with `-DANCHOR_ENABLE_CANONICAL_ENCODER=ON`. Canonical requires cuBLASLt 12.8.3; set `ANCHOR_CUBLASLT_LIBRARY=/path/to/libcublasLt.so.12` if needed. Run separate acceptance with backend `canonical`. Acceptance covers cold build, serialized cache reload, both feedback sources, Graph on/off/fallback/reinitialize and native fixtures. Confirm canonical is actually active in logs; a build flag alone is not evidence. Use `-DENABLE_ASAN=ON` only for diagnostic builds.

## Closed-loop simulation and collection

The numerical replay command reads prepared H′ recordings without live teleoperation input. For interactive motion selection and switching, use [Offline replay](offline_replay.md#simulation-deployment). With the supplied motion library installed:

```bash
./run.sh scripts/sim2sim.py data/offline/anchor_1_release_v0/04_squat/hprime.npz --error-source reference --frame relocate --seconds 10 --output reports/mujoco_case
# Set ISAAC_SIM_PYTHON / ISAAC_G1_ASSET before running Isaac.
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz --seconds 10 --output reports/isaac_case
./run_collection.sh scripts/verify_collection.py
./run_collection.sh -m unittest discover -s tests -p test_collection_cli.py -v
./run_collection.sh -m unittest discover -s tests -p test_sim_dataset.py -v
./run_collection.sh -m unittest discover -s tests -p test_hprime_dataset.py -v
./run.sh -m unittest discover -s tests -p test_token_replay.py -v
```

The MuJoCo command explicitly uses `reference` feedback and `relocate` coordinates. To test token-reconstructed feedback, use `--error-source reconstructed` and a new output directory. Keep output directories separate for each run.

General replay does not use pelvis height as a fall threshold, allowing floor motions and cartwheels; it still checks nonfinite values, physics warnings and tracking error. Standing preparation and Planner walking retain their separate height/tilt criteria. Missing SDK/model/GPU/Isaac/LeRobot dependencies mean a group was not run, not passed. [Hardware and live-wear operation](hardware.md) requires an onsite operator; keep it separate from offline acceptance.
