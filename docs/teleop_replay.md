# Teleoperation collection and replay examples

[English](teleop_replay.md) · [中文](teleop_replay.zh.md) · [Documentation](index.md)

These examples implement two routes: **H′ input → LeRobot → re-encoding and simulation**, and **tokens with same-tick state → LeRobot → numerical Decoder replay**. Run commands from the source repository root after [deployment setup](installation.md), [resource installation](resources.md) and [collection setup](data_collection.md). Always choose new output directories.

| Route | Recorded representation | Replay behavior | Not included |
| --- | --- | --- | --- |
| H′ input | Calibrated five-point positions, WXYZ orientations, prepared timeline and provenance; one continuous clip per episode | Export each episode, start a fresh MuJoCo simulation, assemble observations and run Encoder and Decoder | Raw Pico skeletons, measured robot state, original device-time synchronization |
| Token reconstruction | token64, sparse324, raw930, source bit, same-tick proprioception and policy outputs | `--mode token` skips the Encoder and checks Decoder outputs using recorded state | A fresh token-driven physics rollout, hardware control or arbitrary minimal token datasets |

`reference/reconstructed` chooses feedback targets independently of whether the Encoder runs. The H′ route defaults to `reference` but also accepts `reconstructed`. Token replay requires data originally recorded with `reconstructed` feedback, so a change of mode cannot silently be compared against old outputs.

## Route 1: record H′ input and re-encode during replay

### Prepare one continuous Pico recording

Calibrate and map your OpenXR Pico numeric recording with the existing converter:

```bash
./run.sh scripts/prepare_pico.py /path/to/pico_body.npz \
  --output data/prepared/pico_take_001
```

Follow the input format in `prepare_pico.py`; renaming arbitrary device binary data to NPZ does not convert it. Skip this step for an already prepared H′ file with its preparation/calibration provenance JSON. Keep the generated `hprime.npz`, `preparation.json` and calibration configuration. Prepared H′ must not be scaled again.

### Write H′ to LeRobot

```bash
./run_collection.sh examples/lerobot_hprime.py record \
  data/prepared/pico_take_001/hprime.npz \
  --provenance data/prepared/pico_take_001/preparation.json \
  --frame global --task "Pico H-prime replay" \
  --output data/demos/hprime_take_001
```

This reuses `LocalDatasetWriter` with its own `anchor_hprime_collection_v1` schema, rather than claiming to be the robot policy-tick schema `anchor_pico_collection_v1`. Input NPZ files require `position[N,5,3]`, normalized WXYZ `quaternion[N,5,4]` and `fps=50`. Point order is pelvis, left hand, right hand, left foot, right foot.

| Field | Shape / dtype | Meaning |
| --- | --- | --- |
| `observation.hprime_position` | 15 / float32 | Five-point positions in metres, flattened point by point |
| `observation.hprime_quaternion` | 20 / float32 | Five WXYZ quaternions, flattened point by point |
| `observation.source_frame` | 1 / int64 | Zero-based frame within the source clip |
| `observation.source_time_ns` | 1 / int64 | Prepared timeline `source_frame × 20,000,000`, not device sampling time |

Positions retain the prepared H′ world-reference convention. `--frame` records the controller's later `global/relocate` alignment choice; recording does not transform targets. Metadata stores preparation provenance, its SHA and the source H′ SHA. If provenance declares `hprime_sha256`, it must match the input. This schema has no `action` field and does not invent tokens or robot state.

Multiple NPZ inputs are supported with the same number of `--provenance` JSON files in corresponding order. Each input becomes a separate episode. Split discontinuous source recordings into continuous clips first. This example accepts prepared 50 Hz trajectories; it does not infer device packet loss or provide live clock synchronization.

### Replay through the model and MuJoCo

```bash
./run.sh examples/replay_hprime.py data/demos/hprime_take_001 \
  --output reports/hprime_replay_001
```

The script validates and exports episodes with the official reader in the separate collection environment, then calls the existing `scripts/sim2sim.py`. Each episode gets fresh simulator state and action history. The existing H′ window assembly feeds the Encoder, and the Decoder controls the simulation. The default model is `policy/anchor_1_release_v0`; select another compatible bundle with `--model`, or choose reconstructed feedback with `--error-source reconstructed`. Alignment comes from dataset metadata `replay_frame`.

Check `passed` in the top-level `replay.json` and each `episode_XXXXXX/acceptance.json`. This is a **new closed-loop simulation**, not a promise to match a historical robot trajectory frame by frame. The H′ dataset contains no model action labels; sim2sim's numerical check compares C++ and Python ONNX implementations.

To export H′ without running inference:

```bash
./run_collection.sh examples/lerobot_hprime.py export data/demos/hprime_take_001 \
  --output reports/hprime_export_001
```

Export checks recording completion, fields/units/order, episode lengths, frame/time continuity and quaternion validity. Do not consume partial export files when `export.json` fails or is missing.

## Route 2: record tokens and replay reconstructed feedback

### Generate and record a simulated teleoperation stream

```bash
./run.sh scripts/sim2sim.py data/prepared/pico_take_001/hprime.npz \
  --error-source reconstructed --frame global \
  --output reports/token_source_001 \
  --collection-stream reports/token_source_001/collection_stream.jsonl

./run_collection.sh scripts/record_pico.py \
  --replay reports/token_source_001/collection_stream.jsonl \
  --output data/demos/token_take_001 --task "Pico token reconstruction"

./run_collection.sh scripts/verify_collection.py \
  --dataset data/demos/token_take_001 \
  --source-stream reports/token_source_001/collection_stream.jsonl \
  --report reports/token_collection_001.json
```

Collection reuses the full `record_pico.py` contract and segmentation checks. Both `action` and `action.motion_token` store the actual 64D token. For live collection, start the `_reconstruct_` controller from the [Pico guide](pico.md), then subscribe with `record_pico.py --host ... --port ...`. The MuJoCo stream above is not a real-robot recording.

### Skip the Encoder and replay only the Decoder

```bash
./run.sh examples/replay_lerobot.py data/demos/token_take_001 \
  --mode token --output reports/token_replay_001
```

`--mode token` creates no Encoder inference session and does not require that the saved sparse block reproduce the token. A complete matching model bundle and model/contract hashes are still required. The script uses saved token64, sparse324, raw930 and `reconstructed=0` as the 1319D input, comparing the 29D action, clipped action and all three feedback outputs with `atol=1e-4, rtol=0`. It retains the sparse slot rather than deleting it or assuming zeros are valid.

Results are in `replay.json` and `predictions.npz`; successful token replay reports `encoder_executed=false` and `physics_replayed=false`. It reuses recorded state independently for each tick without executing targets, advancing physics or starting hardware control. A token-only minimal dataset is insufficient. Externally generated tokens also need corresponding same-tick inputs and outputs for this consistency check.

The original behavior remains the default `--mode recorded`: it replays the Decoder and also runs the Encoder to check tokens. Both modes reject model identity, shape, nonfinite-value and duplicate-column mismatches. Do not manually change a `reference` recording's source bit to0 and compare against its original actions.

## Adapting these examples in your project

H′ `record()` is a reference entry from prepared files to a dataset. Live devices need calibrated target buffers, timestamps and segmentation rules. To save H′, tokens and proprioception together, add synchronized numeric extensions to the existing policy-tick recorder following the [API guide](integration.md). Keep the five-point H′ and full policy-tick schemas distinct.

Token `replay_observations()` is an independent-tick inference example without control side effects. A new token-driven closed-loop player must consume current robot state, update executed-action history and handle the control lifecycle. Repeatedly supplying recorded raw930 is not closed-loop control. These examples do not establish DDS, GPU or hardware acceptance.
