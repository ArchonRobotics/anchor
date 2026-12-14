# Model inputs and outputs

[English](deploy_models.md) · [中文](deploy_models.zh.md) · [Documentation](index.md)

This page describes the external ONNX interface of **`anchor_1_release_v0`**. The model package lives in `policy/anchor_1_release_v0/` and contains an encoder and a decoder. Deployment uses **float32**, **batch size 1** and a **50 Hz** policy update rate.

## Data flow

The runtime converts motion targets into model observations. The encoder produces a motion token; the decoder combines it with robot state and tracking feedback to produce joint actions.

```mermaid
flowchart TB
    Targets["Motion targets<br/>Offline replay / Planner<br/>PN-Link / Pico"] --> Encoder["Encoder"]
    Encoder -->|64D motion token| Decoder["Decoder"]
    Targets -->|Reference targets| Decoder
    State["Robot state history"] --> Decoder
    Source["Feedback source<br/>reference / reconstructed"] --> Decoder
    Decoder -->|29D action| Control["Clip, map, scale and offset<br/>Joint targets"]
    Decoder -.-> Diagnostics["Target and error diagnostics"]
```

The diagram shows the main data flow; the exact tensors and their packing order are below.

## Tensor interface

| Model | Direction | Tensor name | Deployment shape | Meaning |
| --- | --- | --- | --- | --- |
| Encoder | Input | `obs_dict` | `[1, 327]` | Mode fields and target observations |
| Encoder | Output | `encoded_tokens` | `[1, 64]` | Motion token |
| Decoder | Input | `obs_dict` | `[1, 1319]` | Token, target observations, robot history and feedback source |
| Decoder | Output | `action` | `[1, 29]` | Raw policy action |
| Decoder | Output | `feedback_reconstructed_near` | `[1, 180]` | Targets reconstructed from the token |
| Decoder | Output | `feedback_selected_near` | `[1, 180]` | Targets selected for feedback |
| Decoder | Output | `feedback_error` | `[1, 144]` | Tracking errors against the selected targets |

Shapes are from the packaged [model contract](../policy/anchor_1_release_v0/feedback_contract.json); the [observation configuration](../policy/anchor_1_release_v0/observation_config.yaml) defines input assembly. Keep these files with their matching ONNX models.

## Input layout

Slices below use zero-based indices with an exclusive end: `[0:64]` contains 64 values.

### Encoder: 327 values

| Slice | Width | Contents |
| --- | --- | --- |
| `[0:3]` | 3 | Mode selector followed by two padding values; the current model uses `[0, 0, 0]` |
| `[3:327]` | 324 | Four-frame target observation block |

### Decoder: 1319 values

| Slice | Width | Contents |
| --- | --- | --- |
| `[0:64]` | 64 | Motion token |
| `[64:388]` | 324 | The same target observation block used by the encoder in this policy update |
| `[388:1318]` | 930 | Ten-frame robot state/action history |
| `[1318:1319]` | 1 | Feedback source: `reference=1`, `reconstructed=0` |

### Target observations: 324 values

The five points are ordered **pelvis, left hand, right hand, left foot, right foot**. The four end effectors are the same list without the pelvis.

| Field order | Per frame | Four-frame width |
| --- | --- | --- |
| Five target positions | 5 × 3 | 60 |
| Four end-effector position errors | 4 × 3 | 48 |
| Pelvis target orientation | 6 | 24 |
| Four end-effector target orientations | 4 × 6 | 96 |
| Four end-effector relative-orientation errors | 4 × 6 | 96 |
| **Total** | **81** | **324** |

Packing is **field-first (term-major)**: all four frames of target positions, then all four frames of position errors, and so on. It is not a frame-by-frame flattening of an `[4, 81]` matrix.

Positions are in metres. Target positions and orientations use the robot pelvis body frame, including roll and pitch. Orientations use the first two **rows** of a rotation matrix, flattened to six values. Orientation errors represent the target relative to the corresponding measured end-effector orientation.

The encoder masks the two error fields internally so that its token represents the target motion. The decoder computes tracking feedback from the selected targets and measured robot forward kinematics (FK). See [Coordinates and calibration](coordinates.md) for placing targets in `global` or `relocate` mode.

### Robot history: 930 values

The history concatenates the following fields in order. Each field contains ten samples, **oldest to newest**, sampled at the policy interval.

| Field order | Per sample | Ten-sample width |
| --- | --- | --- |
| Base angular velocity, rad/s | 3 | 30 |
| Joint positions relative to default angles, rad | 29 | 290 |
| Joint velocities, rad/s | 29 | 290 |
| Previous clipped policy actions | 29 | 290 |
| Gravity direction in the body frame | 3 | 30 |
| **Total** | **93** | **930** |

Joint fields and action history use the model's joint order. As with target observations, group samples by field rather than flattening ten complete 93-value frames.

## Feedback source

The same model weights support both modes:

| Mode | Source value | Targets used to compute feedback |
| --- | --- | --- |
| **`reference` (default)** | `1` | Supplied motion targets |
| **`reconstructed`** | `0` | Targets reconstructed from the motion token |

Choose the source at launch with `--error-source reference` or `--error-source reconstructed`. Shortcut names use `_reference_` and `_reconstruct_`, respectively. This choice is independent of the input channel and `global` / `relocate` coordinates. Stop and relaunch to change it; the task guides show the corresponding entries.

## Outputs and action processing

### Joint action

`action` contains **29 raw policy values, not joint angles or motor torques**. The controller first clips each value to `[-20, 20]`, then maps the joint order and applies per-joint scale and default-angle offsets:

```text
a = clip(action, -20, 20)
q_target[i] = default_angles[i] + action_scale[i] * a[joint_map[i]]
```

The result is a joint-position target in radians. The mapping, scales and default angles are defined in [policy parameters](../deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp). Runtime transitions may further smooth the target before output checks and motor commands.

Action history stores the **clipped action in model order**, before mapping, scaling or adding default angles. In recorded datasets, the field named `action` instead holds the 64-value motion token; the 29-value policy action and joint target use separate columns. See [Data formats and APIs](integration.md).

### Target and error diagnostics

The other three outputs come from the **same decoder inference** as `action`:

- `feedback_reconstructed_near`: the token-reconstructed targets, regardless of the selected feedback mode.
- `feedback_selected_near`: the targets actually selected by `reference` or `reconstructed`.
- `feedback_error`: the position and relative-orientation errors between the selected targets and measured robot FK.

Each 180-value target output is **frame-first**, with shape `[4, 45]`: per frame, 15 position values followed by 30 orientation values for the five points in the order above. The 144-value error output is also frame-first, `[4, 36]`: 12 end-effector position-error values followed by 24 relative-orientation values per frame. Diagnostic targets use the pelvis body frame and the same six-value rotation convention.

These outputs support inspection and recording; they are not additional motor commands. Recorded field names and layouts are covered in [Data formats and APIs](integration.md).

## Related guides

- [Configuration](configuration.md): model selection and configuration overrides.
- [Hardware preparation](hardware.md): checks before a hardware session.
