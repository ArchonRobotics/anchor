# Configuration

[English](configuration.md) · [中文](configuration.zh.md) · [Documentation](index.md)

The `anchor_1_release_v0` launchers select the policy, input source and runtime defaults. Use the options below when a task needs different settings. Relative paths are resolved from the repository root.

## Configuration files

| File | Purpose |
| --- | --- |
| `policy/anchor_1_release_v0/observation_config.yaml` | Model observation layout, feedback and FK settings |
| `config/pnl.json`, `config/pico.json` | Current operator calibration, generated locally |
| [Planner configuration](../config/planner_v52.json) | Planner model paths and tuning |
| `config/model_runtime_defaults.json` | Engine recipe selected by model identity |
| `config/resource_downloads.json` | HF revision and archive checksums used by the downloader |
| `config/runtime_resources.json` | Resource paths and file identities used by verification tools |

Install policy, Planner and Assets through [Download resources](resources.md). Keep each model's ONNX files, YAML, FK XML and validation files together. Build TensorRT engines on the target host.

## Common options

| Option | Default | Applies to |
| --- | --- | --- |
| `--frame global\|relocate` | Simulation: `global`; hardware: `relocate` | All inputs; live simulation examples explicitly use `relocate` |
| `--error-source reference\|reconstructed` | `reference` in `_reference_` launchers; `reconstructed` in `_reconstruct_` launchers | All inputs |
| `--validate-only` | Disabled | Check the selected deployment without starting a control session |
| `--scaler-config PATH` | `config/pnl.json` or `config/pico.json`, according to source | PN-Link/Pico operator profile; PN-Link normally regenerates the default file before each session |
| `--udp-port PORT` | `7012` | PN-Link receiving port |
| `--facing-direction Maya\|Mujoco` | `Maya` | PN-Link; use the same value for calibration and startup |

Coordinate semantics are in [Coordinates and calibration](coordinates.md). Feedback semantics are in [Model inputs and outputs](deploy_models.md). Changing these settings requires restarting the session.

## Offline motion selection

| Option | Behavior |
| --- | --- |
| `--list-motions` | List the library and exit |
| `--motion ID` | Preselect a library motion; **N** still opens the selection menu later |
| `--motion-library PATH` | Select a library directory with `manifest.json`; default: `data/offline/anchor_1_release_v0` |
| `--motion-file PATH` | Use one prepared H′ NPZ instead of a library; no motion-selection menu |

Use the named offline launchers for these options. See [Offline replay](offline_replay.md) for the selection and playback sequence.

## Model and reference overrides

| Option | Meaning |
| --- | --- |
| `--checkpoint PATH` | Complete policy directory, or model prefix without `_encoder.onnx` / `_decoder.onnx`; the encoder and decoder must come from the same export |
| `--obs-config PATH` | Matching deployment YAML; defaults to `observation_config.yaml` beside the model |
| `--obs-architecture auto\|legacy\|feedback` | Observation-layout check; `auto` follows the YAML, and the current release launchers select `feedback` |
| `--planner-file PATH` | Planner ONNX with matching `.targets.npy`, `.locomotion.json` and `.tuning.json` files |
| `--motion-data PATH` | Controller startup reference CSV directory; default: `deploy/reference`. This is separate from the offline motion library |

These options select existing compatible resources; they do not convert a model or motion format. For control requests and status fields, see [Control states and protocol](control_flow.md).
