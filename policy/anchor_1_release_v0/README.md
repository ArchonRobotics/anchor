# anchor_1_release_v0

[English](README.md) · [中文指南](../../docs/overview.zh.md) · [Documentation](../../docs/index.md)

`anchor_1_release_v0` is the default Anchor 1 deployment model for the 29-joint Unitree G1. It tracks five-point motion references from offline recordings, Planner, PICO or Noitom PN Link. The encoder produces a motion token; the decoder combines the token, robot state and explicit tracking feedback to produce joint actions.

## Model interface

Inference uses float32, batch size 1, and a 50 Hz policy update rate.

| Component | Input | Output |
| --- | --- | --- |
| Encoder | 327-value observation | 64-value motion token |
| Decoder | 1,319-value observation | 29 joint actions; reconstructed targets (180), selected targets (180), and tracking errors (144) |

Decoder actions are mapped, scaled and offset by the deployment controller before becoming joint-angle targets. Tensor names, units, packing order and diagnostic outputs are defined in [Model inputs and outputs](../../docs/deploy_models.md).

| Setting | Default | Supported values |
| --- | --- | --- |
| Feedback source | `reference` | `reference`, `reconstructed` |
| Simulation reference frame | `global` | `global`, `relocate` |
| Hardware reference frame | `relocate` | `global`, `relocate` |

Live simulation launchers explicitly select `relocate`. Hardware `global` requires an independent robot root-localization input. See [Coordinates and calibration](../../docs/coordinates.md).

## Package identity

The manifest uses `release_revision` units. Both `step` and `global_step` are 0 for this release (`v0`). The deployment identifier `checkpoint_sha256` is the SHA-256 of the two concatenated binary graph digests, encoder first. The installer verifies each file separately.

## Download and run

Follow [Installation](../../docs/installation.md) and [Download Resources](../../docs/resources.md). The installer places the model at `policy/anchor_1_release_v0/` and installs the matching Planner and shared assets.

Keep both ONNX files together with their observation configuration, feedback contract, numerical fixture and `g1_29dof_validated_v1.xml`. [model_manifest.json](model_manifest.json) records the runtime file identities. TensorRT engines are built and validated on the target machine.

From the repository root, start MuJoCo replay with reference feedback:

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh
```

Follow [Quick start](../../docs/quickstart.md) to stand, select a motion and begin playback. For reconstructed feedback, replace `_reference_` with `_reconstruct_` in the launcher name. Hardware preparation and input-specific commands are in [Hardware](../../docs/hardware.md), [Offline replay](../../docs/offline_replay.md), [Planner](../../docs/planner.md), [PNL](../../docs/pnl.md) and [Pico](../../docs/pico.md).

## Results and validation

The repository [Highlights](../../README.md#highlights) show release-model simulation results; the [real-world results](https://arxiv.org/html/2611.00193v1#S2.T1) are from the paper.

Release validation includes CPU and TensorRT numerical comparisons, both feedback sources, action and diagnostic outputs, CUDA Graph replay, fallback and reinitialization, engine-cache reuse, and MuJoCo replay in `global` and `relocate` modes. The launchers check package identity and perform target-machine engine acceptance before starting a controller. Numerical acceptance does not establish physical stability for every motion or hardware setup; complete the [hardware preparation](../../docs/hardware.md) before deployment.

## License

Archon Robotics licenses its contributions to the policy weights and model-specific deployment metadata under [CC BY-NC 4.0](LICENSE). You may share and adapt them for noncommercial purposes with attribution. Third-party components retain their own terms. See [NOTICE](../../NOTICE).
