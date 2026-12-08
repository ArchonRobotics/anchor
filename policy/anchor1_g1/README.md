# Anchor 1 G1 deployment model

Public ID: `anchor1_g1`. Architecture: **feedback**. Software release: **v0**, internal preview.
Deployment revision: step 059000, public interface revision 1. Historical validation called this export test134.

The method is described in [Anchor 1: Precise and Stable Humanoid Control for Whole-Body Manipulation](https://arxiv.org/abs/2611.00193).
The deployment provides calibrated sparse references and explicit error feedback through the interfaces below.
The exact correspondence between this export and the paper's evaluation checkpoint is **not verified**; no benchmark reproduction claim is made.

| Interface | Shape / behavior |
| --- | --- |
| Encoder | float32 327 → 64 motion token |
| Decoder | float32 1319 → 29 action; separate near-target/error diagnostics |
| Feedback source | `reference` or `reconstructed`; default reconstructed |
| Reference frame | global or relocate; real-robot default relocate |
| Policy / physics | 50 Hz / 200 Hz nominal; actual timing must be measured |
| Numeric oracle | Original 16-sample NPZ, both feedback sources, unchanged bytes |

Use all files together; `model_manifest.json` records exact SHA256, dimensions, FK identities and provenance.
The interface rename changed ONNX metadata and container SHA256, not the serialized computation graph or weight tensors.
Provenance records the exact before/after model hashes and graph hashes. Rebuild target engines; do not mix old contracts, YAML or caches.
Weights and fixture are distributed separately by the maintainer; this source directory does not contain a public download URL.
Run `examples/offline_inference.py` for CPU inference without hardware or SDKs.

Supported deployment: G1 body teleoperation, flat-ground MuJoCo/Isaac and numeric LeRobot collection.
Legacy sparse 994D is a separate supported interface selected by `--obs-architecture legacy`; it is not this model.
Planner is optional and currently simulation-only. Terrain-conditioned policies are outside this release.
ROS2 and gimbal integrations are optional source components and are not part of the default validated setup.

Historical real-robot acceptance was confirmed by the operator; new interface/target combinations require new acceptance.
Robot motion quality, exact paper checkpoint identity, training initialization provenance and model rights are not established by CPU parity.
Archon-owned contributions use [Apache-2.0](LICENSE). See root NOTICE for attribution. Third-party model rights remain subject to their own terms.
