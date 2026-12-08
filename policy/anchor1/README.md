# anchor1 · v0

[中文使用说明](../../README.md) · [English guide](../../README.en.md)

| Field | Value |
| --- | --- |
| Model ID | `anchor1` |
| Checkpoint prefix | `model_step_077000` |
| Model observation version | v6 |
| Architecture | feedback |
| Encoder | 327 → 64 |
| Decoder | 1319 → 29 |
| Input sources | planner / offline / teleop |
| Reference frames | global / relocate |
| Defaults | Simulation global; hardware relocate |

Exact files, SHA256 values and provenance are recorded in [model_manifest.json](model_manifest.json).
This GitHub copy includes the matching ONNX files. Build TensorRT engines on the target device; do not copy caches between targets.

`reconstructed` (default) and `reference` select feedback targets independently of input source and coordinate frame. Keep the ONNX pair, observation YAML, feedback contract, numeric fixture and numeric manifest together. Public ONNX metadata changed container bytes; graph and original native fixture are unchanged, as recorded in provenance.

The default dance completed numerical/playback checks in both simulators. **MuJoCo global/reference is not tracking-stability accepted.** Production planner/offline workflow checks used global/reconstructed. New-model Orin and real-robot acceptance remain pending.

Archon-owned portions use the [Apache-2.0](LICENSE). Preserve applicable upstream model rights and notices when distributing weights separately. This card does not establish equivalence to a paper evaluation checkpoint.
