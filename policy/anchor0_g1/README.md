# anchor0_g1 · v0

[中文使用说明](../../README.md) · [English guide](../../README.en.md)

| Field | Value |
| --- | --- |
| Model ID | `anchor0_g1` |
| Checkpoint prefix | `model_step_059000` |
| Model observation version | v5 |
| Architecture | legacy |
| Encoder | 327 → 64 |
| Decoder | 994 → 29 |
| Input sources | planner / offline / teleop |
| Reference frames | global / relocate |
| Defaults | Simulation global; hardware relocate |

Exact files, SHA256 values and provenance are recorded in [model_manifest.json](model_manifest.json).
This GitHub copy includes the matching ONNX files. Build TensorRT engines on the target device; do not copy caches between targets.

This is the confirmed legacy latest export. ONNX bytes are unchanged; the YAML uses a repository-relative FK path. There is no reference/reconstructed feedback selector. The original training fixture is unavailable; completed checks cover C++/Python inference parity and sim2sim playback. New-model production/hardware acceptance is not established by those CPU checks.

Archon-owned portions use the [Apache-2.0](LICENSE). Preserve applicable upstream model rights and notices when distributing weights separately. This card does not establish equivalence to a paper evaluation checkpoint.
