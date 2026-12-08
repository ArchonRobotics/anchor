# super-anchor1

[中文使用说明](../../README.md) · [English guide](../../README.en.md)

| Field | Value |
| --- | --- |
| Model ID / checkpoint directory | `super-anchor1` / `policy/super-anchor1` |
| Source checkpoint | test423, 20,000 WM joint updates |
| Parent | test160, checkpoint 77,000 |
| Model observation version / architecture | v6 / feedback |
| Encoder / decoder | 327 → 64 / 1319 → 29 |
| Runtime ABI | `anchor_feedback_v1` |
| TensorRT decoder recipe | V5: `feedback_diagnostics_batch1_opt1_r1` |
| Input sources | planner / offline / teleop |
| Default frames | simulation: global; hardware: relocate |
| Feedback modes | `reference` / `reconstructed` (default) |

The portable package uses `encoder.onnx`, `decoder.onnx`, `observation_config.yaml`,
`feedback_contract.json`, `numeric_manifest.json`, `numeric_fixture.npz` and
`reference.xml`. Keep them together. Pass the directory as `--checkpoint`.
The source counter is `wm_joint_updates`; 20,000 is neither a PPO step nor
77,000 + 20,000. Exact identities and hashes are in [model_manifest.json](model_manifest.json).

The explicit launchers are
`scripts/{mujoco,isaac_sim,real}/super-anchor1_{reference,reconstruct}_{offline,planner,teleop}.sh`.
The older `anchor1_*` names remain compatible and select this package by default.
Feedback mode is independent of input source and reference frame. After installing
the resources and target runtime, choose one command and stop before switching:

```bash
bash scripts/real/super-anchor1_reference_offline.sh eth0 --motion-file data/offline/pico/467934a8f194d951980b/hprime.npz
bash scripts/real/super-anchor1_reconstruct_offline.sh eth0 --motion-file data/offline/pico/467934a8f194d951980b/hprime.npz
```

Replace `eth0` with the robot interface. Offline takes one prepared 50 Hz H′ NPZ;
use the `_planner.sh` or `_teleop.sh` suffix for the other inputs and omit
`--motion-file`. Installation, simulator commands and session controls are in the
[quick start](../../README.en.md#start-from-a-fresh-checkout).

The computation graphs and native numeric fixture are unchanged from the source
export. Public interface metadata changes ONNX container hashes; the before/after
hashes and graph-preservation evidence are recorded in provenance.
Build and validate V5 TensorRT engines on each target device. Engine caches are
specific to the ONNX pair, GPU and runtime. The launch gate verifies native numerics,
diagnostic outputs, CUDA Graph lifecycle and cache identity before controller startup.
The model observation version v6 does not select the separate experimental V6 engine recipe.

Validation on 2026-11-20 passed on RTX 4090 / TensorRT 10.3.0.26: 16 native fixture
samples in both feedback modes, bit-exact tokens, and maximum action error
`2.09e-6` on CPU / `1.67e-6` on TensorRT against an absolute tolerance of `1e-4`.
V5 cold build, unchanged cache reuse, 178 FK boundaries, Graph replay/fallback/
reinitialization and model switching passed. All 26 test motions completed CPU
MuJoCo replay (20,456 frames); the sampled Python/C++ outputs matched exactly,
with a frame-weighted VR5 mean tracking error of 2.80 cm.
The 646-frame compact demo also passed TensorRT MuJoCo replay in both modes and
both global/relocate frames; maximum sampled action error was `5.25e-6`.

Isaac Sim 5.1 headless stepwise replay also passed all 646 compact-demo frames in
both feedback modes with the global frame, using a CPU policy and CPU PhysX; token, action and diagnostic
differences were zero. Both MuJoCo and Isaac offline launchers also passed V5
production-controller startup and A/play, B/standing, X/exit checks in both modes.
Isaac reconstructed had one Kit initialization crash before controller startup;
an unchanged retry passed. The crash root cause remains unresolved; see the
[Isaac test notes](../../docs/isaac_sim2sim.md#super-anchor1-生产快捷入口).
Real-robot and Orin acceptance remain pending. Simulator and numeric checks do not
establish hardware tracking stability. Archon-owned portions use the
[Apache-2.0](LICENSE); preserve applicable
upstream rights and notices.
