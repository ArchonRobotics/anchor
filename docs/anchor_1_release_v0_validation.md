# anchor_1_release_v0 validation record

[English](anchor_1_release_v0_validation.md) · [中文](anchor_1_release_v0_validation.zh.md) · [Documentation](index.md)

This records independent validation of `anchor_1_release_v0` through 2026-11-30. Default feedback is `reference`; `reconstructed` and both `global`/`relocate` remain supported. Results for older repository models are not evidence for this candidate.

**Recorded status: Archon PC V7 numerics, CUDA Graph and single-motion global/relocate closed loops passed. These results do not establish physical-motion or live-teleoperation acceptance.**

The package is identified by `policy/anchor_1_release_v0/model_manifest.json`. Inference files, contract, numeric manifest/fixture and configuration were frozen before target validation; subsequent edits to this page do not change them.

## File identities

| File / source | SHA256 |
| --- | --- |
| encoder.onnx | `b9bf0192d1f3b13dc05373390e87b7ab7704b8a5662b9a965411805941818bf2` |
| decoder.onnx | `6cd6a12ff51c581a6d41f85da822b8adf70e1bb2e316a2307dc156a8bbc1d1b3` |
| feedback_contract.json | `057abe819508cf56d656ae31843ec355bc9ff596856d0920742e07e28de9bf55` |
| numeric_fixture.npz | `95412d8f9507a456a549e7f499eb9406de82c828ab9a3b09874593da678ec114` |
| numeric_manifest.json | `fa6a0d836bd5e76d97cd751f854e4d243583e9a6b630941a03db152c9f771077` |
| g1_29dof_validated_v1.xml | `13b94775f97639f1e3056b70b44bb934077e7dec0c58164a8871cd8dee5a23c1` |

## Model package and native fixtures

Acceptance uses the matching ONNX, interface contract, configuration, FK and native fixture. CPU checks cover reference/reconstructed feedback, fixed-token/end-to-end inference and all four public outputs. File identity, runtime binding and 178 FK boundaries are checked separately. The following sections report actual scope by platform.

## Archon PC results through 2026-11-29

Python ONNX Runtime 1.23.2, C++ ONNX Runtime 1.16.3 and MuJoCo 3.14.0 were used on an RTX 4090 with NVIDIA driver 580.178.04. After GPU recovery, the same frozen model was checked with the old SDK (TensorRT 10.13.0.35 / CUDA 12.4) and pinned SDK (TensorRT 10.13.3.9 / CUDA runtime 12.8.90).

**V7 `feedback_copy178_batch1_opt1_r1` passed pinned-SDK numerics, cache, actual CUDA Graph replay, strict fault recovery and global/relocate closed loops. Encoder: 10 Graph nodes; decoder: 418.** The new model defaults to V7 via encoder/decoder/contract SHAs; old models retain V5, and explicit recipe arguments take precedence. V7 is a TensorRT build recipe, not a model rename.

| Stage | Result | Scope |
| --- | --- | --- |
| Source gate | PASS | V7 source 128/128; default-routing candidate 136/136; zero skips in isolated source directories |
| Recipe CLI regression | PASS | 14/14; explicit selection, old-model V5 default, invalid/duplicate argument rejection |
| Linux launcher regression | PASS | 22/22; new default and historical launchers |
| C++ unit tests | PASS | 5/5 |
| New-model CPU lifecycle | PASS | One test, both feedback sources |
| Python/C++ ORT native fixtures | PASS | 16 samples, both sources, fixed-token/end-to-end, four outputs |
| MuJoCo CPU closed loop | PASS | Reference, 1,268 ticks each for global/relocate |
| V5, old SDK | Cold build failed; not accepted | Host OOM during decoder build; numerics/Graph not reached |
| V5, pinned SDK | Not run | Old-SDK failure cannot be extrapolated |
| V6, both SDKs | Numerics/cache PASS | Both sources, four outputs, cold build, cache hit, negative-cache isolation |
| V6 Graph request/fallback/reinitialize | Partial | Encoder ready/10 nodes; decoder fallback/0 nodes; no decoder Graph replay pass |
| V6 strict Graph fault lifecycle | Not run | Eight faults, two invalid streams and recapture-ready criteria retained |
| V6 TensorRT MuJoCo | PASS | Both SDKs, reference, 1,268 ticks in each frame mode, ordinary TRT |
| V7 numerics/cache/Graph | PASS | 16 samples, both sources, four outputs, three orders; actual Graph ready; bit-identical ordinary/Graph/fallback/reinitialized outputs |
| V7 strict recovery | PASS | Eight faults, two actual invalidated streams, 320 action/diagnostic rows; both graphs ready after recovery |
| V7 Graph MuJoCo | PASS | Reference, 1,268 ticks per frame mode; Graph ready each tick and EOF |
| Hardware / production DDS lifecycle | Not run | Offline results are not hardware/controller acceptance |

### CPU native numerics

Thresholds remain bit-exact tokens and action/diagnostics `atol=1e-4, rtol=0`, with all outputs finite. Python and C++ ORT outputs were identical. Fixed-token and end-to-end maximum errors were the same:

| Output | reference maximum absolute error | reconstructed maximum absolute error |
| --- | --- | --- |
| action | 2.145767212e-06 | 2.324581146e-06 |
| reconstructed near | 1.460313797e-06 | 1.460313797e-06 |
| selected near | 0 | 1.460313797e-06 |
| feedback error | 1.192092896e-07 | 1.236796379e-06 |

The CPU lifecycle test checks preparation, pause/resume, input timeout, EOF and stop with fixed robot states for both feedback sources. It tests gating/transitions, not physical balance or production DDS.

### CPU closed loop and runtime comparison

The explicitly selected Chingmu track was `6114/17_walk_forward_and_backward_in_straight_line`, SHA256 `cde4f173545c43763b6826e48d8e3adc39c1fcefc032cce4a19b3bb34824e1c9`. Each run completed 100 preparation ticks and 1,168 motion ticks (23.36 s). It was not the former default Pico clip. This is a one-motion compatibility/closed-loop check, not a beta-dataset benchmark.

| Frame mode | Minimum pelvis height | Maximum tilt | Mean VR5 error | VR5 P95 |
| --- | --- | --- | --- | --- |
| global | 0.749780 m | 15.0444° | 1.9302 cm | 4.4154 cm |
| relocate | 0.746706 m | 16.3417° | 1.7589 cm | 3.9774 cm |

Across both traces, C++ CPU and Python ORT errors were zero for token, action and all three diagnostics. This establishes runtime agreement on identical inputs, not identical trajectories in independently run physics simulations.

The pelvis-height threshold was disabled; height/tilt in the table are observations. Receipt `last_recorded_state` precedes the last physics substep and is not a separately captured exact final state. These simulations did not start production robot control or send hardware commands.

### Earlier recipe exploration

The matrix above records the V5 build failure and V6 ordinary-inference scope that motivated V7. They are not current deployment steps. Detailed obsolete snapshots were removed from the working tree; previous versions remain in Git history.

### V7 complete copy-boundary recipe (pinned SDK)

V7 retains FP32, TF32 off, opt1 and batch 1/1/1. TensorRT network construction inserts a real D2D copy plugin at each of 178 FK boundaries and reconnects all 204 original consumer-input slots. The four public output names, pointers and shapes remain unchanged. It uses no `markDebug`, input/output alias, no-op or default CUDA stream. The plugin runs only `cudaMemcpyAsync` on the TensorRT-supplied stream, with no floating-point math or changes to ONNX, weights or policy inputs.

Plugin/routing source identity is `07266c4193f8866b7fd7da50917c7e3c97c1f8ccce526ed1c8e29a44c5decb00`, bound into cache, serialization and all 178 consumer routes. Corrupt headers, wrong recipes and wrong plugin identities were actually rejected; independent copies recovered while original engines remained unchanged. A second dual-cache-hit check was retained. This run did not claim V5↔V7 build switching or cross-model switching acceptance.

Full main acceptance took about 46.76 s; peak worker RSS was 5,835,260 KiB (about 5.56 GiB), below the 24 GiB process-tree guard. All 16 native samples, both feedback sources, fixed-token/end-to-end paths, four outputs and forward/reverse/permuted orders passed. Initial and reinitialized graphs were encoder ready/10 nodes and decoder ready/418 nodes; intentional fallback was checked separately. All stages were bit-identical to ordinary inference, tokens matched native golden values exactly, and `atol=1e-4, rtol=0` plus finite-value checks were retained.

| Output | reference maximum absolute error | reconstructed maximum absolute error |
| --- | --- | --- |
| action | 2.384185791e-06 | 3.397464752e-06 |
| All diagnostics | At most 1.290813088e-06 | At most 1.290813088e-06 |

The strict fault program exercised eight API faults and two actual invalidated capture streams, comparing 320 rows of actions and three diagnostics across both sources. Non-injected replay checked both graphs stayed ready; final reinitialization and recapture succeeded. Synchronous/asynchronous host copies of all 178 internal boundaries were rejected while four public outputs were allowed. Total device-boundary bytes remained 10,008.

The same Chingmu motion ran for 1,268 ticks in each frame mode. Startup, every tick and EOF checked Graph readiness and exactly 1,268 paired replays:

| Frame mode | request + C++ P99 | Whole-tick P95 / P99 | Maximum tick | Over 20 ms |
| --- | --- | --- | --- | --- |
| global | 1.9675 ms | 2.0007 / 2.2622 ms | 20.1383 ms | 1 tick |
| relocate | 1.8982 ms | 2.0220 / 2.1562 ms | 20.5279 ms | 1 tick |

These are headless, unpaced whole-tick timings including Python communication/logging and MuJoCo physics, not pure GPU kernel times or hard real-time guarantees. Minimum pelvis height was 0.749780 / 0.746527 m; maximum tilt 15.0444 / 16.3365 degrees; VR5 mean error 1.93014 / 1.75411 cm and P95 4.41545 / 3.97441 cm. The height threshold was disabled. One motion does not establish dataset-wide performance.

A separate toy-network bit-copy test reran this production plugin on the pinned SDK, covering NaN payloads, Inf, subnormals, signed zero, two independent contexts, actual Graph memcpy and deserialization in another process. It is recorded separately from full-model acceptance.

Metadata revision 2 updated only the model README and recipe/status fields in model_manifest; eight other model-file SHAs were unchanged. `config/model_runtime_defaults.json` binds the three SHAs; acceptance and controller receive the same resolved profile. The V7 offline helper requires both graphs ready; old models retain V5. The final no-recipe entry was independently rechecked below. This does not mean real controller/hardware operation was performed.

### Final default-entry recheck

The candidate contained 451 source files (531 public entries). Linux source gate: 136/136, zero skips. All 107 C++ runtime source SHAs matched the full V7 acceptance. `anchor_g1_controller` compiled/linked under the pinned SDK in about 32.45 s but was not executed. Binary SHA256: `3388c2cd18a9f73567f2c549e496584d16b7561b38419abbc2860610b09c3dbe`.

Without an explicit recipe, the main validator selected V7 and completed full numerics/Graph/negative-cache revalidation in about 38.83 s using existing engines. Here `cold_build_verified=false`; cold-build evidence came from the preceding run. Four native groups and global/relocate closed loops omitted `--checkpoint`, `--error-source`, `--feedback-decoder-recipe` and `--require-cuda-graph`, verifying automatic model/reference/V7 selection and required Graph checks. Each 1,268-tick run reported 10/418 nodes at startup, every tick and EOF, with matching replay counts.

| Default entry | request + C++ P99 | Whole-tick P95 / P99 | Maximum tick | Over 20 ms |
| --- | --- | --- | --- | --- |
| global | 1.9989 ms | 1.9679 / 2.2718 ms | 18.6834 ms | 0 |
| relocate | 2.1019 ms | 1.9960 / 2.3421 ms | 18.7058 ms | 0 |

All ten model files and three cache files stayed unchanged; runtime only created normal empty advisory locks. The default three-SHA profile and resolver byte identities are bound to receipts; changing either invalidates reuse. Normal offline acceptance requires Graph ready; ordinary-inference fault fallback remains and was covered by the eight fault tests. Short-clip latency does not establish hardware or hard real-time behavior.

## Receipt identities

The publisher retains original receipts; their verification identities are listed here:

| Receipt | SHA256 |
| --- | --- |
| independent_validation_summary.json | `0b828804a378c5c5005d1b72e0c7328f1b76e9ac58b9315cf88fe765c5bef457` |
| native_cpu.json | `8e2becc698a8835c204c54f4c81e24dd88077c7f44eba4cab74d2e6f13f5beb4` |
| sim_cpu_reference_global_r2/acceptance.json | `3fc4c01919bd2250f2caa9291c6d3bb646b21a557f6abbabb17403bffa9e29bb` |
| sim_cpu_reference_relocate/acceptance.json | `ba447fe2bd5b6fa7fcbd093e5f78c6c6ed86e44baf29d644a31d62c5f2a2e3b4` |
| cpu_policy_lifecycle_addendum.json | `f5d27428b4e8e3ea09beefca778eadd72dea0080192a22de9a66db8c0ae668da` |

Checks added on 2026-11-29:

| Receipt | SHA256 |
| --- | --- |
| recipe_source_gate_20261129_result.json | `eb9addb09defb500a0fc5f4dbf6c3636fbfcd01be3ad4a9ad8bf4288aed36136` |
| V5 / old SDK / v5_failure_summary.json | `ec91274ffa631c227e5c2de0c122138634d7a9c5fcfcb5a10b80844e294e2f89` |
| V6 / old SDK / main acceptance.json | `d2f821ccb46e5863f5ee56910743ed5bf01eedb531aee02cf006e8777236dee7` |
| V6 / old SDK / helper summary.json | `72203810b9413f3bec79f7bce5a4e4582d438879dc54c8347558adc81c1a18ca` |
| V6 / pinned SDK / main acceptance.json | `ae02268965823c03a5eb2f0ed7e87f632ec34ee0d2c75a2eccc08e6ec108edaa` |
| V6 / pinned SDK / summary.json | `71c1f1aa20f28216133ed0a64780d5f47091fc75a61ebaf969fdc76ece7be994` |
| V6 / pinned SDK / validator_execution.json | `0b0deaf1b8283a2d9a70d097f14cae58a913da02449cf01050ee6014adb57591` |
| V6 / pinned SDK / native_tensorRT.json | `32f0eb289fd0f825c034dcf0b4fa0eb9d7663b2f1d82fd58d07e7c2fc63d70e5` |
| V6 / pinned SDK / global acceptance.json | `1f2bccdeafa0404407a5202e6f96f3e51bffeaad56212dd6b0faf8c217dca38c` |
| V6 / pinned SDK / relocate acceptance.json | `ae3a03a9a3c0277830197cf8b9aa6b64373f5ab4b1f8dc37e9b96cb0030ef15f` |
| Copy-barrier toy / receipt.json | `6d81f9bf0406f46bee2d1fdea16fc3c5f6363378c09d4cdb8a06d2ddefd1b783` |

Full-model V7 and final default-entry receipts:

| Receipt | SHA256 |
| --- | --- |
| V7 / full-model main acceptance | `3d5188eb7b23a4bb1e2aa628f674357f401b3dcf966986006ff16f5f705d6262` |
| V7 / strict fault recovery | `8604d9d24b1905a70a456ac8265f5b3c36cd5d26d4a7fca4de5b89b570d34f88` |
| V7 / production plugin bit-copy | `e7cbe13d6e57d2a666147777a9464cc698c3dd3b56fb3beea8f5206993f51453` |
| V7 / independent evidence audit | `358825e4aabce0471644dc9f9627451e3ce7be852e586a79fbbcf0fd085756f4` |
| V7 / final default-entry main acceptance | `dfc6a8c636ad10899fcc0f7f8e9d622486de524299b56b8e23b3f462beba44e5` |
| V7 / final native | `41beaef2cdb940ac765d972d4a1ef85024eedd055ce8f9c62eadc54b38995599` |
| V7 / final global | `ec6e4d55735c84600389572b87db1d6075916d3cc742bdf3202f8864c1a9bc86` |
| V7 / final relocate | `eccab848a9ecf4740945242ab93040b7d2f82d3fa5fac634e019da55d2497c34` |
| V7 / final default-entry summary | `0a2f51d107b461c04f39595c6cc5662125fdfc45c3436497c971cdc404d69971` |
| V7 / final default-entry independent evidence audit | `14df9d05765cc87c08490465ac7b277117632509b3980f315388906ef62704e4` |
