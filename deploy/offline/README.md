# Offline C++ policy adapter

From the release directory, `scripts/build_cpp.sh cpu` builds
`deploy/target/release/anchor_offline_policy` against ONNX Runtime 1.16.3.
`scripts/build_cpp.sh production` also builds the production controller,
`feedback_numeric_acceptance` and `anchor_offline_policy_trt`. The TRT adapter uses
production `EncoderEngine` and `PolicyEngine` with the same observations and
command processing as the CPU adapter.

The release model is anchor1 step 077000, feedback 1319D. Its public ABI is encoder
327 → token 64 and decoder 1319 → action 29 plus three feedback diagnostics.
The 1319 inputs are token 64, sparse observation 324, raw state history 930 and
one error-source bit (`reference=1`, `reconstructed=0`). The default is
`reconstructed`. Source model files retain their original SHA256; create a
runtime YAML that binds the validated FK asset and model contract:

```bash
python deploy/scripts/bind_feedback_runtime.py \
  --config policy/anchor1/observation_config.yaml \
  --checkpoint policy/anchor1/model_step_077000 --repo-root . \
  --output-dir deploy/build-cpu/runtime_configs --encoder-backend tensorrt
```

The command prints the bound YAML path. Use absolute paths when invoking the
adapter from another working directory:

```text
anchor_offline_policy ENCODER.onnx DECODER.onnx FK.xml BOUND.yaml global|relocate [reference|reconstructed]
```

Both backends validate model SHA256, contract, YAML ordering, tensor names,
shapes/types, runtime version, FK SHA256, finite values and normalized wxyz
quaternions. CPU mode creates no DDS publisher or CUDA resource. CPU results
are separate from target TensorRT numerical acceptance.

The first stdout line is JSON metadata including backend, runtime version,
contract, decoder width, source, PD gains and joint mappings. Each subsequent
input line is one JSON request:

- `root_pos`: world position, three numbers in metres.
- `root_quat`: normalized root orientation, four numbers in **wxyz** order.
- `q`, `dq`: 29 measured joints in hardware/MuJoCo order.
- `ang_vel`: root angular velocity in the body frame, three numbers in rad/s.
- `positions`, `orientations`: 25 entries each: five frames of Hips, LeftHand,
  RightHand, LeftFoot, RightFoot, in world metres and wxyz.
- `reset`: optional boolean resetting histories and session alignment.
- `reference_state`: optional `human` (default) or `standing`; selects a reference
  directly only when managed lifecycle mode is disabled.
- `managed_lifecycle`: optional boolean, default `false`. Set it to `true` on
  every request to exercise the lifecycle below; it cannot change within one process.
- `control_action`: optional `start`, `pause`, `eof`, or `stop` in managed mode.
- `source_valid`: optional boolean, default `true`; in managed mode, `false`
  withholds a new source sample. The pose arrays above must still be valid.

Each inference output contains `tick`, `encoder_input`, `decoder_input`, `token`, `action`
(raw Isaac-order policy action), `clipped_action` (±20, before scaling),
`q_target` (hardware order), `target_positions`, `robot_positions` and the
same-inference diagnostics `feedback_reconstructed_near` (180),
`feedback_selected_near` (180), `feedback_error` (144). Logs go to stderr;
invalid input terminates with a nonzero exit code.

FK and sparse observations use production `fk.cpp` and `sparse_observation.cpp`.
History uses production `StateLogger` in oldest-to-newest order. After the first
measured sample, missing early history repeats the oldest real sample, matching
the declared IsaacLab 2.3.2 buffer initialization; no zero quaternion is fabricated
for a partial history. An entirely empty logger still returns zero entries, but
both policy entry points log the current measured state before gathering inputs.
Joint mapping, offsets, action scale and PD gains use `policy_parameters.hpp`;
clipping uses production `ProcessPolicyAction`. History stores the clipped,
unscaled previous action. With managed mode omitted, the existing human-reference
inference path runs immediately; it does not add INIT or START gating.

## Managed lifecycle validation

The optional adapter path uses the production `DeploymentControl` reducer,
`SparseSourceTimeout`, `SparseStartupHold`, FK, and policy inference. Each valid
JSON request advances a simulated 20 ms control step; this clock does not measure
wall time or DDS arrival times. The lifecycle selects the reference, overriding
the request's `reference_state`.

| Stage / request | Adapter behavior |
|---|---|
| INIT | The first 150 requests produce measured-to-default-angle PD targets; START is rejected. This represents 3 seconds at 50 Hz. |
| READY | Subsequent requests hold default PD targets without policy inference until an explicit START. |
| START / PREPARING | Execute at least 50 new successful canonical-standing policy steps before opening source reception. These are warmup steps, not a balance detector. |
| WAIT_SOURCE / TRACKING | Wait up to 2 simulated seconds for a newly accepted window, then infer from the human source. Opening reception resets the source watchdog. |
| PAUSE / EOF | Clear execution intent and continue the standing policy. Active-policy transitions use live robot FK to the current-heading canonical default target over 10 steps (200 ms). INIT/READY retain their respective phases. |
| Source timeout | After 500 simulated ms without a valid accepted source, return to standing and clear intent. Restored data alone cannot restart motion; another START is required. |
| STOP | Latch STOPPED and return `kp=0, kd=8` damping targets without inference. Subsequent START is rejected. |

Managed replies include `lifecycle_state`, `requested_run`, `reference_state`,
`control_result` (null when no action was supplied), and `policy_executed`.
INIT, READY, and STOPPED replies include `q_target`, `kp`, and `kd`, but no
encoder/decoder tensors or inference `tick`. Policy replies retain the inference
fields documented above; PD gains come from the initial metadata. `reset` resets
history/alignment only, not the lifecycle or its STOP latch. STOP does not terminate
the adapter process: close stdin to exit and reap the child.

This is a synchronous validation adapter, not the production input or motor
writer. It does not implement the ZMQ control ticket protocol, Unitree buttons,
DDS LowState/root freshness and recovery gates, SDK takeover, the independent
100 ms motor-command watchdog, or recurrent-thread scheduling. A stalled caller
also stalls its simulated clock. CPU success establishes neither GPU numerical
acceptance nor real-robot startup, balance, damping delivery, or emergency-stop
behavior; the TRT adapter still needs target GPU acceptance.

From the release root, run the real CPU JSONL regression with public model assets
and fixed synthetic robot/VR-5 state:

```bash
./run.sh -m unittest discover -s tests -p test_policy_lifecycle.py -v
```

For a separate MuJoCo lifecycle rollout using a prepared 50 Hz recording:

```bash
./run.sh scripts/verify_lifecycle.py data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --frame relocate --output reports/runs/lifecycle_check
```

Use a new output directory. This rollout initializes joints at default angles
and applies the simulator's `ElasticBand` during PD/WAIT and the first 10 policy
ticks, then removes it. It does not demonstrate standing up from an arbitrary
pose. The final standing gate checks 50 samples after EOF: pelvis height at least
0.65 m, tilt at most 15 degrees, and base linear speed at most 0.3 m/s. See that
run's `acceptance.json` and `trace.npz`; these thresholds are simulation checks.
The JSON request/reply loop confirms each simulated step, unlike the production
50 Hz pose PUB stream, which has no per-frame policy-consumption ACK. Production
controls and their limits are documented in [control flow](../../docs/control_flow.en.md)
([中文](../../docs/control_flow.md)).

For direct native-fixture inference, prefix the same command with `--numeric`.
Each request is `{"encoder_input":[327 values],"decoder_input":[1319 values],
"use_encoded_token":true}`. With `true`, the freshly inferred token replaces
`decoder_input[:64]`; with `false`, the supplied token remains fixed. The
response returns the actual encoder/decoder inputs, token, raw/clipped action,
all three diagnostics and a monotonically increasing `tick`. This mode does
not build a physics state/history. The release's `scripts/verify_native_cpu.py`
checks both sources and both token modes against the original 16-sample native
golden fixture. `offline/test_policy_protocol.py` checks reset/history and
invalid-input behavior.

On an NVIDIA target with the exact SDK, run production engine acceptance:

```bash
python deploy/scripts/validate_feedback_engine.py \
  --config policy/anchor1/observation_config.yaml \
  --checkpoint policy/anchor1/model_step_077000 --repo-root . \
  --encoder-backend tensorrt
```

It checks the original native fixture, TensorRT recipes, both sources, fixed
and end-to-end actions, diagnostics, graph replay and cache identity. Use
`--inspect-only` to verify package identity without a GPU. `deploy.sh` runs the
numerical validator before starting the controller; successful CPU validation
does not bypass it.

Both offline binaries and the production controller accept `--runtime-versions`
before creating DDS publishers or GPU contexts. They require ONNX Runtime
1.16.3; production also rejects TensorRT headers/runtime mismatch or a series
other than 10.13 (x86_64) / 10.3 or 10.7 (aarch64).

`deploy/deploy.sh sim` selects loopback, simulation, non-realtime
scheduling and disabled CRC validation. `deploy.sh real INTERFACE` requires an
explicit non-loopback interface and launches with FIFO priority 10 (`chrt`). The
controller then requests maximum FIFO priority for its policy worker on CPU 6,
requiring the corresponding scheduling privileges. Real deployment is outside
this validation.
