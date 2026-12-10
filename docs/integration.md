# Data formats and APIs

[English](integration.md) · [中文](integration.zh.md) · [Documentation](index.md)

For runnable H′ input and token reconstruction routes, see [Teleoperation collection and replay](teleop_replay.md). The H′ example records independent target trajectories; `replay_lerobot.py --mode token` uses complete reconstructed-feedback recordings and skips the Encoder for numerical Decoder replay.

The collection tools save numeric state, motion tokens and policy diagnostics in LeRobot v2.1 datasets. For recording commands and the complete stream schema, see [Data collection](data_collection.md). Model tensors and lifecycle requests are described in [Model inputs and outputs](deploy_models.md) and [Control states and protocol](control_flow.md).

## Start here: users and coding agents

These APIs are a **reference implementation for custom S0 / Anchor numeric collection**.
This checkout uses the `anchor_1_release_v0` model identity and `deploy.*` Python imports;
do not reuse model paths from an older S0 checkout. Ask your agent to read the root
[AGENTS.md collection rules](../AGENTS.md), then choose an integration layer below.
These are reusable APIs, not a general SDK for arbitrary robots and sensors.

| Requirement | Reuse | Implement in your project |
| --- | --- | --- |
| Add numeric sensors or task labels to an S0 recording | `record_pico.py --extension MODULE:FACTORY` | Device input, buffering, feature and clock definitions; retain core columns |
| Write LeRobot from your own recording loop | `LocalDatasetWriter` | Frames, tasks, episode boundaries, shutdown/error handling and custom schema |
| Consume S0 packets in your own storage system | `FrameBuilder` plus your storage writer | Transport, segmentation, lifecycle and storage round-trip checks |
| Check recorded inputs against the model | `examples/replay_lerobot.py` | Full compatible recording and matching model; two synthetic columns are insufficient |
| Cameras, video, hand SDKs or hardware synchronization | No bundled capture implementation | Separate adaptation and validation; numeric hand state can be an extension vector |

The core `FrameBuilder` contract is fixed to **29-joint G1, 50 Hz and a feedback decoder**.
The writer accepts custom numeric features but currently sets `robot_type="unitree_g1"`.
A different robot requires explicit model, joint-mapping and writer-metadata changes
and validation; renaming features is insufficient.

Source entry points: [writer](../deploy/utils/data_collection/lerobot_writer.py),
[FrameBuilder and extensions](../deploy/utils/data_collection/pico_collection.py),
[complete recording loop](../scripts/record_pico.py),
[numeric format example](../examples/lerobot_body_example.py), and
[extension example](../examples/collection_extension.py).
Run commands from the repository root. `run_collection.sh` fixes its working directory
and `PYTHONPATH`; put your module at an importable location inside the checkout or
install it through your collection dependency lock. An external `PYTHONPATH` is not retained.

## Tokens, actions and joint targets

The word `action` has different meanings in the model and dataset interfaces:

| Interface / field | Width | Meaning |
| --- | --- | --- |
| Decoder ONNX output `action` | 29 | Raw policy action in model joint order |
| Dataset `action`, `action.motion_token` | 64 | Motion token copied from the decoder input |
| Dataset `action.feedback_v1.raw_action` | 29 | Same-step raw policy action |
| Dataset `action.feedback_v1.clipped_action` | 29 | Policy action clipped to ±20, before scale and offset |
| Dataset `action.feedback_v1.q_target` | 29 | Final joint-angle target in hardware joint order, radians |

The `feedback_v1` action columns above are written by the stream recorder. The offline numerical-simulation exporter uses `action.policy.raw_action`, `action.policy.clipped_action` and `action.policy.q_target` for those quantities. Read each dataset's metadata and feature schema before mapping columns.

Joint names, order, units, model identity and feedback source belong to the dataset metadata. Raw/clipped actions use model order; measured joint state and final joint targets use hardware order. The model's scale and mapping are described in [Model inputs and outputs](deploy_models.md).

## Dataset layout and reading

| Path | Contents |
| --- | --- |
| `data/` | Per-episode numeric tables |
| `meta/info.json` | Feature names, dimensions, dtypes and nominal frame rate |
| `meta/data_collection.json` | Producer, model, units, ordering and clock definitions |
| `meta/collection_report.json` | Recording report when produced by the stream recorder |

After [collection setup](data_collection.md), read a local dataset with the bundled LeRobot API. Replace the example directory with your recording:

```bash
./run_collection.sh - <<'PYCODE'
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

root = Path("data/demos/my_recording")
dataset = LeRobotDataset("local/" + root.name, root=root,
                        download_videos=False, video_backend="pyav")
row = dataset[0]
print(len(dataset), dataset.num_episodes)
print(row["observation.state"].shape, row["action"].shape)
PYCODE
```

The default nominal rate is 50 Hz. LeRobot `timestamp` is `frame_index / fps`; use original integer clock columns for timing analysis and keep episode boundaries. Compare timestamps only within the same clock domain. A simulation source's Unix time of zero means that clock is absent. Preserve int64 nanoseconds and use the underlying Arrow columns when exact float64 values matter.

## Numeric writer API

`deploy.utils.data_collection.lerobot_writer.LocalDatasetWriter` wraps the bundled LeRobot dataset API:

| API | Behavior |
| --- | --- |
| `LocalDatasetWriter(root, task, features, metadata, fps=50)` | Create a new directory and dataset |
| `add_frame(frame)` | Add NumPy vectors matching the declared features |
| `save_episode()` | Save the pending episode; return its index and length |
| `discard_episode()` | Discard unsaved rows |
| `pending_frames` | Number of unsaved rows |
| `close()` | Release the lock; raise if rows are still pending, without saving them |

Declare each feature's `dtype` and one-dimensional `shape=(width,)`, with optional `names`. Supported dtypes are `float32`, `float64`, `int32`, `int64`, `uint8`, `uint16`, `uint32` and `bool`. Frame keys, shapes and dtypes must match exactly; values must be finite. This writer handles numeric vectors, not image/video columns. Existing datasets are not overwritten or resumed.

`index`, `frame_index`, `episode_index`, `task_index`, `timestamp` and `task` are
managed by the writer/LeRobot; do not declare them as features. Even scalar features
need `(1,)` arrays, not Python floats or zero-dimensional arrays. The writer does not
check model identity, synchronization or tick continuity, and does not generate
`collection_report.json`. Direct callers own those responsibilities.

This runnable example writes one explicitly synthetic column. Replace the input loop
for real data and define units, clocks, missing values and episode boundaries. Give
custom schemas their own name; do not label them `anchor_pico_collection_v1`.

```bash
./run_collection.sh - <<'PYCODE'
from pathlib import Path
import numpy as np
from deploy.utils.data_collection.lerobot_writer import LocalDatasetWriter
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

root = Path("data/demos/custom_numeric_001")  # Choose a new directory on each run.
key = "observation.extension.example.value"
features = {key: {"dtype": "float32", "shape": (1,), "names": ["example_value"]}}
writer = LocalDatasetWriter(root, "Synthetic custom writer example", features,
                            {"schema": "my_numeric_example_v1", "synthetic": True,
                             "units": {key: "dimensionless"}}, fps=50)
try:
    for index in range(5):
        writer.add_frame({key: np.array([index], dtype=np.float32)})
    receipt = writer.save_episode()
    assert receipt["length"] == 5
finally:
    # This format demo discards an unsaved tail on error; choose a policy for your app.
    if writer.pending_frames:
        writer.discard_episode()
    writer.close()

dataset = LeRobotDataset("local/" + root.name, root=root,
                        download_videos=False, video_backend="pyav")
assert len(dataset) == 5 and dataset.num_episodes == 1
for index in range(5):
    np.testing.assert_array_equal(np.atleast_1d(dataset[index][key].numpy()),
                                  np.array([index], dtype=np.float32))
print("PASS: custom numeric writer/reader round trip")
PYCODE
```

The official reader may squeeze a one-element column into a scalar tensor; use
`np.atleast_1d` to restore the vector shape. Custom schemas need their own reader
assertions like these. `verify_collection.py --dataset` validates the full S0
recording contract, not arbitrary writer schemas.

## Recorder extensions

To add numeric fields, implement a factory and pass `--extension MODULE:FACTORY` to `scripts/record_pico.py`. Multiple extensions are supported.

| Member returned by the factory | Contract |
| --- | --- |
| `features` | Fixed numeric feature dictionary |
| `metadata` | JSON-serializable units, ordering, clock and validity definitions |
| `sample(context)` | Dictionary of NumPy arrays matching the declared keys |
| `close()` | Release adapter resources |

The factory takes no arguments. Extension names must begin with `observation.extension.` or `action.extension.` and must not collide with existing fields. `sample()` should read a prepared buffer without blocking the recorder.

`SampleContext` provides `control_tick`, `state_index`, `source_monotonic_ns`, `source_unix_ns`, `receive_monotonic_ns`, `receive_unix_ns` and `source_clock_id`. Source and receipt clocks may differ. Represent missing extension data with finite placeholders and an explicit validity field; exclude invalid values from downstream statistics.

### Run the extension before connecting hardware

The [complete factory example](../examples/collection_extension.py) adds three
columns: a synthetic tick value, validity and a producer timestamp. Its metadata
declares `synthetic=true`; it does not connect a sensor. First generate
`reports/runs/collection_source/collection_stream.jsonl` using the
[offline collection instructions](data_collection.md), then run:

```bash
./run_collection.sh scripts/record_pico.py \
  --replay reports/runs/collection_source/collection_stream.jsonl \
  --extension examples.collection_extension:make_adapter \
  --output data/demos/with_extension_001 --task "Synthetic numeric extension check"

./run_collection.sh scripts/verify_collection.py \
  --dataset data/demos/with_extension_001 \
  --source-stream reports/runs/collection_source/collection_stream.jsonl \
  --report reports/extension_check.json
```

Copy the example into your own adapter and use its `MODULE:FACTORY`. Implement SDK
or network reads separately, buffering complete samples and original timestamps in
a bounded buffer. `sample(context)` only reads a snapshot and returns arrays. The
factory takes no arguments; it can read your configuration or environment. Record
only non-secret configuration in metadata.

When replacing the synthetic sample:

1. Update feature names, units, order and metadata. Remove synthetic declarations
   only when samples are real; generated development data remains synthetic.
2. Define validity, maximum age and clock relationships. Collector monotonic time
   can measure receipt freshness on the same host, not hardware sampling alignment.
   Never subtract monotonic clocks from different hosts without an explicit mapping.
3. For absent/stale data return finite placeholders and `valid=false`, preserving
   available source timestamps. Document how unknown timestamps are represented.
   Do not omit fields or return `None`/NaN.
4. Decide whether a slow sensor sample may be reused across policy ticks. Preserve
   its original timestamp so consumers can identify reuse; do not claim 50 Hz device sampling.
5. Release threads, sockets and SDK resources in `close()`. Do not start robot control
   when importing the module or declaring features.

Extension errors affect the recording: invalid returned keys/shapes/dtypes cause
`DropFrame`, discard that policy row and end the current episode. Other unhandled
exceptions end collection with failure. Optional sensor absence should use a validity
mask rather than repeated exceptions. Official LeRobot aggregate statistics include
finite placeholders; they do not apply validity masks. Training and custom statistics
must apply the masks explicitly.

Offline `--replay` processes old packets as fast as possible. Do not pair those
packets with today's live sensor values and claim synchronization. Offline adapters
should consume sidecar data from the same capture using explicit tick/clock mappings.

## Use your own transport or storage

`FrameBuilder(config, include_hold=False)` exposes `features` and `metadata`.
`build(packet, receive_monotonic_ns, receive_unix_ns, processing_monotonic_ns=...)`
returns `(frame, SampleContext)`. The builder is stateful and checks duplicate
inference/session identity; use a separate instance per deployment session.

Start from the loop in [record_pico.py](../scripts/record_pico.py) and retain these responsibilities:

| Event | Caller responsibility |
| --- | --- |
| First `robot_config` | Create builder, extensions and writer; ignore state received before configuration |
| Subsequent `robot_config` | Call `builder.check_config(packet)`; stop on configuration/session changes and choose a new dataset |
| `g1_debug` | Capture local receipt clocks; call `build()` then `add_extensions()` |
| `DropFrame` | Finish the current episode, record the reason and skip the row; never pad/repeat core data |
| Nonconsecutive accepted ticks or producer time interval outside `(0, 40 ms]` | End the previous episode before writing the new row; the recording loop owns this check, not writer/builder |
| Save/cleanup failure or other exception | Keep a failed outcome; saved partial data does not make the run successful |
| EOF, user stop or episode-length limit | Apply an explicit tail-save policy and release resources; retain the recorder's deferred SIGINT/SIGTERM handling |

The existing transport is ZMQ SUB, port 5557 by default. Each message is **one byte
frame**: ASCII `robot_config` or `g1_debug` immediately followed by a MessagePack map,
without a delimiter. Offline JSONL uses `{"topic":"robot_config|g1_debug","data":{...}}`.
Prefer reusing `source_messages()`; do not assume multipart framing or enable CONFLATE
to conceal dropped ticks. Refer to the current producer,
[contract implementation](../deploy/utils/data_collection/pico_collection.py) and
[field reference](data_collection.md) for complete field definitions.

## Acceptance and agent task template

Start with the hardware-free writer round trip and extension example. For real
inputs, test shape/dtype rejection, missing/stale samples, tick/clock gaps, session
changes, shutdown saving and official-reader round trips. `verify_collection.py`
checks the full core contract and all numeric statistics. `--source-stream` compares
core values only; **it does not call extension factories again**. Compare auxiliary
fields against your own sensor/sidecar recordings separately.

Only recordings retaining the full compatible contract can use
[replay_lerobot.py](../examples/replay_lerobot.py) for model consistency checks. It
reuses recorded proprioception; it does not accept arbitrary custom schemas or
validate auxiliary sensors, a new closed-loop physics rollout or real-time behavior.

Give your agent this task template. It should first use existing project information
to fill gaps and ask only for information it cannot determine:

```text
Read AGENTS.md and docs/integration.md before adapting the existing collection APIs.
Integration route: extend S0 recording / custom writer / custom storage.
Input source and access: device SDK, message interface or existing buffer.
Fields: name, dtype, width, units, joint order and coordinate frame.
Clocks/validity: timestamp origin, clock_id, allowed age, missing/reused sample policy.
Episode rules, task and new output directory: specify project requirements.
Reuse the core contract where applicable. Deliver a hardware-free round-trip check,
then state device adaptation work and verification still outstanding.
```

Changes to feature dimensions, units or ordering require a new dataset. Additional collection dependencies belong in `requirements-collection.in`; follow the [lockfile instructions](../requirements-collection.md) to update the collection environment.
