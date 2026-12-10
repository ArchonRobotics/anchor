# S0 / Anchor data-collection integration rules

These rules apply when adapting this release's collection APIs, examples or docs.
The deployed model in this checkout is `anchor_1_release_v0`; do not infer paths or
contracts from an older S0 checkout.

## Read and choose an integration path

1. Read [the API guide](docs/integration.md) ([中文](docs/integration.zh.md)) and
   [the collection contract](docs/data_collection.md) ([中文](docs/data_collection.zh.md)).
2. Add numeric sensors or labels to an existing S0 stream with
   `record_pico.py --extension MODULE:FACTORY`. Use
   [collection_extension.py](examples/collection_extension.py) as the factory example.
3. Use `LocalDatasetWriter` for a custom numeric schema or recording loop. It does
   not validate S0 timing, infer units, segment gaps or save automatically on close.
4. Use `FrameBuilder` to validate existing S0 packets before writing another storage
   format. Preserve the recorder's segmentation and identity checks in your loop.
5. These APIs do not supply camera/video capture, device drivers, hardware clock
   synchronization or a generic robot adapter. The core contract is 29-joint G1 at
   50 Hz; the current writer labels the robot `unitree_g1`. Explain these limits
   before implementing a different embodiment.

## Preserve the data contract

- In the S0 dataset, `action` is the 64D motion token, not the decoder's 29D motor
  action. Keep raw actions, clipped actions and final joint targets distinct.
- Keep the same-tick token, decoder input, proprioception and outputs together.
  Read joint names/order, units, quaternion order and model hashes from metadata;
  never guess them from column indices or reuse an old model path.
- Do not relabel a custom schema as `anchor_pico_collection_v1`. Full model replay
  requires the complete recorded decoder context; the two-column synthetic example
  is only a writer/reader demonstration.
- Extensions declare fixed positive vector shapes, exact NumPy dtypes, JSON metadata,
  and names under `observation.extension.` or `action.extension.`. Do not replace
  core fields. `sample(context)` reads a ready buffer without blocking on device I/O.
- Missing auxiliary data uses finite placeholders plus an explicit validity mask
  and source timestamp/clock definition. The official aggregate statistics do not
  apply that mask automatically. Never replace missing core policy data with zeros.
- Nanosecond timestamps remain int64. Compare monotonic times only within the same
  clock domain. LeRobot's `frame_index / fps` is a nominal training index, not proof
  of sensor timing. Offline replay cannot synchronize today's live sensors to old data.
- End episodes on invalid/dropped/duplicate/out-of-order packets, tick gaps or source
  time gaps. A new model/session/schema/units/order requires a new dataset.
- Explicitly save or discard pending frames before `close()`. Preserve error exits;
  saved partial data is not proof of a successful run. Never overwrite a recording.

## Implement and verify

- Run collection code with `run_collection.sh` and inference with `run.sh`. Keep
  hardware SDK dependencies out of the inference environment; update the collection
  lock deliberately when needed. Do not silently upgrade the bundled LeRobot API.
- Mark all synthetic examples as synthetic. Keep device-specific code in the user's
  adapter and document the exact point where it supplies data.
- Test dtype/shape rejection, missing-data handling, episode boundaries and official
  reader round trips. For the S0 schema, run `verify_collection.py`; independently
  check auxiliary fields against their source, because core source comparison does
  not replay extensions. For custom schemas, write a matching reader assertion.
- For H-prime datasets, use `examples/lerobot_hprime.py record/export` and
  `examples/replay_hprime.py`; preserve preparation provenance, five-point ordering
  and episode boundaries. Prepared 50 Hz time is not original device time.
- Run `examples/replay_lerobot.py` only on full compatible recordings.
  `--mode token` requires reconstructed feedback and skips Encoder inference;
  the default `--mode recorded` retains Encoder/Decoder consistency checks. Report its
  recorded-input inference result separately from a fresh physics rollout, real-time
  transport or hardware acceptance.
- Review new shipped files in `config/public_files.json`. Keep local recordings,
  weights, credentials, machine paths and generated reports out of source commits.
- Deliver runnable commands, field/clock definitions, checks actually performed and
  remaining limitations. Documentation and offline tests do not establish hardware
  acceptance; operate real devices only within the user's requested scope.
