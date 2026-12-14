# Control states and protocol

[English](control_flow.md) · [中文](control_flow.zh.md) · [Documentation](index.md)

This page describes the managed controller's status and local control API. For startup steps and buttons, use [Offline replay](offline_replay.md), [Planner](planner.md), [PN-Link](pnl.md), [Pico](pico.md) and [Switching modes](mode_switching.md).

## Controller state and launcher prompts

The JSON `state` describes the controller lifecycle:

| State | Meaning |
| --- | --- |
| `INIT` | Controller initialization is incomplete |
| `READY` | Ready to accept a standing-preparation request |
| `PREPARING` | Preparing the policy and reference before tracking |
| `WAIT_SOURCE` | Waiting for a fresh input window |
| `TRACKING` | Following the active input, including Planner IDLE |
| `STANDING` | Policy remains active with input tracking paused or awaiting selection |
| `STOPPED` | Stop is latched; restart the session to run again |

**Planner IDLE is a gait command, not a controller state.** The controller can report `TRACKING` while Planner requests no walking. `STOPPED` uses damping shutdown and does not hold policy standing.

Launcher prompts describe a separate level of the session:

| Prompt | Meaning |
| --- | --- |
| `READY_FOR_STAND` | Waiting for the operator's standing request |
| `READY_FOR_HYBRID` | Simulation is holding `STANDING` and waiting for the first PN-Link/Pico or Planner request |
| `SELECTING_MOTION` | Offline session is waiting for a library selection |
| `READY_FOR_OFFLINE` | Motion is armed; waiting for an explicit playback request |

Use `state` together with `input_mode`, `requested_run` and `source_ready`. A successful request acknowledges acceptance; query status to confirm the resulting state.

## Ports and client

| Port | Purpose | Direction |
| --- | --- | --- |
| `5556` | Reference pose windows | Producer PUB → controller SUB |
| `5557` | `robot_config` / `g1_debug` data | Controller PUB → diagnostic or collection SUB |
| `5559` | JSON v1 control | Client REQ → controller REP |

The Pico, PN-Link and offline replay launchers publish pose windows on `tcp://127.0.0.1:5556`. The controller subscribes on the same host. This setting leaves headset reception and Axis Studio UDP input unchanged.

When run directly, `deploy/scripts/human_scaled_zmq_streamer.py` and `scripts/replay_motion.py` retain their all-interface default for cross-host use. Pass `--zmq-bind-ip 127.0.0.1` to restrict publication to the local host, or specify a local interface's IPv4 address for a trusted network.

Control binds to `tcp://127.0.0.1:5559` by default. Query it from the same host:

```bash
./run.sh scripts/control.py status
```

The CLI also accepts `stand`, `start`, `pause`, `stop`, `switch_mode` and `toggle_pause`; `stand` sends protocol action `prepare`. These commands act on the running session. For a remote client, forward the control port over SSH:

```bash
ssh -N -L 5559:127.0.0.1:5559 USER@CONTROLLER_HOST
```

This forwards only control, not pose or diagnostic streams. The protocol has no built-in authentication; keep the default loopback bind when using SSH.

## Requests

Messages are single UTF-8 JSON objects, limited to 2048 bytes. Unknown fields and multipart messages are rejected.

A query has exactly two fields:

```json
{"v": 1, "action": "status"}
```

Commands contain `v`, `action`, `id`, `controller_session`, `revision` and `status_seq`. Use the session and counters from a recent status reply. `id` is a client UUID followed by `:` and a positive sequence number, up to `2^63-1`. `v=1`; counters are nonnegative integers.

| Action | Effect / applicability |
| --- | --- |
| `prepare` | Prepare policy standing and remain in `STANDING` without activating an input |
| `start` | Start or resume the selected input |
| `pause` | Cancel input tracking and return to standing once the policy is active |
| `eof` | End the current replay input and return to standing |
| `stop` | Request damping shutdown; the stopped session cannot resume |
| `switch_mode` | Switch teleoperation ↔ Planner and request the selected input; hybrid sessions only |
| `toggle_pause` | Pause or resume the selected input; hybrid sessions only |
| `planner_input` | Send movement input to the active hybrid Planner |
| `arm_offline` | Mark the selected offline motion ready to start; used by the supervisor |
| `disarm_offline` | Cancel playback readiness and return to motion selection; used by the supervisor |

`planner_input` adds one field: `input: [lateral, forward, turn, gait, stamp]`. The first three values are finite numbers in `[-1, 1]`; gait is integer `0`, `1` or `2` (IDLE, slow walk, walk). `stamp` is a strictly increasing positive int64. Center the sticks before sending a movement command. The other commands accept no extra fields.

## Reply fields

| Fields | Meaning |
| --- | --- |
| `v`, `controller_session` | Protocol version and controller instance |
| `revision`, `status_seq` | Control revision and status-reply sequence |
| `state` | Lifecycle state from the table above |
| `requested_run`, `source_ready` | Run requested; a fresh source is accepted |
| `mode_switching`, `input_mode`, `mode_epoch` | Hybrid switching enabled, selected `planner` / `teleop` input, and mode-change counter |
| `offline_selection_required`, `offline_armed` | Whether the session requires motion selection and whether a motion is armed |
| `offline_reselection_supported`, `offline_selection_ready` | Whether reselection is supported and whether the controller is ready for selection |
| `accepted`, `reason` | Request outcome and explanation |
| `id`, `duplicate` | Echoed command ID and whether this request was already handled; status queries use `id=null` |

In a hybrid session, `input_mode` names the selected input. Immediately after standing preparation, `input_mode=planner` and `requested_run=false` mean Planner is available but inactive. The first `switch_mode` starts teleoperation. When `mode_switching=false`, use the launcher's input type to distinguish standalone Planner, teleoperation and offline replay.

## Freshness, retries and interruption

All commands require the current controller session. `start`, `prepare`, `switch_mode`, `toggle_pause`, `planner_input`, `arm_offline` and `disarm_offline` also require the current revision and a status reply issued within **1 second**. The Python client uses a 0.75-second limit to leave transport margin. `pause` and `stop` accept older counters; `eof` requires the current revision.

The server retains 128 command IDs. Repeating an ID with the same body returns its original outcome and the current state without applying it again; changing that body's contents returns `id_conflict`. The Python client retries a timed-out command once with the same ID and body. A missing reply leaves the outcome uncertain: obtain status before deciding on another command.

Pose freshness is checked separately from control replies. Input loss cancels tracking and returns to standing while the controller remains healthy; it does not automatically authorize resumption. Persistent supervisor communication loss follows the session's stop path.
