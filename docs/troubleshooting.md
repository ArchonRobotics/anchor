# Troubleshooting

[English](troubleshooting.md) · [中文](troubleshooting.zh.md) · [Documentation](index.md)

```bash
./run.sh scripts/teleop.py status
./run.sh scripts/teleop.py stop
```

Use the same installation that started the session. Actual startup takes control and runs default-angle PD/standing preparation;
the robot may move before tracking is requested. Have onsite support and emergency stop ready **before startup**.
Pause keeps the standing policy active; STOP uses `kp=0, kd=8` damping shutdown.
Use `stop --force` only to clean up stuck processes after hardware emergency stop/actuator disable; it provides no damping.

Session logs are printed at startup, normally under `reports/teleop_*/`: `controller.log`, `pnl.log` / `pico.log`,
and optional simulation/collection logs. Numerical checks print receipt and worker-log paths.

| Symptom | Check |
| --- | --- |
| Missing production binary | Complete platform setup and build production |
| Missing file or SHA mismatch | Restore the matching resource package; do not rename files or edit hashes to bypass checks |
| Missing/invalid operator profile | Recalibrate; use the same file and convention at startup |
| SDK import failure | Install the authorized SDK in the interpreter used by `run.sh` |
| Long compile/validation | Inspect START/WAIT phase and worker logs; do not start duplicate jobs |
| Planner does not move | Check readiness, START, gait and fresh direction input / IDLE |
| Pico does not resume | Restore input, explicitly resume with Menu/Enter, and check pose-entry rejection messages |
| Port/session already in use | Stop through the installation owning the session; avoid broad process killing |

See the [validation scope](validation.md#recorded-scope) for completed checks and remaining hardware work.

## Offline status query timeouts

`Status reply delayed` means that the Python session supervisor (`scripts/teleop.py`) did not receive a timely status reply from the native controller (`anchor_g1_controller`). They communicate on the **same machine**, through `tcp://127.0.0.1:5559`. This message describes the local status channel, not the headset connection, SSH link or motor-state transport.

A supervisor status request has a 200 ms deadline. A delayed reply can reflect CPU scheduling delays or a controller input thread that is not responding promptly; the message alone does not identify the cause or establish that the controller has crashed.

- After the first timeout, the supervisor reconnects and retries **read-only status queries** for approximately two seconds. Ordinary terminal keys are discarded during recovery; **X / Ctrl+C** can still request stopping.
- If status replies recover, pending keys are cleared. Re-enter the motion ID or press the intended key again. The supervisor does not issue a new playback command on recovery.
- If replies remain unavailable, the supervisor ends the session and attempts a controlled shutdown: it requests STOP, then uses a verified own-process interrupt if necessary. A stuck controller may prevent successful shutdown; a request is not proof that damping was delivered.

The two-second window applies only to the supervisor's status-query recovery. It is not a universal grace period for all failures. The replay publisher has its own status requests and can exit on an error; controller exit, command failure or a native control watchdog can also end the session earlier. This window therefore does not guarantee continued standing or playback for two seconds.

**Damping shutdown is not standing hold.** The intended STOP command uses `kp=0, kd=8`; the robot can lose active posture support. For an ordinary return to standing, use **B / L1**. If software reports `STOP FAILED`, use the onsite hardware stop/actuator-disable procedure rather than assuming control has ended.

Inspect `supervisor_events.jsonl` (`status_timeout`, `status_recovered`, `status_unavailable`), `controller.log` and `offline.log` in the printed session log directory. Use their timestamps to distinguish a delayed status reply from a source-process or controller failure.

## Device and simulator checks

- Headset cannot connect: check the [Pico receiver](pico.md#pico-receiver-service) before calibrating.
- No PNL skeleton: check the [Noitom SDK and Axis Studio settings](noitom_sdk.md).
- Slow or missing MuJoCo rendering: use [viewer diagnostics](pico_test.md#viewer-troubleshooting).
- Isaac fails at startup: use [Vulkan diagnostics](isaac_sim2sim.md#vulkan-startup-failures).
- Resource download fails: check network connectivity, disk space and the reported download error; retry or use [offline archives](resources.md).

For a report, attach the full command, code/model identity, last START/WAIT stage and relevant logs using [Contributing](contributing.md).
