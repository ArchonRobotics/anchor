# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Frame sources for the PICO sparse streamer: live headset, recording replay, synthetic.

All three satisfy the same four-method contract, so the streamer loop never
branches on which one it is holding -- the same arrangement that lets
``record_mocap_raw`` and ``human_scaled_zmq_streamer`` share ``AxisStudioStream``.

``xrobotoolkit_sdk`` is imported lazily inside :meth:`LivePicoSource.start`, never
at module scope, so the replay and synthetic paths run on machines where the SDK
is not installed. That is not a convenience: the SDK is a CMake/pybind build that
is absent from every venv on a plain dev box, and CI has no headset.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from deploy.utils.teleop.pico_body import (
    PICO_BODY_NUM_JOINTS,
    PICO_BODY_PARENT_INDICES,
)

DEFAULT_ROBOTICS_SERVICE = "/opt/apps/roboticsservice/runService.sh"

# Proxy variables Qt honours for *every* socket it opens (qnetworkproxy_generic:
# http_proxy / https_proxy / ftp_proxy / socks_proxy, then all_proxy; either
# case). With one of them set, the PC service's QTcpServer/QUdpSocket get a
# proxy engine that cannot listen, so it logs "tcp server listen failed. port:
# 63901", never sends its UDP beacon, and the headset never lists the machine
# -- while its gRPC socket (not Qt) still comes up, which is what makes the
# failure look like a network problem. Seen on the G1 NX 2026-08-25 (a shell
# proxy for GitHub/pip). no_proxy does not help: Qt never consults it for
# listening sockets. So the service is launched with these stripped.
_PROXY_ENV_NAMES = frozenset({
    "http_proxy", "https_proxy", "ftp_proxy", "socks_proxy", "all_proxy",
})


def robotics_service_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Keep the shared service independent of proxies and teleop ownership."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items()
            if k.lower() not in _PROXY_ENV_NAMES and k != "ANCHOR_TELEOP_SESSION"}


def _robotics_service_pid(executable: Path) -> int | None:
    for entry in Path("/proc").glob("[0-9]*/exe"):
        try:
            if entry.resolve(strict=True) == executable:
                return int(entry.parent.name)
        except PermissionError as error:
            try:
                name = (entry.parent / "comm").read_text().strip()
            except OSError:
                continue
            # Linux comm truncates executable names to 15 bytes.
            if name == executable.name[:15]:
                raise RuntimeError(
                    f"Cannot verify existing PICO service pid={entry.parent.name}: "
                    "permission denied reading its executable. Inspect that service "
                    "or run as its owner; refusing to launch another instance."
                ) from error
        except OSError:
            continue  # A process may exit during the scan.
    return None


def ensure_robotics_service_running(service_path: str, *, timeout_s: float = 10.0) -> int:
    """Reuse the installed executable or start it once; SDK readiness follows."""
    script = Path(service_path).expanduser().resolve()
    executable = (script.parent / "RoboticsServiceProcess").resolve()
    if not script.is_file() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError(
            f"PICO PC service is not installed at {script.parent}; "
            "install the XRoboToolkit service package for this machine's architecture."
        )
    pid = _robotics_service_pid(executable)
    if pid is not None:
        print(f"[LivePicoSource] reusing PICO PC service pid={pid}: {executable}")
        return pid
    env = robotics_service_env()
    stripped = sorted(k for k in os.environ if k not in env)
    if stripped:
        print("[LivePicoSource] starting PICO PC service without " + ", ".join(stripped))
    # The shared service must survive stopping the producer's process group.
    launcher = subprocess.Popen(["bash", str(script)], env=env, start_new_session=True)
    deadline = time.monotonic() + timeout_s
    while True:
        exit_code = launcher.poll()
        pid = _robotics_service_pid(executable)
        if pid is not None:
            print(f"[LivePicoSource] PICO PC service running pid={pid}; waiting for SDK/body data")
            return pid
        if exit_code not in (None, 0) or time.monotonic() >= deadline:
            raise RuntimeError(
                f"PICO PC service did not start: {executable}; launcher exit={exit_code}. "
                "Check the service log and target shared libraries."
            )
        time.sleep(.05)


def countdown(seconds: int, *, template: str = "[INFO] capturing in {n}…") -> None:
    """The shared pre-capture countdown: one line per second.

    Every PICO tool (operator calibration, the guided capture, the live
    streamer's startup validation) counts the same 3-beat so the operator
    learns one rhythm for "settle into position now".
    """
    for remaining in range(int(seconds), 0, -1):
        print(template.format(n=remaining), flush=True)
        time.sleep(1.0)


def pick_advancing_clock(
    readers: list[tuple[str, Callable[[], int]]],
    *,
    deadline_monotonic: float,
    settle_s: float = 0.5,
    poll_s: float = 0.01,
) -> tuple[str, Callable[[], int]]:
    """Pick the highest-preference timestamp reader that actually advances.

    ``readers`` is ordered by preference. Which timestamp call the vendor SDK
    populates varies by build/runtime: ``get_body_timestamp_ns`` ticks on some
    and reads 0 forever on others (measured on PICO 4 Ultra runtime 122.x,
    where only the per-joint ``get_body_joints_timestamp`` head entry is live),
    so the only robust contract is empirical — watch them all and keep the
    first-listed one that ticks. Once any clock advances, the rest get
    ``settle_s`` more to prove themselves so a preferred clock is not lost to a
    polling race. Raises RuntimeError when nothing advances by the deadline.
    """
    first: dict[str, int] = {}
    for name, reader in readers:
        try:
            first[name] = int(reader())
        except Exception:
            continue
    advanced: set[str] = set()
    settle_deadline: float | None = None
    while True:
        now = time.monotonic()
        for name, reader in readers:
            if name not in first or name in advanced:
                continue
            try:
                value = int(reader())
            except Exception:
                continue
            if value != 0 and value != first[name]:
                advanced.add(name)
                if settle_deadline is None:
                    settle_deadline = now + settle_s
        done = bool(advanced) and settle_deadline is not None and now >= settle_deadline
        if done or (advanced and now > deadline_monotonic):
            for name, reader in readers:
                if name in advanced:
                    return name, reader
        if now > deadline_monotonic:
            raise RuntimeError(
                "PICO body timestamp never advanced (probed: "
                + ", ".join(name for name, _ in readers)
                + "); trackers may be idle. Check that PICO Motion Tracker mode "
                "is set (Full-body) and the trackers are awake and tracking."
            )
        time.sleep(poll_s)


class AdvancingClockFollower:
    """Keep following whichever candidate timestamp reader actually advances.

    Restarting the XRT app on the headset can stall the clock that was live at
    startup and hand the stream to a different one, so the poll thread cannot
    trust :func:`pick_advancing_clock`'s one-time choice forever. The follower
    stays on the active clock while it ticks; once it has been silent for
    ``stall_s`` it watches the other candidates (in preference order) and
    switches to the first that proves it is advancing — proof needs two
    differing nonzero samples, so a frozen-but-nonzero clock is never adopted.
    Every read is guarded: a vendor getter that raises mid-disconnect counts as
    dead (0) instead of killing the caller.
    """

    def __init__(
        self,
        readers: list[tuple[str, Callable[[], int]]],
        active_name: str,
        *,
        stall_s: float = 2.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._readers = list(readers)
        by_name = dict(self._readers)
        if active_name not in by_name:
            raise ValueError(f"unknown clock {active_name!r}")
        self.active_name = active_name
        self._active_reader = by_name[active_name]
        self._stall_s = float(stall_s)
        self._time_fn = time_fn
        self._last_value = self._guarded(self._active_reader)
        self._last_advance = time_fn()
        self._probes: dict[str, int] = {}

    @staticmethod
    def _guarded(reader: Callable[[], int]) -> int:
        try:
            return int(reader())
        except Exception:
            return 0

    def read(self) -> int:
        """Latest stamp from the live clock; repeats the last stamp while stalled."""
        now = self._time_fn()
        value = self._guarded(self._active_reader)
        if value != 0 and value != self._last_value:
            self._last_value = value
            self._last_advance = now
            self._probes.clear()
            return value
        if now - self._last_advance > self._stall_s:
            for name, reader in self._readers:
                if name == self.active_name:
                    continue
                candidate = self._guarded(reader)
                previous = self._probes.get(name)
                if candidate != 0 and previous is not None and candidate != previous:
                    print(
                        f"[LivePicoSource] body clock switched: {self.active_name} "
                        f"stalled, following {name} (XRT app restarted?)"
                    )
                    self.active_name = name
                    self._active_reader = reader
                    self._last_value = candidate
                    self._last_advance = now
                    self._probes.clear()
                    return candidate
                self._probes[name] = candidate
        return self._last_value


@dataclass(frozen=True)
class PicoBodyFrame:
    """One device frame, exactly as the SDK reports it.

    ``body_timestamp_ns`` is the **body** clock, not the headset/controller packet
    clock. They are different sources: ``get_time_stamp_ns`` is the top-level
    packet stamp, while body tracking carries its own ``get_body_timestamp_ns``.
    Both ``pico_manager_thread_server`` and ``record_mocap_raw`` dedupe body poses
    on the headset clock, which drops or duplicates body frames whenever the two
    drift. Dedupe on the body clock instead.
    """

    body_poses: np.ndarray       # (24, 7) float64, [x,y,z,qx,qy,qz,qw], metres
    body_timestamp_ns: int
    left_trigger: float          # [0, 1] index-finger trigger
    right_trigger: float         # [0, 1]
    received_monotonic: float
    left_grip: float = 0.0       # [0, 1] middle-finger grip squeeze
    right_grip: float = 0.0


class PicoBodySource(Protocol):
    def start(self) -> None: ...
    def latest(self) -> PicoBodyFrame | None: ...
    def stop(self) -> None: ...
    def describe(self) -> str: ...


class PicoButtonEdges:
    """A starts, B pauses; release-to-arm and B priority are stateful."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.armed = False
        self.previous_a = self.previous_b = False

    def update(self, a, b, *, valid=True, can_start=False):
        if not valid:
            self.reset()
            return None
        a, b = bool(a), bool(b)
        rising_a, rising_b = a and not self.previous_a, b and not self.previous_b
        action = None
        if rising_b:
            action = "pause"
        elif rising_a and self.armed and can_start and not b:
            action = "start"
        if a or b:
            self.armed = False
        else:
            self.armed = True
        self.previous_a, self.previous_b = a, b
        return action


class PicoButtonController:
    """Poll buttons independently of body/calibration, with one REQ owner.

    The SDK exposes cached buttons and a packet clock, not controller validity
    or controller-specific timestamps. Clock freshness and release-to-arm do
    not establish hardware synchronization or a physical emergency stop.
    There is one pending event slot; PAUSE replaces a queued START. START is
    discarded on loss, timeout, readiness change or more than 250 ms in queue.
    """

    def __init__(self, source, endpoint, *, timeout_ms=100, report=print):
        self.source, self.endpoint = source, endpoint
        self.timeout_ms, self.report = timeout_ms, report
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = False
        self._ready_revision = 0
        self._controller_epoch = 0
        self._transport_epoch = None
        self._status = None
        self._status_at = 0.
        self._control_available = False
        self._session = None
        self._pose_authorized = False
        self._bound_session = None
        self._recovery_pause_session = None
        self._pending = None
        self._threads = []

    def set_ready(self, ready):
        """Validated body/window readiness is independent of publication."""
        with self._lock:
            if self._ready != bool(ready):
                self._ready_revision += 1
            self._ready = bool(ready)
            if not ready:
                self._disarm_locked()

    def _disarm_locked(self):
        self._pose_authorized = False
        self._recovery_pause_session = self._bound_session
        if self._pending and self._pending[0] == "start":
            self._pending = None

    def _invalidate_control_locked(self):
        self._control_available = False
        self._pose_authorized = False
        self._status = None
        self._controller_epoch += 1
        self._recovery_pause_session = self._bound_session
        if self._pending and self._pending[0] == "start":
            self._pending = None

    @property
    def control_available(self):
        """A recent reply is required even if the worker stalls unexpectedly."""
        with self._lock:
            if self._control_available and time.monotonic()-self._status_at > .5:
                self._invalidate_control_locked()
            return self._control_available and not self._stop.is_set()

    @property
    def pose_publication_allowed(self):
        if not self._body_ready():
            self.set_ready(False)
        if not self.control_available:
            return False
        with self._lock:
            return self._control_available and self._pose_authorized

    def _body_ready(self):
        frame = self.source.latest()
        with self._lock:
            ready = self._ready
        # Read the clock after the snapshot: acquisition may have published a
        # new frame between this thread's tick start and source.latest().
        return ready and frame is not None and 0 <= time.monotonic()-frame.received_monotonic <= .3

    def start(self):
        if self._threads:
            raise RuntimeError("Pico button controller already started")
        self._threads = [threading.Thread(target=self._control_loop, name="pico-control", daemon=True),
                         threading.Thread(target=self._button_loop, name="pico-buttons", daemon=True)]
        for thread in self._threads:
            thread.start()
        self.report("[PICO controls] right A = START, right B = PAUSE/return to standing; "
                    "release both before START. Buttons remain enabled with --no-triggers. "
                    "SDK buttons have no independent validity signal. "
                    f"Waiting for managed control at {self.endpoint} and a new A press before pose publication.")

    def stop(self):
        self.set_ready(False)
        self._stop.set()
        with self._lock:
            self._pending = None
            self._pose_authorized = False
        for thread in self._threads:
            thread.join(timeout=2.)
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeError("Pico control thread did not finish")

    def _button_loop(self):
        edges = PicoButtonEdges()
        previous_stamp, last_advance = None, None
        previous_epoch, previous_ready, previous_valid = None, False, False
        last_a = False
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                a, b, stamp = self.source.read_control_buttons()
                pressed_a = bool(a) and not last_a
                last_a = bool(a)
                if stamp <= 0 or (previous_stamp is not None and stamp < previous_stamp):
                    last_advance = None
                    edges.reset()
                elif previous_stamp is not None and stamp > previous_stamp:
                    last_advance = now
                previous_stamp = stamp
                valid = last_advance is not None and now-last_advance <= .3
                body_ready = self._body_ready()
                if not valid or not body_ready:
                    with self._lock:
                        if (previous_valid and not valid) or (previous_ready and not body_ready):
                            self._ready_revision += 1
                        self._disarm_locked()
                previous_valid = valid
                connected = self.control_available
                with self._lock:
                    epoch = (self._controller_epoch, self._ready_revision)
                    status = self._status
                    can_start = connected and self._recovery_pause_session is None
                if epoch != previous_epoch or (previous_ready and not body_ready):
                    edges.reset()
                previous_epoch, previous_ready = epoch, body_ready
                action = edges.update(a, b, valid=valid, can_start=body_ready and can_start)
                if pressed_a and not b and action != "start":
                    reason = ("controller packet clock is not fresh" if not valid else
                              "validated body input is not ready/fresh" if not body_ready else
                              "controller is unavailable or recovering" if not can_start else
                              "release A/B before a fresh A press")
                    self.report(f"[PICO controls] START not sent: {reason}; no START is queued")
                if action:
                    with self._lock:
                        if action == "pause":
                            self._pose_authorized = False
                        event = (action, now, epoch, status)
                        if action == "pause" or self._pending is None:
                            self._pending = event
            except Exception as error:
                edges.reset()
                previous_stamp = last_advance = None
                self.set_ready(False)
                # No exception-to-False conversion that could re-arm a held A.
                if previous_ready:
                    self.report(f"[PICO controls] button read failed; START disarmed: {error}")
                previous_ready = previous_valid = False
            self._stop.wait(.02)

    def _remember_status(self, status, transport_epoch):
        with self._lock:
            session_changed = self._session is not None and self._session != status["controller_session"]
            changed = session_changed or (self._transport_epoch is not None and
                                          self._transport_epoch != transport_epoch)
            if changed:
                self._invalidate_control_locked()
                if session_changed:
                    # A restarted controller is not owned by the old run.
                    self._bound_session = self._recovery_pause_session = None
            elif self._status is None:
                self._controller_epoch += 1
                if self._pending and self._pending[0] == "start":
                    self._pending = None
            self._session = status["controller_session"]
            self._transport_epoch = transport_epoch
            self._status, self._status_at = status, time.monotonic()
            self._control_available = not changed
            if self._bound_session == self._session and not status["requested_run"]:
                self._pose_authorized = False
                self._bound_session = None

    def _control_loop(self):
        from deploy.utils.teleop.control_client import ControlClient, ControlError, describe_reply

        next_status, last_error = 0., None
        # This thread constructs, uses, resets and closes its own REQ socket.
        with ControlClient(self.endpoint, self.timeout_ms) as client:
            while not self._stop.is_set():
                with self._lock:
                    recovery_session = self._recovery_pause_session
                    event = None if recovery_session else self._pending
                    if not recovery_session:
                        self._pending = None
                try:
                    if recovery_session:
                        if time.monotonic() < next_status:
                            self._stop.wait(.02)
                            continue
                        status = client.status()
                        self._remember_status(status, client.transport_epoch)
                        if status["controller_session"] == recovery_session:
                            reply = client.command("pause", status=status)
                            self._remember_status(reply, client.transport_epoch)
                            if reply["accepted"] and not reply["requested_run"]:
                                with self._lock:
                                    if self._recovery_pause_session == recovery_session:
                                        self._recovery_pause_session = None
                                self.report("[PICO controls] Previous session paused after control recovery; "
                                            "release A/B and press A again. Pose publication remains closed.")
                        else:
                            self.report("[PICO controls] Controller session changed; no automatic PAUSE or START "
                                        "sent to the new session. Pose publication remains closed.")
                        next_status = time.monotonic() + .2
                        last_error = None
                    elif event:
                        action, queued_at, epoch, status = event
                        if action == "start":
                            now = time.monotonic()
                            with self._lock:
                                current_epoch = (self._controller_epoch, self._ready_revision)
                                pause_pending = self._pending and self._pending[0] == "pause"
                            if (epoch != current_epoch or now-queued_at > .25 or
                                    not self.control_available or not self._body_ready() or
                                    pause_pending or self._stop.is_set()):
                                self.report("[PICO controls] START discarded; release A/B and press A again when ready")
                                continue
                            reply = client.command(action, status=status)
                        else:
                            # PAUSE does not wait for body readiness or calibration.
                            reply = client.command(action)
                        self._remember_status(reply, client.transport_epoch)
                        if (action == "start" and reply["accepted"] and reply["requested_run"] and
                                reply["reason"] == "start_requested" and
                                reply["state"] in {"PREPARING", "WAIT_SOURCE", "TRACKING"}):
                            body_ready = self._body_ready()
                            with self._lock:
                                self._bound_session = reply["controller_session"]
                                stable = (epoch == (self._controller_epoch, self._ready_revision) and
                                          self._control_available and body_ready and
                                          not (self._pending and self._pending[0] == "pause"))
                                self._pose_authorized = bool(stable)
                                if not stable:
                                    self._recovery_pause_session = self._bound_session
                        self.report("[PICO controls] " + describe_reply(action, reply))
                        next_status = time.monotonic() + .2
                        last_error = None
                    elif time.monotonic() >= next_status:
                        reply = client.status()
                        self._remember_status(reply, client.transport_epoch)
                        next_status = time.monotonic() + .2
                        last_error = None
                    else:
                        self._stop.wait(.02)
                except ControlError as error:
                    with self._lock:
                        self._invalidate_control_locked()
                    if event or str(error) != last_error:
                        self.report(f"[PICO controls] {error}; no START is queued. "
                                    "Pose publication stopped; waiting for managed control. "
                                    "After reconnection, release A/B and press A again.")
                    last_error = str(error)
                    next_status = time.monotonic() + .2


class PicoModeButtons:
    """Release-to-arm chords. Four-button STOP preempts subset chords."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.armed = False
        self.previous_menu = False
        self.chord = None
        self.chord_at = 0.
        self.fired = False
        self.four_seen = False

    def update(self, a, b, x, y, menu, *, now, valid, running):
        if not valid:
            self.reset()
            return None
        four = a and b and x and y
        if four and not self.four_seen:
            self.four_seen = True
            self.fired = True
            if running:
                return "stop"
            if self.armed:
                self.armed = False
                return "prepare"
        if not (a or b or x or y or menu):
            self.armed = True
            self.fired = self.four_seen = False
            self.chord = None
        menu_edge = menu and not self.previous_menu
        self.previous_menu = bool(menu)
        if menu_edge and self.armed and not four:
            self.armed = False
            return "toggle_pause"
        chord = ("switch_mode" if a and x and not b and not y else
                 "gait_next" if a and b and not x and not y else
                 "gait_prev" if x and y and not a and not b else None)
        if chord != self.chord:
            self.chord, self.chord_at = chord, now
        if chord and now-self.chord_at >= .12 and self.armed and not self.fired:
            self.fired = True
            self.armed = False
            return chord
        return None


class HybridPicoController(PicoButtonController):
    """One control-socket owner for chords and fresh Planner axis packets.

    Body tracking remains on the source thread. Neither planner operation nor
    STOP waits for body readiness. Losing transport closes pose publication.
    """
    def start(self):
        if self._threads:
            raise RuntimeError("Pico controls already started")
        self._threads = [threading.Thread(target=self._hybrid_loop, name="pico-hybrid", daemon=True)]
        self._threads[0].start()
        self.report("[PICO controls] four buttons: stand/STOP; A+X: switch mode; "
                    "left Menu: pause/resume; A+B / X+Y: gait; triggers unassigned.")

    def set_ready(self, ready):
        with self._lock:
            self._ready = bool(ready)
            if not ready:
                self._pose_authorized = False

    @staticmethod
    def _planner_active(status):
        return (status.get("input_mode") == "planner" and status["requested_run"]
                and status["state"] in {"WAIT_SOURCE", "TRACKING"})

    def _hybrid_loop(self):
        from deploy.utils.teleop.control_client import ControlClient, ControlError, describe_reply
        edges = PicoModeButtons()
        previous_stamp, advance_at = None, None
        last_epoch, last_session = None, None
        gait = 0
        last_error = None
        recovery_session = None
        with ControlClient(self.endpoint, self.timeout_ms) as client:
            transport_epoch = client.transport_epoch
            while not self._stop.is_set():
                try:
                    sample = self.source.read_mode_controls()
                    now = time.monotonic()
                    stamp = sample[-1]
                    if previous_stamp is not None and stamp > previous_stamp:
                        advance_at = now
                    elif stamp <= 0 or (previous_stamp is not None and stamp < previous_stamp):
                        advance_at = None
                        edges.reset()
                    previous_stamp = stamp
                    valid = advance_at is not None and now-advance_at <= .3
                    status = client.status()
                    if not status.get("mode_switching"):
                        raise ControlError("Hybrid Pico requires a hybrid controller")
                    session = status["controller_session"]
                    if recovery_session is not None:
                        if recovery_session == session and status["requested_run"]:
                            status = client.command("pause", status=status)
                        recovery_session = None
                        gait = 0
                        edges.reset()
                    if session != last_session:
                        edges.reset()
                        last_session = session
                    epoch = (status.get("mode_epoch"), status["requested_run"])
                    if epoch != last_epoch:
                        gait = 0
                        last_epoch = epoch
                    running = status["state"] not in {"INIT", "READY", "STOPPED"}
                    action = edges.update(*sample[:5], now=now, valid=valid, running=running)
                    body_ready = self._body_ready()
                    needs_body = status.get("input_mode") == "teleop"
                    if not valid or (needs_body and not body_ready):
                        if status["requested_run"]:
                            status = client.command("pause", status=status)
                        action = "stop" if action == "stop" else None
                    if action in {"gait_next", "gait_prev"}:
                        if self._planner_active(status):
                            gait = max(0, min(2, gait + (1 if action == "gait_next" else -1)))
                    elif action:
                        entering_pose = (action == "switch_mode" and status.get("input_mode") == "planner")
                        resuming_pose = (action == "toggle_pause" and not status["requested_run"] and needs_body)
                        if (entering_pose or resuming_pose) and not body_ready:
                            self.report("[PICO controls] teleop request rejected: body input not ready")
                        else:
                            status = client.command(action, status=status)
                            self.report("[PICO controls] " + describe_reply(action, status))
                    if valid and self._planner_active(status):
                        status = client.command("planner_input", status=status,
                            planner_input=[*sample[5:8], gait, stamp])
                    if client.transport_epoch != transport_epoch:
                        transport_epoch = client.transport_epoch
                        recovery_session = session
                        edges.reset()
                        with self._lock:
                            self._control_available = False
                            self._pose_authorized = False
                        self._stop.wait(.02)
                        continue
                    with self._lock:
                        self._status, self._status_at = status, time.monotonic()
                        self._control_available = True
                        self._pose_authorized = (valid and body_ready and status["requested_run"]
                                                 and status.get("input_mode") == "teleop")
                    last_error = None
                except Exception as error:
                    recovery_session = last_session
                    with self._lock:
                        self._control_available = False
                        self._pose_authorized = False
                    edges.reset()
                    if str(error) != last_error:
                        self.report(f"[PICO controls] {error}; input disarmed")
                    last_error = str(error)
                self._stop.wait(.02)


class LivePicoSource:
    """Reads body tracking from a PICO headset via the XRoboToolkit PC service."""

    def __init__(
        self,
        *,
        start_robotics_service: bool = True,
        robotics_service_path: str = DEFAULT_ROBOTICS_SERVICE,
        startup_timeout_s: float = 120.0,
        read_triggers: bool = True,
    ) -> None:
        self.start_robotics_service = start_robotics_service
        self.robotics_service_path = robotics_service_path
        self.startup_timeout_s = startup_timeout_s
        self.read_triggers = read_triggers
        self._xrt = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: PicoBodyFrame | None = None
        self._last_stamp_ns: int | None = None
        self._clock_name = ""
        self._clock: AdvancingClockFollower | None = None
        self._buttons: PicoButtonController | None = None

    def enable_buttons(self, endpoint, *, hybrid=False):
        """Configure live controls before start; calibration-only callers omit this."""
        if self._xrt is not None:
            raise RuntimeError("Configure Pico controls before starting the SDK")
        self._buttons = (HybridPicoController if hybrid else PicoButtonController)(self, endpoint)
        return self._buttons

    def read_mode_controls(self):
        sdk = self._xrt
        left, right = sdk.get_left_axis(), sdk.get_right_axis()
        return (bool(sdk.get_A_button()), bool(sdk.get_B_button()),
                bool(sdk.get_X_button()), bool(sdk.get_Y_button()),
                bool(sdk.get_left_menu_button()), float(left[0]), float(left[1]),
                float(right[0]), int(sdk.get_time_stamp_ns()))

    def read_control_buttons(self):
        if self._xrt is None:
            raise RuntimeError("Pico SDK has not started")
        return (bool(self._xrt.get_A_button()), bool(self._xrt.get_B_button()),
                int(self._xrt.get_time_stamp_ns()))

    def describe(self) -> str:
        return "live PICO body tracking (xrobotoolkit_sdk)"

    def start(self) -> None:
        try:
            import xrobotoolkit_sdk as xrt  # noqa: PLC0415 - deliberate lazy import
        except ImportError as error:
            raise RuntimeError(
                "xrobotoolkit_sdk is not installed in this interpreter, so --source live "
                "cannot run. Install it into the venv the data-collection panes use:\n"
                "  source .venv/bin/activate\n"
                "  uv pip install cmake pybind11 setuptools\n"
                '  export CMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)"\n'
                "  uv pip install --no-build-isolation -e "
                "external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64/\n"
                "Use --source synthetic or --source npz to run without a headset."
            ) from error
        if self.start_robotics_service:
            ensure_robotics_service_running(self.robotics_service_path)

        xrt.init()
        self._xrt = xrt
        if self._buttons is not None:
            required = ["get_A_button", "get_B_button", "get_time_stamp_ns"]
            if isinstance(self._buttons, HybridPicoController):
                required += ["get_X_button", "get_Y_button", "get_left_menu_button",
                             "get_left_axis", "get_right_axis"]
            for name in required:
                if not callable(getattr(xrt, name, None)):
                    raise RuntimeError(f"Pico SDK is missing required control API {name}")
            # Starts before the blocking body wait/calibration. A PAUSE remains
            # readable when body frames stop or the producer is validating.
            self._buttons.start()

        # is_body_data_available() is a sticky latch: the SDK sets it true on the
        # first body packet and never clears it, so it says "yes" forever after,
        # including through a disconnect. It is therefore usable to detect the
        # FIRST packet and nothing else -- staleness is measured from the body
        # timestamp, both here and in the streamer loop.
        started = time.monotonic()
        deadline = started + self.startup_timeout_s
        last_notice = 0.0
        while not xrt.is_body_data_available():
            now = time.monotonic()
            if now > deadline:
                raise RuntimeError(
                    f"No PICO body data within {self.startup_timeout_s:.0f}s. Check that "
                    "the headset app is connected (status WORKING), that Tracking is set "
                    "to Head + Controller, and that Pico Motion Tracker is set to Full body."
                )
            if now - last_notice > 5.0:
                print(
                    "[LivePicoSource] waiting for the headset app to stream body data… "
                    f"({now - started:.0f}s; (re)starting the XRT app now is fine)"
                )
                last_notice = now
            time.sleep(0.1)

        # Require a body-side clock to actually advance, so we never publish a
        # frame captured before the trackers settled. Preference order: the
        # dedicated body clock, then the per-joint body timestamps (the only
        # live one on some runtimes), then the headset packet clock as a last
        # resort — with the packet clock, body poses may repeat between body
        # updates, which matches pico_skeleton_record's behaviour.
        readers: list[tuple[str, Callable[[], int]]] = [
            ("get_body_timestamp_ns", lambda: int(xrt.get_body_timestamp_ns())),
        ]
        if hasattr(xrt, "get_body_joints_timestamp"):
            readers.append(
                (
                    "get_body_joints_timestamp",
                    lambda: int(max(xrt.get_body_joints_timestamp())),
                )
            )
        readers.append(("get_time_stamp_ns", lambda: int(xrt.get_time_stamp_ns())))
        self._clock_name, _ = pick_advancing_clock(readers, deadline_monotonic=deadline)
        if self._clock_name != "get_body_timestamp_ns":
            print(
                f"[LivePicoSource] body clock fallback: {self._clock_name} "
                "(get_body_timestamp_ns is not populated on this SDK/runtime)"
            )
        # The poll thread follows the clock rather than pinning it: an XRT app
        # restart on the headset can stall the startup choice and hand the
        # stream to a different timestamp source. The headset packet clock is
        # never switched TO mid-run (only kept if it was the startup choice):
        # it ticks while the body stream is down, which would turn a real body
        # stall into endlessly repeated poses no staleness check can see.
        follow = [
            (name, reader)
            for name, reader in readers
            if name != "get_time_stamp_ns" or name == self._clock_name
        ]
        self._clock = AdvancingClockFollower(follow, self._clock_name)

        self._thread = threading.Thread(target=self._run, name="pico-body", daemon=True)
        self._thread.start()

    def _controller_inputs(self) -> tuple[float, float, float, float]:
        """(left_trigger, right_trigger, left_grip, right_grip), each in [0, 1].

        Each PICO controller carries two analog squeezes: the index-finger
        trigger and the middle-finger grip; the SDK reports both.
        """
        if not self.read_triggers:
            return 0.0, 0.0, 0.0, 0.0
        # The trigger/grip getters have no guard in the vendor binding and
        # raise when no controller is paired -- which is the normal state for a
        # trackers-only body-tracking session.
        try:
            return (
                float(np.clip(self._xrt.get_left_trigger(), 0.0, 1.0)),
                float(np.clip(self._xrt.get_right_trigger(), 0.0, 1.0)),
                float(np.clip(self._xrt.get_left_grip(), 0.0, 1.0)),
                float(np.clip(self._xrt.get_right_grip(), 0.0, 1.0)),
            )
        except Exception:
            return 0.0, 0.0, 0.0, 0.0

    def _run(self) -> None:
        while not self._stop.is_set():
            stamp_ns = self._clock.read()
            if stamp_ns == 0 or stamp_ns == self._last_stamp_ns:
                time.sleep(0.001)
                continue
            try:
                poses = np.asarray(self._xrt.get_body_joints_pose(), dtype=np.float64)
            except Exception:
                # Mid-disconnect (an XRT app restart) the vendor getters can
                # raise; count it as "no frame yet" so this thread survives to
                # see the reconnect instead of dying and freezing latest().
                time.sleep(0.05)
                continue
            if poses.shape != (PICO_BODY_NUM_JOINTS, 7) or not np.isfinite(poses).all():
                time.sleep(0.001)
                continue
            self._last_stamp_ns = stamp_ns
            left, right, left_grip, right_grip = self._controller_inputs()
            frame = PicoBodyFrame(
                body_poses=poses,
                body_timestamp_ns=stamp_ns,
                left_trigger=left,
                right_trigger=right,
                received_monotonic=time.monotonic(),
                left_grip=left_grip,
                right_grip=right_grip,
            )
            with self._lock:
                self._latest = frame

    def latest(self) -> PicoBodyFrame | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        if self._buttons is not None:
            self._buttons.stop()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                raise RuntimeError("Pico body thread did not finish")
        if self._xrt is not None:
            # The vendor SDK owns native threads; Python thread shutdown alone
            # leaves them joinable at process exit and can trigger std::terminate.
            self._xrt.close()
            self._xrt = None


def device_fps(timestamp_ns: np.ndarray) -> float:
    """Mean rate over a device-timestamp array (0.0 if fewer than 2 frames)."""
    if timestamp_ns.size < 2 or timestamp_ns[-1] <= timestamp_ns[0]:
        return 0.0
    return float((timestamp_ns.size - 1) / ((timestamp_ns[-1] - timestamp_ns[0]) * 1e-9))


def pico_raw_pose_block(joints: list) -> np.ndarray:
    """One frame's ``Body.joints`` list as a (24, 7) float32 pose block."""
    rows = [[float(value) for value in joint["p"].split(",")] for joint in joints]
    widths = sorted({len(row) for row in rows})
    if len(rows) != PICO_BODY_NUM_JOINTS or widths != [7]:
        raise ValueError(
            f"expected {PICO_BODY_NUM_JOINTS} joints of 7 floats [x,y,z,qx,qy,qz,qw], "
            f"got {len(rows)} joints with widths {widths}"
        )
    return np.asarray(rows, dtype=np.float32)


def load_pico_raw_txt_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Read a headset ``trackingData_*.txt`` dump into the npz take's key layout.

    XRoboToolkit's own **Record** button writes
    ``/sdcard/Download/trackingData_<date>_<time>.txt`` -- one JSON object per
    XR frame (~90 Hz), the exact payload its PC service hands to the SDK. No
    headset, no PC service and no SDK are involved in reading one back.

    Only the lines carrying a ``Body`` block hold a skeleton: a dump recorded
    with the headset off the head streams ``appState`` heartbeats and nothing
    else. Frames are deduplicated on ``timeStampNs``, the same device clock the
    live capture path dedupes on, and a partial trailing line (the dump was cut
    mid-write) is counted and skipped rather than failing the load.

    The per-joint ``va``/``wva`` fields are deliberately ignored: joints 0-6
    carry uninitialised values and the rest repeat one broadcast value, so they
    are not per-joint velocities in the first place.
    """
    path = Path(path)
    frames: list[np.ndarray] = []
    stamps: list[int] = []
    triggers: list[tuple[float, float]] = []
    grips: list[tuple[float, float]] = []
    lines = body_lines = malformed = 0
    last_stamp: int | None = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            lines += 1
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            joints = (record.get("Body") or {}).get("joints")
            if not joints:
                continue
            body_lines += 1
            stamp = int(record.get("timeStampNs", 0))
            if stamp == last_stamp:
                continue
            last_stamp = stamp
            frames.append(pico_raw_pose_block(joints))
            stamps.append(stamp)
            controller = record.get("Controller") or {}
            left = controller.get("left") or {}
            right = controller.get("right") or {}
            triggers.append(
                (float(left.get("trigger", 0.0)), float(right.get("trigger", 0.0)))
            )
            grips.append((float(left.get("grip", 0.0)), float(right.get("grip", 0.0))))

    if not frames:
        raise ValueError(
            f"{path}: no line carries a 'Body' block "
            f"({lines} lines, {malformed} malformed) -- the dump was recorded without "
            "body tracking (a headset left off the head streams appState only)"
        )

    timestamp_ns = np.asarray(stamps, dtype=np.int64)
    meta = {
        "device": "pico",
        "sdk": "xrobotoolkit",
        "source": "pico_raw",
        "source_file": str(path),
        "layout": "smpl24 global [x,y,z,qx,qy,qz,qw] per joint, Unity frame (Y-up), metres",
        "num_joints": PICO_BODY_NUM_JOINTS,
        "duration_s": float((timestamp_ns[-1] - timestamp_ns[0]) * 1e-9),
        "fps_estimate": device_fps(timestamp_ns),
        "lines": lines,
        "body_frames": body_lines,
        "duplicate_frames": body_lines - len(frames),
        "malformed_lines": malformed,
        "triggers": "left/right index-finger trigger in [0,1], read off each kept frame",
        "grips": "left/right middle-finger grip squeeze in [0,1], same sampling",
        "notes": "XRoboToolkit device-state JSONL written by the headset's Record "
        "button (/sdcard/Download/trackingData_*.txt); per-joint va/wva ignored.",
    }
    return {
        "body_pose": np.stack(frames),
        "timestamp_ns": timestamp_ns,
        "triggers": np.asarray(triggers, dtype=np.float32),
        "grips": np.asarray(grips, dtype=np.float32),
        "meta": np.array(meta, dtype=object),
    }


def _pico_body_arrays_to_track(
    path: Path, data
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Shared key lookup + validation behind every PICO recording loader."""
    pose_key = next((key for key in ("body_joints_pose", "body_pose", "raw_body") if key in data), None)
    if pose_key is None:
        raise ValueError(
            f"{path} has no 'body_joints_pose'/'body_pose'/'raw_body' array; it is "
            "not a PICO recording. Record one with record_pico_body_raw.py or "
            "pico_skeleton_record.py record"
        )
    poses = np.asarray(data[pose_key], dtype=np.float64)
    times = None
    for time_key, to_seconds in (
        ("raw_body_timestamp_ns", 1e-9),  # pico_replay device clock
        ("timestamp_monotonic", 1.0),  # record_pico_body_raw.py
        ("timestamp_ns", 1e-9),        # pico_skeleton_record.py (body clock)
        ("time_monotonic", 1.0),       # pico_skeleton_record.py (host clock)
    ):
        if time_key in data:
            times = np.asarray(data[time_key], dtype=np.float64) * to_seconds
            break
    triggers = np.asarray(data["triggers"], dtype=np.float64) if "triggers" in data else None
    grips = np.asarray(data["grips"], dtype=np.float64) if "grips" in data else None
    if poses.ndim != 3 or poses.shape[1:] != (PICO_BODY_NUM_JOINTS, 7):
        raise ValueError(
            f"PICO recording must be [N,{PICO_BODY_NUM_JOINTS},7], got {poses.shape}"
        )
    if len(poses) < 2:
        raise ValueError("PICO recording needs at least 2 frames to replay")
    if pose_key == "raw_body" and (times is None or times.shape != (len(poses),)):
        raise ValueError("raw_body requires one device timestamp per frame")
    if times is None or len(times) != len(poses):
        times = np.arange(len(poses), dtype=np.float64) / 60.0
    if pose_key == "raw_body" and (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("raw_body timestamps must increase strictly; normalize/deduplicate the capture first")
    if triggers is not None and triggers.shape != (len(poses), 2):
        triggers = None
    if grips is not None and grips.shape != (len(poses), 2):
        grips = None
    return poses, times - times[0], triggers, grips


def load_pico_body_npz(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load a recorded PICO body capture.

    Returns (poses ``(N, 24, 7)``, times ``(N,)`` s, triggers ``(N, 2)`` or
    ``None``, grips ``(N, 2)`` or ``None``). Accepts both npz schemas in the
    tree: ``record_pico_body_raw.py`` (``body_joints_pose`` +
    ``timestamp_monotonic``) and ``pico_skeleton_record.py record``
    (``body_pose`` + ``timestamp_ns`` / ``time_monotonic``). Times are seconds
    relative to the first frame; a recording without a usable clock falls back
    to a nominal 60 Hz. Triggers and grips are the per-frame left/right
    index-trigger and grip-squeeze values both recorders save; each is ``None``
    when absent (old takes, ``--no-triggers``) or malformed.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        return _pico_body_arrays_to_track(path, data)


def load_pico_body_recording(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load any on-disk shape of the raw PICO body stream, keyed by suffix.

    ``.txt`` is the dump the headset writes itself (:func:`load_pico_raw_txt_arrays`);
    anything else is an npz take (:func:`load_pico_body_npz`). Both carry the same
    device stream, so the return contract is identical and callers downstream of
    this function never branch on which shape they were handed.
    """
    path = Path(path)
    if path.suffix.lower() == ".txt":
        return _pico_body_arrays_to_track(path, load_pico_raw_txt_arrays(path))
    return load_pico_body_npz(path)


class NpzReplayPicoSource:
    """Replays a recorded PICO body capture in wall-clock time.

    Accepts every on-disk shape :func:`load_pico_body_recording` reads: the npz
    schemas both host recorders write, and the ``trackingData_*.txt`` dump the
    headset writes itself.

    Advancing a cursor against the recording's own timestamps (rather than handing
    out one frame per call) means the streamer resamples a replay exactly as it
    resamples a live device, so a replay exercises the real timing path.
    """

    def __init__(self, path: str | Path, *, loop: bool = False, speed: float = 1.0) -> None:
        self.path = Path(path)
        self.loop = loop
        self.speed = float(speed)
        if self.speed <= 0.0:
            raise ValueError("--speed must be positive")
        self._poses: np.ndarray | None = None
        self._times: np.ndarray | None = None
        self._triggers: np.ndarray | None = None
        self._grips: np.ndarray | None = None
        self._t0 = 0.0
        self._laps = 0

    def describe(self) -> str:
        count = 0 if self._poses is None else len(self._poses)
        return f"replay {self.path.name} ({count} frames, loop={self.loop}, speed={self.speed:g}x)"

    def start(self) -> None:
        self._poses, self._times, self._triggers, self._grips = load_pico_body_recording(self.path)
        self._t0 = time.monotonic()

    def latest(self) -> PicoBodyFrame | None:
        if self._poses is None or self._times is None:
            return None
        span = float(self._times[-1])
        elapsed = (time.monotonic() - self._t0) * self.speed
        if elapsed > span:
            if not self.loop or span <= 0.0:
                elapsed = span
            else:
                laps, elapsed = divmod(elapsed, span)
                self._laps = int(laps)
        index = int(np.searchsorted(self._times, elapsed, side="right")) - 1
        index = max(0, min(index, len(self._poses) - 1))
        # Offset the stamp by completed laps so a looping replay never repeats a
        # timestamp; the streamer's dedupe would otherwise treat the wrap as a stall.
        stamp_ns = int((self._laps * span + self._times[index]) * 1e9)
        return PicoBodyFrame(
            body_poses=self._poses[index],
            body_timestamp_ns=stamp_ns,
            # Recordings without a triggers/grips array (record_mocap_raw, old
            # takes, --no-triggers) replay as 0.0.
            left_trigger=(
                float(self._triggers[index, 0]) if self._triggers is not None else 0.0
            ),
            right_trigger=(
                float(self._triggers[index, 1]) if self._triggers is not None else 0.0
            ),
            received_monotonic=time.monotonic(),
            left_grip=float(self._grips[index, 0]) if self._grips is not None else 0.0,
            right_grip=float(self._grips[index, 1]) if self._grips is not None else 0.0,
        )

    def stop(self) -> None:
        self._poses = None
        self._times = None
        self._triggers = None
        self._grips = None


# Nominal SMPL-24 bone offsets for a ~1.75 m adult, in the PICO/OpenXR source
# frame (X right, Y up, Z back). Anatomical left is -X. Used only by the
# synthetic source; a real operator's proportions come from calibration.
_SYNTHETIC_OFFSETS_M = np.zeros((PICO_BODY_NUM_JOINTS, 3))
_SYNTHETIC_OFFSETS_M[1] = (-0.09, -0.06, 0.0)
_SYNTHETIC_OFFSETS_M[2] = (0.09, -0.06, 0.0)
_SYNTHETIC_OFFSETS_M[3] = (0.0, 0.12, 0.0)
_SYNTHETIC_OFFSETS_M[4] = (0.0, -0.40, 0.0)
_SYNTHETIC_OFFSETS_M[5] = (0.0, -0.40, 0.0)
_SYNTHETIC_OFFSETS_M[6] = (0.0, 0.14, 0.0)
_SYNTHETIC_OFFSETS_M[7] = (0.0, -0.41, 0.0)
_SYNTHETIC_OFFSETS_M[8] = (0.0, -0.41, 0.0)
_SYNTHETIC_OFFSETS_M[9] = (0.0, 0.14, 0.0)
_SYNTHETIC_OFFSETS_M[10] = (0.0, -0.06, -0.14)
_SYNTHETIC_OFFSETS_M[11] = (0.0, -0.06, -0.14)
_SYNTHETIC_OFFSETS_M[12] = (0.0, 0.21, 0.0)
_SYNTHETIC_OFFSETS_M[13] = (-0.07, 0.10, 0.0)
_SYNTHETIC_OFFSETS_M[14] = (0.07, 0.10, 0.0)
_SYNTHETIC_OFFSETS_M[15] = (0.0, 0.12, 0.0)
_SYNTHETIC_OFFSETS_M[16] = (-0.12, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[17] = (0.12, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[18] = (-0.27, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[19] = (0.27, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[20] = (-0.25, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[21] = (0.25, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[22] = (-0.08, 0.0, 0.0)
_SYNTHETIC_OFFSETS_M[23] = (0.08, 0.0, 0.0)

_SYNTHETIC_ROOT_HEIGHT_M = 0.92


def synthetic_body_pose(
    t: float, *, offsets: np.ndarray | None = None, motion: bool = True
) -> np.ndarray:
    """One synthetic ``(24, 7)`` device frame at time ``t`` seconds.

    Deterministic in ``t``, so it doubles as a test fixture. The motion is slow
    and small on purpose: enough to prove the chain is live end to end, not so
    much that a bad frame conversion would look plausible anyway.
    """
    offsets = _SYNTHETIC_OFFSETS_M if offsets is None else np.asarray(offsets, dtype=np.float64)
    local = np.zeros((PICO_BODY_NUM_JOINTS, 4))
    local[:, 3] = 1.0

    if motion:
        shoulder = 0.55 * (1.0 - np.cos(2.0 * np.pi * t / 6.0))   # both arms lift
        knee = 0.35 * (1.0 - np.cos(2.0 * np.pi * t / 8.0))       # gentle squat
        twist = 0.20 * np.sin(2.0 * np.pi * t / 10.0)             # torso yaw
        local[16] = Rotation.from_euler("z", -shoulder).as_quat()
        local[17] = Rotation.from_euler("z", shoulder).as_quat()
        local[18] = Rotation.from_euler("y", -0.4 * shoulder).as_quat()
        local[19] = Rotation.from_euler("y", 0.4 * shoulder).as_quat()
        local[4] = Rotation.from_euler("x", knee).as_quat()
        local[5] = Rotation.from_euler("x", knee).as_quat()
        local[7] = Rotation.from_euler("x", -knee).as_quat()
        local[8] = Rotation.from_euler("x", -knee).as_quat()
        local[3] = Rotation.from_euler("y", twist).as_quat()
        root_height = _SYNTHETIC_ROOT_HEIGHT_M - 0.12 * knee
    else:
        root_height = _SYNTHETIC_ROOT_HEIGHT_M

    position = np.zeros((PICO_BODY_NUM_JOINTS, 3))
    quaternion = np.zeros((PICO_BODY_NUM_JOINTS, 4))
    for joint, parent in enumerate(PICO_BODY_PARENT_INDICES):
        rotation = Rotation.from_quat(local[joint])
        if parent < 0:
            position[joint] = (0.0, root_height, 0.0)
            global_rotation = rotation
        else:
            parent_rotation = Rotation.from_quat(quaternion[parent])
            position[joint] = position[parent] + parent_rotation.apply(offsets[joint])
            global_rotation = parent_rotation * rotation
        quaternion[joint] = global_rotation.as_quat()
    return np.concatenate((position, quaternion), axis=1)


def scripted_body_pose(phase: str, t: float) -> np.ndarray:
    """A synthetic frame acting out one phase of the guided capture protocol.

    Exists so the capture script's analysis can be exercised end to end without a
    headset: each phase produces the motion its cross-check is looking for, with a
    known ground truth (the rig is authored in the right-handed OpenXR frame, so
    anatomical left is -X and forward is -Z).
    """
    offsets = _SYNTHETIC_OFFSETS_M
    local = np.zeros((PICO_BODY_NUM_JOINTS, 4))
    local[:, 3] = 1.0
    root = np.array([0.0, _SYNTHETIC_ROOT_HEIGHT_M, 0.0])
    root_rotation = Rotation.identity()
    ramp = float(np.clip(t / 1.5, 0.0, 1.0))  # ease in so early frames are neutral

    if phase == "left_arm":
        # left upper arm points along -X; Rz(-60 deg) swings it upward (+Y)
        local[16] = Rotation.from_euler("z", -60.0 * ramp, degrees=True).as_quat()
    elif phase == "right_arm":
        # right upper arm points along +X; Rz(+60 deg) swings it upward
        local[17] = Rotation.from_euler("z", 60.0 * ramp, degrees=True).as_quat()
    elif phase == "forward":
        root = root + np.array([0.0, 0.0, -0.6 * ramp])       # -Z is forward
    elif phase == "turn_left":
        root_rotation = Rotation.from_euler("y", 90.0 * ramp, degrees=True)

    position = np.zeros((PICO_BODY_NUM_JOINTS, 3))
    quaternion = np.zeros((PICO_BODY_NUM_JOINTS, 4))
    for joint, parent in enumerate(PICO_BODY_PARENT_INDICES):
        rotation = Rotation.from_quat(local[joint])
        if parent < 0:
            position[joint] = root
            global_rotation = root_rotation * rotation
        else:
            parent_rotation = Rotation.from_quat(quaternion[parent])
            position[joint] = position[parent] + parent_rotation.apply(offsets[joint])
            global_rotation = parent_rotation * rotation
        quaternion[joint] = global_rotation.as_quat()
    return np.concatenate((position, quaternion), axis=1)


class SyntheticPicoSource:
    """A procedural skeleton, so the whole chain runs with no headset and no capture.

    With ``scripted=True`` it follows whatever phase the caller last set via
    :meth:`set_phase`, acting out the guided capture protocol instead of the
    default idle loop.
    """

    def __init__(self, *, fps: float = 72.0, motion: bool = True, scripted: bool = False) -> None:
        self.fps = float(fps)
        self.motion = motion
        self.scripted = scripted
        self._phase = "still"
        self._phase_t0 = 0.0
        self._t0 = 0.0

    def set_phase(self, phase: str) -> None:
        """Switch the acted-out phase (scripted mode only; a no-op otherwise)."""
        self._phase = phase
        self._phase_t0 = time.monotonic()

    def describe(self) -> str:
        if self.scripted:
            return f"scripted synthetic skeleton ({self.fps:g} Hz, acts out the capture protocol)"
        return f"synthetic skeleton ({self.fps:g} Hz, motion={self.motion})"

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._phase_t0 = self._t0

    def latest(self) -> PicoBodyFrame | None:
        elapsed = time.monotonic() - self._t0
        tick = np.floor(elapsed * self.fps)
        t = float(tick) / self.fps
        if self.scripted:
            phase_t = np.floor((time.monotonic() - self._phase_t0) * self.fps) / self.fps
            poses = scripted_body_pose(self._phase, float(phase_t))
        else:
            poses = synthetic_body_pose(t, motion=self.motion)
        return PicoBodyFrame(
            body_poses=poses,
            body_timestamp_ns=int(t * 1e9),
            left_trigger=float(0.5 * (1.0 - np.cos(2.0 * np.pi * t / 6.0))),
            right_trigger=float(0.5 * (1.0 + np.cos(2.0 * np.pi * t / 6.0))),
            received_monotonic=time.monotonic(),
            # Grips oscillate on their own 4 s period so trigger and grip are
            # distinguishable in tests and replays.
            left_grip=float(0.5 * (1.0 - np.cos(2.0 * np.pi * t / 4.0))),
            right_grip=float(0.5 * (1.0 + np.cos(2.0 * np.pi * t / 4.0))),
        )

    def stop(self) -> None:
        return None


def build_source(
    kind: str,
    *,
    npz: str | Path | None = None,
    loop: bool = False,
    speed: float = 1.0,
    synthetic_fps: float = 72.0,
    start_robotics_service: bool = True,
    read_triggers: bool = True,
) -> PicoBodySource:
    if kind == "live":
        return LivePicoSource(
            start_robotics_service=start_robotics_service, read_triggers=read_triggers
        )
    if kind == "npz":
        if not npz:
            raise ValueError("--source npz requires --npz PATH")
        return NpzReplayPicoSource(npz, loop=loop, speed=speed)
    if kind == "synthetic":
        return SyntheticPicoSource(fps=synthetic_fps)
    if kind == "scripted":
        return SyntheticPicoSource(fps=synthetic_fps, scripted=True)
    raise ValueError(
        f"Unknown PICO source {kind!r}; expected live, npz, synthetic or scripted"
    )
