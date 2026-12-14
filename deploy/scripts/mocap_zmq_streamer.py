# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Deployment-only helpers extracted from the S0 runtime."""

from __future__ import annotations

import ipaddress

import socket

import threading

import time

import numpy as np

import zmq

from deploy.utils.teleop.constants import BVH_NUM_JOINTS, BVH_PARENT_INDICES

from deploy.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

BVH_R_INDEX_CHAIN = [21, 22, 23]  # RightHandIndex1/2/3, parent: RightInHandIndex(20)


BVH_L_INDEX_CHAIN = [44, 45, 46]  # LeftHandIndex1/2/3, parent: LeftInHandIndex(43)


_INDEX_FLEXION_MAX = 1.8


_DEBUG = False


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a wxyz quaternion to a 3×3 rotation matrix."""
    w, x, y, z = q.astype(np.float64)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _compute_bvh_fk(
    local_positions: np.ndarray,
    local_rotations_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics on the 59-joint BVH skeleton.

    Args:
        local_positions: (59, 3) in cm, local offsets.
        local_rotations_wxyz: (59, 4) wxyz quaternions.

    Returns:
        world_positions: (59, 3) cm.
        world_rotations: (59, 3, 3) rotation matrices.
    """
    n = BVH_NUM_JOINTS
    world_pos = np.zeros((n, 3), dtype=np.float64)
    world_rot = np.zeros((n, 3, 3), dtype=np.float64)

    for i in range(n):
        local_rot = _quat_wxyz_to_matrix(local_rotations_wxyz[i])
        p = BVH_PARENT_INDICES[i]
        if p < 0:
            world_rot[i] = local_rot
            world_pos[i] = local_positions[i]
        else:
            world_rot[i] = world_rot[p] @ local_rot
            world_pos[i] = world_pos[p] + world_rot[p] @ local_positions[i]

    return world_pos, world_rot


_index_rest_flexion: dict[str, float] | None = None


def _chain_flexion_raw(chain: list[int], world_rot_bvh: np.ndarray) -> float:
    """Sum the total local-rotation angle along a finger joint chain."""
    total = 0.0
    for idx in chain:
        parent = BVH_PARENT_INDICES[idx]
        local_rot = world_rot_bvh[parent].T @ world_rot_bvh[idx]
        angle = np.arccos(np.clip((np.trace(local_rot) - 1.0) / 2.0, -1.0, 1.0))
        total += angle
    return total


def _compute_index_triggers(
    world_rot_bvh: np.ndarray,
) -> tuple[float, float]:
    """Compute left/right trigger values from BVH index-finger flexion.

    On the first call, records the rest-pose flexion as a baseline and
    subtracts it from subsequent readings so the trigger reads ~0 when
    fingers are relaxed.
    Returns (left_trigger, right_trigger) each in [0, 1].
    """
    global _index_rest_flexion

    l_flex = _chain_flexion_raw(BVH_L_INDEX_CHAIN, world_rot_bvh)
    r_flex = _chain_flexion_raw(BVH_R_INDEX_CHAIN, world_rot_bvh)

    if _index_rest_flexion is None:
        _index_rest_flexion = {"left": l_flex, "right": r_flex}
        if _DEBUG:
            print(f"[DEBUG] Index-finger rest-pose baseline: L={l_flex:.4f} R={r_flex:.4f} rad")

    l_delta = max(0.0, l_flex - _index_rest_flexion["left"])
    r_delta = max(0.0, r_flex - _index_rest_flexion["right"])

    left_trigger = float(np.clip(l_delta / _INDEX_FLEXION_MAX, 0.0, 1.0))
    right_trigger = float(np.clip(r_delta / _INDEX_FLEXION_MAX, 0.0, 1.0))

    return left_trigger, right_trigger


def reset_hand_rest_baselines() -> None:
    """Clear the cached finger-flexion rest baseline so the next reading re-zeros.

    ``_compute_index_triggers`` records a one-time rest pose on first use and
    subtracts it so a relaxed hand reads ~0.  Call this between independent
    motions (e.g. batch eval) so each motion re-zeros from its own first frame
    instead of inheriting the first motion's baseline.  (Full-hand mode has no
    global baseline: ``DexHandRetargeter`` keeps its own per-instance state,
    reset via its ``reset()`` method.)
    """
    global _index_rest_flexion
    _index_rest_flexion = None


TRUSTED_SOURCE_NETWORKS = (ipaddress.ip_network("192.168.123.0/24"),)


class SourceFilteredRelay:
    """Forward only trusted senders' UDP datagrams to a loopback port.

    MocapApi's receiving modes cannot express "take the suit on that PC only":
    ``SetSettingsUDP`` binds a local port and accepts whatever arrives on it,
    and ``SetSettingsUDPEx`` picks the local *bind* address, not the peer. (The
    SDK's directed modes, ``SetSettingsTCP`` / ``SetSettingsUDPServer``, do
    restrict to one peer, but they need Axis Studio switched to the matching
    server mode.) So the filter sits in front of the SDK instead: this relay
    owns the public port, drops every datagram whose source address is neither
    ``source_ip`` nor inside ``trusted_networks``, and hands the survivors to
    the SDK over loopback. Axis Studio pushes BVH frames without any handshake,
    so relaying them is transparent.
    """

    _BUF = 65535
    # A generous receive buffer so a GIL stall in this thread queues frames in
    # the kernel instead of dropping them.
    _RCVBUF = 4 << 20
    _REPORT_EVERY_S = 5.0
    # Closing a socket does not interrupt another thread blocked in recvfrom,
    # so the read wakes up on its own to notice stop() (and to keep the drop
    # report ticking when the rejected sender goes quiet).
    _POLL_S = 0.5

    def __init__(
        self,
        source_ip: str,
        udp_port: int,
        trusted_networks=TRUSTED_SOURCE_NETWORKS,
    ) -> None:
        self._source_ip = source_ip
        self._udp_port = udp_port
        self._trusted = tuple(trusted_networks)
        # Verdict per sender address, so the pump thread parses each one once
        # instead of on every datagram. Keyed by the peers that actually reach
        # this port, i.e. bounded by the LAN.
        self._verdicts: dict[str, bool] = {}
        self._sock: socket.socket | None = None
        self._out: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self.sdk_port = 0  # loopback port the SDK is pointed at, set by start()

    def accepts(self, ip: str) -> bool:
        """True for the pinned sender and for the always-trusted subnets."""
        verdict = self._verdicts.get(ip)
        if verdict is None:
            try:
                addr = ipaddress.ip_address(ip)
            except ValueError:
                addr = None
            verdict = ip == self._source_ip or (
                addr is not None and any(addr in net for net in self._trusted)
            )
            self._verdicts[ip] = verdict
        return verdict

    def describe_filter(self) -> str:
        nets = ", ".join(str(net) for net in self._trusted)
        return f"{self._source_ip} (+ {nets})" if nets else self._source_ip

    def start(self) -> None:
        # Reserve a free loopback port for the SDK. The SDK binds it moments
        # later in the same startup path, and a collision would surface as its
        # own loud bind error rather than as silent data loss.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 0))
            self.sdk_port = probe.getsockname()[1]

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self._RCVBUF)
        except OSError:
            pass  # best effort; the default buffer still works
        self._sock.bind(("", self._udp_port))
        self._sock.settimeout(self._POLL_S)
        self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._running = True
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        accepted = 0
        dropped: dict[str, int] = {}
        announced = False
        last_report = time.monotonic()
        while self._running:
            try:
                data, addr = self._sock.recvfrom(self._BUF)
            except socket.timeout:
                addr = None  # idle tick; fall through to the drop report
            except OSError:
                break  # socket closed by stop()
            if addr is None:
                pass
            elif self.accepts(addr[0]):
                accepted += 1
                self._out.sendto(data, ("127.0.0.1", self.sdk_port))
                if not announced:
                    # The actual sender, not the filter: with the wired subnet
                    # exempt it is no longer necessarily --source-ip, and which
                    # link the suit came in on is exactly what one wants to see.
                    print(f"[mocap_zmq] first mocap packet from {addr[0]}")
                    announced = True
            else:
                dropped[addr[0]] = dropped.get(addr[0], 0) + 1
            # Name the rejected senders: the common failure is pointing the
            # filter at the wrong PC, which otherwise just looks like a dead
            # suit. Only logged while frames are actually being rejected.
            now = time.monotonic()
            if dropped and now - last_report >= self._REPORT_EVERY_S:
                senders = ", ".join(f"{ip}×{n}" for ip, n in sorted(dropped.items()))
                print(
                    f"[mocap_zmq] --source-ip {self.describe_filter()}: ignored packets "
                    f"from {senders} (accepted {accepted} so far)"
                )
                dropped.clear()
                last_report = now

    def stop(self) -> None:
        self._running = False
        for sock in (self._sock, self._out):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class AxisStudioStream:
    """Receives live BVH skeleton data from Axis Studio over UDP.

    ``source_ip`` restricts the stream to one sender — see SourceFilteredRelay.
    """

    def __init__(self, udp_port: int = 7012, source_ip: str = "") -> None:
        self._udp_port = udp_port
        self._source_ip = source_ip.strip()
        self._relay: SourceFilteredRelay | None = None
        self._app: MCPApplication | None = None
        self._avatar: MCPAvatar | None = None
        self._running = False

    def start(self) -> None:
        try:
            from mocap_api import MCPApplication, MCPBvhRotation, MCPSettings
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "PNL/Axis input requires the separately supplied Noitom MocapApi SDK. "
                "Install the matching Python package and native library; see docs/noitom_sdk.md."
            ) from error

        self._app = MCPApplication()
        settings = MCPSettings()
        if self._source_ip:
            self._relay = SourceFilteredRelay(self._source_ip, self._udp_port)
            self._relay.start()
            # Everything reaching the SDK has already passed the source check.
            # UDPEx pins its socket to loopback so nothing on the LAN can reach
            # around the filter; builds without that entry point fall back to
            # the port-only setter (the relay still filters).
            try:
                settings.SetSettingsUDPEx("127.0.0.1", self._relay.sdk_port)
            except (AttributeError, RuntimeError):
                settings.set_udp(self._relay.sdk_port)
        else:
            settings.set_udp(self._udp_port)
        settings.set_bvh_rotation(MCPBvhRotation.ZXY)
        self._app.set_settings(settings)
        self._app.open()
        self._running = True
        source = f", only from {self._relay.describe_filter()}" if self._relay else ""
        print(f"Axis Studio stream started on UDP port {self._udp_port}{source}")

    def stop(self) -> None:
        self._running = False
        if self._app is not None:
            self._app.close()
            print("Axis Studio stream closed")
        if self._relay is not None:
            self._relay.stop()

    def poll(self) -> bool:
        """Poll for new events. Returns True if avatar data was updated."""
        if self._app is None:
            return False
        from mocap_api import MCPAvatar, MCPEventType

        updated = False
        for evt in self._app.poll_next_event():
            if evt.event_type == MCPEventType.AvatarUpdated:
                self._avatar = MCPAvatar(evt.event_data.avatar_handle)
                updated = True
        return updated

    def get_skeleton(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Get local positions and wxyz quaternions for the 59-joint BVH skeleton.

        Returns:
            (local_positions, local_rotations_wxyz) each (59, 3) and (59, 4),
            or None if no avatar data is available.
        """
        if self._avatar is None:
            return None

        joints = self._avatar.get_joints()
        if len(joints) != BVH_NUM_JOINTS:
            return None

        pos = np.zeros((BVH_NUM_JOINTS, 3), dtype=np.float32)
        quat = np.zeros((BVH_NUM_JOINTS, 4), dtype=np.float32)
        for i, joint in enumerate(joints):
            pos[i] = joint.get_local_position()
            quat[i] = joint.get_local_rotation()

        return pos, quat

    def get_joint_names(self) -> tuple[str, ...] | None:
        """Return MocapApi's current avatar joint order for calibration checks."""
        if self._avatar is None:
            return None
        return tuple(str(joint.get_name()) for joint in self._avatar.get_joints())


def _send_skeleton(
    sock: zmq.Socket, local_positions: np.ndarray, local_rotations_wxyz: np.ndarray
) -> None:
    """Publish the raw BVH skeleton for run_data_exporter (--record-skeleton).

    Exactly as Noitom's MocapApi delivered it this frame (local offsets in cm +
    local wxyz quaternions, BVH ZXY frame), before any BVH→SMPL processing. Its
    own 'skeleton' topic keeps the C++ robot-control consumer (which only
    subscribes to 'pose') untouched; a record-only channel needs just the latest
    single frame, no sliding window.
    """
    sock.send(
        pack_pose_message(
            {
                "noitom_skeleton_position": local_positions.astype(np.float32),
                "noitom_skeleton_rotation": local_rotations_wxyz.astype(np.float32),
            },
            topic="skeleton",
            version=3,
        )
    )


