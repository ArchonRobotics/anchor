#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Display local or SSH-forwarded simulation snapshots; never step physics."""
import argparse
import time
from threading import Lock

from deploy.utils.mujoco_sim.remote_view import apply_state, load_view_model, model_signature, request_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5560")
    parser.add_argument("--viewer-context", choices=("native", "egl"), default="native")
    parser.add_argument("--support", choices=("on", "off"), help="Set virtual support and exit without opening a window")
    args = parser.parse_args()
    if args.support is not None:
        reply = request_state(args.endpoint, args.support == "on")
        print(f"Virtual support enabled={reply['support_enabled']}; sim_time={reply['sim_time']:.3f}")
        return

    import glfw
    import mujoco
    import mujoco.viewer

    if args.viewer_context == "egl":
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")
        glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.EGL_CONTEXT_API)
    model = load_view_model()
    data = mujoco.MjData(model)
    signature = model_signature(model)
    reply = request_state(args.endpoint)
    apply_state(model, data, reply, signature)
    lock = Lock()
    support, pending = reply["support_enabled"], None

    def key_callback(key):
        nonlocal pending
        if key == glfw.KEY_9:
            with lock:
                pending = not (support if pending is None else pending)

    print("Simulation view: 9 toggles virtual support; closing this window does not stop the controller.", flush=True)
    session, last_time, advanced = reply["session"], data.time, time.monotonic()
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                     show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 120, -30, 2.0
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("pelvis").id
        print(f"Virtual support enabled={support}", flush=True)
        while viewer.is_running():
            started = time.monotonic()
            with lock:
                command, pending = pending, None
            reply = request_state(args.endpoint, command, session=session)
            if reply["session"] != session or reply["sim_time"] < last_time:
                raise RuntimeError("Simulator restarted/reset; reconnect the viewer explicitly")
            if reply["sim_time"] > last_time:
                advanced = started
            elif started - advanced > 1:
                raise RuntimeError("Simulation time stopped advancing; closing stale view")
            with viewer.lock():
                apply_state(model, data, reply, signature)
            last_time = data.time
            with lock:
                if support != reply["support_enabled"]:
                    print(f"Virtual support enabled={reply['support_enabled']}", flush=True)
                support = reply["support_enabled"]
            viewer.sync()
            time.sleep(max(0, 1 / 30 - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
