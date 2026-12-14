#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""PC/SSH controls for the deployment controller (local REQ/REP, no device access)."""
from __future__ import annotations

import argparse
import sys

from deploy.utils.teleop.control_client import (
    ControlClient, ControlError, DEFAULT_CONTROL_ENDPOINT, describe_reply,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("stand", "start", "pause", "status", "stop", "switch_mode", "toggle_pause"),
                        help="omit to open an interactive terminal")
    parser.add_argument("--endpoint", default=DEFAULT_CONTROL_ENDPOINT,
                        help="controller endpoint; use an SSH port forward for a remote controller")
    parser.add_argument("--timeout-ms", type=int, default=100)
    args = parser.parse_args(argv)
    if args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")

    def execute(client, action):
        try:
            reply = client.status() if action == "status" else client.command("prepare" if action == "stand" else action)
            print(describe_reply(action, reply), flush=True)
            return 0 if reply["accepted"] else 1
        except ControlError as error:
            print(f"CONTROL ERROR {action}: {error}. Query status before another START.", file=sys.stderr)
            return 1

    with ControlClient(args.endpoint, args.timeout_ms) as client:
        if args.action:
            return execute(client, args.action)
        print("Commands: stand (prepare policy standing), start (track), pause (return to standing), status, stop (latched), quit.\n"
              "This terminal does not verify physical standing. Quit does not stop the controller.", flush=True)
        while True:
            try:
                action = input("control> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nTerminal closed. No new control request was sent.")
                return 0
            if action in {"quit", "exit", "q"}:
                return 0
            if action not in {"stand", "start", "pause", "status", "stop", "switch_mode", "toggle_pause"}:
                if action:
                    print("Use stand, start, pause, status, stop, switch_mode, toggle_pause, or quit.")
                continue
            execute(client, action)


if __name__ == "__main__":
    raise SystemExit(main())
