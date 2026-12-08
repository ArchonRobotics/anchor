#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Read hardware SN once as root; subsequent deployment and GPU acceptance run as the normal user."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from validate_feedback_engine import (MACHINE_IDENTITY_DIRECTORY, check_identity_permissions,
                                     host_id_hash, machine_identity)


def initialize(interface: str) -> Path:
    if os.geteuid() != 0:
        raise ValueError("Run this initialization with sudo; do not run the controller as root")
    # Never turn a previous provisioning record into new hardware evidence.
    machine = machine_identity(interface, allow_provisioned=False)
    record = dict(schema="anchor_provisioned_machine_identity_v1",
                  host_id_sha256=host_id_hash(), machine=machine)
    directory = MACHINE_IDENTITY_DIRECTORY
    # Check each parent before creating/writing through it.
    for item in reversed((directory, *directory.parents)):
        if not item.exists():
            item.mkdir(mode=0o755)
        check_identity_permissions(item)
    target = directory / (machine["mac_sha256"] + ".json")
    fd, temporary = tempfile.mkstemp(prefix=".identity-", dir=directory)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(record, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="auto", help="Physical robot NIC, or auto for simulation")
    args = parser.parse_args()
    try:
        path = initialize(args.interface)
    except (OSError, ValueError) as error:
        parser.exit(1, str(error) + "\n")
    print(f"Hardware identity initialized: {path}")
    print("Now deploy as the normal user. Numerical acceptance still runs once before caching PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
