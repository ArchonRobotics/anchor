#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$release_root/run.sh" "$release_root/scripts/sim2sim.py" "$@" --simulator isaacsim
