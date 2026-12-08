#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

exec bash "$(dirname "${BASH_SOURCE[0]}")/../launch.sh" isaac_sim super-anchor1_reconstruct planner "$@"
