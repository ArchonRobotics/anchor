#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$release_root/.venv_collect/bin/python" ]]; then
  echo 'Run bash scripts/setup_collection.sh from the release directory first.' >&2
  exit 1
fi
export PYTHONPATH="$release_root:$release_root/external_dependencies/lerobot"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$release_root/.cache/huggingface_collection"
export HF_LEROBOT_HOME="$release_root/.cache/lerobot_collection"
cd "$release_root"
exec "$release_root/.venv_collect/bin/python" "$@"
