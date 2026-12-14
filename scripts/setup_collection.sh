#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "The collection lock is validated on Linux x86_64 / Python 3.10.19." >&2
  exit 1
fi
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/' >&2; exit 1; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$release_root/.cache/uv}"
if [[ ! -x "$release_root/.venv_collect/bin/python" ]]; then
  uv venv --python 3.10.19 "$release_root/.venv_collect"
fi
python="$release_root/.venv_collect/bin/python"
"$python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 19), "Collection requires Python 3.10.19"'
"$python" "$release_root/scripts/prepare_lerobot.py"
indexes=(--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
if [[ -n "${UV_FIND_LINKS:-}" && "${UV_OFFLINE:-}" =~ ^(1|true)$ ]]; then
  # A stale cached index can otherwise take precedence over local wheels.
  indexes=(--no-index)
fi
uv pip sync --python "$python" --require-hashes --no-build \
  "${indexes[@]}" \
  "$release_root/requirements-collection.lock"
uv pip check --python "$python"
"$release_root/run_collection.sh" "$release_root/scripts/verify_collection.py" \
  --report "$release_root/reports/collection_environment.json"
