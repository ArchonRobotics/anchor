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
"$release_root/.venv_collect/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 19), "Collection requires Python 3.10.19"'
uv pip sync --python "$release_root/.venv_collect/bin/python" --require-hashes --no-build \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  "$release_root/requirements-collection.lock"
uv pip check --python "$release_root/.venv_collect/bin/python"
"$release_root/run_collection.sh" "$release_root/scripts/verify_collection.py" \
  --report "$release_root/reports/collection_environment.json"
