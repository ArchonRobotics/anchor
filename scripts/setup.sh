#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

# Install only inside this release. System compiler/build packages are prerequisites.
set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { echo "Usage: $0 [--with-pico]"; }
with_pico=false
for option in "$@"; do
  case "$option" in
    --with-pico) with_pico=true ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ "$(uname -m)" == x86_64 && "$(uname -s)" == Linux ]] || {
  echo 'This installer requires Linux x86_64. On G1 use scripts/setup_robot.sh.' >&2
  exit 2
}
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
python3 "$release_root/scripts/prepare_dependencies.py" "$@"
if [[ ! -x "$release_root/.venv/bin/python" ]]; then
  uv venv "$release_root/.venv" --python 3.10
fi
python="$release_root/.venv/bin/python"
# Preserve optional input packages when adding a second device to an existing install.
uv pip install --python "$python" -r "$release_root/requirements.lock"
export PATH="$release_root/.venv/bin:$PATH"
# A stock CycloneDDS wheel can bundle a different ABI despite matching metadata.
# Its build writes generated files, so build from a disposable copy.
export CYCLONEDDS_HOME="$release_root/external_dependencies/cyclonedds_native"
mkdir -p "$CYCLONEDDS_HOME/bin"
"$python" - "$release_root/external_dependencies/cyclonedds_python" <<'PY'
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    source = shutil.copytree(sys.argv[1], Path(tmp) / "cyclonedds_python",
                             ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__"))
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, "--reinstall", "--no-deps",
                    str(source)], check=True)
PY
uv pip install --python "$python" --no-build-isolation --no-deps \
  "$release_root/external_dependencies/unitree_sdk2_python"
# Optional Noitom/PNL SDK is supplied separately. See docs/noitom_sdk.md.
if [[ "$with_pico" == true ]]; then
  export CMAKE_PREFIX_PATH="$("$python" -m pybind11 --cmakedir)${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  uv pip install --python "$python" --no-build-isolation --no-deps \
    "$release_root/external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64"
fi
bash "$release_root/scripts/build_cpp.sh" cpu
"$release_root/run.sh" scripts/verify_environment.py "$@"
