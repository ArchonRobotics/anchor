#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

# Install only inside this release. System compiler/build packages are prerequisites.
set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(uname -m)" == x86_64 ]] || {
  echo 'This is the x86_64 Pico PC environment. On Jetson Orin use scripts/setup_robot.sh.' >&2
  exit 2
}
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
if [[ ! -x "$release_root/.venv/bin/python" ]]; then
  uv venv "$release_root/.venv" --python 3.10
fi
python="$release_root/.venv/bin/python"
uv pip sync --python "$python" "$release_root/requirements.lock"
# A stock cyclonedds Python wheel can bundle a different C ABI despite its
# 0.10.2 metadata. Build against, then carry, the same native library as C++.
export CYCLONEDDS_HOME="$release_root/external_dependencies/cyclonedds_native"
mkdir -p "$CYCLONEDDS_HOME/bin"
uv pip install --python "$python" --reinstall --no-deps \
  "$release_root/external_dependencies/cyclonedds_python"
uv pip install --python "$python" --no-build-isolation --no-deps \
  "$release_root/external_dependencies/unitree_sdk2_python"
# Optional Noitom/PNL SDK is supplied separately; see docs/noitom_sdk.md.
export CMAKE_PREFIX_PATH="$("$python" -m pybind11 --cmakedir)"
export PATH="$release_root/.venv/bin:$PATH"
uv pip install --python "$python" --no-build-isolation --no-deps \
  "$release_root/external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64"
bash "$release_root/scripts/build_cpp.sh" cpu
"$release_root/run.sh" scripts/verify_environment.py
