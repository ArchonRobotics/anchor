#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

# Install onboard dependencies and validate native inference; never start robot control.
set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
check_only=false
with_sim=false
with_pico=true
for option in "$@"; do
  case "$option" in
    --check) check_only=true ;;
    --with-sim) with_sim=true ;;
    --without-pico) with_pico=false ;;
    --help|-h) echo "Usage: $0 [--check] [--with-sim] [--without-pico]"; exit 0 ;;
    *) echo "Usage: $0 [--check] [--with-sim] [--without-pico]" >&2; exit 2 ;;
  esac
done
[[ "$(uname -m)" == aarch64 ]] || {
  echo 'setup_robot.sh requires Jetson Orin aarch64; use setup.sh on the x86_64 Pico PC.' >&2
  exit 2
}
if [[ -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt" ]]; then
  export TensorRT_ROOT="$release_root/.deps/tensorrt"
fi
export TensorRT_ROOT="${TensorRT_ROOT:-/usr}"
export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}"
export onnxruntime_ROOT="$release_root/deploy/thirdparty/onnxruntime-linux-aarch64-1.16.3"
for tool in cmake c++ pkg-config chrt /usr/bin/python3; do
  command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool" >&2; exit 1; }
done
/usr/bin/python3 - "$with_sim" "$release_root" "$with_pico" <<'PY'
import os
from pathlib import Path
import re
import struct
import sys
import sysconfig

if sys.version_info[:2] != (3, 10):
    raise SystemExit("The onboard wheelhouse requires system Python 3.10 and python3.10-venv.")
trt = Path(os.environ["TensorRT_ROOT"])
cuda = Path(os.environ["CUDAToolkit_ROOT"])
ort = Path(os.environ["onnxruntime_ROOT"])

def first_file(paths, label):
    for path in paths:
        if path.is_file():
            return path
    raise SystemExit(f"Missing {label}; install development headers/libraries. Checked: {paths}")

header = first_file([trt/"include/NvInferVersion.h", trt/"include/aarch64-linux-gnu/NvInferVersion.h"], "TensorRT headers")
version = dict(re.findall(r"^#define NV_TENSORRT_(MAJOR|MINOR)\s+(\d+)", header.read_text(), re.M))
if version.get("MAJOR") != "10" or version.get("MINOR") not in {"3", "7"}:
    raise SystemExit("Orin requires TensorRT 10.3 or 10.7 for JetPack 6 / CUDA 12.6. Use TensorRT_ROOT=/usr for the existing system 10.3 installation. No system packages were changed.")
first_file([cuda/"include/cuda_runtime.h", cuda/"targets/aarch64-linux/include/cuda_runtime.h"], "CUDA headers")
first_file([ort/"include/onnxruntime_cxx_api.h"], "bundled ONNX Runtime headers")
if (ort/"VERSION_NUMBER").read_text().strip() != "1.16.3":
    raise SystemExit("Bundled ONNX Runtime must be 1.16.3")
libraries = [ort/"lib/libonnxruntime.so.1.16.3"]
for name in ("libnvinfer.so", "libnvinfer_plugin.so", "libnvonnxparser.so"):
    libraries.append(first_file([trt/"lib"/name, trt/"lib64"/name, trt/"lib/aarch64-linux-gnu"/name], name))
libraries.append(first_file([cuda/"lib64/libcudart.so", cuda/"targets/aarch64-linux/lib/libcudart.so"], "CUDA runtime"))
if sys.argv[3] == "true":
    libraries.append(first_file([Path("/opt/apps/roboticsservice/RoboticsServiceProcess")],
                                "XRoboToolkit ARM headless service (install the supplied deb first)"))
if sys.argv[1] == "true":
    first_file([Path(sysconfig.get_path("include"))/"Python.h"], "Python development headers (python3.10-dev)")
    libraries.append(first_file([Path(sys.argv[2])/"deploy/thirdparty/unitree_sdk2/thirdparty/lib/aarch64/libddsc.so"],
                                "bundled ARM CycloneDDS library for simulation"))
for path in libraries:
    with path.open("rb") as stream:
        header = stream.read(64)
    if len(header) != 64 or header[:6] != b"\x7fELF\x02\x01" or struct.unpack("<H", header[18:20])[0] != 183:
        raise SystemExit(f"Expected an aarch64 ELF library: {path}")
print("PASS: system/SDK architecture and version preflight. Selected input SDKs and GPU inference still require installation/validation.")
PY
[[ "$check_only" != true ]] || exit 0
wheelhouse="${ONBOARD_WHEELHOUSE:-${PICO_WHEELHOUSE:-$release_root/../dependencies/pico-wheels}}"
[[ -f "$wheelhouse/SHA256SUMS" ]] || {
  echo "Missing onboard wheelhouse: $wheelhouse. Set ONBOARD_WHEELHOUSE to the supplied ARM CPU wheelhouse (PICO_WHEELHOUSE remains supported)." >&2
  exit 1
}
(cd "$wheelhouse" && sha256sum --check --strict SHA256SUMS)
if [[ "$with_sim" == true ]]; then
  sim_wheelhouse="${SIM_WHEELHOUSE:-$release_root/../dependencies/sim-wheels}"
  [[ -f "$sim_wheelhouse/SHA256SUMS" ]] || {
    echo "Missing simulation wheelhouse: $sim_wheelhouse. Set SIM_WHEELHOUSE to dependencies/sim-wheels." >&2
    exit 1
  }
  (cd "$sim_wheelhouse" && sha256sum --check --strict SHA256SUMS)
fi
if [[ ! -x "$release_root/.venv/bin/python" ]]; then
  /usr/bin/python3 -m venv "$release_root/.venv"
fi
export ANCHOR_PYTHON="$release_root/.venv/bin/python"
"$ANCHOR_PYTHON" -c 'import platform,sys; assert sys.version_info[:2] == (3,10) and platform.machine() == "aarch64", "Use a Python 3.10 aarch64 virtual environment created on the Orin"'
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
"$ANCHOR_PYTHON" -m pip install --no-index --only-binary=:all: --find-links "$wheelhouse" \
  -r "$release_root/requirements-onboard.lock"
export PATH="$release_root/.venv/bin:$PATH"
export CMAKE_PREFIX_PATH="$("$ANCHOR_PYTHON" -m pybind11 --cmakedir)${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
if [[ "$with_pico" == true ]]; then
  "$ANCHOR_PYTHON" -m pip install --no-index --no-build-isolation --no-deps --no-cache-dir \
    "$release_root/external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64"
fi
if [[ "$with_sim" == true ]]; then
  "$ANCHOR_PYTHON" -m pip install --no-index --only-binary=:all: \
    --find-links "$wheelhouse" --find-links "$sim_wheelhouse" \
    -c "$release_root/requirements-onboard.lock" -r "$release_root/requirements-onboard-sim.lock"
  # The default source prefix points at x86 libraries. Build Python DDS against
  # the same ARM no-SHM library used by this release's native controller.
  export CYCLONEDDS_HOME="$release_root/.deps/cyclonedds-aarch64"
  mkdir -p "$CYCLONEDDS_HOME/bin"
  ln -sfn "$release_root/deploy/thirdparty/unitree_sdk2/thirdparty/include" "$CYCLONEDDS_HOME/include"
  ln -sfn "$release_root/deploy/thirdparty/unitree_sdk2/thirdparty/lib/aarch64" "$CYCLONEDDS_HOME/lib"
  "$ANCHOR_PYTHON" -m pip install --no-index --no-build-isolation --no-deps --no-cache-dir --force-reinstall \
    "$release_root/external_dependencies/cyclonedds_python" \
    "$release_root/external_dependencies/unitree_sdk2_python"
fi
"$ANCHOR_PYTHON" -m pip check
"$release_root/run.sh" - "$with_pico" <<'PY'
import sys
try:
    import numpy, scipy, zmq, joblib, yaml, torch
    if sys.argv[1] == "true":
        import xrobotoolkit_sdk
    from deploy.scripts import generate_pico_scaler_config, human_scaled_zmq_streamer
    from deploy.utils.teleop.pico_body_source import LivePicoSource
    from deploy.utils.motion_lib.human_scaled import HUMAN_SCALED_VR5_LINK_NAMES
except (ImportError, OSError) as error:
    raise SystemExit(f"Onboard dependency import failed: {error}. Check ARM libraries and libstdc++6 (SDK needs GLIBCXX_3.4.30).") from error
if torch.__version__ != "2.14.0+cpu" or torch.version.cuda is not None:
    raise SystemExit("Onboard runtime requires the supplied Torch 2.14.0+cpu wheel; native policy inference uses TensorRT GPU.")
print("PASS: onboard Torch and selected input imports. SDK was not initialized and no device connection was opened.")
PY
if [[ "$with_sim" == true ]]; then
  MUJOCO_GL=disable "$release_root/run.sh" - <<'PY'
import hashlib
from pathlib import Path
import mujoco
import numpy as np
from cyclonedds.internal import DDS
from unitree_sdk2py.utils.crc import CRC
from deploy.scripts import run_sim_loop
from deploy.utils.mujoco_sim.configs import SimLoopConfig

root = Path.cwd()
expected = root/"deploy/thirdparty/unitree_sdk2/thirdparty/lib/aarch64/libddsc.so"
loaded = Path(DDS._dll_handle._name).resolve()
if hashlib.sha256(loaded.read_bytes()).digest() != hashlib.sha256(expected.read_bytes()).digest():
    raise SystemExit(f"Python DDS does not match the native ARM library: {loaded}")
if mujoco.__version__ != "3.14.0":
    raise SystemExit("Headless simulation requires the validated MuJoCo 3.14.0 version")
crc = CRC()
values = [0, 1, 0xffffffff, 0x12345678]
assert crc._crc_ctypes(values) == crc._crc_py(values), "Unitree ARM CRC mismatch"
config = SimLoopConfig(enable_onscreen=False, enable_offscreen=False).load_wbc_yaml()
model = mujoco.MjModel.from_xml_path(str(root/config["ROBOT_SCENE"]))
data = mujoco.MjData(model)
for _ in range(10):
    mujoco.mj_step(model, data)
assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(), "Nonfinite headless physics"
print("PASS: headless MuJoCo scene/CPU physics and matching Python/native DDS. No viewer, DDS participant, controller or SDK session was started.")
PY
fi
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:$TensorRT_ROOT/lib64:$TensorRT_ROOT/lib/aarch64-linux-gnu:$CUDAToolkit_ROOT/lib64:$CUDAToolkit_ROOT/targets/aarch64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash "$release_root/scripts/build_cpp.sh" production
ctest --test-dir "$release_root/deploy/build-production" --output-on-failure
"$release_root/deploy/target/release/anchor_g1_controller" --runtime-versions
"$release_root/run.sh" deploy/scripts/validate_feedback_engine.py \
  --config "$release_root/policy/anchor_1_release_v0/observation_config.yaml" \
  --checkpoint "$release_root/policy/anchor_1_release_v0" \
  --repo-root "$release_root" --encoder-backend tensorrt
echo 'Build and target inference validation passed. Robot control has not been started.'
