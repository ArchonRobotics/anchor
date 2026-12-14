#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$release_root"
architecture="$(uname -m)"
runtime_libs="$release_root/deploy/thirdparty/unitree_sdk2/thirdparty/lib/$architecture"
if [[ "$architecture" == x86_64 ]]; then
  if [[ -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt-10.3" ]]; then
    export TensorRT_ROOT="$release_root/.deps/tensorrt-10.3"
  fi
  runtime_libs="$runtime_libs:$release_root/deploy/thirdparty/native/lib:$release_root/deploy/thirdparty/onnxruntime-linux-x64-1.16.3/lib"
  python_cmd="${ANCHOR_PYTHON:-$release_root/.venv/bin/python}"
elif [[ "$architecture" == aarch64 ]]; then
  if [[ -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt" ]]; then
    export TensorRT_ROOT="$release_root/.deps/tensorrt"
  fi
  export TensorRT_ROOT="${TensorRT_ROOT:-/usr}"
  export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}"
  runtime_libs="$runtime_libs:${onnxruntime_ROOT:-$release_root/deploy/thirdparty/onnxruntime-linux-aarch64-1.16.3}/lib:$TensorRT_ROOT/lib/aarch64-linux-gnu:$TensorRT_ROOT/lib64:$CUDAToolkit_ROOT/lib64:$CUDAToolkit_ROOT/targets/aarch64-linux/lib"
  python_cmd="${ANCHOR_PYTHON:-$release_root/.venv/bin/python}"
else
  echo "Unsupported architecture: $architecture" >&2; exit 2
fi
runtime_libs="$runtime_libs:${TensorRT_ROOT:-$release_root/.deps/tensorrt}/lib:${CUDAToolkit_ROOT:-$release_root/.deps/cuda12}/lib"
runtime_libs="$runtime_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "$architecture" == aarch64 ]]; then
  # System libraries are already in the loader cache. Forcing their directories
  # ahead of wheel RUNPATHs shadows Torch's bundled OpenBLAS on JetPack.
  IFS=: read -r -a library_entries <<< "$runtime_libs"
  runtime_libs=""
  for library_entry in "${library_entries[@]}"; do
    case "$library_entry" in
      ""|/usr/lib|/usr/lib64|/lib|/lib64|/usr/lib/aarch64-linux-gnu|/lib/aarch64-linux-gnu) continue ;;
    esac
    runtime_libs="${runtime_libs:+$runtime_libs:}$library_entry"
  done
fi
export LD_LIBRARY_PATH="$runtime_libs"
cd "$release_root"
exec "$python_cmd" "$@"
