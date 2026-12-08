#!/usr/bin/env bash
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-cpu}"
if [[ "$mode" != cpu && "$mode" != production ]]; then
  echo "Usage: $0 [cpu|production] [extra cmake configure arguments...]" >&2; exit 2
fi
if (($#)); then shift; fi
if [[ "$mode" == production ]]; then
  if [[ "$(uname -m)" == x86_64 ]]; then
    export PKG_CONFIG_PATH="$release_root/deploy/thirdparty/native/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    if [[ -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt-10.3" ]]; then
      export TensorRT_ROOT="$release_root/.deps/tensorrt-10.3"
    fi
    if [[ -z "${TensorRT_ROOT:-}" && -d "$release_root/.deps/tensorrt" ]]; then
      export TensorRT_ROOT="$release_root/.deps/tensorrt"
    fi
    if [[ -z "${CUDAToolkit_ROOT:-}" && -d "$release_root/.deps/cuda12" ]]; then
      export CUDAToolkit_ROOT="$release_root/.deps/cuda12"
    fi
  fi
  : "${TensorRT_ROOT:?Set TensorRT_ROOT to TensorRT 10.3/10.13 (x86_64) or 10.3/10.7 (Orin; /usr for system SDK)}"
fi
cmake -U 'TensorRT_*' -S "$release_root/deploy" -B "$release_root/deploy/build-$mode" \
  -DCMAKE_BUILD_TYPE=Release -DANCHOR_BUILD_PRODUCTION="$([[ "$mode" == production ]] && echo ON || echo OFF)" \
  -DBUILD_TESTS=OFF -DANCHOR_ENABLE_CANONICAL_ENCODER=OFF "$@"
cmake --build "$release_root/deploy/build-$mode" --parallel "${BUILD_JOBS:-2}"
