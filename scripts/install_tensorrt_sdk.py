#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Install the pinned Linux x86_64 TensorRT/CUDA C++ SDK components locally."""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zipfile


RELEASE = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "tensorrt_libs.whl": (
        "https://pypi.nvidia.com/tensorrt-cu12-libs/"
        "tensorrt_cu12_libs-10.13.3.9-py2.py3-none-manylinux_2_28_x86_64.whl",
        "bf2008eca911411aa93b852825ea992de33396451ea11713a6eb97c411d3b2e9",
    ),
    "TensorRT-v10.13.3.tar.gz": (
        "https://github.com/NVIDIA/TensorRT/archive/refs/tags/v10.13.3.tar.gz",
        "8548701b2971016b823d7092804bd8870f729fcbfb7245506924d0109802cd64",
    ),
    "NvOnnxParser.h": (
        "https://raw.githubusercontent.com/onnx/onnx-tensorrt/"
        "9a9f7883dd7b8cb0a718395bac2075fab6f97da8/NvOnnxParser.h",
        "c7ddd8ad6b3cd3c0949f5ceb388851a1f1e23c2e6873196ce77af678cf7935d5",
    ),
    "ONNX_PARSER_LICENSE": (
        "https://raw.githubusercontent.com/onnx/onnx-tensorrt/"
        "9a9f7883dd7b8cb0a718395bac2075fab6f97da8/LICENSE",
        "817cd8ce0906e590de57c8a528adde71dc314d2fb8b1f9cbd5eae0bf38aa62b3",
    ),
    "cuda_runtime.whl": (
        "https://files.pythonhosted.org/packages/0d/9b/"
        "a997b638fcd068ad6e4d53b8551a7d30fe8b404d6f1804abf1df69838932/"
        "nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
    ),
    "cuda_nvcc.whl": (
        "https://files.pythonhosted.org/packages/86/0a/"
        "962e9c861541b08d62ee38a9e9776a46f75b979c75e7236fa7e09b024470/"
        "nvidia_cuda_nvcc_cu12-12.8.93-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        "2d6dc36fb7cb5ac9c0b8825bc13d193c35487a315664007287d0126531238011",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path}; remove this file and retry")


def download(path, url, expected):
    if path.exists():
        verify(path, expected)
        return
    partial = path.with_name(path.name + ".part")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        print(f"Downloading {path.name} (resume byte {offset})", flush=True)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if offset and response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Server returned an incorrect download range")
                    mode = "ab"
                elif response.status == 200:
                    mode = "wb"
                else:
                    raise ValueError(f"Unexpected download response: {response.status}")
                expected_size = int(response.headers["Content-Length"]) if "Content-Length" in response.headers else None
                with partial.open(mode) as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
                if expected_size is not None and partial.stat().st_size != expected_size + (offset if mode == "ab" else 0):
                    raise OSError("Incomplete download; retaining partial file for retry")
            verify(partial, expected)
            partial.replace(path)
            return
        except (OSError, TimeoutError, http.client.IncompleteRead):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def destination(root, relative):
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe archive path: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def unpack_wheel(archive, root, prefix, license_prefix):
    with zipfile.ZipFile(archive) as wheel:
        for name in wheel.namelist():
            if name.endswith("/"):
                continue
            if name.startswith(prefix):
                relative = name[len(prefix):]
                if relative.endswith(".py") or "builder_resource_win.so" in relative:
                    continue
            elif ".dist-info/" in name and ("license" in name.lower() or "eula" in name.lower()):
                relative = f"licenses/{license_prefix}/{Path(name).name}"
            else:
                continue
            target = destination(root, relative)
            temporary = target.with_name(target.name + ".installing")
            with wheel.open(name) as stream, temporary.open("wb") as output:
                shutil.copyfileobj(stream, output)
            temporary.replace(target)


def install(deps, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ARTIFACTS.items():
        download(cache / name, url, expected)
    trt, cuda = deps / "tensorrt", deps / "cuda12"
    trt.mkdir(parents=True, exist_ok=True)
    cuda.mkdir(parents=True, exist_ok=True)
    unpack_wheel(cache / "tensorrt_libs.whl", trt / "lib", "tensorrt_libs/", "tensorrt")
    with tarfile.open(cache / "TensorRT-v10.13.3.tar.gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.startswith("TensorRT-10.13.3/"):
                continue
            relative = member.name.removeprefix("TensorRT-10.13.3/")
            if relative.startswith("include/") or relative in {"LICENSE", "NOTICE"}:
                with archive.extractfile(member) as stream, destination(trt, relative).open("wb") as output:
                    shutil.copyfileobj(stream, output)
    shutil.copyfile(cache / "NvOnnxParser.h", trt / "include/NvOnnxParser.h")
    shutil.copyfile(cache / "ONNX_PARSER_LICENSE", trt / "ONNX_PARSER_LICENSE")
    unpack_wheel(cache / "cuda_runtime.whl", cuda, "nvidia/cuda_runtime/", "cuda_runtime")
    unpack_wheel(cache / "cuda_nvcc.whl", cuda, "nvidia/cuda_nvcc/", "cuda_nvcc")
    # CMake supports a component SDK without the nvcc compiler via version.json.
    (cuda / "version.json").write_text(json.dumps({"cuda": {"version": "12.8.90"}}) + "\n")
    for directory, names in ((trt / "lib", ("nvinfer", "nvonnxparser", "nvinfer_plugin")),
                             (cuda / "lib", ("cudart",))):
        for name in names:
            version = "12" if name == "cudart" else "10"
            target = directory / f"lib{name}.so.{version}"
            if not target.is_file():
                raise ValueError(f"Required SDK library is missing: {target}")
            link = directory / f"lib{name}.so"
            if link.is_symlink():
                link.unlink()
            elif link.exists():
                raise ValueError(f"Refusing to replace existing SDK file: {link}")
            link.symlink_to(target.name)
    manifest = {
        "tensorrt": "10.13.3.9", "cuda_runtime": "12.8.90", "cuda_nvcc_components": "12.8.93",
        "note": "C++ headers and runtime components; no CUDA compiler or GPU driver installed.",
        "sources": {name: {"url": url, "sha256": sha} for name, (url, sha) in ARTIFACTS.items()},
        "files": {str(p.relative_to(deps)): sha256(p) for root in (trt, cuda)
                  for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()},
    }
    (deps / "sdk_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TensorRT_ROOT={trt}\nCUDAToolkit_ROOT={cuda}")


def self_test():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "test.bin"
        source.write_bytes(b"pinned SDK")
        download(source, "https://invalid.example/unused", hashlib.sha256(b"pinned SDK").hexdigest())
        try:
            verify(source, "0" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError("Modified artifacts must fail validation")
        for name in ("../escape", "/tmp/escape"):
            try:
                destination(root, name)
            except ValueError:
                pass
            else:
                raise AssertionError("Archive traversal must be rejected")
        archive = root / "fixture.whl"
        with zipfile.ZipFile(archive, "w") as wheel:
            wheel.writestr("package/include/test.h", "header")
            wheel.writestr("package/__init__.py", "not needed")
            wheel.writestr("package.dist-info/licenses/LICENSE", "license")
        unpack_wheel(archive, root / "sdk", "package/", "fixture")
        assert (root / "sdk/include/test.h").read_text() == "header"
        assert (root / "sdk/licenses/fixture/LICENSE").read_text() == "license"
        assert not (root / "sdk/__init__.py").exists()
    print("SDK installer self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, default=RELEASE / ".deps")
    parser.add_argument("--cache", type=Path, help="Directory of downloaded, SHA256-verified archives")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            parser.error("This SDK is Linux x86_64 only; Orin uses its existing system TensorRT 10.3 (TensorRT_ROOT=/usr) or a JetPack TensorRT 10.7 SDK")
        install(args.deps.resolve(), (args.cache or args.deps / "downloads").resolve())
