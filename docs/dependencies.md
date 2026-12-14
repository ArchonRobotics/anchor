# Dependencies

[English](dependencies.md) · [中文](dependencies.zh.md) · [Documentation](index.md)

Follow [Installation](installation.md) for setup commands. This page lists the environments and pinned versions used by this checkout.

## Environments

| Purpose | Environment | Version source |
| --- | --- | --- |
| Deployment and MuJoCo | `.venv`, Python 3.10 | [requirements.lock](../requirements.lock) |
| Data collection, optional | `.venv_collect` | [requirements-collection.lock](../requirements-collection.lock); [collection setup](data_collection.md) |
| Isaac Sim, optional | Separate Isaac Python | [Isaac setup](isaac_sim2sim.md) |

MuJoCo replay, Planner and teleoperation use the deployment environment. Install the collection or Isaac environment only for those features.

## Pinned components

These are the repository's pinned versions, not a list of minimum supported versions.

| Component | Version |
| --- | --- |
| Deployment PyTorch | `2.14.0` |
| Collection PyTorch | `2.6.0+cpu` |
| Python ONNX Runtime | `1.23.2` |
| C++ ONNX Runtime | `1.16.3` |
| MuJoCo | `3.14.0` |
| PC TensorRT SDK | `10.13.3.9` |
| PC CUDA runtime for TensorRT | `12.8.90` |

The Python and C++ ONNX Runtime versions are separate. MuJoCo's Python package and native library must match. For TensorRT, use matching SDK headers and runtime libraries; the install helper selects them together. See [Installation](installation.md) for system libraries; environment checks are below.

## Native dependencies

On a PC, `scripts/setup.sh` runs the first command automatically. On either Linux target you can prepare and check the SDK files separately with Python 3.10, Git 2.34+ and curl 7.71+. Add `--with-pico` to each command if needed.

```bash
python3 scripts/prepare_dependencies.py
python3 scripts/prepare_dependencies.py --check
```

The installer uses a pinned [SDK snapshot](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda) for Unitree SDK2, its Python package, the native DDS libraries and optional XRoboToolkit files. It downloads the Python sources for [CycloneDDS 0.10.2](https://pypi.org/project/cyclonedds/0.10.2/) and the Linux archive for [ONNX Runtime 1.16.3](https://github.com/microsoft/onnxruntime/releases/tag/v1.16.3). System packages provide glog and gflags. The installer verifies each file against [`config/runtime_resources.json`](../config/runtime_resources.json) and stops on conflicts without replacing local files.

To import the SDKs offline, use a prepared Anchor checkout for the same architecture and input options. Point to its root, with `deploy/thirdparty/` and `external_dependencies/` in place.

```bash
python3 scripts/prepare_dependencies.py --source-dir /path/to/prepared-anchor
```

This imports SDK files only. Platform packages, Python dependencies, model downloads and TensorRT have separate installation steps.

## ARM wheelhouse

Supply a trusted directory of Linux aarch64 wheels for CPython 3.10 covering [requirements-onboard.lock](../requirements-onboard.lock), including the pinned CPU build of PyTorch and all dependencies. The wheelhouse is distributed separately from the model archives. Set `ONBOARD_WHEELHOUSE` to its absolute path. Verify the supplier's `SHA256SUMS` against the files before installation.

```bash
(cd "$ONBOARD_WHEELHOUSE" && sha256sum --check --strict SHA256SUMS)
```

For optional onboard simulation, also set `SIM_WHEELHOUSE` to a wheelhouse with its own checksums covering [requirements-onboard-sim.lock](../requirements-onboard-sim.lock), then add `--with-sim` to both onboard commands. The PC environment checks below apply to Linux x86_64 only.

## Input-specific dependencies

| Input | Additional dependency |
| --- | --- |
| PN-Link | [Noitom MocapApi](noitom_sdk.md) in `.venv`, plus Axis Studio |
| Pico | [XRoboToolkit receiver and Python bindings](pico.md) for the host platform |
| Planner / offline replay | Policy, Planner and Assets as applicable, installed by [Download resources](resources.md) |

## Check the environment

After installation and resource download:

```bash
uv --no-cache pip check --python .venv/bin/python
./run.sh scripts/verify_environment.py --backend tensorrt --output reports/environment_trt.json
```

If data collection is installed:

```bash
uv --no-cache pip check --python .venv_collect/bin/python
./run_collection.sh scripts/verify_collection.py --report reports/collection_environment.json
```
