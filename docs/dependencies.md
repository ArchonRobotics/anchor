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

## Input-specific dependencies

| Input | Additional dependency |
| --- | --- |
| PNL | [Noitom MocapApi](noitom_sdk.md) in `.venv`, plus Axis Studio |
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
