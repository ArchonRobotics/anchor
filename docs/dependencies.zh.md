# 依赖版本

[English](dependencies.md) · [中文](dependencies.zh.md) · [文档首页](index.zh.md)

具体安装命令见[安装](installation.zh.md)，本页列出当前代码使用的环境与固定版本。

## 环境划分

| 用途 | 环境 | 版本来源 |
| --- | --- | --- |
| 部署与 MuJoCo | `.venv`，Python 3.10 | [requirements.lock](../requirements.lock) |
| 数据采集，可选 | `.venv_collect` | [requirements-collection.lock](../requirements-collection.lock)；[数采安装](data_collection.zh.md) |
| Isaac Sim，可选 | 独立 Isaac Python | [Isaac 安装](isaac_sim2sim.zh.md) |

MuJoCo 回放、Planner 和遥操作使用部署环境。仅在使用对应功能时安装数采或 Isaac 环境。

## 固定组件版本

以下是仓库固定使用的版本，不是最低支持版本列表。

| 组件 | 版本 |
| --- | --- |
| 部署 PyTorch | `2.14.0` |
| 数采 PyTorch | `2.6.0+cpu` |
| Python ONNX Runtime | `1.23.2` |
| C++ ONNX Runtime | `1.16.3` |
| MuJoCo | `3.14.0` |
| PC TensorRT SDK | `10.13.3.9` |
| PC TensorRT 使用的 CUDA runtime | `12.8.90` |

Python 与 C++ ONNX Runtime 版本分别管理。MuJoCo 的 Python 包与原生库须匹配。TensorRT 使用配套的 SDK 头文件和运行库，安装工具会一起选择它们。系统库见[安装](installation.zh.md)，环境检查命令见下方。

## 原生依赖

电脑端 `scripts/setup.sh` 会自动执行第一条命令。两种 Linux 平台都可以用 Python 3.10、Git 2.34 及以上版本和 curl 7.71 及以上版本单独准备并检查 SDK 文件。使用 Pico 时，每条命令都加上 `--with-pico`。

```bash
python3 scripts/prepare_dependencies.py
python3 scripts/prepare_dependencies.py --check
```

安装脚本从[指定版本的 SDK 快照](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda)下载 Unitree SDK2、Python 包、原生 DDS 库和可选的 XRoboToolkit 文件，另行下载 [CycloneDDS 0.10.2](https://pypi.org/project/cyclonedds/0.10.2/) 的 Python 源码和 [ONNX Runtime 1.16.3](https://github.com/microsoft/onnxruntime/releases/tag/v1.16.3) 的 Linux 归档。glog 和 gflags 使用系统软件包。脚本逐项对照 [`config/runtime_resources.json`](../config/runtime_resources.json) 校验，遇到冲突即停止，保留已有文件。

离线导入时，请使用已准备好相同架构和输入选项的 Anchor 仓库副本。指定其根目录，保留 `deploy/thirdparty/` 和 `external_dependencies/` 的目录结构。

```bash
python3 scripts/prepare_dependencies.py --source-dir /path/to/prepared-anchor
```

离线导入只处理 SDK 文件。系统软件包、Python 环境、模型与 TensorRT 需要分别准备。

## ARM wheel 离线包

准备可信的 Linux aarch64、CPython 3.10 离线包目录，覆盖 [requirements-onboard.lock](../requirements-onboard.lock) 指定的版本，包括固定版本的 CPU 版 PyTorch 及其全部依赖。模型压缩包不包含这些 wheel。将 `ONBOARD_WHEELHOUSE` 设为该目录的绝对路径，安装前使用提供方的 `SHA256SUMS` 核验文件。

```bash
(cd "$ONBOARD_WHEELHOUSE" && sha256sum --check --strict SHA256SUMS)
```

如需机载仿真，另将 `SIM_WHEELHOUSE` 指向覆盖 [requirements-onboard-sim.lock](../requirements-onboard-sim.lock) 的 wheel 目录，该目录也须提供校验文件。给两条机载安装命令加上 `--with-sim`。下方电脑端环境检查命令仅适用于 Linux x86_64。

## 输入相关依赖

| 输入 | 额外依赖 |
| --- | --- |
| PN-Link | 安装到 `.venv` 的 [Noitom MocapApi](noitom_sdk.zh.md)，以及 Axis Studio |
| Pico | 适配主机平台的 [XRoboToolkit 接收服务与 Python 绑定](pico.zh.md) |
| Planner / 离线回放 | 按任务使用 policy、Planner 和 Assets，通过[下载资源](resources.zh.md)安装 |

## 检查环境

完成安装与资源下载后执行：

```bash
uv --no-cache pip check --python .venv/bin/python
./run.sh scripts/verify_environment.py --backend tensorrt --output reports/environment_trt.json
```

如已安装数据采集：

```bash
uv --no-cache pip check --python .venv_collect/bin/python
./run_collection.sh scripts/verify_collection.py --report reports/collection_environment.json
```
