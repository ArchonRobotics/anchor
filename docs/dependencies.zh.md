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

## 输入相关依赖

| 输入 | 额外依赖 |
| --- | --- |
| PNL | 安装到 `.venv` 的 [Noitom MocapApi](noitom_sdk.zh.md)，以及 Axis Studio |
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
