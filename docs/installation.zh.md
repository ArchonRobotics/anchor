# 安装

[English](installation.md) · [中文](installation.zh.md) · [文档首页](index.zh.md)

## 获取源码

```bash
git clone https://github.com/ArchonRobotics/anchor.git
cd anchor
```

协同内测时使用交付的精确代码版本，并记录 `git rev-parse HEAD`。默认模型为 `anchor_1_release_v0`。

## 准备资源与平台依赖

1. 安装 [Policy、Planner 和 Assets](resources.zh.md)。该页提供一键下载、SHA256 校验和离线安装说明。
2. 按[依赖](dependencies.zh.md)及 [`config/runtime_resources.json`](../config/runtime_resources.json)准备 SDK／原生库。三个 HF 包**不包含完整平台工具链**；setup 需要匹配的 CycloneDDS、Unitree SDK 和 XRoboToolkit binding 源码／库。
3. 按[官方说明](https://docs.astral.sh/uv/getting-started/installation/)安装 `uv`，准备与目标运行时兼容的 NVIDIA 驱动；`scripts/setup.sh` 创建 Python 3.10 环境。

缺少 SDK 时先补齐，再执行 setup。模型和 assets 下载完成不等于全新机器已能部署。

## 构建并检查

在已准备上述资源的 Debian/Ubuntu 主机执行：

```bash
sudo apt-get install build-essential cmake pkg-config libeigen3-dev libzmq3-dev   cppzmq-dev libmsgpack-dev nlohmann-json3-dev zlib1g-dev libgoogle-glog-dev
bash scripts/setup.sh
./run.sh scripts/install_tensorrt_sdk.py
bash scripts/build_cpp.sh production
./run.sh scripts/verify_environment.py --backend tensorrt --output reports/environment_trt.json
```

`./run.sh` 自动使用当前仓库的部署解释器，无需手工激活其他环境。首次 GPU 验收可能编译引擎，失败时保留阶段日志和回执；`nvidia-smi` 正常不能代替推理检查。

## 按输入方式准备

默认仿真和离线回放使用 **MuJoCo**，已包含在部署环境依赖中。构建完成后即可按照[快速开始](quickstart.zh.md)操作，无需安装 Isaac Sim 或数采环境。使用其他输入时，按下表准备对应资源。

| 任务 | 额外准备 |
| --- | --- |
| 已准备的 offline replay | 部署环境即可；无需人体标定 |
| Planner | Planner 包与目标机引擎验收；无需人体标定 |
| PNL | [Noitom SDK](noitom_sdk.zh.md)、Axis Studio 和[实时标定](pnl.zh.md) |
| Pico | 平台匹配的 XRoboToolkit 接收服务与 bindings、头显设置和[实时标定](pico.zh.md) |

## 可选功能

仅在需要对应功能时安装：

| 功能 | 适用场景 | 额外准备 |
| --- | --- | --- |
| Isaac Sim | 在 PhysX 仿真后端运行回放或遥操 | [独立 Isaac 环境与资源](isaac_sim2sim.zh.md) |
| 数据采集 | 将机器人状态、参考目标和策略输入输出保存为 LeRobot 数据集 | [独立数采环境](data_collection.zh.md) |

MuJoCo 回放和普通真机 Planner／遥操均不需要安装这两项。

下一步阅读[快速开始](quickstart.zh.md)。真机前完成[目标机验收](hardware.zh.md)及对应输入指南；环境安装和离线验收不会启动实时控制会话。
