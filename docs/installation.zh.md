# 安装

[English](installation.md) · [中文](installation.zh.md) · [文档首页](index.zh.md)

## 获取源码

```bash
git clone https://github.com/ArchonRobotics/anchor.git
cd anchor
```

后续部署命令均在克隆的代码仓库根目录执行，默认模型为 `anchor_1_release_v0`。

## 准备资源

在目标主机上安装 [Policy、Planner 和 Assets](resources.zh.md)，然后按主机类型选择下方流程。SDK 来源、离线导入和可选输入见[依赖说明](dependencies.zh.md)。

## Linux x86_64 电脑

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和兼容的 NVIDIA 驱动。在 Ubuntu 22.04 上安装编译工具和系统库，然后构建并检查运行环境。

```bash
sudo apt-get install git curl ca-certificates python3 build-essential cmake pkg-config \
  libeigen3-dev libzmq3-dev cppzmq-dev libmsgpack-dev nlohmann-json3-dev \
  zlib1g-dev libgoogle-glog-dev libgflags-dev
bash scripts/setup.sh
./run.sh scripts/install_tensorrt_sdk.py
bash scripts/build_cpp.sh production
./run.sh scripts/verify_environment.py --backend tensorrt --output reports/environment_trt.json
```

使用 Pico 时，改用 `bash scripts/setup.sh --with-pico`，并在环境检查命令末尾加上 `--with-pico`。另行安装[接收服务](pico.zh.md)。

安装脚本自动准备原生依赖，在 `.venv` 中创建 Python 3.10 环境并执行 CPU 检查。后续命令安装电脑端 TensorRT SDK、构建 GPU 控制程序并检查推理。`./run.sh` 自动选择当前仓库的解释器。首次 GPU 检查可能需要编译引擎。

## G1 机载电脑（Linux aarch64）

先检查现有系统，使用兼容的 JetPack 6.2、CUDA 12.6 和版本匹配的 TensorRT 10.3 或 10.7 头文件与运行库。如需刷机，请先备份数据并核对目标盘，再按[平台指南](https://nvlabs.github.io/GR00T-WholeBodyControl/references/jetpack6.html)操作。写入镜像会清空目标盘。

安装上方列出的系统编译依赖、`python3.10-venv` 和 `python3.10-dev`。机载安装脚本还需要本地 [ARM wheel 离线包及校验文件](dependencies.zh.md)。使用离线回放、Planner 或 PN-Link 时，在机载电脑上执行以下命令。

```bash
python3 scripts/prepare_dependencies.py
bash scripts/setup_robot.sh --check --without-pico
export ONBOARD_WHEELHOUSE=/path/to/arm64-wheels
bash scripts/setup_robot.sh --without-pico
```

使用 Pico 时，先安装 ARM 接收服务，给 `prepare_dependencies.py` 加上 `--with-pico`，并删去两条机载命令中的 `--without-pico`。预检只检查系统 SDK。完整安装会构建控制程序、验证推理，全程不启动电机。

```{warning}
操作机器人前，请清空周围区域并安排安全操作员随时准备触发急停。使用本软件的风险由使用者自行承担，作者和贡献者不对使用或误用本项目造成的损坏、伤害或损失负责。
```

## 按输入方式准备

默认仿真和离线回放使用 **MuJoCo**，已包含在部署环境依赖中。构建完成后即可按照[快速开始](quickstart.zh.md)操作，无需安装 Isaac Sim 或数采环境。使用其他输入时，按下表准备对应资源。

| 任务 | 额外准备 |
| --- | --- |
| 已准备的 offline replay | 部署环境即可；无需人体标定 |
| Planner | Planner 包与目标机引擎验收；无需人体标定 |
| PN-Link | [Noitom SDK](noitom_sdk.zh.md)、Axis Studio 和[实时标定](pnl.zh.md) |
| Pico | 平台匹配的 XRoboToolkit 接收服务与 bindings、头显设置和[实时标定](pico.zh.md) |

## 可选功能

仅在需要对应功能时安装：

| 功能 | 适用场景 | 额外准备 |
| --- | --- | --- |
| Isaac Sim | 在 PhysX 仿真后端运行回放或遥操 | [独立 Isaac 环境与资源](isaac_sim2sim.zh.md) |
| 数据采集 | 将机器人状态、参考目标和策略输入输出保存为 LeRobot 数据集 | [独立数采环境](data_collection.zh.md) |

MuJoCo 回放和普通真机 Planner／遥操均不需要安装这两项。

下一步阅读[快速开始](quickstart.zh.md)。真机前完成[目标机验收](hardware.zh.md)及对应输入指南；环境安装和离线验收不会启动实时控制会话。
