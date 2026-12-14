# 快速开始：离线回放

[English](quickstart.md) · [中文](quickstart.zh.md) · [文档首页](index.zh.md)

## 开始之前

完成[安装](installation.zh.md)和[资源下载](resources.zh.md)。九个预处理动作已包含在 Git 仓库中，离线回放不需要头显或人体标定。

MuJoCo 和真机采用相同流程：**预备姿态 → 手动站立 → 选择动作 → 开始播放**。可以在同一次会话里切换动作，无需重启控制器。下面先用 MuJoCo 测试。

## 启动 MuJoCo

在仓库根目录运行：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh
```

启动器会校验模型、编译或复用本机引擎，并启动仿真。等待 `READY_FOR_STAND` 提示；启动期间不要重复开启控制器。

在同一仓库另开一个终端，打开仿真视图：

```bash
./run.sh scripts/view_sim.py
```

保留第一个终端：动作选择和播放按键都在**启动终端**输入，而不是在可视化窗口中操作。

## 站立、选动作与播放

1. 出现 `READY_FOR_STAND` 后，在启动终端按 **S**（或 **]**）进入站立。
2. 仿真撤去虚拟支撑并检查站立状态后，`SELECTING_MOTION` 会显示[九个动作的菜单](motion_library.zh.md)。
3. 输入动作编号，例如 **07** 对应 **Single-Knee Kneel（单膝跪地，6.16 秒）**，再按 **Enter**。
4. 出现 `READY_FOR_OFFLINE` 后，按 **A** 从第零帧开始播放。

Enter 只确认选择，不会启动动作。每次播放都需要单独按开始键。

| 按键／事件 | 作用 |
| --- | --- |
| `READY_FOR_STAND` 时按 **S** / **]** | 进入站立 |
| 菜单中输入 **编号 + Enter** | 选择并加载动作 |
| `READY_FOR_OFFLINE` 时按 **A** | 从第零帧播放所选动作 |
| **B** 或动作播放结束 | 返回站立 |
| **N** | 返回站立并打开动作菜单 |
| **X** / **Ctrl+C** | 停止会话 |

要尝试另一个动作，按 **N**，输入新编号并按 **Enter**，等待 `READY_FOR_OFFLINE` 后再按 **A**。切换期间控制器持续运行。动作不会自动连续播放。仅关闭可视化窗口不会停止会话。

如果想跳过首次菜单，可以在启动命令后添加 `--motion 07`。仍然需要按 **S** 站立、按 **A** 播放，也仍可按 **N** 切换动作。

## 反馈模式与真机

本例使用 `anchor_1_release_v0`、对录制目标计算反馈的 **`reference`** 模式，以及 global 仿真坐标。若要使用对 motion token 重建目标计算反馈的 **`reconstructed`** 模式，将脚本名中的 `_reference_` 换为 `_reconstruct_`。切换反馈或坐标模式前，先停止当前会话。

真机准备、校验和带机器人网口的启动命令见[离线回放](offline_replay.zh.md)。站立、选动作、播放和切换的顺序相同；仿真完成不代表已通过真机动作验收。

## 选择下一步任务

| 目标 | 继续阅读 |
| --- | --- |
| 查看录制动作或在真机回放 | [动作库](motion_library.zh.md) · [离线回放](offline_replay.zh.md) |
| 用键盘或手柄行走 | [Planner](planner.zh.md) |
| 使用动捕服 | [PN-Link 遥操作](pnl.zh.md) |
| 使用头显和手柄 | [Pico 遥操作](pico.zh.md) |
| 切换实时跟踪与行走 | [模式切换](mode_switching.zh.md) |
| 尝试 Isaac 或其他坐标系 | [Isaac Sim](isaac_sim2sim.zh.md) · [坐标](coordinates.zh.md) |
