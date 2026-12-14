# 离线回放

[English](offline_replay.md) · [中文](offline_replay.zh.md) · [文档首页](index.zh.md)

通过控制器回放已准备的 H′ 录制。这些动作已经完成映射，不需要人体标定。首次 MuJoCo 操作见[快速开始](quickstart.zh.md)；MuJoCo 与真机采用下面相同的手动站立、选动作和播放流程。

## 准备与查看动作库

先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，再按仿真、真机的顺序部署。所有命令均从仓库根目录执行。

默认动作库 `data/offline/anchor_1_release_v0/` 包含九个预处理动作，编号、名称和时长见[动作库](motion_library.zh.md)。不要用 `--scale-folder` 再次缩放这些录制。

查看动作列表，无需机器人网口参数，也不会启动控制器：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh --list-motions
```

## 选择反馈来源

**`reference`（默认）** 以录制中的 H′ 目标计算反馈。 **`reconstructed`** 使用动作 token 重建出的目标。两者回放同一条录制，操作按键相同。需要重建反馈时，将所选仿真或真机脚本名中的 `_reference_` 换成 `_reconstruct_`，校验命令也相应替换。更换反馈来源前，先停止当前会话。

## 仿真部署

使用动作菜单启动 MuJoCo，不传机器人网卡参数：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh
```

若要预选 **07 — Single-Knee Kneel（单膝跪地）**，改用：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_offline.sh --motion 07
```

在另一个终端打开查看器：

```bash
./run.sh scripts/view_sim.py
```

等待 `READY_FOR_STAND`，在启动终端按 **S / ]** 站立。菜单入口随后需要输入动作编号并按 Enter；预选入口跳过菜单。出现 `READY_FOR_OFFLINE` 后，按 **A** 播放。两种入口都支持按 **N** 选择其他动作，完整按键见下文。

这些示例使用 global 仿真坐标；添加 `--frame relocate` 可使用与真机相同的坐标，详见[坐标与标定](coordinates.zh.md)。关闭查看器不会停止会话。

## 真机部署

先完成[真机准备](hardware.zh.md)。`ROBOT_IFACE` 指运行控制程序的主机上连接机器人控制网络的网卡，例如 `enP8p1s0`，请按实际连接替换。下面以 **`reference` 反馈** 和 **07 — Single-Knee Kneel（单膝跪地）** 为例。

### 仅校验，不启动控制

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE --motion 07 --validate-only
```

此命令检查所选入口和引擎，不启动控制器。若省略 `--motion`，校验前会先提示选择动作。

### 使用动作菜单启动

完成校验与现场准备后，启动交互会话：

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE
```

控制器先进入预备姿态，等待手动站立；站立准备完成后才打开动作菜单。

### 预选动作（可选）

添加 `--motion 07` 可跳过第一次菜单：

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE --motion 07
```

也可以使用 `--motion 'Single-Knee Kneel'`。预选后仍需手动站立和按键播放；**仍可按 N 选择其他动作**。

重建反馈对应的真机示例为：

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_offline.sh ROBOT_IFACE --motion 07
```

## 站立、播放与切换动作

键盘操作都在启动终端中进行。MuJoCo 和真机均需要交互终端；宇树手柄按键仅适用于真机。

1. 等待 `READY_FOR_STAND`，再按键进入站立。
2. 出现 `SELECTING_MOTION` 后，输入编号并按 Enter；预选动作会跳过此菜单。
3. 等待 `READY_FOR_OFFLINE`，再按播放键。

| 操作 | 终端按键 | 宇树手柄 |
| --- | --- | --- |
| 在 `READY_FOR_STAND` 时进入站立 | **S** / **]** | **R2** |
| 在菜单中选择动作 | **编号 + Enter** | — |
| 从第零帧播放所选动作 | **A** | **R2** |
| 结束播放并回到站立 | **B** | **L1** |
| 回到站立并打开动作菜单 | **N** | — |
| 停止会话，进入阻尼退出 | **X** / **Ctrl+C** | — |

Enter 只确认选择，不会开始播放；就绪后需松开并重新按播放键。录制播放结束也会返回站立，动作不会自动连续播放。

待播放或播放过程中，按 **N** 换动作。输入新编号并按 Enter，等待 `READY_FOR_OFFLINE` 后再按 **A** / **R2**。切换期间控制器保持运行；通过 `--motion 07` 启动的会话也支持此流程。

**B / L1 继续运行站立策略。X / Ctrl+C 会结束控制并进入阻尼，不会保持站立姿态。**

`Status reply delayed` 表示本机状态查询正在重连。重连期间普通按键会被丢弃，恢复后重新输入动作编号或按键；持续无法收到状态回复会结束会话。
