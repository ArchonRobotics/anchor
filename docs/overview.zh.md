# 概览与模型

[English](overview.md) · [中文](overview.zh.md) · [文档首页](index.zh.md)

Anchor 1 通过全身控制器跟踪五点动作参考，面向 Unitree G1。本仓库提供推理、仿真、遥操作和数值示范采集工具。

## 当前模型与可选配置

模型：**`anchor_1_release_v0`**，安装目录为 `policy/anchor_1_release_v0/`。

| 设置 | 默认值 | 可选值 |
| --- | --- | --- |
| 反馈来源（`--error-source`） | `reference` | `reference`、`reconstructed` |
| 真机坐标（`--frame`） | `relocate` | `relocate`、`global` |
| 仿真坐标（`--frame`） | `global` | `global`、`relocate` |

实时仿真示例显式选择 `relocate`。真机使用 `global` 需要独立的机器人根定位输入，详见[坐标与标定](coordinates.zh.md)。离线动作库包含 Git 中已提供的 9 个 H′ 动作。

Encoder 生成动作 token，Decoder 结合机器人状态与跟踪反馈输出关节动作。数值接口见[模型输入输出](deploy_models.zh.md)。[资源页](resources.zh.md)安装匹配的模型、Planner 与机器人 assets，配置和合同需保持成套。

## 选择输入

| 输入 | 需要提供 | 入口 |
| --- | --- | --- |
| 离线回放 | 已准备动作 | [快速开始](quickstart.zh.md) |
| Planner | 方向与步态指令 | [Planner](planner.zh.md) |
| PNL | 已标定的 Axis Studio 骨架流 | [PNL](pnl.zh.md) |
| Pico | 已标定的头显身体追踪和手柄指令 | [Pico](pico.zh.md) |

PNL/Pico 快捷入口支持[同一会话内切换 Planner](mode_switching.zh.md)。Planner 生成参考，Anchor 策略跟踪；Planner 和离线回放均无需人体标定。

研究背景：[项目页](https://www.archon.tech/research/anchor1)、[论文](https://arxiv.org/abs/2611.00193)。许可与来源见 [LICENSE](../LICENSE)、[NOTICE](../NOTICE) 和[模型卡](../policy/anchor_1_release_v0/README.md)。
