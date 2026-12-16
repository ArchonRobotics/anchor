---
orphan: true
---

# Anchor 1 文档

[English](index.md) · [中文](index.zh.md)

```{include} _templates/anchor-links.html
```

## 首次使用

先阅读[安装说明](installation.zh.md)和[资源下载](resources.zh.md)，再按[快速开始](quickstart.zh.md)运行第一个仿真动作。

## 🌍 使用 Anchor 1 的项目

| 项目 | 在仿真中如何使用 Anchor 1 |
| --- | --- |
| 🤖 [ATLAS](https://atlas-humanoid.github.io/) | 在 Isaac Lab 中对比 Anchor 1 和另外五个跟踪器开柜门、拿苹果的表现。[查看表 6](https://arxiv.org/html/2611.39194v1#A3.T6) |
| 🎮 [Skydive-Humanoid](https://github.com/ShengqianChen/Skydive-Humanoid) | 通过浏览器操控 G1 抓取易拉罐，由 Anchor 1 跟踪全身动作。[观看演示](https://shengqianchen.github.io/Skydive-Humanoid/) |
| 🧠 [Humanoid-Use Agent](https://github.com/QiuQiuCave/Humanoid-Use-Agent) | 多模态智能体可向 Anchor 1 发送五点目标，让 G1 把饮料罐放上置物架。[回放任务](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/main/docs/anchor.md) |
| 🥽 [EMR](https://github.com/Beat-in-our-hearts/EMR) | 将操作者的动作实时传给 Anchor 1，在 MuJoCo 中实现全身遥操作。[配置指南](https://github.com/Beat-in-our-hearts/EMR/blob/main/docs/TELEOP.md) |

## 按任务阅读

| 你想做什么 | 指南 |
| --- | --- |
| 回放与切换已准备动作 | [离线回放](offline_replay.zh.md) |
| 使用键盘或手柄行走 | [Planner](planner.zh.md) |
| 标定并启动动捕服 | [PN-Link 遥操作](pnl.zh.md) |
| 连接头显并使用手柄 | [Pico 遥操作](pico.zh.md) |
| 在实时跟随与 Planner 之间切换 | [模式切换](mode_switching.zh.md) |
| 录制数值示范 | [数据采集](data_collection.zh.md) |
| 用 H′ 重新仿真或用 token 校验 Decoder | [遥操数采与回放](teleop_replay.zh.md) |
| 接入自定义传感器或存储系统 | [API 接入指南](integration.zh.md) |

## 如何阅读

从**开始使用**按顺序读到快速开始；在**使用指南**中选择输入类型，各输入页都按准备工作、仿真部署、真机部署的顺序说明；**技术参考**用于查接口、坐标和配置。每页顶部可切换中英文，左侧可搜索和跳转。

[项目介绍](overview.zh.md)

```{toctree}
:hidden:
:maxdepth: 1
:caption: 开始使用

概览与模型 <overview.zh>
安装 <installation.zh>
下载资源 <resources.zh>
快速开始 <quickstart.zh>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 使用指南

离线回放 <offline_replay.zh>
动作库 <motion_library.zh>
Planner <planner.zh>
诺亦腾 <pnl.zh>
Pico 遥操作 <pico.zh>
模式切换 <mode_switching.zh>
准备真机会话 <hardware.zh>
Isaac Sim 环境与回放 <isaac_sim2sim.zh>
数据采集 <data_collection.zh>
遥操数采与回放 <teleop_replay.zh>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 技术参考

模型输入输出 <deploy_models.zh>
坐标与标定 <coordinates.zh>
配置 <configuration.zh>
控制状态与协议 <control_flow.zh>
数据格式与 API <integration.zh>
依赖版本 <dependencies.zh>
诺亦腾 SDK <noitom_sdk.zh>
参考与引用 <references.zh>
```
