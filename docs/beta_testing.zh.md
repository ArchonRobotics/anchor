# 内测交付与验收

[English](beta_testing.md) · [中文](beta_testing.zh.md) · [文档首页](index.zh.md)

更新于 2026-12-01。当前候选模型为 `anchor_1_release_v0`，默认 `reference`，真机默认 `relocate`。
这份流程帮助首次参与的同事核对版本、独立安装并回报结果；整理进度见[交付清单](beta_delivery_checklist.zh.md)。

## 领取与记录版本

本轮尚未冻结正式 beta tag。使用维护者交付的确定 commit，不把持续变化的分支名当作版本号。
将交付单中的代码 SHA 填入 `CODE_COMMIT`，再检出确定版本（只在新的安装目录执行）：

```bash
CODE_COMMIT=FULL_CODE_SHA_FROM_DELIVERY_RECORD
git checkout --detach "$CODE_COMMIT"
```

在测试记录中保存：

```bash
git rev-parse HEAD
cat VERSION
cat policy/anchor_1_release_v0/model_manifest.json
```

记录所用资源清单、平台、系统与推理运行库版本。软件版本、模型名和 TensorRT recipe 是不同字段。
正式内测交付单需同时包含代码 commit/tag、模型文件 SHA、资源版本、测试范围和已知问题。
Policy、Planner 和 Assets 以独立归档分发；支持固定 Hugging Face 版本及本地归档安装。获取与安装见[资源页](resources.zh.md)。

## 第一次独立安装

1. 在新的目录获取确定版本的代码。保留原环境、个人标定和录制。
2. 恢复默认模型、对应平台资源和所选输入依赖；按[安装](installation.zh.md)创建环境并构建。
3. 核对已安装发布资源和环境，保存检查输出。安装三个归档不等于安装 SDK/平台依赖，也不等于目标引擎验收。
4. PNL / Pico 按[操作手册](quickstart.zh.md)完成当前操作者标定，再运行所选入口的 `--validate-only`；Planner 无需人体标定。
5. 要求出现 `VALIDATION ONLY PASS`，并确认 `controller_started=false`、`motor_commands_sent=false`。保留打印出的验收回执。
6. 如先做仿真，使用已领取的单条 H′ 动作和对应仿真入口，记录坐标模式与输入类型。
7. 现场准备完成后再正式启动。PNL / Pico 先等待 `READY_FOR_STAND`，按 `]` / `S` 站立，再按所选输入的跟随键。完整按键见操作手册。
8. 测试结束正常停止，保存本次会话目录和问题描述；不要把设备恢复上报为已完成整套验收。

可选输入各有独立依赖：PNL 使用 [Noitom SDK](noitom_sdk.zh.md)，Pico 使用 XRoboToolkit 服务与 binding，Planner 使用 [V52 四文件包](planner.zh.md)。

## 当前验证矩阵

| 范围 | 已知证据 | 尚不能据此推断 |
| --- | --- | --- |
| 源码与打包 | CPU 源码测试、源码包边界检查已有流程 | CUDA、SDK、实体部署均可运行 |
| 当前模型 PC | CPU / TensorRT 数值、Graph、缓存与故障恢复；单动作 global / relocate 闭环通过 | 大规模基准或所有动作都稳定 |
| 新同事全新安装 | 待执行，本轮整理目标 | 维护者已有环境可运行就代表从零可复现 |

详细技术回执见[模型验证记录](anchor_1_release_v0_validation.zh.md)和[Planner / PNL 接入](planner_pnl_release.zh.md)。
论文结果单独呈现，不能直接作为本模型包的验收成绩。

## 当前已知限制

- 三包安装器和本地发布布局已验证。按资源页下载固定版本，也可复用完整校验缓存或使用本地归档安装。
- 完整平台资源包仍需按现有清单交付；按平台拆分的最小资源包尚未全部完成。
- PNL SDK 单独获取，不随源码分发；安装到当前部署解释器，不直接复用另一仓库的虚拟环境。
- `global` 真机模式需要独立机器人 root 定位；Pico 人体位置不能代替它。默认使用 `relocate`。

## 回报问题

先记录实际命令、期望行为、实际行为与复现步骤，再附代码 SHA、模型 SHA、平台环境和本次日志。
日志目录由启动器打印，通常位于 `reports/teleop_*`；离线验收另有明确回执路径。
共享前检查日志，只保留排查所需内容；不要提交登录凭据、个人标定原件或整批原始录制。
使用仓库 Bug report 模板，完整要求见[贡献说明](../CONTRIBUTING.md)。

## 更新与回退

先正常停止当前会话。新版本在独立目录按完整流程安装与验收；验证通过后才切换使用。
保留已验证旧目录和它的模型/资源清单。回退时使用旧目录自身的入口，不把新旧源码、环境和 engine 混拷。
Git 切换代码不等于资源、环境和 engine 一并回退。
