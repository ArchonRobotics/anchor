# 准备真机会话

[English](hardware.md) · [中文](hardware.zh.md) · [文档首页](index.zh.md)

本页是离线回放、Planner、PN-Link 和 Pico 共用的真机准备步骤。先按输入类型完成仿真测试：[离线回放](offline_replay.zh.md#仿真部署)、[Planner](planner.zh.md#仿真部署)、[PN-Link](pnl.zh.md#仿真部署)或 [Pico](pico.zh.md#仿真部署)。

正常真机启动会接管控制，开始跟随前就可能运动；启动前准备好现场支撑与急停。**`--validate-only` 只检查资源与推理，不发送电机命令。**

## 完成安装与构建

在实际运行控制程序的主机上完成[安装](installation.zh.md)和[下载资源](resources.zh.md)。若部署程序尚未构建，安装依赖后，在仓库根目录执行：

```bash
bash scripts/build_cpp.sh production
```

## 选择主机与网卡

连接部署主机并进入仓库根目录。将 `ROBOT_USER`、`ROBOT_HOST` 和 `/path/to/anchor` 替换为实际用户、主机地址和仓库路径；已在目标主机终端时无需 SSH：

```bash
ssh ROBOT_USER@ROBOT_HOST
cd /path/to/anchor
ip -br link
```

例如，假设部署主机为 `robot.example.org`，账户为 `operator`，仓库位于 `~/code/anchor`，可先执行 `ssh operator@robot.example.org`，再执行 `cd ~/code/anchor`。

将下文的 `ROBOT_IFACE` 替换为连接机器人控制网络的网卡，例如 `enP8p1s0`。用 `ip -br link` 查看网卡名称，再根据实际接线确认使用哪一个。请以本机实际网卡名为准。

每次只运行一个控制会话；已有会话应使用启动它的仓库目录中的停止入口结束。

## 检查实时调度权限

使用实际运行控制程序的用户，在同一登录会话中执行：

```bash
ulimit -r
chrt -f 10 true
```

`ulimit -r` 显示当前实时调度优先级上限。`chrt -f 10 true` 检查该用户能否使用真机入口要求的调度优先级；成功时无输出并正常退出，不启动机器人控制。

若出现 `Operation not permitted`，先为部署用户配置实时调度权限，重新登录并复查后再启动。**离线验收通过不代表实时调度权限已具备。**

## 离线验收：不启动电机

**按准备使用的输入，只选择下面一条命令。** 示例使用 `reference` 反馈；若使用 `reconstructed`，将对应命令的 `_reference_` 换成 `_reconstruct_`。离线验收和正式启动应选择同一反馈来源。

**Planner**

```bash
bash scripts/real/anchor_1_release_v0_reference_planner.sh ROBOT_IFACE --validate-only
```

**PN-Link**

```bash
bash scripts/real/anchor_1_release_v0_reference_pnl.sh ROBOT_IFACE --validate-only
```

**Pico**

```bash
bash scripts/real/anchor_1_release_v0_reference_teleop.sh ROBOT_IFACE --validate-only
```

**离线回放——动作 07，Single-Knee Kneel（单膝跪地）**

```bash
bash scripts/real/anchor_1_release_v0_reference_offline.sh ROBOT_IFACE --motion 07 --validate-only
```

验收会检查资源、模型数值、目标引擎和运行配置，然后退出，不创建控制会话、不启动实时输入，也不发送电机命令。离线回放命令会检查所选数据，但不会播放动作。

**PN-Link/Pico 执行 `--validate-only` 不需要先做人体标定。** 当前操作者的标定与实时身体输入会在正式启动遥操时检查。

每台部署主机都需执行对应验收。首次 TensorRT 引擎编译可能耗时较长，后续会复用匹配的缓存。等待检查完成；失败时保留输出中的日志和回执路径。

## 启动所选输入

检查通过后，按对应指南的真机部署部分继续：

| 输入 | 启动前准备 | 启动与操作 |
| --- | --- | --- |
| 离线回放 | 随附动作库无需人体标定 | [离线回放](offline_replay.zh.md#真机部署) |
| Planner | 无需人体标定 | [Planner](planner.zh.md#真机部署) |
| PN-Link | 每次会话前标定当前操作者 | [PN-Link](pnl.zh.md#真机部署) |
| Pico | 连接接收服务和头显，完成当前操作者标定 | [Pico](pico.zh.md#真机部署) |

各指南说明进入站立、开始输入和停止会话的具体步骤。
