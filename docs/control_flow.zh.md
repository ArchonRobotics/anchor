# 控制状态与协议

[English](control_flow.md) · [中文](control_flow.zh.md) · [文档首页](index.zh.md)

本页说明受管控制器的状态和本地控制 API。启动步骤与按键见[离线回放](offline_replay.zh.md)、[Planner](planner.zh.md)、[PN-Link](pnl.zh.md)、[Pico](pico.zh.md)及[模式切换](mode_switching.zh.md)。

## 控制器状态与启动提示

JSON 的 `state` 表示控制器生命周期：

| 状态 | 含义 |
| --- | --- |
| `INIT` | 控制器尚未完成初始化 |
| `READY` | 可以接收站立准备请求 |
| `PREPARING` | 正在准备策略与参考输入 |
| `WAIT_SOURCE` | 等待新鲜的输入窗口 |
| `TRACKING` | 跟踪当前输入，包含 Planner IDLE |
| `STANDING` | 策略仍在运行，输入跟踪已暂停或正在等待选择 |
| `STOPPED` | 停止状态已锁定，需要重新启动会话 |

**Planner IDLE 是步态指令，不是控制器状态。** Planner 不请求行走时，控制器仍可能报告 `TRACKING`。`STOPPED` 走阻尼退出流程，不保持策略站立。

启动程序的提示属于另一个层级：

| 提示 | 含义 |
| --- | --- |
| `READY_FOR_STAND` | 等待操作者请求站立 |
| `READY_FOR_HYBRID` | 仿真已进入 `STANDING`，等待首次启用 PN-Link/Pico 或 Planner |
| `SELECTING_MOTION` | 离线会话等待选择动作库中的动作 |
| `READY_FOR_OFFLINE` | 动作已就绪，等待明确的播放请求 |

结合 `input_mode`、`requested_run`、`source_ready` 读取 `state`。请求成功表示已被接受，转换结果需要通过后续状态确认。

## 端口与客户端

| 端口 | 用途 | 方向 |
| --- | --- | --- |
| `5556` | 参考姿态窗口 | 生产者 PUB → 控制器 SUB |
| `5557` | `robot_config` / `g1_debug` 数据 | 控制器 PUB → 诊断或采集 SUB |
| `5559` | JSON v1 控制 | 客户端 REQ → 控制器 REP |

Pico、PN-Link 和离线回放启动脚本在 `tcp://127.0.0.1:5556` 发布姿态窗口，控制器在同一主机订阅。此设置不影响头显连接或 Axis Studio 的 UDP 输入。

直接运行底层工具 `deploy/scripts/human_scaled_zmq_streamer.py` 和 `scripts/replay_motion.py` 时，默认仍绑定所有网卡，兼容跨机使用。添加 `--zmq-bind-ip 127.0.0.1` 可将发布范围限制在本机。若需跨机使用，可指定连接可信网络的本机网卡 IPv4 地址。

控制端默认绑定 `tcp://127.0.0.1:5559`。在同一主机查询：

```bash
./run.sh scripts/control.py status
```

CLI 还支持 `stand`、`start`、`pause`、`stop`、`switch_mode` 和 `toggle_pause`，其中 `stand` 发送协议动作 `prepare`。这些命令作用于正在运行的会话。远程客户端可通过 SSH 转发控制端口：

```bash
ssh -N -L 5559:127.0.0.1:5559 USER@CONTROLLER_HOST
```

此隧道只转发控制，不转发姿态或诊断流。协议不内置身份认证，使用 SSH 时保留默认本地绑定。

## 请求格式

每条消息是单个 UTF-8 JSON 对象，最多 2048 字节，不接受未知字段或 multipart 消息。

状态查询仅含两个字段：

```json
{"v": 1, "action": "status"}
```

命令包含 `v`、`action`、`id`、`controller_session`、`revision` 和 `status_seq`。会话与计数器取自近期状态回复。`id` 为客户端 UUID、冒号与正整数序号，序号不超过 `2^63-1`；`v=1`，计数器为非负整数。

| 动作 | 效果 / 适用范围 |
| --- | --- |
| `prepare` | 准备策略站立并保持 `STANDING`，不启用任何输入 |
| `start` | 启动或恢复当前输入 |
| `pause` | 取消输入跟踪，策略已运行时返回站立 |
| `eof` | 结束当前回放输入并返回站立 |
| `stop` | 请求阻尼退出，停止后的会话不可恢复 |
| `switch_mode` | 切换遥操 ↔ Planner，并请求所选输入；仅混合会话 |
| `toggle_pause` | 暂停或恢复所选输入；仅混合会话 |
| `planner_input` | 向当前启用的混合会话 Planner 发送移动输入 |
| `arm_offline` | 将所选离线动作标记为可启动，由监督程序使用 |
| `disarm_offline` | 取消播放就绪状态并返回动作选择，由监督程序使用 |

`planner_input` 额外包含 `input: [lateral, forward, turn, gait, stamp]`。前三个值为 `[-1, 1]` 内有限数值；gait 为整数 `0`、`1`、`2`，分别对应 IDLE、慢走、行走；`stamp` 为严格递增的正 int64。发送移动指令前，先让摇杆回中。其他命令不接受额外字段。

## 回复字段

| 字段 | 含义 |
| --- | --- |
| `v`、`controller_session` | 协议版本与控制器实例 |
| `revision`、`status_seq` | 控制状态版本与状态回复序号 |
| `state` | 上表中的生命周期状态 |
| `requested_run`、`source_ready` | 已请求运行；已接受新鲜输入 |
| `mode_switching`、`input_mode`、`mode_epoch` | 是否启用混合切换、所选 `planner` / `teleop` 输入、模式切换计数 |
| `offline_selection_required`、`offline_armed` | 是否需要选择动作，以及动作是否已就绪 |
| `offline_reselection_supported`、`offline_selection_ready` | 是否支持重选，以及当前是否允许选择 |
| `accepted`、`reason` | 请求结果与原因 |
| `id`、`duplicate` | 回传的命令 ID，以及请求是否已处理过；状态查询使用 `id=null` |

混合会话中的 `input_mode` 表示预选的输入。刚完成站立时，`input_mode=planner` 且 `requested_run=false` 表示 Planner 尚未启用。此时首次发送 `switch_mode` 会开始遥操。当 `mode_switching=false` 时，应依据启动入口区分独立 Planner、遥操作和离线回放。

## 有效期、重试与中断

所有命令均要求匹配当前控制器会话。`start`、`prepare`、`switch_mode`、`toggle_pause`、`planner_input`、`arm_offline` 和 `disarm_offline` 还要求当前 revision，以及 **1 秒内**发出的状态回复。Python 客户端使用 0.75 秒限制，预留传输余量。`pause`、`stop` 接受较旧计数器；`eof` 要求当前 revision。

服务端保留最近 128 个命令 ID。同一 ID 与相同内容重发时，返回原结果和当前状态，不重复执行；同一 ID 改变内容会返回 `id_conflict`。Python 客户端对超时命令使用相同 ID 和内容重试一次。未收到回复时，请求结果不确定，应先查询状态再决定下一条命令。

姿态新鲜度与控制回复分别检查。控制器正常时，输入断流会取消跟踪并返回站立，不会自动授权恢复；监督程序持续无法通信时走会话停止流程。
