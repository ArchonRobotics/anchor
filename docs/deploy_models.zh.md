# 模型输入输出

[English](deploy_models.md) · [中文](deploy_models.zh.md) · [文档首页](index.zh.md)

本页说明 **`anchor_1_release_v0`** 的 ONNX 外部接口。模型包位于 `policy/anchor_1_release_v0/`，包含 Encoder 和 Decoder。部署使用 **float32**、**batch size 1**，策略更新频率为 **50 Hz**。

## 数据流

运行时先将运动目标转换为模型观测。Encoder 生成动作 token，Decoder 结合机器人状态与跟踪反馈，输出关节动作。

```mermaid
flowchart TB
    Targets["运动目标<br/>离线回放 / Planner<br/>PN-Link / Pico"] --> Encoder["Encoder"]
    Encoder -->|64 维动作 token| Decoder["Decoder"]
    Targets -->|参考目标| Decoder
    State["机器人状态历史"] --> Decoder
    Source["反馈来源<br/>reference / reconstructed"] --> Decoder
    Decoder -->|29 维动作| Control["限幅与关节映射<br/>缩放与偏置<br/>目标关节角"]
    Decoder -.-> Diagnostics["目标与误差诊断"]
```

上图概括主要数据流；各张量及其排列顺序如下。

## 张量接口

| 模型 | 方向 | 张量名称 | 部署形状 | 含义 |
| --- | --- | --- | --- | --- |
| Encoder | 输入 | `obs_dict` | `[1, 327]` | 模式字段与目标观测 |
| Encoder | 输出 | `encoded_tokens` | `[1, 64]` | 动作 token |
| Decoder | 输入 | `obs_dict` | `[1, 1319]` | token、目标观测、机器人历史与反馈来源 |
| Decoder | 输出 | `action` | `[1, 29]` | 策略原始动作 |
| Decoder | 输出 | `feedback_reconstructed_near` | `[1, 180]` | 从 token 重建的目标 |
| Decoder | 输出 | `feedback_selected_near` | `[1, 180]` | 实际选用于反馈的目标 |
| Decoder | 输出 | `feedback_error` | `[1, 144]` | 针对所选目标的跟踪误差 |

维度以模型包内的[模型合同](../policy/anchor_1_release_v0/feedback_contract.json)为准，[观测配置](../policy/anchor_1_release_v0/observation_config.yaml)定义输入组装方式。这些文件与对应 ONNX 模型成套使用。

## 输入组成

下面的切片使用从零开始、右端不包含的索引，例如 `[0:64]` 共 64 个值。

### Encoder：327 维

| 切片 | 维度 | 内容 |
| --- | --- | --- |
| `[0:3]` | 3 | 模式选择值与两个填充值；当前模型使用 `[0, 0, 0]` |
| `[3:327]` | 324 | 四帧目标观测块 |

### Decoder：1319 维

| 切片 | 维度 | 内容 |
| --- | --- | --- |
| `[0:64]` | 64 | 动作 token |
| `[64:388]` | 324 | 本次策略更新中与 Encoder 共用的目标观测块 |
| `[388:1318]` | 930 | 十帧机器人状态／动作历史 |
| `[1318:1319]` | 1 | 反馈来源：`reference=1`、`reconstructed=0` |

### 目标观测：324 维

五点顺序为**骨盆、左手、右手、左脚、右脚**。四个末端的顺序相同，但不包含骨盆。

| 字段顺序 | 每帧维度 | 四帧维度 |
| --- | --- | --- |
| 五点目标位置 | 5 × 3 | 60 |
| 四个末端的位置误差 | 4 × 3 | 48 |
| 骨盆目标朝向 | 6 | 24 |
| 四个末端的目标朝向 | 4 × 6 | 96 |
| 四个末端的相对朝向误差 | 4 × 6 | 96 |
| **合计** | **81** | **324** |

按 **字段优先（term-major）** 排列：先放四帧目标位置，再放四帧位置误差，依次拼接。不能直接把逐帧排列的 `[4, 81]` 矩阵展平。

位置单位为米。目标位置和朝向使用机器人骨盆本体系，包含横滚和俯仰。朝向取旋转矩阵的前两**行**，展平为六个值。朝向误差表示目标相对于对应实测末端的旋转。

Encoder 在模型内部屏蔽两项误差字段，使 token 表征目标动作；Decoder 根据所选目标和机器人实测状态的前向运动学（FK）计算跟踪反馈。`global` 与 `relocate` 的目标放置方式见[坐标与标定](coordinates.zh.md)。

### 机器人历史：930 维

按下表顺序拼接各字段。每个字段包含按策略周期采样的十个样本，时间顺序为**从旧到新**。

| 字段顺序 | 每个样本维度 | 十个样本维度 |
| --- | --- | --- |
| 基座角速度，rad/s | 3 | 30 |
| 相对默认角度的关节位置，rad | 29 | 290 |
| 关节速度，rad/s | 29 | 290 |
| 历史限幅后策略动作 | 29 | 290 |
| 本体系重力方向 | 3 | 30 |
| **合计** | **93** | **930** |

关节字段与动作历史使用模型关节顺序。与目标观测相同，这里也按字段分组，不是将十个完整的 93 维帧直接展平。

## 反馈来源

同一套模型权重支持两种模式：

| 模式 | 来源值 | 用于计算反馈的目标 |
| --- | --- | --- |
| **`reference`（默认）** | `1` | 输入的运动目标 |
| **`reconstructed`** | `0` | 从动作 token 重建的目标 |

启动时通过 `--error-source reference` 或 `--error-source reconstructed` 选择；快捷脚本名分别使用 `_reference_` 和 `_reconstruct_`。反馈来源与输入通道、`global`／`relocate` 坐标独立。更换时需结束会话并重新启动，各任务指南提供对应入口。

## 输出与动作处理

### 关节动作

`action` 是 **29 维策略原始值，不是关节角度或电机力矩**。控制器先将每个值限幅到 `[-20, 20]`，再进行关节顺序映射，并应用每个关节的缩放和默认角度偏置：

```text
a = clip(action, -20, 20)
q_target[i] = default_angles[i] + action_scale[i] * a[joint_map[i]]
```

结果为弧度制的目标关节角。映射、缩放系数和默认角度定义在[策略参数](../deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp)中。运行时的状态过渡还可能对目标进行平滑，再经过输出检查生成电机命令。

动作历史保存的是**模型顺序下的限幅后动作**，尚未进行关节映射、缩放或添加默认角度。录制数据集中的 `action` 字段则保存 64 维 motion token，29 维策略动作与关节目标使用独立列，见[数据格式与 API](integration.zh.md)。

### 目标与误差诊断

其余三个输出与 `action` 来自**同一次 Decoder 推理**：

- `feedback_reconstructed_near`：从 token 重建的目标，不随反馈来源选择而改变其含义。
- `feedback_selected_near`：由 `reference` 或 `reconstructed` 实际选中的反馈目标。
- `feedback_error`：所选目标与机器人实测 FK 之间的位置误差和相对朝向误差。

每个 180 维目标输出按**帧优先**排列为 `[4, 45]`：每帧先放五点的 15 个位置值，再放五点的 30 个朝向值，五点顺序同上。144 维误差输出同样按帧优先排列为 `[4, 36]`：每帧先放四个末端的 12 个位置误差值，再放 24 个相对朝向值。诊断目标使用骨盆本体系和相同的六维旋转表示。

这些输出用于查看和记录，不是额外的电机控制命令。录制字段名称和布局见[数据格式和 API](integration.zh.md)。

## 相关说明

- [配置](configuration.zh.md)：模型选择与配置覆盖参数。
- [真机准备](hardware.zh.md)：真机会话前的检查。
