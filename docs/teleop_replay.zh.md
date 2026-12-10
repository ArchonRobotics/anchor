# 遥操数采与回放示例

[English](teleop_replay.md) · [中文](teleop_replay.zh.md) · [文档首页](index.zh.md)

本页提供两条可运行路线：**H′ 输入 → LeRobot → 重新编码并仿真**，以及 **token 与同拍状态 → LeRobot → Decoder 数值回放**。所有命令从源码仓库根目录执行；完成[部署安装](installation.zh.md)、[模型资源准备](resources.zh.md)与[数采环境安装](data_collection.zh.md)。每次使用全新的输出目录。

| 路线 | 保存什么 | replay 做什么 | 不包含什么 |
| --- | --- | --- | --- |
| H′ 输入 | 标定映射后的五点位置、WXYZ 朝向、预处理时间轴、准备来源；每条连续轨迹一个 episode | 按 episode 导出 H′，启动独立 MuJoCo 仿真，重新组装观测并运行 Encoder 与 Decoder | 原始 Pico 骨架、机器人实测状态、原始设备时间同步 |
| token 重建 | token64、sparse324、raw930、来源位、同拍本体和策略输出 | `--mode token` 跳过 Encoder，使用录制状态检查 Decoder 输出 | 新的 token 闭环物理回放、硬件控制、任意最小 token 数据集 |

`reference/reconstructed` 选择反馈目标来源；它与是否运行 Encoder 独立。H′ 路线默认使用 `reference`，也可显式选择 `reconstructed`。token 数值回放只接受原本就用 `reconstructed` 采集的数据，避免把新模式的输出误当成原录制结果。

## 路线一：保存 H′ 输入，再重新编码回放

### 准备一条连续 Pico 录制

使用自己的 OpenXR Pico 数值录制，按现有转换器完成标定映射：

```bash
./run.sh scripts/prepare_pico.py /path/to/pico_body.npz \
  --output data/prepared/pico_take_001
```

输入格式以 `prepare_pico.py` 为准，不能直接将任意设备二进制改名为 NPZ。已有准备好的 H′ 可跳过此步，使用配套的准备/标定来源 JSON。转换器生成 `hprime.npz`、`preparation.json` 和标定配置；保留这些原始资料。H′ 已完成缩放，不要再次缩放。

### 将 H′ 写成 LeRobot

```bash
./run_collection.sh examples/lerobot_hprime.py record \
  data/prepared/pico_take_001/hprime.npz \
  --provenance data/prepared/pico_take_001/preparation.json \
  --frame global --task "Pico H-prime replay" \
  --output data/demos/hprime_take_001
```

这里复用 `LocalDatasetWriter`，使用独立 schema `anchor_hprime_collection_v1`；不冒充包含机器人控制拍的 `anchor_pico_collection_v1`。输入 NPZ 要求 `position[N,5,3]`、归一化的 WXYZ `quaternion[N,5,4]`、`fps=50`。点顺序为骨盆、左手、右手、左脚、右脚。

| 字段 | 形状 / dtype | 定义 |
| --- | --- | --- |
| `observation.hprime_position` | 15 / float32 | 五点位置，米，按点展平 |
| `observation.hprime_quaternion` | 20 / float32 | 五点 WXYZ 四元数，按点展平 |
| `observation.source_frame` | 1 / int64 | 每个源片段内从0开始的帧号 |
| `observation.source_time_ns` | 1 / int64 | 预处理时间轴 `source_frame × 20,000,000`，不是设备采样时刻 |

位置保留准备好的 H′ 世界参考定义；`--frame` 记录后续控制器采用的 `global/relocate` 对齐方式，不会在写入时变换目标。准备来源 JSON、其 SHA 和 H′ 文件 SHA 随元数据保存；若来源 JSON 带 `hprime_sha256`，必须与输入文件一致。该 schema 不包含 `action`，也不会生成假 token 或假机器人状态。

可以传入多个 NPZ，并为 `--provenance` 提供数量相同、顺序对应的 JSON；每个输入成为独立 episode。应先把有断点的源数据切成连续片段。该示例只接受已准备的50 Hz轨迹，不负责推测设备丢帧或现场时钟同步。

### 回放到模型和 MuJoCo

```bash
./run.sh examples/replay_hprime.py data/demos/hprime_take_001 \
  --output reports/hprime_replay_001
```

脚本在独立数采环境用官方 reader 校验和导出每个 episode，然后调用现有 `scripts/sim2sim.py`。每个 episode 重新初始化仿真和状态历史，使用对应 H′ 窗口运行 Encoder，再由 Decoder 驱动仿真。默认模型为 `policy/anchor_1_release_v0`；可用 `--model` 指定配套模型，`--error-source reconstructed` 选择重建反馈。坐标对齐方式来自数据集的 `replay_frame`。

检查顶层 `replay.json` 的 `passed` 和每个 `episode_XXXXXX/acceptance.json`。这是**新的闭环仿真**，不是与历史机器人轨迹逐帧相等的承诺。源数据集没有模型动作标签；sim2sim 的数值检查比较 C++ 与 Python ONNX 实现。

只想导出 H′、暂不运行模型时：

```bash
./run_collection.sh examples/lerobot_hprime.py export data/demos/hprime_take_001 \
  --output reports/hprime_export_001
```

导出检查完整录制回执、字段/单位/排列、episode长度、帧号、时间连续性和四元数有效性。`export.json` 失败或不存在时，不应消费部分导出文件。

## 路线二：保存 token，再使用重建反馈回放

### 生成模拟 teleop 数采流并录制

```bash
./run.sh scripts/sim2sim.py data/prepared/pico_take_001/hprime.npz \
  --error-source reconstructed --frame global \
  --output reports/token_source_001 \
  --collection-stream reports/token_source_001/collection_stream.jsonl

./run_collection.sh scripts/record_pico.py \
  --replay reports/token_source_001/collection_stream.jsonl \
  --output data/demos/token_take_001 --task "Pico token reconstruction"

./run_collection.sh scripts/verify_collection.py \
  --dataset data/demos/token_take_001 \
  --source-stream reports/token_source_001/collection_stream.jsonl \
  --report reports/token_collection_001.json
```

采集端复用现有 `record_pico.py` 的完整合同和分段检查；`action` 与 `action.motion_token` 都是实际64维 token。想采集真实遥操时，按[Pico 指南](pico.zh.md)使用 `_reconstruct_` 控制器，再用 `record_pico.py --host ... --port ...` 订阅；不要把这里的 MuJoCo 流称为真实机器人采集。

### 跳过 Encoder，只回放 Decoder

```bash
./run.sh examples/replay_lerobot.py data/demos/token_take_001 \
  --mode token --output reports/token_replay_001
```

`--mode token` 不创建 Encoder 推理会话，也不要求 token 能从所存 sparse 重新编码得到。仍需完整匹配的模型包与模型/合同 SHA；使用保存的 token64、sparse324、raw930 和 `reconstructed=0` 组装1319维输入，比较29维动作、裁剪动作及三个反馈输出，容差 `atol=1e-4, rtol=0`。保留 sparse 槽，不擅自删列或置零。

结果在 `replay.json` 和 `predictions.npz`；成功时报告 `encoder_executed=false`、`physics_replayed=false`。该示例逐拍复用录制状态，没有执行关节目标、推进物理或启动硬件控制。仅存 token 的最小数据集不能直接使用它；外部 token 策略也必须提供匹配的同拍输入与输出才可做这种一致性校验。

原有行为保留为默认 `--mode recorded`：它既回放 Decoder，也重新运行 Encoder 校验 token。两种模式都拒绝模型身份、字段形状、非有限数值及重复列不一致。不要把 `reference` 数据的来源位手动改成0后继续与原动作比较。

## 用户或 agent 如何继续适配

H′ 示例的 `record()` 是从已准备文件到数据集的参考入口；实时设备需要提供标定映射后的目标缓存、时间及分段规则。若要同时保存同拍 H′、token 和本体，可按[API 指南](integration.zh.md)给现有控制拍采集器添加同步数值扩展。五点 H′ 数据集和完整控制拍数据集各自保持独立 schema。

token 模式的 `replay_observations()` 是无控制副作用的逐拍推理参考。新的 token 闭环播放器还需接入当前机器人状态、更新已执行动作历史和控制生命周期，不能重复喂录制 raw930 冒充闭环。这些示例不增加 DDS、GPU 或真机验收结论。
