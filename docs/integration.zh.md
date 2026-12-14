# 数据格式与 API

[English](integration.md) · [中文](integration.zh.md) · [文档首页](index.zh.md)

采集工具以 LeRobot v2.1 数据集保存数值状态、motion token 和策略诊断。录制命令与完整数据流字段见[数据采集](data_collection.zh.md)，模型张量与生命周期请求分别见[模型输入输出](deploy_models.zh.md)和[控制状态与协议](control_flow.zh.md)。

## 选择接入方式

示例使用 `anchor_1_release_v0` 模型和 `deploy.*` 下的 Python 模块。
按采集内容和存储方式选择下表中的 API。设备驱动和特定机器人的适配器需要自行提供。

| 需求 | 复用入口 | 用户需要实现什么 |
| --- | --- | --- |
| 给现有 Anchor 1 录制增加数值传感器或任务标签 | `record_pico.py --extension MODULE:FACTORY` | 设备读取、缓存、字段和时间定义；保留核心列 |
| 已有自己的数采循环，只需要写 LeRobot | `LocalDatasetWriter` | 输入帧、任务和 episode 划分、异常与退出处理、自定义 schema |
| 已有自己的存储系统，希望消费 Anchor 1 数据 | `FrameBuilder` + 自己的存储 writer | 消息来源、分段与生命周期、存储和回读校验 |
| 检查录制值能否重新送入当前模型 | `examples/replay_lerobot.py` | 完整兼容的数据集和匹配的模型；两列假数据不足以回放 |
| 相机、视频、灵巧手 SDK 或跨设备硬件同步 | 当前没有现成采集实现 | 独立适配与验证；数值手部状态可以作为扩展向量保存 |

核心 `FrameBuilder` 合同固定为 **G1 29关节、50 Hz、feedback decoder**。writer 的数值列可自定义，但当前 `robot_type` 固定写为 `unitree_g1`。更换机器人本体需要修改并验证模型、关节映射和 writer 元数据，不能只换字段名。

源代码入口：[writer](../deploy/utils/data_collection/lerobot_writer.py)、[FrameBuilder 与扩展](../deploy/utils/data_collection/pico_collection.py)、[完整采集循环](../scripts/record_pico.py)、[数值格式例子](../examples/lerobot_body_example.py)、[扩展例子](../examples/collection_extension.py)。
所有命令从仓库根目录运行；`run_collection.sh` 会固定工作目录和 `PYTHONPATH`。用户模块放在仓库下可导入的位置，或按自己的依赖锁安装到数采环境；仅设置外部 `PYTHONPATH` 不会被该 wrapper 保留。

## Token、动作与关节目标

`action` 在模型与数据集接口中含义不同：

| 接口 / 字段 | 维度 | 含义 |
| --- | --- | --- |
| Decoder ONNX 输出 `action` | 29 | 模型关节顺序的原始策略动作 |
| 数据集 `action`、`action.motion_token` | 64 | 从 decoder 输入复制的 motion token |
| 数据集 `action.feedback_v1.raw_action` | 29 | 同一拍的原始策略动作 |
| 数据集 `action.feedback_v1.clipped_action` | 29 | 限幅至 ±20、尚未缩放和平移的策略动作 |
| 数据集 `action.feedback_v1.q_target` | 29 | 硬件关节顺序的最终关节角目标，单位为弧度 |

上表的 `feedback_v1` 动作列由流式采集器写入。离线数值仿真导出器使用 `action.policy.raw_action`、`action.policy.clipped_action`、`action.policy.q_target` 保存对应量。映射列之前，应读取各数据集的元数据与 feature 定义。

数据集元数据记录关节名、顺序、单位、模型身份与反馈来源。原始／限幅动作使用模型顺序，实测关节状态与最终关节目标使用硬件顺序。模型的缩放与映射见[模型输入输出](deploy_models.zh.md)。

## 先确定回放需要的动作表示

[遥操数采与回放](teleop_replay.zh.md)提供了两套可运行的示例。按需要保留的数据选择入口。

| 目标 | 数据与入口 |
| --- | --- |
| 从 H′ 重新编码并仿真 | 用 `lerobot_hprime.py record` 保存连续五点轨迹和标定信息，再用 `replay_hprime.py` 逐段回放 |
| 校验 Decoder | 用 `record_pico.py` 记录 `reconstructed` 模式下的完整控制拍，再运行 `replay_lerobot.py --mode token` |
| 同时保存 H′ 和 token | 扩展采集器，记录源帧、控制拍和时间戳之间的映射。原始控制拍不含完整 H′ 轨迹 |

使用 `record_pico.py --extension` 添加 H′ 时，可在自己的适配器中约定 `observation.extension.hprime_position`（15维）和 `observation.extension.hprime_quaternion`（20维），再配套有效位、源时间戳和时钟定义。 **这些是建议字段名，当前示例不会自动生成。** 按五点顺序逐点展平；在 metadata 写明单位、WXYZ、坐标系、标定身份与采样规则。数据应来自有 tick/时间映射的输入缓存或侧车；`SampleContext` 只提供对齐上下文，不提供 H′ 本身。缺失可选 H′ 按下文有效位规则处理，H′ 回放只使用有效的连续片段。

保留已有 `action` 的64维 token 语义。不要把 H′ 塞进同名列，也不要把自定义 H′/token 最小数据集标成 `anchor_pico_collection_v1`。使用 `LocalDatasetWriter` 建立自定义 schema 时，写明自己的版本和回放器要求；只有保留完整核心合同的数据才能交给现有检查器与数值 replay。

## 数据目录与读取

| 路径 | 内容 |
| --- | --- |
| `data/` | 按 episode 保存的数值表 |
| `meta/info.json` | 字段名称、维度、dtype 与标称帧率 |
| `meta/data_collection.json` | 生产者、模型、单位、排列与时钟定义 |
| `meta/collection_report.json` | 流式采集器生成的录制报告 |

完成[数采环境安装](data_collection.zh.md)后，使用已安装的 LeRobot API 读取本地数据集。将示例目录替换为自己的录制：

```bash
./run_collection.sh - <<'PYCODE'
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

root = Path("data/demos/my_recording")
dataset = LeRobotDataset("local/" + root.name, root=root,
                        download_videos=False, video_backend="pyav")
row = dataset[0]
print(len(dataset), dataset.num_episodes)
print(row["observation.state"].shape, row["action"].shape)
PYCODE
```

默认标称频率为 50 Hz。LeRobot `timestamp` 为 `frame_index / fps`；时间分析使用原始整数时钟列，并保留 episode 边界。只比较同一时钟域内的时间戳，仿真源的 Unix 时间为零表示该时钟不存在。纳秒时间保持 int64；需要精确 float64 值时读取底层 Arrow 列。

## 数值 writer API

`deploy.utils.data_collection.lerobot_writer.LocalDatasetWriter` 封装了固定版本的 LeRobot 数据集 API：

| 接口 | 行为 |
| --- | --- |
| `LocalDatasetWriter(root, task, features, metadata, fps=50)` | 创建新目录和数据集 |
| `add_frame(frame)` | 添加与字段定义一致的 NumPy 向量 |
| `save_episode()` | 保存当前 episode，返回编号与长度 |
| `discard_episode()` | 丢弃尚未保存的行 |
| `pending_frames` | 当前未保存的行数 |
| `close()` | 只关闭并释放锁；仍有待写入行时抛出异常，不自动保存 |

每个 feature 声明 `dtype`、一维 `shape=(width,)`，可选 `names`。支持 `float32`、`float64`、`int32`、`int64`、`uint8`、`uint16`、`uint32`、`bool`。每帧键集合、形状和 dtype 必须精确匹配，数值必须有限。本 writer 处理数值向量，不处理图像／视频列，也不覆盖或续写已有数据集。

`index`、`frame_index`、`episode_index`、`task_index`、`timestamp`、`task` 由 writer/LeRobot 管理，不要自行声明为 features。标量也要传 `(1,)` 数组，不能传 Python float 或零维数组。writer 不检查模型身份、同步关系或 tick 连续性，不自动生成 `collection_report.json`；直接使用它时这些工作由调用者负责。

下面的例子可以直接运行，只写入明确标记为合成数据的一列。接真实输入时替换 `for` 循环，并定义自己的单位、时钟、缺失值和 episode 划分；不要把自定义 schema 声称为 `anchor_pico_collection_v1`。

```bash
./run_collection.sh - <<'PYCODE'
from pathlib import Path
import numpy as np
from deploy.utils.data_collection.lerobot_writer import LocalDatasetWriter
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

root = Path("data/demos/custom_numeric_001")  # 每次运行使用新目录
key = "observation.extension.example.value"
features = {key: {"dtype": "float32", "shape": (1,), "names": ["example_value"]}}
writer = LocalDatasetWriter(root, "Synthetic custom writer example", features,
                            {"schema": "my_numeric_example_v1", "synthetic": True,
                             "units": {key: "dimensionless"}}, fps=50)
try:
    for index in range(5):
        writer.add_frame({key: np.array([index], dtype=np.float32)})
    receipt = writer.save_episode()
    assert receipt["length"] == 5
finally:
    # 本格式演示遇到错误时丢弃未保存尾段；正式应用应明确自己的保存策略。
    if writer.pending_frames:
        writer.discard_episode()
    writer.close()

dataset = LeRobotDataset("local/" + root.name, root=root,
                        download_videos=False, video_backend="pyav")
assert len(dataset) == 5 and dataset.num_episodes == 1
for index in range(5):
    np.testing.assert_array_equal(np.atleast_1d(dataset[index][key].numpy()),
                                  np.array([index], dtype=np.float32))
print("PASS: custom numeric writer/reader round trip")
PYCODE
```

官方 reader 的单元素列可能变成零维 tensor；用 `np.atleast_1d` 恢复向量形状。直接写自定义 schema 的数据，应编写这样的回读检查；`verify_collection.py --dataset` 专门验证完整的 Anchor 1 采集合同，不能用来验证任意自定义 schema。

## 采集器扩展

添加数值字段时，实现一个工厂，并向 `scripts/record_pico.py` 传入 `--extension MODULE:FACTORY`，可同时使用多个扩展。

| 工厂返回对象的成员 | 约定 |
| --- | --- |
| `features` | 固定数值字段字典 |
| `metadata` | 可 JSON 序列化的单位、排列、时钟与有效性定义 |
| `sample(context)` | 返回与声明键集合一致的 NumPy 数组字典 |
| `close()` | 释放适配器资源 |

工厂不接收参数。扩展名必须以 `observation.extension.` 或 `action.extension.` 开头，不得与已有字段重名。`sample()` 应读取已准备的缓冲区，不阻塞采集器。

`SampleContext` 提供 `control_tick`、`state_index`、`source_monotonic_ns`、`source_unix_ns`、`receive_monotonic_ns`、`receive_unix_ns` 和 `source_clock_id`。来源与接收时钟可能不同。缺失的扩展数据使用有限占位值和明确的有效性字段，下游统计应排除无效值。

### 先跑通扩展，再接硬件

[完整工厂例子](../examples/collection_extension.py)生成三列：合成 tick 值、有效位和生产者时间戳；`metadata.synthetic=true`，没有连接任何传感器。按[离线数采流程](data_collection.zh.md)先生成 `reports/runs/collection_source/collection_stream.jsonl`，然后运行：

```bash
./run_collection.sh scripts/record_pico.py \
  --replay reports/runs/collection_source/collection_stream.jsonl \
  --extension examples.collection_extension:make_adapter \
  --output data/demos/with_extension_001 --task "Synthetic numeric extension check"

./run_collection.sh scripts/verify_collection.py \
  --dataset data/demos/with_extension_001 \
  --source-stream reports/runs/collection_source/collection_stream.jsonl \
  --report reports/extension_check.json
```

拷贝该模块为自己的适配器后，改用自己的 `MODULE:FACTORY`。真实传感器需另行实现 SDK 或网络读取线程，把完整样本与原始时间戳一起放入有界缓存；`sample(context)` 只取快照并返回数组。工厂无参数，设备参数可从用户自己的配置或环境读取，元数据只记录可公开的配置，不保存密钥。

替换合成值时，还应同时完成：

1. 修改字段名称、单位、顺序和 `metadata`，移除不再适用的合成数据声明；开发期生成的假数据仍保留 `synthetic=true`。
2. 定义“有效”的条件，包括最大样本年龄和时钟关系。同一主机时可用采集端 monotonic 时钟衡量接收新鲜度，但这不能证明设备采样同步；不同主机的 monotonic 值不能直接相减。
3. 无样本或过期时返回有限占位值和 `valid=false`，保留可获得的原始时间戳；未知时间如何表示要写入 metadata。不能省略字段、返回 `None` 或 NaN。
4. 明确是否允许同一个低频传感器样本被多个策略帧使用；保存其原始时间戳，让下游可以识别复用。不要把复用值描述成50 Hz硬件采样。
5. `close()` 释放线程、socket 和 SDK 资源。不要在模块导入或字段声明时启动机器人控制。

`sample()` 的错误影响整条录制：字段／dtype错误会产生 `DropFrame`、丢弃本拍并结束当前 episode；其他未处理异常会结束录制并返回失败。可选传感器缺失应使用有效性位，而非不断抛异常。官方 LeRobot 统计量会计入占位值，不会自动按有效性位过滤；训练和自定义统计必须自行处理 mask。

离线 `--replay` 按最快速度读取旧数据，不应同时从实时传感器取“当前值”并宣称同步。离线适配器应读取同次录制的侧车数据，并使用明确的 tick 或时钟映射。

## 接入自己的消息或存储系统

`FrameBuilder(config, include_hold=False)` 暴露 `features` 和 `metadata`；`build(packet, receive_monotonic_ns, receive_unix_ns, processing_monotonic_ns=...)` 返回 `(frame, SampleContext)`。它有状态，会检查重复推理和会话身份；每个部署会话使用自己的实例。

从 [record_pico.py](../scripts/record_pico.py) 的循环开始适配，保留以下职责：

| 事件 | 调用者必须做的事 |
| --- | --- |
| 第一条 `robot_config` | 建立 builder、扩展与 writer；状态先于配置到达时不写入 |
| 后续 `robot_config` | 调用 `builder.check_config(packet)`；配置或会话变化时停止，换新数据集 |
| `g1_debug` | 在接收时记录本机两种时钟；调用 `build()`，再调用 `add_extensions()` |
| `DropFrame` | 结束当前 episode、记录原因，跳过该行；不补零、不重复上一行 |
| 接受行的 tick 不连续，或生产者时间间隔不在 `(0, 40 ms]` | 在写入这行之前结束上一 episode；这一判断在采集循环中，不由 writer 或 builder 自动完成 |
| 保存／清理失败、其他异常 | 保留错误状态；已保存部分不能算整次成功 |
| EOF、用户停止、episode 达到长度限制 | 按明确策略保存尾段并释放资源；参照现有 SIGINT/SIGTERM 延迟退出逻辑 |

现有传输是 ZMQ SUB，默认端口5557，每条消息为**单个字节帧**：ASCII `robot_config` 或 `g1_debug` 前缀紧接 MessagePack map，无分隔符。离线 JSONL 为 `{"topic":"robot_config|g1_debug","data":{...}}`。优先复用 `source_messages()`，不要改成不兼容的 multipart 接收，也不要启用 CONFLATE 掩盖丢拍。完整字段和字节语义以当前生产者、[合同实现](../deploy/utils/data_collection/pico_collection.py)及[字段表](data_collection.zh.md)为准。

## 接入验收与 agent 任务模板

先跑无硬件的 writer 回环与扩展例子，再用真实输入测试 dtype／shape、缺失与过期、时钟／tick间断、会话切换、退出保存和官方 reader 回读。`verify_collection.py` 对完整数据集检查核心合同及所有数值列的统计；`--source-stream` 只逐值比较核心列，**不会重新调用扩展**。辅助字段应另外和自己的侧车／传感器记录对照。

只有保留完整兼容合同的数据才能用 [replay_lerobot.py](../examples/replay_lerobot.py) 检查模型推理一致性。它复用录制本体状态，不接受任意自定义 schema，也不验证外部传感器、独立闭环物理或实时性。

可以把以下任务交给自己的 agent；缺失的信息应由 agent 根据现有项目资料补齐，无法确定时再询问：

```text
先阅读 docs/integration.zh.md 和 docs/data_collection.zh.md，使用现有数采 API 完成适配。
接入方式：扩展现有 Anchor 1 录制 / 自定义 writer / 自定义存储。
动作表示：H′ 输入路线 / token 重建路线 / 两者都保留。
回放目标：录制输入数值复现 / 新的闭环仿真；明确反馈来源。
H′ 转换与 Decoder 回放见 docs/teleop_replay.zh.md，另行说明自定义实时输入与同步需求。
数据来源与读取方式：填写设备 SDK、消息接口或已有缓存。
字段定义：名称、dtype、维度、单位、关节顺序与坐标系。
时钟与有效性：时间戳来源、clock_id、允许延迟、缺失与复用规则。
episode规则、task与新输出目录：按本项目要求填写。
优先复用核心合同；先交付无硬件回读检查，再报告设备适配和验证缺口。
```

字段维度、单位或顺序发生变化时创建新数据集。新增数采依赖放在 `requirements-collection.in`，按照[依赖锁说明](../requirements-collection.md)更新采集环境。
