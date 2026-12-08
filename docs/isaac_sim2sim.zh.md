# Isaac Sim sim2sim

[English](isaac_sim2sim.md) · [中文](isaac_sim2sim.zh.md) · [文档首页](index.zh.md)

Isaac Sim 是可选仿真后端。默认[快速开始](quickstart.zh.md)使用 MuJoCo，不需要安装 Isaac Sim。MuJoCo 与真机的操作按输入类型分别见[离线回放](offline_replay.zh.md)、[Planner](planner.zh.md)、[PNL](pnl.zh.md)和 [Pico](pico.zh.md)。

此入口用 Isaac Sim 5.1 / PhysX 回放准备好的 50 Hz H′ motion，复用部署包的
`anchor_offline_policy` C++ 推理、FK、观测、历史状态和 PD 参数。新旧模型、
reference/reconstructed、global/relocate 与 MuJoCo 入口一致。
不需要导入训练仓库或网络定义。`scripts/sim2sim_isaac.sh` 逐拍验证不连接 DDS；
生产快捷入口（offline / planner / teleop）连接本机回环 DDS。

## anchor_1_release_v0 生产快捷入口

先按下方[环境和资产](#环境和资产)准备独立 Isaac Python、BrainCo URDF/网格，并按
[安装](installation.zh.md)说明安装主控环境、构建 production 控制器。在仓库根目录选择一条启动：

```bash
export ISAAC_SIM_PYTHON="$PWD/.venv_isaac/bin/python"
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
# Choose ONE launch command: reference (default), or reconstructed.
bash scripts/isaac_sim/anchor_1_release_v0_reference_offline.sh --motion-file data/offline/anchor_1_release_v0/04_squat/hprime.npz
bash scripts/isaac_sim/anchor_1_release_v0_reconstruct_offline.sh --motion-file data/offline/anchor_1_release_v0/04_squat/hprime.npz
```

`reference` 使用录制提供的目标计算反馈；`reconstructed` 使用动作 token 重建目标。两条命令选择同一模型，保留相同的播放按键与坐标设置；更换反馈来源前先结束当前会话。Planner、PNL 和 Pico 的对应快捷脚本使用相同命名。

也可传 `--isaac-python PATH --isaac-asset PATH`；默认开窗，`--headless` 关闭显示。
入口选择 anchor_1_release_v0、V7、global；`--frame relocate` 可显式覆盖。offline 一次加载一条 H′ NPZ，并自动准备站立。
等待 `READY_FOR_OFFLINE` 后在启动终端按 A 播放、B 结束并归站。更换动作需停止会话，再选择其他录制重新启动。用 Ctrl+C 或
`./run.sh scripts/teleop.py stop` 正常停止，`./run.sh scripts/teleop.py status` 查看状态。
更换 `_offline.sh` 为 `_planner.sh` / `_teleop.sh` / `_pnl.sh` 可切换输入，并去掉 `--motion-file`；
按对应输入指南准备 Planner 资源，使用实时输入时还需完成当前操作者的 Pico / PNL 标定。

以上为当前模型的复验入口，不将旧模型的 Isaac 结果算作新模型已通过。
当前模型实际完成范围见[验收记录](anchor_1_release_v0_validation.zh.md)。

## 穿戴 Pico 实时测试

实时入口复用 `teleop.py`、Pico 标定、生产 C++ 控制器和 A/B 按键流程，将模拟器替换为 Isaac。
先按部署 README 完成 XRoboToolkit 和 Pico 标定；在 release 根目录执行：

```bash
# 更新过 C++ 源码后构建一次；采集环境尚未安装时执行 setup_collection。
bash scripts/build_cpp.sh production
bash scripts/setup_collection.sh

export ISAAC_SIM_PYTHON="$PWD/.venv_isaac/bin/python"
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
./run.sh scripts/teleop.py start --mode sim --simulator isaacsim \
  --frame relocate --error-source reference \
  --lerobot-output data/demos/pico_isaac_take_001 --task "Live Pico motion tracking"
```

这里显式使用 `--error-source reference`，以标定后的 Pico 目标计算反馈。选择重建目标时替换为 `--error-source reconstructed`，人体标定与按键流程相同。

默认打开 Isaac 窗口，`--headless` 可关闭显示；两个环境变量也可换成同名的
`--isaac-python`、`--isaac-asset` 参数。所有 DDS 都固定为 `lo` / domain 0，
此入口禁止配合 `--mode real` 或机器人网卡。只启动一个本机仿真/控制器会话。

等待终端 `READY_FOR_A`：启动器先运行模型校验、让策略准备站立，然后撤去虚拟根部支撑，
检查至少 2 秒无支撑站立，再接入 Pico，并等待可选采集器收到控制器配置。
松开 A/B 后，右手 **A** 开始跟随，**B** 回到策略站立；恢复跟随需再次按 A。
Ctrl+C 正常停止，也可在另一终端执行：

```bash
./run.sh scripts/teleop.py status
./run.sh scripts/teleop.py stop
```

如果暂时不采集，去掉 `--lerobot-output` 和 `--task`；`--episode-seconds` 默认为 60。
实时采集复用 `record_pico.py` 的 `anchor_pico_collection_v1`，当前要求 feedback 诊断合同；
legacy 可以运行实时仿真，但它的 LeRobot 导出使用下方离线入口。
准备/暂停时的 hold 帧默认不保存，Pico 丢包不会补帧。
采集器收到同拍有效数据后记录，退出时保存当前 episode；检查数据集
`meta/collection_report.json` 的 `passed`、行数和丢弃原因。

Isaac 每个 5 ms 子步使用最新 DDS 命令的完整 PD：
`tau_ff + kp*(q_target-q) + kd*(dq_target-dq)`，并按电机上限限幅。
命令超过 250 ms 未更新时转为阻尼。global 使用 Isaac 实际 pelvis 世界位置，
无需光学 mocap；relocate 与真机默认工作方式相同。
数采来源明确标记为 `isaacsim_dds_bridge`：IMU 加速度是 PhysX link 原点速度的
5 ms 差分，经 `Rᵀ(a−g)` 转为局部 proper acceleration；力矩为最后子步 PD 指令，
硬件故障码不模拟。不要把这些量当成真机传感器测量。

日志在本次 `reports/teleop_*/`：`simulation.log`、`controller.log`、`pico.log`、
可选 `collection.log`；`isaac_runtime/live_receipt.json` 在退出后记录资产、运行频率和清理结果。
名义物理频率为 200 Hz，实际墙钟频率受渲染和负载影响，应查看回执。
实时入口尚不采集相机图像。

当前模型的实时 Isaac / Pico 穿戴与数采应按上述流程独立验证；旧模型结果不能代替当前验收。

## 环境和资产

保留部署包自己的 Python 环境，另指定 Isaac Sim 的 Python。两者通过本地子进程通信，
避免 Python 版本及 ONNX Runtime/CUDA 库互相污染。本机已安装环境为：

```bash
export ISAAC_SIM_PYTHON="$PWD/.venv_isaac/bin/python"
"$ISAAC_SIM_PYTHON" -c 'import importlib.metadata; print(importlib.metadata.version("isaacsim"))'
# 5.1.0.0
```

也可以指向独立 Isaac Sim 5.1 安装的 `python.sh`。首次使用先在交互终端自行完成
NVIDIA 许可证确认；此启动器不自动接受许可证。Isaac 的窗口/RTX 初始化需要可用的
NVIDIA Vulkan 图形驱动，`--backend cpu` 只选择策略推理后端。

资产需与 Anchor 的 G1 BrainCo 关节布局和物理参数一致。
该配置默认从 URDF 转 USD，没有固定的随代码分发 USD：

```bash
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
```

需要一起保留 `robot_description/meshes/g1` 和 `robot_description/meshes/g1_brainco`。
`package://robot_description/...` 从 URDF 的祖先目录解析。转换只写本次输出目录，
不改源 URDF/网格。当前本地验收资产下载到部署包忽略的 `artifacts/isaac`：

```bash
export ISAAC_G1_ASSET="$PWD/artifacts/isaac/robot_description/urdf/g1_brainco/main.urdf"
```

URDF SHA256 应为
`bd009a59d0ac5f6afd283920e75d19400a68816e20253c2309f603432fb7c8fc`，
对应本部署所用的 G1 BrainCo 机器人资产来源。资产和外部模型不加入源码 commit。

也可用 `--isaac-asset /absolute/path/robot.usd` 直接指定已转换的 USD
（支持 `.usd/.usda/.usdc`）。必须是米制、Z 向上、浮动 pelvis、恰好 29 个命名身体关节，
且 USD 的全部引用资产可访问。重新使用转换结果时保留 `isaac_robot.usd` 及其
`configuration/` 子目录；依赖清单和哈希会写入回执。

## 启动

在 release 根目录执行。每次使用新的输出目录；默认无窗口，`--viewer` 打开 Isaac 窗口。
`data/offline/anchor_1_release_v0/04_squat/hprime.npz` 可替换为 `prepare_pico.py` 生成的其他 H′ 文件。

```bash
# 当前模型：global + reference
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --checkpoint policy/anchor_1_release_v0 --obs-architecture feedback \
  --error-source reference --frame global --seconds 10 \
  --output reports/isaac_release_global_reference

# 同一模型：relocate + reference；另开一个输出目录。
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --checkpoint policy/anchor_1_release_v0 --error-source reference \
  --frame relocate --seconds 10 --viewer \
  --output reports/isaac_release_relocate_reference
```

环境变量可替换为 `--isaac-python PATH --isaac-asset PATH`。脚本等价于
`./run.sh scripts/sim2sim.py ... --simulator isaacsim`。默认物理后端仍为 MuJoCo。
模型参数详见[配置](configuration.zh.md)。`--backend tensorrt` 复用已有的
TensorRT C++ 入口，需先完成对应构建和模型验收。

上述数值回放示例选择 `reference`。如需重建反馈，将 `--error-source reference` 替换为 `--error-source reconstructed`，为结果使用新的输出目录；这个选项也适用于下面的回放采集命令。

## 采集为 LeRobot

Isaac 和 MuJoCo 的离线回放均可直接输出本地 **LeRobot v2.1** 数值数据集，
支持 legacy 994D 和 feedback 1319D。复用随包固定的官方 LeRobot writer/reader，
在独立采集环境中写入，不把 LeRobot/Torch 依赖装进 Isaac 或部署 Python。

```bash
# 采集环境尚未安装时执行一次。
bash scripts/setup_collection.sh

# 同一次命令完成物理回放、数值验收、LeRobot 落盘和官方 reader 回读。
# ISAAC_SIM_PYTHON / ISAAC_G1_ASSET 使用上文设置。
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz \
  --backend tensorrt --frame global --error-source reference --seconds 10 \
  --output reports/isaac_record_001 \
  --lerobot-output data/demos/isaac_record_001 \
  --task "Reference motion tracking" --episode-seconds 60
```

旧模型使用相同数采参数，只把选模参数换成 `--checkpoint ... --obs-architecture legacy`，
不传 `--error-source`。默认使用 CPU 推理，`--backend tensorrt` 是可选的生产推理后端。

| 参数 | 含义 |
| --- | --- |
| `--lerobot-output PATH` | 全新的数据集目录，不覆盖、不续写 |
| `--task TEXT` | 必填的 episode 任务描述 |
| `--episode-seconds N` | 每段最多 `round(N×50)` 行，默认 60 秒，最小 0.02 秒 |
| `--include-settle` | 显式保留准备阶段；默认只导出正式 motion，准备拍仍有独立标记 |

只有仿真完整通过、正常退出且数值门限通过，才启动导出。仿真结果保存在
`acceptance.json`；导出结果另写 `collection_export.json`，两者都应为 `passed=true`。
导出失败会让启动命令返回非零，原始仿真回执和轨迹仍保留，可修复采集环境后单独重试：

```bash
./run_collection.sh scripts/export_sim2sim.py reports/isaac_record_001 \
  --output data/demos/isaac_record_retry \
  --task "Reference motion tracking" --episode-seconds 60
```

独立导出只接受当前 `anchor_sim2sim_trace_v2`：同时保存实际 `q_target`、状态采样时的
上一子步 PD 力矩、整数仿真时间和控制拍编号，并以 SHA256 绑定轨迹与验收回执。
旧 trace 缺少这些字段时需重新回放，不根据旧动作猜测目标或补造状态。

本节为离线仿真数值采集；Pico 实时流使用上方实时入口。数据集 schema 为 `anchor_sim2sim_collection_v1`，
区别于原先的 `anchor_pico_collection_v1`；新旧架构会保存各自真实 decoder 宽度，
反馈诊断仅在模型实际提供时出现。`action` 是 **64D motion token**，不是 29D 电机目标。
不生成未采集的 IMU 加速度、躯干传感器、硬件错误码或相机图像。

主要数值列如下，完整 dtype、shape 和关节名称见数据集 `meta/info.json`：

| 列 | 内容 |
| --- | --- |
| `action`、`action.motion_token` | 同次推理实际使用的 64D token，float32 |
| `observation.state`、`observation.velocity` | 推理前 29 个硬件顺序关节的位置 rad、速度 rad/s |
| `observation.root_position`、`observation.root_quaternion` | 世界坐标 pelvis 位置 m、WXYZ 姿态 |
| `observation.root_linear_velocity`、`observation.root_angular_velocity` | 世界坐标线速度 m/s、机体坐标角速度 rad/s |
| `observation.applied_torque` | 采样状态前最后一个物理子步的 PD 指令力矩 Nm；不是力矩传感器读数 |
| `observation.raw_proprio`、`observation.sparse` | 实际 930D 本体历史和 324D sparse 参考，float32 |
| `observation.policy.encoder_input`、`observation.policy.decoder_input` | 完整策略输入；decoder 按模型保存 994D 或 1319D |
| `action.policy.raw_action`、`action.policy.clipped_action` | 本拍 IsaacLab 顺序的 29D 策略输出和限幅输出 |
| `action.policy.q_target` | 本拍实际发送给 PD 的 29D 硬件顺序关节目标 rad |
| `action.policy.last_substep_torque` | 执行本拍 4 个物理子步后，最后子步的指令力矩 Nm |
| `observation.reference_positions`、`observation.robot_positions` | 当拍用于跟踪对照的 VR-5 目标与机器人点，展平为 15D |
| `observation.collection.control_tick`、`source_frame`、`simulation_time_ns` | 同一前缀下的 int64 控制拍、原动作帧号和仿真时间 ns |
| `observation.feedback_v1.*` | 模型实际输出的重建、选中目标和误差诊断；老模型不包含这些列 |

每行的状态、观测、token 和目标来自同一个控制拍。`source_frame=-1` 表示准备阶段。
LeRobot 标准 `timestamp` 在每个 episode 从 0 开始，以 50 Hz 递增；
`observation.collection.simulation_time_ns` 保留整次仿真的时间，默认去掉准备阶段后
首行通常为 2 秒。episode 分段只切分数据，不重置机器人或策略历史。
跟踪点 `reference_positions/robot_positions` 使用策略的可视化坐标：relocate 下以
pelvis 为原点，并重置每拍参考锚点；不要与始终处于实际世界坐标的 `root_position` 直接相减。

导出后在 `meta/data_collection.json` 保存模型、坐标模式、资产和源回执/轨迹哈希，
在 `meta/collection_report.json` 保存官方 reader 逐列回读、episode 边界、时间和统计量校验结果。
数采成功需该报告也为 `passed=true`。可在采集环境中读取：

```bash
./run_collection.sh - <<'PY'
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
root = Path("data/demos/isaac_record_001")
dataset = LeRobotDataset("local/" + root.name, root=root,
                         download_videos=False, video_backend="pyav")
print(len(dataset), dataset.num_episodes, dataset[0]["action"].shape)
# 官方 v2.1 的 Torch transform 会降低 float64 精度；检查原始精度用 Arrow 列。
raw = dataset.hf_dataset.with_format(None)
print(raw[0]["observation.collection.simulation_time_ns"])
PY
```

## 行为与验收

策略 50 Hz，每拍推进 4 个 5 ms PhysX 子步；子步按实测状态重新计算并限幅部署 PD 力矩。
按关节名映射 Isaac 顺序到硬件顺序，WXYZ 姿态和机体系角速度进入同一个 C++ 接口。
Isaac 用真实仿真 root 位姿，因此 global 不需要外部光学定位。

初始 pelvis 高度 0.76 m、自碰撞、转子惯量、关节速度上限、8/4 求解迭代与
Anchor 的 BrainCo 配置对应。地面静/动摩擦为 1、弹性为 0；关闭随机扰动。
使用部署显式 PD，而训练配置使用 implicit actuator；PhysX 与 MuJoCo 的接触求解也不同，
两者轨迹不要求逐点相等。此入口目前使用单机器人 CPU PhysX，不是训练环境完整复现。

输出包括：

- `acceptance.json`：实际模型、source/frame、Isaac 版本、资产及依赖哈希、关节映射、
  物理与推理频率、数值对照、完成拍数和耗时。
- `trace.npz`：实际 qpos/qvel、token64、动作、观测、力矩和反馈诊断。
- `controller.log`、`isaac.log`：C++ 与 Isaac 完整日志；初始化每 10 秒打印英文等待提示。

完整回放、有限状态、所选运行参数启用的门限、C++/Python ORT 误差不超过 `1e-4`，以及正常清理
都通过才标记 `passed=true`。提前关窗、物理暂停、worker 断开或超时均失败。
一般动作回放默认关闭 pelvis 高度跌倒门限；程序通过不代表动作都稳定，需同时检查跟踪误差和姿态。
固定仿真步长不代表墙钟实时性能，后者看回执 `timing`。

`--collection-stream` 是原来的 MuJoCo IMU/feedback JSONL 接口，Isaac 数采使用
上面的 `--lerobot-output` 或独立 `export_sim2sim.py`。实时 PICO→Isaac 使用 `teleop.py`，尚未实现相机数采。
`--viewer-quality` 仅控制 MuJoCo 窗口。

## Vulkan 启动失败

若出现 `Failed to create any GPU devices`，先检查 NVIDIA Vulkan ICD 指向的
`libGLX_nvidia.so.0` 及同版本依赖是否可加载。`nvidia-smi` 能看到 GPU 不代表 Vulkan 正常。
本机曾用 `--no-opengl-files` 安装驱动，导致 Vulkan/RTX 图形库缺失；只设置 GPU 编号
或 `VK_ICD_FILENAMES` 不会补齐缺失库。安装/更新驱动时应包含完整图形组件，并与已加载
内核驱动版本一致；不要混装不同版本库。

应使用与当前机器匹配的依赖，不直接套用旧主机的固定版本补装路径。

参考：[NVIDIA 580.82.09 组件说明](https://download.nvidia.com/XFree86/Linux-x86_64/580.82.09/README/installedcomponents.html)、
[Omniverse Linux 排障](https://docs.omniverse.nvidia.com/dev-guide/latest/linux-troubleshooting.html)、
[Isaac Sim 5.1 URDF 导入](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/importer_exporter/import_urdf.html)。
