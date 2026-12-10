# 分组验证

[English](validation.md) · [中文](validation.zh.md) · [文档首页](index.zh.md)

所有命令从安装/源码根目录执行。每组结论独立，不能用源码测试替代模型、GPU、仿真或真机验收。


## 已记录范围

当前模型的记录包括 CPU 原生数值、目标 TensorRT 数值与 CUDA Graph 生命周期，以及 global／relocate 下的单动作 MuJoCo 闭环检查。正式真机入口曾通过不发送电机命令的 validation-only 检查。这些结果分别说明对应检查范围，不代表所有动作、实时穿戴或实体行走已获得统一验收。

在自己的目标机器独立运行下面相应分组；保存模型、代码、运行时和回执身份。详细历史回执保留在仓库维护记录中，不作为普通操作指南。

## 纯源码 gate（无权重、无 SDK、无 GPU）

```bash
uv venv --python 3.10 .venv_source
uv pip install --python .venv_source/bin/python -r requirements-source.txt
.venv_source/bin/python scripts/check_source.py
```

包含实际源码树边界、全源码/配置扫描、Python/Bash 语法、Noitom 可选依赖、未知合同拒绝、启动/停止/孤儿会话、
离线比较/回放、planner 准备和 C++ CPU fake 测试。需要 C++20 编译器与本机 socket；不启动机器人控制器。
任何 unittest skip 都使此 gate 失败。CI 再打包、解压到无 Git 历史的新目录重复运行，避免本机资源掩盖依赖。

## 完整 CPU / 模型与仿真单元测试

先恢复资源并按 README 建立 PC `.venv`：

```bash
bash scripts/build_cpp.sh cpu
./run.sh scripts/verify_native_cpu.py --output reports/native_cpu.json
./run.sh examples/offline_inference.py
./run.sh -m unittest discover -s deploy/scripts -p test_public_metadata.py -v
./run.sh -m unittest discover -s deploy/tests -v
./run.sh -m unittest discover -s tests -p test_robot_setup.py -v
./run.sh -m unittest discover -s tests -p test_teleop.py -v
./run.sh -m unittest discover -s tests -p test_motion_replay.py -v
./run.sh -m unittest discover -s tests -p test_xml_metadata.py -v
./run.sh -m unittest discover -s tests -p test_sim2sim.py -v
./run.sh -m unittest discover -s tests -p test_isaac_bridge.py -v
./run.sh -m unittest discover -s tests -p test_remote_sim_view.py -v
```

未知模型合同必须在推理前拒绝；fixture token 要求逐位相等，action/diagnostics 为 `atol=1e-4, rtol=0`。
XML、资源 SHA、输入输出宽度和 ONNX 元数据都需通过，不用重新生成 fixture 来消除失败。

## 生产 C++ / TensorRT

```bash
bash scripts/build_cpp.sh production -DBUILD_TESTS=ON
ctest --test-dir deploy/build-production --output-on-failure
./run.sh deploy/scripts/validate_feedback_engine.py \
  --config policy/anchor_1_release_v0/observation_config.yaml --checkpoint policy/anchor_1_release_v0 \
  --encoder-backend tensorrt --feedback-decoder-recipe feedback_copy178_batch1_opt1_r1 \
  --output-dir reports/target_trt
```

以上显式选择当前模型的 V7；旧模型 V5 结果不能替代它。当前已记录范围见[上文](#已记录范围)。

canonical 可选编译还需要完整 CUDA 12 编译器及 cuBLASLt headers；默认最小 SDK 只有普通 TensorRT 所需 runtime。
使用目标机完整工具链，设 `CUDAToolkit_ROOT`、`CMAKE_CUDA_COMPILER` 和 `ANCHOR_CUBLASLT_INCLUDE_DIR` 后，
以 `-DANCHOR_ENABLE_CANONICAL_ENCODER=ON` 构建。canonical 数学库必须是 cuBLASLt 12.8.3，必要时由
`ANCHOR_CUBLASLT_LIBRARY=/path/to/libcublasLt.so.12` 明确指定。然后把上述后端改为 `canonical` 另跑验收。
验收覆盖初次构建、序列化缓存重载、双反馈来源、Graph 开/关/回退/重初始化、原始 native fixture。
检查日志实际启用 canonical，不能把“编译开关为 ON”当成插件可用。ASAN 仅诊断构建使用 `-DENABLE_ASAN=ON`。

## 闭环与数采

数值回放命令读取已准备的 H′ 录制，不接实时遥操作输入。交互选动作和切换流程见[离线回放](offline_replay.zh.md#仿真部署)。安装随附动作库后运行：

```bash
./run.sh scripts/sim2sim.py data/offline/anchor_1_release_v0/04_squat/hprime.npz --error-source reference --frame relocate --seconds 10 --output reports/mujoco_case
# Isaac 先设置 ISAAC_SIM_PYTHON / ISAAC_G1_ASSET。
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz --seconds 10 --output reports/isaac_case
./run_collection.sh scripts/verify_collection.py
./run_collection.sh -m unittest discover -s tests -p test_collection_cli.py -v
./run_collection.sh -m unittest discover -s tests -p test_sim_dataset.py -v
./run_collection.sh -m unittest discover -s tests -p test_hprime_dataset.py -v
./run.sh -m unittest discover -s tests -p test_token_replay.py -v
```

MuJoCo 命令显式使用 `reference` 反馈和 `relocate` 坐标。需要测试 token 重建反馈时，改为 `--error-source reconstructed`，并使用新的输出目录。每次运行使用不同输出目录。

一般动作回放不把 pelvis 高度用作跌倒门槛，允许地板动作与侧手翻；仍检查非有限数、物理告警和跟踪误差。
站立准备与 planner 行走验收的高度/倾斜条件有独立用途，仍保留。
需要 SDK、模型、GPU、Isaac 或 LeRobot 的组缺依赖时应记为“未运行”，不得报为通过。
[真机与实时穿戴操作](hardware.zh.md)需要现场操作人，与离线验收分别记录。
