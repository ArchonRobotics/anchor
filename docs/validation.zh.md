# 分组验证

[English](validation.md) · [中文](validation.zh.md) · [文档首页](index.zh.md)

## 验证范围

所有命令从仓库根目录执行。分组记录源码版本、模型、平台、运行时与结果。缺少依赖时，将对应分组标为未测试。

源码检查覆盖代码和打包范围。CPU 与 TensorRT 检查使用固定数值样例比对输出。闭环仿真检查所选动作、反馈模式和坐标系。真机入口使用 `--validate-only` 时不发送电机命令。要评估实体稳定性，需另行安排有现场人员监护的[真机会话](hardware.zh.md)。

## 源码检查

需要 C++20 编译器并允许本机套接字连接。此组无需模型权重、厂商 SDK 或 GPU。

```bash
uv venv --python 3.10 .venv_source
uv pip install --python .venv_source/bin/python -r requirements-source.txt
.venv_source/bin/python scripts/check_source.py
```

检查覆盖源码清单、语法、可选依赖、模型接口、会话管理、离线回放、Planner 准备及使用模拟输入的 C++ 测试。跳过测试会使该组检查失败。

## CPU 和模型检查

请先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，再使用部署环境执行以下检查。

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

Encoder 的 token 必须与样例逐位一致。动作与诊断值使用 `atol=1e-4` 和 `rtol=0`。检查失败时，先核对配置、FK 文件、模型哈希和 ONNX 元数据，不要直接修改数值样例。

## 目标机器上的 TensorRT 检查

```bash
bash scripts/build_cpp.sh production -DBUILD_TESTS=ON
ctest --test-dir deploy/build-production --output-on-failure
./run.sh deploy/scripts/validate_feedback_engine.py \
  --config policy/anchor_1_release_v0/observation_config.yaml --checkpoint policy/anchor_1_release_v0 \
  --encoder-backend tensorrt --feedback-decoder-recipe feedback_copy178_batch1_opt1_r1 \
  --output-dir reports/target_trt
```

查看回执，确认覆盖两种反馈来源、引擎构建与缓存重载、CUDA Graph 重放、回退及重新初始化。更换模型、运行时或引擎配方后，需重新检查。

## 闭环仿真

在 MuJoCo 中使用 `reference` 反馈和 `relocate` 坐标，回放内置深蹲动作。

```bash
./run.sh scripts/sim2sim.py data/offline/anchor_1_release_v0/04_squat/hprime.npz --error-source reference --frame relocate --seconds 10 --output reports/mujoco_case
```

测试重建反馈时，改用 `--error-source reconstructed` 并指定新的输出目录。交互式切换动作见[离线回放](offline_replay.zh.md)。若单独测试 Isaac Sim，请先按 [Isaac Sim 配置](isaac_sim2sim.zh.md)设置 `ISAAC_SIM_PYTHON` 和 `ISAAC_G1_ASSET`。

```bash
./scripts/sim2sim_isaac.sh data/offline/anchor_1_release_v0/04_squat/hprime.npz --seconds 10 --output reports/isaac_case
```

## 可选的数采测试

请先完成[数采环境配置](data_collection.zh.md)，再运行数采和回放测试。

```bash
./run_collection.sh scripts/verify_collection.py
./run_collection.sh -m unittest discover -s tests -p test_collection_cli.py -v
./run_collection.sh -m unittest discover -s tests -p test_sim_dataset.py -v
./run_collection.sh -m unittest discover -s tests -p test_hprime_dataset.py -v
./run.sh -m unittest discover -s tests -p test_token_replay.py -v
```
