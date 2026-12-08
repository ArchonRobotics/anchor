# anchor_1_release_v0 验证记录

[English](anchor_1_release_v0_validation.md) · [中文](anchor_1_release_v0_validation.zh.md) · [文档首页](index.zh.md)

本页记录 `anchor_1_release_v0` 模型的独立验证，更新至 2026-11-30。默认反馈为 `reference`；`reconstructed` 和 `global` / `relocate` 仍保留。仓库旧模型的结果不作为此候选的验收证据。

**当前状态：Archon PC 的 V7 数值、CUDA Graph 和单动作 global / relocate 闭环已通过；这些结果不代表实体运动与实时遥操作已经验收。**

模型包以 `policy/anchor_1_release_v0/model_manifest.json` 为准。候选推理文件、contract、numeric manifest/fixture 和配置在目标验证前冻结；本页的后续更新不修改它们。

## 文件身份

| 文件 / 来源 | SHA256 |
| --- | --- |
| encoder.onnx | `b9bf0192d1f3b13dc05373390e87b7ab7704b8a5662b9a965411805941818bf2` |
| decoder.onnx | `6cd6a12ff51c581a6d41f85da822b8adf70e1bb2e316a2307dc156a8bbc1d1b3` |
| feedback_contract.json | `057abe819508cf56d656ae31843ec355bc9ff596856d0920742e07e28de9bf55` |
| numeric_fixture.npz | `95412d8f9507a456a549e7f499eb9406de82c828ab9a3b09874593da678ec114` |
| numeric_manifest.json | `fa6a0d836bd5e76d97cd751f854e4d243583e9a6b630941a03db152c9f771077` |
| g1_29dof_validated_v1.xml | `13b94775f97639f1e3056b70b44bb934077e7dec0c58164a8871cd8dee5a23c1` |

## 模型包与数值基准

验收使用模型包中配套的 ONNX、接口合同、配置、FK 和原生数值基准。
CPU 检查覆盖 reference / reconstructed 两种反馈来源、固定 token 与端到端推理及四个公开输出；
模型文件身份、配置绑定和 178 个 FK 边界也分别校验。以下按平台记录实际执行的验收范围与结果。

## Archon PC 验证结果（更新至 2026-11-29）

使用 Python ONNX Runtime 1.23.2、C++ ONNX Runtime 1.16.3、MuJoCo 3.14.0，目标机为 RTX 4090，NVIDIA 驱动 580.178.04。GPU 恢复后，分别用旧 SDK（TensorRT 10.13.0.35 / CUDA 12.4）和仓库固定 SDK（TensorRT 10.13.3.9 / CUDA runtime 12.8.90）验证同一冻结模型。

**V7 `feedback_copy178_batch1_opt1_r1` 已通过固定 SDK 下的数值、缓存、实际 CUDA Graph 重放、严格故障恢复和 global/relocate 闭环。Encoder 为 10 个 Graph 节点，Decoder 为 418 个节点。** 新模型默认采用 V7，按 encoder/decoder/contract 三 SHA 选择；旧模型保留 V5，显式配方参数优先。这里的 V7 是 TensorRT 编译配方版本，模型标识仍为 `anchor_1_release_v0`。

| 阶段 | 结果 | 范围 |
| --- | --- | --- |
| source gate | PASS | 完整 V7 源码 128/128；新增默认路由候选 136/136，均 0 skip；纯源码独立目录 |
| recipe CLI 定向回归 | PASS | 14/14；显式选择、旧模型 V5 默认回退、非法/重复值拒绝 |
| Linux 启动入口回归 | PASS | 22/22，默认新模型与历史入口 |
| C++ 单元测试 | PASS | 5/5 |
| 新模型 CPU 状态机回归 | PASS | 1 个测试，reference / reconstructed 两来源 |
| Python / C++ ONNX Runtime 原生基准 | PASS | 16 个样本；reference / reconstructed；固定 token 与端到端；四输出 |
| MuJoCo CPU 闭环 | PASS | reference，global / relocate 各 1,268 ticks |
| TensorRT V5，旧 SDK | 冷编译失败，未验收 | decoder 编译发生主机 OOM；数值和 Graph 阶段未开始 |
| TensorRT V5，固定 SDK | 未运行 | 不能把旧 SDK 的编译失败外推为此 SDK 的结果 |
| TensorRT V6，两套 SDK | 数值 / 缓存 PASS | 双来源四输出；冷编译、缓存命中与负向缓存隔离 |
| V6 Graph 请求 / 回退 / 重初始化 | 部分完成 | encoder ready（10 nodes）；decoder fallback（0 nodes），没有 decoder Graph 重放通过结论 |
| V6 严格 Graph 故障生命周期 | 未运行 | 原 8 个故障、2 个失效 stream 和 recapture-ready 门槛保留 |
| V6 TensorRT MuJoCo | PASS | 两套 SDK 下 reference、global / relocate 各 1,268 ticks，普通 TRT 推理 |
| V7 数值 / 缓存 / Graph | PASS | 16 样本、双来源、四输出、3 顺序；实际 Graph ready；普通/Graph/回退/重初始化逐位一致 |
| V7 严格故障恢复 | PASS | 8 故障、2 个真实失效捕获流；320 行动作与三 diagnostics；恢复后双方 ready |
| V7 Graph MuJoCo | PASS | reference，global / relocate 各 1,268 ticks，逐拍及 EOF 均实际 Graph ready |
| 真机 / 生产 DDS 生命周期 | 未运行 | 离线结果不构成真机或生产控制器验收 |

### CPU 原生基准数值

阈值维持 token bit-exact、action / diagnostics `atol=1e-4, rtol=0`；所有输出有限。Python 与 C++ ORT 的输出完全相同，固定 token 与端到端的最大误差相同：

| 输出 | reference 最大绝对误差 | reconstructed 最大绝对误差 |
| --- | --- | --- |
| action | 2.145767212e-06 | 2.324581146e-06 |
| reconstructed near | 1.460313797e-06 | 1.460313797e-06 |
| selected near | 0 | 1.460313797e-06 |
| feedback error | 1.192092896e-07 | 1.236796379e-06 |

新增的 CPU 状态机测试在固定机器人状态下验证准备、暂停、恢复、输入超时、EOF 和停止，两种反馈均通过。它检查输入门控和状态转换，不代表物理平衡或生产 DDS 生命周期。

### CPU 闭环与运行时数值对照

轨迹是显式指定的 Chingmu `6114/17_walk_forward_and_backward_in_straight_line`，SHA256 `cde4f173545c43763b6826e48d8e3adc39c1fcefc032cce4a19b3bb34824e1c9`。每次完成 100 个准备 ticks 和 1,168 个真实动作 ticks（23.36 秒动作）。它不是仓库默认 Pico 片段。这是单条动作上的兼容性和闭环检查，不是 beta 数据集性能对比。

| 坐标模式 | 最低 pelvis 高度 | 最大倾角 | VR5 平均误差 | VR5 P95 |
| --- | --- | --- | --- | --- |
| global | 0.749780 m | 15.0444° | 1.9302 cm | 4.4154 cm |
| relocate | 0.746706 m | 16.3417° | 1.7589 cm | 3.9774 cm |

两条 trace 上 C++ CPU 与 Python ORT 的 token、action 和三个诊断输出误差全部为 0。此结果核对相同输入下的运行时数值一致性，不代表独立物理仿真的轨迹必然相同。

本轮未启用 pelvis 高度阈值判定；表内高度和倾角是实测指标。回执的 last_recorded_state 位于最后一次物理子步前，不作为另外采集的精确仿真终态。仿真没有启动生产机器人控制器或向真机发送控制命令。

### 早期配方探索

上方矩阵记录了选择 V7 前的 V5 编译失败和 V6 普通推理范围，不作为当前部署步骤。过期快照已从工作树移除，之前版本保留在 Git 历史中。

### V7 完整复制边界配方（固定 SDK）

V7 保留 FP32、TF32 off、opt1 和 batch 1/1/1。构建 TensorRT network 时，在原来的 178 个 FK 边界逐一插入真实 D2D copy plugin，并把全部 204 个原消费者输入位置重接到复制结果；四个公开输出的名字、指针和形状保持不变。不使用 `markDebug`、输入/输出 alias、空操作或默认 CUDA stream。插件仅在 TensorRT 提供的 stream 上执行 `cudaMemcpyAsync`，不进行浮点运算，不修改 ONNX、训练权重或策略输入。

插件源码与路由实现身份为 `07266c4193f8866b7fd7da50917c7e3c97c1f8ccce526ed1c8e29a44c5decb00`，同时绑定编译缓存、序列化字段和 178 项消费者路由。损坏 header、错误 recipe、错误 plugin 身份均被实际拒绝；独立副本恢复成功，原引擎不变。保留第二轮双缓存命中检查；本轮没有宣称 V5↔V7 编译切换或不同模型切换通过。

完整主验收约 46.76 秒，单 worker 峰值 RSS 5,835,260 KiB（约 5.56 GiB），未触发 24 GiB 进程树保护。16 个原生样本、reference/reconstructed、固定 token/端到端、四输出、forward/reverse/permuted 三种顺序均通过。首次与重新初始化后的 Graph 都为 encoder ready/10 nodes、decoder ready/418 nodes；主动回退阶段另行检验。所有阶段与普通推理输出逐位一致，token 与 native golden bit-exact，保持 `atol=1e-4, rtol=0` 和全部有限值门槛。

| 输出 | reference 最大绝对误差 | reconstructed 最大绝对误差 |
| --- | --- | --- |
| action | 2.384185791e-06 | 3.397464752e-06 |
| 全部 diagnostics | 不超过 1.290813088e-06 | 不超过 1.290813088e-06 |

严格故障程序实际消耗 8 个 API 故障与 2 个真实 invalidated capture stream，累计核对双来源 320 行动作和三路 diagnostics。非注入的重放阶段逐次检查双方仍 ready；最后重初始化并重捕获成功。内部 178 个边界的同步/异步主机复制均被拒绝，4 个公开输出允许，设备边界总字节数仍为 10,008。

使用上面的同一 Chingmu 动作，两种坐标模式各 1,268 ticks，逐 tick、启动和 EOF 均核对 Graph ready 与 1,268 次成对重放计数：

| 坐标模式 | request + C++ P99 | 整拍 P95 / P99 | 最大 tick | 超过 20 ms |
| --- | --- | --- | --- | --- |
| global | 1.9675 ms | 2.0007 / 2.2622 ms | 20.1383 ms | 1 tick |
| relocate | 1.8982 ms | 2.0220 / 2.1562 ms | 20.5279 ms | 1 tick |

这是无窗口、未限速、包含 Python 通信/记录及 MuJoCo 物理的整拍时间，不是纯 GPU kernel 时间，也不是硬实时保证。最低 pelvis 高度为 0.749780 / 0.746527 m，最大倾角为 15.0444 / 16.3365 度；VR5 平均误差 1.93014 / 1.75411 cm，P95 为 4.41545 / 3.97441 cm；高度门槛未启用。该单条动作结果不构成数据集总体性能的结论。

另外对这份生产插件源码在同固定 SDK 上重新执行小网络 bit-copy 检查，包括 NaN payload、Inf、subnormal、signed zero、两个独立 context、实际 Graph memcpy 及独立进程反序列化；该检查与完整模型验收分别记录。

发布元数据 revision 2 只更新模型 README 和 model_manifest 的配方/状态，其余 8 个模型文件 SHA 不变。最终默认入口通过 `config/model_runtime_defaults.json` 绑定三 SHA；验收与控制器显式接收同一解析结果。V7 离线 helper 自动要求双方 Graph ready，旧模型仍保持 V5。无配方参数的最终入口已独立复验通过，见下一节；当前代码不表示已运行真实控制器或机器人。

### 最终默认入口复验

最终候选源码有 451 个文件（531 项公开清单），Linux source gate 为 136/136、0 skip。107 个 C++ runtime 源文件与上述完整 V7 验收逐 SHA 相同。真实 `anchor_g1_controller` 在固定 SDK 下编译、链接通过，约 32.45 秒；未执行控制器。其二进制 SHA256 为 `3388c2cd18a9f73567f2c549e496584d16b7561b38419abbc2860610b09c3dbe`。

主 validator 不指定 recipe，自动选择 V7，用相同引擎缓存完成约 38.83 秒的完整数值/Graph/负向缓存复验；此轮 `cold_build_verified=false`，冷构建证据来自前一轮。native 四组与 global/relocate 闭环均不传 `--checkpoint`、`--error-source`、`--feedback-decoder-recipe` 或 `--require-cuda-graph`，证明自动选择 `anchor_1_release_v0`、reference、V7 与强制 Graph 检查。每段 1,268 拍，启动、逐拍和 EOF 的 Graph 均为 10/418 nodes，重放计数准确匹配。

| 默认入口 | request + C++ P99 | 整拍 P95 / P99 | 最大 tick | 超过 20 ms |
| --- | --- | --- | --- | --- |
| global | 1.9989 ms | 1.9679 / 2.2718 ms | 18.6834 ms | 0 |
| relocate | 2.1019 ms | 1.9960 / 2.3421 ms | 18.7058 ms | 0 |

模型10文件及缓存3文件在本轮未变，运行时仅创建正常的空 advisory lock 文件。三 SHA 默认 profile 与解析器的字节身份也写入验收回执，修改任一都会令旧回执失效。正常路径的离线验收要求 Graph ready；故障时的普通推理回退机制保留，并由前述 8 个故障测试覆盖。短片段时延不构成真机或硬实时保证。

## 回执身份

原始回执由发布者留存，公开文档保留其校验身份：

| 回执 | SHA256 |
| --- | --- |
| independent_validation_summary.json | `0b828804a378c5c5005d1b72e0c7328f1b76e9ac58b9315cf88fe765c5bef457` |
| native_cpu.json | `8e2becc698a8835c204c54f4c81e24dd88077c7f44eba4cab74d2e6f13f5beb4` |
| sim_cpu_reference_global_r2/acceptance.json | `3fc4c01919bd2250f2caa9291c6d3bb646b21a557f6abbabb17403bffa9e29bb` |
| sim_cpu_reference_relocate/acceptance.json | `ba447fe2bd5b6fa7fcbd093e5f78c6c6ed86e44baf29d644a31d62c5f2a2e3b4` |
| cpu_policy_lifecycle_addendum.json | `f5d27428b4e8e3ea09beefca778eadd72dea0080192a22de9a66db8c0ae668da` |

2026-11-29 新增检查：

| 回执 | SHA256 |
| --- | --- |
| recipe_source_gate_20261129_result.json | `eb9addb09defb500a0fc5f4dbf6c3636fbfcd01be3ad4a9ad8bf4288aed36136` |
| V5 / 旧 SDK / v5_failure_summary.json | `ec91274ffa631c227e5c2de0c122138634d7a9c5fcfcb5a10b80844e294e2f89` |
| V6 / 旧 SDK / 主 acceptance.json | `d2f821ccb46e5863f5ee56910743ed5bf01eedb531aee02cf006e8777236dee7` |
| V6 / 旧 SDK / helper summary.json | `72203810b9413f3bec79f7bce5a4e4582d438879dc54c8347558adc81c1a18ca` |
| V6 / 固定 SDK / 主 acceptance.json | `ae02268965823c03a5eb2f0ed7e87f632ec34ee0d2c75a2eccc08e6ec108edaa` |
| V6 / 固定 SDK / summary.json | `71c1f1aa20f28216133ed0a64780d5f47091fc75a61ebaf969fdc76ece7be994` |
| V6 / 固定 SDK / validator_execution.json | `0b0deaf1b8283a2d9a70d097f14cae58a913da02449cf01050ee6014adb57591` |
| V6 / 固定 SDK / native_tensorRT.json | `32f0eb289fd0f825c034dcf0b4fa0eb9d7663b2f1d82fd58d07e7c2fc63d70e5` |
| V6 / 固定 SDK / global acceptance.json | `1f2bccdeafa0404407a5202e6f96f3e51bffeaad56212dd6b0faf8c217dca38c` |
| V6 / 固定 SDK / relocate acceptance.json | `ae3a03a9a3c0277830197cf8b9aa6b64373f5ab4b1f8dc37e9b96cb0030ef15f` |
| Copy-barrier toy / receipt.json | `6d81f9bf0406f46bee2d1fdea16fc3c5f6363378c09d4cdb8a06d2ddefd1b783` |

V7 完整模型及最终默认入口回执：

| 回执 | SHA256 |
| --- | --- |
| V7 / 完整模型主验收 | `3d5188eb7b23a4bb1e2aa628f674357f401b3dcf966986006ff16f5f705d6262` |
| V7 / 严格故障恢复 | `8604d9d24b1905a70a456ac8265f5b3c36cd5d26d4a7fca4de5b89b570d34f88` |
| V7 / 生产插件 bit-copy | `e7cbe13d6e57d2a666147777a9464cc698c3dd3b56fb3beea8f5206993f51453` |
| V7 / 独立原始证据审计 | `358825e4aabce0471644dc9f9627451e3ce7be852e586a79fbbcf0fd085756f4` |
| V7 / 最终默认入口主验收 | `dfc6a8c636ad10899fcc0f7f8e9d622486de524299b56b8e23b3f462beba44e5` |
| V7 / 最终 native | `41beaef2cdb940ac765d972d4a1ef85024eedd055ce8f9c62eadc54b38995599` |
| V7 / 最终 global | `ec6e4d55735c84600389572b87db1d6075916d3cc742bdf3202f8864c1a9bc86` |
| V7 / 最终 relocate | `eccab848a9ecf4740945242ab93040b7d2f82d3fa5fac634e019da55d2497c34` |
| V7 / 最终默认入口 summary | `0a2f51d107b461c04f39595c6cc5662125fdfc45c3436497c971cdc404d69971` |
| V7 / 最终默认入口独立原始证据审计 | `14df9d05765cc87c08490465ac7b277117632509b3980f315388906ef62704e4` |
