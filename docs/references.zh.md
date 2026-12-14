# 参考与引用

[English](references.md) · [中文](references.zh.md) · [文档首页](index.zh.md)

## 引用 Anchor 1

如果你在研究中使用了 Anchor 1，请引用 [Anchor 1 论文](https://arxiv.org/abs/2611.00193)。仓库提供 [BibTeX](../README.md#citation) 和 [CITATION.cff](../CITATION.cff)。

```{include} ../README.md
:start-after: "## Citation"
:end-before: "## License"
```

## 控制与遥操作

- **NVIDIA GEAR-SONIC**。Anchor 在 [GR00T Whole-Body Control](https://github.com/NVlabs/GR00T-WholeBodyControl) 的 C++ 部署代码和 Python 运行代码上做了修改。相关论文为 Zhengyi Luo 等人的 [SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control](https://arxiv.org/abs/2511.07820)（2025）。[源码来源清单](../config/source_provenance.json)逐文件记录上游路径。[上游许可](../LICENSES/GEAR-SONIC.txt)区分 Apache-2.0 源码与采用 NVIDIA Open Model License 的原模型权重。[第三方声明](../LICENSES/GEAR-SONIC-THIRD-PARTY-NOTICES.txt)和[资产清单](../LICENSES/GEAR-SONIC-THIRD-PARTY-ASSETS.txt)描述的是上游项目。
- **Planner**。Anchor 使用 [NVIDIA MotionBricks](https://github.com/NVlabs/motionbricks#license) 的模型接口和端点处理方法。参见 Tingwu Wang 等人的 [MotionBricks: Scalable Real-Time Motions with Modular Latent Generative Model and Smart Primitives](https://arxiv.org/abs/2604.24833)（2026）。源码、权重和动作样例分别适用下文列出的条款。
- **PICO**。[Pico 遥操作](pico.zh.md)使用 XRoboToolkit。参见 Zhigen Zhao 等人的 [XRoboToolkit: A Cross-Platform Framework for Robot Teleoperation](https://arxiv.org/abs/2508.00097)（2025）。仓库随附的 [Python 绑定](https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind)采用 [MIT 许可](../external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64/LICENSE)。[接收服务](https://github.com/XR-Robotics/XRoboToolkit-PC-Service)需独立安装，采用 Apache-2.0 并附有[第三方声明](https://github.com/XR-Robotics/XRoboToolkit-PC-Service/blob/main/THIRD_PARTY_NOTICE.txt)。分发包含 `libPXREARobotSDK.so` 的 wheel 前，请核对原生 SDK 条款。
- **诺亦腾 PN-Link**。[PN-Link 遥操作](pnl.zh.md)使用 [Axis Studio](https://noitom.com/serviceinfo.html?id=1) 和 [MocapApi](https://github.com/pnmocap/MocapApi)，两者均需向诺亦腾获取并遵循其条款。Anchor 不随附该 SDK、Python 封装、头文件或原生库。安装步骤见[诺亦腾 SDK](noitom_sdk.zh.md)。

## 其他依赖与工具

| 用途 | 来源与许可 |
| --- | --- |
| 人体动作缩放 | 仓库随附 [NVIDIA SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter) 的 `HumanToRobotScaler` 子集，见[源码版本](../external_dependencies/soma_scaler/SOURCE.json)和 [Apache-2.0 许可](../external_dependencies/soma_scaler/LICENSE)。 |
| 几何计算与文件读写 | 四元数工具保留 [Kornia](../LICENSES/Kornia.txt)（Apache-2.0）和 [Ceres Solver](../LICENSES/Ceres-Solver.txt)（BSD-3-Clause）的声明。[cnpy](../LICENSES/cnpy-MIT.txt)、[PicoSHA2](../deploy/src/TRTInference/picosha2.h) 和 [xml.h](../deploy/src/g1/g1_deploy_onnx_ref/include/xml.h) 采用 MIT 许可。 |
| 机器人通信 | 安装器按 [SDK 来源记录](../external_dependencies/SDK_SOURCES.json)补齐文件。Unitree SDK2 的 [C++](../deploy/thirdparty/unitree_sdk2/LICENSE) 和 [Python](../external_dependencies/unitree_sdk2_python/LICENSE) 版本采用 BSD-3-Clause。[Cyclone DDS](../external_dependencies/cyclonedds_python/LICENSE) 可选 EPL-2.0 或 EDL-1.0。[RapidJSON](../deploy/thirdparty/unitree_sdk2/licenses/Tencent/rapidjson/LICENSE) 和 [iceoryx](../deploy/thirdparty/unitree_sdk2/licenses/eclipse-iceoryx/iceoryx/LICENSE) 保留各自条款。 |
| 数采与回放 | [数采安装脚本](../scripts/prepare_lerobot.py)下载 [Hugging Face LeRobot](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2) 的数据集模块及其 Apache-2.0 许可。另见[数采依赖清单](../requirements-collection.lock)。 |
| 推理与仿真 | [部署依赖](../requirements.in)包括 PyTorch、NumPy、SciPy、MuJoCo、Pinocchio、dex-retargeting、ONNX、ONNX Runtime、OpenCV 和 PyZMQ。分发 ONNX Runtime 原生库时，请随附 [MIT 许可](../deploy/thirdparty/onnxruntime-linux-x64-1.16.3/LICENSE)和对应版本的 `ThirdPartyNotices.txt`。另见 [gflags](../deploy/thirdparty/native/licenses/gflags/COPYING.txt) 和 [glog](../deploy/thirdparty/native/licenses/glog/COPYING) 声明。 |
| 文档 | 本站使用 [Sphinx、MyST 和主题工具](requirements.txt)构建。[素材署名](_static/ASSET_CREDITS.txt)列出 PICO 与诺亦腾教程配图、基准图表及其内嵌的 Outfit 字体（SIL OFL 1.1）。 |

## 打包运行环境

各平台版本见[依赖版本](dependencies.zh.md)。分发 wheel 或容器镜像前，请检查构建产物实际包含的库，保留相应声明，并按适用条款提供源码。

- [数采环境](../requirements-collection.lock)通过 `draccus` 引入 [pyyaml-include 1.4.1](https://pypi.org/project/pyyaml-include/1.4.1/)（GPL-3.0-or-later）。
- [电脑端部署环境](../requirements.lock)使用 [EasyDict 1.13](https://pypi.org/project/easydict/1.13/)（LGPL-3.0）。还需核对 [NLopt](https://pypi.org/project/nlopt/2.11.0/) 随包提供的编译库许可，以及 `opencv-python` 的 `LICENSE-3RD-PARTY.txt` 中适用于 FFmpeg 和 Qt 的条款。
- 如果包含 CUDA、cuDNN、TensorRT 或 Isaac Sim，请核对 NVIDIA 对相应组件和版本的分发条款。

## 再分发须知

Archon 自有的源码、文档、配置和 [9 个离线动作](../data/offline/anchor_1_release_v0/manifest.json)采用 [Apache-2.0](../LICENSE)。分发时请保留适用的许可、署名、修改记录及 [NOTICE](../NOTICE)。[另行下载的资源](resources.zh.md)需要逐项核对。**引用论文或标注来源不能替代再分发授权。**

- **策略模型（Policy）**。Apache-2.0 适用于 Archon 有权授权的模型部分。单独分发权重时，请随附[模型许可](../policy/anchor_1_release_v0/LICENSE)、[模型清单](../policy/anchor_1_release_v0/model_manifest.json)及适用的上游许可与声明。
- **Planner**。MotionBricks 源码采用 Apache-2.0，权重适用 [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/)。分发权重时，请随附该协议和适用的署名声明。[NVIDIA 样例数据评估许可](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/LICENSE.txt)第 1、2 条将[清单中的 Bones RigPlay 1 动作样例](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/README.md)及其衍生物的用途限定为内部评估和测试 NVIDIA 技术。未经另行授权，请勿对外分发由[导出脚本](../deploy/scripts/export_motionbricks_g1.py)从这些样例生成的目标姿态。
- **PICO 静止关节数据**。[PICO 正向运动学](../deploy/utils/teleop/pico_smpl_fk.py)使用 [SMPL-X](https://smpl-x.is.tue.mpg.de/) 的静止关节数据（Georgios Pavlakos 等，CVPR 2019）。商用或再分发 `smpl_rest_joints_24.npz` 前，请核对[模型条款](https://smpl-x.is.tue.mpg.de/modellicense.html)及另行取得的授权。
- **启动动作**。`deploy/reference/startup` 的 6 个 CSV 文件取自 [GEAR-SONIC 下蹲示例](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/reference/example/squat_001__A359)的前 10 帧。该片段与 Archon 自有的 9 个离线动作来源不同，请单独确认再分发许可。
- **机器人模型**。分发对应的 G1 网格时，请随附 [Unitree MuJoCo 和 ROS 版权声明](_static/UNITREE_MESH_NOTICES.txt)。分发 `meshes/revo2` 和 `meshes/brainco` 中的 [BrainCo Revo2 网格](https://github.com/BrainCoTech/revo2_description/blob/main/LICENSE)时，请保留 `LICENSE_REVO2`。定制 CAD 与其余网格请向各权利人确认授权。
