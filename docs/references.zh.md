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

其他第三方库的来源、许可和环境打包说明，见 GitHub README 的[依赖与运行环境](../README.md#dependencies-and-environments)。

## 再分发须知

Archon 自有的源码、文档、配置和 [9 个离线动作](../data/offline/anchor_1_release_v0/manifest.json)采用 [Apache-2.0](../LICENSE)。分发时请保留适用的许可、署名、修改记录及 [NOTICE](../NOTICE)。[另行下载的资源](resources.zh.md)需要逐项核对。**引用论文或标注来源不能替代再分发授权。**

- **策略模型（Policy）**。Apache-2.0 适用于 Archon 有权授权的模型部分。单独分发权重时，请随附[模型许可](../policy/anchor_1_release_v0/LICENSE)、[模型清单](../policy/anchor_1_release_v0/model_manifest.json)及适用的上游许可与声明。
- **Planner**。MotionBricks 源码采用 Apache-2.0，权重适用 [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/)。分发权重时，请随附该协议和适用的署名声明。[NVIDIA 样例数据评估许可](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/LICENSE.txt)第 1、2 条将[清单中的 Bones RigPlay 1 动作样例](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/README.md)及其衍生物的用途限定为内部评估和测试 NVIDIA 技术。未经另行授权，请勿对外分发由[导出脚本](../deploy/scripts/export_motionbricks_g1.py)从这些样例生成的目标姿态。
- **PICO 静止关节数据**。[PICO 正向运动学](../deploy/utils/teleop/pico_smpl_fk.py)使用 [SMPL-X](https://smpl-x.is.tue.mpg.de/) 的静止关节数据（Georgios Pavlakos 等，CVPR 2019）。商用或再分发 `smpl_rest_joints_24.npz` 前，请核对[模型条款](https://smpl-x.is.tue.mpg.de/modellicense.html)及另行取得的授权。
- **启动动作**。`deploy/reference/startup` 的 6 个 CSV 文件取自 [GEAR-SONIC 下蹲示例](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/reference/example/squat_001__A359)的前 10 帧。该片段与 Archon 自有的 9 个离线动作来源不同，请单独确认再分发许可。
- **机器人模型**。分发对应的 G1 网格时，请随附 [Unitree MuJoCo 和 ROS 版权声明](_static/UNITREE_MESH_NOTICES.txt)。分发 `meshes/revo2` 和 `meshes/brainco` 中的 [BrainCo Revo2 网格](https://github.com/BrainCoTech/revo2_description/blob/main/LICENSE)时，请保留 `LICENSE_REVO2`。定制 CAD 与其余网格请向各权利人确认授权。
