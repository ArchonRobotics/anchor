# References and Citation

[English](references.md) · [中文](references.zh.md) · [Documentation](index.md)

## Citing Anchor 1

If you use Anchor 1 in your research, please cite the [Anchor 1 paper](https://arxiv.org/abs/2611.00193). The repository provides [BibTeX](../README.md#citation) and [CITATION.cff](../CITATION.cff).

```{include} ../README.md
:start-after: "## Citation"
:end-before: "## License"
```

## Control and teleoperation

- **NVIDIA GEAR-SONIC.** Anchor adapts C++ deployment and Python runtime code from [GR00T Whole-Body Control](https://github.com/NVlabs/GR00T-WholeBodyControl). See Zhengyi Luo et al., [SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control](https://arxiv.org/abs/2511.07820) (2025). The [source inventory](../config/source_provenance.json) maps files to their upstream paths. The [upstream license](../LICENSES/GEAR-SONIC.txt) distinguishes Apache-2.0 source from NVIDIA Open Model License weights. The [third-party notices](../LICENSES/GEAR-SONIC-THIRD-PARTY-NOTICES.txt) and [asset list](../LICENSES/GEAR-SONIC-THIRD-PARTY-ASSETS.txt) describe the upstream project.
- **Planner.** Anchor uses the model interface and endpoint processing from [NVIDIA MotionBricks](https://github.com/NVlabs/motionbricks#license). See Tingwu Wang et al., [MotionBricks: Scalable Real-Time Motions with Modular Latent Generative Model and Smart Primitives](https://arxiv.org/abs/2604.24833) (2026). See the separate terms for code, weights and sample motions below.
- **PICO.** [Pico teleoperation](pico.md) uses XRoboToolkit. See Zhigen Zhao et al., [XRoboToolkit: A Cross-Platform Framework for Robot Teleoperation](https://arxiv.org/abs/2508.00097) (2025). Anchor includes the [Python binding](https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind) under [MIT](../external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64/LICENSE). Install the [PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) separately (Apache-2.0 with [third-party notices](https://github.com/XR-Robotics/XRoboToolkit-PC-Service/blob/main/THIRD_PARTY_NOTICE.txt)). Check the native SDK terms before sharing a wheel containing `libPXREARobotSDK.so`.
- **Noitom PN-Link.** [PN-Link teleoperation](pnl.md) uses [Axis Studio](https://noitom.com/serviceinfo.html?id=1) and [MocapApi](https://github.com/pnmocap/MocapApi). Obtain both from Noitom under its terms. Anchor does not ship the SDK, Python wrapper, headers or native libraries. See [Noitom SDK](noitom_sdk.md).

## Libraries and tools

| Use | Source and license information |
| --- | --- |
| Human motion scaling | Anchor includes the `HumanToRobotScaler` subset of [NVIDIA SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter). See the [source revision](../external_dependencies/soma_scaler/SOURCE.json) and [Apache-2.0 license](../external_dependencies/soma_scaler/LICENSE). |
| Geometry and file I/O | Quaternion helpers retain [Kornia](../LICENSES/Kornia.txt) (Apache-2.0) and [Ceres Solver](../LICENSES/Ceres-Solver.txt) (BSD-3-Clause) notices. [cnpy](../LICENSES/cnpy-MIT.txt), [PicoSHA2](../deploy/src/TRTInference/picosha2.h) and [xml.h](../deploy/src/g1/g1_deploy_onnx_ref/include/xml.h) use MIT. |
| Robot communication | The installer fetches SDK files listed in the [SDK records](../external_dependencies/SDK_SOURCES.json). Unitree SDK2 [C++](../deploy/thirdparty/unitree_sdk2/LICENSE) and [Python](../external_dependencies/unitree_sdk2_python/LICENSE) use BSD-3-Clause. [Cyclone DDS](../external_dependencies/cyclonedds_python/LICENSE) offers EPL-2.0 or EDL-1.0. [RapidJSON](../deploy/thirdparty/unitree_sdk2/licenses/Tencent/rapidjson/LICENSE) and [iceoryx](../deploy/thirdparty/unitree_sdk2/licenses/eclipse-iceoryx/iceoryx/LICENSE) retain their own terms. |
| Collection and replay | The [collection installer](../scripts/prepare_lerobot.py) fetches the dataset subset of [Hugging Face LeRobot](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2) with its Apache-2.0 license. See [collection dependencies](../requirements-collection.lock). |
| Inference and simulation | [Deployment dependencies](../requirements.in) include PyTorch, NumPy, SciPy, MuJoCo, Pinocchio, dex-retargeting, ONNX, ONNX Runtime, OpenCV and PyZMQ. Keep ONNX Runtime’s [MIT license](../deploy/thirdparty/onnxruntime-linux-x64-1.16.3/LICENSE) and matching `ThirdPartyNotices.txt` with its native binaries. See also [gflags](../deploy/thirdparty/native/licenses/gflags/COPYING.txt) and [glog](../deploy/thirdparty/native/licenses/glog/COPYING). |
| Documentation | [Sphinx, MyST and the theme](requirements.txt) build this site. [Asset credits](_static/ASSET_CREDITS.txt) cover the PICO and Noitom illustrations, benchmark chart and embedded Outfit font (SIL OFL 1.1). |

## Sharing an environment

[Dependencies](dependencies.md) lists versions by platform. Before distributing wheels or a container image, check the libraries included in the actual build, keep their notices and meet any applicable source distribution requirements.

- The [collection lockfile](../requirements-collection.lock) pins [pyyaml-include 1.4.1](https://pypi.org/project/pyyaml-include/1.4.1/) (GPL-3.0-or-later) through `draccus`.
- The [PC lockfile](../requirements.lock) pins [EasyDict 1.13](https://pypi.org/project/easydict/1.13/) (LGPL-3.0). Check the compiled library license shipped with [NLopt](https://pypi.org/project/nlopt/2.11.0/) and the `opencv-python` wheel’s `LICENSE-3RD-PARTY.txt` for FFmpeg and Qt.
- Check NVIDIA’s terms for the specific CUDA, cuDNN, TensorRT and Isaac Sim components you distribute.

## Redistribution

Archon’s original code, documentation, configurations and [nine offline motions](../data/offline/anchor_1_release_v0/manifest.json) use [Apache-2.0](../LICENSE). Preserve applicable licenses, attribution and modification notices, including [NOTICE](../NOTICE). Check the [downloaded resources](resources.md) separately. **Citing a work does not grant permission to redistribute it.**

- **Policy.** Apache-2.0 covers the model contributions Archon can license. When sharing weights, include the [model license](../policy/anchor_1_release_v0/LICENSE), [manifest](../policy/anchor_1_release_v0/model_manifest.json) and applicable upstream licenses and notices.
- **Planner.** MotionBricks source uses Apache-2.0 and its weights use the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/). Keep the agreement and applicable attribution notices with the weights. Sections 1–2 of the [NVIDIA Sample Data Evaluation License](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/LICENSE.txt) limit [listed Bones RigPlay 1 samples](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/README.md) and derivatives to internal evaluation and testing of NVIDIA technologies. Do not redistribute targets derived from those samples by the [exporter](../deploy/scripts/export_motionbricks_g1.py) without separate permission.
- **PICO rest joints.** [PICO forward kinematics](../deploy/utils/teleop/pico_smpl_fk.py) uses rest joints from [SMPL-X](https://smpl-x.is.tue.mpg.de/) (Georgios Pavlakos et al., CVPR 2019). Check the [model terms](https://smpl-x.is.tue.mpg.de/modellicense.html) and any separate grant before commercial use or redistribution of `smpl_rest_joints_24.npz`.
- **Startup motion.** The six CSV files in `deploy/reference/startup` use the first ten frames of [GEAR-SONIC’s squat example](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/reference/example/squat_001__A359). Check permission to share this excerpt separately from Archon’s nine offline motions.
- **Robot models.** Include the [Unitree MuJoCo and ROS copyright notices](_static/UNITREE_MESH_NOTICES.txt) with the corresponding G1 meshes. Keep `LICENSE_REVO2` with [BrainCo Revo2](https://github.com/BrainCoTech/revo2_description/blob/main/LICENSE) meshes in `meshes/revo2` and `meshes/brainco`. Verify rights to custom CAD and other meshes with their owners.
