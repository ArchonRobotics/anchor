<div align="center">

# Anchor 1: Precise and Stable Humanoid Control for Whole-Body Manipulation
<a href="https://www.archon.tech/research/anchor1">
  <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/refs/heads/main/Anchor1/anchor1-banner-v2.png" alt="Anchor 1 banner with a robot and ANCHOR 1 lettering" width="800">
</a>
<blockquote>
  <p>“To understand is to experience the harmony between what we aim at and what is given, between the intention and the performance—and <strong>the body is our anchorage in a world</strong>.”</p>
  <p align="right">— Maurice Merleau-Ponty, <em>Phenomenology of Perception</em></p>
</blockquote>

[![Paper](https://img.shields.io/badge/arXiv-2611.00193-b31b1b.svg?style=for-the-badge&logo=arxiv)](https://arxiv.org/abs/2611.00193)
[![Project](https://img.shields.io/badge/Project-Anchor_1-2563eb.svg?style=for-the-badge)](https://www.archon.tech/research/anchor1)
[![Documentation](https://img.shields.io/badge/Documentation-Guides-475569.svg?style=for-the-badge)](https://archonrobotics.github.io/anchor/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Models-ffc107.svg?style=for-the-badge&logo=huggingface)](https://huggingface.co/ArchonRobotics/anchor)

</div>

**Anchor 1** is a whole-body controller for Unitree G1 that translates sparse motion references or motion tokens into precise, coordinated robot actions.

**Start with the [Documentation](https://archonrobotics.github.io/anchor/) · [中文文档](https://archonrobotics.github.io/anchor/index.zh.html)** for installation, resource downloads, simulation and robot deployment.

## Table of Contents

- [Highlights](#highlights)
- [News](#news)
- [Demos](#demos)
- [Documentation](#documentation)
- [Dependencies and environments](#dependencies-and-environments)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Highlights

⚓️ **Anchor 1 combines precise tracking, stable control, and a large reachable workspace with fewer unintended steps and stumbles**, making robot behavior more predictable and providing an accessible, reliable controller for teleoperation, high-level policies, and agents.

- **Precision through whole-body coordination.** Track manipulation-relevant targets while coordinating the trunk, arms, and legs.
- **Direct sparse commands.** Calibrated pelvis, wrist, and ankle poses preserve human motion intent without online joint-space retargeting.
- **Explicit corrective feedback.** Tracking errors enter the control decoder separately from motion encoding.
- **Two command interfaces.** Command the controller through sparse references or motion tokens, with reconstructed targets enabling feedback for token commands.
- **Tools for deployment and collection.** Run simulation, connect PICO or PN Link, and record body-state and policy data for external learning pipelines.

See the [paper](https://arxiv.org/abs/2611.00193) for the research and the [documentation](#documentation) for repository capabilities.

<p align="center">
  <a href="docs/_static/anchor1_release_benchmark.svg">
    <img src="docs/_static/anchor1_release_benchmark.svg" alt="Anchor 1 release performance on 15,342 In-house motions in MuJoCo, showing root, wrist and ankle position errors and local success rates for global and relocate inputs, alongside paper results and baselines" width="1200">
  </a>
</p>

⚓️ **Anchor 1 achieves the best results among the compared methods**, providing an accurate and stable humanoid controller for whole-body manipulation.

## News

- 🔥 **[2026/12/18]** [Skydive-Humanoid](https://github.com/ShengqianChen/Skydive-Humanoid) brings browser-based control from simulation to a real Unitree G1 with Anchor 1. [Watch the robot pick up a bottle and place it on a plate.](https://shengqianchen.github.io/Skydive-Humanoid/#real)
- 🔥 **[2026/12/16]** [sim2real](https://github.com/EGalahad/sim2real) adds Anchor 1 to its G1 motion tracking leaderboard, evaluating 228 motions across locomotion, manipulation, ground movements, and dance. [View the results.](https://github.com/EGalahad/sim2real/blob/main/assets/motiondecode_public_dataset_metrics.csv)
- 🔥 **[2026/12/16]** [Skydive-Humanoid](https://github.com/ShengqianChen/Skydive-Humanoid) uses Anchor 1 to control a simulated G1 through a browser. [Watch the robot pick up a can and put it in a drawer.](https://shengqianchen.github.io/Skydive-Humanoid/)
- 🔥 **[2026/12/15]** [Humanoid-Use Agent](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/main/docs/anchor.md) now supports Anchor 1 as an optional whole-body controller for G1 kitchen tasks in MuJoCo.
- 🔥 **[2026/12/14]** [EMR v0.2.6](https://github.com/Beat-in-our-hearts/EMR/releases/tag/v0.2.6) supports real-time Anchor 1 teleoperation in MuJoCo, with automatic body calibration from as few as five tracked points and dexterous hand retargeting for BrainCo Revo2. [Try it out.](https://github.com/Beat-in-our-hearts/EMR/blob/main/docs/TELEOP.md)
- 🚀 **[2026/12/14]** We’ve released the Anchor 1 deployment code and [model weights](https://huggingface.co/ArchonRobotics/anchor).
- 🏆 **[2026/11/29]** [ATLAS](https://atlas-humanoid.github.io/) evaluated six whole-body trackers in Isaac Lab. With Anchor 1, ATLAS opened a cabinet door in 60 of 60 scored attempts and picked up an apple in 18 of 20. [Table 6](https://arxiv.org/html/2611.39194v1#A3.T6)
- 📄 **[2026/10/30]** The [Anchor 1 paper](https://arxiv.org/abs/2611.00193) and [project page](https://www.archon.tech/research/anchor1) are available.

## Demos

### Single-take Teleoperation Demo

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-full.mp4">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/refs/heads/main/Anchor1/teleop-pnl-input-preview.gif" alt="Noitom PN Link teleoperation preview" width="400">
      </a>
      <br><strong>Noitom PN Link</strong>
      <br><a href="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-full.mp4">Watch full demo</a>
    </td>
    <td align="center" width="50%">
      <a href="https://archonrobotics.github.io/Anchor1/teleop-pico-input-full.mp4">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/refs/heads/main/Anchor1/teleop-pico-input-preview.gif" alt="PICO teleoperation preview" width="400">
      </a>
      <br><strong>PICO</strong>
      <br><a href="https://archonrobotics.github.io/Anchor1/teleop-pico-input-full.mp4">Watch full demo</a>
    </td>
  </tr>
</table>

### Individual Motion Demos

Twelve teleoperation demonstrations on Unitree G1 showcase whole-body reach, balance, and coordination through floor reaching, single-leg support, kneeling, deep squats, and dynamic locomotion.

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/01-bend-to-touch-the-floor.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/01-bend-to-touch-the-floor.gif" alt="Bend to Touch the Floor on Unitree G1" width="320">
      </a>
      <br><strong>Bend to Touch the Floor</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/02-single-leg-toe-taps.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/02-single-leg-toe-taps.gif" alt="Single-Leg Toe Taps on Unitree G1" width="320">
      </a>
      <br><strong>Single-Leg Toe Taps</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/03-single-knee-kneel.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/03-single-knee-kneel.gif" alt="Single-Knee Kneel on Unitree G1" width="320">
      </a>
      <br><strong>Single-Knee Kneel</strong>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/04-jogging.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/04-jogging.gif" alt="Jogging on Unitree G1" width="320">
      </a>
      <br><strong>Jogging</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/05-side-stepping.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/05-side-stepping.gif" alt="Side Stepping on Unitree G1" width="320">
      </a>
      <br><strong>Side Stepping</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/06-bend-and-reach.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/06-bend-and-reach.gif" alt="Bend and Reach on Unitree G1" width="320">
      </a>
      <br><strong>Bend and Reach</strong>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/07-fast-movement.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/07-fast-movement.gif" alt="Fast Movement on Unitree G1" width="320">
      </a>
      <br><strong>Fast Movement</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/08-ankle-touch.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/08-ankle-touch.gif" alt="Ankle Touch on Unitree G1" width="320">
      </a>
      <br><strong>Ankle Touch</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/09-squat.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/09-squat.gif" alt="Squat on Unitree G1" width="320">
      </a>
      <br><strong>Squat</strong>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/10-squat-walk.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/10-squat-walk.gif" alt="Squat Walk on Unitree G1" width="320">
      </a>
      <br><strong>Squat Walk</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/11-forward-and-backward-walking.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/11-forward-and-backward-walking.gif" alt="Forward and Backward Walking on Unitree G1" width="320">
      </a>
      <br><strong>Forward and Backward Walking</strong>
    </td>
    <td align="center" width="33%">
      <a href="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/13-repeated-single-knee-kneels.gif">
        <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/main/Anchor1/motion-demos/13-repeated-single-knee-kneels.gif" alt="Repeated Single-Knee Kneels on Unitree G1" width="320">
      </a>
      <br><strong>Repeated Single-Knee Kneels</strong>
    </td>
  </tr>
</table>

The [project page](https://www.archon.tech/research/anchor1) also demonstrates fine foot motion, teleoperation across operators and devices, and autonomous box kicking and slipper retrieval.

## Documentation

**[Open the documentation](https://archonrobotics.github.io/anchor/)** · **[中文文档](https://archonrobotics.github.io/anchor/index.zh.html)**

Follow [Installation](https://archonrobotics.github.io/anchor/installation.html) → [Download Resources](https://archonrobotics.github.io/anchor/resources.html) → [Quick Start](https://archonrobotics.github.io/anchor/quickstart.html), then choose a task below. The guides contain the commands, controls and configuration details.

| Goal | Guide |
| --- | --- |
| Install and run your first simulation | [Installation](https://archonrobotics.github.io/anchor/installation.html) · [Quick start](https://archonrobotics.github.io/anchor/quickstart.html) |
| Download Policy, Planner and Assets | [Resources](https://archonrobotics.github.io/anchor/resources.html) |
| Replay or switch the nine included motions | [Offline replay](https://archonrobotics.github.io/anchor/offline_replay.html) · [Motion library](https://archonrobotics.github.io/anchor/motion_library.html) |
| Walk using Planner | [Planner](https://archonrobotics.github.io/anchor/planner.html) |
| Calibrate and start live teleoperation | [Noitom PN-Link](https://archonrobotics.github.io/anchor/pnl.html) · [Pico](https://archonrobotics.github.io/anchor/pico.html) |
| Switch between teleoperation and Planner | [Switching modes](https://archonrobotics.github.io/anchor/mode_switching.html) |
| Prepare hardware or record data | [Hardware](https://archonrobotics.github.io/anchor/hardware.html) · [Collection](https://archonrobotics.github.io/anchor/data_collection.html) |
| Replay recorded H′ motions or verify Decoder outputs from recorded tokens | [Teleoperation replay](https://archonrobotics.github.io/anchor/teleop_replay.html) |
| Inspect interfaces and configuration | [Model I/O](https://archonrobotics.github.io/anchor/deploy_models.html) · [Coordinates](https://archonrobotics.github.io/anchor/coordinates.html) · [Configuration](https://archonrobotics.github.io/anchor/configuration.html) |

## Dependencies and environments

| Use | Source and license information |
| --- | --- |
| Human motion scaling | Anchor includes the `HumanToRobotScaler` subset of [NVIDIA SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter). See the [source revision](external_dependencies/soma_scaler/SOURCE.json) and [Apache-2.0 license](external_dependencies/soma_scaler/LICENSE). |
| Geometry and file I/O | Quaternion helpers retain [Kornia](LICENSES/Kornia.txt) (Apache-2.0) and [Ceres Solver](LICENSES/Ceres-Solver.txt) (BSD-3-Clause) notices. [cnpy](LICENSES/cnpy-MIT.txt), [PicoSHA2](deploy/src/TRTInference/picosha2.h) and [xml.h](deploy/src/g1/g1_deploy_onnx_ref/include/xml.h) use MIT. |
| Robot communication | The installer fetches SDK files listed in the [SDK records](external_dependencies/SDK_SOURCES.json). Unitree SDK2 [C++](deploy/thirdparty/unitree_sdk2/LICENSE) and [Python](external_dependencies/unitree_sdk2_python/LICENSE) use BSD-3-Clause. [Cyclone DDS](external_dependencies/cyclonedds_python/LICENSE) offers EPL-2.0 or EDL-1.0. [RapidJSON](deploy/thirdparty/unitree_sdk2/licenses/Tencent/rapidjson/LICENSE) and [iceoryx](deploy/thirdparty/unitree_sdk2/licenses/eclipse-iceoryx/iceoryx/LICENSE) retain their own terms. |
| Collection and replay | The [collection installer](scripts/prepare_lerobot.py) fetches the dataset subset of [Hugging Face LeRobot](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2) with its Apache-2.0 license. See [collection dependencies](requirements-collection.lock). |
| Inference and simulation | [Deployment dependencies](requirements.in) include PyTorch, NumPy, SciPy, MuJoCo, Pinocchio, dex-retargeting, ONNX, ONNX Runtime, OpenCV and PyZMQ. Keep ONNX Runtime’s [MIT license](deploy/thirdparty/onnxruntime-linux-x64-1.16.3/LICENSE) and matching `ThirdPartyNotices.txt` with its native binaries. See also [gflags](deploy/thirdparty/native/licenses/gflags/COPYING.txt) and [glog](deploy/thirdparty/native/licenses/glog/COPYING). |
| Documentation | [Sphinx, MyST and the theme](docs/requirements.txt) build the documentation site. [Asset credits](docs/_static/ASSET_CREDITS.txt) cover the PICO and Noitom illustrations, benchmark chart and embedded Outfit font (SIL OFL 1.1). |

### Sharing an environment

[Dependencies](docs/dependencies.md) lists versions by platform. Before distributing wheels or a container image, check the libraries included in the actual build, keep their notices and meet any applicable source distribution requirements.

- The [collection lockfile](requirements-collection.lock) pins [pyyaml-include 1.4.1](https://pypi.org/project/pyyaml-include/1.4.1/) (GPL-3.0-or-later) through `draccus`.
- The [PC lockfile](requirements.lock) pins [EasyDict 1.13](https://pypi.org/project/easydict/1.13/) (LGPL-3.0). Check the compiled library license shipped with [NLopt](https://pypi.org/project/nlopt/2.11.0/) and the `opencv-python` wheel’s `LICENSE-3RD-PARTY.txt` for FFmpeg and Qt.
- Check NVIDIA’s terms for the specific CUDA, cuDNN, TensorRT and Isaac Sim components you distribute.

<details>
<summary>中文 · 依赖与运行环境</summary>

| 用途 | 来源与许可 |
| --- | --- |
| 人体动作缩放 | 仓库随附 [NVIDIA SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter) 的 `HumanToRobotScaler` 子集，见[源码版本](external_dependencies/soma_scaler/SOURCE.json)和 [Apache-2.0 许可](external_dependencies/soma_scaler/LICENSE)。 |
| 几何计算与文件读写 | 四元数工具保留 [Kornia](LICENSES/Kornia.txt)（Apache-2.0）和 [Ceres Solver](LICENSES/Ceres-Solver.txt)（BSD-3-Clause）的声明。[cnpy](LICENSES/cnpy-MIT.txt)、[PicoSHA2](deploy/src/TRTInference/picosha2.h) 和 [xml.h](deploy/src/g1/g1_deploy_onnx_ref/include/xml.h) 采用 MIT 许可。 |
| 机器人通信 | 安装器按 [SDK 来源记录](external_dependencies/SDK_SOURCES.json)补齐文件。Unitree SDK2 的 [C++](deploy/thirdparty/unitree_sdk2/LICENSE) 和 [Python](external_dependencies/unitree_sdk2_python/LICENSE) 版本采用 BSD-3-Clause。[Cyclone DDS](external_dependencies/cyclonedds_python/LICENSE) 可选 EPL-2.0 或 EDL-1.0。[RapidJSON](deploy/thirdparty/unitree_sdk2/licenses/Tencent/rapidjson/LICENSE) 和 [iceoryx](deploy/thirdparty/unitree_sdk2/licenses/eclipse-iceoryx/iceoryx/LICENSE) 保留各自条款。 |
| 数采与回放 | [数采安装脚本](scripts/prepare_lerobot.py)下载 [Hugging Face LeRobot](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2) 的数据集模块及其 Apache-2.0 许可。另见[数采依赖清单](requirements-collection.lock)。 |
| 推理与仿真 | [部署依赖](requirements.in)包括 PyTorch、NumPy、SciPy、MuJoCo、Pinocchio、dex-retargeting、ONNX、ONNX Runtime、OpenCV 和 PyZMQ。分发 ONNX Runtime 原生库时，请随附 [MIT 许可](deploy/thirdparty/onnxruntime-linux-x64-1.16.3/LICENSE)和对应版本的 `ThirdPartyNotices.txt`。另见 [gflags](deploy/thirdparty/native/licenses/gflags/COPYING.txt) 和 [glog](deploy/thirdparty/native/licenses/glog/COPYING) 声明。 |
| 文档 | 本站使用 [Sphinx、MyST 和主题工具](docs/requirements.txt)构建。[素材署名](docs/_static/ASSET_CREDITS.txt)列出 PICO 与诺亦腾教程配图、基准图表及其内嵌的 Outfit 字体（SIL OFL 1.1）。 |

### 打包运行环境

各平台版本见[依赖版本](docs/dependencies.zh.md)。分发 wheel 或容器镜像前，请检查构建产物实际包含的库，保留相应声明，并按适用条款提供源码。

- [数采环境](requirements-collection.lock)通过 `draccus` 引入 [pyyaml-include 1.4.1](https://pypi.org/project/pyyaml-include/1.4.1/)（GPL-3.0-or-later）。
- [电脑端部署环境](requirements.lock)使用 [EasyDict 1.13](https://pypi.org/project/easydict/1.13/)（LGPL-3.0）。还需核对 [NLopt](https://pypi.org/project/nlopt/2.11.0/) 随包提供的编译库许可，以及 `opencv-python` 的 `LICENSE-3RD-PARTY.txt` 中适用于 FFmpeg 和 Qt 的条款。
- 如果包含 CUDA、cuDNN、TensorRT 或 Isaac Sim，请核对 NVIDIA 对相应组件和版本的分发条款。

</details>

## Citation

```bibtex
@article{archon2026anchor1,
    title={Anchor 1: Precise and Stable Humanoid Control for Whole-Body Manipulation},
    url={https://www.archon.tech/research/anchor1},
    author={Archon Robotics},
    year={2026},
    eprint={2611.00193},
    archivePrefix={arXiv}
}
```

## License

- **Anchor 1 policy.** Archon Robotics licenses its contributions to the `anchor_1_release_v0` weights and model-specific deployment metadata under [CC BY-NC 4.0](policy/anchor_1_release_v0/LICENSE) for noncommercial use with attribution.
- **Code and examples.** Archon's source code, documentation, software configuration and nine motion examples use [Apache-2.0](LICENSE).
- **Third-party components.** MotionBricks Planner weights and other third-party materials retain their own terms. See [NOTICE](NOTICE).

## Acknowledgements

Anchor 1 builds on [NVIDIA GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl). We thank the upstream authors and contributors. Detailed provenance and third-party notices are recorded in [NOTICE](NOTICE).
