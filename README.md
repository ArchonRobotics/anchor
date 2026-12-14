<div align="center">

[English Docs](https://archonrobotics.github.io/anchor/) · [中文文档](https://archonrobotics.github.io/anchor/index.zh.html)

<a href="https://www.archon.tech/research/anchor1">
  <img src="https://raw.githubusercontent.com/ArchonRobotics/archonrobotics.github.io/refs/heads/main/Anchor1/anchor1-banner-v2.png" alt="Anchor 1 banner with a robot and ANCHOR 1 lettering" width="800">
</a>

# Anchor 1: Precise and Stable Humanoid Control for Whole-Body Manipulation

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

- **[2026/12/14]** We’ve released the Anchor 1 deployment code and [model weights](https://huggingface.co/ArchonRobotics/anchor).
- **[2026/10/30]** The [Anchor 1 paper](https://arxiv.org/abs/2611.00193) and [project page](https://www.archon.tech/research/anchor1) are available.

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
- **Code and examples.** Archon's source code, documentation, software configuration and nine motion examples use [Apache-2.0](LICENSE) (also supplied as [LICENSE.txt](LICENSE.txt)).
- **Third-party components.** MotionBricks Planner weights and other third-party materials retain their own terms. See [NOTICE](NOTICE).

## Acknowledgements

Anchor 1 builds on [NVIDIA GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl). We thank the upstream authors and contributors. Detailed provenance and third-party notices are recorded in [NOTICE](NOTICE).
