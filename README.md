<div align="center">

[English](README.md) · [中文文档](https://gloriabhsfer.github.io/Anchor1-Blog/index.zh.html)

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
[![Documentation](https://img.shields.io/badge/Documentation-Guides-475569.svg?style=for-the-badge)](https://gloriabhsfer.github.io/Anchor1-Blog/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Models-ffc107.svg?style=for-the-badge&logo=huggingface)](https://huggingface.co/ArchonRobotics/anchor)

</div>

**Anchor 1** is a whole-body controller for Unitree G1 that translates sparse motion references or motion tokens into precise, coordinated robot actions.

**Start with the [Documentation](https://gloriabhsfer.github.io/Anchor1-Blog/) · [中文文档](https://gloriabhsfer.github.io/Anchor1-Blog/index.zh.html)** for installation, resource downloads, simulation and robot deployment.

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

**[Open the documentation](https://gloriabhsfer.github.io/Anchor1-Blog/)** · **[中文文档](https://gloriabhsfer.github.io/Anchor1-Blog/index.zh.html)**

Follow [Installation](https://gloriabhsfer.github.io/Anchor1-Blog/installation.html) → [Download Resources](https://gloriabhsfer.github.io/Anchor1-Blog/resources.html) → [Quick Start](https://gloriabhsfer.github.io/Anchor1-Blog/quickstart.html), then choose a task below. The guides contain the commands, controls and configuration details.

| Goal | Guide |
| --- | --- |
| Install and run your first simulation | [Installation](https://gloriabhsfer.github.io/Anchor1-Blog/installation.html) · [Quick start](https://gloriabhsfer.github.io/Anchor1-Blog/quickstart.html) |
| Download Policy, Planner and Assets | [Resources](https://gloriabhsfer.github.io/Anchor1-Blog/resources.html) |
| Replay or switch the nine included motions | [Offline replay](https://gloriabhsfer.github.io/Anchor1-Blog/offline_replay.html) · [Motion library](https://gloriabhsfer.github.io/Anchor1-Blog/motion_library.html) |
| Walk using Planner | [Planner](https://gloriabhsfer.github.io/Anchor1-Blog/planner.html) |
| Calibrate and start live teleoperation | [PNL](https://gloriabhsfer.github.io/Anchor1-Blog/pnl.html) · [Pico](https://gloriabhsfer.github.io/Anchor1-Blog/pico.html) |
| Switch between teleoperation and Planner | [Switching modes](https://gloriabhsfer.github.io/Anchor1-Blog/mode_switching.html) |
| Prepare hardware or record data | [Hardware](https://gloriabhsfer.github.io/Anchor1-Blog/hardware.html) · [Collection](https://gloriabhsfer.github.io/Anchor1-Blog/data_collection.html) |
| Inspect interfaces and configuration | [Model I/O](https://gloriabhsfer.github.io/Anchor1-Blog/deploy_models.html) · [Coordinates](https://gloriabhsfer.github.io/Anchor1-Blog/coordinates.html) · [Configuration](https://gloriabhsfer.github.io/Anchor1-Blog/configuration.html) |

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

Archon original source, documentation, configurations, the nine included motion examples, and Archon-owned model contributions use **Apache-2.0**. See [LICENSE](LICENSE) (also supplied as [LICENSE.txt](LICENSE.txt)), the [model license](policy/anchor_1_release_v0/LICENSE), and [NOTICE](NOTICE). Third-party portions retain their respective terms.

## Acknowledgements

Anchor 1 builds on [NVIDIA GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl). We thank the upstream authors and contributors. Detailed provenance and third-party notices are recorded in [NOTICE](NOTICE).
