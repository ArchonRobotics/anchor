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

For other library licenses and guidance on distributing wheels or containers, see [Dependencies and environments](../README.md#dependencies-and-environments) in the GitHub README.

## Redistribution

Archon’s original code, documentation, configurations and [nine offline motions](../data/offline/anchor_1_release_v0/manifest.json) use [Apache-2.0](../LICENSE). Preserve applicable licenses, attribution and modification notices, including [NOTICE](../NOTICE). Check the [downloaded resources](resources.md) separately. **Citing a work does not grant permission to redistribute it.**

- **Policy.** Apache-2.0 covers the model contributions Archon can license. When sharing weights, include the [model license](../policy/anchor_1_release_v0/LICENSE), [manifest](../policy/anchor_1_release_v0/model_manifest.json) and applicable upstream licenses and notices.
- **Planner.** MotionBricks source uses Apache-2.0 and its weights use the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/). Keep the agreement and applicable attribution notices with the weights. Sections 1–2 of the [NVIDIA Sample Data Evaluation License](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/LICENSE.txt) limit [listed Bones RigPlay 1 samples](https://github.com/NVlabs/motionbricks/blob/main/assets/motions/README.md) and derivatives to internal evaluation and testing of NVIDIA technologies. Do not redistribute targets derived from those samples by the [exporter](../deploy/scripts/export_motionbricks_g1.py) without separate permission.
- **PICO rest joints.** [PICO forward kinematics](../deploy/utils/teleop/pico_smpl_fk.py) uses rest joints from [SMPL-X](https://smpl-x.is.tue.mpg.de/) (Georgios Pavlakos et al., CVPR 2019). Check the [model terms](https://smpl-x.is.tue.mpg.de/modellicense.html) and any separate grant before commercial use or redistribution of `smpl_rest_joints_24.npz`.
- **Startup motion.** The six CSV files in `deploy/reference/startup` use the first ten frames of [GEAR-SONIC’s squat example](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/reference/example/squat_001__A359). Check permission to share this excerpt separately from Archon’s nine offline motions.
- **Robot models.** Include the [Unitree MuJoCo and ROS copyright notices](_static/UNITREE_MESH_NOTICES.txt) with the corresponding G1 meshes. Keep `LICENSE_REVO2` with [BrainCo Revo2](https://github.com/BrainCoTech/revo2_description/blob/main/LICENSE) meshes in `meshes/revo2` and `meshes/brainco`. Verify rights to custom CAD and other meshes with their owners.
