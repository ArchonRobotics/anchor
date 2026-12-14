# Models and runtime resources

[English](resources.md) · [中文](resources.zh.md) · [Documentation](index.md)

`anchor_1_release_v0`, Planner and shared robot assets are delivered as three archives, separately from Git. Install them together at the repository root. The downloader requires Python 3.9 or newer, with no additional Python packages.

> For upgrades, use a fresh checkout to avoid conflicts with previously installed models and assets.

## Install the release resources

Download the archives from [ArchonRobotics/anchor](https://huggingface.co/ArchonRobotics/anchor). The installer selects the matching version from `config/resource_downloads.json`.

Run from the root of the matching code checkout:

```bash
python3 scripts/download_resources.py
```

For offline installation, put these four files in one directory:

```text
SHA256SUMS
anchor_1_release_v0_policy.tar.gz
anchor_planner.tar.gz
anchor_assets.tar.gz
```

```bash
python3 scripts/download_resources.py --source-dir /path/to/release-archives
```

The source catalog binds the archive names, sizes, hashes and the identity of `SHA256SUMS` for the pinned revision.

The three downloads total approximately 773 MiB. Allow about 2 GiB of free space for the verified cache and extracted resources, in addition to your environment and later engine builds. Large files use up to eight HTTPS range requests in parallel when the server supports them; otherwise the installer uses one stream. Downloads show progress. An interrupted run discards its incomplete file and reuses fully verified cached downloads on retry; it does not resume a partial archive. Use `--cache-dir /path/to/cache` to store the archives elsewhere.

## Verification and local-file protection

The installer checks SHA256 automatically, reuses matching resources and stops on file conflicts. Personal calibration, recordings and locally built TensorRT engines are preserved.

To check installed resources:

```bash
python3 scripts/download_resources.py --verify-only
```

This mode does not install missing resources, but may download archives needed for verification.

The installer preserves the code checkout's model license and manifest. When redistributing weights, include those files and the applicable upstream notices. Before repackaging Planner or Assets, check the [redistribution terms for motions, skeleton data and meshes](references.md#redistribution).

## Asset package layout

All three archives merge at the repository root:

```text
repository-root/
├── policy/anchor_1_release_v0/
│   ├── encoder.onnx
│   ├── decoder.onnx
│   └── ... matching configuration, fixture, FK and license
├── artifacts/planner/motionbricks/
│   ├── mmm_v6_g1_fp32_trt103.onnx
│   ├── ... .locomotion.json, .targets.npy, .tuning.json
│   ├── NVIDIA-Open-Model-Agreement.txt
│   └── NOTICE.txt
├── _assets/
│   ├── feedback_fk/
│   ├── g1_brainco_fk_matched/
│   └── deploy -> ../deploy
└── deploy/
    ├── data/robot_model/
    ├── g1/
    ├── reference/startup/
    └── utils/teleop/presets/smpl_rest_joints_24.npz
```

Policy includes 10 files. Planner includes four runtime files, the model agreement and a notice. Assets includes 491 files and one relative symlink. **Keep `_assets/deploy -> ../deploy` and the accompanying `deploy/` resources.** Extracting only `_assets/` would lose required files. Prefer the installer over an unrestricted `tar` extraction into an existing checkout.

## What remains to install

| Resource | Delivery / next step |
| --- | --- |
| Model ONNX, fixture, configuration, contract, FK and license | Policy archive; source-owned files must match the current checkout |
| Planner model and three companion files | Planner archive; see [Planner setup](planner.md) |
| Shared FK, scenes, meshes and startup references | Assets archive, in the layout above |
| Nine default H′ offline motions | Included in Git; [motion library](motion_library.md) |
| PN-Link / Pico SDK and platform libraries | Prepare separately for the chosen input; [dependencies](dependencies.md), [PN-Link SDK](noitom_sdk.md), [Pico](pico.md) |
| Python environment, controller and TensorRT engines | Install/build on the target; [operating guide](installation.md) |
| Personal calibration and recordings | Generated locally; calibrate for the current operator |

A successful resource install is not full deployment acceptance. Complete platform setup and compilation, then use the selected launcher's `--validate-only` entry before operation. TensorRT engines are intentionally absent from these archives and must be built/validated on the target.
