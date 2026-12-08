# Anchor 1 beta delivery

[English documentation](docs/README.md) · [中文入口](docs/README.zh.md)

This delivery uses `anchor_1_release_v0`, reference feedback and relocate on hardware. Start with [README](README.md), [resources](docs/resources.md) and [beta acceptance](docs/beta_testing.md). Calibration and launch commands are maintained in the [operating guide](docs/quickstart.md).

The source package contains code, configuration, documentation, notices and the nine reviewed offline motions. Model weights, robot assets, vendor SDKs, personal calibration, recordings, environments and TensorRT engines are delivered separately or generated locally.

Install the matching Policy, Planner and Assets archives with `scripts/download_resources.py`. See the resource guide for the current publication status, local installation and pinned Hugging Face downloads, including current private-repository access. Model and runtime identities remain in `policy/anchor_1_release_v0/model_manifest.json`, `config/runtime_resources.json` and `config/planner_v52.json`.

After restoring resources, install the target environment, build and run offline acceptance. Build engines independently on each target. Resource installation starts no controller or motor commands; it does not replace target acceptance. Known limitations and reporting requirements are in the beta guide.
