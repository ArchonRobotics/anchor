# Beta delivery and acceptance

[English](beta_testing.md) · [中文](beta_testing.zh.md) · [Documentation](index.md)

Updated 2026-12-01. The candidate is `anchor_1_release_v0`, with `reference` feedback and `relocate` on hardware. This procedure helps new testers identify versions, install independently and report results. Track preparation in the [delivery checklist](beta_delivery_checklist.md).

## Obtain and record a version

A formal beta tag has not yet been frozen. Use a specific commit supplied by the maintainer. Set `CODE_COMMIT` to the full delivered code SHA and check out that version in a new installation directory:

```bash
CODE_COMMIT=FULL_CODE_SHA_FROM_DELIVERY_RECORD
git checkout --detach "$CODE_COMMIT"
```

Save the following in your test record:

```bash
git rev-parse HEAD
cat VERSION
cat policy/anchor_1_release_v0/model_manifest.json
```

Record resource manifests, platform, OS and inference runtime versions. Software version, model name and TensorRT recipe are separate fields. A beta delivery record must bind code commit/tag, model SHAs, resource version, test scope and known issues. Policy, Planner and Assets are separate archives; installation supports a pinned Hugging Face release or local archives. See [resources](resources.md).

## First independent installation

1. Obtain the specified code version in a new directory. Preserve existing environments, personal calibration and recordings.
2. Restore the default model, platform resources and chosen input dependencies; follow [Installation](installation.md) to create the environment and build.
3. Verify installed release resources and the environment, saving output. Installing the three archives does not install SDK/platform dependencies or validate target engines.
4. For PNL/Pico, calibrate the current operator following the [operating guide](quickstart.md), then run the chosen entry with `--validate-only`. Planner needs no human calibration.
5. Require `VALIDATION ONLY PASS`, `controller_started=false` and `motor_commands_sent=false`. Keep the printed receipt.
6. For simulation, select a prepared H′ motion and matching simulator entry. Record coordinates and input type.
7. After onsite preparation, start the real entry. Wait for `READY_FOR_STAND`, press `]`/`S` to stand, then use the selected input's tracking key. See the operating guide for complete controls.
8. Stop normally and retain the session directory and issue description. Device recovery alone is not complete acceptance.

Optional inputs have separate dependencies: [Noitom SDK](noitom_sdk.md) for PNL, XRoboToolkit service/bindings for Pico, and the [V52 four-file package](planner.md) for Planner.

## Current validation matrix

| Scope | Available evidence | Does not establish |
| --- | --- | --- |
| Source and packaging | CPU source tests and source-boundary checks | Working CUDA, SDKs or physical deployment |
| Current model on PC | CPU/TensorRT numerics, Graph, cache, fault recovery; one-motion global/relocate closed loops | Large-scale benchmark results or stability on all motions |
| New tester installation | Pending; a delivery objective | Reproducibility from an empty directory merely because a maintainer environment works |

Detailed receipts are in [model validation](anchor_1_release_v0_validation.md) and [Planner/PNL integration](planner_pnl_release.md). Paper results are separate and are not acceptance scores for this package.

## Known limitations

- The three-archive installer and local release layout are verified. Use the resource guide to download the pinned release or install from verified caches and local archives.
- Complete platform resources still follow the existing manifest; minimal platform-specific packages are not all finished.
- Obtain PNL SDK separately and install it into this checkout's interpreter, not by copying another virtual environment.
- Hardware `global` requires independent robot-root localization; Pico human position is not a substitute. Use the default `relocate`.

## Report an issue

Record the command, expected/actual behavior and reproduction steps, then attach code/model SHAs, platform details and session logs. The launcher prints the log directory, usually `reports/teleop_*`; offline acceptance prints its own receipt path. Share only relevant logs, excluding credentials, personal calibration originals and bulk raw recordings. Use the Bug report template and [contribution guide](../CONTRIBUTING.md).

## Update and roll back

Stop the current session normally. Install and validate a new version in a separate directory before switching. Keep the validated old directory and its model/resource manifests. Roll back using that directory's own entry points; do not mix source, environments or engines. Changing Git revisions does not roll back resources, environments or engines.
