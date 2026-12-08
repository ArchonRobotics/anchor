# Contributing

[English](contributing.md) · [中文](contributing.zh.md) · [Documentation](index.md)

Report bugs with the issue template and include the code revision, model/resource identity, platform/runtime versions, exact command, expected behavior, reproduction steps and relevant session logs. State which checks were offline and whether live hardware was involved. Remove credentials, private tokens and personal calibration before sharing logs.

## Changes and commits

Keep changes focused and update the relevant guide in both languages. Use conventional commit titles:

```text
fix(teleop): preserve manual standing before tracking
feat(resources): verify model files before installation
docs(deploy): clarify PNL calibration and startup
test(control): cover stale preparation commands
```

When changing control behavior, model interfaces, coordinates or defaults, describe the before/after behavior and validation scope. Keep source, model, GPU, simulation and hardware validation separate; see [Validation](validation.md).

## Documentation and resources

The website is built from this repository's Markdown. Maintain one canonical explanation per task and link to it from other guides; see [Site maintenance](site-maintenance.md). Update both languages, navigation and the approved source file list when adding pages.

Models and robot assets are distributed separately. Do not commit model binaries, TensorRT engines, personal environments or private recordings. Keep third-party attribution and license files intact; follow [LICENSE](../LICENSE) and [NOTICE](../NOTICE).
