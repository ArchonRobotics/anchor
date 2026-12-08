# Changelog

[English documentation](docs/README.md) · [中文入口](docs/README.zh.md)

Software versions are independent of the `anchor_1_release_v0` model, transport protocol and TensorRT recipe. This page records user-visible changes; detailed status is maintained in the [delivery checklist](docs/beta_delivery_checklist.md).

## Unreleased — beta delivery preparation

- Added a verified three-archive installer for Policy, Planner and Assets. It checks archive SHA256, rejects unsafe paths and conflicts, preserves local calibration/engines, and supports local archive installation. Enabled downloads from a pinned Hugging Face revision with existing-login support for private access; public downloads remain anonymous.
- English is the default for the project and documentation; Chinese guides are linked from each entry. Code and operating guides share one repository, with selected Blog content migrated without its Git history.
- The reviewed nine-motion library is included in Git. Offline replay supports standing preparation, an English motion menu and switching motions in one session; follow the [operating guide](docs/quickstart.md) for current controls.
- PNL/Pico sessions support switching to Planner after standing preparation. Pico service setup, calibration and button mappings are documented in the operating guide.
- A formal beta tag, complete minimal platform packages and independent new-user installation acceptance remain pending. This is not a formal release announcement.

## 2026-11-30 — teleoperation startup fixes

- Added preparation, policy standing and explicit tracking authorization stages to real teleoperation startup.
- Preserved pause-to-standing, stop and offline validation entries. Use the current operating guide for key mappings, which have since evolved.
- The user reported the PNL three-stage flow working onsite; see the [acceptance guide](docs/beta_testing.md) for the full validation scope.
