# Changelog

[English documentation](docs/README.md) · [中文文档](docs/README.zh.md)

## Unreleased

- The deployment scripts use `anchor_1_release_v0`. Earlier model packages and their launchers have been removed.
- The [resource installer](docs/resources.md) verifies the Policy, Planner and Assets archives and checks for local file conflicts before installation.
- [Offline replay](docs/offline_replay.md) supports nine bundled motions and switching between them in one session.
- After standing, Pico and Noitom PN-Link sessions hold their stance until you [select teleoperation or Planner](docs/mode_switching.md).
- [Teleoperation replay](docs/teleop_replay.md) supports replaying prepared H′ motions in MuJoCo and checking Decoder outputs against recorded tokens.
