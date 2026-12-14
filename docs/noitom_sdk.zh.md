# Noitom SDK

[English](noitom_sdk.md) · [中文](noitom_sdk.zh.md) · [文档首页](index.zh.md)

PN-Link 需要 Noitom MocapApi，Pico、Planner 和离线回放无需此 SDK。

## 获取 SDK

从 [Noitom MocapApi 仓库](https://github.com/pnmocap/MocapApi)或 [Noitom 支持](https://noitom.com/serviceinfo.html?id=1)获取与主机平台匹配的 SDK 包，包含 Python wrapper 与原生库。仓库的可选依赖检查要求 Python wrapper 为 `mocap-api==0.1.1`，它与原生 SDK 版本不同。

SDK 独立于本项目源码和资源包提供，使用与再分发遵循供应方条款；来源说明见 [NOTICE](../NOTICE)。

## 安装与检查

完成[安装](installation.zh.md)，将 `/path/to/MocapApi` 替换为本地 SDK 包目录：

```bash
uv pip install --python .venv/bin/python --no-build-isolation --no-deps /path/to/MocapApi
./run.sh -c 'from mocap_api import MCPApplication, MCPSettings; print("MocapApi import OK")'
```

完成[资源下载](resources.zh.md)后，执行包含 SDK 的环境检查：

```bash
./run.sh scripts/verify_environment.py --with-noitom
```

若导入失败，检查 SDK 是否安装在当前仓库的 `.venv`、原生库架构是否匹配主机，以及所需共享库是否齐全。

## 继续 PN-Link 配置

按照 [PN-Link 遥操作](pnl.zh.md)设置 Axis Studio、检查 Avatar 标定质量并采集操作者配置。BVH 广播使用 **ZXY 旋转、勾选位移、UDP**。接收程序的 `--facing-direction Maya` 是独立设置，标定和启动时保持相同值。

有关 SDK、第三方库和配套资源的许可，请参阅[参考与引用](references.zh.md)。
