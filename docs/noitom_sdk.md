# Noitom SDK

[English](noitom_sdk.md) · [中文](noitom_sdk.zh.md) · [Documentation](index.md)

PN-Link requires Noitom MocapApi. Pico, Planner and offline replay do not need this SDK.

## Obtain the SDK

Get the platform-matching MocapApi package, including its Python wrapper and native libraries, from [Noitom's MocapApi repository](https://github.com/pnmocap/MocapApi) or [Noitom support](https://noitom.com/serviceinfo.html?id=1). The repository's optional dependency check expects Python wrapper `mocap-api==0.1.1`; this is distinct from the native SDK version.

The SDK is supplied separately from this project's source and resource packages. Follow the vendor's usage and redistribution terms; see [NOTICE](../NOTICE) for attribution.

## Install and verify

Complete [Installation](installation.md), then replace `/path/to/MocapApi` with the local SDK package directory:

```bash
uv pip install --python .venv/bin/python --no-build-isolation --no-deps /path/to/MocapApi
./run.sh -c 'from mocap_api import MCPApplication, MCPSettings; print("MocapApi import OK")'
```

After [resource download](resources.md), run the SDK-inclusive environment check:

```bash
./run.sh scripts/verify_environment.py --with-noitom
```

If import fails, check that the SDK is installed in this checkout's `.venv`, its native library matches the host architecture, and its shared-library dependencies are available.

## Continue with PN-Link

Follow [PN-Link teleoperation](pnl.md) to configure Axis Studio, check Avatar calibration and capture the operator profile. BVH broadcast uses **ZXY rotation, displacement enabled and UDP**. The receiver's `--facing-direction Maya` is a separate setting; use the same value for calibration and startup.

For SDK, library and asset licenses, see [References and Citation](references.md).
