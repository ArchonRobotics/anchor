# 模型与运行资源

[English](resources.md) · [中文](resources.zh.md) · [文档首页](index.zh.md)

`anchor_1_release_v0`、Planner 和公共机器人资产以三个压缩包分发，与 Git 分开。三个包一起安装到仓库根目录。下载器需要 Python 3.9 及以上版本，无需额外安装 Python 包。

## 安装发布资源

资源已上传到 [ArchonRobotics/anchor](https://huggingface.co/ArchonRobotics/anchor)。本代码通过 `config/resource_downloads.json` 固定 revision `c04b5c865c83315ed39ee931a7c63db21638f2a9`，不会静默跟随变化的 `main`。

在匹配代码版本的仓库根目录执行：

```bash
python3 scripts/download_resources.py
```

离线安装时，将下列四个文件放在同一目录：

```text
SHA256SUMS
anchor_1_release_v0_policy.tar.gz
anchor_planner.tar.gz
anchor_assets.tar.gz
```

```bash
python3 scripts/download_resources.py --source-dir /path/to/release-archives
```

源码资源索引绑定固定 revision 对应的归档名、大小、SHA 及 `SHA256SUMS` 自身身份。

三个下载包合计约 773 MiB。除环境和后续引擎编译空间外，请为已校验缓存及解压资源预留约 2 GiB。服务器支持分段读取时，大文件最多使用 8 路 HTTPS 并行下载，否则使用单路读取。下载时会显示进度；中断后丢弃未完成的单个文件，重试复用已经完整校验的缓存，不续传部分压缩包。可用 `--cache-dir /path/to/cache` 指定其他缓存位置。

## 校验与本地文件保护

下载器自动校验 SHA256，复用一致资源；遇到文件冲突时停止并提示。个人标定、录制数据和本机编译的 TensorRT 引擎会保留。

检查已安装的资源：

```bash
python3 scripts/download_resources.py --verify-only
```

此模式不安装缺失资源，但可能下载用于校验的压缩包。

当前固定版本的 Policy 压缩包早于 Apache-2.0 许可更新。安装器按 `config/resource_downloads.json` 的 `release.policy_metadata` 校验包内旧元数据，再保留当前源码的 LICENSE、README 和模型清单；权重及推理配置的哈希不变。单独分发权重时应附带当前模型许可、清单和适用的上游声明，不能把旧压缩包直接视为已更新许可的独立交付物。

## 资源包布局

三个包都合并安装到仓库根目录：

```text
repository-root/
├── policy/anchor_1_release_v0/
│   ├── encoder.onnx
│   ├── decoder.onnx
│   └── ... matching configuration, fixture, FK and license
├── artifacts/planner/motionbricks/
│   ├── mmm_v6_g1_fp32_trt103.onnx
│   └── ... .locomotion.json, .targets.npy, .tuning.json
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

Policy 包含 10 个文件，Planner 包含 4 个文件，Assets 包含 491 个文件和 1 个相对软链接。**保留 `_assets/deploy -> ../deploy` 和配套 `deploy/` 资源。**只提取 `_assets/` 会丢失必需文件；已有代码目录优先使用安装器，避免直接用 `tar` 覆盖同名文件。

## 还需要安装什么

| 资源 | 交付方式 / 后续步骤 |
| --- | --- |
| 模型 ONNX、数值数据、配置、contract、FK 和许可 | Policy 包；源码自带的文件必须与当前代码一致 |
| Planner 模型和三个配套文件 | Planner 包；见 [Planner 配置](planner.zh.md) |
| 公共 FK、场景、网格和启动参考动作 | Assets 包，按上方布局安装 |
| 默认 9 个 H′ offline 动作 | 已包含在 Git；见[动作库](../data/offline/anchor_1_release_v0/README.zh.md) |
| PNL / Pico SDK 和平台运行库 | 按输入源另行准备；见[依赖](dependencies.zh.md)、[PNL SDK](noitom_sdk.zh.md)、[Pico](pico.zh.md) |
| Python 环境、控制器和 TensorRT 引擎 | 在目标机安装/构建；见[操作手册](installation.zh.md) |
| 个人标定与录制 | 本地产生；按当前操作者标定 |

资源安装成功不等于完整部署验收。完成平台安装与编译，再执行所选启动入口的 `--validate-only`，之后才能操作。三个包不包含 TensorRT 引擎，须在目标机编译和验收。

[发布说明](releasing.zh.md)中的完整资源组装器还需要单独提供的 SDK/平台文件；这三个包不能单独满足完整清单。
