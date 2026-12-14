---
orphan: true
---

# Collection dependency lock / 数采依赖锁

[Documentation home](index.md) · [中文文档首页](index.zh.md)

The collector uses a separate `.venv_collect`: **CPython 3.10.19, Linux x86_64**.
`requirements-collection.lock` pins all 52 installed distributions and their download hashes.
`requirements-collection.in` records direct dependencies. This environment writes and reads
numeric datasets; robot inference uses the separate `.venv` and `requirements.lock`.

数采使用独立 `.venv_collect`，基线为 **CPython 3.10.19 / Linux x86_64**。
`requirements-collection.lock` 锁定52个实际安装包及下载 SHA256，`.in` 记录直接依赖。
该环境负责数值数据集读写；机器人推理仍使用独立 `.venv` 和 `requirements.lock`。

```bash
bash scripts/setup_collection.sh
./run_collection.sh scripts/verify_collection.py --report reports/collection_environment.json
./run_collection.sh scripts/record_pico.py --help
./run_collection.sh examples/lerobot_body_example.py --output data/demos/body_format_001 --frames 5
```

Run these commands from the repository root. Use a new output directory for the
synthetic example with `observation.state[29]` and `action[64]`. See [collection](data_collection.md)
and [numeric integration](integration.md) for recording and reading workflows.

从仓库根目录执行以上命令。示例使用合成数据展示 29 维本体状态与 64 维 token 的格式，
输出目录必须不存在。实际操作见[数采说明](data_collection.zh.md)和[数值接入说明](integration.zh.md)。

The installer requires `uv`. It checks wheel hashes, runs `uv pip check`, then writes and
reads a test dataset with the official API. CPU PyTorch wheels come from
`https://download.pytorch.org/whl/cpu`. Other packages come from PyPI.
Recording and verification use Hugging Face offline mode and never upload data.

安装需要 `uv`。脚本校验 wheel 哈希，执行 `uv pip check` 并用官方 API 写入和回读测试数据。
CPU PyTorch 使用官方 CPU 索引，其余软件包来自 PyPI。采集和验证使用 Hugging Face
离线模式，不上传数据。

## LeRobot sources / LeRobot 源码

Setup fetches 17 files from [LeRobot commit `a445d9c9`](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2),
including 15 Python modules, the complete Apache-2.0 license and the dataset-card template.
It checks each file against `config/runtime_resources.json` before installing it under
`external_dependencies/lerobot/`. The generated `SOURCE_PROVENANCE.json` records the
revision and SHA-256 digests. Reruns verify existing files and stop on any mismatch.
To replace an invalid installation, move the old directory aside before running setup again.

脚本从上述固定提交下载 15 个 Python 模块、完整的 Apache-2.0 许可证和数据卡模板，
共 17 个文件。逐项核对 `config/runtime_resources.json` 后，脚本将文件安装到
`external_dependencies/lerobot/`，并生成 `SOURCE_PROVENANCE.json` 记录版本和 SHA-256。
重复安装会校验已有文件，发现不一致时停止。如需重新安装，请先将旧目录移到其他位置。

For offline setup, cache Python 3.10.19 and all locked wheels in advance. Set
`UV_CACHE_DIR` to the populated cache if it differs from `.cache/uv`. Alternatively,
export `UV_FIND_LINKS=/path/to/wheels` with all 52 locked wheels in that directory.
With `UV_OFFLINE=1`, setup uses that directory and ignores registry indexes. The source
directory can be the pinned upstream checkout or a previously prepared
`external_dependencies/lerobot/` directory. Use Python 3.10 or later for the helper.

离线安装前，请准备好 Python 3.10.19 和全部锁定的 wheel 缓存。若缓存不在 `.cache/uv`，
请设置 `UV_CACHE_DIR`。也可以将 52 个锁定的 wheel 放在一个目录中并执行
`export UV_FIND_LINKS=/path/to/wheels`。指定 `UV_OFFLINE=1` 后，安装脚本会使用该目录并忽略软件包索引。
使用 Python 3.10 或更高版本执行以下命令。将示例路径替换为
上述固定版本的 LeRobot 仓库根目录或已准备好的 `external_dependencies/lerobot/`。

```bash
python3 scripts/prepare_lerobot.py --source-dir /path/to/lerobot
python3 scripts/prepare_lerobot.py --verify-only
UV_OFFLINE=1 bash scripts/setup_collection.sh
```

## Dependency scope / 依赖范围

This is the dataset runtime import closure. It excludes ACT, Diffusion Policy, π policy
implementations, optimizers, environments, trainers, upstream training CLIs, and concrete
camera/motor/robot device implementations. Official dataset imports still require media
helpers and device configuration dataclasses. Pillow, torchvision, and PyAV therefore remain
installed even though the release writer accepts **numeric one-dimensional vectors only**.
It rejects image/video features and does not start camera, hand, or video services.

本环境仅包含官方 dataset 模块的运行依赖闭包，不含 ACT、Diffusion Policy、π 策略、
optimizer、环境、训练器、上游训练 CLI 或具体相机/电机/机器人驱动实现。官方 dataset
模块仍硬导入媒体辅助函数及设备配置 dataclass，因此保留 Pillow、torchvision、PyAV。
本包 writer **只接受一维数值向量**，拒绝 image/video，不启动相机、手部或视频服务。

| Dependency / 依赖 | Pinned version / 固定版本 |
| --- | --- |
| PyTorch | `2.6.0+cpu` |
| torchvision | `0.21.0+cpu` |
| NumPy | `2.2.6` |
| datasets | `3.6.0` |
| PyArrow | `20.0.0` |
| PyAV | `14.2.0` |
| Pillow | `11.2.1` |

The full 52-package lock is authoritative. Verification checks exact installed versions,
source identity, two official writer/reader episodes, numeric values, tasks and indices,
nominal 50 Hz timestamps, finite statistics, discard, locking, and refusal to overwrite.
It also checks that unsupported image/video features are rejected. Missing optional values
must use finite placeholders and validity masks; downstream consumers must exclude them
from training and recompute the relevant normalization statistics.

完整52包锁为版本依据。验证检查实际版本与源码、官方两段数值读写、任务与索引、
标称50 Hz时间戳、有限统计、丢弃片段、独占锁和拒绝覆盖，并检查不支持的图像/视频
feature会被拒绝。缺测只能使用有限占位值加有效性掩码，外部训练需过滤占位值并重算
对应字段的归一化统计。

To add a numeric adapter's SDK dependencies, edit `.in`, regenerate the hash-pinned lock
on the supported platform, review changes, then reinstall and verify. Extra packages
outside the lock fail verification. Do not alter the main inference environment.

新增数值适配器 SDK 依赖时，应修改 `.in`，在支持的平台重新生成带哈希的锁，审查
差异后重新安装和验证。环境中的额外未锁包会导致检查失败，不改动主推理环境。

```bash
uv pip compile requirements-collection.in --python .venv_collect/bin/python \
  --index-strategy unsafe-best-match --generate-hashes --no-build \
  --output-file requirements-collection.lock
bash scripts/setup_collection.sh
```
