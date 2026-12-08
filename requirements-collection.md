# Collection dependency lock / 数采依赖锁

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

Run from `release/`. The example output directory must be new. The example marks all data
as synthetic and demonstrates only `observation.state[29]` and `action[64]`; it is not a
recorded robot demonstration. See [collection](docs/data_collection.en.md) and
[numeric integration](docs/integration.en.md) for real recording and reading workflows.

从 `release/` 执行，示例输出目录必须不存在。示例将全部数据标为 synthetic，只展示
29维本体状态与64维 token 的格式，不是真实机器人演示。正式流程见
[数采说明](docs/data_collection.md)与[数值接入说明](docs/integration.md)。

The installer requires `uv`, uses wheel-only installs with SHA256 checks, and runs
`uv pip check` plus the official numeric writer/reader round trip. Setup needs internet
access unless all locked wheels and the required Python version are already cached.
Recording and verification use offline Hugging Face settings and never upload data.
CPU PyTorch wheels come from `https://download.pytorch.org/whl/cpu`; other packages come
from PyPI. Downloaded content is constrained by the lock hashes.

安装需要 `uv`，只安装 wheel 并校验下载哈希，随后执行依赖一致性和官方数值读写检查。
首次安装通常需联网；若锁定 wheel 与指定 Python 已全部缓存，可离线安装。采集和
验证设置 Hugging Face 离线模式，不自动上传数据。CPU Torch 使用官方 CPU 索引，
其余包来自 PyPI，均受锁文件哈希约束。

The upstream source is pinned to official commit
[`a445d9c9da6bea99a8972daa4fe1fdd053d711d2`](https://github.com/huggingface/lerobot/tree/a445d9c9da6bea99a8972daa4fe1fdd053d711d2).
Its dataset format is **LeRobot v2.1**; the upstream Python version 0.1.0 is not the dataset
format. `external_dependencies/lerobot` contains **15 unmodified Python modules plus the
complete Apache-2.0 LICENSE and dataset-card template: 17 upstream files**. Their individual
hashes are in `SOURCE_PROVENANCE.json`. No separate Git checkout or editable install is needed.

官方源码固定于上述 commit，数据格式为 **LeRobot v2.1**，不是 v3；上游 Python 版本
0.1.0不是数据格式版本。vendor只保留**15个未修改 Python 模块、完整 Apache-2.0
LICENSE 与数据卡模板，共17个上游文件**，逐文件 SHA 在 `SOURCE_PROVENANCE.json`。
无需外部仓库 checkout 或 editable 安装。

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
