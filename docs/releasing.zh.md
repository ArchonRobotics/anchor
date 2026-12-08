# 源码、模型与资源发布

[English](releasing.md) · [中文](releasing.zh.md) · [文档首页](index.zh.md)

源码、文档、模型和平台资源按各自身份维护。日常获取与恢复见[资源页](resources.zh.md)，首次测试见[内测流程](beta_testing.zh.md)。
三个发布包使用资源页中的安装器；Hugging Face 下载固定到已上传的 revision。仍支持本地归档安装。
不要把内部旧完整目录当作新版安装包。

## 交付组成

| 产物 | 身份依据 | 交付内容 |
| --- | --- | --- |
| 源码包 | 代码 commit/tag、`config/public_files.json`、打包回执 | 代码、配置、文档、许可与来源；无 Git 历史 |
| 默认模型 | `policy/anchor_1_release_v0/model_manifest.json` | encoder/decoder ONNX、原生数值 NPZ，以及匹配的配置和 FK |
| 平台资源 | `config/runtime_resources.json` | 机器人资产和平台依赖，按原相对路径恢复，逐文件 SHA256 |
| Planner | `config/planner_v52.json` | 四文件模型与配置包 |
| 额外 SDK / 依赖 | 对应平台说明和供应方交付清单 | Pico 服务、PNL SDK、CUDA/TensorRT 等，按平台和输入准备 |

资源清单记录身份，不改变供应方许可。保留第三方来源说明；Noitom SDK 单独获取，见[PNL 依赖](noitom_sdk.zh.md)。
个人标定、私人录制、虚拟环境、build 和 engine 不进入源码或通用资源包；经审查的默认动作库是源码包中的明确例外。

## 维护者内测交付检查

1. 确定代码 commit；测试通过且完成独立安装后，再冻结软件 tag。模型名继续使用 `anchor_1_release_v0`。
2. 提供当前模型、平台资源和所选输入依赖的实际获取渠道，核对安装后路径与 SHA。
3. 写明支持平台、已完成的验证范围和[已知限制](beta_testing.zh.md#当前已知限制)。源码 CI、数值验收、仿真和实体反馈分别记录。
4. 将代码身份、模型 SHA、资源版本、环境版本、验证回执和 CHANGELOG 作为一套交付记录保存。
5. 从空目录由独立使用者走通安装；失败项留在[整理清单](beta_delivery_checklist.zh.md)，不因维护者机器已安装而关闭。

上传完成后，在 `config/resource_downloads.json` 将 `release.status` 设为 `available`，`release.revision` 设为实际完整 40 位 Hub commit；已审查的 repo ID、压缩包名/大小/SHA 及 `SHA256SUMS` 身份须与该版本一致。在干净代码目录和空缓存执行默认下载器，再检查重复安装，之后才能记录远端下载验收通过。不能仅凭本地测试启用发布。
不要在文档中放不可执行的占位 repo ID，也不要把更新远程资源等同于所有目标机已更新。

## 完整资源树组装

安装 Policy、Planner 和 Assets 时使用[资源页](resources.zh.md)的三包安装器；它不安装全部 SDK/平台依赖。
已有完整资源树、需要生成独立安装目录时，可使用现有 assembler；它会验证整个资源清单，不是按平台裁剪的最小安装器：

```bash
python3 scripts/package_release.py --check
python3 scripts/assemble_release.py --resources /path/to/anchor-resources --output /new/path/anchor-v0
cd /new/path/anchor-v0
python3 scripts/package_release.py --check
```

输入资源可包含其他旧文件，但只有清单内且哈希匹配的文件会被复制；源码文件不会被资源覆盖。
输出目录必须不存在，且不在输入树内。失败时移除本次输出，输入保留。
随后在目标路径重建环境、控制器和 engine，单独恢复自己的标定与录制。

## 文档与网站

操作文档和代码同仓维护，网站由同一份 Markdown 构建，不另写第二套 HTML 操作指令。
Blog 只迁入选定内容和素材，不导入其 Git 历史；保留素材来源。
文档 PR 构建检查，网站发布只上传生成的 HTML 目录，不能把源码仓根目录作为站点工件。
构建与部署方式见[网站维护](site-maintenance.zh.md)。

## 创建公开源码历史

现有内部历史曾包含后来移除的代码和供应方文件。正式公开时从审查后的源码包创建干净仓库，不直接把内部历史改为公开：

```bash
python3 scripts/check_source.py
python3 scripts/package_release.py /tmp/anchor-v0-source.tar.gz
mkdir /tmp/anchor-v0-public
tar -xzf /tmp/anchor-v0-source.tar.gz -C /tmp/anchor-v0-public
cd /tmp/anchor-v0-public/release
python3 scripts/check_source.py
git init -b main
git add .
git commit -m "chore(release): publish Anchor 1 deployment v0"
```

使用不存在的新输出路径。打包器生成 `.tar.gz.json` 回执，记录归档和每个文件的 SHA256。
正式发布前仍需检查公开文案、模型元数据、素材来源和许可证；打包检查通过不自动完成这些内容审查。
维护者确定公开仓库与资源地址后再发布，不推送内部 refs/tags。

## 版本与兼容性

软件、模型、传输协议和 TensorRT 配方独立编号。代码修复不要求重命名模型。
旧模型入口保留兼容，但不作为当前内测推荐路径；旧录制和会话不自动迁移。
切换前用旧版本自身的停止入口结束会话，新启动器只管理自己的会话。

模型、合同、FK 与数值基准必须来自匹配的一套文件。当前模型默认 V7；模型、运行库或配方变化后，需在目标机重新验收。
不要跨机器搬运 engine。安装、升级和回退步骤见[内测流程](beta_testing.zh.md#更新与回退)。
源码自有部分遵循 [LICENSE](../LICENSE)，第三方继承部分见 [NOTICE](../NOTICE)；不通过文档合并改变许可。
