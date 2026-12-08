# 文档网站维护

[English](site-maintenance.md) · [中文](site-maintenance.zh.md) · [文档首页](index.zh.md)

操作文档与代码在同一仓库维护。本站直接构建 `docs/` 下的 Markdown；
不要再向旧 Blog 的 HTML 页面复制安装命令、按键或模型默认值。

## 本地构建

文档使用独立的 Python 3.11 或更高版本环境，不需要部署依赖、模型或机器人。
从仓库根目录执行：

```bash
python3.11 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements.txt
.venv-docs/bin/python -m sphinx -W --keep-going -b html -d docs/build/doctrees docs docs/build/html
.venv-docs/bin/python scripts/check_docs_site.py docs/build/html
.venv-docs/bin/python -m http.server 8321 --bind 127.0.0.1 --directory docs/build/html
```

浏览器打开 `http://127.0.0.1:8321/`。静态预览只绑定本机，不创建远程隧道或访问口令。
没有 Git 元数据的源码包需通过 `DOCS_SOURCE_REF` 指定对应源码 commit，
让文档中的源码链接指向正确版本。网页正文与仓库 Markdown 共用一份来源。

## 页面与链接

默认英文使用 `name.md`，中文使用 `name.zh.md`，每页提供对应语言入口。中英文的命令、按键、默认值和动作编号同步维护；新增页面在 `index.md`、`index.zh.md` 和两份总目录登记。旧 `.en.md` 地址引用同一份英文正文以保持兼容。过期快照已删除，之前版本保留在 Git 历史中。

指向源码文件和根 README 的链接在网站中解析到同一源码 commit 的 GitHub 文件，不发布整个代码树，也不另复制一套 HTML 正文。

图标、品牌配色来自此前的 Anchor1-Blog 初稿，迁入范围与来源记录在
[`_static/ASSET_CREDITS.txt`](_static/ASSET_CREDITS.txt)。旧站的设备配图、论文成绩和
架构插图尚未作为当前发布模型内容迁入，待逐项核对。Blog 的 Git 历史和临时共享脚本不迁入。

## 导航与范围

`index.md` 与 `index.zh.md` 定义三组导航。侧边栏直接读取对应 toctree，只显示当前语言；`README.md` 是 GitHub 中的等价索引。命令集中维护在所属任务指南，其他页面链接引用；兼容 `.en.md` 页面包含同一份英文来源。

历史回执、接入日志、交付清单和维护者发布流程保留在 Git，但由 `conf.py` 排除，不生成网页、不复制 Markdown，也不进入站内搜索。这不删除 Git 文件或历史，仅是网站内容边界。

最终托管地址确定前，根 README 指向版本对应的文档源码。发布时同时替换 badge 与入口，不填写猜测的网址。

## CI 与发布

`.github/workflows/docs.yml` 在 push 和 pull request 时仅构建、检查并保存预览产物，
不会自动公开站点。文档构建使用 `-W`，警告会导致检查失败。

准备对外发布后，由维护者手动执行 workflow，并选择 `publish=true`；
确认 GitHub Pages 的站点可见性符合交付范围。Pages 只接收 `docs/build/html/`，
不上传仓库根目录、模型、SDK 或私人配置。未获准对外发布的内测内容不得随站点公开。

资源配置固定 Hugging Face revision 与归档 SHA；文档中的访问状态、模型／平台版本及验证范围应与发布版本一致。
