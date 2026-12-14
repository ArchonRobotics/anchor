# 参与贡献

[English](contributing.md) · [中文](contributing.zh.md) · [文档首页](index.zh.md)

通过 issue 模板报告问题，提供代码版本、模型／资源身份、平台与运行时版本、完整命令、预期行为、最短复现步骤和相关日志。说明哪些只做了离线验证，是否涉及真机。分享前移除凭据、内网地址、个人标定和录制原件。

## 修改与提交

保持改动聚焦，同时更新对应中英文指南。提交使用规范标题：

```text
fix(teleop): preserve manual standing before tracking
feat(resources): verify model files before installation
docs(deploy): clarify PN-Link calibration and startup
test(control): cover stale preparation commands
```

改变控制行为、模型接口、坐标或默认值时，说明前后行为及验证范围。源码、模型、GPU、仿真和真机验证分别记录，见[验证](validation.zh.md)。

## 文档与资源

文档网站由仓库中的 Markdown 文件构建。每项任务只在一篇指南中说明，其他页面链接到该指南。新增页面时请同步更新中英文版本、导航和 `config/public_files.json`。

模型和机器人 assets 单独分发，不提交模型二进制、TensorRT 引擎、个人环境或私人录制。保留第三方来源与许可文件，遵循 [LICENSE](../LICENSE) 和 [NOTICE](../NOTICE)。
