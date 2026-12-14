# 配置

[English](configuration.md) · [中文](configuration.zh.md) · [文档首页](index.zh.md)

`anchor_1_release_v0` 启动脚本选择策略、输入类型和运行默认配置。任务需要其他设置时，可使用下方参数。相对路径均以仓库根目录为基准。

## 配置文件

| 文件 | 用途 |
| --- | --- |
| `policy/anchor_1_release_v0/observation_config.yaml` | 模型观测布局、反馈与 FK 设置 |
| `config/pnl.json`、`config/pico.json` | 本机生成的当前操作者标定 |
| [Planner 配置](../config/planner_v52.json) | Planner 模型路径与调参设置 |
| `config/model_runtime_defaults.json` | 按模型身份选择引擎配方 |
| `config/resource_downloads.json` | 下载脚本使用的 HF revision 与压缩包校验和 |
| `config/runtime_resources.json` | 验证工具使用的资源路径与文件身份 |

通过[下载资源](resources.zh.md)安装 policy、Planner 和 Assets。同一模型的 ONNX、YAML、FK XML 与验证文件应配套使用，TensorRT 引擎在目标主机编译。

## 常用参数

| 参数 | 默认值 | 适用范围 |
| --- | --- | --- |
| `--frame global\|relocate` | 仿真：`global`；真机：`relocate` | 所有输入；实时仿真示例显式使用 `relocate` |
| `--error-source reference\|reconstructed` | `_reference_` 入口使用 `reference`；`_reconstruct_` 入口使用 `reconstructed` | 所有输入 |
| `--validate-only` | 不启用 | 检查所选部署，不启动控制会话 |
| `--scaler-config PATH` | 按来源选择 `config/pnl.json` 或 `config/pico.json` | PN-Link/Pico 操作者配置；PN-Link 常规流程为每次会话前重新生成默认文件 |
| `--udp-port PORT` | `7012` | PN-Link 接收端口 |
| `--facing-direction Maya\|Mujoco` | `Maya` | PN-Link；标定与启动须保持一致 |

坐标含义见[坐标与标定](coordinates.zh.md)，反馈含义见[模型输入输出](deploy_models.zh.md)。更改这些设置需要重启会话。

## 离线动作选择

| 参数 | 行为 |
| --- | --- |
| `--list-motions` | 列出动作库后退出 |
| `--motion ID` | 预选动作库中的动作，之后仍可按 **N** 打开选择菜单 |
| `--motion-library PATH` | 选择含 `manifest.json` 的动作库目录；默认 `data/offline/anchor_1_release_v0` |
| `--motion-file PATH` | 使用单个已准备的 H′ NPZ，替代动作库；不提供动作选择菜单 |

这些参数用于命名的离线启动脚本，选择与播放顺序见[离线回放](offline_replay.zh.md)。

## 模型与参考资源覆盖

| 参数 | 含义 |
| --- | --- |
| `--checkpoint PATH` | 完整 policy 目录，或不含 `_encoder.onnx` / `_decoder.onnx` 的模型前缀；encoder 和 decoder 必须来自同次导出 |
| `--obs-config PATH` | 匹配的部署 YAML；默认模型旁的 `observation_config.yaml` |
| `--obs-architecture auto\|legacy\|feedback` | 观测布局检查；`auto` 使用 YAML，当前发布入口选择 `feedback` |
| `--planner-file PATH` | Planner ONNX，需配套 `.targets.npy`、`.locomotion.json` 和 `.tuning.json` |
| `--motion-data PATH` | 控制器启动参考 CSV 目录，默认 `deploy/reference`，与离线动作库不同 |

这些参数用于选择已有的兼容资源，不转换模型或动作格式。控制请求和状态字段见[控制状态与协议](control_flow.zh.md)。
