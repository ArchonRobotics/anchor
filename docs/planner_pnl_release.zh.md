# Planner V52 与 PNL 入口

[English](planner_pnl_release.md) · [中文](planner_pnl_release.zh.md) · [文档首页](index.zh.md)

2026-11-30：planner 和 PNL/Pico root scale 对齐 LHM-Robot
提交 `ed82b991f227556614f8248e1a6217e20d3e6ad9`。
模型仍为 `anchor_1_release_v0`，默认 reference；真机坐标系仍叫 relocate，使用 V7。

标定、正式启动和停止命令集中见[操作手册](quickstart.zh.md)。本页记录接入配置与验收证据。

## Planner

配套 profile 为 `20261125_v52_compact_inplace_turn`。
将 `config/planner_v52.json` 列出的 ONNX、targets、locomotion、tuning 四文件放在
`artifacts/planner/motionbricks/`。其中 tuning 的源副本在
`deploy/config/planner/v52_compact_inplace_turn.json`。部署会检查 tuning 存在且合法。
默认文件名为 `mmm_v6_g1_fp32_trt103.onnx`，目标机独立编译 engine。

迁入参考动作循环、连续转向、进度重定时和最终混合参考的双脚间距投影。
键盘采用相同 V52 命令算法：慢走三档 0.3/0.4/0.5 m/s，移动转向上限
0.25 rad/s，原地转向上限 0.4 rad/s，转向加速度 0.5 rad/s²，0.5 秒输入超时。
保留 Anchor 的会话所有权、START/PAUSE/STOP、遥控器松键及回中保护。

## PNL / Pico

```bash
# 仅接收骨架做标定，不启动控制器；操作员切换后重新执行。
./run.sh scripts/teleop.py calibrate --teleop-source pnl \
  --udp-port 7012 --facing-direction Maya

# 只验收资源、引擎和运行配置，不创建控制会话，不启动电机。
bash scripts/real/anchor_1_release_v0_reference_pnl.sh NETWORK_INTERFACE --validate-only
bash scripts/real/anchor_1_release_v0_reference_planner.sh NETWORK_INTERFACE --validate-only
```

PNL 配置默认 `config/pnl.json`，Pico 默认 `config/pico.json`；都不随 Git 分发。
可用 `--scaler-config PATH` 指定当前操作员的标定。SDK 需按授权单独安装，
PNL 使用 MocapApi，Pico 使用 XRoboToolkit；二者不随源码迁移重新分发。
PNL 使用 `--source axis`，先检查 59 关节顺序与骨长，再等五帧映射窗口就绪，
之后监督器才能启动控制器。当前入口支持同一会话切换 Planner 与遥操。PNL 不依赖 Pico 按钮：终端 `]`/`S` 或宇树 Start 进入策略站立和 Planner IDLE，`M` 切换 PNL 跟随与 Planner；`O` 或宇树 A 暂停，Enter 恢复所选模式；
`X`/Ctrl+C 或宇树 Select 走 STOP。首次连接须先松开按钮。Pico 的组合键和 Menu 语义见[操作手册](quickstart.zh.md)。
`_pnl.sh` 也提供 mujoco/isaac_sim 和 reconstructed 版本。

正式遥操将同一命令的 `--validate-only` 去掉；这会启动控制会话。
本次验证不包含该操作，也不替代实时佩戴、延迟和实体机器人运动验证。

root scale 的规则与来源版本一致：

- PNL：G1 静态根高度 /（人体 Hips 到最低 Foot 的高度 + 0.078 m）。
- Pico：G1 静态根高度 /（人体 Hips 到最低 Foot/ToeBase 的高度）。
- 修正在静态标定阶段完成；保持原 14-link H′ 和五点策略输入，不逐帧额外平移根节点。
- 旧标定缺少参考标签、数值不一致或骨架不匹配时拒绝启动，重新标定；不只改 metadata。

通用检查命令见[分组验证](validation.zh.md)；目标环境与实时输入需单独验收。
