# 故障排查

[English](troubleshooting.md) · [中文](troubleshooting.zh.md) · [文档首页](index.zh.md)

```bash
./run.sh scripts/teleop.py status
```

在启动会话的同一安装目录执行。真机启动前请阅读[准备真机会话](hardware.zh.md)。机器人在准备阶段就可能运动。

结束会话前应做好现场支撑。`./run.sh scripts/teleop.py stop` 请求阻尼退出，机器人会失去主动站立支撑。`stop --force` 仅用于硬件急停或断使能后的卡死进程清理，不提供阻尼。

日志路径随启动输出打印，一般为 `reports/teleop_*/` 的 `controller.log`、`pnl.log` / `pico.log`，
以及可选 simulation / collection 日志。离线验收还会打印 numeric receipt 和 native worker 路径。

| 现象 | 检查与处理 |
| --- | --- |
| 部署程序未构建 | 完成平台安装，运行 `bash scripts/build_cpp.sh production` 后重新验收 |
| 缺 XML、模型、sidecar 或 SHA 不匹配 | 恢复匹配清单的资源包；不要通过改名或改 SHA 绕过身份校验 |
| 缺 `pnl.json` / `pico.json`、root scale 或骨架不符 | 对当前操作员重新标定，启动时使用同一文件和朝向 |
| `MocapApi` / `xrobotoolkit_sdk` 导入失败 | 在 `run.sh` 使用的部署环境安装对应授权 SDK，勿只在另一个 venv 安装 |
| 编译/验收耗时长 | 查看当前 START/WAIT 阶段、worker 日志及最终退出码；不要重复并行启动 |
| Planner 不移动 | 核对[独立 Planner](planner.zh.md) 或[遥操作会话](mode_switching.zh.md)的操作步骤。站立后选择 Planner，再核对步态和方向输入 |
| Pico 恢复输入后不跟随 | 暂停状态下恢复输入，按左 Menu 或 Enter 恢复，检查姿态不匹配提示 |
| 端口被占用或已有会话 | 用拥有该会话的目录停止它，不用宽泛的 killall / pkill |

各项检查的范围见[分组验证](validation.zh.md)。

## 离线回放：状态查询超时

`Status reply delayed` 表示 Python 会话管理脚本（`scripts/teleop.py`）未及时收到原生控制器（`anchor_g1_controller`）的状态回复。两者运行在**同一台机器**上，通过 `tcp://127.0.0.1:5559` 通信。这条提示指本机状态通道，不是头显连接、SSH 连接或电机状态通信的断线提示。

会话脚本的单次状态请求期限为 200 ms。CPU 调度延迟、控制器输入线程未及时响应等都可能导致超时；单凭这条提示，无法确定具体原因，也不能认定控制器已经崩溃。

- 首次超时后，会话脚本重新连接并重试**只读状态查询**，窗口约为两秒。期间普通终端按键会被丢弃；**X / Ctrl+C** 仍可请求停止。
- 状态回复恢复后，清空等待中的按键。需要重新输入动作编号或重新按键；恢复连接本身不会发起新的播放命令。
- 持续无法获得状态时，会话脚本结束会话并尝试受控退出：先请求 STOP，必要时向核验属于本会话的进程发送中断信号。若控制器卡死，退出仍可能失败；发出请求不代表阻尼已经成功送达。

两秒窗口只适用于会话脚本的状态查询恢复，不是所有异常的统一宽限期。动作回放进程有自己的状态请求，遇到错误可能退出；控制器退出、控制命令失败或原生控制保护也可能更早结束会话。因此，这个窗口不保证机器人还能继续站立或播放两秒。

**阻尼退出不等于保持站立。** STOP 预期使用 `kp=0, kd=8`，机器人可能失去主动姿态支撑。正常回到站立应使用 **B / L1**。若软件显示 `STOP FAILED`，应执行现场硬件急停／断使能流程，不要认为控制已经结束。

查看启动时打印的会话日志目录：`supervisor_events.jsonl` 中的 `status_timeout`、`status_recovered`、`status_unavailable`，以及 `controller.log` 和 `offline.log`。结合时间顺序，区分状态回复延迟、数据源进程异常和控制器异常。

## 设备与仿真排查

- 头显连不上：标定前先检查 [Pico 接收服务](pico.zh.md#pico-接收服务)。
- 收不到 PN-Link 骨架：核对 [Noitom SDK 和 Axis Studio 设置](noitom_sdk.zh.md)。
- MuJoCo 默认无窗口。在另一终端执行 `./run.sh scripts/view_sim.py`。渲染卡顿时，检查 OpenGL 是否使用了 `llvmpipe` 或 `swrast` 等软件渲染器。
- Isaac 启动失败：见 [Isaac 排查](isaac_sim2sim.zh.md)。
- 资源下载失败：检查网络、磁盘空间及具体下载错误；重试或使用[离线归档](resources.zh.md)。

报告问题时按[参与贡献](contributing.zh.md)提供完整命令、代码／模型身份、最后的 START/WAIT 阶段和相关日志。
