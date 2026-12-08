# PNL 遥操作

[English](pnl.md) · [中文](pnl.zh.md) · [文档首页](index.zh.md)

先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，再按仿真、真机的顺序部署。所有命令均从仓库根目录执行。

先安装独立的 [Noitom SDK](noitom_sdk.zh.md)。PNL 可使用终端控制，无需 Pico 手柄。

## Axis Studio BVH 广播设置

在 Axis Studio 打开 **设置 → BVH 数据广播**，开启骨架输出，并设置：

| 设置项 | 值 |
| --- | --- |
| BVH 格式的旋转顺序 | **ZXY** |
| 位移 | **勾选** |
| 协议 | **UDP** |
| 本地 IP | Axis Studio 所在电脑上能与接收主机互通的网卡地址 |
| 目标 IP | 运行 PNL 标定和遥操作的主机地址：仿真电脑或机器人控制主机 |
| 目标端口 | **7012** |

本次会话的目标地址列表只保留实际接收主机，IP 按当前网络填写。

## 标定当前操作者

每次开始 PNL 遥操作前，先结束已有会话，在 Axis Studio 完成人体标定。先检查软件里的 Avatar，再采集本仓库使用的操作者标定。

### 必须检查的 Avatar 姿态

| 检查项 | 检查标准 |
| --- | --- |
| 双脚脚尖朝向 | 动捕员双脚脚尖朝前时，Avatar 的双脚脚尖也应朝前，不能出现内八或外八。 |
| 上下半身朝向 | 动捕员站直面朝前方时，Avatar 的上下半身应一致朝前。 |
| 大腿、小腿朝向 | 动捕员脚尖朝前自然站立时，Avatar 的大腿、小腿不能出现内旋或外旋。 |

### 常见标定问题

| 现象 | 检查与调整 |
| --- | --- |
| 单膝下跪动作不稳定 | 动捕员做单膝下跪动作，检查 Avatar 的下半身骨长；应接触地面的脚或膝盖不能浮空，浮空时需调整骨长。 |
| 俯身弯腰摸不到地 | 检查动捕员摸地时，软件里的 Avatar 是否也能摸到地面；如果不能，需要在 Axis Studio 调整骨长。 |
| 走路滑步、踉跄 | 检查 Avatar 是否出现漂移或走路动作变形。 |

### 任务操作时保持稳定姿态

如果任务操作容易引起向前迈步、踉跄或前倾，下半身尽量保持稳定姿态：

- 双脚稍微站开，膝盖微屈，臀部向后坐一点。
- 会带来较大扰动的上半身动作稍微放慢，例如突然抬起双手或向前伸展。

### 采集操作者标定

Avatar 自查通过后，保持自然站姿，执行下方 3 秒骨架采集。标定与启动使用相同操作者、UDP 端口和 `Maya` 朝向。上面的 `ZXY` 是 BVH 旋转顺序，不替代命令中的 `--facing-direction Maya`。

```bash
./run.sh scripts/teleop.py calibrate --teleop-source pnl \
  --udp-port 7012 --facing-direction Maya --duration 3
```

标定不会启动控制器。每次标定都会覆盖 `config/pnl.json`，下方启动命令默认读取该文件。

## 选择反馈来源

**`reference`（默认）** 使用标定映射后的 PNL 目标计算反馈；**`reconstructed`** 使用动作 token 重建目标。两种模式使用同一操作者标定和 Axis Studio 设置。需要重建反馈时，将所选仿真或真机脚本名中的 `_reference_` 换成 `_reconstruct_`。更换反馈来源前，先结束当前会话。

## 仿真部署

标定完成后启动 MuJoCo，不传机器人网卡参数：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_pnl.sh \
  --frame relocate --udp-port 7012 --facing-direction Maya
```

此例使用与真机一致的 `relocate` 坐标，也可通过 `--frame global` 选择全局坐标；说明见[坐标与标定](coordinates.zh.md)。

在另一个终端打开查看器：

```bash
./run.sh scripts/view_sim.py
```

仿真会自动准备策略站立并释放虚拟支撑。出现 `READY_FOR_HYBRID` 时，当前模式为 Planner IDLE。在启动终端按 **M** 开始 PNL 跟随，再按 **M** 返回 Planner。关闭查看器不会停止会话。

## 真机部署

先完成[真机准备](hardware.zh.md)。`ROBOT_IFACE` 指运行控制程序的主机上连接机器人控制网络的网卡，例如 `enP8p1s0`，请按实际连接替换。

先进行校验，不启动控制：

```bash
bash scripts/real/anchor_1_release_v0_reference_pnl.sh ROBOT_IFACE \
  --udp-port 7012 --facing-direction Maya --validate-only
```

然后启动会话：

```bash
bash scripts/real/anchor_1_release_v0_reference_pnl.sh ROBOT_IFACE \
  --udp-port 7012 --facing-direction Maya
```

选择 `reconstructed` 时改用：

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_pnl.sh ROBOT_IFACE \
  --udp-port 7012 --facing-direction Maya
```

启动时使用与标定相同的端口和朝向，校验和启动选择相同的反馈入口。会话内切换 Planner 保持所选反馈来源。

启动器检查标定与身体输入后，停在 `READY_FOR_STAND`。按 **S / ]** 准备策略站立并进入 Planner IDLE；确认站稳后，按 **M** 开始 PNL 跟随。真机需要明确按键请求站立，仿真则自动完成；Enter 不能跳过真机站立准备。

## 按键与模式切换

仿真和真机都在启动终端中操作：

| 按键 | 行为 |
| --- | --- |
| `READY_FOR_STAND` 时按 **S / ]** | 真机准备站立；仿真自动完成 |
| **M** | PNL 跟随 ↔ Planner |
| **O** | 暂停并回到策略站立 |
| **Enter** | 恢复所选模式 |
| **X / Ctrl+C** | 停止会话，进入阻尼退出 |

移动按键见 [Planner 按键](planner.zh.md#按键)，状态转换和输入就绪要求见[模式切换](mode_switching.zh.md)。
