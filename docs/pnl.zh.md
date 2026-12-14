# 诺亦腾 PN-Link 遥操作

[English](pnl.md) · [中文](pnl.zh.md) · [文档首页](index.zh.md)

<figure id="single-take-teleoperation-demo" class="teleop-demo">
  <video controls playsinline preload="none" width="400" height="226"
         aria-label="诺亦腾 PN-Link 一镜到底遥操作演示"
         poster="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-preview.gif"
         src="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-full.mp4"></video>
  <figcaption><a href="https://archonrobotics.github.io/Anchor1/teleop-pnl-input-full.mp4">诺亦腾 PN-Link 一镜到底遥操作演示（1:56）</a></figcaption>
</figure>

先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，再按仿真、真机的顺序部署。所有命令均从仓库根目录执行。

先安装独立的 [Noitom SDK](noitom_sdk.zh.md)。PN-Link 可使用终端控制，无需 Pico 手柄。

## 穿戴 PN-Link

按正面、侧面和背面的示例检查穿戴位置，再开始 Axis Studio 标定。

| 正面 | 侧面 | 背面 |
| --- | --- | --- |
| ![正面](_static/teleoperation/pn-link-front.jpg) | ![侧面](_static/teleoperation/pn-link-side.jpg) | ![背面](_static/teleoperation/pn-link-back.jpg) |

1. 双臂展开时，掌背、手腕和大臂传感器应三点一线，保持同一水平。自然站立时，这三处传感器与大腿外侧传感器应处于同一竖直平面。
2. 背部与腰部传感器应上下对齐，处于同一竖直平面。
3. 两侧小腿传感器稍向内侧放置；自然站立时保持左右高度一致。

**不要随意改变传感器位置。穿戴偏移会影响标定和遥操作；位置变化后应重新标定。**

| 手臂、背部和腰部对齐 | 小腿传感器位置 |
| --- | --- |
| ![手臂、背部和腰部对齐](_static/teleoperation/pn-link-arm-alignment.png) | ![小腿传感器位置](_static/teleoperation/pn-link-shins.png) |

## Axis Studio BVH 广播设置

在 Axis Studio 打开 **设置 → BVH 数据广播**，开启骨架输出，并设置：

| 设置项 | 值 |
| --- | --- |
| BVH 格式的旋转顺序 | **ZXY** |
| 位移 | **勾选** |
| 协议 | **UDP** |
| 本地 IP | Axis Studio 所在电脑上能与接收主机互通的网卡地址 |
| 目标 IP | 运行 PN-Link 标定和遥操作的主机地址：仿真电脑或机器人控制主机 |
| 目标端口 | **7012** |

本次会话的目标地址列表只保留实际接收主机，IP 按当前网络填写。

## 标定当前操作者

每次开始 PN-Link 遥操作前，先结束已有会话，在 Axis Studio 完成人体标定。先检查软件里的 Avatar，再采集本仓库使用的操作者标定。

### Axis Studio 静态与动态标定

先完成 Axis Studio 的设备标定，再进行下方 Anchor 操作员配置采集。

1. **静态校准**：按软件提示自然站立或坐下，保持静止，等待该步骤结束。
2. **动态标定**：按软件中虚拟人物的提示依次完成动作。下表展示教程中的顺序，实际操作以当前软件提示为准。

![静态校准：自然站立或坐姿](_static/teleoperation/pn-link-static.jpg)

| 顺序与动作 | 软件提示示例 |
| --- | --- |
| 1. 双手合十，放在腰前（V-pose） | ![双手合十，放在腰前（V-pose）](_static/teleoperation/pn-link-v-pose.jpg) |
| 2. 双手合十，放在胸前（B-pose） | ![双手合十，放在胸前（B-pose）](_static/teleoperation/pn-link-b-pose.jpg) |
| 3. 按提示做 OK 手势（P-pose） | ![按提示做 OK 手势（P-pose）](_static/teleoperation/pn-link-p-pose.jpg) |
| 4. 双臂水平展开（T-pose） | ![双臂水平展开（T-pose）](_static/teleoperation/pn-link-t-pose.jpg) |
| 5. 自然站立（A-pose） | ![自然站立（A-pose）](_static/teleoperation/pn-link-a-pose.jpg) |
| 6. 前后自然行走 3–4 步 | ![前后自然行走 3–4 步](_static/teleoperation/pn-link-walk.jpg) |

行走时让脚和腿朝向前方，避免内八或外八。最后回到起始位置站好，等待软件提示标定成功再移动。标定后，虚拟人物应与操作者姿态一致，没有身体扭曲。

![标定成功后的正常姿态](_static/teleoperation/pn-link-calibrated.jpg)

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

**若标定后或遥操作中出现腿部扭曲、上半身漂移、身体悬空等异常，先暂停机器人运动，检查穿戴并重新标定。确认 Avatar 与真人姿态一致后，再重新采集 Anchor 操作员配置并启动。** 下图为异常示例。

| 异常示例 1 | 异常示例 2 |
| --- | --- |
| ![异常示例 1](_static/teleoperation/pn-link-abnormal-1.jpg) | ![异常示例 2](_static/teleoperation/pn-link-abnormal-2.jpg) |

| 异常示例 3 | 异常示例 4 |
| --- | --- |
| ![异常示例 3](_static/teleoperation/pn-link-abnormal-3.jpg) | ![异常示例 4](_static/teleoperation/pn-link-abnormal-4.jpg) |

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

**`reference`（默认）** 使用标定映射后的 PN-Link 目标计算反馈；**`reconstructed`** 使用动作 token 重建目标。两种模式使用同一操作者标定和 Axis Studio 设置。需要重建反馈时，将所选仿真或真机脚本名中的 `_reference_` 换成 `_reconstruct_`。更换反馈来源前，先结束当前会话。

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

MuJoCo 会自动准备站立并释放虚拟支撑。出现 `READY_FOR_HYBRID` 时，机器人保持策略站立（`STANDING`），两种输入都未启用。按 **M** 开始 PN-Link 跟随，或按 **Enter** 启用 Planner。关闭查看器不会停止会话。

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

启动器检查标定与身体输入后，停在 `READY_FOR_STAND`。按 **S** 或 **]** 站立，机器人会保持站立，等待你选择输入。确认站稳后，按 **M** 开始 PN-Link 跟随，或按 **Enter** 启用 Planner。

## 按键与模式切换

仿真和真机都在启动终端中操作：

| 按键 | 行为 |
| --- | --- |
| `READY_FOR_STAND` 时按 **S / ]** | 真机准备站立；仿真自动完成 |
| **M** | 初次站稳后开始 PN-Link 跟随，之后在 PN-Link 与 Planner 之间切换 |
| **O** | 暂停并回到策略站立 |
| **Enter** | 初次站稳后启用 Planner，暂停后恢复所选模式 |
| **X / Ctrl+C** | 停止会话，进入阻尼退出 |

移动按键见 [Planner 按键](planner.zh.md#按键)，状态转换和输入就绪要求见[模式切换](mode_switching.zh.md)。

动捕服穿戴与 Axis Studio 标定图改编自《诺亦腾遥操作教程》，详见[图片来源](_static/ASSET_CREDITS.txt)。
