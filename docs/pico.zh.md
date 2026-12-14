# Pico 遥操作

[English](pico.md) · [中文](pico.zh.md) · [文档首页](index.zh.md)

<figure id="single-take-teleoperation-demo" class="teleop-demo">
  <video controls playsinline preload="none" width="400" height="226"
         aria-label="Pico 一镜到底遥操作演示"
         poster="https://archonrobotics.github.io/Anchor1/teleop-pico-input-preview.gif"
         src="https://archonrobotics.github.io/Anchor1/teleop-pico-input-full.mp4"></video>
  <figcaption><a href="https://archonrobotics.github.io/Anchor1/teleop-pico-input-full.mp4">Pico 一镜到底遥操作演示（0:55）</a></figcaption>
</figure>

先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，再按仿真、真机的顺序部署。所有命令均从仓库根目录执行。

本节按键适用于本仓库的 `anchor_1_release_v0_reference_teleop.sh` 会话。使用其他 UI 时，先确认它调用的是同一入口；共享 Pico 接收服务不表示共享同一套控制按键。

## 穿戴五个追踪器

**我们强烈建议使用 5 个追踪器并开启大腿增强模式。** 模型需要准确跟踪操作者的下肢动作。追踪器数量较少时，人体姿态估计的精度可能下降，影响遥操作效果。

本教程使用两个大腿追踪器、两个脚踝追踪器和一个腰部追踪器。

| 正面 | 背面 |
| --- | --- |
| ![正面](_static/teleoperation/pico-front.jpg) | ![背面](_static/teleoperation/pico-back.jpg) |

1. 左右大腿、左右脚踝的追踪器分别戴在对应位置。同组左右追踪器的高度、朝向应一致，绑带固定牢靠。
2. 腰部追踪器佩戴在背部正中，并与软件中的“腰部佩戴位置”设置保持一致。
3. 确保追踪器没有被衣物遮挡，运动时不会转动或滑移。**标定后不要移动追踪器；位置变化后重新标定。**

| 大腿与脚踝位置 | 腰部位置 |
| --- | --- |
| ![大腿与脚踝位置](_static/teleoperation/pico-leg-trackers.png) | ![腰部位置](_static/teleoperation/pico-waist-tracker.png) |

## Pico 接收服务

头显连接前，部署主机必须运行 **XRoboToolkit 接收服务**。它接收头显数据，不启动机器人控制或电机。
标定命令会自动检查并启动该服务；如果希望先在头显中连接主机，再执行标定，可先手动运行：

```bash
# Run from the repository root on the deployment host.
mkdir -p reports
./run.sh -c 'from deploy.utils.teleop.pico_body_source import ensure_robotics_service_running, DEFAULT_ROBOTICS_SERVICE; print(ensure_robotics_service_running(DEFAULT_ROBOTICS_SERVICE))' > reports/pico_service.log 2>&1

# The headset connection listener should be LISTEN on port 63901.
ss -lntp | grep ':63901'
tail -n 20 reports/pico_service.log
```

该命令会复用已运行的服务，并在启动时清除会干扰监听的代理变量；无需反复运行供应方启动脚本。
服务默认安装在 `/opt/apps/roboticsservice/`。若没有监听，先查看上述日志确认安装与启动是否成功。
仅有监听端口不表示头显已经连接或身体数据有效。

1. 让头显与部署主机处于可互通的网络。
2. 在头显 XRoboToolkit 应用中刷新设备并连接部署主机 IP。
3. 在头显侧完成全身追踪标定并开启身体数据发送；确认连接状态为 `WORKING`。
4. 执行下面的操作员标定。若采用“先执行标定命令”的顺序，可在程序等待头显数据时完成前面步骤；默认等待上限为 120 秒。

## 头显侧人体标定

这一步在 Pico 软件中完成，不能代替下一节的 Anchor 操作员标定。先按本节检查身体追踪，再采集 Anchor 配置。

### 标定前设置

穿戴好五个追踪器后，选择 **5 个追踪器**和**大腿增强模式**，将**腰部佩戴位置设为正后方**。确认软件显示的追踪器数量、连接状态与实际穿戴一致。以下为本教程使用的界面，具体名称以当前软件版本为准。

| 五追踪器与大腿增强模式 | 腰部佩戴位置：正后方 |
| --- | --- |
| ![五追踪器与大腿增强模式](_static/teleoperation/pico-five-trackers.jpg) | ![腰部佩戴位置：正后方](_static/teleoperation/pico-waist-setting.jpg) |

### 按提示动态标定

启动动态标定，跟随虚拟人物或界面提示完成动作。保持身体直立、追踪器无遮挡。教程示例依次为自然站立、低头看向脚踝追踪器；实际动作以当前软件提示为准。

| 自然站立：界面提示 | 自然站立：动作示例 |
| --- | --- |
| ![自然站立：界面提示](_static/teleoperation/pico-stand-prompt.jpg) | ![自然站立：动作示例](_static/teleoperation/pico-stand.jpg) |

| 看向脚踝：界面提示 | 看向脚踝：动作示例 |
| --- | --- |
| ![看向脚踝：界面提示](_static/teleoperation/pico-look-down-prompt.jpg) | ![看向脚踝：动作示例](_static/teleoperation/pico-look-down.jpg) |

### 校准地面

标定后检查虚拟人物的位置。若人物明显悬空或陷入地面，先核对头显安全区的地面高度，再使用当前软件中的地面调整功能。

| 异常：悬空 | 异常：陷入地面 |
| --- | --- |
| ![异常：悬空](_static/teleoperation/pico-above-floor.jpg) | ![异常：陷入地面](_static/teleoperation/pico-below-floor.jpg) |

在示例界面中选择**手动重置地面**，按提示调整后点击**下一步**。**调整地面后必须重新进行人体标定**，确认虚拟人物与真人姿态一致、脚部高度正常，再继续 Anchor 操作员标定和遥操作。

| 手动重置地面 | 地面校准动作示例 |
| --- | --- |
| ![手动重置地面](_static/teleoperation/pico-reset-floor.jpg) | ![地面校准动作示例](_static/teleoperation/pico-floor-pose.jpg) |

![标定后的正常虚拟人物](_static/teleoperation/pico-calibrated.jpg)

### 遥操作前检查

1. **追踪状态**：追踪器全部连接、电量正常、校准完成，并处于接入软件要求的追踪模式；软件若显示校准状态，应确认其有效。
2. **穿戴**：绑带未松动、追踪器未移位或被衣物遮挡；位置变化后重新标定。
3. **动作映射**：在安全空间内自然站立，缓慢做小幅屈膝、抬腿和转身，检查虚拟人物的左右侧、动作方向是否与真人一致；脚部不应明显悬空或穿地，腿部不应持续扭曲。
4. **机器人状态**：保持机器人处于安全状态，在放开机器人运动前，以小幅、低速动作核对映射方向。

### 异常处理与稳定姿态

若出现左右腿错位、腿部扭曲、动作与真人不一致、身体漂移或追踪突然变差，**立即暂停机器人运动**。检查穿戴、连接与地面设置，重新标定；确认虚拟人物与真人一致、追踪正常后，再按本页流程重新采集 Anchor 配置并启动。下图为异常示例。

| 异常示例 1 | 异常示例 2 |
| --- | --- |
| ![异常示例 1](_static/teleoperation/pico-abnormal-1.jpg) | ![异常示例 2](_static/teleoperation/pico-abnormal-2.jpg) |

| 异常示例 3 | 异常示例 4 |
| --- | --- |
| ![异常示例 3](_static/teleoperation/pico-abnormal-3.jpg) | ![异常示例 4](_static/teleoperation/pico-abnormal-4.jpg) |

操作时保持追踪器固定、无遮挡，动作连续且不超出能稳定站立的范围。大幅蹲下、转身或跨步前，先在机器人不动作的状态下检查映射，再逐步增加幅度。虚拟人物与真人明显不一致，或追踪受限、失效时，应立即暂停并重新检查、标定。

## 操作员标定

操作员标定前应结束已有 managed 会话；不要同时运行其他骨架广播或标定进程。
标定只采集人体数据并保存配置，无需先启动控制器、Planner 或数据采集。
面向前方自然站立，双臂放松，不需要为此采集专门摆 T-pose：

```bash
./run.sh scripts/teleop.py calibrate --teleop-source pico --duration 3
```

默认写 `config/pico.json`；倒计时后采集 3 秒。默认 `--pico-skeleton smpl-fk` 使用固定 SMPL FK 骨架，
并非个人原始骨长拟合。若明确需要原始追踪骨架，标定时加 `--pico-skeleton raw`；启动根据文件选择匹配输入。
`--scaler-config PATH` 可保留多人的文件。旧通用配置不替代 live 标定。

## 选择反馈来源

下面使用 **`reference`（默认）**，以标定映射后的 Pico 目标计算反馈。**`reconstructed`** 使用动作 token 重建目标；接收服务、人体标定和手柄按键保持相同。需要重建反馈时，将所选仿真或真机脚本名中的 `_reference_` 换成 `_reconstruct_`。更换反馈来源前，先结束当前会话。

## 仿真部署

将头显连接到运行仿真的主机，并在该主机完成标定，再启动 MuJoCo，不传机器人网卡参数：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_teleop.sh --frame relocate
```

此例使用与真机一致的 `relocate` 坐标，也可通过 `--frame global` 选择全局坐标；说明见[坐标与标定](coordinates.zh.md)。

在另一个终端打开查看器：

```bash
./run.sh scripts/view_sim.py
```

MuJoCo 会自动准备站立并释放虚拟支撑。出现 `READY_FOR_HYBRID` 时，机器人保持策略站立（`STANDING`），两种输入都未启用。松开按键后，按 **A+X** 开始 Pico 跟随，或按 **左 Menu** 启用 Planner。此时 **A+B+X+Y 会停止会话**。关闭查看器不会停止会话。

## 真机部署

先完成[真机准备](hardware.zh.md)。`ROBOT_IFACE` 指运行控制程序的主机上连接机器人控制网络的网卡，例如 `enP8p1s0`，请按实际连接替换。

先进行校验，不启动控制：

```bash
bash scripts/real/anchor_1_release_v0_reference_teleop.sh ROBOT_IFACE --validate-only
```

然后启动会话：

```bash
bash scripts/real/anchor_1_release_v0_reference_teleop.sh ROBOT_IFACE
```

选择 `reconstructed` 时改用：

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_teleop.sh ROBOT_IFACE
```

如使用 `--scaler-config`，两条命令需传同一份当前标定。校验和启动选择相同的反馈入口。切换到 Planner 保持所选反馈来源。

真机会停在 `READY_FOR_STAND`。松开全部按键，按 **A+B+X+Y**（或终端 **S**、**]**）站立，再松开按键。机器人会保持站立，等待你选择输入。确认站稳后，按 **A+X** 开始 Pico 跟随，或按 **左 Menu** 启用 Planner。

## 手柄按键与 Planner 移动

真机和仿真的按键相同。初次站稳后，也可在终端按 **M** 开始 Pico 跟随，或按 **Enter** 启用 Planner。

**右手柄是 A/B，左手柄是 X/Y；Menu 指左手柄 Menu。**

| Pico 操作 | 生效阶段 / 功能 |
| --- | --- |
| `A+B+X+Y` | 策略启动前进入策略站立，等待选择输入 |
| `A+B+X+Y` | 策略启动后（包括暂停时）：STOP，阻尼退出会话；须重新运行启动命令 |
| `A+X` | 初次站稳后开始 Pico 跟随，之后在遥操与 Planner 之间切换 |
| 左 Menu | 初次站稳后启用 Planner，运行时按下暂停，再按恢复所选模式 |
| 左摇杆 | Planner 中控制前后、左右平移；IDLE 档不会行走 |
| 右摇杆横轴 | Planner 中控制转向 |
| `A+B` | Planner 中升一档：IDLE → 慢走 → 行走；最高档不再增加 |
| `X+Y` | Planner 中降一档：行走 → 慢走 → IDLE；最低档不再降低 |
| 单独 A/B/X/Y | 未绑定独立启停或切换动作 |
| 扳机、握把 | 未分配；默认不初始化或发送灵巧手控制 |
| 右 Menu、摇杆按压、右摇杆纵轴 | 当前入口未绑定机器人控制动作；头显自身的系统行为仍可能生效 |

| Planner 档位 | 目标平移速度 |
| --- | --- |
| IDLE | 不行走 |
| 慢走 | 0.3 m/s |
| 行走 | 0.5 m/s |

从 IDLE 按两次 `A+B` 到行走档，**每次必须松开后再按**。速度为指令目标，不是对机器人实际速度的保证；当前 Pico 入口没有跑步档。
切换/恢复 Planner 后移动指令清零，Pico 步态回 IDLE；先让摇杆回中，再选档并推动。
每次恢复后首先操作的方向设备取得控制权，其他设备不叠加移动指令；暂停/恢复可重新选择设备。

会话状态图、终端按键，以及 IDLE、暂停与 STOP 的区别见[模式切换](mode_switching.zh.md)。键盘移动操作见 [Planner 按键](planner.zh.md#按键)。

### Planner 转向和换向

左摇杆回中，推动右摇杆横轴即可原地转向。行进时也用同一摇杆转向。慢走和行走档只改变平移速度。

Pico 将左摇杆输入映射为八个方向。移动方向改变超过 60° 时，Planner 先将原方向的指令减速到零，保持至少 0.2 秒，再按最新方向加速。左摇杆回中也会逐步减速。切回 IDLE、暂停或切换模式会立即清除待执行的换向指令。

追踪器穿戴、头显标定和异常示例图改编自《Pico 遥操作教程》，详见[图片来源](_static/ASSET_CREDITS.txt)。
