# Pico 遥操作

[English](pico.md) · [中文](pico.zh.md) · [文档首页](index.zh.md)

先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，再按仿真、真机的顺序部署。所有命令均从仓库根目录执行。

本节按键适用于本仓库的 `anchor_1_release_v0_reference_teleop.sh` 会话。使用其他 UI 时，先确认它调用的是同一入口；共享 Pico 接收服务不表示共享同一套控制按键。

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

仿真会自动准备策略站立并释放虚拟支撑。出现 `READY_FOR_HYBRID` 时，当前模式为 Planner IDLE。松开按键后，按 **A+X** 开始 Pico 跟随，再按 **A+X** 返回 Planner；也可在启动终端按 **M** 切换。此时已完成站立准备，**A+B+X+Y 会停止会话**。关闭查看器不会停止会话。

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

真机会停在 `READY_FOR_STAND`。松开全部按键，再按 **A+B+X+Y**（或终端 **S / ]**）准备策略站立并进入 Planner IDLE。确认站稳后，按 **A+X** 开始 Pico 跟随。真机需要明确按键请求站立，仿真则自动完成。

## 手柄按键与 Planner 移动

完成站立准备后，仿真和真机都用 **A+X** 切换 Pico 跟随 ↔ Planner，**左 Menu** 暂停／恢复。

**右手柄是 A/B，左手柄是 X/Y；Menu 指左手柄 Menu。**

| Pico 操作 | 生效阶段 / 功能 |
| --- | --- |
| `A+B+X+Y` | 预备阶段：进入策略站立与 Planner IDLE |
| `A+B+X+Y` | 策略启动后（包括暂停时）：STOP，阻尼退出会话；须重新运行启动命令 |
| `A+X` | 策略启动后：Planner ↔ 全身遥操 |
| 左 Menu | 暂停；再次按下请求恢复所选模式，松开不会自动恢复 |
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

转向使用与独立 Planner 宇树右摇杆相同的映射和滤波，原地及边走边转采用相同增益。当前 v52 的 MotionBricks 转向参考上限为 0.8 rad/s；0.3/0.5 m/s 是平移档位，不是转向角速度。原地转向时左摇杆应回中；右摇杆回中后保留宇树滤波器的短暂衰减，暂停/输入失联会清除指令。

Pico 平移输入采用宇树手柄的轴滤波和八方向选择，并在方向边界加入滞回。平移指令按 1 m/s² 变化，每 200 ms 更新一次；大于 60° 的换向先沿旧方向减速到零，停留至少 200 ms，再按最新摇杆方向起步。从 0.5 m/s 减到零约需 0.5 秒；这是指令过渡时间，不代表机器人实测减速能力。摇杆回中也会经过减速过程。降到 IDLE、暂停、STOP、输入失联或模式切换立即清除该过渡状态。此平移处理仅用于 Pico，键盘和宇树手柄保留原有平移逻辑。

控制日志中的 `[Pico planner input]` 每约 200 ms 记录服务端接受并经过死区处理的摇杆轴、档位、输出速度/方向/朝向及过渡阶段（`move`、`brake`、`settle`、`neutral`）；`t_ms` 为本机单调时钟毫秒数，不是墙上时钟。`[Hybrid planner]` 记录启停及输入失联。
