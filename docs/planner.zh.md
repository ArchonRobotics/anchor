# Planner 模式

[English](planner.md) · [中文](planner.zh.md) · [文档首页](index.zh.md)

> 本页说明独立 Planner 入口；PN-Link/Pico 会话内的切换和组合按键见[模式切换](mode_switching.zh.md)。

Planner 根据步态和方向指令生成参考动作，由 `anchor_1_release_v0` 跟踪执行。无需头显或操作者标定。

新的站姿保持、小步原地转向与无弹簧仿真候选见
[current profile 使用说明](../deploy/config/planner/current/README.md)。它使用公开版 policy，
需要 `reference + relocate`，通过单独的模型路径选择；原有入口继续使用发布配置。

## 模型准备

先完成[安装](installation.zh.md)和[下载资源](resources.zh.md)，确认仓库根目录下有以下资源：

| 资源 | 位置 |
| --- | --- |
| Policy | `policy/anchor_1_release_v0/` |
| Planner | `artifacts/planner/motionbricks/mmm_v6_g1_fp32_trt103.onnx` 及其配套的 `.targets.npy`、`.locomotion.json`、`.tuning.json` 文件 |
| 共用资源 | 下载器安装的 `_assets/` 及配套 `deploy/` 资源 |

## 仿真部署

**反馈来源：**`reference`（默认）以 Planner 生成的五点参考计算反馈；`reconstructed` 以动作 token 重建目标计算反馈。Planner 模型、步态和方向按键不变。

在仓库根目录启动 MuJoCo：

```bash
bash scripts/mujoco/anchor_1_release_v0_reference_planner.sh
```

启动器完成模型验收后，会自动准备策略站立，释放虚拟支撑并检查无支撑站立。等待 `READY_FOR_PLANNER`，再按 Enter 启动 Planner；未输入方向时保持 IDLE。

MuJoCo 默认无窗口运行，在另一个终端打开查看器：

```bash
./run.sh scripts/view_sim.py
```

控制按键在启动终端中输入。需要 `reconstructed` 反馈时，先结束当前会话，再使用：

```bash
bash scripts/mujoco/anchor_1_release_v0_reconstruct_planner.sh
```

## 真机部署

`ROBOT_IFACE` 是网卡名称的占位符，指运行控制程序的电脑上、连接机器人控制网络的那张网卡。例如网卡名为 `enP8p1s0`，就把命令中的 `ROBOT_IFACE` 替换为 `enP8p1s0`。可用 `ip -br link` 查看本机网卡列表，以实际连接为准。

先进行校验，不启动控制：

```bash
bash scripts/real/anchor_1_release_v0_reference_planner.sh ROBOT_IFACE --validate-only
```

例如：

```bash
bash scripts/real/anchor_1_release_v0_reference_planner.sh enP8p1s0 --validate-only
```

完成[真机准备](hardware.zh.md)后，启动控制：

```bash
bash scripts/real/anchor_1_release_v0_reference_planner.sh ROBOT_IFACE
```

这个独立入口会自动准备策略站立。出现 `READY_FOR_PLANNER` 后，确认站稳，再按 Enter 或宇树 R2 启动 Planner。

上面的快捷入口使用 `reference`。选择 `reconstructed` 时改用下面的命令，验收时添加 `--validate-only`：

```bash
bash scripts/real/anchor_1_release_v0_reconstruct_planner.sh ROBOT_IFACE
```

更换反馈来源需结束当前会话后重启。

## 按键

| 按键 | 行为 |
| --- | --- |
| Enter / `]` | 启动 planner；Enter 在运行时暂停并回到策略站立 |
| 宇树 R2 / L1 | R2 启动，L1 暂停 Planner 并回到策略站立；需松开后重新按 R2 |
| 宇树左 / 右摇杆 | 左摇杆控制八方向移动；右摇杆横轴调朝向，回中停止移动指令 |
| `1` / `2` | 选择慢走 / 行走；无移动指令时为 IDLE |
| `W` / `S` | 前进 / 后退 |
| `A` / `D` | 左移 / 右移 |
| `,` / `.` | 左转 / 右转并前进 |
| `Q` / `E` | 按住原地转向，立即清除旧平移；转向映射与宇树右摇杆一致 |
| `9` / `0` | 降低 / 提高慢走速度，在 0.3/0.4/0.5 m/s 三档切换；行走速度固定为 0.5 m/s |
| `R` / 空格 / 反引号 | 回到 planner IDLE，等待收步 |
| `O` | 暂停 planner，回到 canonical 策略站立 |
| `X` | 锁存 STOP 并退出 controller；监督器清理仿真 |

**转向与速度**

按住 **Q / E** 会清除平移指令并原地转向。按 **, / .** 会在转向时保持前进。两种操作与宇树手柄右摇杆使用相同的转向映射。切换慢走速度档位只改变平移速度。

方向键需要持续重复输入。 **500 ms 没有新的方向键会清零移动指令。** 暂停/恢复也清除旧方向。IDLE 与软件暂停都不是物理瞬停。

每次通过 Enter 或宇树 R2 启动时，默认选择慢走、**0.3 m/s**；没有方向输入时保持 IDLE。使用键盘时，按 Enter 后即可持续输入方向键。按 `1` 选择慢走，按 `2` 选择行走；**行走的目标速度固定为 0.5 m/s**。慢走时用 `9`/`0` 逐档调速，每按一次调整一档。指令速度不等于实际速度。

使用宇树手柄时，按 R2 后先让摇杆回中，再输入移动指令。

公共控制终端同样有效：

```bash
./run.sh scripts/control.py start
./run.sh scripts/control.py pause
./run.sh scripts/teleop.py status
./run.sh scripts/teleop.py stop
```
