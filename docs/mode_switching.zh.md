# 在遥操作与 Planner 之间切换

[English](mode_switching.md) · [中文](mode_switching.zh.md) · [文档首页](index.zh.md)

按 [PN-Link](pnl.zh.md) 或 [Pico](pico.zh.md) 启动后，可在对应的遥操输入与 Planner 之间切换，无需重启控制器。更换模型或改用离线回放时，需要结束当前会话。

切换输入会保留启动时选择的反馈来源：**`reference`**（默认）或 **`reconstructed`**。更换反馈来源时，结束会话并使用对应的 PN-Link 或 Pico 入口重新启动。

## 会话状态

- **真机** 停在 `READY_FOR_STAND`。按 **S**、**]** 或 Pico **A+B+X+Y** 请求站立。
- **MuJoCo** 自动准备站立，完成后显示 `READY_FOR_HYBRID`。

两种入口都会保持 **`STANDING`**，等待你选择输入。此时机器人不响应 Planner 移动指令，也不跟随动捕姿态。

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 90, "rankSpacing": 55}}}%%
flowchart TB
    Hardware["真机<br/>READY_FOR_STAND"] -->|请求站立| Standing["STANDING<br/>等待选择输入"]
    Sim["MuJoCo<br/>自动准备站立"] -->|READY_FOR_HYBRID| Standing
    subgraph Running["会话运行中"]
        Planner["Planner<br/>待机 / 移动"] <-->|M / Pico A+X| Teleop["PN-Link / Pico<br/>遥操作"]
    end
    Standing -->|M / Pico A+X| Teleop
    Standing -->|Enter / Pico 左 Menu| Planner
    Running <--> Paused["已暂停<br/>保持策略站立"]
    Standing -->|STOP| Stopped
    Running -->|STOP| Stopped["已停止<br/>阻尼退出"]
    Paused -->|STOP| Stopped
```

| 状态 | 行为 |
| --- | --- |
| 初始站立 | 保持策略站立，两种输入均未启用 |
| Planner IDLE | Planner 已启用，可以接受移动指令 |
| 遥操作 | 跟随所选 PN-Link 或 Pico 身体输入 |
| 已暂停 | 保持站立策略，拒绝移动，直到明确恢复 |
| 已停止 | 阻尼退出，不保持站立；需要重新运行启动命令 |

## 切换、暂停和停止

在**启动终端**操作；Pico 会话也可使用手柄：

| 操作 | 终端 | Pico 手柄 |
| --- | --- | --- |
| 真机准备站立 | `READY_FOR_STAND` 时按 **S / ]** | 策略启动前按 **A+B+X+Y** |
| 从初始站立进入遥操 | **M** | **A+X** |
| 从初始站立进入 Planner | **Enter** | **左 Menu** |
| Planner ↔ 遥操作 | **M** | **A+X** |
| 暂停 | **O** | **左 Menu** |
| 恢复所选模式 | **Enter** | 再次按 **左 Menu** |
| 停止并阻尼退出 | **X / Ctrl+C** | 策略启动后按 **A+B+X+Y**，包括暂停时 |

组合键每次应松开后再按。 **MuJoCo 显示 `READY_FOR_HYBRID` 时已完成站立准备，此时四键组合会停止会话。** Enter 不能跳过真机站立准备。

返回或恢复 Planner 时，移动指令清零，Pico 步态回到 IDLE。先让摇杆回中，再选档并给出新的移动指令。详细操作见 [Pico 按键与步态](pico.zh.md#手柄按键与-planner-移动)或 [Planner 键盘控制](planner.zh.md#按键)。

暂停后，**Enter** 恢复暂停前所选的模式。例如，暂停 Pico 跟随后按 **Enter** 会恢复 Pico 跟随。

## 首次切换测试

1. 真机先请求站立，MuJoCo 等待 `READY_FOR_HYBRID`。
2. 确认站稳，让操作者与机器人姿态对齐，按 **M / Pico A+X** 开始遥操。
3. 再按 **M / Pico A+X** 切到 Planner IDLE。
4. 选择步态并给出移动指令，尝试 **O / 左 Menu** 暂停，再用 **Enter / 左 Menu** 恢复。

姿态检查未通过时，先对齐身体，核对[坐标与标定](coordinates.zh.md)，再重新请求切入。检测到输入中断后，数据恢复不会自动开始跟随；输入就绪后需要主动恢复。
