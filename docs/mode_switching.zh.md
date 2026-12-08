# 在遥操作与 Planner 之间切换

[English](mode_switching.md) · [中文](mode_switching.zh.md) · [文档首页](index.zh.md)

按 [PNL](pnl.zh.md) 或 [Pico](pico.zh.md) 启动后，可在对应的遥操输入与 Planner 之间切换，无需重启控制器。更换模型或改用离线回放时，需要结束当前会话。

切换输入会保留启动时选择的反馈来源：**`reference`**（默认）或 **`reconstructed`**。更换反馈来源时，结束会话并使用对应的 PNL 或 Pico 入口重新启动。

## 会话状态

- **真机：**启动终端显示 `READY_FOR_STAND`，机器人处于预备姿态；请求站立后进入 Planner IDLE。
- **MuJoCo：**自动准备站立；显示 `READY_FOR_HYBRID` 时，已经进入 Planner IDLE。

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 90, "rankSpacing": 55}}}%%
flowchart TB
    Hardware["真机<br/>READY_FOR_STAND"] -->|请求站立| Planner
    Sim["MuJoCo<br/>自动准备站立"] -->|READY_FOR_HYBRID| Planner
    subgraph Running["会话运行中"]
        Planner["Planner<br/>待机 / 移动"] <-->|M / Pico A+X| Teleop["PNL / Pico<br/>遥操作"]
    end
    Running <--> Paused["已暂停<br/>保持策略站立"]
    Running -->|STOP| Stopped["已停止<br/>阻尼退出"]
    Paused -->|STOP| Stopped
```

| 状态 | 行为 |
| --- | --- |
| Planner IDLE | 没有移动指令，可以接受 Planner 移动输入 |
| 遥操作 | 跟随所选 PNL 或 Pico 身体输入 |
| 已暂停 | 保持站立策略，拒绝移动，直到明确恢复 |
| 已停止 | 阻尼退出，不保持站立；需要重新运行启动命令 |

## 切换、暂停和停止

在**启动终端**操作；Pico 会话也可使用手柄：

| 操作 | 终端 | Pico 手柄 |
| --- | --- | --- |
| 真机准备站立 | `READY_FOR_STAND` 时按 **S / ]** | 策略启动前按 **A+B+X+Y** |
| Planner ↔ 遥操作 | **M** | **A+X** |
| 暂停 | **O** | **左 Menu** |
| 恢复所选模式 | **Enter** | 再次按 **左 Menu** |
| 停止并阻尼退出 | **X / Ctrl+C** | 策略启动后按 **A+B+X+Y**，包括暂停时 |

组合键每次应松开后再按。**MuJoCo 显示 `READY_FOR_HYBRID` 时已完成站立准备，此时四键组合会停止会话。**Enter 不能跳过真机站立准备。

返回或恢复 Planner 时，移动指令清零，Pico 步态回到 IDLE。先让摇杆回中，再选档并给出新的移动指令。详细操作见 [Pico 按键与步态](pico.zh.md#手柄按键与-planner-移动)或 [Planner 键盘控制](planner.zh.md#按键)。

PNL/Pico 会话中的 Enter 用于**恢复**所选模式；独立 Planner 入口的 Enter 启动／暂停逻辑不适用于这里。

## 首次切换测试

1. 进入 Planner IDLE：真机先请求站立，MuJoCo 等待 `READY_FOR_HYBRID`。
2. 确认站稳，让操作者与机器人姿态对齐，按 **M / Pico A+X** 开始遥操。
3. 再按 **M / Pico A+X** 返回 Planner IDLE。
4. 选择步态并给出移动指令，尝试 **O / 左 Menu** 暂停，再用 **Enter / 左 Menu** 恢复。

姿态检查未通过时，先对齐身体，核对[坐标与标定](coordinates.zh.md)，再重新请求切入。检测到输入中断后，数据恢复不会自动开始跟随；输入就绪后需要主动恢复。
