---
orphan: true
---

# PICO 穿戴测试：先标定骨架，再准备遥操

[English](pico_test.md) · [中文](pico_test.zh.md) · [文档首页](index.zh.md)

> `anchor_1_release_v0` 的 PNL/Pico 快捷入口现使用会话内切换：M / Pico A+X 切换遥操与 Planner，左 Menu 暂停/恢复，四键在预备时站立、策略启动后 STOP。具体以[模式切换指南](mode_switching.zh.md)为准。下文单输入 `teleop` / `planner` 的按键仅适用于对应独立模式。



本流程使用 `anchor_1_release_v0`、reference 反馈、V7、SMPL FK、SOMA v6 和生产 C++ 控制器。实时 sim2sim 与真机共用控制器及 PICO producer；`scripts/sim2sim.py` 是录制数据的离线验证入口，不接实时头显。先完成下面的穿戴仿真测试，再在目标硬件完成依赖/数值检查并进行真机测试。

头显无法发现主机时，先按[接收服务启动与检查](pico.zh.md#pico-接收服务)操作；标定命令也会自动拉起服务，不需要先启动机器人控制。

## 1. 安装与构建

先按[安装](installation.zh.md)和 [Pico 接收与标定](pico.zh.md)准备。下面是独立仿真测试，使用自己的 A/B 按键；支持 Planner 切换的发布入口见 [Pico 遥操作](pico.zh.md)。

## 2. 先标定当前操作者

穿戴设备并完成头显全身追踪标定。未运行 teleop 会话时，面向前方自然站立、双臂放松下垂，手动采集：

```bash
./run.sh scripts/teleop.py calibrate --scaler-config config/pico.json
```

默认倒计时 3 秒、采集 3 秒。标定文件必须有 live 采集时间/样本数、骨长、骨架偏移和指纹。换人或重新穿戴标定后重做。固定 `smpl-fk` 骨架与原版默认一致；若要按个人原始骨架缩放，标定时加 `--pico-skeleton raw`，teleop 会按文件自动选择匹配模式。缺少标定时不会使用随包通用配置兜底。

## 3. 检查骨架后，启动策略准备与遥操

```bash
./run.sh scripts/teleop.py start --mode sim --simulator mujoco \
  --frame relocate --pico-global raw --scaler-config config/pico.json \
  --error-source reference
# 另一终端，仿真状态服务就绪后打开视图：
__GLX_VENDOR_LIBRARY_NAME=nvidia ./run.sh scripts/view_sim.py --viewer-context egl
```

启动器先检查标定文件及当前 PICO 骨架、手性和朝向，再启动仿真/控制器并准备站立。看到 `READY_FOR_A` 后松开 A/B，再按 A 跟随、B 归站。控制器未就绪时按 A 不会排队自动启动。首次联调使用 relocate；它默认恢复原版 Pico raw 位移。global 默认采用 kinematic 地面定位；用 `--pico-global` 可显式选择，这与标定的骨架模式是两个独立设置。

当前模型 decoder 默认 V7 `feedback_copy178_batch1_opt1_r1`，验收和控制器使用相同选择；可用 `--error-source reconstructed` 显式验证另一反馈来源。完整数采可追加 `--lerobot-output data/demos/pico_take_001 --task "Live Pico test"`。

```bash
./run.sh scripts/teleop.py stop
```

停止本次会话会先阻尼退出控制器，再清理 PICO 与仿真；关闭视图不会停止控制。A 是人体发布授权，PC START 不替代它；断流或重连后仍需新 A。B 是归站，STOP 是阻尼退出。现场接管后的默认角 PD 会在按 A 之前运动，需要外部支撑。

### 渲染排查

若窗口卡顿、CPU 占用很高，且渲染器显示 `llvmpipe` / `swrast`，说明正在软件渲染。可以追加 `--viewer-context egl`，在建窗前选择 GLFW EGL；默认 `native` 保持原有行为。EGL 本身不保证使用 GPU，NVIDIA 用户态图形库必须与当前内核驱动版本匹配（用 `nvidia-smi` 查看）。系统已提供匹配库时无需设置额外路径；若使用独立本地库，可按下面方式仅为仿真进程指定：

```bash
# 580.82.09 只是本机示例；请使用与自己的驱动匹配、已准备好的目录。
graphics_dir="$PWD/.deps/nvidia-graphics-580.82.09"
LD_LIBRARY_PATH="$graphics_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
__EGL_VENDOR_LIBRARY_FILENAMES="$graphics_dir/10_nvidia.json" \
./run.sh deploy/scripts/run_sim_loop.py --viewer-context egl \
  --interface sim --mujoco-robot-model brainco --show-sparse-markers
```

`10_nvidia.json` 的 `ICD.library_path` 应指向该目录内的 `libEGL_nvidia.so.0`，不能指向其他项目。此本机图形库目录不包含在开源包中；上述环境变量只影响当前进程，不安装或修改系统驱动。通过实际 OpenGL renderer 或进程加载库确认 NVIDIA GPU 已被使用。

## 4. 穿戴测试检查项（待现场执行）

按顺序观察，记录异常时的控制器/PICO 日志及 `control.py status` 输出：

| 操作 | 应观察到的结果 |
|---|---|
| 标定/实时骨架检查失败 | 控制器尚未启动，提示重新标定或检查设备 |
| PICO 启动但不按 A | 不跟随人体 |
| 松开后按 A | PREPARING 后 TRACKING，左右手及身体方向对应正确 |
| 轻微抬臂、转身、屈膝 | 目标连续，无镜像、明显跳变或失衡 |
| 按 B，继续动人体 | STANDING，停止跟随；策略继续 |
| 再松开并按 A | 再次准备后恢复跟随 |
| 仿真中中断头显/追踪，再恢复 | 停止人体动作，恢复数据后仍等待新 A |
| 支撑后 stop | STOPPED / 阻尼退出，控制器结束 |

人体发布新鲜度门限默认约 300 ms；控制器在最后有效 pose 后默认 500 ms 超时归站。两个计时起点不同，不能把它们称作固定 500 ms 的端到端急停保证。仅在仿真验证断连场景；穿戴设备和无线按键不替代真机硬件急停。
