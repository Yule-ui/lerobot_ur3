# LingBot UR3 推理优化交接

更新时间：2026-10-20。本文件供新 Codex 窗口接续工作，包含用户提供的服务器密码，仅本机保存，不要提交到 Git。

## 目标与当前进度

真机为 UR3 + Robotiq 2F-140，远程 4090 运行 LingBot-VLA V2，任务是抓取方块 0/2/6 并放入方框。目前反复空夹，尚未解决正确抓取与放置。

用户希望引入 DVAC、抓取前重规划和 SEAM 优化推理，不训练、不修改权重。最近一轮用户要求“先阅读方案，不修改，讲思路”，已完成阅读与方案分析，**尚未实施这三项算法**。本次仅创建交接文件。新窗口按用户下一条指令继续，不把方案讨论视为启动真机的指令。

先阅读：`/home/robot/下载/lingbot_real_robot_dvac_grasp_seam.md`。

## 服务器连接与路径

```bash
ssh -p 30044 teamA@183.147.142.40
```

- IP：`183.147.142.40`；SSH 端口：`30044`；用户：`teamA`；密码：`123456`。
- 项目：`/home/teamA/lingbot-vla-v2`
- Conda 环境：`/data-teamA/miniforge3/envs/lingbotvla`
- 先读评估报告：`/home/teamA/lingbot-vla-v2/docs/ur3_20261016_inference_assessment.md`
- step 5000 权重：`/data-teamA/outputs/ur3_20261016/train_two_views_640_last4_seed42/checkpoints/global_step_5000/hf_ckpt`
- 新 manifest：`/home/teamA/lingbot-vla-v2/assets/training_data/ur3_20261016_split_seed42.json`
- 数据集：`/data-teamA/datasets/ur3_eef_relative_20261016`
- 基础模型：`/data-teamA/models/Qwen3-VL-4B-Instruct`
- 服务入口：`tools/run_ur3.py --stage serve`
- 策略适配：`deploy/lingbot_vla_v2_policy.py`
- 模型去噪代码：`lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py`，定位 `sample_actions()`、`predict_velocity()`。
- 历史服务日志：`/home/teamA/lingbot-vla-v2/outputs/compiled_ready_20261018/server.log`

最近一次历史确认的服务：单卡 GPU 0、BF16、compile=true、10 次去噪、chunk_ret=true、use_length=50、端口 8006，PID 771021。**这不是本次实时检查结果**，先核对进程、监听端口和 GPU 占用，不要直接杀旧 PID 或重复启动。最初请求的 compile=false 后来已切换为 compile=true。

需要重建服务时，下面是既有启动方式；先确认选用的 GPU 空闲，并从项目目录运行：

```bash
source /data-teamA/miniforge3/etc/profile.d/conda.sh
conda activate lingbotvla
cd /home/teamA/lingbot-vla-v2
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export PYTHONNOUSERSITE=1
export HF_HOME=/data-teamA/cache/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN3VL_PATH=/data-teamA/models/Qwen3-VL-4B-Instruct
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
python -u tools/run_ur3.py --stage serve \
  --manifest assets/training_data/ur3_20261016_split_seed42.json \
  --model_path /data-teamA/outputs/ur3_20261016/train_two_views_640_last4_seed42/checkpoints/global_step_5000/hf_ckpt \
  --use_bf16 true --use_fp32 false --use_compile true \
  --chunk_ret true --use_length 50 --port 8006
```

编译需要预热；使用 UR3 专用入口保留匹配训练的映射、归一化和四元数预处理。不要把 `use_length` 当作去噪计算量开关，它只是截取返回长度。

## 本机文件与运行方式

工作区：`/home/robot/lerobot`，遵循根目录 `AGENTS.md`，优先用 `uv run`。

- CLI：`src/lerobot/scripts/ur3_lingbot_infer.py`
- 主循环：`src/lerobot/lingbot_remote/runtime.py`
- 异步动作队列：`src/lerobot/lingbot_remote/action_buffer.py`
- 动作转换：`src/lerobot/lingbot_remote/adapter.py`
- 夹爪迟滞：`src/lerobot/lingbot_remote/gripper.py`
- 抓取协调：`src/lerobot/lingbot_remote/grasp_guard.py`
- 原高度门控：`src/lerobot/lingbot_remote/grasp_height.py`
- 驱动：`src/lerobot/robots/ur3_robotiq/ur3_robotiq.py`
- 配置：`examples/ur3_robotiq/lingbot_remote_ur3.yaml`
- SSH 隧道工具：`examples/ur3_robotiq/start_lingbot_tunnel.py`
- 日志与观测：`outputs/ur3_lingbot/`
- 历史真机失败分析：`outputs/ur3_lingbot/agent_run_20261019/README.md`、`summary.json`、`task_conditioning_report.json`。
- 历史通信结果：`outputs/ur3_lingbot/server_ready_20261020/README.md`。
- 旧过程文件归档：`outputs/ur3_lingbot/workspace_archive_20261020_221722/`。旧报告部分配置已过时，当前代码和 YAML 优先。

机械臂 IP：`192.168.1.10`；夹爪：`/dev/robotiq_gripper`；腕部相机：`327522300658`；全局相机：`250222072330`，均 RGB 640×480。

隧道（已存在则复用，不重复占用本机 8006）：

```bash
cd /home/robot/lerobot
uv run --active --no-project python examples/ur3_robotiq/start_lingbot_tunnel.py
```

只检查 WebSocket 与元数据，不启动机械臂：

```bash
uv run --active --no-project python -m lerobot.scripts.ur3_lingbot_infer \
  --config_path=examples/ur3_robotiq/lingbot_remote_ur3.yaml \
  --connection_check_only=true
```

用户此前使用的真机命令（**会连接硬件、回 home 并执行动作**，不是连接检查）：

```bash
uv run --active --no-project python -m lerobot.scripts.ur3_lingbot_infer \
  --config_path=examples/ur3_robotiq/lingbot_remote_ur3.yaml \
  --dry_run=false --start_from_home=true \
  --task="Pick up block 2 and place it in the square area." \
  --fps=25 --max_duration_s=0 --interactive=true \
  --log_path=outputs/ur3_lingbot/formal_inference_compiled.jsonl
```

交互：`0/2/6` 切换任务，`r` 重置，`q` 退出；均按 Enter。任务切换不会自动回 home。

## 已知问题与当前配置

- 两轮历史真机尝试均空夹，闭合高度约 0.275m / 0.299m，照片显示没有对准目标；低于原示范高度限制时也失败。因此不能只归因于高度或 FPS。
- 在一个失败观测上固定相同噪声，仅切换 0/2/6 任务，动作差异很小，首次闭合索引相同。提示目标条件约束不足，但不能据此断言模型完全忽略语言。
- 历史测量：25Hz 控制周期约 40ms；远程请求约 600–900ms。2026-10-20 记录端到端中位数 651.7ms，服务器推理中位数 284.6ms，并非当前实时性能。
- 提高客户端 FPS 只是加快动作消费，不能直接提高模型推理吞吐。
- 当前 YAML：`grasp_require_contact=false`，允许空夹后继续；`grasp_freeze_tcp_while_closing=false`，允许闭合时模型纠偏和下降，但现有协调仍限制未确认闭合前上抬。
- 高度限制已按用户要求关闭：`grasp_height_profile_path=null`、`startup_z_band_m=null`、`robot.min_tcp_z=null`、`robot.max_tcp_z=null`。不要擅自恢复，也不要顺手删除其他保护。
- 夹爪迟滞：闭合阈值 0.8，打开阈值 0.6；闭合确认 3 步，打开 8 步。
- 返回动作是 `(50,8)`：平移增量 3 + 相对四元数 xyzw 4 + 夹爪绝对目标 1。平移参考 base，旋转组合约定需按适配器核对。模型内部动作维度 55，不能误当成 55 个有效 UR3 通道，也不能套双臂 14 维格式。

## 下一步优化思路（尚未实现）

1. 先核对图像顺序、预处理、任务文本、状态与动作映射，区分目标识别错误和执行时序错误。
2. 修正动作执行进度与跨请求历史对齐：当前 `send_action()` 成功后即 `mark_executed()`，SDK 接受不能直接当作真实完成。定义策略周期完成及反馈关联，不要求每个 40ms 周期精确到达目标。使用 session/request/chunk 标识拒绝过期结果。
3. 处理短 horizon 与远程延迟：3 步只有 120ms，短于推理往返。第一版可在预算用完后保持位置、获取新观测并等待，控制线程保持运行。异步模式必须扣掉请求期间已执行的步数，不能响应回来后再给完整预算。
4. DVAC：记录末 5 次 clean-action estimate；在归一化空间、有效连续维度上用 FP32 统计方差，排除 padding 和夹爪事件。候选 alpha=2、历史窗口=5；阈值基于此前历史，当前块之后再加入。冷启动采用保守短 horizon，最长执行长度单独设上限。
5. 抓取前重规划：当前已有闭合后重规划，不能当作闭合前优化。按现有夹爪迟滞预测闭合事件，提前重新观测；对距离闭合仅 0/1 步单独处理，避免无限重规划或强制闭合。实际下发闭合后才锁存，实测合法张开后重新激活。
6. SEAM：固定 lambda=0.05，在每步 Euler 更新后进行 VLS 引导，不是输出动作事后平均。使用上一块尚未执行的有效尾段，保证归一化、坐标和时间对齐；只引导真实重叠区。中断、重置、换任务、明显裁剪等情况清历史。不要在每个含噪中间状态强行单位化四元数。
7. 三项支持独立开关，按 Base → DVAC+抓取前重规划 → 再加 SEAM 分层比较。DVAC 低方差也可能稳定地预测错误目标，SEAM 也可能延续错误轨迹；以选对目标、实际接触和任务成功率判断效果。

算法原文：DVAC https://arxiv.org/abs/2606.03847 ，SEAM https://arxiv.org/abs/2607.04609 。本项目独立实现，不连接仿真服务器，不引入 TTA/SCALE/AVA，不改模型权重。

## 用户偏好

- Git 工作区仅做推理所需最小修改，保留已有用户改动。
- 不恢复视频流，不新增过程测试文件或说明文档；本文件是用户明确要求的交接例外。必要验证仍需做，但不扩展成新的测试/报告项目。
- `.pyc` / `__pycache__` 曾按要求清理，不是必需源码，不提交。
- 本次写交接前 `git status --short` 为空；后续仍要重新检查现场，不假设历史 PID、GPU 和服务状态不变。
