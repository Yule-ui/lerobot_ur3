# 2：Pi0.5 LeRobot 微调模型运行 LIBERO Benchmark Eval

## 2.1 实验目标

使用 LeRobot 发布的 **lerobot/pi05_libero_finetuned** checkpoint，在标准 LIBERO 四个 10-task suite 上进行闭环仿真评测：

- **libero_spatial**：空间关系推理任务；
- **libero_object**：物体中心的操作任务；
- **libero_goal**：目标条件变化的操作任务；
- **libero_10**：LIBERO-100 中的 10 个长时序任务，也称 LIBERO-Long。

每个 suite 包含 10 个 task，每个 task 运行 10 个 episode：

4 suites × 10 tasks/suite × 10 episodes/task = 400 episodes

主要指标是成功率 **pc_success**，最终报告每个 suite 的成功率以及 400 个 episode 的总体成功率。

## 2.2 项目、Benchmark、模型和数据来源

### LeRobot 项目

- 当前代码目录：**/home/dengyl/lerobot_ur3**
- LeRobot GitHub：[huggingface/lerobot](https://github.com/huggingface/lerobot)
- 仓库内 LIBERO 文档：[docs/source/libero.mdx](./docs/source/libero.mdx)
- Eval 入口：[src/lerobot/scripts/lerobot_eval.py](./src/lerobot/scripts/lerobot_eval.py)
- LIBERO 环境实现：[src/lerobot/envs/libero.py](./src/lerobot/envs/libero.py)

本实验通过 **uv run lerobot-eval** 使用当前项目的源码和虚拟环境，不依赖系统全局安装的 LeRobot。

### LIBERO Benchmark 来源

LIBERO 是面向机器人终身学习和知识迁移研究的仿真操作 benchmark，基于 MuJoCo/robosuite 提供标准任务、初始状态和成功判定。

- 论文：[LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310)
- 官方 GitHub：[Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- 项目主页：[libero-project.github.io](https://libero-project.github.io)
- LeRobot 环境依赖：**hf-libero>=0.1.4,<0.2.0**，定义于 [pyproject.toml](./pyproject.toml)
- 仿真资源：[lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets)

LIBERO 共提供 5 个 suite、130 个 task。本实验采用常用的四个标准 suite，共 40 个 task；不包含 90-task 的 **libero_90**。

### 模型来源

- 模型：Pi0.5（LeRobot 实现）
- Hugging Face checkpoint：[lerobot/pi05_libero_finetuned](https://huggingface.co/lerobot/pi05_libero_finetuned)
- 本地 checkpoint：**/data/dengyl/lerobot/checkpoints/pi05_libero_finetuned**
- Pi0.5 原始实现：[Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
- OpenPI LIBERO 评测说明：[openpi/examples/libero](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero)

根据当前仓库文档，该模型以 Physical Intelligence 的 **pi05_libero** 为基础，在 LIBERO 数据上额外微调 6,000 steps；训练使用 bfloat16、全局 batch size 256 和 8 张 H100 GPU。本次 eval 只加载成品 checkpoint，不进行训练或参数更新。

### 数据集来源及其与 Eval 的关系

该 checkpoint 微调时使用：

- [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero)

当前仓库还列出下列兼容数据集：

- [lerobot/libero](https://huggingface.co/datasets/lerobot/libero)：MP4 视频版本，约 1.9 GB；
- [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero)：Parquet 内 PNG 图像版本，约 69.9 GB；
- [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero)：Physical Intelligence 发布的原始版本。

这些 demonstration 数据集用于训练或重新微调。**纯闭环 benchmark eval 不读取 demonstration 数据集**，所以运行本文命令不需要另行下载上述 1.9 GB 或 69.9 GB 数据集。Eval 实际需要：

1. pi05_libero_finetuned 模型 checkpoint；
2. LIBERO Python 环境及 BDDL/init-state 文件；
3. lerobot/libero-assets 仿真物体和场景资源。

## 2.3 观测、动作和默认控制配置


LIBERO 环境提供：

- **observation.state**：8 维本体状态，包括末端位置、轴角姿态和夹爪位置；
- **observation.images.image**：主视角相机 agentview_image；
- **observation.images.image2**：腕部相机 robot0_eye_in_hand_image；
- action：7 维连续动作，前 6 维为末端执行器控制，最后 1 维为夹爪控制。

本实验保留 LIBERO 默认值：

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| env.control_mode | relative | 相对末端位姿动作，与该 checkpoint 匹配 |
| env.fps | 20 | 与 robosuite 默认控制频率一致 |
| env.init_states | true | 使用 LIBERO 固定初始状态 |
| env.hard_reset | true | 每个 episode 硬重置，更适合 benchmark 复现 |

本实验设置 **policy.n_action_steps=10**：策略每次预测 action chunk 后执行 10 个动作，再用新观测推理，与 OpenPI 的 LIBERO 评测设置一致。

## 2.4 大文件目录规划

源码保留在：

/home/dengyl/lerobot_ur3

checkpoint、缓存、LIBERO assets、日志、视频和结果放在公司服务器数据盘：

/data/dengyl/lerobot
├── checkpoints/
│   └── pi05_libero_finetuned/
├── libero-assets/
├── datasets/
├── huggingface/
├── cache/
├── uv-cache/
├── wandb/
└── outputs/
    └── pi05_libero_seed1000/

创建目录：

~~~bash
mkdir -p /data/dengyl/lerobot/{checkpoints,outputs,libero-assets,huggingface,cache,uv-cache,datasets,wandb}
~~~

## 2.5 环境准备

进入项目并配置数据盘、缓存和无头 EGL 渲染：

~~~bash
cd /home/dengyl/lerobot_ur3

export LEROBOT_DATA_ROOT=/data/dengyl/lerobot
export HF_HOME=/data/dengyl/lerobot/huggingface
export HF_LEROBOT_HOME=/data/dengyl/lerobot/huggingface/lerobot
export HF_DATASETS_CACHE=/data/dengyl/lerobot/huggingface/datasets
export XDG_CACHE_HOME=/data/dengyl/lerobot/cache
export UV_CACHE_DIR=/data/dengyl/lerobot/uv-cache
export WANDB_DIR=/data/dengyl/lerobot/wandb

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
~~~

安装锁定依赖：

~~~bash
uv sync --locked --extra libero
~~~

验证环境：

~~~bash
uv run python -c "
import torch
import lerobot
import libero

print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('CUDA version:', torch.version.cuda)
print('GPU count:', torch.cuda.device_count())
print('GPU 0:', torch.cuda.get_device_name(0))
"
~~~

服务器无显示器时必须设置 EGL。**CUDA_VISIBLE_DEVICES=0** 表示只把物理 GPU 0 暴露给本进程，程序内部仍将其表示为 cuda:0。

## 2.6 下载并配置 LIBERO 仿真资源

下载 assets：

~~~bash
uv run hf download \
    lerobot/libero-assets \
    --repo-type dataset \
    --local-dir /data/dengyl/lerobot/libero-assets
~~~

查找 hf-libero 安装目录：

~~~bash
LIBERO_PKG_DIR="$(
    uv run python -c "
import importlib.util
import os

spec = importlib.util.find_spec('libero')
print(os.path.join(os.path.dirname(spec.origin), 'libero'))
"
)"

echo "$LIBERO_PKG_DIR"
~~~

首次使用时创建配置；如果文件已经存在，应先检查，不要直接覆盖：

~~~bash
mkdir -p "$HOME/.libero"

if [ ! -f "$HOME/.libero/config.yaml" ]; then
    printf \
"assets: /data/dengyl/lerobot/libero-assets
bddl_files: %s/bddl_files
datasets: /data/dengyl/lerobot/datasets
init_states: %s/init_files
" \
        "$LIBERO_PKG_DIR" \
        "$LIBERO_PKG_DIR" \
        > "$HOME/.libero/config.yaml"
fi
~~~

验证：

~~~bash
uv run python -c "
from pathlib import Path
from libero.libero import get_libero_path

for key in ['assets', 'bddl_files', 'init_states', 'datasets']:
    path = Path(get_libero_path(key))
    print(f'{key}: {path} | exists={path.exists()}')
"
~~~

纯 eval 时 datasets 可以是空目录；assets、bddl_files 和 init_states 必须存在。

## 2.7 下载和检查模型

~~~bash
uv run hf download \
    lerobot/pi05_libero_finetuned \
    --local-dir /data/dengyl/lerobot/checkpoints/pi05_libero_finetuned
~~~

如遇 401/403：

~~~bash
uv run hf auth login
~~~

检查 checkpoint：

~~~bash
du -sh /data/dengyl/lerobot/checkpoints/pi05_libero_finetuned

find /data/dengyl/lerobot/checkpoints/pi05_libero_finetuned \
    -maxdepth 2 \
    -type f \
    | sort
~~~

目录应包含 config.json，以及单个 model.safetensors，或分片权重和 model.safetensors.index.json。

## 2.8 最终实际运行指令

设置输出目录：

~~~bash
export EVAL_OUTPUT=/data/dengyl/lerobot/outputs/pi05_libero_seed1000
mkdir -p "$EVAL_OUTPUT"
~~~

最终运行命令：

~~~bash
set -o pipefail

uv run lerobot-eval \
    --output_dir="$EVAL_OUTPUT" \
    --env.type=libero \
    --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
    --eval.batch_size=1 \
    --eval.n_episodes=10 \
    --policy.path=/data/dengyl/lerobot/checkpoints/pi05_libero_finetuned \
    --policy.n_action_steps=10 \
    --env.max_parallel_tasks=1 \
    --seed=1000 \
    2>&1 | tee "$EVAL_OUTPUT/run.log"
~~~

建议使用 tmux，避免 SSH 断开：

~~~bash
tmux new -s pi05-libero-eval
~~~

退出但保留任务：**Ctrl-b d**。重新进入：

~~~bash
tmux attach -t pi05-libero-eval
~~~

## 2.9 指令参数说明

| 参数 | 本次取值 | 说明 |
| --- | --- | --- |
| uv run lerobot-eval | — | 使用当前项目虚拟环境和源码执行 eval |
| --output_dir | $EVAL_OUTPUT | 保存 JSON、视频和评测产物 |
| --env.type | libero | 使用仓库注册的 LIBERO 仿真环境 |
| --env.task | 四个 suite | 逗号分隔多个 suite；每个 suite 默认选择全部 10 个 task |
| --eval.batch_size | 1 | 每个 task 同时运行 1 个 vector-env episode；不是训练 batch size |
| --eval.n_episodes | 10 | 每个 task 运行 10 个 episode，不是每个 suite 总共 10 个 |
| --policy.path | 本地绝对路径 | 加载数据盘中的 Pi0.5 配置、processors 和权重 |
| --policy.n_action_steps | 10 | 每次策略推理后执行 10 个动作再重新推理 |
| --env.max_parallel_tasks | 1 | 不并行执行不同 task，降低 GPU/CPU/渲染资源竞争 |
| --seed | 1000 | 全局随机种子，也是当前 EvalPipelineConfig 默认值 |
| 2>&1 | — | 合并标准错误和标准输出 |
| tee $EVAL_OUTPUT/run.log | — | 终端显示日志并同时保存 |
| set -o pipefail | — | lerobot-eval 失败时，整条带 tee 的 pipeline 仍返回失败 |

## 2.10 程序流程与输出

程序依次完成：

1. 解析 checkpoint 的 config.json，实例化 Pi0.5 并加载 safetensors；
2. 创建四个 suite、共 40 个 LIBERO task；
3. 对每个 task 顺序执行 10 个 episode；
4. 采集主相机、腕部相机和机器人状态；
5. Pi0.5 预测 action chunk，环境每次执行 10 个动作；
6. LIBERO 根据任务完成条件返回 success；
7. 聚合 per-task、per-suite 和 overall 指标；
8. 全部任务完成后写入 eval_info.json。

主要输出：

~~~text
/data/dengyl/lerobot/outputs/pi05_libero_seed1000/
├── run.log
├── eval_info.json
└── videos/
    ├── libero_spatial_0/
    ├── ...
    └── libero_10_9/
~~~

当前非 recording 模式默认每个 task 最多保存 10 个视频。本次完整运行最多产生约 400 个 MP4。eval_info.json 在全部任务正常结束后才写入；中途终止时已有视频和日志可能保留，但不会产生完整汇总，也不支持自动断点续评。

## 2.11 监控

~~~bash
tail -f /data/dengyl/lerobot/outputs/pi05_libero_seed1000/run.log
watch -n 2 nvidia-smi
watch -n 10 'df -h /data/dengyl; du -sh /data/dengyl/lerobot/outputs/pi05_libero_seed1000'
~~~

统计视频：

~~~bash
find /data/dengyl/lerobot/outputs/pi05_libero_seed1000/videos \
    -name '*.mp4' \
    2>/dev/null \
    | wc -l
~~~

## 2.12 读取和记录结果

~~~bash
uv run python -c "
import json
from pathlib import Path

path = Path('/data/dengyl/lerobot/outputs/pi05_libero_seed1000/eval_info.json')
info = json.loads(path.read_text())

for suite, metrics in info['per_group'].items():
    print(
        f\"{suite:16s} \"
        f\"success={metrics['pc_success']:6.2f}% \"
        f\"episodes={metrics['n_episodes']}\"
    )

overall = info['overall']
print(
    f\"Overall          \"
    f\"success={overall['pc_success']:6.2f}% \"
    f\"episodes={overall['n_episodes']} \"
    f\"time={overall['eval_s'] / 3600:.2f}h\"
)
"
~~~

当前仓库文档中的单次参考结果：

| 模型 | Spatial | Object | Goal | LIBERO-10 | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pi0.5（LeRobot） | 97.0% | 99.0% | 98.0% | 96.0% | 97.5% |
| Pi0.5（OpenPI） | 98.8% | 98.2% | 98.0% | 92.4% | 96.85% |
｜Pi0.5（LeRobot_本人）|97.0%|100%|96%|95%|97%|
实际结果可能因 seed、MuJoCo/robosuite 版本和 GPU 数值差异小幅波动。完成实验后补充：



保存复现环境：

~~~bash
{
    date --iso-8601=seconds
    git rev-parse HEAD
    git status --short
    uv run python --version
    uv run python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
    uv run python -c "import importlib.metadata as m; print('hf-libero', m.version('hf-libero'))"
    nvidia-smi
} 2>&1 | tee "$EVAL_OUTPUT/environment.txt"
~~~

## 2.13 常见问题与可比性

- 找不到模型：确认使用 **--policy.path=/data/dengyl/lerobot/checkpoints/pi05_libero_finetuned**。Hub 完整 ID 是 **lerobot/pi05_libero_finetuned**。
- EGL/OpenGL 失败：确认 **MUJOCO_GL=egl**、**PYOPENGL_PLATFORM=egl**，并用 nvidia-smi 检查驱动。
- CUDA OOM：检查其他 GPU 进程，并保持 batch_size=1、max_parallel_tasks=1。
- LIBERO 资源报错：检查 $HOME/.libero/config.yaml、libero-assets 和安装包内的 BDDL/init-state 目录。
- 比较不同策略时，应固定 suite/task、episode 数、seed、init states、hard reset 和 control mode，并记录代码 commit、checkpoint revision、PyTorch/CUDA/MuJoCo/hf-libero 版本。

## 2.14 问题记录
## 1: chunk_size是多少
   概念                  实际值    含义
  ━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   chunk_size                50    模型一次前向推理预测 50 个动作
  ────────────────────  ────────  ────────────────────────────────
   n_action_steps            10    只把前 10 个动作放入执行队列
  ────────────────────  ────────  ────────────────────────────────
   LIBERO action 维度         7    每一步动作都是 7 维
  ────────────────────  ────────  ────────────────────────────────
   eval.batch_size            1    每次只运行 1 个仿真环境

## 2: batch_size和eval.batch_size
   两者都叫 batch size，但控制的对象完全不同。

   参数             训练时 batch_size                       eval.batch_size
  ━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   批处理对象       训练数据样本                            并行仿真环境/episodes
  ───────────────  ──────────────────────────────────────  ──────────────────────────────────
   是否计算梯度     是                                      否
  ───────────────  ──────────────────────────────────────  ──────────────────────────────────
   是否更新模型     是                                      否
  ───────────────  ──────────────────────────────────────  ──────────────────────────────────
   主要影响         梯度估计、训练稳定性、显存和优化速度    评测并行度、推理显存、仿真吞吐量
  ───────────────  ──────────────────────────────────────  ──────────────────────────────────
   本 checkpoint    全局 batch size 256                     你的实验为 1

### 训练 batch size

  这个 Pi0.5 checkpoint 的文档说明使用：

  8 张 H100
  全局 batch size = 256

  可以理解为一次参数更新使用 256 个训练样本。假如 8 张 GPU 均分且没有梯度累积，通常相当于：

  每张 GPU 32 个样本 × 8 张 GPU = 全局 batch size 256

  每个训练样本通常包含：

  图像 + 语言指令 + 机器人状态 + 50 步动作标签

  模型对这些数据计算 loss、反向传播，然后更新参数。

### eval.batch_size=1

  Eval 不训练模型，只表示同时创建多少个同一 task 的仿真环境。

  你设置：

  --eval.batch_size=1

  意味着：

  同一个 task 每次运行 1 个 episode
  每个 task 需要 10 个 episode
  因此每个 task 顺序运行 10 批

  代码中的 batch 数量计算为：

  n_batches = n_episodes // env.num_envs

  你当前配置：

  n_episodes = 10
  env.num_envs = eval.batch_size = 1

  n_batches = 10 / 1 = 10

  完整实验：

  40 tasks × 10 batches/task × 1 episode/batch
  = 400 episodes

  如果改成：

  --eval.batch_size=10

  则每个 task 会同时创建 10 个环境：

  10 episodes / 10 parallel envs = 1 batch/task

  总 episode 数仍然是 400，只是并行度更高。但会显著增加：

  - CPU 和内存占用；
  - MuJoCo renderer 数量；
  - GPU 图像和模型推理 batch；
  - EGL 上下文数量；
  - GPU 显存占用。

## 3:模型大小（参数量）
你本地使用的 lerobot/pi05_libero_finetuned 模型共有：
  3,616,757,520 个参数
  ≈ 3.617B
  ≈ 36.17 亿参数
  大致组成：
   模块                                                    参数量
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━━━━━━━
   PaliGemma 视觉语言主干                2,923,335,408，约 2.923B
  ────────────────────────────────────  ──────────────────────────
   Gemma action expert                     691,256,320，约 0.691B
  ────────────────────────────────────  ──────────────────────────
   Flow-matching 动作投影、时间编码等                   约 2.166M
  ────────────────────────────────────  ──────────────────────────
   总计                                  3,616,757,520，约 3.617B

  权重精度分布：

  BF16：3,497,036,912 个参数
  FP32：  119,720,608 个参数

  模型文件大小为：

  7,473,096,344 bytes
  ≈ 7.47 GB
  ≈ 6.96 GiB
  
  总结：
 1:本实验使用 LeRobot 发布的 Pi0.5 LIBERO 微调模型。该模型包含约 3.617B（36.17 亿）参数，checkpoint 采用 BF16 与 FP32 混合存储，模型
 2:权重文件大小约 7.47 GB。
 
## 4：libero的推理频率
LIBERO 控制频率默认是 20 Hz，因此 10 步对应
10 / 20 Hz = 0.5 秒
  也就是策略大约每 0.5 秒根据新观测重新规划一次。如果任务提前成功或 episode 提前结束，队列中剩余动作不会继续执行