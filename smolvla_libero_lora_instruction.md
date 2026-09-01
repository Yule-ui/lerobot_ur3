# SmolVLA 在 LIBERO-40 上的 LoRA 微调与 Benchmark

## 1. 项目概述

本项目基于 LeRobot，在完整的 LIBERO 40-task 数据集上对预训练模型
[`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base) 进行 LoRA 参数高效微调，并使用
最终 100k-step checkpoint 在 LIBERO 四个标准 suite 上运行闭环 benchmark：

- `libero_spatial`：10 个空间关系任务；
- `libero_object`：10 个物体中心任务；
- `libero_goal`：10 个目标条件任务；
- `libero_10`：10 个长时程任务。

训练使用全部 1,693 episodes、273,465 frames 和 40 tasks。评测在相同模型、相同 seed 0、相同固定初始
状态和相同 400 episodes 下比较：

- `n_action_steps=50`：每次推理后执行完整的 50-action chunk；
- `n_action_steps=10`：仍预测 50 个动作，但只执行前 10 个就根据新观测重规划。

## 2. 已完成实验与结论

| 实验 | Spatial | Object | Goal | LIBERO-10 | Overall | Episodes |
|---|---:|---:|---:|---:|---:|---:|
| `n_action_steps=50` | 50% | 49% | 41% | 32% | 43% | 400 |
| `n_action_steps=10` |60% | 78% | 79% | 47% | 66% | 400 |
| `na10 - na50` |+10  | +29| +38 | +15  |+23  | — |

seed 0 上，`n_action_steps=10` 将总体成功率从 43% 提高到 66%。四个 suite 均有提升，其中 Goal
提升最大。当前仅有一个 seed，正式报告时建议补充 seed 1、2，并报告均值和标准差。

## 3. 环境信息

| 项目 | 版本或配置 |
|---|---|
| 项目目录 | `/home/dengyl/lerobot_ur3` |
| LeRobot commit | `51f09d0d`（2026-08-26） |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 |
| CUDA build | 12.8 |
| PEFT | 0.20.0 |
| Accelerate | 1.14.0 |
| hf-libero | 0.1.4 |
| GPU | NVIDIA GeForce RTX 5090，约 32 GB |
| 训练/评测设备 | 物理 GPU 0 |
| MuJoCo 渲染 | EGL headless |

安装依赖：

```bash
cd /home/dengyl/lerobot_ur3
uv sync --locked --extra smolvla --extra peft --extra libero
```

## 4. 模型、数据集和仿真资源来源

### 4.1 SmolVLA base

- 来源：[`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)
- revision：`c83c3163b8ca9b7e67c509fffd9121e66cb96205`
- 规模：450,046,176 参数
- VLM backbone：`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
- 本地缓存约 873 MB：

```text
/data/dengyl/lerobot/huggingface/hub/models--lerobot--smolvla_base
```

```text
models--lerobot--smolvla_base/
└── snapshots/c83c3163b8ca9b7e67c509fffd9121e66cb96205/
    ├── config.json
    ├── model.safetensors
    ├── policy_preprocessor.json
    └── policy_postprocessor.json
```

### 4.2 LIBERO 训练数据集

- 来源：[`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero)
- revision：`a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`
- 本地目录：`/data/dengyl/lerobot/datasets/lerobot/libero`
- 规模：1,693 episodes、273,465 frames、40 tasks
- 观测：2 路 256×256 RGB、8 维 state
- 动作：7 维相对末端执行器 action
- 格式：MP4 + parquet，约 1.9 GB

该数据集与约 70 GB 的 `HuggingFaceVLA/libero` 图像版包含相同 demonstrations，但通过 MP4 压缩相机帧。
最终训练配置使用 `pyav` 解码。

```text
/data/dengyl/lerobot/datasets/lerobot/libero/
├── meta/
├── data/chunk-N/file-N.parquet
└── videos/
    ├── observation.images.image/
    └── observation.images.image2/
```

### 4.3 LIBERO benchmark assets

- 来源：[`Lifelong-Robot-Learning/LIBERO`](https://github.com/Lifelong-Robot-Learning/LIBERO)
- 本地 assets：`/data/dengyl/lerobot/libero-assets`，约 409 MB
- 配置：`/home/dengyl/.libero/config.yaml`

```yaml
assets: /data/dengyl/lerobot/libero-assets
benchmark_root: /home/dengyl/lerobot_ur3/.venv/lib/python3.12/site-packages/libero/libero
bddl_files: /home/dengyl/lerobot_ur3/.venv/lib/python3.12/site-packages/libero/libero/bddl_files
datasets: /data/dengyl/lerobot/datasets
init_states: /home/dengyl/lerobot_ur3/.venv/lib/python3.12/site-packages/libero/libero/init_files
```

benchmark rollout 不读取训练 demonstrations，而使用 assets 中的场景/物体/纹理、BDDL 任务定义、固定 init
states，以及 checkpoint 中保存的 policy processor。

验证资源：

```bash
uv run python -c '
from libero.libero import get_libero_path
for key in ["assets", "bddl_files", "init_states", "datasets"]:
    print(f"{key:12s}: {get_libero_path(key)}")
'
```

## 5. 路径和环境变量

```bash
cd /home/dengyl/lerobot_ur3

export LEROBOT_STORAGE=/data/dengyl/lerobot
export HF_HOME="${LEROBOT_STORAGE}/huggingface"
export HF_LEROBOT_HOME="${LEROBOT_STORAGE}/datasets"
export UV_CACHE_DIR="${LEROBOT_STORAGE}/uv-cache"
export XDG_CACHE_HOME="${LEROBOT_STORAGE}/cache"

export LIBERO_ROOT="${LEROBOT_STORAGE}/datasets/lerobot/libero"
export TRAIN_OUTPUT="${LEROBOT_STORAGE}/checkpoints/smolvla_libero40_lora_r64"
export TRAIN_LOG="${LEROBOT_STORAGE}/logs/smolvla_libero40_lora_r64.log"
export SMOLVLA_REVISION=c83c3163b8ca9b7e67c509fffd9121e66cb96205
export LIBERO_REVISION=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4

export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
mkdir -p "${LEROBOT_STORAGE}/logs"
```

`CUDA_VISIBLE_DEVICES=0` 让进程只看到物理 GPU 0；进程内部该设备仍叫 `cuda:0`。开始新训练前不要提前创建
`${TRAIN_OUTPUT}`；目录已存在且未 resume 时，`lerobot-train` 会拒绝覆盖。

## 6. LoRA 训练

### 6.1 实际训练命令

旧草稿曾重复指定 `torchcodec` 和 `pyav`，后一个参数覆盖前一个；最终 `train_config.json` 显示实际使用
`pyav`。以下命令忠实反映最终配置：

```bash
set -o pipefail

CUDA_VISIBLE_DEVICES=0 uv run lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.pretrained_revision="${SMOLVLA_REVISION}" \
  --policy.push_to_hub=false \
  --policy.output_features=null \
  --policy.input_features=null \
  --policy.optimizer_lr=1e-3 \
  --policy.scheduler_decay_lr=1e-4 \
  --dataset.repo_id=lerobot/libero \
  --dataset.root="${LIBERO_ROOT}" \
  --dataset.revision="${LIBERO_REVISION}" \
  --dataset.video_backend=pyav \
  --output_dir="${TRAIN_OUTPUT}" \
  --job_name=smolvla_libero40_lora_r64 \
  --steps=100000 \
  --batch_size=32 \
  --num_workers=8 \
  --prefetch_factor=4 \
  --accelerator.mixed_precision=bf16 \
  --env_eval_freq=0 \
  --eval_steps=0 \
  --save_checkpoint=true \
  --save_freq=20000 \
  --log_freq=500 \
  --wandb.enable=false \
  --peft.method_type=LORA \
  --peft.r=64 \
  --peft.lora_alpha=64 \
  2>&1 | tee "${TRAIN_LOG}"
```

### 6.2 参数说明

| 参数 | 实际值 | 说明 |
|---|---:|---|
| `policy.path` | `lerobot/smolvla_base` | 加载预训练基座 |
| `policy.pretrained_revision` | 固定 SHA | 固定模型版本 |
| input/output features | `null` | 从数据集推断 8 维 state、两路相机、7 维 action |
| `optimizer_lr` | `1e-3` | LoRA peak learning rate |
| `scheduler_decay_lr` | `1e-4` | cosine decay 目标学习率 |
| warmup/decay | 1k / 30k steps | 30k 后保持接近 `1e-4` |
| `steps` | 100,000 | 训练总步数 |
| `batch_size` | 32 | 单 GPU micro-batch |
| grad accumulation | 1 | 有效 batch size = 32 |
| workers/prefetch | 8 / 4 | 数据并行读取 |
| mixed precision | BF16 | 降低显存并加速 |
| LoRA `r/alpha` | 64 / 64 | scaling = 1 |
| `save_freq` | 20,000 | 共保存 5 个 checkpoint |
| `log_freq` | 500 | 聚合日志间隔 |
| seed | 1,000 | 训练随机种子 |
| env/offline eval | 关闭 | 训练期间不评测 |
| W&B / Hub | 关闭 | 仅本地保存 |

训练使用全部数据，`dataset.episodes=None`。100k × batch 32 共采样约 320 万样本，约 11.70 epochs。

### 6.3 LoRA 目标模块

```text
method=LORA, rank=64, alpha=64, dropout=0, modules_to_save=[]
```

LoRA 作用于 expert 的 `q_proj`、`v_proj`，以及 `state_proj`、`action_in_proj`、`action_out_proj`、
`action_time_mlp_in`、`action_time_mlp_out`。基座被冻结，仅低秩 adapter 参与训练。

### 6.4 训练实测

| 项目 | 结果 |
|---|---:|
| 开始/完成 | 2026-08-25 20:43 / 2026-08-26 11:45 |
| 总耗时 | 约 15 小时 2 分钟 |
| 最终 step | 100,000 |
| 最终聚合 loss | 0.299 |
| 最终学习率 | `1.0e-4` |
| 最后日志窗口吞吐 | 约 70 samples/s |
| 日志显示 GPU memory | 约 6.53 GB |
| 状态 | 正常结束，含 `End of training` |

## 7. 模型参数量

| 模型状态 | 总参数量 | 可训练参数量 | 可训练占比 |
|---|---:|---:|---:|
| 原始 `smolvla_base` | 450,046,176 | 99,880,992* | 22.19%* |
| LIBERO 配置、未挂 LoRA | 450,046,176 | 99,880,992* | 22.19%* |
| LIBERO LoRA 模型 | 453,016,800 | 2,970,624 | 0.655743% |

\* 原始模型的可训练参数表示普通微调默认配置；本项目挂载 PEFT 后冻结基座，只更新 LoRA。

```text
450,046,176  SmolVLA base 冻结参数
  2,970,624  LoRA adapter 可训练参数
---------------------------------
453,016,800  挂载 adapter 后总参数
```

- LoRA 新增量相对 base 约 0.660%；
- adapter 可训练量占微调后总参数约 0.655743%；
- `adapter_model.safetensors` 为 11,893,824 bytes，约 11.34 MiB；
- merge LoRA 并移除 adapter 层后参数量回到 450,046,176，但权重已吸收 LoRA 更新。

## 8. Checkpoint 与训练输出

```text
/data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64/
└── checkpoints/
    ├── 020000/
    ├── 040000/
    ├── 060000/
    ├── 080000/
    ├── 100000/
    └── last -> 100000
```

```text
100000/
├── pretrained_model/
│   ├── README.md
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── config.json
│   ├── train_config.json
│   ├── policy_preprocessor.json
│   ├── policy_preprocessor_step_5_normalizer_processor.safetensors
│   ├── policy_postprocessor.json
│   └── policy_postprocessor_step_0_unnormalizer_processor.safetensors
└── training_state/
    ├── optimizer_param_groups.json
    ├── optimizer_state.safetensors
    ├── rng_state.safetensors
    ├── scheduler_state.json
    └── training_step.json
```

| 内容 | 大小 |
|---|---:|
| 最终 `pretrained_model/` | 约 15 MB |
| 最终 `training_state/` | 约 23 MB |
| 全部 5 个 checkpoints | 约 188 MB |
| SmolVLA base cache | 约 873 MB |
| LIBERO 数据 | 约 1.9 GB |
| LIBERO assets | 约 409 MB |

最终策略：

```bash
export POLICY_PATH=/data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model
```

LeRobot 会加载 base、挂载 adapter 并加载 checkpoint processor，无需手动 merge。

训练日志：

```text
/data/dengyl/lerobot/logs/smolvla_libero40_lora_r64.log
```

恢复训练：

```bash
uv run lerobot-train \
  --resume=true \
  --config_path="${TRAIN_OUTPUT}/checkpoints/last/pretrained_model/train_config.json"
```

## 9. Benchmark 协议与动作语义

| 参数 | 值 |
|---|---|
| policy | 100k-step LoRA checkpoint |
| suites | Spatial、Object、Goal、LIBERO-10 |
| tasks/episodes | 40 tasks，每 task 10 episodes，共 400 |
| seed | 0 |
| env batch / parallel tasks | 1 / 1 |
| control mode | relative |
| init states / hard reset | true / true |
| FPS | 20 Hz |
| chunk size | 50 |
| flow-matching `num_steps` | 10 |
| `n_obs_steps` | 1 |
| GPU | 物理 CUDA 0 |

`eval.n_episodes=10` 是每个 task 10 个：

```text
4 suites × 10 tasks/suite × 10 episodes/task = 400 episodes
```

checkpoint 每次预测 50 个动作。LIBERO 为 20 Hz，每个 action 对应 0.05 秒：

| 设置 | 预测 | 执行 | 重规划间隔 |
|---|---:|---:|---:|
| `n_action_steps=50` | 50 | 50 | 2.5 s |
| `n_action_steps=10` | 50 | 10 | 0.5 s |

`num_steps=10` 是 flow-matching 迭代次数，不是动作数。

## 10. Benchmark 命令：`n_action_steps=50`

```bash
cd /home/dengyl/lerobot_ur3
export LEROBOT_STORAGE=/data/dengyl/lerobot
export HF_HOME="${LEROBOT_STORAGE}/huggingface"
export HF_LEROBOT_HOME="${LEROBOT_STORAGE}/datasets"
export UV_CACHE_DIR="${LEROBOT_STORAGE}/uv-cache"
export XDG_CACHE_HOME="${LEROBOT_STORAGE}/cache"
export MUJOCO_GL=egl
export POLICY_PATH="${LEROBOT_STORAGE}/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model"
export EVAL_OUTPUT="${LEROBOT_STORAGE}/outputs/eval_smolvla_libero40_lora_r64_seed0_na50"

CUDA_VISIBLE_DEVICES=0 uv run lerobot-eval \
  --policy.path="${POLICY_PATH}" \
  --policy.device=cuda \
  --policy.n_action_steps=50 \
  --env.type=libero \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --env.control_mode=relative \
  --env.init_states=true \
  --env.hard_reset=true \
  --env.max_parallel_tasks=1 \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --seed=0 \
  --job_name=smolvla_lora_libero_full_seed0_na50 \
  --output_dir="${EVAL_OUTPUT}"
```

```text
/data/dengyl/lerobot/outputs/eval_smolvla_libero40_lora_r64_seed0_na50/
├── eval_info.json
└── videos/                 # 400 个 MP4
```

## 11. Benchmark 命令：`n_action_steps=10`

```bash
cd /home/dengyl/lerobot_ur3
export LEROBOT_STORAGE=/data/dengyl/lerobot
export HF_HOME="${LEROBOT_STORAGE}/huggingface"
export HF_LEROBOT_HOME="${LEROBOT_STORAGE}/datasets"
export UV_CACHE_DIR="${LEROBOT_STORAGE}/uv-cache"
export XDG_CACHE_HOME="${LEROBOT_STORAGE}/cache"
export MUJOCO_GL=egl
export POLICY_PATH="${LEROBOT_STORAGE}/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model"
export EVAL_OUTPUT="${LEROBOT_STORAGE}/outputs/eval_smolvla_libero40_lora_r64_seed0_na10"

CUDA_VISIBLE_DEVICES=0 uv run lerobot-eval \
  --policy.path="${POLICY_PATH}" \
  --policy.device=cuda \
  --policy.n_action_steps=10 \
  --env.type=libero \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --env.control_mode=relative \
  --env.init_states=true \
  --env.hard_reset=true \
  --env.max_parallel_tasks=1 \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --seed=0 \
  --job_name=smolvla_lora_libero_full_seed0_na10 \
  --output_dir="${EVAL_OUTPUT}"
```

```text
/data/dengyl/lerobot/outputs/eval_smolvla_libero40_lora_r64_seed0_na10/
├── eval_info.json
└── videos/                 # 400 个 MP4
```

实际目录未保存独立 `run.log`。新实验可在命令后追加：

```bash
2>&1 | tee /data/dengyl/lerobot/logs/eval_smolvla_libero_seed0_na10.log
```

不要直接复用已有输出目录；重跑时增加 `_rerun` 后缀，避免旧视频和新结果混杂。

## 12. Benchmark 结果

### 12.1 成功率

| Suite | `na50` | `na10` | 变化 |
|---|---:|---:|---:|
| LIBERO-Spatial | 50% | **60%** | **+10 pp** |
| LIBERO-Object | 49% | **78%** | **+29 pp** |
| LIBERO-Goal | 41% | **79%** | **+38 pp** |
| LIBERO-10 | 32% | **47%** | **+15 pp** |
| Overall | 43% | **66%** | **+23 pp** |

每套均为 100 episodes，总计 400。`pc_success=66.0` 表示 66%，不是 0.66。

### 12.2 耗时和产物

| 设置 | 总耗时 | 每 episode | 视频 | 输出大小 |
|---|---:|---:|---:|---:|
| `na50` | 12,426.83 s，约 3 h 27 min | 31.07 s | 400 | 约 55 MB |
| `na10` | 15,633.98 s，约 4 h 21 min | 39.08 s | 400 | 约 47 MB |

`na10` 因推理更频繁，耗时约高 25.8%，但成功率也显著提高。

### 12.3 读取结果

```bash
uv run python <<'PY'
import json
from pathlib import Path

root = Path("/data/dengyl/lerobot/outputs")
for na in (50, 10):
    path = root / f"eval_smolvla_libero40_lora_r64_seed0_na{na}" / "eval_info.json"
    result = json.loads(path.read_text())
    print(f"\nn_action_steps={na}")
    for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        m = result["per_group"][suite]
        print(f"{suite:16s}: {m['pc_success']:6.2f}% ({m['n_episodes']} episodes)")
    m = result["overall"]
    print(f"{'overall':16s}: {m['pc_success']:6.2f}% ({m['n_episodes']} episodes)")
PY
```

`eval_info.json` 包含 `per_task`、`per_group` 和 `overall`。完整结果应满足每套 100 episodes、overall 400。

## 13. 结果解释和限制

1. 两组评测使用同一个模型，差异只来自推理动作执行 horizon。
2. 两组 `chunk_size` 都是 50；`na10` 仍生成 50 个动作，但只执行前 10 个。
3. 更频繁反馈减轻长 open-loop 轨迹累计误差，四套任务均受益。
4. 更频繁推理也使评测更慢。
5. 当前仅 seed 0，尚未量化随机波动。
6. 数据使用 MP4 压缩版本，与 PNG 版本 demonstrations 对应，但存在轻微有损压缩。
7. 训练期间未做 simulator validation；最终模型是固定 100k-step checkpoint，不是通过 benchmark 选出的 best。

## 14. 后续多 seed 建议

保持其余参数不变，仅修改 seed 和输出路径：

```bash
for NA in 10 50; do
  for SEED in 1 2; do
    OUT="/data/dengyl/lerobot/outputs/eval_smolvla_libero40_lora_r64_seed${SEED}_na${NA}"
    CUDA_VISIBLE_DEVICES=0 uv run lerobot-eval \
      --policy.path="${POLICY_PATH}" \
      --policy.device=cuda \
      --policy.n_action_steps="${NA}" \
      --env.type=libero \
      --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
      --env.control_mode=relative \
      --env.init_states=true \
      --env.hard_reset=true \
      --env.max_parallel_tasks=1 \
      --eval.batch_size=1 \
      --eval.n_episodes=10 \
      --seed="${SEED}" \
      --job_name="smolvla_lora_libero_seed${SEED}_na${NA}" \
      --output_dir="${OUT}"
  done
done
```

两张 GPU 并行时，可在两个终端分别设置 `CUDA_VISIBLE_DEVICES=0` 和 `=1`；两个进程必须使用不同输出目录。

## 15. 路径总览

| 内容 | 路径 |
|---|---|
| LeRobot 源码 | `/home/dengyl/lerobot_ur3` |
| 本说明 | `/home/dengyl/lerobot_ur3/smolvla_libero_lora_instruction.md` |
| SmolVLA base | `/data/dengyl/lerobot/huggingface/hub/models--lerobot--smolvla_base` |
| LIBERO 数据 | `/data/dengyl/lerobot/datasets/lerobot/libero` |
| LIBERO assets | `/data/dengyl/lerobot/libero-assets` |
| LIBERO 配置 | `/home/dengyl/.libero/config.yaml` |
| 训练根目录 | `/data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64` |
| 最终 adapter | `/data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model` |
| 训练日志 | `/data/dengyl/lerobot/logs/smolvla_libero40_lora_r64.log` |
| `na50` 结果 | `/data/dengyl/lerobot/outputs/eval_smolvla_libero40_lora_r64_seed0_na50` |
| `na10` 结果 | `/data/dengyl/lerobot/outputs/eval_smolvla_libero40_lora_r64_seed0_na10` |

## 16. 最小复现检查清单

训练前：

- [ ] 固定模型和数据 revision；
- [ ] 确认数据、cache 和输出位于 `/data/dengyl/lerobot`；
- [ ] 新训练的 `TRAIN_OUTPUT` 不存在，或明确 resume；
- [ ] GPU 0 空闲；
- [ ] PEFT、Accelerate、hf-libero、PyAV 已安装。

评测前：

- [ ] `POLICY_PATH` 指向 LoRA checkpoint，而不是 base；
- [ ] `~/.libero/config.yaml` 的 assets、BDDL、init states 有效；
- [ ] `MUJOCO_GL=egl`；
- [ ] 显式记录 `n_action_steps`；
- [ ] 使用新的输出目录；
- [ ] 完整结果每套 100 episodes、总计 400；
- [ ] 保存 `eval_info.json`，必要时用 `tee` 保存终端日志。
