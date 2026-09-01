## 1:跑smolvla微调模型(libero)(第一版本)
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

  set -o pipefail

uv run lerobot-train \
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
    --dataset.video_backend=torchcodec \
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
    --dataset.video_backend=pyav \
    2>&1 | tee "${TRAIN_LOG}"

## 2:过程记录
 ## 参数量对比

   模型状态                        总参数量    可训练参数量    可训练占比
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━  ━━━━━━━━━━━━━━  ━━━━━━━━━━━━
   原始 lerobot/smolvla_base    450,046,176     99,880,992*       22.19%*
  ───────────────────────────  ─────────────  ──────────────  ────────────
   LIBERO 配置、尚未挂 LoRA     450,046,176     99,880,992*       22.19%*
  ───────────────────────────  ─────────────  ──────────────  ────────────
   LIBERO LoRA 微调模型         453,016,800       2,970,624     0.655743%

  * 原始模型的“可训练参数”是 SmolVLA 默认普通微调配置下的状态，默认会冻结视觉编码器并主要训练 action expert，并不代表推理时会更新这些参数。

  核心结果：
  原始模型总参数：   450,046,176
  微调后总参数：     453,016,800
  LoRA 新增参数：      2,970,624
  LoRA 实际训练参数：  2,970,624
  
  相对于原始模型，LoRA 增加：
  2,970,624 / 450,046,176 ≈ 0.660%
  相对于挂载 LoRA 后的完整模型，可训练比例为：
  2,970,624 / 453,016,800 ≈ 0.655743%

## 参数组成

  微调后的 453,016,800 参数由两部分组成：

  450,046,176  SmolVLA base 冻结参数
    2,970,624  LoRA adapter 可训练参数
  ---------------------------------
  453,016,800  推理时挂载 adapter 后的总参数

  训练过程中：
  - 450,046,176 个基座参数没有被直接修改；
  - 只更新 2,970,624 个 LoRA 参数；
  - LoRA 作用于 action expert 的 q/v projection，以及 state/action projection；
  - r=64、alpha=64。

## Checkpoint 实际大小
最终 checkpoint：
/data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64/checkpoints/100000
实际磁盘占用：
         内容	                    大小
adapter_model.safetensors/11,893,824 bytes，约 11.34 MiB
整个 pretrained_model/	约 15 MB
training_state/	约 23 MB
所有训练 checkpoints	约 151 MB

LoRA 权重位置：
/data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model/adapter_model.safetensors
之所以 checkpoint 很小，是因为它不重复保存约 450M 参数的 SmolVLA base，只保存 LoRA adapter、processor 和训练状态。基座模型仍位于 Hugging Face 缓存中。
如果以后把 LoRA merge 进基座并删除 adapter 层，合并后模型的参数量会重新变为约 450,046,176；LoRA 更新会被吸收到原权重矩阵中。


## 模型位置说明

SmolVLA base 基座模型位于：

  /data/dengyl/lerobot/huggingface/hub/models--lerobot--smolvla_base

  你训练时固定的 revision 是：

  c83c3163b8ca9b7e67c509fffd9121e66cb96205

  因此可直接加载的完整 snapshot 目录是：

  /data/dengyl/lerobot/huggingface/hub/models--lerobot--smolvla_base/snapshots/c83c3163b8ca9b7e67c509fffd9121e66cb96205

  核心基座权重文件：

  /data/dengyl/lerobot/huggingface/hub/models--lerobot--smolvla_base/snapshots/c83c3163b8ca9b7e67c509fffd9121e66cb96205/
  model.safetensors

  该模型缓存总共约：

  873 MB

  snapshot 中主要包含：

  config.json
  model.safetensors
  policy_preprocessor.json
  policy_preprocessor_step_5_normalizer_processor.safetensors
  policy_postprocessor.json
  policy_postprocessor_step_0_unnormalizer_processor.safetensors
  README.md

  其中 snapshot 目录内的文件是符号链接，真正的数据存储在：

  /data/dengyl/lerobot/huggingface/hub/models--lerobot--smolvla_base/blobs/

  训练后的 LoRA adapter 则位于：

  /data/dengyl/lerobot/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model

  推理时模型组成是：

  SmolVLA base（873 MB）
      +
  LoRA adapter（约 11.34 MiB）


  export FULL_OUTPUT="${EVAL_ROOT}"



## 跑libero_benchmark指令. n_action_steps=50
  cd /home/dengyl/lerobot_ur3

  export LEROBOT_STORAGE=/data/dengyl/lerobot
  export HF_HOME="${LEROBOT_STORAGE}/huggingface"
  export HF_LEROBOT_HOME="${LEROBOT_STORAGE}/datasets"
  export UV_CACHE_DIR="${LEROBOT_STORAGE}/uv-cache"
  export XDG_CACHE_HOME="${LEROBOT_STORAGE}/cache"
  export POLICY_PATH="${LEROBOT_STORAGE}/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model"
  export EVAL_ROOT="${LEROBOT_STORAGE}/outputs/eval_smolvla_libero40_lora_r64_seed0_na50"
  export CUDA_VISIBLE_DEVICES=0
  export MUJOCO_GL=egl
  mkdir -p "${EVAL_ROOT}"
  
  export FULL_OUTPUT="${EVAL_ROOT}"
  
  uv run lerobot-eval \
    --policy.path="${POLICY_PATH}" \
    --policy.device=cuda \
    --env.type=libero \
    --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
    --env.control_mode=relative \
    --env.init_states=true \
    --env.hard_reset=true \
    --env.max_parallel_tasks=1 \
    --eval.batch_size=1 \
    --eval.n_episodes=10 \
    --seed=0 \
    --job_name=smolvla_lora_libero_full_seed0 \
    --output_dir="${FULL_OUTPUT}"
(默认chunk_size=50,n_action_steps=50,fps=20)



## 检查eval.json文件的成功率

uv run python <<'EOF'
import json

path = "/data/dengyl/lerobot/outputs/eval_smolvla_libero40_lora_r64_seed0_na10/eval_info.json"
result = json.load(open(path))

for suite in [
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
]:
    metrics = result["per_group"][suite]
    print(
        f"{suite:16s}: "
        f"{metrics['pc_success']:6.2f}% "
        f"({metrics['n_episodes']} episodes)"
    )

print(
    f"{'overall':16s}: "
    f"{result['overall']['pc_success']:6.2f}% "
    f"({result['overall']['n_episodes']} episodes)"
)
EOF

##  n_action_steps=50 结果
libero_spatial  :  50.00% (100 episodes)
libero_object   :  49.00% (100 episodes)
libero_goal     :  41.00% (100 episodes)
libero_10       :  32.00% (100 episodes)
overall         :  43.00% (400 episodes)





## 跑libero_benchmark指令. n_action_steps=10
  cd /home/dengyl/lerobot_ur3

  export LEROBOT_STORAGE=/data/dengyl/lerobot
  export HF_HOME="${LEROBOT_STORAGE}/huggingface"
  export HF_LEROBOT_HOME="${LEROBOT_STORAGE}/datasets"
  export UV_CACHE_DIR="${LEROBOT_STORAGE}/uv-cache"
  export XDG_CACHE_HOME="${LEROBOT_STORAGE}/cache"
  export POLICY_PATH="${LEROBOT_STORAGE}/checkpoints/smolvla_libero40_lora_r64/checkpoints/last/pretrained_model"
  export EVAL_ROOT="${LEROBOT_STORAGE}/outputs/eval_smolvla_libero40_lora_r64_seed0_na10"
  export CUDA_VISIBLE_DEVICES=0
  export MUJOCO_GL=egl
  mkdir -p "${EVAL_ROOT}"
  uv run lerobot-eval \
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
    --output_dir="${EVAL_ROOT}"


##  n_action_steps=10 结果

  libero_spatial  :  60.00% (100 episodes)
  libero_object   :  78.00% (100 episodes)
  libero_goal     :  79.00% (100 episodes)
  libero_10       :  47.00% (100 episodes)
  overall         :  66.00% (400 episodes)