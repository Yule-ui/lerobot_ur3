# LeRobot 与 LingBot-VLA V2 真机抓取技术报告

**报告日期：2026 年 10 月 23 日；核查环境：本机 Ubuntu 22.04，远端四卡 RTX 4090 服务器。**

本报告围绕 UR3 + Robotiq 2F-140 的积木抓取任务，记录数据集、训练配置、模型部署、跨机器通信、推理参数、工程优化及实际结果。依据为现存数据集元数据、导出检查点配置、本机代码、远端启动脚本和真机 JSONL 日志。报告编写期间仅进行了资料读取，没有启动机械臂或重新训练模型。

## 1. 项目目标与当前结论

任务为根据语言指令抓取编号为 0、2、6 的积木，并放入指定方框区域。系统由本机 LeRobot 完成硬件接入、观测采集和动作执行，远端 LingBot-VLA V2 完成模型前向推理。

当前已完成双视角数据适配、检查点部署、远程异步推理、自动回 home、抓取快照记录、无损传输压缩和闭爪阶段的位置保持。当前使用 `global_step_1000/hf_ckpt`，此前也实际运行过 step2000 和 step3000。

**已经验证的结果：远程请求延迟降低，25 Hz 控制周期稳定，闭爪期间 TCP 位移明显减小。尚未解决的结果：现存本次真机日志中仍反复出现空夹，没有记录到接触确认，不能认定抓取及放置任务已经成功。**

报告区分以下证据层级：

| 层级 | 本报告使用的证据 | 能说明的问题 |
|---|---|---|
| 配置记录 | 检查点内 `lingbotvla_cli.yaml`、`config.json`、本机 YAML | 声明的训练设置及当前部署设置 |
| 数据检查 | 元数据、219 项数据检查、训练/验证 manifest | 数据规模、格式和划分一致性 |
| 离线推理 | 历史图像调用、通信对照和模拟控制循环 | 协议、动作格式、延迟和控制线程性能 |
| 真机观测 | `infer_*.jsonl`、夹爪反馈、双视角快照 | 实际闭爪、接触状态、运行周期和动作执行表现 |

配置或离线推理通过，均不能代替真机任务成功率评测。

## 2. 硬件、软件与部署环境

### 2.1 本机：硬件控制端

| 项目 | 核查值 |
|---|---|
| 操作系统 | Ubuntu 22.04.5 LTS |
| 工程目录 | `/home/robot/lerobot` |
| Python 环境 | `lerobot2`，Python 3.12.13 |
| LeRobot 包版本 | 0.6.1 |
| PyTorch / NumPy | 2.11.0 / 2.2.6 |
| WebSocket / MsgPack | websockets 16.1.1 / msgpack 1.2.3 |
| 机械臂接口 | ur-rtde 1.6.3 |
| 相机接口 | pyrealsense2 2.58.2.10647 |
| 配置解析 | draccus 0.10.0 |
| 机械臂 | UR3，控制柜 IP `192.168.1.10` |
| 夹爪 | Robotiq 2F-140，`/dev/robotiq_gripper`，USB-RS485 / Modbus RTU |
| 腕部相机 | RealSense D455，序列号 `327522300658` |
| 全局相机 | RealSense D435I，序列号 `250222072330` |
| 在线图像 | 两路 RGB，均为 640 × 480，相机配置 30 FPS，不使用深度流 |

本机 LeRobot Git 基准为 `717057b892ba35e079628b86289d834bae669362`，当前工作区另有未提交修改，因此仅凭此哈希不能恢复当前全部功能；还需要保留当前配置和源码修改。

### 2.2 远端：模型推理端

| 项目 | 核查值 |
|---|---|
| 操作系统 | Ubuntu 22.04.4 LTS |
| SSH 入口 | `teamA@183.147.142.40:30044` |
| LingBot 工程 | `/home/teamA/lingbot-vla-v2` |
| Conda 环境 | `/data-teamA/miniforge3/envs/lingbotvla` |
| Python | 3.12.15 |
| GPU | 4 × NVIDIA GeForce RTX 4090，每卡约 24 GiB |
| NVIDIA 驱动 | 580.126.09 |
| PyTorch | 2.8.0+cu126 |
| Transformers / Accelerate | 4.57.3 / 1.7.0 |
| Flash Attention | flash-attn 2.8.3 |
| WebSocket / NumPy | websockets 15.0.1 / numpy 1.26.4 |
| 当前推理 GPU | `CUDA_VISIBLE_DEVICES=0` |
| 服务监听 | 远端 `127.0.0.1:8006` |

核查时远端仓库 HEAD 为 `0f2d1bd416d7c5714de48087ece5543398898c42`。报告中列出的路径和运行参数优先于历史交接文件中的旧进程号。

**四卡服务器和四卡推理是两个概念。** 当前模型作为一个完整实例部署在 GPU 0 上；当前推理不是四卡张量并行，也没有启动四个推理副本。其他 GPU 的占用不能计入该推理实例的吞吐提升。训练配置中的四卡 FSDP2 与这里的单卡部署应分别描述。

## 3. 数据集

### 3.1 来源与规模

| 项目 | 内容 |
|---|---|
| 数据集名 | `ur3_eef_relative_20261016` |
| 本机路径 | `/home/robot/lerobot/dataset/ur3_eef_relative_20261016` |
| 服务器路径 | `/data-teamA/datasets/ur3_eef_relative_20261016` |
| 存储格式 | LeRobot v3.0：Parquet 状态/动作、Parquet episode 元数据、MP4 视频 |
| episode 数量 | 90 |
| 总帧数 | 40,847 |
| 记录频率 | 25 FPS |
| 总时长 | 1,633.88 秒，约 27.23 分钟 |
| 单条长度 | 303–634 帧，即 12.12–25.36 秒 |
| 任务数量 | 3，每种任务 30 条 episode |
| 视频 | 全局、腕部两路 RGB；640 × 480、25 FPS、AV1 |
| 文件数量 | 9 个数据 Parquet、4 个 episode Parquet、18 个视频文件 |
| 历史检查统计大小 | 683,173,516 字节，约 683 MB，使用十进制单位 |

数据集中的任务分布如下：

| episode 编号 | 数量 | 任务文本 |
|---|---:|---|
| 0–29 | 30 | `Pick up block 0 and place it in the square area.` |
| 30–59 | 30 | `Pick up block 2 and place it in the square area.` |
| 60–89 | 30 | `Pick up block 6 and place it in the square area.` |

`task_index` 是任务表索引，不是积木编号。当前任务表为：索引 0 对应 block 2，索引 1 对应 block 0，索引 2 对应 block 6。训练读取应使用任务表和文本映射。

### 3.2 状态、动作与坐标约定

原始 `observation.state` 为 float32、17 维：

| 切片 | 维数 | 含义 |
|---|---:|---|
| `[0:6]` | 6 | UR3 六关节角，单位 rad |
| `[6:9]` | 3 | TCP 的 x、y、z，单位 m |
| `[9:12]` | 3 | TCP 旋转向量，单位 rad |
| `[12:16]` | 4 | TCP 四元数，顺序 xyzw |
| `[16:17]` | 1 | 实测夹爪位置 |

原始 `action` 为 float32、8 维：

```text
[delta_x, delta_y, delta_z,
 delta_qx, delta_qy, delta_qz, delta_qw,
 gripper_target]
```

平移为机械臂 **base 坐标系中的相对增量**；旋转为 **local 相对四元数**；夹爪为绝对目标位置。执行时的组合关系为：

```text
p_target = p_feedback + delta_p_base
R_target = R_feedback × R_delta_local
```

本机驱动进行一次基于当前反馈的位姿组合。LingBot 数据映射中的 `subtract_state=false`，避免把已经是相对量的动作再次减去当前状态。

LingBot 适配器从 17 维状态中选取 14 个有效维度，即关节 6 + TCP xyz 3 + 四元数 4 + 夹爪 1；重复表示姿态的 rotvec 不再作为第二份状态输入。状态和动作分别填充至内部 55 维，动作窗口为 `(50,55)`；返回 UR3 时提取为 `(50,8)`。内部 55 维不表示 UR3 有 55 个控制通道。

相机映射保持训练和推理一致：

| LeRobot 原始键 | LingBot 相机键 |
|---|---|
| `observation.images.camera_global` | `observation.images.camera_top` |
| `observation.images.camera_wrist` | `observation.images.camera_wrist_left` |

映射来源：[lingbot_vla_v2_eef_relative.yaml](examples/ur3_robotiq/lingbot_vla_v2_eef_relative.yaml)。

### 3.3 训练/验证划分与归一化

服务器 manifest 按完整 episode、按任务分层划分，随机种子为 42：

| 集合 | episode | 每个任务 | 帧数 | 记录时长 |
|---|---:|---:|---:|---:|
| 训练集 | 81 | 27 | 36,688 | 1,467.52 秒 |
| 验证集 | 9 | 3 | 4,159 | 166.36 秒 |
| 合计 | 90 | 30 | 40,847 | 1,633.88 秒 |

验证 episode 为 `[14, 15, 23, 40, 44, 49, 73, 74, 84]`，其余为训练 episode。没有将相邻帧随机拆到不同集合。

数据集 `meta/info.json` 自身的 `splits.train="0:90"` 只是原始存储集合声明；本次有效的训练/验证划分来自服务器 manifest，不能把它解读为“90 条全部参与训练”。

归一化统计文件随检查点保存为 `norm_stats.json`。其中 `ur3_preprocessing.train_episodes` 记录 81 条训练 episode，包含状态四元数的统一参考半球。推理对四元数先归一化，再与该参考对齐符号，避免同一姿态因 q 和 −q 的等价表示产生分布差异。

导出训练配置的 `norm_type` 为各命名特征组的 `meanstd`，同时 `state_norm_type=none`；应保留该组合并由配套 FeatureTransform 实现，不能额外在本机对整段 17 维状态统一做标准化。

### 3.4 数据质量检查与边界

历史数据检查完成 219 项检查，错误和警告均为空。全部 90 条 episode 各读取首/中/尾，共 270 个样本；核对状态、动作窗口、padding 和相机映射。

两路视频均完整解码 40,847 帧，无全黑帧和错误 PTS。全局相机相邻帧完全相同比例约 8.32%，腕部约 9.75%；这是需要持续关注的时间采样特征，但不能仅据此判定相机掉线。

所有状态和动作数值有限，无 NaN/Inf；四元数范数接近 1；state rotvec 与四元数的最大旋转差约 `1.44e-7 rad`。动作平移增量范数最大约 0.01040 m，旋转增量最大约 0.03501 rad。

这些结果证明格式和映射兼容。历史视觉检查仅抽看代表性 episode，没有逐条人工标注全部 90 条演示是否成功；本报告不将其写成“90 条成功示范”。

## 4. 模型与训练模式

### 4.1 模型结构与训练目标

导出模型为 LingBot-VLA V2，视觉语言骨干使用 Qwen3-VL-4B-Instruct，结合动作专家输出连续动作块。配置中的动作专家 hidden size 为 768、intermediate size 为 2752，chunk size 为 50，训练损失类型为 `fm`，即 flow matching。

模型还配置了未来视频和深度相关辅助监督，其中当前深度、未来深度、未来视频损失权重均为 0.004。辅助模块的开关来自导出配置，本次未取得分项训练 loss，因此不报告各辅助项的实际收敛效果。在线部署仍只接收两路 RGB 图像和机器人状态，不需要发送 RealSense 深度流。

检查 step1000 的三个 safetensors 文件头，共保存 **6,375,907,511 个张量元素，全部为 BF16**，约 6.376B 元素、12.75 GB 权重文件。该统计是导出权重规模，不等于经原始训练审计确认的可训练参数数量。

### 4.2 本次导出配置声明的训练设置

本次模型目录为 `full_tune_4gpu_640_3000_local`。从导出配置看，采用全参数微调设置：`train_expert_only=false`、`freeze_vision_encoder=false`、`freeze_vit=false`，没有在该配置中声明 LoRA。

| 类别 | 参数 | 导出配置值 |
|---|---|---|
| 训练阶段 | `post_training` / `incremental_training` | true / false |
| 训练范围 | `train_expert_only` | false |
| 视觉冻结 | `freeze_vision_encoder` / `freeze_vit` | false / false |
| 状态投影 | `train_state_proj` | true |
| 并行方式 | `data_parallel_mode` | fsdp2 |
| 分片规模 | `data_parallel_shard_size` / replicate size | 4 / 1 |
| 全分片 | `enable_full_shard` | true |
| 其他并行 | tensor / pipeline / context parallel size | 均为 1 |
| 全局 batch | `global_batch_size` | 16 |
| 每卡微批次 | `micro_batch_size` | 1 |
| 梯度累积 | `gradient_accumulation_steps` | 4 |
| 动态 batch | `dyn_bsz` | true |
| 停止步数 | `max_steps` | 3000 |
| 保存间隔 | `save_steps` | 500 |
| 优化器 | `optimizer` | AdamW |
| 主学习率 | `lr` | 2e-5 |
| 视觉学习率配置 | `vit_lr` | 1e-6 |
| 最低学习率 | `lr_min` | 2e-6 |
| 调度 | `lr_decay_style` | cosine |
| 预热比例 | `lr_warmup_ratio` | 0.02，按 3000 步折算为 60 步 |
| 权重衰减 | `weight_decay` | 0.01 |
| 梯度裁剪 | `max_grad_norm` | 1.0 |
| 混合精度 | `enable_mixed_precision` / `enable_fp32` | true / false |
| 梯度检查点 | `enable_gradient_checkpointing` | true |
| 激活卸载 | `enable_activation_offload` | true |
| FSDP 参数卸载 | `enable_fsdp_offload` | false |
| 初始化 | `init_device` | meta |
| 图像输入配置 | `image_width` / `image_height` | 640 / 480 |
| 图像增强 | `image_augment` | false |
| 数据加载 | workers / prefetch factor / pin memory | 2 / 4 / true |
| 动作窗口 | `chunk_size` | 50 |
| 训练编译 | `use_compile` | false |
| 随机种子 | `seed` | 42 |

配置的 batch 算术关系为 `4 个 rank × 每卡 1 × 累积 4 = 全局 16`。`train_size=10000000` 不能作为实际样本数；实际训练集合为 36,688 帧。`num_train_epochs=29000` 也不能写成“实际训练了 29000 个 epoch”，本次主要停止条件为 `max_steps=3000`。

**训练事实的核查边界：** 当前目录提供了模型导出配置和权重，没有找到本次原始启动命令、逐层冻结审计、完整 loss 曲线、训练耗时或各 rank 完成记录。配置中还保留 `/zeron-vepfs/...` 的原始机器路径。因此“全参数微调”在本报告中指配置声明；不能仅凭目录名或当前四卡 4090 推理机器断言原始训练硬件型号、每一层实际梯度状态和训练耗时。

服务器还存在历史 `--vlm-train-last-layers 4` 的部分微调适配流程，其冻结范围和训练步数与本次导出配置不同。该历史方案不作为本次 full_tune 3000-step 模型的实际训练命令。本报告不拼接不同训练任务的指标。

### 4.3 检查点与当前模型

服务器现有三个导出检查点：

```text
/data-teamA/outputs/full_tune_4gpu_640_3000_local/
├── global_step_1000/hf_ckpt/    当前部署
├── global_step_2000/hf_ckpt/    已进行真机推理
└── global_step_3000/hf_ckpt/    已进行真机推理
```

每个推理部署需要配套权重、训练配置、机器人映射、tokenizer/processor 资源和归一化统计。远端加载逻辑优先读取检查点内部的 `lingbotvla_cli.yaml` 和 `norm_stats.json`，并通过 `QWEN3VL_PATH` 指定服务器实际存在的 Qwen3-VL 基础资源目录，解决导出配置保留旧机器绝对路径的问题。

本机在连接机械臂前校验服务 metadata 中的 `model_path`，工作线程重连后也再次校验，以防切换模型后客户端仍调用旧检查点。当前固定路径为：

```text
/data-teamA/outputs/full_tune_4gpu_640_3000_local/global_step_1000/hf_ckpt
```

目前没有取得三个检查点在相同固定测试集上的可比较验证指标，不能据此认定 step1000、2000 或 3000 中哪一个最好。

## 5. 本机 LeRobot 与远端 LingBot 如何通信

### 5.1 总体架构

```mermaid
flowchart LR
    CAM["两路 RealSense RGB 相机"] --> OBS["Ubuntu 22.04 本机 LeRobot<br/>采集图像与 17 维状态"]
    UR["UR3 控制柜<br/>192.168.1.10"] -->|"RTDE 反馈"| OBS
    GRIP["Robotiq 夹爪"] -->|"Modbus RTU 状态"| OBS
    OBS --> WORKER["异步推理工作线程<br/>MsgPack + NumPy 编码"]
    WORKER <-->|"WebSocket 长连接<br/>permessage-deflate 无损压缩"| LOCAL["本机 127.0.0.1:8006"]
    LOCAL <-->|"SSH 加密隧道<br/>公网 SSH 端口 30044"| REMOTE["远端 127.0.0.1:8006"]
    REMOTE <--> POLICY["LingBot-VLA V2<br/>GPU 0 / BF16 / compile"]
    WORKER --> BUF["动作块校验与队列<br/>时间对齐、丢弃过期结果"]
    BUF --> LOOP["25 Hz 本机控制循环<br/>夹爪协调与驱动适配"]
    LOOP -->|"RTDE servoL"| UR
    LOOP -->|"Modbus RTU 开闭命令"| GRIP
```

远端只计算动作，机械臂和夹爪连接均由本机持有。相机也直接连接本机。公网延迟影响新动作块到达时间，实时硬件循环通过异步队列与网络等待分离。

### 5.2 网络连接和协议分层

| 层级 | 协议或实现 | 作用 |
|---|---|---|
| 硬件反馈与机械臂控制 | `ur_rtde` / RTDE | 本机读取关节、TCP 并执行 servoL |
| 夹爪控制 | USB-RS485 / Modbus RTU | 本机发送夹爪目标并读取 gOBJ、gFLT 等反馈 |
| 本机至服务器应用协议 | WebSocket 二进制消息 | 长连接双向发送观测与动作块 |
| 数据序列化 | MsgPack + NumPy 自定义扩展表示 | 保存数组 dtype、shape 和原始字节 |
| 无损压缩 | WebSocket `permessage-deflate` | 减少图像传输量，不改变解码后的像素 |
| 远程通道 | OpenSSH 本地端口转发 | 为 WebSocket 流量提供跨公网的加密通道 |

本机客户端访问 `ws://127.0.0.1:8006`。该本地端口由 SSH 转发到服务器的 `127.0.0.1:8006`，SSH 登录端口为 30044。WebSocket 端口保持回环监听，外层网络通信由 SSH 加密。

等价隧道指令如下。已有隧道时复用，不重复占用本机 8006：

```bash
ssh -p 30044 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -N -L 127.0.0.1:8006:127.0.0.1:8006 \
  teamA@183.147.142.40
```

### 5.3 一次推理请求的完整过程

1. WebSocket 连接建立后，服务端首先返回 metadata，包含模型路径、归一化文件、chunk 长度、BF16、compile 和 GPU 可见性；客户端核对检查点。
2. 客户端发送 `reset=true` 和 `robo_name="ur3_robotiq_eef_relative"`，初始化机器人映射和服务端推理状态。
3. 控制线程采集一份观测快照：两路 RGB、17 维状态、任务文本，并发布给网络线程。网络线程每次仅保留一个在途请求，后续使用最新可用观测。
4. 网络线程通过 MsgPack 编码请求，经无损压缩、WebSocket 和 SSH 隧道发送到服务器。
5. 服务器解码 NumPy 数组，进行状态四元数预处理、相机键映射、FeatureTransform 和匹配的归一化/反归一化处理，使用 GPU 执行模型。
6. 模型返回 50 步动作，UR3 外部接口为 `(50,8)`，同时返回 `server_timing.infer_ms`。
7. 本机校验动作形状、有限值及四元数，将新动作块放入异步缓冲区。控制线程在周期边界替换旧队列，并扣除请求期间已消耗的动作前缀。
8. 本机每 40 ms 从队列取一步，执行限幅、夹爪迟滞和闭爪协调，由驱动组合反馈 TCP 和相对动作，再发送给硬件。

请求结构示意：

```python
{
    "observation.state": np.ndarray(shape=(17,), dtype=np.float32),
    "observation.images.camera_global": np.ndarray(shape=(480, 640, 3), dtype=np.uint8),
    "observation.images.camera_wrist": np.ndarray(shape=(480, 640, 3), dtype=np.uint8),
    "task": "Pick up block 0 and place it in the square area.",
}
```

响应主要字段为 `action: float32[50,8]` 和 `server_timing`。两路未压缩图像合计 `640×480×3×2=1,843,200` 字节，约 1.84 MB；50 步有效动作数组仅 1,600 字节，主要传输负担在上行图像。

### 5.4 时间对齐、线程隔离和错误处理

`InferenceWorker` 独占 WebSocket，控制线程独占机器人 I/O。动作缓冲区使用 generation、request ID、观测时间和已执行步数区分不同请求；换任务、reset、抓取完成后的重规划都会清空旧队列，旧 generation 的响应不再执行。

响应到达时，缓冲区按请求期间已经发送的动作步数跳过对应前缀，避免把延迟到达的动作从第一步重放。这里的“已执行步数”以成功 `send_action()` 或 dry-run 消费为记账依据，**不是经过反馈证明的物理轨迹完成量**，这是当前时间对齐方法的边界。

网络错误、过期观测或动作队列失效时清空队列并停止继续沿用旧动作；连接按 1–10 秒退避重试。换任务时输入 `0/2/6` 或 `r`，只重置推理，不自动回 home。

远端策略实例包含可变推理状态，实际控制时应由一个控制客户端使用。其他客户端的 reset 或模型切换可能干扰正在执行的任务，因此离线服务测量应安排在真机推理停止后。

## 6. 推理模式与当前参数

### 6.1 推理模式

| 模式 | 典型配置 | 行为 |
|---|---|---|
| 仅连接检查 | `connection_check_only=true` | 校验隧道、WebSocket 与模型 metadata；不连接机器人 |
| 观测 dry-run | `dry_run=true` | 读取真实观测并调用远端，跳过动作下发和自动运动 |
| 真机推理 | `dry_run=false` | 自动回 home、初始化夹爪、运行闭环动作执行 |
| 历史观测离线验证 | 已保存图像和状态作为输入 | 不接触硬件，用于预热、协议和延迟验证 |

当前 YAML 默认 `dry_run=true`；正式启动脚本显式传入 `--dry_run=false`。不能把“配置默认 dry-run”误解为“该启动脚本不会运动”。

### 6.2 远端推理参数

| 参数 | 当前值 | 说明 |
|---|---|---|
| 模型 | `global_step_1000/hf_ckpt` | 固定检查点路径 |
| 精度 | BF16=true，FP32=false | 未采用 INT8/INT4 量化 |
| 编译 | `use_compile=true` | 对 sample_actions 使用 torch.compile |
| 去噪步数 | `num_steps=10` | 保持检查点配置，没有通过减少步数换速度 |
| 返回模式 | `chunk_ret=true` | 每次返回完整动作块 |
| 返回长度 | `use_length=50` | 截取返回长度；不能当成去噪计算量开关 |
| 监听 | `127.0.0.1:8006` | 通过 SSH 隧道访问 |
| GPU | 0 | 单实例单卡推理 |
| CPU 线程 | `OMP_NUM_THREADS=2` | 启动环境值 |
| 编译线程 | `TORCHINDUCTOR_COMPILE_THREADS=1` | 启动环境值 |
| 压缩 | `WEBSOCKET_COMPRESSION=deflate` | 与客户端协商无损压缩 |

部署入口将动作模型 attention implementation 切换为 `eager`，同时使用样本生成函数的编译；导出配置里的训练 `use_compile=false` 不覆盖命令行的部署 `use_compile=true`。

### 6.3 本机控制与时效参数

| 参数 | 当前值 | 含义 |
|---|---|---|
| `fps` | 25 | 本机动作执行频率，周期 40 ms |
| `robot.servo_time` | 0.04 s | 由 1/fps 设置 |
| `chunk_length` | 50 | 名义上覆盖 2 秒动作；期间不断用新预测替换 |
| `max_duration_s` | 120 | 主控制循环最长运行时间，准备阶段另计 |
| `start_from_home` | true | 正式推理前自动回 home |
| `home_joint_tolerance_rad` | 0.02 | home 关节反馈确认容差 |
| `home_pose` | `[1.15192, -2.09440, 1.36136, -1.57080, -1.29154, 5.93412]` | 六关节目标角，单位 rad，来自机器人默认配置 |
| home 速度/加速度 | 0.25 rad/s、0.25 rad/s² | 用于回 home 等关节运动 |
| `timeout_s` / `connect_timeout_s` | 5 / 5 s | 请求和连接超时 |
| `startup_timeout_s` | 30 s | 启动连接检查预算 |
| `max_observation_age_s` | 2.0 s | 过期观测和响应拒绝条件 |
| `max_chunk_age_s` | 2.5 s | 旧动作块年龄上限 |
| `camera_max_age_ms` | 200 ms | 本机相机图像时效要求 |
| `transport_compression` | deflate | 网络工作线程执行压缩 |
| servo lookahead / gain | 0.1 s / 300 | 机器人配置默认值 |

**25 Hz 是动作执行频率，新动作块预测频率约为 2 Hz，二者不同。** 每个动作块包含 50 步，模型不需要每 40 ms 都完成一次完整前向。单独把 `--fps` 调到 50，只会加快相对动作的消费和执行，不能直接把服务器预测吞吐翻倍，并会改变相对训练时间尺度。

### 6.4 夹爪、TCP 与可选下探

| 参数 | 当前值 | 行为 |
|---|---|---|
| 夹爪目标范围 | 0.5–1.0 | 0.5 为初始张开目标，1.0 为全闭目标 |
| `gripper_execution_mode` | hysteresis | 迟滞及连续步确认，降低开闭抖动 |
| 打开/闭合阈值 | 0.6 / 0.8 | 中间区间保持上次目标 |
| 闭合/打开确认 | 3 步 / 8 步 | 25 Hz 下分别对应约 120/320 ms 的采样窗口 |
| 初始夹爪 | initialize=true，目标 0.5 | 推理前确认初始夹爪状态 |
| `grasp_guard_enabled` | true | 读取物理夹爪状态协调抓取 |
| `grasp_freeze_tcp_while_closing` | true | 从实际下发闭爪起保持 TCP，直到接触或闭合完成 |
| `grasp_block_lift_until_closed` | false | 独立上抬门控关闭；闭爪保持期间全部 TCP 增量仍为零 |
| `grasp_require_contact` | false | 空夹允许继续，清队列后使用新观测重新规划 |
| 闭爪超时 / 反馈最大年龄 | 2.0 s / 0.6 s | 机械故障、超时、过旧反馈仍报错 |
| `min_tcp_z` / `max_tcp_z` | null / null | 未设绝对 Z 高度上下界 |
| `startup_z_band_m` | null | 未设启动 Z 高度窗口 |
| `grasp_height_profile_path` | null | 未启用按任务高度门控 |
| `max_tcp_delta` | 0.01 m | 每控制步、每轴的平移限幅 |
| `max_rotation_delta` | 0.05 rad | 每步相对旋转角限幅，约 2.86° |
| `grasp_extra_descent_m` | 0.0 | 当前没有附加下探 |
| `stop_before_grasp` | false | 正式模式不在首次闭爪前退出 |

当前没有 Z 绝对高度约束，不等于取消所有运动保护。单步增量保护、机器人保护停机/故障处理和数据时效检查仍保留。上述 1 cm 是单步目标增量上限，不是机械臂空间工作范围或实测速度上限。

程序保留可选的闭爪前额外下探功能：`grasp_extra_descent_m` 决定额外下降距离，`grasp_descent_speed_m_s` 决定下探速度。例如距离 0.03 表示 3 cm，速度 0.02 表示 2 cm/s。**当前正式配置的额外下降距离为 0，不在本次优化中默认叠加下降。**

## 7. 已实施的推理优化

### 7.1 BF16、编译与预热

GPU 推理使用 BF16 和 torch.compile。冷启动不仅包含模型加载，还包含首次编译；step1000 历史首次请求约 33.91 秒，本次重新加载后的首次预热约 35.01 秒。正式 5 秒请求超时适用于预热后的服务，不能用于覆盖首次编译。

因此服务重启后先用历史观测做不连接硬件的预热，再开始真机控制。冷启动时间不计入热态吞吐对比。

### 7.2 无损图像传输压缩

客户端启用 WebSocket `permessage-deflate`，客户端压缩等级 3、memLevel 5；服务端启用相同扩展，服务端压缩等级 1、memLevel 5。原有 MsgPack/NumPy 数据结构保持一致，压缩发生在网络线程。

典型历史双路图像从约 1.84 MB 的原始负载试压到约 0.8 MB。实际消息大小随图像内容和压缩协商参数变化；该数值不是对全部真机网络包的抓包统计。

无损往返测试确认图像像素、数组 dtype 和状态值逐项一致。本次没有更改相机分辨率、图像质量、模型权重或去噪步数。

### 7.3 闭爪期间保持 TCP

优化前允许闭爪和 TCP 运动同时发生。日志中存在从开始闭爪到闭合完成，TCP 又移动数厘米的情况；即使接近目标，也可能在夹指尚未夹住时离开抓取位置。

当前在闭爪阶段把平移增量置零、相对旋转设为单位四元数，持续读取新鲜夹爪反馈。检测到接触 `gOBJ=2`，或允许的无接触闭合完成 `gOBJ=3` 后，清除旧动作块、保留夹爪目标并从新观测重规划，避免把保持期间未执行的运动随后补播。

这是对闭爪时序的修正，不是视觉定位校准；若闭爪开始时没有对准积木，位置保持本身不能把积木移进夹指之间。

### 7.4 当前没有启用的方案

当前正式配置未启用 DVAC、SEAM、按抓取高度自动门控、默认 3 cm 下探或闭爪前停止。早期方案讨论和历史试验不能作为本次已实现算法。当前主要优化为无损传输、异步执行及闭爪协调，没有改变训练权重。

## 8. 推理实验与实际结果

### 8.1 离线传输对照

上一轮调优使用相同历史观测，在同一热态 step1000 服务上交替测试原始传输和 deflate，每种 10 次。统计如下：

| 指标 | 原始传输 | 无损 deflate |
|---|---:|---:|
| 请求延迟中位数 | 0.68197 s | 0.51398 s |
| 请求延迟 P95 | 0.87572 s | 0.78641 s |
| 中位数倒数对应的新预测频率 | 1.466 Hz | 1.946 Hz |
| 服务端计算中位数 | 276.09 ms | 276.59 ms |

请求延迟中位数下降约 **24.6%**，新预测频率按中位数倒数估算提升约 **32.7%**。服务端计算时间基本相同，符合本次优化主要减少传输负担的预期；请求耗时与服务端耗时之差还包含序列化、压缩、排队等，不能全部归为公网传输时间。

该组详细数据来源为本次会话的调优工具输出；原始 `/tmp` 临时结果现已清理。下文使用持久化真机日志交叉验证，不能将这组 20 次短测视为长期网络性能保证。

8 秒模拟控制端验证共完成 200 个控制周期，接受 15 个预测结果：控制周期中位数 40.002 ms、P95 40.154 ms、最大约 42.905 ms，请求中位数约 0.51181 s。该验证使用历史观测和模拟机器人，没有下发真实动作。调优时另有 16 项回归测试通过，覆盖压缩一致性、模型路径校验、闭爪保持和空夹后重规划。

### 8.2 真机日志结果

下表统计现存代表性日志。时间为控制记录数除以 25 Hz 的约值，**不包含连接、回 home 和夹爪初始化阶段**；这些运行多数在 120 秒上限前结束，不能作为完整 120 秒评测。

| 日志时间及文件前缀 | 检查点 | 初始任务 | 压缩/闭爪保持 | 约控制时长 | 请求中位数 | 空夹完成 | 接触确认 |
|---|---:|---|---|---:|---:|---:|---:|
| `130438_392570858` | 3000 | block 6 | 优化前 | 39.80 s | 0.71185 s | 8 | 0 |
| `131308_221029274` | 2000 | block 0 | 优化前 | 56.68 s | 0.61058 s | 6 | 0 |
| `131519_752817871` | 2000 | block 6 | 优化前 | 32.76 s | 0.71888 s | 5 | 0 |
| `132216_089442926` | 1000 | block 0 | 优化前 | 49.92 s | 0.62763 s | 10 | 0 |
| `132335_102396867` | 1000 | block 0 | 优化前 | 37.48 s | 0.65312 s | 6 | 0 |
| `134227_884575832` | 1000 | block 0 | deflate + 保持 | 21.28 s | 0.51317 s | 2 | 0 |
| `134306_834496181` | 1000 | block 2 | deflate + 保持 | 51.32 s | 0.51464 s | 10 | 0 |

文件完整名称为 `infer_20261023_<表中时间>.jsonl`，均位于 [full_tune_3000 日志目录](outputs/ur3_lingbot/full_tune_3000/)。表中初始任务以各次 `session_start` 为准，交互模式允许运行中切换任务。

优化后两段真机日志的请求 P95 分别为 0.63344 s、0.68860 s，服务端计算中位数分别为 274.59 ms、273.85 ms；控制周期 P95 分别约 40.071 ms、40.093 ms。结果支持延迟优化已经在实际控制运行中生效。

上述代表性日志中的平移与旋转单步限幅触发次数均为 0，因此没有证据支持“抓不到是被单步 TCP 限幅截断动作”。早期 12:56/12:57 日志存在空夹触发 RuntimeError 的情况；当前 `grasp_require_contact=false` 已允许空夹后继续重规划，不能将其表述为所有故障保护均关闭。

### 8.3 闭爪阶段位移验证

根据同一次闭爪开始快照与闭合完成快照中的实测 TCP xyz，计算起止位置的欧氏距离：

| 日志前缀 | 有效配对数 | 起止位移中位数 | 最大起止位移 |
|---|---:|---:|---:|
| `132216_089442926`，优化前 | 10 | 8.411 mm | 39.871 mm |
| `132335_102396867`，优化前 | 5 | 1.331 mm | 35.161 mm |
| `134227_884575832`，优化后 | 2 | 0.080 mm | 0.102 mm |
| `134306_834496181`，优化后 | 10 | 0.106 mm | 0.784 mm |

仅统计两端快照齐全的闭爪事件，所以有效配对数可能少于空夹计数。这是闭爪阶段的起止位移，不是高频轨迹最大偏移或机械定位精度。不同运行的初始场景和动作序列没有严格控制，因此该表作为功能生效的观测证据，不作为标准成功率消融实验。

### 8.4 抓取失败表现与结论

优化前代表性快照显示，夹爪在方框附近闭合，而目标红色木块 0 仍在夹指侧面：

![优化前 block 0 闭爪快照](outputs/ur3_lingbot/full_tune_3000/grasp_snapshots/1792733057572078713_closing_camera_global.png)

图中可判断存在位置偏差，但单张未标定 RGB 图片不能直接给出世界坐标中的精确补偿量。闭爪期间移动会扩大错失风险，优化后该运动已显著减小；优化后两轮仍有 2 次、10 次空夹，说明仅修正传输和时序不足以解决目标对齐与闭爪高度问题。

`gOBJ=2` 表示夹爪闭合过程中检测到物体；`gOBJ=3` 表示到达目标位置，结合全闭请求、夹爪位置及故障反馈，在当前协调逻辑中被记为未检测到接触的闭合完成。接触状态本身也不能代替“正确积木被提起并放入方框”的完整任务标注。

截至本报告纳入的现存日志，未发现本次模型的接触确认或经人工核验的完整成功抓取放置记录。由于运行时长不一致、场景没有统一、缺少完整试验标签，**本报告不提供正式抓取成功率，也不宣称优化提高了成功率**。

## 9. 后续验证建议

优先统一相机安装、RGB 键映射、TCP/夹爪标定和积木初始布局，确认这些条件与训练演示一致。随后针对闭爪开始的双视角快照核查目标是否位于夹指间、抓取高度是否合适，再决定补充数据或调整抓取时序；不根据单张未标定图片直接给真实机械臂叠加固定平移补偿。

建议建立按任务分组的固定真机评测，记录每个检查点的试验总数、对准率、接触率、提起率、放置成功率、用时、请求延迟中位数/P95，以及异常退出原因。对 step1000/2000/3000 使用相同布局和参数进行比较，再选择部署检查点。

训练复现还需要补齐：本次原始启动命令、训练代码版本、初始完整模型标识、各 rank 冻结/权重加载审计、loss 曲线、验证指标、实际训练耗时和硬件记录。取得这些文件后再补充训练收敛分析，避免从推理效果倒推训练 loss。

## 10. 运行方式

### 10.1 本机正式推理

当前已配置好远端服务和隧道时，本机运行：

```bash
cd /home/robot/lerobot
conda activate lerobot2
bash examples/ur3_robotiq/infer_full_tune_3000.sh 0
```

将最后的 `0` 改为 `2` 或 `6` 可选择任务。脚本虽然保留 `3000` 文件名，**当前实际模型由 YAML 和 metadata 校验固定为 step1000**；日志目录也保留旧名称，因此分析时应读取日志中的 `model_path`。

该指令会启动真实硬件、回 home、初始化夹爪并最多运行 120 秒。输入 `q` 后回车退出；`r` 重置推理；输入 `0/2/6` 后回车切换任务，运行中切任务不会自动回 home。

仅检查连接和当前模型：

```bash
bash examples/ur3_robotiq/infer_full_tune_3000.sh --check
```

等价的完整真机入口如下，其余固定参数来自 YAML：

```bash
uv run --active --no-project python -m lerobot.scripts.ur3_lingbot_infer \
  --config_path=examples/ur3_robotiq/lingbot_full_tune_3000.yaml \
  --dry_run=false \
  --task="Pick up block 0 and place it in the square area."
```

### 10.2 远端服务复现入口

当前部署脚本已经包含 Conda、模型资源路径、离线缓存、GPU、压缩和推理启动参数。需要重建服务时，先确认原服务已停止且端口未被占用，再在远端执行：

```bash
cd /home/teamA/lingbot-vla-v2
bash outputs/full_tune_1000_inference/start_server.sh
```

该脚本在前台运行，日志输出到当前终端；现有后台部署的日志文件为 `outputs/full_tune_1000_inference/server.log`。服务重启后先完成历史观测预热，再运行本机正式推理。报告中的读取核查没有重新启动这个服务。

### 10.3 遥操、回放与本次训练集的关系

当前本机另有方便调试的遥操/回放入口：

```bash
# 自动回 home，然后记录状态和动作；--speed 控制遥操速度倍率。
bash examples/ur3_robotiq/demo.sh record --speed=2

# 默认回放最近一次成功保存的记录，回放前自动回 home。
bash examples/ur3_robotiq/demo.sh replay

# 指定包含 meta/info.json 的数据集目录及 episode 编号。
bash examples/ur3_robotiq/demo.sh replay \
  /home/robot/lerobot/outputs/ur3_teleop_replay/某次记录目录 0
```

遥操记录写入 `outputs/ur3_teleop_replay/demo_<时间戳>/`，不录制视频；回放时现场录制两路视频，写入 `outputs/ur3_replay_videos/replay_<时间戳>/camera_global.mp4` 和 `camera_wrist.mp4`。回放视频是回放时的实际观测，不是原始示范录像。

**这些后续无视频遥操记录不是本报告的 90 条双视角训练数据。** 当前遥操/回放 YAML 还保留约 0.24997 m 的 `min_tcp_z` 和 0.003 m 的单步平移限幅，与正式推理配置不同，不能混用两组配置推断 TCP 限制。

## 11. 文件与证据索引

### 11.1 本机文件

| 用途 | 路径 |
|---|---|
| 本报告 | `/home/robot/lerobot/lerobot技术报告.md` |
| 当前推理配置 | [examples/ur3_robotiq/lingbot_full_tune_3000.yaml](examples/ur3_robotiq/lingbot_full_tune_3000.yaml) |
| 简短启动脚本 | [examples/ur3_robotiq/infer_full_tune_3000.sh](examples/ur3_robotiq/infer_full_tune_3000.sh) |
| 推理 CLI | [src/lerobot/scripts/ur3_lingbot_infer.py](src/lerobot/scripts/ur3_lingbot_infer.py) |
| 推理线程与控制循环 | [src/lerobot/lingbot_remote/runtime.py](src/lerobot/lingbot_remote/runtime.py) |
| 动作缓冲区 | [src/lerobot/lingbot_remote/action_buffer.py](src/lerobot/lingbot_remote/action_buffer.py) |
| WebSocket 客户端 | [src/lerobot/lingbot_remote/websocket_client_policy.py](src/lerobot/lingbot_remote/websocket_client_policy.py) |
| 数组序列化 | [src/lerobot/lingbot_remote/msgpack_numpy.py](src/lerobot/lingbot_remote/msgpack_numpy.py) |
| 状态与动作适配 | [src/lerobot/lingbot_remote/adapter.py](src/lerobot/lingbot_remote/adapter.py) |
| 抓取协调 | [src/lerobot/lingbot_remote/grasp_guard.py](src/lerobot/lingbot_remote/grasp_guard.py) |
| 机器人驱动 | [src/lerobot/robots/ur3_robotiq/ur3_robotiq.py](src/lerobot/robots/ur3_robotiq/ur3_robotiq.py) |
| 数据集元信息 | [dataset/ur3_eef_relative_20261016/meta/info.json](dataset/ur3_eef_relative_20261016/meta/info.json) |
| 数据检查说明 | [outputs/dataset_checks/ur3_eef_relative_20261016_90episodes/README.md](outputs/dataset_checks/ur3_eef_relative_20261016_90episodes/README.md) |
| 数据检查明细 | [outputs/dataset_checks/ur3_eef_relative_20261016_90episodes/report.json](outputs/dataset_checks/ur3_eef_relative_20261016_90episodes/report.json) |
| 真机运行日志 | `outputs/ur3_lingbot/full_tune_3000/infer_*.jsonl` |
| 抓取图像与状态快照 | `outputs/ur3_lingbot/full_tune_3000/grasp_snapshots/` |
| step1000 历史离线预热 | [outputs/ur3_lingbot/full_tune_1000/warmup.json](outputs/ur3_lingbot/full_tune_1000/warmup.json) |
| 遥操/回放入口 | [examples/ur3_robotiq/demo.sh](examples/ur3_robotiq/demo.sh) |

### 11.2 服务器文件

| 用途 | 服务器路径 |
|---|---|
| 导出训练配置 | `/data-teamA/outputs/full_tune_4gpu_640_3000_local/global_step_1000/hf_ckpt/lingbotvla_cli.yaml` |
| 模型结构配置 | 同检查点下 `config.json` |
| 机器人映射 | 同检查点下 `robot_config.yaml` |
| 归一化和四元数预处理 | 同检查点下 `norm_stats.json` |
| 当前训练/验证清单 | `/home/teamA/lingbot-vla-v2/outputs/full_tune_1000_inference/manifest.json` |
| 当前服务启动脚本 | `/home/teamA/lingbot-vla-v2/outputs/full_tune_1000_inference/start_server.sh` |
| 当前服务日志 | `/home/teamA/lingbot-vla-v2/outputs/full_tune_1000_inference/server.log` |
| 统一 UR3 入口 | `/home/teamA/lingbot-vla-v2/tools/run_ur3.py` |
| 模型推理适配 | `/home/teamA/lingbot-vla-v2/deploy/lingbot_vla_v2_policy.py` |
| WebSocket 服务 | `/home/teamA/lingbot-vla-v2/deploy/websocket_policy_server.py` |

本报告保留了配置快照、统计口径和证据位置。服务器 PID、显存占用和客户端连接数属于运行时状态，后续复现实验应重新核查，不能将本报告视为长期在线状态保证。
