硬件说明
  机器人：UR3e
  夹爪：Robotiq 2F-140 USB-RS485
  相机：RealSense D455 camera_wrist 640x480@30
  遥操：Xbox gamepad
  控制频率：25Hz



1:遥操+相机
  
  conda activate lerobot2
  cd /home/robot/lerobot
 
 
 
  python -m lerobot.scripts.lerobot_teleoperate \
      --robot.type=ur3_robotiq \
      --robot.robot_ip=192.168.1.10 \
      --robot.use_gripper=true \
      --robot.control_space=position \
      --robot.reference_frame=base \
      --teleop.type=gamepad \
      --fps=25 \
      --display_data=true

说明：
  本质上就是启动一个循环：
  读取机器人状态
  读取手柄/键盘输入
  把输入转换成 robot action
  发送 action 给机器人
  可选显示相机/状态数据

Xbox 手柄控制说明:
  左摇杆 X 轴 左/右: TCP X 方向平移
  左摇杆 Y 轴 上/下: TCP Y 方向平移
  右摇杆 Y 轴 上/下: TCP Z 方向平移
  RB + 左摇杆 X 轴 左/右: 绕 TCP Z 轴旋转
  LB + 右摇杆 X 轴 左/右: 绕 TCP X 轴旋转
  LB + 右摇杆 Y 轴 上/下: 绕 TCP Y 轴旋转
  RT: 闭合夹爪
  LT: 打开夹爪
  Y：回 home_pose
  A：提前结束当前 episode，并保存进入下一条
  X：放弃当前 episode，并重新录这一条
  B：停止整个录制任务
  
  
  

2： 记录数据指令

    python -m lerobot.scripts.lerobot_record \
    --robot.type=ur3_robotiq \
    --robot.robot_ip=192.168.1.10 \
    --robot.use_gripper=true \
    --robot.control_space=position \
    --robot.reference_frame=base \
    --teleop.type=gamepad \
    --dataset.root=/home/robot/lerobot/dataset/table_pick_place \
    --dataset.repo_id=local/table_pick_place \
    --dataset.single_task="Pick up the blue doll from the table and place it into the box." \
    --dataset.num_episodes=1 \
    --dataset.episode_time_s=300 \
    --dataset.reset_time_s=15 \
    --dataset.fps=25 \
    --dataset.push_to_hub=false \
    --dataset.video=true \
    --display_data=false \
    --play_sounds=false\
    --resume=true
    #resume :继续录制的指令
---键盘指令
  Xbox A  = 键盘 n / 右方向键   提前结束当前 episode，并保存进入下一条
  Xbox X  = 键盘 r / 左方向键  放弃当前 episode，并重新录这一条
  Xbox B  = 键盘 q / Esc  停止整个录制任务

3.检查数据集参数：

查看数据集基本信息：
 /tests/check_lerobot_dataset.py 
 cd tests 
 python  check_lerobot_dataset.py

查看相机vedio参数：
 vlc /home/robot/lerobot/dataset/table_pick_place/videos/observation.images.camera_wrist/chunk-000/file-000.mp4


检查视频是否正常

python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = "/home/robot/lerobot/dataset/table_pick_place"
repo_id = "local/table_pick_place"

ds = LeRobotDataset(repo_id=repo_id, root=root)

print("episodes:", ds.meta.total_episodes)
print("frames:", ds.meta.total_frames)
print("fps:", ds.meta.fps)
print("features:", ds.features.keys())

# 试读几个关键帧，能读出来说明视频索引基本正常
for i in [0, len(ds)//2, len(ds)-1]:
    sample = ds[i]
    img = sample["observation.images.camera_wrist"]
    print(f"frame {i}: image shape={tuple(img.shape)}, timestamp={sample['timestamp']}")

PY



4.数据上传到hugging face：
 打开参数：
  --dataset.push_to_hub=true
  --dataset.repo_id=${HF_USER}/table_pick_place

 5.流程
   最终流程是：

  录制数据 -> 检查数据 -> 训练 -> 机器人评估 -> 分析失败 -> 补录数据 -> 再训练

  你当前下一步最具体的动作是：确定你已经有多少条有效 episode，然后先准备 diffusion 训练命令。

6.删除制定的数据，并移动到新的文件目录
 
  python -m lerobot.scripts.lerobot_edit_dataset \
    --repo_id=local/table_pick_place_clean \
    --root=/home/robot/lerobot/dataset/table_pick_place \
    --new_repo_id=local/table_pick_place_clean \
    --new_root=/home/robot/lerobot/dataset/table_pick_place_clean \
    --operation.type=delete_episodes \
    --operation.episode_indices="[3]"
  
  注意：episode 从 0 开始编号。
  第 1 条是 [0]，第 2 条是 [1]，第 4 条是 [3]。

  如果你不确定要删哪一条，先查看每条 episode 信息：

     确认 table_pick_place_clean 没问题后，再替换原数据集：

  mv /home/robot/lerobot/dataset/table_pick_place /home/robot/lerobot/dataset/table_pick_place_backup
  mv /home/robot/lerobot/dataset/table_pick_place_clean /home/robot/lerobot/dataset/table_pick_place

7.训练
    问题：没有加入Log
  python -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/table_pick_place \
    --dataset.root=/home/robot/lerobot/dataset/table_pick_place \
    --dataset.eval_split=0.1 \
    --policy.type=act \
    --policy.device=cuda \
    --output_dir=/home/robot/lerobot/outputs/train/table_pick_place_act_70eps \
    --job_name=table_pick_place_act_70eps \
    --steps=50000 \
    --batch_size=8 \
    --num_workers=4 \
    --eval_steps=2000 \
    --save_freq=5000 \
    --log_freq=100 \
    --env_eval_freq=0\
    --policy.push_to_hub=false
    2>&1 | tee /home/robot/lerobot/outputs/train/table_pick_place_act_70eps/train.log
    
    训练过程中实时看 loss：

  tail -f /home/robot/lerobot/outputs/train/table_pick_place_act_70eps/train.log

  训练后筛选 loss：

  grep -E "loss|eval_loss" /home/robot/lerobot/outputs/train/table_pick_place_act_70eps/train.log

  如果你想用图形化方式看，下一次训练建议开 W&B 离线模式：

  --wandb.enable=true \
  --wandb.mode=offline
  
  
  8. 测试
 
  python -m lerobot.scripts.lerobot_rollout \
    --strategy.type=base \
    --policy.path=/home/robot/lerobot/outputs/train/table_pick_place_act_70eps/checkpoints/last/pretrained_model \
    --policy.n_action_steps=100 \
    --robot.type=ur3_robotiq \
    --robot.robot_ip=192.168.1.10 \
    --robot.use_gripper=true \
    --robot.control_space=position \
    --robot.reference_frame=base \
    --fps=20 \
    --duration=80 \
    --task="Pick up the blue doll from the table and place it into the box." \
    --display_data=false \
    --return_to_initial_position=false \
    --device=cuda
    
    可以重点调  fps 和  n_action_steps 来控制流畅度 
      fps : 「观察——ACT推理——输出机器人动作」循环的频率，例如1s执行20次
      chunk_steps:每次ACT推理预测的action次数
      n_action_steps：实际执行的action次数
      n_action_steps/fps即可计算一次ACT推理所需的时间
	
	  重点看：

	  是否能先看向/接近蓝色娃娃
	  是否能对准抓取点
	  夹爪是否太早/太晚闭合
	  抓住后是否能移动到盒子上方
	  放置时是否松开
	  动作是否抖动或漂移

	  如果它能接近但抓不准，补录抓取阶段数据。
	  如果它抓住但找不到盒子，补录不同盒子位置。
	  如果一开始就乱动，先不要继续真机测试，需要检查 action 归一化/动作方向/数据质量。




