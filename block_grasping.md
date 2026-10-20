## 1: 遥操指令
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
      --display_data=false \
      --teleop.gripper_open=0.5 \
      --robot.gripper_binary_control=false \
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

## 2：数据录制（抓取0 2 6）
```
conda activate lerobot2
cd /home/robot/lerobot


uv run --active --no-project python -m lerobot.scripts.lerobot_record \
  --robot.type=ur3_robotiq \
  --robot.robot_ip=192.168.1.10 \
  --robot.use_gripper=true \
  --robot.control_space=position \
  --robot.reference_frame=base \
  --robot.control_action_mode=tcp_delta \
  --robot.recording_action_mode=eef_relative \
  --robot.gripper_binary_control=false \
  --robot.servo_time=0.04 \
  --robot.max_joint_velocity=0.2 \
  --robot.max_joint_acceleration=0.2 \
  --teleop.type=gamepad \
  --teleop.use_gripper=true \
  --teleop.gripper_open=0.5 \
  --dataset.root=/home/robot/lerobot/dataset/ur3_eef_relative_20261016 \
  --dataset.repo_id=local/ur3_eef_relative_20261016 \
  --dataset.single_task="Pick up block 6 and place it in the square area." \
  --dataset.num_episodes=15 \
  --dataset.episode_time_s=120 \
  --dataset.reset_time_s=10 \
  --dataset.fps=25 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=false \
  --play_sounds=false \
  --resume=true



当前代码创建的数据集格式**默认就是 LeRobot v3.0**，不需要额外的格式参数。数据会写入 `/lerobot/dataset/ur3_block_grasping`；`repo_id` 会自动附加本次录制的时间戳。`num_episodes=10` 可改成你需要的条数。

---键盘指令
  Xbox A   提前结束当前条
  Xbox X   重录当前条
  Xbox B   停止整个录制任务


## 3.检查数据集参数：

查看数据集基本信息：
 /tests/check_lerobot_dataset.py 
 cd tests 
 python  check_lerobot_dataset.py


## 4.删除指定的eposides

conda activate lerobot2
cd /home/robot/lerobot

python -m lerobot.scripts.lerobot_edit_dataset \
  --repo_id=local/ur3_eef_relative \
  --root=/home/robot/lerobot/dataset/ur3_eef_relative_20261016 \
  --new_repo_id=local/ur3_eef_relative_backup \
  --new_root=/home/robot/lerobot/dataset/ur3_eef_relative_20261016_backup \
  --operation.type=delete_episodes \
  --operation.episode_indices="[1]"
```
要删多条，例如第 1 条和第 3 条，改为 `--operation.episode_indices="[0,2]"`。**编号从 0 开始**。这条命令保留原数据集，方便你检查清理后的结果；后续训练或录制时，使用新的数据集路径。

 



## 5.检查视频是否正常

python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = "/home/robot/lerobot/dataset/ur3_eef_relative_20261016"
repo_id = "local/ur3_eef_relative_20261016"

ds = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")

print("episodes:", ds.meta.total_episodes)
print("frames:", ds.meta.total_frames)
print("fps:", ds.meta.fps)
print("features:", list(ds.features))

for i in sorted({0, len(ds) // 2, len(ds) - 1}):
    sample = ds[i]
    print(f"\nframe {i}, timestamp={float(sample['timestamp']):.2f}s")
    for camera in ("camera_wrist", "camera_global"):
        img = sample[f"observation.images.{camera}"]
        print(f"  {camera}: shape={tuple(img.shape)}, dtype={img.dtype}")
PY

查看wrist相机vedio：
vlc /home/robot/lerobot/dataset/ur3_eef_relative_20261016/videos/observation.images.camera_wrist/chunk-000/file-000.mp4
查看global相机vedio：
vlc /home/robot/lerobot/dataset/ur3_eef_relative_20261016/videos/observation.images.camera_global/chunk-000/file-000.mp4



6.具体信息
实际检查目录是：

```
~/lerobot/dataset/ur3_eef_relative_20261016
```
### 数据概况

| 项目 | 结果 |
|---|---|
| Episode | **90 条** |
| 任务分布 | block 0、2、6 **各 30 条** |
| 总帧数 | **40,847 帧** |
| 帧率／总时长 | **25 FPS／约 27.23 分钟** |
| State | **17 维** |
| Action | **8 维：相对平移＋相对四元数＋夹爪目标** |
| 相机 | 两路 **640×480** 视频 |

### 已验证

- 全部数值正常，无 NaN/Inf，四元数和旋转表示一致。
- Episode 索引、任务标签、时间戳和视频偏移一致。
- **18 个视频全部完整解码**，无损坏或全黑帧。
- 逐条读取首、中、尾，共 **270 个样本**，全部正常。
- **50 步 action chunk** 和尾部 padding 正常，不会跨入下一条 episode。
- LingBot 映射及内部 **55 维 padding** 正常，保持 `subtract_state: false`。

### 正式训练前

1. 更新服务器的新数据路径和 manifest。
2. 建议按任务分层划分 **81 条训练、9 条验证**。
3. 根据训练集重新计算归一化统计，保持训练和推理的四元数预处理一致。

**本次确认了数据格式和映射兼容性，尚未执行服务器训练，也未逐条评定抓取成功率。**