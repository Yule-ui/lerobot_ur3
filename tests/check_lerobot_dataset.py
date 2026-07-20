from lerobot.datasets import LeRobotDataset
import pandas as pd
import os
#用于测试数据集的参数正否正确

# LeRobot 数据集路径
DATASET_ROOT = "/home/robot/lerobot/dataset/table_pick_place_test2"

# 本地数据集名称，可以保持和 LeRobot 格式一致
REPO_ID = "local/table_pick_place"


def check_dataset_info():
    """
    加载 LeRobotDataset，并打印数据集基本信息：
    - fps
    - episode 数量
    - frame 数量
    - 数据字段(features)
    """

    print("=" * 50)
    print("1. 加载 LeRobotDataset")
    print("=" * 50)

    dataset = LeRobotDataset(
        repo_id=REPO_ID,
        root=DATASET_ROOT,
    )

    # 数据采集频率，例如 25Hz
    print("fps:", dataset.fps)

    # episode数量，一个episode通常代表一次完整任务
    print("num episodes:", dataset.num_episodes)

    # 总帧数
    print("num frames:", dataset.num_frames)

    print("\nFeatures:")
    # 查看数据集中保存的数据类型
    # 例如：
    # observation.state  机械臂状态
    # observation.images  相机图像
    # action             机器人动作
    for key, value in dataset.features.items():
        print(" ", key, value)

    return dataset


def check_sample(dataset):
    """
    查看单个时间帧的数据结构

    dataset[0] 表示读取第0帧数据，
    包含该时刻：
    - 机器人状态
    - 相机图像
    - action等信息
    """

    print("\n" + "=" * 50)
    print("2. 查看单帧数据")
    print("=" * 50)

    sample = dataset[0]

    print("sample keys:")
    print(sample.keys())

    print("\nSample content:")

    for key, value in sample.items():

        # numpy数组、torch tensor等都有shape属性
        # 用于查看尺寸，例如：
        # action: (7,)
        # observation.state: (13,)
        if hasattr(value, "shape"):
            print(
                f"{key}: shape={value.shape}, dtype={value.dtype}"
            )

        else:
            print(
                f"{key}: {value}"
            )


def check_episode_parquet():
    """
    读取 LeRobot 保存的 episode 元数据文件

    parquet 文件记录：
    - episode编号
    - episode长度
    - task信息
    - 数据索引等
    """

    print("\n" + "=" * 50)
    print("3. 查看episode元数据")
    print("=" * 50)

    parquet_path = os.path.join(
        DATASET_ROOT,
        "meta/episodes/chunk-000/file-000.parquet"
    )

    print("parquet路径:")
    print(parquet_path)

    # 检查文件是否存在
    if not os.path.exists(parquet_path):
        print("错误：没有找到 parquet 文件")
        return

    # 使用pandas读取parquet表格
    episodes = pd.read_parquet(parquet_path)

    print("\nDataFrame信息:")
    print(episodes.info())

    print("\n前几行数据:")
    print(episodes.head())


def main():

    # 1. 检查数据集整体信息
    dataset = check_dataset_info()

    # 2. 检查单帧数据格式
    check_sample(dataset)

    # 3. 检查episode元数据
    check_episode_parquet()

    print("\n数据集检查完成")


if __name__ == "__main__":
    main()