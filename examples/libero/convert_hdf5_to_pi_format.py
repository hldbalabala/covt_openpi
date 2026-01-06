"""
将 `examples/libero/task_runner.py` 在 replay_mode 下生成的回放 HDF5 文件
直接转换为适用于 Pi 训练的 LeRobot 数据集（LeRobotDataset）。

与 `convert_libero_data_to_lerobot_for_pi.py` 保持字段定义一致，输出特征为：

- image
  - 来源：HDF5 group["images"][t]
  - dtype：uint8
  - shape：(image_size, image_size, 3)
- wrist_image
  - 来源：HDF5 group["wrist_images"][t]
  - dtype：uint8
  - shape：(image_size, image_size, 3)
- img_seg
  - 来源：HDF5 group["seg_with_img"][t]（agent 视角 masked RGB）
  - dtype：uint8
  - shape：(image_size, image_size, 3)
- state
  - 来源：HDF5 group["states"][t]
  - dtype：float32
  - shape：(8,) = [eef_pos(3), eef_axis_angle(3), gripper_qpos(2)]
- actions
  - 来源：HDF5 group["actions"][t]
  - dtype：float32
  - shape：(7,)
- task
  - 来源：group.attrs["task_description_new"]
  - dtype：str（标量），在整个 episode 内相同

其中 t 为时间步索引，`image_size` 由 `ConvertReplayToPiArgs.image_size` 指定（应与采集时的 resize_size 一致，默认 224）。

用法示例：
python examples/libero/convert_hdf5_to_pi_format.py \\
    --hdf5-path /storages/hld_data/covt_vla/openpi_libero_plus/data/libero_object/20260103_125015/replay_success.hdf5 \\
    --repo-name libero_object_pi_replay
"""

import dataclasses
import shutil
from pathlib import Path
from typing import Dict, Iterable

import h5py
import tyro
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

HF_LEROBOT_HOME = Path("/storages/hld_data/000hf_download/")

@dataclasses.dataclass
class ConvertReplayToPiArgs:
    # 输入 HDF5 路径（由 task_runner.py 在 replay_mode 下生成）
    hdf5_path: str = "/storages/hld_data/covt_vla/openpi_libero_plus/data/libero_object/20260103_125015/replay_success.hdf5"
    # 输出数据集名称（同时作为 HF Hub repo_id）
    repo_name: str = "libero_object_pi_replay"
    robot_type: str = "panda"
    fps: int = 10
    overwrite_repo: bool = True
    push_to_hub: bool = False
    hub_private: bool = False
    # 用于 features 定义的图像尺寸；应与采集时的 resize_size 保持一致（默认 224）
    image_size: int = 224


def _lerobot_pi_features(image_size: int) -> Dict[str, Dict]:
    """与 convert_libero_data_to_lerobot_for_pi.py 一致的特征定义。"""
    return {
        "image": {
            "dtype": "image",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channel"],
        },
        "wrist_image": {
            "dtype": "image",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channel"],
        },
        # 对应新的 HDF5 中的 seg_with_img（masked RGB）
        "img_seg": {
            "dtype": "image",
            "shape": (image_size, image_size, 3),
            "names": ["height", "width", "channel"],
        },
        "state": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["state"],
        },
        "actions": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["actions"],
        },
    }


def _iter_episode_groups(h5_file: h5py.File) -> Iterable[h5py.Group]:
    """遍历满足必要字段的 episode group。"""
    required = ["images", "wrist_images", "seg_with_img", "states", "actions"]
    for name in sorted(h5_file.keys()):
        group = h5_file[name]
        if not isinstance(group, h5py.Group):
            continue
        if any(key not in group for key in required):
            continue
        yield group


def convert_replay_hdf5_to_pi(args: ConvertReplayToPiArgs) -> None:
    hdf5_path = Path(args.hdf5_path)
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 文件不存在: {hdf5_path}")

    output_path = HF_LEROBOT_HOME / args.repo_name
    if output_path.exists() and args.overwrite_repo:
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_name,
        robot_type=args.robot_type,
        fps=args.fps,
        features=_lerobot_pi_features(args.image_size),
        image_writer_threads=8,
        image_writer_processes=4,
    )

    with h5py.File(hdf5_path, "r") as h5_file:
        for group in _iter_episode_groups(h5_file):
            # 使用映射后的语言描述作为任务字段
            task_desc_new = group.attrs.get("task_description_new", "")

            images = group["images"]
            wrist_images = group["wrist_images"]
            seg_with_img = group["seg_with_img"]
            states = group["states"]
            actions = group["actions"]

            num_steps = len(images)
            # 简单健壮性检查
            if not (
                len(wrist_images) == len(seg_with_img) == len(states) == len(actions) == num_steps
            ):
                raise ValueError(f"Group {group.name} 中各数据集长度不一致")

            for idx in range(num_steps):
                dataset.add_frame(
                    {
                        "image": images[idx],
                        "wrist_image": wrist_images[idx],
                        "img_seg": seg_with_img[idx],
                        "state": states[idx],
                        "actions": actions[idx],
                        "task": task_desc_new,
                    }
                )
            dataset.save_episode()

    if args.push_to_hub:
        dataset.push_to_hub(
            tags=["libero", "panda", "replay", "pi"],
            private=args.hub_private,
            push_videos=False,
            license="apache-2.0",
        )


if __name__ == "__main__":
    convert_replay_hdf5_to_pi(tyro.cli(ConvertReplayToPiArgs))


