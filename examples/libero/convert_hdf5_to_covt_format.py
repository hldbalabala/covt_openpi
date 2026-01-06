#!/usr/bin/env python3
"""
将新的回放 HDF5（由 task_runner.py 在 replay_mode 下生成）直接转换为 CoVT 训练所需格式（Parquet）。

参考：
- convert_hdf5.py：input/output 字段设计
- hdf5_to_training_format.py：Parquet 输出格式
- HDF5_FORMAT.md：新回放文件结构说明

输入 HDF5（每个 episode group）：
- attrs:
  - task_description        原始语言描述
  - task_description_new    映射后的动作描述（本脚本中作为 output）
- datasets:
  - images        (T, H, W, 3) uint8
  - img_segs      group，内含若干对象数据集，每个形状为 (T, H, W) uint8 mask

输出 Parquet（每一条样本为一帧），列定义如下：

- input
  - 含义：输入指令文本
  - 来源：episode.attrs["task_description"]
  - dtype：string（标量）

- output
  - 含义：目标输出文本（已映射后的动作描述）
  - 来源：episode.attrs["task_description_new"]
  - dtype：string（标量）

- image
  - 含义：该帧的 RGB 图像
  - 原始数据：episode["images"][t]，dtype=uint8，shape=(H, W, 3)
  - 写入 Parquet：存为 bytes，image_bytes = images[t].tobytes()

- img_segs
  - 含义：该帧所有对象的分割 mask 信息（逐对象 2D mask）
  - 原始数据：对于每个对象 obj_name，有
      seg_array = episode["img_segs"][obj_name][t]，dtype=uint8，shape=(H, W)
  - 写入 Parquet：存为 JSON 字符串，对应字典：

      {
        "<obj_name>": {
          "bytes": "<base64 编码的 mask 字节>",
          "shape": [H, W],
          "dtype": "uint8"
        },
        ...
      }

其中 t 为时间步索引，H/W 为采集时的 resize_size（例如 224 或 256）。
"""

import argparse
import base64
import gc
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm


def save_image_array(image_array, output_path: Path):
    """将 numpy array 保存为图像文件。支持 (H, W, 3) 或 (H, W) mask。"""
    # 若是 mask（单通道），放大到 0/255 以便可视化
    if image_array.ndim == 2:
        arr = image_array
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        # 将 {0,1} 或其他范围映射到 0-255
        if arr.max() <= 1:
            arr = (arr * 255).astype(np.uint8)
        image = Image.fromarray(arr)  # 单通道
    else:
        image = Image.fromarray(image_array.astype(np.uint8))
    image.save(output_path)
    return str(output_path)


def replay_hdf5_to_covt_format(
    input_hdf5_path: str,
    output_parquet_path: str,
):
    """
    将回放 HDF5 转换为 CoVT 训练所需的 Parquet 格式（逐帧样本）。
    
    Args:
        input_hdf5_path: 输入 HDF5 文件路径（replay_success.hdf5）
        output_parquet_path: 输出 Parquet 文件路径
    """
    # 创建输出目录
    output_parquet_path = Path(output_parquet_path).resolve()
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    # 内存与 Parquet 配置
    CLEANUP_INTERVAL = 10000
    PARQUET_BATCH_SIZE = 10000

    parquet_writer = None
    parquet_schema = pa.schema(
        [
            ("input", pa.string()),
            ("output", pa.string()),
            ("image", pa.binary()),
            ("img_segs", pa.string()),
        ]
    )
    parquet_batch = {
        "input": [],
        "output": [],
        "image": [],
        "img_segs": [],
    }

    # 打开 HDF5 文件
    with h5py.File(input_hdf5_path, "r") as f:
        episode_names = list(f.keys())
        print(f"找到 {len(episode_names)} 个 episode groups")

        sample_idx = 0
        for epi_idx, episode_name in enumerate(
            tqdm(episode_names, desc="转换 episodes (逐帧)")
        ):
            episode = f[episode_name]

            # 读取属性：input = task_description, output = task_description_new
            input_text = episode.attrs.get("task_description", "")
            output_text = episode.attrs.get("task_description_new", "")

            if isinstance(input_text, bytes):
                input_text = input_text.decode("utf-8")
            if isinstance(output_text, bytes):
                output_text = output_text.decode("utf-8")

            # 读取整段图像序列
            if "images" not in episode:
                print(f"警告: episode {episode_name} 没有 images，跳过")
                continue
            images = episode["images"][:]  # (T, H, W, 3)
            num_frames = images.shape[0]

            # 读取 per-object masks（注意形状为 (T, H, W)）
            img_segs_group = episode.get("img_segs", None)
            segs_per_object = {}
            if img_segs_group is not None:
                for obj_name in img_segs_group.keys():
                    segs_per_object[obj_name] = img_segs_group[obj_name][:]  # (T, H, W)

            # 为每一帧创建一个样本
            for frame_idx in range(num_frames):
                frame_name = f"{episode_name}_frame{frame_idx}"
                image_array = images[frame_idx]  # (H, W, 3)

                # 处理图像
                # 直接写入 Parquet 使用的字节形式
                image_data = image_array.tobytes()

                # 处理 img_segs（每个对象一个 mask）
                img_segs_dict = {}
                img_segs_parquet = {}
                if segs_per_object:
                    for obj_name, full_seg_array in segs_per_object.items():
                        seg_array = full_seg_array[frame_idx]  # (H, W)
                        # 为 Parquet 准备 mask 字节与元信息
                        seg_bytes = seg_array.tobytes()
                        img_segs_parquet[obj_name] = {
                            "bytes": base64.b64encode(seg_bytes).decode("utf-8"),
                            "shape": seg_array.shape,
                            "dtype": str(seg_array.dtype),
                        }

                # Parquet 条目（批量）
                img_segs_json = (
                    json.dumps(img_segs_parquet, ensure_ascii=False)
                    if img_segs_parquet
                    else None
                )

                # 确保 image_data 为 bytes
                if isinstance(image_data, bytes):
                    image_bytes = image_data
                elif isinstance(image_data, str):
                    img_path = Path(image_data)
                    if img_path.exists():
                        with open(img_path, "rb") as f_img:
                            image_bytes = f_img.read()
                    else:
                        image_bytes = b""
                else:
                    img_array = np.array(image_data, dtype=np.uint8)
                    image_bytes = img_array.tobytes()
                    del img_array

                parquet_batch["input"].append(input_text)
                parquet_batch["output"].append(output_text)
                parquet_batch["image"].append(image_bytes)
                parquet_batch["img_segs"].append(img_segs_json)

                if len(parquet_batch["input"]) >= PARQUET_BATCH_SIZE:
                    batch_table = pa.table(parquet_batch, schema=parquet_schema)
                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(
                            output_parquet_path, parquet_schema, compression="snappy"
                        )
                    parquet_writer.write_table(batch_table)
                    del batch_table
                    parquet_batch["input"].clear()
                    parquet_batch["output"].clear()
                    parquet_batch["image"].clear()
                    parquet_batch["img_segs"].clear()
                    gc.collect()

                sample_idx += 1

            # 清理 episode 级别的大数组
            del images
            del segs_per_object
            if (epi_idx + 1) % CLEANUP_INTERVAL == 0:
                gc.collect()

    # 写 Parquet（包括最后一批）
    if parquet_writer is not None:
        if len(parquet_batch["input"]) > 0:
            batch_table = pa.table(parquet_batch, schema=parquet_schema)
            parquet_writer.write_table(batch_table)
            del batch_table
            parquet_batch["input"].clear()
            parquet_batch["output"].clear()
            parquet_batch["image"].clear()
            parquet_batch["img_segs"].clear()
            gc.collect()

        parquet_writer.close()
        del parquet_writer
        del parquet_batch
        gc.collect()
        print(f"  - Parquet 文件: {output_parquet_path}")
        print(f"  - 文件大小: {output_parquet_path.stat().st_size / 1024 / 1024:.2f} MB")

    print("转换完成！")


def main():
    """
    命令行入口：
        python replay_hdf5_to_covt_format.py <input_hdf5> <output_parquet>
    """
    parser = argparse.ArgumentParser(
        description="将回放 HDF5 转换为 CoVT 训练所需的 Parquet 格式（逐帧样本）"
    )
    parser.add_argument("--input_hdf5", type=str, default="/storages/hld_data/covt_vla/openpi_libero_plus/ckpt/replay_success_merged.hdf5", help="输入 HDF5 文件路径（replay_success.hdf5）")
    parser.add_argument("--output_parquet", type=str, default="/storages/hld_data/covt_vla/openpi_libero_plus/ckpt/replay_success_merged.parquet", help="输出 Parquet 文件路径")

    args = parser.parse_args()

    input_hdf5_path = Path(args.input_hdf5)
    if not input_hdf5_path.exists():
        print(f"错误: 输入文件不存在: {input_hdf5_path}")
        return

    print(f"输入文件: {input_hdf5_path}")
    print(f"输出 Parquet: {args.output_parquet}")
    print()

    replay_hdf5_to_covt_format(
        str(input_hdf5_path),
        output_parquet_path=args.output_parquet,
    )


if __name__ == "__main__":
    main()


