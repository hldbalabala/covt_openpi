#!/usr/bin/env python3
"""
将 HDF5 格式转换为训练所需的 JSON 格式

输入格式（经过 convert_hdf5.py 处理后的格式）:
- 每个 episode 包含:
  - input (attr): 任务描述
  - output (attr): 包含 <obj> 和 <depth> 的输出
  - images (dataset): 单帧图像 (H, W, 3)
  - img_segs (group): 包含多个对象的分割图像

输出格式:
- JSON 文件，每个条目包含:
  - image: 图像路径或直接保存图像
  - img_segs: 字典 {object_name: seg_image_path 或 numpy array}
  - conversations: 对话格式
"""

import h5py
import json
import numpy as np
import os
import base64
import gc
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import argparse
import pyarrow as pa
import pyarrow.parquet as pq


def save_image_array(image_array, output_path):
    """
    将 numpy array 保存为图像文件
    
    Args:
        image_array: numpy array, shape (H, W, 3), dtype uint8
        output_path: 输出文件路径
    """
    image = Image.fromarray(image_array)
    image.save(output_path)
    return str(output_path)


def convert_hdf5_to_training_format(
    input_hdf5_path,
    output_json_path=None,
    output_parquet_path=None,
    image_output_dir=None,
    save_images=True,
    save_segs=True
):
    """
    将 HDF5 格式转换为训练所需的 JSON 或 Parquet 格式
    
    Args:
        input_hdf5_path: 输入 HDF5 文件路径
        output_json_path: 输出 JSON 文件路径（可选）
        output_parquet_path: 输出 Parquet 文件路径（可选）
        image_output_dir: 图像保存目录（如果为 None，则不保存图像，直接使用 numpy array）
        save_images: 是否保存图像到文件（True）或使用 numpy array（False）
        save_segs: 是否保存分割图像到文件（True）或使用 numpy array（False）
    """
    if output_json_path is None and output_parquet_path is None:
        raise ValueError("必须指定 output_json_path 或 output_parquet_path 之一")
    
    # 创建输出目录
    if output_json_path is not None:
        output_json_path = Path(output_json_path).resolve()
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
    
    if output_parquet_path is not None:
        output_parquet_path = Path(output_parquet_path).resolve()
        output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    
    images_dir = None
    segs_dir = None
    if image_output_dir is not None:
        image_output_dir = Path(image_output_dir).resolve()
        image_output_dir.mkdir(parents=True, exist_ok=True)
        images_dir = image_output_dir / "images"
        segs_dir = image_output_dir / "img_segs"
        if save_images:
            images_dir.mkdir(parents=True, exist_ok=True)
        if save_segs:
            segs_dir.mkdir(parents=True, exist_ok=True)
    
    training_data = []
    
    # 内存清理配置
    CLEANUP_INTERVAL = 10000  # 每处理 N 个 episode 清理一次内存
    PARQUET_BATCH_SIZE = 10000  # 每批写入 Parquet 的数据量（批量写入提高效率）
    
    # Parquet 相关变量
    parquet_writer = None
    parquet_schema = None
    parquet_batch = {
        'input': [],
        'output': [],
        'image': [],
        'img_segs': []
    }
    if output_parquet_path is not None:
        # 定义 Parquet schema
        parquet_schema = pa.schema([
            ('input', pa.string()),
            ('output', pa.string()),
            ('image', pa.binary()),  # 图像数据作为二进制存储
            ('img_segs', pa.string())  # img_segs 作为 JSON 字符串存储
        ])
    
    # 打开 HDF5 文件
    with h5py.File(input_hdf5_path, 'r') as f:
        episode_names = list(f.keys())
        print(f"找到 {len(episode_names)} 个 episodes")
        
        for idx, episode_name in enumerate(tqdm(episode_names, desc="转换 episodes")):
            episode = f[episode_name]
            
            # 读取属性
            input_text = episode.attrs.get('input', '')
            output_text = episode.attrs.get('output', '')
            
            # 处理 bytes 类型
            if isinstance(input_text, bytes):
                input_text = input_text.decode('utf-8')
            if isinstance(output_text, bytes):
                output_text = output_text.decode('utf-8')
            
            # 读取图像
            if 'images' not in episode:
                print(f"警告: episode {episode_name} 没有 images，跳过")
                continue
            
            image_array = episode['images'][:]  # Shape: (H, W, 3)
            
            # 处理图像
            image_data = None
            if save_images and image_output_dir is not None:
                # 保存图像到文件
                image_filename = f"{episode_name}.jpg"
                image_path = images_dir / image_filename
                save_image_array(image_array, image_path)
                # 存储相对路径（相对于 JSON 文件所在目录）
                if output_json_path is not None:
                    try:
                        image_data = str(image_path.relative_to(output_json_path.parent))
                    except ValueError:
                        # 如果无法计算相对路径，使用绝对路径
                        image_data = str(image_path)
                else:
                    image_data = str(image_path)
            else:
                # 对于 Parquet，直接存储 numpy array 的字节
                if output_parquet_path is not None:
                    # 将图像数组序列化为字节（直接存储二进制，Parquet 支持）
                    image_data = image_array.tobytes()
                else:
                    # JSON 格式：转换为列表
                    if not save_images:
                        print(f"警告: 未指定 --image_dir，图像数据将直接存储在 JSON 中（文件会很大）")
                    image_data = image_array.tolist()
            
            # 读取 img_segs
            img_segs_dict = {}
            img_segs_parquet = {}
            if 'img_segs' in episode:
                img_segs_group = episode['img_segs']
                for obj_name in img_segs_group.keys():
                    seg_array = img_segs_group[obj_name][:]  # Shape: (H, W, 3)
                    
                    if save_segs and image_output_dir is not None:
                        # 保存分割图像到文件
                        seg_filename = f"{episode_name}_{obj_name}.jpg"
                        seg_path = segs_dir / seg_filename
                        save_image_array(seg_array, seg_path)
                        # 存储相对路径（相对于 JSON 文件所在目录）
                        if output_json_path is not None:
                            try:
                                seg_data = str(seg_path.relative_to(output_json_path.parent))
                            except ValueError:
                                seg_data = str(seg_path)
                        else:
                            seg_data = str(seg_path)
                        img_segs_dict[obj_name] = seg_data
                        img_segs_parquet[obj_name] = seg_data
                    else:
                        # 对于 Parquet，存储字节；对于 JSON，存储列表
                        if output_parquet_path is not None:
                            # 存储为字典，包含 base64 编码的字节、形状和类型信息
                            # 使用 base64 编码以便 JSON 序列化
                            seg_bytes = seg_array.tobytes()
                            img_segs_parquet[obj_name] = {
                                'bytes': base64.b64encode(seg_bytes).decode('utf-8'),
                                'shape': seg_array.shape,
                                'dtype': str(seg_array.dtype)
                            }
                            img_segs_dict[obj_name] = img_segs_parquet[obj_name]
                            # 立即清理 seg_bytes
                            del seg_bytes
                        else:
                            # JSON 格式：转换为列表
                            img_segs_dict[obj_name] = seg_array.tolist()
                            img_segs_parquet[obj_name] = seg_array.tolist()
                    
                    # 立即清理 seg_array
                    del seg_array
            
            # 创建对话格式（用于 JSON）
            conversations = [
                {
                    "from": "human",
                    "value": input_text
                },
                {
                    "from": "gpt",
                    "value": output_text
                }
            ]
            
            # 为 JSON 格式创建训练数据条目
            if output_json_path is not None:
                data_entry = {
                    "image": image_data,
                    "conversations": conversations
                }
                
                # 如果有分割图像，添加到条目中
                if img_segs_dict:
                    data_entry["img_segs"] = img_segs_dict
                
                training_data.append(data_entry)
            
            # 为 Parquet 格式准备数据（批量写入，避免内存爆炸）
            if output_parquet_path is not None:
                # 准备当前 episode 的数据
                img_segs_json = json.dumps(img_segs_parquet, ensure_ascii=False) if img_segs_parquet else None
                
                # 确保 image_data 是 bytes
                image_bytes = None
                if isinstance(image_data, bytes):
                    image_bytes = image_data
                elif isinstance(image_data, str):
                    # 如果是文件路径，读取文件
                    img_path = Path(image_data)
                    if img_path.exists():
                        with open(img_path, 'rb') as f:
                            image_bytes = f.read()
                    else:
                        image_bytes = b''
                else:
                    # 如果是列表或其他格式，转换为 bytes
                    if isinstance(image_data, list):
                        img_array = np.array(image_data, dtype=np.uint8)
                        image_bytes = img_array.tobytes()
                        del img_array
                    else:
                        image_bytes = b''
                
                # 添加到批次
                parquet_batch['input'].append(input_text)
                parquet_batch['output'].append(output_text)
                parquet_batch['image'].append(image_bytes)
                parquet_batch['img_segs'].append(img_segs_json)
                
                # 立即清理 image_bytes（如果它是新创建的）
                if image_bytes is not None and image_bytes is not image_data:
                    # image_bytes 是新创建的，可以删除
                    # 但注意：已经添加到 batch 中了，所以实际上不能删除
                    # 因为 batch 中保存的是引用
                    pass
                if img_segs_json is not None:
                    # img_segs_json 已经添加到 batch，不能删除
                    pass
                
                # 当批次达到指定大小时，写入 Parquet
                if len(parquet_batch['input']) >= PARQUET_BATCH_SIZE:
                    # 创建 PyArrow Table
                    batch_table = pa.table(parquet_batch, schema=parquet_schema)
                    
                    # 初始化或追加到 Parquet 文件
                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(output_parquet_path, parquet_schema, compression='snappy')
                    
                    parquet_writer.write_table(batch_table)
                    
                    # 清理批次数据
                    del batch_table
                    # 清空批次（但保留列表结构）
                    parquet_batch['input'].clear()
                    parquet_batch['output'].clear()
                    parquet_batch['image'].clear()
                    parquet_batch['img_segs'].clear()
                    gc.collect()
            
            # 清理内存：删除不再使用的大对象
            del image_array
            if 'img_segs_dict' in locals():
                del img_segs_dict
            if 'img_segs_parquet' in locals():
                del img_segs_parquet
            if 'image_data' in locals():
                del image_data
            
            # 定期强制垃圾回收
            if (idx + 1) % CLEANUP_INTERVAL == 0:
                gc.collect()
    
    # 保存为 JSON
    if output_json_path is not None:
        print(f"保存 {len(training_data)} 条数据到 {output_json_path}")
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        print(f"  - JSON 文件: {output_json_path}")
        # 清理 training_data
        del training_data
        gc.collect()
    
    # 关闭 Parquet writer（如果已打开）
    # 注意：需要写入剩余的批次数据
    if parquet_writer is not None:
        # 写入剩余的批次数据
        if len(parquet_batch['input']) > 0:
            batch_table = pa.table(parquet_batch, schema=parquet_schema)
            parquet_writer.write_table(batch_table)
            del batch_table
            # 清理批次
            parquet_batch['input'].clear()
            parquet_batch['output'].clear()
            parquet_batch['image'].clear()
            parquet_batch['img_segs'].clear()
            gc.collect()
        
        parquet_writer.close()
        del parquet_writer
        del parquet_batch
        gc.collect()
        print(f"  - Parquet 文件: {output_parquet_path}")
        print(f"  - 文件大小: {output_parquet_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    print(f"转换完成！")
    if image_output_dir is not None:
        print(f"  - 图像目录: {image_output_dir}")
        if save_images and images_dir is not None:
            print(f"    - 图像数量: {len(list(images_dir.glob('*.jpg')))}")
        if save_segs and segs_dir is not None:
            print(f"    - 分割图像数量: {len(list(segs_dir.glob('*.jpg')))}")


def main():
    """
    主函数
    
    使用方法:
        # 输出为 Parquet 格式（推荐，所有数据在一个文件中）
        python hdf5_to_training_format.py <input_hdf5> --output_parquet <output.parquet>
        
        # 输出为 JSON 格式
        python hdf5_to_training_format.py <input_hdf5> --output_json <output.json> [--image_dir <dir>]
        
        # 同时输出两种格式
        python hdf5_to_training_format.py <input_hdf5> --output_json <output.json> --output_parquet <output.parquet>
    """
    parser = argparse.ArgumentParser(
        description="将 HDF5 格式转换为训练所需的 JSON 或 Parquet 格式"
    )
    parser.add_argument(
        "input_hdf5",
        type=str,
        help="输入 HDF5 文件路径"
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="输出 JSON 文件路径（可选）"
    )
    parser.add_argument(
        "--output_parquet",
        type=str,
        default=None,
        help="输出 Parquet 文件路径（可选，推荐使用，所有数据保存在一个文件中）"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="图像保存目录（如果指定，则保存图像到文件；否则在 Parquet/JSON 中直接存储图像数据）"
    )
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="不保存图像到文件（在 JSON 中直接存储 numpy array，文件会很大）"
    )
    parser.add_argument(
        "--no-save-segs",
        action="store_true",
        help="不保存分割图像到文件（在 JSON 中直接存储 numpy array）"
    )
    
    args = parser.parse_args()
    
    # 检查输入文件
    input_hdf5_path = Path(args.input_hdf5)
    if not input_hdf5_path.exists():
        print(f"错误: 输入文件不存在: {input_hdf5_path}")
        return
    
    # 检查至少指定一个输出格式
    if args.output_json is None and args.output_parquet is None:
        print("错误: 必须指定 --output_json 或 --output_parquet 之一")
        return
    
    # 设置保存选项
    save_images = not args.no_save_images
    save_segs = not args.no_save_segs
    
    # 如果指定了 image_dir，必须保存图像
    if args.image_dir is not None:
        save_images = True
        save_segs = True
    
    # 如果使用 Parquet 且未指定 image_dir，图像数据将直接存储在 Parquet 中
    if args.output_parquet is not None and args.image_dir is None:
        print("提示: 使用 Parquet 格式，图像数据将直接存储在 Parquet 文件中")
        save_images = False
        save_segs = False
    
    print(f"输入文件: {input_hdf5_path}")
    if args.output_json:
        print(f"输出 JSON: {args.output_json}")
    if args.output_parquet:
        print(f"输出 Parquet: {args.output_parquet}")
    if args.image_dir:
        print(f"图像目录: {args.image_dir}")
    print(f"保存图像到文件: {save_images}")
    print(f"保存分割图像到文件: {save_segs}")
    print()
    
    # 执行转换
    convert_hdf5_to_training_format(
        str(input_hdf5_path),
        output_json_path=args.output_json,
        output_parquet_path=args.output_parquet,
        image_output_dir=args.image_dir,
        save_images=save_images,
        save_segs=save_segs
    )


if __name__ == "__main__":
    main()

