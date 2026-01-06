#!/usr/bin/env python3
"""
数据转换脚本：从原始 HDF5 格式转换为新格式

转换规则：
1. 保存每一帧的 images 和 img_segs
2. task_description 重命名为 input
3. 新增 output：
   - 首先根据 task_description 在 libero_goal_language_mapping.json 中查找转换（没有则不转换）
   - 然后在 libero_goal_action_mapping.json 中找到对应项，作为 output
"""

import h5py
import json
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm


def load_mappings(mapping_dir):
    """加载映射文件"""
    language_mapping_path = os.path.join(mapping_dir, "libero_goal_language_mapping.json")
    action_mapping_path = os.path.join(mapping_dir, "libero_goal_action_mapping.json")
    
    with open(language_mapping_path, 'r', encoding='utf-8') as f:
        language_mapping = json.load(f)
    
    with open(action_mapping_path, 'r', encoding='utf-8') as f:
        action_mapping = json.load(f)
    
    return language_mapping, action_mapping


def get_output(task_description, language_mapping, action_mapping):
    """
    根据 task_description 获取 output
    
    流程：
    1. 在 language_mapping 中查找 task_description，如果找到则使用映射后的值
    2. 在 action_mapping 中查找（使用映射后的值或原始值），作为 output
    3. 如果 task_description 不在 language_mapping 中，则查找 action_mapping 中的键是否是 task_description 的子串
    
    Returns:
        output: 如果找到则返回字符串，否则返回 None
    """
    # 处理 bytes 类型
    if isinstance(task_description, bytes):
        task_description = task_description.decode('utf-8')
    
    # 去除首尾空格
    task_description = task_description.strip()
    
    # 第一步：在 language_mapping 中查找
    if task_description in language_mapping:
        # 如果找到，使用映射后的值在 action_mapping 中查找
        normalized_task = language_mapping[task_description]
        output = action_mapping.get(normalized_task, None)
        return output
    else:
        # 如果不在 language_mapping 中，查找 action_mapping 中的键是否是 task_description 的子串
        for key in action_mapping.keys():
            if key in task_description:
                return action_mapping[key]
        
        # 如果子串匹配也没找到，尝试直接用 task_description 在 action_mapping 中查找
        output = action_mapping.get(task_description, None)
        return output


def convert_hdf5(input_hdf5_path, output_hdf5_path, mapping_dir):
    """
    转换 HDF5 文件
    
    Args:
        input_hdf5_path: 输入 HDF5 文件路径
        output_hdf5_path: 输出 HDF5 文件路径
        mapping_dir: 映射文件所在目录
    """
    # 加载映射
    language_mapping, action_mapping = load_mappings(mapping_dir)
    
    # 打开输入文件
    with h5py.File(input_hdf5_path, 'r') as f_in:
        # 创建输出文件
        with h5py.File(output_hdf5_path, 'w') as f_out:
            # 获取所有 episode 名称
            episode_names = list(f_in.keys())
            print(f"找到 {len(episode_names)} 个 episodes")
            
            # 遍历每个 episode
            for episode_name in tqdm(episode_names, desc="转换 episodes"):
                episode_in = f_in[episode_name]
                
                # 读取属性
                task_description_raw = episode_in.attrs.get('task_description', '')
                if isinstance(task_description_raw, bytes):
                    task_description = task_description_raw.decode('utf-8')
                else:
                    task_description = str(task_description_raw)
                
                task_id = int(episode_in.attrs.get('task_id', -1))
                episode_idx = int(episode_in.attrs.get('episode_idx', -1))
                
                # 获取 output
                output = get_output(task_description, language_mapping, action_mapping)
                
                if output is None:
                    print(f"警告: episode {episode_name} 的 task_description '{task_description}' 在 action_mapping 中未找到对应项，跳过")
                    continue
                
                # 读取图像数据
                if 'images' not in episode_in:
                    print(f"警告: episode {episode_name} 没有 images，跳过")
                    continue
                
                images = episode_in['images'][:]  # Shape: (num_frames, H, W, 3)
                num_frames = images.shape[0]
                
                # 读取 img_segs
                img_segs_dict = {}
                if 'img_segs' in episode_in:
                    img_segs_group = episode_in['img_segs']
                    for obj_name in img_segs_group.keys():
                        img_segs_dict[obj_name] = img_segs_group[obj_name][:]  # Shape: (num_frames, H, W, 3)
                
                # 为每一帧创建数据
                for frame_idx in range(num_frames):
                    # 创建新的 episode 名称（包含帧索引）
                    new_episode_name = f"{episode_name}_frame{frame_idx}"
                    episode_out = f_out.create_group(new_episode_name)
                    
                    # 保存属性
                    episode_out.attrs['task_id'] = task_id
                    episode_out.attrs['episode_idx'] = episode_idx
                    episode_out.attrs['frame_idx'] = frame_idx
                    # task_description 重命名为 input
                    episode_out.attrs['input'] = task_description
                    # 新增 output
                    episode_out.attrs['output'] = output
                    
                    # 保存单帧图像 (H, W, 3)
                    episode_out.create_dataset('images', data=images[frame_idx], compression='gzip', dtype='uint8')
                    
                    # 保存单帧的 img_segs
                    if img_segs_dict:
                        img_segs_group_out = episode_out.create_group('img_segs')
                        for obj_name, img_segs_array in img_segs_dict.items():
                            img_segs_group_out.create_dataset(
                                obj_name, 
                                data=img_segs_array[frame_idx], 
                                compression='gzip', 
                                dtype='uint8'
                            )
    
    print(f"转换完成！输出文件: {output_hdf5_path}")


def main():
    """
    主函数
    
    使用方法:
        python convert_hdf5.py
    
    或者指定输入输出文件:
        python convert_hdf5.py <input_hdf5> <output_hdf5>
    """
    import sys
    
    # 设置路径
    data_dir = Path(__file__).parent
    
    if len(sys.argv) >= 3:
        input_hdf5_path = Path(sys.argv[1])
        output_hdf5_path = Path(sys.argv[2])
        mapping_dir = data_dir
    else:
        input_hdf5_path = data_dir / "replay_success.hdf5"
        output_hdf5_path = data_dir / "replay_success_converted.hdf5"
        mapping_dir = data_dir
    
    # 检查输入文件是否存在
    if not input_hdf5_path.exists():
        print(f"错误: 输入文件不存在: {input_hdf5_path}")
        print(f"使用方法: python {sys.argv[0]} [input_hdf5] [output_hdf5]")
        return
    
    # 检查映射文件是否存在
    language_mapping_path = mapping_dir / "libero_goal_language_mapping.json"
    action_mapping_path = mapping_dir / "libero_goal_action_mapping.json"
    
    if not language_mapping_path.exists():
        print(f"错误: 映射文件不存在: {language_mapping_path}")
        return
    
    if not action_mapping_path.exists():
        print(f"错误: 映射文件不存在: {action_mapping_path}")
        return
    
    print(f"输入文件: {input_hdf5_path}")
    print(f"输出文件: {output_hdf5_path}")
    print(f"映射目录: {mapping_dir}")
    print()
    
    # 执行转换
    convert_hdf5(str(input_hdf5_path), str(output_hdf5_path), str(mapping_dir))


if __name__ == "__main__":
    main()

