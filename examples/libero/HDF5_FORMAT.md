LIBERO 回放 HDF5 文件格式说明（合并后文件）
========================================

本文档描述合并后的回放文件 `replay_success.hdf5` 的结构（包含 masked RGB 与逐对象分割）。

文件位置
--------
- 最终文件：`<video_out_path>/replay_success.hdf5`
- 多进程时，worker 产生的 `replay_success_worker{ID}.hdf5` 会被 `merge_replay_files` 合并后删除，解析时只需关注最终文件。

顶层结构
--------
- 根下包含若干 episode 分组，命名为 `task{task_id}_episode{episode_idx}`，若重名会追加 `_dup{n}`。
- 每个分组有以下属性：
  - `task_id` (int)
  - `task_description` (str)：原始任务语言描述
  - `task_description_new` (str)：映射后的提示（送入策略）
  - `episode_idx` (int)

分组内数据集
-------------
所有数据集使用 gzip 压缩。

### images
- 含义：agent 视角 RGB 帧（动作执行后）。
- dtype：`uint8`
- shape：`(T, H, W, 3)`，其中 `H=W=args.resize_size`（默认 256），`T` 为该 episode 的步数。

### wrist_images
- 含义：手腕摄像头 RGB 帧（动作执行后）。
- dtype：`uint8`
- shape：`(T, H, W, 3)`，与 `images` 的 `H/W/T` 保持一致。

### seg_with_img
- 含义：对 agent 视角 RGB 施加「感兴趣区域」mask 后的图像（原始行为）。
- dtype：`uint8`
- shape：`(T, H, W, 3)`。

### img_segs
- 结构：分组 `img_segs/`，其下每个对象一个数据集（如 `robot`, `cabinet`, `bowl` 等）。
- 含义：逐对象的二值分割掩码。
- dtype：`uint8`（值为 0 或 1）
- shape：`(T, H, W)`。

### states
- 含义：拼接后的机器人状态向量。
- 构成：`[eef_pos(3), eef_axis_angle(3), gripper_qpos]`，`gripper_qpos` 在 LIBERO/robosuite 中为 2 维。
- dtype：`float32`
- shape：`(T, 8)`

### actions
- 含义：策略执行的低维动作，顺序与环境 `step` 接口一致。
- 长度：7（与 `LIBERO_DUMMY_ACTION` 相同，为 6 自由度 + 抓取）。
- dtype：`float32`
- shape：`(T, 7)`

解析示例（PyTorch/H5Py）
------------------------
```python
import h5py, torch

with h5py.File("/path/to/replay_success.hdf5", "r") as f:
    ep = f["task3_episode0"]
    imgs = torch.from_numpy(ep["images"][...])          # (T, H, W, 3), uint8
    wrist = torch.from_numpy(ep["wrist_images"][...])   # (T, H, W, 3), uint8
    seg_rgb = torch.from_numpy(ep["seg_with_img"][...]) # (T, H, W, 3), uint8
    states = torch.from_numpy(ep["states"][...])        # (T, 8), float32
    actions = torch.from_numpy(ep["actions"][...])      # (T, 7), float32
    seg_group = ep["img_segs"]
    robot_mask = torch.from_numpy(seg_group["robot"][...])  # (T, H, W), uint8
```

相关代码位置
-----------
- 写入逻辑：`examples/libero/utils.py::save_replay_episode`
- 调用入口：`examples/libero/task_runner.py` 中的 `run_single_task`（开启 `--replay-mode` 时）

