"""Task runner for evaluating a single LIBERO task."""
# Set MuJoCo rendering backend to EGL for headless environments
import os
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
root_dir = (project_root / "third_party/LIBERO-plus").resolve()
sys.path.insert(0, str(root_dir))

import collections
import gc
import h5py
import json
import logging
import multiprocessing as mp
import pathlib
from typing import Dict, List

import imageio
import numpy as np
from libero.libero import benchmark
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

from examples.libero.utils import (
    LIBERO_DUMMY_ACTION,
    LIBERO_ENV_RESOLUTION,
    create_safe_filename,
    episode_group_name,
    get_libero_env,
    quat2axisangle,
    save_replay_episode,
    stack_state,
    write_debug_video,
)

# Module-level cache for WebSocket clients per process
# In spawn mode, each worker process has its own module copy, so this is process-local
_websocket_client_cache: Dict[str, _websocket_client_policy.WebsocketClientPolicy] = {}


def get_or_create_websocket_client(host: str, port: int) -> _websocket_client_policy.WebsocketClientPolicy:
    """Get or create a WebSocket client for the current process.
    
    This ensures each worker process only creates one WebSocket connection,
    which is reused across multiple tasks.
    """
    cache_key = f"{host}:{port}"
    if cache_key not in _websocket_client_cache:
        logging.info(f"[Worker {mp.current_process().name}] Creating new WebSocket client for {cache_key}")
        _websocket_client_cache[cache_key] = _websocket_client_policy.WebsocketClientPolicy(host, port)
    return _websocket_client_cache[cache_key]


def run_single_task(
    task_id: int,
    args,
    task_to_category: Dict[int, str],
    task_suite_name: str,
    max_steps: int,
) -> dict:
    """Run evaluation for a single task. Returns per-task statistics."""
    # If multiple GPUs are available, try to distribute workers evenly across them.
    # We rely on CUDA_VISIBLE_DEVICES (e.g. "0,1,2,3") being set by the user.
    # Each SpawnPoolWorker-N process will select a GPU in round‑robin fashion.
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices:
        gpu_ids = [d.strip() for d in visible_devices.split(",") if d.strip()]
        if gpu_ids:
            process_name = mp.current_process().name
            try:
                worker_idx = int(process_name.split("-")[-1]) - 1
            except (ValueError, IndexError):
                worker_idx = 0
            gpu_id = gpu_ids[worker_idx % len(gpu_ids)]
            # Limit this worker to a single GPU
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
            # Also set EGL device hint for MuJoCo / EGL backends if used
            os.environ.setdefault("EGL_DEVICE_ID", gpu_id)
            logging.info(
                f"[Worker {process_name}] Using GPU {gpu_id} from CUDA_VISIBLE_DEVICES={visible_devices}"
            )

    # Load language mapping and action mapping based on task_suite_name
    language_mapping_path = project_root / "tools" / f"{task_suite_name}_language_mapping.json"
    action_mapping_path = project_root / "tools" / f"{task_suite_name}_action_mapping.json"
    
    with open(language_mapping_path, "r") as f:
        language_mapping = json.load(f)
    with open(action_mapping_path, "r") as f:
        action_mapping = json.load(f)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    task = task_suite.get_task(task_id)
    # initial_states = task_suite.get_task_init_states(task_id)

    task_description = task.language
    task_description_new = language_mapping.get(task_description, task_description)
    for key, value in action_mapping.items():
        if key in task_description_new:
            task_description_new = value
            break
    else:
        raise ValueError(f"Action mapping not found for task description: {task_description_new}")
    # task_description_new = action_mapping.get(task_description_new, task_description_new)

    env, _ = get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

    # Data accumulators
    task_episodes, task_successes = 0, 0
    total_episodes = 0
    total_successes = 0
    category_updates = collections.defaultdict(lambda: {'successes': 0, 'total': 0})

    stats_file_path = pathlib.Path(args.video_out_path) / "category_statistics.txt"

    # Initialize HDF5 / replay (per process to avoid sharing)
    # Each worker uses its own HDF5 file when parallel_workers > 1
    h5_file = None
    replay_video_dir = None
    worker_hdf5_path = None
    if args.replay_mode:
        replay_video_dir = pathlib.Path(args.video_out_path) / "replay_videos"
        replay_video_dir.mkdir(parents=True, exist_ok=True)
        
        # Use process-specific HDF5 file when parallel_workers > 1
        if args.parallel_workers > 1:
            # Extract process number from process name (e.g., "SpawnPoolWorker-1" -> "1")
            process_name = mp.current_process().name
            worker_id = process_name.split("-")[-1] if "-" in process_name else "0"
            worker_hdf5_path = pathlib.Path(args.video_out_path) / f"replay_success_worker{worker_id}.hdf5"
        else:
            worker_hdf5_path = pathlib.Path(args.video_out_path) / "replay_success.hdf5"
        
        h5_file = h5py.File(worker_hdf5_path, "a")
        logging.info(f"[Worker {mp.current_process().name}] 重放模式已启用: HDF5文件={worker_hdf5_path}, 视频目录={replay_video_dir}")

    # Reuse WebSocket client per worker process instead of creating a new one per task
    client = get_or_create_websocket_client(args.host, args.port)

    for episode_idx in range(args.num_trials_per_task):
        logging.info(f"[Worker {mp.current_process().name}] Task {task_id}: {task_description}")

        env.reset()
        task_episodes += 1
        total_episodes += 1

        t = 0
        replay_images = []
        done = False
        img = None
        wrist_img = None
        action_plan = collections.deque()
        executed_actions = []

        images: List[np.ndarray] = []
        wrist_images: List[np.ndarray] = []
        img_segs: List[np.ndarray] = []  # List[Dict[str, np.ndarray]]: per-object masks
        seg_with_img: List[np.ndarray] = []  # Agentview RGB after applying segmentation mask
        states: List[np.ndarray] = []
        debug_frames: List[np.ndarray] = []

        while t < max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                if t % 3 == 0:
                    del obs
                    obs = None
                t += 1
                continue

            if obs is None:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)

            agentview = obs["agentview_image"][::-1, ::-1]
            wristview = obs["robot0_eye_in_hand_image"][::-1, ::-1]

            if args.replay_mode and hasattr(env, "get_segmentation_of_interest"):
                agentview_mask = env.get_segmentation_of_interest(obs["agentview_segmentation_instance"])
                agentview_mask = agentview_mask[::-1, ::-1]
                agentview_seg = (agentview * agentview_mask).astype(agentview.dtype)
            else:
                agentview_seg = agentview.copy()

            img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(agentview, args.resize_size, args.resize_size)
            )
            wrist_img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wristview, args.resize_size, args.resize_size)
            )
            del agentview, wristview

            replay_images.append(img.copy())

            if not action_plan:
                element = {
                    "observation/image": img,
                    "observation/wrist_image": wrist_img,
                    "observation/state": np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    ),
                    "prompt": str(task_description_new),
                }
                # print("element['observation/state']: ", element["observation/state"])

                action_chunk = client.infer(element)["actions"]
                assert (
                    len(action_chunk) >= args.replan_steps
                ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                action_plan.extend(action_chunk[: args.replan_steps])
                del element, action_chunk

            action = action_plan.popleft()
            action_list = action.tolist()
            executed_actions.append(action_list)

            obs, reward, done, info = env.step(action_list)

            if args.replay_mode:
                input_obj_list = ["robot", "cabinet", "bowl", "plate", "stove", "cream cheese", "rack", "wine bottle",
                    "alphabet soup", "bbq sauce", "butter", "chocolate pudding", "ketchup", "milk", "orange juice", "salad dressing", "tomato sauce", "basket"]
                agentview_post = obs["agentview_image"][::-1, ::-1]
                wristview_post = obs["robot0_eye_in_hand_image"][::-1, ::-1]
                
                # Always collect both masked RGB (original behavior) and per-object masks
                img_seg_dict = {}

                # Masked RGB using segmentation of interest
                if hasattr(env, "get_segmentation_of_interest"):
                    agentview_mask = env.get_segmentation_of_interest(obs["agentview_segmentation_instance"])
                    agentview_mask = agentview_mask[::-1, ::-1]
                    agentview_seg = (agentview_post * agentview_mask).astype(agentview_post.dtype)
                else:
                    agentview_seg = agentview_post.copy()

                seg_with_img_processed = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(agentview_seg, args.resize_size, args.resize_size)
                )
                seg_with_img.append(seg_with_img_processed)

                # Per-object masks (robot + objects mentioned in task description)
                robot_agentview_seg = env.get_segmentation_input_obj(obs["agentview_segmentation_instance"], "robot")
                robot_agentview_seg = robot_agentview_seg[::-1, ::-1]
                robot_agentview_seg = np.squeeze(robot_agentview_seg)
                robot_mask_uint8 = robot_agentview_seg.astype(np.uint8)
                robot_seg_processed = image_tools.resize_with_pad(robot_mask_uint8, args.resize_size, args.resize_size)
                robot_seg_processed = np.squeeze(robot_seg_processed)
                img_seg_dict["robot"] = robot_seg_processed.astype(np.uint8)

                for obj in input_obj_list:
                    if obj != "robot" and obj in task_description_new:
                        # print("obj: ", obj)
                        obj_agentview_seg = env.get_segmentation_input_obj(obs["agentview_segmentation_instance"], obj)
                        obj_agentview_seg = obj_agentview_seg[::-1, ::-1]
                        obj_agentview_seg = np.squeeze(obj_agentview_seg)
                        obj_mask_uint8 = obj_agentview_seg.astype(np.uint8)
                        obj_seg_processed = image_tools.resize_with_pad(obj_mask_uint8, args.resize_size, args.resize_size)
                        obj_seg_processed = np.squeeze(obj_seg_processed)
                        img_seg_dict[obj] = obj_seg_processed.astype(np.uint8)

                img_segs.append(img_seg_dict)

                img_post = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(agentview_post, args.resize_size, args.resize_size)
                )
                wrist_img_post = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wristview_post, args.resize_size, args.resize_size)
                )
                
                # For debug video, include masked RGB + per-object masks + raw views
                seg_images = []
                seg_images.append(seg_with_img_processed)
                for obj_name in sorted(img_seg_dict.keys()):
                    seg_mask = img_seg_dict[obj_name]  # Already resized, uint8 (0/1)
                    seg_mask_255 = (seg_mask * 255).astype(np.uint8)
                    seg_img = np.repeat(seg_mask_255[..., np.newaxis], 3, axis=-1)
                    seg_images.append(seg_img)
                combined = np.concatenate(seg_images + [img_post, wrist_img_post], axis=1)
                
                state = stack_state(obs)

                images.append(img_post.copy())
                wrist_images.append(wrist_img_post.copy())
                states.append(state.astype(np.float32))
                debug_frames.append(combined)

                del agentview_post, wristview_post
                del agentview_seg

            if done:
                task_successes += 1
                total_successes += 1
                break
            t += 1


        if task_id in task_to_category:
            category = task_to_category[task_id]
            category_updates[category]['total'] += 1
            if done:
                category_updates[category]['successes'] += 1

        # Only write origin_videos when不在 replay_mode 下，避免重复存储
        if not args.replay_mode:
            suffix = "success" if done else "failure"
            safe_filename = create_safe_filename(task_description, task_id, episode_idx, suffix)
            video_path = pathlib.Path(args.video_out_path) / "origin_videos" / safe_filename
            video_path.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(video_path, fps=10) as writer:
                for img_frame in replay_images:
                    if isinstance(img_frame, np.ndarray):
                        writer.append_data(img_frame)
                    else:
                        writer.append_data(np.asarray(img_frame))

        del replay_images
        replay_images = None

        if done and args.replay_mode and h5_file is not None:
            group_name = episode_group_name(h5_file, task_id, episode_idx)
            save_replay_episode(
                h5_file,
                group_name,
                images,
                wrist_images,
                img_segs,
                seg_with_img,
                states,
                [np.asarray(action, dtype=np.float32) for action in executed_actions],
                task_description,
                task_description_new,
                task_id,
                episode_idx,
            )

            safe_name = create_safe_filename(task_description, task_id, episode_idx, "debug")
            video_path = replay_video_dir / safe_name.replace(".mp4", "_concat.mp4")
            write_debug_video(video_path, debug_frames)
            logging.info("[Worker %s] 成功episode数据已保存: HDF5组=%s, 视频=%s", mp.current_process().name, group_name, video_path)
        elif args.replay_mode:
            logging.debug("[Worker %s] Episode失败，丢弃收集的数据: task_id=%s episode=%s", mp.current_process().name, task_id, episode_idx)

        try:
            del obs, img, wrist_img, action_plan
        except NameError:
            pass
        action_plan = None
        obs = None
        img = None
        wrist_img = None

        if args.replay_mode:
            images.clear()
            wrist_images.clear()
            img_segs.clear()
            seg_with_img.clear()
            states.clear()
            debug_frames.clear()

        if total_episodes % 10 == 0:
            gc.collect()

    try:
        if hasattr(env, 'close'):
            env.close()
        elif hasattr(env, 'env') and hasattr(env.env, 'close'):
            env.env.close()
    except Exception as e:
        logging.warning(f"[Worker {mp.current_process().name}] Error closing environment: {e}")

    if h5_file is not None:
        h5_file.close()

    # Return only lightweight stats, including worker HDF5 path for merging
    return {
        "task_id": task_id,
        "task_episodes": task_episodes,
        "task_successes": task_successes,
        "total_episodes": total_episodes,
        "total_successes": total_successes,
        "category_updates": {k: v for k, v in category_updates.items()},
        "worker_hdf5_path": str(worker_hdf5_path) if worker_hdf5_path else None,
    }

