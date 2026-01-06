"""Script to check and merge HDF5 files from workers 1 to 112."""
import h5py
import logging
import pathlib
from typing import List, Tuple, Dict
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def check_hdf5_file(file_path: pathlib.Path) -> Tuple[bool, List[str]]:
    """Check if an HDF5 file is valid and contains required data.
    
    Args:
        file_path: Path to the HDF5 file
        
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    
    if not file_path.exists():
        return False, [f"File does not exist: {file_path}"]
    
    try:
        with h5py.File(file_path, 'r') as f:
            if len(f.keys()) == 0:
                errors.append(f"File is empty: {file_path}")
                return False, errors
            
            # Check each group (episode)
            for group_name in f.keys():
                group = f[group_name]
                
                # Check required attributes
                required_attrs = ['task_id', 'task_description', 'task_description_new', 'episode_idx']
                for attr in required_attrs:
                    if attr not in group.attrs:
                        errors.append(f"Group {group_name} missing attribute: {attr}")
                
                # Check required datasets
                required_datasets = ['images', 'wrist_images', 'seg_with_img', 'states', 'actions']
                for ds_name in required_datasets:
                    if ds_name not in group:
                        errors.append(f"Group {group_name} missing dataset: {ds_name}")
                
                # Check img_segs (can be either a dataset or a group)
                if 'img_segs' not in group:
                    errors.append(f"Group {group_name} missing img_segs (dataset or group)")
                
                # Validate data consistency if datasets exist
                if 'images' in group and 'wrist_images' in group:
                    images_shape = group['images'].shape
                    wrist_images_shape = group['wrist_images'].shape
                    
                    # Check that number of frames matches
                    if len(images_shape) > 0 and len(wrist_images_shape) > 0:
                        if images_shape[0] != wrist_images_shape[0]:
                            errors.append(
                                f"Group {group_name}: images and wrist_images have different frame counts "
                                f"({images_shape[0]} vs {wrist_images_shape[0]})"
                            )
                    
                    # Check that states and actions match frame count
                    if 'states' in group and len(images_shape) > 0:
                        states_shape = group['states'].shape
                        if states_shape[0] != images_shape[0]:
                            errors.append(
                                f"Group {group_name}: states and images have different frame counts "
                                f"({states_shape[0]} vs {images_shape[0]})"
                            )
                    
                    if 'actions' in group and len(images_shape) > 0:
                        actions_shape = group['actions'].shape
                        # Actions and images should have the same length (each action produces next observation)
                        if actions_shape[0] != images_shape[0]:
                            errors.append(
                                f"Group {group_name}: actions and images have different frame counts "
                                f"({actions_shape[0]} vs {images_shape[0]})"
                            )
                
                # Check img_segs structure
                if 'img_segs' in group:
                    img_segs = group['img_segs']
                    if isinstance(img_segs, h5py.Group):
                        # Per-object masks stored as separate datasets
                        if len(img_segs.keys()) == 0:
                            errors.append(f"Group {group_name}: img_segs group is empty")
                        # Check that at least 'robot' exists
                        if 'robot' not in img_segs:
                            errors.append(f"Group {group_name}: img_segs missing 'robot' dataset")
                    elif isinstance(img_segs, h5py.Dataset):
                        # Single segmentation dataset
                        if len(img_segs.shape) == 0:
                            errors.append(f"Group {group_name}: img_segs dataset is empty")
    
    except Exception as e:
        errors.append(f"Error reading file {file_path}: {str(e)}")
        return False, errors
    
    return len(errors) == 0, errors


def merge_hdf5_files(
    data_path: pathlib.Path,
    worker_ids: List[int],
    output_filename: str = "replay_success_merged.hdf5"
) -> None:
    """Merge HDF5 files from multiple workers.
    
    Args:
        data_path: Directory containing the worker HDF5 files
        worker_ids: List of worker IDs to merge (e.g., [1, 2, ..., 112])
        output_filename: Name of the output merged file
    """
    output_path = data_path / output_filename
    
    # Check all files first
    logging.info(f"Checking {len(worker_ids)} HDF5 files...")
    valid_files = []
    invalid_files = []
    
    for worker_id in worker_ids:
        file_path = data_path / f"replay_success_worker{worker_id}.hdf5"
        is_valid, errors = check_hdf5_file(file_path)
        
        if is_valid:
            valid_files.append((worker_id, file_path))
            logging.info(f"✓ Worker {worker_id}: File is valid")
        else:
            invalid_files.append((worker_id, file_path, errors))
            logging.warning(f"✗ Worker {worker_id}: File has errors:")
            for error in errors:
                logging.warning(f"  - {error}")
    
    if invalid_files:
        logging.warning(f"\nFound {len(invalid_files)} invalid files out of {len(worker_ids)} total files")
        logging.warning("Will continue merging only valid files. Invalid files will be skipped.")
    else:
        logging.info(f"\nAll {len(valid_files)} files are valid!")
    
    if not valid_files:
        logging.error("No valid files to merge!")
        return
    
    # Merge files
    logging.info(f"\nMerging {len(valid_files)} valid files into {output_path}...")
    total_groups = 0
    groups_per_worker = {}
    
    with h5py.File(output_path, "w") as final_h5:
        for worker_id, worker_file_path in valid_files:
            logging.info(f"Processing worker {worker_id}: {worker_file_path.name}")
            
            try:
                worker_groups = 0
                with h5py.File(worker_file_path, "r") as worker_h5:
                    for group_name in worker_h5.keys():
                        # Handle duplicate group names
                        final_group_name = group_name
                        if final_group_name in final_h5:
                            # Group name already exists, create unique name
                            suffix = 1
                            while f"{group_name}_merged{suffix}" in final_h5:
                                suffix += 1
                            final_group_name = f"{group_name}_merged{suffix}"
                            logging.warning(
                                f"  Duplicate group name detected: {group_name} -> {final_group_name}"
                            )
                        
                        # Copy group
                        worker_h5.copy(worker_h5[group_name], final_h5, name=final_group_name)
                        total_groups += 1
                        worker_groups += 1
                        logging.debug(f"  Copied group: {group_name} -> {final_group_name}")
                
                groups_per_worker[worker_id] = worker_groups
                logging.info(f"  Worker {worker_id}: Merged {worker_groups} groups")
            
            except Exception as e:
                logging.error(f"  Error processing worker {worker_id}: {e}")
                continue
    
    logging.info(f"\n✓ Merge completed!")
    logging.info(f"  Total groups (episodes) merged: {total_groups}")
    logging.info(f"  Valid files processed: {len(valid_files)}")
    logging.info(f"  Invalid files skipped: {len(invalid_files)}")
    logging.info(f"  Output file: {output_path}")
    
    # Show summary statistics
    if groups_per_worker:
        avg_groups = sum(groups_per_worker.values()) / len(groups_per_worker)
        logging.info(f"  Average groups per worker: {avg_groups:.1f}")
        logging.info(f"  Min groups: {min(groups_per_worker.values())}, Max groups: {max(groups_per_worker.values())}")
    
    # Verify the merged file
    logging.info(f"\nVerifying merged file...")
    is_valid, errors = check_hdf5_file(output_path)
    if is_valid:
        logging.info("✓ Merged file is valid!")
    else:
        logging.warning("✗ Merged file has some issues:")
        for error in errors[:10]:  # Show first 10 errors
            logging.warning(f"  - {error}")
        if len(errors) > 10:
            logging.warning(f"  ... and {len(errors) - 10} more errors")


if __name__ == "__main__":
    # Configuration
    data_path = pathlib.Path("/storages/hld_data/covt_vla/openpi_libero_plus/data/libero_goal/20251218_054349")
    worker_ids = list(range(1, 113))  # Workers 1 to 112
    
    logging.info(f"Data path: {data_path}")
    logging.info(f"Worker IDs to merge: {worker_ids[0]} to {worker_ids[-1]} (total: {len(worker_ids)})")
    
    merge_hdf5_files(data_path, worker_ids, output_filename="replay_success_merged.hdf5")

