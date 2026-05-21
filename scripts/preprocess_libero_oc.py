"""
OC-ATM Preprocessing: SAM2 object segmentation + object-centric point sampling + CoTracker tracking.

Replaces ATM's uniform grid + random sampling with object-centric sampling within SAM2 masks.
Output format is identical to ATM's preprocess_libero.py (HDF5 with tracks, vis, video, etc.).

Usage:
    cd /root/workspace/ObjFlow_VLA/third_party/ATM
    conda activate flow_extract
    python /root/workspace/ObjFlow_VLA/scripts/preprocess_libero_oc.py \
        --root ./data/libero/ \
        --save ./data/atm_libero_oc/ \
        --suite libero_spatial \
        --sam2_checkpoint /root/workspace/ObjFlow_VLA/checkpoints/sam2.1_hiera_large.pt \
        --sam2_config sam2.1/sam2.1_hiera_l.yaml \
        --gpu 0
"""

import json
import os
import sys
from glob import glob

import click
import h5py
import numpy as np
import torch
from einops import rearrange
from natsort import natsorted
from tqdm import tqdm
from PIL import Image
from easydict import EasyDict
from transformers import AutoTokenizer, AutoModel

# Add ATM to path
ATM_ROOT = os.path.join(os.path.dirname(__file__), '..', 'third_party', 'ATM')
sys.path.insert(0, ATM_ROOT)

from atm.utils.flow_utils import sample_from_mask
from atm.utils.cotracker_utils import Visualizer

# SAM2 imports
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

EXTRA_STATES_KEYS = ['gripper_states', 'joint_states', 'ee_ori', 'ee_pos', 'ee_states']


# ============ Task embeddings ============

def get_task_name_from_file_name(file_name):
    name = file_name.replace('_demo', '')
    if name[0].isupper():
        if "SCENE10" in name:
            language = " ".join(name[name.find("SCENE") + 8:].split("_"))
        else:
            language = " ".join(name[name.find("SCENE") + 7:].split("_"))
    else:
        language = " ".join(name.split("_"))
    return language


def get_task_bert_embs(libero_root_dir):
    """Compute BERT task embeddings. Tries to load from existing ATM data first, falls back to BERT."""
    # Collect all task names
    libero_h5_files = glob(os.path.join(libero_root_dir, "*/*.hdf5"))
    task_name_to_file = {}
    for f in libero_h5_files:
        fname = os.path.basename(f).split('.')[0]
        task_name = get_task_name_from_file_name(fname)
        task_name_to_file[task_name] = fname

    task_names = list(task_name_to_file.keys())

    cache_path = os.path.join(ATM_ROOT, "libero/task_embedding_caches/task_emb_bert_oc.npy")
    cache_names_path = os.path.join(ATM_ROOT, "libero/task_embedding_caches/task_names_oc.json")

    # Try loading cached embeddings
    if os.path.exists(cache_path) and os.path.exists(cache_names_path):
        import json
        with open(cache_names_path, 'r') as f:
            cached_names = json.load(f)
        cached_embs = np.load(cache_path)
        cached_dict = {name: cached_embs[i] for i, name in enumerate(cached_names)}
        # Check if all needed tasks are cached
        if all(tn in cached_dict for tn in task_names):
            print(f"Loaded cached BERT embeddings for {len(task_names)} tasks")
            return {tn: cached_dict[tn] for tn in task_names}

    # Compute with BERT
    print(f"Computing BERT embeddings for {len(task_names)} tasks...")
    bert_cache = os.path.join(ATM_ROOT, "data/bert")
    tz = AutoTokenizer.from_pretrained("bert-base-cased", cache_dir=bert_cache)
    model = AutoModel.from_pretrained("bert-base-cased", cache_dir=bert_cache)
    tokens = tz(
        text=task_names,
        add_special_tokens=True,
        max_length=25,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        task_embs = model(tokens["input_ids"], tokens["attention_mask"])["pooler_output"]

    # Cache
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, task_embs.numpy())
    import json
    with open(cache_names_path, 'w') as f:
        json.dump(task_names, f)

    return {tn: task_embs[i].numpy() for i, tn in enumerate(task_names)}


# ============ OC-ATM: SAM2 segmentation + object-centric sampling ============

def get_object_masks(frame_rgb_hwc, mask_generator, min_area_ratio=0.005, max_area_ratio=0.4, max_objects=8):
    """
    Run SAM2 automatic mask generation on a single frame, filter masks.

    Args:
        frame_rgb_hwc: (H, W, 3) uint8 RGB image
        mask_generator: SAM2AutomaticMaskGenerator
        min_area_ratio: minimum mask area as fraction of image
        max_area_ratio: maximum mask area as fraction of image
        max_objects: maximum number of objects to keep

    Returns:
        masks: list of binary masks [(H, W), ...], sorted by area descending
    """
    H, W = frame_rgb_hwc.shape[:2]
    total_pixels = H * W

    results = mask_generator.generate(frame_rgb_hwc)

    # Filter by area
    filtered = []
    for r in results:
        area_ratio = r['area'] / total_pixels
        if min_area_ratio <= area_ratio <= max_area_ratio:
            filtered.append(r)

    # Sort by area descending, keep top-K
    filtered.sort(key=lambda x: x['area'], reverse=True)
    filtered = filtered[:max_objects]

    if len(filtered) == 0:
        # Fallback: return full image mask (degrades to ATM-like behavior)
        print("  [WARN] No valid masks found, falling back to full-image sampling")
        return [np.ones((H, W), dtype=bool)]

    masks = [r['segmentation'] for r in filtered]
    return masks


def sample_points_from_masks(masks, num_points=1000, H=128, W=128):
    """
    Sample points proportionally within object masks using area-based allocation.

    Args:
        masks: list of binary masks [(H, W), ...]
        num_points: total number of points to sample
        H, W: image dimensions

    Returns:
        points: (num_points, 2) numpy array of (x, y) pixel coordinates
    """
    areas = [mask.sum() for mask in masks]
    total_area = sum(areas)

    if total_area == 0:
        # Fallback
        return sample_from_mask(np.ones((H, W, 1), dtype=np.uint8) * 255, num_samples=num_points)

    # Allocate points per mask, minimum 30 per mask
    min_per_mask = max(30, num_points // (len(masks) * 3))
    points_per_mask = []
    for area in areas:
        n = max(min_per_mask, int(num_points * area / total_area))
        points_per_mask.append(n)

    # Adjust to match total
    current_total = sum(points_per_mask)
    if current_total > num_points:
        # Scale down proportionally
        scale = num_points / current_total
        points_per_mask = [max(min_per_mask, int(n * scale)) for n in points_per_mask]
        # Remove excess from largest
        while sum(points_per_mask) > num_points:
            idx = np.argmax(points_per_mask)
            points_per_mask[idx] -= 1
    elif current_total < num_points:
        # Add to largest mask
        diff = num_points - current_total
        idx = np.argmax(areas)
        points_per_mask[idx] += diff

    all_points = []
    for mask, n_pts in zip(masks, points_per_mask):
        mask_uint8 = (mask.astype(np.uint8) * 255)[:, :, None]
        pts = sample_from_mask(mask_uint8, num_samples=n_pts, replace=True)
        all_points.append(pts)

    all_points = np.concatenate(all_points, axis=0)

    # Ensure exactly num_points
    if len(all_points) > num_points:
        indices = np.random.choice(len(all_points), num_points, replace=False)
        all_points = all_points[indices]
    elif len(all_points) < num_points:
        extra = num_points - len(all_points)
        # Sample extra from the largest mask
        mask_uint8 = (masks[0].astype(np.uint8) * 255)[:, :, None]
        extra_pts = sample_from_mask(mask_uint8, num_samples=extra, replace=True)
        all_points = np.concatenate([all_points, extra_pts], axis=0)

    return all_points[:num_points]


def sample_grid_in_masks(masks, n_grid_per_side=7, H=128, W=128):
    """
    Sample grid-like points within object masks.
    For each mask, create a sub-grid within its bounding box, keep only in-mask points.

    Returns:
        grid_points: (N, 2) numpy array of (x, y) pixel coordinates
    """
    all_grid_points = []

    for mask in masks:
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()

        # Create a small grid within this mask's bounding box
        n_side = max(3, int(np.sqrt(mask.sum()) / 8))  # adaptive grid density
        n_side = min(n_side, n_grid_per_side)

        grid_y = np.linspace(y_min, y_max, n_side).astype(int)
        grid_x = np.linspace(x_min, x_max, n_side).astype(int)
        grid_y, grid_x = np.meshgrid(grid_y, grid_x)
        grid_y = grid_y.flatten()
        grid_x = grid_x.flatten()

        # Keep only points inside the mask
        valid = []
        for gx, gy in zip(grid_x, grid_y):
            gy_c = np.clip(gy, 0, H - 1)
            gx_c = np.clip(gx, 0, W - 1)
            if mask[gy_c, gx_c]:
                valid.append([gx_c, gy_c])  # (x, y) format

        if valid:
            all_grid_points.extend(valid)

    if len(all_grid_points) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    return np.array(all_grid_points, dtype=np.float32)


# ============ CoTracker tracking (same as ATM) ============

def track_and_remove(tracker, video, points, var_threshold=10.):
    B, T, C, H, W = video.shape
    pred_tracks, pred_vis = tracker(video, queries=points, backward_tracking=True)

    var = torch.var(pred_tracks, dim=1)
    var = torch.sum(var, dim=-1)[0]

    idx = torch.where(var > var_threshold)[0]
    if len(idx) == 0:
        # If no high-variance points, keep all (object points should move)
        idx = torch.arange(points.shape[1])

    new_points = points[:, idx].clone()

    rep = points.shape[1] // len(idx) + 1
    new_points = torch.tile(new_points, (1, rep, 1))
    new_points = new_points[:, :points.shape[1]]
    noise = torch.randn_like(new_points[:, :, 1:]) * 0.05 * H
    new_points[:, :, 1:] += noise

    pred_tracks, pred_vis = tracker(video, queries=new_points, backward_tracking=True)
    return pred_tracks, pred_vis


def track_through_video_oc(video, track_model, mask_generator, num_points=1000):
    """
    Object-centric version of track_through_video.
    Replaces uniform grid + random sampling with SAM2 mask-based sampling.

    Args:
        video: (T, C, H, W) numpy array
        track_model: CoTracker model
        mask_generator: SAM2AutomaticMaskGenerator
        num_points: number of random points to sample within masks

    Returns:
        pred_tracks: (1, T, N, 2) tensor
        pred_vis: (1, T, N) tensor
    """
    T, C, H, W = video.shape
    video_tensor = torch.from_numpy(video).cuda().float()

    # Get first frame for SAM2 segmentation
    first_frame = video[0].transpose(1, 2, 0)  # (H, W, C), still uint8-range float
    if first_frame.max() > 1:
        first_frame_uint8 = first_frame.astype(np.uint8)
    else:
        first_frame_uint8 = (first_frame * 255).astype(np.uint8)

    # SAM2 segmentation on first frame
    masks = get_object_masks(first_frame_uint8, mask_generator)

    # Sample points within masks
    oc_random_points = sample_points_from_masks(masks, num_points=num_points, H=H, W=W)
    oc_random_points = torch.from_numpy(oc_random_points).float().cuda()
    oc_random_points = torch.cat([torch.randint_like(oc_random_points[:, :1], 0, T), oc_random_points], dim=-1)

    # Sample grid points within masks
    oc_grid_points = sample_grid_in_masks(masks, n_grid_per_side=7, H=H, W=W)
    if len(oc_grid_points) > 0:
        oc_grid_points = torch.from_numpy(oc_grid_points).float().cuda()
        oc_grid_points = torch.cat([torch.randint_like(oc_grid_points[:, :1], 0, T), oc_grid_points], dim=-1)
    else:
        oc_grid_points = None

    # Track random points (with variance-based re-sampling, threshold lowered for object points)
    pred_tracks, pred_vis = track_and_remove(track_model, video_tensor[None], oc_random_points[None], var_threshold=5.)

    # Track grid points (keep all, no variance filtering)
    if oc_grid_points is not None and len(oc_grid_points) > 0:
        pred_grid_tracks, pred_grid_vis = track_and_remove(
            track_model, video_tensor[None], oc_grid_points[None], var_threshold=0.
        )
        pred_tracks = torch.cat([pred_grid_tracks, pred_tracks], dim=2)
        pred_vis = torch.cat([pred_grid_vis, pred_vis], dim=2)

    return pred_tracks, pred_vis


# ============ Demo processing ============

def collect_states_from_demo_oc(h5_file, image_save_dir, demos_group, demo_k, view_names,
                                 track_model, mask_generator, task_emb, num_points,
                                 visualizer, save_vis=False):
    actions = np.array(demos_group[demo_k]['actions'])
    root_grp = h5_file.create_group("root") if "root" not in h5_file else h5_file["root"]
    if "actions" not in root_grp:
        root_grp.create_dataset("actions", data=actions)

    if "extra_states" not in root_grp:
        extra_states_grp = root_grp.create_group("extra_states")
        for state_key in EXTRA_STATES_KEYS:
            extra_states_grp.create_dataset(state_key, data=np.array(demos_group[demo_k]['obs'][state_key]))

    if "task_emb_bert" not in root_grp:
        root_grp.create_dataset("task_emb_bert", data=task_emb)

    for view in view_names:
        rgb = np.array(demos_group[demo_k]['obs'][f'{view}_rgb'])
        rgb = rgb[:, ::-1, :, :].copy()  # Flip upside-down LIBERO images
        rgb = rearrange(rgb, "t h w c -> t c h w")
        T, C, H, W = rgb.shape

        # OC-ATM: object-centric tracking
        pred_tracks, pred_vis = track_through_video_oc(rgb, track_model, mask_generator, num_points=num_points)

        if save_vis:
            visualizer.visualize(torch.from_numpy(rgb)[None], pred_tracks, pred_vis, filename=f"{demo_k}_{view}")

        # Normalize to [0, 1]
        pred_tracks[:, :, :, 0] /= W
        pred_tracks[:, :, :, 1] /= H

        view_grp = root_grp.create_group(view) if view not in root_grp else root_grp[view]
        if "video" not in view_grp:
            view_grp.create_dataset("video", data=rgb[None].astype(np.uint8))

        if "tracks" in view_grp:
            view_grp.__delitem__("tracks")
        if "vis" in view_grp:
            view_grp.__delitem__("vis")
        view_grp.create_dataset("tracks", data=pred_tracks.cpu().numpy())
        view_grp.create_dataset("vis", data=pred_vis.cpu().numpy())

        save_images(rearrange(rgb, "t c h w -> t h w c"), image_save_dir, view)


def save_images(video, image_dir, view_name):
    os.makedirs(image_dir, exist_ok=True)
    for idx, img in enumerate(video):
        Image.fromarray(img).save(os.path.join(image_dir, f"{view_name}_{idx}.png"))


def inital_save_h5(path, skip_exist):
    if os.path.exists(path):
        with h5py.File(path, 'r') as f:
            if ("agentview" in f["root"]) and ("eye_in_hand" in f["root"]) and skip_exist:
                return None
    f = h5py.File(path, 'w')
    return f


def get_attrs_and_view_names(demo_h5):
    attrs = json.loads(demo_h5.attrs['env_args'])
    views = attrs['env_kwargs']['camera_names']
    views.sort()
    views = [name.replace('robot0_', '') if name.endswith("eye_in_hand") else name for name in views]
    return attrs, views


def generate_data(source_h5_path, target_dir, track_model, mask_generator, task_emb, skip_exist):
    demos = h5py.File(source_h5_path, 'r')['data']
    demo_keys = natsorted(list(demos.keys()))
    attrs, views = get_attrs_and_view_names(demos)

    with open(os.path.join(target_dir, 'env_meta.json'), 'w') as fp:
        json.dump(attrs, fp)

    video_path = os.path.join(target_dir, 'videos')
    os.makedirs(video_path, exist_ok=True)
    visualizer = Visualizer(save_dir=video_path, pad_value=0, fps=24)

    num_points = 1000
    with torch.no_grad():
        for idx in tqdm(range(len(demo_keys)), desc=os.path.basename(target_dir)):
            demo_k = demo_keys[idx]
            save_path = os.path.join(target_dir, f"{demo_k}.hdf5")
            h5_file_handle = inital_save_h5(save_path, skip_exist)
            image_save_dir = os.path.join(target_dir, "images", demo_k)

            if h5_file_handle is None:
                continue

            try:
                collect_states_from_demo_oc(
                    h5_file_handle, image_save_dir, demos, demo_k, views,
                    track_model, mask_generator, task_emb, num_points,
                    visualizer, save_vis=(idx % 10 == 0)
                )
                h5_file_handle.close()
                print(f"  {save_path} completed.")
            except Exception as e:
                print(f"  Exception {e} when processing {save_path}")
                h5_file_handle.close()
                import traceback
                traceback.print_exc()


@click.command()
@click.option("--root", type=str, default="./data/libero/")
@click.option("--save", type=str, default="./data/atm_libero_oc/")
@click.option("--suite", type=str, default="libero_spatial")
@click.option("--skip_exist", type=bool, default=False)
@click.option("--sam2_checkpoint", type=str, default="/root/workspace/ObjFlow_VLA/checkpoints/sam2.1_hiera_large.pt")
@click.option("--sam2_config", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml")
@click.option("--gpu", type=int, default=0)
def main(root, save, suite, skip_exist, sam2_checkpoint, sam2_config, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    suite_dir = os.path.join(root, suite)

    # Setup CoTracker
    cotracker = torch.hub.load(
        os.path.join(os.path.expanduser("~"), ".cache/torch/hub/facebookresearch_co-tracker_main/"),
        "cotracker2", source="local"
    )
    cotracker = cotracker.eval().cuda()

    # Setup SAM2
    sam2_model = build_sam2(
        sam2_config,
        sam2_checkpoint,
        device="cuda",
    )
    mask_generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=32,
        points_per_batch=64,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.92,
        crop_n_layers=0,
        min_mask_region_area=100,
    )
    print(f"SAM2 mask generator initialized on GPU {gpu}")

    # Load task BERT embeddings
    task_bert_embs_dict = get_task_bert_embs(root)

    task_files = sorted(os.listdir(suite_dir))
    print(f"Processing {len(task_files)} tasks from {suite}")

    for source_h5 in task_files:
        if not source_h5.endswith('.hdf5'):
            continue
        source_h5_path = os.path.join(suite_dir, source_h5)
        file_name = source_h5.split('.')[0]
        task_name = get_task_name_from_file_name(file_name)

        print(f"\n=== Task: {task_name} ===")

        save_dir = os.path.join(save, suite, file_name)
        os.makedirs(save_dir, exist_ok=True)
        generate_data(source_h5_path, save_dir, cotracker, mask_generator,
                       task_bert_embs_dict[task_name], skip_exist)

    print(f"\nDone! OC data saved to {save}/{suite}/")


if __name__ == "__main__":
    main()
