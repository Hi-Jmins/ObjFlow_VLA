"""Visualize object flow extraction results.

Generates MP4 videos with:
1. SAM2 mask overlay (per-object colors)
2. Keypoint tracks with history trails
3. Visibility indicators
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

# Distinct colors for objects (BGR for OpenCV)
COLORS = [
    (0, 0, 255),    # red
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
    (255, 255, 0),  # cyan
    (128, 0, 255),  # orange
    (0, 128, 255),  # light orange
]


def visualize_episode(frames_dir: str, flow_path: str, output_path: str,
                      trail_length: int = 10):
    """Create visualization video for one episode."""
    # Load flow data
    data = np.load(flow_path, allow_pickle=True)
    keypoints = data['keypoints']  # (n_obj, K, 2)
    tracks = data['tracks']  # (T, N_points, 2)
    visibilities = data['visibilities']  # (T, N_points)
    n_obj = int(data['n_obj'])
    K = keypoints.shape[1]

    # Load frames
    frame_paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    T = len(frame_paths)

    # Setup video writer
    frame0 = cv2.imread(frame_paths[0])
    H, W = frame0.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, 10, (W, H))

    for t in range(T):
        frame = cv2.imread(frame_paths[t])

        # Draw keypoint tracks with trails
        for obj_id in range(n_obj):
            color = COLORS[obj_id % len(COLORS)]
            for ki in range(K):
                pt_idx = obj_id * K + ki
                x, y = tracks[t, pt_idx]
                visible = visibilities[t, pt_idx] > 0.5

                # Draw trail
                trail_start = max(0, t - trail_length)
                for tt in range(trail_start, t):
                    if visibilities[tt, pt_idx] > 0.5 and visibilities[tt + 1, pt_idx] > 0.5:
                        x1, y1 = tracks[tt, pt_idx]
                        x2, y2 = tracks[tt + 1, pt_idx]
                        alpha = (tt - trail_start + 1) / (t - trail_start + 1)
                        thick = max(1, int(alpha * 2))
                        cv2.line(frame,
                                 (int(x1), int(y1)), (int(x2), int(y2)),
                                 color, thick)

                # Draw current point
                if visible:
                    cv2.circle(frame, (int(x), int(y)), 3, color, -1)
                    cv2.circle(frame, (int(x), int(y)), 4, (255, 255, 255), 1)
                else:
                    cv2.circle(frame, (int(x), int(y)), 3, (128, 128, 128), 1)

        # Add frame info
        cv2.putText(frame, f"Frame {t}/{T}  Objects: {n_obj}",
                     (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(frame)

    writer.release()


def main():
    parser = argparse.ArgumentParser(description="Visualize object flow results")
    parser.add_argument('--flow_dir', type=str, required=True,
                        help='Directory with flow .npz files')
    parser.add_argument('--frames_dir', type=str, required=True,
                        help='Directory with episode JPEG folders')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for visualization videos')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of episodes to visualize')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    flow_files = sorted(glob.glob(os.path.join(args.flow_dir, "episode_*.npz")))
    if args.num_samples > 0:
        # Sample evenly
        indices = np.linspace(0, len(flow_files) - 1, min(args.num_samples, len(flow_files)), dtype=int)
        flow_files = [flow_files[i] for i in indices]

    print(f"Visualizing {len(flow_files)} episodes...")

    for flow_path in tqdm(flow_files):
        ep_name = os.path.splitext(os.path.basename(flow_path))[0]
        frames_dir = os.path.join(args.frames_dir, ep_name)
        output_path = os.path.join(args.output_dir, f"{ep_name}.mp4")

        if not os.path.isdir(frames_dir):
            print(f"  Skipping {ep_name}: frames dir not found")
            continue

        try:
            visualize_episode(frames_dir, flow_path, output_path)
        except Exception as e:
            print(f"  ERROR visualizing {ep_name}: {e}")

    print(f"Done! Videos saved to {args.output_dir}")


if __name__ == '__main__':
    main()
