import os
import sys
import time
import argparse
from glob import glob

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser
from scripts.p1_3_analysis_and_bonus import load_raw_with_frames

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "data", "output")


def load_pair():
    npz = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))[0]
    base = os.path.basename(npz).replace(".npz", "")
    frames, _, _ = load_raw_with_frames(npz)
    provided = np.load(os.path.join(PROCESSED_DIR, f"{base}_target.npy"))
    bonus = np.load(os.path.join(PROCESSED_DIR, f"{base}_bonus.npy"))
    bonus = bonus[frames]
    return base, frames, provided.astype(float), bonus.astype(float)


def save_snapshot(vis, provided, bonus, frames, video_frame, out_path):
    print("Waiting for a browser to connect (open http://localhost:8080) ...")
    while not vis.server.get_clients():
        time.sleep(0.5)
    client = list(vis.server.get_clients().values())[0]
    t = int(np.argmin(np.abs(frames - video_frame)))
    vis._update_dual_frame(provided[t], bonus[t])
    client.camera.position = (0.75, 1.1, 3.6)
    client.camera.look_at = (0.75, 0.8, 0.0)
    client.camera.up_direction = (0.0, 1.0, 0.0)
    time.sleep(1.5)
    img = client.get_render(height=720, width=1280)
    from PIL import Image
    Image.fromarray(img).save(out_path)
    print(f"Snapshot saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--snapshot", type=int, default=None, help="video frame to save as PNG")
    args = ap.parse_args()

    base, frames, provided, bonus = load_pair()
    print(f"{base}: {len(frames)} frames  |  left = provided (orange), right = bonus (green)")

    vis = PoseViser(fps=args.fps)
    vis._init_dual_handles(offset=1.5)
    vis.pose_points.visible = False
    vis.pose_lines.visible = False

    if args.snapshot is not None:
        save_snapshot(vis, provided, bonus, frames, args.snapshot,
                      os.path.join(OUT_DIR, f"viser_frame{args.snapshot}.png"))

    vis.play_two_sequences(provided, bonus, offset=1.5)


if __name__ == "__main__":
    main()
