# make_gif.py
"""
Create GIF animations from saved evaluation frames.
By default, it finds all 'ep*_frames' folders in eval_results/
and generates corresponding .gif files for each.
"""

import os
import imageio.v2 as imageio

def make_gif(frames_dir, out_path, fps=5):
    """Convert PNG frames in frames_dir into a GIF at out_path."""
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    if not frame_files:
        print(f"⚠️ No PNG frames found in {frames_dir}")
        return
    images = [imageio.imread(os.path.join(frames_dir, f)) for f in frame_files]
    imageio.mimsave(out_path, images, fps=fps)
    print(f"✅ GIF saved to {out_path} ({len(images)} frames)")

def make_all_gifs(base_dir="eval_multi_results", fps=5):
    """Automatically make GIFs for all episode folders under base_dir."""
    for folder in sorted(os.listdir(base_dir)):
        if folder.startswith("ep") and folder.endswith("_frames"):
            frames_dir = os.path.join(base_dir, folder)
            out_path = os.path.join(base_dir, folder.replace("_frames", "_traj.gif"))
            make_gif(frames_dir, out_path, fps=fps)

if __name__ == "__main__":
    BASE = "eval_multi_results"
    FPS = 5
    print(f"🎥 Generating GIFs from {BASE}/ ...")
    make_all_gifs(BASE, fps=FPS)
    print("All GIFs done!")
