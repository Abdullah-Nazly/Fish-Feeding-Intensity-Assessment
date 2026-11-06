"""Diagnostic for reflection detection (Danishya, Method 2 step 5).

Prints, for a few clips per class, the filled-edge area per frame under both
Sobel scalings, and how many frames each would flag at ALPHA = 0.014.
Saves one example mask figure for the report.

Usage (from repo root, in Colab):
    python methods/m2_cvfai/check_reflections.py --data-root "$VIDEO_ROOT" --per-class 3
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "m2_video_svm"))
import extract_features as ef  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", default="data/index.csv")
ap.add_argument("--data-root", required=True)
ap.add_argument("--per-class", type=int, default=3)
ap.add_argument("--fig", default="results/m2_cvfai/reflection_example.png")
args = ap.parse_args()

idx = pd.read_csv(args.index, keep_default_na=False)
sample = idx.groupby("label", group_keys=False).head(args.per_class)

summary = []
example = None
for r in sample.itertuples(index=False):
    frames = ef.read_frames(ef.resolve(r.video_path, args.data_root))
    res = {"clip_id": r.clip_id, "label": r.label, "n_frames": len(frames)}
    for norm in ("frame_max", "fixed"):
        ef.SOBEL_NORM = norm
        areas = np.array([ef.reflection_area(f) for f in frames])
        res[f"{norm}_median_area"] = round(float(np.median(areas)), 4)
        res[f"{norm}_flagged"] = int((areas > ef.ALPHA).sum())
        if norm == "frame_max" and example is None:
            example = (r.clip_id, frames[len(frames) // 2])
    summary.append(res)

df = pd.DataFrame(summary)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
print("\nShare of frames flagged:")
for norm in ("frame_max", "fixed"):
    print(f"  {norm:9s}: {df[f'{norm}_flagged'].sum() / df['n_frames'].sum():.1%}")

# Example figure: frame, red channel, filled mask (both scalings)
clip_id, frame = example
fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
ax[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); ax[0].set_title("Frame")
ax[1].imshow(frame[:, :, 2], cmap="gray"); ax[1].set_title("Red channel")
for k, norm in enumerate(("frame_max", "fixed"), start=2):
    ef.SOBEL_NORM = norm
    red = frame[:, :, 2].astype(np.float32) / 255.0
    mag = np.hypot(cv2.Sobel(red, cv2.CV_32F, 1, 0, ksize=5),
                   cv2.Sobel(red, cv2.CV_32F, 0, 1, ksize=5))
    mag = mag / (mag.max() + 1e-8) if norm == "frame_max" else mag / ef.SOBEL_MAX_MAG
    mask = ef.binary_fill_holes(mag > ef.SOBEL_THRESHOLD)
    ax[k].imshow(mask, cmap="gray")
    ax[k].set_title(f"Filled edges ({norm}): {mask.mean():.3f}")
for a in ax:
    a.axis("off")
fig.suptitle(clip_id)
os.makedirs(os.path.dirname(args.fig), exist_ok=True)
fig.tight_layout(); fig.savefig(args.fig, dpi=150)
print(f"\nSaved {args.fig}")
