"""Diagnostic for reflection detection (Danishya, Method 2 step 5).

For a few clips per class, prints the share of frames flagged at ALPHA = 0.014
for each combination of reflection mode ("paper", "static_removed") and Sobel
scaling ("frame_max", "fixed"). Saves one example figure for the report.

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

SETTINGS = [(m, n) for m in ("paper", "static_removed") for n in ("frame_max", "fixed")]


def set_mode(mode, norm):
    ef.REFLECTION_MODE, ef.SOBEL_NORM = mode, norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--fig", default="results/m2_cvfai/reflection_example.png")
    args = ap.parse_args()

    idx = pd.read_csv(args.index, keep_default_na=False)
    sample = idx.groupby("label", group_keys=False).head(args.per_class)

    rows, example = [], None
    for r in sample.itertuples(index=False):
        frames = ef.read_frames(ef.resolve(r.video_path, args.data_root))
        row = {"clip_id": r.clip_id, "label": r.label, "n_frames": len(frames)}
        for mode, norm in SETTINGS:
            set_mode(mode, norm)
            areas = ef.reflection_areas(frames)
            key = f"{mode}/{norm}"
            row[f"{key} med_area"] = round(float(np.median(areas)), 4)
            row[f"{key} flagged"] = int((areas > ef.ALPHA).sum())
        rows.append(row)
        if example is None:
            example = (r.clip_id, frames)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(df.to_string(index=False))
    print("\nShare of frames flagged (ALPHA = %.3f):" % ef.ALPHA)
    for mode, norm in SETTINGS:
        share = df[f"{mode}/{norm} flagged"].sum() / df["n_frames"].sum()
        print(f"  {mode:15s} {norm:9s}: {share:6.1%}")
    print("\nPer class, static_removed/fixed:")
    print(df.groupby("label")["static_removed/fixed flagged"].sum().to_string())

    # Figure: frame | paper mask (fixed) | static mask | remaining transient edges
    clip_id, frames = example
    mid = frames[len(frames) // 2]
    set_mode("paper", "fixed")
    masks = np.stack([ef.reflection_mask(f) for f in frames])
    static = masks.mean(axis=0) >= ef.STATIC_FRACTION
    transient = masks[len(frames) // 2] & ~static
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    ax[0].imshow(cv2.cvtColor(mid, cv2.COLOR_BGR2RGB)); ax[0].set_title("Frame")
    ax[1].imshow(masks[len(frames) // 2], cmap="gray")
    ax[1].set_title(f"Filled edges (paper): {masks[len(frames) // 2].mean():.3f}")
    ax[2].imshow(static, cmap="gray"); ax[2].set_title("Static edges (removed)")
    ax[3].imshow(transient, cmap="gray")
    ax[3].set_title(f"Transient edges: {transient.mean():.3f}")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{clip_id}  (ALPHA = {ef.ALPHA})")
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig.tight_layout(); fig.savefig(args.fig, dpi=150)
    print(f"\nSaved {args.fig}")


if __name__ == "__main__":
    main()
