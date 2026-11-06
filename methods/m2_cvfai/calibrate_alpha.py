"""Calibrate per-session reflection α for AFFIA3K (Method 2, Liu et al. 2014).

The paper's α = 0.014 was tuned on an Atlantic salmon tank. AFFIA3K uses a
different camera setup: the tank rim, central cylinder and timestamp are always
present in the edge image, so α = 0.014 flags 100% of frames.

This script reproduces the paper's calibration approach (Section 3.2):
  "α was determined experimentally such that < 0.5% of frames are misclassified"
Applied here: run the detector (fixed normalisation, paper mode) on TRAIN clips
only, group by camera session (January vs June from the clip_id), and set
α = 99.5th percentile of per-frame filled areas. Test clips are never seen.

Output: results/m2_cvfai/alpha_calibrated.json  →  {"jan": <float>, "jun": <float>}

Usage (from repo root):
    python methods/m2_cvfai/calibrate_alpha.py --data-root <video folder>
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import extract_features as ef

PERCENTILE = 99.5   # mirrors paper: accept < 0.5% misclassified frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index",     default="data/index.csv")
    ap.add_argument("--split",     default="splits/split.csv")
    ap.add_argument("--data-root", default="",
                    help="folder containing class subfolders of video clips")
    ap.add_argument("--out",       default="results/m2_cvfai/alpha_calibrated.json")
    args = ap.parse_args()

    # fixed normalisation + paper mode (whole filled-edge area, as published)
    ef.SOBEL_NORM = "fixed"
    ef.REFLECTION_MODE = "paper"

    idx = pd.read_csv(args.index, keep_default_na=False)
    split_df = pd.read_csv(args.split, keep_default_na=False)
    keep = [c for c in split_df.columns if c not in idx.columns or c == "clip_id"]
    idx = idx.merge(split_df[keep], on="clip_id", how="left")
    train = idx[idx["split"] == "train"].reset_index(drop=True)

    print(f"Calibrating on {len(train)} train clips ...")
    areas = {"jan": [], "jun": []}
    failed = []

    for n, r in enumerate(train.itertuples(index=False), 1):
        path = ef.resolve(r.video_path, args.data_root)
        try:
            frames = ef.read_frames(path)
            clip_areas = ef.reflection_areas(frames)
            session_type = ef.get_session_type(r.clip_id)
            areas[session_type].extend(clip_areas.tolist())
        except Exception as e:
            failed.append((r.clip_id, str(e)))
            continue
        if n % 100 == 0:
            print(f"  {n}/{len(train)} done")

    result = {}
    print()
    for session, vals in areas.items():
        if not vals:
            print(f"{session}: no frames collected — skipped")
            continue
        alpha = float(np.percentile(vals, PERCENTILE))
        result[session] = round(alpha, 6)
        print(f"{session}: {len(vals):,} frames | "
              f"median area = {np.median(vals):.4f} | "
              f"99.5th pct (α) = {alpha:.6f}")

    if failed:
        print(f"\n{len(failed)} clips failed (e.g. {failed[:2]})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved calibrated α values → {args.out}")


if __name__ == "__main__":
    main()
