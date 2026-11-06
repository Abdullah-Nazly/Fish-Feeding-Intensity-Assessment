"""Method 2 (hand-crafted video features): per-clip motion and GLCM texture features.

Motion features follow the frame-difference feeding index of Liu et al. (2014);
texture features follow the GLCM approach of Zhou et al. (2017).

Output: results/video_features.csv with one row per clip:
    clip_id, label, split, motion_*, glcm_*, feat_time_s

Usage (from the repo root):
    python methods/m2_video_svm/extract_features.py \
        --index data/index.csv --split splits/split.csv \
        --data-root /content/drive/MyDrive/Research_Trends \
        --out results/video_features.csv
    # quick test on 20 clips first:
    python methods/m2_video_svm/extract_features.py --limit 20 --out results/video_features_test.csv
"""

import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

SEED = 42
FRAME_SIZE = (320, 240)          # (width, height) after resizing
FRAME_STEP = 2                   # use every 2nd frame
DIFF_THRESHOLD = 25              # grey-level change counted as "moved"
GLCM_FRAMES = 5                  # frames per clip used for texture
GLCM_LEVELS = 64                 # grey levels after quantisation
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0/45/90/135 degrees

np.random.seed(SEED)


def read_frames(path):
    """Return a list of grayscale, resized frames (every FRAME_STEP-th frame)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open {path}")
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % FRAME_STEP == 0:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(grey, FRAME_SIZE, interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if len(frames) < 2:
        raise ValueError(f"Fewer than 2 frames read from {path}")
    return frames


def motion_features(frames):
    """Share of changed pixels between consecutive frames (Liu et al., 2014)."""
    ratios = []
    for prev, cur in zip(frames[:-1], frames[1:]):
        diff = cv2.absdiff(cur, prev)
        ratios.append(float(np.mean(diff > DIFF_THRESHOLD)))
    ratios = np.array(ratios)
    return {
        "motion_mean": ratios.mean(),
        "motion_std": ratios.std(),
        "motion_max": ratios.max(),
        "motion_median": float(np.median(ratios)),
    }


def glcm_features(frames):
    """GLCM contrast, energy, homogeneity, correlation and entropy (Zhou et al., 2017),
    averaged over GLCM_FRAMES evenly spaced frames and the four angles."""
    picks = np.linspace(0, len(frames) - 1, num=min(GLCM_FRAMES, len(frames))).astype(int)
    rows = []
    for k in picks:
        q = (frames[k].astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
        glcm = graycomatrix(q, distances=[1], angles=GLCM_ANGLES,
                            levels=GLCM_LEVELS, symmetric=True, normed=True)
        feats = {p: graycoprops(glcm, p).mean()
                 for p in ("contrast", "energy", "homogeneity", "correlation")}
        ent = []
        for a in range(len(GLCM_ANGLES)):
            p = glcm[:, :, 0, a]
            p = p[p > 0]
            ent.append(-np.sum(p * np.log2(p)))
        feats["entropy"] = float(np.mean(ent))
        rows.append(feats)
    df = pd.DataFrame(rows)
    out = {f"glcm_{c}_mean": df[c].mean() for c in df.columns}
    out.update({f"glcm_{c}_std": df[c].std(ddof=0) for c in df.columns})
    return out


VIDEO_MARKER = "data/raw/video/"


def resolve(path, data_root):
    """Map a video_path from index.csv to a readable file.

    index.csv was built on a laptop, so its paths look like
    /home/.../data/raw/video/<class>/<folder>/<file>.mp4. With --data-root set,
    everything after data/raw/video/ is joined onto the data root instead
    (for example the mounted Google Drive video folder in Colab)."""
    if not data_root:
        return path
    norm = path.replace("\\", "/")
    if VIDEO_MARKER in norm:
        return os.path.join(data_root, norm.split(VIDEO_MARKER, 1)[1])
    if os.path.isabs(norm):
        return norm
    return os.path.join(data_root, norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--split", default="splits/split.csv")
    ap.add_argument("--data-root", default="",
                    help="folder holding the class subfolders (none/, weak/, middle/, strong/), e.g. the mounted Drive video folder")
    ap.add_argument("--out", default="results/video_features.csv")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N clips (testing)")
    args = ap.parse_args()

    # keep_default_na=False: otherwise pandas reads the class label "None" as missing
    idx = pd.read_csv(args.index, keep_default_na=False)
    if os.path.exists(args.split):
        split = pd.read_csv(args.split, keep_default_na=False)
        keep = [c for c in split.columns if c not in idx.columns or c == "clip_id"]
        idx = idx.merge(split[keep], on="clip_id", how="left")
    if args.limit:
        idx = idx.groupby("label", group_keys=False).head(max(1, args.limit // idx["label"].nunique()))

    rows, failed = [], []
    t_all = time.time()
    for n, r in enumerate(idx.itertuples(index=False), 1):
        path = resolve(r.video_path, args.data_root)
        t0 = time.time()
        try:
            frames = read_frames(path)
            feats = {**motion_features(frames), **glcm_features(frames)}
        except Exception as e:  # keep going; report failures at the end
            failed.append((r.clip_id, str(e)))
            continue
        row = {"clip_id": r.clip_id, "label": r.label}
        if "split" in idx.columns:
            row["split"] = getattr(r, "split")
        row.update(feats)
        row["feat_time_s"] = round(time.time() - t0, 4)
        rows.append(row)
        if n % 100 == 0:
            print(f"{n}/{len(idx)} clips done ({time.time() - t_all:.0f}s)")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.6f")
    print(f"Wrote {len(out)} rows to {args.out}")
    if len(out):
        print(f"Mean feature time per clip: {out['feat_time_s'].mean():.3f}s")
    if failed:
        print(f"{len(failed)} clips failed, e.g.: {failed[:5]}")


if __name__ == "__main__":
    main()
