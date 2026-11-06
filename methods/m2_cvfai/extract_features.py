"""Method 2: Computer Vision-based Feeding Activity Index (CVFAI)
Strict reproduction of Liu et al. (2014), Aquacultural Engineering 60, pp. 20-27.

Pipeline per clip:
  1. Read BGR frames (colour preserved for YUV background step).
  2. Background suppression: BGR -> YUV, Sub = V - U - M, clip, histogram-equalise (Eq. 5).
  3. Per consecutive frame pair: ΔI = Σ|Ig(x,y) - If(x,y)|  (Eq. 1, sum not count).
  4. CVFAI_f = OMEGA * ΔI / S_I  (Eq. 3). OMEGA = 1, see constant below.
  5. Reflection-frame detection and interpolation (Section 2.4).
  6. CVFAI = mean(CVFAI_f) over the clip  (Eq. 4).

Output: results/m2_cvfai/cvfai_per_clip.csv
  columns: clip_id, label, split, cvfai_mean, n_frames, n_reflection_frames, feat_time_s

Usage (from repo root):
    python methods/m2_cvfai/extract_features.py \\
        --index data/index.csv --split splits/split.csv \\
        --data-root /content/drive/Shareddrives/<drive-name>/AFFIA3K/video \\
        --out results/m2_cvfai/cvfai_per_clip.csv

    # with calibrated α (run calibrate_alpha.py first):
    python methods/m2_cvfai/extract_features.py \\
        --reflection-mode calibrated \\
        --alpha-json results/m2_cvfai/alpha_calibrated.json

    # quick test on 20 clips:
    python methods/m2_cvfai/extract_features.py --limit 20
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes

# ---------------------------------------------------------------------------
# Named constants — all tunable parameters in one place
# ---------------------------------------------------------------------------

SEED = 42

FRAME_STEP = 1          # use every frame; paper captured at 15 fps and used every frame

FRAME_SIZE = (320, 240) # (width, height) resize applied uniformly to all clips.
                        # Eq. 3 divides ΔI by S_I so the index is resolution-independent.

M = 5                   # background suppression offset: Sub = V - U - M  (Eq. 5, Section 2.3.2).
                        # Paper used m = 5. Re-tune on AFFIA3K only if V-U-M does not
                        # separate fish from background; document any change in the report.

OMEGA = 1               # overlap coefficient (Eq. 2). Paper derives omega from manually
                        # counted visible fish per frame (Section 3.1). AFFIA3K provides no
                        # per-frame fish counts, so OMEGA = 1 is used (no overlap correction).

SOBEL_KSIZE = 5         # 5x5 Sobel kernel for reflection detection (Section 2.4.2).
SOBEL_THRESHOLD = 0.15  # normalised gradient magnitude threshold (Section 2.4.2).
ALPHA = 0.014           # reflection frame if filled-edge area > ALPHA * S_I (Section 3.2).
                        # Paper determined 0.014 experimentally on their tank footage.
SOBEL_NORM = "frame_max"  # how the gradient magnitude is scaled to 0..1 before the threshold:
                          # "frame_max" = divide by each frame's maximum;
                          # "fixed"     = divide by SOBEL_MAX_MAG (same scale for every frame).
                          # Choose with --sobel-norm after checking flag rates; report the choice.
SOBEL_MAX_MAG = 48.0 * np.sqrt(2)  # largest 5x5 Sobel magnitude on a 0..1 image (48 per axis)
REFLECTION_MODE = "calibrated"
                           # "none"       : no reflection correction.
                           # "paper"      : ALPHA test on whole filled-edge area, as published.
                           #                α=0.014 flags 100% of AFFIA3K frames (tank structures).
                           # "static_removed": removes edges present in ≥ STATIC_FRACTION of
                           #                frames before the ALPHA test (diagnostic only).
                           # "calibrated" : paper mode with α re-calibrated per camera session
                           #                (Jan vs June) on train clips only, matching the
                           #                paper's criterion of < 0.5% misclassified frames.
                           #                Requires --alpha-json (from calibrate_alpha.py).
STATIC_FRACTION = 0.5      # pixel counts as fixed scene if it is an edge in >= 50% of the frames

S_I = FRAME_SIZE[0] * FRAME_SIZE[1]   # image size in pixels (denominator in Eq. 3)

VIDEO_MARKER = "data/raw/video/"

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def get_session_type(clip_id):
    """Return 'jan' or 'jun' from the month prefix in the clip_id session field.

    clip_id format: {label}_{month}.{year}({session})-{tank}_{clip_num}
    Month 1 = January sessions, Month 6 = June sessions.
    """
    parts = clip_id.split("_")
    session = "_".join(parts[1:-1])   # e.g. "1.20(1)-4" or "6.18(1)-4"
    month = session.split(".")[0]
    return "jan" if month == "1" else "jun"


# ---------------------------------------------------------------------------
# Frame reading
# ---------------------------------------------------------------------------

def read_frames(path):
    """Return a list of BGR frames (every FRAME_STEP-th frame).

    Frames are kept in colour: the YUV background suppression step (Eq. 5) and
    the red-channel reflection detection (Section 2.4.2) both require colour.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open: {path}")
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % FRAME_STEP == 0:
            frames.append(cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if len(frames) < 2:
        raise ValueError(f"Fewer than 2 usable frames in {path}")
    return frames


# ---------------------------------------------------------------------------
# Background suppression (Section 2.3.2, Eq. 5)
# ---------------------------------------------------------------------------

def background_suppress(frame_bgr):
    """Convert one BGR frame to a background-suppressed intensity image.

    Steps (Liu et al. 2014, Section 2.3.2, Fig. 3):
      1. BGR -> YUV
      2. Sub = V - U - M  (signed arithmetic, clipped to 0..255)
      3. Histogram equalisation on Sub
    Returns a uint8 single-channel image used as input for Eq. 1.
    """
    yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV)
    U = yuv[:, :, 1].astype(np.int16)
    V = yuv[:, :, 2].astype(np.int16)
    sub = np.clip(V - U - M, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(sub)


# ---------------------------------------------------------------------------
# Per-frame CVFAI (Eq. 1 and Eq. 3)
# ---------------------------------------------------------------------------

def cvfai_per_frame(frames):
    """Compute CVFAI_f for every consecutive pair of background-suppressed frames.

    Eq. 1:  ΔI      = Σ|Ig(x,y) - If(x,y)|   (sum of absolute intensity differences,
                                                 NOT a count of binarised pixels)
    Eq. 3:  CVFAI_f = OMEGA * ΔI / S_I

    Returns a list of float CVFAI_f values, one per consecutive frame pair.
    """
    suppressed = [background_suppress(f) for f in frames]
    values = []
    for f, g in zip(suppressed[:-1], suppressed[1:]):
        delta_I = float(cv2.absdiff(g, f).sum())   # Eq. 1 — raw sum, not binarised
        values.append(OMEGA * delta_I / S_I)        # Eq. 3
    return values


# ---------------------------------------------------------------------------
# Reflection-frame detection and interpolation (Section 2.4) — Danishya's task
# ---------------------------------------------------------------------------

def reflection_mask(frame_bgr):
    """Filled red-channel Sobel edge mask (Section 2.4.2).

      1. Red channel (OpenCV is BGR, so index 2), scaled to 0..1.
      2. 5x5 Sobel gradient magnitude in x and y, scaled to 0..1 (see SOBEL_NORM).
      3. Threshold at SOBEL_THRESHOLD and fill enclosed regions.
    """
    red = frame_bgr[:, :, 2].astype(np.float32) / 255.0
    gx = cv2.Sobel(red, cv2.CV_32F, 1, 0, ksize=SOBEL_KSIZE)
    gy = cv2.Sobel(red, cv2.CV_32F, 0, 1, ksize=SOBEL_KSIZE)
    mag = np.hypot(gx, gy)
    if SOBEL_NORM == "frame_max":
        mag = mag / (mag.max() + 1e-8)
    else:  # "fixed": divide by the largest possible 5x5 Sobel magnitude on a 0..1 image
        mag = mag / SOBEL_MAX_MAG
    return binary_fill_holes(mag > SOBEL_THRESHOLD)


def reflection_area(frame_bgr):
    """Filled-edge area as a fraction of the image (paper's quantity, compared with ALPHA)."""
    return float(reflection_mask(frame_bgr).sum()) / S_I


def reflection_areas(frames):
    """Per-frame area used for the ALPHA test, according to REFLECTION_MODE.

    "none"           : no correction (final choice for AFFIA3K): the detector
                       flags tank structures ("paper") or fish bodies
                       ("static_removed") instead of reflections.
    "paper"          : whole filled-edge area (Liu et al., 2014, as published).
    "static_removed" : adaptation for AFFIA3K. Pixels that are edges in at least
                       STATIC_FRACTION of the clip's frames (tank rim, central
                       cylinder, timestamp, cable) are treated as fixed scene and
                       removed; only the remaining, transient edge area is
                       compared with ALPHA.
    """
    if REFLECTION_MODE == "none":
        return np.zeros(len(frames))
    masks = np.stack([reflection_mask(f) for f in frames])
    if REFLECTION_MODE == "static_removed":
        static = masks.mean(axis=0) >= STATIC_FRACTION
        masks = masks & ~static
    return masks.reshape(len(frames), -1).sum(axis=1) / S_I


def detect_reflection_frames(frames):
    """Identify reflection frames via red-channel 5x5 Sobel filter (Section 2.4.2).

    Returns a boolean list of length len(frames), True where the area from
    reflection_areas() exceeds ALPHA of the image.
    """
    return [bool(a > ALPHA) for a in reflection_areas(frames)]


def pair_flags(frame_flags):
    """One flag per consecutive frame pair: CVFAI_f uses frames f and f+1, so the
    value is flagged if either frame is a reflection frame."""
    return [a or b for a, b in zip(frame_flags[:-1], frame_flags[1:])]


def interpolate_reflections(cvfai_values, reflection_flags):
    """Replace CVFAI_f at reflection frames with interpolated values (Section 2.4.1).

    Flagged values are replaced by interpolation over the frame index — they are
    not dropped. If every frame is flagged, the original values are returned as-is.
    """
    values = np.array(cvfai_values, dtype=float)
    flags = np.array(reflection_flags, dtype=bool)
    n_reflection = int(flags.sum())
    if flags.all():
        return values.tolist(), n_reflection
    indices = np.arange(len(values))
    valid = ~flags
    values[flags] = np.interp(indices[flags], indices[valid], values[valid])
    return values.tolist(), n_reflection


# ---------------------------------------------------------------------------
# Path resolver (local or Colab/Drive)
# ---------------------------------------------------------------------------

def resolve(path, data_root):
    """Map a video_path from index.csv to a readable file.

    With --data-root set, everything after data/raw/video/ is joined onto
    data_root (e.g. the mounted Google Shared Drive video folder in Colab).
    """
    if not data_root:
        return path
    norm = path.replace("\\", "/")
    if VIDEO_MARKER in norm:
        return os.path.join(data_root, norm.split(VIDEO_MARKER, 1)[1])
    if os.path.isabs(norm):
        return norm
    return os.path.join(data_root, norm)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index",     default="data/index.csv")
    ap.add_argument("--split",     default="splits/split.csv")
    ap.add_argument("--data-root", default="",
                    help="folder containing class subfolders of video clips")
    ap.add_argument("--out",       default="results/m2_cvfai/cvfai_per_clip.csv")
    ap.add_argument("--limit",     type=int, default=0,
                    help="process only the first N clips (quick testing)")
    ap.add_argument("--sobel-norm", choices=["frame_max", "fixed"], default=SOBEL_NORM,
                    help="scaling of the Sobel magnitude before the 0.15 threshold")
    ap.add_argument("--reflection-mode",
                    choices=["none", "paper", "static_removed", "calibrated"],
                    default=REFLECTION_MODE,
                    help="none = off; paper = as published (α=0.014); "
                         "static_removed = diagnostic only; "
                         "calibrated = paper mode with per-session α from --alpha-json")
    ap.add_argument("--alpha-json", default="results/m2_cvfai/alpha_calibrated.json",
                    help="path to alpha_calibrated.json produced by calibrate_alpha.py "
                         "(required when --reflection-mode calibrated)")
    args = ap.parse_args()
    globals()["SOBEL_NORM"] = args.sobel_norm

    alpha_map = {}
    if args.reflection_mode == "calibrated":
        if not os.path.exists(args.alpha_json):
            raise FileNotFoundError(
                f"--alpha-json not found: {args.alpha_json}. "
                "Run calibrate_alpha.py first."
            )
        with open(args.alpha_json) as f:
            alpha_map = json.load(f)
        globals()["REFLECTION_MODE"] = "paper"   # use paper detector with calibrated α
        globals()["SOBEL_NORM"] = "fixed"        # calibration was done with fixed norm
        print(f"Calibrated α loaded: jan={alpha_map.get('jan')}, jun={alpha_map.get('jun')}")
    else:
        globals()["REFLECTION_MODE"] = args.reflection_mode

    idx = pd.read_csv(args.index, keep_default_na=False)
    if os.path.exists(args.split):
        split = pd.read_csv(args.split, keep_default_na=False)
        keep = [c for c in split.columns if c not in idx.columns or c == "clip_id"]
        idx = idx.merge(split[keep], on="clip_id", how="left")
    if args.limit:
        idx = idx.groupby("label", group_keys=False).head(
            max(1, args.limit // idx["label"].nunique())
        )

    rows, failed = [], []
    t_all = time.time()

    for n, r in enumerate(idx.itertuples(index=False), 1):
        path = resolve(r.video_path, args.data_root)
        t0 = time.time()
        try:
            if alpha_map:
                globals()["ALPHA"] = alpha_map.get(get_session_type(r.clip_id), ALPHA)
            frames = read_frames(path)
            cvfai_f = cvfai_per_frame(frames)
            refl_flags = pair_flags(detect_reflection_frames(frames))  # one flag per pair
            cvfai_f, n_refl = interpolate_reflections(cvfai_f, refl_flags)
            cvfai_mean = float(np.mean(cvfai_f))                # Eq. 4
        except Exception as e:
            failed.append((r.clip_id, str(e)))
            continue

        row = {
            "clip_id":             r.clip_id,
            "label":               r.label,
            "cvfai_mean":          round(cvfai_mean, 6),
            "n_frames":            len(frames),
            "n_reflection_frames": n_refl,
            "feat_time_s":         round(time.time() - t0, 4),
        }
        if "split" in idx.columns:
            row["split"] = getattr(r, "split")
        rows.append(row)

        if n % 100 == 0:
            print(f"{n}/{len(idx)} clips done ({time.time() - t_all:.0f}s elapsed)")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.6f")

    print(f"\nWrote {len(out)} rows to {args.out}")
    if len(out):
        print(f"Mean CVFAI        : {out['cvfai_mean'].mean():.4f}")
        print(f"Mean feature time : {out['feat_time_s'].mean():.3f}s per clip")
    if failed:
        print(f"{len(failed)} clips failed:")
        for clip_id, msg in failed[:5]:
            print(f"  {clip_id}: {msg}")


if __name__ == "__main__":
    main()
