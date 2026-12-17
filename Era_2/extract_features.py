"""Method 2: Computer Vision-based Feeding Activity Index (CVFAI)
Reproduction of Liu et al. (2014), Aquacultural Engineering 60, pp. 20-27,
on AFFIA3K video. Section and equation numbers refer to the paper.

Pipeline per clip:
  1. Read BGR frames and resample them to the paper's 15 fps (Section 2.2.2).
  2. Background suppression (Eq. 5), set per camera setup by calibrate_liu.py m:
     the paper's Sub = p(V - U) - m, or, on AFFIA3K (grey fish, white tank),
     Sub = p(Y - B) - m with B the clip's static background; clipped, equalised.
  3. Per consecutive frame pair: dI = sum |Ig(x,y) - If(x,y)|  (Eq. 1, sum not count).
  4. Overlap coefficient omega = 2 N_total / (N_f + N_g) (Eq. 2), visible fish
     from projected shoal area (calibrate_liu.py omega-fit). omega = 1 if not calibrated.
  5. CVFAI_f = omega * dI / S_I  (Eq. 3), S_I = pixels in the frame.
  6. Reflection frames (Section 2.4.2) replaced by interpolation (Section 2.4.1);
     alpha set by the paper's rule on hand-labelled frames (calibrate_liu.py alpha-fit).
  7. CVFAI = mean(CVFAI_f) over the clip  (Eq. 4).

Data: all AFFIA3K VIDEO clips (no audio), listed in data/era2_index_video.csv by
build_video_index.py. No train/test split is used: like Liu et al., nothing is
learned, so every clip is processed and checked against its label.

Output: Era_2/results/cvfai_all_video.csv
  columns: clip_id, label, setup, recording, cvfai_mean, native_fps,
           n_frames_used, n_reflection_pairs, omega_mean, feat_time_s

Usage (from repo root):
    python Era_2/extract_features.py                 # all clips, saved calibration
    python Era_2/extract_features.py --limit 20 --out Era_2/results/cvfai_test.csv

"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_fill_holes

# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------

SEED = 42

TARGET_FPS = 15         # paper captured at 15 fps (Section 2.2.2). AFFIA3K is
                        # recorded faster; frames are resampled by timestamp so
                        # each pair is 1/15 s apart, as in the paper. 0 = keep all.

FRAME_SIZE = None       # fixed (w, h) resize if set; the old M2 used (320, 240).
MAX_WIDTH = 1024        # otherwise frames wider than 1024 px are scaled to 1024 px
                        # wide (Liu's frame width, 1024 x 768), keeping the aspect
                        # ratio. Same as calibrate_liu.py. S_I is taken from the frame.

M = 5                   # Eq. 5 offset; paper value for a blue-lined tank.
POLARITY = 1            # +1: Sub = V - U - m (paper); -1: Sub = U - V - m.
                        # Both are overridden per setup by --m-json.

OMEGA_DEFAULT = 1.0     # used when --omega-json is missing (no overlap correction)
MIN_BLOB_FRAC = 0.0005  # blobs smaller than this share of the image are noise
                        # (feed fragments, bubbles) when measuring shoal area

SOBEL_KSIZE = 5         # 5x5 Sobel kernel (Section 2.4.2)
SOBEL_THRESHOLD = 0.15  # gradient threshold (Section 2.4.2)
SOBEL_MAX_MAG = 48.0 * np.sqrt(2)  # largest 5x5 Sobel magnitude on a 0..1 image.
                        # Fixed scale for every frame: dividing by each frame's own
                        # maximum (old "frame_max") makes 0.15 a different edge
                        # strength in every frame.
ALPHA_PAPER = 0.014     # paper value (Section 3.2), kept for reference only

VIDEO_MARKER = "data/raw/video/"

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Clip metadata
# ---------------------------------------------------------------------------

def get_session_type(clip_id):
    """'jan' or 'jun' camera setup from the clip_id.

    clip_id format: {label}_{month}.{day}({sitting})-{code}_{clip_number},
    e.g. strong_6.18(1)-1_12. The January and June recordings used different
    camera set-ups, so m, alpha and omega are calibrated per setup.
    """
    month = clip_id.split("_")[1].split(".")[0]
    return "jan" if month == "1" else "jun"


def get_recording(clip_id):
    """Recording a clip was cut from (date, sitting, code). Each AFFIA3K
    recording carries one label; it is the unit closest to one Liu recording."""
    return clip_id.split("_")[1]


def load_json(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Frame reading (Section 2.2.2)
# ---------------------------------------------------------------------------

def read_frames(path):
    """Return (BGR frames resampled to TARGET_FPS, native fps).

    Colour is kept: Eq. 5 needs U and V, reflection detection needs red.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open: {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if FRAME_SIZE:
            frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
        elif MAX_WIDTH and frame.shape[1] > MAX_WIDTH:
            h = round(frame.shape[0] * MAX_WIDTH / frame.shape[1])
            frame = cv2.resize(frame, (MAX_WIDTH, h), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()

    if TARGET_FPS and native_fps > TARGET_FPS:
        times = np.arange(0, len(frames) / native_fps, 1.0 / TARGET_FPS)
        keep = np.unique(np.clip(np.round(times * native_fps).astype(int),
                                 0, len(frames) - 1))
        frames = [frames[i] for i in keep]
    if len(frames) < 2:
        raise ValueError(f"Fewer than 2 usable frames in {path}")
    return frames, float(native_fps)


# ---------------------------------------------------------------------------
# Background suppression (Section 2.3.2, Eq. 5)
# ---------------------------------------------------------------------------

def background_suppress(frame_bgr, m=M, polarity=POLARITY):
    """Paper Eq. 5: Sub = polarity * (V - U) - m, clipped, histogram-equalised.

    In the paper the tank was lined with blue wallpaper, so V - U - 5 made the
    background zero and left the fish bright (Fig. 3).
    """
    yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV)
    d = yuv[:, :, 2].astype(np.int16) - yuv[:, :, 1].astype(np.int16)
    sub = np.clip(polarity * d - m, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(sub)


def suppress_clip(frames, cfg=None):
    """Background suppression of all frames of a clip, as set by --m-json.

    channel "vu"   : the paper's Eq. 5 on each frame.
    channel "y_bg" : ADAPTATION for AFFIA3K (white tank, dark grey fish, so
                     V - U has almost no fish signal). Brightness minus the
                     clip's static background B (per-pixel median over the
                     clip): Sub = polarity * (Y - B) - m, clipped, equalised.
                     polarity = -1 makes fish darker than the floor bright;
                     m removes background noise so the floor goes to zero.
    calibrate_liu.py m picks the channel that separates fish from background best.
    """
    cfg = cfg or {}
    m, pol = cfg.get("m", M), cfg.get("polarity", POLARITY)
    if cfg.get("channel", "vu") == "vu":
        return [background_suppress(f, m, pol) for f in frames]
    y = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.int16)
    bg = np.median(y, 0).astype(np.int16)
    return [cv2.equalizeHist(np.clip(pol * (yi - bg) - m, 0, 255).astype(np.uint8))
            for yi in y]


# ---------------------------------------------------------------------------
# Overlap coefficient (Section 2.3.1 and 3.1, Eq. 2)
# ---------------------------------------------------------------------------

def shoal_area(sub_img):
    """Projected shoal area as a share of the image: Otsu threshold, opening,
    hole filling, small blobs removed (Fig. 3(I))."""
    _, binary = cv2.threshold(sub_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    filled = binary_fill_holes(binary > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_BLOB_FRAC * filled.size
    return float(keep[labels].sum()) / filled.size


def omega_values(subs, fit, n_total):
    """Eq. 2 per frame pair. Visible fish N = a * area + b (Fig. 6), clipped to
    1..N_total. Returns a list of len(subs) - 1 values."""
    if not fit or not n_total:
        return [OMEGA_DEFAULT] * (len(subs) - 1)
    n = [float(np.clip(fit["a"] * shoal_area(s) + fit["b"], 1, n_total)) for s in subs]
    return [2.0 * n_total / (nf + ng) for nf, ng in zip(n[:-1], n[1:])]


# ---------------------------------------------------------------------------
# Per-frame CVFAI (Eq. 1 and Eq. 3)
# ---------------------------------------------------------------------------

def cvfai_per_frame(subs, omegas):
    """Eq. 1: dI = sum |Ig - If| (raw sum, not binarised).
    Eq. 3: CVFAI_f = omega * dI / S_I, with S_I = pixels in the frame."""
    s_i = subs[0].size
    return [w * float(cv2.absdiff(g, f).sum()) / s_i
            for f, g, w in zip(subs[:-1], subs[1:], omegas)]


# ---------------------------------------------------------------------------
# Reflection frames (Section 2.4)
# ---------------------------------------------------------------------------

def reflection_area(frame_bgr):
    """Filled area of strong red-channel edges, as a share of the image.

    Red channel scaled to 0..1, 5x5 Sobel magnitude on a fixed scale,
    threshold 0.15, enclosed regions filled (Section 2.4.2).
    """
    red = frame_bgr[:, :, 2].astype(np.float32) / 255.0
    gx = cv2.Sobel(red, cv2.CV_32F, 1, 0, ksize=SOBEL_KSIZE)
    gy = cv2.Sobel(red, cv2.CV_32F, 0, 1, ksize=SOBEL_KSIZE)
    mag = np.hypot(gx, gy) / SOBEL_MAX_MAG
    return float(binary_fill_holes(mag > SOBEL_THRESHOLD).mean())


def pair_flags(frame_flags):
    """CVFAI_f uses frames f and f+1, so a pair is flagged if either frame is."""
    return [a or b for a, b in zip(frame_flags[:-1], frame_flags[1:])]


def interpolate_reflections(values, flags):
    """Replace flagged CVFAI_f by interpolation over the frame index (Section 2.4.1).

    The paper used a rational cubic spline for monotonic data (Sarfraz, 2000);
    a shape-preserving cubic (PCHIP) is used here, which likewise does not
    overshoot. Linear fallback with < 2 valid points; unchanged if all flagged.
    """
    v = np.asarray(values, float)
    f = np.asarray(flags, bool)
    if not f.any() or f.all():
        return v.tolist(), int(f.sum())
    x, ok = np.arange(len(v)), ~f
    if ok.sum() >= 2:
        v[f] = PchipInterpolator(x[ok], v[ok])(x[f])
    else:
        v[f] = v[ok][0]
    return v.tolist(), int(f.sum())


# ---------------------------------------------------------------------------
# Path resolver (local or Colab/Drive)
# ---------------------------------------------------------------------------

def resolve(path, data_root):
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
    global TARGET_FPS, FRAME_SIZE, MAX_WIDTH
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/era2_index_video.csv")
    ap.add_argument("--split", default="none",
                    help="none (default, Liu-style: no split) or a split CSV for the team comparison")
    ap.add_argument("--data-root", default="", help="AFFIA3K video folder")
    ap.add_argument("--out", default="Era_2/results/cvfai_all_video.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target-fps", type=float, default=TARGET_FPS)
    ap.add_argument("--frame-size", default="", help="WxH fixed resize (default: none)")
    ap.add_argument("--max-width", type=int, default=MAX_WIDTH,
                    help="scale wider frames to this width; must match calibration (1024)")
    ap.add_argument("--m-json", default="Era_2/results/m_calibrated.json")
    ap.add_argument("--alpha-json", default="Era_2/results/alpha_liu.json",
                    help="per-setup alpha from calibrate_liu.py alpha-fit; "
                         "missing file or setup = no reflection correction")
    ap.add_argument("--omega-json", default="Era_2/results/omega_calibrated.json")
    ap.add_argument("--save-every", type=int, default=100,
                    help="write the output CSV every N clips, so a disconnect loses little")
    ap.add_argument("--no-resume", action="store_true",
                    help="start from scratch even if --out already has rows")
    args = ap.parse_args()

    TARGET_FPS = args.target_fps
    MAX_WIDTH = args.max_width
    FRAME_SIZE = None if args.frame_size in ("", "native") else tuple(
        int(v) for v in args.frame_size.lower().split("x"))
    m_cfg, alpha_cfg, omega_cfg = (load_json(args.m_json), load_json(args.alpha_json),
                                   load_json(args.omega_json))
    print("background  :", m_cfg or f"paper (V-U-{M})")
    print("alpha       :", alpha_cfg or "none (no reflection correction)")
    print("omega       :", f"N_total={omega_cfg['n_total']}" if omega_cfg.get("n_total")
          else "omega = 1")

    idx = pd.read_csv(args.index, keep_default_na=False)
    if args.split not in ("", "none") and os.path.exists(args.split):
        split = pd.read_csv(args.split, keep_default_na=False)
        keep = [c for c in split.columns if c not in idx.columns or c == "clip_id"]
        idx = idx.merge(split[keep], on="clip_id", how="left")
    if args.limit:
        idx = idx.groupby("label", group_keys=False).head(
            max(1, args.limit // idx["label"].nunique()))

    rows, failed, t_all = [], [], time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if os.path.exists(args.out) and not args.no_resume:
        done = pd.read_csv(args.out, keep_default_na=False)
        rows = done.to_dict("records")
        idx = idx[~idx.clip_id.isin(set(done.clip_id))]
        print(f"Resuming: {len(done)} clips already in {args.out}, {len(idx)} to go")

    def save():
        pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.6f")

    for n, r in enumerate(idx.itertuples(index=False), 1):
        setup = get_session_type(r.clip_id)
        t0 = time.time()
        try:
            frames, fps = read_frames(resolve(r.video_path, args.data_root))
            subs = suppress_clip(frames, m_cfg.get(setup))                 # Eq. 5
            omegas = omega_values(subs, omega_cfg.get(setup), omega_cfg.get("n_total"))
            cvfai_f = cvfai_per_frame(subs, omegas)                        # Eq. 1-3
            alpha = alpha_cfg.get(setup)
            if alpha is not None:                                          # Section 2.4
                flags = pair_flags([reflection_area(f) > alpha for f in frames])
                cvfai_f, n_refl = interpolate_reflections(cvfai_f, flags)
            else:
                n_refl = 0
            cvfai_mean = float(np.mean(cvfai_f))                           # Eq. 4
        except Exception as e:                                             # noqa: BLE001
            failed.append((r.clip_id, str(e)))
            continue

        row = {"clip_id": r.clip_id, "label": r.label, "setup": setup,
               "recording": get_recording(r.clip_id), "cvfai_mean": round(cvfai_mean, 6),
               "native_fps": round(fps, 2), "n_frames_used": len(frames),
               "n_reflection_pairs": n_refl, "omega_mean": round(float(np.mean(omegas)), 4),
               "feat_time_s": round(time.time() - t0, 4)}
        if "split" in idx.columns:
            row["split"] = r.split
        rows.append(row)
        if n % 20 == 0 or n == len(idx):
            print(f"{n}/{len(idx)} clips done ({time.time() - t_all:.0f}s elapsed)", flush=True)
        if args.save_every and n % args.save_every == 0:
            save()

    save()
    out = pd.DataFrame(rows)
    print(f"\nWrote {len(out)} rows to {args.out}")
    if len(out):
        print(out.groupby("native_fps").size().rename("clips per native fps").to_string())
        print(f"Mean feature time : {out['feat_time_s'].mean():.3f}s per clip")
    if failed:
        print(f"{len(failed)} clips failed, e.g.:")
        for clip_id, msg in failed[:5]:
            print(f"  {clip_id}: {msg}")


if __name__ == "__main__":
    main()
