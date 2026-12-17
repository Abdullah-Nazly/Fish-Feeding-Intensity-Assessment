"""Shared functions for the Liu et al. (2014) CVFAI reproduction on AFFIA3K.

Liu, Z., Li, X., Fan, L., Lu, H., Liu, L. and Liu, Y. (2014) Measuring feeding
activity of fish in RAS using computer vision. Aquacultural Engineering 60, 20-27.

Section and equation numbers below refer to that paper.
Everything that differs from the paper is marked ADAPTATION and must be listed
in the report's adaptations table.
"""

import json
import os

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_fill_holes

# ---------------------------------------------------------------------------
# Paper constants (Section 2.2.2, 2.3.2, 2.4.2, 3.2)
# ---------------------------------------------------------------------------
PAPER_FPS = 15            # frames captured at 15 fps (Section 2.2.2)
PAPER_M = 5               # Sub = V - U - m, m = 5 (Eq. 5)
SOBEL_KSIZE = 5           # 5 x 5 Sobel (Section 2.4.2)
SOBEL_THRESHOLD = 0.15    # gradient threshold (Section 2.4.2)
PAPER_ALPHA = 0.014       # reflection-frame area threshold (Section 3.2)
SOBEL_MAX_MAG = 48.0 * np.sqrt(2)   # max 5x5 Sobel magnitude on a 0..1 image
MAX_WIDTH = 1024          # frames wider than this are scaled down to 1024 px wide,
                          # Liu's frame width (1024 x 768). Same value in calibration
                          # and extraction so m, alpha and omega stay consistent.
MIN_BLOB_FRAC = 0.0005    # blobs smaller than this share of the image are noise
                          # (feed fragments, bubbles; Section 2.3.2 morphology)

VIDEO_MARKER = "data/raw/video/"


# ---------------------------------------------------------------------------
# Clip metadata
# ---------------------------------------------------------------------------
def setup_of(clip_id):
    """Camera setup from the clip_id date: 'jan' (1.xx) or 'jun' (6.xx).

    clip_id format: {label}_{month}.{day}({sitting})-{code}_{clip_number}
    The two months were filmed with different camera set-ups (different
    floor colour, brightness and CVFAI scale), so calibration is per setup.
    """
    month = clip_id.split("_")[1].split(".")[0]
    return "jan" if month == "1" else "jun"


def recording_of(clip_id):
    """Recording (date + sitting + code) that a clip was cut from.

    In AFFIA3K every recording carries exactly one label, and its 2-s clips are
    consecutive pieces of it, so this is the unit that matches one Liu recording.
    """
    return clip_id.split("_")[1]


def resolve(path, data_root):
    if not data_root:
        return path
    norm = path.replace("\\", "/")
    if VIDEO_MARKER in norm:
        return os.path.join(data_root, norm.split(VIDEO_MARKER, 1)[1])
    if os.path.isabs(norm):
        return norm
    return os.path.join(data_root, norm)


def load_json(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Frame reading with Liu's frame rate (Section 2.2.2)
# ---------------------------------------------------------------------------
def read_frames(path, target_fps=PAPER_FPS, frame_size=None, max_width=MAX_WIDTH):
    """Read a clip and resample it to target_fps by timestamp.

    Liu captured at 15 fps, so consecutive frames were 1/15 s apart. AFFIA3K
    clips are recorded at a higher rate; using every frame makes each frame
    pair cover a shorter time and changes the scale of Eq. 1. Picking the
    frames closest to t = 0, 1/15, 2/15 ... reproduces Liu's frame spacing.

    target_fps = 0 keeps every frame.
    frame_size = None keeps the native resolution (S_I is then taken from the
    frame itself); (w, h) resizes with area averaging.

    Returns (frames_bgr, native_fps).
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
        if frame_size:
            frame = cv2.resize(frame, frame_size, interpolation=cv2.INTER_AREA)
        elif max_width and frame.shape[1] > max_width:
            h = round(frame.shape[0] * max_width / frame.shape[1])
            frame = cv2.resize(frame, (max_width, h), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    if len(frames) < 2:
        raise ValueError(f"Fewer than 2 frames in {path}")

    if target_fps and native_fps > target_fps:
        duration = len(frames) / native_fps
        times = np.arange(0, duration, 1.0 / target_fps)
        keep = np.unique(np.clip(np.round(times * native_fps).astype(int),
                                 0, len(frames) - 1))
        frames = [frames[i] for i in keep]
    if len(frames) < 2:
        raise ValueError(f"Fewer than 2 frames after resampling: {path}")
    return frames, float(native_fps)


# ---------------------------------------------------------------------------
# Background suppression (Section 2.3.2, Eq. 5)
# ---------------------------------------------------------------------------
def v_minus_u(frame_bgr):
    yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV)
    return yuv[:, :, 2].astype(np.int16) - yuv[:, :, 1].astype(np.int16)


def background_suppress(frame_bgr, m=PAPER_M, polarity=1):
    """Paper Eq. 5: Sub = polarity * (V - U) - m, clipped to 0..255, histogram-equalised.

    Liu's tank was lined with blue wallpaper, so V - U - 5 drove the
    background to zero and left the fish bright (Fig. 3).
    """
    sub = np.clip(polarity * v_minus_u(frame_bgr) - m, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(sub)


def suppress_clip(frames, cfg=None):
    """Background suppression for every frame of a clip, following cfg.

    cfg["channel"] == "vu" (default, the paper): Eq. 5 on each frame.
    cfg["channel"] == "y_bg" (ADAPTATION for AFFIA3K): the tank is white and
        the fish dark grey, so V - U carries almost no fish signal. The same
        idea as Eq. 5 is applied to brightness instead: the clip's static
        background B (per-pixel median over the clip's frames) is removed,
        Sub = polarity * (Y - B) - m, clipped, histogram-equalised. With
        polarity = -1 fish darker than the floor become bright; m removes
        the remaining background noise so the floor goes to zero.
    """
    cfg = cfg or {}
    m, pol = cfg.get("m", PAPER_M), cfg.get("polarity", 1)
    if cfg.get("channel", "vu") == "vu":
        return [background_suppress(f, m, pol) for f in frames]
    y = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.int16)
    bg = np.median(y, 0).astype(np.int16)
    return [cv2.equalizeHist(np.clip(pol * (yi - bg) - m, 0, 255).astype(np.uint8))
            for yi in y]


# ---------------------------------------------------------------------------
# Visible fish and overlap coefficient (Eq. 2, Section 3.1)
# ---------------------------------------------------------------------------
def fish_area_fraction(sub_img):
    """Projected shoal area on the binary image (Section 2.3.2, Fig. 3(I)).

    Threshold (Otsu), morphological opening to remove feed fragments and
    bubbles, hole filling, then drop blobs smaller than MIN_BLOB_FRAC.
    """
    _, binary = cv2.threshold(sub_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    filled = binary_fill_holes(binary > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    min_px = MIN_BLOB_FRAC * filled.size
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return float(keep[labels].sum()) / filled.size


def visible_fish(area_frac, fit):
    """Number of visible fish from projected area: N = a * area + b (Fig. 6)."""
    return fit["a"] * area_frac + fit["b"]


def omega(n_f, n_g, n_total):
    """Eq. 2: omega = 2 * N_total / (N_f + N_g). Visible counts are clipped to
    1..N_total so omega stays in 1..N_total (no overlap gives omega = 1)."""
    n_f = float(np.clip(n_f, 1, n_total))
    n_g = float(np.clip(n_g, 1, n_total))
    return 2.0 * n_total / (n_f + n_g)


# ---------------------------------------------------------------------------
# Reflection frames (Section 2.4.2) and interpolation (Section 2.4.1)
# ---------------------------------------------------------------------------
def reflection_area(frame_bgr):
    """Filled area of strong red-channel Sobel edges, as a share of the image.

    Red channel scaled to 0..1, 5x5 Sobel magnitude divided by its largest
    possible value (fixed scale, same for every frame), threshold 0.15,
    regions filled. A frame is a reflection frame if this area > alpha.
    """
    red = frame_bgr[:, :, 2].astype(np.float32) / 255.0
    gx = cv2.Sobel(red, cv2.CV_32F, 1, 0, ksize=SOBEL_KSIZE)
    gy = cv2.Sobel(red, cv2.CV_32F, 0, 1, ksize=SOBEL_KSIZE)
    mag = np.hypot(gx, gy) / SOBEL_MAX_MAG
    mask = binary_fill_holes(mag > SOBEL_THRESHOLD)
    return float(mask.mean())


def interpolate_flagged(values, flags):
    """Replace flagged CVFAI_f values by interpolation (Section 2.4.1, Fig. 4).

    Liu used a rational cubic spline for monotonic data (Sarfraz, 2000).
    ADAPTATION: a shape-preserving cubic (PCHIP) is used, which, like the
    rational spline, does not overshoot between known points. With fewer than
    two valid points, linear interpolation is used; if every value is flagged,
    values are returned unchanged.
    """
    v = np.asarray(values, float)
    f = np.asarray(flags, bool)
    if not f.any() or f.all():
        return v
    x = np.arange(len(v))
    ok = ~f
    if ok.sum() >= 2:
        v[f] = PchipInterpolator(x[ok], v[ok], extrapolate=True)(x[f])
    else:
        v[f] = v[ok][0]
    return v
