"""Era 1 (Historic Method 1): Mallekh et al. (2003), "An acoustic detector of turbot
feeding activity" (P004). Step A of 3: signal processing, steps 1-3 of the paper.

    hydrophone clip (.wav)
    -> (0) acquisition band 0.1-10 kHz       (Table 1): low-pass 10 kHz, resample to 24 kHz
    -> (1) 60 Hz high-pass filter            "to increase the rejection of the very low frequencies" (Sec. 2.1.1)
    -> (2) elliptic IIR band-pass, 6-8 kHz,   -40 dB between 5-6 kHz and 8-9 kHz (Sec. 2.1.1, Table 1)
    -> (3) signal variance per short window   = "instantaneous feeding activity" (Sec. 2.1.2)

Window length: the paper's DSP output is not given in ms, but a 64-value moving
average caused "a delay of about 1.5 s" (Sec. 2.3), so one value = 1.5 s / 64 = 23.4 ms.
Filters run causally (forward only), as on the paper's real-time DSP chip.

Saves one variance series per clip to results/window_variance.npz and the
processing time per clip to results/extract_times.csv.

Run from the repo root:
    python Era_1/extract_features.py                # all clips
    python Era_1/extract_features.py --limit 5      # quick test, 5 clips per class per split
    python Era_1/extract_features.py --band 7000,10000 --tag band7to10   # P001 band, as a check
"""
import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

SEED = 42
CLASSES = ["None", "Weak", "Medium", "Strong"]   # ordinal order; "middle" in the data = Medium
HP_CUTOFF = 60.0          # Hz, step 1 (paper: 60 Hz high-pass)
BAND = (6000.0, 8000.0)   # Hz, step 2 (paper: 6-8 kHz pass band)
STOP_GAP = 1000.0         # Hz, stop bands start 1 kHz outside the pass band (5 and 9 kHz)
STOP_DB = 40.0            # dB attenuation in the stop bands (paper: -40 dB)
PASS_RIPPLE_DB = 1.0      # dB ripple in the pass band (not given in the paper; common choice)
ACQ_MAX_HZ = 10000.0      # Hz, step 0 (Table 1: "all acoustic energy from 0.1 to 10 kHz")
ACQ_SR = 24000            # Hz, working sample rate after acquisition (any rate > 2 x 10 kHz works)
WIN_S = 1.5 / 64          # s, one variance value (64 values = 1.5 s, Sec. 2.3)
SMOOTH = 64               # values, moving average used by the paper for display (Sec. 2.3)
DATA_ROOT = "/content/drive/MyDrive/Research_Trends/Fish_feeding_sounds"
MARKER = "data/raw/audio/"
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

np.random.seed(SEED)


# ----------------------------------------------------------------- audio input
AUDIO_EXT = (".wav", ".flac")


def resolve(path, data_root, marker):
    """Map a laptop path from index.csv onto the data root (same rule as the M2 script)."""
    if not data_root:
        return path
    norm = str(path).replace("\\", "/")
    if marker and marker in norm:
        return os.path.join(data_root, norm.split(marker, 1)[1])
    if os.path.isabs(norm) and os.path.exists(norm):
        return norm
    return os.path.join(data_root, norm.lstrip("/"))


def load_audio(path):
    """Return (mono float32 signal, sample rate). Video files: audio track via ffmpeg."""
    if not path.lower().endswith(AUDIO_EXT):
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-acodec", "pcm_s16le", tmp.name],
                           check=True)
            sr, x = wavfile.read(tmp.name)
    else:
        sr, x = wavfile.read(path)
    scale = float(np.iinfo(x.dtype).max) + 1 if np.issubdtype(x.dtype, np.integer) else 1.0
    x = x.astype(np.float32) / scale
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


# ------------------------------------------------------------- the P004 chain
_FILTERS = {}


def design_filters(sr, band):
    """60 Hz high-pass + elliptic IIR band-pass with -40 dB stop bands (paper, Sec. 2.1.1)."""
    key = (sr, band)
    if key not in _FILTERS:
        stop = (band[0] - STOP_GAP, band[1] + STOP_GAP)
        order, wn = signal.ellipord(band, stop, PASS_RIPPLE_DB, STOP_DB, fs=sr)
        bp = signal.ellip(order, PASS_RIPPLE_DB, STOP_DB, wn, btype="bandpass", fs=sr, output="sos")
        hp = signal.butter(2, HP_CUTOFF, btype="highpass", fs=sr, output="sos")  # type not given in paper
        _FILTERS[key] = (hp, bp, order)
    return _FILTERS[key]


def acquire(x, sr):
    """Step 0: keep only the 0.1-10 kHz acquisition band of the paper, at 24 kHz."""
    if sr <= ACQ_SR:
        return x, sr
    lp = signal.butter(8, ACQ_MAX_HZ, btype="lowpass", fs=sr, output="sos")
    g = np.gcd(int(sr), ACQ_SR)
    return signal.resample_poly(signal.sosfilt(lp, x), ACQ_SR // g, int(sr) // g), ACQ_SR


def filter_signal(x, sr, band=BAND):
    """Steps 1 and 2, run causally like the paper's real-time DSP."""
    if sr < 2 * (band[1] + STOP_GAP):
        raise ValueError(f"sample rate {sr} Hz is too low for a {band[1]:.0f} Hz band")
    hp, bp, _ = design_filters(sr, band)
    return signal.sosfilt(bp, signal.sosfilt(hp, x))


def window_variance(y, sr):
    """Step 3: variance of the filtered signal in consecutive 23.4 ms windows."""
    n = max(1, int(WIN_S * sr))
    k = len(y) // n
    return y[: k * n].reshape(k, n).var(axis=1)


def load_index(index, split, limit=0):
    """index.csv + split column; labels mapped to 0-3 (None, Weak, Medium, Strong)."""
    idx = pd.read_csv(index, keep_default_na=False)   # keep "None" as a label, not NaN
    if os.path.exists(split):
        sp = pd.read_csv(split, keep_default_na=False)
        keep = [c for c in sp.columns if c not in idx.columns or c == "clip_id"]
        idx = idx.merge(sp[keep], on="clip_id", how="left")
    if "split" not in idx.columns:
        raise SystemExit(f"No 'split' column in {split}; columns are {idx.columns.tolist()}")
    lab = {"none": 0, "weak": 1, "middle": 2, "medium": 2, "strong": 3}
    idx["y"] = idx["label"].str.lower().map(lab)
    if idx["y"].isna().any():
        raise SystemExit(f"Unknown labels: {sorted(idx.loc[idx.y.isna(), 'label'].unique())}")
    idx["y"] = idx["y"].astype(int)
    if limit:
        idx = idx.groupby(["split", "y"], group_keys=False).head(limit)
    return idx


def band_arg(text):
    return tuple(float(b) for b in text.split(","))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--split", default="splits/split.csv")
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--marker", default=MARKER)
    ap.add_argument("--band", default="6000,8000")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. band7to10")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    band = band_arg(args.band)
    os.makedirs(RESULTS, exist_ok=True)
    idx = load_index(args.index, args.split, args.limit)
    print(f"{len(idx)} clips, band {band[0]:.0f}-{band[1]:.0f} Hz")

    arrays, times, failed, srs = {}, [], [], set()
    t_all = time.time()
    for n, r in enumerate(idx.itertuples(index=False), 1):
        t0 = time.time()
        try:
            x, sr = acquire(*load_audio(resolve(r.audio_path, args.data_root, args.marker)))
            arrays[r.clip_id] = window_variance(filter_signal(x, sr, band), sr)
            srs.add(sr)
            times.append({"clip_id": r.clip_id, "sr": sr, "win_s": max(1, int(WIN_S * sr)) / sr,
                          "time_s": round(time.time() - t0, 4)})
        except Exception as e:
            failed.append((r.clip_id, str(e)[:120]))
        if n % 200 == 0:
            print(f"  {n}/{len(idx)} clips ({time.time() - t_all:.0f}s)")
    sfx = f"_{args.tag}" if args.tag else ""
    np.savez_compressed(os.path.join(RESULTS, f"window_variance{sfx}.npz"), **arrays)
    pd.DataFrame(times).to_csv(os.path.join(RESULTS, f"extract_times{sfx}.csv"), index=False)
    if srs:
        print(f"Elliptic band-pass order: {design_filters(sorted(srs)[0], band)[2]}")
    print(f"Done: {len(arrays)} clips, sample rates {sorted(srs)}, "
          f"mean time per clip {np.mean([t['time_s'] for t in times]):.4f}s, failed {len(failed)}")
    if failed:
        print("e.g.", failed[:5])


if __name__ == "__main__":
    main()
