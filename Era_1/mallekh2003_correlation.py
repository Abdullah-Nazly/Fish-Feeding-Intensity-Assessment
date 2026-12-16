"""Era 1 (Historic Method 1): Mallekh et al. (2003), P004, as a correlation study.

The paper does not classify. It computes the feeding activity A of each feeding
sequence and fits a least-squares line between A and the amount of feeding
(pellets delivered): A = 11.08 + 0.109 Np, r^2 = 0.832, n = 75, P < 0.001.
This script does the same on ALL AFFIA3K audio clips. AFFIA3K has no pellet
counts, so the amount of feeding is the labelled intensity level:
None = 0, Weak = 1, Medium (folder "middle") = 2, Strong = 3.

Signal chain (identical to the paper):
    0.1-10 kHz acquisition -> 60 Hz high-pass -> elliptic band-pass 6-8 kHz (-40 dB at 5/9 kHz)
    -> signal variance per 23.4 ms window (= instantaneous feeding activity)
    -> minus background variance -> A = area under the activity curve over the clip
Background: the paper measured it just before each feeding; AFFIA3K has no such
recording, so it is the median window variance of the None clips (fish not eating).

No training, no thresholds, no train/test split: like the paper, every clip is used once.

Run from the repo root in Colab (Drive mounted):
    python Era_1/mallekh2003_correlation.py --audio-root "/content/drive/MyDrive/<folder with none/ weak/ middle/ strong/>"
    python Era_1/mallekh2003_correlation.py --audio-root ... --limit 20     # quick test
Outputs in Era_1/results/:
    clip_activity.csv, correlation_results.json, fig_A_vs_level.png/.pdf, fig_activity_example.png/.pdf
"""
import argparse
import json
import os
import subprocess
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.io import wavfile

HP_CUTOFF = 60.0          # Hz, 60 Hz high-pass (Sec. 2.1.1)
BAND = (6000.0, 8000.0)   # Hz, pass band of feeding sounds (Sec. 2.1.1, Table 1)
STOP_GAP = 1000.0         # Hz, stop bands start at 5 and 9 kHz
STOP_DB = 40.0            # dB attenuation in the stop bands (Sec. 2.1.1)
PASS_RIPPLE_DB = 1.0      # dB ripple in the pass band (not given in the paper)
ACQ_MAX_HZ = 10000.0      # Hz, "all acoustic energy from 0.1 to 10 kHz" (Table 1)
ACQ_SR = 24000            # Hz, working sample rate after acquisition
WIN_S = 1.5 / 64          # s, one variance value (64 values = 1.5 s delay, Sec. 2.3)


def load_audio(path):
    """Read a clip as a mono float signal in [-1, 1] and its sample rate.
    .wav is read directly; for .mp4 the sound track is decoded with ffmpeg."""
    if path.lower().endswith(".wav"):
        sr, x = wavfile.read(path)
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1",
                            "-acodec", "pcm_s16le", tmp.name], check=True)
            sr, x = wavfile.read(tmp.name)
    scale = float(np.iinfo(x.dtype).max) + 1 if np.issubdtype(x.dtype, np.integer) else 1.0
    x = x.astype(np.float32) / scale
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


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


LEVEL = {"none": 0, "weak": 1, "middle": 2, "medium": 2, "strong": 3}
NAMES = ["None", "Weak", "Medium", "Strong"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def find_clips(root, ext=".wav"):
    """All files with this extension under root/<class>/..., labelled by the class folder."""
    rows = []
    for cls in sorted(os.listdir(root)):
        lvl = LEVEL.get(cls.lower())
        if lvl is None or not os.path.isdir(os.path.join(root, cls)):
            continue
        for d, _, files in os.walk(os.path.join(root, cls)):
            for f in sorted(files):
                if f.lower().endswith(ext):
                    p = os.path.join(d, f)
                    rows.append({"file": os.path.relpath(p, root), "path": p, "class": NAMES[lvl], "level": lvl})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", required=True, help="folder that holds none/ weak/ middle/ strong/")
    ap.add_argument("--ext", default=".wav", help=".wav for the hydrophone clips, .mp4 to use the sound track of the videos")
    ap.add_argument("--out-name", default="results", help="output folder name inside Era_1/")
    ap.add_argument("--limit", type=int, default=0, help="first N clips per class (quick test)")
    args = ap.parse_args()
    global OUT
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out_name)
    os.makedirs(OUT, exist_ok=True)

    clips = find_clips(args.audio_root, args.ext.lower())
    if clips.empty:
        raise SystemExit(f"No {args.ext} files found in class folders under {args.audio_root}")
    if args.limit:
        clips = clips.groupby("level", group_keys=False).head(args.limit)
    print("clips per class:", clips["class"].value_counts().reindex(NAMES).to_dict())

    # steps 0-3: filter and window variance, once per clip
    var, times, failed, t0 = {}, [], [], time.time()
    for n, r in enumerate(clips.itertuples(index=False), 1):
        t = time.time()
        try:
            x, sr = acquire(*load_audio(r.path))
            var[r.file] = window_variance(filter_signal(x, sr, BAND), sr)
            times.append(time.time() - t)
            if n == 1:
                print(f"first clip: {len(x) / sr:.2f} s at {sr} Hz after acquisition")
        except Exception as e:
            failed.append((r.file, str(e)[:100]))
        if n % 250 == 0:
            print(f"  {n}/{len(clips)} clips ({time.time() - t0:.0f}s)")
    clips = clips[clips.file.isin(var)].copy()
    if failed:
        print(f"{len(failed)} clips could not be read, e.g. {failed[:3]}")
    if clips.empty or not (clips.level == 0).any():
        raise SystemExit("No readable clips (or no None clips) - check --audio-root")

    # step 4: background = median window variance of the None clips (fish not eating)
    background = float(np.median(np.concatenate([var[c] for c in clips[clips.level == 0].file])))
    # steps 5-6: A = area under (variance - background), negatives set to 0 as in the paper's Fig. 1
    clips["A"] = [float(np.clip(var[c] - background, 0, None).sum() * WIN_S) for c in clips.file]
    clips.drop(columns="path").to_csv(os.path.join(OUT, "clip_activity.csv"), index=False, float_format="%.6g")

    # the paper's analysis: least-squares line A = a + b * level, with r^2 and P
    lr = stats.linregress(clips.level, clips.A)
    rho, p_rho = stats.spearmanr(clips.level, clips.A)
    kw = stats.kruskal(*[clips[clips.level == k].A for k in range(4)])
    per = clips.groupby("level").A.agg(["count", "mean", "std", "median"])
    per["se"] = per["std"] / np.sqrt(per["count"])
    res = {"paper": "Mallekh et al. (2003), P004", "n_clips": int(len(clips)), "failed": len(failed),
           "background_variance": background,
           "regression": {"intercept": lr.intercept, "intercept_ci95": 1.96 * lr.intercept_stderr,
                          "slope": lr.slope, "slope_ci95": 1.96 * lr.stderr,
                          "r": lr.rvalue, "r2": lr.rvalue ** 2, "p": lr.pvalue},
           "spearman_rho": rho, "spearman_p": p_rho,
           "kruskal_wallis_H": kw.statistic, "kruskal_wallis_p": kw.pvalue,
           "per_class": {NAMES[k]: {"n": int(v["count"]), "mean_A": v["mean"], "se_A": v["se"], "median_A": v["median"]}
                         for k, v in per.iterrows()},
           "mean_time_per_clip_s": float(np.mean(times)),
           "paper_reference": {"equation": "A = 11.08 + 0.109 Np", "r2": 0.832, "n": 75, "p": "< 0.001"}}
    json.dump(res, open(os.path.join(OUT, "correlation_results.json"), "w"), indent=2, default=float)
    print(json.dumps({k: res[k] for k in ("n_clips", "regression", "spearman_rho", "kruskal_wallis_p")}, indent=2, default=float))
    print("per class mean A:", {k: f"{v['mean_A']:.3g}" for k, v in res["per_class"].items()})
    if failed:
        print(f"{len(failed)} clips failed, e.g. {failed[:3]}")

    # figure like the paper's Fig. 2: A against feeding level, line, +-2 SE band
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    jit = np.random.default_rng(42).uniform(-0.18, 0.18, len(clips))
    ax.scatter(clips.level + jit, clips.A, s=4, color="0.6", alpha=0.5, lw=0, label="clips")
    ax.errorbar(per.index, per["mean"], yerr=2 * per["se"], fmt="o", color="black", capsize=4, label="class mean ± 2 SE")
    xs = np.linspace(-0.3, 3.3, 50)
    ax.plot(xs, lr.intercept + lr.slope * xs, color="black", lw=1.4,
            label=f"A = {lr.intercept:.3g} + {lr.slope:.3g}·level  (r² = {lr.rvalue ** 2:.2f})")
    ax.set_xticks(range(4), NAMES); ax.set_xlabel("feeding intensity level"); ax.set_ylabel("feeding activity A")
    ax.set_ylim(0, np.percentile(clips.A, 99) * 1.1)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title(f"Feeding activity vs feeding level (n = {len(clips)})", fontsize=10)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_A_vs_level.{e}"), dpi=220)
    plt.close(fig)

    # figure like the paper's Fig. 1: activity graph of a typical Strong and None clip
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for lvl, st in ((3, "-"), (0, ":")):
        d = clips[clips.level == lvl]
        c = d.iloc[(d.A - d.A.median()).abs().argsort().iloc[0]].file
        act = np.clip(var[c] - background, 0, None)
        act = np.convolve(act, np.ones(8) / 8, mode="same")  # light smoothing for display only
        ax.plot(np.arange(len(act)) * WIN_S, act, st, color="black", lw=1.2, label=f"{NAMES[lvl]} (typical clip)")
    ax.set_xlabel("time in clip (s)"); ax.set_ylabel("instantaneous feeding activity")
    ax.legend(fontsize=8, frameon=False); ax.set_title("Instantaneous feeding activity", fontsize=10)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_activity_example.{e}"), dpi=220)
    plt.close(fig)
    print("Saved results to", OUT)


if __name__ == "__main__":
    main()
