"""Era 1 (Historic Method 1): Mallekh et al. (2003), P004. Sanity check of the frequency band.

Lagardère and Mallekh (2000, P001) chose the band by comparing feeding and background
spectra. This script repeats that on our training clips: the mean power spectrum per
class (Welch, 2,048 points), with the 6-8 kHz band shaded. If the classes do not
separate inside the band, the detector cannot work well on this data.

Writes results/m1_band_spectrum.png and prints the mean band power per class.

    python Era_1/check_band.py --per-class 40
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from extract_features import CLASSES, DATA_ROOT, MARKER, RESULTS, band_arg, load_audio, load_index, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--split", default="splits/split.csv")
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--marker", default=MARKER)
    ap.add_argument("--band", default="6000,8000")
    ap.add_argument("--per-class", type=int, default=40)
    args = ap.parse_args()
    band = band_arg(args.band)
    os.makedirs(RESULTS, exist_ok=True)
    idx = load_index(args.index, args.split)
    idx = idx[idx.split == "train"].groupby("y", group_keys=False).head(args.per_class)

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for c, ls in zip(range(4), [":", "-.", "--", "-"]):
        ps = []
        for r in idx[idx.y == c].itertuples(index=False):
            x, sr = load_audio(resolve(r.audio_path, args.data_root, args.marker))
            f, p = signal.welch(x, fs=sr, nperseg=2048)
            ps.append(p)
        mean_p = np.mean(ps, axis=0)
        inb = (f >= band[0]) & (f <= band[1])
        print(f"{CLASSES[c]:7s} mean power in band: {10 * np.log10(mean_p[inb].mean()):.1f} dB ({len(ps)} clips, sr {sr})")
        ax.plot(f / 1000, 10 * np.log10(mean_p + 1e-20), ls, color="black", lw=1, label=CLASSES[c])
    ax.axvspan(band[0] / 1000, band[1] / 1000, color="0.85", zorder=0)
    ax.set_xlabel("frequency (kHz)"); ax.set_ylabel("power (dB)"); ax.legend(frameon=False)
    ax.set_title("Mean spectrum per class, training clips (band shaded)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "m1_band_spectrum.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
