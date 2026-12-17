"""Liu-style validation of CVFAI against the AFFIA3K labels. NO train/test split.

Liu et al. (2014) learned nothing, so they used no split: they computed CVFAI
for each recording and checked it against a human score (MOFAI) with a
straight-line fit (Fig. 10: MOFAI = 5.1331 CVFAI - 48.483, R^2 = 0.9195, n = 25)
and compared feeding with non-feeding phases (Table 3, ANOVA).

AFFIA3K has no MOFAI. Its labels were given by technicians who watched the fish,
coded None = 0, Weak = 1, Medium = 2, Strong = 3. They are used as the human score.

Reported (all clips, no split):
  1. Per clip:      line fit label ~ CVFAI, R^2, Pearson r, Spearman rho.
  2. Per recording: median CVFAI of all clips of a recording vs its label
                    (Liu's unit: one recording, one human score).
  3. Per class:     mean, median, SD of CVFAI (like Liu's Table 3) and a
                    Kruskal-Wallis test that the four classes differ
                    (Liu used ANOVA on two phases; Kruskal-Wallis is used
                    because CVFAI is skewed).
Each is given for raw CVFAI and for CVFAI divided by its camera-setup median
(January and June were filmed with different set-ups, about 5x apart in scale).
The scaling uses a median only; no label is used, so no split is needed.

Usage:
    python Era_2/liu_check.py --features Era_2/results/cvfai_all_video.csv
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, linregress, spearmanr

CODES = {"none": 0, "weak": 1, "middle": 2, "medium": 2, "strong": 3}
NAMES = ["None", "Weak", "Medium", "Strong"]


def setup_of(clip_id):
    return "jan" if clip_id.split("_")[1].split(".")[0] == "1" else "jun"


def recording_of(clip_id):
    return clip_id.split("_")[1]


def line_fit(x, y):
    lr = linregress(x, y)
    return {"label = a*CVFAI + b": {"a": round(float(lr.slope), 4),
                                    "b": round(float(lr.intercept), 4)},
            "R2": round(float(lr.rvalue ** 2), 4),
            "pearson_r": round(float(lr.rvalue), 4),
            "p_value": float(lr.pvalue),
            "spearman_rho": round(float(spearmanr(x, y)[0]), 4),
            "n": int(len(x))}


def per_class(df, col):
    g = df.groupby("y")[col]
    table = {NAMES[k]: {"n": int(len(v)), "mean": round(float(v.mean()), 4),
                        "median": round(float(v.median()), 4),
                        "sd": round(float(v.std()), 4)} for k, v in g}
    h, p = kruskal(*[v.values for _, v in g])
    return {"by_class": table, "kruskal_wallis": {"H": round(float(h), 2), "p": float(p)}}


def analyse(df, col):
    rec = df.groupby("recording").agg(cvfai=(col, "median"), y=("y", "first"),
                                      clips=("y", "size"))
    return {"per_clip": line_fit(df[col], df.y),
            "per_recording": line_fit(rec.cvfai, rec.y),
            "per_class": per_class(df, col)}, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="CSV from extract_features.py")
    ap.add_argument("--out-dir", default="Era_2/results")
    ap.add_argument("--tag", default="liu_check")
    a = ap.parse_args()

    df = pd.read_csv(a.features, keep_default_na=False)
    df["y"] = df.label.str.lower().map(CODES).astype(int)
    df["setup"] = df.clip_id.map(setup_of)
    df["recording"] = df.clip_id.map(recording_of)
    med = df.groupby("setup").cvfai_mean.median()
    df["cvfai_norm"] = df.cvfai_mean / df.setup.map(med)

    raw, _ = analyse(df, "cvfai_mean")
    norm, rec = analyse(df, "cvfai_norm")
    mixed = int((df.groupby("recording").y.nunique() > 1).sum())
    summary = {"clips": int(len(df)), "recordings": int(df.recording.nunique()),
               "recordings_with_more_than_one_label": mixed,
               "setup_medians": med.round(6).to_dict(),
               "raw_cvfai": raw, "setup_normalised_cvfai": norm,
               "liu_2014": {"MOFAI = a*CVFAI + b": {"a": 5.1331, "b": -48.483},
                            "R2": 0.9195, "n": 25}}

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"{a.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    df.to_csv(os.path.join(a.out_dir, f"{a.tag}_clips.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].boxplot([df.loc[df.y == k, "cvfai_norm"] for k in range(4)], showfliers=False)
    ax[0].set_xticks(range(1, 5), NAMES)
    ax[0].set_ylabel("CVFAI / camera-setup median")
    ax[0].set_title(f"All clips (n = {len(df)})")
    jitter = np.random.default_rng(42).uniform(-.12, .12, len(rec))
    ax[1].scatter(rec.cvfai, rec.y + jitter, s=14, alpha=.7)
    f = norm["per_recording"]
    xs = np.linspace(rec.cvfai.min(), rec.cvfai.max(), 50)
    ax[1].plot(xs, f["label = a*CVFAI + b"]["a"] * xs + f["label = a*CVFAI + b"]["b"],
               color="grey")
    ax[1].set_yticks(range(4), NAMES)
    ax[1].set_xlabel("Recording median CVFAI / camera-setup median")
    ax[1].set_title(f"Recordings, Liu Fig. 10 style: R² = {f['R2']:.3f}, n = {f['n']}")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, f"{a.tag}.png"), dpi=150)

    for name, r in [("raw", raw), ("setup-normalised", norm)]:
        c, s = r["per_clip"], r["per_recording"]
        print(f"{name:17s} per clip: R2 {c['R2']:.3f} r {c['pearson_r']:.3f} "
              f"rho {c['spearman_rho']:.3f} (n={c['n']}) | per recording: "
              f"R2 {s['R2']:.3f} r {s['pearson_r']:.3f} rho {s['spearman_rho']:.3f} (n={s['n']})")
    print(json.dumps(norm["per_class"], indent=2))


if __name__ == "__main__":
    main()
