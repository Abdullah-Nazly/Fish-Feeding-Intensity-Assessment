"""Method 2 evaluation (Danishya, step 7) — Liu et al. (2014) CVFAI.

  1. Pearson r and Spearman rho between clip CVFAI and class code (0..3), test set.
  2. Three ordered thresholds chosen on TRAIN clips only (maximise macro F1).
  3. Test clips predicted once with those thresholds.

Inputs : results/m2_cvfai/cvfai_per_clip.csv (from extract_features.py)
Outputs: results/m2_cvfai_predictions.csv          clip_id, true, pred  (for common/evaluate.py)
         results/m2_cvfai/summary.json             correlations, thresholds, scores
         results/m2_cvfai/cvfai_boxplot.png        CVFAI per class (report figure)

Usage (from repo root):
    python methods/m2_cvfai/evaluate_cvfai.py
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

SEED = 42
CLASSES = ["none", "weak", "middle", "strong"]   # AFFIA3K label names, ordered 0..3
N_CANDIDATES = 60                                 # quantile grid for threshold search

np.random.seed(SEED)


def correlations(x, y):
    return {"pearson_r": float(pearsonr(x, y)[0]), "pearson_p": float(pearsonr(x, y)[1]),
            "spearman_rho": float(spearmanr(x, y)[0]), "spearman_p": float(spearmanr(x, y)[1])}


def apply_thresholds(x, t):
    return np.digitize(x, np.sort(t))   # x < t1 -> 0, ..., x >= t3 -> 3


def fit_thresholds(x, y, n_candidates=N_CANDIDATES):
    """Exhaustive search over ordered triples of training-set quantiles."""
    cands = np.unique(np.quantile(x, np.linspace(0.01, 0.99, n_candidates)))
    best_f1, best_t = -1.0, None
    for t in itertools.combinations(cands, 3):
        f1 = f1_score(y, apply_thresholds(x, t), average="macro")
        if f1 > best_f1:
            best_f1, best_t = f1, np.array(t)
    return best_t, best_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features",   default="results/m2_cvfai/cvfai_per_clip.csv")
    ap.add_argument("--pred-out",   default="results/m2_cvfai/predictions.csv")
    ap.add_argument("--out-dir",    default="results/m2_cvfai")
    ap.add_argument("--alpha-json", default="results/m2_cvfai/alpha_calibrated.json",
                    help="optional calibrated α values to include in summary.json")
    args = ap.parse_args()

    alpha_calibrated = {}
    if os.path.exists(args.alpha_json):
        with open(args.alpha_json) as f:
            alpha_calibrated = json.load(f)

    df = pd.read_csv(args.features, keep_default_na=False)
    df["y"] = df["label"].str.lower().map({c: i for i, c in enumerate(CLASSES)})
    if df["y"].isna().any():
        raise ValueError(f"Unknown labels: {df.loc[df.y.isna(), 'label'].unique()}")
    df["y"] = df["y"].astype(int)

    train, test = df[df.split == "train"], df[df.split == "test"]
    t, train_f1 = fit_thresholds(train.cvfai_mean.values, train.y.values)
    pred = apply_thresholds(test.cvfai_mean.values, t)

    per_class = f1_score(test.y, pred, average=None, labels=range(4))
    summary = {
        "n_train": len(train), "n_test": len(test),
        "correlation_test": correlations(test.cvfai_mean, test.y),
        "correlation_all": correlations(df.cvfai_mean, df.y),
        "thresholds": [float(v) for v in t],
        "train_macro_f1": float(train_f1),
        "test_accuracy": float(accuracy_score(test.y, pred)),
        "test_macro_f1": float(f1_score(test.y, pred, average="macro")),
        "test_f1_per_class": {c: float(v) for c, v in zip(CLASSES, per_class)},
        "confusion_matrix_test": confusion_matrix(test.y, pred, labels=range(4)).tolist(),
        "reflection_frames_total": int(df.n_reflection_frames.sum()),
        "clips_with_reflection": int((df.n_reflection_frames > 0).sum()),
        "mean_feat_time_s": float(df.feat_time_s.mean()),
        "alpha_calibrated": alpha_calibrated,   # {} if calibrate_alpha.py not yet run
    }

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame({"clip_id": test.clip_id, "true": test.y, "pred": pred}).to_csv(
        args.pred_out, index=False)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.boxplot([df.loc[df.y == i, "cvfai_mean"] for i in range(4)], showfliers=False)
    ax.set_xticks(range(1, 5), [c.capitalize() for c in CLASSES])
    for v in t:
        ax.axhline(v, ls="--", lw=0.8, color="grey")
    ax.set_ylabel("Clip CVFAI (Eq. 4)")
    ax.set_title("CVFAI per class (dashed: train thresholds)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "cvfai_boxplot.png"), dpi=150)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {args.pred_out}")


if __name__ == "__main__":
    main()
