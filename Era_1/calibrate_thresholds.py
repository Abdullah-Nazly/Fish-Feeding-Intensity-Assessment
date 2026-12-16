"""Era 1 (Historic Method 1): Mallekh et al. (2003), P004. Step B of 3: steps 4-6 of the
paper for every clip, and the decision thresholds, set on TRAINING clips only.

    (4) subtract the background noise    (negatives set to 0, as in Fig. 1) paper: variance measured just before feeding (Sec. 2.1.1, 2.3);
                                         here: median variance of the training "None" clips, because
                                         AFFIA3K clips have no pre-feeding part
    (5) 64-value moving average          paper: for display only (Sec. 2.3); kept for the figure
    (6) feeding activity A = integral of the variance over the sequence (Sec. 2.2.2)
    (7) threshold levels on A -> None / Weak / Medium / Strong. The paper itself says control
        "requires the determination of a limit (or threshold) level" (Sec. 4.3); it fitted A
        against pellets (r^2 = 0.832). AFFIA3K has classes, so three levels are fitted on the
        training clips to maximise training macro F1.

Reads results/window_variance.npz; writes results/m1_features.csv and results/calibration.json.

    python Era_1/calibrate_thresholds.py            (add --tag band7to10 for the P001-band run)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from extract_features import CLASSES, RESULTS, SMOOTH, load_index


def activity_curve(var, background):
    """Step 4: useful signal = variance during feeding minus background variance (Sec. 2.1.1).
    A variance cannot be negative, and the paper's activity graph (Fig. 1) never drops below
    zero, so negative values are set to 0."""
    return np.clip(var - background, 0, None)


def smoothed(act):
    """Step 5: 64-value moving average, as displayed by the paper's device (figures only)."""
    k = min(SMOOTH, len(act))
    w = np.ones(k)
    # divide by the number of values actually averaged, so the clip edges are not pulled to 0
    return np.convolve(act, w, mode="same") / np.convolve(np.ones(len(act)), w, mode="same")


def clip_features(var, background, win_s):
    """Step 6: A = integral of the (background-subtracted) variance over the clip (Sec. 2.2.2)."""
    act = activity_curve(var, background)
    return {"total_activity": float(np.sum(act) * win_s),   # A, the paper's feeding activity
            "peak_activity": float(smoothed(act).max())}     # highest point of the displayed graph


def macro_f1(y, p, k=4):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), f


def apply_thresholds(total_activity, th):
    return np.searchsorted(np.asarray(th), np.asarray(total_activity), side="right")


def fit_thresholds(total_activity, y):
    """Step 7: exhaustive search over 49 training quantiles of A for three increasing levels."""
    lv = np.asarray(total_activity)
    cand = np.unique(np.quantile(lv, np.linspace(0.02, 0.98, 49)))
    best, best_th = -1.0, None
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            for k in range(j + 1, len(cand)):
                th = (cand[i], cand[j], cand[k])
                s = macro_f1(y, np.searchsorted(th, lv, side="right"))[0]
                if s > best:
                    best, best_th = s, th
    return [float(t) for t in best_th], best


FIT_SPLITS = ["train", "val", "valid", "validation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--split", default="splits/split.csv")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    var = np.load(os.path.join(RESULTS, f"window_variance{sfx}.npz"))
    times = pd.read_csv(os.path.join(RESULTS, f"extract_times{sfx}.csv"), keep_default_na=False)
    idx = load_index(args.index, args.split).merge(times, on="clip_id")

    # step 4: background from training "None" clips only (no test data used)
    none_train = idx[idx.split.isin(FIT_SPLITS) & (idx.y == 0)].clip_id
    background = float(np.median(np.concatenate([var[c] for c in none_train])))

    rows = [{"clip_id": r.clip_id, "label": CLASSES[r.y], "y": r.y, "split": r.split,
             **clip_features(var[r.clip_id], background, r.win_s), "time_s": r.time_s}
            for r in idx.itertuples(index=False)]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, f"m1_features{sfx}.csv"), index=False, float_format="%.6g")

    fit = df[df.split.isin(FIT_SPLITS)]
    th, train_f1 = fit_thresholds(fit.total_activity.values, fit.y.values)
    cal = {"paper": "Mallekh et al. (2003), P004", "background_variance": background,
           "thresholds_on_A": th, "train_macro_f1": round(train_f1, 4), "n_fit_clips": int(len(fit)),
           "n_none_clips_for_background": int(len(none_train))}
    json.dump(cal, open(os.path.join(RESULTS, f"calibration{sfx}.json"), "w"), indent=2)
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()
