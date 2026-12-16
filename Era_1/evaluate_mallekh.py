"""Era 1 (Historic Method 1): Mallekh et al. (2003), P004. Step C of 3: evaluation.

Applies the training thresholds unchanged to the TEST clips and reports macro F1,
accuracy, per-class F1 and the confusion matrix. Also repeats the paper's own check,
a least-squares line of feeding activity A against feeding level (paper: r^2 = 0.832
against pellets delivered; here: against class 0-3).

Writes results/m1_predictions.csv, results/m1_results.json and grayscale figures
m1_confusion.png, m1_activity_by_class.png and m1_activity_graph.png.

    python Era_1/evaluate_mallekh.py               (add --tag band7to10 for the P001-band run)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extract_features import CLASSES, RESULTS
from calibrate_thresholds import activity_curve, apply_thresholds, macro_f1, smoothed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    out = lambda name: os.path.join(RESULTS, name.replace(".", f"{sfx}.", 1))
    df = pd.read_csv(out("m1_features.csv"), keep_default_na=False)
    cal = json.load(open(out("calibration.json")))
    th = cal["thresholds_on_A"]

    test = df[df.split == "test"]
    pred = apply_thresholds(test.total_activity.values, th)
    y = test.y.values
    mf1, per = macro_f1(y, pred)
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    pd.DataFrame({"clip_id": test.clip_id, "y_true": [CLASSES[i] for i in y],
                  "y_pred": [CLASSES[i] for i in pred]}).to_csv(out("m1_predictions.csv"), index=False)

    # the paper's check: linear relation between integrated activity and feeding level
    slope, icpt = np.polyfit(df.y, df.total_activity, 1)
    resid = df.total_activity - (slope * df.y + icpt)
    r2 = 1 - np.sum(resid ** 2) / np.sum((df.total_activity - df.total_activity.mean()) ** 2)
    rho = pd.Series(df.total_activity.values).corr(pd.Series(df.y.values), method="spearman")

    res = {**cal, "test_macro_f1": round(mf1, 4), "test_accuracy": round(float(np.mean(pred == y)), 4),
           "test_f1_per_class": dict(zip(CLASSES, [round(v, 4) for v in per])),
           "confusion_test_rows_true_cols_pred": cm.tolist(), "n_test": int(len(test)),
           "r2_total_activity_vs_class": round(float(r2), 4), "spearman_total_activity_vs_class": round(float(rho), 4),
           "mean_time_per_clip_s": round(float(df.time_s.mean()), 4)}
    json.dump(res, open(out("m1_results.json"), "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("test_macro_f1", "test_accuracy", "test_f1_per_class",
                                          "r2_total_activity_vs_class", "spearman_total_activity_vs_class",
                                          "mean_time_per_clip_s")}, indent=2))

    # figures (grayscale, for the report)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Greys")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), CLASSES); ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Mallekh et al. (2003): test, macro F1 {mf1:.2f}")
    fig.tight_layout(); fig.savefig(out("m1_confusion.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.boxplot([df[df.y == c].total_activity for c in range(4)],
               medianprops=dict(color="black"), flierprops=dict(markersize=2))
    ax.set_xticks(range(1, 5), CLASSES)
    for t in th:
        ax.axhline(t, color="0.5", ls="--", lw=0.8)
    ax.set_ylabel("feeding activity A"); ax.set_title("Feeding activity A by class (dashed = thresholds)", fontsize=9)
    fig.tight_layout(); fig.savefig(out("m1_activity_by_class.png"), dpi=200); plt.close(fig)

    var = np.load(os.path.join(RESULTS, f"window_variance{sfx}.npz"))
    win = pd.read_csv(os.path.join(RESULTS, f"extract_times{sfx}.csv"), keep_default_na=False).set_index("clip_id").win_s
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for c, ls in zip(range(4), [":", "-.", "--", "-"]):
        ids = df[df.y == c].clip_id
        curves = [smoothed(activity_curve(var[i], cal["background_variance"])) for i in ids]
        L = min(map(len, curves)) if curves else 0
        if L:
            ax.plot(np.arange(L) * win[ids.iloc[0]], np.mean([cv[:L] for cv in curves], axis=0), ls, color="black", label=CLASSES[c])
    ax.set_xlabel("time in clip (s)"); ax.set_ylabel("signal variance minus background"); ax.legend(frameon=False)
    ax.set_title("Mean feeding-activity graph per class (64-value average)", fontsize=9)
    fig.tight_layout(); fig.savefig(out("m1_activity_graph.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
