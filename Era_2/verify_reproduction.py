"""Compare the saved Era 2 baseline and a local end-to-end reproduction."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ERA = Path(__file__).resolve().parent
ORIGINAL = ERA / "results"
VERIFY = ERA / "verification"
RUN = VERIFY / "full_run"
CLASSES = ["none", "weak", "middle", "strong"]
TOL = 1e-6


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    df = pd.read_csv(path, keep_default_na=False)
    df = df.set_index("clip_id")

    if not df.index.is_unique:
        raise ValueError(f"Duplicate clip IDs found in {path}")

    return df.sort_index()


def main():
    a = read_csv(ORIGINAL / "cvfai_per_clip.csv")
    b = read_csv(VERIFY / "cvfai_per_clip.csv")
    p = read_csv(ORIGINAL / "predictions.csv")
    q = read_csv(RUN / "predictions.csv")
    old = read_json(ORIGINAL / "summary.json")
    new = read_json(RUN / "summary.json")

    same_ids = len(a) == len(b) == 1452 and a.index.equals(b.index)
    diff = (a.cvfai_mean - b.cvfai_mean).abs() if same_ids else None
    max_diff = float(diff.max()) if same_ids and np.isfinite(diff).all() else None
    columns = ["label", "split", "n_frames", "n_reflection_frames"]
    checks = {
        "feature_clip_ids": same_ids,
        "cvfai_scores": max_diff is not None and max_diff <= TOL,
        "labels_splits_and_frame_counts": same_ids and a[columns].equals(b[columns]),
        "split_counts": b.split.value_counts().to_dict() == {"train": 1016, "val": 218, "test": 218},
        "reflection_thresholds": read_json(ORIGINAL / "alpha_calibrated.json") == read_json(VERIFY / "alpha_calibrated.json"),
        "test_predictions": len(p) == len(q) == 218 and p.equals(q),
        "test_clip_ids_and_labels": q.index.equals(b[b.split == "test"].index) and q.true.equals(b.loc[q.index, "label"].map({c: i for i, c in enumerate(CLASSES)}).rename("true")),
        "classification_thresholds": bool(np.allclose(old["thresholds"], new["thresholds"], rtol=0, atol=1e-10)),
        "accuracy_and_macro_f1": all(np.isclose(old[k], new[k], rtol=0, atol=1e-10) for k in ["test_accuracy", "test_macro_f1"]),
        "test_correlations": all(np.isclose(old["correlation_test"][k], new["correlation_test"][k], rtol=0, atol=1e-10) for k in ["pearson_r", "spearman_rho"]),
        "confusion_matrix": old["confusion_matrix_test"] == new["confusion_matrix_test"],
    }
    report = {
        "checks": {k: bool(v) for k, v in checks.items()},
        "passed": all(checks.values()),
        "compared_clips": len(a) if same_ids else None,
        "matching_cvfai_scores": int((diff <= TOL).sum()) if same_ids else None,
        "max_cvfai_difference": max_diff,
        "original_mean_feature_time_s": old["mean_feat_time_s"],
        "reproduced_mean_feature_time_s": new["mean_feat_time_s"],
    }
    (RUN / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    if not report["passed"]:
        raise SystemExit("Verification failed; inspect verification_report.json.")

    # Plot only held-out test clips. Thresholds were fitted on training clips.
    test = b[b.split == "test"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([test.loc[test.label == c, "cvfai_mean"] for c in CLASSES], showfliers=False)
    ax.set_xticks(range(1, 5), [c.capitalize() for c in CLASSES])
    for t in new["thresholds"]:
        ax.axhline(t, color="grey", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Clip CVFAI (Eq. 4)")
    ax.set_title("Test-set CVFAI (dashed: train thresholds)")
    fig.tight_layout()
    fig.savefig(RUN / "cvfai_test_boxplot.png", dpi=300)
    plt.close(fig)

    cm = confusion_matrix(q.true, q.pred, labels=range(4))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=[c.capitalize() for c in CLASSES]).plot(ax=ax, cmap="Greys", colorbar=False)
    ax.set_title("Era 2 CVFAI — test confusion matrix")
    fig.tight_layout()
    fig.savefig(RUN / "confusion_matrix.png", dpi=300)
    plt.close(fig)
    print("All checks passed. Report and two plots saved in verification/full_run.")


if __name__ == "__main__":
    main()
