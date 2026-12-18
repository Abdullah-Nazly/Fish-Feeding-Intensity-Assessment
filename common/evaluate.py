# common/evaluate.py
# Shared evaluation metrics and plots used by all methods.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

CLASSES = ["none", "weak", "middle", "strong"]


def score(predictions_csv):
    """
    Load a predictions CSV (clip_id, true, pred) and print accuracy,
    macro F1, and per-class F1. Returns a dict of metrics.
    """
    df = pd.read_csv(predictions_csv)
    y_true = df["true"]
    y_pred = df["pred"]

    acc      = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print()
    print(classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASSES))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def plot_confusion_matrix(predictions_csv, method_name, out_path=None):
    """
    Plot and optionally save a confusion matrix for one method.
    """
    df = pd.read_csv(predictions_csv)
    y_true = df["true"]
    y_pred = df["pred"]

    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix — {method_name}")
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
        print(f"Saved confusion matrix to {out_path}")
    plt.show()
