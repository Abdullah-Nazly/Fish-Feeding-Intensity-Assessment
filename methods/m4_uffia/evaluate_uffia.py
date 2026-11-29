#!/usr/bin/env python3
# methods/m4_uffia/evaluate_uffia.py
# Load best checkpoints, run inference on test split, write predictions CSV and metrics JSON.
#
# Usage:
#   python methods/m4_uffia/evaluate_uffia.py [--config methods/m4_uffia/config.yaml]

import sys
import os
import argparse
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Evaluate U-FFIA on test split.")
parser.add_argument("--config", default="methods/m4_uffia/config.yaml")
parser.add_argument("--repo_root", default="")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
from omegaconf import OmegaConf

cfg = OmegaConf.load(args.config)
repo_root = args.repo_root or cfg.repo_root or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_root = cfg.data_root or repo_root
cache_dir = cfg.cache_dir or os.path.join(repo_root, "data", "cache", "m4_uffia")
split_csv = os.path.join(repo_root, cfg.split_csv)
ckpt_dir = os.path.join(repo_root, cfg.checkpoint_dir)
results_dir = os.path.join(repo_root, cfg.results_dir)
os.makedirs(results_dir, exist_ok=True)

num_classes = cfg.model.num_classes
num_frames_student = cfg.video.num_frames_student
batch_size = cfg.training.batch_size

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import get_dataloader, CLASSES
from uffia.unified_model import Unified_Model
from uffia.audio_model import Audio_Frontend

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ---------------------------------------------------------------------------
# Build model
# ---------------------------------------------------------------------------
frontend = Audio_Frontend(
    sample_rate=cfg.audio.sample_rate,
    window_size=cfg.audio.window_size,
    hop_size=cfg.audio.hop_size,
    mel_bins=cfg.audio.mel_bins,
    fmin=cfg.audio.fmin,
    fmax=cfg.audio.fmax,
)
model = Unified_Model(
    frontend=frontend,
    classes_num=num_classes,
    frames=num_frames_student,
    dim=768,
    depth=cfg.model.transformer_depth,
    heads=cfg.model.transformer_heads,
    mlp_dim=cfg.model.mlp_dim,
)
model = model.to(device)

# ---------------------------------------------------------------------------
# Test loader
# ---------------------------------------------------------------------------
test_loader = get_dataloader(split_csv, "test", repo_root, cache_dir,
                             batch_size=batch_size, num_frames=num_frames_student,
                             num_workers=4, shuffle=False)

# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def run_inference(model, loader, modality):
    """Run inference for a given modality. Returns lists of clip_id, true, pred."""
    model.eval()
    all_clip_ids = []
    all_true = []
    all_pred = []

    with torch.no_grad():
        for batch in loader:
            clip_ids = batch["clip_id"]
            target = batch["target"].numpy()

            if modality == "a":
                output = model(batch["waveform"].to(device), None, "a")
            elif modality == "v":
                output = model(None, batch["video_form"].to(device), "v")
            else:
                output = model(batch["waveform"].to(device), batch["video_form"].to(device), "av")

            preds = output["clipwise_output"].argmax(dim=1).cpu().numpy()
            all_clip_ids.extend(clip_ids if isinstance(clip_ids, list) else list(clip_ids))
            all_true.extend(target.tolist())
            all_pred.extend(preds.tolist())

    return all_clip_ids, all_true, all_pred


# ---------------------------------------------------------------------------
# Evaluate each modality
# ---------------------------------------------------------------------------
metrics = {}
ckpt_map = {
    "a": ("audio_best.pt", cfg.model.uffia_ckpt_a),
    "v": ("video_best.pt", cfg.model.uffia_ckpt_v),
    "av": ("av_best.pt", cfg.model.uffia_ckpt_av),
}

for modality, (default_name, override_ckpt) in ckpt_map.items():
    ckpt_path = override_ckpt if (override_ckpt and os.path.isfile(override_ckpt)) else \
                os.path.join(ckpt_dir, default_name)

    if not os.path.isfile(ckpt_path):
        print(f"[WARN] Checkpoint not found for modality {modality}: {ckpt_path} — skipping")
        continue

    print(f"\nEvaluating modality='{modality}' using {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    clip_ids, trues, preds = run_inference(model, test_loader, modality)

    # Write predictions CSV
    pred_df = pd.DataFrame({
        "clip_id": clip_ids,
        "true": [CLASSES[t] for t in trues],
        "pred": [CLASSES[p] for p in preds],
        "true_idx": trues,
        "pred_idx": preds,
    })
    pred_path = os.path.join(results_dir, f"predictions_{modality}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"  Wrote {pred_path}")

    # Compute metrics using common/evaluate.py if available
    acc = sum(t == p for t, p in zip(trues, preds)) / len(trues) if trues else 0.0
    metrics[modality] = {"accuracy": round(acc, 4), "n_samples": len(trues)}
    print(f"  Accuracy ({modality}): {acc:.4f}")

    try:
        sys.path.insert(0, repo_root)
        from common.evaluate import score
        scores = score(trues, preds)
        metrics[modality].update(scores)
        print(f"  Scores: {scores}")
    except (ImportError, AttributeError) as e:
        print(f"  [INFO] common.evaluate.score not available ({e}); only accuracy computed")

# ---------------------------------------------------------------------------
# Write metrics JSON
# ---------------------------------------------------------------------------
metrics_path = os.path.join(results_dir, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nMetrics written to {metrics_path}")
print(json.dumps(metrics, indent=2))
