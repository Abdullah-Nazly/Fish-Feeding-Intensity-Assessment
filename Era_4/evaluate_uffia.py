#!/usr/bin/env python3
# Era_4/evaluate_uffia.py
# Load best checkpoints, run inference on test split, write predictions CSV and metrics JSON.
#
# Usage:
#   python Era_4/evaluate_uffia.py --config Era_4/config.yaml \
#       --repo_root /path/to/repo --cache_dir /path/to/cache --ckpt_dir /path/to/checkpoints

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
parser.add_argument("--config",    default="Era_4/config.yaml")
parser.add_argument("--repo_root", default="")
parser.add_argument("--cache_dir", default="")
parser.add_argument("--ckpt_dir",  default="")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
from omegaconf import OmegaConf

cfg = OmegaConf.load(args.config)
repo_root   = args.repo_root or cfg.repo_root or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
cache_dir   = args.cache_dir or cfg.cache_dir or os.path.join(repo_root, "data", "cache", "era4")
ckpt_dir    = args.ckpt_dir  or os.path.join(repo_root, cfg.checkpoint_dir)
split_csv   = os.path.join(repo_root, cfg.split_csv)
results_dir = os.path.join(repo_root, cfg.results_dir)
os.makedirs(results_dir, exist_ok=True)

num_classes        = cfg.model.num_classes
num_frames_student = cfg.video.num_frames_student
batch_size         = cfg.training.batch_size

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
).to(device)

# ---------------------------------------------------------------------------
# Test loader
# ---------------------------------------------------------------------------
test_loader = get_dataloader(split_csv, "test", repo_root, cache_dir,
                             batch_size=batch_size, num_frames=num_frames_student,
                             num_workers=2, shuffle=False)

# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def run_inference(model, loader, modality):
    model.eval()
    all_clip_ids, all_true, all_pred = [], [], []
    with torch.no_grad():
        for batch in loader:
            target = batch["target"].numpy()
            if modality == "a":
                output = model(batch["waveform"].to(device), None, "a")
            elif modality == "v":
                output = model(None, batch["video_form"].to(device), "v")
            else:
                output = model(batch["waveform"].to(device), batch["video_form"].to(device), "av")
            preds = output["clipwise_output"].argmax(dim=1).cpu().numpy()
            clip_ids = batch["clip_id"]
            all_clip_ids.extend(list(clip_ids) if not isinstance(clip_ids, list) else clip_ids)
            all_true.extend(target.tolist())
            all_pred.extend(preds.tolist())
    return all_clip_ids, all_true, all_pred


# ---------------------------------------------------------------------------
# Evaluate each modality
# ---------------------------------------------------------------------------
metrics_out = {}
ckpt_map = {
    "a":  ("audio_best.pt",  cfg.model.uffia_ckpt_a),
    "v":  ("video_best.pt",  cfg.model.uffia_ckpt_v),
    "av": ("av_best.pt",     cfg.model.uffia_ckpt_av),
}

for modality, (default_name, override_ckpt) in ckpt_map.items():
    ckpt_path = (override_ckpt if (override_ckpt and os.path.isfile(override_ckpt))
                 else os.path.join(ckpt_dir, default_name))

    if not os.path.isfile(ckpt_path):
        print(f"[WARN] Checkpoint not found for modality={modality}: {ckpt_path} — skipping")
        continue

    print(f"\nEvaluating modality='{modality}' using {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    clip_ids, trues, preds = run_inference(model, test_loader, modality)

    pred_df = pd.DataFrame({
        "clip_id":   clip_ids,
        "true":       trues,          # integer labels in CLASSES order, as common/evaluate.py expects
        "pred":       preds,
        "true_label": [CLASSES[t] for t in trues],
        "pred_label": [CLASSES[p] for p in preds],
    })
    pred_path = os.path.join(results_dir, f"predictions_{modality}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"  Wrote {pred_path}")

    acc = sum(t == p for t, p in zip(trues, preds)) / len(trues) if trues else 0.0
    metrics_out[modality] = {"accuracy": round(acc, 4), "n_samples": len(trues)}
    print(f"  Accuracy ({modality}): {acc:.4f}")

    # common/evaluate.py expects a CSV path, not raw lists
    try:
        sys.path.insert(0, repo_root)
        from common.evaluate import score
        extra = score(pred_path)
        metrics_out[modality].update(extra)
    except Exception as e:
        print(f"  [INFO] common.evaluate.score skipped ({e})")

# ---------------------------------------------------------------------------
# Write metrics JSON
# ---------------------------------------------------------------------------
metrics_path = os.path.join(results_dir, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics_out, f, indent=2)
print(f"\nMetrics written to {metrics_path}")
print(json.dumps(metrics_out, indent=2))
