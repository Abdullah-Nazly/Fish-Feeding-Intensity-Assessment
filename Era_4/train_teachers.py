#!/usr/bin/env python3
# Era_4/train_teachers.py
# Train CNN10 audio teacher and S3D video teacher on our train split.
# Teachers are trained independently and saved to ckpt_dir.
# Resumes automatically from last checkpoint after a disconnect.
#
# Usage:
#   python Era_4/train_teachers.py --config Era_4/config.yaml \
#       --repo_root /path/to/repo --cache_dir /path/to/cache \
#       --ckpt_dir /path/to/checkpoints --teacher both

import sys
import os
import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train CNN10 and S3D teacher models.")
parser.add_argument("--config",    default="Era_4/config.yaml")
parser.add_argument("--repo_root", default="")
parser.add_argument("--data_root", default="")
parser.add_argument("--cache_dir", default="")
parser.add_argument("--ckpt_dir",  default="")
parser.add_argument("--teacher",   choices=["audio", "video", "both"], default="both")
parser.add_argument("--audio_teacher_pretrained", default="",
                    help="PANNs AudioSet Cnn10 checkpoint (Cnn10_mAP=0.380.pth), as in the paper")
parser.add_argument("--video_teacher_pretrained", default="",
                    help="Kinetics-400 S3D checkpoint (S3D_kinetics400.pt), as in the paper")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
from omegaconf import OmegaConf

cfg = OmegaConf.load(args.config)
repo_root   = args.repo_root or cfg.repo_root or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
data_root   = args.data_root or cfg.data_root or repo_root
cache_dir   = args.cache_dir or cfg.cache_dir or os.path.join(repo_root, "data", "cache", "era4")
ckpt_dir    = args.ckpt_dir  or os.path.join(repo_root, cfg.checkpoint_dir)
split_csv   = os.path.join(repo_root, cfg.split_csv)
results_dir = os.path.join(repo_root, cfg.results_dir)
os.makedirs(ckpt_dir, exist_ok=True)

seed        = cfg.teacher_training.seed
batch_size  = cfg.teacher_training.batch_size
max_epoch   = cfg.teacher_training.max_epoch
lr          = cfg.teacher_training.learning_rate
num_workers = cfg.teacher_training.num_workers
num_classes = cfg.model.num_classes

torch.manual_seed(seed)
np.random.seed(seed)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
log_dir = os.path.join(results_dir, "logs")
os.makedirs(log_dir, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(log_dir, f"teachers_{int(time.time())}.log")),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger()

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import get_dataloader
from uffia.audio_model import Audio_Frontend, AudioModel_pre_Cnn10
from uffia.video_model import VideoModel_Pre_S3D
from uffia.model_zoo.panns import PANNS_Cnn10
from uffia.model_zoo.S3D import S3D

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Device: {device}")


# ---------------------------------------------------------------------------
# Pretrained teacher weights (paper: CNN10 from AudioSet, S3D from Kinetics-400)
# ---------------------------------------------------------------------------
def load_pretrained(module, path, name):
    """Copy every pretrained tensor whose name and shape match into module.
    The 527-class (AudioSet) or 400-class (Kinetics) output layer does not match
    our 4 classes and stays newly initialised; so do PANNs frontend layers."""
    if not path:
        logger.warning(f"{name}: no pretrained path given - training from random weights")
        return
    if not os.path.isfile(path):
        logger.warning(f"{name}: pretrained file not found at {path} - training from random weights")
        return
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        state = ck.get("model", ck.get("state_dict", ck))
    else:
        state = ck
    state = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
    own = module.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    module.load_state_dict(keep, strict=False)
    not_loaded = [k for k in own if k not in keep]
    logger.info(f"{name}: loaded {len(keep)}/{len(own)} tensors from {path}. "
                f"Not loaded: {not_loaded[:6]}{' ...' if len(not_loaded) > 6 else ''}")
    if len(keep) < len(own) // 2:
        logger.warning(f"{name}: fewer than half the tensors matched - check the file")


audio_teacher_pre = args.audio_teacher_pretrained or cfg.model.get("audio_teacher_pretrained", "")
video_teacher_pre = args.video_teacher_pretrained or cfg.model.get("video_teacher_pretrained", "")


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def make_loaders(num_frames, bs=None):
    bs = bs or batch_size
    train_loader = get_dataloader(split_csv, "train", repo_root, cache_dir,
                                  batch_size=bs, num_frames=num_frames,
                                  num_workers=num_workers, drop_last=True)
    val_loader   = get_dataloader(split_csv, "val",   repo_root, cache_dir,
                                  batch_size=bs, num_frames=num_frames,
                                  num_workers=num_workers)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Generic training loop with resume support
# ---------------------------------------------------------------------------
def train_model(model, train_loader, val_loader, ckpt_path, last_path, extract_fn):
    """
    Generic training loop.
    extract_fn(model, batch, device) -> (input_tensor, target_tensor, output_dict)
    Saves last.pt every 10 epochs for resume after disconnect.
    """
    optimizer   = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    best_acc    = 0.0
    start_epoch = 0

    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"] + 1
        best_acc    = ck["best_acc"]
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if device == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        logger.info(f"Resuming from epoch {start_epoch} (best_acc={best_acc:.4f})")

    if start_epoch >= max_epoch:
        logger.info(f"Already finished ({start_epoch} epochs).")
        return

    for epoch in range(start_epoch, max_epoch):
        model.train()
        total_loss = 0.0
        correct    = 0
        total      = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epoch}"):
            _, target, output = extract_fn(model, batch, device)
            loss = nn.CrossEntropyLoss()(output["clipwise_output"], target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (output["clipwise_output"].argmax(dim=1) == target).sum().item()
            total   += target.size(0)

        train_acc  = correct / total
        train_loss = total_loss / len(train_loader)

        model.eval()
        val_correct = 0
        val_total   = 0
        with torch.no_grad():
            for batch in val_loader:
                _, target, output = extract_fn(model, batch, device)
                val_correct += (output["clipwise_output"].argmax(dim=1) == target).sum().item()
                val_total   += target.size(0)
        val_acc = val_correct / val_total

        logger.info(f"Epoch {epoch+1}: loss={train_loss:.4f} train={train_acc:.4f} val={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_acc": val_acc}, ckpt_path)
            logger.info(f"  Saved best (val_acc={val_acc:.4f}) -> {ckpt_path}")

        if (epoch + 1) % 10 == 0 or epoch == max_epoch - 1:
            torch.save({
                "model":     model.state_dict(),
                "opt":       optimizer.state_dict(),
                "epoch":     epoch,
                "best_acc":  best_acc,
                "np_rng":    np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng":  torch.cuda.get_rng_state() if device == "cuda" else None,
            }, last_path)

    logger.info(f"Done. Best val_acc={best_acc:.4f}")


# ---------------------------------------------------------------------------
# Audio teacher
# ---------------------------------------------------------------------------
def train_audio_teacher():
    logger.info("=" * 60)
    logger.info("Training CNN10 Audio Teacher")
    logger.info("=" * 60)
    # S3D on 16 frames x 224 px does not fit a 16 GB T4 at batch 32 (CUDA OOM)
    video_bs = cfg.teacher_training.get("video_batch_size", batch_size)
    logger.info(f"S3D batch size: {video_bs}")
    train_loader, val_loader = make_loaders(num_frames=cfg.video.num_frames_teacher, bs=video_bs)
    frontend = Audio_Frontend(
        sample_rate=cfg.audio.sample_rate, window_size=cfg.audio.window_size,
        hop_size=cfg.audio.hop_size,       mel_bins=cfg.audio.mel_bins,
        fmin=cfg.audio.fmin,               fmax=cfg.audio.fmax,
    )
    model = AudioModel_pre_Cnn10(
        frontend=frontend, backbone=PANNS_Cnn10(classes_num=num_classes)
    )
    load_pretrained(model.audio_encoder, audio_teacher_pre, "CNN10 audio teacher")
    model = model.to(device)

    def extract_audio(model, batch, device):
        wav    = batch["waveform"].to(device)
        target = batch["target"].to(device)
        return wav, target, model(wav)

    train_model(model, train_loader, val_loader,
                ckpt_path=os.path.join(ckpt_dir, "audio_teacher_best.pt"),
                last_path=os.path.join(ckpt_dir, "audio_teacher_last.pt"),
                extract_fn=extract_audio)


# ---------------------------------------------------------------------------
# Video teacher
# ---------------------------------------------------------------------------
def train_video_teacher():
    logger.info("=" * 60)
    logger.info("Training S3D Video Teacher")
    logger.info("=" * 60)
    # S3D on 16 frames x 224 px does not fit a 16 GB T4 at batch 32 (CUDA OOM)
    video_bs = cfg.teacher_training.get("video_batch_size", batch_size)
    logger.info(f"S3D batch size: {video_bs}")
    train_loader, val_loader = make_loaders(num_frames=cfg.video.num_frames_teacher, bs=video_bs)
    model = VideoModel_Pre_S3D(backbone=S3D(classes_num=num_classes))
    load_pretrained(model.encoder, video_teacher_pre, "S3D video teacher")
    model = model.to(device)

    def extract_video(model, batch, device):
        video  = batch["video_form"].to(device)
        target = batch["target"].to(device)
        out    = model(video)
        if isinstance(out, tuple):
            out = {"clipwise_output": out[0]}
        return video, target, out

    train_model(model, train_loader, val_loader,
                ckpt_path=os.path.join(ckpt_dir, "video_teacher_best.pt"),
                last_path=os.path.join(ckpt_dir, "video_teacher_last.pt"),
                extract_fn=extract_video)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if args.teacher in ("audio", "both"):
        train_audio_teacher()
    if args.teacher in ("video", "both"):
        train_video_teacher()
