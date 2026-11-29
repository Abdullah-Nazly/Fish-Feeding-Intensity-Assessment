#!/usr/bin/env python3
# methods/m4_uffia/train_teachers.py
# Train CNN10 audio teacher and S3D video teacher on our train split.
# Teachers are trained independently and saved to checkpoint_dir.
#
# Usage:
#   python methods/m4_uffia/train_teachers.py [--config methods/m4_uffia/config.yaml]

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
parser.add_argument("--config", default="methods/m4_uffia/config.yaml")
parser.add_argument("--repo_root", default="")
parser.add_argument("--teacher", choices=["audio", "video", "both"], default="both",
                    help="Which teacher to train")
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
os.makedirs(ckpt_dir, exist_ok=True)

seed = cfg.teacher_training.seed
batch_size = cfg.teacher_training.batch_size
max_epoch = cfg.teacher_training.max_epoch
lr = cfg.teacher_training.learning_rate
num_workers = cfg.teacher_training.num_workers
num_classes = cfg.model.num_classes

torch.manual_seed(seed)
np.random.seed(seed)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
log_dir = os.path.join(repo_root, cfg.results_dir, "logs")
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
# Data loaders
# ---------------------------------------------------------------------------
def make_loaders(num_frames):
    train_loader = get_dataloader(split_csv, "train", repo_root, cache_dir,
                                  batch_size=batch_size, num_frames=num_frames,
                                  num_workers=num_workers, drop_last=True)
    val_loader = get_dataloader(split_csv, "val", repo_root, cache_dir,
                                batch_size=batch_size, num_frames=num_frames,
                                num_workers=num_workers)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Generic training loop
# ---------------------------------------------------------------------------
def train_model(model, train_loader, val_loader, modality, ckpt_path, extract_fn):
    """
    Generic training loop.
    extract_fn(batch) -> (input_tensor, target_tensor, output_dict)
    """
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    best_acc = 0.0

    for epoch in range(max_epoch):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epoch} train"):
            input_t, target, output = extract_fn(model, batch, device)
            loss = nn.CrossEntropyLoss()(output['clipwise_output'], target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = output['clipwise_output'].argmax(dim=1)
            correct += (preds == target).sum().item()
            total += target.size(0)

        train_acc = correct / total
        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                _, target, output = extract_fn(model, batch, device)
                preds = output['clipwise_output'].argmax(dim=1)
                val_correct += (preds == target).sum().item()
                val_total += target.size(0)
        val_acc = val_correct / val_total

        logger.info(f"Epoch {epoch+1}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
            }, ckpt_path)
            logger.info(f"  Saved best model (val_acc={val_acc:.4f}) -> {ckpt_path}")

    logger.info(f"Training complete. Best val_acc={best_acc:.4f}")


# ---------------------------------------------------------------------------
# Audio teacher
# ---------------------------------------------------------------------------
def train_audio_teacher():
    logger.info("=" * 60)
    logger.info("Training CNN10 Audio Teacher")
    logger.info("=" * 60)

    train_loader, val_loader = make_loaders(num_frames=cfg.video.num_frames_teacher)

    frontend = Audio_Frontend(
        sample_rate=cfg.audio.sample_rate,
        window_size=cfg.audio.window_size,
        hop_size=cfg.audio.hop_size,
        mel_bins=cfg.audio.mel_bins,
        fmin=cfg.audio.fmin,
        fmax=cfg.audio.fmax,
    )
    cnn10_backbone = PANNS_Cnn10(classes_num=num_classes)
    audio_teacher = AudioModel_pre_Cnn10(frontend=frontend, backbone=cnn10_backbone)
    audio_teacher = audio_teacher.to(device)

    def extract_audio(model, batch, device):
        waveform = batch["waveform"].to(device)
        target = batch["target"].to(device)
        output = model(waveform)
        return waveform, target, output

    ckpt_path = os.path.join(ckpt_dir, "audio_teacher_best.pt")
    train_model(audio_teacher, train_loader, val_loader, "a", ckpt_path, extract_audio)


# ---------------------------------------------------------------------------
# Video teacher
# ---------------------------------------------------------------------------
def train_video_teacher():
    logger.info("=" * 60)
    logger.info("Training S3D Video Teacher")
    logger.info("=" * 60)

    train_loader, val_loader = make_loaders(num_frames=cfg.video.num_frames_teacher)

    s3d_backbone = S3D(classes_num=num_classes)
    video_teacher = VideoModel_Pre_S3D(backbone=s3d_backbone)
    video_teacher = video_teacher.to(device)

    def extract_video(model, batch, device):
        video = batch["video_form"].to(device)
        target = batch["target"].to(device)
        output = model(video)
        # S3D returns (logits, video_embed) tuple; wrap in dict
        if isinstance(output, tuple):
            output = {"clipwise_output": output[0]}
        return video, target, output

    ckpt_path = os.path.join(ckpt_dir, "video_teacher_best.pt")
    train_model(video_teacher, train_loader, val_loader, "v", ckpt_path, extract_video)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if args.teacher in ("audio", "both"):
        train_audio_teacher()
    if args.teacher in ("video", "both"):
        train_video_teacher()
