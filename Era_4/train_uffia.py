#!/usr/bin/env python3
# methods/m4_uffia/train_uffia.py
# Train the unified U-FFIA student model with modality dropout and knowledge distillation.
# Adapted from U-FFIA main_kl_unified.py with all bugs listed in README.md fixed.
#
# Bug fixes applied (see README.md change log for details):
#  1. self. used outside a class -> use local variable names
#  2. tasks.unified_kl_tasks (wrong name) -> inlined trainer function
#  3. Missing import torch.nn.functional as F -> added
#  4. models.VideoModel does not exist -> use VideoModel_Pre_S3D from video_model.py
#  5. Teachers never loaded with weights or frozen -> load ckpt, eval(), requires_grad_(False), no_grad()
#  6. KD temperature bug -> standard form: student/T, teacher/T, KL * T^2
#
# Usage:
#   python methods/m4_uffia/train_uffia.py [--config methods/m4_uffia/config.yaml]

import sys
import os
import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # Bug fix #3: was missing in original unified_kl_task.py
import torch.optim as optim
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train unified U-FFIA student model.")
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
os.makedirs(ckpt_dir, exist_ok=True)

seed = cfg.training.seed
batch_size = cfg.training.batch_size
max_epoch = cfg.training.max_epoch
lr = cfg.training.learning_rate
num_workers = cfg.training.num_workers
modality_dropout = cfg.training.modality_drop_prob
audio_dropout = cfg.training.audio_drop_prob
kd_temperature = cfg.training.kd_temperature   # Bug fix #6: temperature applied correctly below
kd_alpha = cfg.training.kd_alpha
num_classes = cfg.model.num_classes
num_frames_student = cfg.video.num_frames_student
num_frames_teacher = cfg.video.num_frames_teacher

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
        logging.FileHandler(os.path.join(log_dir, f"uffia_{int(time.time())}.log")),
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
from uffia.unified_model import Unified_Model
from uffia.audio_model import Audio_Frontend, AudioModel_pre_Cnn10
from uffia.video_model import VideoModel_Pre_S3D
from uffia.model_zoo.panns import PANNS_Cnn10
from uffia.model_zoo.S3D import S3D
from uffia.losses import get_loss_func

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Device: {device}")

# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
train_loader = get_dataloader(split_csv, "train", repo_root, cache_dir,
                              batch_size=batch_size, num_frames=num_frames_student,
                              num_workers=num_workers, drop_last=True)
val_loader = get_dataloader(split_csv, "val", repo_root, cache_dir,
                            batch_size=batch_size, num_frames=num_frames_student,
                            num_workers=num_workers)
test_loader = get_dataloader(split_csv, "test", repo_root, cache_dir,
                             batch_size=batch_size, num_frames=num_frames_student,
                             num_workers=num_workers)

logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

# ---------------------------------------------------------------------------
# Build student model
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
logger.info(f"Student model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ---------------------------------------------------------------------------
# Build and load teacher models  (Bug fix #5: load ckpt, eval, freeze)
# ---------------------------------------------------------------------------
frontend_teacher = Audio_Frontend(
    sample_rate=cfg.audio.sample_rate,
    window_size=cfg.audio.window_size,
    hop_size=cfg.audio.hop_size,
    mel_bins=cfg.audio.mel_bins,
    fmin=cfg.audio.fmin,
    fmax=cfg.audio.fmax,
)

# Audio teacher (CNN10) — Bug fix #4: original used models.VideoModel which doesn't exist
Pre_AudioModel = AudioModel_pre_Cnn10(
    frontend=frontend_teacher,
    backbone=PANNS_Cnn10(classes_num=num_classes),
)
audio_teacher_ckpt = cfg.model.audio_teacher_ckpt
if audio_teacher_ckpt and os.path.isfile(audio_teacher_ckpt):
    ckpt = torch.load(audio_teacher_ckpt, map_location=device)
    Pre_AudioModel.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded audio teacher from {audio_teacher_ckpt}")
else:
    logger.warning("audio_teacher_ckpt not set or not found — audio teacher uses random weights!")

Pre_AudioModel = Pre_AudioModel.to(device)
Pre_AudioModel.eval()                       # Bug fix #5: set eval mode
Pre_AudioModel.requires_grad_(False)        # Bug fix #5: freeze teacher

# Video teacher (S3D) — Bug fix #4: original used models.VideoModel which doesn't exist
Pre_VideoModel = VideoModel_Pre_S3D(backbone=S3D(classes_num=num_classes))
video_teacher_ckpt = cfg.model.video_teacher_ckpt
if video_teacher_ckpt and os.path.isfile(video_teacher_ckpt):
    ckpt = torch.load(video_teacher_ckpt, map_location=device)
    Pre_VideoModel.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded video teacher from {video_teacher_ckpt}")
else:
    logger.warning("video_teacher_ckpt not set or not found — video teacher uses random weights!")

Pre_VideoModel = Pre_VideoModel.to(device)
Pre_VideoModel.eval()                       # Bug fix #5
Pre_VideoModel.requires_grad_(False)        # Bug fix #5

# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------
loss_func = get_loss_func("clip_ce")
# KL divergence loss for knowledge distillation
soft_loss = nn.KLDivLoss(reduction="batchmean")

# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))

# ---------------------------------------------------------------------------
# KD loss helper (Bug fix #6: standard temperature form)
# ---------------------------------------------------------------------------
def kd_loss(student_logits, teacher_logits, T):
    """
    Standard knowledge distillation loss.
    Both student and teacher logits are divided by T.
    KL loss is multiplied by T^2 to preserve gradient scale.
    """
    student_log_soft = F.log_softmax(student_logits / T, dim=1)
    teacher_soft = F.softmax(teacher_logits / T, dim=1)
    return soft_loss(student_log_soft, teacher_soft) * (T ** 2)


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
def evaluate(model, loader, modality):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            if modality == "a":
                output = model(batch["waveform"].to(device), None, "a")
            elif modality == "v":
                output = model(None, batch["video_form"].to(device), "v")
            else:
                output = model(batch["waveform"].to(device), batch["video_form"].to(device), "av")
            preds = output["clipwise_output"].argmax(dim=1)
            correct += (preds == target).sum().item()
            total += target.size(0)
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Training loop (adapted from unified_kl_task.py with all bugs fixed)
# ---------------------------------------------------------------------------
best_acc_audio = 0.0
best_acc_video = 0.0
best_acc_av = 0.0
best_epoch_audio = 0
best_epoch_video = 0
best_epoch_av = 0

logger.info("Starting training...")

for epoch in range(max_epoch):
    model.train()
    mean_loss = 0.0

    for data_dict in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epoch}"):
        video_form = data_dict["video_form"].to(device)
        waveform = data_dict["waveform"].to(device)
        target = data_dict["target"].to(device)

        # Bug fix #1: use local variable names (original had self.Pre_AudioModel etc.)
        modality_drop_prob = np.random.random()
        audio_drop_prob = np.random.random()

        if modality_drop_prob < modality_dropout:
            if audio_drop_prob < audio_dropout:
                # Video-only branch
                video_output = model(None, video_form, "v")
                with torch.no_grad():  # Bug fix #5: teacher inference under no_grad
                    teacher_video_out = Pre_VideoModel(video_form)
                    # S3D returns (logits, embed) or dict; normalise
                    if isinstance(teacher_video_out, dict):
                        teacher_logits = teacher_video_out["clipwise_output"]
                    elif isinstance(teacher_video_out, tuple):
                        teacher_logits = teacher_video_out[0]
                    else:
                        teacher_logits = teacher_video_out

                # Bug fix #6: standard KD form
                kl_loss = kd_loss(video_output["clipwise_output"], teacher_logits, kd_temperature)
                target_dict = {"target": target}
                ce = loss_func(video_output, target_dict)
                loss = kd_alpha * ce + (1 - kd_alpha) * kl_loss

            else:
                # Audio-only branch
                audio_output = model(waveform, None, "a")
                with torch.no_grad():  # Bug fix #5
                    teacher_audio_out = Pre_AudioModel(waveform)
                    if isinstance(teacher_audio_out, dict):
                        teacher_logits = teacher_audio_out["clipwise_output"]
                    elif isinstance(teacher_audio_out, tuple):
                        teacher_logits = teacher_audio_out[0]
                    else:
                        teacher_logits = teacher_audio_out

                # Bug fix #6: standard KD form
                kl_loss = kd_loss(audio_output["clipwise_output"], teacher_logits, kd_temperature)
                target_dict = {"target": target}
                ce = loss_func(audio_output, target_dict)
                loss = kd_alpha * ce + (1 - kd_alpha) * kl_loss

        else:
            # AV branch (no KD for AV — same as original)
            av_output = model(waveform, video_form, "av")
            target_dict = {"target": target}
            loss = loss_func(av_output, target_dict)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        mean_loss += loss.item()

    epoch_loss = mean_loss / len(train_loader)
    logger.info(f"Epoch {epoch+1} loss: {epoch_loss:.4f}")

    # Validation
    val_acc_audio = evaluate(model, val_loader, "a")
    val_acc_video = evaluate(model, val_loader, "v")
    val_acc_av = evaluate(model, val_loader, "av")

    logger.info(f"  val_acc_audio={val_acc_audio:.4f} val_acc_video={val_acc_video:.4f} val_acc_av={val_acc_av:.4f}")

    if val_acc_audio > best_acc_audio:
        best_acc_audio = val_acc_audio
        best_epoch_audio = epoch + 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_acc": val_acc_audio},
                   os.path.join(ckpt_dir, "audio_best.pt"))
        logger.info(f"  Saved audio_best.pt (val_acc={val_acc_audio:.4f})")

    if val_acc_video > best_acc_video:
        best_acc_video = val_acc_video
        best_epoch_video = epoch + 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_acc": val_acc_video},
                   os.path.join(ckpt_dir, "video_best.pt"))
        logger.info(f"  Saved video_best.pt (val_acc={val_acc_video:.4f})")

    if val_acc_av > best_acc_av:
        best_acc_av = val_acc_av
        best_epoch_av = epoch + 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_acc": val_acc_av},
                   os.path.join(ckpt_dir, "av_best.pt"))
        logger.info(f"  Saved av_best.pt (val_acc={val_acc_av:.4f})")

logger.info(f"Best audio acc: {best_acc_audio:.4f} at epoch {best_epoch_audio}")
logger.info(f"Best video acc: {best_acc_video:.4f} at epoch {best_epoch_video}")
logger.info(f"Best AV acc:    {best_acc_av:.4f} at epoch {best_epoch_av}")
