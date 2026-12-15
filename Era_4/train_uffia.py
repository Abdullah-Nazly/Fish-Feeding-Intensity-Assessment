#!/usr/bin/env python3
# Era_4/train_uffia.py
# Train the unified U-FFIA student model with modality dropout and knowledge distillation.
# Adapted from U-FFIA main_kl_unified.py with all bugs listed in README.md fixed.
# Resumes automatically from last checkpoint after a disconnect.
#
# Bug fixes applied (see README.md change log):
#  1. self. used outside a class -> use local variable names
#  2. tasks.unified_kl_tasks (wrong name) -> inlined trainer function
#  3. Missing import torch.nn.functional as F -> added
#  4. models.VideoModel does not exist -> use VideoModel_Pre_S3D from video_model.py
#  5. Teachers never loaded with weights or frozen -> load ckpt, eval(), requires_grad_(False), no_grad()
#  6. KD temperature bug -> standard form: student/T, teacher/T, KL * T^2
#
# Usage:
#   python Era_4/train_uffia.py --config Era_4/config.yaml \
#       --repo_root /path/to/repo --cache_dir /path/to/cache \
#       --ckpt_dir /path/to/checkpoints --audio_pretrained /path/to/MobileNetV2.pth

import sys
import os
import argparse
import logging
import time
from pathlib import Path

# Reduce GPU memory fragmentation on the 15 GB Colab T4 (must be set before CUDA starts)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train unified U-FFIA student model.")
parser.add_argument("--config",           default="Era_4/config.yaml")
parser.add_argument("--repo_root",        default="")
parser.add_argument("--data_root",        default="")
parser.add_argument("--cache_dir",        default="")
parser.add_argument("--ckpt_dir",         default="")
parser.add_argument("--audio_pretrained", default="",
                    help="Path to PANNs MobileNetV2.pth for the student audio backbone")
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

seed               = cfg.training.seed
batch_size         = cfg.training.batch_size
max_epoch          = cfg.training.max_epoch
lr                 = cfg.training.learning_rate
num_workers        = cfg.training.num_workers
modality_dropout   = cfg.training.modality_drop_prob
audio_dropout      = cfg.training.audio_drop_prob
kd_temperature     = cfg.training.kd_temperature
kd_alpha           = cfg.training.kd_alpha
save_every         = cfg.training.get("save_every", 10)
num_classes        = cfg.model.num_classes
num_frames_student = cfg.video.num_frames_student
num_frames_teacher = cfg.video.num_frames_teacher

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
# train_loader returns both student frames (num_frames_student) and
# teacher frames (num_frames_teacher) to fix the frame count mismatch
# ---------------------------------------------------------------------------
train_loader = get_dataloader(split_csv, "train", repo_root, cache_dir,
                              batch_size=batch_size, num_frames=num_frames_student,
                              num_frames_teacher=num_frames_teacher,
                              num_workers=num_workers, drop_last=True)
val_loader   = get_dataloader(split_csv, "val",  repo_root, cache_dir,
                              batch_size=batch_size, num_frames=num_frames_student,
                              num_workers=num_workers)
test_loader  = get_dataloader(split_csv, "test", repo_root, cache_dir,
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
).to(device)
logger.info(f"Student parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Load PANNs MobileNetV2 pretrained weights into student's audio backbone
audio_pretrained = args.audio_pretrained or cfg.model.audio_pretrained
if audio_pretrained and os.path.isfile(audio_pretrained):
    ckpt = torch.load(audio_pretrained, map_location="cpu")
    state = ckpt.get("model", ckpt)
    # Drop output head and frontend layers (shapes don't match our config)
    skip = {"fc_audioset", "bn0", "spectrogram_extractor", "logmel_extractor"}
    own = model.MV2.state_dict()
    # keep only tensors whose name and shape match (a shape mismatch would crash load_state_dict)
    filtered = {k: v for k, v in state.items()
                if not any(k.startswith(s) or s in k for s in skip)
                and k in own and own[k].shape == v.shape}
    missing, unexpected = model.MV2.load_state_dict(filtered, strict=False)
    logger.info(f"Loaded PANNs MobileNetV2 from {audio_pretrained}. "
                f"Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")
else:
    logger.warning("audio_pretrained not set or not found — MobileNetV2 starts from random weights")

# ---------------------------------------------------------------------------
# Build teacher models (Bug fix #5: load ckpt, eval, freeze)
# ---------------------------------------------------------------------------
frontend_teacher = Audio_Frontend(
    sample_rate=cfg.audio.sample_rate,
    window_size=cfg.audio.window_size,
    hop_size=cfg.audio.hop_size,
    mel_bins=cfg.audio.mel_bins,
    fmin=cfg.audio.fmin,
    fmax=cfg.audio.fmax,
)
Pre_AudioModel = AudioModel_pre_Cnn10(
    frontend=frontend_teacher,
    backbone=PANNS_Cnn10(classes_num=num_classes),
)
audio_teacher_ckpt = cfg.model.audio_teacher_ckpt or os.path.join(ckpt_dir, "audio_teacher_best.pt")
if os.path.isfile(audio_teacher_ckpt):
    ck = torch.load(audio_teacher_ckpt, map_location=device)
    Pre_AudioModel.load_state_dict(ck["model_state_dict"])
    logger.info(f"Loaded audio teacher from {audio_teacher_ckpt}")
else:
    logger.warning(f"audio_teacher_ckpt not found at {audio_teacher_ckpt} — random weights")

Pre_AudioModel = Pre_AudioModel.to(device)
Pre_AudioModel.eval()
Pre_AudioModel.requires_grad_(False)

Pre_VideoModel = VideoModel_Pre_S3D(backbone=S3D(classes_num=num_classes))
video_teacher_ckpt = cfg.model.video_teacher_ckpt or os.path.join(ckpt_dir, "video_teacher_best.pt")
if os.path.isfile(video_teacher_ckpt):
    ck = torch.load(video_teacher_ckpt, map_location=device)
    Pre_VideoModel.load_state_dict(ck["model_state_dict"])
    logger.info(f"Loaded video teacher from {video_teacher_ckpt}")
else:
    logger.warning(f"video_teacher_ckpt not found at {video_teacher_ckpt} — random weights")

Pre_VideoModel = Pre_VideoModel.to(device)
Pre_VideoModel.eval()
Pre_VideoModel.requires_grad_(False)

# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------
loss_func = get_loss_func("clip_ce")
soft_loss = nn.KLDivLoss(reduction="batchmean")

# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))

# ---------------------------------------------------------------------------
# KD loss helper (Bug fix #6: standard temperature form)
# ---------------------------------------------------------------------------
def kd_loss(student_logits, teacher_logits, T):
    """Both logits divided by T; loss scaled by T² to preserve gradient magnitude."""
    return soft_loss(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
    ) * (T ** 2)


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
def evaluate(model, loader, modality):
    model.eval()
    correct = 0
    total   = 0
    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            if modality == "a":
                out = model(batch["waveform"].to(device), None, "a")
            elif modality == "v":
                out = model(None, batch["video_form"].to(device), "v")
            else:
                out = model(batch["waveform"].to(device), batch["video_form"].to(device), "av")
            correct += (out["clipwise_output"].argmax(dim=1) == target).sum().item()
            total   += target.size(0)
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Resume from last checkpoint if available
# ---------------------------------------------------------------------------
LAST_CKPT = os.path.join(ckpt_dir, "uffia_last.pt")
start_epoch      = 0
best_acc_audio   = 0.0
best_acc_video   = 0.0
best_acc_av      = 0.0
best_epoch_audio = 0
best_epoch_video = 0
best_epoch_av    = 0

if os.path.exists(LAST_CKPT):
    ck = torch.load(LAST_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["opt"])
    start_epoch      = ck["epoch"] + 1
    best_acc_audio   = ck["best_acc_audio"]
    best_acc_video   = ck["best_acc_video"]
    best_acc_av      = ck["best_acc_av"]
    best_epoch_audio = ck["best_epoch_audio"]
    best_epoch_video = ck["best_epoch_video"]
    best_epoch_av    = ck["best_epoch_av"]
    np.random.set_state(ck["np_rng"])
    torch.set_rng_state(ck["torch_rng"].cpu())
    if device == "cuda" and ck.get("cuda_rng") is not None:
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    logger.info(f"Resuming from epoch {start_epoch} "
                f"(best a={best_acc_audio:.4f} v={best_acc_video:.4f} av={best_acc_av:.4f})")

if start_epoch >= max_epoch:
    logger.info("Training already complete.")
    sys.exit(0)

# ---------------------------------------------------------------------------
# Training loop (adapted from unified_kl_task.py with all bugs fixed)
# ---------------------------------------------------------------------------
logger.info(f"Starting training from epoch {start_epoch + 1} / {max_epoch}")

for epoch in range(start_epoch, max_epoch):
    model.train()
    mean_loss = 0.0

    for data_dict in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epoch}"):
        video_form         = data_dict["video_form"].to(device)          # (B, 4, C, H, W) student
        video_form_teacher = data_dict["video_form_teacher"].to(device)  # (B,16, C, H, W) teacher
        waveform           = data_dict["waveform"].to(device)
        target             = data_dict["target"].to(device)

        # Bug fix #1: use local variable names (original had self.Pre_AudioModel etc.)
        modality_drop_prob = np.random.random()
        audio_drop_prob    = np.random.random()

        if modality_drop_prob < modality_dropout:
            if audio_drop_prob < audio_dropout:
                # Video-only branch — teacher receives its own frame count (Bug fix: frame mismatch)
                video_output = model(None, video_form, "v")
                # teacher under no_grad, in half precision to save GPU memory (S3D, 16 frames)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    teacher_out = Pre_VideoModel(video_form_teacher)
                    if isinstance(teacher_out, dict):
                        teacher_logits = teacher_out["clipwise_output"]
                    elif isinstance(teacher_out, tuple):
                        teacher_logits = teacher_out[0]
                    else:
                        teacher_logits = teacher_out
                kl   = kd_loss(video_output["clipwise_output"], teacher_logits.float(), kd_temperature)
                ce   = loss_func(video_output, {"target": target})
                loss = kd_alpha * ce + (1 - kd_alpha) * kl
            else:
                # Audio-only branch
                audio_output = model(waveform, None, "a")
                with torch.no_grad():
                    teacher_out = Pre_AudioModel(waveform)
                    if isinstance(teacher_out, dict):
                        teacher_logits = teacher_out["clipwise_output"]
                    elif isinstance(teacher_out, tuple):
                        teacher_logits = teacher_out[0]
                    else:
                        teacher_logits = teacher_out
                kl   = kd_loss(audio_output["clipwise_output"], teacher_logits, kd_temperature)
                ce   = loss_func(audio_output, {"target": target})
                loss = kd_alpha * ce + (1 - kd_alpha) * kl
        else:
            # AV branch (no KD — same as original)
            av_output = model(waveform, video_form, "av")
            loss = loss_func(av_output, {"target": target})

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        mean_loss += loss.item()

    epoch_loss = mean_loss / len(train_loader)
    logger.info(f"Epoch {epoch+1} loss: {epoch_loss:.4f}")

    val_acc_audio = evaluate(model, val_loader, "a")
    val_acc_video = evaluate(model, val_loader, "v")
    val_acc_av    = evaluate(model, val_loader, "av")
    logger.info(f"  val a={val_acc_audio:.4f} v={val_acc_video:.4f} av={val_acc_av:.4f}")

    if val_acc_audio > best_acc_audio:
        best_acc_audio   = val_acc_audio
        best_epoch_audio = epoch + 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_acc": val_acc_audio},
                   os.path.join(ckpt_dir, "audio_best.pt"))

    if val_acc_video > best_acc_video:
        best_acc_video   = val_acc_video
        best_epoch_video = epoch + 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_acc": val_acc_video},
                   os.path.join(ckpt_dir, "video_best.pt"))

    if val_acc_av > best_acc_av:
        best_acc_av   = val_acc_av
        best_epoch_av = epoch + 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_acc": val_acc_av},
                   os.path.join(ckpt_dir, "av_best.pt"))

    # Save last checkpoint for resume every `save_every` epochs and at the final epoch.
    # It overwrites the same file (uffia_last.pt) each time.
    if (epoch + 1) % save_every == 0 or epoch == max_epoch - 1:
        torch.save({
            "model":           model.state_dict(),
            "opt":             optimizer.state_dict(),
            "epoch":           epoch,
            "best_acc_audio":  best_acc_audio,
            "best_acc_video":  best_acc_video,
            "best_acc_av":     best_acc_av,
            "best_epoch_audio": best_epoch_audio,
            "best_epoch_video": best_epoch_video,
            "best_epoch_av":    best_epoch_av,
            "np_rng":          np.random.get_state(),
            "torch_rng":       torch.get_rng_state(),
            "cuda_rng":        torch.cuda.get_rng_state() if device == "cuda" else None,
        }, LAST_CKPT)

logger.info(f"Best audio acc: {best_acc_audio:.4f} at epoch {best_epoch_audio}")
logger.info(f"Best video acc: {best_acc_video:.4f} at epoch {best_epoch_video}")
logger.info(f"Best AV acc:    {best_acc_av:.4f}    at epoch {best_epoch_av}")
