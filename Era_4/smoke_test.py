#!/usr/bin/env python3
# methods/m4_uffia/smoke_test.py
# CPU-only forward pass test for the U-FFIA student model.
# Does NOT require GPU, real data, or pretrained weights.
#
# Usage:
#   python methods/m4_uffia/smoke_test.py

import sys
import os

# Add method directory to path so uffia package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Minimal frontend stub (avoids torchlibrosa dependency for smoke test)
# ---------------------------------------------------------------------------
class DummyFrontend(nn.Module):
    """
    Stub frontend that returns a fixed-size log-mel tensor without torchlibrosa.
    Shape: (batch, 1, 128, 128) — same as Audio_Frontend output for 2s at 64kHz.
    """
    def forward(self, x):
        B = x.shape[0]
        return torch.zeros(B, 1, 128, 128)


# ---------------------------------------------------------------------------
# Import model components
# ---------------------------------------------------------------------------
from uffia.model_zoo.Unified_model import Unified_model
from uffia.model_zoo.MobileNetV2 import MobileNetV2
from uffia.audio_model import AudioModel_MV2
from uffia.losses import get_loss_func

# ---------------------------------------------------------------------------
# Configuration matching config.yaml defaults
# ---------------------------------------------------------------------------
NUM_CLASSES = 4
BATCH_SIZE = 2
FRAMES = 4            # paper: 4 frames for student
IMAGE_SIZE = 224
AUDIO_SAMPLES = 128000  # 2s at 64kHz

# ---------------------------------------------------------------------------
# Build models
# ---------------------------------------------------------------------------
print("Building models on CPU...")

frontend = DummyFrontend()
mv2_backbone = MobileNetV2(classes_num=NUM_CLASSES)
audio_model = AudioModel_MV2(frontend_pre=frontend, backbone_pre=mv2_backbone)

unified = Unified_model(
    image_size=IMAGE_SIZE,
    image_patch_size=16,
    frames=FRAMES,
    frame_patch_size=1,
    num_classes=NUM_CLASSES,
    dim=768,
    depth=6,
    heads=8,
    mlp_dim=1024,
    dropout=0.1,
    emb_dropout=0.1,
    cross_attention=True,
)

# ---------------------------------------------------------------------------
# Dummy inputs
# ---------------------------------------------------------------------------
audio_input = torch.randn(BATCH_SIZE, AUDIO_SAMPLES)       # (2, 128000)
video_input = torch.randn(BATCH_SIZE, FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)  # (2, 4, 3, 224, 224)

# ---------------------------------------------------------------------------
# Audio-only forward pass
# ---------------------------------------------------------------------------
print("Testing modality='a' ...")
audio_model.eval()
unified.eval()
with torch.no_grad():
    _, audio_embed = audio_model(audio_input)       # (2, T*M, 1024) from MobileNetV2
    # Unified_model expects audio_embed for 'a' mode
    out_a = unified(audio_embed, None, 'a')
assert out_a.shape == (BATCH_SIZE, NUM_CLASSES), f"Expected ({BATCH_SIZE}, {NUM_CLASSES}), got {out_a.shape}"
print(f"  audio output shape: {out_a.shape}  OK")

# ---------------------------------------------------------------------------
# Video-only forward pass
# ---------------------------------------------------------------------------
print("Testing modality='v' ...")
# Unified_model expects (B, C, T, H, W); data.py provides (B, T, C, H, W)
video_for_unified = video_input.transpose(2, 1)  # (2, 3, 4, 224, 224)
with torch.no_grad():
    out_v = unified(None, video_for_unified, 'v')
assert out_v.shape == (BATCH_SIZE, NUM_CLASSES), f"Expected ({BATCH_SIZE}, {NUM_CLASSES}), got {out_v.shape}"
print(f"  video output shape: {out_v.shape}  OK")

# ---------------------------------------------------------------------------
# Audio-video forward pass
# ---------------------------------------------------------------------------
print("Testing modality='av' ...")
with torch.no_grad():
    out_av = unified(audio_embed, video_for_unified, 'av')
assert out_av.shape == (BATCH_SIZE, NUM_CLASSES), f"Expected ({BATCH_SIZE}, {NUM_CLASSES}), got {out_av.shape}"
print(f"  av output shape: {out_av.shape}  OK")

# ---------------------------------------------------------------------------
# KD loss step (dummy teacher = simple linear, same output shape)
# ---------------------------------------------------------------------------
print("Testing KD loss step ...")

class DummyTeacher(nn.Module):
    def forward(self, x):
        B = x.shape[0]
        return torch.randn(B, NUM_CLASSES)

dummy_audio_teacher = DummyTeacher()
dummy_video_teacher = DummyTeacher()
kd_T = 2.5
soft_loss = nn.KLDivLoss(reduction="batchmean")

# Audio KD step
student_logits = out_a
with torch.no_grad():
    teacher_logits = dummy_audio_teacher(audio_input)

student_log_soft = F.log_softmax(student_logits / kd_T, dim=1)
teacher_soft = F.softmax(teacher_logits / kd_T, dim=1)
kd = soft_loss(student_log_soft, teacher_soft) * (kd_T ** 2)

target = torch.zeros(BATCH_SIZE, dtype=torch.long)
ce = F.cross_entropy(student_logits, target)
alpha = 0.5
loss = alpha * ce + (1 - alpha) * kd

# Backprop through student only
loss.backward()
print(f"  KD loss={kd.item():.4f} CE loss={ce.item():.4f} total={loss.item():.4f}  OK")

# ---------------------------------------------------------------------------
# Final assertion
# ---------------------------------------------------------------------------
assert out_a.shape == (BATCH_SIZE, NUM_CLASSES)
assert out_v.shape == (BATCH_SIZE, NUM_CLASSES)
assert out_av.shape == (BATCH_SIZE, NUM_CLASSES)

print("\nsmoke_test PASSED")
