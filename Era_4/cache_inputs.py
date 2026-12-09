#!/usr/bin/env python3
# Era_4/cache_inputs.py
# One-off preprocessing: convert raw audio + video clips into tensors saved to cache_dir.
# Frames are stored as uint8 (~3.5 GB total) rather than float32 (~14 GB).
# Run this ONCE before training. It is resumable (skips existing files).
#
# Usage:
#   python Era_4/cache_inputs.py --config Era_4/config.yaml \
#       --repo_root /path/to/repo --data_root /path/to/data --cache_dir /path/to/cache

import sys
import os
import argparse
from pathlib import Path

import torch
import numpy as np

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Preprocess audio+video clips into tensors.")
parser.add_argument("--config",    default="Era_4/config.yaml")
parser.add_argument("--repo_root", default="")
parser.add_argument("--data_root", default="",
                    help="Root that contains data/raw/audio and data/raw/video")
parser.add_argument("--cache_dir", default="",
                    help="Directory where per-clip .pt files are written")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
from omegaconf import OmegaConf

cfg = OmegaConf.load(args.config)
repo_root  = args.repo_root or cfg.repo_root or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
data_root  = args.data_root or cfg.data_root or repo_root
cache_dir  = args.cache_dir or cfg.cache_dir or os.path.join(repo_root, "data", "cache", "era4")
split_csv  = os.path.join(repo_root, cfg.split_csv)

num_frames  = max(cfg.video.num_frames_student, cfg.video.num_frames_teacher)
image_size  = cfg.video.image_size
sample_rate = cfg.audio.sample_rate

os.makedirs(cache_dir, exist_ok=True)
sys.path.insert(0, repo_root)

# ---------------------------------------------------------------------------
# Load split
# ---------------------------------------------------------------------------
from common.data_utils import load_split

df = load_split(split_csv, subset=None)
print(f"Total clips to process: {len(df)}")
print(f"Cache directory: {cache_dir}")
print(f"Storing {num_frames} frames per clip as uint8 (~2.4 MB/clip, ~3.5 GB total)")


def _resolve_path(csv_path, root, media_type):
    marker = f"/data/raw/{media_type}/"
    rel = str(csv_path).replace("\\", "/")
    if marker in rel:
        rel = rel.split(marker, 1)[1]
    return Path(root) / "data" / "raw" / media_type / rel


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------
def load_audio(audio_path, target_sr):
    try:
        import soundfile as sf
        waveform, sr = sf.read(str(audio_path))
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        waveform = waveform.astype(np.float32)
        if sr != target_sr:
            try:
                import librosa
                waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
            except ImportError:
                raise ImportError(
                    f"Sample rate mismatch ({sr} vs {target_sr}). "
                    "Install librosa: pip install librosa"
                )
        return torch.from_numpy(waveform)
    except Exception as e:
        raise RuntimeError(f"Failed to load audio {audio_path}: {e}")


# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------
def load_video_frames(video_path, num_frames, image_size):
    """
    Load video and extract num_frames uniformly sampled frames.
    Returns tensor (num_frames, C, H, W) float32 in [0, 1].
    """
    try:
        import decord
        decord.bridge.set_bridge("torch")
        vr = decord.VideoReader(str(video_path))
        total = len(vr)
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        frames = vr.get_batch(indices).float() / 255.0   # (T, H, W, C)
        frames = frames.permute(0, 3, 1, 2)              # (T, C, H, W)
        if frames.shape[2] != image_size or frames.shape[3] != image_size:
            import torch.nn.functional as F
            frames = F.interpolate(frames, size=(image_size, image_size),
                                   mode="bilinear", align_corners=False)
        return frames
    except ImportError:
        pass

    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = set(np.linspace(0, total - 1, num_frames, dtype=int).tolist())
        frames_list = []
        fi = 0
        while cap.isOpened() and len(frames_list) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if fi in wanted:
                frame = cv2.resize(frame, (image_size, image_size))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_list.append(frame)
            fi += 1
        cap.release()
        if not frames_list:
            raise RuntimeError("No frames extracted")
        while len(frames_list) < num_frames:
            frames_list.append(frames_list[-1])
        arr = np.stack(frames_list[:num_frames]).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(0, 3, 1, 2)
    except ImportError:
        raise ImportError(
            "Neither decord nor cv2 available. "
            "Install one: pip install decord  or  pip install opencv-python"
        )


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------
CLASSES = ["none", "weak", "middle", "strong"]

skipped = 0
processed = 0
errors = 0

for i, row in df.iterrows():
    clip_id        = row["clip_id"]
    label_str      = row["label"]
    audio_path_csv = row["audio_path"]
    video_path_csv = row["video_path"]

    out_path = Path(cache_dir) / f"{clip_id}.pt"
    if out_path.exists():
        skipped += 1
        continue

    audio_path = _resolve_path(audio_path_csv, data_root, "audio")
    video_path = _resolve_path(video_path_csv, data_root, "video")
    label_idx  = CLASSES.index(label_str)

    try:
        audio  = load_audio(audio_path, sample_rate)
        frames = load_video_frames(video_path, num_frames, image_size)

        # Store frames as uint8 to cut cache size from ~14 GB to ~3.5 GB
        frames_uint8 = (frames * 255).byte()

        torch.save({"audio": audio, "frames": frames_uint8, "label": label_idx}, out_path)
        processed += 1

        if processed % 50 == 0:
            print(f"  [{processed + skipped}/{len(df)}] done ({processed} new, {skipped} skipped, {errors} errors)")

    except Exception as e:
        print(f"  ERROR clip {clip_id}: {e}")
        errors += 1

print(f"\nDone. Processed: {processed}, Skipped: {skipped}, Errors: {errors}")
print(f"Cache: {cache_dir}")
