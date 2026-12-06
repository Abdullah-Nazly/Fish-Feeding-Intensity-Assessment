# Era_4/data.py
# Dataset class for U-FFIA (Era 4).
# Reads splits/split.csv via common.data_utils.load_split.
# Label order: none=0, weak=1, middle=2, strong=3  (our repo standard)
# Original U-FFIA label order was: none=0, strong=1, middle=2, weak=3
# Mapping is applied here in label_to_idx.

import sys
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Label mapping (our repo order)
# ---------------------------------------------------------------------------
CLASSES = ["none", "weak", "middle", "strong"]
label_to_idx = {c: i for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------------------
# Path resolver
# ---------------------------------------------------------------------------
def _resolve_path(csv_path, root, media_type):
    """
    Resolve a path from split.csv to an absolute path under data_root.
    Works whether csv_path is an absolute path (from our repo) or a relative one.
    """
    marker = f"/data/raw/{media_type}/"
    rel = str(csv_path).replace("\\", "/")
    if marker in rel:
        rel = rel.split(marker, 1)[1]
    return Path(root) / "data" / "raw" / media_type / rel


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class UFFFIADataset(Dataset):
    """
    PyTorch Dataset for U-FFIA (Era 4).

    Loads preprocessed tensors from cache_dir/{clip_id}.pt.
    Each cache file contains:
        {"audio": tensor(samples,), "frames": tensor(T, C, H, W) uint8, "label": int}

    Args:
        split_csv:          path to splits/split.csv
        subset:             "train", "val", "test", or None for all
        repo_root:          absolute path to the repo root
        cache_dir:          absolute path to cache directory
        num_frames:         frames to give to the student (default 4)
        num_frames_teacher: if set, also return this many frames for the
                            video teacher as "video_form_teacher" in the batch
    """

    def __init__(self, split_csv, subset, repo_root, cache_dir,
                 num_frames=4, num_frames_teacher=None):
        super().__init__()

        sys.path.insert(0, str(Path(repo_root)))
        from common.data_utils import load_split

        self.df = load_split(split_csv, subset=subset)
        self.repo_root = Path(repo_root)
        self.cache_dir = Path(cache_dir)
        self.num_frames = num_frames
        self.num_frames_teacher = num_frames_teacher

    def __len__(self):
        return len(self.df)

    def _sample_frames(self, frames, n):
        """Uniformly sample n frames from a (T, C, H, W) tensor."""
        T = frames.shape[0]
        if T >= n:
            indices = torch.linspace(0, T - 1, n).long()
            return frames[indices]
        # Pad with last frame if needed
        pad = frames[-1:].expand(n - T, -1, -1, -1)
        return torch.cat([frames, pad], dim=0)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip_id   = row["clip_id"]
        label_str = row["label"]
        label_idx = label_to_idx[label_str]

        cache_path = self.cache_dir / f"{clip_id}.pt"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Cache file not found: {cache_path}\n"
                f"Run cache_inputs.py first:\n"
                f"  python Era_4/cache_inputs.py"
            )

        data = torch.load(cache_path, weights_only=True)
        audio  = data["audio"]   # (samples,)
        frames = data["frames"]  # (T, C, H, W) — may be uint8 or float32

        # Handle uint8 cache (saves ~11 GB vs float32)
        if frames.dtype == torch.uint8:
            frames = frames.float() / 255.0

        student_frames = self._sample_frames(frames, self.num_frames)

        item = {
            "waveform":   audio,
            "video_form": student_frames,
            "target":     torch.tensor(label_idx, dtype=torch.long),
            "clip_id":    clip_id,
        }

        if self.num_frames_teacher is not None:
            item["video_form_teacher"] = self._sample_frames(frames, self.num_frames_teacher)

        return item


def get_dataloader(split_csv, subset, repo_root, cache_dir, batch_size,
                   num_frames=4, num_frames_teacher=None,
                   num_workers=4, shuffle=None, drop_last=False):
    """
    Convenience wrapper to get a DataLoader.

    If num_frames_teacher is set, each batch will contain both
    "video_form" (student, num_frames) and "video_form_teacher" (num_frames_teacher).
    """
    if shuffle is None:
        shuffle = (subset == "train")

    dataset = UFFFIADataset(
        split_csv=split_csv,
        subset=subset,
        repo_root=repo_root,
        cache_dir=cache_dir,
        num_frames=num_frames,
        num_frames_teacher=num_frames_teacher,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
    )
