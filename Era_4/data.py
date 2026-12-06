# methods/m4_uffia/data.py
# Dataset class for M4 U-FFIA method.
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

    Args:
        csv_path: path string as stored in split.csv
        root: data_root (repo root or Drive mount)
        media_type: "audio" or "video"
    Returns:
        Path object pointing to the actual file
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
    PyTorch Dataset for U-FFIA (M4).

    Loads preprocessed tensors from cache_dir/{clip_id}.pt
    Each cache file contains:
        {"audio": tensor(samples,), "frames": tensor(T, C, H, W), "label": int}

    Args:
        split_csv: path to splits/split.csv
        subset: "train", "val", "test", or None for all
        repo_root: absolute path to the repo root
        cache_dir: absolute path to cache directory
        num_frames: number of frames to use from cached frames tensor
    """

    def __init__(self, split_csv, subset, repo_root, cache_dir, num_frames=4):
        super().__init__()

        # Import common data_utils from repo root
        sys.path.insert(0, str(Path(repo_root)))
        from common.data_utils import load_split

        self.df = load_split(split_csv, subset=subset)
        self.repo_root = Path(repo_root)
        self.cache_dir = Path(cache_dir)
        self.num_frames = num_frames

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip_id = row["clip_id"]
        label_str = row["label"]
        label_idx = label_to_idx[label_str]

        cache_path = self.cache_dir / f"{clip_id}.pt"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Cache file not found: {cache_path}\n"
                f"Run cache_inputs.py first to preprocess the data:\n"
                f"  python methods/m4_uffia/cache_inputs.py"
            )

        data = torch.load(cache_path, weights_only=True)
        audio = data["audio"]          # (samples,)
        frames = data["frames"]        # (T, C, H, W)
        cached_label = data["label"]   # int

        # Subsample frames to num_frames if needed
        T = frames.shape[0]
        if T >= self.num_frames:
            indices = torch.linspace(0, T - 1, self.num_frames).long()
            frames = frames[indices]
        else:
            # Repeat last frame to pad
            pad = frames[-1:].expand(self.num_frames - T, -1, -1, -1)
            frames = torch.cat([frames, pad], dim=0)

        return {
            "waveform": audio,
            "video_form": frames,
            "target": torch.tensor(label_idx, dtype=torch.long),
            "clip_id": clip_id,
        }


def get_dataloader(split_csv, subset, repo_root, cache_dir, batch_size,
                   num_frames=4, num_workers=4, shuffle=None, drop_last=False):
    """
    Convenience wrapper to get a DataLoader.

    Args:
        split_csv: path to splits/split.csv
        subset: "train", "val", "test"
        repo_root: repo root path
        cache_dir: cache directory path
        batch_size: batch size
        num_frames: number of video frames
        num_workers: DataLoader workers
        shuffle: if None, shuffles only for train subset
        drop_last: drop incomplete final batch
    """
    if shuffle is None:
        shuffle = (subset == "train")

    dataset = UFFFIADataset(
        split_csv=split_csv,
        subset=subset,
        repo_root=repo_root,
        cache_dir=cache_dir,
        num_frames=num_frames,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
    )
    return loader
