# common/data_utils.py
# Shared data loading utilities, split generation, and helpers for all methods.

import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["none", "weak", "middle", "strong"]
RANDOM_SEED = 42


def build_index(audio_root, video_root, out_path="data/index.csv"):
    """
    Walk audio_root and video_root, match clips by clip number within each
    class/session folder, drop any clip missing either modality, and write
    data/index.csv with columns: clip_id, audio_path, video_path, label.

    Audio filename format : {session_num}-{clip_num}.wav
    Video filename format  : FormatFactoryPart{clip_num}.mp4
    Both share the same class/session subfolder structure.
    """
    rows = []
    dropped = 0

    for label in CLASSES:
        audio_class_dir = os.path.join(audio_root, label)
        video_class_dir = os.path.join(video_root, label)

        if not os.path.isdir(audio_class_dir):
            print(f"[WARN] audio class folder not found: {audio_class_dir}")
            continue

        for session in sorted(os.listdir(audio_class_dir)):
            audio_session_dir = os.path.join(audio_class_dir, session)
            video_session_dir = os.path.join(video_class_dir, session)

            if not os.path.isdir(audio_session_dir):
                continue

            for audio_file in sorted(os.listdir(audio_session_dir)):
                if not audio_file.endswith(".wav"):
                    continue

                # Extract clip number from e.g. "9-14.wav" -> 14
                match = re.match(r"^\d+-(\d+)\.wav$", audio_file)
                if not match:
                    print(f"[WARN] unexpected audio filename: {audio_file}")
                    continue
                clip_num = match.group(1)

                video_file = f"FormatFactoryPart{clip_num}.mp4"
                video_path = os.path.join(video_session_dir, video_file)
                audio_path = os.path.join(audio_session_dir, audio_file)

                if not os.path.isfile(video_path):
                    dropped += 1
                    continue

                clip_id = f"{label}_{session}_{clip_num}"
                rows.append({
                    "clip_id":    clip_id,
                    "audio_path": audio_path,
                    "video_path": video_path,
                    "label":      label,
                })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"index.csv written: {len(df)} clips kept, {dropped} dropped (no matching video)")
    print(df.groupby("label").size().to_string())
    return df


def make_split(index_csv="data/index.csv", out_path="splits/split.csv",
               val_size=0.15, test_size=0.15, seed=RANDOM_SEED):
    """
    Stratified 70/15/15 split. Writes splits/split.csv with an added 'split'
    column (train / val / test). Fixed seed so every method sees the same clips.
    """
    df = pd.read_csv(index_csv)

    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_ratio, stratify=train_val["label"], random_state=seed
    )

    train = train.copy(); train["split"] = "train"
    val   = val.copy();   val["split"]   = "val"
    test  = test.copy();  test["split"]  = "test"

    split_df = pd.concat([train, val, test]).sort_values("clip_id").reset_index(drop=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    split_df.to_csv(out_path, index=False)

    print(f"split.csv written to {out_path}")
    print(split_df.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    return split_df


def load_split(split_csv="splits/split.csv", subset=None):
    """
    Load splits/split.csv. subset = 'train', 'val', 'test', or None for all.
    Returns a DataFrame with clip_id, audio_path, video_path, label, split.
    """
    df = pd.read_csv(split_csv)
    if subset:
        df = df[df["split"] == subset].reset_index(drop=True)
    return df
