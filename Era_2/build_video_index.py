"""List every AFFIA3K video clip (video only, no audio needed) for the Liu-style check.

Expects one subfolder per class inside the video folder:
    <video_root>/none, /weak, /middle, /strong
Clips may sit directly in each class folder or in sub-folders below it.

Usage:
    python Era_2/build_video_index.py --video-root <video folder>
Output: data/era2_index_video.csv  (clip_id, video_path, label)
"""

import argparse
import collections
import os

import pandas as pd

CLASSES = ["none", "weak", "middle", "strong"]
EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg",
              ".wmv", ".flv", ".webm", ".3gp", ".ts", ".h264")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--out", default="data/era2_index_video.csv")
    a = ap.parse_args()

    rows, other = [], collections.Counter()
    for label in CLASSES:
        folder = os.path.join(a.video_root, label)
        if not os.path.isdir(folder):
            print(f"warning: no folder {folder}")
            continue
        for root, _, files in os.walk(folder):
            for f in sorted(files):
                ext = os.path.splitext(f)[1].lower()
                if ext in EXTENSIONS:
                    # Clips are stored as <class>/<recording>/<number>.mp4, and the
                    # numbers repeat in every recording, so the clip_id must carry
                    # the class and recording: {label}_{recording}_{number}
                    # (same format as data/index.csv, e.g. strong_6.18(1)-1_12).
                    stem = os.path.splitext(f)[0]
                    rel = os.path.relpath(root, folder)
                    recording = "" if rel == "." else rel.replace(os.sep, "-").replace("_", "-")
                    clip_id = f"{label}_{recording}_{stem}" if recording else f"{label}__{stem}"
                    rows.append({"clip_id": clip_id,
                                 "video_path": os.path.join(root, f), "label": label})
                else:
                    other[ext or "(no extension)"] += 1

    if not rows:
        print("No video files found.")
        if other:
            print("File types found instead:", dict(other.most_common(10)))
            print("If these are the videos, add the extension to EXTENSIONS.")
        return

    df = pd.DataFrame(rows).drop_duplicates("clip_id")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} clips -> {a.out}")
    print(df.label.value_counts().to_string())
    if other:
        print("Other files ignored:", dict(other.most_common(5)))


if __name__ == "__main__":
    main()
