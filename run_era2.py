#!/usr/bin/env python3
"""

Saved-results demonstration (does NOT reprocess videos):
    python run_era2.py
    python run_era2.py --mode saved

Genuine CVFAI extraction and evaluation with local AFFIA3K videos:
    python run_era2.py --video-root "D:/Datasets/Fish_video_dataset" --limit 12
    python run_era2.py --video-root "D:/Datasets/Fish_video_dataset" --mode full

Optional repeat camera-background calibration (uses raw videos):
    python run_era2.py --video-root "D:/Datasets/Fish_video_dataset" --recalibrate

The submitted ZIP does not contain the actual videos. This wrapper uses the
existing Era_2/*.py algorithms, creates a temporary LOCAL index for Colab
paths, and writes live output separately to Era_2/results/viva_run/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ERA = ROOT / "Era_2"
RESULTS = ERA / "results"
INDEX = ROOT / "data" / "era2_index_video.csv"
CLASSES = ("none", "weak", "middle", "strong")
EXTENSIONS = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.m4v", "*.mpg", "*.mpeg", "*.webm")


def banner(message: str) -> None:
    print("\n" + "=" * 72 + "\n" + message + "\n" + "=" * 72, flush=True)


def verify_repository() -> None:
    expected = [ERA / f for f in ("build_video_index.py", "extract_features.py",
                                     "calibrate_liu.py", "liu_common.py", "liu_check.py")]
    missing = [str(p) for p in expected if not p.is_file()]
    if missing:
        raise RuntimeError("Missing Era 2 scripts. Put run_era2.py in the repository root. Missing: " + ", ".join(missing))


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(ERA / script), *map(str, args)]
    print("\nRUN:", " ".join('"'+v+'"' if " " in v else v for v in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def available_video_root(value: str | None) -> Path | None:
    candidates = [value, os.getenv("AFFIA_VIDEO_ROOT"), ROOT / "data" / "raw" / "video",
                  ROOT / "Fish_video_dataset"]
    for candidate in candidates:
        if not candidate:
            continue
        p = Path(candidate).expanduser().resolve()
        if p.is_dir() and any((p / c).is_dir() and any((p / c).rglob(ext))
                              for c in CLASSES for ext in EXTENSIONS):
            return p
    return None


def saved_results() -> None:
    banner("ERA 2 — SAVED RESULTS DEMO (not a new execution)")
    path = RESULTS / "liu_check.json"
    if not path.is_file():
        raise RuntimeError("Missing saved results: Era_2/results/liu_check.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    print("Method : Liu et al. (2014) CVFAI, adapted to AFFIA3K")
    print(f"Clips  : {data.get('clips', '?')}; recordings: {data.get('recordings', '?')}")
    for name, key in (("Raw CVFAI", "raw_cvfai"),
                      ("Setup-normalised CVFAI", "setup_normalised_cvfai")):
        block = data.get(key, {})
        for level in ("per_clip", "per_recording"):
            m = block.get(level, {})
            if m:
                print(f"{name}, {level}: R²={m.get('R2')}, "
                      f"Pearson r={m.get('pearson_r')}, "
                      f"Spearman rho={m.get('spearman_rho')}, n={m.get('n')}")
    print("\nExisting output files:")
    for filename in ("cvfai_all_video.csv", "liu_check.json", "liu_check.png",
                     "liu_check_clips.csv", "m_calibrated.json", "m_check_jan.png", "m_check_jun.png"):
        p = RESULTS / filename
        print("  " + ("[OK] " if p.exists() else "[missing] ") + str(p.relative_to(ROOT)))
    print("\nNote: these are previously generated results; no video clips were processed now.")


def missing_dependencies() -> list[str]:
    required = (("numpy", "numpy"), ("pandas", "pandas"), ("cv2", "opencv-python"),
                ("scipy", "scipy"), ("matplotlib", "matplotlib"))
    missing = []
    for name, pip_name in required:
        try:
            __import__(name)
        except ImportError:
            missing.append(pip_name)
    return missing


def locate_on_disk(old_path: str, video_root: Path) -> Path:
    """Map existing Google Colab video paths to locally installed video folders."""
    s = old_path.replace("\\", "/")
    parts = s.split("/")
    # Preserve class/recording/filename suffix, despite any Colab/Drive prefix.
    positions = [i for i, p in enumerate(parts) if p.lower() in CLASSES]
    if not positions:
        raise RuntimeError(f"Cannot identify a class folder in CSV video path: {old_path}")
    return video_root.joinpath(*parts[positions[-1]:])


def make_portable_index(video_root: Path, out: Path, limit: int = 0) -> tuple[Path, int]:
    """Use existing index and clip IDs; never silently swap in a different dataset."""
    if not INDEX.is_file():
        # Fall back to existing index-building script, which lists all actual videos.
        generated = out / "local_video_index.csv"
        print("Saved Era 2 index absent: building index from local class folders.")
        run("build_video_index.py", "--video-root", str(video_root), "--out", str(generated))
        if not generated.is_file():
            raise RuntimeError("No usable video clips found in the video root")
        with generated.open(encoding="utf-8-sig", newline="") as f:
            return generated, sum(1 for _ in csv.DictReader(f))
    with INDEX.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"clip_id", "video_path", "label"}.issubset(reader.fieldnames or []):
            raise RuntimeError("Unexpected columns in data/era2_index_video.csv")
        fields = reader.fieldnames
        rows = list(reader)
    if not rows:
        raise RuntimeError("Video index is empty")
    if limit:
        # Match the existing extractor: take a balanced prefix per label.
        per_class = max(1, limit // len(set(r["label"] for r in rows)))
        seen = {}
        selected = []
        for row in rows:
            label = row["label"]
            if seen.get(label, 0) < per_class:
                selected.append(row)
                seen[label] = seen.get(label, 0) + 1
        rows = selected
    missing = []
    for row in rows:
        target = locate_on_disk(row["video_path"], video_root)
        row["video_path"] = str(target)
        if not target.is_file():
            missing.append((row["clip_id"], target))
    if missing:
        example = "\n".join(f"    {id}: {path}" for id, path in missing[:4])
        raise RuntimeError(f"{len(missing)} of {len(rows)} indexed videos not found. "
                           "Check --video-root points to the folder with none/weak/middle/strong. "
                           "Example missing files:\n" + example)
    target_index = out / "local_video_index.csv"
    with target_index.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return target_index, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single entry point to Era 2 Liu CVFAI demonstration")
    parser.add_argument("--mode", choices=("auto", "saved", "full"), default="auto",
                        help="auto uses saved results if videos are absent; full requires videos")
    parser.add_argument("--video-root", default=None,
                        help="AFFIA3K folder containing none/, weak/, middle/, strong/ videos")
    parser.add_argument("--limit", type=int, default=0,
                        help="Optional approximate TOTAL clip count, balanced across classes; 0 = all")
    parser.add_argument("--recalibrate", action="store_true",
                        help="Run Liu camera-background m calibration before extraction")
    parser.add_argument("--fresh", action="store_true", help="Delete prior *viva_run* features and rerun")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    verify_repository()
    if args.mode == "saved":
        saved_results()
        return
    video_root = available_video_root(args.video_root)
    if video_root is None:
        if args.mode == "full" or args.video_root or args.recalibrate:
            raise RuntimeError("No local videos found. Supply --video-root pointing to Fish_video_dataset "
                               "(with none, weak, middle, strong subfolders). The ZIP excludes raw video.")
        saved_results()
        print("\nTo run the full pipeline: python run_era2.py --video-root PATH_TO_Fish_video_dataset")
        return

    missing = missing_dependencies()
    if missing:
        raise RuntimeError("Required Python packages missing: " + ", ".join(missing) +
                           "\nInstall with: python -m pip install numpy pandas scipy opencv-python matplotlib")
    output = RESULTS / "viva_run"
    output.mkdir(parents=True, exist_ok=True)
    banner("ERA 2 — LIVE VIDEO FEATURE EXTRACTION")
    print("Video root:", video_root)
    local_index, n = make_portable_index(video_root, output, args.limit)
    print(f"Verified {n} video files in the Era 2 index")
    cfg = RESULTS / "m_calibrated.json"
    if args.recalibrate:
        # The existing calibration script expects its config and example images in --out-dir.
        # Avoid overwriting the group's saved figures/results.
        run("calibrate_liu.py", "m", "--index", str(local_index), "--split", "none",
            "--out-dir", str(output))
        cfg = output / "m_calibrated.json"
        if not cfg.is_file():
            raise RuntimeError("Calibration failed to produce m_calibrated.json")
    elif not cfg.is_file():
        print("Warning: saved background calibration missing; paper defaults will be applied.")

    features = output / (f"cvfai_{args.limit}_clips.csv" if args.limit else "cvfai_all_video.csv")
    if args.fresh and features.is_file():
        features.unlink()
    command = ["--index", str(local_index), "--split", "none", "--out", str(features),
               "--m-json", str(cfg), "--save-every", "20"]
    if args.limit:
        command += ["--limit", str(args.limit)]
    run("extract_features.py", *command)
    if not features.is_file():
        raise RuntimeError("Feature extraction did not produce a CSV")
    with features.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("No CVFAI features extracted; inspect failures in the preceding log")
    labels = {r["label"].lower() for r in rows}
    if not set(CLASSES).issubset(labels):
        raise RuntimeError("Cannot calculate complete four-class Liu statistics. "
                           f"Only these classes were processed: {sorted(labels)}. "
                           "Ensure all videos are readable and use --limit 12 or larger.")
    tag = f"liu_check_{args.limit}_clips" if args.limit else "liu_check_all"
    banner(f"ERA 2 — LIU CVFAI EVALUATION ({len(rows)} processed clips)")
    run("liu_check.py", "--features", str(features), "--out-dir", str(output), "--tag", tag)
    report = output / (tag + ".json")
    if not report.is_file():
        raise RuntimeError("Evaluation report was not created")
    banner("ERA 2 FINISHED")
    print("Video clips processed:", len(rows))
    print("Feature CSV :", features)
    print("Metrics JSON:", report)
    print("Figure      :", output / (tag + ".png"))
    print("Note: live demonstration outputs are separate from the saved 3,000-clip experiment.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        print("\nERA 2 ERROR:", exc, file=sys.stderr)
        sys.exit(1)
