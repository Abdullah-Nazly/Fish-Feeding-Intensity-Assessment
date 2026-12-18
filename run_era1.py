#!/usr/bin/env python3
"""

Commands:
    python run_era1.py                          # full if audio is found; otherwise saved results
    python run_era1.py --audio-root "D:/AFFIA3K/Fish_feeding_sounds" --limit 10
    python run_era1.py --audio-root "D:/AFFIA3K/Fish_feeding_sounds" --mode full
    python run_era1.py --mode saved             # show committed outputs; NO recomputation

The source scripts in Era_1/ are reused, not replaced. Raw .wav files are
NOT in the submitted repository, so full reruns require the dataset separately.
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
ERA = ROOT / "Era_1"
RESULTS = ERA / "results"
INDEX = ROOT / "data" / "index.csv"
SPLIT = ROOT / "splits" / "split.csv"
CLASSES = ("none", "weak", "middle", "strong")


def banner(message: str) -> None:
    print("\n" + "=" * 72 + "\n" + message + "\n" + "=" * 72, flush=True)


def verify_repository() -> None:
    files = [ERA / name for name in (
        "extract_features.py", "calibrate_thresholds.py", "evaluate_mallekh.py",
        "mallekh2003_correlation.py")]
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    if missing:
        raise RuntimeError("Missing Era 1 scripts: " + ", ".join(missing) +
                           ". Put run_era1.py in the repository root.")


def locate_audio_root(explicit: str | None) -> Path | None:
    candidates = [explicit, os.environ.get("AFFIA_AUDIO_ROOT"),
                  str(ROOT / "data" / "raw" / "audio"),
                  str(ROOT / "Fish_feeding_sounds"),
                  "/content/drive/MyDrive/Research_Trends/Fish_feeding_sounds",
                  "/content/drive/MyDrive/RT/Fish_feeding_sounds"]
    for candidate in candidates:
        if not candidate:
            continue
        folder = Path(candidate).expanduser().resolve()
        if folder.is_dir() and any((folder / c).is_dir() for c in CLASSES):
            if any((folder / c).is_dir() and next((folder / c).rglob("*.wav"), None)
                   for c in CLASSES):
                return folder
    return None


def check_packages() -> None:
    missing = []
    for p in ("numpy", "pandas", "scipy", "matplotlib"):
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        raise RuntimeError("Missing dependencies: " + ", ".join(missing) +
                           ". Run: python -m pip install numpy pandas scipy matplotlib")


def execute(script: str, *options: str) -> None:
    command = [sys.executable, str(ERA / script), *map(str, options)]
    print("\nRUN:", " ".join(f'"{s}"' if " " in s else s for s in command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def portable_index(audio_root: Path, *, limit: int) -> Path:
    """Create a portable index without modifying the group's committed CSV.

    Original CSV paths contain a hard-coded Linux laptop prefix ending in
    data/raw/audio/<class>/<session>/<file>. Remap that suffix to audio_root.
    Validate *all selected* clips before starting to prevent fake success.
    """
    if not INDEX.exists() or not SPLIT.exists():
        raise RuntimeError("Missing data/index.csv or splits/split.csv")
    RESULTS.mkdir(parents=True, exist_ok=True)
    selected_ids: set[str] | None = None
    if limit:
        buckets: dict[tuple[str, str], int] = {}
        selected_ids = set()
        with SPLIT.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                key = (row["split"].strip().lower(), row["label"].strip().lower())
                if buckets.get(key, 0) < limit:
                    selected_ids.add(row["clip_id"])
                    buckets[key] = buckets.get(key, 0) + 1
    selected = []
    not_found = []
    with INDEX.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"clip_id", "audio_path", "label"}.issubset(reader.fieldnames):
            raise RuntimeError("data/index.csv has unexpected column names")
        fields = reader.fieldnames
        for row in reader:
            if selected_ids is not None and row["clip_id"] not in selected_ids:
                continue
            old_path = row["audio_path"].replace("\\", "/")
            marker = "data/raw/audio/"
            if marker in old_path:
                relative = old_path.split(marker, 1)[1]
            else:
                parts = old_path.split("/")
                matches = [i for i, part in enumerate(parts) if part.lower() in CLASSES]
                if not matches:
                    raise RuntimeError(f"Cannot identify class folder in indexed path: {old_path}")
                relative = "/".join(parts[matches[-1]:])
            new_path = audio_root.joinpath(*relative.split("/"))
            if not new_path.is_file():
                not_found.append(str(new_path))
            row["audio_path"] = str(new_path)
            selected.append(row)
    if not selected:
        raise RuntimeError("No clips selected from index.csv")
    if not_found:
        examples = "\n    ".join(not_found[:3])
        raise RuntimeError(f"{len(not_found)} of {len(selected)} indexed WAV files are missing. "
                           f"Check --audio-root and dataset layout. Examples:\n    {examples}\n"
                           "Expected: AUDIO_ROOT/<class>/<session>/<file>.wav")
    # Filename is fixed to make the demo repeatable. Only the added file changes.
    target = RESULTS / "viva_portable_index.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(f"Indexed {len(selected)} available WAV clips; portable index: {target.relative_to(ROOT)}")
    return target


def show_saved(*, tag: str = "") -> None:
    """Present existing artefacts. This DOES NOT execute the audio pipeline."""
    banner("ERA 1 — SAVED RESULTS VIEW (not a fresh dataset execution)")
    suffix = "_" + tag if tag else ""
    result_file = RESULTS / f"m1_results{suffix}.json"
    correlation_file = (RESULTS / "viva_correlation" / "correlation_results.json"
                        if tag else RESULTS / "correlation_results.json")
    if result_file.is_file():
        data = json.loads(result_file.read_text(encoding="utf-8"))
        print("\nFour-class threshold classifier (adapted Mallekh method):")
        print("  Test clips:        ", data.get("n_test", "not recorded"))
        print("  Test accuracy:     ", data.get("test_accuracy", "not recorded"))
        print("  Test macro F1:     ", data.get("test_macro_f1", "not recorded"))
        print("  Spearman vs level: ", data.get("spearman_total_activity_vs_class", "not recorded"))
    else:
        print(f"No classifier summary found: {result_file}")
    if correlation_file.is_file():
        data = json.loads(correlation_file.read_text(encoding="utf-8"))
        regression = data.get("regression", {})
        print("\nMallekh-style correlation (NOT a four-class classifier):")
        print("  Audio clips:       ", data.get("n_clips", "not recorded"))
        print("  Correlation r²:    ", regression.get("r2", "not recorded"))
        print("  Spearman rho:      ", data.get("spearman_rho", "not recorded"))
    else:
        print(f"No correlation summary found: {correlation_file}")
    for filename in (f"m1_predictions{suffix}.csv", "clip_activity.csv"):
        path = RESULTS / filename
        if path.is_file():
            print(f"\nPreview: {path.relative_to(ROOT)}")
            with path.open(newline="", encoding="utf-8-sig") as f:
                for i, row in enumerate(csv.reader(f)):
                    if i >= 6:
                        break
                    print("  ", " | ".join(row[:6]))
    print("\nAvailable figure files:")
    for figure in sorted(RESULTS.glob("*.png")):
        if figure.name.startswith(("m1_", "fig_", "activity_", "confusion_")):
            print("  ", figure.relative_to(ROOT))


def run_classifier(audio_root: Path, limit: int) -> None:
    banner("ERA 1 — RECOMPUTING FOUR-CLASS ACOUSTIC RULE CLASSIFIER")
    idx = portable_index(audio_root, limit=limit)
    # Isolated outputs avoid overwriting submitted historical results.
    tag = "viva"
    execute("extract_features.py", "--index", str(idx), "--split", str(SPLIT),
            "--data-root", "", "--tag", tag)
    execute("calibrate_thresholds.py", "--index", str(idx), "--split", str(SPLIT),
            "--tag", tag)
    execute("evaluate_mallekh.py", "--tag", tag)
    print("\nClassifier outputs saved in Era_1/results/*_viva.*")


def run_correlation(audio_root: Path, limit: int) -> None:
    banner("ERA 1 — RECOMPUTING MALLEKH-STYLE CORRELATION")
    # Isolation from saved original correlation results.
    execute("mallekh2003_correlation.py", "--audio-root", str(audio_root),
            "--out-name", "results/viva_correlation", "--limit", str(limit))
    print("\nCorrelation outputs saved in Era_1/results/viva_correlation/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-root", help="Folder containing none/ weak/ middle/ strong/ audio subfolders")
    parser.add_argument("--mode", choices=("auto", "full", "classifier", "correlation", "saved"),
                        default="auto", help="auto runs both pipelines if WAVs exist, else previews saved outputs")
    parser.add_argument("--limit", type=int, default=0,
                        help="For quick live runs: max number of clips per class per split (0 = all)")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    try:
        verify_repository()
        audio_root = locate_audio_root(args.audio_root)
        if args.audio_root and audio_root is None and args.mode != "saved":
            raise RuntimeError("The supplied --audio-root contains no readable class WAV folders: " + args.audio_root)
        if args.mode == "saved" or (args.mode == "auto" and audio_root is None):
            if args.mode == "auto":
                print("Raw WAV dataset not found. Showing previously saved results only.")
                print("To rerun: python run_era1.py --audio-root PATH_TO_Fish_feeding_sounds")
            show_saved()
            return 0
        if audio_root is None:
            raise RuntimeError("Raw WAV audio dataset missing. Supply --audio-root with a folder "
                               "containing none/, weak/, middle/, strong/.")
        print("Audio dataset:", audio_root)
        check_packages()
        if args.mode in ("auto", "full", "classifier"):
            run_classifier(audio_root, args.limit)
        if args.mode in ("auto", "full", "correlation"):
            run_correlation(audio_root, args.limit)
        banner("ERA 1 — FINISHED")
        if args.mode in ("auto", "full"):
            show_saved(tag="viva")
        elif args.mode == "classifier":
            print("Updated results in Era_1/results/*_viva.*")
        else:
            print("Updated results in Era_1/results/viva_correlation/")
        return 0
    except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        print("\nERROR:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
