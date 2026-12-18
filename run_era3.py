#!/usr/bin/env python3
"""One-file *live* launcher for Vasif's Era 3 CNN6 notebook (not Ver.2).

This reads executable CNN6 MODEL and TRAINING/EVALUATION code directly from
Era_3/era3_cnn6_affia3k.ipynb, cells 2, 10 and 12. It prepares data and splits
from Era_3/splits/*.csv, then calls the notebook's original train_run() and
 test_run() functions for paper-style Run A, shared-split Run B, or both.

Quick viva test (real audio, real training and fresh predictions):
    python run_era3.py --audio-root PATH --mode demo --run both --epochs 1

Original full-data workflow (long, resource intensive):
    python run_era3.py --audio-root PATH --mode full --run both --epochs 500

No saved-results fallback. --mode inspect only inspects the code and splits.
The demo trains on a balanced SMALL SUBSET and is NOT the original paper score.
Never changes Vasif's notebook or previously committed result files.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ERA = ROOT / "Era_3"
NOTEBOOK = ERA / "era3_cnn6_affia3k.ipynb"
SPLITS = {"A": ERA / "splits/runA_paper_split.csv",
          "B": ERA / "splits/runB_group_split.csv"}
CLASSES = ("none", "strong", "middle", "weak")


def find_audio_root(explicit: str | None) -> Path:
    candidates = [
        explicit, os.getenv("AFFIA_AUDIO_ROOT"),
        ROOT / "Fish_feeding_sounds",
        "/content/drive/MyDrive/Research_Trends/Fish_feeding_sounds",
        "/content/drive/MyDrive/RT/Fish_feeding_sounds",
    ]
    shortcuts = Path("/content/drive/.shortcut-targets-by-id")
    if shortcuts.is_dir():
        candidates += list(shortcuts.glob("*/Research_Trends/Fish_feeding_sounds"))
    for item in candidates:
        if item:
            p = Path(item).expanduser().resolve()
            if p.is_dir() and all((p / c).is_dir() for c in CLASSES):
                return p
    raise RuntimeError("Audio root not found. Pass --audio-root with four class subfolders: "
                       "none/, strong/, middle/, weak/.")


def get_cells():
    import json
    if not NOTEBOOK.is_file():
        raise FileNotFoundError(f"Vasif's original notebook not found: {NOTEBOOK}")
    obj = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = obj["cells"]
    checks = {2: "LABEL_MAP", 10: "class Cnn6", 12: "def train_run("}
    for i, text in checks.items():
        if i >= len(cells) or text not in "".join(cells[i].get("source", [])):
            raise RuntimeError(f"Vasif's notebook cell {i} changed: inspect cell mapping first")
    return cells


def exec_cell(cells, n: int, namespace: dict, source: str | None = None) -> None:
    code = source if source is not None else "".join(cells[n]["source"])
    print(f"\nRUNNING VASIF NOTEBOOK: {NOTEBOOK.relative_to(ROOT)} — code cell {n}", flush=True)
    exec(compile(code, f"{NOTEBOOK.name}:cell_{n}", "exec"), namespace)


def select_splits(which: str, mode: str, ntrain: int, nval: int, ntest: int,
                  audio_root: Path):
    """Keep Vasif's Run A/Run B membership; only demo-sample available WAVs.

    Run A's paper-style split contains 3,000 keys, but the shared project
    dataset/index.csv represents only 1,452 clips. Blindly taking head(n)
    therefore selects nonexistent WAVs. We select the FIRST n *existing*
    files from each original (class, split) group. No clip is reassigned
    between train, validation and test, and no placeholder audio is created.

    Full mode intentionally keeps ALL original rows and fails if the full
    source dataset is unavailable; it never masquerades as a full rerun.
    """
    import pandas as pd

    selected = {}
    for name in (["A", "B"] if which == "both" else [which]):
        path = SPLITS[name]
        if not path.is_file():
            raise FileNotFoundError(f"Missing Vasif split: {path}")
        df = pd.read_csv(path)
        expected = {"idx", "key", "class", "label", "split"}
        if not expected.issubset(df.columns):
            raise RuntimeError(f"Bad columns in {path}: {set(df.columns)}")

        if mode == "demo":
            pieces = []
            skipped = 0
            for cls in CLASSES:
                for sp, n in (("train", ntrain), ("val", nval), ("test", ntest)):
                    group = df.loc[(df["class"] == cls) & (df["split"] == sp)]
                    found_indices = []
                    for idx, key in group["key"].items():
                        # Only take existing WAVs; do NOT change original split labels.
                        rel = Path(str(key).replace("\\", "/"))
                        if rel.is_absolute() or ".." in rel.parts:
                            raise RuntimeError(f"Unsafe relative WAV path in {path}: {key}")
                        if (audio_root / rel).is_file():
                            found_indices.append(idx)
                            if len(found_indices) == n:
                                break
                        else:
                            skipped += 1
                    if len(found_indices) != n:
                        raise RuntimeError(
                            f"Vasif Run {name}: only {len(found_indices)}/{n} available "
                            f"WAVs for class={cls}, split={sp} under {audio_root}. "
                            "Check the Drive folder or decrease --train-per-class / "
                            "--val-per-class / --test-per-class."
                        )
                    pieces.append(df.loc[found_indices].copy())
            df = pd.concat(pieces, ignore_index=True)
            print(f"Vasif Run {name}: skipped {skipped} unavailable WAV "
                  "candidates while selecting real demo clips.", flush=True)

        selected[name] = df.copy()
        print(f"Vasif Run {name} ({mode}):", df["split"].value_counts().to_dict(),
              "class counts:", df["class"].value_counts().to_dict(), flush=True)
    return selected


def build_audio_cache(root: Path, selected, destination: Path):
    """Index real Drive WAVs; scipy.signal.resample is Vasif's same method."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample

    keys = list(dict.fromkeys(str(k) for df in selected.values() for k in df["key"]))
    paths = [(key, root.joinpath(*key.split("/"))) for key in keys]
    missing = [str(p) for _, p in paths if not p.is_file()]
    if missing:
        raise RuntimeError(
            f"{len(missing)}/{len(paths)} selected WAVs unavailable. "
            f"First: {missing[:3]}. Drive files may have moved, or full "
            "mode requires the original complete 3,000-clip dataset."
        )

    destination.mkdir(parents=True, exist_ok=True)
    cache = destination / "waveforms_128k.npy"
    # Vasif's notebook: (N, 2*128000), float32; same FFT-based resampling.
    waves = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32,
                                      shape=(len(paths), 256000))
    source_rates: dict[int, int] = {}
    for i, (key, path) in enumerate(paths):
        signal, sr = sf.read(path, dtype="float32")
        if signal.ndim != 1:
            raise RuntimeError(f"Vasif notebook expects mono WAV: {path}")
        source_rates[sr] = source_rates.get(sr, 0) + 1
        waves[i] = resample(signal, num=256000)
        if (i + 1) % 10 == 0 or i + 1 == len(paths):
            print(f"Resampled real WAVs: {i+1}/{len(paths)}", flush=True)
    waves.flush()
    del waves
    print("ACTUAL AUDIO SAMPLE RATES:", source_rates, flush=True)
    if set(source_rates) != {256000}:
        print("WARNING: Vasif's original notebook asserts 256000 Hz source audio. "
              "These WAVs were resampled to its 128000 Hz model input, but "
              "results are NOT an exact reproduction of its 256 kHz source experiment.",
              flush=True)
    return {key: i for i, key in enumerate(keys)}


def execute(args) -> None:
    import pandas as pd
    cells = get_cells()
    if args.mode == "inspect":
        for i in (2, 10, 12, 14, 16, 18, 20):
            print(f"Notebook cell {i}: {len(''.join(cells[i]['source']))} characters")
        for name, path in SPLITS.items():
            print(f"Run {name} split: {path.relative_to(ROOT)} exists={path.is_file()}")
        return

    if args.epochs < 1 or args.batch_size < 1:
        raise RuntimeError("--epochs and --batch-size must be positive")
    root = find_audio_root(args.audio_root)
    chosen = select_splits(args.run, args.mode, args.train_per_class,
                           args.val_per_class, args.test_per_class, root)
    out = (args.output_root.expanduser().resolve() if args.output_root else
           ERA / "viva_runs" / ("vasif_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    cache_dir = out / "cache"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\nERA 3 — VASIF ORIGINAL MAIN NOTEBOOK: {NOTEBOOK.relative_to(ROOT)}")
    print("Audio:", root, "\nOutput:", out, "\nMode:", args.mode,
          "\nRun(s):", args.run, flush=True)
    index = build_audio_cache(root, chosen, cache_dir)
    split_paths = {}
    for name, df in chosen.items():
        df = df.copy()
        df["idx"] = df["key"].map(index).astype(int)
        path = out / f"vasif_run{name}_split.csv"
        df.to_csv(path, index=False)
        split_paths[name] = str(path)

    # Execute actual notebook imports, model definition and training/eval functions.
    # Only Colab path assumptions and data preparation are adapted, not CNN6 model.
    src2 = "".join(cells[2]["source"])
    src2 = "\n".join(line for line in src2.splitlines() if not line.lstrip().startswith("!"))
    ns = {"__name__": "__main__"}
    exec_cell(cells, 2, ns, src2)
    ns["RUN_ROOT"] = str(out)
    ns["CACHE_LOCAL"] = str(cache_dir)
    ns["TRAIN_ARGS"] = dict(epochs=args.epochs, batch_size=args.batch_size,
                            lr=1e-3, seed=42, save_every=1 if args.mode == "demo" else 10)
    exec_cell(cells, 10, ns)
    exec_cell(cells, 12, ns)

    results = {}
    for name in (["A", "B"] if args.run == "both" else [args.run]):
        run_name = "runA_paper" if name == "A" else "runB_group"
        split_path = split_paths[name]
        print(f"\nORIGINAL VASIF train_run() — {run_name}", flush=True)
        ns["train_run"](split_path, run_name, **ns["TRAIN_ARGS"])
        ckpt = out / run_name / "best.pt"
        if not ckpt.is_file():
            raise RuntimeError(f"Original CNN6 training did not produce {ckpt}")
        print(f"ORIGINAL VASIF test_run() — {run_name}", flush=True)
        acc, m_ap = ns["test_run"](split_path, run_name)
        predictions = out / run_name / f"test_predictions_{run_name}.csv"
        metrics = out / run_name / f"test_metrics_{run_name}.csv"
        if not predictions.is_file() or not metrics.is_file():
            raise RuntimeError(f"Vasif evaluation outputs missing: {predictions}, {metrics}")
        results[name] = {"accuracy": float(acc), "mAP": float(m_ap)}

    # Run summary from Vasif notebook cell 24 is also adapted to this output root.
    exec_cell(cells, 24, ns)
    print("\nERA 3 VASIF LIVE RUN FINISHED. FRESH metrics:", results, flush=True)
    print("Outputs:", out, flush=True)
    print("NOTE: demo uses a small balanced sample and is not the published 500-epoch evaluation.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["demo", "full", "inspect"], default="demo")
    parser.add_argument("--audio-root", help="Drive folder containing none/strong/middle/weak WAV classes")
    parser.add_argument("--run", choices=["A", "B", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-per-class", type=int, default=4)
    parser.add_argument("--val-per-class", type=int, default=2)
    parser.add_argument("--test-per-class", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    args.epochs = args.epochs if args.epochs is not None else (1 if args.mode == "demo" else 500)
    args.batch_size = args.batch_size if args.batch_size is not None else (4 if args.mode == "demo" else 300)
    try:
        execute(args)
        return 0
    except (Exception, KeyboardInterrupt) as ex:
        print(f"\nERA 3 VASIF LAUNCHER FAILED: {type(ex).__name__}: {ex}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
