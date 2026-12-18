#!/usr/bin/env python3
"""

Live quick demo (original U-FFIA scripts on real cached samples):
    python run_era4.py --mode demo --cache-dir PATH --ckpt-dir PATH
    python run_era4.py --mode check

View old results explicitly:
    python run_era4.py --mode saved

Live steps (requires original data, installed dependencies, and optionally CUDA):
    python run_era4.py --mode cache --data-root "D:/fish_data"
    python run_era4.py --mode teachers
    python run_era4.py --mode train
    python run_era4.py --mode evaluate
    python run_era4.py --mode all --data-root "D:/fish_data"

--data-root points to a directory containing data/raw/audio and data/raw/video.
--cache-dir points to preprocessed *.pt files (defaults to data/cache/era4).
--ckpt-dir points to model checkpoints (defaults to Era_4/results/checkpoints).

WARNING: teachers/train/all run the ORIGINAL lengthy experiments. They do not
provide fast inference. No raw audio/video or model checkpoints are in the submitted ZIP.
Demo trains the original student for 1 epoch and evaluates it, with its own
small split/config/checkpoints in a separate temporary directory.
The demo is NOT a 200-epoch paper reproduction or the same accuracy.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import shutil
import tempfile
from datetime import datetime
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ERA = ROOT / 'Era_4'
CONFIG = ERA / 'config.yaml'
SPLIT = ROOT / 'splits' / 'split.csv'
RESULTS = ERA / 'results'
REQUIRED = (CONFIG, SPLIT, ERA / 'cache_inputs.py', ERA / 'train_teachers.py',
            ERA / 'train_uffia.py', ERA / 'evaluate_uffia.py', ERA / 'data.py')
MODALITIES = {'a': 'Audio-only', 'v': 'Video-only', 'av': 'Audio + video fusion'}
CKPT_FILES = {'a': 'audio_best.pt', 'v': 'video_best.pt', 'av': 'av_best.pt'}


def banner(name):
    print('\n' + '=' * 74 + '\n' + name + '\n' + '=' * 74, flush=True)


def rows():
    with SPLIT.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def ensure_repository():
    missing = [str(p.relative_to(ROOT)) for p in REQUIRED if not p.is_file()]
    if missing:
        raise RuntimeError('Missing repository files: ' + ', '.join(missing)
                           + '\nPut run_era4.py in the repository root.')


def input_path(csv_value: str, data_root: Path, kind: str) -> Path:
    # Matches the resolver in Era_4/cache_inputs.py and Era_4/data.py.
    marker = f'/data/raw/{kind}/'
    value = str(csv_value).replace('\\', '/')
    relative = value.split(marker, 1)[1] if marker in value else value
    return data_root / 'data' / 'raw' / kind / relative


def show_saved():
    banner('ERA 4 — PREVIOUSLY SAVED U-FFIA RESULTS (NOT A LIVE RUN)')
    print('Paper/method: Cui et al., U-FFIA multimodal fish feeding intensity assessment.')
    print('Architecture: MobileNetV2 audio encoder + S3D video encoder + unified transformer.')
    print('Training methodology: teacher models, knowledge distillation and modality dropout.')
    print('Classes: none, weak, middle, strong')
    metrics_path = RESULTS / 'metrics.json'
    if not metrics_path.is_file():
        raise RuntimeError(f'Saved metrics unavailable: {metrics_path}')
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    print('\nSaved held-out evaluations:')
    for short, title in MODALITIES.items():
        m = metrics.get(short)
        if not m:
            print(f'  {title:<23} no saved metrics')
            continue
        accuracy = f"{float(m['accuracy']):.2%}" if 'accuracy' in m else 'n/a'
        f1 = f"{float(m['macro_f1']):.4f}" if 'macro_f1' in m else 'n/a'
        print(f"  {title:<23} accuracy={accuracy:<8} macro F1={f1:<8} n={m.get('n_samples','?')}")
        pred = RESULTS / f'predictions_{short}.csv'
        if pred.is_file():
            with pred.open(encoding='utf-8-sig', newline='') as f:
                lines = sum(1 for _ in csv.DictReader(f))
            print(f'    Predictions: {pred.relative_to(ROOT)} ({lines} rows)')
        else:
            print(f'    Predictions: missing ({pred.relative_to(ROOT)})')
    print('\nThe displayed figures were calculated in previous experiments.')
    print('This mode does NOT preprocess data, load a checkpoint, or rerun inference.')


def check(data_root: Path, cache_dir: Path, ckpt_dir: Path, inspect_raw=False):
    banner('ERA 4 — DATA AND CHECKPOINT READINESS')
    indexed = rows()
    counts = Counter(row.get('split', '') for row in indexed)
    print(f'Python:       {sys.executable}')
    print(f'Repository:   {ROOT}')
    print(f'Config:       {CONFIG}')
    print(f'Indexed clips:{len(indexed):>6}  (train={counts["train"]}, val={counts["val"]}, test={counts["test"]})')
    print(f'Data root:    {data_root}')
    print(f'Cache dir:    {cache_dir}')
    print(f'Checkpoint:   {ckpt_dir}')
    available_cache = sum((cache_dir / (str(r['clip_id']) + '.pt')).is_file() for r in indexed)
    print(f'Cached .pt:   {available_cache}/{len(indexed)}')
    teacher_paths = ('audio_teacher_best.pt', 'video_teacher_best.pt')
    for name in (*teacher_paths, *CKPT_FILES.values()):
        print(f"{'OK' if (ckpt_dir/name).is_file() else 'MISSING':<7} checkpoint: {name}")
    if inspect_raw:
        for kind in ('audio', 'video'):
            csv_key = kind + '_path'
            have = sum(input_path(r[csv_key], data_root, kind).is_file() for r in indexed)
            print(f'{kind.title():<7} raw files: {have}/{len(indexed)}')
    print('\nSaved metrics:', 'present' if (RESULTS/'metrics.json').is_file() else 'missing')
    if available_cache < len(indexed):
        print('NOTE: Live training/evaluation requires a COMPLETE preprocessed cache.')
    if inspect_raw:
        print('NOTE: --data-root must contain data/raw/audio and data/raw/video, not only the class folders.')
    return indexed, available_cache


def require_cache(indexed, cache_dir):
    missing = [r['clip_id'] for r in indexed if not (cache_dir / f"{r['clip_id']}.pt").is_file()]
    if missing:
        raise RuntimeError(f'Preprocessed cache incomplete: {len(missing)}/{len(indexed)} clips missing. '
                           f'Examples: {missing[:3]}. Run --mode cache with a valid --data-root.')


def require_ckpts(directory, files, label):
    missing = [name for name in files if not (directory/name).is_file()]
    if missing:
        raise RuntimeError(f'{label} checkpoints missing in {directory}: {", ".join(missing)}. '
                           'The ZIP only includes saved CSV/JSON results, not trained weights.')


def invoke(script, args):
    cmd = [sys.executable, str(ERA / script), '--config', str(CONFIG), '--repo_root', str(ROOT), *args]
    banner('RUNNING EXISTING SCRIPT: ' + script)
    print('Command:', ' '.join(f'"{s}"' if ' ' in s else s for s in cmd), flush=True)
    # Never use shell=True; all paths work correctly with spaces on Windows.
    subprocess.run(cmd, cwd=ROOT, check=True)


def common_args(data_root, cache_dir, ckpt_dir, include_data=False, include_ckpt=False):
    a = ['--cache_dir', str(cache_dir)]
    if include_data:
        a += ['--data_root', str(data_root)]
    if include_ckpt:
        a += ['--ckpt_dir', str(ckpt_dir)]
    return a


def find_drive_resources(cache_dir, ckpt_dir, explicit_cache=False, explicit_ckpt=False):
    """Discover the user's existing mounted Drive shortcuts if flags omitted."""
    places = [Path('/content/drive/MyDrive/Research_Trends'),
              Path('/content/drive/MyDrive/RT')]
    shortcuts = Path('/content/drive/.shortcut-targets-by-id')
    if shortcuts.is_dir():
        places.extend(shortcuts.glob('*/Research_Trends'))
    if not explicit_cache and not any(cache_dir.glob("*.pt")):
        for base in places:
            if (base/'era4_cache').is_dir():
                cache_dir = base/'era4_cache'
                break
    if not explicit_ckpt and not (ckpt_dir / "audio_teacher_best.pt").is_file():
        for base in places:
            if (base/'era4_checkpoints').is_dir():
                ckpt_dir = base/'era4_checkpoints'
                break
    return cache_dir.resolve(), ckpt_dir.resolve()


def viva_demo(indexed, cache_dir: Path, ckpt_dir: Path, args):
    """Run *original* train_uffia.py + evaluate_uffia.py on real cached clips.

    Creates an isolated small repository, split and config; never overwrites
    historical result files or writes checkpoints into the shared Drive.
    """
    import csv
    from collections import defaultdict
    from omegaconf import OmegaConf

    if args.epochs < 1 or args.batch_size < 2:
        raise RuntimeError('Demo needs positive epochs and batch size >= 2.')
    require_cache(indexed, cache_dir)
    require_ckpts(ckpt_dir, ('audio_teacher_best.pt', 'video_teacher_best.pt'), 'Teacher')

    n_each = {'train': args.train_per_class,
              'val': args.val_per_class,
              'test': args.test_per_class}
    selected, buckets = [], defaultdict(int)
    classes = {'none', 'weak', 'middle', 'strong'}
    for row in indexed:
        sp = row.get('split', '').strip().lower()
        label = row.get('label', '').strip().lower()
        key = (sp, label)
        if sp in n_each and label in classes and buckets[key] < n_each[sp]:
            selected.append(row)
            buckets[key] += 1
    for sp, n in n_each.items():
        for label in classes:
            if buckets[(sp,label)] != n:
                raise RuntimeError(f'Not enough clips in split for {sp}/{label}: '
                                   f'{buckets[(sp,label)]} of {n}.')
    for row in selected:
        if not (cache_dir / f"{row['clip_id']}.pt").is_file():
            raise RuntimeError(f"Missing real cached clip: {row['clip_id']}")

    # Original code is copied unchanged into a self-contained scratch workspace.
    # Only the config and dataset split are intentionally reduced for this demo.
    if args.output_root:
        workspace = args.output_root.expanduser().resolve()
        if workspace.exists() and any(workspace.iterdir()):
            raise RuntimeError(f'Output workspace is not empty (will not overwrite): {workspace}')
        workspace.mkdir(parents=True, exist_ok=True)
    else:
        workspace = Path(tempfile.mkdtemp(prefix='era4_viva_', dir='/content' if Path('/content').is_dir() else None))
    stage_era = workspace/'Era_4'
    shutil.copytree(ERA, stage_era, ignore=shutil.ignore_patterns('results','*.ipynb','__pycache__'), dirs_exist_ok=True)
    # Era_4/data.py imports common.data_utils; evaluation also uses common.evaluate.
    shutil.copytree(ROOT/'common', workspace/'common',
                    ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    (workspace/'splits').mkdir(exist_ok=True)
    with (workspace/'splits'/'split.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(indexed[0]))
        writer.writeheader()
        writer.writerows(selected)

    config_path = stage_era/'config.yaml'
    cfg = OmegaConf.load(config_path)
    cfg.training.max_epoch = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.num_workers = 0
    cfg.training.save_every = 1
    OmegaConf.save(cfg, config_path)

    student_ckpts = workspace/'demo_checkpoints'
    student_ckpts.mkdir(exist_ok=True)
    for filename in ('audio_teacher_best.pt', 'video_teacher_best.pt'):
        (student_ckpts/filename).symlink_to((ckpt_dir/filename).resolve())
    banner('ERA 4 — REAL U-FFIA ONE-COMMAND VIVA DEMO')
    print('Original code:', ERA/'train_uffia.py', 'and', ERA/'evaluate_uffia.py')
    print('Copied implementation:', stage_era)
    print('Original teacher checkpoints:', ckpt_dir)
    print('Real cached clips:', len(selected), '(by split:', dict(Counter(r['split'] for r in selected)), ')')
    print('Training epochs:', args.epochs, '| Batch size:', args.batch_size)
    print('Output workspace:', workspace, flush=True)

    def stage(script, extra):
        cmd = [sys.executable, '-u', str(stage_era/script),
               '--config', str(config_path), '--repo_root', str(workspace),
               '--cache_dir', str(cache_dir), '--ckpt_dir', str(student_ckpts), *extra]
        banner('RUNNING ORIGINAL ERA 4 SCRIPT: '+script)
        print('RUN:', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=workspace, check=True)

    extra = []
    if args.audio_pretrained:
        pp = args.audio_pretrained.expanduser().resolve()
        if not pp.is_file():
            raise RuntimeError(f'--audio-pretrained file not found: {pp}')
        extra = ['--audio_pretrained', str(pp)]
    stage('train_uffia.py', extra)
    last = student_ckpts/'uffia_last.pt'
    if not last.is_file():
        raise RuntimeError('Training script returned but produced no uffia_last.pt. Inspect the logs.')
    print('Student training checkpoint created:', last)
    # Original trainer saves a modality 'best' only when validation accuracy > 0.
    # For a 1-epoch tiny demo, 0% can occur. In that case ONLY, use the
    # genuinely trained last-epoch student weights for that modality to let the
    # original evaluator run; clearly label this as last-epoch, NOT 'best'.
    need = list(CKPT_FILES.values())
    missing_best = [name for name in need if not (student_ckpts/name).is_file()]
    if missing_best:
        import torch
        last_state = torch.load(last, map_location='cpu', weights_only=False)
        for name in missing_best:
            torch.save({'epoch': last_state['epoch'],
                        'model_state_dict': last_state['model'],
                        'demo_checkpoint_kind': 'LAST_TRAINED_EPOCH_NOT_VALIDATION_BEST'},
                       student_ckpts/name)
            print(f'DEMO ONLY: {name} = REAL LAST-EPOCH TRAINED WEIGHTS; '
                  'no validation-best checkpoint existed for this modality.', flush=True)
    require_ckpts(student_ckpts, need, 'Demo student')
    stage('evaluate_uffia.py', [])
    metrics_file = workspace/'Era_4'/'results'/'metrics.json'
    if not metrics_file.is_file():
        raise RuntimeError('Evaluation returned without generating metrics.json')
    banner('ERA 4 VIVA DEMO FINISHED — FRESH TRAINING + FRESH INFERENCE')
    print('Predictions and metrics:', metrics_file.parent)
    print(metrics_file.read_text(encoding='utf-8'))
    print('NOTE: This is a small real-data test, not the published full training result.')


def main():
    p = argparse.ArgumentParser(description='Run repository Era 4 U-FFIA from one Python file.')
    p.add_argument('--mode', choices=['demo', 'saved', 'check', 'cache', 'teachers', 'train', 'evaluate', 'all'],
                   default='demo', help='Default demo runs real U-FFIA training and evaluation on a small sample.')
    p.add_argument('--data-root', type=Path, default=ROOT,
                   help='Directory containing data/raw/audio and data/raw/video.')
    p.add_argument('--cache-dir', type=Path, default=ROOT/'data'/'cache'/'era4')
    p.add_argument('--ckpt-dir', type=Path, default=RESULTS/'checkpoints')
    p.add_argument('--epochs', type=int, default=1, help='Number of student epochs in demo (default 1).')
    p.add_argument('--batch-size', type=int, default=2, help='Demo batch size (default 2).')
    p.add_argument('--train-per-class', type=int, default=4)
    p.add_argument('--val-per-class', type=int, default=2)
    p.add_argument('--test-per-class', type=int, default=2)
    p.add_argument('--output-root', type=Path, help='New empty isolated workspace for demo.')
    p.add_argument('--audio-pretrained', type=Path, help='Optional MobileNetV2 AudioSet checkpoint.')
    p.add_argument('--audio-teacher-pretrained', type=Path, help='Optional Cnn10 AudioSet teacher weights.')
    p.add_argument('--video-teacher-pretrained', type=Path, help='Optional S3D Kinetics teacher weights.')
    args = p.parse_args()
    ensure_repository()
    data_root, cache_dir, ckpt_dir = (x.expanduser().resolve() for x in
                                      (args.data_root, args.cache_dir, args.ckpt_dir))
    cache_dir, ckpt_dir = find_drive_resources(
        cache_dir, ckpt_dir,
        explicit_cache=any(v == '--cache-dir' or v.startswith('--cache-dir=') for v in sys.argv[1:]),
        explicit_ckpt=any(v == '--ckpt-dir' or v.startswith('--ckpt-dir=') for v in sys.argv[1:]))
    if args.mode == 'saved':
        show_saved()
        return
    indexed, cache_count = check(data_root, cache_dir, ckpt_dir,
                                 inspect_raw=args.mode in ('check','cache','all'))
    if args.mode == 'check':
        return
    if args.mode == 'demo':
        viva_demo(indexed, cache_dir, ckpt_dir, args)
        return
    if args.mode in ('cache','all'):
        # The preprocessing script logs errors but may still exit with status zero;
        # re-check cache completeness after execution.
        if cache_count < len(indexed):
            invoke('cache_inputs.py', common_args(data_root, cache_dir, ckpt_dir, include_data=True))
        require_cache(indexed, cache_dir)
        print('Preprocessing complete: all indexed clips have cache files.')
    else:
        require_cache(indexed, cache_dir)
    if args.mode in ('teachers','all'):
        extra = common_args(data_root, cache_dir, ckpt_dir, include_data=True, include_ckpt=True)
        if args.audio_teacher_pretrained:
            extra += ['--audio_teacher_pretrained', str(args.audio_teacher_pretrained.expanduser().resolve())]
        if args.video_teacher_pretrained:
            extra += ['--video_teacher_pretrained', str(args.video_teacher_pretrained.expanduser().resolve())]
        invoke('train_teachers.py', [*extra, '--teacher', 'both'])
        require_ckpts(ckpt_dir, ['audio_teacher_best.pt','video_teacher_best.pt'], 'Teacher')
    if args.mode in ('train','all'):
        require_ckpts(ckpt_dir, ['audio_teacher_best.pt','video_teacher_best.pt'], 'Teacher')
        extra = common_args(data_root, cache_dir, ckpt_dir, include_data=True, include_ckpt=True)
        if args.audio_pretrained:
            extra += ['--audio_pretrained', str(args.audio_pretrained.expanduser().resolve())]
        invoke('train_uffia.py', extra)
        require_ckpts(ckpt_dir, list(CKPT_FILES.values()), 'U-FFIA student')
    if args.mode in ('evaluate','all'):
        # Evaluate ONLY when all three checkpoints exist, to avoid wiping the
        # committed metrics.json with an empty JSON object.
        require_ckpts(ckpt_dir, list(CKPT_FILES.values()), 'U-FFIA student')
        invoke('evaluate_uffia.py', common_args(data_root, cache_dir, ckpt_dir, include_ckpt=True))
        print('\nNewly computed results:')
        show_saved()
    elif args.mode not in ('cache', 'teachers', 'train'):
        raise RuntimeError('Unsupported mode')
    print('\nStage finished successfully.')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f'\n[ERA 4 ERROR] {error}', file=sys.stderr)
        sys.exit(1)
