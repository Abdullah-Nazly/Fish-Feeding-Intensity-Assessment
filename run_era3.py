#!/usr/bin/env python3
"""

    python run_era3.py                          # quick SAVED-results demo
    python run_era3.py --mode check             # inspect repo and required audio
    python run_era3.py --mode check --audio-root "D:/data/Fish_feeding_sounds"
    python run_era3.py --mode train --audio-root "D:/data/Fish_feeding_sounds" \
        --epochs 500 --max-minutes 60
    python run_era3.py --mode train --audio-root "D:/data/Fish_feeding_sounds" \
        --epochs 500 --max-minutes 60 --finalise

The live mode executes the EXISTING Era_3/Ver.2/Era3_CNN6_Gihanga.ipynb
CNN6/data/training/evaluation cells, adapting Colab-only paths and imports for
local Python. It is NOT the original Era_3/era3_cnn6_affia3k.ipynb's separate
Run A / Run B training: use that Colab notebook to reproduce those experiments.
The default saved demo DOES NOT train or evaluate a model.

Requirements for live mode (your venv):
    pip install numpy pandas torch librosa soundfile scipy scikit-learn matplotlib ipython
Full live mode needs all 1,452 indexed WAV clips arranged in four class folders
(none, strong, middle, weak) with their original session subfolders. GPU strongly
recommended. Training is lengthy; the .pt checkpoints are intentionally not
included in the submitted zip. Outputs go to Era_3/viva_runs/ (not original results).
"""
from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ERA = ROOT / 'Era_3'
BASE_NOTEBOOK = ERA / 'era3_cnn6_affia3k.ipynb'
LOCAL_NOTEBOOK = ERA / 'Ver.2' / 'Era3_CNN6_Gihanga.ipynb'
PAPER_RESULTS = ERA / 'results' / 'results_summary.csv'
SESSION_RESULTS = ERA / 'Ver.2' / 'results' / 'metrics.json'
CLASSES = ('none', 'strong', 'middle', 'weak')


def banner(label: str) -> None:
    print('\n' + '=' * 76 + '\n' + label + '\n' + '=' * 76, flush=True)


def verify() -> None:
    missing = [p for p in (BASE_NOTEBOOK, LOCAL_NOTEBOOK, PAPER_RESULTS, SESSION_RESULTS)
               if not p.is_file()]
    if missing:
        raise FileNotFoundError('Repository is missing: ' + ', '.join(str(p) for p in missing)
                                + '\nPlace run_era3.py alongside Era_3/, not inside it.')


def saved() -> None:
    banner('ERA 3 — SAVED EXPERIMENTAL RESULTS (NOT A LIVE MODEL RUN)')
    print('Research: Cui et al. (2022), AFFIA3K, CNN6 acoustic deep learning.')
    print('CNN6 learns log-mel spectrogram features to predict None / Strong / Medium / Weak.')
    print('\nMain notebook: paper-style Run A and shared test-split Run B')
    with PAPER_RESULTS.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            print(f"  {row['run']:<29} accuracy={float(row['test_acc']):6.2%}  "
                  f"mAP={float(row['test_mAP']):.4f}  clips={row['n_test']}")
    print('\nSeparate Ver.2 notebook: session-separated CNN6 run')
    data = json.loads(SESSION_RESULTS.read_text(encoding='utf-8'))
    for label, field in (('Held-out accuracy', 'accuracy'), ('Mean average precision', 'mAP'),
                         ('Macro F1', 'macro_f1'), ('Best validation mAP', 'best_validation_mAP')):
        if field in data:
            print(f'  {label:<25} {float(data[field]):.4f}')
    for label, field in (('Epochs finished','epochs_completed'), ('Best epoch','best_epoch'),
                         ('Train clips','train_clips'), ('Validation clips','validation_clips'),
                         ('Test clips','test_clips'), ('Held-out sessions','test_sessions')):
        if field in data:
            print(f'  {label:<25} {data[field]}')
    print('\nAvailable Ver.2 evidence files:')
    out = SESSION_RESULTS.parent
    for name in ('classification_report.csv', 'confusion_matrix.png', 'history.csv',
                 'predictions.csv', 'training_loss.png', 'validation_performance.png'):
        print(f"  {'OK' if (out/name).is_file() else 'MISSING'}  {out/name}")
    print('\nThese numbers/figures were saved previously; this command did not'
          ' process audio, load model weights, or perform inference.')


def notebook_cells() -> list[dict]:
    return json.loads(LOCAL_NOTEBOOK.read_text(encoding='utf-8'))['cells']


def notebook_manifest() -> list[dict[str, str]]:
    """Read the canonical audio manifest from the existing Ver.2 notebook."""
    from io import StringIO
    source = ''.join(notebook_cells()[6]['source'])
    node = ast.parse(source).body[0]
    if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name) \
            or node.targets[0].id != 'MANIFEST_CSV':
        raise RuntimeError('Unexpected notebook format: manifest cell changed.')
    return list(csv.DictReader(StringIO(ast.literal_eval(node.value))))


def pick_audio_root(value: str | None) -> Path | None:
    options = [value, os.getenv('AFFIA_AUDIO_ROOT'), ROOT/'Fish_feeding_sounds',
               ROOT/'data'/'Fish_feeding_sounds']
    for p in options:
        if not p:
            continue
        path = Path(p).expanduser().resolve()
        if path.is_dir() and all((path/c).is_dir() for c in CLASSES):
            return path
    return None


def preflight(root: Path | None, *, require_files: bool = False) -> None:
    banner('ERA 3 — REPOSITORY AND AUDIO PREFLIGHT')
    verify()
    print('Main notebook:    ', BASE_NOTEBOOK.relative_to(ROOT))
    print('Ver.2 notebook:   ', LOCAL_NOTEBOOK.relative_to(ROOT))
    print('Main saved scores:', PAPER_RESULTS.relative_to(ROOT))
    print('Session results:  ', SESSION_RESULTS.relative_to(ROOT))
    records = notebook_manifest()
    print(f'Indexed Ver.2 audio clips: {len(records)}')
    if root is None:
        print('Audio root: NOT FOUND (raw WAV files are not included in uploaded ZIP)')
        print('Provide --audio-root with your local AFFIA3K Fish_feeding_sounds path.')
        if require_files:
            raise RuntimeError('Live mode needs --audio-root and the indexed raw WAV recordings.')
    else:
        print('Audio root:', root)
        missing = [r['key'] for r in records if not (root/r['key']).is_file()]
        print('Indexed WAVs found:', len(records)-len(missing), '/', len(records))
        if missing:
            print('Missing samples:', ', '.join(missing[:5]))
            if require_files:
                raise RuntimeError('Live training cannot start: indexed audio files are missing.')
    dependencies = ('numpy', 'pandas', 'torch', 'librosa', 'soundfile', 'scipy',
                    'sklearn', 'matplotlib', 'IPython')
    missing_pkgs = [name for name in dependencies if importlib.util.find_spec(name) is None]
    print('Python dependencies:', 'available' if not missing_pkgs else 'missing ' + ', '.join(missing_pkgs))
    if missing_pkgs and require_files:
        raise RuntimeError('Install missing dependencies in your active virtual environment.')
    if require_files:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('This notebook uses a batch size of 300. For reproducible live training '
                               'run on an NVIDIA CUDA GPU / Colab T4, or use saved mode for the viva.')
        print('CUDA GPU:', torch.cuda.get_device_name(0))


def code(cell: dict) -> str:
    return ''.join(cell.get('source', []))


def execute_cell(number: int, source: str, workspace: dict) -> None:
    print(f'\n--- Notebook code cell {number} ---', flush=True)
    exec(compile(source, f'{LOCAL_NOTEBOOK.name}:cell_{number}', 'exec'), workspace)


def train(root: Path, epochs: int, max_minutes: float, protocol: str,
          finalise: bool, output_root: Path) -> None:
    """Run the existing Ver.2 notebook's algorithm, with only local/Colab glue adapted."""
    import matplotlib
    matplotlib.use('Agg')
    cells = notebook_cells()
    ns: dict = {'__name__': '__main__'}
    source = code(cells[2])
    source = source.replace('from google.colab import drive', '')
    source = source.replace("assert torch.cuda.is_available(), \"Select Runtime > Change runtime type > GPU and rerun.\"", '')
    source = source.replace("drive.mount('/content/drive')", '')
    execute_cell(2, source, ns)

    # The following is a platform/path configuration adapter for cell 4;
    # the CNN6 architecture, preprocessing, loss, splits and training remain
    # those defined in the repository's Ver.2 notebook.
    adapter = f'''
AUDIO_ROOT = Path({str(root)!r})
CLASSES = ['none', 'strong', 'middle', 'weak']
LABELS = {{c:i for i,c in enumerate(CLASSES)}}
DISPLAY_NAMES = {{'none':'None','weak':'Weak','middle':'Medium','strong':'Strong'}}
PROTOCOL = {protocol!r}
SEED = 42
SR, N_FFT, HOP, N_MELS = 128000, 2048, 1024, 64
SAMPLES = 2 * SR
FMIN = 50
BATCH_SIZE = 300
EVAL_BATCH = 100
EPOCHS = {epochs}
MAX_MINUTES = {max_minutes}
LR = 0.001
SAVE_EVERY = 5
RUN_HOME = Path({str(output_root)!r})
RUN_HOME.mkdir(parents=True, exist_ok=True)
print('Audio:', AUDIO_ROOT, '| Run home:', RUN_HOME)
'''
    execute_cell(4, adapter, ns)
    execute_cell(6, code(cells[6]), ns)
    source = code(cells[8]).replace("Path('/content') / cache.name", "RUN_HOME / cache.name")
    source = source.replace('plt.show()', "plt.close('all')")
    execute_cell(8, source, ns)
    execute_cell(10, code(cells[10]), ns)
    execute_cell(12, code(cells[12]), ns)
    execute_cell(14, code(cells[14]), ns)
    execute_cell(16, code(cells[16]).replace('plt.show()', "plt.close('all')"), ns)
    completed = int(ns['history'][-1]['epoch'])
    print(f'\nCheckpointed epoch {completed}/{epochs} in {ns["RUN_DIR"]}')
    if finalise:
        if completed != epochs:
            print('Skipped held-out test: training has not reached the requested epoch count.')
            print('Rerun the SAME command with --finalise to resume training first.')
            return
        source = code(cells[18]).replace("torch.cuda.get_device_name(0)",
                                         "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'")
        source = source.replace('plt.show()', "plt.close('all')")
        execute_cell(18, source, ns)
        print('Live held-out evaluation saved to:', ns['RUN_DIR'])
    else:
        print('Held-out test NOT evaluated. Use --finalise when training is finished.')
        print('Saved results for viva: python run_era3.py')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('saved', 'check', 'train'), default='saved')
    parser.add_argument('--audio-root', help='AFFIA3K audio root with none/strong/middle/weak folders')
    parser.add_argument('--protocol', choices=('session', 'shared'), default='session',
                        help='Ver.2 notebook evaluation split (default session)')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--max-minutes', type=float, default=60,
                        help='Training duration cap per invocation; checkpoints allow resume')
    parser.add_argument('--finalise', action='store_true',
                        help='Evaluate held-out test ONLY after requested epochs completed')
    parser.add_argument('--output-root', type=Path, default=ERA/'viva_runs',
                        help='Separate local checkpoint/output directory')
    args = parser.parse_args()
    try:
        verify()
        if args.mode == 'saved':
            saved()
        else:
            root = pick_audio_root(args.audio_root)
            preflight(root, require_files=args.mode == 'train')
            if args.mode == 'train':
                if args.epochs < 1 or args.max_minutes <= 0:
                    parser.error('--epochs and --max-minutes must be positive')
                assert root is not None
                train(root, args.epochs, args.max_minutes, args.protocol,
                      args.finalise, args.output_root.expanduser().resolve())
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print('\nERROR:', exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
