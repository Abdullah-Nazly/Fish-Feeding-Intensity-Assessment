# Era 3: CNN6 on AFFIA3K

A re-implementation of the audio-only CNN6 model for fish feeding intensity assessment, trained and evaluated on the AFFIA3K dataset.

**Reference paper.** Cui, M., Liu, X., Zhao, J., Sun, J., Lian, G., Chen, T., Plumbley, M. D., Li, D. and Wang, W. (2022). *Fish Feeding Intensity Assessment in Aquaculture: A New Audio Dataset AFFIA3K and a Deep Learning Algorithm.* IEEE 32nd International Workshop on Machine Learning for Signal Processing (MLSP). [DOI: 10.1109/MLSP55214.2022.9943405](https://doi.org/10.1109/MLSP55214.2022.9943405). Literature review ID: **P037**.

**Original code.** [github.com/FishMaster93/AFFIA3K](https://github.com/FishMaster93/AFFIA3K). An unmodified copy is kept in `Reference/AFFIA3K-main/`.

---

## Contents

| Path | Description |
|---|---|
| `era3_cnn6_affia3k.ipynb` | Colab notebook: setup, data cache, splits, model, training, testing, sanity check and results |
| `Reference/AFFIA3K-main/` | The authors' released code (unmodified) |
| `splits/` | Split files used by both runs (copied from Drive after the runs) |
| `results/` | Test predictions, metrics and training histories (copied from Drive after the runs) |

## Dataset

AFFIA3K contains **3,000 audio clips**, each 2 seconds long and recorded at 256 kHz. There are 4 classes, with 25 feeding sessions per class and 30 clips per session.

| Folder | Class | Label |
|---|---|---|
| `none` | None | 0 |
| `strong` | Strong | 1 |
| `middle` | Medium | 2 |
| `weak` | Weak | 3 |

Labels follow the authors' order.

**Naming.** Session folders follow the pattern `date(meal)-class`. For example, `6.27(2)-1` is the second feeding session on 27 June, class 1 (strong). Clip files follow `session-clip.wav`, so `21-5.wav` is clip 5 of session 21.

**Storage.** The audio is not committed to this repository. It is read from the authors' Google Drive folder, added as a shortcut at `MyDrive/RT/Fish_feeding_sounds`.

## Experiments

| Run | Split | Train / Val / Test | Purpose |
|---|---|---|---|
| **A** | Random per class, seed 42 (650 / 50 / 50 per class) | 2,600 / 200 / 200 | Comparison with the paper |
| **B** | Shared project split, `splits/split.csv` at the repository root (1,452 audio–video matched clips, seed 42) | 1,016 / 218 / 218 | Comparison with Methods 1 and 2 on identical test clips |

> **Note on data leakage.** Neither split keeps feeding sessions apart. In Run A, clips are drawn at random, as in the paper. In Run B, 98 of the 100 session folders have clips in more than one subset. Clips from the same session are highly correlated, so both runs are likely to overestimate performance on unseen sessions.

## Implementation

### Settings taken from the paper and the authors' code

| Component | Setting |
|---|---|
| Resampling | 256 kHz → 128 kHz using `scipy.signal.resample`, as in `fish_voice_dataset.py` |
| Features | STFT with Hann window 2048 and hop 1024; 64 mel bins, fmin 50 Hz; 64 × 251 log-mel input |
| Model | The authors' CNN6 layers, initialisation, dropout and SpecAugment |
| Parameters | 4,569,156 trainable, matching the paper (8,833,156 in total, including 4,264,000 frozen STFT and mel weights from `torchlibrosa`) |
| Loss | Sigmoid output with binary cross-entropy (paper, Eq. 1) |
| Optimiser | Adam, learning rate 0.001, batch size 300, 500 epochs |
| Metric | mAP, the mean of per-class average precision, as in `evaluate.py`; accuracy is also reported |

### Changes to the released code

| Released code | Issue | Change |
|---|---|---|
| Data path points to the authors' server and expects a `medium` folder | Not reachable; the Drive folder is named `middle` | Reads the Drive copy |
| 100 test clips per class; 880–2,020 training clips per class | Does not match the paper's 700 / 50 per class | New split files |
| Best epoch selected on the test set | Gives an optimistic test score | Best epoch selected on validation mAP; the test set is scored once |
| Loss `clip_ce` | Not defined in the released `losses.py` | `clip_bce` (paper, Eq. 1) |
| `train.sh` trains ResNet54 with batch size 200 | Not the model or settings in the paper | CNN6 with batch size 300 |

## How to run

1. In Google Drive, add the AFFIA3K folder as a shortcut in `MyDrive/RT/` and name it `Fish_feeding_sounds`.
2. Open `era3_cnn6_affia3k.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
3. On the first run only, upload `splits/split.csv` from the repository root to `/content/`.
4. Select **Runtime → Run all**.

Each step skips itself if its output already exists on Drive. Training saves a checkpoint every 10 epochs. After a disconnect, select **Run all** again to resume.

**Expected runtime on a T4 GPU**

| Step | Time |
|---|---|
| Building the audio cache (first run only) | ~20 min |
| Run A (about 18 s per epoch) | ~2.5 h |
| Run B | ~1 h |

## Results

*Pending. This table will be completed once both runs have finished.*

| Model | Test accuracy | Test mAP | Test clips |
|---|---|---|---|
| Cui et al. (2022), as reported | 0.655 | 0.746 | 200 |
| Run A: paper-style split | — | — | 200 |
| Run B: shared project split | — | — | 218 |
| Authors' `best.pt` on the Run A test set* | — | — | 200 |

\* Sanity check only. The authors' checkpoint was trained on clips that cannot be identified and has most likely seen part of this test set, so this score is not a fair comparison.
