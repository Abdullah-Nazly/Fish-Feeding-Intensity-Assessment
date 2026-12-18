# Fish Feeding Intensity Assessment (FFIA): from rules to deep learning

**Research Trends, Group 7: FFIA review paper.**

This repository re-implements key methods from the history of **fish feeding intensity assessment** and tests them on the **same dataset and the same test clips**. That way the methods can be compared fairly, era by era.

Every era solves the same task: classify a short clip of a fish tank into one of four feeding intensities.

| Class | What the fish do |
|---|---|
| **None** | Do not respond to food |
| **Weak** | Eat only the pellets that fall right in front of them |
| **Medium** (`middle`) | Move to the food, then return to their place |
| **Strong** | Move freely between pellets and eat all the food |

---

## The eras at a glance

| Era | Paper | Input | Method | Folder | Status |
|---|---|---|---|---|---|
| **1** | Mallekh et al. (2003), *Aquaculture* 221 | Sound | Hand-made rule: band-pass filter → sound variance → thresholds | [`Era_1/`](Era_1/) | Done |
| **2** | Liu et al. (2014), *Aquacultural Engineering* 60 | Video | Hand-made rule: frame differences (CVFAI) → thresholds | [`Era_2/`](Era_2/) | Done |
| **3** | Cui et al. (2022), IEEE MLSP | Sound | Deep learning: CNN6 learns features from a mel spectrogram | [`Era_3/`](Era_3/) | Done |
| **4** | Cui et al. (2025), IEEE TASE (U-FFIA) | Sound + video | Deep learning: one transformer for audio, video or both | [`Era_4/`](Era_4/) | Done |

The story: **hand-made rules on one signal (Eras 1–2) → features learned by a neural network (Era 3) → models that combine sound and video (Era 4).**

---


## Results

All four eras were tested on **the same 218 test clips** from the shared split (`splits/split.csv`).

| Era | Method | Input | Test accuracy | Macro F1 | Details |
|---|---|---|---|---|---|
| 1 | Acoustic rules (Mallekh 2003) | Audio | 0.394 | 0.400 | [`Era_1/results/metrics.json`](Era_1/results/metrics.json) |
| 2 | CVFAI (Liu 2014) | Video | 0.317 | 0.317 | Threshold version, see note below |
| 3 | CNN6 (Cui 2022) | Audio | 0.482 | 0.482 | [`Era_3/README.md`](Era_3/README.md) |
| **4** | **U-FFIA (Cui 2025)** | **Audio + video** | **0.477** | **0.485** | [`Era_4/results/metrics.json`](Era_4/results/metrics.json) |

Chance level is 0.25, because there are four balanced classes. U-FFIA scores 0.491 / 0.467 with audio only and 0.427 / 0.406 with video only.

**Eras 1 and 2 as the papers did them.** Neither paper trains a classifier: each correlates its index with a human score. The final code in `Era_1/` and `Era_2/` repeats that analysis on all AFFIA3K clips, with no split (Era 2 values use CVFAI divided by its camera-setup median):

| Era | Clips | Pearson r | R² | Spearman ρ | Paper | Details |
|---|---|---|---|---|---|---|
| 1 | 1,501 audio | 0.37 | 0.14 | 0.46 | R² = 0.832 vs pellets (n = 75) | [`Era_1/results/correlation_results.json`](Era_1/results/correlation_results.json) |
| 2 | 3,000 video | 0.46 | 0.22 | 0.42 | R² = 0.92 vs MOFAI (n = 25) | [`Era_2/results/liu_check.json`](Era_2/results/liu_check.json) |

The Era 2 test-split score (0.317) comes from the earlier threshold version of `Era_2/`, which was replaced by the correlation study on 16 Dec. That version is kept in the Git history (commit `be94680`).

Era 3 was also tested on a split like the original paper's (3,000 clips, 200 test clips). There it reached **accuracy 0.705 and mAP 0.774**, against the paper's **0.655 and 0.746**, so the paper's result was reproduced. See [`Era_3/README.md`](Era_3/README.md).

**Read the numbers with care:** the shared split is made at the clip level. Clips from the same feeding session appear in both training and testing (98 of 100 session folders), so all scores are probably higher than they would be on new, unseen feedings.

---

## Repository structure

```
Fish-Feeding-Intensity-Assessment/
├── README.md               ← this file: project overview
├── requirements.txt        ← Python packages for local runs
├── .gitignore
│
├── common/                 ← shared code used by the eras
│   ├── data_utils.py       ← build_index, make_split, load_split
│   └── evaluate.py         ← accuracy, macro F1, confusion matrix
│
├── data/                   ← shared dataset index (no audio or video files)
│   ├── README.md
│   ├── build_index.ipynb   ← builds index.csv and splits/split.csv
│   ├── index.csv           ← the 1,452 matched audio + video clips
│   └── figures/            ← class_balance.png, sample_spectrograms.png
│
├── splits/
│   └── split.csv           ← THE shared train / val / test split used by every era
│
├── Era_1/                  ← Mallekh et al. (2003): acoustic detector
│   ├── README.md
│   ├── mallekh2003_correlation.py   ← correlation study on all clips (final)
│   ├── m1_acoustic_rules.ipynb + *.py  ← threshold classifier on the shared split
│   └── results/            ← predictions, metrics, figures
│
├── Era_2/                  ← Liu et al. (2014): video CVFAI
│   ├── README.md
│   ├── build_video_index.py, calibrate_liu.py, extract_features.py, liu_check.py, liu_common.py
│   ├── era2_cvfai_run.ipynb ← Colab run with outputs
│   └── results/            ← CVFAI per clip, check against labels, figures
│
├── Era_3/                  ← Cui et al. (2022): CNN6 on audio
│   ├── README.md           ← full write-up: method, changes, results
│   ├── era3_cnn6_affia3k.ipynb
│   ├── splits/             ← Era 3 clip list and its two splits
│   ├── results/            ← results summary
│   ├── Ver.2/              ← second CNN6 run with a session-independent split
│   └── Reference/          ← the authors' original code, for comparison
│
├── Era_4/                  ← Cui et al. (2025): U-FFIA, audio + video
│   ├── README.md           ← run steps, results, change log against the original code
│   ├── m4_uffia_colab.ipynb, m4_uffia_kaggle.ipynb
│   ├── cache_inputs.py, train_teachers.py, train_uffia.py, evaluate_uffia.py, config.yaml
│   ├── uffia/              ← model code adapted from the authors' repository
│   └── results/            ← predictions and metrics for audio, video and both
│
└── reports/
    ├── historical/
    └── latest/
```

**The rule:** everything about one era (code, results, notes) lives in its `Era_N/` folder. Things shared by all eras (`common/`, `data/`, `splits/`) stay at the top.

---

## Dataset: AFFIA3K

**AFFIA3K** (Cui et al., 2022) contains two-second clips of *Oplegnathus punctatus* in one recirculating tank: 3,000 video clips (750 per class) and 1,501 hydrophone audio clips (256 kHz).

- **Where the files are:** audio and video are **never committed**. They live in the authors' shared Google Drive folder, which each member adds as a shortcut in their own Drive.
- **Matching:** after matching audio to video (same session and clip number), **1,452 clips** are kept (`data/index.csv`). These form the shared split.

| Class | Total | Train | Val | Test |
|---|---|---|---|---|
| None | 364 | 255 | 55 | 54 |
| Weak | 365 | 255 | 55 | 55 |
| Middle | 358 | 251 | 53 | 54 |
| Strong | 365 | 255 | 55 | 55 |
| **Total** | **1,452** | **1,016** | **218** | **218** |

The split is stratified 70 / 15 / 15 with seed `42`, and committed to `splits/split.csv`.

**Folder naming in the dataset:**
- A session folder is named `date(meal)-class`. For example, `6.27(2)-1` = 27 June, 2nd feeding, class 1 (strong).
- An audio file is named `session-clip.wav`. For example, `21-5.wav`.

---

## How to run

Each era's own README or notebook explains its details. In general:

| Era | How it runs | Where to start |
|---|---|---|
| 1 | Google Colab notebook | `Era_1/m1_acoustic_rules.ipynb` |
| 2 | Python scripts, run from the repo root | `Era_2/README.md` |
| 3 | Google Colab notebook (T4 GPU) | `Era_3/README.md`, then `Era_3/era3_cnn6_affia3k.ipynb` |
| 4 | Colab or Kaggle notebook (T4 GPU) | `Era_4/README.md`, then `Era_4/m4_uffia_kaggle.ipynb` |

### Local setup

```bash
git clone https://github.com/Abdullah-Nazly/Fish-Feeding-Intensity-Assessment.git
cd Fish-Feeding-Intensity-Assessment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Era 3 needs PyTorch and `torchlibrosa`. Colab already has PyTorch, and the notebook installs `torchlibrosa` itself. Era 4 has its own `Era_4/requirements.txt`.

### Google Colab setup

Add your GitHub token to Colab Secrets (the 🔑 icon) under the name `GITHUB_TOKEN`, then:

```python
from google.colab import drive, userdata
import os

drive.mount('/content/drive')

token = userdata.get('GITHUB_TOKEN')
repo = "Fish-Feeding-Intensity-Assessment"
if not os.path.exists(f'/content/{repo}'):
    os.system(f'git clone https://{token}@github.com/Abdullah-Nazly/{repo}.git /content/{repo}')
%cd /content/{repo}
!pip install -q -r requirements.txt
```

**Data location:** each era's notebook sets the path to the dataset shortcut in your Drive near the top. Check it before running:
- Era 1 uses `MyDrive/Research_Trends/...`
- Era 3 uses `MyDrive/RT/Fish_feeding_sounds`

---

## Shared conventions

- **Predictions:** each era saves its test predictions as a CSV with the columns `clip_id, true, pred`, using the shared split's `clip_id`. Then `common/evaluate.py` can score every era the same way.
- **Selecting settings:** thresholds, epochs and other settings are chosen on the **train** or **val** clips only. The **test** clips are used once, for the final score.
- **Never commit** raw audio or video, model checkpoints (`.pt`, `.pth`) or large arrays (`.npy`).
- **New eras:** add a new `Era_N/` folder with its own README, code and `results/`.

---

## Known limitations

- **Session overlap in the shared split:** the split is made per clip, so clips from the same feeding session are in both train and test. `Era_3/Ver.2/` shows the effect with a session-independent split (CNN6 accuracy 0.463 on 4 unseen sessions).
- **Absolute paths:** `data/index.csv` and `splits/split.csv` store full paths from the laptop that built them. Scripts that read them take a data-root argument or rebuild the paths from `clip_id`.
- **Label formats:** Era 1 predictions use class names; other eras use numbers 0–3 (none, weak, middle, strong).
- **Drive folder names:** each notebook sets its own dataset path near the top; check it before running.
- **Era 4 training budget:** fewer epochs than the paper (teacher 10, student 50) because of the deadline.

---

## Team

| Member | Main contribution |
|---|---|
| Abdullah | Repository setup, data index, shared split, `common/`; Era 4: U-FFIA code adaptation and Kaggle training |
| Gihanga, Nethma | Era 1: acoustic rules and the Mallekh (2003) correlation study |
| Danishya, Nethma | Era 2: CVFAI pipeline, calibration and the Liu (2014) check |
| Wasif, Gihanga | Era 3: CNN6 (Cui 2022) re-implementation, evaluation and session-independent run |
| Gihanga | Era 4: Colab execution notebook |

---

## References

1. Mallekh, R. *et al.* (2003). An acoustic detector of turbot feeding activity. *Aquaculture*, 221, 481–489.
2. Liu, Z. *et al.* (2014). Measuring feeding activity of fish in RAS using computer vision. *Aquacultural Engineering*, 60, 20–27.
3. Cui, M. *et al.* (2022). Fish feeding intensity assessment in aquaculture: a new audio dataset AFFIA3K and a deep learning algorithm. *IEEE MLSP*. doi:10.1109/MLSP55214.2022.9943405
4. Cui, M. *et al.* (2025). Multimodal fish feeding intensity assessment in aquaculture. *IEEE Transactions on Automation Science and Engineering*. doi:10.1109/TASE.2024.3507098
