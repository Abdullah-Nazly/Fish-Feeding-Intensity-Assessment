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



## Results so far

This research evaluates four approaches to fish-feeding intensity assessment, progressing from traditional signal-processing methods to deep-learning models.

The results are presented in two categories because the original historical methods primarily measure relationships with feeding intensity, whereas the recent methods perform four-class classification.

### 1. Historical Methods — Correlation-Based Evaluation

Eras 1 and 2 implement traditional acoustic and computer-vision approaches. Their original methodologies focus on measuring feeding activity and its relationship with feeding intensity rather than directly predicting four feeding classes.

| Era | Method | Input | R² | Pearson r | Spearman ρ | Samples | Details |
|---|---|---|---|---|---|---|---|
| **1** | Acoustic feeding activity — Mallekh et al. (2003) | Audio | 0.139 | 0.373 | 0.464 | 1,501 clips | [`Era_1/results/correlation_results.json`](Era_1/results/correlation_results.json) |
| **2** | CVFAI — Liu et al. (2014) | Video | 0.215 | 0.464 | 0.419 | 3,000 clips | [`Era_2/results/liu_check.json`](Era_2/results/liu_check.json) |

**Evaluation notes:**

- **Era 1:** Acoustic feeding activity was correlated with the four ordered AFFIA3K feeding-intensity levels. The original Mallekh et al. method correlated acoustic activity with pellet count, so this is an adapted evaluation.
- **Era 2:** The table reports clip-level results using setup-normalised CVFAI. At the recording level (100 recordings), R² = 0.320, Pearson r = 0.565, and Spearman ρ = 0.500.
- Both approaches demonstrate positive associations with feeding intensity, although the correlations are moderate.
- These correlation results are not directly comparable with classification accuracy or macro F1.

### 2. Recent Methods — Deep-Learning Classification

Eras 3 and 4 use neural-network architectures to predict four feeding-intensity classes: **None, Weak, Medium, and Strong**.

| Era | Method | Input | Evaluation | Test clips | Accuracy | Macro F1 | mAP | Details |
|---|---|---|---|---|---|---|---|---|
| **3** | CNN6 — Cui et al. (2022) | Audio | Run A: Paper-style split | 200 | **0.705** | **0.706** | **0.774** | [`Era_3/README.md`](Era_3/README.md) |
| **3** | CNN6 — Cui et al. (2022) | Audio | Run B: Shared split | 218 | **0.482** | **0.482** | **0.544** | [`Era_3/README.md`](Era_3/README.md) |
| **4** | U-FFIA — Cui et al. (2025) | Audio-only | Shared split | | | | | [`Era_4/README.md`](Era_4/README.md) |
| **4** | U-FFIA — Cui et al. (2025) | Video-only | Shared split | | | | | [`Era_4/README.md`](Era_4/README.md) |
| **4** | U-FFIA — Cui et al. (2025) | Audio + Video Fusion | Shared split | | | | | [`Era_4/README.md`](Era_4/README.md) |

**Evaluation notes:**

- **Era 3 — Run A:** The CNN6 model achieved 70.5% accuracy and 0.774 mAP using a paper-style evaluation split of 200 test clips. The original paper reported 65.5% accuracy and 0.746 mAP. The results are consistent with a successful reproduction under a comparable evaluation protocol.
- **Era 3 — Run B:** CNN6 achieved 48.2% accuracy, 0.482 macro F1, and 0.544 mAP on the group's shared 218-clip test split.
- **Era 4:** The U-FFIA model supports audio-only, video-only, and audio-video fusion evaluation. Final results will be added after the team confirms the experimental metrics.
- The chance-level accuracy for balanced four-class classification is 25%.

### 3. Important Evaluation Considerations

**Different evaluation protocols:** The historical-method results above use correlation-based assessments across available recordings or clips. The recent-method results report classification performance on held-out test splits. These metrics should not be interpreted as directly interchangeable.

**Session leakage:** The shared split was constructed at the clip level. Clips belonging to the same feeding session may appear in both training and testing. In the shared dataset, 98 of 100 session folders appear across these partitions. Consequently, the reported classification performance may overestimate generalisation to completely unseen feeding sessions.

**Full experiments vs. viva demonstrations:** The values in these tables represent previously recorded experimental results, not the shortened one-epoch demonstrations executed using the `run_era1.py` to `run_era4.py` launchers. Viva demonstration outputs are generated separately and must not replace the full experimental metrics without verification.

---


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
├── Era_1/                  ← Mallekh et al. (2003): acoustic rules
│   ├── m1_acoustic_rules.ipynb
│   └── results/            ← predictions, metrics, figures
│
├── Era_2/                  ← Liu et al. (2014): video CVFAI
│   ├── README.md
│   ├── extract_features.py, calibrate_alpha.py, check_reflections.py, evaluate_cvfai.py
│   └── results/            ← predictions, summary, figures
│
├── Era_3/                  ← Cui et al. (2022): CNN6 on audio
│   ├── README.md           ← full write-up: method, changes, results
│   ├── era3_cnn6_affia3k.ipynb
│   ├── splits/             ← Era 3 clip list and its two splits
│   ├── results/            ← results summary
│   └── Reference/          ← the authors' original code, for comparison
│
├── Era_4/                  ← Cui et al. (2025): U-FFIA (not started)
│   └── README.md
│
└── reports/
    ├── historical/
    └── latest/
```

**The rule:** everything about one era (code, results, notes) lives in its `Era_N/` folder. Things shared by all eras (`common/`, `data/`, `splits/`) stay at the top.

---

## Dataset: AFFIA3K

**AFFIA3K** (Cui et al., 2022) contains 3,000 two-second clips of *Oplegnathus punctatus* in one recirculating tank, with 750 clips per class. Each clip has a hydrophone audio file (256 kHz) and a matching video.

- **Where the files are:** audio and video are **never committed**. They live in the authors' shared Google Drive folder, which each member adds as a shortcut in their own Drive.
- **Matching:** after matching audio to video, **1,452 clips** are kept (`data/index.csv`). These form the shared split.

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

### Local setup

```bash
git clone https://github.com/Abdullah-Nazly/Fish-Feeding-Intensity-Assessment.git
cd Fish-Feeding-Intensity-Assessment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Era 3 needs PyTorch and `torchlibrosa`. Colab already has PyTorch, and the notebook installs `torchlibrosa` itself.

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

## Known issues and to-do

Points for the owners to confirm or fix:

- [ ] **`common/evaluate.py`:** `classification_report` is given `target_names` without `labels`. With text labels, sklearn sorts the classes alphabetically, so the per-class names can be printed next to the wrong rows. Adding `labels=CLASSES` fixes it. Accuracy and macro F1 are not affected.
- [ ] **`Era_2/README.md`:** it quotes accuracy 32.6% / macro F1 0.33, while `Era_2/results/summary.json` gives 31.7% / 0.317. (Its file paths were updated to the new `Era_2/` layout.)
- [ ] **Label formats differ:** Era 1 predictions use class names, while Era 2 predictions use numbers 0–3 (none, weak, middle, strong). Agree on one format, ideally class names.
- [ ] **Absolute paths:** `data/index.csv` and `splits/split.csv` store full paths from one laptop. Relative paths (`class/session/file`) would work on every machine.
- [ ] **Drive folder names:** Era 1 and Era 3 use different Drive folder names. Agree on one shared path.
- [ ] **Era 4 (U-FFIA):** not started.

---

## Team

| Member | Main contribution |
|---|---|
| Abdullah | Repository setup, data index, shared split, `common/` |
| Gihanga, Nethma | Era 1: acoustic rules (Mallekh 2003) |
| Nethma, Danishya | Era 2: CVFAI feature pipeline, reflection handling and evaluation |
| Wasif | Era 3: CNN6 (Cui 2022) re-implementation and evaluation |

---

## References

1. Mallekh, R. *et al.* (2003). An acoustic detector of turbot feeding activity. *Aquaculture*, 221, 481–489.
2. Liu, Z. *et al.* (2014). Measuring feeding activity of fish in RAS using computer vision. *Aquacultural Engineering*, 60, 20–27.
3. Cui, M. *et al.* (2022). Fish feeding intensity assessment in aquaculture: a new audio dataset AFFIA3K and a deep learning algorithm. *IEEE MLSP*. doi:10.1109/MLSP55214.2022.9943405
4. Cui, M. *et al.* (2025). Multimodal fish feeding intensity assessment in aquaculture. *IEEE Transactions on Automation Science and Engineering*. doi:10.1109/TASE.2024.3507098
