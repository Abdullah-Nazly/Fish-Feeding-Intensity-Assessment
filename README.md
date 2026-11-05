# Fish Feeding Intensity Assessment (FFIA)

Comparison of historical FFIA methods on the AFFIA3K dataset.  
Two classical methods are implemented and evaluated on the same clips:

| Method | Approach | Input |
|---|---|---|
| M1 — Acoustic rule-based | Fixed frequency-band energy thresholds | Audio |
| M2 — Video features + SVM | Motion + GLCM texture features, RBF-SVM | Video |

---

## Project structure

```
├── common/
│   ├── data_utils.py       # build_index, make_split, load_split
│   └── evaluate.py         # accuracy, F1, confusion matrix
├── data/
│   ├── index.csv           # matched clip index (committed)
│   ├── README.md           # dataset notes and clip counts
│   ├── build_index.ipynb   # run once to generate index.csv + split.csv
│   └── raw/                # audio + video — NOT committed, stays local / on Drive
├── splits/
│   └── split.csv           # shared 70/15/15 stratified split (committed)
├── methods/
│   ├── m1_acoustic_rules/
│   └── m2_video_svm/
├── results/                # prediction CSVs and figures, one subfolder per method
├── reports/
│   ├── historical/         # LaTeX report (this submission)
│   └── latest/             # later report
├── requirements.txt
└── .gitignore
```

---

## Setup — Local

```bash
# 1. Clone the repo
git clone https://github.com/Abdullah-Nazly/Fish-Feeding-Intensity-Assessment.git
cd Fish-Feeding-Intensity-Assessment

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place the raw data (never commit these)
#    data/raw/audio/none|weak|middle|strong/
#    data/raw/video/none|weak|middle|strong/

# 5. Generate index.csv and splits/split.csv
jupyter notebook data/build_index.ipynb
```

---

## Setup — Google Colab

```python
# 1. Mount the shared Google Drive
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# 2. Clone the repo
import os
if not os.path.exists('/content/fish-ffia'):
    !git clone https://github.com/Abdullah-Nazly/Fish-Feeding-Intensity-Assessment.git /content/fish-ffia
%cd /content/fish-ffia

# 3. Install dependencies
!pip install -q -r requirements.txt

# 4. Data paths (shared drive — no download needed)
AUDIO_ROOT = '/content/drive/Shareddrives/YOUR_SHARED_DRIVE_NAME/AFFIA3K/audio'
VIDEO_ROOT  = '/content/drive/Shareddrives/YOUR_SHARED_DRIVE_NAME/AFFIA3K/video'
```

> Replace `YOUR_SHARED_DRIVE_NAME` with the actual shared drive name.  
> `index.csv` and `split.csv` are already in the repo — no need to re-run `build_index.ipynb`.

---

## Running a method

Open the notebook for the method you are working on:

```
methods/m1_acoustic_rules/m1_acoustic_rules.ipynb
methods/m2_video_svm/m2_video_svm.ipynb
```

Each method reads from `splits/split.csv` and writes predictions to:

```
results/<method>/<method>_predictions.csv   # columns: clip_id, true, pred
```

---

## Dataset

**AFFIA3K** (Cui et al., 2022) — 3,000 two-second clips of *Oplegnathus punctatus*,  
4 classes: None, Weak, Middle, Strong.  
After audio-video matching: **1,452 clips kept** across 4 balanced classes.

| Class  | Total | Train | Val | Test |
|--------|-------|-------|-----|------|
| None   | 364   | 255   | 55  | 54   |
| Weak   | 365   | 255   | 55  | 55   |
| Middle | 358   | 251   | 53  | 54   |
| Strong | 365   | 255   | 55  | 55   |
| **Total** | **1452** | **1016** | **218** | **218** |

Split seed: `42`. Committed to `splits/split.csv`.
