# Fish Feeding Intensity Assessment (FFIA)

Comparison of historical FFIA methods on the AFFIA3K dataset.  
Two classical methods are implemented and evaluated on the same clips:

| Method | Approach | Input |
|---|---|---|
| M1 — Acoustic rule-based | Fixed frequency-band energy thresholds (Lagardère & Mallekh 2000; Mallekh et al. 2003) | Audio |
| M2 — CVFAI (Liu et al. 2014) | Intensity summation of frame differences, per-session calibrated reflection correction | Video |

---

## Project structure.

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
│   ├── m2_video_svm/       # (deprecated folder, code moved to m2_cvfai/)
│   └── m2_cvfai/           # extract_features.py, calibrate_alpha.py, evaluate_cvfai.py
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

> **Before you start:** Add your GitHub token to Colab Secrets (`🔑` icon in the left panel) with the key name `GITHUB_TOKEN`.

```python
from google.colab import drive, userdata
import os

# 1. Mount Google Drive
drive.mount('/content/drive')

# 2. Clone the repo using your GitHub token
token      = userdata.get('GITHUB_TOKEN')
repo_owner = "Abdullah-Nazly"
repo_name  = "Fish-Feeding-Intensity-Assessment"
if not os.path.exists(f'/content/{repo_name}'):
    os.system(f'git clone https://{token}@github.com/{repo_owner}/{repo_name}.git /content/{repo_name}')

%cd /content/{repo_name}

# 3. Install dependencies
!pip install -q -r requirements.txt

# 4. Verify access to the shared Drive folder
SHARED_FOLDER = '/content/drive/MyDrive/Research_Trends'
if os.path.exists(SHARED_FOLDER):
    print("Connected to Research_Trends:", os.listdir(SHARED_FOLDER))
else:
    print("ERROR: Could not find Research_Trends. Add a shortcut to your My Drive.")

# 5. Data paths (update subfolder name if needed)
AUDIO_ROOT = os.path.join(SHARED_FOLDER, 'AFFIA3K', 'audio')
VIDEO_ROOT = os.path.join(SHARED_FOLDER, 'AFFIA3K', 'video')
```

> `index.csv` and `split.csv` are already committed — no need to re-run `build_index.ipynb`.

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
