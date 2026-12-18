# Era 2 – Method 2: CVFAI (Liu et al., 2014) on AFFIA3K

## What we did

We reproduced the computer-vision feeding activity index (CVFAI) of
Liu et al. (2014), *Aquacultural Engineering* 60, 20–27, on AFFIA3K.
CVFAI measures how much the picture changes between frames: more fish
movement means stronger feeding.

- Used **all 3,000 AFFIA3K video clips** (750 per class). Video only, no audio.
- Used **no train/test split**: like Liu, nothing is learned, so every clip is
  processed and compared with its label.
- Kept Liu's pipeline: 15 fps, background suppression (Eq. 5), sum of frame
  differences (Eq. 1), × ω ÷ image size (Eq. 3), glare repair, mean per clip (Eq. 4).
- **Changed the background step.** Liu's V − U − 5 works on his blue-lined tank;
  on AFFIA3K's white tank it removed the fish. We use brightness minus the
  clip's static background instead, with m set per camera setup
  (m = 8 January, 11 June). Fish separation improved from 0.4 to 12.8.
- Compared CVFAI with the AFFIA3K labels (None = 0 … Strong = 3) in place of
  Liu's manual score MOFAI, with a line fit and R², as in Liu's Fig. 10.
- Did not apply Liu's glare threshold (α) or overlap coefficient (ω): both were
  tuned for Liu's tank, and AFFIA3K has no fish counts. Both can be calibrated
  later with `calibrate_liu.py`.

## Files

| File | What it does |
|---|---|
| `build_video_index.py` | Lists every video clip in the class folders and their recording sub-folders → `data/era2_index_video.csv` |
| `calibrate_liu.py` | Sets the tank-specific values: background offset **m** (`m`, automatic); optionally glare threshold **α** (`alpha-export`, `alpha-fit`) and the overlap line for **ω** (`omega-export`, `omega-fit`), which need hand labels |
| `liu_common.py` | Shared functions and the paper's constants (not run directly) |
| `extract_features.py` | Computes one CVFAI per clip → `results/cvfai_all_video.csv` |
| `liu_check.py` | Compares CVFAI with the labels: line fit and R² per clip and per recording, CVFAI per class |
| `era2_cvfai_run.ipynb` | The Colab run of all the steps above, with its outputs |

## How to run (Google Colab, from the repo root)

```python
from google.colab import drive; drive.mount('/content/drive')
%cd <repo folder on Drive>
!pip install -q opencv-python scipy pandas scikit-learn matplotlib
V = "<path to Fish_video_dataset>"
```

```python
!python Era_2/build_video_index.py --video-root "$V"
!python Era_2/calibrate_liu.py m --index data/era2_index_video.csv --split none
!python Era_2/extract_features.py --index data/era2_index_video.csv --split none --out Era_2/results/cvfai_all_video.csv
!python Era_2/liu_check.py --features Era_2/results/cvfai_all_video.csv
```

Optional α and ω calibration (needs hand labels):

```python
!python Era_2/calibrate_liu.py alpha-export --index data/era2_index_video.csv --split none   # label 'reflection' 1/0
!python Era_2/calibrate_liu.py alpha-fit
!python Era_2/calibrate_liu.py omega-export --index data/era2_index_video.csv --split none   # fill 'visible_fish'
!python Era_2/calibrate_liu.py omega-fit --n-total <fish in tank>
```

## Outputs

| File | Shows |
|---|---|
| `data/era2_index_video.csv` | The 3,000 clips: clip_id, video path, label |
| `results/m_calibrated.json` | Background setting per camera setup (channel, sign, m) |
| `results/m_check_jan.png`, `m_check_jun.png` | Grey frame \| Liu's V − U − 5 \| our setting (bright fish on black) |
| `results/cvfai_all_video.csv` | One row per clip: CVFAI, label, setup, recording, original fps, frames used, ω, glare pairs |
| `results/liu_check.json` | R², Pearson r, Spearman ρ per clip and per recording; CVFAI per class; Kruskal–Wallis test |
| `results/liu_check.png` | CVFAI box plot per class; recordings vs label with fitted line (like Liu's Fig. 10) |
| `results/liu_check_clips.csv` | Clip table used for the check |
| `results/cvfai_test.csv` | Quick 20-clip test run of `extract_features.py` |

## Results (3,000 clips, no α or ω correction, CVFAI divided by its camera-setup median)

| | R² | Pearson r | Spearman ρ | n |
|---|---|---|---|---|
| Per clip | 0.22 | 0.46 | 0.42 | 3,000 |
| Per recording | 0.32 | 0.57 | 0.50 | 100 |
| Liu et al. (2014), vs MOFAI | 0.92 | – | – | 25 |

Median CVFAI: None 2.36, Weak 2.43, Medium 2.73, Strong 3.91
(Kruskal–Wallis H = 569, p < 0.001). CVFAI rises with feeding intensity and
separates Strong clearly; None and Weak overlap.


## Glare (α) and overlap (ω): why they were not applied

**What they are.**

α is a cut-off: if bright reflection edges cover more than α of a frame, that frame is treated as glare and its score is rebuilt from its neighbours. Liu set α = 0.014 by looking at over 4,000 frames of his tank.
ω boosts the score when fish hide behind each other: ω = 2 × (all fish) ÷ (visible fish in two frames). Liu used his 25 fish and a line from 75 images he counted by hand.

**Why we left them out.**

They are tank-specific, not fixed constants. Liu's α = 0.014 flagged almost every AFFIA3K frame, because the tank rim and central cylinder have strong edges in every frame.
AFFIA3K has no fish counts, so ω cannot be set without counting fish by hand.
Steady reflections are already removed: our background step subtracts everything that does not move during a clip (rim, cylinder, fixed glare).
The pipeline is unchanged: both steps are in the code, set to "no correction" (no glare frames, ω = 1). They can be switched on with calibrate_liu.py alpha-export / alpha-fit and omega-export / omega-fit, using Liu's own procedure on hand-labelled frames.

**Possible effect.** Without ω, movement hidden by overlapping fish is missed, which may lower Strong scores. Without α, flickering glare counts as movement, which may raise some scores.