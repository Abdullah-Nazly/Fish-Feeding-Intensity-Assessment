# Era 1: Historic Method 1, acoustic detector (Mallekh et al., 2003)

Paper: Mallekh et al. (2003) An acoustic detector of turbot feeding activity. *Aquaculture*. (P004, bib key `mallekh2003`; builds on Lagardère and Mallekh, 2000, P001.)

## Idea
Feeding turbot make sounds while they snap at pellets. In the 6–8 kHz band these stand out from farm noise (about 15 dB, from P001). The detector filters the hydrophone signal to that band and subtracts the background noise measured before feeding. The variance of what remains is the "instantaneous feeding activity". Its integral over a feeding sequence, A, rose linearly with the pellets eaten (A = 11.08 + 0.109 Np, r² = 0.832, n = 75).

## Pipeline: paper vs this code
| Step | Paper (section) | This code | Same / adapted |
|---|---|---|---|
| 0 | Acquisition: "all acoustic energy from 0.1 to 10 kHz" (Table 1) | Low-pass at 10 kHz, then resample from 256 kHz to 24 kHz | Same band; the working rate is our choice (the DSP rate is not given) |
| 1 | 60 Hz high-pass "to increase the rejection of the very low frequencies" (2.1.1) | 2nd-order Butterworth high-pass, 60 Hz (filter type not given) | Same |
| 2 | Elliptic IIR band-pass 6–8 kHz, −40 dB between 5–6 and 8–9 kHz (2.1.1, Table 1) | Elliptic band-pass designed with `ellipord`: pass 6–8 kHz, stop below 5 and above 9 kHz at −40 dB, run causally like the real-time DSP | Same |
| 3 | Variance of the filtered signal = instantaneous feeding activity (2.1.2) | Variance per 23.4 ms window (64 values = the paper's 1.5 s delay, 2.3) | Same; the window length is derived from the paper |
| 4 | Background noise measured just before feeding, subtracted (2.1.1, 2.3) | Median variance of the training "None" clips, subtracted; negative values set to 0, as the paper's graph (Fig. 1) never goes below 0 | **Adapted**: AFFIA3K clips have no pre-feeding part |
| 5 | 64-value moving average for the display (2.3) | Used for the activity-graph figure only | Same |
| 6 | A = ∫ variance dt over the feeding sequence (2.2.2) | A = sum of (variance − background) × 23.4 ms over the 2 s clip | Same |
| 7 | Least-squares line A vs pellets (r² = 0.832); a "threshold level" for control proposed as future work (4.3) | (a) r² and Spearman of A against class 0–3; (b) three threshold levels on A, fitted on training clips → None/Weak/Medium/Strong | **Adapted**: AFFIA3K has classes, not pellet counts |

Not reproduced: the 4 s cumulative-sum plateau analysis (Fig. 3) needs whole meals, and our clips are 2 s long. Two inconsistencies in the paper: it says 6–9 kHz once (2.1.2) but 6–8 kHz everywhere else, and it calls the processed signal a "ratio" in 4.2 but a subtraction in the method (2.1.1, 2.3). We follow the method section: 6–8 kHz with subtraction.

Only training clips set the background and the thresholds. The test clips are used once, in `evaluate_mallekh.py`.

## Run (Colab, from the repo root, Drive mounted)
```bash
pip install -q scipy matplotlib
python Era_1/check_band.py                # optional: spectrum per class, band shaded
python Era_1/extract_features.py          # steps 1-3 (add --limit 5 for a quick test)
python Era_1/calibrate_thresholds.py      # steps 4-7 on training clips
python Era_1/evaluate_mallekh.py          # test metrics and figures
# P001 band as a check:
python Era_1/extract_features.py --band 7000,10000 --tag band7to10
python Era_1/calibrate_thresholds.py --tag band7to10
python Era_1/evaluate_mallekh.py --tag band7to10
```
Audio comes from `MyDrive/Research_Trends/Fish_feeding_sounds/<class>/...`. The laptop paths in `data/index.csv` are mapped there automatically; change this with `--data-root` and `--marker`.

## Outputs (`Era_1/results/`)
- `m1_results.json`: test macro F1, accuracy, per-class F1, confusion matrix, R² and Spearman (activity vs class), time per clip
- `m1_predictions.csv`: clip_id, y_true, y_pred (test clips)
- `m1_features.csv`, `calibration.json`
- Figures: `m1_band_spectrum.png`, `m1_activity_by_class.png`, `m1_activity_graph.png` (like the paper's Fig. 1), `m1_confusion.png`
- `window_variance.npz` is an intermediate file and does not need to be committed.

## Results
_Fill in after the full run: test macro F1, accuracy, per-class F1, R², time per clip, and both bands._

## Limitations
One number (A) must separate four classes, so Weak and Medium are expected to overlap. The background is estimated from other clips, not from the same tank just before feeding. The paper also lists hydrophone contact and oxygen micro-bubbles as noise sources (4.2). Thresholds depend on the hydrophone gain and the farm.
