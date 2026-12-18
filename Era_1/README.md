# Era 1: Mallekh et al. (2003) acoustic feeding detector on AFFIA3K

Paper: Mallekh, R., Lagardère, J.P., Eneau, J.P. and Cloutour, C. (2003) An acoustic detector of turbot feeding activity. *Aquaculture*, 221(1–4), pp. 481–489 (P004, `mallekh2003`).

## What the paper does
A hydrophone records the tank. The sound is filtered to the 6–8 kHz band, where feeding sounds stand out. The variance of the filtered signal is the "instantaneous feeding activity", and the background noise measured before feeding is subtracted. The area under the activity curve over a feeding sequence is the feeding activity **A**. The paper then fits a least-squares line between A and the pellets delivered: A = 11.08 + 0.109 Np, r² = 0.832, n = 75, P < 0.001. **There is no classifier.**

## What this code does
It is the same analysis on all AFFIA3K audio clips (correlation study), with no training, no thresholds and no train/test split.

| Step | Paper | Ours |
|---|---|---|
| Acquisition | 0.1–10 kHz | 10 kHz low-pass, 24 kHz |
| Filter | 60 Hz high-pass + elliptic 6–8 kHz, −40 dB at 5–6 / 8–9 kHz | same |
| Noise | background measured before feeding | median variance of None clips (adapted) |
| Activity | signal variance | variance per 23.4 ms window |
| A | area under the activity curve per meal | same, per 2 s clip |
| Fit | least-squares A vs pellets | least-squares A vs level 0–3 (adapted) |

## Data
AFFIA3K audio, authors' shared Drive folder `Fish_feeding_sounds` (id `18rzXRC4-wwzx3xUJA1Kb-ioIL_oAtcF3`): 3,000 clips, 750 per class, 2 s, 256 kHz mono .wav. Not stored in this repo.

## Run
Open `era1_mallekh_run.ipynb` in Colab and Run all (about 35 min), or:
```bash
python Era_1/mallekh2003_correlation.py --audio-root "<path to Fish_feeding_sounds>"
```
Outputs go to `Era_1/results/` (JSON, per-clip CSV, two figures).

## Results (3,000 clips)

| | Ours | Paper |
|---|---|---|
| n | 3,000 clips | 75 meals |
| r / r² | 0.37 / 0.14 | 0.91 / 0.83 |
| P | 1.2e−97 | < 0.001 |
| Spearman ρ | 0.45 | — |

A rises at every level (None < Weak < Medium < Strong), but Strong is far above the rest, so the straight line explains only 14 %.

