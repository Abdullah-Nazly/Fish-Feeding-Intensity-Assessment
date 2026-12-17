# Era 1: Mallekh et al. (2003) acoustic feeding detector on AFFIA3K

Paper: Mallekh, R., Lagardère, J.P., Eneau, J.P. and Cloutour, C. (2003) An acoustic detector of turbot feeding activity. *Aquaculture*, 221(1–4), pp. 481–489. doi:10.1016/S0044-8486(03)00074-7 (bib key `mallekh2003`, P004).

## What the paper does
A hydrophone records the tank. The sound is filtered to the 6–8 kHz band, where feeding sounds stand out. The variance of the filtered signal is the "instantaneous feeding activity", and the background noise measured before feeding is subtracted. The area under the activity curve over a feeding sequence is the feeding activity **A**. The paper then fits a least-squares line between A and the pellets delivered: A = 11.08 + 0.109 Np, r² = 0.832, n = 75, P < 0.001. **There is no classifier.**

## What this code does
It is the same analysis on all AFFIA3K audio clips, with no training, no thresholds and no train/test split.

| Step | Paper | This code |
|---|---|---|
| Acquisition | 0.1–10 kHz (Table 1) | low-pass 10 kHz, resample to 24 kHz |
| Filtering | 60 Hz high-pass + elliptic band-pass 6–8 kHz, −40 dB at 5–6 and 8–9 kHz (2.1.1) | same |
| Activity | signal variance = instantaneous feeding activity (2.1.2) | variance per 23.4 ms window (64 values = 1.5 s, 2.3) |
| Background | measured just before feeding, subtracted (2.1.1, 2.3) | median variance of the None clips (fish not eating), subtracted; negatives set to 0 as in Fig. 1. **Adapted:** AFFIA3K has no pre-feeding recording |
| Feeding activity A | area under the activity graph (2.2.2) | same, over each 2 s clip |
| Analysis | least-squares line A vs pellets, r², P (2.2.2) | least-squares line A vs intensity level (None 0, Weak 1, Medium 2, Strong 3), r, r², P, 95% CI. **Adapted:** AFFIA3K has levels, not pellet counts. Spearman ρ and Kruskal–Wallis added because level is ordinal |

## Data
- `Research_Trends/Fish_feeding_sounds/`: **1,501 hydrophone clips** (none 376, weak 378, middle 370, strong 377), 2 s, 256 kHz, mono .wav. This is the sensor the paper used, so it is the main analysis.
- The 3,000 videos in `Research_Trends/Fish_video_dataset/` carry no usable sound, so they are not used.

## Run (Colab, Drive mounted, from the repo root)
```bash
pip install -q scipy matplotlib
python Era_1/mallekh2003_correlation.py --audio-root "/content/drive/MyDrive/Research_Trends/Fish_feeding_sounds" --limit 20   # quick test
python Era_1/mallekh2003_correlation.py --audio-root "/content/drive/MyDrive/Research_Trends/Fish_feeding_sounds"
```

## Outputs (`Era_1/results/`)
- `correlation_results.json`: regression line, r, r², P, Spearman, Kruskal–Wallis, mean A per class, time per clip
- `clip_activity.csv`: A for every clip
- `fig_A_vs_level.png/.pdf`: A against feeding level, with the line and class means ± 2 SE (like the paper's Fig. 2)
- `fig_activity_example.png/.pdf`: instantaneous activity of a typical Strong and None clip (like Fig. 1)

## Results
_Fill in after the run: n, equation, r², P, Spearman ρ._
