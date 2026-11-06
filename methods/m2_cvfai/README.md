# Method 2: CVFAI (Liu et al., 2014) — reflection handling and evaluation

Pipeline (Nethma): `methods/m2_video_svm/extract_features.py`
Reflection handling (step 5) and evaluation (step 7) (Danishya): this folder and the
reflection functions in `extract_features.py`.

## How to run (from the repo root)

```bash
# 1. Per-clip CVFAI (final setting: no reflection correction)
python methods/m2_video_svm/extract_features.py --data-root <video folder> \
    --out results/m2_cvfai/cvfai_per_clip.csv

# 2. Reflection diagnostic on a few clips per class (all detector settings)
python methods/m2_cvfai/check_reflections.py --data-root <video folder> --per-class 3

# 3. Evaluation: correlation, thresholds on train, test predictions
python methods/m2_cvfai/evaluate_cvfai.py
```

## Reflection handling (Section 2.4 of the paper)

Implemented as published: 5x5 Sobel on the red channel, threshold 0.15, region filling,
frame flagged if the filled area exceeds 0.014 of the image; flagged CVFAI_f values are
interpolated, not dropped (`--reflection-mode paper`).

On AFFIA3K it cannot be used:

| Setting | Frames flagged | What it detects |
|---|---|---|
| `paper` (as published) | 100% (12-clip check) | Central cylinder, tank rim, timestamp |
| `static_removed` (edges present in >= 50% of a clip's frames removed), per-frame scaling | 85.5% (12-clip check) | Fish motion; rises with feeding class |
| `static_removed`, fixed scaling | 0% Jan sessions; 84% overall (1,074 of 1,452 clips fully flagged) | Fish bodies against the pale floor (June sessions) |

No water-surface reflections are visible in either camera setup. Applying the correction
would either change nothing (all frames flagged) or interpolate away real fish motion, so
the final setting is `--reflection-mode none`. Evidence: `results/m2_cvfai/reflection_example.png`,
`reflection_example_june.png`, `reflection_diagnostic.csv`.

## Evaluation (group's addition)

Labels coded none=0, weak=1, middle=2, strong=3. Three ordered thresholds chosen on the
training clips only (maximum macro F1 over a quantile grid); test clips predicted once.
The validation split is not used, as there is nothing else to tune.

Test set (218 clips): Spearman rho = 0.30 (p < 0.001), Pearson r = 0.11 (p = 0.10),
accuracy 32.6%, macro F1 0.33 (chance 0.25). Liu et al. reported r = 0.9195 on their own tank.
Full output: `results/m2_cvfai/summary.json`; predictions: `results/m2_cvfai_predictions.csv`.
