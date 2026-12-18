# Era 3, version 2: CNN6 with a session-independent split

A second, independent, AI-assisted re-implementation of CNN6 (Cui et al., 2022) by Gihanga, written from the paper and the authors' public code ([FishMaster93/AFFIA3K](https://github.com/FishMaster93/AFFIA3K)), not from `../era3_cnn6_affia3k.ipynb`.

## Why it exists

The group's shared split is made per clip, so clips from the same feeding session appear in both train and test. This run keeps whole **sessions** apart (session = the date/meal folder, e.g. `6.27(2)`), so the test sessions are never seen in training. It shows how well CNN6 does on new feedings.

## Setup

- Clips: 1,452 matched AFFIA3K audio clips (same list as the shared split)
- Split: 993 train / 228 val / 231 test clips; the test set is 4 unseen sessions (`results/split.csv`)
- Audio: resampled to 128 kHz, log-mel 64 bins, FFT 2,048, hop 1,024 (`results/config.json`)
- Training: batch 300, learning rate 1e-3, 500 epochs, best validation mAP at epoch 353, seed 42, Colab T4

## Results (`results/metrics.json`)

| Split | Test accuracy | Macro F1 | mAP |
|---|---|---|---|
| Session-independent (this run) | 0.463 | 0.419 | 0.430 |
| Shared clip split (`../README.md`) | 0.482 | 0.482 | 0.544 |

The drop is small in accuracy but larger in macro F1 and mAP, which supports the warning in the main README that clip-level scores are optimistic.

## Files

- `Era3_CNN6_Gihanga.ipynb`: the Colab notebook, with outputs
- `results/`: metrics, per-clip predictions, classification report, confusion matrix, training history and figures
