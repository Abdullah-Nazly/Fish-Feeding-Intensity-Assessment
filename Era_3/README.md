# Era 3: CNN6 on AFFIA3K (Cui et al., 2022)

This folder covers **Era 3** of our group's FFIA review paper (Research Trends, Group 7). It re-implements, retrains and tests the deep-learning model from:

> Cui, M., Liu, X., Zhao, J., Sun, J., Lian, G., Chen, T., Plumbley, M. D., Li, D. and Wang, W. (2022). *Fish Feeding Intensity Assessment in Aquaculture: A New Audio Dataset AFFIA3K and a Deep Learning Algorithm.* IEEE 32nd International Workshop on Machine Learning for Signal Processing (MLSP). [DOI: 10.1109/MLSP55214.2022.9943405](https://doi.org/10.1109/MLSP55214.2022.9943405). Literature review ID: **P037**.

Original code: [github.com/FishMaster93/AFFIA3K](https://github.com/FishMaster93/AFFIA3K). A copy is kept in `Reference/AFFIA3K-main/` (unchanged, except one unused 25 MB pretrained file was removed).

---

## In short

- **What we did:** we retrained the paper's audio model (CNN6) from scratch on the AFFIA3K fish-feeding sounds, using the paper's settings and a split like the paper's.
- **Did it match the paper?** Yes. We got **70.5% accuracy and mAP 0.774**, against the paper's **65.5% and 0.746**. The same classes were easy (Strong, None) and hard (Weak, Medium).
- **Two findings about the original work:**
  - The authors' released code does not run as published, and it does not follow the paper's split.
  - Their released trained model scores about 97% on our test clips, which means it was almost certainly trained on those clips.

---

## 1. Where Era 3 fits in our review

All eras solve the same task: classify a short clip into one of four feeding intensities (**None, Weak, Medium, Strong**).

| Era | Paper | Input | Method | Status |
|---|---|---|---|---|
| 1 | Mallekh et al., 2003 | Sound | Hand-made rule: band-pass filter, sound variance, thresholds | Done |
| 2 | Liu et al., 2014 | Video | Hand-made rule: frame differences (CVFAI), thresholds | Done |
| **3** | **Cui et al., 2022** | **Sound** | **Deep learning: a CNN learns its own features from a mel spectrogram** | **Done (this folder)** |
| 4 | Cui et al., 2025 (U-FFIA) | Sound + video | Transformer that combines both inputs | Done  |

Era 3 is the step from **hand-made rules** to **learned features**: the model works out by itself which sound patterns mean "strong feeding".

---

## 2. The paper in short

| | |
|---|---|
| **Problem** | Camera-based feeding assessment suffers from bad lighting, water reflections and crowded fish. The paper uses an underwater microphone (hydrophone) instead |
| **Dataset** | AFFIA3K: 3,000 two-second sound clips of *Oplegnathus punctatus* (60 fish, one 3 m tank, Yantai, China), 750 per class |
| **Labels** | Made by a fish-feeding technician with help from video. **None**: fish ignore food. **Weak**: fish eat only pellets right in front of them. **Medium**: fish move to food, then return. **Strong**: fish move freely between food and eat everything |
| **Method** | Sound → mel spectrogram (an image of sound energy over time and frequency) → CNN6 (a 4-layer convolutional neural network, about 4.5 M parameters) → one of 4 classes |
| **Split** | Random per class: 700 train and 50 test clips (2,800 / 200). No validation set |
| **Result** | Accuracy 65.5%, mAP 0.746. Beat ResNet22/38/54 and MobileNetV1/V2 |

---

## 3. The dataset

- **3,000 clips** of 2 seconds each, recorded at 256 kHz.
- **4 classes × 25 feeding sessions × 30 clips.**
- The clips come from the authors' Google Drive. They are **not** stored in this repo; we read them in Colab through a Drive shortcut at `MyDrive/RT/Fish_feeding_sounds`.

| Folder | Class | Label number (authors' order) |
|---|---|---|
| `none` | None | 0 |
| `strong` | Strong | 1 |
| `middle` | Medium | 2 |
| `weak` | Weak | 3 |

**How the files are named:**
- A session folder is named `date(meal)-class`. For example, `6.27(2)-1` = 27 June, 2nd feeding that day, class 1 (strong).
- A clip is named `session-clip.wav`. For example, `21-5.wav` = clip 5 of session 21.

**Important:** every feeding session appears in all four classes, because each feeding was cut into a strong part, a medium part and so on. So if clips are split at random (as in the paper), clips from the **same feeding** end up in both training and testing. See [Limitations](#8-limitations).

---

## 4. What we did, step by step

Everything runs in one Colab notebook, `era3_cnn6_affia3k.ipynb`, on a free **T4 GPU**. The notebook sections follow these steps.

| Step | What happens | Notebook section |
|---|---|---|
| 1. Setup | Install `torchlibrosa`, load libraries, set all paths and settings in one place | 1 |
| 2. Connect to data | Mount Google Drive and check the dataset folders | 2 |
| 3. Prepare the audio | Resample every clip from 256 kHz to **128 kHz** (as the paper does, using the authors' method `scipy.signal.resample`). Save all 3,000 clips as one file on Drive, about 3.1 GB, so training is fast | 3 |
| 4. Make the split | Decide which clips are for training, validation and testing (see Section 5) | 4 |
| 5. Build the model | The authors' CNN6, copied line for line from their code. It has 4,569,156 trainable parameters, the same as the paper | 5 |
| 6. Train | 500 epochs with the paper's settings. After every epoch the model is scored on the **validation** clips, and the best epoch is kept. A save point is written every 10 epochs, so training can resume after a disconnect | 6, 7, 9 |
| 7. Test | Load the best epoch and score the **test** clips **once**: accuracy, mAP, per-class precision/recall/F1, confusion matrix | 8, 10 |
| 8. Sanity check | Load the authors' own released model (`best.pt`) and score the same test clips | 11 |
| 9. Summary | Collect all scores into one table | 12 |

**Training details (same as the paper):**
- **Input:** 64 mel bins, window 2048, hop 1024, so each clip becomes a 64 × 251 "sound image".
- **Augmentation:** SpecAugment, which randomly hides small bands of time and frequency during training so the model does not memorise.
- **Loss:** sigmoid output with binary cross-entropy (the paper's Eq. 1).
- **Optimiser:** Adam, learning rate 0.001, batch size 300, 500 epochs.
- **Seed:** 42.
- **Time per epoch:** about 16 s.

---

## 5. The experiment

| Split | Train / Val / Test | Why |
|---|---|---|
| Random per class, seed 42: 650 / 50 / 50 per class | 2,600 / 200 / 200 | To check that we can reproduce the paper's result |

**About the split:** the paper used 700 training clips per class and no validation set. We moved 50 of those 700 into a **validation set**, so we could pick the best epoch without looking at the test clips. The test set stays the paper's size (50 per class).

---

## 6. What we kept the same, and what we changed

**Kept the same as the paper and the authors' code:**
- the dataset, classes and label order
- the resampling method, features and input size
- the CNN6 layers, initialisation, dropout and SpecAugment
- the loss, optimiser, learning rate, batch size and epochs
- how mAP is calculated (the mean of per-class average precision, as in the authors' `evaluate.py`)

**Changed, and why.** We found five problems in the released code:

| Released code | Problem | What we did |
|---|---|---|
| The data path points to the authors' university server and expects a folder called `medium` | We can't reach it, and the Drive folder is called `middle` | Read the Drive copy |
| 100 test clips per class, and 880 to 2,020 training clips per class | Does not match the paper's 700 / 50 split | Wrote our own split files |
| The best epoch is picked using the **test** score | This makes the test score look better than it really is | Picked the best epoch on a separate validation set; scored the test set only once |
| The training script asks for a loss called `clip_ce` | `clip_ce` does not exist in the released `losses.py`, so the script crashes | Used `clip_bce`, the loss written in the paper (Eq. 1) |
| `train.sh` trains ResNet54 with batch size 200 | Not the paper's model or settings | Trained CNN6 with batch size 300 |

A note on parameter counts: printing all the model's weights gives 8,833,156. That includes 4,264,000 **frozen** STFT and mel filter weights that `torchlibrosa` stores inside the model. The **trainable** count is 4,569,156, exactly the paper's number.

---

## 7. Results

### 7.1 Main results

| Model | Test accuracy | Test mAP | Test clips | Best epoch (val mAP) |
|---|---|---|---|---|
| Cui et al. (2022), as reported | 0.655 | 0.746 | 200 | not reported |
| **Ours: paper-style split** | **0.705** | **0.774** | 200 | 484 (0.784) |
| Authors' `best.pt` on our test set* | 0.970 | 0.997 | 200 | 229 (their run) |

\* Sanity check only; not a fair result. See Section 7.4.

### 7.2 Results per class (F1 score)

F1 combines precision and recall into one score: 1.0 is perfect, 0 is worst.

| Class | Paper | Ours |
|---|---|---|
| None | 0.70 | 0.777 |
| Strong | 0.81 | 0.787 |
| Medium (`middle`) | 0.59 | 0.630 |
| Weak | 0.55 | 0.631 |
| **Macro average** | 0.66 | **0.706** |

### 7.3 Confusion matrix

Rows are the true class and columns are the predicted class. The numbers on the diagonal are correct predictions.

50 test clips per class:

| True ↓ / Predicted → | None | Strong | Medium | Weak |
|---|---|---|---|---|
| None | **40** | 1 | 0 | 9 |
| Strong | 1 | **37** | 9 | 3 |
| Medium | 3 | 4 | **29** | 14 |
| Weak | 9 | 2 | 4 | **35** |

### 7.4 What the results mean

**1. We reproduced the paper.**
- Our run scored 70.5% against the paper's 65.5%, and mAP 0.774 against 0.746.
- With only 200 test clips, one run's accuracy can easily move by about ±3%, and our random test clips differ from the authors' (they never published their split). So our result is **consistent with the paper**, not clearly better.
- The pattern is the same as in the paper: **Strong and None are easy, while Weak and Medium are hard and often confused with each other.** In our run, 14 Medium clips were predicted as Weak.

**2. The authors' released model is not the model in the paper.**
- It loads perfectly into our CNN6 and predicts almost every clip correctly (97%). This shows our audio processing and labels match theirs.
- But it scores far above the paper's own 65.5%. It was saved at epoch 229, whereas the paper trained for 500 epochs. Their code also trains on a different, larger data folder, and picks the best epoch on the test set.
- So it was almost certainly trained on the same clips we test on. **Its score must not be reported as a result.**

---

## 8. Limitations

- **Session leakage.** Clips from the same feeding session appear in both training and testing, in all 100 class-session folders. Neighbouring 2-second clips from one feeding sound very similar, so the score probably overestimate how well the model would do on a **new, unseen feeding**. The paper's own split has the same problem.
- **One run.** The run uses a single seed (42). Repeating it with 2 or 3 more seeds would show how much the score varies.
- **One tank, one species.** All data come from one tank of 60 fish of one species, so the results may not transfer to other farms.
- **Small test set.** With 200 clips, a few clips more or less right changes accuracy by about 1 to 2%.

---

## 9. Points for the review paper

- The paper's result can be reproduced from its description, but **not** from its released code without fixes. The code has the wrong data path, a different split, a missing loss function and test-set model selection.
- The released checkpoint does not match the reported results and has likely seen the test clips.
- Random clip-level splitting, as used in the paper and in many later FFIA papers, mixes clips from the same feeding into train and test. This likely makes reported accuracies optimistic.

---

## 10. How to run it yourself

1. In Google Drive, add the authors' AFFIA3K folder as a shortcut inside `MyDrive/RT/`, named `Fish_feeding_sounds`.
2. Open `era3_cnn6_affia3k.ipynb` in Google Colab.
3. Choose **Runtime → Change runtime type → T4 GPU**.
4. Choose **Runtime → Run all**.

**If Colab disconnects:** reconnect and choose **Run all** again. Steps that are already done skip themselves, and training continues from the last save point (every 10 epochs). At most 10 epochs are lost.

**Approximate time on a T4 GPU:**

| Step | Time |
|---|---|
| Preparing the audio (first time only) | about 20 min |
| Training (500 epochs) | about 2.2 h |
| Tests and sanity check | a few minutes |

**What gets saved on Google Drive (not in the repo):**
- `RT/era3_cache/`: the prepared audio (`waveforms_128k.npy`, about 3.1 GB), `meta.csv` and the split files
- `RT/era3_runs/`: `best.pt`, `last.pt`, `history.csv`, the test predictions and the test metrics, plus `results_summary.csv`

Model files (`.pt`) and audio are never committed to GitHub.

---

## 11. Files in this folder

| Path | What it is |
|---|---|
| `README.md` | This file |
| `era3_cnn6_affia3k.ipynb` | The full Colab notebook, with outputs from our runs |
| `splits/meta.csv` | The list of all 3,000 clips: class, label number and session |
| `splits/runA_paper_split.csv` | Which clips are train, val or test |
| `results/results_summary.csv` | The main results table (Section 7.1) |
| `Reference/AFFIA3K-main/` | The authors' released code, unchanged except that the unused 25 MB pretrained file `panns_data/Cnn10_mAP=0.380.pth` was removed (it is in the authors' GitHub repo) |

Per-clip test predictions (`test_predictions_*.csv`) and training histories (`history.csv`) are on Drive in `RT/era3_runs/`. They can be copied to `results/` for scoring with the group's `common/evaluate.py`.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| **Mel spectrogram** | A picture of sound: time on one axis, frequency (on a scale closer to human hearing) on the other, and colour showing energy |
| **CNN** | Convolutional neural network: a model that learns patterns from images, here sound images |
| **Epoch** | One full pass of the model over all training clips |
| **Training / validation / test set** | Clips the model learns from / clips used to choose the best epoch / clips used once at the end to report the final score |
| **Accuracy** | Share of test clips with the correct class |
| **mAP** | Mean average precision: how well the model ranks the correct class above the others, averaged over the 4 classes (1.0 is perfect). It is the paper's main metric |
| **F1 score** | A balance of precision (how many predicted X really are X) and recall (how many real X were found) |
| **SpecAugment** | Randomly hiding small parts of the spectrogram during training so the model does not memorise |
| **Data leakage** | When test clips are too similar to training clips, which makes scores look better than they really are |
| **Checkpoint (`.pt`)** | A saved copy of the model's learned weights |
