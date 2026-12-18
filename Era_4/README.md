# M4: U-FFIA — Unified Fish Feeding Intensity Assessment

## Credit

**Original repository:** https://github.com/FishMaster93/U-FFIA (commit `48a96e4`)

**Paper:** Cui, M., Liu, X., Liu, H., Du, Z., Chen, T., Lian, G., Li, D. and Wang, W. (2025) "Multimodal Fish Feeding Intensity Assessment in Aquaculture."
*IEEE Transactions on Automation Science and Engineering*, 22, pp. 9485–9497. doi:10.1109/TASE.2024.3507098 (arXiv:2309.05058v3).

All files in `uffia/` are adapted from the original U-FFIA repository for academic coursework.
The original repository has no license file, so all rights to that code stay with its authors.
Modifications are listed in the change log table below.

---

## Description

U-FFIA is a unified audio-visual transformer model for fish feeding intensity classification.
It consists of:
- An **MobileNetV2 audio encoder** that extracts features from log-mel spectrograms
- An **S3D video encoder** that processes video frames
- A **unified transformer** that fuses both modalities (or handles single-modality inputs)
- **Modality dropout training** with **knowledge distillation** from pre-trained teacher models (CNN10 for audio, S3D for video)

---

## How to Run (Colab)

1. Open `m4_uffia_colab.ipynb` in Google Colab
2. Enable GPU: Runtime → Change runtime type → **T4 GPU**
3. Add a Colab Secret named `GITHUB_TOKEN` with your GitHub personal access token
4. Edit **cell 2 only**: set `DRIVE_ROOT` and `DATA_DIR` to your Drive layout
5. **Runtime → Run all** — each step resumes after a disconnect, just run all again

### Kaggle (the run used for the reported results)

`m4_uffia_kaggle.ipynb` runs the same scripts on a free Kaggle T4 GPU. It was used for the final results below, after the free Colab GPU quota ran out.

---

## Results (shared split, 218 test clips)

| Input | Test accuracy | Macro F1 |
|---|---|---|
| Audio only | 0.491 | 0.467 |
| Video only | 0.427 | 0.406 |
| **Audio + video** | **0.477** | **0.485** |

Source: [`results/metrics.json`](results/metrics.json); predictions per clip are in `results/predictions_{a,v,av}.csv`.

Training on Kaggle T4: S3D video teacher 10 epochs (~15 min), U-FFIA student 50 epochs (~45 min). Both are fewer epochs than the paper's because of the coursework deadline. The Strong class is recognised well (F1 0.71–0.77); None, Weak and Medium are often confused.

---

## Change Log

| Aspect | Paper / Original | Ours | Reason |
|--------|-----------------|------|--------|
| **Dataset** | AV-FFIA ~27,000 clips | AFFIA3K 1,452 clips | We use the AFFIA3K dataset available to us |
| **Split** | Random 21k/2.8k/2.8k (train/val/test) | Stratified 70/15/15 seed 42 | Consistent split across all our methods |
| **Teachers** | Pre-trained on AV-FFIA | Retrained on our train split | Dataset mismatch; must retrain on AFFIA3K |
| **GPU** | RTX 3090 Ti | Colab T4 | Resource availability |
| **Bug fix: `self.` outside class** | `main_kl_unified.py` lines 64–65 use `self.Pre_AudioModel` and `self.Pre_VideoModel` outside any class definition | Use local variable names `Pre_AudioModel`, `Pre_VideoModel` in `train_uffia.py` | Python syntax error — `self` is not defined in module scope |
| **Bug fix: wrong import name** | `from tasks.unified_kl_tasks import trainer` (file is `unified_kl_task.py`) | Inlined trainer function in `train_uffia.py` | ImportError at runtime |
| **Bug fix: missing F import** | `torch.nn.functional as F` not imported in `unified_kl_task.py` but used for `F.log_softmax` and `F.softmax` | Added `import torch.nn.functional as F` | NameError at runtime |
| **Bug fix: wrong VideoModel import** | `from models.VideoModel import VideoModel_Pre_S3D` (file is `Video_model.py`) | Use `VideoModel_Pre_S3D` from `uffia/video_model.py` | ImportError at runtime |
| **Bug fix: teachers not frozen** | Teachers are built but never loaded with weights, never set to `.eval()`, and gradients are not frozen | Load checkpoint, call `.eval()`, call `.requires_grad_(False)`, wrap inference in `torch.no_grad()` | Teachers would train alongside student, defeating the purpose of KD |
| **Bug fix: KD temperature** | Student logits not divided by T in `F.log_softmax`; loss not scaled by T² | Standard form: `log_softmax(student/T)`, `softmax(teacher/T)`, loss multiplied by T² | Incorrect temperature application reduces KD effectiveness |
| **Class order mapping** | Original order: none=0, strong=1, middle=2, weak=3 | Our order: none=0, weak=1, middle=2, strong=3 | Consistent with our repo standard (see `common/data_utils.py`) |
| **Hard-coded paths** | Absolute server paths scattered throughout source files (e.g., `/mnt/fast/nobackup/...`) | All paths in `config.yaml` only | Portability; required for Colab |
| **Video loading** | Loads from pickle files (`*.pkl`) with pre-extracted features | `cache_inputs.py` decodes raw MP4s with decord/cv2, saves tensors | We have raw MP4 files, not pickle files |
| **num_frames** | 1 (released config) | 4 (paper Section IV-C) | Use paper-reported setting |
| **batch_size** | 30–50 (released configs) | 20 (paper Table III) | Use paper-reported setting |
| **learning_rate** | 1e-5 (one released config) | 1e-4 (paper Section IV-C) | Use paper-reported setting |
| **seed** | 25 (original `main_kl_unified.py`) | 42 (our repo standard) | Consistent across all our methods |
| **Pretrained audio backbone** | `AudioModel_MV2` loads PANNs `MobileNetV2.pth` from hard-coded path | Loaded via `--audio_pretrained` CLI arg; falls back to random weights with a warning if not provided | Hard-coded path replaced with config; paper says to start from AudioSet pretrained weights |
| **Frame count in KD** | Video teacher receives the same 4-frame batch as the student, though it was trained on 16 frames | Student training dataloader returns both student frames (4) and teacher frames (16); teacher sees its own frame count during distillation | Mismatch would cause the teacher to produce soft labels from an input distribution it never saw during training |
| **Cache format** | Not applicable (original used server-side pickle files) | Frames stored as uint8 (0–255) rather than float32 — cache is ~3.5 GB instead of ~14 GB; converted back to float32 on load | Fits within free Google Drive quota; original float32 format would exhaust it |
| **Resume after disconnect** | No resume; a disconnect means restarting training from scratch | Scripts save `*_last.pt` every 10 epochs with full RNG state; rerunning the same cell resumes transparently | Colab T4 sessions disconnect after a few hours; 200 + 50 + 50 epochs cannot complete in one session |
| **Config file not overwritten** | Notebook wrote Colab paths into `config.yaml` via `OmegaConf.save`, which would conflict on `git pull` | All runtime paths passed as CLI args (`--repo_root`, `--data_root`, `--cache_dir`, `--ckpt_dir`); `config.yaml` holds only repo-relative defaults and is never modified at runtime | Avoids dirty tracked files and merge conflicts |
