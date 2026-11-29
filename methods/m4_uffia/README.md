# M4: U-FFIA — Unified Fish Feeding Intensity Assessment

## Credit

**Original repository:** https://github.com/FishMaster93/U-FFIA (commit `48a96e4`)

**Paper:** Cui, Y., et al. "Multimodal Fish Feeding Intensity Assessment in Aquaculture."
*IEEE Transactions on Automation Science and Engineering*, arXiv:2309.05058v3.

**Original authors:** Yunfan Cui, Zhuangzhuang Du, Daoliang Li et al.

All files in `uffia/` are adapted from the original U-FFIA repository under its original license.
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
2. Enable GPU: Runtime > Change runtime type > T4 GPU
3. Add a Colab Secret named `GITHUB_TOKEN` with your GitHub personal access token
4. Run cells in order:
   - **Cell 1:** Mount Google Drive
   - **Cell 2:** Clone repo
   - **Cell 3:** Install requirements
   - **Cell 4:** Set config paths (edit `DRIVE_DATA_ROOT` to your Drive folder)
   - **Cell 5:** `cache_inputs.py` — preprocess clips to tensors (run once)
   - **Cell 6:** `train_teachers.py` — train CNN10 and S3D teachers
   - **Cell 6b:** Update config with teacher checkpoint paths
   - **Cell 7:** `train_uffia.py` — train U-FFIA student with KD
   - **Cell 8:** `evaluate_uffia.py` — test predictions -> `results/m4_uffia/`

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
