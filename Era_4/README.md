# Era 4: U-FFIA (Cui et al., 2025)

**Status: not started.**

Planned work: re-implement and evaluate the unified audio–video model from:

> Cui, M. *et al.* (2025). Multimodal fish feeding intensity assessment in aquaculture. *IEEE Transactions on Automation Science and Engineering*. doi:10.1109/TASE.2024.3507098

- **Code:** https://github.com/FishMaster93/U-FFIA
- **Dataset:** AV-FFIA, 27,000 paired 2-second audio and video clips. It is larger than, and different from, AFFIA3K, which Eras 1–3 use.
- **Method:** one transformer that works with audio, video or both together. It uses modality dropout and knowledge distillation.

To do: decide how to keep the Era 4 results comparable with Eras 1–3. One option is to also test on AFFIA3K, using the shared split in `splits/split.csv`.

This folder will follow the same layout as the other eras: a README, the code or notebook, and `results/`.
