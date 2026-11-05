# data/

## Dataset: AFFIA3K

- **Download date:** <!-- fill in when downloaded -->
- **Source:** Cui et al. (2022) — AFFIA3K GitHub / Google Drive
- **Clips:** 3,000 two-second clips of *Oplegnathus punctatus*
- **Classes:** None, Weak, Middle, Strong (750 each)
- **Modalities:** Audio (.wav) + Video (.mp4), matched per clip

## Folder structure (local only — not committed to Git)

```
data/raw/
  audio/
    none/    weak/    middle/    strong/
  video/
    none/    weak/    middle/    strong/
```

## Committed files

| File | Description |
|---|---|
| `index.csv` | One row per matched clip (clip_id, audio_path, video_path, label) |

## Dropped clips

<!-- Record count and reason after running build_index.ipynb -->

## Notes

<!-- Any issues found during download or pairing -->
