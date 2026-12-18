# data/

Shared dataset index for all eras. **No audio or video is committed**; the clips stay in Google Drive.

## Dataset: AFFIA3K

- **Source:** Cui et al. (2022), [github.com/FishMaster93/AFFIA3K](https://github.com/FishMaster93/AFFIA3K) (Google Drive link in that README), CC BY
- **Fish:** *Oplegnathus punctatus*, one recirculating tank, filmed in January and June
- **Classes:** None, Weak, Middle, Strong
- **What we have:** 1,501 hydrophone audio clips (2 s, 256 kHz) and 3,000 video clips (2 s, 750 per class)

## Matching audio to video

`build_index.ipynb` pairs each audio clip with the video clip of the same session and number. **1,452 clips** have both and form the shared split; the remaining audio clips have no matching video and are dropped.

## Committed files

| File | Description |
|---|---|
| `build_index.ipynb` | Builds `index.csv` and `../splits/split.csv` (stratified 70/15/15, seed 42) |
| `index.csv` | The 1,452 matched clips: `clip_id, audio_path, video_path, label` |
| `era2_index_video.csv` | All 3,000 video clips for the Era 2 study (from `Era_2/build_video_index.py`) |
| `figures/` | `class_balance.png`, `sample_spectrograms.png` |

The paths in `index.csv` and `split.csv` are absolute paths from the machine that built them; use `clip_id` (`class_session_number`) to rebuild them on another machine.

## Expected local layout (not committed)

```
data/raw/
  audio/   none/  weak/  middle/  strong/   (session folders inside)
  video/   none/  weak/  middle/  strong/
```
