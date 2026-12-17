"""Calibration steps that Liu et al. (2014) did by hand, redone on AFFIA3K TRAIN clips.

Sub-commands (run from repo root; every step uses training clips only):

  m            Eq. 5 offset m and sign, per camera setup (Section 2.3.2).
               Liu chose m so background pixels go to zero. Here: per clip, the
               temporal median frame is the background; m = 99th percentile of
               p(V - U) on background pixels; p = +1 if fish (moving pixels) are
               higher than background in V - U, else -1. Saves a Fig. 3-style
               check image per setup: LOOK AT IT before using the values.

  omega-export Section 3.1: save ~75 frames per setup and their projected shoal
               area, with an empty 'visible_fish' column to count by hand.
  omega-fit    Fit visible_fish = a * area + b per setup (Fig. 6) and store
               N_total (the number of fish in the tank, from the dataset paper).

  alpha-export Section 3.2: save frames with their red-channel reflection area,
               with an empty 'reflection' column (1 = visible water-surface
               reflection, 0 = none) to fill in by eye.
  alpha-fit    Liu's rule: the lowest alpha for which misclassified frames
               are below 0.5%. If no frame is labelled 1, alpha is not set and
               no reflection correction is applied (state this in the report).
"""

import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

import liu_common as lc

SEED = 42


def load_train(index, split):
    """Training clips if a split file exists; otherwise all clips (Liu used no
    split: his m, alpha and area-count line were set on his own footage)."""
    idx = pd.read_csv(index, keep_default_na=False)
    if split and os.path.exists(split):
        sp = pd.read_csv(split, keep_default_na=False)
        idx = idx.merge(sp[[c for c in sp.columns if c not in idx.columns or c == "clip_id"]],
                        on="clip_id", how="left")
        tr = idx[idx.split == "train"].copy()
    else:
        print("no split file: calibrating on all clips")
        tr = idx.copy()
    tr["setup"] = tr.clip_id.map(lc.setup_of)
    return tr


def sample_clips(tr, per_setup):
    """Stratified by setup and label so every class is represented."""
    rng = np.random.default_rng(SEED)
    out = []
    for (_, _), g in tr.groupby(["setup", "label"]):
        k = min(len(g), max(1, per_setup // 4))
        out.append(g.iloc[rng.choice(len(g), k, replace=False)])
    return pd.concat(out)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print("saved", path)


# ---------------------------------------------------------------- m (Eq. 5)
def cmd_m(a):
    """Choose the Eq. 5 channel, sign and offset m per camera setup.

    Two candidates are scored on how well they separate moving fish from the
    still background (difference of means / background SD):
      vu   : V - U, as in the paper (global offset m)
      y_bg : brightness minus the clip's static background (ADAPTATION)
    The better one is kept. m = 99th percentile of the signed background
    values, so background pixels go to about zero.
    """
    tr = sample_clips(load_train(a.index, a.split), a.clips)
    result = {}
    for setup, g in tr.groupby("setup"):
        acc = {"vu": {"bg": [], "diff": []}, "y_bg": {"bg": [], "diff": []}}
        example = None
        print(f"{setup}: reading {len(g)} clips", flush=True)
        for i, r in enumerate(g.itertuples(index=False), 1):
            frames, _ = lc.read_frames(lc.resolve(r.video_path, a.data_root), lc.PAPER_FPS)
            print(f"  {setup} clip {i}/{len(g)}  {r.clip_id}  ({len(frames)} frames, "
                  f"{frames[0].shape[1]}x{frames[0].shape[0]})", flush=True)
            c = np.stack(frames).astype(np.int16)
            moving = np.abs(c - np.median(c, 0).astype(np.int16)).max(-1) > 25  # fish passed
            still = ~moving.any(0)
            if not still.any() or not moving.any():
                continue
            d = np.stack([lc.v_minus_u(f) for f in frames]).astype(np.float32)
            y = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
            ybg = y - np.median(y, 0)
            for name, arr, bgimg in (("vu", d, np.median(d, 0)), ("y_bg", ybg, None)):
                bgv = bgimg[still] if bgimg is not None else arr[:, still].ravel()
                acc[name]["bg"].append(bgv.ravel())
                acc[name]["diff"].append(float(arr[moving].mean() - bgv.mean()))
            if example is None:
                example = frames
        if example is None:
            print(f"{setup}: no usable clips; keeping paper setting")
            continue
        scores = {}
        for name, v in acc.items():
            bg = np.concatenate(v["bg"])
            diff = float(np.median(v["diff"]))
            scores[name] = (abs(diff) / (bg.std() + 1e-6), diff, bg)
        channel = max(scores, key=lambda k: scores[k][0])
        score, diff, bg = scores[channel]
        pol = 1 if diff >= 0 else -1
        m = int(np.ceil(np.percentile(pol * bg, 99)))
        result[setup] = {"channel": channel, "m": m, "polarity": pol,
                         "separation_vu": round(float(scores["vu"][0]), 3),
                         "separation_y_bg": round(float(scores["y_bg"][0]), 3)}
        print(setup, result[setup])
        mid = len(example) // 2
        panel = np.hstack([cv2.cvtColor(example[mid], cv2.COLOR_BGR2GRAY),
                           lc.background_suppress(example[mid], lc.PAPER_M, 1),
                           lc.suppress_clip(example, result[setup])[mid]])
        cv2.imwrite(os.path.join(a.out_dir, f"m_check_{setup}.png"), panel)
        print(f"  check {a.out_dir}/m_check_{setup}.png: grey | paper (V-U-5) | calibrated")
    save_json(result, os.path.join(a.out_dir, "m_calibrated.json"))


# ---------------------------------------------------------- omega (Eq. 2)
def cmd_omega_export(a):
    m_cfg = lc.load_json(os.path.join(a.out_dir, "m_calibrated.json"))
    tr = sample_clips(load_train(a.index, a.split), a.frames)
    img_dir = os.path.join(a.out_dir, "omega_frames")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i, r in enumerate(tr.itertuples(index=False), 1):
        print(f"  clip {i}/{len(tr)}  {r.clip_id}", flush=True)
        frames, _ = lc.read_frames(lc.resolve(r.video_path, a.data_root), lc.PAPER_FPS)
        f = frames[len(frames) // 2]
        sub = lc.suppress_clip(frames, m_cfg.get(r.setup))[len(frames) // 2]
        name = f"{r.clip_id}.png"
        cv2.imwrite(os.path.join(img_dir, name), f)
        rows.append({"image": name, "setup": r.setup,
                     "area_frac": round(lc.fish_area_fraction(sub), 6), "visible_fish": ""})
    out = os.path.join(a.out_dir, "omega_counts.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Count the fish you can see in each image of {img_dir} "
          f"(occluded fish not counted) and fill 'visible_fish' in {out}.")


def cmd_omega_fit(a):
    df = pd.read_csv(os.path.join(a.out_dir, "omega_counts.csv"))
    df = df[pd.to_numeric(df.visible_fish, errors="coerce").notna()]
    result = {"n_total": a.n_total}
    for setup, g in df.groupby("setup"):
        b1, b0 = np.polyfit(g.area_frac, g.visible_fish.astype(float), 1)
        r = float(np.corrcoef(g.area_frac, g.visible_fish.astype(float))[0, 1])
        result[setup] = {"a": float(b1), "b": float(b0), "r": round(r, 4), "n": int(len(g))}
        print(setup, result[setup], "(Liu: r = 0.9721, n = 75)")
    save_json(result, os.path.join(a.out_dir, "omega_calibrated.json"))


# ------------------------------------------------- alpha (Section 2.4 / 3.2)
def cmd_alpha_export(a):
    tr = sample_clips(load_train(a.index, a.split), a.frames)
    img_dir = os.path.join(a.out_dir, "alpha_frames")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i, r in enumerate(tr.itertuples(index=False), 1):
        print(f"  clip {i}/{len(tr)}  {r.clip_id}", flush=True)
        frames, _ = lc.read_frames(lc.resolve(r.video_path, a.data_root), lc.PAPER_FPS)
        for k in (0, len(frames) // 2, len(frames) - 1):
            name = f"{r.clip_id}_f{k}.png"
            cv2.imwrite(os.path.join(img_dir, name), frames[k])
            rows.append({"image": name, "setup": r.setup,
                         "area": round(lc.reflection_area(frames[k]), 6), "reflection": ""})
    out = os.path.join(a.out_dir, "alpha_labels.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Look at each image in {img_dir}; write 1 in 'reflection' if a water-surface "
          f"light reflection is visible, else 0, in {out}.")


def cmd_alpha_fit(a):
    df = pd.read_csv(os.path.join(a.out_dir, "alpha_labels.csv"))
    df = df[pd.to_numeric(df.reflection, errors="coerce").notna()]
    df["reflection"] = df.reflection.astype(int)
    result = {}
    for setup, g in df.groupby("setup"):
        if g.reflection.sum() == 0:
            print(f"{setup}: no reflection frames labelled -> no correction (alpha not set)")
            continue
        best = None
        for alpha in np.sort(g.area.unique()):
            err = ((g.area > alpha).astype(int) != g.reflection).mean()
            if err < 0.005:                      # Liu: < 0.5% misclassified
                best = float(alpha)
                break
        if best is None:                         # no alpha reaches 0.5%: take the best one
            errs = {float(t): ((g.area > t).astype(int) != g.reflection).mean()
                    for t in g.area.unique()}
            best = min(errs, key=errs.get)
            print(f"{setup}: no alpha reaches < 0.5% error; best error {errs[best]:.3f}")
        result[setup] = round(best, 6)
        print(f"{setup}: alpha = {best:.6f} ({g.reflection.sum()} of {len(g)} frames labelled 1)")
    save_json(result, os.path.join(a.out_dir, "alpha_liu.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["m", "omega-export", "omega-fit",
                                        "alpha-export", "alpha-fit"])
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--split", default="splits/split.csv")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--out-dir", default="Era_2/results")
    ap.add_argument("--clips", type=int, default=40, help="clips per setup for m")
    ap.add_argument("--frames", type=int, default=76, help="frames per setup to label")
    ap.add_argument("--n-total", type=int, default=None,
                    help="fish in the tank (N_total, Eq. 2), from the AFFIA3K paper")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.command == "omega-fit" and not a.n_total:
        ap.error("omega-fit needs --n-total")
    {"m": cmd_m, "omega-export": cmd_omega_export, "omega-fit": cmd_omega_fit,
     "alpha-export": cmd_alpha_export, "alpha-fit": cmd_alpha_fit}[a.command](a)


if __name__ == "__main__":
    main()
