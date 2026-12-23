"""Data side of the MoViNet KD student (contract: docs/kd/KD_SHARED_CONTRACT.md §3-4).

- pair_clips():    match every mp4 to its teacher .npy, check shapes, print a report.
- make_kd_split(): stratified 90/10 split of the *training* clips, seed 42.
- decode_clip():   read a clip with cv2, BGR->RGB, squash-resize to (size, size).
- NexarKDClips:    torch Dataset returning (frames uint8 (T,H,W,3), teacher (T,768) float32, rel).

Keys: every clip is identified by its relative path *without extension* inside the
teacher-feature tree, e.g. "training/positive/00012". Exported student features are
written to the same relative path, so Stage 2 can point at them unchanged.
"""
import csv
import os
import random
from collections import Counter

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

N_FRAMES = 50
FEAT_DIM = 768
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


# --------------------------------------------------------------------------- paths
def _parts(rel):
    return [p for p in rel.replace("\\", "/").split("/") if p]


def split_of(rel):
    low = [p.lower() for p in _parts(rel)[:-1]]
    if any(p.startswith("train") for p in low):
        return "training"
    if any(p.startswith("test") for p in low):
        return "testing"
    return "unknown"


def cls_of(rel):
    """Folder name wins; otherwise the repo's filename rule ('neg' in the name)."""
    low = [p.lower() for p in _parts(rel)]
    if "negative" in low[:-1]:
        return "negative"
    if "positive" in low[:-1]:
        return "positive"
    return "negative" if "neg" in low[-1] else "positive"


def _norm_stem(stem):
    """Clip id without a trailing -neg/_neg marker, so 'train/negative/00012.mp4' (video side)
    and 'training/negative/00012-neg.npy' (feature side) get the same key."""
    low = stem.lower()
    for suf in ("-neg", "_neg"):
        if low.endswith(suf):
            return stem[: -len(suf)]
    return stem


def _index_tree(root, exts):
    """{(split, cls, normalised_id): relpath_with_ext} for every file under root with one of exts."""
    out, dup = {}, []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(exts):
                continue
            rel = os.path.relpath(os.path.join(dirpath, f), root).replace("\\", "/")
            key = (split_of(rel), cls_of(rel), _norm_stem(os.path.splitext(f)[0]))
            if key in out:
                dup.append(rel)
            out[key] = rel
    if dup:
        print(f"WARNING: {len(dup)} duplicate (split, class, id) keys under {root}, e.g. {dup[:3]}")
    return out


def video_frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


# --------------------------------------------------------------------------- pairing
def pair_clips(mp4_root, feat_root, out_csv=None, check_frames=True, n_frames=N_FRAMES):
    """Pair videos with teacher features. Returns the list of good rows (dicts).

    Row keys: rel (feature relpath, no ext), split, cls, video, feat, n_video_frames, video_fps.
    Prints counts per bucket, unmatched files and shape problems.
    """
    vids = _index_tree(mp4_root, VIDEO_EXTS)
    feats = _index_tree(feat_root, (".npy",))
    keys = sorted(set(vids) & set(feats))
    only_vid = sorted(set(vids) - set(feats))
    only_feat = sorted(set(feats) - set(vids))

    rows, bad = [], []
    for k in keys:
        frel = feats[k]
        rel = os.path.splitext(frel)[0]
        fpath = os.path.join(feat_root, frel)
        vpath = os.path.join(mp4_root, vids[k])
        arr = np.load(fpath, mmap_mode="r")
        row = dict(rel=rel, split=k[0], cls=k[1], video=vpath, feat=fpath,
                   feat_shape="x".join(map(str, arr.shape)), n_video_frames=-1, video_fps=-1.0)
        problems = []
        if arr.shape != (n_frames, FEAT_DIM):
            problems.append(f"feat shape {arr.shape}")
        if check_frames:
            n, fps = video_frame_count(vpath)
            row["n_video_frames"], row["video_fps"] = n, round(fps, 2)
            if n != n_frames:
                problems.append(f"video has {n} frames")
        if problems:
            bad.append((rel, problems))
        rows.append(row)

    # ---- report
    print(f"videos found: {len(vids)}   teacher .npy found: {len(feats)}   paired: {len(keys)}")
    print("example video path  :", next(iter(vids.values()), None))
    print("example feature path:", next(iter(feats.values()), None))
    cnt = Counter((r["split"], r["cls"]) for r in rows)
    for s in ("training", "testing", "unknown"):
        for c in ("positive", "negative"):
            if cnt[(s, c)]:
                print(f"  {s:9s} {c:9s} {cnt[(s, c)]:5d}")
    if only_vid:
        print(f"videos without teacher features: {len(only_vid)}  e.g. {[vids[k] for k in only_vid[:5]]}")
    if only_feat:
        print(f"teacher features without video:  {len(only_feat)}  e.g. {[feats[k] for k in only_feat[:5]]}")
    if check_frames:
        fc = Counter(r["n_video_frames"] for r in rows)
        fpsc = Counter(r["video_fps"] for r in rows)
        print(f"video frame counts: {dict(fc.most_common(5))}   fps: {dict(fpsc.most_common(5))}")
    if bad:
        print(f"clips with problems: {len(bad)}  e.g. {bad[:5]}")
    else:
        print(f"all paired clips: teacher ({n_frames}, {FEAT_DIM})" +
              (f" and {n_frames} video frames" if check_frames else ""))

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["rel"])
            w.writeheader()
            w.writerows(rows)
        print("pairing written to", out_csv)
    return rows


def load_pairs(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n_video_frames"] = int(r["n_video_frames"])
    return rows


# --------------------------------------------------------------------------- split
def make_kd_split(rows, out_dir, val_frac=0.1, seed=42):
    """Stratified split of the training clips (contract §4). Returns (train_rels, val_rels).

    If the split files already exist they are re-generated and compared: a difference
    raises, so both team members provably use the same split.
    """
    rng = random.Random(seed)
    train, val = [], []
    for c in ("positive", "negative"):
        ids = sorted(r["rel"] for r in rows if r["split"] == "training" and r["cls"] == c)
        rng.shuffle(ids)
        n_val = int(round(len(ids) * val_frac))
        val += ids[:n_val]
        train += ids[n_val:]
    train, val = sorted(train), sorted(val)
    return write_or_check_split(train, val, out_dir, f"seed {seed}, val_frac {val_frac}")


# ---- DoTA (docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md §5), pasted verbatim from the contract ----
def make_kd_split_grouped(keys, seed=42, val_frac=0.1):
    """keys like 'training/positive/0RJPQ_97dcs_001878'. Returns (train, val), both sorted."""
    keys = sorted(k for k in keys if k.startswith("training/"))
    group = lambda k: k.split("/")[2][:11]
    groups = sorted({group(k) for k in keys})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_target = int(round(val_frac * len(keys)))
    val_groups, n_val = set(), 0
    for g in groups:
        if n_val >= n_target:
            break
        val_groups.add(g)
        n_val += sum(group(k) == g for k in keys)
    val = sorted(k for k in keys if group(k) in val_groups)
    train = sorted(k for k in keys if group(k) not in val_groups)
    return train, val


def check_dota_groups(keys):
    """Contract §5: the first 11 characters of a DoTA stem are the YouTube id, followed by '_'."""
    stems = [k.replace("\\", "/").split("/")[-1] for k in keys]
    bad = [s for s in stems if len(s) < 12 or s[11] != "_"]
    if bad:
        raise ValueError(f"{len(bad)} clip ids do not start with an 11-character YouTube id + '_', e.g. {bad[:5]} "
                         f"(contract §5: agree on a grouping rule before continuing)")
    print(f"grouping check: {len(stems)} clips from {len({s[:11] for s in stems})} source videos")


def split_balance(train, val):
    """Print class counts and the positive share of kd_train / kd_val (contract §5: within 5 points)."""
    def share(lst):
        pos = sum(k.split("/")[1] == "positive" for k in lst)
        return pos, len(lst) - pos, pos / max(1, len(lst))
    (tp, tn, ts), (vp, vn, vs) = share(train), share(val)
    groups = lambda lst: len({k.split("/")[2][:11] for k in lst})
    print(f"kd_train: {tp} pos / {tn} neg ({ts:.1%} pos, {groups(train)} groups) | "
          f"kd_val: {vp} pos / {vn} neg ({vs:.1%} pos, {groups(val)} groups)")
    if abs(ts - vs) > 0.05:
        print(f"WARNING: positive share differs by {abs(ts - vs):.1%} (> 5 points, contract §5): "
              f"tell the other person before training")


def write_or_check_split(train, val, out_dir, note=""):
    """Write kd_train.txt / kd_val.txt, or, if they exist, check that they are identical (raise if not)."""
    os.makedirs(out_dir, exist_ok=True)
    for name, lst in (("kd_train.txt", train), ("kd_val.txt", val)):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            old = [l.strip() for l in open(p) if l.strip()]
            if old != lst:
                raise RuntimeError(f"{p} exists and differs from the regenerated split "
                                   f"({len(old)} vs {len(lst)} lines). Check the pairing before overwriting.")
        else:
            with open(p, "w") as f:
                f.write("\n".join(lst) + "\n")
    print(f"KD split: train {len(train)}  val {len(val)}  ({note})  -> {out_dir}")
    return train, val


def read_toa(toa_dir, stem):
    """Accident frame of a positive clip, read exactly as dataset_dota.py:102-112 does. None if missing."""
    p = os.path.join(toa_dir, stem + ".txt")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return int(f.read())


def read_split(path):
    return [l.strip() for l in open(path) if l.strip()]


# --------------------------------------------------------------------------- decoding
def decode_clip(path, size, n_frames=N_FRAMES, strict=False):
    """All frames of a clip -> uint8 (n_frames, size, size, 3), RGB, squash-resized.

    Short clips are padded by repeating the last frame, long clips truncated
    (strict=True raises instead).
    """
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        raise RuntimeError(f"could not decode any frame from {path}")
    if len(frames) != n_frames:
        if strict:
            raise RuntimeError(f"{path}: {len(frames)} frames, expected {n_frames}")
        frames = frames[:n_frames] + [frames[-1]] * max(0, n_frames - len(frames))
    return np.stack(frames)


class NexarKDClips(Dataset):
    """(frames uint8 (T,H,W,3), teacher float32 (T,768) or empty, rel)."""

    def __init__(self, rows, rels=None, size=172, cache_dir=None, with_target=True, strict=False):
        by_rel = {r["rel"]: r for r in rows}
        rels = sorted(by_rel) if rels is None else list(rels)
        missing = [r for r in rels if r not in by_rel]
        if missing:
            raise KeyError(f"{len(missing)} split entries not in the pairing, e.g. {missing[:3]}")
        self.items = [by_rel[r] for r in rels]
        self.size, self.cache_dir = size, cache_dir
        self.with_target, self.strict = with_target, strict

    def __len__(self):
        return len(self.items)

    def _frames(self, row):
        if self.cache_dir:
            cp = os.path.join(self.cache_dir, f"{self.size}", row["rel"] + ".npy")
            if os.path.exists(cp):
                return np.load(cp)
            fr = decode_clip(row["video"], self.size, strict=self.strict)
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            tmp = cp + ".tmp.npy"
            np.save(tmp, fr)
            os.replace(tmp, cp)
            return fr
        return decode_clip(row["video"], self.size, strict=self.strict)

    def __getitem__(self, i):
        row = self.items[i]
        frames = torch.from_numpy(self._frames(row))
        if self.with_target:
            target = torch.from_numpy(np.load(row["feat"]).astype(np.float32))
        else:
            target = torch.zeros(0)
        return frames, target, row["rel"]
