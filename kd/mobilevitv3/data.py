"""Data side of the MobileViTv3 KD student (contract §3-§4; DoTA: docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md).

* pair_clips():   match every video to its teacher .npy by <split>/<cls>/<id>, with a report.
* make_kd_split(): the 90/10 stratified KD split of the `training` clips (seed 42) - Nexar.
* make_kd_split_grouped(): the DoTA split (grouped by source YouTube video, DoTA contract §5).
* NexarKDClips:    Dataset -> (uint8 (T,H,W,3) RGB frames, float32 (T,768) teacher, relpath).
* CachedFeatClips: Dataset over pre-computed frozen-encoder features (phase-1 speed-up).

Clip keys are relative paths WITHOUT extension in the teacher's naming, e.g.
"training/positive/00001". The video side may use "train"/"test" folder names (that is how the
Kaggle video datasets are laid out); they are mapped to "training"/"testing".

Videos may be .mp4 (Nexar) or .avi (DoTA). Teacher features may be laid out as a tree
<feat_root>/<split>/<cls>/<id>.npy (Nexar) or flat <feat_root>/<cls>/<id>.npy (the DoTA set
vipooshanvip/dota-videomae2-feat-no-ego); teacher_npy() resolves both, the split then comes from
the video's folder.
"""
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)  # DataLoader workers already parallelise decoding (Kaggle has 4 CPUs)

SPLIT_ALIASES = {"train": "training", "training": "training", "test": "testing", "testing": "testing"}
CLASSES = ("positive", "negative")
N_FRAMES = 50
FEAT_DIM = 768
VIDEO_EXTS = (".mp4", ".avi")


@dataclass
class Clip:
    key: str                 # "training/positive/00001"
    split: str               # training | testing
    cls: str                 # positive | negative
    mp4: Optional[str]
    npy: Optional[str]
    n_video_frames: int = -1
    frame_stride: int = 1


def _split_cls_from_path(path: Path) -> Optional[Tuple[str, str]]:
    """Find the <split>/<cls> pair in a path, accepting train/test aliases."""
    parts = [p.lower() for p in path.parts]
    for i in range(len(parts) - 2, 0, -1):
        if parts[i] in CLASSES and parts[i - 1] in SPLIT_ALIASES:
            return SPLIT_ALIASES[parts[i - 1]], parts[i]
    return None


def video_frame_count(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def scan_videos(mp4_roots: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    """{key: video path} over all roots (.mp4 and .avi), plus videos not under <split>/<cls>/."""
    if isinstance(mp4_roots, (str, os.PathLike)):
        mp4_roots = [mp4_roots]
    videos: Dict[str, str] = {}
    unparsed = []
    for root in mp4_roots:
        files = [p for p in Path(root).rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.is_file()]
        for p in sorted(files):
            sc = _split_cls_from_path(p.relative_to(root)) or _split_cls_from_path(p)
            if sc is None:
                unparsed.append(str(p))
                continue
            key = f"{sc[0]}/{sc[1]}/{p.stem}"
            if key in videos and videos[key] != str(p):
                raise ValueError(f"duplicate clip {key}: {videos[key]} and {p}")
            videos[key] = str(p)
    return videos, unparsed


def feat_layout(feat_root: str) -> str:
    """'tree' = <root>/<training|testing>/<cls>/<id>.npy (Nexar, student exports);
    'flat' = <root>/<cls>/<id>.npy (DoTA teacher set dota-videomae2-feat-no-ego)."""
    r = Path(feat_root)
    if any((r / s / c).is_dir() for s in ("training", "testing") for c in CLASSES):
        return "tree"
    if any((r / c).is_dir() for c in CLASSES):
        return "flat"
    raise FileNotFoundError(f"{feat_root}: no <split>/<cls>/ or <cls>/ folders with .npy files")


def teacher_npy(feat_root: str, key: str) -> str:
    """Path of the .npy for clip key '<split>/<cls>/<id>' in either layout (may not exist)."""
    tree = os.path.join(feat_root, key + ".npy")
    if os.path.exists(tree):
        return tree
    return os.path.join(feat_root, key.split("/", 1)[1] + ".npy")


def stride_for(n_video_frames: int, n_frames: int = N_FRAMES, allow_stride: bool = False) -> int:
    if n_video_frames == n_frames:
        return 1
    if allow_stride and n_video_frames >= n_frames and n_video_frames % n_frames == 0:
        return n_video_frames // n_frames
    raise ValueError(f"video has {n_video_frames} frames, expected {n_frames}")


def pair_clips(mp4_roots: Sequence[str], feat_root: str, n_frames: int = N_FRAMES,
               allow_stride: bool = False, check_shapes: bool = True,
               report_path: Optional[str] = None, verbose: bool = True) -> List[Clip]:
    """Pair mp4s (possibly spread over several roots) with teacher npys.

    Returns only matched clips. Asserts (50,768) npy shapes. The mp4 frame count is read from
    the container (fast); NexarKDClips re-checks the decoded count. If a video has k*50 frames
    (e.g. 150 at 30 fps) it is rejected unless allow_stride=True, in which case every k-th frame
    is used -- only do that after the teacher pre-check (precheck_teacher.py) confirms the
    alignment.
    """
    if isinstance(mp4_roots, (str, os.PathLike)):
        mp4_roots = [mp4_roots]
    videos, unparsed = scan_videos(mp4_roots)

    layout = feat_layout(feat_root)
    if layout == "tree":
        feats: Dict[str, str] = {}
        for split in ("training", "testing"):
            for cls in CLASSES:
                d = Path(feat_root) / split / cls
                if d.is_dir():
                    for p in sorted(d.glob("*.npy")):
                        feats[f"{split}/{cls}/{p.stem}"] = str(p)
        flat_unused = []
    else:
        # flat <feat_root>/<cls>/<id>.npy: the split comes from the video's folder
        flat = {f"{cls}/{p.stem}": str(p) for cls in CLASSES
                for p in sorted((Path(feat_root) / cls).glob("*.npy"))}
        feats = {k: flat[k.split("/", 1)[1]] for k in videos if k.split("/", 1)[1] in flat}
        used = {k.split("/", 1)[1] for k in feats}
        flat_unused = sorted(k for k in flat if k not in used)

    matched = sorted(set(videos) & set(feats))
    only_mp4 = sorted(set(videos) - set(feats))
    only_npy = sorted(set(feats) - set(videos)) + [f"(flat) {k}" for k in flat_unused]

    clips, bad = [], []
    stride_counts: Dict[int, int] = {}
    for key in matched:
        split, cls, _ = key.split("/")
        n_vid = video_frame_count(videos[key])
        stride = 1
        if n_vid != n_frames:
            if allow_stride and n_vid >= n_frames and n_vid % n_frames == 0:
                stride = n_vid // n_frames
            else:
                bad.append(f"{key}: video has {n_vid} frames (expected {n_frames})")
                continue
        if check_shapes:
            shp = np.load(feats[key], mmap_mode="r").shape
            if shp != (n_frames, FEAT_DIM):
                bad.append(f"{key}: npy shape {shp} (expected {(n_frames, FEAT_DIM)})")
                continue
        stride_counts[stride] = stride_counts.get(stride, 0) + 1
        clips.append(Clip(key, split, cls, videos[key], feats[key], n_vid, stride))

    lines = ["pairing report", f"mp4 roots : {list(map(str, mp4_roots))}",
             f"feat root : {feat_root}  (layout: {layout})", ""]
    lines.append(f"{'bucket':22s} {'video':>6s} {'npy':>6s} {'paired':>7s}")
    for split in ("training", "testing"):
        for cls in CLASSES:
            b = f"{split}/{cls}/"
            lines.append(f"{b:22s} {sum(k.startswith(b) for k in videos):6d} "
                         f"{sum(k.startswith(b) for k in feats):6d} "
                         f"{sum(c.key.startswith(b) for c in clips):7d}")
    lines.append(f"{'total':22s} {len(videos):6d} {len(feats):6d} {len(clips):7d}")
    lines.append(f"frame stride used: {stride_counts}  (1 = native 10 fps)")
    for title, items in (("video without npy", only_mp4), ("npy without video", only_npy),
                         ("rejected (frames/shape)", bad), ("video not under <split>/<cls>/", unparsed)):
        lines.append(f"{title}: {len(items)}")
        lines += [f"    {x}" for x in items[:50]]
        if len(items) > 50:
            lines.append(f"    ... {len(items) - 50} more")
    report = "\n".join(lines)
    if verbose:
        print(report)
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(report + "\n")
    if any(s != 1 for s in stride_counts):
        print("WARNING: some clips are not 50-frame videos and are being subsampled. Confirm the "
              "teacher alignment with precheck_teacher.py before trusting any result.")
    return clips


def save_clip_index(clips: Sequence[Clip], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(c) for c in clips], indent=0))


def load_clip_index(path: str) -> List[Clip]:
    return [Clip(**d) for d in json.loads(Path(path).read_text())]


# --------------------------------------------------------------------------------------
# KD split (contract §4)
# --------------------------------------------------------------------------------------
def make_kd_split(keys: Iterable[str], seed: int = 42, val_frac: float = 0.1,
                  class_order: Sequence[str] = ("negative", "positive")) -> Tuple[List[str], List[str]]:
    """Stratified 90/10 split of the `training` clips.

    Exact rule (person A must use the same, or simply compare files):
      rng = random.Random(seed), created ONCE;
      for cls in ("negative", "positive")  (sorted order):
          lst = sorted(training keys of that class); rng.shuffle(lst)
          n_val = round(val_frac * len(lst)); val += lst[:n_val]; train += lst[n_val:]
      both lists are returned sorted. Lines look like "training/positive/00001".

    class_order=("positive", "negative") reproduces kd/movinet/data.py make_kd_split exactly
    (DADA plans: both students must write identical kd_splits_dada/*.txt).
    """
    keys = sorted(k for k in keys if k.startswith("training/"))
    rng = random.Random(seed)
    train, val = [], []
    for cls in class_order:
        lst = sorted(k for k in keys if k.split("/")[1] == cls)
        rng.shuffle(lst)
        n_val = int(round(val_frac * len(lst)))
        val += lst[:n_val]
        train += lst[n_val:]
    return sorted(train), sorted(val)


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
# ^ verbatim from docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md §5 (person A pastes the same function)


def check_dota_groups(keys: Iterable[str]) -> None:
    """DoTA contract §5: the first 11 characters of every stem are the YouTube id, followed by '_'."""
    bad = [k for k in keys if len(k.split("/")[-1]) < 12 or k.split("/")[-1][11] != "_"]
    if bad:
        raise ValueError(f"{len(bad)} clip ids do not look like '<11-char YouTube id>_<n>', e.g. {bad[:5]}. "
                         "Agree on a grouping rule with person A and update the contract before splitting.")


def split_report(train: Sequence[str], val: Sequence[str]) -> str:
    def cnt(ks):
        p = sum(k.split("/")[1] == "positive" for k in ks)
        return p, len(ks) - p
    (tp, tn), (vp, vn) = cnt(train), cnt(val)
    g = lambda ks: len({k.split("/")[2][:11] for k in ks})   # noqa: E731
    share = lambda p, n: 100.0 * p / max(p + n, 1)            # noqa: E731
    msg = (f"kd_train {len(train)} ({tp} pos / {tn} neg, {g(train)} source videos)  "
           f"kd_val {len(val)} ({vp} pos / {vn} neg, {g(val)} source videos)  "
           f"positive share train {share(tp, tn):.1f} % vs val {share(vp, vn):.1f} %")
    if abs(share(tp, tn) - share(vp, vn)) > 5.0:
        msg += "  <-- more than 5 points apart: tell person A before training (contract §5)"
    return msg


def stem_of_split_line(line: str) -> str:
    """Same rule as dataset_dota.py:140 ('x/y/<stem>.npz' -> '<stem>')."""
    return line.replace("\\", "/").strip().split("/")[-1].split(".")[0]


def read_pool_list(path: str) -> set:
    """Stems listed in a DoTA split file (e.g. splits_dota/train_split.txt)."""
    return {stem_of_split_line(l) for l in Path(path).read_text().splitlines() if l.strip()}


def read_toa(toa_dir: str, stem: str) -> Optional[int]:
    """Accident frame of a positive clip, read as dataset_dota.py:102-112 does; None if missing."""
    p = os.path.join(toa_dir, stem + ".txt")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return int(f.read())


def read_split(path: str) -> List[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def write_or_check_split(train: List[str], val: List[str], split_dir: str) -> Tuple[List[str], List[str]]:
    """Write kd_train.txt / kd_val.txt, or, if they already exist (e.g. committed by person A),
    check that ours is identical and raise if not."""
    d = Path(split_dir)
    ft, fv = d / "kd_train.txt", d / "kd_val.txt"
    if ft.exists() and fv.exists():
        old_t, old_v = read_split(str(ft)), read_split(str(fv))
        if (old_t, old_v) != (train, val):
            missing = sorted(set(train + val) ^ set(old_t + old_v))
            raise RuntimeError(
                f"existing KD split in {d} differs from the one generated here "
                f"(train {len(old_t)} vs {len(train)}, val {len(old_v)} vs {len(val)}; "
                f"clips in only one of them: {missing[:10]}). Resolve with person A before training.")
        print(f"KD split in {d} already exists and is identical ({len(train)} train / {len(val)} val)")
        return train, val
    d.mkdir(parents=True, exist_ok=True)
    ft.write_text("\n".join(train) + "\n")
    fv.write_text("\n".join(val) + "\n")
    print(f"wrote {ft} ({len(train)}) and {fv} ({len(val)})")
    return train, val


# --------------------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------------------
def decode_clip(mp4: str, size_hw: Tuple[int, int] = (256, 256), n_frames: int = N_FRAMES,
                stride: int = 1) -> np.ndarray:
    """Decode, BGR->RGB, squash-resize the whole frame (no crop). -> uint8 (T,H,W,3) RGB."""
    cap = cv2.VideoCapture(mp4)
    frames, i = [], 0
    h, w = size_hw
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if len(frames) < n_frames:
        raise RuntimeError(f"{mp4}: decoded {len(frames)} frames (stride {stride}), need {n_frames}")
    if len(frames) > n_frames:
        raise RuntimeError(f"{mp4}: decoded {len(frames)} frames (stride {stride}), expected {n_frames}")
    return np.stack(frames)


class NexarKDClips(Dataset):
    """(uint8 (T,H,W,3) RGB, float32 (T,768) teacher, key).

    cache_dir: optional folder of resized uint8 frames (one .npy per clip, written on first
    access, ~9.8 MB per clip at 256x256). Put it on a disk with room (e.g. /tmp on Kaggle).
    """

    def __init__(self, clips: Sequence[Clip], size_hw=(256, 256), cache_dir: Optional[str] = None,
                 with_teacher: bool = True):
        self.clips = list(clips)
        self.size_hw = tuple(size_hw)
        self.cache_dir = cache_dir
        self.with_teacher = with_teacher

    def __len__(self):
        return len(self.clips)

    def _cache_path(self, c: Clip) -> str:
        h, w = self.size_hw
        return os.path.join(self.cache_dir, f"{h}x{w}", c.key + ".npy")

    def frames(self, c: Clip) -> np.ndarray:
        if self.cache_dir:
            p = self._cache_path(c)
            if os.path.exists(p):
                try:
                    return np.load(p)
                except Exception:
                    pass  # partially written file: re-decode
            arr = decode_clip(c.mp4, self.size_hw, stride=c.frame_stride)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f"{p}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, p)
            return arr
        return decode_clip(c.mp4, self.size_hw, stride=c.frame_stride)

    def __getitem__(self, i):
        c = self.clips[i]
        x = torch.from_numpy(self.frames(c))
        if self.with_teacher:
            t = torch.from_numpy(np.load(c.npy).astype(np.float32))
        else:
            t = torch.zeros(0)
        return x, t, c.key


class CachedFeatClips(Dataset):
    """Pre-computed frozen-encoder features (cache_feats.py): (float (T,C), float32 (T,768), key)."""

    def __init__(self, clips: Sequence[Clip], feat_cache_dir: str):
        self.clips = list(clips)
        self.dir = feat_cache_dir

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        c = self.clips[i]
        f = torch.from_numpy(np.load(os.path.join(self.dir, c.key + ".npy")).astype(np.float32))
        t = torch.from_numpy(np.load(c.npy).astype(np.float32))
        return f, t, c.key


def select(clips: Sequence[Clip], keys: Iterable[str]) -> List[Clip]:
    by_key = {c.key: c for c in clips}
    keys = list(keys)
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise KeyError(f"{len(missing)} split clips have no paired mp4/npy, e.g. {missing[:5]}")
    return [by_key[k] for k in keys]
