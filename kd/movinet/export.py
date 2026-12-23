"""Stage 2 input: run the frozen student on every clip and write (50, 768) float32 .npy files
in exactly the teacher's tree (contract §7).

python kd/movinet/export.py --ckpt /kaggle/working/kd_movinet/a0/best.pt \
       --pairs /kaggle/working/kd_movinet/pairs.csv --out /kaggle/working/kd_movinet/feat_a0

Also prints the student-vs-teacher cosine per split/class (the testing numbers are the
first look at how well alignment generalises to unseen clips).
"""
import argparse
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NexarKDClips, load_pairs  # noqa: E402
from losses import frame_metrics  # noqa: E402
from model import build_from_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = build_from_checkpoint(a.ckpt)
    model.to(device).eval()
    print(f"loaded {a.ckpt} (epoch {ck['epoch']}, val {ck['val']}) config {model.config()}")
    mean, std = model.feat_mean, model.feat_std

    rows = load_pairs(a.pairs)
    ds = NexarKDClips(rows, None, size=model.size, cache_dir=a.cache_dir or None)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=a.workers, pin_memory=True)
    check = set(random.Random(0).sample(range(len(ds)), min(5, len(ds))))
    kept = {}
    cos_by_bucket = defaultdict(list)
    mse_by_bucket = defaultdict(list)
    written = skipped = 0
    with torch.no_grad():
        for i, (frames, target, rel) in enumerate(dl):
            rel = rel[0]
            dst = os.path.join(a.out, rel + ".npy")
            if os.path.exists(dst) and not a.overwrite and i not in check:
                skipped += 1
                continue
            s = model(frames.to(device)).float()            # fp32, teacher scale, (1,50,768)
            cos, _, mse_norm = frame_metrics(s, target.to(device), mean, std)
            r = ds.items[i]
            cos_by_bucket[(r["split"], r["cls"])].append(cos.mean().item())
            mse_by_bucket[(r["split"], r["cls"])].append(mse_norm.mean().item())
            arr = s[0].cpu().numpy().astype(np.float32)
            assert arr.shape == (50, 768) and np.isfinite(arr).all(), (rel, arr.shape)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            np.save(dst, arr)
            written += 1
            if i in check:
                kept[dst] = arr
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(ds)}", flush=True)

    print(f"written {written}, skipped (already present) {skipped} -> {a.out}")
    for p, arr in kept.items():
        back = np.load(p)
        assert back.dtype == np.float32 and back.shape == (50, 768) and np.allclose(back, arr), p
    print(f"verified {len(kept)} random files after reload")
    print("student vs teacher (mean over clips written this run; normalised MSE in teacher-stats space):")
    for k in sorted(cos_by_bucket):
        v = cos_by_bucket[k]
        print(f"  {k[0]:9s} {k[1]:9s} n={len(v):5d}  cos {np.mean(v):.4f}  mse_norm {np.mean(mse_by_bucket[k]):.4f}")


if __name__ == "__main__":
    main()
