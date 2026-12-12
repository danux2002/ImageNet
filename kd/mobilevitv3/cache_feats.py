#!/usr/bin/env python
"""Phase-1 speed-up (plan §5 step 4): run the FROZEN ImageNet encoder once over kd_train + kd_val
and store a (50, C) float16 array per clip. train.py --feat_cache <out> then trains
FC + LSTM + head on these in minutes (tune the LSTM and lambda), and --init_head <that best.pt>
starts the full fine-tune from the tuned head.

  python kd/mobilevitv3/cache_feats.py --mp4_root <r1> [<r2>] --feat_root <f> \
      --backbone_ckpt <release dir> --out /kaggle/working/kd_mobilevitv3/encfeat_S
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from kd.mobilevitv3.backbone import build_mobilevitv3  # noqa: E402
from kd.mobilevitv3.data import (NexarKDClips, load_clip_index, make_kd_split, pair_clips,  # noqa: E402
                                 read_split, select)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4_root", nargs="+", required=True)
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--clip_index", default="")
    ap.add_argument("--split_dir", default=str(Path(__file__).resolve().parents[2] / "kd_splits"))
    ap.add_argument("--backbone_ckpt", required=True)
    ap.add_argument("--variant", default="S")
    ap.add_argument("--img_size", nargs=2, type=int, default=[256, 256])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir", default="")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--allow_stride", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clips = load_clip_index(a.clip_index) if a.clip_index else pair_clips(a.mp4_root, a.feat_root,
                                                                         allow_stride=a.allow_stride)
    ft, fv = Path(a.split_dir) / "kd_train.txt", Path(a.split_dir) / "kd_val.txt"
    if ft.exists() and fv.exists():
        keys = read_split(str(ft)) + read_split(str(fv))
    else:
        tr, va = make_kd_split([c.key for c in clips])
        keys = tr + va
    todo = [c for c in select(clips, keys) if not os.path.exists(os.path.join(a.out, c.key + ".npy"))]
    print(f"{len(keys)} clips in kd_train+kd_val, {len(todo)} to compute")

    enc = build_mobilevitv3(a.variant, a.backbone_ckpt).to(dev).eval()
    dl = DataLoader(NexarKDClips(todo, tuple(a.img_size), cache_dir=a.cache_dir or None, with_teacher=False),
                    batch_size=1, num_workers=a.num_workers, pin_memory=dev.type == "cuda")
    with torch.no_grad():
        for i, (x, _, key) in enumerate(dl):
            x = x[0].to(dev).movedim(-1, 1).float().div_(255)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                f = enc(x)
            p = os.path.join(a.out, key[0] + ".npy")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, f.float().cpu().numpy().astype(np.float16))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}")
    Path(a.out, "meta.json").write_text(json.dumps({"variant": a.variant, "C": enc.out_dim,
                                                    "img_size": a.img_size, "channel_order": enc.channel_order,
                                                    "backbone_ckpt": a.backbone_ckpt}, indent=1))
    print("done ->", a.out)


if __name__ == "__main__":
    main()
