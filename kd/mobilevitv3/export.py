#!/usr/bin/env python
"""Export student features in the teacher's exact format (contract §7, plan step 6).

Every mp4 under --mp4_root (training AND testing) -> <out>/<split>/<cls>/<id>.npy, float32 (50, 768),
eval mode, fp32. Then 5 random files are reloaded and compared with the in-memory output, and the
student-vs-teacher cosine per bucket is reported when --feat_root is given.

  python kd/mobilevitv3/export.py --ckpt run_S/best.pt --mp4_root <r1> [<r2>] \
      --feat_root <teacher feat root> --out /kaggle/working/kd_mobilevitv3/feat_S
The output folder can be passed unchanged to train_nexar.py --img_dataset_path (Stage 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from kd.mobilevitv3.data import (Clip, NexarKDClips, scan_videos, stride_for, teacher_npy,  # noqa: E402
                                 video_frame_count)
from kd.mobilevitv3.model import load_student  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mp4_root", nargs="+", required=True)
    ap.add_argument("--feat_root", default="", help="teacher features, for the cosine report only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["training", "testing"])
    ap.add_argument("--allow_stride", action="store_true")
    ap.add_argument("--cache_dir", default="")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--skip_existing", action="store_true", help="resume an interrupted export")
    ap.add_argument("--n_verify", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ck = load_student(a.ckpt)
    model.to(dev).float().eval()
    img_size = tuple(ck["args"]["img_size"]) if "args" in ck else (256, 256)

    videos, unparsed = scan_videos(a.mp4_root)
    if unparsed:
        print(f"WARNING: {len(unparsed)} mp4 not under <split>/<cls>/ were ignored, e.g. {unparsed[:3]}")
    clips = []
    for key, mp4 in sorted(videos.items()):
        split, cls, _ = key.split("/")
        if split not in a.splits:
            continue
        n = video_frame_count(mp4)
        npy = teacher_npy(a.feat_root, key) if a.feat_root else ""   # tree or flat teacher layout
        clips.append(Clip(key, split, cls, mp4, npy if npy and os.path.exists(npy) else None, n,
                          stride_for(n, allow_stride=a.allow_stride)))
    todo = [c for c in clips if not (a.skip_existing and os.path.exists(os.path.join(a.out, c.key + ".npy")))]
    print(f"{len(clips)} clips found, {len(todo)} to export -> {a.out}  (img {img_size}, device {dev})")
    verify_keys = set(random.Random(a.seed).sample([c.key for c in todo], min(a.n_verify, len(todo))))
    kept = {}

    dl = DataLoader(NexarKDClips(todo, img_size, cache_dir=a.cache_dir or None, with_teacher=False),
                    batch_size=1, num_workers=a.num_workers, pin_memory=dev.type == "cuda")
    cos_by_bucket, mse_by_bucket = {}, {}
    t_mean = model.t_mean.detach().float().cpu().numpy().reshape(-1)
    t_std = model.t_std.detach().float().cpu().numpy().reshape(-1)
    by_key = {c.key: c for c in todo}
    with torch.no_grad():
        for i, (x, _, keys) in enumerate(dl):
            key = keys[0]
            s = model(x.to(dev)).float().cpu().numpy()[0]           # (50, 768) teacher scale, fp32
            assert s.shape == (50, 768) and s.dtype == np.float32 and np.isfinite(s).all(), (key, s.shape)
            p = os.path.join(a.out, key + ".npy")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, s)
            if key in verify_keys:
                kept[key] = (s.copy(), x)
            c = by_key[key]
            if c.npy:
                t = np.load(c.npy).astype(np.float32)
                cos = (s * t).sum(1) / (np.linalg.norm(s, axis=1) * np.linalg.norm(t, axis=1) + 1e-8)
                b = f"{c.split}/{c.cls}"
                cos_by_bucket.setdefault(b, []).append(float(cos.mean()))
                mse_by_bucket.setdefault(b, []).append(float((((s - t) / t_std) ** 2).mean()))
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)}")

    # verification (contract §7): reload == in-memory, and a fresh forward reproduces it
    ok = True
    for key, (s, x) in kept.items():
        r = np.load(os.path.join(a.out, key + ".npy"))
        same = r.dtype == np.float32 and r.shape == (50, 768) and np.array_equal(r, s)
        with torch.no_grad():
            again = model(x.to(dev)).float().cpu().numpy()[0]
        rep = float(np.abs(again - r).max())
        ok &= same and rep < 1e-4
        print(f"verify {key}: reload identical={same}  recompute max|diff|={rep:.2e}")
    report = {"ckpt": a.ckpt, "n_exported": len(todo), "n_total": len(clips), "verify_ok": bool(ok),
              "student_vs_teacher_cos": {b: {"n": len(v), "mean": float(np.mean(v)),
                                             "mse_norm": float(np.mean(mse_by_bucket[b]))}
                                         for b, v in sorted(cos_by_bucket.items())}}
    for b, v in report["student_vs_teacher_cos"].items():
        print(f"student-vs-teacher cos {b:20s} n={v['n']:5d}  mean {v['mean']:.4f}  MSE(norm) {v['mse_norm']:.4f}")
    Path(a.out, "export_report.json").write_text(json.dumps(report, indent=1))
    counts = {f"{s}/{c}": len(list(Path(a.out, s, c).glob('*.npy'))) for s in a.splits
              for c in ("positive", "negative") if Path(a.out, s, c).is_dir()}
    print("files per bucket:", counts)
    if not ok:
        sys.exit("export verification FAILED")


if __name__ == "__main__":
    main()
