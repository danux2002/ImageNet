#!/usr/bin/env python
"""One-time teacher pre-check (contract §10). Needs a GPU and internet (HF download).

Re-runs OpenGVLab/VideoMAEv2-base on a few training clips exactly like
notebooks/nexar-videomae2-feature-extraction-full-data.ipynb (PIL Resize((224,224)), ToTensor,
Normalize(processor mean/std), 16-frame causal window padded with the first frame,
pixel_values (1,3,16,224,224)) and compares per-frame cosine with the stored (50,768) .npy.

If the mp4 has 150 frames (30 fps) it also tests the two plausible ways the 50-row features could
have been made: (a) features at 30 fps then every 3rd row (offsets 0/1/2), and (b) the video first
subsampled to 10 fps (offsets 0/1/2), then 16-frame windows. The best match is reported.
Verdict: PASS if the best per-frame mean cosine > 0.99.

  python kd/mobilevitv3/precheck_teacher.py --mp4_root <r1> [<r2>] --feat_root <f> --n 3 [--allow_stride]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from kd.mobilevitv3.data import scan_videos, teacher_npy  # noqa: E402

N_BUF = 16


def load_teacher(dev):
    from torchvision import transforms
    from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor
    name = "OpenGVLab/VideoMAEv2-base"
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    proc = VideoMAEImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name, config=cfg, trust_remote_code=True).to(dev).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(mean=proc.image_mean, std=proc.image_std)])
    return model, tf


def read_all_frames(mp4):
    cap = cv2.VideoCapture(mp4)
    out = []
    ok, f = cap.read()
    while ok:
        out.append(f)
        ok, f = cap.read()
    return out


@torch.no_grad()
def teacher_features(model, tf, frames_bgr, dev):
    """Same buffer logic as the extraction notebook, one feature per input frame."""
    feats, buf = [], []
    for f in frames_bgr:
        buf.append(tf(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))).to(dev))
        if len(buf) > N_BUF:
            buf.pop(0)
        else:
            buf[:0] = [buf[0]] * (N_BUF - len(buf))
        x = torch.stack(buf, 0).permute(1, 0, 2, 3).unsqueeze(0)
        feats.append(model(pixel_values=x).squeeze(0).float().cpu().numpy())
    return np.array(feats)


def cos_rows(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4_root", nargs="+", required=True)
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tf = load_teacher(dev)

    videos, _ = scan_videos(a.mp4_root)
    keys = [k for k in sorted(videos) if k.startswith("training/")
            and Path(teacher_npy(a.feat_root, k)).exists()]
    pick = [keys[i] for i in np.linspace(0, len(keys) - 1, a.n).astype(int)]
    results = []
    for key in pick:
        stored = np.load(teacher_npy(a.feat_root, key)).astype(np.float32)
        frames = read_all_frames(videos[key])
        n = len(frames)
        cands = {}
        if n == stored.shape[0]:
            cands["native"] = teacher_features(model, tf, frames, dev)
        elif n % stored.shape[0] == 0:
            k = n // stored.shape[0]
            full = teacher_features(model, tf, frames, dev)
            for off in range(k):
                cands[f"(a) {n}-frame feats, rows {off}::{k}"] = full[off::k][:stored.shape[0]]
            for off in range(k):
                cands[f"(b) frames {off}::{k}, then windows"] = teacher_features(model, tf, frames[off::k], dev)
        else:
            print(f"{key}: {n} frames vs {stored.shape[0]} rows - no alignment rule tried")
        for name, f in cands.items():
            c = cos_rows(f[:len(stored)], stored)
            results.append({"clip": key, "video_frames": n, "candidate": name, "cos_mean": float(c.mean()),
                            "cos_min": float(c.min()), "cos_first16": float(c[:16].mean())})
            print(f"{key} ({n} frames) {name:38s} cos mean {c.mean():.4f}  min {c.min():.4f}  "
                  f"first16 {c[:16].mean():.4f}")
    if results:
        by_cand = {}
        for r in results:
            by_cand.setdefault(r["candidate"], []).append(r["cos_mean"])
        best = max(by_cand, key=lambda k: np.mean(by_cand[k]))
        score = float(np.mean(by_cand[best]))
        verdict = "PASS" if score > 0.99 else "FAIL"
        print(f"\nbest alignment: {best}  mean cos {score:.4f}  -> {verdict}")
        if verdict == "FAIL":
            print("The stored features were NOT made the documented way. Tell person A before trusting Stage 1.")
        if a.out:
            Path(a.out).write_text(json.dumps({"results": results, "best": best, "score": score,
                                               "verdict": verdict}, indent=1))


if __name__ == "__main__":
    main()
