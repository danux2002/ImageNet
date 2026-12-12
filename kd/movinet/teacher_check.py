"""Contract §10 pre-check: are the stored teacher features what we think they are?

Re-runs OpenGVLab/VideoMAEv2-base on a few training clips exactly like
notebooks/nexar-videomae2-feature-extraction-full-data.ipynb (cell 17): cv2 BGR->RGB, PIL,
Resize((224,224)), ToTensor, Normalize(processor mean/std), 16-frame causal window padded
with the first frame, input (1,3,16,224,224). Compares with the stored .npy per frame.

python kd/movinet/teacher_check.py --pairs /kaggle/working/kd_movinet/pairs.csv --n 3
Cosine > 0.99 on every frame => the 50-frame features came from the 10 fps clips as assumed.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_pairs  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()

    from PIL import Image
    from torchvision import transforms
    from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained("OpenGVLab/VideoMAEv2-base", trust_remote_code=True)
    proc = VideoMAEImageProcessor.from_pretrained("OpenGVLab/VideoMAEv2-base")
    m = AutoModel.from_pretrained("OpenGVLab/VideoMAEv2-base", config=cfg, trust_remote_code=True).to(device).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(mean=proc.image_mean, std=proc.image_std)])

    rows = [r for r in load_pairs(a.pairs) if r["split"] == "training"]
    picks = [next(r for r in rows if r["cls"] == "positive"), next(r for r in rows if r["cls"] == "negative")]
    picks += [r for r in rows if r not in picks][: max(0, a.n - 2)]
    all_cos = []
    for r in picks[: a.n]:
        cap = cv2.VideoCapture(r["video"])
        buf, feats = [], []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            buf.append(tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).to(device))
            if len(buf) > 16:
                buf.pop(0)
            else:
                buf[:0] = [buf[0]] * (16 - len(buf))
            x = torch.stack(buf, 0).permute(1, 0, 2, 3).unsqueeze(0)
            feats.append(m(pixel_values=x).squeeze(0).float().cpu().numpy())
        cap.release()
        mine = np.stack(feats)
        stored = np.load(r["feat"])
        T = min(len(mine), len(stored))
        cos = (mine[:T] * stored[:T]).sum(1) / (np.linalg.norm(mine[:T], axis=1) * np.linalg.norm(stored[:T], axis=1))
        all_cos.append(cos)
        print(f"{r['rel']}: recomputed {mine.shape}, stored {stored.shape}, cos min {cos.min():.4f} "
              f"mean {cos.mean():.4f}  max|diff| {np.abs(mine[:T] - stored[:T]).max():.3e}")
    c = np.concatenate(all_cos)
    verdict = "MATCH" if c.min() > 0.99 else "MISMATCH - tell both KD owners before trusting Stage 1"
    print(f"overall cos min {c.min():.4f} mean {c.mean():.4f} -> {verdict}")


if __name__ == "__main__":
    main()
