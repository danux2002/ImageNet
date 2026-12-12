#!/usr/bin/env python
"""Backbone sanity check (plan §3 / step 1): strict load + ImageNet top-5 on ~10 images.

Uses the cvnets@d38a116 evaluation preprocessing: short side -> crop+32 (288) with cv2 bilinear,
center-crop 256, divide by 255, no mean/std. Runs every image in BOTH channel orders, because the
pinned cvnets reads images with cv2 (BGR) and never converts them; the order with clearly higher
confidence is the one the checkpoint was trained on.

  python kd/mobilevitv3/sanity_check.py --ckpt <release dir or .pt> [--variant S] [--images dir]
                                         [--mp4 some_clip.mp4]   # also classify a few dashcam frames
Images: --images folder (jpg/png); otherwise skimage's sample images + pytorch/hub dog.jpg.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from kd.mobilevitv3.backbone import build_mobilevitv3  # noqa: E402


def imagenet_classes():
    try:
        from torchvision.models import ResNet50_Weights
        return ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    except Exception:
        return [str(i) for i in range(1000)]


def cvnets_eval_preprocess(rgb: np.ndarray, crop: int = 256) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = crop + 32
    if w < h:
        nh, nw = int(s * h / w), s
    else:
        nh, nw = s, int(s * w / h)
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (nh - crop) // 2, (nw - crop) // 2
    return img[top:top + crop, left:left + crop]


def load_images(folder, mp4, n_frames):
    out = []
    if folder:
        for p in sorted(Path(folder).iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is not None:
                    out.append((p.name, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    else:
        try:
            from skimage import data
            for name in ("astronaut", "coffee", "chelsea", "rocket"):
                out.append((f"skimage.{name}", getattr(data, name)()))
        except Exception as e:
            print("skimage sample images unavailable:", e)
        try:
            import urllib.request
            buf = urllib.request.urlopen("https://github.com/pytorch/hub/raw/master/images/dog.jpg", timeout=20).read()
            bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            out.append(("pytorch-hub dog.jpg (Samoyed)", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        except Exception as e:
            print("dog.jpg download skipped:", e)
    if mp4:
        cap = cv2.VideoCapture(mp4)
        frames = []
        ok, f = cap.read()
        while ok:
            frames.append(f)
            ok, f = cap.read()
        for i in np.linspace(0, len(frames) - 1, n_frames).astype(int):
            out.append((f"{Path(mp4).name}[{i}]", cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", default="S")
    ap.add_argument("--route", default="vendor")
    ap.add_argument("--cvnets_src", default="")
    ap.add_argument("--images", default="")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--n_mp4_frames", type=int, default=4)
    ap.add_argument("--out", default="", help="optional json with the results")
    a = ap.parse_args()

    enc = build_mobilevitv3(a.variant, a.ckpt, route=a.route, cvnets_src=a.cvnets_src or None).eval()
    classes = imagenet_classes()
    imgs = load_images(a.images, a.mp4, a.n_mp4_frames)
    assert imgs, "no images"
    x = torch.from_numpy(np.stack([cvnets_eval_preprocess(im) for _, im in imgs])).permute(0, 3, 1, 2).float() / 255

    report = {"variant": a.variant, "route": a.route, "C": enc.out_dim, "images": []}
    conf = {}
    for order in ("bgr", "rgb"):
        enc.channel_order = order
        with torch.no_grad():
            prob = enc.classify(x).softmax(-1)
        conf[order] = prob.max(-1).values.mean().item()
        print(f"\n--- channel order {order.upper()}  (mean top-1 prob {conf[order]:.3f})")
        for (name, _), p in zip(imgs, prob):
            top = p.topk(5)
            s = ", ".join(f"{classes[i]} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
            print(f"  {name:32s} {s}")
            report["images"].append({"order": order, "image": name, "top5": s})
    best = max(conf, key=conf.get)
    report["mean_top1_prob"] = conf
    report["checkpoint_channel_order"] = best
    with torch.no_grad():
        enc.channel_order = best
        report["feat_shape"] = list(enc(x[:2]).shape)
    print(f"\n=> checkpoint expects {best.upper()} input (mean top-1 prob {conf[best]:.3f} vs "
          f"{min(conf.values()):.3f}). Pooled feature size C = {enc.out_dim}.")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
