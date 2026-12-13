#!/usr/bin/env python
"""Required student tests (plan §5 step 5, contract §6). Run before trusting any number.

  1. causality : eval mode, fp32. Replace frame 30 with noise -> outputs 0..29 unchanged
                 (max abs diff < 1e-4), outputs 30..49 change.
  2. stream    : forward_stream frame by frame == full-clip forward (max abs diff < 1e-3).
  3. overfit   : 8 real kd_train clips, ~200 steps of the head on frozen-encoder features,
                 KD cosine must exceed 0.95. (needs --mp4_root/--feat_root; --synthetic uses
                 random frames and random targets to exercise the code path only)

  python kd/mobilevitv3/tests_causal.py --backbone_ckpt <release dir>            # tests 1+2, fresh head
  python kd/mobilevitv3/tests_causal.py --ckpt run_S/best.pt                      # tests 1+2, trained student
  python kd/mobilevitv3/tests_causal.py --backbone_ckpt <dir> --mp4_root <r> [<r2>] --feat_root <f>   # all 3
Exit code 1 if any test fails.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from kd.mobilevitv3.losses import TeacherStats, kd_loss  # noqa: E402
from kd.mobilevitv3.model import V1_CFG, V2_CFG, build_student, load_student  # noqa: E402


def make_model(a, stats=None, random_gates=True):
    if a.ckpt:
        m, _ = load_student(a.ckpt)
        return m
    cfg = dict(V1_CFG if a.arch == "v1" else V2_CFG, variant=a.variant, route="vendor", temporal=a.temporal)
    m = build_student(cfg, a.backbone_ckpt or None, stats)
    if random_gates:
        # a fresh student has zero shift gates (= no shift); give them non-zero values so the
        # causality / streaming tests really exercise the temporal-shift path
        g = torch.Generator().manual_seed(1)
        for p in m.shift_parameters():
            p.data.copy_(torch.rand(p.shape, generator=g) * 0.8 + 0.2)
    return m


@torch.no_grad()
def test_causality(model, x, k=30):
    model.eval()
    y1 = model(x)
    x2 = x.clone()
    x2[:, k] = torch.randint(0, 256, x2[:, k].shape, dtype=x.dtype, device=x.device)
    y2 = model(x2)
    d = (y1 - y2).abs().amax(dim=(0, 2))                       # per frame
    before, after = d[:k].max().item(), d[k:]
    # hard requirement: nothing before k moves. Frame k must clearly move; later frames must move
    # at all (with an untrained head the perturbation decays through the LSTM, so they can be tiny).
    ok = before < 1e-4 and after[0].item() > 1e-6 and bool((after > 0).all())
    print(f"[1 causality] max|diff| frames <{k}: {before:.2e} (need < 1e-4);  frame {k}: {after[0].item():.2e}; "
          f"frames >={k}: min {after.min().item():.2e}, max {after.max().item():.2e} (must be > 0)  "
          f"-> {'PASS' if ok else 'FAIL'}")
    return ok


@torch.no_grad()
def test_stream(model, x):
    model.eval()
    full = model(x)
    state, outs = None, []
    for t in range(x.shape[1]):
        s, state = model.forward_stream(x[:, t], state)
        outs.append(s)
    stream = torch.stack(outs, 1)
    d = (full - stream).abs().max().item()
    ok = d < 1e-3
    print(f"[2 stream]    max|stream - full| = {d:.2e} (need < 1e-3)  -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_overfit(model, frames_list, targets, stats, steps=200, lr=1e-3, device="cpu"):
    """Train proj+temporal+head on frozen-encoder features of 8 clips; eval-mode cos > 0.95."""
    model.to(device).eval()
    with torch.no_grad():
        feats = torch.stack([model.encode(f.unsqueeze(0).to(device))[0] for f in frames_list])
    t = targets.to(device)
    mean, std = model.t_mean, model.t_std
    params = model.head_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    for step in range(steps):
        model.train()
        model.encoder.eval()
        s_norm = model.head_from_feats(feats)
        out = kd_loss(s_norm, t, mean, std, 1.0)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 50 == 0:
            print(f"    step {step + 1}: loss {out['loss'].item():.4f}  cos {out['cos'].item():.4f}")
    model.eval()
    with torch.no_grad():
        cos = kd_loss(model.head_from_feats(feats), t, mean, std, 1.0)["cos"].item()
    ok = cos > 0.95
    print(f"[3 overfit]   eval cos on the 8 clips after {steps} steps = {cos:.4f} (need > 0.95)  "
          f"-> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="trained student (best.pt/last.pt)")
    ap.add_argument("--backbone_ckpt", default="", help="ImageNet release dir/.pt (fresh student)")
    ap.add_argument("--variant", default="S")
    ap.add_argument("--temporal", default="lstm", choices=["lstm", "tx"])
    ap.add_argument("--arch", default="v2", choices=["v1", "v2"], help="fresh-student architecture")
    ap.add_argument("--img_size", nargs=2, type=int, default=[256, 256])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mp4_root", nargs="*", default=[])
    ap.add_argument("--feat_root", default="")
    ap.add_argument("--split_dir", default=str(Path(__file__).resolve().parents[2] / "kd_splits"))
    ap.add_argument("--allow_stride", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="test 3 on random data (code path only)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--skip", nargs="*", default=[], help="e.g. --skip overfit")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(a.device)
    H, W = a.img_size
    results = {}

    model = make_model(a).to(dev).float()
    x = torch.randint(0, 256, (1, 50, H, W, 3), dtype=torch.uint8, device=dev)
    if "causality" not in a.skip:
        results["causality"] = test_causality(model, x)
    if "stream" not in a.skip:
        results["stream"] = test_stream(model, x)

    if "overfit" not in a.skip and not a.ckpt:
        if a.mp4_root and a.feat_root:
            from kd.mobilevitv3.data import (NexarKDClips, make_kd_split, pair_clips, read_split,
                                             select)
            clips = pair_clips(a.mp4_root, a.feat_root, allow_stride=a.allow_stride, verbose=False)
            sp = Path(a.split_dir) / "kd_train.txt"
            keys = read_split(str(sp)) if sp.exists() else make_kd_split([c.key for c in clips])[0]
            tr = select(clips, keys)
            stats = TeacherStats.compute(c.npy for c in tr)
            pick = [tr[i] for i in np.random.RandomState(0).choice(len(tr), 8, replace=False)]
            ds = NexarKDClips(pick, (H, W))
            items = [ds[i] for i in range(len(ds))]
            frames, targets = [it[0] for it in items], torch.stack([it[1] for it in items])
            print(f"[3 overfit]   clips: {[c.key for c in pick]}")
        elif a.synthetic:
            # each clip = its own coarse random pattern (so clips are distinguishable) + frame noise
            g = torch.Generator().manual_seed(0)
            frames = []
            for _ in range(8):
                pat = torch.randint(0, 256, (1, 3, 8, 8), generator=g).float()
                pat = torch.nn.functional.interpolate(pat, size=(H, W), mode="nearest")[0].permute(1, 2, 0)
                noise = torch.randint(-20, 21, (50, H, W, 3), generator=g).float()
                frames.append((pat + noise).clamp(0, 255).to(torch.uint8))
            # structured like real features: shared mean + per-clip offset + slow per-frame drift
            base = torch.randn(768, generator=g)
            clip = 0.5 * torch.randn(8, 1, 768, generator=g)
            drift = 0.3 * torch.cumsum(torch.randn(8, 50, 768, generator=g), 1) / 50 ** 0.5
            targets = base + clip + drift
            stats = TeacherStats(targets.reshape(-1, 768).mean(0).numpy(), targets.reshape(-1, 768).std(0).numpy())
            print("[3 overfit]   SYNTHETIC data (code path only, not the real test)")
        else:
            frames = None
            print("[3 overfit]   skipped (give --mp4_root and --feat_root, or --synthetic)")
        if frames is not None:
            model = make_model(a, stats, random_gates=False).to(dev).float()
            results["overfit"] = test_overfit(model, frames, targets, stats, steps=a.steps, device=dev)

    print("\nsummary:", {k: ("PASS" if v else "FAIL") for k, v in results.items()})
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
