"""Step 5 checks. Run before trusting any number.

python kd/movinet/tests_causal.py --variant a0                        # causality + stream (no data needed)
python kd/movinet/tests_causal.py --variant a0 --ckpt best.pt         # same, on a trained student
python kd/movinet/tests_causal.py --overfit --pairs ... --stats ...   # + overfit 8 clips (cos > 0.95)

Exit code 0 only if every requested test passes.
"""
import argparse
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MoViNetStudent, build_from_checkpoint  # noqa: E402


def rand_clip(size, T=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (1, T, size, size, 3), generator=g, dtype=torch.uint8)


@torch.no_grad()
def test_causality(model, device, k=30, tol=1e-4):
    model.eval()
    x = rand_clip(model.size).to(device)
    x2 = x.clone()
    x2[:, k] = torch.randint(0, 256, x2[:, k].shape, dtype=torch.uint8, device=device)
    a, b = model(x).float(), model(x2).float()
    before = (a[:, :k] - b[:, :k]).abs().max().item()
    after = (a[:, k:] - b[:, k:]).abs().max().item()
    ok = before < tol and after > tol
    print(f"[{'PASS' if ok else 'FAIL'}] causality: change in frames <{k}: {before:.2e} (need < {tol}), "
          f"frames >={k}: {after:.2e} (need > {tol})")
    return ok


@torch.no_grad()
def test_stream(model, device, tol=1e-3):
    model.eval()
    x = rand_clip(model.size, seed=1).to(device)
    full = model(x).float()[0]
    model.reset()
    stream = torch.stack([model.forward_stream(x[:, t]) for t in range(x.shape[1])], dim=1).float()[0]
    d = (full - stream).abs().max().item()
    ok = d < tol
    print(f"[{'PASS' if ok else 'FAIL'}] stream == full clip: max abs diff {d:.2e} (need < {tol})")
    return ok


def test_overfit(a):
    import train
    out = tempfile.mkdtemp(prefix="kd_overfit_")
    best = train.main(["--pairs", a.pairs, "--stats", a.stats, "--splits_dir", a.splits_dir,
                       "--out_dir", out, "--variant", a.variant, "--max_train_clips", "8", "--overfit",
                       "--epochs", str(a.overfit_epochs), "--freeze_epochs", "0", "--batch", "4",
                       "--workers", "2", "--log_every", "0", "--lr_backbone", "3e-4", "--lr_head", "3e-3",
                       "--cache_dir", a.cache_dir])
    ok = best > 0.95
    print(f"[{'PASS' if ok else 'FAIL'}] overfit 8 clips: best cos {best:.4f} (need > 0.95)  [{out}]")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="a0")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--stats", default="")
    ap.add_argument("--splits_dir", default="kd_splits")
    ap.add_argument("--cache_dir", default="")
    ap.add_argument("--overfit_epochs", type=int, default=100)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.ckpt:
        model, _ = build_from_checkpoint(a.ckpt)
    else:
        model = MoViNetStudent(variant=a.variant, pretrained=True)
    model.to(device)
    results = [test_causality(model, device), test_stream(model, device)]
    if a.overfit:
        assert a.pairs and a.stats, "--overfit needs --pairs and --stats (run prepare.py first)"
        results.append(test_overfit(a))
    print("ALL PASSED" if all(results) else "SOME TESTS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
