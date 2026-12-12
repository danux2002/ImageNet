"""Efficiency numbers for the report table (contract §9): params, GFLOPs per frame, FPS.

python kd/movinet/profile_speed.py --ckpt best.pt            # trained student
python kd/movinet/profile_speed.py --variant a0              # untrained, same cost
python kd/movinet/profile_speed.py --variant a0 --teacher    # also VideoMAE-V2 base (one 16x224^2 window per frame)

FPS = streaming, batch 1: one new frame in, one 768-d feature out (20 warm-up iterations dropped).
(Named profile_speed.py, not profile.py, so it does not shadow Python's stdlib 'profile' module.)
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MoViNetStudent, build_from_checkpoint  # noqa: E402


def gflops(fn_module, inputs):
    try:
        from fvcore.nn import FlopCountAnalysis
        fca = FlopCountAnalysis(fn_module, inputs)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        return fca.total() / 1e9
    except Exception as e:  # tracing can fail on exotic ops
        print("  fvcore failed:", type(e).__name__, str(e)[:200])
        return float("nan")


class _Full(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)


@torch.no_grad()
def stream_fps(model, device, n=200, warm=20):
    model.eval().to(device)
    frame = torch.randint(0, 256, (1, model.size, model.size, 3), dtype=torch.uint8, device=device)
    model.reset()
    for _ in range(warm):
        model.forward_stream(frame)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model.forward_stream(frame)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return n / (time.perf_counter() - t)


@torch.no_grad()
def teacher_numbers(device):
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained("OpenGVLab/VideoMAEv2-base", trust_remote_code=True)
    m = AutoModel.from_pretrained("OpenGVLab/VideoMAEv2-base", config=cfg, trust_remote_code=True).eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    x = torch.randn(1, 3, 16, 224, 224)

    class W(torch.nn.Module):
        def __init__(self, mm):
            super().__init__()
            self.mm = mm

        def forward(self, v):
            return self.mm(pixel_values=v)
    gf = gflops(W(m), (x,))
    res = {"params_M": params, "gflops_per_frame": gf}
    for dev in [torch.device("cpu")] + ([device] if device.type == "cuda" else []):
        mm, xx = m.to(dev), x.to(dev)
        for _ in range(3):
            mm(pixel_values=xx)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        n = 20 if dev.type == "cuda" else 3
        t = time.perf_counter()
        for _ in range(n):
            mm(pixel_values=xx)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        res[f"fps_{dev.type}"] = n / (time.perf_counter() - t)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--variant", default="a0")
    ap.add_argument("--teacher", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_from_checkpoint(a.ckpt)[0] if a.ckpt else MoViNetStudent(variant=a.variant, pretrained=False)
    model.eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    T = 50
    clip = torch.randint(0, 256, (1, T, model.size, model.size, 3), dtype=torch.uint8)
    model.reset()
    gf = gflops(_Full(model), (clip,)) / T
    print(f"student {model.config()}  input {model.size}^2")
    print(f"  params {params:.2f} M   GFLOPs/frame {gf:.3f}")
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(0)
        print(f"  FPS streaming GPU ({gpu}): {stream_fps(model, device):.1f}")
    print(f"  FPS streaming CPU ({os.cpu_count()} threads): {stream_fps(model, torch.device('cpu'), n=50, warm=5):.1f}")
    if a.teacher:
        print("teacher VideoMAE-V2 base:", {k: round(v, 3) for k, v in teacher_numbers(device).items()})


if __name__ == "__main__":
    main()
