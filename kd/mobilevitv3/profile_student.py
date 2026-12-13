#!/usr/bin/env python
"""Params, GFLOPs per frame and streaming FPS (plan step 6.4, contract §9).

(Named profile_student.py, not profile.py: a file called profile.py next to the scripts would
shadow Python's stdlib `profile` module, which cProfile -- imported by torch -- depends on.)

  GFLOPs/frame : fvcore on one full clip (1, 50, H, W, 3) divided by 50 (contract §9). fvcore
                 counts one multiply-add as one flop (= MACs, the convention of the MobileViT
                 papers, whose "1.84 GFLOPs" for v3-S is cvnets' MAC count). fvcore has no LSTM
                 handle, so the LSTM is added analytically: 4*(in*h + h*h) MACs/step/layer.
  FPS          : batch 1, streaming (forward_stream: one new frame in, one 768-d feature out),
                 20 warm-up iterations discarded, frames already on the device (no decoding).

  python kd/mobilevitv3/profile_student.py --ckpt run_S/best.pt [--devices cuda cpu] [--threads 4]
  python kd/mobilevitv3/profile_student.py --variant S          # untrained student, same cost
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from kd.mobilevitv3.model import build_student, load_student  # noqa: E402
from kd.mobilevitv3.vendor.mobilevitv3 import MultiHeadAttention  # noqa: E402


def count_params(m):
    enc = sum(p.numel() for n, p in m.encoder.named_parameters() if ".classifier." not in f".{n}")
    head = sum(p.numel() for p in m.head_parameters())
    return enc, head


def lstm_macs_per_step(m):
    if m.temporal_type != "lstm":
        return 0
    l = m.temporal
    h, i = l.hidden_size, l.input_size
    return sum(4 * ((i if k == 0 else h) * h + h * h) for k in range(l.num_layers))


def gflops_per_frame(m, H, W, T=50):
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        print("fvcore missing: pip install fvcore")
        return None
    # The encoder sees every frame independently, so clip FLOPs = T * (one frame through the
    # encoder) + (temporal head over the (1, T, C) feature sequence). Counting it in two traced
    # pieces is exact and avoids tracing a 50-image batch (which crashed torch's tracer on Windows CPU).
    MultiHeadAttention.USE_SDPA = False        # explicit matmuls so fvcore can count attention
    unsupported = {}
    try:
        m = m.cpu().float().eval()
        frame = torch.rand(1, 3, H, W)
        f_enc = FlopCountAnalysis(m.encoder, (frame,))
        f_enc.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        enc_frame = f_enc.total()
        unsupported.update(f_enc.unsupported_ops())
        feats = torch.randn(1, T, m.encoder.out_dim)
        f_head = FlopCountAnalysis(_HeadOnly(m), (feats,))
        f_head.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        head_clip = f_head.total()
        unsupported.update(f_head.unsupported_ops())
    finally:
        MultiHeadAttention.USE_SDPA = True
    lstm = lstm_macs_per_step(m)
    clip_total = T * enc_frame + head_clip + T * lstm
    return {"clip_total": clip_total, "encoder_per_frame": enc_frame, "head_per_frame_fvcore": head_clip / T,
            "lstm_per_frame_analytic": lstm, "per_frame_total": clip_total / T,
            "unsupported_ops": dict(unsupported)}


class _HeadOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, feats):
        return self.m.head_from_feats(feats)


@torch.no_grad()
def stream_fps(m, dev, H, W, iters, warmup, half=False):
    m = m.to(dev).eval()
    frame = torch.randint(0, 256, (1, H, W, 3), dtype=torch.uint8, device=dev)
    state = None
    ctx = torch.autocast("cuda", dtype=torch.float16) if half else torch.autocast(dev.type, enabled=False)
    with ctx:
        for i in range(warmup + iters):
            if i == warmup:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            if i % 50 == 0:
                state = None                    # like a new 50-frame clip
            _, state = m.forward_stream(frame, state)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return iters / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--variant", default="S")
    ap.add_argument("--temporal", default="lstm")
    ap.add_argument("--arch", default="v2", choices=["v1", "v2"])
    ap.add_argument("--img_size", nargs=2, type=int, default=[256, 256])
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (Kaggle has 4)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--cpu_iters", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    H, W = a.img_size

    if a.ckpt:
        m, ck = load_student(a.ckpt, verbose=False)
        name = f"{ck['student_cfg']['variant']} ({ck['student_cfg']['temporal']})"
    else:
        from kd.mobilevitv3.model import V1_CFG, V2_CFG
        cfg = dict(V1_CFG if a.arch == "v1" else V2_CFG, variant=a.variant, temporal=a.temporal)
        m = build_student(cfg, None, verbose=False)
        name = f"{a.variant} ({a.temporal}, untrained)"
    enc, head = count_params(m)
    res = {"model": name, "img_size": [H, W], "params_encoder_M": enc / 1e6, "params_head_M": head / 1e6,
           "params_total_M": (enc + head) / 1e6}
    print(f"params: encoder {enc / 1e6:.3f} M (ImageNet classifier excluded) + head {head / 1e6:.3f} M "
          f"= {(enc + head) / 1e6:.3f} M")

    g = gflops_per_frame(m, H, W)
    if g:
        res["gflops"] = {k: (v / 1e9 if isinstance(v, (int, float)) else v) for k, v in g.items()}
        print(f"GFLOPs (fvcore, multiply-add = 1): per frame {g['per_frame_total'] / 1e9:.3f} "
              f"[encoder {g['encoder_per_frame'] / 1e9:.3f} + head {g['head_per_frame_fvcore'] / 1e9:.4f} "
              f"+ LSTM {g['lstm_per_frame_analytic'] / 1e9:.4f} analytic]")
        print(f"  ops fvcore skipped: {g['unsupported_ops']}")

    res["fps"] = {}
    for d in a.devices:
        if d == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(d)
        if d == "cpu":
            torch.set_num_threads(a.threads)
            fps = stream_fps(m, dev, H, W, a.cpu_iters, a.warmup)
            res["fps"][f"cpu_{a.threads}threads_fp32"] = fps
            print(f"FPS cpu ({a.threads} threads, fp32, batch 1 streaming): {fps:.1f}")
        else:
            gpu = torch.cuda.get_device_name(0)
            fps32 = stream_fps(m, dev, H, W, a.iters, a.warmup)
            fps16 = stream_fps(m, dev, H, W, a.iters, a.warmup, half=True)
            res["fps"][f"gpu_fp32 ({gpu})"] = fps32
            res["fps"][f"gpu_fp16_autocast ({gpu})"] = fps16
            print(f"FPS {gpu} (batch 1 streaming): fp32 {fps32:.1f}  fp16-autocast {fps16:.1f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        print("->", a.out)


if __name__ == "__main__":
    main()
