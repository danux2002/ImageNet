"""Stage 1: align the MoViNet student to the VideoMAE-V2 teacher features.

Run prepare.py first. Then, e.g.:

python kd/movinet/train.py --out_dir /kaggle/working/kd_movinet/a0 \
       --pairs /kaggle/working/kd_movinet/pairs.csv \
       --stats /kaggle/working/kd_movinet/teacher_stats.npz --splits_dir kd_splits \
       --variant a0 --epochs 30

Outputs in --out_dir: last.pt (resumable), best.pt (best KD-val cosine), metrics.csv,
cos_by_frame.csv (one row per epoch), curves.png.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NexarKDClips, load_pairs, read_split  # noqa: E402
from losses import TeacherStats, frame_metrics, kd_loss  # noqa: E402
from model import VARIANTS, MoViNetStudent  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--pairs", required=True, help="pairs.csv from prepare.py")
    ap.add_argument("--stats", required=True, help="teacher_stats.npz from prepare.py")
    ap.add_argument("--splits_dir", default="kd_splits")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cache_dir", default="", help="optional uint8 frame cache (speeds up decoding)")
    ap.add_argument("--max_train_clips", type=int, default=0, help=">0: use only N training clips (smoke/overfit)")
    ap.add_argument("--overfit", action="store_true", help="validate on the same clips as training")
    # model
    ap.add_argument("--variant", default="a0", choices=sorted(VARIANTS))
    ap.add_argument("--pool", default="frame", choices=["frame", "both"])
    ap.add_argument("--input_norm", default="unit", choices=["unit", "kinetics"])
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--no_pretrained", action="store_true")
    # optimisation
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze_epochs", type=int, default=1, help="epochs with the backbone frozen (phase 1)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr_backbone", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--wd_backbone", type=float, default=0.01)
    ap.add_argument("--wd_head", type=float, default=0.05)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the MSE term")
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--freeze_bn", action="store_true", help="BN statistics frozen in phase 2")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="", help="path to last.pt")
    ap.add_argument("--log_every", type=int, default=20)
    return ap.parse_args(argv)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_lr_lambda(base_lr, min_lr, start_step, warmup_steps, total_steps):
    """Linear warm-up starting at start_step, then cosine to min_lr. 0 before start_step."""
    floor = min_lr / base_lr

    def f(step):
        if step < start_step:
            return 0.0
        s = step - start_step
        if s < warmup_steps:
            return max(floor, (s + 1) / warmup_steps)
        span = max(1, total_steps - start_step - warmup_steps)
        p = min(1.0, (s - warmup_steps) / span)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return f


@torch.no_grad()
def evaluate(model, loader, device, amp, mean, std):
    model.eval()
    n, cos_sum, mse_raw_sum, mse_norm_sum = 0, 0.0, 0.0, 0.0
    cos_frame = None
    for frames, target, _ in loader:
        frames, target = frames.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            s = model(frames)
        cos, mse_raw, mse_norm = frame_metrics(s, target, mean, std)
        b = cos.shape[0]
        n += b
        cos_sum += cos.mean(1).sum().item()
        mse_raw_sum += mse_raw.mean(1).sum().item()
        mse_norm_sum += mse_norm.mean(1).sum().item()
        cf = cos.sum(0).double().cpu()
        cos_frame = cf if cos_frame is None else cos_frame + cf
    return {"val_cos": cos_sum / n, "val_mse_raw": mse_raw_sum / n, "val_mse_norm": mse_norm_sum / n,
            "cos_by_frame": (cos_frame / n).tolist()}


def save_ckpt(path, model, args, epoch, val, extra=None):
    ck = {"model": model.state_dict(), "model_config": model.config(), "args": vars(args),
          "epoch": epoch, "val": {k: v for k, v in val.items() if k != "cos_by_frame"}}
    if extra:
        ck.update(extra)
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def plot_curves(out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = list(csv.DictReader(open(os.path.join(out_dir, "metrics.csv"))))
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], label="train loss")
    ax[0].set_title("train loss")
    ax[1].plot(ep, [float(r["train_cos"]) for r in rows], label="train")
    ax[1].plot(ep, [float(r["val_cos"]) for r in rows], label="val")
    ax[1].set_title("cosine to teacher")
    ax[1].legend()
    cbf = list(csv.reader(open(os.path.join(out_dir, "cos_by_frame.csv"))))[1:]
    for r in cbf[:: max(1, len(cbf) // 5)] + [cbf[-1]]:
        ax[2].plot([float(v) for v in r[1:]], label=f"epoch {r[0]}")
    ax[2].set_title("val cosine by frame index")
    ax[2].set_xlabel("frame")
    ax[2].legend(fontsize=7)
    for a in ax[:2]:
        a.set_xlabel("epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curves.png"), dpi=110)
    plt.close(fig)


def main(argv=None):
    args = get_args(argv)
    seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(args.amp) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"device {device}  amp {amp}  torch {torch.__version__}")
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    # ---------------------------------------------------------------- data
    rows = load_pairs(args.pairs)
    tr = read_split(os.path.join(args.splits_dir, "kd_train.txt"))
    va = read_split(os.path.join(args.splits_dir, "kd_val.txt"))
    if args.max_train_clips:
        tr = random.Random(0).sample(tr, min(args.max_train_clips, len(tr)))
    if args.overfit:
        va = list(tr)
    model = MoViNetStudent(variant=args.variant, pretrained=not args.no_pretrained, pool=args.pool,
                           input_norm=args.input_norm, hidden=args.hidden)
    size = model.size
    cache = args.cache_dir or None
    ds_tr = NexarKDClips(rows, tr, size=size, cache_dir=cache)
    ds_va = NexarKDClips(rows, va, size=size, cache_dir=cache)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, drop_last=len(ds_tr) > args.batch, **kw)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, **kw)
    print(f"clips: train {len(ds_tr)}  val {len(ds_va)}  | input {size}x{size}  variant {args.variant}")

    # ---------------------------------------------------------------- model
    stats = TeacherStats.load(args.stats)
    model.set_teacher_stats(stats.mean, stats.std)
    model.to(device)
    mean, std = model.feat_mean, model.feat_std
    n_par = sum(p.numel() for p in model.parameters())
    print(f"params: {n_par / 1e6:.2f} M (backbone feature channels {model.channels})")

    groups = model.param_groups(args.lr_backbone, args.lr_head, args.wd_backbone, args.wd_head)
    opt = torch.optim.AdamW(groups)
    steps_per_epoch = max(1, len(dl_tr) // args.accum)
    total = steps_per_epoch * args.epochs
    lambdas = [
        make_lr_lambda(args.lr_backbone, args.min_lr, steps_per_epoch * args.freeze_epochs,
                       steps_per_epoch, total),                        # backbone: starts at unfreeze
        make_lr_lambda(args.lr_head, args.min_lr, 0, steps_per_epoch, total),  # head
    ]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    start_epoch, best_cos = 0, -1.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_cos = ck["epoch"] + 1, ck["best_cos"]
        print(f"resumed from {args.resume}: next epoch {start_epoch}, best val cos {best_cos:.4f}")

    mpath = os.path.join(args.out_dir, "metrics.csv")
    cpath = os.path.join(args.out_dir, "cos_by_frame.csv")
    if start_epoch == 0:
        with open(mpath, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "phase", "train_loss", "train_cos", "train_mse_norm", "val_cos",
                                    "val_mse_norm", "val_mse_raw", "lr_backbone", "lr_head", "sec"])
        with open(cpath, "w", newline="") as f:
            csv.writer(f).writerow(["epoch"] + [f"f{i}" for i in range(50)])

    # ---------------------------------------------------------------- loop
    for epoch in range(start_epoch, args.epochs):
        frozen = epoch < args.freeze_epochs
        model.set_backbone_trainable(not frozen)
        model.train()
        if frozen:
            model.backbone.eval()          # no BN-statistics drift while frozen
        elif args.freeze_bn:
            model.set_bn_eval()
        t0, agg, nb = time.time(), {"loss": 0.0, "cos": 0.0, "mse_norm": 0.0}, 0
        opt.zero_grad(set_to_none=True)
        for it, (frames, target, _) in enumerate(dl_tr):
            frames, target = frames.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                s_norm = model.forward_norm(frames)
            loss, d = kd_loss(s_norm, target, mean, std, lam=args.lam)
            scaler.scale(loss / args.accum).backward()
            if (it + 1) % args.accum == 0:
                if args.clip_grad > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                   args.clip_grad)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            for k in agg:
                agg[k] += d[k]
            nb += 1
            if args.log_every and (it + 1) % args.log_every == 0:
                print(f"  ep {epoch} it {it + 1}/{len(dl_tr)}  loss {d['loss']:.4f}  cos {d['cos']:.4f}  "
                      f"{(time.time() - t0) / (it + 1):.2f}s/it", flush=True)
        tr_m = {k: v / max(1, nb) for k, v in agg.items()}
        val = evaluate(model, dl_va, device, amp, mean, std)
        sec = time.time() - t0
        lrs = [g["lr"] for g in opt.param_groups]
        print(f"epoch {epoch} [{'frozen' if frozen else 'full'}]  train loss {tr_m['loss']:.4f} cos {tr_m['cos']:.4f} | "
              f"val cos {val['val_cos']:.4f} mse_norm {val['val_mse_norm']:.4f} | lr {lrs[0]:.2e}/{lrs[1]:.2e} | {sec:.0f}s"
              + (f" | gpu mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""),
              flush=True)
        with open(mpath, "a", newline="") as f:
            csv.writer(f).writerow([epoch, "frozen" if frozen else "full", tr_m["loss"], tr_m["cos"],
                                    tr_m["mse_norm"], val["val_cos"], val["val_mse_norm"], val["val_mse_raw"],
                                    lrs[0], lrs[1], round(sec)])
        with open(cpath, "a", newline="") as f:
            csv.writer(f).writerow([epoch] + [round(v, 5) for v in val["cos_by_frame"]])

        if val["val_cos"] > best_cos:
            best_cos = val["val_cos"]
            save_ckpt(os.path.join(args.out_dir, "best.pt"), model, args, epoch, val)
            print(f"  new best val cos {best_cos:.4f} -> best.pt")
        save_ckpt(os.path.join(args.out_dir, "last.pt"), model, args, epoch, val,
                  extra={"opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "best_cos": best_cos})
        plot_curves(args.out_dir)
    print(f"done. best val cos {best_cos:.4f}  ({args.out_dir}/best.pt)")
    return best_cos


if __name__ == "__main__":
    main()
