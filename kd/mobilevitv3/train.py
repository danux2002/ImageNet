#!/usr/bin/env python
"""Stage-1 KD training of the MobileViTv3 student (plan §5 step 4).

Phases (epochs are 0-indexed here; the plan's 1-indexed 1-3 / 4-8 / 9-30):
  phase 1  [0, P1)          backbone frozen (eval mode), FC + LSTM + head at lr_head
  phase 2a [P1, P1+P2a)     + layer4, layer5, conv_1x1_exp at lr_late
  phase 2b [P1+P2a, E)      whole backbone at lr_all (layer4/5 continue at lr_all)
Each parameter group gets a 1-epoch linear warm-up at the start of each of its segments and a
cosine decay to min_lr by the end of the segment. The head has one segment over all epochs.
BatchNorm statistics stay frozen once the backbone is unfrozen.

v2 defaults (after the first Kaggle run: train cos 0.85 vs KD-val 0.70, i.e. over-fitting and
weak late-frame/motion features): causal temporal shift in the encoder (--shift 8), LayerNorm +
delta features (--feat_norm 1 --delta 1), residual LSTM (--residual 1), dropout 0.2 + LSTM
dropout 0.2, and an EMA of the weights (--ema 0.998). Each epoch evaluates the raw and the EMA
weights on KD-val and keeps the better as best.pt (checkpoint selection = KD-val cosine, as in
the contract). Reproduce the v1 run with --arch v1.
Shift gates (zero-initialised) get their own lr (--lr_shift) and no weight decay; they train
with the stage they sit in (layer4/5 from phase 2a, layer2/3 from phase 2b).

Typical Kaggle use (see notebooks/kd_mobilevitv3_kaggle.ipynb):
  python kd/mobilevitv3/train.py --mp4_root <root1> [<root2> ...] --feat_root <feat_root> \
      --backbone_ckpt <dir or .pt> --out_dir /kaggle/working/kd_mobilevitv3/run_S
Resume after a session ends:  ... --resume /kaggle/working/kd_mobilevitv3/run_S/last.pt
Fast phase-1 tuning on cached frozen features (cache_feats.py first):
  ... --feat_cache <dir> --epochs 40 --phase1_epochs 40 --batch 16 --accum 1

DoTA (docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md; notebooks/kd_dota_mobilevitv3_kaggle.ipynb):
  ... --mp4_root <dota_videos> --feat_root <dota-videomae2-feat-no-ego (flat)> --split_dir kd_splits_dota \
      --split_mode grouped --pool_list <meta>/splits_dota/train_split.txt --toa_dir <meta>/toas
Without these flags the behaviour is the Nexar one.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from kd.mobilevitv3.data import (CachedFeatClips, NexarKDClips, check_dota_groups, load_clip_index,  # noqa: E402
                                 make_kd_split, make_kd_split_grouped, pair_clips, read_pool_list, read_toa,
                                 save_clip_index, select, split_report, write_or_check_split)
from kd.mobilevitv3.losses import KDMetrics, TeacherStats, kd_loss  # noqa: E402
from kd.mobilevitv3.model import STUDENT_KEYS, build_student  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--mp4_root", nargs="+", required=True, help="one or more roots holding <split>/<cls>/<id>.mp4")
    d.add_argument("--feat_root", required=True, help="teacher features <feat_root>/<split>/<cls>/<id>.npy")
    d.add_argument("--split_dir", default=str(REPO / "kd_splits"))
    d.add_argument("--split_mode", default="class", choices=["class", "class_pn", "grouped"],
                   help="class = Nexar split; class_pn = same rule in the MoViNet class order (positive, "
                        "negative), used for DADA so both students write identical kd_splits_dada; grouped = DoTA split grouped by source video (DoTA contract §5)")
    d.add_argument("--pool_list", default="",
                   help="DoTA: keep only training clips whose stem is in this file (splits_dota/train_split.txt)")
    d.add_argument("--toa_dir", default="", help="DoTA: toas/ folder -> KD-val cosine before/after the accident")
    d.add_argument("--clip_index", default="", help="reuse a pairing json (written to out_dir on first run)")
    d.add_argument("--stats", default="", help="teacher_stats.npz (default: <out_dir>/teacher_stats.npz, computed if missing)")
    d.add_argument("--img_size", nargs=2, type=int, default=[256, 256], metavar=("H", "W"))
    d.add_argument("--cache_dir", default="", help="optional cache of resized uint8 frames (e.g. /tmp/mvt3_frames)")
    d.add_argument("--feat_cache", default="", help="train the temporal head on cached frozen-encoder features")
    d.add_argument("--allow_stride", action="store_true", help="accept k*50-frame videos, use every k-th frame")
    d.add_argument("--num_workers", type=int, default=4)
    d.add_argument("--persistent_workers", type=int, default=1,
                   help="0 = restart the loader workers every epoch, which returns their memory (low-RAM sessions)")
    d.add_argument("--max_train_clips", type=int, default=0, help="debug: cap the number of clips")
    d.add_argument("--max_val_clips", type=int, default=0)

    m = p.add_argument_group("model")
    m.add_argument("--variant", default="S", choices=["S", "XS", "XXS"])
    m.add_argument("--route", default="vendor", choices=["vendor", "cvnets", "timm"])
    m.add_argument("--cvnets_src", default="")
    m.add_argument("--backbone_ckpt", default="", help="checkpoint_ema_best.pt or the unzipped release folder")
    m.add_argument("--channel_order", default=None, choices=[None, "bgr", "rgb"])
    m.add_argument("--temporal", default="lstm", choices=["lstm", "tx"])
    m.add_argument("--hidden", type=int, default=512)
    m.add_argument("--lstm_layers", type=int, default=2)
    m.add_argument("--arch", default="v2", choices=["v1", "v2"],
                   help="defaults for the options below (v1 = first Kaggle run)")
    m.add_argument("--dropout", type=float, default=None)
    m.add_argument("--shift", type=int, default=None, help="causal temporal shift 1/shift channels (0 = off)")
    m.add_argument("--feat_norm", type=int, default=None, help="LayerNorm on pooled encoder features")
    m.add_argument("--delta", type=int, default=None, help="feed [f_t, f_t - f_t-1] to the head")
    m.add_argument("--residual", type=int, default=None, help="z + LSTM(z)")
    m.add_argument("--lstm_dropout", type=float, default=None)
    m.add_argument("--window", type=int, default=16)
    m.add_argument("--init_head", default="", help="load non-encoder weights from a (cached-feature) run")

    o = p.add_argument_group("optimisation")
    o.add_argument("--epochs", type=int, default=30)
    o.add_argument("--phase1_epochs", type=int, default=3)
    o.add_argument("--phase2a_epochs", type=int, default=5)
    o.add_argument("--batch", type=int, default=2)
    o.add_argument("--accum", type=int, default=4)
    o.add_argument("--lr_head", type=float, default=1e-3)
    o.add_argument("--lr_late", type=float, default=1e-4)
    o.add_argument("--lr_all", type=float, default=5e-5)
    o.add_argument("--lr_shift", type=float, default=5e-3, help="lr of the shift gates (no weight decay)")
    o.add_argument("--min_lr", type=float, default=1e-6)
    o.add_argument("--wd_head", type=float, default=0.05)
    o.add_argument("--wd_backbone", type=float, default=0.01)
    o.add_argument("--lam", type=float, default=1.0, help="lambda of the normalised MSE term")
    o.add_argument("--lam_delta", type=float, default=0.0,
                   help="ABLATION ONLY (contract fixes the loss): + lam_delta * MSE of frame-to-frame changes")
    o.add_argument("--color_jitter", type=float, default=0.0,
                   help="ABLATION ONLY (contract §3): clip-consistent brightness/contrast/saturation +-x")
    o.add_argument("--ema", type=float, default=None, help="EMA decay of the weights (0 = off; v2 default 0.998)")
    o.add_argument("--clip", type=float, default=1.0, help="grad-norm clip")
    o.add_argument("--amp", type=int, default=1)
    o.add_argument("--grad_ckpt", type=int, default=0, help="gradient checkpointing on the encoder (if OOM)")

    r = p.add_argument_group("run")
    r.add_argument("--out_dir", default="/kaggle/working/kd_mobilevitv3/run_S")
    r.add_argument("--resume", default="")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--time_limit_h", type=float, default=11.3, help="stop cleanly before Kaggle's 12 h limit")
    r.add_argument("--log_every", type=int, default=50)
    a = p.parse_args(argv)
    from kd.mobilevitv3.model import V1_CFG, V2_CFG
    base = dict(V1_CFG if a.arch == "v1" else V2_CFG, ema=0.0 if a.arch == "v1" else 0.998)
    for k, v in base.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


# --------------------------------------------------------------------------------------
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seg_lr(base, ep, start, end, min_lr, warm=1.0):
    """warm-up (1 epoch) + cosine to min_lr inside [start, end); 0 outside."""
    if ep < start or ep >= end or base <= 0:
        return 0.0
    x = ep - start
    if x < warm:
        return base * (x + 1e-3) / warm
    prog = (x - warm) / max(end - start - warm, 1e-9)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * min(prog, 1.0)))


def phase_of(epoch, a):
    if a.feat_cache or epoch < a.phase1_epochs:
        return "frozen"
    if epoch < a.phase1_epochs + a.phase2a_epochs:
        return "late"
    return "all"


def lrs_at(ep, a):
    P1, P2 = a.phase1_epochs, a.phase1_epochs + a.phase2a_epochs
    E = a.epochs
    head = seg_lr(a.lr_head, ep, 0, E, a.min_lr)
    if a.feat_cache:
        return {"head": head, "late": 0.0, "early": 0.0}
    late = seg_lr(a.lr_late, ep, P1, P2, a.min_lr) if ep < P2 else seg_lr(a.lr_all, ep, P2, E, a.min_lr)
    early = seg_lr(a.lr_all, ep, P2, E, a.min_lr)
    shift = seg_lr(a.lr_shift, ep, P1, E, a.min_lr)
    return {"head": head, "late": late, "early": early, "shift": shift}


class WeightEMA:
    """Exponential moving average of all floating-point weights (shadow kept on the model device).
    decay ramps up as min(decay, (1 + n) / (10 + n)) over the first updates."""

    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.detach(), 1.0 - d)

    @torch.no_grad()
    def swap(self, model):
        """exchange model weights <-> shadow in place (call twice to restore)."""
        for k, v in model.state_dict().items():
            if k in self.shadow:
                tmp = v.detach().clone()
                v.copy_(self.shadow[k])
                self.shadow[k].copy_(tmp)

    def state_dict(self):
        return {"decay": self.decay, "n": self.n, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay, self.n = sd["decay"], sd["n"]
        for k, v in sd["shadow"].items():
            self.shadow[k].copy_(v)


def color_jitter(x, strength, gen=None):
    """x uint8 (B,T,H,W,3) -> float [0,1]; the same random brightness/contrast/saturation factors
    for every frame of a clip (contract §3 allows only clip-consistent colour jitter, as an ablation)."""
    x = x.float().div_(255.0)
    B = x.shape[0]
    r = lambda: (1.0 + (torch.rand(B, 1, 1, 1, 1, device=x.device) * 2 - 1) * strength)   # noqa: E731
    x = x * r()                                                        # brightness
    m = x.mean(dim=(1, 2, 3, 4), keepdim=True)
    x = (x - m) * r() + m                                              # contrast
    g = x.mean(dim=-1, keepdim=True)
    x = (x - g) * r() + g                                              # saturation
    return x.clamp_(0.0, 1.0)


def delta_loss(s_norm, t, mean, std):
    t_norm = (t.float() - mean) / std
    s_norm = s_norm.float()
    return torch.nn.functional.mse_loss(s_norm[:, 1:] - s_norm[:, :-1], t_norm[:, 1:] - t_norm[:, :-1])


def memory_line():
    """RAM of this process and its loader workers, RAM still available, /dev/shm and peak GPU memory.
    Linux only (empty string elsewhere)."""
    try:
        def rss(pid):
            for l in open(f"/proc/{pid}/status"):
                if l.startswith("VmRSS"):
                    return int(l.split()[1]) / 1e6
            return 0.0
        import multiprocessing
        kids = multiprocessing.active_children()
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 1e6
        st = os.statvfs("/dev/shm")
        shm = (st.f_blocks - st.f_bfree) * st.f_frsize / 1e9
        gpu = f" | GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if torch.cuda.is_available() else ""
        return (f"  [mem] trainer {rss(os.getpid()):.1f} GB | {len(kids)} workers {sum(rss(k.pid) for k in kids):.1f} GB"
                f" | RAM available {avail:.1f} GB | /dev/shm {shm:.1f} GB{gpu}")
    except Exception:
        return ""


def log_versions(out_dir):
    import platform
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    for mod in ("numpy", "cv2", "timm", "fvcore"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    print("[versions]", v)
    Path(out_dir, "versions.json").write_text(json.dumps(v, indent=1))


def kd_pool(clips, pool_list=""):
    """Training clip keys that may enter the KD split. With pool_list (DoTA contract §4) only clips whose
    stem is listed there are kept, and both directions of disagreement are printed."""
    pool = [c.key for c in clips if c.split == "training"]
    if not pool_list:
        return pool
    stems = read_pool_list(pool_list)
    kept = [k for k in pool if k.split("/")[2] in stems]
    dropped = [k for k in pool if k.split("/")[2] not in stems]
    in_test = [c.key for c in clips if c.split == "testing" and c.key.split("/")[2] in stems]
    have = {k.split("/")[2] for k in pool}
    no_clip = sorted(s for s in stems if s not in have)
    print(f"[data] KD pool from {pool_list}: {len(stems)} listed, {len(kept)} paired training clips kept, "
          f"{len(dropped)} training clips not listed (dropped), {len(no_clip)} listed without a paired training clip, "
          f"{len(in_test)} listed but in the testing video folder")
    for name, lst in (("dropped", dropped), ("listed, no clip", no_clip), ("listed, testing folder", in_test)):
        if lst:
            print(f"    {name}: {lst[:5]}{' ...' if len(lst) > 5 else ''}")
    return kept


def toa_table(clips, toa_dir):
    """{key: accident frame} for the positive clips (DoTA toas/<id>.txt)."""
    if not toa_dir:
        return {}
    out = {}
    for c in clips:
        if c.cls == "positive":
            t = read_toa(toa_dir, c.key.split("/")[2])
            if t is not None:
                out[c.key] = t
    n_pos = sum(c.cls == "positive" for c in clips)
    print(f"[data] toa found for {len(out)}/{n_pos} positive clips in {toa_dir}")
    return out


def prepare_data(a, out_dir):
    """pairing -> split -> teacher stats. Returns (train_clips, val_clips, stats)."""
    idx = a.clip_index or os.path.join(out_dir, "clip_index.json")
    if os.path.exists(idx):
        clips = load_clip_index(idx)
        print(f"[data] {len(clips)} paired clips from {idx}")
    else:
        clips = pair_clips(a.mp4_root, a.feat_root, allow_stride=a.allow_stride,
                           report_path=os.path.join(out_dir, "pairing_report.txt"))
        save_clip_index(clips, idx)
    pool = kd_pool(clips, a.pool_list)
    if a.split_mode == "grouped":
        check_dota_groups(pool)
        train_keys, val_keys = make_kd_split_grouped(pool)
    else:
        order = ("positive", "negative") if a.split_mode == "class_pn" else ("negative", "positive")
        train_keys, val_keys = make_kd_split(pool, class_order=order)
    train_keys, val_keys = write_or_check_split(train_keys, val_keys, a.split_dir)
    print("[data]", split_report(train_keys, val_keys))
    tr, va = select(clips, train_keys), select(clips, val_keys)
    if a.max_train_clips:
        tr = tr[:a.max_train_clips]
    if a.max_val_clips:
        va = va[:a.max_val_clips]

    stats_path = a.stats or os.path.join(out_dir, "teacher_stats.npz")
    if os.path.exists(stats_path):
        stats = TeacherStats.load(stats_path)
    else:
        print(f"[data] computing teacher stats over {len(tr)} kd_train clips ...")
        stats = TeacherStats.compute(c.npy for c in select(clips, train_keys))
        stats.save(stats_path)
    print(f"[data] kd_train {len(tr)}  kd_val {len(va)}  stats over {stats.n_frames} frames "
          f"(mean|.| {np.abs(stats.mean).mean():.4f}, std {stats.std.mean():.4f})")
    return tr, va, stats


def make_loaders(a, tr, va, device):
    if a.feat_cache:
        dtr, dva = CachedFeatClips(tr, a.feat_cache), CachedFeatClips(va, a.feat_cache)
    else:
        dtr = NexarKDClips(tr, tuple(a.img_size), cache_dir=a.cache_dir or None)
        dva = NexarKDClips(va, tuple(a.img_size), cache_dir=a.cache_dir or None)
    g = torch.Generator()
    g.manual_seed(a.seed)
    kw = dict(num_workers=a.num_workers, pin_memory=device.type == "cuda",
              persistent_workers=bool(a.persistent_workers) and a.num_workers > 0)
    ltr = DataLoader(dtr, batch_size=a.batch, shuffle=True, drop_last=False, generator=g, **kw)
    lva = DataLoader(dva, batch_size=a.batch, shuffle=False, **kw)
    return ltr, lva


@torch.no_grad()
def evaluate(model, loader, device, amp, feat_mode, toa=None):
    """KD-val metrics. With toa ({key: accident frame}, DoTA) also the mean cosine of the positive clips
    on frames t < toa and t >= toa (diagnostic only, not used for checkpoint selection)."""
    model.eval()
    met = KDMetrics()
    pre, post = [], []
    for x, t, keys in loader:
        x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            _, s_norm = model(x, return_norm=True, from_feats=feat_mode)
        met.update(s_norm, t, model.t_mean, model.t_std)
        if toa:
            s = s_norm.float() * model.t_std + model.t_mean
            cos = torch.nn.functional.cosine_similarity(s, t.float(), dim=-1).cpu()   # (B, T)
            for b, k in enumerate(keys):
                if k in toa:
                    a_ = max(0, min(int(toa[k]), cos.shape[1]))
                    if a_ > 0:
                        pre.append(cos[b, :a_].mean().item())
                    if a_ < cos.shape[1]:
                        post.append(cos[b, a_:].mean().item())
    r = met.result()
    if toa:
        r["cos_pre_toa"] = float(np.mean(pre)) if pre else float("nan")
        r["cos_post_toa"] = float(np.mean(post)) if post else float("nan")
    return r


def plot(out_dir, hist, best_by_frame):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="val loss")
    ax[1].plot(ep, [h["train_cos"] for h in hist], label="train cos")
    ax[1].plot(ep, [h["val_cos"] for h in hist], label="KD-val cos")
    ax[2].plot(ep, [h["val_mse_norm"] for h in hist], label="KD-val MSE (norm)")
    for a_ in ax:
        a_.set_xlabel("epoch")
        a_.legend()
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=110)
    plt.close(fig)
    if best_by_frame is not None:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(np.arange(len(best_by_frame)), best_by_frame, marker=".")
        ax.set_xlabel("frame index t (10 fps)")
        ax.set_ylabel("KD-val cosine")
        ax.set_title("cosine by frame index (best checkpoint)")
        ax.axvline(15, color="grey", ls="--", lw=0.8)
        ax.text(15.5, ax.get_ylim()[0], " teacher window\n no longer padded", fontsize=8, va="bottom")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "cos_by_frame.png"), dpi=110)
        plt.close(fig)


# --------------------------------------------------------------------------------------
def main(argv=None):
    a = get_args(argv)
    out_dir = a.out_dir
    os.makedirs(out_dir, exist_ok=True)
    seed_all(a.seed)
    log_versions(out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True          # fixed input shapes
    amp = bool(a.amp) and device.type == "cuda"
    feat_mode = bool(a.feat_cache)
    Path(out_dir, "args.json").write_text(json.dumps(vars(a), indent=1))

    tr, va, stats = prepare_data(a, out_dir)
    ltr, lva = make_loaders(a, tr, va, device)
    toa = toa_table(va, a.toa_dir)

    cfg = {k: getattr(a, k) for k in STUDENT_KEYS}
    ckpt_for_backbone = None if (a.resume or a.route == "timm") else (a.backbone_ckpt or None)
    if not ckpt_for_backbone and not a.resume and a.route != "timm":
        # also required with --feat_cache: the saved checkpoint must contain the pretrained encoder
        # so that it is a usable (frozen-backbone) student for export / the ablation in step 7.4
        raise SystemExit("--backbone_ckpt is required (ImageNet weights) unless --resume")
    model = build_student(cfg, ckpt_for_backbone, stats, cvnets_src=a.cvnets_src or None)
    cfg["channel_order"] = model.encoder.channel_order
    cfg["encoder_dim"] = model.encoder.out_dim
    print(f"[student] cfg {cfg}")
    model.encoder.grad_checkpoint = bool(a.grad_ckpt)
    model.to(device)

    if a.init_head:
        sd = torch.load(a.init_head, map_location="cpu", weights_only=False)["model"]
        head_sd = {k: v for k, v in sd.items() if not k.startswith("encoder.")}
        missing = model.load_state_dict(head_sd, strict=False)
        bad = [k for k in missing.missing_keys if not k.startswith("encoder.")]
        assert not bad and not missing.unexpected_keys, (bad, missing.unexpected_keys)
        print(f"[init] loaded {len(head_sd)} head tensors from {a.init_head}")

    late_ids = {id(p) for m in model.encoder.late_stages() for p in m.parameters()}
    early_params = [p for m in model.encoder.early_stages() for p in m.parameters()]
    late_params = [p for p in model.encoder.parameters() if id(p) in late_ids]
    groups = [
        {"name": "head", "params": model.head_parameters(), "weight_decay": a.wd_head, "lr": 0.0},
        {"name": "late", "params": late_params, "weight_decay": a.wd_backbone, "lr": 0.0},
        {"name": "early", "params": early_params, "weight_decay": a.wd_backbone, "lr": 0.0},
    ]
    if model.shift_parameters():
        groups.append({"name": "shift", "params": model.shift_parameters(), "weight_decay": 0.0, "lr": 0.0})
    opt = torch.optim.AdamW(groups, lr=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = WeightEMA(model, a.ema) if a.ema > 0 else None

    start_epoch, best_cos, hist, best_by_frame = 0, -1.0, [], None
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_cos, hist = ck["epoch"] + 1, ck["best_cos"], ck.get("history", [])
        best_by_frame = ck.get("best_cos_by_frame")
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        print(f"[resume] from {a.resume}: next epoch {start_epoch}, best cos {best_cos:.4f}")

    t_start = time.time()
    epoch_times = []
    for epoch in range(start_epoch, a.epochs):
        if epoch_times and (time.time() - t_start + 1.1 * max(epoch_times)) / 3600 > a.time_limit_h:
            print(f"[time] stopping before epoch {epoch}: time limit {a.time_limit_h} h. Resume from last.pt.")
            break
        t0 = time.time()
        phase = phase_of(epoch, a)
        model.set_backbone_trainable(phase)
        model.train()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n=== epoch {epoch + 1}/{a.epochs}  phase={phase}  trainable={n_train / 1e6:.2f} M ===")
        opt.zero_grad(set_to_none=True)
        run_loss = run_cos = 0.0
        n_seen = 0
        nb = len(ltr)
        for it, (x, t, _) in enumerate(ltr):
            lr = lrs_at(epoch + it / nb, a)
            for g in opt.param_groups:
                g["lr"] = lr[g["name"]]
            x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
            if a.color_jitter > 0 and not feat_mode:
                x = color_jitter(x, a.color_jitter)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                _, s_norm = model(x, return_norm=True, from_feats=feat_mode)
            out = kd_loss(s_norm, t, model.t_mean, model.t_std, a.lam)   # fp32
            loss = out["loss"]
            if a.lam_delta > 0:
                loss = loss + a.lam_delta * delta_loss(s_norm, t, model.t_mean, model.t_std)
            scaler.scale(loss / a.accum).backward()
            if (it + 1) % a.accum == 0 or it + 1 == nb:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], a.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
            run_loss += out["loss"].item() * x.shape[0]
            run_cos += out["cos"].item() * x.shape[0]
            n_seen += x.shape[0]
            if (it + 1) % a.log_every == 0 or it + 1 == nb:
                print(f"  it {it + 1:5d}/{nb}  loss {run_loss / n_seen:.4f}  cos {run_cos / n_seen:.4f}  "
                      f"lr h/l/e/s {lr['head']:.2e}/{lr['late']:.2e}/{lr['early']:.2e}/{lr['shift']:.1e}  "
                      f"{(time.time() - t0) / (it + 1):.2f}s/it", flush=True)

        val = val_raw = evaluate(model, lva, device, amp, feat_mode, toa)
        val_ema, use_ema = None, False
        if ema is not None:
            ema.swap(model)
            val_ema = evaluate(model, lva, device, amp, feat_mode, toa)
            ema.swap(model)
            use_ema = val_ema["cos"] > val_raw["cos"]
            if use_ema:
                val = val_ema
            print(f"  KD-val cos raw {val_raw['cos']:.4f} | EMA {val_ema['cos']:.4f} -> using {'EMA' if use_ema else 'raw'}")
        val_loss = (1 - val["cos"]) + a.lam * val["mse_norm"]
        dt = time.time() - t0
        epoch_times.append(dt)
        row = {"epoch": epoch + 1, "phase": phase, "train_loss": run_loss / max(n_seen, 1),
               "train_cos": run_cos / max(n_seen, 1), "val_loss": val_loss, "val_cos": val["cos"],
               "val_mse_norm": val["mse_norm"], "val_mse_raw": val["mse_raw"],
               "val_cos_raw": val_raw["cos"], "val_cos_ema": val_ema["cos"] if val_ema else float("nan"),
               "weights": "ema" if use_ema else "raw",
               "lr_head": lr["head"], "lr_late": lr["late"], "lr_early": lr["early"], "lr_shift": lr["shift"],
               "sec": dt}
        if toa:
            row["val_cos_pre_toa"], row["val_cos_post_toa"] = val["cos_pre_toa"], val["cos_post_toa"]
        hist.append(row)
        print(f"  KD-val cos {val['cos']:.4f}  MSE norm {val['mse_norm']:.4f}  raw {val['mse_raw']:.4f}  "
              f"cos[t=0..4] {np.round(val['cos_by_frame'][:5], 3)}  cos[t=45..49] "
              f"{np.round(val['cos_by_frame'][-5:], 3)}  ({dt / 60:.1f} min)")
        if toa:
            print(f"  positive KD-val clips: cos before accident {val['cos_pre_toa']:.4f} | "
                  f"from accident on {val['cos_post_toa']:.4f}")

        mem = memory_line()
        if mem:
            print(mem, flush=True)

        is_best = val["cos"] > best_cos
        if is_best:
            best_cos, best_by_frame = val["cos"], val["cos_by_frame"]
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "best_cos": best_cos, "history": hist, "best_cos_by_frame": best_by_frame,
                 "student_cfg": cfg, "args": vars(a), "val": {k: v for k, v in val.items() if k != "cos_by_frame"},
                 "val_cos_by_frame": val["cos_by_frame"], "ema": ema.state_dict() if ema else None}
        torch.save(state, os.path.join(out_dir, "last.pt.tmp"))
        os.replace(os.path.join(out_dir, "last.pt.tmp"), os.path.join(out_dir, "last.pt"))
        if is_best:
            if use_ema:
                ema.swap(model)
            slim = {k: state[k] for k in ("epoch", "best_cos", "student_cfg", "args", "val", "val_cos_by_frame")}
            slim["model"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            slim["weights"] = "ema" if use_ema else "raw"
            if use_ema:
                ema.swap(model)
            torch.save(slim, os.path.join(out_dir, "best.pt"))
            print(f"  new best KD-val cos {best_cos:.4f} ({slim['weights']} weights) -> best.pt")
        gates = model.shift_parameters()
        if gates:
            print("  shift gates |g| mean per module: " +
                  " ".join(f"{g.detach().abs().mean().item():.3f}" for g in gates))

        with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)
        with open(os.path.join(out_dir, "cos_by_frame.csv"), "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1] + [f"{v:.5f}" for v in val["cos_by_frame"]])
        plot(out_dir, hist, best_by_frame)

    print(f"\ndone. best KD-val cos {best_cos:.4f}. outputs in {out_dir}")


if __name__ == "__main__":
    main()
