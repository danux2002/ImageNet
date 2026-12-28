#!/usr/bin/env python
"""No-KD control for the MobileViTv3 student (DADA plans section F, DoTA contract §12).

Builds the SAME student as a trained KD checkpoint (same student_cfg: variant, v2 options, hidden size, ...)
with the ImageNet MobileViTv3 backbone and a seeded random temporal head, WITHOUT distillation, puts it on
the teacher's scale with the same teacher_stats.npz, and saves it in the checkpoint format of train.py. Then
export.py exports it unchanged, so the no-KD features have the same layout and go through the same Stage 2:

  python kd/mobilevitv3/make_nokd_ckpt.py --like $RUN_DIR/best.pt --backbone_ckpt $MVT3_CKPT \
      --stats $STATS --out $OUT/nokd_S.pt --seed 42
  python kd/mobilevitv3/export.py --ckpt $OUT/nokd_S.pt --mp4_root $STAGE/videos --feat_root $STAGE/feats \
      --out $OUT/nokd_S

Without a KD run (notebooks/nokd_mobilevitv3_kaggle.ipynb): replace --like by --variant S --arch v2, which
builds the config train.py would use with its defaults (identical to a KD run's student_cfg).

KD effect = KD - no-KD; share of the gap closed = (KD - no-KD) / (teacher - no-KD).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from kd.mobilevitv3.losses import TeacherStats  # noqa: E402
from kd.mobilevitv3.model import build_student  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--like", default="", help="trained KD checkpoint (best.pt): only its student_cfg and img_size are used")
    ap.add_argument("--variant", default="S", help="without --like: the student train.py builds for this variant/arch")
    ap.add_argument("--arch", default="v2", choices=["v1", "v2"])
    ap.add_argument("--backbone_ckpt", required=True, help="ImageNet MobileViTv3 release dir or checkpoint_ema_best.pt")
    ap.add_argument("--stats", required=True, help="teacher_stats.npz of the KD run (kd_train statistics)")
    ap.add_argument("--out", required=True, help="output checkpoint, e.g. $OUT/nokd_S.pt")
    ap.add_argument("--seed", type=int, default=42, help="fixes the random head")
    a = ap.parse_args(argv)

    if a.like:
        like = torch.load(a.like, map_location="cpu", weights_only=False)
        cfg = dict(like["student_cfg"])
    else:   # exactly what train.py would build with its defaults (standalone no-KD notebook)
        from kd.mobilevitv3.model import STUDENT_KEYS
        from kd.mobilevitv3.train import get_args
        ta = get_args(["--mp4_root", "-", "--feat_root", "-", "--variant", a.variant, "--arch", a.arch])
        cfg = {k: getattr(ta, k) for k in STUDENT_KEYS}
        like = {"args": {"img_size": list(ta.img_size)}}
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    stats = TeacherStats.load(a.stats)
    model = build_student(cfg, backbone_ckpt=a.backbone_ckpt, stats=stats)   # built after seeding
    model.eval()
    img_size = list(like.get("args", {}).get("img_size", [256, 256]))
    ck = {"model": model.state_dict(), "student_cfg": cfg, "args": {"img_size": img_size},
          "epoch": None, "best_cos": None, "nokd": {"seed": a.seed, "like": a.like, "stats": a.stats,
                                                    "backbone_ckpt": a.backbone_ckpt}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    n = sum(p.numel() for p in model.parameters())
    print(f"no-KD student saved to {a.out}: cfg {cfg}, {n / 1e6:.2f} M params, seed {a.seed}, img {img_size}")


if __name__ == "__main__":
    main()
