"""Step 2 of the plan: pairing report, KD split and teacher statistics.

python kd/movinet/prepare.py --mp4_root <videos> --feat_root <teacher npy> \
       --out_dir /kaggle/working/kd_movinet --splits_dir kd_splits

Writes <out_dir>/pairs.csv, <out_dir>/teacher_stats.npz and <splits_dir>/kd_{train,val}.txt.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import make_kd_split, pair_clips  # noqa: E402
from losses import TeacherStats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4_root", required=True)
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--splits_dir", default="kd_splits")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_frame_check", action="store_true", help="skip reading video frame counts")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    rows = pair_clips(a.mp4_root, a.feat_root, out_csv=os.path.join(a.out_dir, "pairs.csv"),
                      check_frames=not a.no_frame_check)
    if not rows:
        sys.exit("no paired clips: check --mp4_root / --feat_root")
    train, val = make_kd_split(rows, a.splits_dir, val_frac=a.val_frac, seed=a.seed)

    by_rel = {r["rel"]: r for r in rows}
    stats = TeacherStats.compute(by_rel[r]["feat"] for r in train)
    p = os.path.join(a.out_dir, "teacher_stats.npz")
    stats.save(p)
    print("teacher stats written to", p)


if __name__ == "__main__":
    main()
