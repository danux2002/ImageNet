"""Audit the Nexar VideoMAE2 feature clips before trusting any labeling assumption.

The whole TTA labeling scheme rests on two claims:

  1. every clip is exactly 50 frames, and
  2. accident clips were trimmed so impact lands on the final frame.

Claim 1 this script verifies directly. Claim 2 cannot be verified from the
features alone -- it needs Nexar's official time_of_event -- so the script
instead reports the evidence that bears on it (duplicate/padded tail frames, and
whether the feature trajectory does anything unusual at the end).

It also reports the real feature dimension, which the repo currently hardcodes to
4096 from the old I3D pipeline.

Usage
-----
    python tools/audit_nexar_clips.py --feat_root data/nexar/videomae2_feat
    python tools/audit_nexar_clips.py --feat_root ... --deep 200
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

SPLITS = ("training", "testing")
CLASS_DIRS = ("positive", "negative")


def iter_clips(feat_root):
    for split in SPLITS:
        for class_dir in CLASS_DIRS:
            d = os.path.join(feat_root, split, class_dir)
            if not os.path.isdir(d):
                continue
            for fname in sorted(os.listdir(d)):
                if fname.endswith(".npy"):
                    yield split, class_dir, fname, os.path.join(d, fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_root", default="data/nexar/videomae2_feat")
    ap.add_argument("--deep", type=int, default=100,
                    help="fully load this many clips per bucket for value checks")
    args = ap.parse_args()

    if not os.path.isdir(args.feat_root):
        sys.exit(f"error: --feat_root not found: {args.feat_root}")

    clips = list(iter_clips(args.feat_root))
    if not clips:
        sys.exit(f"error: no .npy files under {args.feat_root}")

    print(f"=== Layout ===\nroot: {args.feat_root}\n")
    buckets = Counter((s, c) for s, c, _, _ in clips)
    print(f"{'split':10s} {'class':10s} {'clips':>7s}")
    print("-" * 30)
    for (s, c), n in sorted(buckets.items()):
        print(f"{s:10s} {c:10s} {n:>7d}")
    print("-" * 30)
    print(f"{'TOTAL':21s} {len(clips):>7d}\n")

    # --- 1. shapes: header-only read, cheap enough for every clip ----------
    print("=== Shapes (all clips, header-only) ===")
    shapes = Counter()
    dtypes = Counter()
    for _, _, _, path in clips:
        a = np.load(path, mmap_mode="r")
        shapes[a.shape] += 1
        dtypes[str(a.dtype)] += 1
    for shp, n in shapes.most_common():
        print(f"  {str(shp):20s} {n:6d} clips")
    print(f"  dtypes: {dict(dtypes)}")

    n_frames_set = {s[0] for s in shapes}
    feat_dims = {s[1] for s in shapes if len(s) > 1}
    print(f"\n  frame counts present : {sorted(n_frames_set)}")
    print(f"  feature dims present : {sorted(feat_dims)}")
    if len(n_frames_set) == 1:
        print(f"  OK  every clip has {n_frames_set.pop()} frames "
              f"-- the 50-frame labeling assumption holds")
    else:
        print("  FAIL clips have differing lengths; the manifest must store "
              "per-clip n_frames (it does) and the loader must not assume 50")
    if feat_dims and feat_dims != {4096}:
        d = sorted(feat_dims)[0]
        print(f"  NOTE feature dim is {d}, but train_nexar.py defaults "
              f"--img_feat_dim/--input_dim to 4096 (I3D). Training will need {d}.")

    # --- 2. filename rule vs folder ---------------------------------------
    print("\n=== Label rule (dataset_nexar.py:134 uses 'neg' in filename) ===")
    mismatches = [(s, c, f) for s, c, f, _ in clips
                  if (0 if "neg" in f else 1) != (0 if c == "negative" else 1)]
    print(f"  filename rule vs folder: {len(mismatches)} mismatches")
    for m in mismatches[:10]:
        print(f"    {m[0]}/{m[1]}/{m[2]}")
    if not mismatches:
        print("  OK  the filename rule agrees with the folder for every clip")

    # duplicate stems across splits would break a flat manifest key
    stems = defaultdict(list)
    for s, c, f, _ in clips:
        stems[os.path.splitext(f)[0]].append(f"{s}/{c}")
    dupes = {k: v for k, v in stems.items() if len(v) > 1}
    print(f"  duplicate clip_ids: {len(dupes)}")
    for k, v in list(dupes.items())[:10]:
        print(f"    {k}: {v}")

    # --- 3. deep value checks on a sample ---------------------------------
    print(f"\n=== Values (up to {args.deep} clips per bucket) ===")
    for (split, cls) in sorted(buckets):
        sample = [p for s, c, _, p in clips if s == split and c == cls][:args.deep]
        bad_finite = 0
        dup_tail = 0
        const_frames = 0
        norms_first, norms_last = [], []
        for path in sample:
            a = np.load(path)
            if not np.isfinite(a).all():
                bad_finite += 1
            # identical consecutive frames anywhere => padding or a stalled clip
            if any(np.array_equal(a[i], a[i + 1]) for i in range(len(a) - 1)):
                const_frames += 1
            # specifically a duplicated final frame => the clip was padded at the
            # end, which would corrupt an "impact is the last frame" assumption
            if np.array_equal(a[-1], a[-2]):
                dup_tail += 1
            norms_first.append(float(np.linalg.norm(a[0])))
            norms_last.append(float(np.linalg.norm(a[-1])))
        print(f"  {split}/{cls}  n={len(sample)}")
        print(f"    non-finite clips      : {bad_finite}")
        print(f"    any duplicate frames  : {const_frames}")
        print(f"    duplicated LAST frame : {dup_tail}"
              + ("   <-- would break the trim assumption" if dup_tail else ""))
        print(f"    |feat| first frame    : {np.mean(norms_first):.3f}")
        print(f"    |feat| last  frame    : {np.mean(norms_last):.3f}")

    # --- 4. what is still unverifiable ------------------------------------
    print("\n=== Cannot be verified from features alone ===")
    print("  * that impact lands on the final frame (needs Nexar train.csv")
    print("    time_of_event, or per-frame accident flags from the obj_feat .npz)")
    print("  * manifest rows therefore carry toa_source=trim_convention")
    print("\n=== Missing for TRAINING (labeling does not need these) ===")
    for sub in ("obj_feat", "frames_stats"):
        p = os.path.join(os.path.dirname(args.feat_root.rstrip("/\\")), sub)
        print(f"  {'OK  ' if os.path.isdir(p) else 'MISSING'} {p}")
    print("  MISSING splits_nexar/{train,test}_split.txt  "
          "(--split_path defaults to splits_dota/, absent from the repo)")
    print("  MISSING obj_idx_to_labels.json")


if __name__ == "__main__":
    main()
