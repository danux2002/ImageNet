"""Build the Nexar TTA manifest: one CSV row per clip, the source of truth for timing.

The manifest stores *facts* (where the accident is, how long the clip is), never
*results* (the per-frame targets). Targets depend on the horizon H and the
weighting scheme, both of which are experiments -- computing them on the fly from
this file means changing H is a flag, not a regeneration.

Columns
-------
    clip_id     filename stem, e.g. "01044-neg" -> matches the .npy on disk
    split       training | testing
    label       1 = accident clip, 0 = non-accident clip
    n_frames    frames in the clip (50 for Nexar)
    fps         frames per second (10)
    toa_frame   0-based frame index of impact; -1 for non-accident clips
    toa_source  where toa_frame came from -- see below

toa_source values
-----------------
    trim_convention  assumed: clips were trimmed to end at impact, so
                     toa_frame = n_frames - 1. NOT verified against Nexar's
                     official time_of_event.
    npz_labels       read from a per-frame accident flag inside the object-feature
                     .npz (only if those files are available).
    csv              read from Nexar's train.csv time_of_event (not yet available).
    hidden_toa       testing positives only: impact lies `offset` seconds AFTER the
                     last frame, with offset read from hidden_toa_test/<clip_id>.txt
                     (e.g. 0.5). toa_frame = (n_frames - 1) + round(offset * fps),
                     so it can be >= n_frames. Targets then end at `offset`, not 0.
    negative         non-accident clip, no impact.

Filtering on this column tells you how many clips have verified timings versus
assumed ones.

Usage
-----
    python tools/make_nexar_tta_manifest.py \
        --feat_root data/nexar/videomae2_feat \
        --out labels_nexar/nexar_tta_manifest.csv
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tta_labels import DEFAULT_FPS, DEFAULT_N_FRAMES  # noqa: E402

SPLITS = ("training", "testing")
CLASS_DIRS = {"positive": 1, "negative": 0}
FIELDNAMES = ["clip_id", "split", "label", "n_frames", "fps",
              "toa_frame", "toa_source"]


def label_from_filename(fname):
    """The repo's rule, kept identical to dataset_nexar.py:134.

    Positive/negative is decided by the substring "neg" in the filename, not by
    the containing folder. Verified consistent for all 2842 Nexar clips.
    """
    return 0 if "neg" in os.path.basename(fname) else 1


def scan_clips(feat_root, read_shapes=True):
    """Walk {split}/{positive,negative}/*.npy and return one record per clip."""
    records = []
    for split in SPLITS:
        for class_dir, folder_label in CLASS_DIRS.items():
            d = os.path.join(feat_root, split, class_dir)
            if not os.path.isdir(d):
                print(f"  warn: missing directory {d}", file=sys.stderr)
                continue
            for fname in sorted(os.listdir(d)):
                if not fname.endswith(".npy"):
                    continue
                clip_id = os.path.splitext(fname)[0]
                name_label = label_from_filename(fname)
                if name_label != folder_label:
                    # The filename rule and the folder disagree. The loader
                    # trusts the filename, so surface this loudly.
                    print(f"  WARN: {split}/{class_dir}/{fname} -- filename says "
                          f"{name_label}, folder says {folder_label}; "
                          f"using filename", file=sys.stderr)

                n_frames = DEFAULT_N_FRAMES
                if read_shapes:
                    # mmap: reads only the header, not the 150 KB payload
                    n_frames = int(np.load(os.path.join(d, fname),
                                           mmap_mode="r").shape[0])

                records.append({
                    "clip_id": clip_id,
                    "split": split,
                    "label": name_label,
                    "n_frames": n_frames,
                    "fps": DEFAULT_FPS,
                })
    return records


def load_hidden_toa(hidden_dir):
    """Read {clip_id}.txt files (one float, seconds from last frame to impact)."""
    offsets = {}
    for fname in os.listdir(hidden_dir):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(hidden_dir, fname)) as f:
            offsets[os.path.splitext(fname)[0]] = float(f.read().strip())
    return offsets


def assign_toa(rec, source="trim_convention", hidden=None):
    """Fill in toa_frame / toa_source for one record.

    Under the trim convention, positive clips end at impact, so the accident is
    the last frame: index n_frames - 1 (0-based).
    """
    if rec["label"] == 0:
        rec["toa_frame"] = -1
        rec["toa_source"] = "negative"
    else:
        rec["toa_frame"] = rec["n_frames"] - 1
        rec["toa_source"] = source
        if hidden is not None and rec["split"] == "testing" \
                and rec["clip_id"] in hidden:
            rec["toa_frame"] += int(round(hidden[rec["clip_id"]] * rec["fps"]))
            rec["toa_source"] = "hidden_toa"
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat_root", default="data/nexar/videomae2_feat",
                    help="root holding {training,testing}/{positive,negative}/*.npy")
    ap.add_argument("--out", default="labels_nexar/nexar_tta_manifest.csv")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--hidden_toa_dir", default=None,
                    help="folder of <clip_id>.txt offsets (seconds) for testing positives")
    ap.add_argument("--no_read_shapes", action="store_true",
                    help="assume 50 frames instead of reading each .npy header")
    args = ap.parse_args()

    if not os.path.isdir(args.feat_root):
        sys.exit(f"error: --feat_root not found: {args.feat_root}")

    print(f"scanning {args.feat_root} ...")
    records = scan_clips(args.feat_root, read_shapes=not args.no_read_shapes)
    if not records:
        sys.exit("error: no .npy clips found")

    hidden = load_hidden_toa(args.hidden_toa_dir) if args.hidden_toa_dir else None
    for rec in records:
        rec["fps"] = args.fps
        assign_toa(rec, hidden=hidden)
    if hidden is not None:
        used = sum(r["toa_source"] == "hidden_toa" for r in records)
        print(f"hidden_toa applied to {used} of {len(hidden)} files")

    # --- integrity checks -------------------------------------------------
    ids = [r["clip_id"] for r in records]
    dupes = {i for i in ids if ids.count(i) > 1} if len(set(ids)) != len(ids) else set()
    if dupes:
        print(f"  WARN: {len(dupes)} duplicate clip_id(s), e.g. "
              f"{sorted(dupes)[:5]}", file=sys.stderr)

    lengths = sorted({r["n_frames"] for r in records})
    if lengths != [DEFAULT_N_FRAMES]:
        print(f"  WARN: clips are not all {DEFAULT_N_FRAMES} frames; "
              f"found lengths {lengths}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(records)

    # --- summary ----------------------------------------------------------
    print(f"\nwrote {args.out}  ({len(records)} rows)\n")
    print(f"{'split':10s} {'label':>6s} {'clips':>7s}")
    print("-" * 26)
    for split in SPLITS:
        for lab in (1, 0):
            n = sum(1 for r in records if r["split"] == split and r["label"] == lab)
            print(f"{split:10s} {lab:>6d} {n:>7d}")
    print("-" * 26)
    print(f"{'TOTAL':10s} {'':>6s} {len(records):>7d}\n")

    by_source = {}
    for r in records:
        by_source[r["toa_source"]] = by_source.get(r["toa_source"], 0) + 1
    print("toa_source:")
    for k, v in sorted(by_source.items()):
        print(f"  {k:18s} {v:6d}")
    print(f"\nclip lengths present: {lengths}")


if __name__ == "__main__":
    main()
