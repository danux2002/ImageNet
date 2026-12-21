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
    hidden_toa_test  testing accident clips, with --hidden_toa_dir: Nexar cut the
                     video 0.5 / 1.0 / 1.5 s before the crash, so impact is that
                     many seconds AFTER the last frame (frame 54 / 59 / 64).
    npz_labels       read from a per-frame accident flag inside the object-feature
                     .npz (only if those files are available).
    csv              read from Nexar's train.csv time_of_event (not yet available).
    negative         non-accident clip, no impact.

Filtering on this column tells you how many clips have verified timings versus
assumed ones.

Usage
-----
    python tools/make_nexar_tta_manifest.py \
        --feat_root data/nexar/videomae2_feat \
        --out labels_nexar/nexar_tta_manifest.csv

    # with the real crash times of the testing clips (folder in the Kaggle
    # dataset nexar-dataset-10fps-no-ego)
    python tools/make_nexar_tta_manifest.py \
        --feat_root <features> --hidden_toa_dir <dataset>/hidden_toa_test \
        --out /kaggle/working/nexar_tta_manifest.csv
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


def assign_toa(rec, source="trim_convention"):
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
    return rec


def read_hidden_toa(toa_dir):
    """Read <clip_id>.txt files into {clip_id: seconds from clip end to impact}."""
    offsets = {}
    for fname in sorted(os.listdir(toa_dir)):
        if fname.endswith(".txt"):
            with open(os.path.join(toa_dir, fname)) as f:
                offsets[os.path.splitext(fname)[0]] = float(f.read().strip())
    return offsets


def apply_hidden_toa(records, offsets):
    """Move impact to the real crash time for testing accident clips.

    Training clips and non-accident clips are left alone. A testing accident
    clip without an offset is an error: skipping it would silently mix
    corrected and uncorrected labels in one test set.

    Returns the number of clips updated.
    """
    targets = [r for r in records if r["split"] == "testing" and r["label"] == 1]
    missing = [r["clip_id"] for r in targets if r["clip_id"] not in offsets]
    if missing:
        raise ValueError(f"{len(missing)} testing accident clip(s) have no "
                         f"hidden_toa_test value, e.g. {missing[:5]}")
    for r in targets:
        r["toa_frame"] = r["n_frames"] - 1 + int(round(offsets[r["clip_id"]] * r["fps"]))
        r["toa_source"] = "hidden_toa_test"
    return len(targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat_root", default="data/nexar/videomae2_feat",
                    help="root holding {training,testing}/{positive,negative}/*.npy")
    ap.add_argument("--out", default="labels_nexar/nexar_tta_manifest.csv")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--no_read_shapes", action="store_true",
                    help="assume 50 frames instead of reading each .npy header")
    ap.add_argument("--hidden_toa_dir", default="",
                    help="folder of <clip_id>.txt files: seconds between the end of a "
                         "testing accident clip and the real crash. Without it, "
                         "the crash is assumed to be on the last frame")
    args = ap.parse_args()

    if not os.path.isdir(args.feat_root):
        sys.exit(f"error: --feat_root not found: {args.feat_root}")
    if args.hidden_toa_dir and not os.path.isdir(args.hidden_toa_dir):
        sys.exit(f"error: --hidden_toa_dir not found: {args.hidden_toa_dir}")

    print(f"scanning {args.feat_root} ...")
    records = scan_clips(args.feat_root, read_shapes=not args.no_read_shapes)
    if not records:
        sys.exit("error: no .npy clips found")

    for rec in records:
        rec["fps"] = args.fps
        assign_toa(rec)
    if args.hidden_toa_dir:
        n = apply_hidden_toa(records, read_hidden_toa(args.hidden_toa_dir))
        print(f"real crash time applied to {n} testing accident clips")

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
    toa_frames = {}
    for r in records:
        if r["split"] == "testing" and r["label"] == 1:
            toa_frames[r["toa_frame"]] = toa_frames.get(r["toa_frame"], 0) + 1
    print("testing accident clips by toa_frame: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(toa_frames.items())))
    print(f"\nclip lengths present: {lengths}")


if __name__ == "__main__":
    main()
