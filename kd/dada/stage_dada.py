#!/usr/bin/env python
"""Stage the flat DADA data into the training/testing tree the KD code expects (DADA plans, section B).

DADA ships flat:
    <video_root>/<positive|negative>/<id>.mp4      (DoTA-DADA-Videos/dada_videos; .avi also accepted)
    <feat_root>/<positive|negative>/<id>.npy       (DADA VideoMAE2 Feature No Ego, (50, 768) per clip)
and the train/test split comes from two text files (splits_dota/train_split.txt, test_split.txt),
one clip per line, e.g. "1-001-video-neg-1.npz" (a "<cls>/" prefix is tolerated).

This script links (or copies) every listed pair into
    <out>/videos/<training|testing>/<positive|negative>/<id>.<ext>
    <out>/feats/<training|testing>/<positive|negative>/<id>.npy
and writes <out>/staging_report.csv and <out>/staging_summary.json.

Rules (same as dataset_dota.py): id = splitext(basename(line)); class = negative if "neg" in id else
positive. A file not found in its class folder is looked up in the other class folder (and then
anywhere under the root by id); every such case is reported. A clip whose feature is not (50, 768) or
whose video does not have 50 frames is reported and NOT staged (never padded). Ids listed in both
split files abort the run.

Idempotent: re-running checks an existing tree (same link target / same size) instead of rebuilding it.

Also used for DoTA (docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md §12): split lines may be bare stems (the grouped
fold files), --test_video_root/--test_feat_root take the testing ids from another dataset (cross mode), and
--group11 checks that no DoTA source video (id[:11]) is on both sides (kfold mode). --group_rule dada does the same
check for DADA's kfold with the cross_validate_dada.py group ('<prefix>-video'; docs/kd/dada/PLAN_KD_MOVINET_DADA.md).

Usage
    python kd/dada/stage_dada.py --video_root $VIDEO_ROOT --feat_root $FEAT_ROOT \
        --train_split $TRAIN_SPLIT --test_split $TEST_SPLIT --out $STAGE --mode symlink
    python kd/dada/stage_dada.py --video_root $DOTA_VIDEO_ROOT --feat_root $DOTA_TEACHER_ROOT \
        --test_video_root $DADA_VIDEO_ROOT --test_feat_root $DADA_TEACHER_ROOT \
        --train_split <dota>/split.txt --test_split <dada>/split.txt --out $STAGE      # cross: dota_to_dada
    python kd/dada/stage_dada.py --flatten $EXPORT [--out $EXPORT_flat]   # flat <cls>/<id>.npy view
"""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

CLASSES = ("positive", "negative")
SPLITS = {"training": "train_split", "testing": "test_split"}
VIDEO_EXTS = (".mp4", ".avi")
_WARNED = []


def clip_id(line):
    return os.path.splitext(os.path.basename(line.replace("\\", "/").strip()))[0]


def cls_of(cid):
    return "negative" if "neg" in cid else "positive"


def read_split(path):
    ids, dup = [], []
    seen = set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        cid = clip_id(line)
        if cid in seen:
            dup.append(cid)
            continue
        seen.add(cid)
        ids.append(cid)
    return ids, dup


def index_files(root, exts):
    """{(cls or None, id): path} for every file with one of exts under root (any depth)."""
    out, anywhere = {}, {}
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in exts or not p.is_file():
            continue
        parts = {x.lower() for x in p.relative_to(root).parts[:-1]}
        cls = next((c for c in CLASSES if c in parts), None)
        out.setdefault((cls, p.stem), str(p))
        anywhere.setdefault(p.stem, []).append(str(p))
    return out, anywhere


def find(index, anywhere, cid, cls):
    """-> (path or None, note)."""
    if (cls, cid) in index:
        return index[(cls, cid)], ""
    other = "negative" if cls == "positive" else "positive"
    if (other, cid) in index:
        return index[(other, cid)], f"found in {other}/ (expected {cls}/)"
    hits = anywhere.get(cid, [])
    if len(hits) == 1:
        return hits[0], "found outside the class folders"
    if len(hits) > 1:
        return None, f"{len(hits)} files with this id"
    return None, ""


def place(src, dst, mode):
    """Link/copy src to dst. Returns 'new', 'kept' or raises if dst exists and differs."""
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink():
            if os.path.realpath(dst) == os.path.realpath(src):
                return "kept"
        elif dst.stat().st_size == Path(src).stat().st_size:
            return "kept"
        raise RuntimeError(f"{dst} exists and does not match {src}; delete the staged tree to rebuild it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        try:
            os.symlink(os.path.abspath(src), dst)
            return "new"
        except OSError as e:          # e.g. Windows without symlink rights
            if not _WARNED:
                print(f"WARNING: symlink failed ({e}); copying instead (shown once)")
                _WARNED.append(1)
    shutil.copy2(src, dst)
    return "new"


def feat_shape(path):
    import numpy as np
    return tuple(np.load(path, mmap_mode="r").shape)


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


def check_group11(train_ids, test_ids):
    """DoTA kfold (contract §12): no source video (the 11-character YouTube id, stem[:11]) on both sides."""
    bad = [c for c in train_ids + test_ids if len(c) < 12 or c[11] != "_"]
    if bad:
        raise SystemExit(f"ERROR --group11: {len(bad)} ids without an 11-character YouTube id + '_', e.g. {bad[:5]}")
    both = sorted({c[:11] for c in train_ids} & {c[:11] for c in test_ids})
    if both:
        raise SystemExit(f"ERROR --group11: {len(both)} source videos on both sides, e.g. {both[:5]}")
    print(f"source videos: {len({c[:11] for c in train_ids})} training, {len({c[:11] for c in test_ids})} testing, "
          f"0 on both sides")


def dada_group(cid):
    """DADA source video, the group of cross_validate_dada.py: '1-001-video-neg-1' -> '1-001-video'."""
    return cid.split("-video")[0] + "-video"


def check_group_rule(train_ids, test_ids, rule):
    """kfold: no source video on both sides. rule 'dota' = --group11; 'dada' = '<prefix>-video'."""
    if rule == "dota":
        return check_group11(train_ids, test_ids)
    bad = [c for c in train_ids + test_ids if "-video" not in c]
    if bad:
        raise SystemExit(f"ERROR --group_rule dada: {len(bad)} ids without '-video', e.g. {bad[:5]}")
    tr, te = {dada_group(c) for c in train_ids}, {dada_group(c) for c in test_ids}
    both = sorted(tr & te)
    if both:
        raise SystemExit(f"ERROR --group_rule dada: {len(both)} source videos on both sides, e.g. {both[:5]}")
    print(f"source videos (dada rule): {len(tr)} training, {len(te)} testing, 0 on both sides")


def stage(a):
    out = Path(a.out)
    splits = {}
    for split, name in SPLITS.items():
        path = getattr(a, name)
        ids, dup = read_split(path)
        splits[split] = ids
        print(f"{split}: {len(ids)} ids from {path}" + (f"  ({len(dup)} duplicate lines ignored)" if dup else ""))
    overlap = sorted(set(splits["training"]) & set(splits["testing"]))
    if overlap:
        raise SystemExit(f"ERROR: {len(overlap)} ids are in both split files, e.g. {overlap[:5]}")
    print("train/test overlap: 0")
    if a.group11 or a.group_rule:
        check_group_rule(splits["training"], splits["testing"], a.group_rule or "dota")

    roots = {"training": (a.video_root, a.feat_root),
             "testing": (a.test_video_root or a.video_root, a.test_feat_root or a.feat_root)}
    indexes = {}
    for split, (vroot, froot) in roots.items():
        key = (os.path.abspath(vroot), os.path.abspath(froot))
        if key not in indexes:
            vi, fi = index_files(vroot, VIDEO_EXTS), index_files(froot, (".npy",))
            print(f"indexed {len(vi[0])} videos under {vroot} and {len(fi[0])} features under {froot}")
            indexes[key] = (vi, fi)
        roots[split] = indexes[key]

    rows, counts = [], {}
    for split, ids in splits.items():
        (vid_idx, vid_any), (npy_idx, npy_any) = roots[split]
        for cid in ids:
            cls = cls_of(cid)
            v, vnote = find(vid_idx, vid_any, cid, cls)
            f, fnote = find(npy_idx, npy_any, cid, cls)
            row = dict(id=cid, split=split, cls=cls, video=v or "", feat=f or "", status="", note="; ".join(
                x for x in (f"video {vnote}" if vnote else "", f"feat {fnote}" if fnote else "") if x))
            if not v and not f:
                row["status"] = "missing both"
            elif not v:
                row["status"] = "missing video"
            elif not f:
                row["status"] = "missing feat"
            else:
                shp = feat_shape(f)
                if shp != (a.n_frames, a.feat_dim):
                    row["status"] = f"bad feat shape {shp}"
                elif not a.no_frame_check:
                    n, fps = video_info(v)
                    if n != a.n_frames:
                        row["status"] = f"video has {n} frames (fps {fps:.1f})"
                    elif abs(fps - a.fps) > 0.5:
                        row["note"] = (row["note"] + "; " if row["note"] else "") + f"fps {fps:.2f}"
            if not row["status"]:
                ext = Path(v).suffix.lower()
                r1 = place(v, out / "videos" / split / cls / f"{cid}{ext}", a.mode)
                r2 = place(f, out / "feats" / split / cls / f"{cid}.npy", a.mode)
                row["status"] = "staged" if "new" in (r1, r2) else "kept"
            rows.append(row)
            key = (split, cls, "ok" if row["status"] in ("staged", "kept") else "bad")
            counts[key] = counts.get(key, 0) + 1

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "staging_report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'split/class':22s} {'listed':>7s} {'staged':>7s} {'problem':>8s}")
    summary = {"overlap": 0, "counts": {}, "problems": {}}
    for split in SPLITS:
        for cls in CLASSES:
            ok, bad = counts.get((split, cls, "ok"), 0), counts.get((split, cls, "bad"), 0)
            summary["counts"][f"{split}/{cls}"] = ok
            print(f"{split + '/' + cls:22s} {ok + bad:7d} {ok:7d} {bad:8d}")
    problems = [r for r in rows if r["status"] not in ("staged", "kept")]
    moved = [r for r in rows if r["note"]]
    for r in problems:
        summary["problems"].setdefault(r["status"].split(" (")[0], []).append(r["id"])
    print(f"problems: {len(problems)}")
    for k, v in summary["problems"].items():
        print(f"    {k}: {len(v)}  e.g. {v[:5]}")
    if moved:
        print(f"notes (class folder / fps): {len(moved)}  e.g. {[(r['id'], r['note']) for r in moved[:3]]}")
    summary["n_staged"] = {s: sum(summary["counts"][f"{s}/{c}"] for c in CLASSES) for s in SPLITS}
    (out / "staging_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nstaged tree: {out}/videos and {out}/feats   report: {out}/staging_report.csv")
    if problems and a.strict:
        sys.exit(1)


def flatten(a):
    src = Path(a.flatten)
    dst = Path(a.out or str(src).rstrip("/\\") + "_flat")
    n = {c: 0 for c in CLASSES}
    for split in SPLITS:
        for cls in CLASSES:
            for p in sorted((src / split / cls).glob("*.npy")):
                place(str(p), dst / cls / p.name, a.mode)
                n[cls] += 1
    print(f"flat view {dst}: {n}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video_root", help="dada_videos/ with positive/ negative/")
    p.add_argument("--feat_root", help="teacher features with positive/ negative/")
    p.add_argument("--train_split", help="splits_dota/train_split.txt")
    p.add_argument("--test_split", help="splits_dota/test_split.txt")
    p.add_argument("--test_video_root", default="",
                   help="videos of the testing ids (default --video_root; cross mode: the other dataset)")
    p.add_argument("--test_feat_root", default="",
                   help="teacher features of the testing ids (default --feat_root; cross mode: the other dataset)")
    p.add_argument("--group11", action="store_true",
                   help="DoTA kfold: abort if a source video (id[:11]) is on both sides (= --group_rule dota)")
    p.add_argument("--group_rule", default="", choices=["", "dota", "dada"],
                   help="kfold: abort if a source video is on both sides; dota = id[:11], "
                        "dada = '<prefix>-video' (cross_validate_dada.py)")
    p.add_argument("--out", default="", help="staged tree (or, with --flatten, the flat view; default <export>_flat)")
    p.add_argument("--mode", default="symlink", choices=["symlink", "copy"])
    p.add_argument("--no_frame_check", action="store_true", help="skip reading the video frame counts")
    p.add_argument("--n_frames", type=int, default=50)
    p.add_argument("--feat_dim", type=int, default=768)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--strict", action="store_true", help="exit 1 if any listed clip could not be staged")
    p.add_argument("--flatten", default="", help="export dir <split>/<cls>/<id>.npy -> flat <cls>/<id>.npy view")
    a = p.parse_args(argv)
    if a.flatten:
        return flatten(a)
    missing = [k for k in ("video_root", "feat_root", "train_split", "test_split", "out") if not getattr(a, k)]
    if missing:
        p.error("missing " + ", ".join("--" + k for k in missing))
    stage(a)


if __name__ == "__main__":
    main()
