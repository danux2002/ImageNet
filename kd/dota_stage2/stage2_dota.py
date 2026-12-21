#!/usr/bin/env python
"""Stage 2 on DoTA: VAGNet classification (Img_Trans_Multi_Graph_Net) on (50, 768) per-frame features.

Shared by both KD students and the teacher baseline (docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md §8), so that
the three rows of the report table go through identical code. Nothing in the repo's shared files is edited.

Why not train_dota.py as-is: the DoTA inputs on Kaggle are laid out for dataset_dota.CrossValDataset:
  * metadata (uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m):
      obj_feat/..., frames_stats/<positive|negative>/<id>.npy, toas/<id>.txt, obj_idx_to_labels.json,
      splits_dota/{split,train_split,test_split}.txt
  * teacher (vipooshanvip/dota-videomae2-feat-no-ego): <root>/<positive|negative>/<id>.npy (flat)
  train_dota.py's Dataset expects <img_root>/<training|testing>/<cls>/<id>.npy and
  frames_stats/<training|testing>/<cls>/..., which these datasets do not have.

Modes
  fixed (default): train on splits_dota/train_split.txt, test on test_split.txt, with CrossValDataset
         and the training loop of train_dota.py copied unchanged (Adam 1e-4, wd 5e-4, MultiStepLR(25, 0.5),
         loss on logits[:toa], one optimiser step per 3 videos, test every epoch, best epoch by test AP).
  cv5:   cross_validate_dota.py unchanged on splits_dota/split.txt (5-fold, VAGNet's DoTA protocol).

Features are read through a symlink view <out_dir>/feat_view/<cls>/<id>.npy built from --feat_root, which
may be the flat teacher set or a student export tree (<split>/<cls>/<id>.npy). Before training every clip of
the split files is checked (object features, frame stats, toa, feature file and shape).

  python kd/dota_stage2/stage2_dota.py --meta_root <meta> --feat_root <teacher or student> \
      --out_dir /kaggle/working/stage2_dota/teacher --mode fixed --num_epochs 20
Needs torch_geometric, torchmetrics, spacy + en_core_web_md, nltk, scikit-learn (and thop for cv5).
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CLASSES = ("positive", "negative")


# --------------------------------------------------------------------------------------- inputs
def stem_of(line):
    """dataset_dota.py:140 rule: '.../<stem>.<ext>' -> '<stem>'."""
    return line.replace("\\", "/").strip().split("/")[-1].split(".")[0]


def cls_of(name):
    """dataset_dota.py:128 / :403 rule: 'neg' in the file name -> negative."""
    return "negative" if "neg" in name else "positive"


def index_files(root, ext):
    """{stem: path} for every *ext under root (recursive). Duplicate stems are an error."""
    out, dup = {}, []
    for p in sorted(Path(root).rglob(f"*{ext}")):
        if p.stem in out and str(p) != out[p.stem]:
            dup.append((out[p.stem], str(p)))
        out[p.stem] = str(p)
    if dup:
        raise RuntimeError(f"{len(dup)} duplicate {ext} stems under {root}, e.g. {dup[:3]}")
    return out


def meta_paths(meta_root):
    m = Path(meta_root)
    p = dict(obj_feat=m / "obj_feat", frames_stats=m / "frames_stats", toas=m / "toas",
             splits=m / "splits_dota", objmap=m / "obj_idx_to_labels.json")
    missing = [k for k, v in p.items() if not v.exists()]
    if missing:
        raise FileNotFoundError(f"{meta_root}: missing {missing}. Expected obj_feat/, frames_stats/, toas/, "
                                f"splits_dota/, obj_idx_to_labels.json")
    return {k: str(v) for k, v in p.items()}


def describe_meta(mp):
    print("[meta]", json.dumps(mp, indent=1))
    for name in ("split.txt", "train_split.txt", "test_split.txt"):
        f = Path(mp["splits"]) / name
        if f.exists():
            lines = [l for l in f.read_text().splitlines() if l.strip()]
            print(f"[meta] {name}: {len(lines)} lines, e.g. {lines[:2]}")
        else:
            print(f"[meta] {name}: not found")
    for d in ("obj_feat", "frames_stats"):
        subs = sorted(x.name for x in Path(mp[d]).iterdir() if x.is_dir())
        print(f"[meta] {d}/ subfolders: {subs[:10]}")
    print(f"[meta] toas: {len(list(Path(mp['toas']).glob('*.txt')))} files")


def obj_input_dim(obj_index):
    f = next(iter(obj_index.values()))
    return int(np.load(f)["data"].shape[-1])


def resolve_split(lines, mp, obj_index, feat_index, check_shape=True):
    """-> (good rows, problems). A row is (normalised obj_feat relpath, stem, cls)."""
    good, bad = [], []
    for line in lines:
        stem = stem_of(line)
        cls = cls_of(line.replace("\\", "/").split("/")[-1])
        direct = os.path.join(mp["obj_feat"], line)
        if os.path.exists(direct):
            rel = line
        elif stem in obj_index:
            rel = os.path.relpath(obj_index[stem], mp["obj_feat"]).replace("\\", "/")
        else:
            bad.append((line, "no obj_feat .npz"))
            continue
        probs = []
        if not os.path.exists(os.path.join(mp["frames_stats"], cls, stem + ".npy")):
            probs.append(f"no frames_stats/{cls}/{stem}.npy")
        if cls == "positive" and not os.path.exists(os.path.join(mp["toas"], stem + ".txt")):
            probs.append("no toa")
        if stem not in feat_index:
            probs.append("no feature .npy")
        elif check_shape:
            shp = np.load(feat_index[stem], mmap_mode="r").shape
            if shp != (50, 768):
                probs.append(f"feature shape {shp}")
        if probs:
            bad.append((line, "; ".join(probs)))
        else:
            good.append((rel, stem, cls))
    return good, bad


def build_view(rows, feat_index, view_dir):
    """<view_dir>/<cls>/<stem>.npy -> the real feature file (symlink, copy if symlinks are not allowed)."""
    import shutil
    for _, stem, cls in rows:
        dst = Path(view_dir) / cls / f"{stem}.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        try:
            os.symlink(feat_index[stem], dst)
        except OSError:
            shutil.copy(feat_index[stem], dst)


def write_split_dir(rows, d):
    Path(d).mkdir(parents=True, exist_ok=True)
    Path(d, "split.txt").write_text("\n".join(r[0] for r in rows) + "\n")
    return str(d)


def prepare(a):
    mp = meta_paths(a.meta_root)
    describe_meta(mp)
    obj_index = index_files(mp["obj_feat"], ".npz")
    feat_index = index_files(a.feat_root, ".npy")
    print(f"[index] obj_feat .npz: {len(obj_index)}   feature .npy under {a.feat_root}: {len(feat_index)}")
    names = {"fixed": ("train_split.txt", "test_split.txt"), "cv5": ("split.txt",)}[a.mode]
    out = {"meta": mp, "splits": {}, "dropped": {}}
    for name in names:
        lines = [l for l in Path(mp["splits"], name).read_text().splitlines() if l.strip()]
        good, bad = resolve_split(lines, mp, obj_index, feat_index)
        n_pos = sum(r[2] == "positive" for r in good)
        print(f"[check] {name}: {len(lines)} listed, {len(good)} usable ({n_pos} pos / {len(good) - n_pos} neg), "
              f"{len(bad)} with problems")
        for line, why in bad[:10]:
            print(f"    {line}: {why}")
        if bad and not a.drop_missing:
            raise SystemExit(f"{len(bad)} clips of {name} cannot be loaded (see above). Fix the paths, or pass "
                             f"--drop_missing 1 to train without them (then use the SAME clips for every row).")
        build_view(good, feat_index, Path(a.out_dir) / "feat_view")
        key = Path(name).stem
        out["splits"][key] = write_split_dir(good, Path(a.out_dir) / "splits" / key)
        out["dropped"][key] = [line for line, _ in bad]
        Path(a.out_dir, f"used_{key}.txt").write_text("\n".join(r[1] for r in good) + "\n")
    out["view"] = str(Path(a.out_dir) / "feat_view")
    out["input_dim"] = a.input_dim or obj_input_dim(obj_index)
    print(f"[check] feature view {out['view']}  input_dim (object features) {out['input_dim']}")
    return out


# --------------------------------------------------------------------------------------- fixed split
def run_fixed(a, prep):
    import torch
    import torch.nn as nn
    from sklearn.metrics import confusion_matrix
    from torch.utils.data import DataLoader
    from torchmetrics.functional import pairwise_cosine_similarity

    from dataset_dota import CrossValDataset
    from eval_utils import evaluation
    from models import Img_Trans_Multi_Graph_Net

    torch.manual_seed(a.seed)          # train_dota.py: torch.manual_seed(0)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp = prep["meta"]

    def ds(split_dir):
        return CrossValDataset(dataset_path=mp["obj_feat"].rstrip("/\\"), img_dataset_path=prep["view"],
                               toas_files_path=mp["toas"], split_path=split_dir, ref_interval=a.ref_interval,
                               objmap_file=mp["objmap"], training=True, ego_dist=0, n_frames=50)

    train_ds, test_ds = ds(prep["splits"]["train_split"]), ds(prep["splits"]["test_split"])
    test_names = [stem_of(p) for p in test_ds.feature_paths]
    train_dl = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=a.num_workers)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=a.num_workers)
    print(f"[fixed] train {len(train_ds)} clips, test {len(test_ds)} clips, device {device}")

    model = Img_Trans_Multi_Graph_Net(input_dim=prep["input_dim"], embedding_dim=a.embedding_dim,
                                      img_feat_dim=a.img_feat_dim, num_classes=2,
                                      causal_mask=bool(a.causal_mask)).to(device)
    print(f"[fixed] trainable parameters {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    cls_criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[25], gamma=0.5)

    def unpack(batch):
        X, edge_index, y_true, img_feat, video_adj_list, edge_embeddings, temporal_adj_list, obj_vis_feat, \
            batch_vec, toa = batch
        X = X.reshape(-1, X.shape[2])
        img_feat = img_feat.reshape(-1, img_feat.shape[2])
        edge_index = edge_index.reshape(-1, edge_index.shape[2])
        edge_embeddings = edge_embeddings.view(-1, edge_embeddings.shape[-1])
        video_adj_list = video_adj_list.reshape(-1, video_adj_list.shape[2])
        temporal_adj_list = temporal_adj_list.reshape(-1, temporal_adj_list.shape[2])
        y = y_true.reshape(-1)
        obj_vis_feat = obj_vis_feat.reshape(-1, obj_vis_feat.shape[-1]).to(device)
        feat_sim = pairwise_cosine_similarity(obj_vis_feat + 1e-7, obj_vis_feat + 1e-7)
        temporal_edge_w = feat_sim[temporal_adj_list[0, :], temporal_adj_list[1, :]]
        batch_vec = batch_vec.view(-1).long()
        args = [t.to(device) for t in (X, edge_index, img_feat, video_adj_list, edge_embeddings,
                                       temporal_adj_list, temporal_edge_w, batch_vec)]
        return args, y.to(device), toa.item()

    def test(epoch):
        model.eval()
        probs_all, y_all, yv_all, pred_all, toas = [], [], [], [], []
        with torch.no_grad():
            for batch in test_dl:
                args, y, toa = unpack(batch)
                _, probs = model(*args)
                probs_all.append(probs[:, 1].cpu().numpy())
                pred_all.append(probs.argmax(1).cpu().numpy())
                y_all.append(y.cpu().numpy())
                yv_all.append(int(y.max().item()))
                toas.append(toa)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        P = np.stack(probs_all)
        ap, mtta, tta_r80 = evaluation(P, np.array(yv_all), toas, a.fps)
        cf = confusion_matrix(np.concatenate(y_all), np.concatenate(pred_all))
        print(cf)
        print(np.round(cf.diagonal() / cf.sum(axis=1), 3))
        model.train()
        return 100 * float(ap), float(mtta), float(tta_r80), P

    ckpt_dir = Path(a.out_dir) / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hist, best = [], {"ap": -1.0}
    model.train()
    for epoch in range(a.num_epochs):
        t0 = time.time()
        loss, losses = 0, []
        for batch_i, batch in enumerate(train_dl):
            args, y, toa = unpack(batch)
            logits, probs = model(*args)
            c_loss1 = cls_criterion(logits[:toa], y[:toa])      # exclude the accident frames (train_dota.py)
            loss = loss + c_loss1
            if (batch_i + 1) % 3 == 0:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss = 0
            losses.append(c_loss1.item())
            if batch_i % 100 == 0:
                print(f"[Epoch {epoch}/{a.num_epochs}] [Batch {batch_i}/{len(train_dl)}] "
                      f"[CE Loss: {c_loss1.item():.6f} ({np.mean(losses):.6f})] [LR : {optimizer.param_groups[0]['lr']:.6f}]",
                      flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        ap, mtta, tta_r80, P = test(epoch)
        scheduler.step()
        row = {"epoch": epoch, "train_ce": float(np.mean(losses)), "test_ap": ap, "test_mtta": mtta,
               "test_tta_r80": tta_r80, "sec": time.time() - t0}
        hist.append(row)
        if ap > best["ap"]:
            best = dict(row, ap=ap)
            torch.save(model.state_dict(), ckpt_dir / "best.pth")
            np.savez_compressed(Path(a.out_dir) / "best_test_probs.npz", file_names=np.array(test_names), probs=P)
        print(f"[epoch {epoch}] test AP {ap:.2f}  mTTA {mtta:.3f}  TTA@R80 {tta_r80:.3f}  "
              f"(best AP {best['ap']:.2f} at epoch {best['epoch']})  {row['sec'] / 60:.1f} min", flush=True)
        with open(Path(a.out_dir) / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)
    aps = [h["test_ap"] for h in hist]
    return {"mode": "fixed", "best_ap": best["ap"], "best_epoch": best["epoch"], "mtta_at_best": best["test_mtta"],
            "tta_r80_at_best": best["test_tta_r80"], "mean_ap_over_epochs": float(np.mean(aps)),
            "last_ap": aps[-1], "n_train": len(train_ds), "n_test": len(test_ds)}


# --------------------------------------------------------------------------------------- 5-fold CV
def run_cv5(a, prep):
    if a.causal_mask:
        raise SystemExit("cv5 runs cross_validate_dota.py unchanged, which has no causal-mask option: "
                         "use --causal_mask 0 in the pinned (requirements.txt) environment")
    mp = prep["meta"]
    cmd = [sys.executable, "-u", "cross_validate_dota.py", "--dataset_path", mp["obj_feat"].rstrip("/\\"),
           "--img_dataset_path", prep["view"], "--toas_files_path", mp["toas"],
           "--obj_mapping_file", mp["objmap"], "--split_path", prep["splits"]["split"],
           "--num_epochs", str(a.num_epochs), "--n_folds", str(a.n_folds), "--input_dim", str(prep["input_dim"]),
           "--img_feat_dim", str(a.img_feat_dim), "--fps", str(a.fps)]
    print("$", " ".join(cmd), flush=True)
    log = []
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
        log.append(line)
    p.wait()
    text = "".join(log)
    Path(a.out_dir, "cv5_log.txt").write_text(text)
    if p.returncode != 0:
        raise SystemExit(f"cross_validate_dota.py failed with exit code {p.returncode}")
    ap = re.findall(r"average of all best average precision:\s+([\d.]+)", text)
    tta = re.findall(r"mTTA\):\s+([\d.]+)", text)
    fold_best = re.findall(r"Best Frame avg precision: ([\d.]+)%", text)
    return {"mode": "cv5", "mean_best_ap_over_folds": float(ap[-1]) if ap else None,
            "mean_mtta_over_folds": float(tta[-1]) if tta else None, "n_best_ap_lines": len(fold_best)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta_root", required=True, help="folder with obj_feat/, frames_stats/, toas/, splits_dota/")
    ap.add_argument("--feat_root", required=True, help="(50,768) features: flat <cls>/<id>.npy or a tree")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", default="fixed", choices=["fixed", "cv5"])
    ap.add_argument("--num_epochs", type=int, default=20)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--img_feat_dim", type=int, default=768)
    ap.add_argument("--input_dim", type=int, default=0, help="object-feature size (0 = read from obj_feat)")
    ap.add_argument("--embedding_dim", type=int, default=256)
    ap.add_argument("--ref_interval", type=int, default=20)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--causal_mask", type=int, default=0,
                    help="0 = as train_dota.py (needs torch 2.0 from requirements.txt: newer torch rejects "
                         "is_causal=True without a mask); 1 = explicit causal mask (runs on any torch, but a "
                         "different model: then run the teacher and every student with 1)")
    ap.add_argument("--drop_missing", type=int, default=0)
    ap.add_argument("--prepare_only", action="store_true", help="only check the inputs and build the view")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    prep = prepare(a)
    Path(a.out_dir, "prepare.json").write_text(json.dumps(prep, indent=1))
    if a.prepare_only:
        return
    res = run_fixed(a, prep) if a.mode == "fixed" else run_cv5(a, prep)
    res.update(feat_root=a.feat_root, args=vars(a))
    Path(a.out_dir, "summary.json").write_text(json.dumps(res, indent=1))
    print("[summary]", json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
