#!/usr/bin/env python
"""Stage-1 test of the distillation: student vs teacher features on clips never used for training.

Sets: kd_val (must reproduce the training log), testing (all / positive / negative). Per set:
  cos       mean over clips of the mean per-frame cosine (the contract's Stage-1 metric)
  MSE norm  in teacher-normalised space (kd_train statistics, as in the loss)
  cosine by frame position, and, with --toa_dir, the cosine of positive clips before / from the accident
Teacher-only references on the same clips put the numbers in context: global mean vector, random other clip,
clip-mean oracle (knows the whole clip, ignores motion), previous-frame copy.

Works for Nexar (tree teacher) and DoTA (flat teacher). The student export is a tree <split>/<cls>/<id>.npy.
  python kd/mobilevitv3/eval_stage1.py --teacher_root <t> --student_root <export> --split_dir kd_splits_dota \
      --stats <out>/teacher_stats.npz --toa_dir <meta>/toas --out <dir> [--other NAME=<export of another student>]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402

from kd.mobilevitv3.data import read_split, read_toa, teacher_npy  # noqa: E402
from kd.mobilevitv3.losses import TeacherStats  # noqa: E402


def cos(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def load(root, keys, teacher=False):
    f = (lambda k: teacher_npy(root, k)) if teacher else (lambda k: os.path.join(root, k + ".npy"))
    return np.stack([np.load(f(k)) for k in keys]).astype(np.float32)


def metrics(T, S, std, keys, toa):
    c = cos(S, T)                                                      # (N, 50)
    m = dict(n=len(T), cos=float(c.mean()), cos_std_clips=float(c.mean(1).std()),
             mse_norm=float((((S - T) / std) ** 2).mean()), mse_raw=float(((S - T) ** 2).mean()),
             student_prev_cos=float(cos(S[:, 1:], S[:, :-1]).mean()), cos_by_frame=c.mean(0))
    if toa:
        pre, post = [], []
        for i, k in enumerate(keys):
            if k in toa:
                a_ = max(0, min(toa[k], c.shape[1]))
                if a_ > 0:
                    pre.append(c[i, :a_].mean())
                if a_ < c.shape[1]:
                    post.append(c[i, a_:].mean())
        m["cos_pre_toa"] = float(np.mean(pre)) if pre else float("nan")
        m["cos_post_toa"] = float(np.mean(post)) if post else float("nan")
        m["n_toa"] = len(pre)
    return m


def teacher_refs(T, mean):
    perm = np.roll(np.arange(len(T)), 1)
    return {"global mean (kd_train)": float(cos(T, mean).mean()),
            "random other clip": float(cos(T, T[perm]).mean()),
            "clip mean (oracle)": float(cos(T, T.mean(1, keepdims=True)).mean()),
            "prev-frame copy": float(cos(T[:, 1:], T[:, :-1]).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher_root", required=True)
    ap.add_argument("--student_root", required=True)
    ap.add_argument("--split_dir", required=True, help="folder with kd_train.txt / kd_val.txt")
    ap.add_argument("--stats", required=True, help="teacher_stats.npz of the run (kd_train statistics)")
    ap.add_argument("--toa_dir", default="")
    ap.add_argument("--name", default="MobileViTv3-S")
    ap.add_argument("--other", nargs="*", default=[], help="NAME=<export root> of other students (testing sets only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    st = TeacherStats.load(a.stats)
    kd_val = read_split(os.path.join(a.split_dir, "kd_val.txt"))
    test = sorted(os.path.relpath(p, a.student_root)[:-4].replace("\\", "/")
                  for p in glob.glob(f"{a.student_root}/testing/*/*.npy"))
    toa = {}
    if a.toa_dir:
        for k in kd_val + test:
            if k.split("/")[1] == "positive":
                t = read_toa(a.toa_dir, k.split("/")[2])
                if t is not None:
                    toa[k] = t
    sets = {"kd_val": kd_val, "testing (all)": test,
            "testing positive": [k for k in test if "/positive/" in k],
            "testing negative": [k for k in test if "/negative/" in k]}
    students = {a.name: a.student_root}
    for o in a.other:
        n, r = o.split("=", 1)
        students[n] = r

    results, refs = {}, {}
    for set_name, keys in sets.items():
        if not keys:
            continue
        T = load(a.teacher_root, keys, teacher=True)
        refs[set_name] = teacher_refs(T, st.mean)
        for stu, root in students.items():
            if stu != a.name and set_name == "kd_val":
                continue          # other students may have trained on our kd_val clips
            have = [k for k in keys if os.path.exists(os.path.join(root, k + ".npy"))]
            if len(have) != len(keys):
                print(f"WARNING: {stu} has {len(have)}/{len(keys)} clips of {set_name}; skipped")
                continue
            results[(stu, set_name)] = metrics(T, load(root, keys), st.std, keys, toa)

    print(f"\n{'student':<16}{'set':<18}{'clips':>6}{'cos':>8}{'(std)':>8}{'MSE norm':>10}{'MSE raw':>10}"
          f"{'prev-cos':>10}" + (f"{'cos<toa':>9}{'cos>=toa':>9}" if toa else ""))
    for (stu, s), m in results.items():
        line = (f"{stu:<16}{s:<18}{m['n']:>6}{m['cos']:>8.4f}{m['cos_std_clips']:>8.3f}{m['mse_norm']:>10.4f}"
                f"{m['mse_raw']:>10.4f}{m['student_prev_cos']:>10.3f}")
        if toa:
            line += f"{m.get('cos_pre_toa', float('nan')):>9.4f}{m.get('cos_post_toa', float('nan')):>9.4f}"
        print(line)
    print(f"\n{'teacher-only reference':<28}" + "".join(f"{n:>18}" for n in refs))
    for r in next(iter(refs.values())):
        print(f"{r:<28}" + "".join(f"{refs[n][r]:>18.4f}" for n in refs))
    print("\ncosine by frame (f0 | f1-4 | f5-14 | f15-29 | f30-49 | min):")
    for (stu, s), m in results.items():
        v = m["cos_by_frame"]
        print(f"  {stu:<16}{s:<18} {v[0]:.3f} | {v[1:5].mean():.3f} | {v[5:15].mean():.3f} | "
              f"{v[15:30].mean():.3f} | {v[30:].mean():.3f} | {v.min():.3f}")

    with open(os.path.join(a.out, "stage1_test_metrics.json"), "w") as f:
        json.dump({"teacher_root": a.teacher_root, "students": students,
                   "metrics": {f"{s} | {n}": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                              for k, v in m.items()} for (s, n), m in results.items()},
                   "teacher_references": refs}, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        for (stu, s), m in results.items():
            if s in ("kd_val", "testing (all)"):
                plt.plot(m["cos_by_frame"], label=f"{stu} {s}")
        plt.xlabel("frame (10 fps)")
        plt.ylabel("cosine to teacher")
        plt.grid(alpha=.3)
        plt.legend()
        plt.title("Stage 1: student vs teacher cosine by frame")
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, "cos_by_frame_test.png"), dpi=120)
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)
    print("saved:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
