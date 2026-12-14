# ---- Stage 1 metrics on kd_val AND all testing clips (read-only, ~1-2 min) --------------
import os, glob, numpy as np

FEAT_ROOT    = "/kaggle/input/datasets/vipooshanvip/nexar-videomae2-finetuned-features"   # teacher
STUDENT_ROOT = "/kaggle/working/kd_movinet/feat_a0"                                       # student export
STATS        = "/kaggle/working/kd_movinet/teacher_stats.npz"                             # from prepare.py
SPLITS_DIR   = "/kaggle/working/ImageNet/kd_splits"

z = np.load(STATS); MEAN, STD = z["mean"].astype(np.float32), z["std"].astype(np.float32)   # kd_train stats

def read_split(name):
    return [l.strip() for l in open(f"{SPLITS_DIR}/{name}") if l.strip()]

def cos(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)

def metrics(rels):
    """Same definitions as kd/movinet/losses.py frame_metrics, averaged over clips (each clip = mean of its 50 frames)."""
    c, mr, mn, tsm, ssm = [], [], [], [], []
    cf = np.zeros(50)
    for r in rels:
        T = np.load(f"{FEAT_ROOT}/{r}.npy").astype(np.float32)      # (50, 768) teacher
        S = np.load(f"{STUDENT_ROOT}/{r}.npy").astype(np.float32)   # (50, 768) student
        assert T.shape == S.shape == (50, 768), (r, T.shape, S.shape)
        cc = cos(S, T)
        c.append(cc.mean()); cf += cc
        mr.append(((S - T) ** 2).mean())                           # raw scale
        mn.append(((((S - MEAN) / STD) - ((T - MEAN) / STD)) ** 2).mean())   # normalised
        tsm.append(cos(T[1:], T[:-1]).mean())                      # teacher: cos(frame t, t-1)
        ssm.append(cos(S[1:], S[:-1]).mean())                      # student: cos(frame t, t-1)
    n = len(rels)
    return dict(n=n, cos=np.mean(c), cos_std_over_clips=np.std(c), mse_norm=np.mean(mn), mse_raw=np.mean(mr),
                cos_by_frame=cf / n, teacher_prev_cos=np.mean(tsm), student_prev_cos=np.mean(ssm))

va_rel = read_split("kd_val.txt")
test_rel = sorted(os.path.relpath(p, FEAT_ROOT)[:-4].replace("\\", "/") for p in glob.glob(f"{FEAT_ROOT}/testing/*/*.npy"))
res = {"kd_val": metrics(va_rel), "testing (all)": metrics(test_rel)}
for cls in ("positive", "negative"):
    res[f"testing {cls}"] = metrics([r for r in test_rel if f"/{cls}/" in r])

print(f"{'set':<18}{'clips':>6}{'cos':>8}{'(std)':>8}{'MSE norm':>10}{'MSE raw':>10}{'prev-frame cos: teacher':>26}{'student':>9}")
for k, m in res.items():
    print(f"{k:<18}{m['n']:>6}{m['cos']:>8.3f}{m['cos_std_over_clips']:>8.3f}{m['mse_norm']:>10.3f}{m['mse_raw']:>10.4f}"
          f"{m['teacher_prev_cos']:>26.3f}{m['student_prev_cos']:>9.3f}")
for k in ("kd_val", "testing (all)"):
    v = res[k]["cos_by_frame"]
    print(f"\n{k} cosine by frame: f0 {v[0]:.3f} | f1-4 {v[1:5].mean():.3f} | f5-14 {v[5:15].mean():.3f} | "
          f"f15-29 {v[15:30].mean():.3f} | f30-49 {v[30:].mean():.3f} | min {v.min():.3f}")
np.savez("/kaggle/working/stage1_test_metrics.npz", **{k.replace(" ", "_"): m["cos_by_frame"] for k, m in res.items()})
