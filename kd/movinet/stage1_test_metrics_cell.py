# ---- Stage 1 metrics on kd_val AND all testing clips (read-only, ~1-2 min) --------------
# Paste into a notebook cell, or exec(open(...).read()). Paths default to the Nexar run; to override,
# define STAGE1_PATHS = {"FEAT_ROOT": ..., "STUDENT_ROOT": ..., "STATS": ..., "SPLITS_DIR": ...,
#                       "OUT_NPZ": ..., "TOA_DIR": ...}  before running it.
# DoTA (docs/kd/dota/PLAN_KD_DOTA_MOVINET.md step 5): FEAT_ROOT = $STAGE/feats (staged teacher tree, so
# "testing" is the mode's eval clips), STUDENT_ROOT = $OUT_ROOT/feat_a0, STATS = $OUT_ROOT/teacher_stats.npz,
# SPLITS_DIR = $SPLIT_DIR, TOA_DIR = $DOTA_META_ROOT/toas (optional: pre/post-accident cosine of positives).
import os, glob, numpy as np

_P = globals().get("STAGE1_PATHS", {})
FEAT_ROOT    = _P.get("FEAT_ROOT", "/kaggle/input/datasets/vipooshanvip/nexar-videomae2-finetuned-features")  # teacher
STUDENT_ROOT = _P.get("STUDENT_ROOT", "/kaggle/working/kd_movinet/feat_a0")                                     # student export
STATS        = _P.get("STATS", "/kaggle/working/kd_movinet/teacher_stats.npz")                                  # from prepare.py
SPLITS_DIR   = _P.get("SPLITS_DIR", "/kaggle/working/ImageNet/kd_splits")
OUT_NPZ      = _P.get("OUT_NPZ", "/kaggle/working/stage1_test_metrics.npz")
TOA_DIR      = _P.get("TOA_DIR", "")

z = np.load(STATS); MEAN, STD = z["mean"].astype(np.float32), z["std"].astype(np.float32)   # kd_train stats

def read_split(name):
    return [l.strip() for l in open(f"{SPLITS_DIR}/{name}") if l.strip()]

def cos(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)

def read_toa_s1(rel):
    p = os.path.join(TOA_DIR, os.path.basename(rel) + ".txt")
    return int(open(p).read()) if TOA_DIR and os.path.exists(p) else None

def metrics(rels):
    """Same definitions as kd/movinet/losses.py frame_metrics, averaged over clips (each clip = mean of its 50 frames)."""
    c, mr, mn, tsm, ssm, pre, post = [], [], [], [], [], [], []
    cf, n_toa = np.zeros(50), 0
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
        t = read_toa_s1(r) if "/positive/" in r else None
        if t is not None:
            n_toa += 1
            t = min(max(t, 0), 50)
            if t > 0: pre.append(cc[:t].mean())
            if t < 50: post.append(cc[t:].mean())
    n = len(rels)
    return dict(n=n, cos=np.mean(c), cos_std_over_clips=np.std(c), mse_norm=np.mean(mn), mse_raw=np.mean(mr),
                cos_by_frame=cf / n, teacher_prev_cos=np.mean(tsm), student_prev_cos=np.mean(ssm),
                cos_pre=np.mean(pre) if pre else np.nan, cos_post=np.mean(post) if post else np.nan, n_toa=n_toa)

if SPLITS_DIR and os.path.exists(f"{SPLITS_DIR}/kd_val.txt"):
    va_rel = read_split("kd_val.txt")
else:   # e.g. dada_to_dota: the student's kd_val clips belong to the other dataset
    va_rel = []
    print(f"no kd_val.txt under SPLITS_DIR={SPLITS_DIR!r}: kd_val row skipped")
test_rel = sorted(os.path.relpath(p, FEAT_ROOT)[:-4].replace("\\", "/") for p in glob.glob(f"{FEAT_ROOT}/testing/*/*.npy"))
missing = [r for r in va_rel + test_rel if not os.path.exists(f"{STUDENT_ROOT}/{r}.npy")]
if missing:
    raise FileNotFoundError(f"{len(missing)} clips have no student export under {STUDENT_ROOT}, e.g. {missing[:3]}: "
                            f"re-run export.py before the Stage-1 test")
print(f"Stage-1 test: {len(va_rel)} kd_val clips, {len(test_rel)} testing clips, every one exported")
assert test_rel, f"no testing clips under {FEAT_ROOT}/testing/*/"
res = ({"kd_val": metrics(va_rel)} if va_rel else {})
res["testing (all)"] = metrics(test_rel)
for cls in ("positive", "negative"):
    sub = [r for r in test_rel if f"/{cls}/" in r]
    if sub:
        res[f"testing {cls}"] = metrics(sub)

print(f"{'set':<18}{'clips':>6}{'cos':>8}{'(std)':>8}{'MSE norm':>10}{'MSE raw':>10}{'prev-frame cos: teacher':>26}{'student':>9}")
for k, m in res.items():
    print(f"{k:<18}{m['n']:>6}{m['cos']:>8.3f}{m['cos_std_over_clips']:>8.3f}{m['mse_norm']:>10.3f}{m['mse_raw']:>10.4f}"
          f"{m['teacher_prev_cos']:>26.3f}{m['student_prev_cos']:>9.3f}")
for k in [k for k in ("kd_val", "testing (all)") if k in res]:
    v = res[k]["cos_by_frame"]
    print(f"\n{k} cosine by frame: f0 {v[0]:.3f} | f1-4 {v[1:5].mean():.3f} | f5-14 {v[5:15].mean():.3f} | "
          f"f15-29 {v[15:30].mean():.3f} | f30-49 {v[30:].mean():.3f} | min {v.min():.3f}")
if TOA_DIR:
    for k in ("kd_val", "testing positive"):
        if k in res:
            m = res[k]
            print(f"{k}: positives with toa {m['n_toa']}  cos before accident {m['cos_pre']:.3f}  from accident {m['cos_post']:.3f}")
os.makedirs(os.path.dirname(OUT_NPZ) or ".", exist_ok=True)
np.savez(OUT_NPZ, **{k.replace(" ", "_"): m["cos_by_frame"] for k, m in res.items()})
print("cosine-by-frame curves saved to", OUT_NPZ)
