# ---- Baselines for the Stage 1 cosine (read-only, ~1 min) -------------------------------
import os, glob, random, numpy as np

FEAT_ROOT    = "/kaggle/input/datasets/vipooshanvip/nexar-videomae2-finetuned-features"
SPLITS_DIR   = "/kaggle/working/ImageNet/kd_splits"          # kd_train.txt / kd_val.txt
STUDENT_ROOT = "/kaggle/working/kd_movinet/feat_a0"          # set to "" to skip the student rows

def read_split(name):
    return [l.strip() for l in open(f"{SPLITS_DIR}/{name}") if l.strip()]

def load(paths):
    return np.stack([np.load(p) for p in paths]).astype(np.float32)      # (N, 50, 768)

def cos(a, b):                                                           # cosine over the last axis
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)

tr_rel, va_rel = read_split("kd_train.txt"), read_split("kd_val.txt")
test_files = sorted(glob.glob(f"{FEAT_ROOT}/testing/*/*.npy"))
test_rel = [os.path.relpath(p, FEAT_ROOT)[:-4].replace("\\", "/") for p in test_files]
print(f"clips: kd_train {len(tr_rel)}  kd_val {len(va_rel)}  testing {len(test_rel)}")

T_tr = load([f"{FEAT_ROOT}/{r}.npy" for r in tr_rel])
T_va = load([f"{FEAT_ROOT}/{r}.npy" for r in va_rel])
T_te = load(test_files)
for nm, T in (('kd_train', T_tr), ('kd_val', T_va), ('testing', T_te)):
    assert T.shape[1:] == (50, 768), f"{nm}: expected (N, 50, 768), got {T.shape}"

mu_all   = T_tr.mean(axis=(0, 1))          # (768,)   one average vector
mu_frame = T_tr.mean(axis=0)               # (50,768) average clip, one vector per frame index
rng = np.random.default_rng(0)

def baselines(T):
    perm = rng.permutation(len(T))
    while len(T) > 1 and (perm == np.arange(len(T))).any():            # never pair a clip with itself
        perm = rng.permutation(len(T))
    return {
        "A  average vector (same for every frame)":        cos(T, mu_all).mean(),
        "B  average clip (one vector per frame index)":    cos(T, mu_frame).mean(),
        "C  a different random clip, same frame index":    cos(T, T[perm]).mean(),
        "D  same clip, its own average over the 50 frames": cos(T, T.mean(1, keepdims=True)).mean(),
        "E  same clip, previous frame (t-1 vs t)":         cos(T[:, 1:], T[:, :-1]).mean(),
    }

def student_cos(rels):
    S = load([f"{STUDENT_ROOT}/{r}.npy" for r in rels])
    T = load([f"{FEAT_ROOT}/{r}.npy" for r in rels])
    return cos(S, T).mean()

rows = {f"kd_val ({len(T_va)} clips)": baselines(T_va), f"testing ({len(T_te)} clips)": baselines(T_te)}
width = max(len(k) for b in rows.values() for k in b)
for name, b in rows.items():
    print(f"\n{name}")
    for k, v in b.items():
        print(f"  {k:<{width}}  cos {v:.3f}")

if STUDENT_ROOT and os.path.isdir(STUDENT_ROOT):
    print("\nStudent (exported features) vs teacher, same clips")
    print(f"  kd_val  : cos {student_cos(va_rel):.3f}")
    print(f"  testing : cos {student_cos(test_rel):.3f}")
