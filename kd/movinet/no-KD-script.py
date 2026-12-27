import os, sys, glob, json, random, subprocess
import numpy as np, torch
from collections import defaultdict
from torch.utils.data import DataLoader, Subset

# ============================ CONFIG (edit per dataset) ============================
DATASET = "dada"          # "nexar" | "dota" | "dada"   (only used for the output/slug names)
REPO    = ""              # folder that contains kd/movinet ("" = search from the current dir)
PAIRS   = "/kaggle/working/<run>/pairs.csv"            # pairs.csv from that dataset's prepare step
STATS   = "/kaggle/working/<run>/teacher_stats.npz"    # teacher_stats.npz from the same step
OUT     = f"/kaggle/working/nokd_{DATASET}"
ONLY    = {"training", "testing"}   # which staged splits to export. DADA in cross mode: {"testing"}
VARIANT, POOL, INPUT_NORM, HIDDEN = "a0", "frame", "unit", 768   # must equal the KD run's settings
SEED    = 42              # fixes the random head
CACHE   = ""              # frame cache dir, e.g. "/kaggle/tmp/movinet_frames_<run>" (speeds up decoding)
PUBLISH = False           # True: also upload as a private Kaggle dataset
# ===================================================================================

# --- find kd/movinet without editing anything in the repo
cands = [REPO] if REPO else [os.getcwd(), *glob.glob("/kaggle/working/*"), *glob.glob("/kaggle/input/*")]
KD = next((os.path.join(c, "kd", "movinet") for c in cands if os.path.isfile(os.path.join(c, "kd", "movinet", "model.py"))), None)
assert KD, "kd/movinet not found: set REPO to the cloned repo folder"
sys.path.insert(0, KD)
from data import NexarKDClips, load_pairs          # noqa: E402
from losses import TeacherStats, frame_metrics     # noqa: E402
from model import MoViNetStudent                   # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

# --- NO-KD student: Kinetics backbone + random head (built after seeding, so it is reproducible)
model = MoViNetStudent(variant=VARIANT, pretrained=True, pool=POOL, input_norm=INPUT_NORM, hidden=HIDDEN)
st = TeacherStats.load(STATS)
model.set_teacher_stats(st.mean, st.std)           # output goes to the teacher's scale only
model.to(device).eval()
print("NO-KD control:", model.config(), "| seed", SEED, "| repo", KD)

ds = NexarKDClips(load_pairs(PAIRS), None, size=model.size, cache_dir=CACHE or None)
idx = [i for i, r in enumerate(ds.items) if r["split"] in ONLY]
print(f"{DATASET}: {len(idx)} of {len(ds)} clips selected (splits {sorted(ONLY)})")
dl = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

cos_b, mse_b, written = defaultdict(list), defaultdict(list), 0
with torch.no_grad():
    for j, (frames, target, rel) in enumerate(dl):
        r = ds.items[idx[j]]
        s = model(frames.to(device)).float()                       # (1, 50, 768), teacher scale
        cos, _, mse_n = frame_metrics(s, target.to(device), model.feat_mean, model.feat_std)
        cos_b[(r["split"], r["cls"])].append(cos.mean().item()); mse_b[(r["split"], r["cls"])].append(mse_n.mean().item())
        arr = s[0].cpu().numpy().astype(np.float32)
        assert arr.shape == (50, 768) and np.isfinite(arr).all(), (rel[0], arr.shape)
        dst = os.path.join(OUT, rel[0] + ".npy"); os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.save(dst, arr); written += 1
        if (j + 1) % 200 == 0: print(f"  {j + 1}/{len(idx)}", flush=True)

n_files = len(glob.glob(f"{OUT}/*/*/*.npy"))
print(f"written {written}, files on disk {n_files}"); assert n_files == len(idx) == written
print("no-KD student vs teacher (this is the 'before KD' reference):")
for k in sorted(cos_b):
    print(f"  {k[0]:9s} {k[1]:9s} n={len(cos_b[k]):5d}  cos {np.mean(cos_b[k]):.4f}  mse_norm {np.mean(mse_b[k]):.4f}")
json.dump(dict(dataset=DATASET, variant=VARIANT, pool=POOL, input_norm=INPUT_NORM, seed=SEED, hidden=HIDDEN,
               splits=sorted(ONLY), n=written, pairs=PAIRS, stats=STATS), open(f"{OUT}/nokd_meta.json", "w"), indent=1)

# --- optional: upload as a private Kaggle dataset
if PUBLISH:
    from kaggle_secrets import UserSecretsClient
    sec = UserSecretsClient()
    os.environ["KAGGLE_USERNAME"] = sec.get_secret("KAGGLE_USERNAME"); os.environ["KAGGLE_KEY"] = sec.get_secret("KAGGLE_KEY")
    slug = f"{DATASET}-movinet-nokd-control"; ds_id = f"{os.environ['KAGGLE_USERNAME']}/{slug}"
    json.dump({"title": f"{DATASET.upper()} MoViNet no-KD control", "id": ds_id, "licenses": [{"name": "CC0-1.0"}]},
              open(f"{OUT}/dataset-metadata.json", "w"), indent=2)
    r = subprocess.run(["kaggle", "datasets", "create", "-p", OUT, "-r", "tar"], capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or ""); print(out[-1200:])
    if r.returncode != 0 or "already" in out.lower() or "error" in out.lower():
        r = subprocess.run(["kaggle", "datasets", "version", "-p", OUT, "-r", "tar", "-m", "no-KD control"],
                           capture_output=True, text=True); print(((r.stdout or "") + (r.stderr or ""))[-1200:])
    print(f"https://www.kaggle.com/datasets/{ds_id}")