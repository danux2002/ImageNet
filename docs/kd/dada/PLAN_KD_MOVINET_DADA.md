# Plan A (DADA): distilling VideoMAE-V2 into MoViNet on the DADA dataset

**Branch:** `gayashan/kd-dada-movinet` · **Code:** `kd/movinet/` + `kd/dada/stage_dada.py` + `kd/dota_stage2/` (copied from `gayashan/kd-movinet-dota`, §3) · **Notebook:** `notebooks/kd_movinet_dada_kaggle.ipynb` (new) · **Kaggle output:** `/kaggle/working/kd_movinet_dada[_<RUN_TAG>]/`

This plan repeats the Nexar MoViNet run ([PLAN_KD_MOVINET.md](../PLAN_KD_MOVINET.md), runbook [kd/movinet/README.md](../../../kd/movinet/README.md)) on **DADA**, with the same three evaluation modes as the DoTA plan (`docs/kd/dota/PLAN_KD_DOTA_MOVINET.md` and `docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md` §12, on branch `gayashan/kd-movinet-dota`). The rules in [KD_SHARED_CONTRACT.md](../KD_SHARED_CONTRACT.md) still apply. Its sister plan is [PLAN_KD_MOBILEVITV3_DADA.md](PLAN_KD_MOBILEVITV3_DADA.md). Section 1b and sections A–F below are **word-for-word the same in both plans**, except for the `STUDENT` line. Change them in both or in neither.

**How to run it on Kaggle:** [GUIDE_KD_DADA_MOVINET.md](GUIDE_KD_DADA_MOVINET.md), with a full worked example for `cross` / `dada_to_dota`.

## 1. Goal

Train a causal MoViNet-A0 student **from scratch** on DADA. "From scratch" means the pretrained Kinetics backbone with a new head, not the Nexar `best.pt`. The student reads the 50 raw frames of a clip and outputs a **(50, 768)** matrix that matches the stored VideoMAE-V2 teacher features. Then:

1. Test the trained model on **every held-out clip** of the chosen mode (Stage-1 test).
2. Only after that, run Stage 2 (VAGNet on the student features), with the teacher and the no-KD student under the same protocol.

What's different from Nexar:
- **The data is laid out differently.** DADA is flat (`positive/`, `negative/`), and the clip lists come from text files. A staging step rebuilds the `training/` and `testing/` tree that the existing code expects.
- **The student code is the same.** The `kd/movinet/*.py` scripts run with the DoTA branch's small additions (§3); only the paths you pass in change.

## 1b. Evaluation modes

**Why:** VAGNet is evaluated on DADA with 5-fold cross-validation. A student distilled on `train_split.txt` has seen clips that later fall into a CV test fold. That is data leakage. The notebook therefore runs one of three protocols, set by `MODE`. They are the DADA side of the modes in the DoTA contract §12.

| `MODE` / `RUN_TAG` | Student trained on (staged `training/`) | Stage-1 test on (staged `testing/`) | Stage 2 (VAGNet) | Teacher baseline |
|---|---|---|---|---|
| `official` | DADA `train_split.txt` | DADA `test_split.txt` | `stage2_dota.py --mode fixed` on the DADA metadata | the same command on the DADA teacher |
| `kfold` / `fold{k}` | DADA grouped fold-k train clips | fold-k test clips | `stage2_dota.py --mode fold --fold k --group_rule dada --folds_dir kd_splits_dada/folds`, k = 1..5, then `--aggregate` | `--mode fold` k = 1..5 on the DADA teacher, once |
| `cross` / `dada_to_dota` | **all** DADA (`split.txt`) | **all** DoTA (`split.txt`) | `stage2_dota.py --mode fold --folds_dir kd_splits_dota/folds` on the DoTA metadata, k = 1..5, then `--aggregate` | the DoTA kfold teacher runs (DoTA plan) |
| `cross` / `dota_to_dada` | — (done in the DoTA plan: student trained on all DoTA) | all DADA | `cross_validate_dada.py` on DADA | — |

- **The same steps run in every mode.** Only the lists that staging gets and the Stage-2 command change (sections B and F).
- **Suggested order:** `official` → `cross` → `kfold`. `kfold` costs five trainings.
- **`cross` is the supervisor's suggestion:** the student never sees the dataset VAGNet is evaluated on. `dada_to_dota` is the mirror of the DoTA plan's `dota_to_dada`.
- **The DADA kfold folds are grouped by source video,** using the rule of `cross_validate_dada.py` (group = `<prefix>-video`). They are written once to `kd_splits_dada/folds/` and committed, so the student folds and the VAGNet folds are the same files. They are **not** the folds `GroupKFold` builds inside `cross_validate_dada.py`. The report says "5-fold, grouped by source video (DADA rule)".
- **`dada_to_dota` Stage 2 uses the DoTA plan's committed `kd_splits_dota/folds/`** (grouped by YouTube id). The DoTA teacher's kfold runs are shared, so they are not re-run here.

## 2. Inputs and parameters

Attach these Kaggle inputs:

| Dataset | What is used | Layout |
|---|---|---|
| `DoTA-DADA-Videos` | `dada_videos/` (and `dota_videos/` for `cross`) | DADA: `positive/<id>.mp4`, `negative/<id>.mp4`; DoTA: `<training\|testing>/<cls>/<id>.avi` |
| `DADA VideoMAE2 Feature No Ego` | the dataset root | `positive/<id>.npy`, `negative/<id>.npy` |
| `DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s` | `splits_dota/{split,train_split,test_split}.txt`, plus `obj_feat/`, `frames_stats/`, `toas/`, `obj_idx_to_labels.json` for Stage 2 | one clip per line, e.g. `1-001-video-neg-1.npz` |
| `cross` only: `vipooshanvip/dota-videomae2-feat-no-ego` | DoTA teacher | `positive/<id>.npy`, `negative/<id>.npy` |
| `cross` only: `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m` | DoTA metadata (`splits_dota/`, `toas/`, Stage-2 inputs) | as on the DoTA branch |

Also: GPU T4 ×1 or P100, Internet on (MoViNet port, `fvcore`), and a `GITHUB_TOKEN` secret if the repo is private. `KAGGLE_USERNAME` + `KAGGLE_KEY` secrets are needed to publish the export.

---

## A. Notebook `CONFIG` parameters (all paths are parameters)

```python
# ---- evaluation mode (section 1b) ---------------------------------------------
MODE      = "official"       # official | kfold | cross
FOLD      = 1                # kfold: 1..5, one fold per run
CROSS_DIR = "dada_to_dota"   # cross: only dada_to_dota is trained here (dota_to_dada: DoTA plan)

# ---- inputs (leave "" to auto-detect under /kaggle/input) ---------------------
DADA_VIDEO_ROOT   = ""   # .../dada_videos            (positive/ negative/)
DADA_TEACHER_ROOT = ""   # DADA VideoMAE2 Feature No Ego (positive/ negative/)
DADA_META_ROOT    = ""   # DADA metadata: obj_feat/ frames_stats/ toas/ splits_dota/
DOTA_VIDEO_ROOT   = ""   # cross only: .../dota_videos (training/ testing/ with positive/ negative/)
DOTA_TEACHER_ROOT = ""   # cross only: dota-videomae2-feat-no-ego (positive/ negative/)
DOTA_META_ROOT    = ""   # cross only: DoTA metadata with splits_dota/ toas/

# ---- outputs --------------------------------------------------------------------
STUDENT    = "movinet"       # movinet | mobilevitv3  (the only line that differs between the two plans)
RUN_TAG    = {"official": "official", "kfold": f"fold{FOLD}", "cross": CROSS_DIR}[MODE]
SFX        = "" if RUN_TAG == "official" else f"_{RUN_TAG}"
WORK       = "/kaggle/working"
REPO_DIR   = f"{WORK}/ImageNet"
STAGE      = f"{WORK}/stage_dada{SFX}"         # staged training/testing tree (section B)
OUT        = f"{WORK}/kd_{STUDENT}_dada{SFX}"
SPLITS_DIR = f"kd_splits_dada{SFX}"            # NOT kd_splits: Nexar's KD split stays untouched
FOLDS_DIR  = "kd_splits_dada/folds"            # kfold: DADA grouped folds, committed once
DOTA_FOLDS_DIR = "kd_splits_dota/folds"        # dada_to_dota Stage 2: the DoTA plan's committed folds
LINK_MODE  = "symlink"                         # symlink | copy

# ---- run ------------------------------------------------------------------------
SMOKE       = True           # True: 1 epoch on 64 clips; export and test still cover all clips
RESUME_FROM = ""             # e.g. "/kaggle/input/<prev-output>/<OUT folder>/<run>/last.pt"
RUN_NOKD    = True           # also export the no-KD control (section F)
```

After auto-detection, the notebook sets:
- `TOA_TRAIN = f"{DADA_META_ROOT}/toas"`, because the KD-val clips are always DADA;
- `TOA_TEST = f"{DOTA_META_ROOT}/toas"` in `dada_to_dota`, otherwise `TOA_TRAIN`.

- **Auto-detect:** an empty path is filled by globbing `/kaggle/input/**`, as in the DoTA notebook:
  - a `dada_videos/` folder (with `positive/`) and a `dota_videos/` folder (with `training/`);
  - a folder holding `positive/*.npy` of shape (50, 768), matched to the dataset by `dada`/`dota` in its path;
  - a metadata folder holding `splits_dota/` and `obj_feat/`, matched the same way.

  Point `DADA_VIDEO_ROOT` at `dada_videos/` and `DOTA_VIDEO_ROOT` at `dota_videos/`, never at the shared dataset root, or staging picks up the other dataset's clips.
- **Check the split folder name on Kaggle.** It was written once as `splitsP_dota`. Use whatever folder actually exists.
- **`split.txt`:** `kfold` and `cross` need DADA's `split.txt` (every clip, train ∪ test). If the metadata has none, write it from `train_split.txt` + `test_split.txt`, as `kd_dada_stage2_vagnet_kaggle.ipynb` does.

## B. Staging: turn the mode's lists into training/testing (`kd/dada/stage_dada.py`)

```bash
python kd/dada/stage_dada.py --video_root $DADA_VIDEO_ROOT --feat_root $DADA_TEACHER_ROOT \
       --train_split <list> --test_split <list> --out $STAGE --mode $LINK_MODE --strict \
       [--test_video_root .. --test_feat_root ..] [--group_rule dada]
```

| `MODE` | `--train_split` | `--test_split` | Roots | Extra |
|---|---|---|---|---|
| `official` | DADA `splits_dota/train_split.txt` | DADA `splits_dota/test_split.txt` | DADA | |
| `kfold` | `$FOLDS_DIR/fold_{k}_train.txt` | `$FOLDS_DIR/fold_{k}_test.txt` | DADA | `--group_rule dada` (planned flag, section F) |
| `dada_to_dota` | DADA `splits_dota/split.txt` | DoTA `splits_dota/split.txt` | train: DADA; test: `--test_video_root $DOTA_VIDEO_ROOT --test_feat_root $DOTA_TEACHER_ROOT` | |

What it does:

1. For every line in each split file it reads the clip id and the class:
   - id: `id = splitext(basename(line))`, so `1-001-video-neg-1.npz` becomes `1-001-video-neg-1`. Bare stems (the fold files) work the same way.
   - class: `negative` if `"neg"` is in the id, otherwise `positive`. This is the same rule as `dataset_dota.py`.
2. It finds the video (`.mp4` or `.avi`) and the `.npy` by id under the matching root: `<cls>/` first, then the other class folder, then anywhere under the root. So DADA's flat layout and DoTA's `training/`/`testing/` layout are handled the same way. Every such case is reported.
3. It links (or, with `--mode copy`, copies) each pair into:
   ```
   $STAGE/videos/<training|testing>/<positive|negative>/<id>.<mp4|avi>
   $STAGE/feats/<training|testing>/<positive|negative>/<id>.npy
   ```
4. It prints a report and writes `$STAGE/staging_report.csv` and `staging_summary.json`:
   - counts per split × class
   - ids with no video, no feature, or neither
   - ids listed in both split files. The script asserts this is **0**.
   - a check that every feature is `(50, 768)` and every video has 50 frames at 10 fps. `--no_frame_check` skips reading the videos.
   - kfold only: no source-video group on both sides.

Properties:
- **Idempotent:** re-running it checks the existing tree instead of rebuilding it.
- **`--strict`:** exits 1 if any listed clip could not be staged.
- **`--mode copy`:** the fallback if symlinks cause trouble when a Kaggle output is saved.
- **`--flatten <export_dir>`:** builds a flat `positive/`/`negative/` view of an export, for the CV scripts.

After staging, the student scripts get `MP4_ROOT = $STAGE/videos` and `FEAT_ROOT = $STAGE/feats`. Their `split_of`/`cls_of` rules read `training/`/`testing/` and `positive/`/`negative/` straight from these paths. `training/` holds the student's clips and `testing/` holds the held-out eval clips. The MoViNet `_norm_stem` rule strips a trailing `-neg`. It doesn't affect DADA ids (`...-neg-1`) or DoTA ids (`...-neg-2-0`), and both sides share the same id.

### KD split (`kd_train` / `kd_val`): same rule as Nexar, every mode

- **Same rule as contract §4:**
  - use only the staged `training/` clips (the mode's student clips)
  - split them 90/10, stratified by positive/negative
  - shuffle the sorted lists with `random.Random(42)`
- **Not the DoTA grouped split.** DADA ids have no 11-character YouTube prefix, so the DoTA `--split_mode grouped` assertion (`stem[11] == "_"`) fails. kd_val only selects the checkpoint, so a stratified split is enough.
- **Same code:**
  - MoViNet: `prepare.py --split_mode class` (`make_kd_split` in [kd/movinet/data.py](../../../kd/movinet/data.py))
  - MobileViTv3: `train.py --split_mode class_pn`, the same rule in MoViNet's class order
- **Saved to `SPLITS_DIR`** (`kd_splits_dada` for `official`, `kd_splits_dada_<RUN_TAG>` otherwise), never `kd_splits/`. The code refuses to overwrite a split that differs.
- `kd_val` selects the checkpoint: `best.pt` is the epoch with the best KD-val cosine.
- `teacher_stats.npz` is computed on `kd_train` only.
- **The staged `testing/` clips** are never used for training or model selection. They are used only for the Stage-1 test (section E) and Stage 2 (section F).
- Both students must end up with **identical** `SPLITS_DIR/*.txt` files for each `RUN_TAG`. Whoever runs first commits them, and the other person's run checks against them, as on Nexar.

## C. Clip format: same as Nexar

DADA and DoTA clips are **10 fps, 5 s, so 50 frames**, and the teacher features are **(50, 768)**, exactly as for Nexar. Both students' code therefore works unchanged:
- `N_FRAMES = 50`
- the `(50, 768)` asserts in `export.py` and `train.py`
- no `--n_frames` or `--allow_stride` is needed

The staging report and `pair_clips` still assert 50 frames and (50, 768) for every clip. A clip that fails is listed and dropped. It is never padded silently.

## D. Teacher pre-check (DADA-specific)

The feature dataset is called "**No Ego**", and the split dataset's name says "EgoBlackBox". The teacher may have seen frames with the ego vehicle masked out, while the mp4s here are the original frames.

- Re-run the teacher on 3 staged training clips:
  - MoViNet: `kd/movinet/teacher_check.py`
  - MobileViTv3: `kd/mobilevitv3/precheck_teacher.py`
- Compare the cosines **with the Nexar result**, not with an absolute bar. On Nexar the check already failed against base VideoMAEv2, because the stored features come from a fine-tuned teacher (MobileViTv3 README, finding 9). So a low value here is not a DADA-specific problem by itself.
- If you find the teacher frames were ego-masked, add an `EGO_MASK` parameter (a box or a mask file). Apply it in decoding so the student sees the same pixels as the teacher, and record it in the results.
- In `dada_to_dota` the DoTA teacher is "No Ego" too, so the convention is the same on both sides.

## E. Stage-1 test on ALL eval clips (required, before Stage 2)

This is its own step in the plan and the notebook. It runs after training and export, and **before** any Stage-2 work.

1. **Export:**
   - Run the frozen `best.pt` (eval mode, fp32 output) on **every** staged clip, training and testing.
   - Output: `<EXPORT>/<training|testing>/<cls>/<id>.npy`.
   - Then count the exported files per split. The counts must equal what staging found (`staging_summary.json`). The step lists any missing clips and fails if there are any.
2. **Test metrics:** use the existing cell [kd/movinet/stage1_test_metrics_cell.py](../../../kd/movinet/stage1_test_metrics_cell.py) (the DoTA-branch version). It only reads exported files. Set its path variables in `STAGE1_PATHS`:
   ```python
   FEAT_ROOT    = f"{STAGE}/feats"
   STUDENT_ROOT = EXPORT
   STATS        = <this run's teacher_stats.npz>
   SPLITS_DIR   = f"{REPO_DIR}/{SPLITS_DIR}"
   TOA_DIR      = TOA_TEST          # pre/post-accident cosine of the testing positives
   ```
   It reports four rows: **kd_val**, **testing (all)**, **testing positive** and **testing negative**. Each row has:
   - number of clips
   - mean cosine, and its std over clips
   - MSE, normalised and raw
   - previous-frame cosine, for the teacher and for the student
   - cosine by frame (f0, f1–4, f5–14, f15–29, f30–49)
   - with `TOA_DIR`, the cosine before and from the accident frame

   What "testing" means per mode:
   - `official`: the DADA test split
   - `kfold`: the fold-k test clips
   - `dada_to_dota`: all DoTA clips, which is a domain-transfer number. In this mode the kd_val clips are DADA and have no toa in `TOA_TEST`, so kd_val's pre/post cosine is empty. Take it from the training log (`train.py --toa_dir $TOA_TRAIN`).

   Both DADA plans run this **same cell, unchanged**, each on its own export and stats, so both students are tested in exactly the same way.
3. **Outputs:**
   - `$OUT/stage1_test_metrics.npz`, the cosine-by-frame curves
   - the printed table
   - `$OUT/stage1_test_cos_by_frame.png`, kd_val vs test

   Copy the **testing (all)** numbers into the `RUN_TAG` row of `RESULTS_DADA.md`. Stage 2 starts only after it is recorded.
4. **Sanity rule:** if the test cosine is more than about 0.05 below the kd_val cosine, record it as a gap before moving on. In `dada_to_dota` a gap is expected; report it as the cost of moving to a new domain.
5. **Stage-2 input check:** `stage2_dota.py --prepare_only --feat_root <EXPORT> --meta_root <the Stage-2 metadata>`. This uses the DADA metadata, or the DoTA metadata in `dada_to_dota`. It checks that every clip of the Stage-2 lists has object features, frame stats, a toa (positives) and a (50, 768) feature.

## F. Stage 2 per mode, no-KD control and report

**Rule (contract §8):** the student, no-KD and teacher runs differ **only** in `--feat_root`. Keep the seed, `--num_epochs 20` and the metadata the same. Stage 2 needs the repo's pinned torch 2.0, so it runs in its own notebook (`notebooks/kd_dota_stage2_modes_kaggle.ipynb` on the DoTA branch). The KD notebook prints the commands for its `RUN_TAG`.

| `RUN_TAG` | Student / no-KD runs | Teacher baseline |
|---|---|---|
| `official` | `stage2_dota.py --meta_root $DADA_META_ROOT --feat_root <export> --out_dir <out>/<row>_official --mode fixed --num_epochs 20` | the same, with `--feat_root $DADA_TEACHER_ROOT`, once |
| `fold{k}` | `stage2_dota.py --meta_root $DADA_META_ROOT --feat_root <export k> --out_dir <out>/<row>/fold{k} --mode fold --fold k --folds_dir kd_splits_dada/folds --group_rule dada --num_epochs 20`. After fold 5: `--aggregate <out>/<row>` | `--mode fold` k = 1..5 on `$DADA_TEACHER_ROOT`, once |
| `dada_to_dota` | for k in 1..5: `stage2_dota.py --meta_root $DOTA_META_ROOT --feat_root <export> --out_dir <out>/<row>_dada_to_dota/fold{k} --mode fold --fold k --folds_dir kd_splits_dota/folds --num_epochs 20`, then `--aggregate` | the DoTA plan's kfold teacher runs (same folds), reused |

`stage2_dota.py` reads `--feat_root` as a flat `<cls>/<id>.npy` set or an export tree, so the export needs no flattening. Clips of the other split that are in the export are ignored.

### kfold workflow (fold k)

1. Fold k is one Kaggle session: staging, KD, export and Stage-1 test with `FOLD = k`, then its Stage-2 run.
2. Student k only ever sees fold-k train clips (90/10 `kd_train`/`kd_val` taken from them). Its fold-k test clips are new to both student k and VAGNet.
3. VAGNet on fold k trains on in-sample student features and tests on out-of-sample ones. That is the deployment case: a trained student applied to new videos.
4. After the 5 folds, `--aggregate` gives the mean ± std of best AP and mTTA.

### DADA fold rule (planned code change, shared files)

The DoTA branch's `kd/dota_stage2/folds.py` groups by `stem[:11]` (YouTube id) and asserts it, so it cannot build DADA folds. The change adds a grouping rule and keeps the DoTA behaviour as the default:

- `group_rule = "dota"` (default): `stem[:11]`, unchanged. The DoTA folds stay byte-identical (same SHA-256).
- `group_rule = "dada"`: `stem.split("-video")[0] + "-video"`, the group of `cross_validate_dada.py`.
- It goes in `make_folds_grouped`, `fold_report` and `folds_for_meta`, plus a `--group_rule` flag on `stage2_dota.py` (`--write_folds`, `--mode fold`) and on `stage_dada.py` (generalises `--group11`).
- Write the folds once: `stage2_dota.py --meta_root $DADA_META_ROOT --write_folds kd_splits_dada/folds --group_rule dada`. Commit them and post the SHA-256. Every later run regenerates them and raises if they differ.
- These are shared files (DoTA contract §12). Agree the change with person B, and copy it byte-identical to every branch that uses them.

### No-KD control (what KD adds)

The no-KD student is the same model with the Kinetics-pretrained backbone and a seeded random head, without distillation. It is mapped to the teacher's scale with the same `teacher_stats.npz`.
- MoViNet: `kd/movinet/no-KD-script.py`, with these settings:
  - `PAIRS = $OUT/pairs.csv`, `STATS` = this run's `teacher_stats.npz`
  - `VARIANT/POOL/INPUT_NORM` equal to the KD run
  - `ONLY = {"testing"}` in `dada_to_dota`, otherwise `{"training", "testing"}`
- MobileViTv3: the same control (ImageNet backbone, seeded random head, same stats). Write it in `kd/mobilevitv3/` if it doesn't exist yet.
- Run it through the **same** Stage-2 command as the KD export. Each mode then has three rows, teacher / KD / no-KD, under one protocol. The KD effect is KD − no-KD, and the share of the gap closed is (KD − no-KD) / (teacher − no-KD).

### Report

Fill `RESULTS_DADA.md` with the contract §9 columns plus the KD-test cosine and MSE (section E):
- **Rows, one per `RUN_TAG`:** `official`, `fold1..5`, `dada_to_dota`. Each block has teacher, KD and no-KD rows.
- **Summary row:** the mean ± std over the 5 folds.
- **Stage-2 numbers:** best AP, mTTA at the best epoch, and mean AP over the 20 epochs. kfold and `dada_to_dota` report the per-fold values and their mean ± std.
- Params, GFLOPs per frame and FPS: the same model as Nexar, so copy those numbers.
- **Comparability note:** the DoTA plan's `dota_to_dada` used `cross_validate_dada.py`, with its own `GroupKFold` folds. Those folds are not the committed DADA folds, so compare those numbers only within that block.

---

## 3. Files

**Copy from `gayashan/kd-movinet-dota`** (contract §2: copy shared code, don't import it across branches). Then add the planned fold-rule change from section F:

```bash
git checkout gayashan/kd-movinet-dota -- kd/dada/stage_dada.py kd/dota_stage2/folds.py kd/dota_stage2/stage2_dota.py \
    kd/movinet/data.py kd/movinet/prepare.py kd/movinet/train.py kd/movinet/export.py \
    kd/movinet/stage1_test_metrics_cell.py kd/movinet/no-KD-script.py
```

| File | New/changed | Content |
|---|---|---|
| `kd/dada/stage_dada.py` | **copied**, then `--group_rule` | Section B: lists → staged tree, report, `--test_video_root`/`--test_feat_root`, `--flatten`. |
| `kd/dota_stage2/folds.py`, `stage2_dota.py` | **copied**, then `group_rule` / `--group_rule` | Section F: Stage-2 runner (`fixed`, `fold`, `--write_folds`, `--aggregate`, `--prepare_only`). |
| `kd/movinet/data.py`, `prepare.py`, `train.py`, `export.py`, `stage1_test_metrics_cell.py` | **copied** | `--split_mode`, `--toa_dir`, normalised MSE per bucket, `TOA_DIR` and the kd_val skip in the Stage-1 cell. Nexar defaults unchanged. |
| `kd/movinet/no-KD-script.py` | **copied** | Section F, no-KD control. |
| `notebooks/kd_movinet_dada_kaggle.ipynb` | **new** | Adapted from `kd_dota_movinet_kaggle.ipynb`: the CONFIG cell is section A; the cells for auto-detect + path check, folds (kfold), staging (B), pairing / KD split, tests, training, export, Stage-1 test (E), Stage-2 input check, no-KD, publish and the Stage-2 commands (F). |
| `kd_splits_dada/kd_train.txt`, `kd_val.txt`; `kd_splits_dada_<RUN_TAG>/` | **new** (committed after each first run) | The KD split per mode and fold. |
| `kd_splits_dada/folds/fold_{k}_{train,test}.txt` | **new** (committed once) | DADA grouped folds (kfold). |
| `kd_splits_dota/folds/` | **copied** once the DoTA plan has committed them | Needed by `dada_to_dota` Stage 2. |
| `kd/movinet/RESULTS_DADA.md` | **new** | Section F report. |
| `kd/movinet/model.py`, `losses.py`, `teacher_check.py`, `tests_causal.py`, `profile_speed.py` | unchanged | |

## 4. Steps (notebook order, the same for every mode)

| # | Step | Command / cell | Check |
|---|---|---|---|
| 0 | Clone + install | Same as the DoTA notebook, cell 1 (MoViNet port, `fvcore`) | `kd/movinet/train.py`, `kd/dada/stage_dada.py`, `kd/dota_stage2/folds.py` exist on the branch |
| 1 | Config + auto-detect | Section A | `paths.json` printed; every path exists; DADA `split.txt` present (`kfold`/`cross`) |
| 2 | Folds (kfold only) | `stage2_dota.py --meta_root $DADA_META_ROOT --write_folds kd_splits_dada/folds --group_rule dada` | Written once and committed; later runs match |
| 3 | **Stage** | Section B, with the mode's row | Counts per split × class; 0 missing; 0 overlap; all (50,768) and 50 frames |
| 4 | Model sanity | DoTA notebook cell 5, on one clip from `$STAGE/videos/training` | Top-5 classes look like driving; keep `INPUT_NORM = "unit"` unless `kinetics` clearly wins |
| 5 | Pairing, KD split, stats | `python kd/movinet/prepare.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --out_dir $OUT --splits_dir $SPLITS_DIR --split_mode class` | `paired` = staged count; split ≈ 90/10 per class |
| 6 | Teacher pre-check (D) | `python kd/movinet/teacher_check.py --pairs $OUT/pairs.csv --n 3` (once) | Compare with the Nexar result; ego mask? |
| 7 | Tests | `tests_causal.py --variant a0`; then `--overfit --pairs $OUT/pairs.csv --stats $OUT/teacher_stats.npz --splits_dir $SPLITS_DIR --cache_dir $CACHE` | `ALL PASSED`; overfit cos > 0.95 |
| 8 | Train (Stage 1) | `python kd/movinet/train.py --pairs $OUT/pairs.csv --stats $OUT/teacher_stats.npz --splits_dir $SPLITS_DIR --out_dir $OUT/a0 --variant a0 --input_norm unit --batch 4 --lam 1.0 --epochs 30 --cache_dir $CACHE --toa_dir $TOA_TRAIN [--resume ...]` | `metrics.csv`, `best.pt`, `last.pt`; val cos rises |
| 9 | Export | `python kd/movinet/export.py --ckpt $OUT/a0/best.pt --pairs $OUT/pairs.csv --out $OUT/feat_a0 --cache_dir $CACHE` | 5 reloaded files match; exported count = staged count per split |
| 10 | **Stage-1 test (E)** | `stage1_test_metrics_cell.py` with the section E paths | Table + plot saved; `RUN_TAG` row in `RESULTS_DADA.md` |
| 11 | Stage-2 input check (E.5) | `stage2_dota.py --prepare_only --feat_root $OUT/feat_a0 --meta_root <DADA, or DoTA in dada_to_dota> --mode <fixed \| fold>` | Every Stage-2 clip has all inputs |
| 12 | No-KD control (F) | `no-KD-script.py` with this run's `pairs.csv`, `teacher_stats.npz` and `ONLY` | Files = selected clips; no-KD cosine printed |
| 13 | Publish | `$OUT/feat_a0` → `dada-student-feat-movinet-a0[-<run-tag>]`; no-KD → `dada-movinet-nokd-control`, `dada-fold<k>-movinet-nokd-control` or `dada-to-dota-movinet-nokd-control` (Kaggle slugs use `-`) | Dataset pages exist |
| 14 | Profile | `python kd/movinet/profile_speed.py --ckpt $OUT/a0/best.pt` (optional) | Same model as Nexar: copy those numbers |
| 15 | Stage 2 (F) | Separate notebook, the command for this `RUN_TAG` | Teacher, KD and no-KD under the same protocol |

**Training settings:** the same as Nexar, so all modes and datasets stay comparable.
- `VARIANT=a0`, input 172² squash, `INPUT_NORM=unit`
- AdamW: head lr 1e-3, backbone lr 1e-4
- 1 frozen epoch, then full fine-tune, 30 epochs in total
- batch 4, AMP
- frame cache `CACHE = f"/kaggle/tmp/movinet_frames_dada{SFX}"`, about 4.4 MB per clip at 172². In `dada_to_dota` the cache holds all DADA and all DoTA clips; check free space first (the DoTA notebook's cache cell does this).

DADA settings are not tuned separately, so the comparison with Nexar and DoTA stays fair.

**Running the protocol:**
1. **Smoke run** (`SMOKE = True`) for the chosen mode: training uses 1 epoch on 64 clips, and the export and test still cover all clips. Check that every step runs.
2. Commit `SPLITS_DIR/*.txt` (and `kd_splits_dada/folds/` before the first kfold run), downloaded from `$OUT`.
3. **Real run:** set `SMOKE = False`, then *Save Version → Save & Run All*.
4. If the 12 h limit is hit, attach that version's output as an input, set `RESUME_FROM`, and re-run.

**Suggested order and cost** (one run = staging + Stage 1 + export + test, a few hours on a T4):
1. `official`: 1 run.
2. `cross` / `dada_to_dota`: 1 run. Stage 2 needs the DoTA folds and the DoTA kfold teacher runs from the DoTA plan.
3. `kfold`: 5 runs, if 5-fold DADA numbers are needed.

## 5. Done when

- [ ] Staging report for each mode run: every listed clip is found, there is no train/test overlap, and every clip is 50 frames and (50,768). kfold: no source-video group on both sides.
- [ ] `SPLITS_DIR/*.txt` is committed for each `RUN_TAG` and identical to Plan B's copy.
- [ ] The teacher pre-check is recorded, with the ego-mask question answered.
- [ ] The causality and stream tests pass, and the overfit test reaches > 0.95.
- [ ] `best.pt` is trained for each `RUN_TAG`, with its KD-val cosine reported.
- [ ] **The Stage-1 test on all eval clips is done, and its row and cosine-by-frame plot are in `RESULTS_DADA.md`, before Stage 2.**
- [ ] The export (and the no-KD export) is published, and the Stage-2 input check passes on it.
- [ ] Stage 2 ran with the teacher and the no-KD student under the same protocol.
- [ ] kfold only: the `group_rule` change is merged and reviewed by person B; `kd_splits_dada/folds/` is committed with its SHA; all 5 folds are run; the mean ± std row is filled.
- [ ] cross only: `dada_to_dota` is done, with `kd_splits_dota/folds/` identical to the DoTA plan's copy.
- [ ] Code and notebook are pushed to `gayashan/kd-dada-movinet`. The only edits are in:
  - `kd/movinet/`, `kd/dada/`, `kd/dota_stage2/` (the shared files agreed in the DoTA contract §12)
  - `kd_splits_dada*/`, `kd_splits_dota/folds/`
  - `notebooks/kd_movinet_dada_kaggle.ipynb`, `docs/kd/dada/`

## 6. Risks and what to do

| Risk | Mitigation |
|---|---|
| Split ids don't match the file names (extension, class folder) | Staging lists every miss and searches the other class folder; `--strict` stops the run |
| Staging picks up the other dataset's clips | Point `DADA_VIDEO_ROOT` at `dada_videos/` and `DOTA_VIDEO_ROOT` at `dota_videos/`; staging reports duplicate ids |
| DADA `split.txt` is missing | Write it from `train_split.txt` + `test_split.txt` (section A) |
| Symlinks break when the Kaggle output is saved | `LINK_MODE = "copy"` |
| The teacher saw ego-masked frames ("No Ego") but the student sees raw frames | Section D pre-check; `EGO_MASK` parameter if confirmed |
| Overwriting the Nexar `kd_splits/` | `SPLITS_DIR = kd_splits_dada[_<RUN_TAG>]`; `make_kd_split` refuses to overwrite a different split |
| Student folds differ from VAGNet folds | Both read the committed folds; `--write_folds` regenerates them and raises on any difference |
| The `group_rule` change alters the DoTA folds | Default `dota` keeps the code path unchanged; check the DoTA fold SHA-256 before and after |
| The DoTA folds are not committed yet | `dada_to_dota` Stage 2 waits for them; KD, export and the Stage-1 test can run first |
| Shared files drift between branches | Copy them byte-identical; compare with `git diff gayashan/kd-movinet-dota -- kd/dada kd/dota_stage2` |
| Lower scores in `cross` mode | Expected (domain transfer); report it as such and don't tune on DoTA |
| Cost of kfold (5 trainings) | Run `official` and `cross` first; kfold only if 5-fold numbers are needed |
| `/kaggle/working` 20 GB limit (frame cache + staged copies) | Symlink staging; cache under `/kaggle/tmp`; the cache cell falls back to decoding when space is short |
| Test cosine much lower than kd_val | Report it as a gap (section E.4); don't tune on the test split |
| Kaggle 12 h limit | `last.pt` every epoch and `RESUME_FROM` |
