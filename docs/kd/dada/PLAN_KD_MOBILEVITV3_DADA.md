# Plan B (DADA): distilling VideoMAE-V2 into MobileViTv3 on the DADA dataset

**Branch:** `kd/mobilevitv3-dada` · **Code:** `kd/mobilevitv3/` + `kd/dada/stage_dada.py` + `kd/dota_stage2/` (byte-identical copies from `gayashan/kd-movinet-dota`, §3) · **Notebook:** `notebooks/kd_mobilevitv3_dada_kaggle.ipynb` · **Kaggle output:** `/kaggle/working/kd_mobilevitv3_dada[_<RUN_TAG>]/`

This plan repeats the Nexar MobileViTv3 run on **DADA**, with the same three evaluation modes as the DoTA plans (`docs/kd/dota/PLAN_KD_DOTA_MOBILEVITV3.md` and `docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md` §12, on branch `gayashan/kd-movinet-dota`). The Nexar plan is [PLAN_KD_MOBILEVITV3.md](../PLAN_KD_MOBILEVITV3.md), and the runbook is `kd/mobilevitv3/README.md` on branch `kd/mobilevitv3`. The rules in [KD_SHARED_CONTRACT.md](../KD_SHARED_CONTRACT.md) still apply. Its sister plan is [PLAN_KD_MOVINET_DADA.md](PLAN_KD_MOVINET_DADA.md). Section 1b and sections A–F below are **word-for-word the same in both plans**, except for the `STUDENT` line. Change them in both or in neither.

## 1. Goal

Train a causal MobileViTv3-S student (arch v2: temporal shift + LSTM) **from scratch** on DADA. "From scratch" means the ImageNet MobileViTv3 checkpoint with a new temporal head, not the Nexar `best.pt`. The student reads the 50 raw frames of a clip and outputs a **(50, 768)** matrix that matches the stored VideoMAE-V2 teacher features. Then:

1. Test the trained model on **every held-out clip** of the chosen mode (Stage-1 test).
2. Only after that, run Stage 2 (VAGNet on the student features), with the teacher and the no-KD student under the same protocol.

What's different from Nexar:
- **The data is laid out differently.** DADA is flat (`positive/`, `negative/`), and the clip lists come from text files. A staging step rebuilds the `training/` and `testing/` tree that the existing code expects.
- **The student code is the same.** The `kd/mobilevitv3/*.py` scripts run with the DoTA branch's additions (`--split_mode`, `--toa_dir`); only the paths you pass in change.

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
| MobileViTv3 release checkpoint (the same private dataset used for Nexar) | `mobilevitv3_S_e300_7930/checkpoint_ema_best.pt` | → parameter `BACKBONE_CKPT` |

Also: GPU T4 ×1 or P100, Internet on, and a `GITHUB_TOKEN` secret if the repo is private. `KAGGLE_USERNAME` + `KAGGLE_KEY` secrets are needed to publish the export.

Extra CONFIG lines, specific to this plan, that go below section A:

```python
STUDENT_BRANCH = "kd/mobilevitv3-dada"
BACKBONE_CKPT  = "/kaggle/input/<mobilevitv3-weights>/..."     # release dir or checkpoint_ema_best.pt
VARIANT, ARCH  = "S", "v2"
BATCH, ACCUM   = 2, 4
GRAD_CKPT      = 0                                             # 1 if CUDA OOM once the backbone is unfrozen
USE_FEAT_CACHE = False                                         # phase-1 speed-up (cache_feats.py)
```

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
STUDENT    = "mobilevitv3"   # movinet | mobilevitv3  (the only line that differs between the two plans)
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

**Copy from `gayashan/kd-movinet-dota`** (contract §2: copy shared code, don't import it across branches). Then add the planned fold-rule change from section F, byte-identical to Plan A's:

```bash
git checkout gayashan/kd-movinet-dota -- kd/dada/stage_dada.py kd/dota_stage2/folds.py kd/dota_stage2/stage2_dota.py \
    kd/mobilevitv3/data.py kd/mobilevitv3/train.py kd/movinet/stage1_test_metrics_cell.py
```

| File | New/changed | Content |
|---|---|---|
| `kd/dada/stage_dada.py` | **copied**, then `--group_rule` | Section B. |
| `kd/dota_stage2/folds.py`, `stage2_dota.py` | **copied**, then `group_rule` / `--group_rule` | Section F: Stage-2 runner. |
| `kd/mobilevitv3/data.py`, `train.py` | **copied** | `--split_mode class_pn` (identical DADA split to Plan A) and `--toa_dir`. |
| `kd/movinet/stage1_test_metrics_cell.py` | **copied** | Section E. Paste it into the notebook as-is; it has no MoViNet imports, so both students are measured with identical definitions. |
| no-KD control for MobileViTv3 | **new** if missing | Section F: ImageNet backbone + seeded random head, same stats, same export layout. |
| `notebooks/kd_mobilevitv3_dada_kaggle.ipynb` | **updated** | The CONFIG cell is section A plus the extra lines in §2. It adds the folds, mode-staging, Stage-1 test, Stage-2 input check, no-KD and Stage-2 command cells. |
| `kd_splits_dada*/`, `kd_splits_dada/folds/` | **checked, not regenerated**, if Plan A committed them first | They must be identical. |
| `kd/mobilevitv3/RESULTS_DADA.md` | **new** | Section F report. |
| other `kd/mobilevitv3/*.py` | unchanged | `sanity_check.py`, `precheck_teacher.py`, `tests_causal.py`, `cache_feats.py`, `export.py`, `diagnose_teacher.py`, `profile_student.py` |

## 4. Steps (notebook order, the same for every mode)

| # | Step | Command / cell | Check |
|---|---|---|---|
| 0 | Clone + install | Same as the Nexar MobileViTv3 notebook, with `STUDENT_BRANCH` | `kd/mobilevitv3/train.py`, `kd/dada/stage_dada.py`, `kd/dota_stage2/folds.py` exist on the branch |
| 1 | Config + auto-detect | Section A | Every path exists; DADA `split.txt` present (`kfold`/`cross`) |
| 2 | Folds (kfold only) | Check Plan A's committed `kd_splits_dada/folds/` (`stage2_dota.py --write_folds kd_splits_dada/folds --group_rule dada` regenerates and compares) | Identical |
| 3 | **Stage** | Section B, with the mode's row | Counts per split × class; 0 missing; 0 overlap; all (50,768) and 50 frames |
| 4 | Backbone sanity | `python kd/mobilevitv3/sanity_check.py --ckpt $BACKBONE_CKPT --variant S --mp4 <one staged training clip>` | BGR wins; sensible classes |
| 5 | Teacher pre-check (D) | `python kd/mobilevitv3/precheck_teacher.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --n 3 --out $OUT/precheck.json` (once) | Compare with the Nexar result; ego mask? |
| 6 | Tests | `python kd/mobilevitv3/tests_causal.py --backbone_ckpt $BACKBONE_CKPT --variant S --arch v2 --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLITS_DIR` | Causality + stream pass; overfit cos > 0.95. The split must exist first: run step 8 in smoke mode or use Plan A's committed split |
| 7 | (Optional) feature cache | `python kd/mobilevitv3/cache_feats.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLITS_DIR --backbone_ckpt $BACKBONE_CKPT --variant S --out $OUT/feat_cache` | Only if `USE_FEAT_CACHE`; then `train.py --feat_cache` / `--init_head` as on Nexar |
| 8 | Train (Stage 1) | `python kd/mobilevitv3/train.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLITS_DIR --split_mode class_pn --toa_dir $TOA_TRAIN --variant S --arch v2 --backbone_ckpt $BACKBONE_CKPT --batch 2 --accum 4 --grad_ckpt $GRAD_CKPT --epochs 30 --out_dir $OUT/run_S --cache_dir $CACHE [--resume ...]` | Pairing report, split written or checked, `teacher_stats.npz`, `best.pt`/`last.pt`; val cos rises |
| 9 | Export | `python kd/mobilevitv3/export.py --ckpt $OUT/run_S/best.pt --mp4_root $STAGE/videos --feat_root $STAGE/feats --out $OUT/feat_S --splits training testing --cache_dir $CACHE` | 5 reloaded files match; exported count = staged count per split |
| 10 | **Stage-1 test (E)** | `stage1_test_metrics_cell.py`, with `STATS = $OUT/run_S/teacher_stats.npz` (where `train.py` writes it) | Table + plot saved; `RUN_TAG` row in `RESULTS_DADA.md` |
| 11 | Stage-2 input check (E.5) | `stage2_dota.py --prepare_only --feat_root $OUT/feat_S --meta_root <DADA, or DoTA in dada_to_dota> --mode <fixed \| fold>` | Every Stage-2 clip has all inputs |
| 12 | No-KD control (F) | The MobileViTv3 no-KD export, with this run's `teacher_stats.npz` and `ONLY` | Files = selected clips |
| 13 | Diagnose | `python kd/mobilevitv3/diagnose_teacher.py --feat_root $STAGE/feats --split_dir $SPLITS_DIR --student_root $OUT/feat_S --out $OUT/diagnose.json` | Static-vs-dynamic reference cosines |
| 14 | Profile | `python kd/mobilevitv3/profile_student.py --ckpt $OUT/run_S/best.pt` | Params, GFLOPs/frame, FPS |
| 15 | Stage 2 (F) | Separate notebook, the command for this `RUN_TAG` | Teacher, KD and no-KD under the same protocol |

**Training settings:** the same as the Nexar v2 run.
- `--variant S --arch v2`, 256² squash, RGB in and BGR internally
- phases 3 / 5 / 22 epochs (`--phase1_epochs 3 --phase2a_epochs 5`, 30 in total)
- lr: head 1e-3, late 1e-4, all 5e-5
- batch 2 × accum 4, AMP, EMA 0.998
- frame cache `CACHE = f"/kaggle/tmp/frame_cache_dada{SFX}"`, about 9.8 MB per clip at 256². In `dada_to_dota` it holds all DADA and all DoTA clips; check free space first.

DADA settings are not tuned separately, so the comparison with Nexar and DoTA stays fair.

**Note on `teacher_stats.npz`:** on this side, `train.py` computes it inside `--out_dir` (`$OUT/run_S/teacher_stats.npz`). Point section E's `STATS` and the no-KD control at that file.

**Smoke run vs real run:**
1. **Smoke run** (`SMOKE = True`): steps 8–10 use `--epochs 2 --max_train_clips 64 --max_val_clips 16`, and the export and test still cover all clips. Check that every step runs.
2. If Plan A hasn't done so yet, commit `SPLITS_DIR/*.txt`. Otherwise `train.py` checks that your split is identical.
3. **Real run:** set `SMOKE = False`, then *Save Version → Save & Run All*. `--time_limit_h 11.3` stops training cleanly before Kaggle's 12 h limit.
4. Resume with `RESUME_FROM` if needed.

**Publish:** after the real run, publish `$OUT/feat_S` as `dada-student-feat-mobilevitv3-s[-<run-tag>]` (Kaggle slugs use `-`).

**Suggested order:** `official` → `cross` (`dada_to_dota`) → `kfold`, as in Plan A.

## 5. Done when

- [ ] Staging report for each mode run: every listed clip is found, there is no train/test overlap, and every clip is 50 frames and (50,768). kfold: no source-video group on both sides.
- [ ] `SPLITS_DIR/*.txt` (and `kd_splits_dada/folds/`) is identical to Plan A's copy for each `RUN_TAG`.
- [ ] The backbone sanity check passes (BGR wins), and the teacher pre-check is recorded with the ego-mask question answered.
- [ ] The causality and stream tests pass, and the overfit test reaches > 0.95.
- [ ] `best.pt` is trained for each `RUN_TAG`, with its KD-val cosine reported.
- [ ] **The Stage-1 test on all eval clips is done, and its row and cosine-by-frame plot are in `RESULTS_DADA.md`, before Stage 2.**
- [ ] The export (and the no-KD export) is published, and the Stage-2 input check passes on it.
- [ ] Stage 2 ran with the teacher and the no-KD student under the same protocol. kfold: all 5 folds aggregated.
- [ ] Code and notebook are pushed to `kd/mobilevitv3-dada`. The only edits are in:
  - `kd/mobilevitv3/`, `kd/dada/`, `kd/dota_stage2/` (the shared files, byte-identical to Plan A)
  - `kd_splits_dada*/`, `notebooks/kd_mobilevitv3_dada_kaggle.ipynb`, `docs/kd/dada/`

## 6. Risks and what to do

| Risk | Mitigation |
|---|---|
| Split ids don't match the file names (extension, class folder) | Staging lists every miss and searches the other class folder; `--strict` stops the run |
| Staging picks up the other dataset's clips | Point `DADA_VIDEO_ROOT` at `dada_videos/` and `DOTA_VIDEO_ROOT` at `dota_videos/` |
| Symlinks break when the Kaggle output is saved | `LINK_MODE = "copy"` |
| The teacher saw ego-masked frames ("No Ego") but the student sees raw frames | Section D pre-check; `EGO_MASK` parameter if confirmed |
| Overwriting the Nexar `kd_splits/` | `--split_dir $SPLITS_DIR` on every script; `write_or_check_split` refuses a different split |
| KD split differs from Plan A's | `--split_mode class_pn` (MoViNet class order); `train.py` checks the committed files |
| Shared files differ between branches | Copy them byte-identical; compare with `git diff gayashan/kd-dada-movinet -- kd/dada kd/dota_stage2` |
| GPU memory with 100 images of 256² once the backbone is unfrozen | `GRAD_CKPT = 1`, or `BATCH, ACCUM = 1, 8` |
| `/kaggle/working` 20 GB limit (the 256² frame cache is about 9.8 MB per clip) | Symlink staging; cache under `/kaggle/tmp`, only what fits; delete the cache before *Save Version* |
| Lower scores in `cross` mode | Expected (domain transfer); report it as such and don't tune on DoTA |
| Test cosine much lower than kd_val | Report it as a gap (section E.4); don't tune on the test split |
| Kaggle 12 h limit | `--time_limit_h 11.3`, `last.pt`, `RESUME_FROM` |
