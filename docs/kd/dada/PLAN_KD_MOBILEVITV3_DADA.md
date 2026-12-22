# Plan B (DADA): distilling VideoMAE-V2 into MobileViTv3 on the DADA dataset

**Branch:** `kd/mobilevitv3-dada` (new, from `origin/kd/mobilevitv3`) · **Code:** `kd/mobilevitv3/` (unchanged) + `kd/dada/stage_dada.py` (byte-identical copy) · **Notebook:** `notebooks/kd_mobilevitv3_dada_kaggle.ipynb` (new) · **Kaggle output:** `/kaggle/working/kd_mobilevitv3_dada/`

This plan repeats the Nexar MobileViTv3 run on **DADA**. The Nexar plan is [PLAN_KD_MOBILEVITV3.md](../PLAN_KD_MOBILEVITV3.md), and the runbook is `kd/mobilevitv3/README.md` on branch `kd/mobilevitv3`. The rules in [KD_SHARED_CONTRACT.md](../KD_SHARED_CONTRACT.md) still apply. Its sister plan is [PLAN_KD_MOVINET_DADA.md](PLAN_KD_MOVINET_DADA.md). Sections A–F below are **word-for-word the same in both plans**, except for the `STUDENT` line. Change them in both or in neither.

## 1. Goal

Train a causal MobileViTv3-S student (arch v2: temporal shift + LSTM) **from scratch** on DADA. "From scratch" means the ImageNet MobileViTv3 checkpoint with a new temporal head, not the Nexar `best.pt`. The student reads the 50 raw frames of a DADA clip and outputs a **(50, 768)** matrix that matches the stored VideoMAE-V2 teacher features. Then:

1. Test the trained model on **all DADA test clips** (Stage-1 test).
2. Only after that, run the optional Stage 2 (VAGNet on the student features).

What's different from Nexar:
- **The data is laid out differently.** DADA is flat (`positive/`, `negative/`), and the train/test split comes from text files. A staging step rebuilds the `training/` and `testing/` tree that the existing code expects.
- **The code is the same.** Every `kd/mobilevitv3/*.py` script runs unchanged; only the paths you pass in change.

## 2. Inputs and parameters

Attach four Kaggle inputs:

| Dataset | What is used | Layout |
|---|---|---|
| `DoTA-DADA-Videos` | `dada_videos/` | `positive/<id>.mp4`, `negative/<id>.mp4` |
| `DADA VideoMAE2 Feature No Ego` | the dataset root | `positive/<id>.npy`, `negative/<id>.npy` |
| `DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s` | `splits_dota/train_split.txt`, `splits_dota/test_split.txt` | one clip per line, e.g. `1-001-video-neg-1.npz` |
| MobileViTv3 release checkpoint (the same private dataset used for Nexar) | `mobilevitv3_S_e300_7930/checkpoint_ema_best.pt` | → parameter `BACKBONE_CKPT` |

Also: GPU T4 ×1 or P100, Internet on, and a `GITHUB_TOKEN` secret if the repo is private.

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
# ---- inputs (leave "" to auto-detect under /kaggle/input) -------------------
VIDEO_ROOT  = "/kaggle/input/<dota-dada-videos>/DoTA-DADA-Videos/dada_videos"   # has positive/ negative/
FEAT_ROOT   = "/kaggle/input/<dada-videomae2-feature-no-ego>"                  # has positive/ negative/
TRAIN_SPLIT = "/kaggle/input/<dada-sfast-...>/splits_dota/train_split.txt"
TEST_SPLIT  = "/kaggle/input/<dada-sfast-...>/splits_dota/test_split.txt"

# ---- outputs ------------------------------------------------------------------
WORK       = "/kaggle/working"
STAGE      = f"{WORK}/dada_staged"          # staged training/testing tree (section B)
STUDENT    = "mobilevitv3"                  # movinet | mobilevitv3  (the only line that differs between the two plans)
OUT        = f"{WORK}/kd_{STUDENT}_dada"
SPLITS_DIR = "kd_splits_dada"               # NOT kd_splits: Nexar's KD split stays untouched
LINK_MODE  = "symlink"                      # symlink | copy

# ---- run ----------------------------------------------------------------------
SMOKE       = True                          # True: 1 epoch on 64 clips; False: real run
RESUME_FROM = ""                            # e.g. "/kaggle/input/<prev-output>/<OUT folder>/<run>/last.pt"
```

- **Auto-detect:** if a path is left empty, the notebook globs `/kaggle/input/**` for `train_split.txt`, `test_split.txt`, a `dada_videos/` folder, and a folder holding `positive/*.npy`. This is the same idea as cell 2 of the Nexar notebook.
- **Check the split folder name on Kaggle.** It was written once as `splitsP_dota`. Use whatever folder actually exists.

## B. Staging: split the flat DADA data into training/testing (`kd/dada/stage_dada.py`)

```bash
python kd/dada/stage_dada.py --video_root $VIDEO_ROOT --feat_root $FEAT_ROOT \
       --train_split $TRAIN_SPLIT --test_split $TEST_SPLIT --out $STAGE --mode symlink
```

What it does:

1. For every line in each split file it reads the clip id and the class:
   - id: `id = splitext(basename(line))`, so `1-001-video-neg-1.npz` becomes `1-001-video-neg-1`.
   - class: `negative` if `"neg"` is in the id, otherwise `positive`. This is the same rule as `dataset_dota.py`.
2. It finds `<VIDEO_ROOT>/<cls>/<id>.mp4` and `<FEAT_ROOT>/<cls>/<id>.npy`. If a file isn't there, it looks in the other class folder and reports the mismatch.
3. It links (or, with `--mode copy`, copies) each pair into:
   ```
   $STAGE/videos/<training|testing>/<positive|negative>/<id>.mp4
   $STAGE/feats/<training|testing>/<positive|negative>/<id>.npy
   ```
4. It prints a report and writes it to `$STAGE/staging_report.csv`:
   - counts per split × class
   - ids with no video, no feature, or neither
   - ids listed in both split files. The script asserts this is **0**.
   - a check that every feature is `(50, 768)` and every video has 50 frames at 10 fps. `--no_frame_check` skips reading the videos.

Properties:
- **Idempotent:** re-running it checks the existing tree instead of rebuilding it.
- **`--mode copy`:** the fallback if symlinks cause trouble when a Kaggle output is saved.
- **`--flatten <export_dir>`:** builds a flat `positive/`/`negative/` view of an export, used in section F.

After staging, the existing scripts get `MP4_ROOT = $STAGE/videos` and `FEAT_ROOT = $STAGE/feats`. Their `split_of`/`cls_of` rules read `training/`/`testing/` and `positive/`/`negative/` straight from these paths. The MoViNet `_norm_stem` rule strips a trailing `-neg`, but it doesn't affect DADA ids, because `...-neg-1` doesn't end in `-neg` and both sides share the same id.

### KD split (`kd_train` / `kd_val`): same rule as Nexar, DADA's own clip lists

- **Same rule as contract §4:**
  - use only the DADA `training` clips (those listed in `train_split.txt`)
  - split them 90/10, stratified by positive/negative
  - shuffle the sorted lists with `random.Random(42)`
- **Same code:** `make_kd_split` in [kd/movinet/data.py](../../../kd/movinet/data.py) (MoViNet), `write_or_check_split` (MobileViTv3).
- **Saved to `kd_splits_dada/`**, not `kd_splits/`. This keeps the Nexar split files untouched. The code would also refuse to overwrite them, because the regenerated lists differ.
- `kd_val` selects the checkpoint: `best.pt` is the epoch with the best KD-val cosine.
- `teacher_stats.npz` is computed on DADA `kd_train` only.
- **DADA `testing` clips** (those listed in `test_split.txt`) are never used for training or model selection. They are used only for the Stage-1 test (section E) and Stage 2 (section F).
- Both students must end up with **identical** `kd_splits_dada/*.txt` files. Whoever runs first commits them, and the other person's run checks against them, as on Nexar.

## C. Clip format: same as Nexar

DADA clips are **10 fps, 5 s, so 50 frames**, and the teacher features are **(50, 768)**, exactly as for Nexar. Both students' code therefore works unchanged:
- `N_FRAMES = 50`
- the `(50, 768)` asserts in `export.py` and `train.py`
- no `--n_frames` or `--allow_stride` is needed

The staging report and `pair_clips` still assert 50 frames and (50, 768) for every clip. A clip that fails is listed and dropped from the split. It is never padded silently.

## D. Teacher pre-check (DADA-specific)

The feature dataset is called "**No Ego**", and the split dataset's name says "EgoBlackBox". The teacher may have seen frames with the ego vehicle masked out, while the mp4s here are the original frames.

- Re-run the teacher on 3 staged training clips:
  - MoViNet: `kd/movinet/teacher_check.py`
  - MobileViTv3: `kd/mobilevitv3/precheck_teacher.py`
- Compare the cosines **with the Nexar result**, not with an absolute bar. On Nexar the check already failed against base VideoMAEv2 because the stored features come from a fine-tuned teacher (MobileViTv3 README, finding 9). So a low value here is not a DADA-specific problem by itself.
- If you find the teacher frames were ego-masked, add an `EGO_MASK` parameter (a box or a mask file). Apply it in decoding so the student sees the same pixels as the teacher, and record it in the results.

## E. Stage-1 test on ALL DADA test clips (required, before Stage 2)

This is its own step in the plan and the notebook. It runs after training and export, and **before** any Stage-2 work.

1. **Export:**
   - Run the frozen `best.pt` (eval mode, fp32 output) on **every** staged clip, training and testing.
   - Output: `<EXPORT>/<training|testing>/<cls>/<id>.npy`.
   - Then count the exported `testing/*` files. The count must equal the number of `test_split.txt` clips that staging found. The step lists any missing clips and fails if there are any.
2. **Test metrics:** use the existing cell [kd/movinet/stage1_test_metrics_cell.py](../../../kd/movinet/stage1_test_metrics_cell.py). It only reads exported files. Set its four path variables as parameters:
   ```python
   FEAT_ROOT    = f"{STAGE}/feats"
   STUDENT_ROOT = EXPORT
   STATS        = f"{OUT}/teacher_stats.npz"
   SPLITS_DIR   = f"{REPO_DIR}/{SPLITS_DIR}"
   ```
   It reports four rows: **kd_val**, **testing (all)**, **testing positive** and **testing negative**. Each row has:
   - number of clips
   - mean cosine, and its std over clips
   - MSE, normalised and raw
   - previous-frame cosine, for the teacher and for the student
   - cosine by frame (f0, f1–4, f5–14, f15–29, f30–49)

   Both DADA plans run this **same cell, unchanged**, each on its own export and stats, so both students are tested in exactly the same way.
3. **Outputs:**
   - `$OUT/stage1_test_metrics.npz`, the cosine-by-frame curves
   - the printed table
   - `$OUT/stage1_test_cos_by_frame.png`, kd_val vs test

   Copy the **testing (all)** numbers into the KD-test columns of `RESULTS_DADA.md`. This is the main Stage-1 result on DADA. Stage 2 starts only after it is recorded.
4. **Sanity rule:** if the test cosine is clearly below the kd_val cosine (more than about 0.05 lower), record it in the results as a train/test domain gap before moving on.

## F. Stage 2 and report

- **Stage 2 (optional):**
  - The export tree `<EXPORT>/<training|testing>/<cls>/<id>.npy` is the layout that `dataset_dota.py` expects for `--img_dataset_path`.
  - Run the teacher's DADA VAGNet command with **only** `--img_dataset_path` changed (contract §8). Keep the seed, epochs, horizon and head the same.
  - If the teacher run used the flat layout, `stage_dada.py --flatten <EXPORT>` makes a flat `positive/`/`negative/` view to point at instead.
- **Report:** fill a DADA row group with the same columns as contract §9 in `RESULTS_DADA.md`:
  - KD-val cosine and MSE
  - **KD-test cosine and MSE (section E)**
  - Stage-2 metrics
  - params, GFLOPs per frame, FPS

---

## 3. Files

| File | New/changed | Content |
|---|---|---|
| `kd/dada/stage_dada.py` | **new** (byte-identical copy from `gayashan/kd-dada-movinet`) | Section B. Contract §2 says copy shared code, don't import it across branches. |
| `notebooks/kd_mobilevitv3_dada_kaggle.ipynb` | **new** | A copy of `kd_mobilevitv3_kaggle.ipynb`. The CONFIG cell is section A plus the extra lines in §2. The data cell becomes the staging cell. A Stage-1 test cell (section E) is added after export. |
| `kd_splits_dada/kd_train.txt`, `kd_val.txt` | **checked, not regenerated**, if Plan A committed them first | The DADA KD split; it must be identical. |
| `kd/mobilevitv3/RESULTS_DADA.md` | **new** | The DADA report rows and plots. |
| `kd/mobilevitv3/*.py` | unchanged | `sanity_check.py`, `precheck_teacher.py`, `tests_causal.py`, `cache_feats.py`, `train.py`, `export.py`, `diagnose_teacher.py`, `profile_student.py` |

The Stage-1 test cell is [kd/movinet/stage1_test_metrics_cell.py](../../../kd/movinet/stage1_test_metrics_cell.py). Paste it into the notebook as-is; it has no MoViNet imports. That way both students are measured with identical definitions.

## 4. Steps (notebook order)

| # | Step | Command / cell | Check |
|---|---|---|---|
| 0 | Clone + install | Same as the Nexar MobileViTv3 notebook, with `STUDENT_BRANCH` | `kd/mobilevitv3/train.py` and `kd/dada/stage_dada.py` exist on the branch |
| 1 | **Stage DADA** | `python kd/dada/stage_dada.py --video_root $VIDEO_ROOT --feat_root $FEAT_ROOT --train_split $TRAIN_SPLIT --test_split $TEST_SPLIT --out $STAGE --mode $LINK_MODE` | Counts per split × class; 0 missing; 0 overlap; all (50,768) and 50 frames |
| 2 | Backbone sanity | `python kd/mobilevitv3/sanity_check.py --ckpt $BACKBONE_CKPT --variant S --mp4 <one staged training mp4>` | BGR wins; sensible classes on DADA frames |
| 3 | Teacher pre-check (D) | `python kd/mobilevitv3/precheck_teacher.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --n 3 --out $OUT/precheck.json` | Compare with the Nexar result; ego mask? |
| 4 | Tests | `python kd/mobilevitv3/tests_causal.py --backbone_ckpt $BACKBONE_CKPT --variant S --arch v2 --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir kd_splits_dada` | Causality + stream pass; overfit cos > 0.95. The split must exist first: run step 5 in smoke mode or copy Plan A's `kd_splits_dada` |
| 5 | (Optional) feature cache | `python kd/mobilevitv3/cache_feats.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir kd_splits_dada --backbone_ckpt $BACKBONE_CKPT --variant S --out $OUT/feat_cache` | Only if `USE_FEAT_CACHE`; then `train.py --feat_cache` / `--init_head` as on Nexar |
| 6 | Train (Stage 1) | `python kd/mobilevitv3/train.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir kd_splits_dada --variant S --arch v2 --backbone_ckpt $BACKBONE_CKPT --batch 2 --accum 4 --grad_ckpt $GRAD_CKPT --epochs 30 --out_dir $OUT/run_S --cache_dir $CACHE [--resume ...]` | Pairing report, split written or checked, `teacher_stats.npz`, `best.pt`/`last.pt`; val cos rises |
| 7 | Export | `python kd/mobilevitv3/export.py --ckpt $OUT/run_S/best.pt --mp4_root $STAGE/videos --feat_root $STAGE/feats --out $OUT/feat_S --splits training testing --cache_dir $CACHE` | 5 reloaded files match; testing count = test_split count |
| 8 | **Stage-1 test, all test clips (E)** | `stage1_test_metrics_cell.py`, with `STATS = $OUT/run_S/teacher_stats.npz` (where `train.py` writes it) | Table + plot saved; numbers into `RESULTS_DADA.md` |
| 9 | Diagnose | `python kd/mobilevitv3/diagnose_teacher.py --feat_root $STAGE/feats --split_dir kd_splits_dada --student_root $OUT/feat_S --out $OUT/diagnose.json` | Static-vs-dynamic reference cosines on DADA |
| 10 | Profile | `python kd/mobilevitv3/profile_student.py --ckpt $OUT/run_S/best.pt` | Params, GFLOPs/frame, FPS |
| 11 | Stage 2 (optional) | Section F | Only after step 8 is recorded |

**Training settings:** the same as the Nexar v2 run.
- `--variant S --arch v2`, 256² squash, RGB in and BGR internally
- phases 3 / 5 / 22 epochs (`--phase1_epochs 3 --phase2a_epochs 5`, 30 in total)
- lr: head 1e-3, late 1e-4, all 5e-5
- batch 2 × accum 4, AMP, EMA 0.998
- frame cache `CACHE = f"{WORK}/frame_cache_dada"`, which is about 9.8 MB per clip at 256²

DADA settings are not tuned separately, so the comparison with Nexar stays fair.

**Note on `teacher_stats.npz`:** on this side, `train.py` computes it inside `--out_dir` (`$OUT/run_S/teacher_stats.npz`). Point section E's `STATS` at that file.

**Smoke run vs real run:**
1. **Smoke run** (`SMOKE = True`): steps 6–8 use `--epochs 2 --max_train_clips 64 --max_val_clips 16`, and the export and test still cover all clips. Check that every step runs.
2. If Plan A hasn't done so yet, commit `kd_splits_dada/*.txt`. Otherwise `train.py` checks that your split is identical.
3. **Real run:** set `SMOKE = False`, then *Save Version → Save & Run All*. `--time_limit_h 11.3` stops training cleanly before Kaggle's 12 h limit.
4. Resume with `RESUME_FROM` if needed.

**Publish:** after the real run, publish `$OUT/feat_S` as the Kaggle dataset `dada-student-feat-mobilevitv3-s`.

## 5. Done when

- [ ] Staging report: every split clip is found, there is no train/test overlap, and every clip is 50 frames and (50,768).
- [ ] `kd_splits_dada/*.txt` is identical to Plan A's copy.
- [ ] The backbone sanity check passes (BGR wins), and the teacher pre-check is recorded with the ego-mask question answered.
- [ ] The causality and stream tests pass, and the overfit test reaches > 0.95.
- [ ] `best.pt` is trained, with its KD-val cosine reported.
- [ ] **The Stage-1 test on all DADA test clips is done: the table and cosine-by-frame plot are in `RESULTS_DADA.md`.**
- [ ] The export is published as `dada-student-feat-mobilevitv3-s`.
- [ ] (Optional) Stage 2 is run with the teacher's exact flags.
- [ ] Code and notebook are pushed to `kd/mobilevitv3-dada`. The only edits are in `kd/dada/`, `kd_splits_dada/`, `notebooks/kd_mobilevitv3_dada_kaggle.ipynb`, `kd/mobilevitv3/RESULTS_DADA.md` and `docs/kd/dada/`.

## 6. Risks and what to do

| Risk | Mitigation |
|---|---|
| Split ids don't match the file names (extension, class folder) | Staging lists every miss and checks the other class folder; fix the matching rule before training |
| Symlinks break when the Kaggle output is saved | `LINK_MODE = "copy"` |
| The teacher saw ego-masked frames ("No Ego") but the student sees raw frames | Section D pre-check; `EGO_MASK` parameter if confirmed |
| Overwriting the Nexar `kd_splits/` | `--split_dir kd_splits_dada` on every script; `write_or_check_split` refuses a different split |
| `stage_dada.py` differs between the two branches | Copy it byte-identical; compare with `git diff gayashan/kd-dada-movinet -- kd/dada/stage_dada.py` |
| GPU memory with 100 images of 256² once the backbone is unfrozen | `GRAD_CKPT = 1`, or `BATCH, ACCUM = 1, 8` |
| `/kaggle/working` 20 GB limit (the 256² frame cache is about 9.8 MB per clip) | Symlink staging; cache only what fits; delete the cache before *Save Version* |
| Test cosine much lower than kd_val | Report it as a domain gap (section E.4); don't tune on the test split |
| Kaggle 12 h limit | `--time_limit_h 11.3`, `last.pt`, `RESUME_FROM` |
