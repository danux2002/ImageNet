# Plan B (DoTA + DADA): distilling VideoMAE-V2 into MobileViTv3, three evaluation modes

**Branch:** `kd/mobilevitv3-dada` (new, from `origin/kd/mobilevitv3`) · **Code:** `kd/mobilevitv3/` (unchanged) + `kd/dotadada/stage.py` (byte-identical copy) + the `cross_validate_{dada,dota}.py` flags · **Notebook:** `notebooks/kd_mobilevitv3_dota_dada_kaggle.ipynb` (new) · **Kaggle output:** `/kaggle/working/kd_mobilevitv3_<RUN_TAG>/`

This plan repeats the Nexar MobileViTv3 run on **DoTA and DADA**. The Nexar plan is [PLAN_KD_MOBILEVITV3.md](../PLAN_KD_MOBILEVITV3.md), and the runbook is `kd/mobilevitv3/README.md` on branch `kd/mobilevitv3`. The rules in [KD_SHARED_CONTRACT.md](../KD_SHARED_CONTRACT.md) still apply. Its sister plan is [PLAN_KD_MOVINET_DOTA_DADA.md](PLAN_KD_MOVINET_DOTA_DADA.md). Sections A–G are **word-for-word the same in both plans**, except for the `STUDENT` line. Change them in both or in neither.

## 1. Goal and why there are three modes

Train a causal MobileViTv3-S student (arch v2: temporal shift + LSTM) **from scratch** (ImageNet MobileViTv3 checkpoint with a new temporal head, not the Nexar `best.pt`). The student outputs the **(50, 768)** VideoMAE-V2 teacher features for a 50-frame clip. Then:

1. Test it on every held-out clip (Stage-1 test).
2. Run VAGNet on its features (Stage 2), compared with the teacher.

**Why three modes:** VAGNet is evaluated on DoTA and DADA with **5-fold cross-validation**. A student trained once on the official train split would have seen clips that later fall into a CV test fold. That is data leakage. The notebook therefore supports three protocols, chosen by one parameter:

| `MODE` | Student trained on (Stage 1) | Stage-1 test on | Stage 2 (VAGNet) | Leakage-free under CV? |
|---|---|---|---|---|
| `official` | `train_split.txt` of `DATASET` | `test_split.txt` of `DATASET` | `train_dota.py` on the official split | Yes, for the official split; not comparable to 5-fold numbers |
| `kfold` (`FOLD` = 1..5, one run each) | fold-k train clips of `DATASET` | fold-k test clips | `cross_validate_<DATASET>.py --only_fold k`, with student-k features | Yes |
| `cross` (supervisor's suggestion) | **all** clips (`split.txt`) of `DATASET` | **all** clips of the other dataset | `cross_validate_<OTHER>.py`, all 5 folds | Yes: the student never sees the other dataset |

Facts this plan relies on:
- Both datasets are 10 fps, 5 s, 50 frames, with (50, 768) teacher features.
- Both teacher feature sets are "No Ego".
- No video is shared between DoTA and DADA.
- `split.txt` lists every clip (train ∪ test) of its dataset.

## 2. Inputs (attach in Kaggle; all paths are set in CONFIG at run time)

| Dataset | Kaggle input (as currently named) | Layout |
|---|---|---|
| DADA videos | `DoTA-DADA-Videos/dada_videos` | `{positive,negative}/<id>.mp4` (flat) |
| DADA teacher features | `DADA VideoMAE2 Feature No Ego` | `{positive,negative}/<id>.npy` |
| DADA splits | `DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s/splits_dota` | `split.txt`, `train_split.txt`, `test_split.txt` |
| DoTA videos | `DoTA-DADA-Videos` (the training/testing part) | `<training\|testing>/{positive,negative}/<id>.mp4` |
| DoTA teacher features | `DoTA VideoMAE2 Feature No Ego` | `{positive,negative}/<id>.npy` |
| DoTA splits | `Dota SFast 32F - V3 - EgoBlackBox - Ego 0- Yolo12m/splits-dota` | `split.txt`, `train_split.txt`, `test_split(s).txt` |
| MobileViTv3 weights | the private release-checkpoint dataset used for Nexar | `mobilevitv3_S_e300_7930/checkpoint_ema_best.pt` → `BACKBONE_CKPT` |

- Split-file lines look like `1-001-video-neg-1.npz` and `1-001-video.npz`.
- Stage 2 also needs the object features, toas and object mapping used by the teacher's VAGNet runs. These are probably in the SFast datasets; reuse the teacher run's flags.
- Settings: GPU T4 ×1 or P100, Internet on, and a `GITHUB_TOKEN` secret if the repo is private.

Extra CONFIG lines, specific to this plan, that go below section A:

```python
STUDENT_BRANCH = "kd/mobilevitv3-dada"
BACKBONE_CKPT  = "/kaggle/input/<mobilevitv3-weights>/..."     # release dir or checkpoint_ema_best.pt
VARIANT, ARCH  = "S", "v2"
BATCH, ACCUM   = 2, 4
GRAD_CKPT      = 0                                             # 1 if CUDA OOM once the backbone is unfrozen
USE_FEAT_CACHE = False                                         # phase-1 speed-up (cache_feats.py)
RUN_DIR        = f"{OUT}/run_S"                                # train.py output; teacher_stats.npz is written here
```

---

## A. CONFIG

```python
STUDENT = "mobilevitv3"        # movinet | mobilevitv3   (the only line that differs between the two plans)
DATASET = "dada"               # dada | dota  -> the dataset the student is TRAINED on
MODE    = "official"           # official | kfold | cross
FOLD    = 1                    # kfold only: 1..5 (one Kaggle run per fold)
N_FOLDS = 5
INPUTS = {                     # set when attaching inputs; "" -> auto-detect under /kaggle/input
    "dada": dict(video_root="", feat_root="", split_dir=""),   # split_dir holds split / train_split / test_split .txt
    "dota": dict(video_root="", feat_root="", split_dir=""),
}
SPLIT_FILES = dict(all="split.txt", train="train_split.txt", test="test_split.txt")   # override per dataset if named differently
OTHER   = {"dada": "dota", "dota": "dada"}[DATASET]
RUN_TAG = {"official": f"{DATASET}_official",
           "kfold":    f"{DATASET}_fold{FOLD}",
           "cross":    f"{DATASET}_to_{OTHER}"}[MODE]
WORK       = "/kaggle/working"
STAGE      = f"{WORK}/stage_{RUN_TAG}"              # staged training/testing tree (section B)
OUT        = f"{WORK}/kd_{STUDENT}_{RUN_TAG}"
EXPORT     = f"{OUT}/feat"                          # student features, training/testing tree
EXPORT_FLAT = f"{OUT}/feat_flat"                    # flat positive/negative view (kfold, cross)
SPLITS_DIR = f"kd_splits_{RUN_TAG}"                 # never kd_splits (Nexar)
LINK_MODE  = "symlink"                              # symlink | copy
SMOKE       = True                                  # True: 1 epoch on 64 clips; export and test still cover all clips
RESUME_FROM = ""                                    # e.g. "/kaggle/input/<prev-output>/<OUT folder>/<run>/last.pt"
STAGE2_ONLY = False                                 # kfold: run Stage 2 for all folds from 5 attached exports
```

**Auto-detect and confirm:** the first cell prints the top of every `/kaggle/input/*` tree. It then fills any empty path:

| Path | How it is found |
|---|---|
| `split_dir` | a folder holding `split.txt`; DoTA vs DADA is told apart by `dota`/`dada` in the dataset name, ignoring case |
| DADA `video_root` | a folder called `dada_videos` |
| DoTA `video_root` | a folder holding `training/` and `testing/` with mp4s inside |
| `feat_root` | a folder holding `positive/*.npy`, matched to the dataset by name |

The cell prints the final paths and asserts that each one exists. If a guess is wrong, overwrite it in `INPUTS` and re-run the cell.

## B. List building and staging: `kd/dotadada/stage.py` (new; one script for all modes)

```bash
python kd/dotadada/stage.py --mode $MODE --dataset $DATASET --fold $FOLD --n_folds 5 \
  --dada_video_root .. --dada_feat_root .. --dada_split_dir .. \
  --dota_video_root .. --dota_feat_root .. --dota_split_dir .. \
  --out $STAGE --link symlink [--split_files split.txt train_split.txt test_split.txt]
```

1. **Lists.** Each split line gives the clip id and class:
   - id: `id = splitext(basename(line))`
   - class: `negative` if `"neg"` is in the id, otherwise `positive` (the rule in `dataset_dota.py`)

   | Mode | Student clips | Eval clips |
   |---|---|---|
   | `official` | `train_split` of `DATASET` | `test_split` of `DATASET` |
   | `kfold` | fold-k train clips of `DATASET` | fold-k test clips of `DATASET` |
   | `cross` | all of `DATASET`'s `split.txt` | all of `OTHER`'s `split.txt` |

   In `kfold` mode the 5 folds are built from `DATASET`'s `split.txt`, in file order, with the **same rule as that dataset's CV script**:
   - **DADA** (`cross_validate_dada.py`): `GroupKFold(5)`. The group is `basename.replace(".npz","").split('-video')[0] + '-video'`, so every variant of one video stays in one fold.
   - **DoTA** (`cross_validate_dota.py`): `KFold(5, shuffle=True, random_state=42)`.

   All 5 folds are written to `$STAGE/folds/fold_k_{train,test}.txt` as filenames, the same format as the CV script's `splt_idx/`.
2. **Find each file by id anywhere under its root.** This is a recursive index, so DADA's flat layout and DoTA's `training/` and `testing/` layout are handled the same way. Ids must be unique under each root (asserted).
3. **Link** (or copy, with `--link copy`):
   - student clips → `$STAGE/{videos,feats}/training/<cls>/<id>.{mp4,npy}`
   - eval clips → `$STAGE/{videos,feats}/testing/<cls>/<id>.{mp4,npy}`
4. **Report.** It prints the report and writes it to `$STAGE/staging_report.csv`. The run fails if any check fails:
   - counts per split × class
   - no missing videos or features
   - student ∩ eval = ∅
   - every feature is (50, 768) and every video has 50 frames at 10 fps (`--no_frame_check` skips reading the videos)
   - in `kfold` mode, no `-video` group appears in both train and test
5. **Extra flags:**
   - `--flatten <export_dir> <dst>` builds a flat `{positive,negative}/<id>.npy` symlink view of an export, for the CV loader (section F).
   - `--check_folds <splt_idx_dir>` compares its folds with the folds a CV script wrote. DoTA's script writes indices, which are mapped to `split.txt` lines first.

The script is idempotent: re-running it checks the existing tree. Use `--link copy` if symlinks cause trouble when a Kaggle output is saved.

After staging, the existing student code runs **unchanged**, with `MP4_ROOT = $STAGE/videos` and `FEAT_ROOT = $STAGE/feats`. `training/` holds the student's clips and `testing/` holds the held-out eval clips. The student code's `split_of`/`cls_of` rules read both straight from the paths.

## C. KD split (all modes)

- **Same rule as Nexar (contract §4):** split the staged `training/` clips 90/10 into `kd_train`/`kd_val`, stratified by positive/negative, shuffled with `random.Random(42)`.
- **Saved to `SPLITS_DIR`** (`kd_splits_<RUN_TAG>`), so each mode and fold has its own split and Nexar's `kd_splits/` stays untouched.
- **Roles:**
  - `kd_val` selects the checkpoint (`best.pt` = best KD-val cosine).
  - `teacher_stats.npz` is computed on `kd_train` only.
  - The eval clips (`testing/`) are never used for training or selection.
- **Same code:** `make_kd_split` in [kd/movinet/data.py](../../../kd/movinet/data.py) (MoViNet), `write_or_check_split` (MobileViTv3).
- Both students must use the **identical** `kd_splits_<RUN_TAG>`. Whoever runs first commits it, and the other person's run checks against it.

## D. Clip format and teacher pre-check

- DoTA and DADA clips are 10 fps, 5 s, 50 frames, with (50, 768) features, exactly as for Nexar. So `N_FRAMES = 50` and every `(50, 768)` assert in the student code stay unchanged.
- Both teacher feature sets are "No Ego", so the convention is the same across datasets (this matters in `cross` mode).
- **Teacher pre-check, once per dataset, on 3 clips:**
  - MoViNet: `kd/movinet/teacher_check.py`
  - MobileViTv3: `kd/mobilevitv3/precheck_teacher.py`
- Compare the cosine with the Nexar value, not with an absolute bar. On Nexar the stored features come from a fine-tuned teacher, so the check against base VideoMAEv2 already fails there.
- If the teacher frames turn out to be ego-masked, add an `EGO_MASK` parameter applied in decoding, and record it in the results.

## E. Stage-1 test on ALL eval clips (required, before Stage 2)

1. **Export:**
   - Run the frozen `best.pt` (eval mode, fp32) over every staged clip, to `$EXPORT/<training|testing>/<cls>/<id>.npy`.
   - The run fails unless the number of `testing/` files equals the number of eval clips that staging found. Any missing clip is listed.
2. **Test metrics:** run [kd/movinet/stage1_test_metrics_cell.py](../../../kd/movinet/stage1_test_metrics_cell.py) **unchanged** apart from its four path variables:
   ```python
   FEAT_ROOT    = f"{STAGE}/feats"
   STUDENT_ROOT = EXPORT
   STATS        = <this run's teacher_stats.npz>
   SPLITS_DIR   = f"{REPO_DIR}/{SPLITS_DIR}"
   ```
   It reports four rows: **kd_val**, **testing (all)**, **testing positive** and **testing negative**. Each row has:
   - number of clips
   - mean cosine, and its std over clips
   - MSE, normalised and raw
   - previous-frame cosine, for the teacher and for the student
   - cosine by frame (f0, f1–4, f5–14, f15–29, f30–49)

   What "testing" means per mode:
   - `official`: the test split
   - `kfold`: the fold-k test clips
   - `cross`: all clips of the other dataset, which is a domain-transfer number

   Both plans run the same cell, so both students are tested in exactly the same way.
3. **Outputs:**
   - `$OUT/stage1_test_metrics.npz`
   - `$OUT/stage1_test_cos_by_frame.png` (kd_val vs testing)
   - the `RUN_TAG` row in `RESULTS_DOTA_DADA.md`

   Stage 2 starts only after this row is filled.
4. **Sanity rule:** if the testing cosine is more than about 0.05 below the kd_val cosine, record it as a gap. In `cross` mode a gap is expected; report it as the cost of moving to a new domain.

## F. Stage 2 per mode

**Teacher baseline:** the same command with teacher features. Only `--img_dataset_path` changes between the teacher and student runs. Keep the seed, epochs, `--n_frames 50`, object features, toas and object mapping exactly as in the teacher run (contract §8).

| Mode | Student `--img_dataset_path` | Teacher baseline `--img_dataset_path` | Command |
|---|---|---|---|
| `official` | `$EXPORT` (training/testing tree) | `$STAGE/feats` (the same tree, linked to the teacher npys) | `train_dota.py --split_path <DATASET split_dir> ...` |
| `kfold` | `$EXPORT_FLAT` | `DATASET`'s teacher `feat_root` (flat) | `cross_validate_<DATASET>.py --only_fold $FOLD --result_json $OUT/stage2_fold$FOLD.json ...` |
| `cross` | `$EXPORT_FLAT` (the other dataset's clips) | `OTHER`'s teacher `feat_root` | `cross_validate_<OTHER>.py ...` (all 5 folds) |

The layouts differ because of the loaders:
- `train_dota.py` (the `Dataset` class) reads `img_dataset_path/<training|testing>/<cls>/<id>.npy`.
- The CV scripts (`CrossValDataset`) read a flat `img_dataset_path/<cls>/<id>.npy`.
- `stage.py --flatten $EXPORT $EXPORT_FLAT` builds the flat view.

### kfold Stage 2, step by step (fold k)

1. **Train student k** only on the fold-k train clips: 90% `kd_train` and 10% `kd_val`, taken from those clips.
2. **Export** student k's features for **every** clip of the dataset, both fold-k train and fold-k test. Build the flat view with `stage.py --flatten`.
3. **Run VAGNet:** `cross_validate_<DATASET>.py --only_fold k --img_dataset_path $EXPORT_FLAT --result_json $OUT/stage2_fold{k}.json`, with the other flags as in the teacher run.
   - The script rebuilds the same 5 folds from `split.txt`, with the same rule as `stage.py`.
   - It trains a new VAGNet on the fold-k train clips and evaluates it each epoch on the fold-k test clips, which student k has never seen.
   - It writes the best AP and its mTTA to the JSON.
4. **Check the folds:** `stage.py --check_folds splt_idx/` confirms that VAGNet used exactly the folds student k was trained on.

How it runs:
- **What VAGNet sees.** Its training clips have in-sample student features (student k was trained on them), and its test clips have out-of-sample features. That is the realistic case: the student is trained once, then applied to new videos.
- **Sessions.** Each fold is one Kaggle session (`FOLD = k`, steps 1–3), repeated for k = 1..5. Alternatively, set `STAGE2_ONLY = True`, attach the 5 fold exports as inputs, and one session loops k = 1..5, each with its own `--img_dataset_path`.
- **Combining folds.** An aggregation cell reads `stage2_fold{1..5}.json` and reports the mean ± std of AP and mTTA. That is the student's 5-fold result.
- **Teacher baseline.** Run the teacher **once**, with the normal script (all 5 folds, teacher features). It uses the same rule, so it gets the same folds. Compare teacher and student fold by fold.

### Small code change (specified here, implemented with the notebook)

Add two flags to `cross_validate_dada.py` and `cross_validate_dota.py`:
- `--only_fold k`:
  - default `0` means all folds, which is today's behaviour
  - when set, the training loop skips every other fold
  - the final averages divide by the number of folds actually run, which also fixes the hard-coded `/5`
- `--result_json <path>`: writes the per-fold best AP and mTTA to a JSON file.

The fold building itself is not changed. The change is backward compatible: without the flags, both scripts behave exactly as now.

## G. Report

Write `kd/<student>/RESULTS_DOTA_DADA.md`:
- **Columns:** the contract §9 table plus KD-test cosine and MSE (section E).
- **Rows, one per `RUN_TAG`:**
  - `dada_official`, `dota_official`
  - `dada_fold1..5`, `dota_fold1..5`
  - `dada_to_dota`, `dota_to_dada`
- **Summary rows:** the mean ± std over the 5 folds, for each dataset.
- **Teacher rows:** each block gets a teacher baseline row, run with the same protocol.

---

## 3. Files

| File | New/changed | Content |
|---|---|---|
| `kd/dotadada/stage.py` | **new** (byte-identical copy from `gayashan/kd-dada-movinet`) | Section B. Contract §2 says copy shared code, don't import it across branches. |
| `cross_validate_dada.py`, `cross_validate_dota.py` | **small change** (the same edit as in Plan A) | `--only_fold`, `--result_json`, correct fold average (section F). |
| `notebooks/kd_mobilevitv3_dota_dada_kaggle.ipynb` | **new** | A copy of `kd_mobilevitv3_kaggle.ipynb`. CONFIG is section A plus the extra lines in §2, the data cell becomes the auto-detect + staging cell, and it adds the Stage-1 test cell (E), the Stage-2 cell (F, chosen by `MODE`) and the fold aggregation cell. |
| `kd_splits_<RUN_TAG>/kd_train.txt`, `kd_val.txt` | **checked, not regenerated**, if Plan A committed them first | The KD split for each mode and fold; it must be identical. |
| `kd/mobilevitv3/RESULTS_DOTA_DADA.md` | **new** | Section G. |
| `kd/mobilevitv3/*.py` | unchanged | `sanity_check.py`, `precheck_teacher.py`, `tests_causal.py`, `cache_feats.py`, `train.py`, `export.py`, `diagnose_teacher.py`, `profile_student.py` |

The Stage-1 test cell is [kd/movinet/stage1_test_metrics_cell.py](../../../kd/movinet/stage1_test_metrics_cell.py). Paste it into the notebook as-is; it has no MoViNet imports. That way both students are measured with identical definitions.

## 4. Steps (notebook order, the same for every mode)

| # | Step | Command / cell | Check |
|---|---|---|---|
| 0 | Clone + install | Same as the Nexar MobileViTv3 notebook, with `STUDENT_BRANCH` | `kd/mobilevitv3/train.py` and `kd/dotadada/stage.py` exist on the branch |
| 1 | Auto-detect inputs | Section A cell | Paths printed and asserted; fix `INPUTS` if a guess is wrong |
| 2 | **Stage** | `python kd/dotadada/stage.py --mode $MODE --dataset $DATASET --fold $FOLD ... --out $STAGE --link $LINK_MODE` | Report passes (counts, 0 missing, 0 overlap, 50 frames, (50,768), groups) |
| 3 | Backbone sanity | `python kd/mobilevitv3/sanity_check.py --ckpt $BACKBONE_CKPT --variant S --mp4 <one staged training mp4>` | BGR wins; sensible classes |
| 4 | Teacher pre-check (D) | `python kd/mobilevitv3/precheck_teacher.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --n 3 --out $OUT/precheck.json` (once per dataset) | Compare with the Nexar result |
| 5 | Train (Stage 1) | `python kd/mobilevitv3/train.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLITS_DIR --variant S --arch v2 --backbone_ckpt $BACKBONE_CKPT --batch 2 --accum 4 --grad_ckpt $GRAD_CKPT --epochs 30 --out_dir $RUN_DIR --cache_dir $CACHE [--resume ...]` | Pairing report, split written or checked, `$RUN_DIR/teacher_stats.npz`, `best.pt`/`last.pt`; val cos rises |
| 6 | Tests | `python kd/mobilevitv3/tests_causal.py --backbone_ckpt $BACKBONE_CKPT --variant S --arch v2 --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLITS_DIR` | Causality + stream pass; overfit cos > 0.95. Run it after the smoke run of step 5 has written the split, or copy Plan A's `kd_splits_<RUN_TAG>` first |
| 7 | (Optional) feature cache | `python kd/mobilevitv3/cache_feats.py --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLITS_DIR --backbone_ckpt $BACKBONE_CKPT --variant S --out $OUT/feat_cache` | Only if `USE_FEAT_CACHE`; then `train.py --feat_cache` / `--init_head` as on Nexar |
| 8 | Export | `python kd/mobilevitv3/export.py --ckpt $RUN_DIR/best.pt --mp4_root $STAGE/videos --feat_root $STAGE/feats --out $EXPORT --splits training testing --cache_dir $CACHE` | 5 reloaded files match; `testing/` count = eval count |
| 9 | **Stage-1 test (E)** | `stage1_test_metrics_cell.py`, with `STATS = $RUN_DIR/teacher_stats.npz` | Table + plot; `RUN_TAG` row filled |
| 10 | Diagnose | `python kd/mobilevitv3/diagnose_teacher.py --feat_root $STAGE/feats --split_dir $SPLITS_DIR --student_root $EXPORT --out $OUT/diagnose.json` | Static-vs-dynamic reference cosines |
| 11 | Profile | `python kd/mobilevitv3/profile_student.py --ckpt $RUN_DIR/best.pt` | Once is enough (same model in every mode) |
| 12 | Stage 2 (F) | Command chosen by `MODE`; kfold adds the aggregation cell after fold 5 | Teacher baseline run with the same protocol |

**Training settings:** the same as the Nexar v2 run, so all modes and datasets stay comparable.
- `--variant S --arch v2`, 256² squash, RGB in and BGR internally
- phases 3 / 5 / 22 epochs (`--phase1_epochs 3 --phase2a_epochs 5`, 30 in total)
- lr: head 1e-3, late 1e-4, all 5e-5
- batch 2 × accum 4, AMP, EMA 0.998
- frame cache `CACHE = f"{WORK}/frame_cache_{DATASET}"`, about 9.8 MB per clip at 256²

**Note on `teacher_stats.npz`:** on this side, `train.py` computes it inside `--out_dir` (`$RUN_DIR/teacher_stats.npz`). Point section E's `STATS` at that file.

**Running the protocol:**
1. **Smoke run** (`SMOKE = True`): steps 5–9 use `--epochs 2 --max_train_clips 64 --max_val_clips 16`, while the export and test still cover all clips. Check that every step runs.
2. If Plan A hasn't committed `kd_splits_<RUN_TAG>/*.txt` yet, commit it. Otherwise `train.py` checks that your split is identical.
3. **Real run:** set `SMOKE = False`, then *Save Version → Save & Run All*. `--time_limit_h 11.3` stops training cleanly before the 12 h limit; resume with `RESUME_FROM`.
4. Publish `$EXPORT` as `<dataset>-student-feat-mobilevitv3-s-<RUN_TAG>` if Stage 2 runs in another session.

**Suggested order and cost** (one run = Stage 1 + export + test):
1. `cross`: `dada_to_dota` and `dota_to_dada`. 2 runs; this is the supervisor's suggestion.
2. `official`: 2 runs.
3. `kfold`: 5 runs per dataset, if numbers comparable to the paper's 5-fold results are needed.

## 5. Done when

- [ ] `stage.py` passes for each mode used, and its folds match the CV scripts' folds (`--check_folds`).
- [ ] The `kd_splits_<RUN_TAG>` files are identical to Plan A's copy.
- [ ] The backbone sanity check passes (BGR wins), and the teacher pre-check is recorded for DoTA and DADA.
- [ ] The causality and stream tests pass, and the overfit test reaches > 0.95.
- [ ] `best.pt` is trained, with its KD-val cosine reported, for each `RUN_TAG` run.
- [ ] **The Stage-1 test on all eval clips is done and its row is in `RESULTS_DOTA_DADA.md`, before Stage 2.**
- [ ] Stage 2 is done with the teacher baseline under the same protocol. For `kfold`, all 5 folds are aggregated.
- [ ] Code and notebook are pushed to `kd/mobilevitv3-dada`. The only edits are in `kd/dotadada/`, the two `cross_validate_*.py` flags, `kd_splits_*/`, the notebook, `kd/mobilevitv3/RESULTS_DOTA_DADA.md` and `docs/kd/dada/`.

## 6. Risks and what to do

| Risk | Mitigation |
|---|---|
| The kfold folds differ from the CV script's folds (different rule, `split.txt` order, or sklearn version) | `stage.py` copies each script's rule exactly; `--check_folds` against `splt_idx/` in the same environment |
| `stage.py` or the `cross_validate_*.py` flags differ between the two branches | Copy them byte-identical; compare with `git diff gayashan/kd-dada-movinet -- kd/dotadada cross_validate_dada.py cross_validate_dota.py` |
| A video id appears twice under one root (for example, the DoTA root also contains `dada_videos/`) | Point each `video_root` at the right folder; ids must be unique per root (asserted) |
| Symlinks break when the Kaggle output is saved | `LINK_MODE = "copy"` |
| Lower scores in `cross` mode | Expected; report it as domain transfer and don't tune on the other dataset |
| GPU memory with 100 images of 256² once the backbone is unfrozen | `GRAD_CKPT = 1`, or `BATCH, ACCUM = 1, 8` |
| Cost of 10 kfold runs per student | Run `cross` and `official` first; kfold only if needed |
| `/kaggle/working` 20 GB limit (the 256² cache is about 9.8 MB per clip) | Use symlinks for staging; cache only what fits; delete the cache before *Save Version* |
| Kaggle 12 h limit | `--time_limit_h 11.3`, `last.pt`, `RESUME_FROM` |
