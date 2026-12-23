# Guide: running MoViNet KD on DoTA (all evaluation modes)

This is the step-by-step "how to run it" companion to [PLAN_KD_DOTA_MOVINET.md](PLAN_KD_DOTA_MOVINET.md) (what and why) and [KD_SHARED_CONTRACT_DOTA.md](KD_SHARED_CONTRACT_DOTA.md) (shared rules, §12 = modes).

Two Kaggle notebooks do all the work:

| Notebook | Does | Environment |
|---|---|---|
| [`notebooks/kd_dota_movinet_kaggle.ipynb`](../../../notebooks/kd_dota_movinet_kaggle.ipynb) | Stage 1: staging, KD split, training, export, Stage-1 test, publish | Kaggle's current torch + GPU |
| [`notebooks/kd_dota_stage2_modes_kaggle.ipynb`](../../../notebooks/kd_dota_stage2_modes_kaggle.ipynb) | Stage 2: VAGNet AP / mTTA for teacher and student | pinned torch 2.0 (`requirements.txt`) + GPU |

Never run Stage 2 in the KD notebook: VAGNet fails on newer torch ("Need attn_mask if specifying the is_causal hint").

---

## 1. Pick a mode

| `MODE` | `RUN_TAG` | Student trained on | Stage-1 test on | Stage 2 | Kaggle sessions |
|---|---|---|---|---|---|
| `official` | `official` | DoTA `train_split.txt` | DoTA `test_split.txt` | `--mode fixed` | 1 KD + 1 Stage 2 |
| `kfold` | `fold1` … `fold5` | grouped fold-k train | fold-k test | `--mode fold --fold k`, then `--aggregate` | 5 KD + 5 Stage 2 (+ teacher folds) |
| `cross` + `CROSS_DIR="dota_to_dada"` | `dota_to_dada` | all DoTA | all DADA | `cross_validate_dada.py` on DADA | 1 KD + 1 Stage 2 |
| `cross` + `CROSS_DIR="dada_to_dota"` | `dada_to_dota` | (the DADA-trained MoViNet, not trained here) | all DoTA | `--mode fold`, k = 1..5 on DoTA | 1 export + Stage 2 |

Recommended order: **official → cross → kfold** (kfold is five full trainings).

---

## 2. One-time setup

### 2.1 Push the code
Kaggle clones GitHub, not your laptop. Both notebooks clone `BRANCH = "gayashan/kd-movinet-dota"` from `danux2002/ImageNet`.

```bash
git add kd/ notebooks/kd_dota_movinet_kaggle.ipynb notebooks/kd_dota_stage2_modes_kaggle.ipynb docs/kd/dota/
git commit -m "MoViNet DoTA: modes, grouped folds, Stage-1 test"
git push -u origin gayashan/kd-movinet-dota
```

The shared files (`kd/dota_stage2/folds.py`, `kd/dota_stage2/stage2_dota.py`, `kd/dada/stage_dada.py`) changed: get person B's OK first (contract §11, question 7).

### 2.2 Kaggle secrets (Add-ons → Secrets), only if needed
- `GITHUB_TOKEN`: if the repo is private.
- `KAGGLE_USERNAME`, `KAGGLE_KEY`: to publish the export as a dataset automatically.

### 2.3 Grouped folds (only before the first `kfold` or `dada_to_dota` run)
Run the KD notebook once with `MODE = "kfold"`, `FOLD = 1`. Section 3 writes `kd_splits_dota/folds/fold_{1..5}_{train,test}.txt` and copies them to the output (`kd_dota_movinet_fold1/kd_splits_dota/folds/`). Then:

1. Download the folder from the Output tab.
2. Put it at `kd_splits_dota/folds/` in the repo, commit, push.
3. Post the printed SHA-256 of the five test files in contract §11 (question 6).

From then on every run regenerates the folds and stops if they differ from the committed files.

---

## 3. Stage 1: the KD notebook

### 3.1 Create the Kaggle session
- **Add Input:**
  - `uom180668d/dota-dada-videos`
  - `vipooshanvip/dota-videomae2-feat-no-ego`
  - `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m`
  - `cross` only: the DADA VideoMAE-V2 features and the DADA metadata (with `splits_dota/`)
  - `dada_to_dota` only: the output of the DADA MoViNet run (its `best.pt`)
  - resuming: this notebook's own earlier output
- **Settings:** Accelerator GPU (T4 or P100), Internet **on**.

### 3.2 Set the config cell (section 0)

| Variable | Set to |
|---|---|
| `MODE`, `FOLD`, `CROSS_DIR` | the mode from §1 |
| `DOTA_*`, `DADA_*` paths | leave `""` (auto-detected). Set by hand only if a cell says "found N candidates". `DOTA_VIDEO_ROOT` must be the `dota_videos/` folder and `DADA_VIDEO_ROOT` the `dada_videos/` folder |
| `DADA_CKPT` | `dada_to_dota` only: path to the DADA run's `best.pt` (auto-found if the path contains `dada` and `movinet`) |
| `INPUT_NORM` | the value that won the Nexar top-5 sanity check |
| `SMOKE` | `True` for the first run, then `False` |
| `RESUME_FROM` | `""`, or the `last.pt` of an earlier session of the **same** `RUN_TAG` |
| `PUBLISH` | `True` to upload the export (skipped while `SMOKE`) |

Everything else (epochs 30, batch 4, λ 1, A0) is the Nexar recipe; leave it.

Output names come from the config: `OUT_ROOT = /kaggle/working/kd_dota_movinet_<RUN_TAG>`, KD split in `kd_splits_dota` (official) or `kd_splits_dota_<RUN_TAG>`.

### 3.3 Smoke run
`SMOKE = True` → *Run All*. Takes minutes (1 epoch on 64 clips). Every cell must finish. Fix anything that fails before the real run.

### 3.4 Real run
`SMOKE = False` → *Save Version → Save & Run All (Commit)*. What to check in each section:

| Section | What to look for |
|---|---|
| 1 Clone | the right commit in `git log`; GPU name printed |
| 2 Inputs | `paths.json` correct; video / teacher counts non-zero; split files found |
| 3 Folds | kfold / dada_to_dota: "matches" (or files written on the very first run) |
| 4 Staging | **0 problems**, staged counts = listed counts; kfold: "0 on both sides". `--strict` stops the notebook otherwise |
| 5 Sanity | frames 0 / 25 / 49 look right; the `INPUT_NORM` row's top-5 looks like driving |
| 6 Prepare | all videos 50 frames; grouping check passes; kd_train / kd_val positive shares within 5 points; SHA-256 printed |
| 8 Tests | causality, stream = full clip, overfit cos > 0.95 |
| 9 Training | cos jumps in epoch 0, then climbs; each epoch also prints the before/after-accident cosine |
| 10 Export | `exported == staged` (assertion) |
| 11 Stage-1 test | kd_val row ≈ training log; testing all / pos / neg (this is the "Test cos" column) |
| 12 Stage-2 check | every clip usable |
| 13 Publish | dataset page link |
| 15 Report | the table row and the exact Stage-2 commands for this run |

### 3.5 If the 12 h limit hits
1. Attach the stopped session's output as input.
2. Set `RESUME_FROM = "/kaggle/input/<that output>/kd_dota_movinet_<RUN_TAG>/a0/last.pt"`.
3. Run All again. Staging and prepare run again and give the same clips and split (seeded); the train cell copies `last.pt`, `metrics.csv` and `cos_by_frame.csv` from `RESUME_FROM` and continues from the next epoch.

Resume with the same settings: `train.py` refuses to resume a run started with a different `--toa_dir` setting.

### 3.6 After the run
- **Commit the KD split** (first run of each `RUN_TAG`): download `kd_dota_movinet_<RUN_TAG>/kd_splits_dota*/` and commit it. Person B's split for the same `RUN_TAG` must be identical.
- **Published export:** `dota-student-feat-movinet-a0` (official) or `dota-student-feat-movinet-a0-<run-tag>` (e.g. `-fold3`, `-dota-to-dada`, `-dada-to-dota`). If publishing failed, use *Output → New Dataset* with the same name.
- Keep `metrics.csv`, `curves.png`, `cos_by_frame.csv`, `stage1_test_metrics.json`, `staging_report.csv`.

---

## 4. Stage 2: the modes notebook

### 4.1 Session
- **Add Input:** DoTA metadata, DoTA teacher, the student export(s) from §3.6; `dota_to_dada` also the DADA metadata and DADA teacher.
- GPU, Internet on.

### 4.2 Config (section 0)

| Variable | Set to |
|---|---|
| `MODE`, `CROSS_DIR` | as in the KD run |
| `ROWS` | `["teacher", "movinet_a0"]`, or one of them to split the work over sessions |
| `FOLDS` | kfold / dada_to_dota: the folds to run this session, e.g. `[1, 2]` |
| `STUDENT` | official / cross: the export path (auto-found by name) |
| `STUDENT_BY_FOLD` | kfold: `{k: path of dota-student-feat-movinet-a0-fold{k}}` (auto-found by name) |
| `PREVIOUS_OUT` | an earlier output of this notebook: its finished folds are skipped |
| `NUM_EPOCHS`, `ENV` | `20`, `"pinned"`. Use `"current"` only if the pinned install fails, and then for **every** row |

### 4.3 Per mode

- **official:** one run per row (`--mode fixed`), about 1 h each.
- **kfold:** each row runs `--mode fold --fold k` for k in `FOLDS`; outputs `stage2_dota_kfold/<row>/fold<k>/summary_fold<k>.json`. Section 4 aggregates once all five exist (mean ± std, "5-fold, grouped by source video"). The teacher's five fold runs are done once and are reused for `dada_to_dota`.
- **dada_to_dota:** student rows only (teacher = the kfold teacher runs), same fold runs and aggregate.
- **dota_to_dada:** flattens the export and runs `cross_validate_dada.py` (DADA's grouped 5-fold) for each row; needs `ENV = "pinned"`.

Section 4 also checks that every row used the same clip lists.

### 4.4 kfold session plan (example)
| Session | KD notebook | Stage-2 notebook |
|---|---|---|
| 1 | `FOLD=1` | `ROWS=["teacher"]`, `FOLDS=[1,2,3,4,5]` (may need 2 sessions) |
| 2–5 | `FOLD=2..5` | — |
| 6 | — | `ROWS=["movinet_a0"]`, `FOLDS=[1,2,3]` |
| 7 | — | `ROWS=["movinet_a0"]`, `FOLDS=[4,5]`, `PREVIOUS_OUT=<session 6 output>` → aggregate |

---

## 4b. Worked example: `official` mode, start to finish

The simplest mode: one student, one export, one Stage-2 run per row. Clip counts below are placeholders (`N_train`, `N_test`); your staging report gives the real ones.

### Step 1: KD notebook, smoke run
Config cell:
```python
MODE      = "official"
FOLD      = 1                # ignored
CROSS_DIR = "dota_to_dada"   # ignored
DOTA_VIDEO_ROOT = DOTA_TEACHER_ROOT = DOTA_META_ROOT = ""    # auto-detect
INPUT_NORM = "unit"          # whatever won on Nexar
SMOKE      = True
RESUME_FROM = ""
PUBLISH    = True
```
Run All. Expected in the printout:
```
MODE official  RUN_TAG official  TRAIN True
STAGE /kaggle/working/stage_dota_official
OUT_ROOT /kaggle/working/kd_dota_movinet_official
SPLIT_DIR /kaggle/working/ImageNet/kd_splits_dota
...
training: N_train ids from .../splits_dota/train_split.txt
testing:  N_test ids from .../splits_dota/test_split.txt
train/test overlap: 0
problems: 0
KD split: train ~0.9*N_train  val ~0.1*N_train  (grouped by source video, seed 42, val_frac 0.1)
exported: {'training': N_train, 'testing': N_test}  staged: {'training': N_train, 'testing': N_test}
```
All cells finish → the pipeline works.

### Step 2: KD notebook, real run
Change only `SMOKE = False`, then *Save Version → Save & Run All (Commit)*. Training takes several hours; watch the log for lines like:
```
epoch 0 [frozen]  train loss ... | val cos 0.4xxx ...
  positive KD-val clips: cos before accident 0.xxxx  from accident 0.xxxx  (n ...)
epoch 1 [full]    ...
```
If the 12 h limit stops it, follow §3.5 (`RESUME_FROM`).

### Step 3: Collect the outputs
From the Output tab of the finished version:
1. `kd_dota_movinet_official/kd_splits_dota/` → commit it to the repo as `kd_splits_dota/` (first time only; must match person B's).
2. The published dataset `dota-student-feat-movinet-a0` (or *Output → New Dataset* under that name).
3. Section 15's printed row, e.g.
   `| official | MoViNet | A0-stream | <KD-val cos> | <MSE norm> | <all> / <pos> / <neg> | | | | (Nexar run) | ... |`
   → paste into [`kd/movinet/RESULTS_DOTA.md`](../../../kd/movinet/RESULTS_DOTA.md), AP / mTTA columns still empty.

### Step 4: Stage-2 notebook
New session, **pinned** environment, inputs: DoTA metadata, DoTA teacher, `dota-student-feat-movinet-a0`.
```python
MODE      = "official"
ROWS      = ["teacher", "movinet_a0"]
NUM_EPOCHS = 20
ENV        = "pinned"
STUDENT    = ""      # auto-found: dota-student-feat-movinet-a0
```
It runs, once per row:
```bash
python kd/dota_stage2/stage2_dota.py --meta_root <DoTA meta> --feat_root <teacher or student> \
    --out_dir /kaggle/working/stage2_dota_official/<row> --mode fixed --num_epochs 20 --causal_mask 0
```
(about 1 h per row on a GPU; use two sessions if you prefer: `ROWS=["teacher"]`, then `ROWS=["movinet_a0"]`.)

### Step 5: Read the results
Each row writes `stage2_dota_official/<row>/summary.json`:
```json
{"mode": "fixed", "best_ap": ..., "best_epoch": ..., "mtta_at_best": ...,
 "mean_ap_over_epochs": ..., "n_train": N_train, "n_test": N_test}
```
Section 4 of the notebook prints both rows and confirms "clip lists identical across rows: yes". Copy `best_ap`, `mtta_at_best` and `mean_ap_over_epochs` into the `official` MoViNet row and the `official` teacher row of `RESULTS_DOTA.md`. The gap between the two rows is the cost of distilling into MoViNet.

---

## 5. Fill in the results

Paste into [`kd/movinet/RESULTS_DOTA.md`](../../../kd/movinet/RESULTS_DOTA.md):
- the row printed by KD section 15 (KD-val cos / MSE, Test cos all / pos / neg);
- best AP, mTTA at best, mean AP over epochs from the Stage-2 `summary.json` (official) or `aggregate.json` (kfold, dada_to_dota) or the CV log line (dota_to_dada);
- the before/after-accident cosine, the setup table (staging counts, split SHA-256, fold SHA-256, best epoch, GPU, hours);
- Params / GFLOPs / FPS: copy the Nexar numbers, marked "(Nexar run)".

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `clone failed` | branch not pushed, or private repo without `GITHUB_TOKEN` |
| "found N candidates" | set that path by hand in the config cell |
| Staging: "missing video / feat", "video has N frames" | wrong root (e.g. dataset root instead of `dota_videos/`), or a bad clip: report it, don't pad |
| `--group11` error | the fold files are not the committed grouped folds: re-check `kd_splits_dota/folds/` |
| `kd_train.txt exists and differs` | the committed split was made from different clips: compare pairing / staging reports with person B before overwriting |
| `fold_k_*.txt differs from the regenerated grouped folds` | `split.txt` changed or files edited: don't overwrite committed folds silently |
| "grouping check" fails | some DoTA id has no 11-character YouTube prefix: agree a rule with person B (contract §5) |
| `export count != staged` | export stopped early: re-run section 10 |
| Stage-1 cell: "no student export" | `STUDENT_ROOT` wrong or export incomplete |
| Stage 2: "Need attn_mask …" | you're on new torch: use the pinned `requirements.txt` install (`ENV = "pinned"`) |
| Stage-2 check fails for DADA (`dota_to_dada`) | the DADA metadata must have `obj_feat/`, `frames_stats/`, `toas/`, `splits_dota/`, `obj_idx_to_labels.json` |
| Disk full | frame cache is in `/kaggle/tmp`; set `CACHE_DIR = ""` to decode on the fly |

---

## 7. Checklist per `RUN_TAG`
- [ ] Smoke run passed
- [ ] Staging: 0 problems (kfold: 0 shared source videos)
- [ ] KD split committed / identical to person B's
- [ ] Tests passed (incl. overfit)
- [ ] Training finished, `best.pt` saved
- [ ] Export count = staged count, published
- [ ] Stage-1 test filled **before** Stage 2
- [ ] Stage 2 teacher and student with the same `NUM_EPOCHS` / `ENV`, same clip lists
- [ ] Row in `RESULTS_DOTA.md`
