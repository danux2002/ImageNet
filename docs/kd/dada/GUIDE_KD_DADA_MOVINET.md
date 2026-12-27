# Guide: running MoViNet KD on DADA (all evaluation modes, worked example for `cross`)

This guide is the step-by-step "how to run it" companion to [PLAN_KD_MOVINET_DADA.md](PLAN_KD_MOVINET_DADA.md), which explains what each mode is and why (§1b covers the modes). The DoTA side works the same way; see `docs/kd/dota/GUIDE_KD_DOTA_MOVINET.md` on branch `gayashan/kd-movinet-dota`.

Two Kaggle notebooks do all the work:

| Notebook | What it does | Branch it clones | Environment |
|---|---|---|---|
| [`notebooks/kd_movinet_dada_kaggle.ipynb`](../../../notebooks/kd_movinet_dada_kaggle.ipynb) | **Stage 1:** staging, KD split, training, export, Stage-1 test, no-KD export, publish | `gayashan/kd-dada-movinet` | Kaggle's current torch + GPU |
| `notebooks/kd_dota_stage2_modes_kaggle.ipynb` (on `gayashan/kd-movinet-dota`) | **Stage 2:** VAGNet AP / mTTA for the teacher, KD and no-KD rows | `gayashan/kd-movinet-dota` | pinned torch 2.0 (`requirements.txt`) + GPU |

Never run Stage 2 in the KD notebook. VAGNet fails on newer torch with "Need attn_mask if specifying the is_causal hint".

---

## 1. Pick a mode

| `MODE` | `RUN_TAG` | Student trained on | Stage-1 test on | Stage 2 | Kaggle sessions |
|---|---|---|---|---|---|
| `official` | `official` | DADA `train_split.txt` | DADA `test_split.txt` | `stage2_dota.py --mode fixed` on the DADA metadata | 1 KD + 1–2 Stage 2 |
| `kfold` | `fold1` … `fold5` | DADA grouped fold-k train clips | fold-k test clips | `--mode fold --fold k --group_rule dada`, then `--aggregate` | 5 KD + 5+ Stage 2 (+ teacher folds) |
| `cross` (`CROSS_DIR = "dada_to_dota"`) | `dada_to_dota` | **all** DADA | **all** DoTA | `--mode fold`, k = 1..5, on DoTA (`kd_splits_dota/folds`) | 1 KD + 2–4 Stage 2 |

`dota_to_dada` (train on DoTA, test on DADA) is run from the DoTA notebook, not here.

Recommended order: **official → cross → kfold**. kfold is five full trainings.

**What `cross` measures:** the student never sees DoTA. It is distilled on DADA only and then used as a feature extractor for an unseen dataset. VAGNet is then trained and tested on DoTA with 5-fold CV, using the student's features. The comparison is:

| Row | Features used on DoTA |
|---|---|
| teacher | VideoMAE-V2 (upper bound) |
| KD | MoViNet distilled on DADA |
| no KD | the same MoViNet with no distillation (lower bound) |

---

## 2. One-time setup

### 2.1 Push the code
Kaggle clones GitHub, not your laptop. The KD notebook clones `BRANCH = "gayashan/kd-dada-movinet"` from `danux2002/ImageNet`.

```bash
git add kd/ notebooks/kd_movinet_dada_kaggle.ipynb docs/kd/dada/
git commit -m "MoViNet DADA: modes, DADA fold rule, no-KD control"
git push -u origin gayashan/kd-dada-movinet
```

The shared files changed: `kd/dota_stage2/folds.py`, `kd/dota_stage2/stage2_dota.py` and `kd/dada/stage_dada.py` gained `--group_rule`. Get person B's OK, and copy the same files to `gayashan/kd-movinet-dota` so both branches stay byte-identical. The DoTA default is unchanged.

### 2.2 Kaggle secrets (Add-ons → Secrets), only if needed
- `GITHUB_TOKEN`: if the repo is private.
- `KAGGLE_USERNAME`, `KAGGLE_KEY`: to publish the KD and no-KD exports as datasets automatically.

### 2.3 Folds

**For `cross`:** the DoTA folds `kd_splits_dota/folds/`.
- Stage 2 on DoTA reads them from `gayashan/kd-movinet-dota`.
- If the DoTA side has committed them already, the KD notebook (section 3) only checks that they match.
- If not, the KD notebook writes them to the output (`kd_movinet_dada_dada_to_dota/kd_splits_dota/folds/`). Download them and commit the **same files** to both branches. They are regenerated from DoTA's `split.txt` with a fixed seed, so the DoTA notebook writes identical files.

**For `kfold`:** the DADA folds `kd_splits_dada/folds/`.
1. Run the KD notebook once with `MODE = "kfold"`, `FOLD = 1`. Section 3 writes them.
2. Download the folder, commit it at `kd_splits_dada/folds/`, push.
3. Post the printed SHA-256 of the five test files.

Every later run regenerates the folds and stops if they differ.

---

## 3. Stage 1: the KD notebook (every mode)

### 3.1 Create the Kaggle session
- **Add Input:**
  - `DoTA-DADA-Videos` (`dada_videos/`; `cross` also uses `dota_videos/`)
  - `DADA VideoMAE2 Feature No Ego`
  - `DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s` (DADA metadata)
  - `cross` only: `vipooshanvip/dota-videomae2-feat-no-ego` and `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m`
  - when resuming: this notebook's own earlier output
- **Settings:** Accelerator GPU (T4 or P100), Internet **on**.

### 3.2 The config cell (section 0)

| Variable | Set to |
|---|---|
| `MODE`, `FOLD`, `CROSS_DIR` | the mode from §1 |
| `DADA_*`, `DOTA_*` paths | leave `""` (auto-detected). Set one by hand only if a cell says "found N candidates". A video root must be the `dada_videos/` or `dota_videos/` folder, not the dataset root |
| `INPUT_NORM` | the value that won the Nexar top-5 sanity check (`"unit"` by default) |
| `SMOKE` | `True` for the first run, then `False` |
| `RESUME_FROM` | `""`, or the `last.pt` of an earlier session of the **same** `RUN_TAG` |
| `RUN_NOKD` | `True`: also export the no-KD control |
| `PUBLISH` | `True` to upload both exports (skipped while `SMOKE`) |

Everything else (30 epochs, batch 4, λ 1, A0) is the Nexar recipe; leave it.

### 3.3 What each section must show

| Section | What to look for |
|---|---|
| 1 Clone | the right commit in `git log`; GPU name printed |
| 2 Inputs | `paths.json` is correct; counts are non-zero; `split.txt` is found, or "wrote split.txt … = train_split + test_split" |
| 3 Folds | kfold / `cross`: "matches", or the files were written on the very first run |
| 4 Staging | **0 problems**, staged counts = listed counts, "train/test overlap: 0"; kfold: "0 on both sides" |
| 5 Sanity | frames 0 / 25 / 49 look right; the `INPUT_NORM` row's top-5 looks like driving |
| 6 Prepare | all videos have 50 frames; KD split ≈ 90/10 per class; SHA-256 printed |
| 8 Tests | causality, stream = full clip, overfit cos > 0.95 |
| 9 Training | cos jumps in epoch 0, then climbs; each epoch also prints the before/after-accident cosine |
| 10 Export | `exported == staged` (an assertion) |
| 11 Stage-1 test | kd_val row ≈ training log; testing all / pos / neg (the "Test cos" column) |
| 12 Stage-2 check | every clip is usable |
| 13 No-KD | "written N, files on disk N"; no-KD cosine per bucket (much lower than KD); its Stage-2 check passes |
| 14 Publish | dataset page link |
| 16 Report | the table row, and the Stage-2 commands for the KD, no-KD and teacher rows |

### 3.4 If the 12 h limit hits
1. Attach the stopped session's output as an input.
2. Set `RESUME_FROM = "/kaggle/input/<that output>/kd_movinet_dada_<RUN_TAG>/a0/last.pt"`. For `official` the folder is `kd_movinet_dada`.
3. Run All again. Staging and prepare run again and give the same clips and split, because they are seeded. Training continues from the next epoch.

---

## 4. Worked example: `cross` / `dada_to_dota`, start to finish

Placeholders: `N_dada` is the number of DADA clips (all of DADA's `split.txt`), and `N_dota` is the number of DoTA clips (all of DoTA's `split.txt`). Your staging report gives the real numbers.

### Step 0: Prerequisites (once)
- The code is pushed (§2.1).
- The DoTA teacher's 5-fold Stage-2 runs exist. They are shared with the DoTA plan's kfold mode. If nobody has run them yet, see Step 6a.

### Step 1: KD notebook, smoke run
Inputs: the five datasets of §3.1, including both DoTA ones. Config cell:

```python
MODE      = "cross"
FOLD      = 1                # ignored
CROSS_DIR = "dada_to_dota"
DADA_VIDEO_ROOT = DADA_TEACHER_ROOT = DADA_META_ROOT = ""   # auto-detect
DOTA_VIDEO_ROOT = DOTA_TEACHER_ROOT = DOTA_META_ROOT = ""   # auto-detect
INPUT_NORM = "unit"
SMOKE      = True
RUN_NOKD   = True
PUBLISH    = True            # skipped while SMOKE
RESUME_FROM = ""
```

Run All. Expected printout, in order:

```
MODE cross  RUN_TAG dada_to_dota
STAGE /kaggle/working/stage_dada_dada_to_dota
OUT_ROOT /kaggle/working/kd_movinet_dada_dada_to_dota
SPLIT_DIR /kaggle/working/ImageNet/kd_splits_dada_dada_to_dota
...                                                   # section 2: paths.json, DADA and DoTA counts
fold 1: train ...  test ...  test source videos ...   # section 3: the DoTA folds (written or "matches")
training: N_dada ids from .../splits_dota/split.txt   # section 4: staging, DADA side
testing: N_dota ids from .../splits_dota/split.txt    #            DoTA side
train/test overlap: 0
problems: 0
KD split: train ~0.9*N_dada  val ~0.1*N_dada  (seed 42, val_frac 0.1)   # section 6
exported: {'training': N_dada, 'testing': N_dota}  staged: {'training': N_dada, 'testing': N_dota}
```

Section 11 then prints kd_val (DADA clips) and testing (all DoTA clips). In this mode the kd_val before/after-accident cosine is empty, because DADA clips have no toa in DoTA's `toas/`. The training log has it instead. All cells must finish.

### Step 2: KD notebook, real run
Change only `SMOKE = False`, then *Save Version → Save & Run All (Commit)*.
- Training covers all DADA clips for 30 epochs, several hours on a T4.
- The export covers all DADA plus all DoTA clips. The frame cache holds both datasets; if `/kaggle/tmp` is short of space the cache cell falls back to decoding.
- If the 12 h limit stops it, follow §3.4, with the folder `kd_movinet_dada_dada_to_dota`.

Watch for lines like:
```
epoch 0 [frozen]  train loss ... | val cos 0.4xxx ...
  positive KD-val clips: cos before accident 0.xxxx  from accident 0.xxxx  (n ...)
```

### Step 3: Collect the outputs
From the Output tab of the finished version:
1. **The KD split:** `kd_movinet_dada_dada_to_dota/kd_splits_dada_dada_to_dota/` → commit to the repo as `kd_splits_dada_dada_to_dota/`. Plan B's split must be identical.
2. **The DoTA folds:** if section 3 wrote them, also `kd_splits_dota/folds/` (§2.3).
3. **Two published datasets** (or *Output → New Dataset* under these names):
   - `dada-student-feat-movinet-a0-dada-to-dota`: the KD student (`training/` = DADA, `testing/` = DoTA)
   - `dada-to-dota-movinet-nokd-control`: the no-KD student (`testing/` = DoTA only)
4. **The report row** from section 16, e.g.
   `| dada_to_dota | MoViNet | A0-stream | <KD-val cos> | <MSE norm> | <all> / <pos> / <neg> | <test MSE> | | | | ... |`
   → paste it into the `dada_to_dota` "MoViNet (KD)" row of [`kd/movinet/RESULTS_DADA.md`](../../../kd/movinet/RESULTS_DADA.md). The AP / mTTA columns stay empty for now.

**Expect a gap.** The test cosine (DoTA) will be lower than kd_val (DADA). That is the domain-transfer cost; record it and don't tune for it.

### Step 4: Stage-2 notebook, KD row
1. Open `notebooks/kd_dota_stage2_modes_kaggle.ipynb` from branch `gayashan/kd-movinet-dota`; it clones that branch, which holds `kd_splits_dota/folds/`.
2. New session, GPU. Inputs: the DoTA metadata, the DoTA teacher, `dada-student-feat-movinet-a0-dada-to-dota`.
3. Config cell:

```python
MODE      = "cross"
CROSS_DIR = "dada_to_dota"
ROWS      = ["movinet_a0"]
FOLDS     = [1, 2, 3, 4, 5]     # or [1, 2, 3] now and [4, 5] in a second session
STUDENT   = "/kaggle/input/dada-student-feat-movinet-a0-dada-to-dota"   # set by hand: avoids picking another *-dada-to-dota export
NUM_EPOCHS = 20
ENV        = "pinned"
PREVIOUS_OUT = ""               # second session: the first session's output
```

For each fold it runs:
```bash
python kd/dota_stage2/stage2_dota.py --meta_root <DoTA meta> --feat_root <student> \
    --out_dir /kaggle/working/stage2_dota_dada_to_dota/movinet_a0/fold<k> \
    --mode fold --fold <k> --folds_dir kd_splits_dota/folds --num_epochs 20 --causal_mask 0
```
One fold takes about 1 h. With a second session (`FOLDS = [4, 5]`, `PREVIOUS_OUT` = the first session's output), the finished folds are skipped. Section 4 aggregates once all five exist.

### Step 5: Stage-2 notebook, no-KD row
Same notebook and settings, in a new session. Inputs: the DoTA metadata, the DoTA teacher, `dada-to-dota-movinet-nokd-control`.

```python
MODE      = "cross"
CROSS_DIR = "dada_to_dota"
ROWS      = ["movinet_nokd"]       # any non-teacher row name uses STUDENT
FOLDS     = [1, 2, 3, 4, 5]
STUDENT   = "/kaggle/input/dada-to-dota-movinet-nokd-control"
NUM_EPOCHS = 20
ENV        = "pinned"
```

The commands are the same as in Step 4, with `--feat_root` set to the no-KD export and output under `stage2_dota_dada_to_dota/movinet_nokd/fold<k>`.

### Step 6: Teacher row (the DoTA kfold teacher runs)
`dada_to_dota` has no teacher row of its own: the notebook prints "the teacher rows are the kfold teacher runs" and skips it. The teacher is VideoMAE-V2 on DoTA with the **same** `kd_splits_dota/folds`, so it is exactly the DoTA kfold teacher run.

- **6a. If nobody has run it yet:** use the same notebook with `MODE = "kfold"`, `ROWS = ["teacher"]`, `FOLDS = [1, 2, 3, 4, 5]` (two sessions if needed). Its output is `stage2_dota_kfold/teacher/aggregate.json`. Do this once; the DoTA plan reuses it.
- **6b. If the DoTA side already ran it:** use their `stage2_dota_kfold/teacher/aggregate.json` and the per-fold `summary_fold<k>.json`.

### Step 7: Read the results
Each row writes per-fold summaries and an aggregate:

```
stage2_dota_dada_to_dota/movinet_a0/fold<k>/summary_fold<k>.json
stage2_dota_dada_to_dota/movinet_a0/aggregate.json
stage2_dota_dada_to_dota/movinet_nokd/aggregate.json
stage2_dota_kfold/teacher/aggregate.json
```

`aggregate.json` holds `best_ap_mean`, `best_ap_std`, `mtta_at_best_mean`, `mtta_at_best_std`, `mean_ap_over_epochs_mean` and `mean_ap_over_epochs_std`. Section 4 of the notebook also prints "clip lists identical across rows: yes"; it must say yes.

Fill the three `dada_to_dota` rows of `RESULTS_DADA.md`, then compute:

| Quantity | Formula | Meaning |
|---|---|---|
| KD effect | AP(KD) − AP(no KD) | what distillation adds |
| Gap closed | (AP(KD) − AP(no KD)) / (AP(teacher) − AP(no KD)) | the share of the teacher's advantage that KD recovers |
| Per-fold wins | the number of folds where KD > no KD (from `summary_fold<k>.json`) | consistency: 5/5 or 4/5 is convincing |

Example with made-up numbers. Suppose teacher 80.0 ± 1.0, KD 76.5 ± 1.2 and no KD 72.0 ± 1.5. Then the KD effect is +4.5 AP, and the gap closed is 4.5 / 8.0 ≈ 56%. If KD won in 5/5 folds, report "KD improves AP by 4.5 points on an unseen dataset (5/5 folds)". The folds are identical across the rows, so a paired test over the 5 per-fold differences is valid.

Write "5-fold on DoTA, grouped by source video; student distilled on DADA only".

---

## 5. Differences for the other modes

| | `official` | `kfold` (`FOLD = k`) |
|---|---|---|
| KD config | `MODE = "official"` | `MODE = "kfold"`, `FOLD = k` (one session per fold) |
| DoTA inputs | not needed | not needed |
| Section 3 | "folds not needed" | writes or checks `kd_splits_dada/folds` (`--group_rule dada`) |
| Exports | `dada-student-feat-movinet-a0`, `dada-movinet-nokd-control` | `dada-student-feat-movinet-a0-fold<k>`, `dada-fold<k>-movinet-nokd-control` |
| Stage 2 | `stage2_dota.py --meta_root <DADA meta> --feat_root <export> --mode fixed --num_epochs 20` for the KD, no-KD and teacher rows | `stage2_dota.py --meta_root <DADA meta> --feat_root <export k> --mode fold --fold k --folds_dir kd_splits_dada/folds --group_rule dada --num_epochs 20`, then `--aggregate` |

Section 16 of the KD notebook prints these Stage-2 commands for your `RUN_TAG`.

**Stage 2 for these modes can't use the modes notebook as it is.** That notebook is wired to the DoTA metadata and has no `--group_rule`. Run the printed commands in a pinned-torch session:
1. Clone `gayashan/kd-dada-movinet`.
2. `pip install -r requirements.txt`, `thop`, `spacy download en_core_web_md`.
3. Run the printed commands.

Alternatively, add a `DATASET = "dada"` switch to the modes notebook.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `clone failed` | the branch is not pushed, or the repo is private and there's no `GITHUB_TOKEN` |
| "found N candidates" | set that path by hand in the config cell |
| "DADA split folder … found 0 candidates" | the split folder has another name (e.g. `splitsP_dota`) and no `train_split.txt` was found: set `DADA_META_ROOT` by hand |
| Staging: "missing video / feat", "video has N frames" | wrong root (the dataset root instead of `dada_videos/` / `dota_videos/`), or a bad clip: report it, don't pad |
| Staging: "ids are in both split files" | a DADA and a DoTA id coincide: check the roots |
| `--group_rule dada` error | the fold files are not the committed DADA folds: re-check `kd_splits_dada/folds/` |
| "stems without an 11-character YouTube id" | the DoTA rule was used on DADA ids: add `--group_rule dada` (kfold) |
| `kd_train.txt exists and differs` | the committed split was made from different clips: compare the staging reports before overwriting |
| `fold_k_*.txt differs from the regenerated grouped folds` | `split.txt` changed, or the files were edited: don't overwrite committed folds silently |
| `export count != staged` | the export stopped early: re-run section 10 |
| No-KD: "config markers changed" | `no-KD-script.py` was edited: keep its two `# ====` config lines as they are |
| Stage 2: "Need attn_mask …" | you are on new torch: use the pinned `requirements.txt` install (`ENV = "pinned"`) |
| Stage 2 (`dada_to_dota`): "fold_1_train.txt not found" | `kd_splits_dota/folds/` is not committed on the branch the Stage-2 notebook clones (§2.3) |
| Stage 2 picks the wrong export | set `STUDENT` by hand |
| Disk full | the frame cache is in `/kaggle/tmp`: set `CACHE_DIR = ""` to decode on the fly |

---

## 7. Checklist per `RUN_TAG`
- [ ] Smoke run passed
- [ ] Staging: 0 problems (kfold: 0 shared source videos)
- [ ] KD split committed / identical to Plan B's
- [ ] Folds committed (kfold: `kd_splits_dada/folds`; cross: `kd_splits_dota/folds` on both branches)
- [ ] Tests passed (including the overfit test)
- [ ] Training finished, `best.pt` saved
- [ ] Export count = staged count; KD and no-KD exports published
- [ ] Stage-1 test filled in **before** Stage 2
- [ ] Stage 2: teacher, KD and no-KD with the same `NUM_EPOCHS` / `ENV` and the same folds; "clip lists identical: yes"
- [ ] Rows in `RESULTS_DADA.md`, plus the KD effect and gap closed
