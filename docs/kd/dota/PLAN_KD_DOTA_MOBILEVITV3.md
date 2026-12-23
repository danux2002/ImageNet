# Plan B (DoTA): distilling VideoMAE-V2 into MobileViTv3

**Owner:** person B · **Branch:** `kd/dota-mobilevitv3` (from the Nexar MobileViTv3 branch) · **Folder:** `kd/mobilevitv3/` · **Notebook:** `notebooks/kd_dota_mobilevitv3_kaggle.ipynb`

Before you start, read [KD_SHARED_CONTRACT_DOTA.md](KD_SHARED_CONTRACT_DOTA.md). It fixes the paths, teacher features, the grouped split, export and the report table. Plan A (MoViNet on DoTA) runs in parallel.

## 1. Goal

Train the same MobileViTv3-S student that was built for Nexar on DoTA: 50 raw frames (10 fps) in, a **(50, 768)** causal feature matrix out, matching the DoTA VideoMAE-V2 teacher. Export the features for every DoTA clip and retrain VAGNet with `train_dota.py` (Stage 2) to compare with the teacher.

There is no new model work. The student, backbone and training recipe are the Nexar ones. The work is data wiring, one split change, and the runs.

### 1b. Evaluation modes (contract §12)

The KD notebook runs one of three protocols, set by `MODE` in the CONFIG cell. Each one is leakage-free under VAGNet's 5-fold evaluation.

| `MODE` / `RUN_TAG` | Student trained on | Stage-1 test on | Stage 2 |
|---|---|---|---|
| `official` | DoTA `train_split.txt` | DoTA `test_split.txt` | `stage2_dota.py --mode fixed` (steps 1–6 below, as before) |
| `kfold` / `fold{k}` | grouped fold-k train clips | fold-k test clips | `stage2_dota.py --mode fold --fold k`, k = 1..5, then `--aggregate` |
| `cross` / `dota_to_dada` | **all** DoTA | **all** DADA | `cross_validate_dada.py` on DADA (teacher the same way) |
| `cross` / `dada_to_dota` | (MobileViTv3 trained on all DADA, from the DADA plan) | **all** DoTA | `stage2_dota.py --mode fold`, k = 1..5, on DoTA |

- **The same steps run in every mode.** Only the lists that staging gets and the Stage-2 command change (step 6b).
- **Suggested order:** `official` → `cross` → `kfold`. `kfold` costs five trainings, about 3.5 h each at Nexar size.
- **The kfold folds are grouped by source video** (`stem[:11]`). They are committed once in `kd_splits_dota/folds/`, so the student folds and the VAGNet folds are the same files. They are not the paper's ungrouped folds.

## 2. What carries over from Nexar unchanged

| Item | Value (from `kd/mobilevitv3/RESULTS.md`) |
|---|---|
| Backbone | Route 2, vendored `kd/mobilevitv3/vendor/`, strict load of `mobilevitv3_S_e300_7930/checkpoint_ema_best.pt` |
| Input | 256×256 squash-resize, RGB in, flipped to **BGR** inside the encoder, [0,1], no mean/std |
| Architecture | `--arch v2`: gated causal temporal shift, LayerNorm + delta input, residual 2-layer LSTM, C = 960, 10.39 M params |
| Loss / selection | cosine + λ·MSE (λ = 1), best KD-val cosine, EMA 0.998 (raw and EMA weights evaluated each epoch) |
| Phases | 1–3 frozen backbone, 4–8 layer4–5, 9+ whole backbone (BN statistics frozen) |
| Batch | 2 clips × accumulation 4, AMP, gradient clip 1.0 |
| Profile | 1.87 GFLOPs/frame, T4 fp32 93 FPS, CPU 12.4 FPS: copy into the DoTA table, do not re-measure |

## 3. Code changes (all inside `kd/mobilevitv3/`, Nexar defaults unchanged) - **implemented**

| File | Change |
|---|---|
| `data.py` | Videos: `*.mp4` and `*.avi`. Teacher: `feat_layout()` / `teacher_npy()` read the Nexar tree and the flat DoTA layout (`<cls>/<id>.npy`; the split comes from the video folder). New: `make_kd_split_grouped()` (verbatim from contract §5), `check_dota_groups()`, `split_report()`, `read_pool_list()`, `read_toa()`. |
| `train.py` | `--split_mode {class,grouped}` (default `class` = Nexar), `--pool_list` (`splits_dota/train_split.txt`), `--toa_dir` (KD-val cosine of accident clips before / from the accident, printed and in `history.csv`). |
| `export.py` | Teacher lookup in either layout; normalised MSE per bucket next to the cosine (contract §7). |
| `diagnose_teacher.py`, `precheck_teacher.py` | Teacher lookup in either layout. |
| `eval_stage1.py` (new) | Stage-1 test: kd_val and testing all / positive / negative, cosine, MSE, cosine by frame, before / from the accident, teacher-only references, optional MoViNet export side by side. |
| `RESULTS_DOTA.md` (new) | The contract §9 row, the setup facts and the plots. |
| `notebooks/kd_dota_mobilevitv3_kaggle.ipynb` (new) | KD training and KD testing on DoTA (auto-detected inputs, pairing, grouped split, tests, training, export, Stage-1 test, Stage-2 input check, publish, report row). |
| `kd/dota_stage2/stage2_dota.py`, `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb` (new, shared) | Stage 2: VAGNet classification on the teacher and on each student export (contract §8). |

Checked locally on a synthetic DoTA tree (`.avi`, flat teacher, metadata as on Kaggle) with the real MobileViTv3-S weights on CPU: pairing, grouped split, train/resume files, toa diagnostic, export (reload identical), Stage-1 test (kd_val reproduces the training log), causality / stream / overfit tests (all pass, overfit cos 0.9945), the Stage-2 input checks for the teacher and the export, and two Stage-2 epochs. The Nexar tree layout still pairs and splits exactly as before. Not checked: anything on the real DoTA data or a GPU.

`--mp4_root` keeps its name; it now also accepts `.avi` roots. Pass `DOTA_VIDEO_ROOT` (the `dota_videos` folder, not the dataset root, so DADA clips are not picked up).

**For the modes (contract §12), no change to the code above.**
- `kfold` and `cross` train on the staged tree: `--mp4_root $STAGE/videos --feat_root $STAGE/feats --split_mode grouped`, **without** `--pool_list`, because staging already applied the list.
- `feat_layout()` recognises the staged teacher as a tree.
- `official` can keep the direct paths above, or use staging too. Both give the same keys and the same `kd_splits_dota`.

**New shared code, agreed with person A (contract §12):**
- `kd/dota_stage2/folds.py` (`make_folds_grouped`)
- `stage2_dota.py --write_folds` / `--mode fold` / `--aggregate`
- `stage_dada.py --test_video_root` / `--test_feat_root` / `--group11`

`stage2_dota.py` is yours, so you probably write the runner part. `notebooks/kd_dota_mobilevitv3_kaggle.ipynb` gets `MODE`/`FOLD`/`CROSS_DIR` in its CONFIG cell, a staging cell, and a Stage-2 cell chosen by `MODE`.

## 4. Kaggle inputs to attach

| Input | Kaggle dataset |
|---|---|
| DoTA videos | `uom180668d/dota-dada-videos` (uses `dota_videos/`) |
| DoTA metadata for Stage 2 | `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m` (`obj_feat/`, `frames_stats/`, `toas/`, `splits_dota/`, `obj_idx_to_labels.json`) |
| Teacher features | `vipooshanvip/dota-videomae2-feat-no-ego` (contract §3) |
| MobileViTv3 weights | the private Kaggle dataset you uploaded for Nexar |
| `cross` mode only: DADA | the same `dota-dada-videos` dataset (`dada_videos/`), the DADA VideoMAE-V2 features (`DADA VideoMAE2 Feature No Ego`) and the DADA metadata (`DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s`) |

Leave the paths in the CONFIG cell empty to auto-detect them; set one by hand only if detection fails.

## 5. Steps

### Step 0: Teacher features (done)
The teacher is `vipooshanvip/dota-videomae2-feat-no-ego` (contract §3). Run the pre-check once (`RUN_PRECHECK = True`) and write the result in contract §11.

### How to run (two notebooks)
1. `notebooks/kd_dota_mobilevitv3_kaggle.ipynb`: steps 1–5 below (KD training and KD testing, export, publish). Smoke run first (`SMOKE = True`), then Save & Run All.
2. `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`: step 6 (VAGNet training and testing on the teacher and the student export).

### Step 1: Paths, pairing, path check (about 1 h)
1. Run the CONFIG cell (set `MODE`, `FOLD`, `CROSS_DIR`). Check `paths.json`.
2. **Folds** (once per team, before the first `kfold` run): `python kd/dota_stage2/stage2_dota.py --meta_root $DOTA_META_ROOT --write_folds kd_splits_dota/folds`. Commit the files and post the SHA-256.
3. **Stage** (`kfold` and `cross`; optional in `official`) with the mode's lists from the contract §12 table:
   ```bash
   python kd/dada/stage_dada.py --video_root $DOTA_VIDEO_ROOT --feat_root $DOTA_TEACHER_ROOT \
       --train_split $FOLDS_DIR/fold_${FOLD}_train.txt --test_split $FOLDS_DIR/fold_${FOLD}_test.txt \
       --group11 --out $STAGE --mode symlink                          # kfold
   ```
   - `dota_to_dada`: use `--train_split <DoTA split.txt> --test_split <DADA split.txt> --test_video_root $DADA_VIDEO_ROOT --test_feat_root $DADA_TEACHER_ROOT`.
   - Check the report: 0 missing, 0 overlap, 50 frames, (50, 768).
   - From here on, `VIDEOS`/`TEACHER` below mean `$STAGE/videos`/`$STAGE/feats`, or `DOTA_VIDEO_ROOT`/`DOTA_TEACHER_ROOT` in an unstaged `official` run.
4. Run `pair_clips` with `VIDEOS` and `TEACHER`. Check:
   - the counts per bucket, with 0 rejected;
   - every video has **50 frames** (if not, stop: contract §4);
   - there are no `npy without mp4` or `mp4 without npy` entries, or you know why there are.
5. Decode one full `.avi` with `decode_clip` and look at frames 0, 25 and 49 (colours, aspect).
6. Run the contract §3 path check for the teacher tree.

### Step 2: Split, statistics, pre-check (about 1 h)
1. Build the KD pool and run `make_kd_split_grouped`. The pool is the paired training clips in `train_split.txt` (`official`), or all staged `training/` clips (other modes). Check the `stem[11] == "_"` assertion and the class balance (contract §5).
2. If person A has not committed `$SPLIT_DIR` for this `RUN_TAG` yet, commit yours and post the SHA-256. Otherwise yours must match theirs (the code raises if not).
3. Compute `teacher_stats.npz` on DoTA kd_train.
4. Run `precheck_teacher.py` on 3 DoTA clips, unless person A already did. Record the result in `RESULTS_DOTA.md`.

### Step 3: Tests on DoTA (about 30 min)
Run `tests_causal.py` with the DoTA roots: causality, stream equals full clip, and the **overfit test on 8 real DoTA clips** (cosine > 0.95). Do not start the long run until all three pass.

### Step 4: Training
```bash
python kd/mobilevitv3/train.py \
    --mp4_root $DOTA_VIDEO_ROOT --feat_root $DOTA_TEACHER_ROOT \
    --split_dir kd_splits_dota --split_mode grouped \
    --pool_list $DOTA_META_ROOT/splits_dota/train_split.txt \
    --toa_dir $DOTA_META_ROOT/toas \
    --out_dir /kaggle/working/kd_dota_mobilevitv3/run_S \
    --variant S --arch v2 --epochs 30
```
For the other modes (staged), replace the first four argument lines with:
```bash
    --mp4_root $STAGE/videos --feat_root $STAGE/feats --split_dir $SPLIT_DIR --split_mode grouped \
    --out_dir $OUT_ROOT/run_S
```
- Keep 30 epochs and the Nexar phases, so the recipe is identical across datasets. On Nexar the validation cosine peaked at epoch 13 and then fell while training cosine kept rising; `best.pt` picks the peak, so the extra epochs cost only time.
- Time: Nexar took about 3.5 h for 1,348 kd_train clips × 30 epochs on a T4. Scale it by your kd_train count. If it does not fit in 12 h, use `--resume last.pt` in a second session.
- Frame cache: 9.8 MB per clip at 256². Check the size against the 20 GB limit first (contract §10).
- Optional speed-up (as on Nexar): `cache_feats.py` and `--feat_cache` for phase 1 only.
- Watch for: KD-val cosine in phase 1 (on Nexar it reached about 0.6–0.7 in the first epochs), the train-vs-val gap, and cosine by frame (low early frames are expected because of the teacher's padding).

### Step 5: Export and Stage-1 test result
```bash
python kd/mobilevitv3/export.py --ckpt /kaggle/working/kd_dota_mobilevitv3/run_S/best.pt \
    --mp4_root $DOTA_VIDEO_ROOT --feat_root $DOTA_TEACHER_ROOT \
    --out /kaggle/working/kd_dota_mobilevitv3/feat_S
```
(Staged modes: `--mp4_root $STAGE/videos --feat_root $STAGE/feats --ckpt $OUT_ROOT/run_S/best.pt --out $OUT_ROOT/feat_S`.)
1. Check:
   - all clips are written, and the number of `testing/` files equals the number of eval clips staging found;
   - the 5-file reload matches;
   - the cosine and MSE per bucket are printed.
2. **Stage-1 test (required before Stage 2):** run `eval_stage1.py`. It reports kd_val, testing (all / positive / negative), cosine by frame and the cosine before / from the accident. "Testing" is the mode's eval set (contract §7). Put the result into the "Test cos" column of this `RUN_TAG`'s row.
3. Run the contract §3 Stage-2 input check against `feat_S` (notebook section 11). In `dota_to_dada` mode, check against the DADA metadata instead.
4. Publish `feat_S` as the Kaggle dataset `dota-student-feat-mobilevitv3-s-<RUN_TAG>` (`official` keeps `dota-student-feat-mobilevitv3-s`).

### Step 6: Stage 2 (`notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`)
1. Attach the metadata, the teacher and `dota-student-feat-mobilevitv3-s`. Keep `MODE = "fixed"`, `NUM_EPOCHS = 20`, `ENV = "pinned"` (contract §8).
2. The notebook runs the teacher row first, then the student, through `kd/dota_stage2/stage2_dota.py`, after checking that both use exactly the same clips.
3. Record the best AP, the mTTA at that epoch, and the mean AP over the 20 epochs (section 6 of the notebook), plus `MODE` and `ENV`, in `RESULTS_DOTA.md` and contract §11 (teacher row).

### Step 6b: Stage 2 per mode (contract §12)

| KD `MODE` / `RUN_TAG` | Stage-2 runs | Teacher baseline |
|---|---|---|
| `official` | `stage2_dota.py --mode fixed` on `feat_S` (step 6 as written) | `--mode fixed` on the teacher, once |
| `fold{k}` | `stage2_dota.py --mode fold --fold k --folds_dir kd_splits_dota/folds --feat_root $OUT_ROOT/feat_S`, one per fold run. After fold 5, run `--aggregate` over the five out dirs to get the mean ± std | `--mode fold` k = 1..5 on the teacher, once (shared with `dada_to_dota`) |
| `dota_to_dada` | `stage_dada.py --flatten $OUT_ROOT/feat_S`, then `cross_validate_dada.py` (DADA's grouped 5-fold) with `--img_dataset_path` set to the flat view and DADA's metadata flags. `notebooks/kd_dada_stage2_vagnet_kaggle.ipynb` calls `cross_validate_dota.py` today; switch it to `cross_validate_dada.py` for this | the same command on the DADA teacher |
| `dada_to_dota` | the DADA plan's MobileViTv3 trained on all DADA exports all DoTA clips; `stage2_dota.py --mode fold`, k = 1..5, on that export, then `--aggregate` | the kfold teacher runs |

**kfold workflow:**
1. Fold k is one Kaggle session: steps 1–5 plus its Stage-2 run, with `FOLD = k`.
2. Student k only ever sees fold-k train clips (90/10 grouped `kd_train`/`kd_val`). Its fold-k test clips are new to both student k and VAGNet.
3. Fold k's VAGNet trains on in-sample student features and tests on out-of-sample ones. That is the deployment case: a trained student applied to new videos.

### Step 7: Ablations (only if time allows, in this order)
1. **Transfer from Nexar:** start from the Nexar v2 `best.pt` and train with the same recipe (needs a small `--init_from` option in `train.py`, not written yet: load every weight except the teacher statistics buffers). Does Nexar distillation help on DoTA? This is only meaningful if both teachers come from the same checkpoint (contract §3).
2. Frozen backbone (phase 1 only) vs full fine-tune.
3. v3-XS vs v3-S.
4. λ ∈ {0.5, 1, 2}.

## 6. Done when

- [ ] Contract §11 questions 1–4 are answered, and the teacher features are fixed.
- [ ] `data.py` reads `.avi`, and the Nexar tests still pass.
- [ ] The DoTA pairing report shows 50 frames everywhere, and the §3 path check passes for the teacher.
- [ ] `kd_splits_dota/` is committed and identical for both people.
- [ ] All three tests pass on DoTA, including the overfit test.
- [ ] `best.pt` is saved and the KD-val cosine is reported.
- [ ] The export is published, the path check passes on it, and the test-bucket cosines are recorded.
- [ ] Stage 2 is done with the teacher's exact flags, with best AP, mTTA and mean AP.
- [ ] The MobileViTv3 row and the pre/post-accident cosine are in `kd/mobilevitv3/RESULTS_DOTA.md`.
- [ ] **Modes (contract §12)**, for each mode run:
  - [ ] the staging report passed (0 missing, 0 overlap; kfold: no source video on both sides);
  - [ ] the Stage-1 test row was filled before Stage 2;
  - [ ] Stage 2 ran with the teacher under the same protocol.
- [ ] kfold only: `kd_splits_dota/folds/` is committed with its SHA, all 5 folds are run, and the mean ± std row is filled.
- [ ] cross only: `dota_to_dada` is done, and so is `dada_to_dota` (with the DADA plan's export).
- [ ] The shared code in contract §12 (`folds.py`, the `stage2_dota.py` modes, the `stage_dada.py` flags) is merged and reviewed by person A.
- [ ] Nothing is edited outside `kd/mobilevitv3/`, `kd/dota_teacher/` (option B only), `kd_splits_dota/` and `notebooks/kd_dota_mobilevitv3_kaggle.ipynb`.

## 7. Risks and what to do

| Risk | Mitigation |
|---|---|
| No DoTA VideoMAE-V2 features exist | Option B extraction (contract §3). Budget about one Kaggle GPU session. |
| The supervisor's features came from a different (fine-tuned) teacher | Fine for the comparison, as long as the baseline and both students use the same set. Record it. |
| `.avi` codec not readable by `cv2` on Kaggle | Step 1.3 catches it. Fallback: convert once with `ffmpeg -i x.avi -c:v libx264 x.mp4` into `/kaggle/working`, keeping the folder tree. |
| Clips are not 50 frames | Stop at step 1. Do not stride without a passing pre-check. |
| A YouTube id is not 11 characters for some clips | The assertion in contract §5 fails. Agree on a rule with person A and update the contract. |
| kd_val is unbalanced after grouping | Accepted within 5 points (contract §5). Otherwise discuss with person A; do not hand-pick clips. |
| Over-fitting (seen on Nexar) | EMA and `best.pt` on KD-val cosine are already in v2. Report the epoch of `best.pt`. |
| Disk limit with the frame cache | Cache in `/tmp` or decode on the fly (contract §10). |
| Low cosine on early frames, or after the accident | Expected (teacher padding; sudden motion). Report the cosine-by-frame and pre/post-accident numbers; do not tune for them. |
| Student folds differ from VAGNet folds | Both read the committed `kd_splits_dota/folds/`; `--write_folds` regenerates and raises on any difference |
| Lower scores in `cross` mode | Expected (domain transfer). Report it as such; don't tune on the other dataset |
| Staging picks up DADA clips in DoTA mode (or the other way round) | Point `DOTA_VIDEO_ROOT` at `dota_videos/` and `DADA_VIDEO_ROOT` at `dada_videos/`; staging asserts unique ids |
| Cost of kfold (5 × about 3.5 h) | Run `official` and `cross` first; kfold only if 5-fold numbers are needed |
