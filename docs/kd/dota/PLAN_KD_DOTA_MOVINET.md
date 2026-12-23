# Plan A (DoTA): distilling VideoMAE-V2 into MoViNet

**Owner:** person A · **Branch:** `kd/dota-movinet` (from `gayashan/Knowladge-dist`) · **Folder:** `kd/movinet/` · **Notebook:** `notebooks/kd_dota_movinet_kaggle.ipynb`

Before you start, read [KD_SHARED_CONTRACT_DOTA.md](KD_SHARED_CONTRACT_DOTA.md). It fixes the paths, teacher features, the grouped split, export and the report table. Plan B (MobileViTv3 on DoTA) runs in parallel.

## 1. Goal

Train the same MoViNet-A0-stream student that was built for Nexar on DoTA: 50 raw frames (10 fps) in, a **(50, 768)** causal feature matrix out, matching the DoTA VideoMAE-V2 teacher. Export the features for every DoTA clip and retrain VAGNet with `train_dota.py` (Stage 2) to compare with the teacher.

There is no new model work. The student and training recipe are the Nexar ones. The work is data wiring, one split change, and the runs.

### 1b. Evaluation modes (contract §12)

The notebook runs one of three protocols, set by `MODE` in the CONFIG cell. Each one is leakage-free under VAGNet's 5-fold evaluation.

| `MODE` / `RUN_TAG` | Student trained on | Stage-1 test on | Stage 2 |
|---|---|---|---|
| `official` | DoTA `train_split.txt` | DoTA `test_split.txt` | `stage2_dota.py --mode fixed` (steps 1–6 below, as before) |
| `kfold` / `fold{k}` | grouped fold-k train clips | fold-k test clips | `stage2_dota.py --mode fold --fold k`, k = 1..5, then `--aggregate` |
| `cross` / `dota_to_dada` | **all** DoTA | **all** DADA | `cross_validate_dada.py` on DADA (teacher the same way) |
| `cross` / `dada_to_dota` | (MoViNet trained on all DADA, from the DADA plan) | **all** DoTA | `stage2_dota.py --mode fold`, k = 1..5, on DoTA |

- **The same steps run in every mode.** Only the lists that staging gets and the Stage-2 command change (§5b).
- **Suggested order:** `official` → `cross` → `kfold`. `kfold` costs five trainings.
- **The kfold folds are grouped by source video** (`stem[:11]`). They are committed once in `kd_splits_dota/folds/`, so the student folds and the VAGNet folds are the same files. They are not the paper's ungrouped folds.

## 2. What carries over from Nexar unchanged

| Item | Value (from `kd/movinet/README.md`) |
|---|---|
| Backbone | `movinets` port (Atze00/MoViNet-pytorch), A0, `causal=True`, Kinetics-600 weights |
| Input | 172×172 squash-resize, RGB, `--input_norm` = whatever won the Nexar top-5 sanity check (write it down in `RESULTS_DOTA.md`) |
| Head | per-frame spatial mean → LayerNorm(C) → Linear(C,768) → GELU → Linear(768,768) |
| Loss / selection | cosine + λ·MSE (λ = 1), best KD-val cosine |
| Phases | epoch 1 backbone frozen (head lr 1e-3), then everything trainable (backbone 1e-4, head 1e-3), 30 epochs |
| Batch | 4 clips, AMP, no gradient checkpointing (stateful causal buffers) |
| Profile | copy the Nexar params, GFLOPs per frame and FPS into the DoTA table; do not re-measure |

## 3. Code changes (all inside `kd/movinet/`, Nexar defaults unchanged)

**Staging makes the data changes smaller.** In every mode, `kd/dada/stage_dada.py` (contract §12) links videos **and** teacher features into `$STAGE/{videos,feats}/{training,testing}/{cls}/<id>`, which is the Nexar tree layout. The existing `pair_clips`/`split_of`/`cls_of` read it unchanged. So the flat-teacher indexing and `--pool_list` that this plan used to need are no longer required: staging already applies `train_split.txt` or the fold lists.

| File | Change |
|---|---|
| `data.py` | `.avi` is already in `VIDEO_EXTS`. Add `make_kd_split_grouped()` verbatim from contract §5. (No flat-teacher indexing: the staged teacher is a tree.) |
| `prepare.py` | `--split_mode {class,grouped}` (default `class` = Nexar). Pass `--splits_dir $SPLIT_DIR` (`kd_splits_dota` in `official`, `kd_splits_dota_<RUN_TAG>` otherwise). It still writes `pairs.csv` and `teacher_stats.npz` (computed on that mode's kd_train). |
| `train.py` | `--toa_dir PATH` for the pre/post-accident cosine (contract §6), logged per epoch. `--init_from CKPT` for the transfer ablation (§5, step 7). |
| `export.py` | Also print the normalised MSE per bucket (contract §7). Everything else is unchanged; it already writes the teacher's tree and prints the cosine per split. |
| `teacher_check.py`, `tests_causal.py`, `profile_speed.py` | No change. |
| `RESULTS_DOTA.md` | New: the contract §9 row, the setup facts and the plots. |
| `notebooks/kd_dota_movinet_kaggle.ipynb` | Copy of `kd_movinet_kaggle.ipynb`, with the contract §2 CONFIG cell (including `MODE`/`FOLD`/`CROSS_DIR`), the §3 path check, a staging cell, the Stage-1 test cell (`stage1_test_metrics_cell.py`) and the Stage-2 cell chosen by `MODE`. |
| Shared, agreed with person B (contract §12) | `kd/dota_stage2/folds.py` (`make_folds_grouped`), `stage2_dota.py --write_folds` / `--mode fold` / `--aggregate`, `stage_dada.py --test_video_root` / `--test_feat_root` / `--group11`. Whoever writes them first, the other reviews. |

`--mp4_root` and `--feat_root` always point at `$STAGE/videos` and `$STAGE/feats`. For staging, set `DOTA_VIDEO_ROOT` to the `dota_videos` folder, not the dataset root, so DADA clips are not picked up. In `cross` mode, set `DADA_VIDEO_ROOT` to `dada_videos/` in the same way.

Check `_norm_stem()` in `data.py`: it strips a trailing `-neg`/`_neg`. DoTA negatives look like `...-neg-2-0`, so nothing is stripped, and the exported files keep the teacher's names because the export uses the feature relpath. Confirm in the pairing report that the counts are not lower than the number of files.

## 4. Kaggle inputs to attach

| Input | Kaggle dataset |
|---|---|
| DoTA videos | `uom180668d/dota-dada-videos` (uses `dota_videos/`) |
| DoTA metadata for Stage 2 | `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m` (`obj_feat/`, `frames_stats/`, `toas/`, `splits_dota/`, `obj_idx_to_labels.json`) |
| Teacher features | `vipooshanvip/dota-videomae2-feat-no-ego` (contract §3) |
| `cross` mode only: DADA | the same `dota-dada-videos` dataset (`dada_videos/`), the DADA VideoMAE-V2 features (`DADA VideoMAE2 Feature No Ego`) and the DADA metadata (`DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s`) |

Turn internet on for `pip install git+https://github.com/Atze00/MoViNet-pytorch.git` and `fvcore`. Ask person B for access to the two `uom180668d` datasets if they are private. Leave the paths in the CONFIG cell empty to auto-detect them; set one by hand only if detection fails.

## 5. Steps

### Step 0: Teacher features (done)
The teacher is `vipooshanvip/dota-videomae2-feat-no-ego` (flat layout, contract §3). Person B has written the shared Stage-2 runner and notebook (`kd/dota_stage2/`, `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`), and person B's `notebooks/kd_dota_mobilevitv3_kaggle.ipynb` shows the input auto-detection to copy into your notebook. If person B has committed `kd_splits_dota/`, your split must match it.

### Step 1: Paths, pairing, path check (about 1 h)
1. Run the CONFIG cell (set `MODE`, `FOLD`, `CROSS_DIR`). Check `paths.json`.
2. **Folds** (once per team, before the first `kfold` run): `python kd/dota_stage2/stage2_dota.py --meta_root $DOTA_META_ROOT --write_folds kd_splits_dota/folds`. Commit the files and post the SHA-256. Later runs check against them.
3. **Stage** with the mode's lists (contract §12 table). For example, `official`:
   ```bash
   python kd/dada/stage_dada.py --video_root $DOTA_VIDEO_ROOT --feat_root $DOTA_TEACHER_ROOT \
       --train_split $DOTA_META_ROOT/splits_dota/train_split.txt \
       --test_split  $DOTA_META_ROOT/splits_dota/test_split.txt --out $STAGE --mode symlink
   ```
   - `kfold`: use `--train_split $FOLDS_DIR/fold_${FOLD}_train.txt --test_split $FOLDS_DIR/fold_${FOLD}_test.txt --group11`.
   - `dota_to_dada`: use `--train_split <DoTA split.txt> --test_split <DADA split.txt> --test_video_root $DADA_VIDEO_ROOT --test_feat_root $DADA_TEACHER_ROOT`.

   The staging report must show 0 missing, 0 overlap, 50 frames and (50, 768).
4. Run:
   ```bash
   python kd/movinet/prepare.py --mp4_root $STAGE/videos --feat_root $STAGE/feats \
       --out_dir $OUT_ROOT --splits_dir $SPLIT_DIR --split_mode grouped
   ```
   Check:
   - the counts per bucket;
   - video frame counts: all **50** (if not, stop: contract §4);
   - no unmatched files, or you know why there are some;
   - the KD split sizes, the class balance and the `stem[11] == "_"` assertion (contract §5).
5. Decode one full `.avi` with `decode_clip` and look at frames 0, 25 and 49.
6. Run the contract §3 Stage-2 input check for the teacher.

### Step 2: Split, pre-check (about 30 min)
1. If person B has not committed `$SPLIT_DIR` for this `RUN_TAG` yet, commit yours and post the SHA-256. Otherwise yours must match theirs (`make_kd_split` raises if not; do the same in the grouped version).
2. Run `teacher_check.py --pairs .../pairs.csv --n 3`, unless person B already did. Record the result.
3. Run the top-5 sanity check from the Nexar notebook on one DoTA clip with the Nexar `INPUT_NORM`. The classes should still look like driving.

### Step 3: Tests on DoTA (about 30 min)
```bash
python kd/movinet/tests_causal.py --variant a0
python kd/movinet/tests_causal.py --variant a0 --overfit \
    --pairs $OUT_ROOT/pairs.csv --stats $OUT_ROOT/teacher_stats.npz --splits_dir $SPLIT_DIR
```
Causality, stream equals full clip, and the overfit on 8 real DoTA clips (cosine > 0.95). Do not start the long run until all three pass.

### Step 4: Training
```bash
python kd/movinet/train.py --pairs $OUT_ROOT/pairs.csv \
    --stats $OUT_ROOT/teacher_stats.npz --splits_dir $SPLIT_DIR \
    --out_dir $OUT_ROOT/a0 --variant a0 --epochs 30 \
    --input_norm <Nexar value> --toa_dir $DOTA_META_ROOT/toas \
    --cache_dir /kaggle/working/frame_cache
```
- The same 30 epochs and phases as on Nexar, so the recipe is identical across datasets.
- Frame cache: about 4.4 MB per clip at 172². Check the size against the 20 GB limit (contract §10); if it is too large, use `/tmp/frame_cache`.
- A healthy run looks like Nexar: the validation cosine jumps in epoch 1 (frozen backbone) and then climbs slowly. Early frames are lower (zero padding in the student, frame-0 padding in the teacher).
- If the 12 h limit is hit: attach the output, `--resume .../a0/last.pt`.

### Step 5: Export and Stage-1 test result
```bash
python kd/movinet/export.py --ckpt $OUT_ROOT/a0/best.pt \
    --pairs $OUT_ROOT/pairs.csv --out $OUT_ROOT/feat_a0
```
1. Check:
   - all clips are written, and the number of `testing/` files equals the number of eval clips staging found;
   - the 5-file reload matches;
   - the cosine and MSE per bucket are printed.
2. **Stage-1 test (required before Stage 2):** run `kd/movinet/stage1_test_metrics_cell.py` with these paths:
   - `FEAT_ROOT=$STAGE/feats`
   - `STUDENT_ROOT=$OUT_ROOT/feat_a0`
   - `STATS=$OUT_ROOT/teacher_stats.npz`
   - `SPLITS_DIR=<repo>/$SPLIT_DIR`

   It reports kd_val and testing (all / positive / negative). "Testing" is the mode's eval set (contract §7). Put the result into the "Test cos" column of this `RUN_TAG`'s row.
3. Run the contract §3 Stage-2 input check against `feat_a0` (`kd/dota_stage2/stage2_dota.py ... --prepare_only`). In `dota_to_dada` mode, check against the DADA metadata instead.
4. Publish `feat_a0` as the Kaggle dataset `dota-student-feat-movinet-a0-<RUN_TAG>` (`official` keeps the name `dota-student-feat-movinet-a0`).

### Step 6: Stage 2 (`notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`, shared)
1. Attach the metadata, the teacher and `dota-student-feat-movinet-a0`, and set `RUNS["movinet_a0"] = ""`. If person B has already run the teacher row with the same `MODE` / `NUM_EPOCHS` / `ENV`, set `RUNS["teacher_videomae2"]` to the teacher path anyway (the clip-list check needs it), and reuse person B's teacher numbers instead of re-training if you want to save time.
2. Keep `NUM_EPOCHS = 20` and `ENV = "pinned"` (contract §8). The Stage-2 mode follows the KD `MODE` (step 6b).
3. Record the best AP, the mTTA at that epoch, and the mean AP over the 20 epochs.

### Step 6b: Stage 2 per mode (contract §12)

| KD `MODE` / `RUN_TAG` | Stage-2 runs | Teacher baseline |
|---|---|---|
| `official` | `stage2_dota.py --mode fixed` on `feat_a0` (step 6 as written) | `--mode fixed` on the teacher, once |
| `fold{k}` | `stage2_dota.py --mode fold --fold k --folds_dir kd_splits_dota/folds --feat_root $OUT_ROOT/feat_a0`, one per fold run. After fold 5, run `--aggregate` over the five out dirs to get the mean ± std | `--mode fold` k = 1..5 on the teacher, once (shared with `dada_to_dota`) |
| `dota_to_dada` | `stage_dada.py --flatten $OUT_ROOT/feat_a0`, then `cross_validate_dada.py` (DADA's grouped 5-fold) with `--img_dataset_path` set to the flat view and DADA's metadata flags | the same command on the DADA teacher |
| `dada_to_dota` | the DADA plan's MoViNet trained on all DADA exports all DoTA clips; `stage2_dota.py --mode fold`, k = 1..5, on that export, then `--aggregate` | the kfold teacher runs |

**kfold workflow:**
1. Fold k is one Kaggle session: steps 1–5 plus its Stage-2 run, with `FOLD = k`.
2. Student k only ever sees fold-k train clips (90/10 grouped `kd_train`/`kd_val`). Its fold-k test clips are new to both student k and VAGNet.
3. Fold k's VAGNet trains on in-sample student features and tests on out-of-sample ones. That is the deployment case: a trained student applied to new videos.

### Step 7: Ablations (only if time allows, in this order)
1. **Transfer from Nexar:** `--init_from` the Nexar A0 `best.pt`, same recipe. This is only meaningful if both teachers come from the same checkpoint (contract §3).
2. Backbone frozen for the whole run (`--freeze_epochs 30`) vs full fine-tune.
3. A1 vs A0.
4. λ ∈ {0.5, 1, 2}.

## 6. Done when

- [ ] The teacher features are fixed (contract §3), and the pre-check result is recorded.
- [ ] The Nexar tests still pass after the code changes.
- [ ] The DoTA pairing report shows 50 frames everywhere, and the §3 path check passes for the teacher.
- [ ] `kd_splits_dota/` is committed and identical for both people.
- [ ] All three tests pass on DoTA, including the overfit test.
- [ ] `best.pt` is saved and the KD-val cosine is reported.
- [ ] The export is published, the path check passes on it, and the test-bucket cosines are recorded.
- [ ] Stage 2 is done with the teacher's exact flags, with best AP, mTTA and mean AP.
- [ ] The MoViNet row and the pre/post-accident cosine are in `kd/movinet/RESULTS_DOTA.md`.
- [ ] **Modes (contract §12)**, for each mode run:
  - [ ] the staging report passed (0 missing, 0 overlap; kfold: no source video on both sides);
  - [ ] the Stage-1 test row was filled before Stage 2;
  - [ ] Stage 2 ran with the teacher under the same protocol.
- [ ] kfold only: `kd_splits_dota/folds/` is committed with its SHA, all 5 folds are run, and the mean ± std row is filled.
- [ ] cross only: `dota_to_dada` is done, and so is `dada_to_dota` (with the DADA plan's export).
- [ ] Nothing is edited outside `kd/movinet/`, `kd_splits_dota*/` and `notebooks/kd_dota_movinet_kaggle.ipynb`, plus the shared files agreed in contract §12 (`kd/dota_stage2/`, `kd/dada/stage_dada.py`).

## 7. Risks and what to do

| Risk | Mitigation |
|---|---|
| No DoTA VideoMAE-V2 features exist | Option B extraction (contract §3); coordinate with person B. |
| `.avi` codec not readable by `cv2` on Kaggle | Step 1.3 catches it. Fallback: convert once with `ffmpeg -i x.avi -c:v libx264 x.mp4` into `/kaggle/working`, keeping the folder tree. |
| Clips are not 50 frames | Stop at step 1. MoViNet's causal buffers need the true frame order; do not pad or truncate silently (`decode_clip` does that unless `strict=True`, so use `strict=True` for DoTA). |
| A YouTube id is not 11 characters for some clips | The assertion in contract §5 fails. Agree on a rule with person B and update the contract. |
| kd_val is unbalanced after grouping | Accepted within 5 points (contract §5). Otherwise discuss with person B. |
| Causal buffers leak between clips | `forward_norm()` resets them, and the tests catch mistakes. Re-run the tests on DoTA. |
| Disk limit with the frame cache | `/tmp` cache or no cache (contract §10). |
| Low cosine on early frames, or after the accident | Expected. Report the cosine-by-frame and pre/post-accident numbers; do not tune for them. |
| Student folds differ from VAGNet folds | Both read the committed `kd_splits_dota/folds/`; `--write_folds` regenerates and raises on any difference |
| Lower scores in `cross` mode | Expected (domain transfer). Report it as such; don't tune on the other dataset |
| Staging picks up DADA clips in DoTA mode (or the other way round) | Point `DOTA_VIDEO_ROOT` at `dota_videos/` and `DADA_VIDEO_ROOT` at `dada_videos/`; staging asserts unique ids |
| Cost of kfold (5 trainings) | Run `official` and `cross` first; kfold only if 5-fold numbers are needed |
