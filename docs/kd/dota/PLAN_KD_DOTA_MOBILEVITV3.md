# Plan B (DoTA): distilling VideoMAE-V2 into MobileViTv3

**Owner:** person B · **Branch:** `kd/dota-mobilevitv3` (from the Nexar MobileViTv3 branch) · **Folder:** `kd/mobilevitv3/` · **Notebook:** `notebooks/kd_dota_mobilevitv3_kaggle.ipynb`

Before you start, read [KD_SHARED_CONTRACT_DOTA.md](KD_SHARED_CONTRACT_DOTA.md). It fixes the paths, teacher features, the grouped split, export and the report table. Plan A (MoViNet on DoTA) runs in parallel.

## 1. Goal

Train the same MobileViTv3-S student that was built for Nexar on DoTA: 50 raw frames (10 fps) in, a **(50, 768)** causal feature matrix out, matching the DoTA VideoMAE-V2 teacher. Export the features for every DoTA clip and retrain VAGNet with `train_dota.py` (Stage 2) to compare with the teacher.

There is no new model work. The student, backbone and training recipe are the Nexar ones. The work is data wiring, one split change, and the runs.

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

## 4. Kaggle inputs to attach

| Input | Kaggle dataset |
|---|---|
| DoTA videos | `uom180668d/dota-dada-videos` (uses `dota_videos/`) |
| DoTA metadata for Stage 2 | `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m` (`obj_feat/`, `frames_stats/`, `toas/`, `splits_dota/`, `obj_idx_to_labels.json`) |
| Teacher features | `vipooshanvip/dota-videomae2-feat-no-ego` (contract §3) |
| MobileViTv3 weights | the private Kaggle dataset you uploaded for Nexar |

Leave the paths in the CONFIG cell empty to auto-detect them; set one by hand only if detection fails.

## 5. Steps

### Step 0: Teacher features (done)
The teacher is `vipooshanvip/dota-videomae2-feat-no-ego` (contract §3). Run the pre-check once (`RUN_PRECHECK = True`) and write the result in contract §11.

### How to run (two notebooks)
1. `notebooks/kd_dota_mobilevitv3_kaggle.ipynb`: steps 1–5 below (KD training and KD testing, export, publish). Smoke run first (`SMOKE = True`), then Save & Run All.
2. `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`: step 6 (VAGNet training and testing on the teacher and the student export).

### Step 1: Paths, pairing, path check (about 1 h)
1. Run the CONFIG cell. Check `paths.json`.
2. Run `pair_clips` with `DOTA_VIDEO_ROOT` and `DOTA_TEACHER_ROOT`. Check:
   - the counts per bucket, with 0 rejected;
   - every video has **50 frames** (if not, stop: contract §4);
   - there are no `npy without mp4` or `mp4 without npy` entries, or you know why there are.
3. Decode one full `.avi` with `decode_clip` and look at frames 0, 25 and 49 (colours, aspect).
4. Run the contract §3 path check for the teacher tree.

### Step 2: Split, statistics, pre-check (about 1 h)
1. Build the KD pool (paired training clips in `train_split.txt`) and run `make_kd_split_grouped`. Check the `stem[11] == "_"` assertion and the class balance (contract §5).
2. If person A has not committed `kd_splits_dota/` yet, commit yours and post the SHA-256. Otherwise yours must match theirs (the code raises if not).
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
1. Check: all clips are written, the 5-file reload matches, and the cosine and MSE per bucket are printed. The testing buckets go into the "Test cos" column.
2. Run the contract §3 Stage-2 input check against `feat_S` (notebook section 11).
3. Publish `feat_S` as the Kaggle dataset `dota-student-feat-mobilevitv3-s`.

### Step 6: Stage 2 (`notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`)
1. Attach the metadata, the teacher and `dota-student-feat-mobilevitv3-s`. Keep `MODE = "fixed"`, `NUM_EPOCHS = 20`, `ENV = "pinned"` (contract §8).
2. The notebook runs the teacher row first, then the student, through `kd/dota_stage2/stage2_dota.py`, after checking that both use exactly the same clips.
3. Record the best AP, the mTTA at that epoch, and the mean AP over the 20 epochs (section 6 of the notebook), plus `MODE` and `ENV`, in `RESULTS_DOTA.md` and contract §11 (teacher row).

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
