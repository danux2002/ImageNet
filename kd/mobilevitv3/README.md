# Plan B: MobileViTv3 student (person B)

This folder implements [PLAN_KD_MOBILEVITV3.md](../../docs/kd/PLAN_KD_MOBILEVITV3.md) under the rules of [KD_SHARED_CONTRACT.md](../../docs/kd/KD_SHARED_CONTRACT.md). It runs on Kaggle through [notebooks/kd_mobilevitv3_kaggle.ipynb](../../notebooks/kd_mobilevitv3_kaggle.ipynb).

```
v2 (default, --arch v2):
frames uint8 (B,50,256,256,3) RGB -> [0,1] -> (flip to BGR) -> MobileViTv3-S with a gated causal
  temporal shift before every block of layer_2..layer_5 -> GAP (B,50,960) -> LayerNorm
  -> [f_t, f_t - f_(t-1)] (B,50,1920) -> Linear(1920,512) -> GELU -> Dropout(0.2)
  -> z + LSTM(512,512,2, unidirectional, dropout 0.2)(z) -> Linear(512,768)
  = s_norm ;  s = s_norm * std + mean   (teacher scale, (B,50,768))      10.39 M params
v1 (run 1, --arch v1): no shift, no LayerNorm/delta/residual, dropout 0.1   9.89 M params
```

**Run 1 (v1):** KD-val cos 0.7031 (train 0.85), so it over-fits. Cosine by frame was about 0.90 at t=0 and about 0.68 later, so motion is missing. See [RESULTS.md](RESULTS.md) for why v2 changes what it does. Teacher pre-check: **FAIL** (cos about 0.20 vs VideoMAEv2-base), so the stored features come from a fine-tuned teacher.

**DoTA:** the same code runs on DoTA. See [PLAN_KD_DOTA_MOBILEVITV3.md](../../docs/kd/dota/PLAN_KD_DOTA_MOBILEVITV3.md), [notebooks/kd_dota_mobilevitv3_kaggle.ipynb](../../notebooks/kd_dota_mobilevitv3_kaggle.ipynb) (KD training and testing) and [notebooks/kd_dota_stage2_vagnet_kaggle.ipynb](../../notebooks/kd_dota_stage2_vagnet_kaggle.ipynb) (VAGNet Stage 2, shared with MoViNet). The DoTA additions sit behind flags whose defaults are the Nexar behaviour:
- `.avi` videos;
- a flat teacher `<cls>/<id>.npy`;
- `--split_mode grouped`, `--pool_list` and `--toa_dir` in `train.py`;
- `eval_stage1.py`.

Results go in [RESULTS_DOTA.md](RESULTS_DOTA.md).

## 1. Facts established while building this (read before running)

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| 1 | **Route 2 (vendored) is used.** Route 1 (cvnets@d38a116) does not import on Python ≥ 3.10. It uses `collections.MutableMapping`, which was removed in 3.10, and it eagerly imports `pycocotools` and other dataset packages. | Tried locally on Python 3.11 + torch 2.10. | `vendor/mobilevitv3.py` (about 300 lines, licences kept) is the default. |
| 2 | The vendored copy is faithful. | Strict load passes for S/XS/XXS. Against real cvnets (patched to import), the max abs difference is 4.8e-7 on features and < 1e-5 on logits. | The plan's requirements for Route 2 are met. |
| 3 | **The checkpoints expect BGR, not RGB.** cvnets@d38a116 reads images with `cv2.imread` (BGR) and only divides by 255. No mean/std is used. | On 99 ImageNet sample images (one per class), top-1 is S 90.9 % vs 78.8 %, XS 82.8 % vs 73.7 %, XXS 73.7 % vs 63.6 % (BGR vs RGB). | The encoder takes RGB (contract §3) and flips to BGR internally (`channel_order="bgr"`). |
| 4 | **C = 960 for v3-S** (the plan expected 640, which is v3-XS's value). XXS has C = 512. | `conv_1x1_exp` gives `min(4·320, 960)`; checked by a forward pass. | `Linear(960, 512)`. |
| 5 | Cost at 256² is 1.866 GFLOPs per frame for the S encoder (fvcore, multiply-add = 1; the paper says 1.84). The LSTM step and head add 0.005. Totals: S 1.87, XS 1.00, XXS 0.35. | `profile_student.py` | |
| 6 | **The student has 9.89 M params: encoder 4.80 M + FC/LSTM/head 5.09 M.** A 2-layer 512-unit LSTM is about 4.2 M. | `profile_student.py` | Report the total in the table. `--hidden 256` is a cheap ablation if size matters. |
| 7 | The release folder names are `Models/MobileViTv3-v1/results_classification/mobilevitv3_S_e300_7930/` (XS `_7671`, XXS `_7098`). The `*_L2_*`, detection and segmentation checkpoints are not used. | Listing of `Models.zip` (v1.0.0, 457 MB). | `find_checkpoint()` searches for this pattern. |
| 8 | The Kaggle video trees use `train/` and `test/` (features use `training/` and `testing/`). The test negatives are in a separate dataset. | `notebooks/nexar-videomae2-feature-extraction-full-data.ipynb` | `pair_clips` accepts several roots and both naming styles. |
| 9 | The extraction notebook in the repo processed **150-frame (30 fps) videos**, and Stage 2 uses a dataset named `nexar-videomae2-finetuned-features`. | Same notebook, `total_frames = 150`. | Run the teacher pre-check (`precheck_teacher.py`, contract §10) once. `--allow_stride` exists for 150-frame mp4s, but use it only after the pre-check confirms the alignment. |
| 10 | Local CPU (4 threads, fp32) streaming runs at S 12 FPS, XS 17, XXS 28. | `profile_student.py` | The report needs the Kaggle GPU/CPU numbers. |
| 11 | Kaggle run 1: T4 fp32 114 FPS (fp16 autocast 84, slower at batch 1), CPU 4 threads 12.6 FPS. | notebook §11 | |

## 2. Files

| File | Content |
|---|---|
| `backbone.py` | `build_mobilevitv3(variant, ckpt, route="vendor"\|"cvnets"\|"timm")`: (N,3,H,W) RGB [0,1] → (N,C). Strict load, checkpoint search, optional gradient checkpointing, `classify()` for the sanity check. `CausalShift` + `enable_temporal_shift()` (v2): zero-gated online TSM; `forward_stream` carries one cached slice per block. |
| `vendor/` | Route 2 model code plus the Apple and Micron licences. |
| `data.py` | `pair_clips` (pairing report), `make_kd_split` / `write_or_check_split` (contract §4), `NexarKDClips` (uint8 RGB frames, teacher (50,768), key; optional frame cache), `CachedFeatClips`. |
| `model.py` | `MobileViTv3Student`: `forward(clip)`, `forward_stream(frame, state)`, LSTM (main) or a causal windowed transformer (`--temporal tx`, ablation). Phase freezing keeps BatchNorm statistics frozen. Also `build_student` / `load_student`, `V1_CFG` / `V2_CFG` (keys missing from an old checkpoint default to v1, so v1 `best.pt` files still load). |
| `losses.py` | `TeacherStats` (`teacher_stats.npz`), `kd_loss` (cosine + λ·MSE in normalised space, fp32), `KDMetrics` (val cos, MSE norm/raw, cos by frame). |
| `train.py` | Phases 1/2a/2b, per-segment warm-up + cosine, AMP, accumulation, clip 1.0, `best.pt` (KD-val cos) / `last.pt`, `--resume`, time limit, `--feat_cache` / `--init_head`. v2: `--arch`, shift-gate lr group, weight EMA (raw vs EMA evaluated each epoch), ablation-only `--color_jitter` / `--lam_delta`. |
| `tests_causal.py` | Causality (frame 30), stream = full clip, overfit on 8 clips. |
| `export.py` | (50,768) float32 `.npy` for every clip in the teacher's tree, a 5-file reload check, and student-vs-teacher cosine per bucket. |
| `profile_student.py` | Params, GFLOPs per frame (fvcore) and streaming FPS on GPU and CPU. **Named this way on purpose:** a `profile.py` here would shadow the stdlib `profile` module that `cProfile` (imported by torch) needs. |
| `sanity_check.py` | ImageNet top-5 in both channel orders, plus dashcam frames (step 1). |
| `cache_feats.py` | Frozen-encoder (50,C) features for kd_train + kd_val (the phase-1 speed-up). |
| `precheck_teacher.py` | Contract §10: re-extracts 3 clips with VideoMAEv2-base. For 150-frame videos it also tests the 30→10 fps alignments. |
| `diagnose_teacher.py` | Teacher-only reference cosines on KD-val (global mean, per-clip-mean oracle, frame-0 / previous-frame copies, causal running mean) and, optionally, the student export. Shows how much of the target is static vs dynamic. |
| `RESULTS.md` | The report row, the setup facts, and the plots to fill in. |

All scripts run from the repo root, e.g. `python kd/mobilevitv3/train.py ...` (they add the repo root to `sys.path`). The code imports `kd.mobilevitv3.*`; `kd/` has no `__init__.py` on purpose (it is a namespace package), so nothing outside this folder is touched.

## 3. What was verified locally (no Nexar data on this machine)

- Strict load of S/XS/XXS; vendored vs cvnets equivalence; BGR vs RGB on 99 ImageNet images.
- `tests_causal.py` on the real S backbone, CPU fp32:
  - LSTM: frames < 30 differ by 0.0, stream-vs-full 2.6e-8.
  - Transformer: frames < 30 differ by 0.0, stream-vs-full 1.6e-6.
  - Synthetic overfit: cos 0.995.
- End-to-end run on a synthetic Nexar-like tree (two mp4 roots, train/test names, `neg` files, one unmatched file each way), covering:
  - pairing report, split write and identical-check, stats;
  - phases 1 → 2a → 2b (trainable 5.09 → 9.34 → 9.89 M), LR schedule;
  - `best.pt` / `last.pt`, `--resume`;
  - `export.py` (reload identical, recompute 0.0);
  - `cache_feats.py` → `--feat_cache` → `--init_head`;
  - `profile_student.py --ckpt`.
- v2 (CPU): causality with random non-zero shift gates (frames < 30 differ by 0.0), stream-vs-full 1.1e-6, synthetic overfit 0.998; no leakage between clips of one batch (0.0); v1 checkpoint loads and streams (2e-8); train → resume → export → tests → profile on the synthetic tree; gates train only from phase 2a (layer4/5) / 2b (layer2/3).
- **Not verified:** anything on real Nexar data or a GPU. That includes AMP/GradScaler on CUDA, GPU memory at batch 2 × 50 frames once the backbone is unfrozen, the real overfit test, and the teacher pre-check. The notebook's smoke run covers these.

## 4. On Kaggle (summary; details in the notebook)

1. Push the branch, attach the inputs (10 fps mp4s, teacher features, MobileViTv3 weights) and turn on GPU + internet.
2. `SMOKE = True`, Run All. Check:
   - sanity check: BGR wins and gives sensible classes;
   - the pairing report: counts per bucket, frame counts of 50;
   - the KD split is written (or matches person A's copy);
   - the three tests pass;
   - two smoke epochs run, export and profile work.
3. Commit `kd_splits/kd_train.txt` and `kd_val.txt` (download them from `/kaggle/working/kd_mobilevitv3/kd_splits/`), unless person A has already committed them.
4. `SMOKE = False`, then **Save & Run All**. Training takes about 30 epochs. If the session ends, attach this notebook's output as an input, set `RESUME_FROM` to its `last.pt`, and run again.
5. Export, publish `nexar-student-feat-mobilevitv3-s` (`PUBLISH = True`), profile, then Stage 2 with the teacher baseline's exact flags (`RUN_STAGE2 = True`).
6. Paste the printed row into `RESULTS.md` together with `cos_by_frame.png` and `training_curves.png`.

If you hit CUDA OOM once the backbone is unfrozen: set `GRAD_CKPT = 1`, or set `BATCH, ACCUM = 1, 8`. (v2 keeps a few extra activations for the shift, roughly 0.3 GB at batch 2.)

## 5. DoTA and DADA: evaluation modes (contract `docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md` §12, `docs/kd/dada/PLAN_KD_MOBILEVITV3_DADA.md` 1b)

VAGNet is evaluated with 5-fold cross-validation, so a student distilled on `train_split.txt` would have seen clips that land in a CV test fold. Each KD notebook run therefore uses one `MODE`:

| `MODE` | student trained on | Stage-1 test | Stage 2 (`notebooks/kd_mobilevitv3_stage2_modes_kaggle.ipynb`) |
|---|---|---|---|
| `official` | `train_split.txt` | `test_split.txt` | `RUN = "<ds>_official"`: train_split → test_split |
| `kfold` (`FOLD` 1..5) | grouped fold-k train clips | fold-k test clips | `RUN = "<ds>_kfold"`, then `--aggregate` |
| `cross` | all of this dataset | all of the other dataset | `RUN = "dota_to_dada"` / `"dada_to_dota"`: `train_cross_dataset.py`, VAGNet trained on all of this dataset, tested on all of the other |

The `cross` Stage 2 is the supervisor's cross-dataset protocol ([guide](../../docs/cross_dataset/CROSS_DATASET_GUIDE.md); `train_cross_dataset.py` is copied unchanged from `GayashanKavishka/ImageNet`). It replaces the 5-fold CV inside the test dataset that the older plans (contract §12, DADA plan 1b) describe. Both datasets' features of a row come from the same student, so the exports (KD and no-KD) contain `training/` (this dataset) and `testing/` (the other one).

Notebooks: `notebooks/kd_dota_mobilevitv3_kaggle.ipynb` (DoTA), `notebooks/kd_mobilevitv3_dada_kaggle.ipynb` (DADA), both built from one template. Each run: folds → staging (`kd/dada/stage_dada.py`) → KD split (DoTA grouped by YouTube id, DADA `--split_mode class_pn` = MoViNet's order) → tests → training → export → Stage-1 test (`kd/movinet/stage1_test_metrics_cell.py`, shared with MoViNet) → Stage-2 input check → no-KD control (`make_nokd_ckpt.py` + `export.py`) → publish → report row.

Shared files copied byte-identical from `gayashan/kd-dada-movinet`: `kd/dada/stage_dada.py`, `kd/dota_stage2/folds.py`, `kd/dota_stage2/stage2_dota.py`, `kd/movinet/stage1_test_metrics_cell.py`. Folds (`kd_splits_{dota,dada}/folds/`) and KD splits (`kd_splits_{dota,dada}[_<RUN_TAG>]/`) are written by whoever runs first and must be committed; the other side's runs check against them.

`notebooks/kd_d{o,a}ta_stage2_vagnet_kaggle.ipynb` (the simple `cross_validate_*.py` cells) remain as the paper-style reference; for a student trained on `train_split.txt` their numbers are optimistic.

## 6. No-KD baseline (standalone, Nexar / DoTA / DADA)

MobileViTv3 counterpart of `kd/movinet/no-KD-script.py`: the same student `train.py` builds (S, v2), ImageNet backbone, head seeded with 42, **no distillation**, on the teacher's scale with the kd_train `teacher_stats.npz` (taken from the matching KD run's output if attached, else recomputed with the same split rule). `make_nokd_ckpt.py` builds it without a trained checkpoint (`--variant/--arch` instead of `--like`; the config equals a KD run's `student_cfg`), and `export.py` exports it unchanged.

* `notebooks/nokd_mobilevitv3_kaggle.ipynb`: `DATASET` = `nexar` | `dota` | `dada`, `MODE` as in section 5 (`nexar`: `official`). No training (~1 h export). Publishes `<ds>-student-feat-mobilevitv3-s-nokd[-<run tag>]`, the same slug as the KD notebooks' `RUN_NOKD`, so set `RUN_NOKD = False` there when this notebook made it. In `cross` mode it exports both datasets; an older testing-only export cannot be used for the cross-dataset Stage 2.
* DoTA / DADA Stage 2: `kd_mobilevitv3_stage2_modes_kaggle.ipynb`, `ROWS = ["mvt3_nokd"]` (finds the slug, or this notebook's output `nokd_mobilevitv3_<ds>[_<tag>]/nokd_S_v2`).
* Nexar Stage 2: `notebooks/nexar_stage2_vagnet_nokd_kaggle.ipynb` (`train_nexar.py`, 20 epochs, 10 fps; teacher / KD rows optional for the same session).

KD effect = KD − no-KD; share of the gap closed = (KD − no-KD) / (teacher − no-KD).
