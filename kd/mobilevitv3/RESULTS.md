# MobileViTv3 student: results

Fill this in from the Kaggle run (notebook section 13 prints the row). Same columns as contract §9.

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | MAE ↓ | RMSE ↓ | R² ↑ | MAE 0–1 s | MAE 1–2 s | MAE 2–H s | AP ↑ | mTTA ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MobileViTv3 (v1, run 1) | S | 0.7031 | 0.7673 | | | | | | | | | 9.89 | 1.87 | 114 | 12.6 |
| MobileViTv3 (v2) | S | 0.7155 | 0.7376 | | | | | | | | | 10.39 | 1.87 | 93 | 12.4 |

GPU used for FPS: Tesla T4 (fp32; fp16 autocast was slower at batch 1: 83.8). CPU: Kaggle, 4 threads, fp32. Batch 1, streaming, 20 warm-up iterations discarded.

Executed notebooks: [run 1 (v1)](../../notebooks/kd_mobilevitv3_runs/run1_v1.ipynb) and [run 2 (v2)](../../notebooks/kd_mobilevitv3_runs/run2_v2.ipynb).

## Setup (record for the report)

| Item | Value |
|---|---|
| Backbone route | 2 (vendored `kd/mobilevitv3/vendor`, strict load, max abs diff vs cvnets < 1e-5) |
| Checkpoint | MobileViTv3 v1.0.0 `Models/MobileViTv3-v1/results_classification/mobilevitv3_S_e300_7930/checkpoint_ema_best.pt` |
| Input | 256×256, whole frame squash-resized (cv2 INTER_AREA), RGB → BGR inside the encoder, [0,1], no mean/std |
| Pooled feature size C | 960 |
| Params | encoder 4.80 M + FC/LSTM/head 5.09 M = 9.89 M |
| GFLOPs / frame (fvcore, MAC = 1) | 1.866 encoder + 0.005 head/LSTM = 1.87 |
| Teacher pre-check (contract §10) | **FAIL**: per-frame cos vs `OpenGVLab/VideoMAEv2-base` 0.196 / 0.193 / 0.223 on 3 clips (native 50-frame alignment). The stored features are not the frozen base model, most likely a fine-tuned VideoMAE-V2 (dataset `nexar-videomae2-finetuned-features`). Reported to person A. Both students and the Stage-2 baseline use the same features, so the comparison is still fair. |
| Frame source | native 10 fps, 50 frames (`nexar-videos-trimmed-v2-5s-10fps`, 2842 mp4); all 748/750/672/672 clips paired |
| Training (v1) | 30 epochs, phases 3/5/22, batch 2 × accum 4, AMP, λ = 1.0, seed 42; best epoch 18; about 3.5 h on a T4 |
| KD split | kd_train 1348 (673 pos / 675 neg) / kd_val 150 (75 / 75) (identical to person A's: ____) |
| Teacher stats | 67 400 frames, mean abs mean 0.2275, mean std 0.4247, min std 0.125 |

## Run 1 (v1) → v2

Run 1 (v1 architecture: GAP → FC → 2-layer LSTM → head):
- KD-val cos **0.7031** at epoch 18. It plateaued at about 0.70 from epoch 12, while train cos rose to 0.85, so the model over-fits.
- Cosine by frame was about 0.90 at t = 0 and about 0.67–0.69 from t ≈ 10 on.
- Export student-vs-teacher cos: train neg 0.810 / pos 0.791; test neg 0.761 / pos 0.690.

Reading: the per-frame pooled vector carries the scene, but not the motion the (fine-tuned) teacher encodes over its 16-frame window. The gap is largest for test positives (accidents = motion).

**Run 2 (v2, `--arch v2`):**
- Best KD-val cos **0.7155**, normalized MSE **0.7376**, at epoch 13 using EMA weights (versus v1 0.7031 / 0.7673 at epoch 18).
- Export student-vs-teacher cos: train neg 0.841 / pos 0.825; test neg 0.765 / pos 0.700. All 2,842 clips were exported; causality and stream/full equivalence checks passed.
- Profile: Tesla T4 fp32 **93.4 FPS** (reported as 93 in the table; fp16 autocast 72.0 FPS); CPU, 4 threads, fp32 **12.4 FPS**. Model size 10.39 M parameters and 1.871 GFLOPs/frame.
- Validation cosine peaks around epoch 13 and then declines while training cosine continues upward, indicating overfitting after the selected checkpoint. The teacher diagnostic's previous-frame-copy reference is 0.9079 cosine, showing strong temporal redundancy in these targets; it is a teacher-only diagnostic, not student performance.
- The Stage-2 TTA regression was not run, so the MAE / RMSE / R² columns are intentionally blank. The VAGNet classification run (AP / mTTA) was done afterwards: see the section below. `RUN_PRECHECK = False` in this run; the earlier teacher pre-check failed (see setup table), so these results measure imitation of the attached feature dataset and do not validate its alignment with the intended frozen VideoMAEv2-Base teacher.

v2 changes (`--arch v2`, default):
1. A gated causal temporal shift (online TSM) before each block of layer_2..layer_5, on 1/8 of the channels and on the residual branch only. The gates start at zero, so v2 starts exactly as the ImageNet model. It stays causal and streamable.
2. LayerNorm on the pooled features, plus delta input `[f_t, f_t − f_(t−1)]`.
3. Residual LSTM `z + LSTM(z)`.
4. Dropout 0.2 and LSTM inter-layer dropout 0.2.
5. Weight EMA 0.998. Each epoch evaluates raw and EMA weights, and the better one becomes best.pt.

Unchanged: loss, λ, split, stats, epochs, phases, lrs, input size.
`diagnose_teacher.py` gives teacher-only reference cosines on KD-val (for example the per-clip-mean oracle), which show how much of the target is static scene vs dynamics.

| Run | KD-val cos | MSE (norm) | best epoch | notes |
|---|---|---|---|---|
| v1 | 0.7031 | 0.7673 | 18 | [run notebook](../../notebooks/kd_mobilevitv3_runs/run1_v1.ipynb) |
| v2 | 0.7155 | 0.7376 | 13 (EMA) | [run notebook](../../notebooks/kd_mobilevitv3_runs/run2_v2.ipynb); TTA regression not run |

## Stage 1 on the test clips and VAGNet classification (added after run 2)

Full write-up for the supervisor: [MobileViTv3_Knowledge_Distillation_Experiment_Summary.docx](../../docs/kd/reports/MobileViTv3_Knowledge_Distillation_Experiment_Summary.docx) (PDF next to it).

Stage 1, v2 student against the stored teacher features on the 1,344 test clips ([notebook](../../notebooks/kd_mobilevitv3_runs/run2_v2_stage1_test_eval.ipynb); MoViNet measured on the same clips):

| Student | cos | MSE (norm) | cos, accident clips | cos, normal clips |
|---|---|---|---|---|
| MobileViTv3-S (v2) | 0.7322 | 0.6879 | 0.6998 | 0.7645 |
| MoViNet-A0 | 0.7643 | 0.6331 | 0.7346 | 0.7941 |

VAGNet classification (original `train_nexar.py`, student features, 20 epochs, same command for both students; the trainer keeps the best epoch by **test** AP). Notebooks in [notebooks/kd_stage2_classification_runs/](../../notebooks/kd_stage2_classification_runs/):

| Student | best AP | mTTA at best (s) | average AP over 20 epochs |
|---|---|---|---|
| MobileViTv3-S (v2) | 79.43 (epoch 9) | 4.33 | 77.52 |
| MoViNet-A0 | 79.11 (epoch 4) | 4.49 | 77.14 |
| MobileViTv3-S (v2) no-KD | | | |

No-KD row: same student, ImageNet backbone, seeded random head, no distillation ([nokd_mobilevitv3_kaggle.ipynb](../../notebooks/nokd_mobilevitv3_kaggle.ipynb) with `DATASET = "nexar"`, then [nexar_stage2_vagnet_nokd_kaggle.ipynb](../../notebooks/nexar_stage2_vagnet_nokd_kaggle.ipynb)). Its Stage-1 test cosine goes in a "no-KD" line of the Stage-1 table above. KD effect = KD − no-KD; share of the gap closed = (KD − no-KD) / (teacher − no-KD).

For reference the paper reports 81.25 / 4.69 s for the VideoMAE-V2 teacher. AP moves by about ±1.1 from epoch to epoch in both runs, so the 0.32 difference between the students is not meaningful. This is the classification run, not the TTA regression, so the AP / mTTA columns of the main table at the top stay blank.

## Plots
- `cos_by_frame.png`: KD-val cosine by frame index (early frames use padded teacher windows)
- `training_curves.png`

## Deviations from the plan
- Route 2 instead of Route 1: cvnets@d38a116 does not import on Python ≥ 3.10.
- BGR input: the checkpoint was trained on BGR (measured; the plan assumed RGB).
- C = 960, not 640.
- `profile.py` is named `profile_student.py` (avoids shadowing the stdlib `profile` module).
- v2 student (see above): temporal shift in the encoder, delta/LayerNorm input, residual LSTM, EMA. These are architecture/training changes inside the student; the loss and data rules of the contract are unchanged.

## Ablations (step 7)
| Ablation | KD-val cos | Notes |
|---|---|---|
| v3-XS vs v3-S | | |
| LSTM vs causal transformer (16-frame window) | | `--temporal tx` |
| λ ∈ {0.5, 1, 2} | | `--lam` |
| Frozen backbone (phase 1 only) vs full fine-tune | | `run_S_frozen/best.pt` from notebook §6b |
| 256×448 vs 256² | | `--img_size 256 448` |
| v1 vs v2 student | 0.7031 / | `--arch v1` / `--arch v2` |
| v2 without temporal shift | | `--shift 0` |
| clip-consistent colour jitter (contract: ablation only) | | `--color_jitter 0.1` |
| + delta loss (contract: ablation only) | | `--lam_delta 1.0` |
