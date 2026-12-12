# MobileViTv3 student: results

Fill this in from the Kaggle run (notebook section 13 prints the row). Same columns as contract §9.

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | MAE ↓ | RMSE ↓ | R² ↑ | MAE 0–1 s | MAE 1–2 s | MAE 2–H s | AP ↑ | mTTA ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MobileViTv3 | S | | | | | | | | | | | 9.89 | 1.87 | | |

GPU used for FPS: ____ . CPU: Kaggle, 4 threads, fp32. Batch 1, streaming, 20 warm-up iterations discarded.

## Setup (record for the report)

| Item | Value |
|---|---|
| Backbone route | 2 (vendored `kd/mobilevitv3/vendor`, strict load, max abs diff vs cvnets < 1e-5) |
| Checkpoint | MobileViTv3 v1.0.0 `Models/MobileViTv3-v1/results_classification/mobilevitv3_S_e300_7930/checkpoint_ema_best.pt` |
| Input | 256×256, whole frame squash-resized (cv2 INTER_AREA), RGB → BGR inside the encoder, [0,1], no mean/std |
| Pooled feature size C | 960 |
| Params | encoder 4.80 M + FC/LSTM/head 5.09 M = 9.89 M |
| GFLOPs / frame (fvcore, MAC = 1) | 1.866 encoder + 0.005 head/LSTM = 1.87 |
| Teacher pre-check (contract §10) | ____ (PASS/FAIL, best alignment) |
| Frame source | ____ (native 10 fps, or 30 fps with stride 3) |
| Training | ____ epochs, phases 3/5/22, batch 2 × accum 4, AMP, λ = 1.0, seed 42; best epoch ____ |
| KD split | kd_train ____ / kd_val ____ clips (identical to person A's: yes/no) |

## Plots
- `cos_by_frame.png`: KD-val cosine by frame index (early frames use padded teacher windows)
- `training_curves.png`

## Deviations from the plan
- Route 2 instead of Route 1: cvnets@d38a116 does not import on Python ≥ 3.10.
- BGR input: the checkpoint was trained on BGR (measured; the plan assumed RGB).
- C = 960, not 640.
- `profile.py` is named `profile_student.py` (avoids shadowing the stdlib `profile` module).

## Ablations (step 7)
| Ablation | KD-val cos | Notes |
|---|---|---|
| v3-XS vs v3-S | | |
| LSTM vs causal transformer (16-frame window) | | `--temporal tx` |
| λ ∈ {0.5, 1, 2} | | `--lam` |
| Frozen backbone (phase 1 only) vs full fine-tune | | `run_S_frozen/best.pt` from notebook §6b |
| 256×448 vs 256² | | `--img_size 256 448` |
