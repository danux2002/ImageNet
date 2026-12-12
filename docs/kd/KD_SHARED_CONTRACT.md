# KD shared contract (MoViNet and MobileViTv3 students)

Both distillation plans follow these rules so that their results can be compared directly:

- [PLAN_KD_MOVINET.md](PLAN_KD_MOVINET.md)
- [PLAN_KD_MOBILEVITV3.md](PLAN_KD_MOBILEVITV3.md)

If you need to change something here, agree on it with the other person first and update this file. Do not change it in only one plan.

## 1. What we are doing (proposal §4.3, Novelty 2)

The **teacher** is the frozen VideoMAE-V2 base model. It produces one 768-d vector per frame, which is already stored as `.npy` files.

The **student** is a small model that sees raw frames and learns to output the same 768-d vectors.

- **Stage 1 (alignment):** train the student to imitate the teacher's features. This stage uses no labels.
- **Stage 2 (downstream):** freeze the student and export its features in exactly the teacher's format. Then retrain VAGNet-TTA with the existing `train_nexar.py --tta 1`. Only the feature path changes.

## 2. Working in parallel without conflicts

| | Person A: MoViNet | Person B: MobileViTv3 |
|---|---|---|
| Branch | `gayashan/Knowladge-dist` | person B's choice (e.g. `kd/mobilevitv3`) |
| Code folder | `kd/movinet/` | `kd/mobilevitv3/` |
| Kaggle notebook | `notebooks/kd_movinet_kaggle.ipynb` | `notebooks/kd_mobilevitv3_kaggle.ipynb` |
| Kaggle output dir | `/kaggle/working/kd_movinet/` | `/kaggle/working/kd_mobilevitv3/` |
| Exported-feature Kaggle dataset | `nexar-student-feat-movinet-<variant>` | `nexar-student-feat-mobilevitv3-<variant>` |

- Do not edit the other person's folder.
- Do not edit `train_nexar.py`, `dataset_nexar.py`, `models/`, or `tta_labels.py`. Stage 2 uses them unchanged.
- The data loader, loss, and export code (~150 lines) is **copied into each folder** rather than shared, so neither person waits for the other. After both are finished, you can optionally merge them into `kd/common/`.

## 3. Data

- **Videos:** 10 fps, 5 s mp4 files (50 frames each) at `<mp4_root>/<split>/<cls>/<id>.mp4`.
- **Teacher features:** `<feat_root>/<split>/<cls>/<id>.npy`, float32, shape **(50, 768)**. Row *t* is the teacher feature for frame *t*.
- **Directory names:** `split ∈ {training, testing}`, `cls ∈ {positive, negative}`. Negative filenames contain `neg`, which is the rule `dataset_nexar.py` uses.
- **Pairing:** match each mp4 to its npy by relative path without the extension.
  - Assert that the video has 50 frames and the npy has shape (50, 768).
  - Print the matched count per bucket and list any files without a match. The clip counts need confirming: the team says 1421 train / 1421 test, while `docs/REPO_GUIDE.md` says 748 / 750 / 672 / 672. Training positives `00336` and `00383` are known to be skipped.
- **Frame preprocessing:**
  - Read with `cv2`, convert BGR→RGB, and resize by squashing the whole frame (no crop), because the teacher used `Resize((224,224))`.
  - Each student uses its own input size and normalisation, as given in its plan.
- **Augmentation:** no flips, crops, or geometric changes, because the teacher targets were computed on the original frames. Mild colour jitter that is the same for every frame in a clip is allowed only as an ablation.

## 4. KD split (identical for both people)

- Use only the `training` clips. Keep the `testing` clips untouched until Stage 2.
- Split 90/10 into `kd_train` and `kd_val`, stratified by positive/negative, with `random.Random(42)` applied to the sorted clip lists.
- Save the result as `kd_splits/kd_train.txt` and `kd_splits/kd_val.txt`, one relative path per line. Whoever generates it first commits it, and the other person checks that their copy is identical.

## 5. Teacher normalisation and loss

- Compute the per-dimension `mean` and `std` (shape (768,)) over all frames of `kd_train`. Save them to `teacher_stats.npz`. Clamp `std` to at least `1e-6`.
- The student predicts in normalised space, `ŝ_norm`. Its output in teacher scale is `ŝ = ŝ_norm * std + mean`.
- Loss, averaged over all B×50 frames:

```
L = mean(1 - cos(ŝ, t)) + λ · MSE(ŝ_norm, (t - mean) / std)      λ = 1.0 (default)
```

- Log the following:
  - KD-val mean cosine. **Use this to select the checkpoint.**
  - KD-val MSE, in both normalised and raw scale.
  - Cosine by frame index (50 values). This shows whether the early frames, where the teacher's window was padded by repeating the first frame, behave differently.

## 6. Student interface

```python
feats = student(frames)   # frames: uint8 tensor (B, 50, H, W, 3)  ->  feats: float (B, 50, 768), teacher scale
```

- **Causal.** Output *t* may depend only on frames ≤ *t*.
  - Required test: perturb frame *k* = 30 with random noise. Outputs at frames < 30 must not change (max abs difference < 1e-4 in fp32, eval mode). Outputs at frames ≥ 30 should change.
  - This matters because the student must work as an anticipation model in real time.
- **Streaming.** Running frame by frame must give the same output as one full-clip pass (tolerance 1e-3). Both plans include this test.

## 7. Export (Stage 2 input)

- Run the frozen student in eval mode with fp32 output on **all** clips (training and testing). Save each clip to `<out_root>/<split>/<cls>/<id>.npy` with the same tree and filenames as the teacher, dtype float32, shape (50, 768).
- Check the export by reloading 5 random files and comparing them to the student's in-memory output.

## 8. Stage 2 (identical procedure)

1. First run the teacher baseline, if it has not been run yet, using the command in `notebooks/nexar_tta_train_kaggle.ipynb` (cell 15, `train_nexar.py --tta 1 ...`). Record the exact flags: `--horizon`, `--w_max`, `--huber_delta`, `--seed`, epochs, and so on.
2. Run the same command and change only `--img_dataset_path` to the student export folder.
3. Do not change H, the seed, the epochs, or the head. Any difference in the results must come from the features alone.

## 9. Report table (both fill the same columns)

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | MAE ↓ | RMSE ↓ | R² ↑ | MAE 0–1 s | MAE 1–2 s | MAE 2–H s | AP ↑ | mTTA ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoMAE-V2 (teacher) | base | 1.0 | 0 | | | | | | | | | | | | |
| MoViNet | A0-stream | | | | | | | | | | | | | | |
| MobileViTv3 | S | | | | | | | | | | | | | | |

- **GFLOPs per frame:** measure with `fvcore` at the student's input size, then divide the clip FLOPs by 50. For the teacher, count one 16-frame 224² window per frame.
- **FPS:** batch 1 in streaming mode, meaning one new frame in and one feature out. Measure on the Kaggle GPU (state which one) and on CPU. Discard the first 20 iterations as warm-up.

## 10. One-time pre-check (either person, before training)

Confirm what the teacher features are by re-running the teacher on 3 training clips:

- Model: `OpenGVLab/VideoMAEv2-base` with `trust_remote_code=True`.
- Input: a 16-frame causal window at 10 fps that ends at frame *t*, with the first frame repeated as padding. Resize to 224², normalise with `VideoMAEImageProcessor` mean/std, and arrange as shape `(1, 3, 16, 224, 224)`. This matches `notebooks/nexar-videomae2-feature-extraction-full-data.ipynb`.
- Check: per-frame cosine with the stored npy should be ≈ 1 (> 0.99).

If the check fails, the stored 50-frame features were made some other way, for example by subsampling 30 fps features. Tell both people before Stage 1 results are trusted.

## 11. Kaggle practicalities

- **GPU:** T4 or P100 (16 GB). Sessions end after 12 h, so save `last.pt` every epoch and support `--resume`.
- **Decoding:** a Kaggle session has 4 CPUs, so decoding mp4 can become the bottleneck. Use `num_workers=4` with `pin_memory`. If GPU utilisation stays low, enable the optional cache of resized uint8 frames in `/kaggle/working/` (one `.npy` per clip), and check that it fits in the 20 GB working limit.
- **Reproducibility:** fix the seeds (`torch`, `numpy`, `random`) and log the package versions (`torch`, `timm`/`cvnets`, `movinets`) at the top of each notebook.
