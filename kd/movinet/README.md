# MoViNet KD student: runbook

This is how to run Plan A ([docs/kd/PLAN_KD_MOVINET.md](../../docs/kd/PLAN_KD_MOVINET.md)) end to end on Kaggle.
The rules shared with the MobileViTv3 student are in [docs/kd/KD_SHARED_CONTRACT.md](../../docs/kd/KD_SHARED_CONTRACT.md).

## What is here

| File | Role |
|---|---|
| `model.py` | `MoViNetStudent`. It runs the causal MoViNet backbone (conv1, blocks, conv7), takes the spatial mean, and passes the result through a head: LayerNorm, Linear(C,768), GELU, Linear(768,768). It provides `forward()` for whole clips and `forward_stream()` for one frame at a time. The teacher mean and std are stored inside the checkpoint. |
| `data.py` | Pairs each mp4 with its `.npy`, builds the KD split, decodes clips (cv2, squash-resize), and defines the `NexarKDClips` dataset. |
| `losses.py` | `TeacherStats` and `kd_loss`, which is `(1 - cos) + λ·MSE_norm`. |
| `prepare.py` | Step 2: writes `pairs.csv`, `kd_splits/*.txt`, and `teacher_stats.npz`. |
| `teacher_check.py` | Contract §10: re-runs VideoMAE-V2 on 3 clips and compares the output with the stored features. |
| `tests_causal.py` | Three tests: causality, stream matches full clip, and overfitting 8 clips. |
| `train.py` | Stage 1 training. Phase 1 trains the head with the backbone frozen; phase 2 does a full fine-tune. Uses AMP, `best.pt`/`last.pt`, and `--resume`. |
| `export.py` | Writes `(50,768)` student features in the teacher's folder layout and prints the cosine per split. |
| `profile_speed.py` | Params, GFLOPs per frame, and streaming FPS for the student and the teacher. |
| `../../notebooks/kd_movinet_kaggle.ipynb` | Calls the scripts above in order on Kaggle. |

## Guide, step by step

### 0. One-time setup (on your laptop)
1. Commit and push this branch so Kaggle can clone it:
   ```bash
   git add kd/ docs/kd/ notebooks/kd_movinet_kaggle.ipynb
   git commit -m "Add MoViNet KD student (Plan A)"
   git push origin gayashan/Knowladge-dist
   ```
2. In Kaggle, create a new notebook, then use *File → Import Notebook* to upload `notebooks/kd_movinet_kaggle.ipynb`.
3. Use *Add Input* to attach two datasets:
   - your **10 fps mp4 clips** dataset (folders `training|testing/positive|negative/*.mp4`)
   - `nexar-videomae2-finetuned-features`
4. Under *Settings*, set the GPU to **T4 x1** (or P100) and turn **Internet on**. If the GitHub repo is private, add a `GITHUB_TOKEN` secret.

### 1. Smoke run (`SMOKE = True`, about 20–30 min)
Run all cells. For each cell, the table says what to check.

| Cell | What to check | If it's wrong |
|---|---|---|
| 2. Locate data | The mp4 and npy counts match per bucket | Set `MP4_ROOT`/`FEAT_ROOT` by hand |
| 3. Sanity check | **Write down which input mode gives driving-like top-5 classes** | Set `INPUT_NORM` to the winner. Expect `unit`. If A0 fails to download, set `VARIANT="a1"` |
| 4. Prepare | `paired` ≈ all clips; lists of unmatched clips and clips with problems; split train/val sizes | A video that isn't 50 frames is padded or truncated, but find out why |
| 4b. Teacher check | `MATCH` (cos > 0.99) | **Stop.** Tell the MobileViTv3 owner; the teacher features weren't made the way we assumed |
| 5. Tests | `ALL PASSED` (causality, stream) | Do not train until this passes |
| 5b. Overfit | best cos > 0.95 | Bug in data, head, or loss. Check `INPUT_NORM` and the pairing |
| 6. Train (1 epoch, 64 clips) | Runs; note the **s/it** and **GPU memory** | If OOM, use `BATCH=2` |
| 7. Export / profile | Files written, 5 files verified, FPS printed | — |

After the smoke run, **commit `kd_splits/kd_train.txt` and `kd_val.txt`**. Download them from the output folder `kd_movinet/kd_splits/`. Person B must end up with identical files.

### 2. Real run (`SMOKE = False`)
- Set `SMOKE = False` and `RUN_OVERFIT = False`, then run the notebook top to bottom (`RUN_TEACHER_CHECK = False` once it has passed).
- Use *Save Version → Save & Run All (Commit)* so the run continues after you close the browser.
- Expect a few minutes per epoch with the frame cache. The first epoch is slower because it fills the cache.
- If the 12 h limit is hit:
  1. Attach that version's output as an input.
  2. Set `RESUME_FROM = "/kaggle/input/<that-output>/kd_movinet/a0/last.pt"`.
  3. Run again.

What a healthy run looks like:
- **Epoch 0 (frozen backbone):** val cos jumps quickly from about 0 to roughly 0.6–0.8.
- **Phase 2:** keeps climbing slowly.
- **`val cos by frame`:** the first frames are typically lower. That's expected, because the teacher padded those windows.

### 3. Publish the features and run Stage 2
1. *Save Version*, then in the output, *New Dataset* from `kd_movinet/feat_a0/`. Name it `nexar-student-feat-movinet-a0`.
2. Stage 2 has two options; both are equivalent:
   - **(a)** Open `notebooks/nexar_tta_train_kaggle.ipynb` and attach the student dataset. Set `FEAT_ROOT` to its path and keep **every other setting the same as the teacher run**.
   - **(b)** In this notebook, attach `nexar-dataset-10fps-no-ego`, set `RUN_STAGE2 = True`, and copy the teacher's settings into `STAGE2`.
3. Also run the teacher baseline with the same settings, if it hasn't been run, so you have the reference row.

### 4. Report
Fill `kd/movinet/RESULTS.md` (template provided). Its columns are the same as the table in contract §9.

## Command-line equivalents
```bash
python kd/movinet/prepare.py --mp4_root $MP4 --feat_root $FEAT --out_dir $OUT --splits_dir kd_splits
python kd/movinet/teacher_check.py --pairs $OUT/pairs.csv --n 3
python kd/movinet/tests_causal.py --variant a0
python kd/movinet/tests_causal.py --variant a0 --overfit --pairs $OUT/pairs.csv --stats $OUT/teacher_stats.npz
python kd/movinet/train.py --pairs $OUT/pairs.csv --stats $OUT/teacher_stats.npz --out_dir $OUT/a0 --variant a0 --epochs 30
python kd/movinet/export.py --ckpt $OUT/a0/best.pt --pairs $OUT/pairs.csv --out $OUT/feat_a0
python kd/movinet/profile_speed.py --ckpt $OUT/a0/best.pt --teacher
```

Useful `train.py` flags:
- `--pool both` (ablation): adds the causal cumulative mean features.
- `--lam 0.5|2`: weight of the MSE term.
- `--freeze_epochs 30`: keeps the backbone frozen for the whole run (head only).
- `--freeze_bn`
- `--accum N`
- `--cache_dir DIR`

## Implementation notes (from reading the port's source)
- **Time axis:** temporal stride is always 1, so the backbone gives one feature per input frame (T' = 50). The plan's sliding-window fallback isn't needed.
- **Causal buffers:** the buffers are stateful. `forward_norm()` resets them before each clip batch, and `forward_stream()` does not. Call `reset()` yourself before each new video when streaming.
- **No gradient checkpointing:** recomputation would see buffers that have already been modified.
- **Square input only:** the port's tf-like average pooling needs H == W, so frames are squash-resized to 172² (A2: 224²), which matches the teacher's squash to 224².
- **Start of a clip:** the student's causal convolutions pad the start of the clip with zeros, while the teacher repeated the first frame. Expect the student to fit early frames slightly worse.
