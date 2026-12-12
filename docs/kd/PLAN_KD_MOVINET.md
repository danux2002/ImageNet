# Plan A: distilling VideoMAE-V2 into MoViNet

**Owner:** person A · **Branch:** `gayashan/Knowladge-dist` · **Folder:** `kd/movinet/` · **Notebook:** `notebooks/kd_movinet_kaggle.ipynb`

**Status:** implemented. For how to run it, see [kd/movinet/README.md](../../kd/movinet/README.md).

Before you start, read [KD_SHARED_CONTRACT.md](KD_SHARED_CONTRACT.md). It fixes the data, split, loss, I/O shape, and report table. Plan B, which covers MobileViTv3, runs in parallel and shares no files with this one.

## 1. Goal

Train a MoViNet student that takes the 50 raw frames of a clip (10 fps) and outputs a **(50, 768)** feature matrix that matches the frozen VideoMAE-V2 teacher's `.npy`. Each output must be **causal**: frame *t* can use only frames ≤ *t*. Then export those features and retrain VAGNet-TTA on them (Stage 2) to compare against the teacher.

## 2. Why MoViNet, and where the model comes from

- MoViNet is a 3D CNN built for mobile video, and its **stream** variants are causal. Causal convolutions and a cumulative SE layer let it process video one frame at a time with a small state buffer. That matches what we need: an anticipation model that runs in real time and produces one feature per frame.
- **The Kaggle model** (`kaggle.com/models/google/movinet`) is a **TensorFlow** SavedModel, the former TF-Hub release. It outputs Kinetics-600 logits. It is usable in TF, but the rest of our pipeline is PyTorch, and that model does not expose per-frame features. **Do not use it for training.** Keep it only as a reference if a reviewer asks.
- **What we use:** the PyTorch port [Atze00/MoViNet-pytorch](https://github.com/Atze00/MoViNet-pytorch) (MIT licence). It ships the same Google weights converted to PyTorch (Kinetics-600) and supports `causal=True`.

| Variant | Input (H×W) | Status in port | Role |
|---|---|---|---|
| A0-stream | 172×172 | README unclear whether stream weights exist | **First choice** |
| A1-stream | 172×172 | weights listed | Fallback if A0-stream is missing |
| A2-stream | 224×224 | weights listed | Stretch / accuracy ablation |
| A3–A5 | 256–320 | base only, no stream | Not used (not causal) |

## 3. Setup on Kaggle

```bash
pip install git+https://github.com/Atze00/MoViNet-pytorch.git
pip install fvcore  # FLOP counting
```

```python
from movinets import MoViNet
from movinets.config import _C
net = MoViNet(_C.MODEL.MoViNetA0, causal=True, pretrained=True)   # num_classes=600, conv_type="2plus1d", tf_like=True
```

- Inputs to attach: the 10 fps mp4 dataset and the teacher-feature dataset (`<feat_root>`). Fill both paths in a `CONFIG` cell at the top of the notebook.
- Clone the repo at branch `kd/movinet` inside the notebook and add it to `sys.path`.
- Accelerator: GPU T4 ×1 or P100. Turn internet on for the pip install.

## 4. Files to create (all inside `kd/movinet/`)

| File | Content |
|---|---|
| `prepare.py` | Step 2 as one command: pairing report → `pairs.csv`, the KD split, and `teacher_stats.npz`. |
| `teacher_check.py` | The contract §10 pre-check: re-runs VideoMAE-V2 on 3 clips and compares the result with the stored `.npy`. |
| `data.py` | `pair_clips(mp4_root, feat_root)` builds the pairing and its report. `make_kd_split(seed=42)` writes the split from contract §4. `NexarKDClips` is the Dataset: it decodes 50 frames, squash-resizes to 172², and returns `(uint8 (50,H,W,3), float32 (50,768), relpath)`. It has an optional `cache_dir`. |
| `model.py` | `MoViNetStudent`: backbone, per-frame pooling, and projection head. It also implements `forward_stream(frame)`. |
| `losses.py` | `TeacherStats` loads and saves `teacher_stats.npz`. `kd_loss()` implements the cosine + λ·MSE loss from contract §5. |
| `train.py` | The training loop: CLI args, AMP, the two-phase schedule, val metrics, cosine by frame index, `best.pt` / `last.pt`, and `--resume`. |
| `export.py` | Writes `(50,768)` float32 `.npy` files for all clips into the teacher tree (contract §7). |
| `profile_speed.py` | Reports params, GFLOPs per frame, and streaming FPS on GPU and CPU (and for the teacher with `--teacher`). The name avoids shadowing Python's stdlib `profile` module. |
| `tests_causal.py` | The causality test, the stream-vs-full test, and the overfit test (section 6). |

## 5. Steps

### Step 1: Model sanity check (about 30 min)
1. Load A0-stream with `pretrained=True`. If loading fails or the weights are missing, switch to **A1** and record that in the results.
2. Run one Nexar clip (50 frames, 172², float in **[0,1]**, layout `(B, C, T, H, W)`) and print the top-5 Kinetics classes. Sensible classes such as "driving car" confirm the input range and layout. If the classes look like noise, try ImageNet mean/std normalisation instead and keep whichever one works.
3. Print `net` and find the module just before the classifier. That is usually `conv7`/`head` → global pool → `classifier`. Record the channel count `C`.

### Step 2: Data and split (shared logic, about 1 h)
1. Run `pair_clips`, print the counts per bucket and any unmatched files, and assert the 50-frame and (50, 768) shapes (contract §3).
2. Generate `kd_splits/kd_train.txt` and `kd_val.txt` with seed 42 (contract §4). Compare them with person B's copy, which should be identical.
3. Compute `teacher_stats.npz` on `kd_train`.
4. Optional but recommended: the teacher pre-check in contract §10, if person B has not done it.

### Step 3: Build the student (`model.py`)
```
frames uint8 (B,50,172,172,3) → float [0,1] → (B,3,50,172,172)
  → MoViNet-A0 causal backbone, up to the last conv block (no temporal pooling, no classifier)
  → feature map (B, C, T', h, w) → spatial mean over (h,w) → (B, T', C)
  → assert T' == 50
  → head: LayerNorm(C) → Linear(C,768) → GELU → Linear(768,768)   = ŝ_norm (B,50,768)
  → ŝ = ŝ_norm * std + mean   (teacher scale, used for cosine and export)
```
- **Per-frame features:** the port's forward pass ends with a global (temporal) pool. Call the backbone's sub-modules directly (`conv1 → blocks → conv7`) or register a forward hook on the last conv block, so you get the map **before** temporal pooling. Keep the causal SE and buffers the port uses.
- **T' = 50 is guaranteed.** The port raises an error for any temporal stride ≠ 1 in `tf_like` mode, which the pretrained models use. So the sliding-window fallback is not needed.
- **Causal buffers are stateful.** With `causal=True`, every temporal conv and the cumulative SE keep an `activation` buffer across forward calls. `MoViNetStudent.forward_norm()` therefore calls `reset()` before every clip batch. Because of this state, **do not use gradient checkpointing**; if memory runs out, lower the batch size or use `--accum`.
- **Streaming mode (`forward_stream`):** use `causal=True` so the model keeps activation buffers. Feed one frame `(B,3,1,H,W)` at a time and call `net.clean_activation_buffers()` before every new video.

### Step 4: Training (`train.py`)
| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.05 (head) / 0.01 (backbone) |
| Phase 1 | Epoch 1: backbone frozen, head lr 1e-3 |
| Phase 2 | Epochs 2–30: everything trainable, backbone lr 1e-4, head lr 1e-3 |
| Schedule | 1-epoch linear warm-up, then cosine decay to 1e-6 |
| Batch | 4 clips (= 200 frames). If memory is short, lower `--batch` and raise `--accum`. No gradient checkpointing (stateful causal buffers) |
| Precision | AMP (fp16 autocast + GradScaler); compute the loss in fp32 |
| BatchNorm | Keep in train mode at batch 4. If the val cosine is noisy, freeze the BN statistics in phase 2 |
| Checkpointing | `last.pt` every epoch, `best.pt` on the best KD-val cosine; `--resume last.pt` |
| Logging | Train/val loss, val cosine, val MSE (norm and raw), cosine by frame index (save as `.csv` and a plot) |

Rough budget: A0 is ≈ 2.7 GFLOPs per 50-frame clip at 172², so 1,280 training clips per epoch should take only a few minutes on a T4. Decoding is the more likely bottleneck. If GPU utilisation is below about 50%, turn on `cache_dir` (172²×3×50 ≈ 4.4 MB per clip, ≈ 6.3 GB for the training split).

### Step 5: Tests (`tests_causal.py`)
Run these before trusting any number.
1. **Causality.** In eval mode, take a clip, replace frame 30 with noise, and compare outputs. Frames 0–29 must be unchanged (< 1e-4) and frames 30–49 must change.
2. **Stream equals full clip.** Feed the clip frame by frame through `forward_stream`. The outputs must match the full-clip pass (< 1e-3).
3. **Overfit.** Train on 8 clips for about 200 steps. The cosine must reach > 0.95. If it doesn't, there is a bug in the data, head, or loss.

### Step 6: Export, Stage 2, and profiling
1. `python kd/movinet/export.py --ckpt best.pt --out /kaggle/working/kd_movinet/feat_A0/` runs over all clips (training and testing). Verify 5 random files (contract §7).
2. Publish the export folder as the Kaggle dataset `nexar-student-feat-movinet-a0`.
3. Stage 2: run the teacher's `train_nexar.py --tta 1 ...` command unchanged, except `--img_dataset_path` points at the export (contract §8).
4. `profile_speed.py`: params, GFLOPs per frame, and streaming FPS on GPU and CPU.
5. Fill the MoViNet row of the report table (contract §9). Save it as `kd/movinet/RESULTS.md`, along with the cosine-by-frame plot and training curves.

### Step 7: Ablations (only if time allows; in this order)
1. A1 and A2 against A0, which shows the size/accuracy trade-off.
2. λ ∈ {0.5, 1, 2} in the loss.
3. Head with a 1-layer unidirectional LSTM before the projection, to see whether more temporal memory helps.
4. Freezing the backbone for the whole run (head only) against the full fine-tune.

## 6. Done when

- [ ] Model sanity check passed (top-5 is sensible), with the variant and input range recorded.
- [ ] Pairing report and identical KD split committed.
- [ ] All three tests in `tests_causal.py` pass.
- [ ] `best.pt` saved, with the KD-val cosine reported (aim for > 0.85 as a first bar).
- [ ] Export dataset published, and its Stage-2 run done with the teacher's exact flags.
- [ ] MoViNet row of the report table filled in `kd/movinet/RESULTS.md`.
- [ ] Code and notebook pushed to `gayashan/Knowladge-dist`, with no edits outside `kd/movinet/`, `notebooks/kd_movinet_kaggle.ipynb`, or `kd_splits/`.

## 7. Risks and what to do

| Risk | Mitigation |
|---|---|
| A0-stream weights missing in the port | Use A1-stream (same 172² input) and note it in the results |
| Causal buffers leak between clips | `forward_norm()` resets them; the causality and stream tests catch mistakes |
| Input range or layout wrong, so features are poor | Use the step 1 top-5 check to decide between [0,1] and mean/std |
| Low cosine on early frames | Expected, because the teacher padded those windows. Report the cosine-by-frame curve; don't over-tune for it |
| CPU decoding is the bottleneck | `cache_dir` with uint8 frames; `num_workers=4`, `persistent_workers=True` |
| Kaggle 12 h limit | `last.pt` each epoch and `--resume` |
| Stream-mode speed untested upstream | Measure it yourself in `profile.py`; report both full-clip and streaming FPS |
