# Plan B: distilling VideoMAE-V2 into MobileViTv3

**Owner:** person B · **Branch:** `kd/mobilevitv3` · **Folder:** `kd/mobilevitv3/` · **Notebook:** `notebooks/kd_mobilevitv3_kaggle.ipynb`

Before you start, read [KD_SHARED_CONTRACT.md](KD_SHARED_CONTRACT.md). It fixes the data, split, loss, I/O shape and report table. Plan A (MoViNet) runs in parallel and shares no files with this plan.

## 1. Goal

Train a MobileViTv3 student that takes the 50 raw frames of a clip (10 fps) and outputs a **(50, 768)** feature matrix matching the frozen VideoMAE-V2 teacher's `.npy`. The output must be **causal**: frame *t* may only use frames ≤ *t*. Then export those features and retrain VAGNet-TTA on them (Stage 2) to compare with the teacher.

## 2. Why MobileViTv3, and where the model comes from

- MobileViTv3 is a hybrid CNN-Transformer that is light and accurate on ImageNet. It is the "2D hybrid CNN-Transformer" student described in proposal §4.3.
- It is a **2D image** model with no notion of time. Following the proposal (Fig. 3), we add **FC + unidirectional LSTM** on top. The image model encodes each frame, and the LSTM carries the temporal context that the teacher gets from its 16-frame window. A unidirectional LSTM is causal by construction.
- **Source:** [micronDLA/MobileViTv3](https://github.com/micronDLA/MobileViTv3), PyTorch, archived since Oct 2023. It is not a standalone package. It is a set of files you copy over Apple's [ml-cvnets](https://github.com/apple/ml-cvnets) at a pinned commit. Pretrained ImageNet-1k checkpoints are in release **v1.0.0**, as `checkpoint_ema_best.pt` inside each model folder.

| Variant | Top-1 | Params | FLOPs | cvnets commit | Role |
|---|---|---|---|---|---|
| **v3-S** | 79.3 | 5.8 M | 1.84 G | `d38a116fe134a8cd5db18670764fdaafd39a5d4f` | **Main** |
| v3-XS | 76.7 | 2.5 M | 0.93 G | same | Speed option / ablation |
| v3-XXS | 71.0 | 1.2 M | 0.29 G | same | Only if extreme speed is needed |
| v3-1.0 / 0.75 / 0.5 (v2-based) | 78.6 / 76.6 / 72.3 | 5.1 / 3.0 / 1.4 M | 1.88 / 1.06 / 0.48 G | `84d992f413e52c0468f86d23196efd9dad885e6f` | Alternative family (not first) |

FLOPs are per 256² image, so per frame. The VideoMAE-V2 teacher is about 100+ GFLOPs per frame window.

## 3. Setup on Kaggle (the tricky part, so do it first)

**Route 1 (try first): import cvnets from source, without installing its pinned environment.**
```bash
git clone https://github.com/apple/ml-cvnets.git cvnets_src && cd cvnets_src && git checkout d38a116fe134a8cd5db18670764fdaafd39a5d4f && cd ..
git clone https://github.com/micronDLA/MobileViTv3.git mvt3_src
cp -r mvt3_src/MobileViTv3-v1/* cvnets_src/          # overlay v3 files onto cvnets
# download the v3-S checkpoint + config from the v1.0.0 release (check the asset names on the release page)
```
```python
import sys; sys.path.insert(0, "cvnets_src")
# build opts from the variant's yaml config (as cvnets' main_eval does), then:
# from cvnets import get_model ; model = get_model(opts)
# sd = torch.load("checkpoint_ema_best.pt", map_location="cpu"); model.load_state_dict(sd, strict=True)
```
- **Do not** `pip install -r requirements.txt` or use the repo's `environment_*.yml`. They pin old versions that break Kaggle's torch. Install only the small packages that are missing when an import fails.
- `strict=True` must pass. If keys mismatch, stop and investigate. Do not continue with partially loaded weights.

**Route 2 (fallback if cvnets will not import on Kaggle's Python/torch):** vendor the model.
- Copy only the needed model code (the MobileViTv3 block, MobileNetV2 inverted residual, transformer layers, and model builder) into `kd/mobilevitv3/vendor/`. That is about 300 lines. Strip the cvnets `opts` dependency and use plain constructor args.
- Load the same checkpoint with `strict=True`. A strict load with matching ImageNet accuracy proves the copy is faithful.
- Keep the original licence headers.

**Route 3 (last resort):** use timm `mobilevitv2_100`. It is **not v3**, so record it as a deviation in the results.

**Sanity check (whichever route):**
- Classify about 10 ImageNet-style images and check the top-1 makes sense. This confirms the weights and the preprocessing.
- cvnets defaults are RGB, **[0,1] range, no mean/std**, at 256×256. Confirm this in the config's `image_augmentation`/`sampler` sections.
- Record the pooled feature size `C` from a forward pass up to global average pooling (expected 640 for S; verify).

Inputs to attach in the notebook:
- the 10 fps mp4 dataset
- the teacher-feature dataset (`<feat_root>`), with paths set in a `CONFIG` cell
- the checkpoint (upload it as a private Kaggle dataset so you don't download it every session)

## 4. Files to create (all inside `kd/mobilevitv3/`)

| File | Content |
|---|---|
| `backbone.py` | `build_mobilevitv3(variant, ckpt)` follows Route 1, 2 or 3 and returns an image encoder `(N,3,256,256) → (N,C)` with no classifier |
| `vendor/` | Only if Route 2 is used |
| `data.py` | `pair_clips(mp4_root, feat_root)` with a pairing report, `make_kd_split(seed=42)` (contract §4), and `NexarKDClips` Dataset that decodes 50 frames, squash-resizes to 256², and returns `(uint8 (50,H,W,3), float32 (50,768), relpath)`, plus an optional `cache_dir` |
| `model.py` | `MobileViTv3Student`: backbone, FC, LSTM and head; `forward(clip)`, and `forward_stream(frame, state)` |
| `losses.py` | `TeacherStats` (load/save `teacher_stats.npz`) and `kd_loss()`, the cosine + λ·MSE loss from contract §5 |
| `train.py` | Training loop: CLI args, AMP, phased unfreezing, val metrics, cosine-by-frame, `best.pt`/`last.pt`, `--resume` |
| `export.py` | `(50,768)` float32 `.npy` for all clips, written into the teacher tree (contract §7) |
| `profile.py` | Params, GFLOPs per frame, and streaming FPS on GPU and CPU |
| `tests_causal.py` | Causality, stream-vs-full, and overfit tests (§5, step 5) |

## 5. Steps

### Step 1: Backbone setup and sanity check (½–1 day; the biggest risk, so do it first)
Work through Route 1, then 2, then 3 (§3) until `build_mobilevitv3("S", ckpt)` loads strictly and gives sensible ImageNet predictions. Record which route worked and the value of `C`.

### Step 2: Data and split (shared logic, about 1 h)
1. Run `pair_clips`. Print counts per bucket and any unmatched files, and assert the shapes are 50 frames and (50, 768) (contract §3).
2. Generate `kd_splits/kd_train.txt` and `kd_val.txt` with seed 42 (contract §4). Compare them with person A's copy; they must be identical.
3. Compute `teacher_stats.npz` on `kd_train`.
4. Run the teacher pre-check in contract §10, unless person A has already done it.

### Step 3: Build the student (`model.py`, following proposal Fig. 3)
```
frames uint8 (B,50,256,256,3) → float [0,1] → reshape (B·50, 3, 256, 256)
  → MobileViTv3-S encoder → global avg pool → (B·50, C) → reshape (B, 50, C)
  → Linear(C,512) → GELU → Dropout(0.1)
  → LSTM(input 512, hidden 512, num_layers 2, batch_first, unidirectional)      # causal
  → Linear(512,768)                                                              = ŝ_norm (B,50,768)
  → ŝ = ŝ_norm * std + mean   (teacher scale; used for cosine and export)
```
- **Why an LSTM and not attention over all frames:** a bidirectional model or one without a mask would see future frames and break causality.
- **Ablation:** swap the LSTM for a causal temporal transformer (2 layers, causal mask, learned positional embedding, attention limited to the last 16 frames). Use this only after the LSTM version works.
- **Streaming (`forward_stream`):** for one new frame, run the encoder, then FC, then one LSTM step with `(h, c)` carried over, then the head. The cost per frame is constant: one image forward pass plus one LSTM step.
- **Aspect ratio:** dashcam frames are 16:9, and we squash them to 256² because the teacher squashed to 224². A wider input such as 256×448 is an optional ablation, since MobileViT accepts multiples of 32. Keep 256² as the main result.

### Step 4: Training (`train.py`)
| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 0.05 (head/LSTM), 0.01 (backbone) |
| Phase 1 | Epochs 1–3: backbone frozen; FC + LSTM + head lr 1e-3 |
| Phase 2a | Epochs 4–8: unfreeze the last 2 backbone stages (layer4, layer5), lr 1e-4 |
| Phase 2b | Epochs 9–30: whole backbone, lr 5e-5 (head stays 1e-3 × cosine decay) |
| Schedule | 1-epoch warm-up at each phase start, cosine decay to 1e-6 |
| Batch | 2 clips (= 100 images of 256²); grad accumulation 4 → effective 8 clips. Gradient checkpointing on the encoder if OOM |
| Precision | AMP (fp16 autocast + GradScaler); compute the loss in fp32 |
| BatchNorm | **Freeze BN statistics** (eval mode for BN) once the backbone is unfrozen. 100 correlated frames from 2 clips give poor batch statistics |
| LSTM | Gradient-norm clip 1.0 |
| Checkpoint | `last.pt` every epoch, `best.pt` on best KD-val cosine, `--resume last.pt` |
| Logging | Train/val loss, val cosine, val MSE (normalised and raw), cosine by frame index (`.csv` + plot) |

**Speed-up option:** for phase 1 only (backbone frozen), pre-compute the frozen encoder features once, a `(50, C)` array per clip, and train FC + LSTM + head on those in minutes. Use this to tune the LSTM and loss λ quickly before fine-tuning.

**Memory and disk:** 256²×3×50 uint8 is about 9.8 MB per clip, roughly 12.5 GB for the training split. If you cache frames, store them at 256² only for `kd_train` + `kd_val`, and check that this fits in the 20 GB limit of `/kaggle/working`. Otherwise decode on the fly with `num_workers=4`.

### Step 5: Tests (`tests_causal.py`); run these before trusting any number
1. **Causality:** in eval mode, replace frame 30 with noise. Frames 0–29 must be unchanged (difference < 1e-4); frames 30–49 must change.
2. **Stream = full clip:** feed the clip frame by frame through `forward_stream`. The output must equal the full-clip forward (difference < 1e-3).
3. **Overfit:** train on 8 clips for about 200 steps; cosine must exceed 0.95.

### Step 6: Export, Stage 2 and profiling
1. Run `python kd/mobilevitv3/export.py --ckpt best.pt --out /kaggle/working/kd_mobilevitv3/feat_S/` over all clips (training and testing), then verify 5 random files (contract §7).
2. Publish the export as the Kaggle dataset `nexar-student-feat-mobilevitv3-s`.
3. Stage 2: run the teacher's `train_nexar.py --tta 1 ...` unchanged, with only `--img_dataset_path` pointing to the export (contract §8).
4. Run `profile.py` to get params, GFLOPs per frame (encoder + LSTM step), and streaming FPS on GPU and CPU.
5. Fill in the MobileViTv3 row of the report table (contract §9). Save it to `kd/mobilevitv3/RESULTS.md` with the cosine-by-frame plot and the training curves.

### Step 7: Ablations (only if time allows, in this order)
1. v3-XS vs v3-S (size/accuracy trade-off).
2. LSTM vs causal temporal transformer (16-frame window).
3. λ ∈ {0.5, 1, 2}.
4. Frozen backbone (phase 1 only) vs full fine-tune. This shows how much fine-tuning the image encoder matters.
5. 256×448 input vs 256².

## 6. Done when

- [ ] The backbone loads strictly with sensible ImageNet predictions, and the route (1/2/3) and `C` are recorded.
- [ ] The pairing report and the identical KD split are committed.
- [ ] All three tests in `tests_causal.py` pass.
- [ ] `best.pt` is saved and KD-val cosine is reported (aim for > 0.85 as a first bar).
- [ ] The export dataset is published and the Stage-2 run is done with the teacher's exact flags.
- [ ] The MobileViTv3 row of the report table is filled in `kd/mobilevitv3/RESULTS.md`.
- [ ] Code and notebook are pushed to `kd/mobilevitv3`, with no edits outside `kd/mobilevitv3/`, `notebooks/kd_mobilevitv3_kaggle.ipynb` or `kd_splits/`.

## 7. Risks and what to do

| Risk | Mitigation |
|---|---|
| cvnets (old commit) will not import on Kaggle's Python/torch | Route 2 (vendor the model code), then Route 3 (timm v2, recorded as a deviation) |
| Release asset names/URLs differ from the README | Check the v1.0.0 release page manually; upload the checkpoint as a private Kaggle dataset |
| Wrong preprocessing gives poor features | Run the ImageNet sanity check in step 1, and confirm the range and size in the yaml config |
| GPU memory with 100 images of 256² per step | AMP, batch 2 + accumulation, gradient checkpointing, phased unfreezing |
| Small or correlated batches hurt BatchNorm | Freeze BN statistics once the backbone is unfrozen |
| A 2D model cannot see motion inside a frame | The LSTM supplies temporal context. Report the cosine-by-frame curve, and compare with MoViNet in the final table (this is the point of testing both) |
| Low cosine on early frames | Expected, because the teacher's windows there are padded. Report it rather than over-tune for it |
| Kaggle 12 h limit | Save `last.pt` every epoch and use `--resume`; use the phase-1 feature-cache trick to save time |
