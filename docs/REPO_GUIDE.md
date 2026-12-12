# VAGNet-TTA repo guide

Snapshot of the working tree on `main` at commit `43c275b`, written 2026-12-06.
Everything here comes from reading the code, the three PDFs in `docs/`, the local Nexar
features, and running the test suite. Nothing was changed in your code.

---

## 1. TL;DR

- **What the repo is.** Training code for **VAGNet**, a model that watches dashcam video
  and outputs a per-frame accident probability. All 93 commits are by Vipooshan
  Vipulananthan (VAGNet's first author and one of your supervisors).
  `upstream` = `Vipooshan-1998/ImageNet`, `origin` = your fork `danux2002/ImageNet`.
- **What your team is building** (proposal PDF). *VAGNet-TTA*: change VAGNet from "is an
  accident coming?" (probability) to "how many seconds until it?" (regression), and
  separately shrink the VideoMAE-V2 backbone with knowledge distillation.
- **What your uncommitted work is.** The **data and labeling half** of the regression
  idea (Approach 2 in the proposal), for the Nexar dataset only: a pure-numpy label module,
  a per-clip manifest CSV, audit and plot tools, a Kaggle notebook, 41 tests, and an
  optional hook in the Nexar data loader that emits per-frame targets and loss weights.
- **What is not done yet.** The model head is still 2-class softmax, the loss is still
  cross-entropy, and `train_nexar.py` never turns the TTA targets on. The new loader
  outputs are unpacked and ignored.
- **It can't train locally today**, but it does run on Kaggle through the upstream runner
  notebook (which patches the trainer typo and mounts the missing data). See
  [section 7](#7-things-i-found-ranked).
- **The labels have a timing problem for the test split.** Nexar cuts its test videos to end
  0.5-1.5 s *before* the collision, but the manifest assumes impact on the last frame for
  every clip ([section 4.0b](#40b-nexar-facts-that-decide-the-labels-primary-sources)).

---

## 2. The research in one page

### Baseline: VAGNet (paper in `docs/`)
- Input: 5 s dashcam clips at 10 fps = **50 frames**.
- Features come from a **frozen VideoMAE-V2** (base) run offline. No object detector.
  This is the key idea: a foundation model's global features replace the expensive
  per-object feature extraction that older methods use.
- Per-clip model: FC projection, **Transformer Encoder** (temporal), **frame-level graph**
  with a **Graph Transformer** (attention over the previous frames), concatenate,
  `FC 256 → FC 2 → softmax` = accident probability for every frame.
- Trained with frame-wise cross-entropy, Adam `1e-4`, batch 1, 20 epochs in the paper.
- Metrics: **AP** (precision-recall area) and **mTTA** (how early the alarm fires, averaged
  over thresholds), plus TTA@Recall80.
- Nexar preprocessing stated in the paper: *"training videos are trimmed to 5-second clips
  so that, in positive samples, the accident occurs at the end of the clip"*, 10 fps.
  This is the source of your `toa_frame = 49` assumption.

### Older lineage (why the repo has so much object-graph code)
Graph(Graph) → **STAGNet** (SlowFast + GATv2 + LSTM + object-level spatio-temporal graph) →
VAGNet (drops the object graph). The `STAGNet` class in the repo is the previous
state of the art, kept as a comparison baseline.

### Your proposal (`docs/VAGNet-TTC_ ... (3).pdf`, titled "VAGNet - TTA")
| Piece | Idea | In repo? |
|---|---|---|
| **Approach 1** (cascaded) | Small classifier gates a regression head; regress only when the gate fires | No |
| **Approach 2** (unified) | Delete `FC 256 → FC 2 → softmax`; use `FC → 1 unit → softplus`; Huber loss with per-frame weights | **Labels and weights done, head and loss not** |
| **Novelty 2** | Distill VideoMAE-V2 into a small student (two-stage, feature-based) | No |
| Metrics | MAE, MSE, RMSE, R² on frames with finite TTA; error by range (0-1 s, 1-2 s, 2-H s) | No |
| Datasets | DAD, DoTA, DADA, Nexar (CCD excluded for video-quality bias) | Nexar labels only |

The proposal's labeling rule (which your `tta_labels.py` implements exactly):

```
accident clip     y_t = min( (a - t) / fps , H )     a = impact frame, H = horizon
non-accident clip y_t = H for every frame             (right-censored stand-in)
```
Safe (H) and impact (0) sit at opposite ends, so a small output unambiguously means urgent.
The ablation `censor=False` labels safe frames 0, reintroducing the "0 = safe or impact?"
ambiguity, to measure what the censored design buys.

---

## 3. Repo map

```
ImageNet/
├── models/transnet_model.py     all architectures (8 classes), re-exported by models/__init__.py
├── dataset_nexar.py             Nexar loader (MODIFIED by you)
├── train_nexar.py               Nexar trainer (MODIFIED by you, 4 lines)
├── eval_utils.py                AP / mTTA / TTA@R80, copied from UString
├── dataset_dota.py, train_dota.py, cross_validate_dota.py, cross_validate_dada.py
├── dataset_dad.py,  train_dad.py, splits_dad/
├── dataset.py, cross_validate.py      oldest generic version
├── requirements.txt             torch 2.0.0, torch-geometric 2.3.0, numpy 1.23.5, ...
│
├── tta_labels.py                NEW  label math (pure numpy)
├── tools/                       NEW  audit_nexar_clips, make_nexar_tta_manifest, plot_tta_labels
├── labels_nexar/                NEW  nexar_tta_manifest.csv (2842 rows) + figs/
├── notebooks/nexar_tta_labeling.ipynb          NEW  Kaggle version of the label tools (yours)
├── notebooks/nexar-videomae2-feature-extraction-full-data.ipynb   VideoMAE-V2 extraction (upstream)
├── notebooks/nexar-imagenet-vipooshan-18.ipynb   Kaggle runner: train / test / Nexar submit (upstream)
├── tests/                       NEW  41 tests
├── docs/                        NEW  the 3 PDFs (+ this file)
├── .gitignore                   NEW  ignores data/, checkpoints, *.npz, kaggle creds
└── data/nexar/videomae2_feat/   local features, gitignored
```

How the per-dataset files relate: each dataset has its own `dataset_*.py` + `train_*.py`,
forked by copy-paste (`dataset_dota.py` vs `dataset_nexar.py` differ by ~690 diff lines,
`train_dota.py` vs `train_nexar.py` by ~110). Only the Nexar pair is touched by your work.
`cross_validate*.py` are k-fold variants; `cross_validate.py` calls an undefined `Trasnet`
and is dead code.

---

## 4. How the baseline pipeline works

### 4.0 Stage 0: what happens before this repo (Kaggle)
Sources: the two notebooks you added to `notebooks/` plus Nexar's paper and dataset card.

```
Nexar raw videos   train: ~40 s, 30 fps, 1280x720, events mid-video     test: ~10 s
   │
   │  TRIMMING  - code NOT in any notebook I have. It produced two Kaggle datasets:
   │     nexar-videos-trimmed                       (train + test positives)
   │     nexar-videos-test-neg-trimmed-last-5s      (test negatives)
   ▼  5 s clips = 150 frames @ 30 fps, 720x1280
nexar-videomae2-feature-extraction-full-data.ipynb      (P100, 38,938 s = 10.8 h)
   │  VideoMAE-V2 base (OpenGVLab/VideoMAEv2-base); 16-frame causal sliding window;
   │  the first frame is repeated to pad the first 15 windows
   ▼  (150, 768) per clip  -> dataset vipooshanvip/nexar-videomae2-full-30fps-feat-no-ego
   ⋯  the 30 fps -> 10 fps / 50-frame step is also NOT in these notebooks
   ▼  (50, 768) per clip   -> dataset nexar-videomae2-finetuned-features
                              = what data/nexar/videomae2_feat holds locally
nexar-imagenet-vipooshan-18.ipynb = the Kaggle runner for this repo (train, test, submit)
```

**Verified from the extraction notebook's saved log**
- 2,842 videos processed, every one exactly **150 frames at 720x1280**, 0 exceptions. A fixed
  length for all of them confirms the videos were cut before this notebook ran.
- Bucket counts 748 / 750 / 672 / 672 match your local files.
- **Two training positives were skipped on purpose: `00336` and `00383`.** That is the
  748-vs-750 gap. The reason is not written down (the log shows no decode errors).
- Padding of the first 15 windows = repeat the first frame. This is also the visible jump in
  frame-to-frame change at `t = 1` in my feature probe.
- Correction: an earlier version of this guide said this notebook publishes
  `nexar-videomae2-finetuned-features`. It publishes the **150-frame, 30 fps** dataset
  instead. The 50-frame set you have locally came from a step I haven't seen.

**What the runner notebook shows** (`nexar-imagenet-vipooshan-18.ipynb`)
- It clones **upstream** (`Vipooshan-1998/ImageNet`), not your fork. Your local changes only
  reach Kaggle if you push them to your fork and change the clone URL (and push
  `dataset_nexar.py` and `train_nexar.py` together, since the loader now returns 13 items).
- It patches the trainer typo with `sed` (section 7, item 1), so the typo is not a blocker
  on Kaggle.
- The inputs the loader needs exist there: `nexar-dataset-10fps-no-ego/` holds `obj_feat/`,
  `splits_nexar/` and `obj_idx_to_labels.json`; the VideoMAE features come from
  `nexar-videomae2-finetuned-features`. Run flags: `--img_feat_dim 768 --fps 10`.
- Its test cell loads `/kaggle/working/model_checkpoints/dota/Img_Trans_Multi_Graph_Net_0.pth`
  (so the `dota` checkpoint folder is relied on; do not rename it without editing the notebook).
- It submits to the Nexar Kaggle competition using each video's **last-frame** probability
  (submission messages: "0.8125 v2 finetuned - with 10fps - last value" and "... last 10 avg").
- Comments in it describe the test videos as "cut down last 150 frames and sampled to 50 frames
  10 fps" and an earlier variant "test negative cut down in middle".

**Still unseen:** the trimming code (which Nexar field the *training* positives were cut at),
the 150 -> 50 frame step (windows computed on 10 fps video span 1.6 s; taken from the 30 fps
features they span 0.53 s), and what "finetuned" means (the extraction notebook uses the plain
`VideoMAEv2-base` checkpoint).

### 4.0b Nexar facts that decide the labels (primary sources)
- **Training set:** 1,500 videos, ~40 s, 30 fps, 1280x720, **not clipped**. Event time = median
  of 10 annotators, alert time = second-highest. *"Events typically occur near the middle of
  the video"*; alert-to-event averages 1.6 s (max 4.5 s). Paper sections 3 and 3.4.
- **Test set:** 1,344 videos of ~10 s generated from a pool of 568. *"For each positive video,
  up to 3 videos are generated by cropping ... terminate at t_event - ΔTTE"*, with ΔTTE =
  **500, 1000 or 1500 ms**. The dataset card says test videos "end at 500/1000/1500ms before the
  event" and that a `time_to_accident` column records the clip offset. Negatives get fake event
  times. Paper section 4.1.
- **Metric:** mean of AP over the three TTE groups (paper section 4.2).

What follows for this repo:
1. **The 672 testing positives end 0.5, 1.0 or 1.5 s *before* the collision, not at it.**
   `toa_frame = 49` is therefore wrong for all of them (the true impact is at frame 54, 59 or
   64 at 10 fps, past the end of the clip). The per-clip offset should be the card's
   `time_to_accident` column (the dataset is gated; you have to accept its license).
2. **For the training positives the cut must have used an annotation**, because events sit
   mid-video and "last 5 s" would miss them. Which annotation (event vs alert) is in the unseen
   trimming step. Event time: `toa_frame = 49` is right. Alert time: impact is ~1.6 s later on average.
3. Up to three test clips share one source video, so test clips are not independent.
4. `eval_utils` treats the clip end as the accident time (`toa = 50`), so mTTA is measured to
   the clip end and understates the true time-to-event by the offset for test positives
   (my reading of the code).

Sources: [Nexar paper](https://arxiv.org/html/2503.03848v1),
[Nexar dataset card](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction).

### 4.1 Data on disk
Local copy: `data/nexar/videomae2_feat/{training,testing}/{positive,negative}/*.npy`

| bucket | clips |
|---|---|
| training / positive | 748 |
| training / negative | 750 |
| testing / positive | 672 |
| testing / negative | 672 |
| **total** | **2842** (1420 accident, 1422 non-accident) |

Each file is `float32`, shape **(50, 768)**: one 768-d VideoMAE-V2 vector per frame (each
computed from that frame plus the 15 before it, per the paper).
Positive vs negative is decided by the substring `"neg"` in the **filename**
(`dataset_nexar.py:223`), not the folder. Your audit confirms the two agree for all clips.

The loader also expects directories that are **not** in this checkout (they do exist on Kaggle): `obj_feat/`
(`.npz` with per-object features `data` and boxes `det`), `frames_stats/`,
`obj_idx_to_labels.json`, and `splits_nexar/{train,test}_split.txt`.

### 4.2 Loader (`Dataset.__getitem__`)
Returns **13 items** per clip (the last two are yours):

```
x, edge_index, y, img_feat, video_adj_list, edge_embeddings,
temporal_adj_list, obj_vis_feat, num_objs_list, curr_toa, file_name,  tta, w_tta
```
- `img_feat` (50, 768) from `videomae2_feat`. **The VAGNet-family models use only this.**
- `video_adj_list`: causal frame graph, edges `(i-j → i)` for `j = 1..ref_interval` (20).
- `y`: the clip's label **broadcast to every frame** (all 50 frames of a positive clip are 1).
  This is the "ambiguous binary supervision" the proposal criticizes.
- `curr_toa`: `50` for positives, `51` for negatives. Only used by `eval_utils`.
- Everything else (`x`, `edge_index`, `edge_embeddings`, `temporal_adj_list`, `obj_vis_feat`)
  is an **object-level spatio-temporal graph** built with Python loops over 50 frames and spaCy
  word vectors. Only the `STAGNet` class reads it. The VAGNet models ignore it but you still
  pay for building it (and need `obj_feat` on disk).

### 4.3 Model: `Img_Trans_Multi_Graph_Net` (= VAGNet), `models/transnet_model.py:8`
```
img_feat (50,768) → FC → 512
   → TransformerEncoder (2 layers, 4 heads, causal)        ──┐ img_feat_trans
   → fusion FC                                              │
   ├─ MultiheadAttention branch (causal) ───────────────────┤
   ├─ TransformerConv(img_feat_trans, video_adj_list) + InstanceNorm ─ orig graph
   └─ TransformerConv(attn branch,    video_adj_list) + InstanceNorm ─ attn graph
concat(orig graph 512, attn graph 512, img_feat_trans 512) = 1536
   → FC 256 → LeakyReLU → FC 2 → softmax          (lines 63-65, 134-136)
```
(`embedding_dim=256` is the trainer default, so d_model = 512.) A `sanitize()` helper clamps
NaN/Inf after every block.

Other classes are ablations: `Img_Only` (FC only), `Img_Trans_Net` / `_sans_fc2` (transformer
only), `Img_Trans_Graph_Net` (TE → GT), `Img_Graph_Multi_Graph_Net` (no TE),
`Img_Trans_Graph_Trans_Net` ("Final Arch": TE → GT + skip). `STAGNet` is the object-graph
baseline (GATv2 + SAGPool + LSTM).

### 4.4 Training loop (`train_nexar.py`)
- Adam `1e-4`, weight decay `5e-4`, MultiStepLR (×0.5 at epoch 25), 50 epochs, batch of 1
  video, **loss accumulated over 3 videos per optimizer step** (line 341). A trailing
  group of fewer than 3 videos at the end of an epoch is never stepped.
- Loss: `CrossEntropyLoss(logits[:toa], y[:toa])` (line 329). With `toa = 50` this is all
  50 frames. The UString-style `exp_loss` is defined but commented out.
- Each epoch: train, then `test_model()` → `evaluation()` → AP, mTTA, TTA@R80, confusion
  matrix; saves a checkpoint and `probs_and_filenames_<epoch>.npz` when AP improves.

### 4.5 Evaluation (`eval_utils.evaluation`)
Sweeps thresholds 0..1 over per-frame accident probabilities (positives use frames
`[:toa]`), builds a precision-recall curve for AP, and converts the first-alarm frame
into mTTA seconds (`total_seconds = 50/fps = 5 s`). It needs a probability in [0,1], so
a regression model must be mapped back: `score_t = 1 - clip(ŷ, 0, H) / H`
(the notebook's suggestion).

---

## 5. Your changes in detail

All uncommitted: 2 modified tracked files, 7 untracked paths (`.gitignore`, `docs/`,
`labels_nexar/`, `notebooks/`, `tests/`, `tools/`, `tta_labels.py`).

### 5.1 `tta_labels.py` (new, pure numpy, no I/O)
| Function | What it does |
|---|---|
| `tta_targets(n_frames, toa_frame, label, fps, horizon, censor)` | Per-frame target in seconds, float32, clipped to `[0, H]`. Raises on bad inputs |
| `tta_weights(y, horizon, w_max, mode)` | Loss weight, 1 at safe end up to `w_max` at impact. Modes: `linear`, `step`, `exp`, `none` |
| `frame_valid_mask(n_frames, toa_frame, label)` | Drops frames at/after impact (for Nexar: just the last frame of positives) |
| `describe(y, horizon)` | Summary stats for audits |

Defaults: `fps = 10`, `H = 5.0`, `n_frames = 50`, `w_max = 5.0`.

Nexar example (`toa_frame = 49`, `H = 5`): accident clip `4.9, 4.8, … 0.1, 0.0`;
non-accident clip `5.0` on every frame.

### 5.2 Manifest (`tools/make_nexar_tta_manifest.py` → `labels_nexar/nexar_tta_manifest.csv`)
One row per clip: `clip_id, split, label, n_frames, fps, toa_frame, toa_source`.
It stores **facts, never targets**, so changing `H` or the weighting is a runtime flag, not
a regeneration. All 1420 positives have `toa_frame = 49` and
`toa_source = trim_convention` (assumed, not read from Nexar's `time_of_event`; wrong for the
testing positives per section 4.0b); negatives
are `-1 / negative`.

### 5.3 Tools and notebook
- `tools/audit_nexar_clips.py`: checks every clip is 50 frames, dtype, feature dim (reports
  **768, not the 4096 the trainer defaults to**), filename-vs-folder rule, duplicate IDs,
  duplicated tail frames (would break the "impact is last frame" assumption), and lists what
  is missing for training.
- `tools/plot_tta_labels.py`: target stats, imbalance ratio, structural assertions (every
  accident clip ends at 0 and is monotone), and 3 figures in `labels_nexar/figs/`.
- `notebooks/nexar_tta_labeling.ipynb`: same pipeline for Kaggle (dataset
  `vipooshanvip/nexar-videomae2-finetuned-features`), with an inline fallback copy of the
  label functions.

### 5.4 `dataset_nexar.py` (+111 / −18)
1. **Windows path fix.** New `_path_parts()` splits on either separator. The original
   `path.split('/')` broke `video_name`, the split-dir lookup and the positive/negative
   lookup on Windows.
2. **Optional TTA outputs.** New constructor args `manifest_path, horizon, fps, censor,
   weight_mode, w_max`; new `_load_manifest()` and `_get_tta()`.
   - No `manifest_path` → `tta` and `w_tta` are zeros (old behavior).
   - Clip missing from manifest → falls back to the trim convention instead of crashing.
   - Manifest label disagreeing with the filename rule → `ValueError`.
3. **`__getitem__` now returns 13 items** (adds `tta`, `w_tta`, each shape `(50,)`).
   `curr_toa` is deliberately untouched because `evaluation()` still needs it.

### 5.5 `train_nexar.py` (4 changed lines)
Only the two `for ... in enumerate(...dataloader)` unpacking lines gained `tta, w_tta`.
Nothing consumes them, and `Dataset(...)` is never given `manifest_path`, so they are
all zeros at runtime.

### 5.6 Tests
`python -m pytest tests -q` → **41 passed in 0.42 s** (numpy only, no torch needed).
`test_tta_labels.py` reproduces the proposal's worked example (50 frames, H = 2 s) and covers
the censor ablation, weights and validation. `test_manifest.py` runs all 2842 real rows and
checks counts, uniform 50 frames/10 fps, label rule, and per-clip targets.

### 5.7 Numbers worth knowing
| Setting | Accident frames | Safe frames | Urgent (<1 s) | Safe : urgent |
|---|---|---|---|---|
| train, H = 5 | 37,400 (mean 2.45) | 37,500 (50.1%) | 7,480 (10.0%) | 5 : 1 |
| all, H = 2 | 71,000 (mean 1.58) | 113,700 (80.0%) | 14,200 (10.0%) | 8 : 1 |

At **H = 5 the horizon never binds** on accident clips (their max is 4.9 s), so "censoring"
only affects negatives. To exercise the censored design and the ablation you need
`H < 4.9` (the proposal's own example uses 2 s).

---

## 6. Where you are against the proposal

```
[x] Per-frame TTA target (censored + countdown-to-zero ablation)
[x] Per-frame loss weights (linear / step / exp / none), w_max as a hyperparameter
[x] Nexar manifest, audit, plots, tests
[x] Loader emits tta + w_tta
[ ] Regression head: Linear(256,1) + Softplus (replace transnet_model.py:65 + softmax)
[ ] Weighted Huber loss in train_nexar.py (use w_tta; decide whether to mask the impact frame)
[ ] Pass --manifest/--horizon/--w_max flags into Dataset(...)
[ ] Regression metrics: MAE / MSE / RMSE / R², per-range errors; map to score for AP/mTTA
[ ] Initialize from a pretrained VAGNet backbone (VideoMAE-V2 stays frozen; head trained from scratch)
[ ] Approach 1 (gated), distillation (Novelty 2), DoTA / DADA / DAD labels
```

---

## 7. Things I found, ranked

**Blocking**
1. **Committed typo.** `train_nexar.py:268` calls `Img_Trans_Multi_Graph_Ne(` (the class is
   `...Net`). It is in `HEAD` (upstream's last commit), so the trainer dies with a
   `NameError` before epoch 0. **On Kaggle this is already worked around**: the runner
   notebook patches it with `sed` right after cloning. It still bites locally and in your fork.
2. **Missing inputs for the loader**: `obj_feat/`, `frames_stats/`, `obj_idx_to_labels.json`,
   `splits_nexar/*.txt` (the trainer defaults to `splits_dota/`, also absent), plus
   the spaCy model `en_core_web_md` (not in `requirements.txt`). **These exist on Kaggle** in the
   `nexar-dataset-10fps-no-ego` dataset (and the runner installs spaCy's model), so this only
   blocks local runs. Since the VAGNet models never read the object graph, a loader path that
   skips it would still make runs faster and let you train without that dataset.
3. **Feature dim mismatch.** Trainer defaults `--img_feat_dim 4096` (old I3D); the
   features are 768, so pass `--img_feat_dim 768`.
4. **Local env can't run the model.** No torch, torch-geometric, spaCy, torchmetrics here
   (Python 3.14, numpy 2.5). Requirements pin torch 2.0.0 / numpy 1.23.5, so this is meant
   for Kaggle or a separate env. Only the label code and tests run locally.

**Correctness / research-validity**
5. **The causal mask is probably not applied (unverified).** The transformer is called with
   `is_causal=True` and no `mask` (`transnet_model.py:99`, also the MHA at line 112).
   PyTorch documents `is_causal` as a *hint* that accompanies an explicit mask, so these
   layers likely attend to future frames, which an anticipation model must not do. I could
   not run torch here to confirm. A quick check: perturb the last frame's features and see
   whether outputs at earlier frames change.
6. **No positional encoding exists** anywhere in `models/transnet_model.py`, yet the
   notebook caveat says the transformer "already knows the frame index from its positional
   encoding". That statement is not supported by the code. Frame-index information, if
   any, comes only from the causal mask (if it works) and the graph's in-degree.
7. **The impact frame is not the last frame for the testing positives, and is unconfirmed for
   the training positives** (details and sources in section 4.0b).
   - **Testing (672 positives):** Nexar cuts test videos to end 0.5, 1.0 or 1.5 s *before* the
     collision. The manifest says `toa_frame = 49` for them; the true value is 54, 59 or 64
     (outside the clip). Every testing target is therefore too small by 0.5-1.5 s, and the
     last frame is not "impact". Needs the per-clip offset (`time_to_accident` in Nexar's
     test metadata).
   - **Training (748 positives):** events are mid-video in raw Nexar, so the cut used an
     annotation, but which one (event or alert) is in the unseen trimming step. Event time:
     `toa_frame = 49` is right. Alert time: impact is ~1.6 s later on average.
   - **Identical targets:** if training clips are all cut at the same annotation, all 748 share
     one target vector (`4.9 ... 0.0`), so a regression head can score well by classifying the
     clip and replaying a fixed countdown. The test positives would have three different
     countdowns, so train and test targets will not match.
8. **`frame_valid_mask` doesn't mirror the baseline as its docstring says.** The baseline
   slice `logits[:toa]` has `toa = 50`, which keeps all 50 frames; the mask (with
   `toa_frame = 49`) drops frame 49. Neither is wrong, but pick one on purpose.
   The mask is also not wired into the loader or trainer.
9. **Dataset size differs from the proposal** (2842 clips here vs 2844 in Table 1):
   **resolved.** The extraction notebook skips two training positives on purpose,
   `00336` and `00383`. Why is not recorded; the run log shows no decode errors, so it was a
   manual choice (maybe a bad video). Worth asking, because it makes training 748 / 750.

**Hygiene**
10. Checkpoints from the Nexar trainer go to `model_checkpoints/dota/` (copy-paste;
    `train_nexar.py:215-217`). The Kaggle runner's test cell loads from that exact path, so
    change both together or not at all.
11. Stale line references: tools, tests and the notebook cite `dataset_nexar.py:134` for the
    `"neg"` rule; it is now at line 223. `tta_labels.py` cites `train_nexar.py:329`, which is correct.
12. `cross_validate.py` references undefined `Trasnet`.
13. The 7 MB of PDFs in `docs/` are untracked; decide whether they belong in git.

---

## 8. How to run things

```bash
# works locally (numpy only)
python -m pytest tests -q
python tools/audit_nexar_clips.py --feat_root data/nexar/videomae2_feat
python tools/make_nexar_tta_manifest.py --feat_root data/nexar/videomae2_feat \
       --out labels_nexar/nexar_tta_manifest.csv
python tools/plot_tta_labels.py --horizon 2.0 --out_dir labels_nexar/figs_H2   # try H < 4.9

# needs the torch stack plus the missing data (see section 7)
python train_nexar.py --img_feat_dim 768 --input_dim 4096 \
       --dataset_path data/nexar/obj_feat --img_dataset_path data/nexar/videomae2_feat \
       --split_path splits_nexar/ --obj_mapping_file data/nexar/obj_idx_to_labels.json
```
(`--input_dim` is the object-feature size; check it against your `obj_feat` files.)

---

## 9. Suggested next steps

1. Fix the typo at `train_nexar.py:268`, and verify the baseline reproduces VAGNet's AP on Nexar
   before changing anything else.
2. Verify the causal-mask question (item 5) with a perturbation test. It decides whether the
   whole temporal stack is valid for anticipation.
3. Add the regression head and weighted Huber loss behind a flag, wire `manifest_path /
   horizon / w_max` through argparse, and map predictions to `1 - ŷ/H` so `evaluation()` still works.
4. Report MAE/RMSE/R² plus AP/mTTA, and run the `censor=False` and `weight_mode=none`
   ablations at `H = 2` or `3`.
5. **Fix the label timing before trusting any regression number.**
   a. Find the notebook that built the Kaggle dataset `nexar-videos-trimmed` (its source
      notebook is linked from the dataset page) and read how training positives were cut:
      which column, what offset. If it was the event time, training labels stand.
   b. For the testing positives, get each clip's offset from Nexar (`time_to_accident`,
      dataset card; accept the gated license) and set `toa_frame = 49 + round(offset * 10)`.
      I can add a `--toa_csv` option to the manifest tool and a `toa_source = csv` value for this.
   c. Ask the supervisors why `00336` and `00383` were skipped.
6. Commit in small pieces: labels + tools + tests first, loader change second, `docs/` last.
