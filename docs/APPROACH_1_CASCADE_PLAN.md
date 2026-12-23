# Approach 1: Cascaded Detection-Gated TTA Regression (teaching guide and plan)

Implements proposal section **4.2.1**. Companion notebook: [notebooks/nexar_cascade_approach1_kaggle.ipynb](../notebooks/nexar_cascade_approach1_kaggle.ipynb).

How to use this file: read Parts 1 to 3 to understand the idea, follow Part 4 step by step while running the notebook, and use Parts 5 to 7 as the risk list and the checklist.

**Quick summary of what changed in the latest notebook**

* **Real test timing.** Nexar stops every *test* accident clip 0.5, 1.0 or 1.5 seconds **before** the crash. Before, we wrongly assumed the crash was on the last frame. New section **3b** reads the folder `hidden_toa_test` (one small `.txt` file per clip, for example `0.5`) and fixes this, so the test answers are now correct.
* **Safer notebook.** It no longer crashes if the Config cell was skipped (`OUT` folder is created when missing), and the notebook now clones **your** branch (`classification+regression-head`).

---

## Part 1. The idea in plain words

VAGNet answers one question for each of the 50 frames: *"is an accident coming?"* (a probability).
The proposal wants a second answer: *"how many seconds until it?"* (TTA).

Approach 1 splits this into two jobs:

```
shared embedding of frame t (256 numbers)
        |
        +--> GATE  (256 -> 2, softmax)          "is this frame a hazard?"        runs on EVERY frame
        |        p(hazard) < threshold  ->  output "Safe", TTA = None
        |        p(hazard) >= threshold ->  unlock the regression head
        |
        +--> REGRESSION (256 -> 64 -> 1 -> softplus)     "how many seconds?"      runs ONLY when unlocked
```

Why bother, versus Approach 2 (one regression head on every frame)?

| | Approach 2 (unified, already in the repo as `--tta 1`) | Approach 1 (cascade, this plan) |
|---|---|---|
| Safe frames | get a stand-in target `H` (a made-up number) | get **no** TTA at all (`None`) |
| Regression loss | on every frame | only on frames that really are hazards |
| Risk | the stand-in `H` can distort what the head learns | needs a good gate; a missed hazard gets no TTA |
| Output for the planner | a number always | `None`, or seconds |

The proposal's argument: no "dummy value" is needed for normal driving, so the regression head only learns the countdown it is meant to learn.

## Part 2. Concepts you need (with one worked example)

Take one Nexar accident clip: 50 frames, 10 fps, impact on frame 49 (`a = 49`). **Both approaches default to `H = 5 s`**; the table below uses `H = 2 s` only because the gate then switches on partway through the clip, which makes the idea easier to see. At `H = 5` the gate target is 1 on all 50 frames (see point 1 below).
For frame `t` the time left is `lead = (a - t) / fps`.

| frame t | 0 .. 29 | 30 | 31 | ... | 48 | 49 |
|---|---|---|---|---|---|---|
| lead (s) | 4.9 .. 2.0 | 1.9 | 1.8 | ... | 0.1 | 0.0 |
| **TTA target** `min(lead, H)` | 2.0 | 1.9 | 1.8 | ... | 0.1 | 0.0 |
| **Gate target** (1 = hazard) | 0 | 1 | 1 | ... | 1 | 1 |
| **Regression mask** | 0 | 1 | 1 | ... | 1 | 1 |

A non-accident clip: TTA target 2.0 everywhere, gate target 0 everywhere, regression mask 0 everywhere.

Vocabulary:

* **Horizon `H`**: how far ahead we call something a hazard. A frame is a hazard only if impact is *less than* `H` seconds away. Exactly `H` away is **not** a hazard (the notebook fixes this boundary).
* **Gate**: the classification head. Trained with cross-entropy on the gate target.
* **Regression head**: the small MLP. Trained **only where the regression mask is 1**.
* **Ground-truth gating in training**: the regression loss uses the *true* hazard frames, never the gate's own guesses. Otherwise a weak early gate would hide frames from the regressor and it could never improve. The *predicted* gate is used only at inference and in the "end-to-end" evaluation.
* **Oracle vs end-to-end evaluation**: *oracle* = score the regression head on the true hazard frames (what the head can do). *End-to-end* = score only what the learned gate actually emitted, and also count the hazards it missed. Both are reported, because a tiny, easy emitted subset can look good while many accidents get no TTA.
* **`None`**: closed-gate output. Saved as `NaN` in arrays.

Two consequences worth knowing before you start:

1. **With `H = 5` (the default for both approaches) the gate target equals the baseline's label.** Every frame of every Nexar accident clip is within 5 s of impact, so the gate is the same "clip class repeated on every frame" as the baseline, and "Safe" simply means "non-accident clip". The cascade is still valid: the regression head still trains only on accident frames and safe frames still get `None`. The cost is that frame 0 (4.9 s before impact) must already be called a hazard. A shorter horizon (try `H = 2` as an ablation) turns the gate into a real "within 2 s" detector. Whatever `H` you pick, **use the same value for Approach 1 and Approach 2**.
2. **Every training positive has the identical countdown** (impact on the last frame). A model that only knows *which frame index* it is looking at can already get a near-zero regression error. Low regression error on trimmed clips is therefore weak evidence that the model reads the scene. The notebook prints a "position-only" reference to keep you honest.

## Part 3. What the repo has now and what it lacks

Verified by reading the code at commit `6b1b72e`:

| Piece | Status |
|---|---|
| Per-frame TTA target, weights ([tta_labels.py](../tta_labels.py)), manifest, audit, plots, tests | Done |
| `Img_Trans_Multi_Graph_Net` = VAGNet backbone + gate-shaped head `FC 256 -> FC 2` | Done ([models/transnet_model.py](../models/transnet_model.py)) |
| `Img_Trans_Multi_Graph_Net_TTA` = backbone + single regression head | Done (this is **Approach 2**, not the cascade) |
| `train_nexar.py --tta 1`: weighted Huber on every frame, MAE/RMSE/R2 | Done |
| **Frame-level gate target** (hazard within `H`) | **Missing** (the loader's `y` is the clip label repeated) |
| **Cascade model** (gate + regression sharing one embedding) | **Missing** |
| **Regression loss restricted to hazard frames** | **Missing** |
| **Gated inference** (`None` below the threshold) | **Missing** |
| **Validation split** and threshold selection | **Missing** (the trainer picks its best epoch on the *test* split) |

The new notebook supplies the missing rows **without editing the repo's code**. It imports `Img_Trans_Multi_Graph_Net`, `tta_labels` and `eval_utils` from the repo and defines the rest itself, so the controls (`train_nexar.py` baseline and `--tta 1`) stay exactly as they are. Moving the cascade code into `train_nexar.py` can be a later clean-up.

How the notebook reuses the backbone: `CascadeNet` subclasses `Img_Trans_Multi_Graph_Net` and attaches a forward hook to `classify_fc2`. The input of `classify_fc2` *is* the 256-d shared embedding, and `classify_fc2` *is* the gate (`256 -> 2`), so a VAGNet checkpoint loads into it key for key. Only the regression head is new.

## Part 4. Step by step

Each step says what to do, why, and how to know it worked. Section numbers refer to the notebook.

### Step 0. Get the notebook running on Kaggle (smoke run)
* Push the branch (the notebook clones branch `classification+regression-head` from GitHub, so unpushed local changes are not seen), import the notebook, enable GPU and Internet.
* Attach **two** datasets: `nexar-videomae2-finetuned-features` (the video features) and the dataset that contains the folder `hidden_toa_test` (the real test timing, used in Step 2b).
* Leave `SMOKE = True`. Run top to bottom.
* **Done when** every cell completes, the shape asserts in Section 4 pass, and a `cascade_report.json` exists. Numbers from a smoke run mean nothing.

### Step 1. Understand and lock the labels (Section 2)
* Run the concept cell and read the printed arrays. Check that `H = 5` gives 50 gate-positive frames per accident clip (and `H = 2` gives 20, if you try it).
* **Why:** every later number depends on this definition.
* **Done when** you can explain, without looking, why frame 29 is *not* a hazard and frame 30 is (strict inequality at `H`).

### Step 2. Build the data (Section 3)
* The manifest is generated from the attached features. A 10 % stratified validation split is cut from the *training* clips (fixed seed). The test split is untouched.
* **Why a validation split:** the repo trainer chooses its best epoch on the test split, so its numbers are optimistic. Here, epoch and threshold are chosen on validation; test is scored once.
* **Source leakage:** Nexar training clips are one per source video, so a random split is safe. (The test clips share sources, up to 3 per source, but test is never used for tuning.)
* **Done when** the overlap asserts pass and the printed gate-positive share is about 50 % of all frames at `H = 5` (all 50 frames of each accident clip, none of the non-accident clips). At `H = 2` it drops to about 10 %, and that imbalance is when `GATE_POS_WEIGHT` becomes useful.

### Step 2b. Fix the test timing with the hidden offsets (Section 3b)
Simple version: the test clips do **not** end at the crash. They end 0.5, 1.0 or 1.5 s earlier. The file `hidden_toa_test/00001.txt` says how much earlier (it contains `0.5`).

* **What the cell does:** for each of the 672 test accident clips it moves the crash frame to just after the end of the clip: `crash frame = 49 + offset x 10`. So `0.5 s` gives frame 54, `1.0 s` gives 59, `1.5 s` gives 64.
* **Effect:** the right answer for the last frame of such a clip is now `0.5 s` (or 1.0 / 1.5), not `0`. Training and validation are **not** changed, because those clips really do end at the crash.
* **Switch:** `USE_HIDDEN_TOA = True` uses the real timing. `False` goes back to the old assumed timing (only for comparing).
* **Done when** the cell prints `matched: 672`, `updated toa_frame on 672 test positives`, a sanity line such as `example 00001: toa_frame=54 offset=0.5s TTA at last frame=0.50s`, and the table `hidden_toa 672 / negative 672`.
* Run this cell **before** the loader cell. The loaders read the crash frame when they are built.

### Step 3. Build the cascade model (Section 4)
* `CascadeNet` returns the gate logits, the hazard probability and the TTA (or `NaN`) per frame, in three modes: `none` (gate only), `all` (regression on every frame), `gated` (regression only where `p >= thr`).
* **Done when** the asserts pass: `(50, 2)` gate logits, `(50,)` hazard probability, `(50,)` non-negative TTA, `NaN` on closed-gate frames, and the `gated` path equals the `all` path wherever the gate is open.

### Step 4. Check causality (Section 5)
* An anticipation model must not see the future. The probe perturbs the last frame and measures how much frames 0 to 48 change, through the whole network.
* **Known risk:** PyG `InstanceNorm` normalises over all 50 frames, so it can leak the future into earlier frames. The notebook offers `CAUSAL_NORM = True` (per-frame `LayerNorm`, which has no parameters either, so checkpoints stay key-compatible) and `CAUSAL_MASK = True`. The repo's original path is probed for comparison.
* **Done when** your configuration shows a change near `1e-6` or smaller for both gate and TTA. If not, do not report anticipation numbers.
* **Measured (torch 2.15 CPU, random features):** explicit mask + `InstanceNorm` still leaks the future (gate output changes by about `1e-2`, TTA by about `1e-3`). Explicit mask + per-frame `LayerNorm` gives exactly `0.0` for both. The repo's original hint-only path (`causal_mask=False`) does not even run on that torch version: it raises `RuntimeError: Need attn_mask if specifying the is_causal hint`. So keep `CAUSAL_MASK = True` and `CAUSAL_NORM = True` (the notebook defaults). Re-check the table on Kaggle's torch version.

### Step 5. Train in three stages (Sections 6 and 8)
* **Stage A, gate:** train backbone + gate with cross-entropy. Result = the detection baseline under the same protocol.
* **Stage B, regression:** freeze backbone and gate, train only the new head, on ground-truth hazard frames, with the per-frame weights (weighted Huber, or MSE via `REG_LOSS`).
* **Stage C, joint (optional):** unfreeze all, small learning rate for the backbone. `L = L_gate + LAMBDA_TTA * L_tta`.
* Details that matter: a clip with no eligible frames adds **no** regression term (no dummy target); the last partial accumulation group is stepped (the repo trainer drops it); non-finite losses are skipped and counted.
* **Why staged:** the proposal cites gradient conflict when two objectives train together from scratch.
* **Epoch selection (all on validation):** stage A keeps the epoch with the best **frame-level AP** of `p(hazard)` against the gate target; stage B the lowest oracle MAE; stage C the lowest validation total loss. Stage A does not use the repo's clip-level AP, because `evaluation()` cannot build a P-R curve when every positive clip is detected at every threshold (it raised `IndexError` in the local runs), which would make the score NaN.
* **Done when** the stage-A gate loss falls, the stage-B regression loss falls, and `skipped_nonfinite` stays 0.

### Step 6. Pick the gate threshold on validation (Section 9)
* The notebook sweeps 0.05 to 0.95, shows precision, recall, F1, false alarms on non-accident clips, hazard coverage and end-to-end MAE, and freezes the threshold with the best validation frame F1. You may choose another rule (for example a fixed false-alarm budget), but choose it *before* looking at test.
* It also runs the real `gated` inference path on validation clips and checks it matches the offline rebuild.
* **Done when** the threshold is frozen and the consistency check passes.

### Step 7. Evaluate on test once (Section 10)
Report these together, with the config printed next to them:

| Block | Meaning |
|---|---|
| Gate, clip level | AP / mTTA / TTA@R80 from the repo's `evaluation()` on `p(hazard)` (NaN when it cannot build a curve) |
| Gate, frame AP | threshold-free AP of `p(hazard)` against the gate target |
| Gate, frame level | precision / recall / F1 against the horizon gate target, false alarms, mean alarm lead time |
| Oracle regression | MAE / RMSE / R2 on true hazard frames, plus MAE for 0 to 1 s, 1 to 2 s (and 2 to `H` s if `H > 2`) |
| End-to-end gated | the same errors on emitted hazard frames, plus **coverage**, **missed hazard frames** and **false-alarm frames** |
| Position-only reference | the countdown you would get from the frame number alone, assuming the crash is on the last frame. It is `0` on training and validation. On test (with the real offsets) it is **no longer 0**: it shows how wrong that simple assumption is, i.e. the 0.5 to 1.5 s offset. A trained model should beat it. |

Also check that the printed config says `timing: hidden_toa (672 test positives)`. If it says `trim_convention (assumed)`, the test regression numbers are biased and should not be trusted.

### Step 8. Ablations (Section 11)
Change one setting at a time with the same split: weighting (`none` / `linear`, `W_MAX`), Huber vs MSE, horizon (the default 5, then 1, 2, 3; rerun Approach 2 at the same value), joint fine-tuning, gate class weight, the causal fix, impact frame in or out.

### Step 9. Compare with the other approaches
Same split, horizon and features: (1) detection baseline = stage A alone; (2) Approach 2 = `notebooks/nexar_tta_train_kaggle.ipynb`; (3) Approach 1 = this notebook. State the timing source, horizon, threshold, checkpoint rule and number of frames next to every number. Do **not** add knowledge distillation here (proposal Novelty 2).

## Part 5. Risks and open questions (read before believing any number)

1. **Impact timing: fixed for test, still assumed for training.**
   * **Test (fixed):** Nexar ends the 672 test accident clips 0.5, 1.0 or 1.5 s *before* the collision, so the true impact frame is 54, 59 or 64 (outside the clip). Section 3b now reads these offsets from `hidden_toa_test` and uses them (`toa_source = hidden_toa`). The offsets were checked on Kaggle: 672 files, 672 matched, values 0.5 / 1.0 / 1.5 only.
   * **Training and validation (still assumed):** we still assume the crash is the last frame (`trim_convention`). The repo has no per-clip timing for training clips. If their real cut also differs, training labels are off by the same kind of offset. Ask the supervisors whether training clips also end before the crash.
   * **Command-line users:** `tools/make_nexar_tta_manifest.py --hidden_toa_dir <folder>` does the same fix when building the manifest outside the notebook.
2. **Causality** (Step 4). Unverified until the probe is run.
3. **Shortcut risk** (Part 2, point 2). On training-style clips a frame-index-only model scores near-perfectly. The position-only reference predicts the countdown from the frame number, assuming the crash is on the last frame. It is exactly 0 on training and validation. On test, now that the real offsets are loaded (Step 2b), it is no longer 0, and that gap is the 0.5 to 1.5 s offset. If your model's test error is not clearly better than this reference, it may only be reading the frame number, not the scene.
4. **`evaluation()` fragility.** It returns AP above 1 when any score is exactly 0 (negatives then count as true positives) and can raise `IndexError` on a collapsed gate. I reproduced the first on synthetic data. The notebook floors scores at `1e-6` and catches the second, and prints NaN instead of crashing. The repo's `--tta` path already floors its score for the same reason.
5. **Two training positives skipped** (`00336`, `00383`) by the extraction notebook, reason unrecorded. Ask the supervisors.
6. **MSE or Huber?** The proposal text names MSE for Approach 1 and Huber for Approach 2. The notebook defaults to Huber for comparability and lets you switch (`REG_LOSS`).
7. **Gate AP on positive clips with `H < 5`:** `evaluation()` treats *every* frame of a positive clip as positive, so an alarm 3 s before impact counts as a correct detection there, while the frame-level metrics count it as a false alarm. Both are reported on purpose; say which one you mean.
8. **Kaggle run so far (real data).** These parts have been run on Kaggle with the real features: clone, label checks (24 tests pass), data split (train 1349, validation 149, test 1344 clips), the hidden-timing cell (672 of 672 matched), model shape checks and the causality probe. The probe with `CAUSAL_MASK = True` and `CAUSAL_NORM = True` gave a change of about `6e-8` (no leak). Mask only, with the old normalisation, still leaked (about `9e-3` gate, `1e-3` TTA), which shows why `CAUSAL_NORM` is needed. Stage A (gate) trained for 20 epochs with a noisy validation score (frame AP between about 0.78 and 0.87) and began to overfit after about epoch 14, so 10 to 15 gate epochs is enough. Stage B, the threshold and the test report depend on the run you do next.
9. **What had and had not been run before that (synthetic check).** The notebook's code cells were executed end to end, in order, on **synthetic** Nexar-style features (200 clips with a learnable ramp, CPU torch 2.15, `H = 5` and `H = 2`, all three stages, test report written). That verified the plumbing: shapes, `None` handling, the gated path equal to the offline rebuild, loss masking, no non-finite losses, threshold sweep, saving. It says **nothing** about real accuracy: on this synthetic data the `H = 2` run reached gate F1 0.97 and MAE 0.09, and the `H = 5` run overfit stage A within a few epochs. Not yet done: the Kaggle clone, the real Nexar features (none are in this checkout), Step 2 on real data, and any real-data number. The only cells that were swapped out for the local run are the clone and pip cell.

## Part 6. File and ownership map

| Area | File | Status |
|---|---|---|
| Cascade model, gate/mask labels, losses, staged training, gated inference, metrics | [notebooks/nexar_cascade_approach1_kaggle.ipynb](../notebooks/nexar_cascade_approach1_kaggle.ipynb) | New |
| Label math | [tta_labels.py](../tta_labels.py) | Reused, unchanged |
| Manifest builder (now has `--hidden_toa_dir` to read the real test timing) | [tools/make_nexar_tta_manifest.py](../tools/make_nexar_tta_manifest.py) | Reused, small addition |
| VAGNet backbone | [models/transnet_model.py](../models/transnet_model.py) | Reused, unchanged |
| AP / mTTA | [eval_utils.py](../eval_utils.py) | Reused, unchanged |
| Controls (baseline, Approach 2) | [train_nexar.py](../train_nexar.py), [notebooks/nexar_tta_train_kaggle.ipynb](../notebooks/nexar_tta_train_kaggle.ipynb) | Unchanged |

Later, once the experiment is valid: move `CascadeNet`, `gate_targets` and the metrics into the repo with unit tests (gate boundaries, mask rules, closed/open gate, causality), and add a `--cascade` option to the trainer.

## Part 7. Completion checklist

- [x] Notebook code cells run end to end on synthetic data (local CPU), `H = 5` and `H = 2`.
- [ ] Smoke run completes on Kaggle on the real features; all asserts pass.
- [ ] Gate boundary understood and tested (`H` is not a hazard, `H - 1/fps` is, impact is).
- [x] Causality probe passes for mask + per-frame LayerNorm on random input (exactly 0.0); [ ] re-check on Kaggle.
- [ ] Validation split disjoint from train and test; test untouched during tuning.
- [ ] Stage A gate trained; baseline numbers saved.
- [ ] Stage B regression trained on ground-truth hazard frames only.
- [ ] Threshold chosen on validation, frozen, gated path matches offline rebuild.
- [ ] Test report saved: gate, oracle, end-to-end (with coverage and misses), position-only reference.
- [x] Test timing taken from `hidden_toa_test` (672 of 672 matched); [ ] the report shows `timing: hidden_toa`.
- [ ] Training and validation timing still assumed (last frame): confirm with the supervisors or state it clearly in the report.
- [ ] Approach 1, Approach 2 and the classifier baseline compared on the same protocol.
