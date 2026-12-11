# Step-by-Step Plan: Cascaded Detection-Gated TTA Regression

This plan turns proposal section **4.2.1, “Cascaded Detection-Gated TTA Regression Framework,”** into an implementation sequence for the Nexar pipeline in this repository. It is intentionally limited to Approach 1: the classifier remains, and a second head estimates time-to-accident (TTA) only after the classifier raises an alarm.

The goal is to make the experiment understandable and reproducible before starting a long GPU run. Work through the phases in order; do not interpret a low regression loss as success until the timing labels and the evaluation split have been checked.

## 1. First understand the current pipeline

### What the current code does

1. Nexar video has already been converted offline into per-frame VideoMAE feature arrays. The extraction notebook is `notebooks/nexar-videomae2-feature-extraction-full-data.ipynb`; the training notebooks expect those prepared features and other Nexar files to be attached in Kaggle.
2. `dataset_nexar.py` loads a clip's features and provides its frame labels, causal frame-graph edges, accident time, and (when a manifest is supplied) per-frame `tta` and `w_tta` arrays.
3. `models/transnet_model.py` contains the VAGNet-style `Img_Trans_Multi_Graph_Net`. Its projection, temporal transformer, attention/graph branches, and fusion produce a shared 256-dimensional frame embedding; its existing classification head maps that embedding to two logits.
4. `train_nexar.py` has an optional `--tta 1` path. It selects `Img_Trans_Multi_Graph_Net_TTA`, computes a weighted Huber loss, and reports regression metrics as well as classification-style AP/mTTA after mapping TTA to a score.
5. `tta_labels.py`, `tools/make_nexar_tta_manifest.py`, `tools/audit_nexar_clips.py`, `tools/plot_tta_labels.py`, and the tests support target creation, inspection, and checks. `labels_nexar/nexar_tta_manifest.csv` currently records `toa_frame` and its provenance.

### What the current code does *not* do

- The existing `Img_Trans_Multi_Graph_Net_TTA` is a **unified single-head regressor**. It replaces the classifier output; it is not the cascade described in the proposal.
- The current Nexar `y` is a **clip class repeated at each frame**, not a frame-by-frame “is a hazard within the next H seconds?” label. It cannot always be used as the cascade's gate target when the horizon is shorter than the clip.
- The current manifest sets every positive clip's onset to its last frame using `trim_convention`. This is an assumption, not per-clip verified timing. The feature-generation notebook also documents that two positive clips were excluded. Verify timing and coverage against the dataset's source metadata before trusting TTA scores.
- The Nexar training notebook uses the test split during training-time model selection. A reliable experiment needs a validation split for checkpoint and threshold selection, with the test split used once for final reporting.
- VAGNet's forward path includes operations over temporal features. Verify that changing a future frame cannot change earlier-frame outputs; an anticipation model must not use future information.

### Plain-language view of the cascade

For each frame, the shared model first computes a hazard probability. If that probability is below a chosen threshold, the output is **Safe** and TTA is `None`. If it meets or exceeds the threshold, the second head runs on the same frame embedding and returns a TTA estimate in seconds.

Example with a threshold of `0.5`:

| Hazard probability | Regression head runs? | System output |
|---:|:---:|---|
| `0.20` | No | Safe, TTA = `None` |
| `0.83` | Yes | Hazard, predicted TTA (for example, `1.4 s`) |

During **training**, do not use the model's predicted gate to decide which regression examples receive a loss: early classifier mistakes could otherwise starve the regressor of training examples. Train the classifier against ground-truth gate labels, and train the regressor on ground-truth eligible hazard frames. Apply the predicted gate only at inference and when measuring end-to-end gated results.

## 2. Decisions to lock before implementation

Write these choices into the experiment configuration/log so that runs can be compared fairly:

1. **Dataset and timing source:** Start with Nexar, and establish the true accident onset for each clip from official annotations or verified trimming metadata. Preserve the source in the manifest. Do not silently substitute “last frame” for a missing onset.
2. **Horizon `H`:** Choose one value in seconds (for example, `2.0 s`) for the first cascade run. Keep the same `H` for its labels, output interpretation, and metrics. The existing default is `5.0 s`; with 50 frames at 10 fps and onset at frame 49, it does not censor positive targets.
3. **Frame-level gate definition:** Recommended first definition: gate-positive means an accident is within the next `H` seconds, using the verified onset and frame time; otherwise gate-negative. Decide whether the exact `H`-second boundary is positive, and use that rule consistently. Compute this target from clip label, onset, frame index, FPS, and `H`; do not infer it only from a TTA value clipped to `H`.
4. **Regression samples:** Regress only on frames with verified, finite TTA inside the chosen horizon. Decide whether to include the impact frame (the proposal's formula assigns it TTA `0`) and exclude any post-impact frames. Keep that convention consistent in training and evaluation.
5. **Threshold:** Tune the gate threshold on validation data only. Do not select `0.5` merely because it is a common default.
6. **Validation split:** Split training data into training and validation sets. If multiple Nexar clips come from the same source video, keep all clips from a source in one split to prevent leakage.

## 3. Implementation phases

### Phase 0 — Audit labels, inputs, and experimental split

**Files to start with:** `labels_nexar/nexar_tta_manifest.csv`, `tta_labels.py`, `dataset_nexar.py`, `tools/audit_nexar_clips.py`, `tests/test_manifest.py`, and the Nexar labeling/training notebooks.

1. Run the existing clip audit and target plotting workflow. Check feature shapes, frame counts, labels, frame rate, and target curves.
2. Trace how each Nexar clip was trimmed and sampled. Obtain the actual per-clip accident onset/time offset, including test clips; record whether each value is official or inferred.
3. Update the manifest-generation/data-preparation process to retain verified onset information and its provenance. Reject missing or inconsistent positive timing rather than silently falling back to the last frame for a research result.
4. Add a frame-level gate target using the definition chosen above. Keep the existing clip label and TTA target available; they answer different questions.
5. Build a train/validation split from training data, grouping by source-video identity where available. Keep test data out of training, checkpoint selection, and threshold selection.
6. Update manifest and labeling tests to cover positives, negatives, boundary cases at `H`, onset outside the observed clip, and source/provenance checks.

**Ready to move on when:** a small set of clips has been manually checked against source timing; every training/validation row has unambiguous labels; no clip or source group crosses splits; and the automated label tests pass.

### Phase 1 — Establish a trustworthy classifier baseline

**Files:** `train_nexar.py`, `dataset_nexar.py`, `models/transnet_model.py`, and the Kaggle training notebook.

1. Run the existing classifier using the same feature files, split, and preprocessing intended for the cascade.
2. Confirm model input dimensions match the actual stored features (the Kaggle examples use 768-dimensional VideoMAE features; trainer defaults may reflect an older feature extractor).
3. Use validation data for checkpoint selection. Record test metrics only after choices are frozen.
4. Save the classifier checkpoint and the configuration that produced it. It will initialize the cascade detector and shared backbone.
5. Measure and log the baseline's AP and anticipation metric (mTTA, if the protocol and timing support it), along with the exact evaluation implementation.

**Ready to move on when:** a short smoke run completes, checkpoint save/load works, output shapes are known, and baseline metrics can be reproduced.

### Phase 2 — Add a cascade model without breaking existing models

**File:** `models/transnet_model.py`.

1. Refactor the VAGNet path only as much as needed to expose its shared per-frame 256-dimensional embedding before the current classifier. Preserve the current classifier class and behavior.
2. Add a separate cascade model (for example, `Img_Trans_Multi_Graph_Net_Cascade`) that uses the shared embedding and has:
   - a two-logit classification head, compatible with the current cross-entropy baseline; and
   - a small regression MLP, `256 → 64 → 1`, followed by Softplus as proposed.
3. Return explicit outputs such as `hazard_logits`, `hazard_probabilities`, and `tta_prediction`. Avoid returning the same tensor under different meanings just to match the unified-regressor interface.
4. Keep tensor shapes explicit and test one clip end to end: 50 frame embeddings should produce 50 gate predictions and 50 TTA values.
5. Load the classifier checkpoint into the shared VAGNet layers and detector. Initialize only the new regression head from scratch. Verify missing/unexpected checkpoint keys; do not hide shape mismatches.
6. Add a causality test: perturb a future frame and assert earlier gate and regression outputs do not change. Check the full path, including graph operations and normalization, not just the temporal transformer.

**Ready to move on when:** the old model still produces its original outputs, the new model's shapes and ranges are valid, checkpoint transfer is verified, and future-frame perturbations do not affect earlier predictions.

### Phase 3 — Train both tasks with ground-truth gating

**Files:** `train_nexar.py`, `dataset_nexar.py`, and (if needed) `tta_labels.py`.

1. Add an explicit cascade training option rather than changing the default classifier or confusing it with `--tta` unified regression.
2. Pass the selected manifest, horizon, FPS, and split into both datasets. Return the frame-level gate target and a regression-valid mask/weight alongside the existing values.
3. Compute a frame-wise classification loss (cross-entropy on the two logits) on labeled frames. Consider class weighting or a sampler only after measuring the gate-label imbalance.
4. Compute a regression loss only where the **ground-truth** gate is positive and the TTA label is valid. Start with the proposal's weighted Huber loss; normalize by the sum of selected weights, and handle a batch with no eligible frames without a fabricated TTA target.
5. Combine losses as `L = L_gate + lambda_tta * L_tta`. Start with `lambda_tta = 1`, log both component losses separately, and tune only on validation data.
6. Keep batches and gradients sound: zero gradients before accumulation, and ensure the final partial accumulation group is stepped. Add finite-value checks for loss and predictions.
7. Train only the new heads initially or use a smaller learning rate for pretrained shared layers. Compare this with fine-tuning only if validation results justify it.

**Ready to move on when:** a smoke training run updates both heads, regression loss is based only on valid ground-truth hazard frames, classifier gradients are present on safe and hazard frames, and checkpoints reload correctly.

### Phase 4 — Implement gated inference and evaluation

**Files:** `train_nexar.py`, `eval_utils.py` (only if its interface must change), and the Kaggle notebook.

1. At inference, compute the shared embedding and gate probability for each frame.
2. For gate probability below threshold, report `safe` and TTA `None`; do not execute the regression MLP for those frames. For probability at or above threshold, execute the regression MLP and report a non-negative TTA in seconds, bounded to the configured horizon for the displayed/evaluated value.
3. Save per-frame gate probabilities, predictions, ground truth, validity masks, clip IDs, and the chosen threshold so metrics can be recomputed.
4. Report gate metrics (precision/recall, AP, false-alarm rate, and alarm timing) and regression MAE/RMSE/R² on valid accident frames.
5. Report regression results in two ways:
   - **Oracle-gated:** evaluate the regressor on ground-truth eligible frames, to show regression-head capability.
   - **End-to-end gated:** evaluate only predictions emitted by the learned gate, while also reporting missed hazards and gate coverage. A low error on a tiny selected subset must not hide missed accidents.
6. Sweep the gate threshold on validation data and report the resulting alarm/coverage trade-off. Freeze the threshold before evaluating test.
7. Do not use the existing `evaluation()` API with raw seconds. Its input is a probability-like score. If retaining AP/mTTA compatibility, define and document a monotonic mapping such as `score = 1 - clip(TTA, 0, H) / H`, and apply it only to emitted regression values with a documented safe-frame policy.

**Ready to move on when:** a synthetic case verifies both gate branches, `None` is represented safely in saved outputs, regression metrics exclude undefined/invalid targets, and all test metrics are computed without tuning on test.

### Phase 5 — Compare approaches and run ablations

Use the same verified timing labels, source-grouped split, features, horizon, and training budget for each comparison:

1. Existing VAGNet classifier (detection baseline).
2. Existing unified TTA regressor (`--tta 1`) as the Approach 2 comparison.
3. New detection-gated cascade (Approach 1).
4. Cascade ablations: unweighted vs weighted Huber; frozen vs lightly fine-tuned shared layers; and multiple validation-selected gate thresholds.

Report AP/recall and alarm timing for detection, plus MAE/RMSE/R² and coverage/missed-hazard counts for TTA. Include performance by TTA range (for example `0–1 s`, `1–2 s`, and `2–H s`) when each range has enough samples. State the timing source, split, horizon, threshold, checkpoint rule, and number of evaluated frames next to each result.

**Do not include knowledge distillation here.** It is a separate proposal contribution (Novelty 2) and should only be introduced after the cascade experiment is valid and reproducible.

## 4. Suggested code ownership

| Area | Likely files | Change |
|---|---|---|
| Verified timing and frame targets | `tools/make_nexar_tta_manifest.py`, `tta_labels.py`, `dataset_nexar.py` | Store verified onset/provenance; provide gate target and valid regression frames |
| Shared model and two heads | `models/transnet_model.py` | Expose shared embedding; add a separate cascade model |
| Training, validation, checkpointing | `train_nexar.py` | Gate loss + masked TTA loss; validation-only checkpoint/threshold selection |
| Metrics and prediction artifacts | `train_nexar.py`, possibly `eval_utils.py` | Gate and conditional-regression metrics; save enough to audit results |
| Regression tests | `tests/test_tta_labels.py`, `tests/test_manifest.py`, plus focused model/trainer tests | Labels, loss masking, output shapes, checkpoint transfer, causality, and inference branches |
| Kaggle execution | `notebooks/nexar_tta_train_kaggle.ipynb` | Launch the new cascade option using the correct branch and verified inputs |

Keep the current classifier and unified regressor runnable as controls. Avoid changing DAD, DoTA, DADA, or the feature-distillation pipeline as part of this Nexar-first implementation.

## 5. First practical session

If you are starting now, do these in order:

1. Open `docs/REPO_GUIDE.md` for the wider repository map, but treat its implementation-status section as a snapshot; the current `train_nexar.py` and model already contain a unified TTA path.
2. Read `tta_labels.py` and the manifest. Write down what `toa_source=trim_convention` means and why that is not enough to validate the experiment.
3. Run the audit and plotting tools on the feature dataset in Kaggle, where the attached Nexar features and graph inputs are available.
4. Resolve accident timing and create a source-grouped train/validation split **before** comparing model quality.
5. Reproduce the classifier on the chosen split. Only then add the cascade model and losses.
6. Run label/unit tests, one-batch forward tests, one-epoch smoke training, checkpoint reload, and the causality test before a full run.

## 6. Completion checklist

- [ ] TTA onset source verified and stored per clip; no silent onset fallback in scored experiments.
- [ ] Frame-level gate labels and regression-valid mask tested at horizon and impact boundaries.
- [ ] Train/validation/test split prevents source-video leakage; test is untouched during tuning.
- [ ] Existing classifier still works and remains a fair baseline.
- [ ] Cascade shares one embedding computation and has distinct classifier/regressor outputs.
- [ ] Detector checkpoint transfer is verified; regression head starts fresh.
- [ ] Training uses ground-truth gate labels and only valid hazard-frame regression losses.
- [ ] Inference returns safe/`None` below threshold and executes the regression head only above threshold.
- [ ] Full model path passes future-frame causality checks.
- [ ] Gate, oracle-regression, and end-to-end gated metrics are saved and reported.
- [ ] Approach 1, Approach 2, and classifier baseline use the same verified data protocol.
