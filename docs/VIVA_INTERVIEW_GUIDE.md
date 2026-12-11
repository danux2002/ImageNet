# Nexar Accident Anticipation and TTA: Viva & Interview Guide

This guide summarizes the Nexar/VAGNet work discussed in this project, including
what the current code does, how the proposed cascaded approach differs, and the
main experimental caveats to explain in a viva or interview.

## 1. Short project explanation

The project studies whether a video model can recognize an accident hazard early
and estimate how much time remains before impact. Nexar clips are converted into
per-frame feature vectors before training. A VAGNet-style temporal and graph
model processes those features to make frame-wise predictions.

The current repository has two separate options:

1. A frame-wise accident classifier.
2. A single-output TTA regressor, enabled with `--tta 1`.

The proposed **cascaded detection-gated TTA regressor** is a next step, not the
current implementation. It would have a hazard-classification head and a TTA
regression head. At inference, the classifier decides whether a frame is
hazardous; only then does the system report a TTA estimate.

## 2. Data and model pipeline

```text
Video clips
   |
   +-- Offline feature extraction (not performed by train_nexar.py)
   |      |
   |      +-- Global per-frame video features, such as VideoMAE features
   |      +-- Prepared object features, detections/boxes, and frame statistics
   |
   +-- dataset_nexar.py loads prepared arrays, labels, and graph connections
          |
          +-- VAGNet-style model processes frame features and frame graph
                 |
                 +-- Classifier: accident logits/probabilities per frame
                 +-- OR current TTA option: one TTA estimate per frame
                 +-- Future cascade: classifier head + regression head
```

### What the dataset loader does

`dataset_nexar.py` loads prepared data; it does not run VideoMAE on raw video.
The feature-extraction notebook is a separate preprocessing step. The loader
returns the global frame features, object-level data, labels, graph edges, and
optional TTA targets and weights.

The clip-level accident label is currently repeated across frames. Therefore,
for an accident clip, its `y` values do **not** mean that every individual frame
is within a chosen warning horizon. A cascade needs a separate frame-level gate
target, defined from accident timing and the horizon.

### What the graph means

For frame `i`, the loader creates directed connections from earlier frames to
that frame, up to `ref_interval` frames back. With `ref_interval = 2`, for
example, frame 3 can receive edges from frames 2 and 1:

```text
0 -> 1 -> 2 -> 3
 \----> 2    \----> 3
```

These are chronological frame-level connections. They do not mean that the
model has detected semantic relationships such as “car is following
pedestrian.” The graph layer learns how to combine information along the
provided connections.

The loader also constructs object-level graph data. The VAGNet-style
`Img_Trans_Multi_Graph_Net` forward path uses the global frame features and
`video_adj_list`; it does not use object detections/boxes as its graph input.
Other model architectures may use object-level inputs.

### What the VAGNet-style model does

In `models/transnet_model.py`, `Img_Trans_Multi_Graph_Net`:

1. Projects each global frame feature to a higher-dimensional representation.
2. Processes the sequence with temporal transformer and attention components.
3. Applies frame-graph transformer convolutions.
4. Combines those representations and produces per-frame output logits.

With the trainer's default `embedding_dim=256`, the classification head outputs
two logits per frame (non-accident and accident). The class probabilities are
obtained with softmax.

## 3. Current TTA labels and regression

### TTA in plain language

**Time-to-accident (TTA)** is the time, in seconds, from a frame to the annotated
impact frame.

For an accident clip with impact frame `a`, frame index `t`, and frame rate
`fps`:

```text
TTA(t) = (a - t) / fps
```

The current horizon-censored target limits values to `[0, H]`:

```text
TTA_target(t) = clip((a - t) / fps, 0, H)
```

For non-accident clips, the horizon-censored setup assigns `H` to each frame.
This represents “no accident observed within this horizon”; it does not claim
that the actual time to an accident is exactly `H`.

### Example

Suppose impact occurs at frame 49, the clip is 10 frames per second, and
`H = 2 seconds`. Frame 29 is 2 seconds before impact, so its TTA target is 2;
frame 39 has a target of 1; frame 49 has a target of 0. Frames earlier than 29
are capped at `H`.

The proposal's formula gives the impact frame target `0`. Whether the impact
frame is used for regression training is a separate mask decision. Frames after
impact should not be treated as anticipation examples.

### Existing `--tta 1` is not the cascade

`Img_Trans_Multi_Graph_Net_TTA` inherits the same backbone but returns one
non-negative TTA value per frame using Softplus. It replaces the classifier's
two-class output with a single regression output; it does not provide both a
hazard classifier and a regression head.

In `train_nexar.py`, this option uses a weighted Huber regression loss. The
weights can emphasize frames nearer impact. The TTA prediction is also mapped to
a score for compatibility with the existing evaluation code:

```text
score = 1 - clip(TTA, 0, H) / H
```

This makes shorter predicted TTA correspond to a larger urgency score. It is an
evaluation mapping, not a learned classification gate.

### Timing caveat

The manifest `labels_nexar/nexar_tta_manifest.csv` stores timing metadata,
including `toa_frame` and `toa_source`. Its current positive rows use
`toa_frame=49` and `toa_source=trim_convention`: this assumes impact is at the
last frame. That is not the same as verifying each clip's actual impact time
from official Nexar annotations. Results that rely on this timing should be
described as assumption-based until the onset is verified.

Also note that `dataset_nexar.py` can use a trim-convention fallback when a clip
is missing from the manifest. For a scored experiment, missing or uncertain
timing should be surfaced and resolved rather than silently treated as verified.

## 4. The proposed cascaded method

The cascade should share the frame representation and attach two distinct
outputs:

```text
Shared per-frame representation
   |
   +-- Gate/classification head -> hazard probability
   |
   +-- TTA regression head      -> estimated seconds to impact
```

At inference:

- If the hazard probability is below the selected threshold, report “no alarm”
  and no TTA estimate.
- If it meets or exceeds the threshold, report an alarm and the regression
  head's TTA estimate.

The horizon `H` and the gate threshold are different:

- `H` specifies the time range the system is intended to anticipate, in
  seconds.
- The threshold specifies how confident the classifier must be before the
  system raises an alarm.

### Training the two heads correctly

Train the classifier with ground-truth frame-level gate labels. Train the
regressor only on frames whose accident timing is verified and whose TTA target
is valid under the selected horizon and impact-frame convention.

Do **not** use the classifier's predicted gate to choose regression training
examples. Early classifier mistakes could otherwise prevent the regressor from
receiving the examples it needs to learn. Use the predicted gate at inference
and when measuring end-to-end cascade results.

### Define the gate label

For a verified accident onset, a frame is gate-positive when the accident is
within the next `H` seconds, according to the agreed boundary convention.
Otherwise it is gate-negative. Keep this target separate from the repeated
clip-level label:

| Label | Question it answers |
|---|---|
| Clip label `y` | Does this clip contain an accident? |
| Frame gate target | Is an accident within the next `H` seconds from this frame? |
| TTA target | How many seconds until impact for this frame? |

### Regression eligibility and impact convention

Before training, decide whether the impact frame (TTA `0`) is included. The
proposal's formula assigns it zero, so including it is a reasonable starting
choice. Exclude post-impact frames. Use the same rule for training and
evaluation, and record it in the experiment settings.

The helper `tta_labels.frame_valid_mask()` currently masks the impact frame and
all later frames. However, the current `--tta 1` loss in `train_nexar.py` uses
the TTA targets and weights without applying that mask. This should be resolved
explicitly when implementing the cascade or revising the regression protocol;
do not assume the helper's mask is already applied in training.

## 5. Evaluation, threshold, and data split

### Validation threshold

Use validation predictions to try candidate gate thresholds. A lower threshold
usually raises more alarms (potentially catching more hazards, with more false
alarms); a higher threshold usually raises fewer alarms (potentially missing
more hazards). Choose based on a stated validation metric or alarm trade-off,
then freeze the threshold before evaluating test data.

Do not choose a threshold based on test results, and do not assume `0.5` is
automatically correct.

### Source-grouped split

Keep all clips from the same original source video in one split. If clips from a
single video appear in both training and validation, the model may encounter
nearly identical visual content in both. That leakage can make validation
performance look unrealistically good.

Use training data for fitting, validation data for checkpoint and threshold
choices, and reserve the test split for final reporting.

### Metrics to explain

Report both detection and regression behavior:

- **Detection/gate:** precision, recall, average precision, false-alarm rate,
  and alarm timing.
- **Regression:** MAE and RMSE (and R-squared where meaningful) on valid TTA
  examples.
- **End-to-end cascade:** missed hazards, emitted alarms, and gate coverage as
  well as regression error. A low regression error on only a few selected
  frames is not enough if the gate misses many hazards.

It is useful to distinguish:

- **Oracle-gated regression:** evaluate the regressor on ground-truth eligible
  frames. This measures the regression head when given correct eligibility.
- **End-to-end gated results:** evaluate the outputs actually emitted by the
  learned classifier gate. This measures the complete system.

## 6. Important limitations to acknowledge

These points are useful to mention honestly in a viva:

1. **The cascade is not implemented yet.** The current classifier and unified
   TTA regressor are separate options.
2. **Positive onset timing needs verification.** The manifest's
   `trim_convention` means “assumed final frame,” not official per-clip timing.
3. **Clip labels are not frame gate labels.** A separate horizon-based target is
   needed for the cascade.
4. **Validation is needed.** The current Nexar trainer evaluates the test set
   during training and uses test average precision for best-checkpoint
   selection. A reliable experiment should introduce validation data and keep
   test data out of model/threshold selection.
5. **Feature dimensions must match.** `train_nexar.py` defaults to 4096
   dimensions, while the Nexar VideoMAE feature setup may have a different
   dimension. Inspect the actual feature arrays and pass matching dimensions.
6. **Causality must be checked.** An anticipation model should not let future
   frames influence earlier-frame predictions. Test the complete model path,
   including attention and graph operations, rather than assuming a causal
   transformer setting alone guarantees it.

## 7. Likely viva/interview questions

### What is the objective of the project?

To anticipate road accidents from video and, in the TTA formulation, estimate
the remaining time until impact. The proposed cascade first detects whether a
hazard is imminent and then estimates TTA for gated frames.

### Does the dataset loader send raw video to VideoMAE?

No. Feature extraction is a separate preprocessing step. The Nexar training
loader loads prepared feature arrays and associated labels/graph data.

### What is a frame-level feature?

A numeric vector representing visual information from one sampled frame. A
sequence of these vectors represents the clip for the temporal model.

### Are class IDs like `0 = car`, `1 = person`, and `2 = truck` accident labels?

No. Those are object-category IDs used by the object-data preparation and
mapping, where available. They are distinct from the binary clip accident label
and from the proposed per-frame hazard gate label. The class-name JSON is a
mapping associated with prepared object features; it is not the Nexar accident
timing annotation.

### Does VAGNet use object detections and object graphs?

The VAGNet-style model in `transnet_model.py` uses global frame features and
frame-level graph connections. The Nexar dataset loader also constructs
object-level data for compatible model paths, but that is not the same as the
frame graph used by this VAGNet forward path.

### How are frame graph connections made?

The loader connects a frame to a bounded number of earlier frames. For example,
with a reference interval of two, frame 3 receives directed edges from frames 2
and 1. The model learns how to combine messages along those edges.

### What does the TTA horizon mean?

`H` is the maximum prediction window in seconds. In the horizon-censored
labeling design, safe or sufficiently early frames receive target `H`; this is
a bounded “not within the window” value, not an exact accident countdown.

### Why not train regression only when the predicted gate says “hazard”?

At the start of training, the classifier is inaccurate. If its predictions
control which regression examples are trained, it can block the regressor from
seeing valid examples. Ground-truth eligibility is used for regression loss
during training; the learned gate is used at inference.

### How do you prevent data leakage?

Split by original source video, keeping all related clips together. Do model
selection and threshold tuning on validation data, then evaluate the frozen
system on test data.

### What is the main limitation of the current TTA labels?

Many positive clips use the assumption that impact is at the last frame. TTA
quality depends on accurate impact timing, so that assumption must be checked
against trusted source annotations before making strong conclusions.

## 8. Suggested short spoken answer

> “We extract per-frame video features before training and load them with the
> Nexar dataset pipeline. The VAGNet-style model combines temporal processing
> with directed connections between nearby frames to predict accident
> probabilities. The current code also has a separate single-output TTA
> regressor, but not yet the proposed cascade. For the cascade, I would add a
> frame-level hazard target and a second regression head, train regression only
> on verified eligible frames, choose the alarm threshold on a source-grouped
> validation split, and report final results once on the test split. Verified
> accident timing is essential because the current manifest often assumes
> impact occurs at the final frame.”

## 9. Source files to revisit

- `dataset_nexar.py` — prepared feature loading, labels, object data, frame
  graph construction, and optional TTA targets.
- `models/transnet_model.py` — VAGNet-style classifier and the current
  single-output TTA subclass.
- `train_nexar.py` — classifier/TTA training paths, losses, evaluation, and
  current checkpoint-selection behavior.
- `tta_labels.py` — horizon-censored TTA targets, weights, and validity mask.
- `labels_nexar/nexar_tta_manifest.csv` — clip timing metadata and provenance.
- `tools/make_nexar_tta_manifest.py` — manifest generation and current
  trim-convention assumption.
- `tools/audit_nexar_clips.py` — feature shape and clip audit, including limits
  on what features can verify about accident timing.
- `docs/APPROACH_1_CASCADE_PLAN.md` — phased implementation plan for the
  proposed cascaded approach.
- `notebooks/nexar-videomae2-feature-extraction-full-data.ipynb` — offline
  feature-extraction workflow.
