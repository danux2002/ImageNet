# Notebook guide: what every cell does, in plain words

This explains [notebooks/nexar_cascade_approach1_kaggle.ipynb](../notebooks/nexar_cascade_approach1_kaggle.ipynb) one section at a time. No machine-learning background is needed. For the research reasoning, see [APPROACH_1_CASCADE_PLAN.md](APPROACH_1_CASCADE_PLAN.md).

The notebook headings are numbered **0 to 11**. Below, "Section N" means the heading with that number. Sections 0 to 11 contain explanation text plus code cells; this guide covers both.

---

## The big picture (read this first)

**The problem.** A car's dashcam records a short video. Can a computer warn us *before* a crash, and say *how many seconds are left*?

**The data.** Each video clip is already summarised as numbers: 50 frames (5 seconds at 10 frames per second), and each frame is a list of 768 numbers describing what it shows. We do not touch raw video in this notebook.

**The two-step idea ("cascade").**

```
For every frame:
   Step 1  GATE:       "Is this frame dangerous?"        -> a probability from 0 to 1
              |
              |-- below the threshold  -> say "Safe"  (no time estimate: TTA = None)
              |
              '-- at or above it        -> Step 2
   Step 2  REGRESSION: "How many seconds until impact?"  -> a number, e.g. 1.4 s
```

Think of an airport security gate: most people walk through, and only flagged bags get the slow, careful inspection.

**What the notebook does, in order:**

```
Set up  ->  load data  ->  build model  ->  check it can't "see the future"
   ->  train (3 stages)  ->  pick the alarm threshold  ->  test once  ->  save results
```

### Words you will see

| Word | Meaning |
|---|---|
| **Frame** | One of the 50 snapshots in a clip |
| **Impact / accident time** | The frame where the crash happens |
| **TTA** (time-to-accident) | Seconds left before impact. Impact itself = 0 |
| **Horizon `H`** | How far ahead we care, in seconds. With `H = 5`, any frame within 5 s of impact counts as "dangerous" |
| **Gate** | The part of the model that answers "dangerous or not?" |
| **Regression head** | The part that outputs a number of seconds |
| **Threshold** | The probability above which the gate fires an alarm |
| **Epoch** | One full pass over the training clips |
| **Train / validation / test** | Train = learn from. Validation = used to make choices (which epoch, which threshold). Test = the final exam, looked at once |
| **Loss** | A score of how wrong the model is. Training tries to make it smaller |
| **AP (average precision)** | A single score for how well the gate separates dangerous from safe. 1.0 is perfect |
| **MAE** | Average error in seconds. "MAE 0.9" means the time estimate is off by about 0.9 s on average |
| **Oracle** | A "cheating" evaluation that gives the model the true dangerous frames, to see what the regression head can do on its own |
| **End-to-end** | The honest evaluation: only what the gate actually let through counts |
| **NaN** | "Not a number". We use it to mean `None` (gate closed, no time estimate) |

---

## Section 0. Config: the settings you can change

**Cell type:** code (the only cell you normally edit).
**What it does:** defines all the knobs in one place and creates a folder for this run's results.

| Setting | What it means | Typical value |
|---|---|---|
| `SMOKE` | `True` = tiny quick test run (about 60 clips, 1 epoch). `False` = the real run | `True` first, then `False` |
| `HORIZON` | `H` in seconds. `5.0` matches the other approach in the project | `5.0` |
| `FPS` | Frames per second of the clips | `10` |
| `WEIGHT_MODE`, `W_MAX` | Makes frames close to impact count more during regression training (up to `W_MAX` times) | `"linear"`, `5.0` |
| `REG_LOSS` | How regression mistakes are scored: `huber` (gentle on big outliers) or `mse` | `"huber"` |
| `LAMBDA_TTA` | How much the regression loss counts relative to the gate loss | `1.0` |
| `CAUSAL_MASK`, `CAUSAL_NORM` | Safety switches that stop the model from peeking at future frames. Keep both `True` | `True` |
| `EPOCHS_GATE`, `EPOCHS_REG`, `EPOCHS_JOINT` | How many epochs for stage A, B and C (see Section 8) | `10, 10, 0` |
| `LR` | Learning speed. Too high = unstable, too low = slow | `1e-4` |
| `RUN_TAG`, `OUT` | A name and folder for this run, e.g. `runs/H5_full_1212_1811`, so runs never overwrite each other | automatic |

**Important:** when `SMOKE = True`, the epoch settings are overridden to 1, 1, 0. Set `SMOKE = False` to use your own epoch numbers.

**Expected output:** one line like `SMOKE=False H=5.0s epochs gate/reg/joint = 10/10/0` and the output folder path.

---

## Section 1. Get the code and install helpers

**What it does:**
1. Downloads (clones) the project's code from GitHub into `/kaggle/working/ImageNet`.
2. Installs `torch_geometric` if it is missing (the model needs it).
3. Imports the libraries and checks for a GPU.

**Why:** the notebook reuses the project's real model and label code instead of copying it, so the two can't drift apart.

**Expected output:** `cloned`, the latest commit line, and `torch 2.x ... | cuda True`. The last line may show something like `<torch._C.Generator ...>`. That is harmless.

**If it fails:**
- *"clone failed"*: Internet must be **On** in Kaggle's settings, and the branch must exist on GitHub.
- *"Unable to read current working directory"*: you re-ran the cell while the notebook was inside the folder being deleted. The updated notebook handles this. In an old copy, run `os.chdir("/kaggle/working")` first.
- *"no GPU"*: turn on the accelerator in Kaggle settings, or training will be very slow.

---

## Section 2. The labels, explained with numbers

This section explains **how the "right answers" are built** from a single fact per clip: the frame where the crash happens.

**Text cell:** the table of definitions. For a frame `t`, "lead" = seconds left = `(impact frame - t) / fps`.

| Label | Rule | Used for |
|---|---|---|
| **TTA target** | the lead time, but never more than `H` (accident clip). `H` for a clip with no accident | what the regression head learns |
| **Gate target** | 1 if the clip is an accident and the frame is less than `H` seconds from impact; else 0 | what the gate learns |
| **Regression mask** | the same frames as the gate target | which frames the regression loss may use |

**Code cell:** defines `gate_targets(...)` and checks it on a made-up clip (impact at frame 49).

**Expected output (with `H = 5`):**
- the TTA target counts down `4.9, 4.8, ... 0.1, 0.0`
- the gate target is 1 on all 50 frames
- `gate-positive frames: 50 of 50 (expected 50)`
- `non-accident clip: gate all 0, no regression frames OK`
- `24 passed` from the project's unit tests

If you change `H` to 2, you get 20 gate-positive frames instead, and only the last 2 seconds are "dangerous".

**Why it matters:** every later number depends on these definitions.

---

## Section 3. Load the data

### Code cell A: find the data, make the file list, split it

1. **`find_feat_root`** hunts through `/kaggle/input` for the folder that holds the clips. It checks that clips have shape `(50, 768)`, because other attached datasets have a similar folder layout but different contents.
2. It runs a project tool that writes a **manifest**: a spreadsheet (`nexar_tta_manifest.csv`) with one row per clip: its name, whether it is an accident, number of frames, and the impact frame.
3. It splits the **training** clips into train (90 %) and **validation** (10 %), keeping the accident/non-accident balance. The **test** clips are left alone.
4. It checks that no clip appears in two splits.

**Expected output:**
```
FEAT_ROOT = /kaggle/input/datasets/vipooshanvip/nexar-videomae2-finetuned-features
wrote .../nexar_tta_manifest.csv (2842 rows)
training 748 accident / 750 non-accident, testing 672 / 672
train: 1349 clips   val: 149 clips   test: 1344 clips      (real run)
```
In `SMOKE` mode the splits are much smaller (about 60, 30, 60).

**Note:** the manifest says "impact is on the last frame" for every accident clip (`trim_convention`). That is an assumption, not a verified fact. See the plan's risks.

### Code cell B: the data loader

Defines `NexarClips`, which hands the model one clip at a time: the features, the frame-to-frame connections ("graph"), and all the labels from Section 2. The graph simply links each frame to the previous 20 frames, always pointing forward in time.

**Expected output:** one clip's contents with shapes like `'feat': (50, 768)` and `'adj': (2, 790)`, and `gate-positive share of frames: 0.5` (`H = 5`, balanced sample).

---

## Section 4. The model

**Idea:** reuse the project's existing accident model (VAGNet) and attach one new part.

```
50 frame summaries  ->  [existing VAGNet layers]  ->  256 numbers per frame (the "shared embedding")
                                                          |
                                         .----------------'----------------.
                                         v                                 v
                            GATE (existing layer, 256 -> 2)     REGRESSION (new: 256 -> 64 -> 1)
                            "dangerous or not?"                  "how many seconds?"
```

**Code cell:** defines `CascadeNet`. It has three modes:
- `"none"`: gate only (used while training the gate)
- `"all"`: regression on every frame (used for training and the "oracle" check)
- `"gated"`: the real deployment mode. Regression runs only on frames where the gate fired. Other frames output `NaN`, meaning `None`

It then runs sanity checks on one clip: the output shapes are right, time estimates are never negative, closed-gate frames are `NaN`, and the "gated" mode agrees with the "all" mode wherever the gate is open.

**Expected output:** `parameters: 10,523,523 (regression head 16,513, ...)` and `shapes OK | untrained gate opens on N/50 frames`. The `N` is random for an untrained model.

---

## Section 5. Can the model see the future? (safety check)

**Why this matters:** a warning system must only use frames it has already seen. If the model quietly uses frame 49 to decide about frame 10, its results are meaningless in real driving.

**How the check works:** take a clip, change **only the last frame**, and see whether the outputs for frames 0 to 48 change. They must not.

**Expected output (a 4-row table):**

| `causal_mask` | `causal_norm` | What it means |
|---|---|---|
| False | any | Error (a PyTorch version issue with the original setup) |
| True | False | Small leak, about 0.009: unsafe |
| **True** | **True** | **0 or about 1e-7: safe** (this is the default) |

The last line, `your config (...): gate change 8.94e-08`, should be tiny. If it prints a warning, do not trust the results.

---

## Section 6. How the model learns (loss and one epoch)

**Text:** explains the two scores the model is trained on.

- **Gate loss:** how wrong the gate is on "dangerous / safe" for every valid frame.
- **Regression loss:** how wrong the seconds estimate is, **only on frames that really are dangerous**. The gate's own guesses are never used to choose these frames. If the gate were weak early on, it would hide frames from the regressor and it could never improve.
- A clip with no dangerous frames adds no regression loss. There is no made-up target.

**Three training stages** (explained in Section 8). The code cell defines:
- `cascade_loss`: computes the scores above
- `set_stage`: decides which parts of the model are allowed to learn in each stage and which are frozen
- `make_optimizer`: the learning rule
- `train_epoch`: one pass over the training clips. It adds up the loss over 3 clips before each update (`ACCUM = 3`), skips any invalid loss, and still applies the last partial group

**Expected output:** nothing (definitions only).

---

## Section 7. Making predictions and measuring them

**Text and code:** defines `predict` (run a set of clips through the model and collect results) and the measuring tools.

The three families of measurements:

| Measurement | Plain meaning |
|---|---|
| **Gate** | How well alarms match the truly dangerous frames. Includes `frame_AP` (a threshold-free score; 0.5 is guessing on balanced data, 1.0 is perfect), precision, recall, F1, false alarms on safe clips, and the clip-level AP from the project's old evaluator |
| **Oracle regression** | Seconds-error (MAE, RMSE, R²) on the truly dangerous frames, ignoring the gate. Shows what the regression head can do |
| **End-to-end gated** | Seconds-error only on frames the gate let through, **plus** how many dangerous frames it missed (`coverage`, `missed_hazard_frames`) and how many safe frames it wrongly flagged (`false_alarm_frames`) |

It also defines `apply_gate` (turn gate + regression outputs into the final answer: `NaN` or seconds) and a **position-only reference**: a trivial guess from the frame number alone. While the manifest assumes the same impact frame everywhere, this guess scores exactly 0 error, so it is a reminder, not a real test.

**Expected output:** nothing (definitions only).

---

## Section 8. Train in three stages

**Why three stages:** training both goals at once from scratch can make them fight each other, so we teach them one after the other.

| Stage | What learns | What is frozen | Setting |
|---|---|---|---|
| **A: gate** | the whole model + the gate | nothing | `EPOCHS_GATE` |
| **B: regression** | only the new regression head | everything else | `EPOCHS_REG` |
| **C: joint** (optional) | everything, with a small speed for the old layers | nothing | `EPOCHS_JOINT` |

After every epoch the model is scored on the **validation** clips. At the end of a stage the notebook reloads the **best** epoch (chosen on validation only):
- Stage A: best `val_frame_AP` (higher is better)
- Stage B: lowest `val_oracle_mae`
- Stage C: lowest validation total loss

Each epoch prints a line like:
`{'stage': 'gate', 'epoch': 3, 'train_gate_loss': 0.54, ..., 'val_frame_AP': 0.84, ..., 'time_s': 26.5}`

**What to check:**
- `train_skipped_nonfinite` should stay 0.
- `train_gate_loss` / `train_reg_loss` should generally go down.
- `val_frame_AP` should rise well above 0.5 (stage A).
- `val_oracle_mae` should fall (stage B). It does not change in stage A, because the regression head is not trained yet.
- In stage B, `val_frame_AP` stays identical every epoch. This is correct: the gate is frozen.
- The repo's old `val_AP` may print `NaN` with a warning. That is not an error; use `val_frame_AP`.

The checkpoints (saved models) go into `OUT/ckpt/`, and the epoch table is saved to `OUT/history.csv`.

---

## Section 9. Choose the alarm threshold (on validation)

**The problem:** the gate gives a probability. Where should we draw the line between "Safe" and "alarm"? A low threshold catches more danger but cries wolf more often. A high threshold is quiet but misses accidents.

**What the cell does:** tries thresholds from 0.05 to 0.95 on the **validation** clips and prints a table:

| Column | Meaning |
|---|---|
| `frame_prec` | Of the frames flagged, the share that really were dangerous |
| `frame_rec` | Of the dangerous frames, the share that got flagged |
| `frame_f1` | A balance of the two |
| `neg_clip_FA` | The share of safe clips that triggered at least one alarm (false alarms) |
| `pos_clip_det` | The share of accident clips that triggered at least one alarm |
| `coverage` | Share of dangerous frames that received a time estimate |
| `e2e_mae` | Seconds-error on the frames that got an estimate |
| `missed` | Number of dangerous frames the gate missed |

It then **freezes** the threshold with the best `frame_f1` (printing `FROZEN gate threshold`), draws two plots, and checks that the real gated mode (regression running only on opened frames) matches the offline calculation. It must print `gated inference path matches ...`.

**You may choose a different rule** (for example, "fewest false alarms with at least 80 % coverage"), but choose it now, before looking at the test results.

**Caution:** at `H = 5` about half of all frames are dangerous, so "flag everything" already scores F1 of about 0.67. Do not be impressed by an F1 near that value. Look at `frame_AP`.

---

## Section 10. The final exam (test split, once)

**Two code cells.**

**Cell A** runs the frozen model on the test clips and prints a report with these blocks:

| Block | Plain meaning |
|---|---|
| `config` | Every setting used, so the result is reproducible |
| `gate_clip_level` | The old project score (AP, mTTA, TTA@R80) |
| `gate_frame_level` | Frame-by-frame alarm quality, including false alarms and `mean_alarm_lead_s` (how early, on average, the first alarm fires) |
| `oracle_regression` | Seconds-error if the gate were perfect, in total and by time range (0 to 1 s, 1 to 2 s, 2 to 5 s) |
| `end_to_end_gated` | The honest result: error on frames the gate let through, with coverage, misses and false alarms |
| `position_only_baseline` | The trivial reference. It prints 0 while impact is assumed to be on the last frame, so it is not informative yet |

The report is saved to `OUT/cascade_report.json`.

**Cell B** saves `OUT/cascade_test_predictions.npz` (every frame's gate probability and gated time estimate, with `NaN` for "Safe"), and draws example plots to `OUT/cascade_examples.png`: the dashed line is the true countdown, the blue dots are the model's estimate (gaps = "Safe"), and the red line is the gate probability.

**Remember:** the test clips' impact times are only assumed. Treat test *seconds-errors* as unreliable until verified timing is available. The test *gate* numbers are more trustworthy.

---

## Section 11. Next experiments

A text-only section. It lists what to change one at a time to learn what matters (weighting, Huber vs MSE, the horizon `H`, joint fine-tuning, and so on), and how to compare Approach 1 fairly with the other approaches. Whenever you change a setting, re-run from Section 0.

---

## Where your results end up

Everything from one run is in `/kaggle/working/runs/<RUN_TAG>/`:

| File | What it is |
|---|---|
| `history.csv` | the per-epoch table from Section 8 |
| `cascade_report.json` | the test report from Section 10 |
| `cascade_test_predictions.npz` | per-frame predictions |
| `cascade_examples.png` | example plots |
| `ckpt/cascade_stage_*.pth` | the saved models |
| `nexar_tta_manifest.csv` | the clip list |

Download them before closing the session. Kaggle erases `/kaggle/working` when the session ends, unless you used **Save Version**.

## Quick troubleshooting

| What you see | Likely cause and fix |
|---|---|
| `clone failed` | Internet off, or the branch is not pushed |
| `FEAT_ROOT` ends in `frames_stats`, or an error about shapes | The VideoMAE features dataset is not attached. Add `nexar-videomae2-finetuned-features` as an input |
| `no folder with (T, 768) clips` | Same as above |
| `RuntimeError: Need attn_mask ...` in the Section 5 table | Expected for the old setup. Keep `CAUSAL_MASK = True` |
| `evaluation() ... reporting NaN` | Not a failure. Use `frame_AP` instead |
| Training very slow | No GPU. Turn on the accelerator |
| Results overwritten | You are on an old copy of the notebook. Re-import the latest file so each run saves in its own `runs/` folder |
