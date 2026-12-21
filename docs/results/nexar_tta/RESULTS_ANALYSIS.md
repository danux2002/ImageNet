# VAGNet-TTA on Nexar (10 fps): analysis of the 1-, 10- and 20-epoch runs

Approach 2 (unified regression): VAGNet with a 1-output softplus head that predicts, for every
frame, the time left until the accident (TTA, in seconds), trained with a weighted Huber loss.
Three Kaggle runs with the same settings and different epoch counts (1, 10, 20).

*Updated 14 Dec 2026: two saved checkpoints re-scored with the real crash time of every test clip
(section 4.6). This changes findings 5 and 6.*

---

## 1. Summary

1. **Detection is stable at about 79 % AP from the first epoch.** More epochs do not raise it.
   Over the 20-epoch run, AP is 79.0 ± 1.1 % (mean ± SD). The best value, 81.5 % (10-epoch run,
   epoch 9), is about 2 points above that, which is the size of the run-to-run noise, and that
   epoch was picked on the test set.
2. **The time error does not go down steadily. It jumps up and down between epochs**
   (MAE 0.68 to 1.59 s, R² −1.21 to +0.32). Only 11 of the 31 tested epochs beat "always guess
   2.45 s" on R².
3. **The jumps come from the model's overall level moving, not from better timing.** When the
   model leans towards "safe", accident errors rise and false alarms fall. When it leans towards
   "danger", the opposite happens (correlation −0.88, Figure 3). All three distance ranges rise
   and fall together.
4. **The model overfits the training set quickly.** Training loss often drops to about 0.005 while
   the test numbers stay flat. Note: the `train_loss` column is one clip's loss, not an epoch average
   (section 2).
5. **The logged test errors use wrong labels. With the real crash times, the 1-epoch model
   estimates time well.** Nexar's test accident clips end 0.5, 1.0 or 1.5 s *before* the crash
   (Kaggle folder `hidden_toa_test`), but the logged labels put the crash at the last frame.
   Re-scored with the real times (section 4.6), the 1-epoch model's MAE falls from 0.88 to 0.69 s
   and R² rises from 0.29 to 0.42. At the last frame, its typical prediction is 0.50, 0.94 and
   1.60 s for clips that really end 0.5, 1.0 and 1.5 s before the crash. So it partly reads the
   real distance from the video. (An earlier version of this report said the opposite; that was
   wrong.)
6. **Longer training pulls the model back to "crash at the last frame".** The 20-epoch run's best
   epoch predicts only 0.24, 0.43 and 0.76 s at the last frame for the same clips, and the real
   labels barely improve its error (MAE 0.83 → 0.81 s). This fits finding 4: training clips all
   end exactly at the crash, and more training fits that. With the real labels, the error just
   before impact (0–1 s) is 0.71–0.73 s, not the 1.2–1.4 s the logs show.
7. **Clips that end further from the crash are much harder to detect:** AP 73, 56 and 40 % for
   the 0.5, 1.0 and 1.5 s groups.
8. **Warning time (mTTA) grows from about 1.2 s (epoch 0) to about 1.8 s (epochs 15–19).** It is
   measured to the end of the clip. Measured to the real crash, it is about 1.35, 2.1 and 2.75 s
   for the three groups.

**Bottom line:** the regression head works as a detector (AP about 79 %). With the real crash
times, its time estimates after 1 epoch are reasonable (MAE 0.69 s, R² 0.42), and it partly sees
how far away the crash is. Training longer does not help and seems to make the timing worse.
Next: use the real crash times in every run, add a validation split, stop training early, and
train with time-shifted clips (section 7).

---

## 2. What was run

| Setting | Value |
|---|---|
| Data | Nexar, 10 fps, 50 frames (5 s) per clip; train 748 accident + 750 safe clips, test 672 + 672 |
| Features | VideoMAE-V2, 768 per frame (frozen) |
| Model | `Img_Trans_Multi_Graph_Net_TTA`: VAGNet with a 1-output softplus head |
| Targets | accident clip: `min(time to last frame, H)` = 4.9 → 0.0 s; safe clip: H = 5 s |
| Loss | Huber (δ = 1 s), linear frame weights 1 → 5 near impact |
| Other | causal mask on; Adam lr 1e-4, weight decay 5e-4; 1 clip per step, gradients summed over 3 clips; seed 0 |
| Runs | 1, 10 and 20 epochs; each epoch is tested on the full test set |

These are the notebook's default settings. If you changed any of them on Kaggle, update this table.

**Known problems in the logged numbers:**

- **`train_loss` is not the epoch loss.** The notebook's results cell takes the *first*
  `[CE Loss: x (mean)]` line of each epoch, which is printed after batch 0, so the column is the
  loss of **one training clip**. Proof: epoch 0 shows exactly `0.944967` in all three runs (seed 0
  gives the same first clip and the same starting weights). Read it as a rough sign only.
- **The learning rate never drops.** `MultiStepLR(milestones=[25])` halves it at epoch 25, which a
  20-epoch run never reaches. All runs used lr = 1e-4 throughout.
- **The "best" epoch is selected on the test set.** There is no validation split, so best-epoch
  numbers are optimistic.

---

## 3. What each number means

| Column | Meaning | Good value |
|---|---|---|
| `test_ap` | Average precision (%) for "is this clip an accident?". Each frame's score is `1 − predicted TTA / 5`. A clip raises an alarm if any frame passes the threshold. | higher; 100 = perfect |
| `test_mTTA` | Mean time to accident (s): how early the first alarm comes, averaged over all thresholds. Measured to the **end of the clip**. | higher = earlier warning (max 5 s) |
| `mae` | Mean absolute error (s) of predicted TTA on accident-clip frames | lower |
| `rmse` | Root mean squared error (s). Like MAE, but large misses count much more | lower |
| `r2` | 1 − (squared error ÷ spread of the targets). **0 = no better than guessing 2.45 s for every frame; below 0 = worse than that guess** | closer to 1 |
| `mae_0-1s`, `mae_1-2s`, `mae_2-Hs` | MAE on frames whose target is 0–1 s, 1–2 s, or 2–5 s before impact | lower, most important near impact |
| `neg_mean_pred` | Average predicted TTA on safe clips (target 5 s) | close to 5 |
| `neg_frac_below_1s` | Share of safe-clip frames predicted under 1 s, i.e. false "crash within 1 s" alarms | close to 0 |
| `train_loss` | Loss of one training clip (see section 2) | small, but see the caveat |

**Reference scores** on the accident frames. Every test accident clip has the same targets
(4.9 → 0.0 s; see section 5.4), so these can be computed exactly:

| Simple predictor | MAE | RMSE | R² | 0–1 s | 1–2 s | 2–5 s |
|---|---|---|---|---|---|---|
| Always say 5 s ("always safe") | 2.55 | 2.93 | −3.12 | 4.55 | 3.55 | 1.55 |
| Always guess 2.45 s (the mean target) | 1.25 | 1.44 | 0.00 | 2.00 | 1.00 | 1.08 |
| **Perfect true-TTA model, scored on the logged (shifted) test labels**¹ | **0.82** | **0.91** | **0.60** | 0.91 | 0.91 | 0.76 |

¹ A perfect model scores this badly only because the logged test labels are shifted (section 5.3).
Uses the real group sizes: 284, 232 and 156 clips end 0.5, 1.0 and 1.5 s before the crash.

---

## 4. Results

> Sections 4.1–4.5 and Figures 1–3 use the **logged numbers, which use the old (shifted) test
> labels**. Only two prediction files were saved, so only those two checkpoints could be re-scored
> with the real crash times (section 4.6). AP and the safe-clip numbers do not depend on this.

### 4.1 Per run

| Run | Epoch shown | AP % | mTTA s | MAE s | RMSE s | R² | 0–1 s | 1–2 s | 2–5 s | safe mean | false-alarm frames |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 epoch | 0 (only) | 79.99 | 1.22 | 0.876 | 1.219 | 0.287 | 1.362 | 1.068 | 0.650 | 4.17 | 1.9 % |
| 10 epochs | 9 (best AP, last) | 81.49 | 1.75 | 0.892 | 1.414 | 0.040 | 1.309 | 1.115 | 0.679 | 4.54 | 3.0 % |
| 10 epochs | 4 (best MAE) | 78.70 | 1.34 | 0.684 | 1.191 | 0.319 | 1.030 | 0.916 | 0.492 | 4.32 | 3.3 % |
| 10 epochs | mean ± SD of 10 | 78.5 ± 2.3 | 1.59 ± 0.25 | 1.07 ± 0.26 | 1.58 ± 0.28 | −0.23 ± 0.43 | 1.69 | 1.40 | 0.75 | 4.59 | 2.0 % |
| 20 epochs | 4 (best AP) | 80.55 | 1.31 | 0.831 | 1.347 | 0.129 | 1.245 | 1.168 | 0.581 | 4.51 | 2.2 % |
| 20 epochs | 9 (best MAE) | 76.75 | 1.42 | 0.682 | 1.247 | 0.253 | 1.111 | 0.963 | 0.445 | 4.28 | 3.3 % |
| 20 epochs | 19 (last) | 77.99 | 1.55 | 1.025 | 1.639 | −0.289 | 1.618 | 1.317 | 0.730 | 4.79 | 2.2 % |
| 20 epochs | mean ± SD of 20 | 79.0 ± 1.1 | 1.67 ± 0.23 | 0.97 ± 0.21 | 1.52 ± 0.21 | −0.12 ± 0.33 | 1.53 | 1.30 | 0.67 | 4.56 | 2.4 % |

In both longer runs, the best-AP epoch and the best-MAE epoch are different. A model saved for
its AP is not the model with the best timing.

### 4.2 How the numbers change over epochs

![Test AP, mTTA, MAE and R² by epoch for the three runs](fig1_metrics_by_epoch.png)

*Figure 1. Dashed lines: MAE and R² of "always guess 2.45 s". The 1-epoch run is a single point.*

- **AP (top left):** no upward trend in the 20-epoch run (5-epoch averages 79.3, 78.7, 78.7,
  79.2 %). The 10-epoch run drops to 72.8 % at epoch 1, recovers, and ends at 81.5 %.
- **mTTA (top right):** the only clear trend. 5-epoch averages in the 20-epoch run are 1.42, 1.71,
  1.74 and 1.82 s.
- **MAE and R² (bottom):** the two runs zig-zag *together* for the first 5 epochs (both are bad at
  epochs 1 and 3 and good at epoch 4). They start from the same seed and see the clips in the same
  order, so the swings come from the training process itself, not from random luck. After epoch 4, MAE settles between 0.7 and 1.1 s with
  no further improvement.
- **MAE vs R²:** MAE beats the 2.45 s guess in 27 of 31 epochs, but R² beats it in only 11. MAE
  treats all errors equally, while R² and RMSE punish big misses. So most frames are predicted
  reasonably, but some are badly wrong. The likely cause is accident clips the model does not
  recognise: it keeps predicting about 5 s right up to impact, which is an error of up to 5 s.
  This can be checked per clip (step A6).

### 4.3 Errors by distance to impact

![MAE in the 0-1 s, 1-2 s and 2-5 s ranges by epoch, 20-epoch run](fig2_mae_by_range.png)

*Figure 2. 20-epoch run.*

| Range before impact | Model (mean of 20 epochs) | Guess 2.45 s | Perfect model on logged labels |
|---|---|---|---|
| 0–1 s | 1.53 s | 2.00 s | 0.91 s |
| 1–2 s | 1.30 s | **1.00 s** | 0.91 s |
| 2–5 s | 0.67 s | 1.08 s | 0.76 s |

- With the logged labels, the order never changes: 0–1 s worst, 2–5 s best, in every epoch.
  **Most of this comes from the shifted labels.** With the real crash times, the 0–1 s error of
  the two re-scored checkpoints falls to 0.71–0.73 s, and 1–2 s becomes the worst range
  (section 4.6).
- The 2–5 s range looks good partly because those targets (2 to 4.9 s) are close to the safe
  value of 5 s. Even a model that is unsure whether a crash is coming is close there.
- In the 1–2 s range the model is worse than the constant guess.
- The three lines rise and fall together (0–1 s vs 2–5 s: r = 0.89). That is a sign of the whole
  prediction moving up or down, not of one range improving.

### 4.4 The trade-off between missed accidents and false alarms

![MAE vs share of false-alarm frames, all 31 epochs](fig3_bias_tradeoff.png)

*Figure 3. Each point is one tested epoch.*

Across all 31 tested epochs:

| Pair | Correlation |
|---|---|
| false-alarm frames vs MAE | **−0.88** |
| safe-clip mean prediction vs MAE | **+0.79** |
| AP vs MAE | −0.35 (weak) |

The model's overall level shifts from epoch to epoch:

- **Leaning "safe"** (e.g. 20-epoch run, epoch 3): safe clips average 5.0 s, false alarms fall
  to 0.6 %, accident MAE rises to 1.59 s.
- **Leaning "danger"** (e.g. epochs 9 and 14): safe clips average 4.1 to 4.3 s, false alarms rise
  to 3.3 to 3.7 %, accident MAE falls to 0.68 to 0.77 s.

AP hardly changes, because AP only depends on the *order* of the scores, not their level. So the
model's ranking ability is fixed early, and later epochs mainly move its level up or down.

False alarms are low in every epoch (0.6 to 3.7 % of safe frames).

### 4.5 Run-to-run noise

All three runs have the same epoch 0 (same seed, same settings, same first-clip loss):

| Run | AP % | mTTA s | MAE s | RMSE s | R² |
|---|---|---|---|---|---|
| 1 epoch | 79.99 | 1.22 | 0.876 | 1.219 | 0.287 |
| 10 epochs | 79.15 | 1.21 | 0.952 | 1.294 | 0.196 |
| 20 epochs | 77.91 | 1.19 | 1.087 | 1.460 | −0.024 |

They still differ, most likely because some GPU operations (for example the graph layers'
scatter-add) are not exactly repeatable. **This gives the noise level: about 2 AP points and about
0.2 s MAE.** Differences smaller than that between two runs or two settings do not mean much.

### 4.6 Re-scored with the real crash time of every test clip

The Kaggle dataset *Nexar Dataset 10Fps No Ego* has a folder `hidden_toa_test/` with one txt file
per test accident clip. The value is how many seconds before the crash Nexar cut the video. All
672 test accident clips have a value (no training or safe clips are in it):

| Clip ends before the crash | Clips | Real crash frame |
|---|---|---|
| 0.5 s | 284 | 54 |
| 1.0 s | 232 | 59 |
| 1.5 s | 156 | 64 |

**Corrected label = min(old label + value, 5 s).** For example, the last frame changes from 0.0 s
to 0.5, 1.0 or 1.5 s. Two checkpoints were re-scored, the only two whose test predictions were
saved: the 1-epoch run (epoch 0) and the 20-epoch run's best-AP epoch (epoch 4). With the old
labels, the script reproduces the logged numbers exactly.

**All test accident clips, old vs corrected labels:**

| Checkpoint | Labels | MAE s | RMSE s | R² | 0–1 s | 1–2 s | 2–5 s |
|---|---|---|---|---|---|---|---|
| 1-epoch run, epoch 0 | old (logged) | 0.876 | 1.219 | 0.287 | 1.362 | 1.068 | 0.650 |
| | **corrected** | **0.688** | **0.924** | **0.420** | 0.733 | 0.992 | 0.596 |
| 20-epoch run, epoch 4 | old (logged) | 0.831 | 1.347 | 0.129 | 1.245 | 1.168 | 0.581 |
| | **corrected** | **0.807** | **1.120** | **0.148** | 0.710 | 1.050 | 0.742 |

As with the logged metrics, frames whose label is 5 s (capped) are left out. With the corrected
labels this is 27,520 frames instead of 33,600, and only the 0.5 s group has frames in the
0–1 s range.

**By group (corrected labels):**

| Clip ends before the crash | AP % (1-ep / 20-ep) | AP if guessing | mTTA to the real crash (1-ep / 20-ep) | Last-frame prediction, median clip (1-ep / 20-ep) | True value | MAE s (1-ep / 20-ep) |
|---|---|---|---|---|---|---|
| 0.5 s | 71.3 / 73.0 | 29.7 | 1.36 / 1.35 s | 0.50 / 0.24 s | 0.5 s | 0.52 / 0.57 |
| 1.0 s | 55.7 / 55.7 | 25.7 | 2.07 / 2.09 s | 0.94 / 0.43 s | 1.0 s | 0.75 / 0.93 |
| 1.5 s | 39.0 / 39.7 | 18.8 | 2.75 / 2.75 s | 1.60 / 0.76 s | 1.5 s | 0.97 / 1.16 |

Each group's AP uses that group's accident clips plus all 672 safe clips. This is one reason the
group APs are lower than the overall 80 %. These are not Nexar leaderboard numbers.

![Predicted vs real time to accident, 1-epoch run](fig4_corrected_labels_1ep_epoch0.png)

![Predicted vs real time to accident, 20-epoch run, epoch 4](fig4_corrected_labels_20ep_epoch4.png)

*Figure 4. Test accident clips by group. Blue: the median clip's prediction; band: the middle
50 % of clips; black: corrected label; dashed: old label. Top: 1-epoch run. Bottom: 20-epoch run,
epoch 4.*

What this shows:

1. **The real errors are smaller than the logs say.** For the 1-epoch model, MAE falls from 0.88
   to 0.69 s and R² rises from 0.29 to 0.42. The error just before impact (0–1 s) halves, from
   1.36 to 0.73 s.
2. **The 1-epoch model partly reads the real distance from the video.** Its median prediction
   follows the corrected label in all three groups (Figure 4, top). At the last frame it predicts
   0.50, 0.94 and 1.60 s, against true values of 0.5, 1.0 and 1.5 s. It was never trained on such
   clips, because every training clip ends at the crash. Rank correlation between the true value
   and the last-frame prediction: 0.31.
3. **The 20-epoch run's epoch 4 has lost much of this.** Its median prediction sits between the
   old and the corrected label (Figure 4, bottom). At the last frame it predicts about half the
   true value (0.24, 0.43, 0.76 s), so correcting the labels hardly helps it (MAE 0.83 → 0.81 s).
   This model was trained for 5 epochs, against 1 for the other, and it has learned more of
   "the clip ends at the crash" from the training clips. **This is based on two checkpoints
   only.** Treat it as a strong hint, and check it on more epochs and seeds (steps A4 and A7).
4. **The further from the crash a clip ends, the harder it is to detect:** AP 73, 56 and 40 %,
   against 30, 26 and 19 % for guessing.
5. Both checkpoints miss some accident clips completely (the wide band in the 1.0 and 1.5 s
   groups), and these drive most of the large errors.

---

## 5. Why the results look like this

### 5.1 The model learns detection in one epoch, then overfits

AP is about 79 % after epoch 0 and stays there. Training loss on single clips often falls to
0.004–0.006 in the late epochs, while test numbers stay flat. With about 1,500 training clips,
a constant learning rate of 1e-4 and no early stopping, the model memorises the training clips.
The training AP printed in `train_log.txt` (the first "Average Precision" line of each epoch)
should confirm this.

### 5.2 The model's level drifts because nothing holds it steady

There is one clip per step, the learning rate never decays, and each test runs straight after the
last updates of an epoch. The model's overall level therefore depends on the last few training
steps. That level is exactly what MAE, R² and the safe-clip numbers are sensitive to (section 4.4).
Learning-rate decay or weight averaging should reduce this (steps B2 and B3).

### 5.3 The logged test labels are shifted by 0.5–1.5 s

Nexar cut every test accident clip so that it ends 0.5, 1.0 or 1.5 s **before** the crash. The
value for each clip is in the Kaggle dataset's `hidden_toa_test/` folder (section 4.6), but these
three runs did not use it. Their manifest puts the crash at the last frame (frame 49) for every
clip (`toa_source = trim_convention`), so every logged test accident label is too small by 0.5 to
1.5 s.

- A perfect model would score MAE 0.82 s and R² 0.60 on the logged labels (section 3). **On the
  logged test labels, lower MAE does not mean better time estimation.**
- An earlier version of this report concluded from this that the model "learned the label
  convention, not the real crash time". The re-scored predictions show that was too strong. The
  1-epoch model follows the real crash time well, and the 20-epoch run's epoch 4 is in between
  (section 4.6).
- mTTA is also measured to the clip end. To get the warning time before the real crash, add the
  clip's value.
- AP is not affected, because it only asks "accident or not".

This was listed as an open issue in [REPO_GUIDE.md](../../REPO_GUIDE.md) (section 4.0b, next
step 5).

### 5.4 Every accident clip has the same target

If all training accident clips were cut to end at the crash (not yet confirmed), all 748 share the
same target curve, 4.9 → 0.0 s. The model can then score well by:

1. deciding "accident or not" for the clip, and
2. playing back a fixed countdown.

It never has to judge *from the video* how close the crash is. Section 4.6 suggests that after one
epoch the model still uses the video, but relies more on this countdown the longer it trains. On
top of that, with H = 5 s the horizon never cuts any accident target (the largest is 4.9 s), so
the censoring part of the design is not tested in these runs.

### 5.5 Why the logged error is largest near impact

Mostly because of the shifted labels (5.3). With the real crash times, the 0–1 s error is
0.71–0.73 s, below the 1–2 s error (section 4.6). What remains: near impact, the target for an
accident clip (about 0 s) and for a safe clip (5 s) are furthest apart. If the model is unsure
whether a clip is an accident, it predicts something in between and gets a large error there.

---

## 6. What we can and cannot claim now

**We can say:**

- The regression head trains stably and works as an accident detector: test AP about 79 %
  (79.0 ± 1.1 % over 20 epochs).
- False alarms are low: 0.6 to 3.7 % of safe frames are predicted under 1 s.
- With the real crash times, the 1-epoch model estimates time to accident with MAE 0.69 s and
  R² 0.42, and it partly reads the real distance from the video (section 4.6).
- 1 to 5 epochs are enough with the current setup. Training longer does not help detection and
  seems to make timing worse.

**We cannot say yet:**

- Real time errors for any epoch other than the two re-scored ones. The logs use the shifted
  labels, and only two prediction files were saved.
- Whether "longer training makes timing worse" holds across epochs and seeds (two checkpoints
  only).
- Whether the regression head detects better or worse than the original VAGNet classifier. There
  is no classifier run under the same protocol. Earlier Kaggle competition submissions use a
  different metric and test set, so they cannot be compared.
- Which epoch is "best" (it was chosen on the test set).

**How to report the current numbers (for example, in a progress report):** give the mean ± SD
over epochs or the last-epoch values, not the best epoch. For example: "AP 79.0 ± 1.1 % and
mTTA 1.67 ± 0.23 s over 20 epochs (last epoch: 78.0 %, 1.55 s). With the real crash times, the
time-to-accident error is MAE 0.69 s and R² 0.42 after one epoch, and MAE 0.81 s and R² 0.15 at
the 20-epoch run's best epoch."

---

## 7. Next steps

In order. **Do part A first.** Tuning against the current test numbers would optimise the wrong
target.

### A. Make the numbers trustworthy

| # | Step | How | Effort |
|---|---|---|---|
| A1 | **Use the real crash times in every run** | **Done for the two saved checkpoints** (section 4.6, `rescore_corrected_labels.py`). **For new runs:** `tools/make_nexar_tta_manifest.py --hidden_toa_dir` now reads `hidden_toa_test/` (`toa_frame = 49 + value × 10` for test accident clips), and notebook section 4 uses it. The logged MAE, RMSE and R² of new runs therefore use the real crash times and cannot be compared with the runs in this report, except section 4.6. Logged mTTA is still measured to the clip end. | done |
| A2 | Confirm how training accident clips were cut | Find the notebook that trimmed the training videos: was it cut at the event time or the alert time? If alert, training targets are about 1.6 s too small as well. | small |
| A3 | **Add a validation split** | Hold out about 15 % of training clips (about 110 accident + 110 safe). Pick the epoch on validation and report test once. Validation labels come from the training clips, so they are correct if A2 confirms the cut. | medium |
| A4 | Fix the logging | Print the epoch-average training loss and training AP at the end of each epoch, and make the notebook read that line (not batch 0). Also save the test predictions for **every** epoch, not only when AP improves, so any epoch can be re-checked. | small |
| A5 | Run the classifier baseline | Same notebook with `--tta 0`. Read AP/mTTA from `train_log.txt` (the results cell only parses regression lines). This answers "does the regression head keep detection quality?" | 1 Kaggle run |
| A6 | Per-clip error check | From `best_test_predictions.npz`: per-clip MAE, a histogram, and plots of the worst clips. Are the big RMSE errors from accident clips the model missed? | small |
| A7 | Repeat with 3 seeds | Add a `--seed` flag. Report mean ± SD. Treat gaps under about 2 AP points or 0.2 s MAE as noise. | 3× runs |

### B. Reduce overfitting and the level swings

| # | Step | How |
|---|---|---|
| B1 | Train less | 1 to 5 epochs, or early stopping on validation (patience 3). AP stops improving after about epoch 4, and the 1-epoch model had the best real timing (section 4.6). |
| B2 | A learning-rate decay that actually happens | Cosine decay to about 1e-6 over the run, or `milestones=[4, 7]`. Or start lower (3e-5). |
| B3 | Average the weights | Exponential moving average of the weights (decay 0.999), or average the last few epochs (SWA). This targets the level swings in section 4.4. |
| B4 | More regularisation | Dropout (0.3) before the last layers; AdamW with weight decay 0.01; small noise or dropout on the VideoMAE features. |
| B5 | Start from the trained VAGNet classifier | Load all layers except the last one (drop the final-layer keys and load with `strict=False`). This is what the proposal means by "extending VAGNet". |

### C. Make the task real time-to-accident regression (largest research gain)

| # | Step | How |
|---|---|---|
| C1 | **Time-shift the training accident clips** | During training, randomly drop the last *k* frames (*k* = 0–15, i.e. 0–1.5 s), add *k*/10 s to every target, and pad the start by repeating the first frame so there are still 50 frames. This (a) matches how Nexar cut the test clips, and (b) gives clips different countdowns, so the model must judge time from the video instead of replaying a fixed clock. Section 4.6 shows the model can read time from the video but loses this with longer training, so this is the most promising step. |
| C2 | A horizon that binds | Re-run with H = 2 s and H = 3 s (the proposal's own example uses 2 s). Frames further from the crash then count as "safe", and the model can focus on the last seconds. |
| C3 | Then tune the loss weights | Only after A1 and A3: try `W_MAX = 10` or `WEIGHT_MODE = "step"` to reduce the 0–1 s error. Judge it on validation. |
| C4 | Approach 1 for comparison | Build the cascaded version from the proposal (classifier gate + regression only on accident frames) and compare it with Approach 2 under the same protocol. |

### Suggested run plan

1. A1: **done**, for the saved predictions (section 4.6) and for new runs (manifest tool and
   notebook).
2. A3 + A4 + A7 code changes, then one 5-epoch run with 3 seeds (current settings) as the new
   baseline, plus A5 (classifier) with the same seeds.
3. B2 + B3 + B5, compared on validation against step 2.
4. C1, then C2 (H = 2 and 3), each compared on validation with corrected test labels.

---

## 8. Files in this folder

| File | What it is |
|---|---|
| `run_1ep.csv`, `run_10ep.csv`, `run_20ep.csv` | The `results_by_epoch.csv` from each Kaggle run |
| `fig1_metrics_by_epoch.png`, `fig2_mae_by_range.png`, `fig3_bias_tradeoff.png` | Figures 1–3 |
| `make_figures.py` | Redraws Figures 1–3: `python docs/results/nexar_tta/make_figures.py` |
| `hidden_toa_test.csv` | How many seconds before the crash each test accident clip ends (from the Kaggle folder `hidden_toa_test/`) |
| `preds_1ep_epoch0.npz`, `preds_20ep_epoch4.npz` | The saved test predictions (`best_test_predictions.npz`) of the two checkpoints. Not stored in git: `.gitignore` excludes `*.npz` |
| `rescore_corrected_labels.py` | Re-scores those predictions with the real crash times and draws Figure 4: `python docs/results/nexar_tta/rescore_corrected_labels.py` |
| `rescore_summary.csv` | All numbers of section 4.6, old and corrected labels, per group |
| `fig4_corrected_labels_*.png` | Figure 4 |

Logs and checkpoints are still in each Kaggle version's Output tab.

---

## Appendix: 20-epoch run, every epoch

| Epoch | AP % | mTTA s | MAE s | RMSE s | R² | 0–1 s | 1–2 s | 2–5 s | safe mean s | false alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 77.91 | 1.19 | 1.087 | 1.460 | −0.024 | 1.608 | 1.415 | 0.804 | 4.41 | 1.4 % |
| 1 | 79.01 | 1.48 | 1.370 | 1.777 | −0.516 | 2.177 | 1.904 | 0.922 | 4.78 | 0.7 % |
| 2 | 80.51 | 1.38 | 1.011 | 1.456 | −0.018 | 1.432 | 1.268 | 0.786 | 4.58 | 1.9 % |
| 3 | 78.43 | 1.75 | 1.592 | 2.146 | −1.210 | 2.730 | 2.066 | 1.055 | 5.00 | 0.6 % |
| 4 | 80.55 | 1.31 | 0.831 | 1.347 | 0.129 | 1.245 | 1.168 | 0.581 | 4.51 | 2.2 % |
| 5 | 78.20 | 1.94 | 0.827 | 1.361 | 0.110 | 1.289 | 1.162 | 0.562 | 4.38 | 3.5 % |
| 6 | 78.82 | 1.58 | 0.997 | 1.568 | −0.181 | 1.562 | 1.314 | 0.703 | 4.71 | 1.8 % |
| 7 | 79.84 | 1.75 | 0.974 | 1.464 | −0.029 | 1.422 | 1.282 | 0.723 | 4.50 | 2.7 % |
| 8 | 79.80 | 1.86 | 0.779 | 1.346 | 0.129 | 1.283 | 1.081 | 0.510 | 4.37 | 2.9 % |
| 9 | 76.75 | 1.42 | 0.682 | 1.247 | 0.253 | 1.111 | 0.963 | 0.445 | 4.28 | 3.3 % |
| 10 | 79.88 | 1.82 | 1.058 | 1.659 | −0.322 | 1.710 | 1.431 | 0.716 | 4.65 | 2.1 % |
| 11 | 78.02 | 1.89 | 0.953 | 1.514 | −0.101 | 1.484 | 1.263 | 0.672 | 4.49 | 3.4 % |
| 12 | 77.37 | 1.50 | 0.981 | 1.540 | −0.139 | 1.438 | 1.220 | 0.750 | 4.71 | 2.3 % |
| 13 | 78.91 | 1.81 | 0.980 | 1.603 | −0.234 | 1.634 | 1.350 | 0.638 | 4.59 | 2.1 % |
| 14 | 79.47 | 1.65 | 0.766 | 1.204 | 0.303 | 1.122 | 1.092 | 0.539 | 4.09 | 3.7 % |
| 15 | 80.12 | 1.98 | 0.884 | 1.465 | −0.031 | 1.428 | 1.180 | 0.604 | 4.58 | 2.6 % |
| 16 | 79.71 | 1.86 | 0.913 | 1.531 | −0.125 | 1.503 | 1.289 | 0.591 | 4.56 | 2.4 % |
| 17 | 80.05 | 1.91 | 1.007 | 1.657 | −0.318 | 1.678 | 1.338 | 0.673 | 4.72 | 2.0 % |
| 18 | 78.16 | 1.78 | 0.717 | 1.338 | 0.140 | 1.174 | 0.958 | 0.484 | 4.47 | 3.2 % |
| 19 | 77.99 | 1.55 | 1.025 | 1.639 | −0.289 | 1.618 | 1.317 | 0.730 | 4.79 | 2.2 % |
