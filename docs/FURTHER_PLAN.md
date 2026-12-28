# Further plan: what the Nexar and DoTA results say, and how to improve them

Written 2026-12-28, for Approach 1 (gate + regression head). Based on the three result folders in `results/`, both cascade notebooks, the repo code and the VAGNet paper.

**How the numbers were made.** "Report" = copied from `cascade_report.json` or `history.csv`. "Re-computed" = calculated from the saved `cascade_test_predictions.npz`. Nothing was retrained for this document. Where a cause is not proven, it is marked **hypothesis** and has a test.

---

## 1. Summary

1. **The gate works, more so on DoTA than on Nexar.** Test clip AP is 82.0 on DoTA and 70.9 on Nexar.
2. **The regression head does not yet read time from the scene.** On both datasets it is worse than a simple rule that uses only the frame number. This is the most important problem.
3. **The main cause is the training data, not the head size or the loss.** Every Nexar training crash is on frame 49, so frame number alone gives the answer. In the test set the crash is at frame 54, 59 or 64, so that shortcut fails.
4. **Some reported numbers cannot be used as they are.** DoTA mTTA (4.50 s) is larger than the maximum possible (3.44 s), and 291 of the 298 DoTA test clips share a source video with training.
5. **What to do first:** fix the measurements (no training), run four short checks, then train with random time windows. Only after that change the model.

---

## 2. Results

### 2.1 Main numbers (test split)

| | Nexar, old timing | Nexar, real timing | DoTA, real timing |
|---|---|---|---|
| Test clips | 1344 | 1344 | 298 |
| Threshold chosen on validation | 0.05 | 0.40 | 0.90 |
| Clip AP (repo `evaluation()`) | 70.0 | **70.9** | **82.0** |
| Frame AP | 0.689 | 0.637 | 0.794 |
| Non-accident clips with a false alarm | 91.8 % | **72.9 %** | **33.6 %** |
| Accident clips detected | 98.5 % | 95.2 % | 88.6 % |
| Regression MAE, all hazard frames | 0.985 s | **1.089 s** | **0.759 s** |
| Regression R² | 0.33 | **-0.17** | 0.35 |
| **Best frame-number rule, MAE** | (labels were wrong) | **0.867 s** | **0.610 s** |

The frame-number rule is "crash on the last frame" for Nexar and "crash at the average training frame, 33.2" for DoTA.

**Do not read the two Nexar columns as "the model improved".** Training labels were the same in both runs. Only the test labels changed. When the old run is re-scored with the real timing, the two runs are almost equal (re-computed clip AP 0.705 and 0.710; MAE on emitted frames 1.08 s and 1.11 s).

### 2.2 The regression head compared with simple rules (re-computed, frames where the gate fired)

| Predictor | Nexar MAE | DoTA MAE |
|---|---|---|
| Regression head | 1.107 | 0.727 |
| Always the same number (median) | 1.045 | 0.941 |
| Frame-number rule from training | **0.862** | **0.604** |
| Head minus rule, 95 % interval | +0.20 to +0.29 | +0.08 to +0.17 |

The intervals are above zero, so the head is worse than the rule on both datasets, and this is not random noise.

**Does the head know anything beyond the frame number?** I removed the effect of the frame number from both the prediction and the true time, then measured the correlation that remains:

| | Correlation left | 95 % interval |
|---|---|---|
| Nexar | 0.06 | -0.01 to 0.13 |
| DoTA | -0.03 | -0.15 to 0.08 |

Both intervals include zero. **The head is mostly a clock.** There is one hopeful sign: on the last Nexar frame, the average prediction rises with the true time (1.11, 1.26 and 1.49 s for true values 0.5, 1.0 and 1.5 s). So a weak real signal exists close to the crash.

### 2.3 The gate at a fair false-alarm rate (re-computed)

| | Nexar | DoTA |
|---|---|---|
| Accidents found when 10 % of safe clips alarm | 32 % | 51 % |
| Accidents found when 20 % of safe clips alarm | 56 % | 77 % |
| Accident clips already alarming on frame 0, at the chosen threshold | 62 % (safe clips: 33 %) | 37 % (safe clips: 18 %) |

On Nexar the gate mostly judges "does this scene look risky?" from the first frame. The separation between accident and safe clips does improve towards the crash (AUC 0.68 at frame 0, 0.79 at frame 45), so it does use some motion or scene change.

### 2.4 Validation and test do not agree on Nexar

Validation clip AP is **92.1** and validation frame AP is 0.870, but test clip AP is **70.9**. On DoTA the gap is small (86.4 and 82.0).

Test clips end 0.5 to 1.5 s before the crash, so the model never sees the crash there. That is part of the gap but cannot be all of it: even if the last 10 frames of every test accident were scored perfectly, frame AP would only rise from 0.696 to 0.784, still well below 0.870. (These two use every frame of an accident clip as positive, to match validation.) Section 4 tests the other possible causes.

### 2.5 Compared with the VAGNet paper

| | Paper AP | Our AP |
|---|---|---|
| Nexar | 81.25 | 70.9 |
| DoTA | 96.66 | 82.0 |

These are **not the same protocol**. Ours is causal and chooses the epoch on validation. The repo trainers save the best epoch **on the test split** ([train_nexar.py:271](../train_nexar.py#L271), [train_dota.py:152](../train_dota.py#L152)) and use `InstanceNorm`, which lets future frames affect earlier ones ([transnet_model.py:61](../models/transnet_model.py#L61)). The DoTA features and splits also differ. Check C4 measures how much of the gap this explains.

---

## 3. Why the results look like this

| # | Cause | Evidence | Status |
|---|---|---|---|
| R1 | **Frame number gives away the answer in Nexar training.** All 748 training crashes are on frame 49. | Manifest. The head's average error on test (-0.80 s) is almost the same as that of the frame-49 rule (-0.86 s). | Proven |
| R2 | **DoTA has a weaker version of the same shortcut.** 43 % of crashes are exactly on frame 40. | Manifest; section 2.2. | Proven |
| R3 | **The shared embedding is not trained to hold time.** With `H = 5`, the Nexar gate target is 1 on all 50 frames of an accident clip, so stage A never needs to know *when*. Stage B then freezes that embedding. Stage C was 0 epochs in every run. | Notebook sections 6 and 8, `epochs: [20, 20, 0]`. | Design fact; size of the effect untested |
| R4 | **Late frames mean "safe" in DoTA training.** Frames after the crash are masked, so frames 41 to 49 come almost only from safe clips. | Safe-clip gate score falls from 0.31 to 0.11 along the clip on DoTA, but stays at 0.35 to 0.40 on Nexar. | Likely, but small: with equal-length safe clips, AP hardly changes |
| R5 | **The model is large for the data.** About 10.5 million weights for 1349 (Nexar) training clips. | DoTA train loss falls from 0.35 (epoch 9) to 0.19 while validation frame AP falls from 0.855 to 0.803. | Proven overfitting |
| R6 | **Validation is small and noisy**, so the threshold is unstable. | The same Nexar settings gave thresholds 0.05 and 0.40. Nexar validation has 149 clips. | Proven |
| R7 | **Validation clips may have been used to fine-tune the features.** The dataset is called `...finetuned-features`, but the extraction notebook uses the plain `VideoMAEv2-base`, and the paper says the extractor is frozen. | Names only. | **Hypothesis**, see C2 |
| R8 | **Safe and accident clips may be cut differently in train and test.** The trimming code is not in the repo. | None yet. | **Hypothesis**, see C3 |

Two details that matter for the fix:

* **The model has no positional encoding, although the proposal says it has a sinusoidal one.** It still learns position, because a causal model can count how many earlier frames it sees ([Haviv et al. 2022](https://arxiv.org/abs/2203.16634)). **Do not simply add the sinusoidal encoding now.** It would make the shortcut stronger. Correct the proposal text or add *relative* time (M2).
* **The first frames are also a clue.** The extractor repeats the first frame to fill its 16-frame window, so early features look like a still image. This tells the model "the clip just started".

---

## 4. Phase 0: fix the measurements and find the causes (do this first)

### 4.1 Fix the metrics (no training)

| # | Change | Why |
|---|---|---|
| F1 | **Correct mTTA.** `evaluation()` multiplies a relative time by 5 s for every clip ([eval_utils.py:92](../eval_utils.py#L92)). That is only right when the crash is at the clip end. | DoTA reports 4.50 s, but the average crash is at 3.44 s. Corrected (re-computed): **DoTA about 2.8 s, Nexar about 3.5 s** measured to the real crash. |
| F2 | **Add the frame-number rule and `frame_only_check` to both notebooks**, next to every MAE. | They show whether the head reads the scene. The Nexar notebook has no average-frame rule. |
| F3 | **Report recall at 10 % and 20 % false alarms.** Choose the threshold with `FA_BUDGET = 0.2`, and copy that option to the Nexar notebook. | Max F1 on balanced data gave 73 % false alarms on Nexar. |
| F4 | **For Nexar, also report last-frame AP for each gap (0.5, 1.0, 1.5 s) and the mean.** | This follows the official Nexar metric. Our run, with equal numbers of safe clips: 0.797, 0.778, 0.762, **mean 0.779**. |
| F5 | **Save more:** raw `tta_pred`, `toa_frame`, `valid`, and the same arrays for **validation**. | Only gated values are saved now, and no validation output, so 2.4 cannot be studied without rerunning. |
| F6 | **Split DoTA by source video**, 5 folds, using `GroupKFold`. | 291 of 298 test clips share a source with training. The paper grouped by source. [cross_validate_dota.py:343](../cross_validate_dota.py#L343) uses plain `KFold`; [cross_validate_dada.py:360](../cross_validate_dada.py#L360) already does it correctly. |
| F7 | **Use 3 to 5 seeds** and report mean ± standard deviation. | One run cannot show a gain of 1 or 2 points. The 95 % interval of Nexar clip AP is about ±4 points; on DoTA about ±6. |

Helper functions, tested on the saved predictions:

```python
import numpy as np

def frame_only_check(pred, lead, frame):
    """Correlation of prediction and true time left, after removing the frame number from both.
    Near 0 = the head is only a clock. Use hazard frames only, as 1-D float arrays."""
    r = lambda v: v - np.polyval(np.polyfit(frame, v, 1), frame)
    return np.corrcoef(r(pred), r(lead))[0, 1]

def mtta_seconds(P, label, toa, valid, fps=10, n_thr=200):
    """Mean seconds from first alarm to the REAL crash, averaged over recall."""
    V = np.where(valid, P, -1.0)[label == 1]; a = toa[label == 1]
    pts = {}
    for th in np.quantile(V[V >= 0], np.linspace(0, 1, n_thr)):
        A = V >= th; hit = A.any(1)
        pts.setdefault(round(hit.mean(), 6), []).append(((a - A.argmax(1))[hit] / fps).mean())
    r = np.array(sorted(pts)); t = np.array([np.mean(pts[x]) for x in r])
    return float(np.interp(np.linspace(r[0], 1, 200), r, t).mean())

def recall_at_far(P, label, valid, far=0.2):
    """(recall, real false-alarm rate, threshold). An alarm is a score strictly above the threshold."""
    s = np.where(valid, P, -1).max(1); neg = np.sort(s[label == 0])[::-1]
    thr = neg[int(far * len(neg))]
    return float((s[label == 1] > thr).mean()), float((s[label == 0] > thr).mean()), float(thr)
```

### 4.2 Four checks that decide what to do next

One full run takes about 12 minutes on Nexar and 10 minutes on DoTA (from `history.csv`), plus setup.

| # | Check | How to read it |
|---|---|---|
| C1 | **Hide the crash in validation.** Use the saved gate checkpoint. Score Nexar validation again without the last 5, 10 and 15 frames. Also plot AUC against time left, for validation and test. | If validation is still much better than test **at the same time left**, seeing the crash is not the reason. Go to C2 and C3. |
| C2 | **Use the plain features.** Train stage A on `nexar-videomae2-full-30fps-feat-no-ego`, taking frames `[2::3]` to get 50 frames. | If validation falls towards test, the "finetuned" features have seen the validation clips. Then Nexar validation cannot choose epochs or thresholds. The windows also differ (0.5 s of video, possibly 1.6 s in the other set), so ask `vipooshanvip` how the features were made as well. |
| C3 | **Can a simple model tell train from test?** Train logistic regression on the mean feature of *safe* clips only: train split or test split? | AUC far above 0.5 means the two were cut or processed differently. |
| C4 | **Explain the gap to the paper.** Four runs of stage A: causal fix on or off, epoch chosen on validation or test. | Shows how many AP points come from future leakage and from choosing on test. This is also a strong result for the thesis. |

**Check the DoTA crash frames by eye too.** The crash times come from a different dataset than the features. The shift test supports them (best shift 0, but correlation only 0.28). However, in `toa_alignment_check.png` the real crash frames look almost the same as the shuffled ones, so that plot does not confirm them. Watch 20 clips and compare. If crash times are wrong by several frames, no model can learn them.

---

## 5. Phase 1: fix the training data (biggest expected gain for TTA)

### T1. Random time windows, using the features you already have

Cut a random 30-frame window from each clip in every epoch. The same frame number then means a different time left, so the model must look at the scene.

```python
def crop_window(n_frames, toa_frame, label, rng, win=30, max_gap=20):
    """Random window [s, end). The returned crash frame is counted from the window start."""
    last_end = n_frames if label == 0 else min(n_frames, toa_frame + 1)
    if label:
        gap = rng.integers(0, max_gap + 1)                     # hide the last `gap` frames before the crash
        end = max(win, last_end - gap) if last_end >= win else last_end
    else:
        end = rng.integers(win, n_frames + 1)
    s = max(0, end - win)
    return s, end, (toa_frame - s if label else -1)
```

Four rules:
* **Move the start of the window.** Hiding only the end does not help: the model is causal, so earlier outputs would not change.
* Build the graph and targets **after** cutting, from the returned crash frame.
* **Test with the same window length.** For frame `t`, give the model the last 30 frames up to `t`. Otherwise it meets positions it never saw in training.
* Validate on fixed random windows (same seed every epoch), so validation is not solved by frame number either.

This also fixes R4, because safe clips no longer reach later positions than accident clips in most windows.

### T2. Extract longer Nexar clips (the proper fix)

T1 cannot teach times above 4.9 s, but Nexar test times go up to 6.4 s. The original training videos are about 40 s long.

* For each training video, extract features for the **10 s before the crash** (100 frames), and the same length from safe videos.
* Then cut random 50-frame windows that end **0 to 2 s before the crash**. This matches how the test clips were made.
* Use real earlier frames for the first windows instead of repeating frame 0.
* Use the event time from Nexar's own `train.csv`. This also settles whether training clips really end at the crash, which is still only assumed.
* Cost: about 4 hours of GPU at the speed in the extraction log (0.09 s per frame, 150,000 frames). Batching the windows should reduce it.

### What to expect

Validation MAE will probably get **worse** at first, because the shortcut is gone. That is correct. Judge T1 and T2 by `frame_only_check` and by the comparison with the frame-number rule *on random windows*, not by the old MAE.

Nexar test timing has only three values (0.5, 1.0, 1.5 s), so a rule tuned on the test set could reach 0.33 s without looking at the video. Never tune an offset on test. For Nexar, also report MAE on the **last frame**, for each gap.

---

## 6. Phase 2: improve the model

Do these in order, one change at a time, after T1 works.

### M1. Predict time in steps instead of one number (recommended main change)

Replace the single regression output with probabilities for "crash in 0 to 0.25 s, 0.25 to 0.5 s, ..., up to 5 s" and "no crash within 5 s".

* **Gate** = probability of a crash within 2 s. **TTA** = average time of the crash bins.
* It keeps the cascade idea, but both answers come from the same probabilities, so they cannot disagree.
* Safe clips need no made-up value: they are simply "no crash seen while the clip lasted".
* It trains the shared embedding to hold time, which fixes R3.
* It gives an uncertainty for free. This is useful, because time to a crash is often not knowable 4 s ahead.

A related published method predicts the crash at future steps from 0.1 to 2.0 s ([Temporal Occurrence Prediction](https://arxiv.org/html/2510.22260v1)).

**Cheaper version to try first:** keep the current heads, set `HORIZON = 2`, `GATE_POS_WEIGHT = 3`, `EPOCHS_JOINT = 5`. No new code is needed.

### M2. Relative time and motion
* Give each graph edge its time distance (`edge_dim=1` in `TransformerConv`). The model learns order and speed without absolute position.
* Add the change in features, `x[t] - x[t-5]`, as extra input. Approaching objects are about change.

### M3. Smaller model, less overfitting
* Try `EMB_DIM = 128` and `64`, and dropout 0.3.
* Use 8 to 16 clips per step instead of 3, with a cosine learning rate.
* Stop early: the best gate epoch was 14 on Nexar and 9 on DoTA.
* Compare against a very simple model (one GRU or one linear layer). If it is equal, the graph is not helping on this data.

### M4. Loss weights (low priority)
`WEIGHT_MODE = "linear"` gives frames near the crash up to 5 times more weight, while MAE counts all frames equally. Compare with `"none"` after T1.

---

## 7. Phase 3: better features and more data (biggest expected gain for AP)

| # | Step | Reason |
|---|---|---|
| D1 | **Fine-tune the last 2 to 4 blocks of VideoMAE-V2** on training clips only, with windows cut as in T2. **Make the validation split first**, and never fine-tune on it. | In Nexar's BADAS paper, a fine-tuned base model reached 0.928 AP and a frozen one 0.707 ([source](https://arxiv.org/html/2510.14876v1); a different backbone, V-JEPA2, and the table does not name its dataset). |
| D2 | **Train on Nexar + DoTA + DADA together**, then fine-tune on each. Use one extractor for all. | About 600 to 750 accident clips per dataset is very little. DADA adds 938. |
| D3 | **Average 5 seeds.** | Simple, and usually gives a small, stable gain. Good for the final table. |

D1 needs the most GPU time. Start it only when Phases 0 and 1 are finished. It also changes the "frozen teacher" in the proposal, so agree it with the supervisors.

---

## 8. Order of work

| Step | Run | Continue when |
|---|---|---|
| 1 | F1 to F7 in both notebooks; rescore saved results | Metrics are possible values (mTTA below the average crash time) |
| 2 | C1 to C4, and 20 DoTA clips by eye | You know why Nexar validation is 21 points above test |
| 3 | T1 on DoTA and Nexar, 3 seeds | `frame_only_check` interval is **above 0** |
| 4 | T2 feature extraction, repeat step 3 | Head beats the frame-number rule on random windows |
| 5 | `H = 2` + joint training, then M1 | MAE or recall at 20 % false alarms improves by more than the spread between seeds |
| 6 | M2, M3, M4, one at a time | Same rule |
| 7 | D1, D2, then D3 for the final table | Final test, scored once |

**If step 3 fails** (still a clock after random windows), check the DoTA crash frames again and go to D1. The features themselves may not hold timing information. That would be a real finding, and worth reporting.

Use validation for every decision above. The test splits have now been looked at several times, including in this document, so final claims should rest on the 5-fold DoTA results and on settings fixed before the last Nexar test.

---

## 9. What not to spend time on

* **Much tuning of alarm smoothing.** Tested on the saved predictions (moving average, 5 of 5, 8 of 10). At 20 % and 30 % false alarms, recall changed by less than 4 points, in both directions. At 10 %, a moving average (weight 0.3) added about 1 to 6 points. Add that one line at the end, choose it on validation, and move on.
* **More epochs.** The gate already overfits.
* **A larger regression head, or Huber against MSE.** The missing part is information, not head size.
* **Absolute positional encoding** before T1.
* **Knowledge distillation**, until the teacher beats the frame-number rule. A student would copy the shortcut.

---

## 10. Small fixes in the repo

* The DoTA result came from an older version of the notebook: it used 20/20 epochs (now 12/15), and its report has no `toa_alignment` or `thr_rule`. Rerun before quoting it as the current notebook.
* The two notebooks are mostly copies of each other. Move `CascadeNet`, `gate_targets`, the losses and the metrics to one file (for example `cascade.py`) with tests, so each fix is made once.
* There is no `.gitignore`. Add `*.pth` and `__pycache__/`. Each checkpoint is 42 MB, and `cascade_stage_gate (1).pth` is an exact copy of `ckpt/cascade_stage_gate.pth`.
* Record the seed, git commit and dataset version in `cascade_report.json`.

---

## 11. What can be claimed today

**Safe to say**
* The cascade runs end to end and does not see the future (causality probe about 6e-8).
* The gate separates accident and safe clips clearly better than chance on both datasets.
* Using the real Nexar test timing exposed a position shortcut in the regression head. Finding and measuring this is a contribution in itself.

**Do not say yet**
* That the model estimates time to accident from the scene.
* That the second Nexar run is better than the first.
* That DoTA mTTA is 4.50 s, or that DoTA test AP is free of source leakage.
* That the results are directly comparable with the VAGNet paper.

---

## Sources

* VAGNet paper: [arXiv 2604.09305](https://arxiv.org/html/2604.09305) (Table 2 numbers)
* Nexar dataset and challenge: [arXiv 2503.03848](https://arxiv.org/html/2503.03848v1)
* BADAS (Nexar): [arXiv 2510.14876](https://arxiv.org/html/2510.14876v1)
* Temporal Occurrence Prediction: [arXiv 2510.22260](https://arxiv.org/html/2510.22260v1)
* Position without positional encoding: [arXiv 2203.16634](https://arxiv.org/abs/2203.16634)
