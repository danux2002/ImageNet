# KD shared contract: DoTA (MoViNet and MobileViTv3 students)

Both DoTA plans follow these rules so that their results can be compared directly:

- [PLAN_KD_DOTA_MOVINET.md](PLAN_KD_DOTA_MOVINET.md) (person A)
- [PLAN_KD_DOTA_MOBILEVITV3.md](PLAN_KD_DOTA_MOBILEVITV3.md) (person B)

This file **extends** the Nexar contract, [../KD_SHARED_CONTRACT.md](../KD_SHARED_CONTRACT.md). Every rule there still applies unless a section below replaces it. To change something here, agree on it with the other person first and update this file. Do not change it in only one plan.

## 0. What is different from Nexar

| Topic | Nexar (done) | DoTA (this contract) |
|---|---|---|
| Videos | `.mp4`, 10 fps, 50 frames | `.avi` in `dota_videos/{training,testing}/{positive,negative}/` of the Kaggle dataset `uom180668d/dota-dada-videos`. The `dada_videos/` folder next to it is **not** used. |
| Teacher features | `nexar-videomae2-finetuned-features` (exists) | **`vipooshanvip/dota-videomae2-feat-no-ego`** (version 2, 1,490 files, 153.73 kB each = (50, 768) float32). Layout is **flat**: `<root>/<positive\|negative>/<id>.npy`, no training/testing level. (The `i3d_feat/` folder of the metadata dataset is SlowFast, not the teacher.) See §3. |
| Clip ids | `00012` | `0RJPQ_97dcs_001878` (positive), `0RJPQ_97dcs_001878-neg-2-0` (negative). The first 11 characters are the YouTube video id, so **several clips share one source video**. |
| KD split | stratified by class | stratified by class **and grouped by source video** (§5), generated once and read by both people |
| Accident time | last frame (assumed) | per clip in `toas/<id>.txt`, usually in the middle of the clip |
| Stage 2 | `train_nexar.py` (classification) | `kd/dota_stage2/stage2_dota.py` (shared; classification: AP and mTTA): `dataset_dota.CrossValDataset` + the `train_dota.py` training loop on `train_split.txt` / `test_split.txt` (§8). There is no TTA-regression trainer for DoTA, so the MAE/RMSE/R² columns are not part of this contract. |
| Label rule | `neg` in the filename | same (`dataset_dota.py:128`) |

## 1. Working in parallel

| | Person A: MoViNet | Person B: MobileViTv3 |
|---|---|---|
| Branch | from your Nexar branch, e.g. `kd/dota-movinet` | from your Nexar branch, e.g. `kd/dota-mobilevitv3` |
| Code folder | `kd/movinet/` (extend the Nexar code) | `kd/mobilevitv3/` (extend the Nexar code) |
| Kaggle notebook | `notebooks/kd_dota_movinet_kaggle.ipynb` | `notebooks/kd_dota_mobilevitv3_kaggle.ipynb` |
| Kaggle output dir | `/kaggle/working/kd_dota_movinet/` | `/kaggle/working/kd_dota_mobilevitv3/` |
| Exported-feature Kaggle dataset | `dota-student-feat-movinet-a0` | `dota-student-feat-mobilevitv3-s` |
| Results file | `kd/movinet/RESULTS_DOTA.md` | `kd/mobilevitv3/RESULTS_DOTA.md` |

- Reuse your own Nexar code. Its scripts already take the video root, feature root and split folder as arguments, so the DoTA work is a few small additions, not a new student.
- **Nexar behaviour must not change.** Every DoTA addition sits behind a new flag whose default is the Nexar behaviour. Re-run your three tests from `tests_causal.py` after the changes.
- Do not edit the other person's folder. Do not edit `train_dota.py`, `dataset_dota.py`, `models/` or `eval_utils.py`.
- Shared, written once: `kd_splits_dota/` (§5), `kd/dota_stage2/stage2_dota.py` and `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb` (§8, written by person B; change them only together).
- **Person A:** the teacher is flat (`<cls>/<id>.npy`). The Nexar MoViNet `data.py` derives the split from the feature path (`split_of`), which gives `unknown` for these files. Take the split from the video path instead, and look the teacher up by `<cls>/<id>` (see `feat_layout()` / `teacher_npy()` in `kd/mobilevitv3/data.py`).

## 2. Paths (the same CONFIG cell in both notebooks)

```python
# ---------------- CONFIG: leave "" to auto-detect under /kaggle/input ----------------
DOTA_VIDEO_ROOT   = ""   # folder holding training/ and testing/ with .avi files   (auto: **/dota_videos)
DOTA_TEACHER_ROOT = ""   # VideoMAE-V2 teacher, flat <root>/<positive|negative>/<id>.npy, (50,768)
DOTA_META_ROOT    = ""   # folder with obj_feat/, frames_stats/, toas/, splits_dota/, obj_idx_to_labels.json
SPLIT_DIR         = "kd_splits_dota"                   # inside the repo clone
OUT_ROOT          = "/kaggle/working/kd_dota_<model>"   # movinet | mobilevitv3
```

Auto-detection: copy the `find_dirs` / `pick` / `is_768_features` / `find_meta` / `find_teacher` helpers from section 2 of `notebooks/kd_dota_mobilevitv3_kaggle.ipynb`. They find
- the folder named `dota_videos` that contains `training/`;
- the folder that holds both `splits_dota/` and `obj_feat/`;
- the teacher: a folder whose `positive/` (or `training/positive/`) holds `(50, 768)` `.npy` files. Folders named `training`/`testing` and paths containing `student` are excluded, and paths containing `videomae` are preferred.

If any of them finds zero or several candidates, it stops and asks you to set the path by hand. Kaggle mounts a dataset either at `/kaggle/input/<slug>/` or at `/kaggle/input/datasets/<user>/<slug>/`, and the recursive glob covers both. The `(50, 768)` test rejects the SlowFast `i3d_feat/` folder.

## 3. Teacher features (decide this before anything else)

The Stage-2 teacher baseline and both students must use **the same** (50, 768) DoTA features.

**Decided: option A, `vipooshanvip/dota-videomae2-feat-no-ego`** (the supervisor's DoTA VideoMAE-V2 set; version 2, 1,490 clips, flat `<positive|negative>/<id>.npy`). Which checkpoint made it (`VideoMAEv2-base` or fine-tuned) is not recorded. Run the pre-check below and write the result in §11. On Nexar the stored features did **not** match `VideoMAEv2-base` (cosine about 0.20).

Option B below is kept only in case that dataset turns out to be unusable.

**Option B: extract them ourselves** (one person, once; by default person B, who owns the DoTA Kaggle datasets). Publish the result as `dota-videomae2-base-feat`. Follow `notebooks/nexar-videomae2-feature-extraction-full-data.ipynb` exactly:

- Model: `OpenGVLab/VideoMAEv2-base`, `trust_remote_code=True`, eval mode, fp32.
- For every frame *t* of the 50: a 16-frame causal window ending at *t*. Pad the start by repeating frame 0.
- Each frame: `cv2` BGR→RGB, PIL `Resize((224,224))` (squash), `ToTensor`, `Normalize` with the `VideoMAEImageProcessor` mean/std. Shape `(1, 3, 16, 224, 224)`. The model output (768) is the feature.
- Save `<out>/<training|testing>/<positive|negative>/<id>.npy`, float32, shape (50, 768). `<id>` is the video stem.
- Speed-up: put several windows of one clip in one batch (for example 10 per forward pass). Check on 2 clips that the batched output equals the one-window-at-a-time output (max abs difference < 1e-4). Skip files that already exist, so a second session can resume.
- Cost: the Nexar run did about 11 windows/s on a P100 without batching. DoTA needs `N_clips × 50` windows, so roughly `N_clips × 50 / 11 / 3600` hours before batching.
- Code: `kd/dota_teacher/extract_videomae.py` and `notebooks/dota_videomae2_feature_extraction.ipynb`.

**Either way, check before Stage 1:**
1. Run the teacher pre-check from the Nexar contract §10 on 3 DoTA clips (`RUN_PRECHECK = True` in the KD notebook). Under option B it must pass (> 0.99), which checks the extraction code. Under option A record the number; if it fails, write in the results that the teacher is "the attached features", as was done on Nexar.
2. Check that Stage 2 can read every clip: `python kd/dota_stage2/stage2_dota.py --meta_root <meta> --feat_root <teacher> --out_dir <dir> --prepare_only`. For every line of `train_split.txt` / `test_split.txt` it checks the object features, `frames_stats/<cls>/<id>.npy`, the toa of positives and a `(50, 768)` feature, and prints what is missing. Run it again on each student export (the KD notebook does this in section 11).

## 4. Data

- **Videos:** `.avi`. Each clip must have **50 frames** (`dataset_dota.py` uses `n_frames = 50`, `--fps 10`). If the pairing report shows any other count, stop and find out why. Do not subsample unless the pre-check confirms the alignment.
- **Pairing key:** `<split>/<cls>/<stem>`. On DoTA the video stem and the `.npy` stem are identical (the `-neg-` marker is in the middle of the name, so no suffix stripping is involved).
- **KD pool:** paired `training` clips whose stem appears in `splits_dota/train_split.txt` (stem = `line.split("/")[-1].split(".")[0]`, as in `dataset_dota.py:140`). Print the paired training clips that are not in that list, and the list entries with no clip.
- **`testing` clips:** never used for training, selection or statistics. They are only exported (§7).
- **Frame preprocessing and augmentation:** unchanged from Nexar §3 (squash-resize the whole frame, no geometric augmentation, each student keeps its own input size and normalisation).

## 5. KD split (one file, both read it)

- Grouping: the source video is the first 11 characters of the stem (the YouTube id, e.g. `0RJPQ_97dcs`). Assert that `stem[11] == "_"` for every clip. If some ids break this, report them and agree on a rule before continuing.
- Grouping keeps every clip of one source video (positives and the negatives cut from it) on the same side, so kd_val is not a near-copy of kd_train.
- Reference implementation. Paste it **verbatim** into both `data.py` files:

```python
def make_kd_split_grouped(keys, seed=42, val_frac=0.1):
    """keys like 'training/positive/0RJPQ_97dcs_001878'. Returns (train, val), both sorted."""
    keys = sorted(k for k in keys if k.startswith("training/"))
    group = lambda k: k.split("/")[2][:11]
    groups = sorted({group(k) for k in keys})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_target = int(round(val_frac * len(keys)))
    val_groups, n_val = set(), 0
    for g in groups:
        if n_val >= n_target:
            break
        val_groups.add(g)
        n_val += sum(group(k) == g for k in keys)
    val = sorted(k for k in keys if group(k) in val_groups)
    train = sorted(k for k in keys if group(k) not in val_groups)
    return train, val
```

- Print the class counts of kd_train and kd_val and the number of groups. The class balance is not forced; it is accepted if the positive share of kd_val is within 5 points of kd_train's. If it is not, tell the other person before training.
- Whoever gets here first writes `kd_splits_dota/kd_train.txt` and `kd_splits_dota/kd_val.txt` (one key per line), commits them, and posts their SHA-256. The other person's code regenerates the split and **raises** if it differs from the committed files (both Nexar codebases already do this).
- Nexar note: the two Nexar `make_kd_split` functions shuffle the classes in a different order (MoViNet positive then negative, MobileViTv3 negative then positive), so the same seed gives two different splits. Compare the two Nexar `kd_splits/` files before the Nexar numbers go into the final report. The grouped rule above has no class loop, so it does not have this problem.

## 6. Normalisation, loss, interface (unchanged)

- Nexar §5 (loss) and §6 (causal, streaming) apply as written. Compute `teacher_stats.npz` on the **DoTA** kd_train and keep it in `OUT_ROOT`. Never reuse the Nexar stats.
- Select the checkpoint on KD-val mean cosine.
- Extra diagnostic (not for selection): for the positive kd_val clips, the mean cosine on frames before the accident (`t < toa`) and from the accident on (`t >= toa`), with `toa` read from `<DOTA_META_ROOT>/toas/<id>.txt` exactly as `dataset_dota.py:102-112` reads it.

## 7. Export and Stage-1 test evaluation

- Export **all** paired clips (training and testing) to `<out_root>/<split>/<cls>/<id>.npy`, float32, (50, 768). This is a tree, unlike the flat teacher; the Stage-2 runner reads both layouts through the same symlink view, so the two are treated identically. Reload 5 random files and compare them with the in-memory output.
- From the same pass, report the student-vs-teacher mean cosine and normalised MSE for each of the four buckets. The **testing** buckets are the Stage-1 test result (on Nexar this was a separate notebook; here it is part of the export). `kd/mobilevitv3/eval_stage1.py` adds kd_val, cosine by frame, the cosine before / from the accident and teacher-only reference scores.
- Run the §3 Stage-2 input check against the export folder before Stage 2.

## 8. Stage 2 (identical procedure)

**Why not `train_dota.py`.** The DoTA inputs are laid out for `dataset_dota.CrossValDataset`: `frames_stats/<cls>/<id>.npy`, `toas/`, and flat `<cls>/<id>.npy` features. `train_dota.py`'s `Dataset` instead expects `<img_root>/<training|testing>/<cls>/` and `frames_stats/<training|testing>/<cls>/`. So Stage 2 uses the shared runner `kd/dota_stage2/stage2_dota.py` (notebook: `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`):

- **`--mode fixed` (main).** `CrossValDataset` on `splits_dota/train_split.txt` (train) and `test_split.txt` (test), with `train_dota.py`'s training loop copied unchanged: `Img_Trans_Multi_Graph_Net`, Adam 1e-4, weight decay 5e-4, `MultiStepLR(25, 0.5)`, CE on `logits[:toa]`, one optimiser step per 3 videos, test after every epoch, best epoch by test AP, seed 0. Use 20 epochs, as on Nexar Stage 2.
- **`--mode cv5` (optional).** `cross_validate_dota.py` unchanged on `split.txt` (5-fold, VAGNet's DoTA protocol). The students were distilled on the training clips, which then appear in CV test folds, so report it only as a secondary number.
- Features are read through a symlink view `<out>/feat_view/<cls>/<id>.npy`, built the same way from the flat teacher or a student export tree. The object-feature size (`--input_dim`) is read from `obj_feat`.
- **Environment: torch 2.0 from `requirements.txt` (`ENV = "pinned"`, as the Nexar Stage-2 runs).** VAGNet calls its transformer with `is_causal=True` and no mask (`models/transnet_model.py:109`, `causal_mask=False` by default). torch 2.0 accepts that; newer torch raises "Need attn_mask if specifying the is_causal hint" (seen while testing this runner on torch 2.10). If the pinned install fails on Kaggle's Python, use `ENV = "current"` (`--causal_mask 1`, an explicit causal mask). That is a slightly different model, so then run **every** row in that mode and record it.

1. Run the teacher row first (once), then each student, with the same `MODE`, `NUM_EPOCHS` and `ENV`. The notebook checks that every row uses exactly the same clips (`used_*.txt`).
2. Report the best AP, the mTTA at that epoch, and the **mean AP over all 20 epochs** (`summary.json`). Test AP selects the epoch, as in `train_dota.py`. On Nexar, AP moved by about ±1 between epochs, so a difference smaller than that between students is not meaningful.

## 9. Report table (both fill the same columns)

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | Test cos ↑ (all / pos / neg) | AP best ↑ | mTTA at best ↑ | AP mean over epochs ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoMAE-V2 (teacher) | base or fine-tuned (§3) | 1.0 | 0 | 1.0 | | | | | | | |
| MoViNet | A0-stream | | | | | | | | | | |
| MobileViTv3 | S (v2) | | | | | | | | | | |

- Params, GFLOPs per frame and FPS do not depend on the dataset. If the variant and input size are the same as on Nexar, copy the Nexar numbers and mark them "(Nexar run)". Re-measure only if something changed.
- Write the pre/post-accident cosine (§6) under the table.

## 10. Kaggle practicalities

- Nexar §11 applies (12 h sessions, `last.pt` every epoch, `--resume`, 4 CPUs, fixed seeds, log package versions).
- **Disk:** the DoTA clip counts come from the pairing report. A uint8 frame cache costs about 9.8 MB per clip at 256² and about 4.4 MB at 172². Before turning the cache on, check `count × size` against the 20 GB limit of `/kaggle/working`. If it does not fit, cache in `/tmp` (not saved) or decode on the fly.
- **`.avi` decoding:** confirm that `cv2.VideoCapture` reads a full DoTA `.avi` on Kaggle (50 frames, correct colours) before the long run.

## 11. Open questions (answer them in this file before Stage 1)

| # | Question | Answer |
|---|---|---|
| 1 | Is there a DoTA VideoMAE-V2 (50, 768) feature dataset? Which checkpoint made it? (§3) | Yes: `vipooshanvip/dota-videomae2-feat-no-ego` (flat, 1,490 clips). Checkpoint: pre-check result here: |
| 2 | Do all DoTA `.avi` clips have 50 frames at 10 fps? | (pairing report, KD notebook section 4) |
| 3 | What is in `i3d_feat/` of the SFast dataset (shape, layout)? | Not needed any more (the teacher is the dataset in row 1) |
| 4 | `--input_dim` of `obj_feat` | Read automatically by `stage2_dota.py` (`prepare.json`) |
| 5 | Teacher-baseline Stage-2 flags and AP (row 1 of §9) | |
