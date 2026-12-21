# Plan A (DoTA): distilling VideoMAE-V2 into MoViNet

**Owner:** person A · **Branch:** `kd/dota-movinet` (from `gayashan/Knowladge-dist`) · **Folder:** `kd/movinet/` · **Notebook:** `notebooks/kd_dota_movinet_kaggle.ipynb`

Before you start, read [KD_SHARED_CONTRACT_DOTA.md](KD_SHARED_CONTRACT_DOTA.md). It fixes the paths, teacher features, the grouped split, export and the report table. Plan B (MobileViTv3 on DoTA) runs in parallel.

## 1. Goal

Train the same MoViNet-A0-stream student that was built for Nexar on DoTA: 50 raw frames (10 fps) in, a **(50, 768)** causal feature matrix out, matching the DoTA VideoMAE-V2 teacher. Export the features for every DoTA clip and retrain VAGNet with `train_dota.py` (Stage 2) to compare with the teacher.

There is no new model work. The student and training recipe are the Nexar ones. The work is data wiring, one split change, and the runs.

## 2. What carries over from Nexar unchanged

| Item | Value (from `kd/movinet/README.md`) |
|---|---|
| Backbone | `movinets` port (Atze00/MoViNet-pytorch), A0, `causal=True`, Kinetics-600 weights |
| Input | 172×172 squash-resize, RGB, `--input_norm` = whatever won the Nexar top-5 sanity check (write it down in `RESULTS_DOTA.md`) |
| Head | per-frame spatial mean → LayerNorm(C) → Linear(C,768) → GELU → Linear(768,768) |
| Loss / selection | cosine + λ·MSE (λ = 1), best KD-val cosine |
| Phases | epoch 1 backbone frozen (head lr 1e-3), then everything trainable (backbone 1e-4, head 1e-3), 30 epochs |
| Batch | 4 clips, AMP, no gradient checkpointing (stateful causal buffers) |
| Profile | copy the Nexar params, GFLOPs per frame and FPS into the DoTA table; do not re-measure |

## 3. Code changes (all inside `kd/movinet/`, Nexar defaults unchanged)

| File | Change |
|---|---|
| `data.py` | `.avi` is already in `VIDEO_EXTS`. Add `make_kd_split_grouped()` verbatim from contract §5. **The teacher is flat** (`<cls>/<id>.npy`, contract §3): `_index_tree()` gives those files split `unknown`, so they never pair with the `training/...` videos. Index the teacher by `(cls, id)` and take the split from the video (person B's `feat_layout()` / `teacher_npy()` in `kd/mobilevitv3/data.py` show one way). The export keeps writing `<split>/<cls>/<id>.npy`; Stage 2 reads both layouts. |
| `prepare.py` | `--split_mode {class,grouped}` (default `class` = Nexar). `--pool_list PATH`: keep only training clips whose stem is in `splits_dota/train_split.txt` (contract §4) and print what was dropped. Pass `--splits_dir kd_splits_dota`. It still writes `pairs.csv` and `teacher_stats.npz` (computed on DoTA kd_train). |
| `train.py` | `--toa_dir PATH` for the pre/post-accident cosine (contract §6), logged per epoch. `--init_from CKPT` for the transfer ablation (§5, step 7). |
| `export.py` | Also print the normalised MSE per bucket (contract §7). Everything else is unchanged; it already writes the teacher's tree and prints the cosine per split. |
| `teacher_check.py`, `tests_causal.py`, `profile_speed.py` | No change. |
| `RESULTS_DOTA.md` | New: the contract §9 row, the setup facts and the plots. |
| `notebooks/kd_dota_movinet_kaggle.ipynb` | Copy of `kd_movinet_kaggle.ipynb`, with the contract §2 CONFIG cell and the §3 path check. |

`--mp4_root` keeps its name; pass `DOTA_VIDEO_ROOT` (the `dota_videos` folder, not the dataset root, so DADA clips are not picked up).

Check `_norm_stem()` in `data.py`: it strips a trailing `-neg`/`_neg`. DoTA negatives look like `...-neg-2-0`, so nothing is stripped, and the exported files keep the teacher's names because the export uses the feature relpath. Confirm in the pairing report that the counts are not lower than the number of files.

## 4. Kaggle inputs to attach

| Input | Kaggle dataset |
|---|---|
| DoTA videos | `uom180668d/dota-dada-videos` (uses `dota_videos/`) |
| DoTA metadata for Stage 2 | `uom180668d/dota-sfast-32f-v3-egoblackbox-ego-0-yolo12m` (`obj_feat/`, `frames_stats/`, `toas/`, `splits_dota/`, `obj_idx_to_labels.json`) |
| Teacher features | `vipooshanvip/dota-videomae2-feat-no-ego` (contract §3) |

Turn internet on for `pip install git+https://github.com/Atze00/MoViNet-pytorch.git` and `fvcore`. Ask person B for access to the two `uom180668d` datasets if they are private. Leave the paths in the CONFIG cell empty to auto-detect them; set one by hand only if detection fails.

## 5. Steps

### Step 0: Teacher features (done)
The teacher is `vipooshanvip/dota-videomae2-feat-no-ego` (flat layout, contract §3). Person B has written the shared Stage-2 runner and notebook (`kd/dota_stage2/`, `notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`), and person B's `notebooks/kd_dota_mobilevitv3_kaggle.ipynb` shows the input auto-detection to copy into your notebook. If person B has committed `kd_splits_dota/`, your split must match it.

### Step 1: Paths, pairing, path check (about 1 h)
1. Run the CONFIG cell. Check `paths.json`.
2. Run:
   ```bash
   python kd/movinet/prepare.py --mp4_root $DOTA_VIDEO_ROOT --feat_root $DOTA_TEACHER_ROOT \
       --out_dir /kaggle/working/kd_dota_movinet --splits_dir kd_splits_dota \
       --split_mode grouped --pool_list $DOTA_META_ROOT/splits_dota/train_split.txt
   ```
   Check:
   - the counts per bucket;
   - video frame counts: all **50** (if not, stop: contract §4);
   - no unmatched files, or you know why there are some;
   - the KD split sizes, the class balance and the `stem[11] == "_"` assertion (contract §5).
3. Decode one full `.avi` with `decode_clip` and look at frames 0, 25 and 49.
4. Run the contract §3 Stage-2 input check for the teacher.

### Step 2: Split, pre-check (about 30 min)
1. If person B has not committed `kd_splits_dota/` yet, commit yours and post the SHA-256. Otherwise yours must match theirs (`make_kd_split` raises if not; do the same in the grouped version).
2. Run `teacher_check.py --pairs .../pairs.csv --n 3`, unless person B already did. Record the result.
3. Run the top-5 sanity check from the Nexar notebook on one DoTA clip with the Nexar `INPUT_NORM`. The classes should still look like driving.

### Step 3: Tests on DoTA (about 30 min)
```bash
python kd/movinet/tests_causal.py --variant a0
python kd/movinet/tests_causal.py --variant a0 --overfit \
    --pairs /kaggle/working/kd_dota_movinet/pairs.csv \
    --stats /kaggle/working/kd_dota_movinet/teacher_stats.npz --splits_dir kd_splits_dota
```
Causality, stream equals full clip, and the overfit on 8 real DoTA clips (cosine > 0.95). Do not start the long run until all three pass.

### Step 4: Training
```bash
python kd/movinet/train.py --pairs /kaggle/working/kd_dota_movinet/pairs.csv \
    --stats /kaggle/working/kd_dota_movinet/teacher_stats.npz --splits_dir kd_splits_dota \
    --out_dir /kaggle/working/kd_dota_movinet/a0 --variant a0 --epochs 30 \
    --input_norm <Nexar value> --toa_dir $DOTA_META_ROOT/toas \
    --cache_dir /kaggle/working/frame_cache
```
- The same 30 epochs and phases as on Nexar, so the recipe is identical across datasets.
- Frame cache: about 4.4 MB per clip at 172². Check the size against the 20 GB limit (contract §10); if it is too large, use `/tmp/frame_cache`.
- A healthy run looks like Nexar: the validation cosine jumps in epoch 1 (frozen backbone) and then climbs slowly. Early frames are lower (zero padding in the student, frame-0 padding in the teacher).
- If the 12 h limit is hit: attach the output, `--resume .../a0/last.pt`.

### Step 5: Export and Stage-1 test result
```bash
python kd/movinet/export.py --ckpt /kaggle/working/kd_dota_movinet/a0/best.pt \
    --pairs /kaggle/working/kd_dota_movinet/pairs.csv --out /kaggle/working/kd_dota_movinet/feat_a0
```
1. Check: all clips are written, the 5-file reload matches, and the cosine and MSE per bucket are printed. The testing buckets go into the "Test cos" column.
2. Run the contract §3 Stage-2 input check against `feat_a0` (`kd/dota_stage2/stage2_dota.py ... --prepare_only`).
3. Publish `feat_a0` as the Kaggle dataset `dota-student-feat-movinet-a0`.

### Step 6: Stage 2 (`notebooks/kd_dota_stage2_vagnet_kaggle.ipynb`, shared)
1. Attach the metadata, the teacher and `dota-student-feat-movinet-a0`, and set `RUNS["movinet_a0"] = ""`. If person B has already run the teacher row with the same `MODE` / `NUM_EPOCHS` / `ENV`, set `RUNS["teacher_videomae2"]` to the teacher path anyway (the clip-list check needs it), and reuse person B's teacher numbers instead of re-training if you want to save time.
2. Keep `MODE = "fixed"`, `NUM_EPOCHS = 20`, `ENV = "pinned"` (contract §8).
3. Record the best AP, the mTTA at that epoch, and the mean AP over the 20 epochs.

### Step 7: Ablations (only if time allows, in this order)
1. **Transfer from Nexar:** `--init_from` the Nexar A0 `best.pt`, same recipe. This is only meaningful if both teachers come from the same checkpoint (contract §3).
2. Backbone frozen for the whole run (`--freeze_epochs 30`) vs full fine-tune.
3. A1 vs A0.
4. λ ∈ {0.5, 1, 2}.

## 6. Done when

- [ ] The teacher features are fixed (contract §3), and the pre-check result is recorded.
- [ ] The Nexar tests still pass after the code changes.
- [ ] The DoTA pairing report shows 50 frames everywhere, and the §3 path check passes for the teacher.
- [ ] `kd_splits_dota/` is committed and identical for both people.
- [ ] All three tests pass on DoTA, including the overfit test.
- [ ] `best.pt` is saved and the KD-val cosine is reported.
- [ ] The export is published, the path check passes on it, and the test-bucket cosines are recorded.
- [ ] Stage 2 is done with the teacher's exact flags, with best AP, mTTA and mean AP.
- [ ] The MoViNet row and the pre/post-accident cosine are in `kd/movinet/RESULTS_DOTA.md`.
- [ ] Nothing is edited outside `kd/movinet/`, `kd_splits_dota/` and `notebooks/kd_dota_movinet_kaggle.ipynb`.

## 7. Risks and what to do

| Risk | Mitigation |
|---|---|
| No DoTA VideoMAE-V2 features exist | Option B extraction (contract §3); coordinate with person B. |
| `.avi` codec not readable by `cv2` on Kaggle | Step 1.3 catches it. Fallback: convert once with `ffmpeg -i x.avi -c:v libx264 x.mp4` into `/kaggle/working`, keeping the folder tree. |
| Clips are not 50 frames | Stop at step 1. MoViNet's causal buffers need the true frame order; do not pad or truncate silently (`decode_clip` does that unless `strict=True`, so use `strict=True` for DoTA). |
| A YouTube id is not 11 characters for some clips | The assertion in contract §5 fails. Agree on a rule with person B and update the contract. |
| kd_val is unbalanced after grouping | Accepted within 5 points (contract §5). Otherwise discuss with person B. |
| Causal buffers leak between clips | `forward_norm()` resets them, and the tests catch mistakes. Re-run the tests on DoTA. |
| Disk limit with the frame cache | `/tmp` cache or no cache (contract §10). |
| Low cosine on early frames, or after the accident | Expected. Report the cosine-by-frame and pre/post-accident numbers; do not tune for them. |
