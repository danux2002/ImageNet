# MoViNet student on DADA: results

Fill this in from the notebooks. The plan, the modes and `RUN_TAG` are in [PLAN_KD_MOVINET_DADA.md](../../docs/kd/dada/PLAN_KD_MOVINET_DADA.md) (§1b, section F); the columns follow contract §9 plus the KD-test columns.
- Stage 1 (KD training, Stage-1 test, no-KD export): [kd_movinet_dada_kaggle.ipynb](../../notebooks/kd_movinet_dada_kaggle.ipynb). The last cell prints this `RUN_TAG`'s row and its Stage-2 commands.
- Stage 2 (VAGNet AP / mTTA): `kd/dota_stage2/stage2_dota.py` in the pinned-torch Stage-2 notebook (`kd_dota_stage2_modes_kaggle.ipynb` on branch `gayashan/kd-movinet-dota`). The teacher, KD and no-KD rows of one `RUN_TAG` differ only in `--feat_root`.

## Table

| RUN_TAG | Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | Test cos ↑ (all / pos / neg) | Test MSE (norm) ↓ | AP best ↑ | mTTA at best ↑ | AP mean over epochs ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| official | VideoMAE-V2 (teacher) | DADA VideoMAE2 Feature No Ego | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| official | MoViNet (KD) | A0-stream | | | | | | | | (Nexar run) | (Nexar run) | (Nexar run) | (Nexar run) |
| official | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| dada_to_dota | VideoMAE-V2 (teacher) | DoTA teacher, = DoTA plan's kfold teacher runs | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| dada_to_dota | MoViNet (KD) | A0-stream, trained on all DADA | | | | | | | | | | | |
| dada_to_dota | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| fold1 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| fold1 | MoViNet (KD) | A0-stream | | | | | | | | | | | |
| fold1 | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| fold2 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| fold2 | MoViNet (KD) | A0-stream | | | | | | | | | | | |
| fold2 | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| fold3 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| fold3 | MoViNet (KD) | A0-stream | | | | | | | | | | | |
| fold3 | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| fold4 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| fold4 | MoViNet (KD) | A0-stream | | | | | | | | | | | |
| fold4 | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| fold5 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | 0 | | | | | | | |
| fold5 | MoViNet (KD) | A0-stream | | | | | | | | | | | |
| fold5 | MoViNet (no KD) | A0-stream, random head | — | — | | | | | | | | | |
| kfold mean ± std | VideoMAE-V2 (teacher) | | | | | | | | | | | | |
| kfold mean ± std | MoViNet (KD) | A0-stream | | | | | | | | | | | |
| kfold mean ± std | MoViNet (no KD) | A0-stream, random head | | | | | | | | | | | |

- "Test cos" is the mode's eval set: `test_split.txt` (official), the fold-k test clips (kfold), all of DoTA (`dada_to_dota`).
- kfold folds are grouped by source video with the `cross_validate_dada.py` rule (`<prefix>-video`, `--group_rule dada`). They are not the `GroupKFold` folds inside `cross_validate_dada.py`: write "5-fold, grouped by source video (DADA rule)".
- `dada_to_dota` Stage 2 runs 5 folds on DoTA (`kd_splits_dota/folds`): report per-fold values and mean ± std. It is a domain-transfer number; do not tune on DoTA.
- KD effect = KD − no KD; share of the gap closed = (KD − no KD) / (teacher − no KD), per `RUN_TAG`.
- The DoTA plan's `dota_to_dada` block used `cross_validate_dada.py` (its own folds); compare those numbers only within that block.

Accident clips, cosine before / from the accident frame (`train.py --toa_dir` for kd_val, Stage-1 test cell with `TOA_DIR` for testing), per `RUN_TAG`:

| RUN_TAG | KD-val pre / post | testing pre / post |
|---|---|---|
| official | | |
| dada_to_dota | (from the training log) | |

## Setup (record for the report)

| Item | Value |
|---|---|
| Input normalisation | `unit` / `kinetics` (the Nexar sanity-check winner), top-5 on one DADA clip: |
| Teacher | `DADA VideoMAE2 Feature No Ego` (version __), (50, 768); teacher pre-check (plan D), ego mask?: |
| Staging | per `RUN_TAG`: staged training / testing counts, problems (0 expected) |
| KD split | `kd_splits_dada[_<RUN_TAG>]`, stratified 90/10, seed 42; sha256 of kd_train / kd_val: |
| DADA folds | `kd_splits_dada/folds`, sha256 of the test files: |
| DoTA folds (`dada_to_dota`) | `kd_splits_dota/folds`, sha256 = the DoTA plan's: |
| Stage 2 | `stage2_dota.py`, 20 epochs, pinned torch 2.0, `causal_mask` 0 |
