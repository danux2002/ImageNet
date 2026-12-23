# MoViNet student on DoTA: results

Fill this in from the notebooks. Columns are those of [contract §9](../../docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md); modes and `RUN_TAG` are in contract §12; the plan is [PLAN_KD_DOTA_MOVINET.md](../../docs/kd/dota/PLAN_KD_DOTA_MOVINET.md).
- Stage 1 (KD training, Stage-1 test): [kd_dota_movinet_kaggle.ipynb](../../notebooks/kd_dota_movinet_kaggle.ipynb). The last cell prints this `RUN_TAG`'s row.
- Stage 2 (VAGNet AP / mTTA): `official` in [kd_dota_stage2_vagnet_kaggle.ipynb](../../notebooks/kd_dota_stage2_vagnet_kaggle.ipynb) or [kd_dota_stage2_modes_kaggle.ipynb](../../notebooks/kd_dota_stage2_modes_kaggle.ipynb); `fold{k}`, `dota_to_dada`, `dada_to_dota` in `kd_dota_stage2_modes_kaggle.ipynb`.

## Table

| RUN_TAG | Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | Test cos ↑ (all / pos / neg) | AP best ↑ | mTTA at best ↑ | AP mean over epochs ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| official | VideoMAE-V2 (teacher) | `dota-videomae2-feat-no-ego` | 1.0 | 0 | 1.0 | | | | | | | |
| official | MoViNet | A0-stream | | | | | | | (Nexar run) | (Nexar run) | (Nexar run) | (Nexar run) |
| dota_to_dada | VideoMAE-V2 (teacher) | DADA teacher | 1.0 | 0 | 1.0 | | | | | | | |
| dota_to_dada | MoViNet | A0-stream | | | | | | | | | | |
| dada_to_dota | VideoMAE-V2 (teacher) | = kfold teacher runs | 1.0 | 0 | 1.0 | | | | | | | |
| dada_to_dota | MoViNet | A0-stream (DADA plan's all-DADA student) | | | | | | | | | | |
| fold1 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | | | | | | | |
| fold1 | MoViNet | A0-stream | | | | | | | | | | |
| fold2 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | | | | | | | |
| fold2 | MoViNet | A0-stream | | | | | | | | | | |
| fold3 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | | | | | | | |
| fold3 | MoViNet | A0-stream | | | | | | | | | | |
| fold4 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | | | | | | | |
| fold4 | MoViNet | A0-stream | | | | | | | | | | |
| fold5 | VideoMAE-V2 (teacher) | | 1.0 | 0 | 1.0 | | | | | | | |
| fold5 | MoViNet | A0-stream | | | | | | | | | | |
| kfold mean ± std | VideoMAE-V2 (teacher) | | | | | | | | | | | |
| kfold mean ± std | MoViNet | A0-stream | | | | | | | | | | |

- "Test cos" is the mode's eval set: `test_split.txt` (official), fold-k test clips (kfold), all of the other dataset (cross).
- kfold folds are grouped by source video (`stem[:11]`), not the paper's ungrouped folds: write "5-fold, grouped by source video".
- `cross` scores are domain-transfer numbers; do not tune on the other dataset.

Accident clips, cosine before / from the accident frame (`--toa_dir`, Stage-1 test cell with `TOA_DIR`), per `RUN_TAG`:

| RUN_TAG | KD-val pre / post | testing pre / post |
|---|---|---|
| official | | |

## Setup (record for the report)

| Item | Value |
|---|---|
| Input normalisation | `unit` / `kinetics` (the Nexar sanity-check winner), top-5 on one DoTA clip: |
| Teacher | `vipooshanvip/dota-videomae2-feat-no-ego` (version __), (50, 768); teacher check (contract §3): |
| Videos | `uom180668d/dota-dada-videos`, `dota_videos/` (.avi); staging report: 50 frames everywhere? |
| Staging (per RUN_TAG) | listed / staged / problems per split; kfold: source videos on both sides = 0 |
| KD split (per RUN_TAG) | kd_train __ (__ pos / __ neg, __ groups) / kd_val __ (…); SHA-256 kd_train ____ kd_val ____ |
| Folds | `kd_splits_dota/folds/` SHA-256 of fold_1..5_test.txt: |
| Training | A0-stream, 30 epochs (1 frozen), batch 4, AMP, λ = 1, seed 42; best epoch __; __ h on __ |
| Stage 2 | `NUM_EPOCHS` = 20, `ENV` = pinned / current (causal_mask 0 / 1), seed 0 |

## Export (from `export.py`, `best.pt`)

| RUN_TAG | split | class | n | cos | MSE (norm) |
|---|---|---|---|---|---|
| official | training | positive | | | |
| official | training | negative | | | |
| official | testing | positive | | | |
| official | testing | negative | | | |

## Plots
- `$OUT_ROOT/a0/curves.png`, `$OUT_ROOT/a0/cos_by_frame.csv`
- `$OUT_ROOT/stage1_test_metrics.npz` (cosine by frame, kd_val and testing)

## Ablations (if run)

| Change | RUN_TAG | KD-val cos | Test cos | AP best | mTTA |
|---|---|---|---|---|---|
| `--init_from` Nexar A0 `best.pt` | official | | | | |

## Deviations from the plan
- Stage 2 uses `kd/dota_stage2/stage2_dota.py` (CrossValDataset + the `train_dota.py` loop), contract §8.
