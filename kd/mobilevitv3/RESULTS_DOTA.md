# MobileViTv3 student on DoTA: results

Fill this in from the two Kaggle notebooks. Columns are those of [contract §9](../../docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md).
- Stage 1 (KD training, KD testing): [kd_dota_mobilevitv3_kaggle.ipynb](../../notebooks/kd_dota_mobilevitv3_kaggle.ipynb), section 14 prints the row.
- Stage 2 (VAGNet AP / mTTA, cross-dataset): [vagnet_cross_mobilevitv3_kd_kaggle.ipynb](../../notebooks/vagnet_cross_mobilevitv3_kd_kaggle.ipynb) and [vagnet_cross_mobilevitv3_nokd_kaggle.ipynb](../../notebooks/vagnet_cross_mobilevitv3_nokd_kaggle.ipynb).

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | Test cos ↑ (all / pos / neg) | AP best ↑ | mTTA at best ↑ | AP mean over epochs ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoMAE-V2 (teacher) | `dota-videomae2-feat-no-ego` | 1.0 | 0 | 1.0 | | | | | | | |
| MobileViTv3 | S (v2) | | | | | | | 10.39 (Nexar run) | 1.87 (Nexar run) | 93 (Nexar run) | 12.4 (Nexar run) |

Accident clips, cosine before / from the accident frame: KD-val ____ / ____, testing ____ / ____.

## Setup (record for the report)

| Item | Value |
|---|---|
| Teacher | `vipooshanvip/dota-videomae2-feat-no-ego` (version __), flat `<cls>/<id>.npy`, (50, 768) |
| Teacher pre-check (contract §10) | |
| Videos | `uom180668d/dota-dada-videos`, `dota_videos/` (.avi); frame counts from the pairing report: |
| Pairing | per bucket: training pos __ / neg __, testing pos __ / neg __; unmatched / rejected: |
| KD pool and split | `splits_dota/train_split.txt` ∩ paired training clips = __; kd_train __ (__ pos / __ neg, __ source videos) / kd_val __ (…); SHA-256 kd_train ____ kd_val ____; identical to person A's: ____ |
| Teacher stats | __ frames, mean abs mean __, mean std __ |
| Training | 30 epochs, phases 3/5/22, batch 2 × accum 4, AMP, λ = 1, EMA 0.998, seed 42; best epoch __ (raw / EMA); __ h on a T4 |
| Stage 2 | `MODE` = fixed, `NUM_EPOCHS` = 20, `ENV` = pinned / current (causal_mask 0 / 1); train __ / test __ clips |

## Stage-1 test (KD notebook section 10)

| Student | set | cos | MSE (norm) | cos < toa | cos ≥ toa |
|---|---|---|---|---|---|
| MobileViTv3-S | kd_val | | | | |
| MobileViTv3-S | testing (all) | | | | |
| MobileViTv3-S | testing positive | | | | |
| MobileViTv3-S | testing negative | | | | |

## Plots
- `run_S_v2/training_curves.png`, `run_S_v2/cos_by_frame.png`
- `stage1_eval/cos_by_frame_test.png`
- Stage 2: `stage2_dota/test_ap_by_epoch.png`

## Deviations from the plan
- Stage 2 uses `kd/dota_stage2/stage2_dota.py` (CrossValDataset + the `train_dota.py` loop), because the DoTA inputs are laid out for `CrossValDataset` (contract §8).

## Results per evaluation mode (contract §12 / DADA plan 1b)

One row group per `RUN_TAG`, each with the teacher, the distilled student (KD) and the no-KD control, all through the same Stage 2.
KD notebook section 16 prints the KD row; the two `vagnet_cross_mobilevitv3_*` notebooks give the cross-dataset numbers.
KD effect = KD − no-KD; share of the gap closed = (KD − no-KD) / (teacher − no-KD).

| RUN_TAG | Row | KD-val cos ↑ | KD-val MSE (norm) ↓ | Test cos ↑ (all / pos / neg) | Test MSE (norm) ↓ | AP best ↑ | mTTA at best ↑ | AP mean over epochs ↑ |
|---|---|---|---|---|---|---|---|---|
| official | teacher (VideoMAE-V2) | | | | | | | |
| official | MobileViTv3-S KD | | | | | | | |
| official | MobileViTv3-S no-KD | | | | | | | |
| fold1 | teacher (VideoMAE-V2) | | | | | | | |
| fold1 | MobileViTv3-S KD | | | | | | | |
| fold1 | MobileViTv3-S no-KD | | | | | | | |
| fold2 | teacher (VideoMAE-V2) | | | | | | | |
| fold2 | MobileViTv3-S KD | | | | | | | |
| fold2 | MobileViTv3-S no-KD | | | | | | | |
| fold3 | teacher (VideoMAE-V2) | | | | | | | |
| fold3 | MobileViTv3-S KD | | | | | | | |
| fold3 | MobileViTv3-S no-KD | | | | | | | |
| fold4 | teacher (VideoMAE-V2) | | | | | | | |
| fold4 | MobileViTv3-S KD | | | | | | | |
| fold4 | MobileViTv3-S no-KD | | | | | | | |
| fold5 | teacher (VideoMAE-V2) | | | | | | | |
| fold5 | MobileViTv3-S KD | | | | | | | |
| fold5 | MobileViTv3-S no-KD | | | | | | | |
| kfold mean ± std | teacher (VideoMAE-V2) | | | | | | | |
| kfold mean ± std | MobileViTv3-S KD | | | | | | | |
| kfold mean ± std | MobileViTv3-S no-KD | | | | | | | |
| dota_to_dada | teacher (VideoMAE-V2) | | | | | | | |
| dota_to_dada | MobileViTv3-S KD | | | | | | | |
| dota_to_dada | MobileViTv3-S no-KD | | | | | | | |

`dota_to_dada`: Stage-1 "test" = all DADA clips (domain transfer). Its Stage-2 numbers go in the cross-dataset table below, not in the AP / mTTA columns above.

### Cross-dataset VAGNet (`dota_to_dada`)

Student distilled on all DoTA; VAGNet trained on all DoTA and tested on all DADA with `train_cross_dataset.py` (same student for both datasets' features). Values from the table at the end of each `vagnet_cross_mobilevitv3_*` notebook. Report the last epoch; the best epoch is chosen on the test dataset.

| Row | last epoch: AP | mTTA | TTA@R80 | best epoch: AP | mTTA | TTA@R80 |
|---|---|---|---|---|---|---|
| teacher (VideoMAE-V2) | | | | | | |
| MobileViTv3-S KD | | | | | | |
| MobileViTv3-S no-KD | | | | | | |


The `official` rows of the table above (older single-run layout) are the same numbers as the `official` row group here.
