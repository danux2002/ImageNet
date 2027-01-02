# MobileViTv3 student on DADA: results

Fill this in from the two Kaggle notebooks (plan: [PLAN_KD_MOBILEVITV3_DADA.md](../../docs/kd/dada/PLAN_KD_MOBILEVITV3_DADA.md)).
- Stage 1 (staging, KD training, KD testing): [kd_mobilevitv3_dada_kaggle.ipynb](../../notebooks/kd_mobilevitv3_dada_kaggle.ipynb). Section 11 prints the Stage-1 test table, section 15 the row below.
- Stage 2 (VAGNet AP / mTTA, cross-dataset): [vagnet_cross_mobilevitv3_kd_kaggle.ipynb](../../notebooks/vagnet_cross_mobilevitv3_kd_kaggle.ipynb) and [vagnet_cross_mobilevitv3_nokd_kaggle.ipynb](../../notebooks/vagnet_cross_mobilevitv3_nokd_kaggle.ipynb).

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | KD-test cos ↑ (all) | KD-test MSE (norm) ↓ | Test cos pos / neg | AP ↑ | mTTA ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoMAE-V2 (teacher) | `DADA VideoMAE2 Feature No Ego` | 1.0 | 0 | 1.0 | 0 | 1.0 / 1.0 | | | | | | |
| MobileViTv3 | S (v2) | | | | | | | | 10.39 (Nexar run) | 1.87 (Nexar run) | 93 (Nexar run) | 12.4 (Nexar run) |

## Setup (record for the report)

| Item | Value |
|---|---|
| Inputs | videos `DoTA-DADA-Videos/dada_videos` (ext __), teacher `DADA VideoMAE2 Feature No Ego` (version __), splits `DaDa SFast 32F - V3 - EgoBlackBox - Ego 0 - Y8s/splits_dota` |
| Staging (`staging_summary.json`) | listed train __ / test __; staged training pos __ / neg __, testing pos __ / neg __; problems: __ ; overlap 0 |
| KD split `kd_splits_dada/` | rule `class_pn` (= MoViNet `make_kd_split`); kd_train __ (__ pos / __ neg) / kd_val __; SHA-256 kd_train ____ kd_val ____; identical to the MoViNet side: ____ |
| Teacher pre-check (plan D) | cos __ (Nexar: ~0.20); ego-masked teacher frames? ____ |
| Teacher stats | __ frames, mean abs mean __, mean std __ |
| Training | 30 epochs, phases 3/5/22, batch 2 × accum 4, AMP, EMA 0.998, seed 42; best epoch __ (raw / EMA); __ h on a T4 |
| Export | training __ + testing __ files; testing = staged test clips: yes / no |
| Stage 2 | `cross_validate_dota.py`, 5 folds, 20 epochs, torch 2.0 (requirements.txt); teacher log `logs-dada-teacher.txt`, student log `logs-dada-student.txt` |

## Stage-1 test on all DADA test clips (notebook section 11)

| set | clips | cos | (std) | MSE norm | MSE raw | prev-frame cos teacher | student |
|---|---|---|---|---|---|---|---|
| kd_val | | | | | | | |
| testing (all) | | | | | | | |
| testing positive | | | | | | | |
| testing negative | | | | | | | |

Cosine by frame (testing all): f0 __ | f1-4 __ | f5-14 __ | f15-29 __ | f30-49 __. kd_val − test = __ (domain gap if > 0.05).

## Plots
- `run_S_v2/training_curves.png`, `run_S_v2/cos_by_frame.png`
- `stage1_test_cos_by_frame.png` (kd_val vs test)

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
| dada_to_dota | teacher (VideoMAE-V2) | | | | | | | |
| dada_to_dota | MobileViTv3-S KD | | | | | | | |
| dada_to_dota | MobileViTv3-S no-KD | | | | | | | |

`dada_to_dota`: Stage-1 "test" = all DOTA clips (domain transfer). Its Stage-2 numbers go in the cross-dataset table below, not in the AP / mTTA columns above.

### Cross-dataset VAGNet (`dada_to_dota`)

Student distilled on all DADA; VAGNet trained on all DADA and tested on all DoTA with `train_cross_dataset.py` (same student for both datasets' features). Values from the table at the end of each `vagnet_cross_mobilevitv3_*` notebook. Report the last epoch; the best epoch is chosen on the test dataset.

| Row | last epoch: AP | mTTA | TTA@R80 | best epoch: AP | mTTA | TTA@R80 |
|---|---|---|---|---|---|---|
| teacher (VideoMAE-V2) | | | | | | |
| MobileViTv3-S KD | | | | | | |
| MobileViTv3-S no-KD | | | | | | |


The `official` rows of the table above (older single-run layout) are the same numbers as the `official` row group here.
