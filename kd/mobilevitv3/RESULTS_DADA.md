# MobileViTv3 student on DADA: results

Fill this in from the two Kaggle notebooks (plan: [PLAN_KD_MOBILEVITV3_DADA.md](../../docs/kd/dada/PLAN_KD_MOBILEVITV3_DADA.md)).
- Stage 1 (staging, KD training, KD testing): [kd_mobilevitv3_dada_kaggle.ipynb](../../notebooks/kd_mobilevitv3_dada_kaggle.ipynb). Section 11 prints the Stage-1 test table, section 15 the row below.
- Stage 2 (VAGNet AP / mTTA, `cross_validate_dota.py`, 5 folds): [kd_dada_stage2_vagnet_kaggle.ipynb](../../notebooks/kd_dada_stage2_vagnet_kaggle.ipynb).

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
