# MoViNet KD results

These columns match contract §9 ([KD_SHARED_CONTRACT.md](../../docs/kd/KD_SHARED_CONTRACT.md)). Fill in this table after the real run.

## Setup actually used
- **Variant:** A0 or A1, and the reason if A1
- **Input normalisation:** `unit` / `kinetics` (decided by the sanity check), plus its top-5 output
- **Pool and λ:**
- **Epochs and batch size:**
- **GPU:**
- **Teacher check (contract §10):** MATCH or MISMATCH (cos min / mean)
- **Pairing:** counts per bucket, and any clips that were unmatched or had problems
- **Stage-2 flags** (copied from the teacher run):

## Table

| Model | Variant | KD-val cos ↑ | KD-val MSE (norm) ↓ | MAE ↓ | RMSE ↓ | R² ↑ | MAE 0–1 s | MAE 1–2 s | MAE 2–H s | AP ↑ | mTTA ↑ | Params (M) | GFLOPs / frame | FPS GPU | FPS CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoMAE-V2 (teacher) | base | 1.0 | 0 | | | | | | | | | | | | |
| MoViNet | A0-stream | | | | | | | | | | | | | | |

## Export cosine per split (from `export.py`)

| split | class | cos |
|---|---|---|
| training | positive | |
| training | negative | |
| testing | positive | |
| testing | negative | |

## Figures
- `curves.png`: training curves
- `cos_by_frame.csv`: validation cosine by frame index

## Ablations (if run)

| Change | KD-val cos | Stage-2 MAE | AP |
|---|---|---|---|
