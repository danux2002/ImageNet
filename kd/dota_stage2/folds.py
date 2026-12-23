"""Grouped 5-fold split of DoTA for the kfold / dada_to_dota modes (docs/kd/dota/KD_SHARED_CONTRACT_DOTA.md §12).

The folds are grouped by source YouTube video (stem[:11]); they are NOT the paper's ungrouped KFold folds.
They are written once to kd_splits_dota/folds/fold_{k}_{train,test}.txt (stems, one per line), committed,
and every later run regenerates them and raises if they differ. Pure Python (no sklearn, no numpy), so
Kaggle's current environment and the pinned Stage-2 environment give the same folds.

    python kd/dota_stage2/stage2_dota.py --meta_root $DOTA_META_ROOT --write_folds kd_splits_dota/folds
"""
import hashlib
import os
import random
from pathlib import Path


# ---- pasted verbatim from the contract (§12) ----
def make_folds_grouped(stems, k=5, seed=42):
    """Stems of splits_dota/split.txt -> [(train, test)] for folds 1..k, both sorted.
    Grouped by source video (stem[:11], the YouTube id); no sklearn, so any environment gives the same folds."""
    stems = sorted(set(stems))
    bad = [s for s in stems if len(s) < 12 or s[11] != "_"]
    assert not bad, f"{len(bad)} stems without an 11-character YouTube id, e.g. {bad[:3]}"
    groups = {}
    for s in stems:
        groups.setdefault(s[:11], []).append(s)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    folds, sizes = [[] for _ in range(k)], [0] * k
    for g in order:                                   # each group goes to the fold with the fewest clips so far
        i = min(range(k), key=lambda j: (sizes[j], j))
        folds[i] += groups[g]
        sizes[i] += len(groups[g])
    return [(sorted(s for j in range(k) if j != i for s in folds[j]), sorted(folds[i])) for i in range(k)]
# ---- end of the verbatim part ----


def stem_of(line):
    """dataset_dota.py:140 rule (contract §4): '.../<stem>.<ext>' -> '<stem>'."""
    return line.replace("\\", "/").strip().split("/")[-1].split(".")[0]


def stems_from_split(path):
    """Stems of a split file (e.g. splits_dota/split.txt), duplicates removed, order kept."""
    out, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if line.strip():
            s = stem_of(line)
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def fold_files(folds_dir, k):
    return Path(folds_dir) / f"fold_{k}_train.txt", Path(folds_dir) / f"fold_{k}_test.txt"


def _read(p):
    return [l.strip() for l in Path(p).read_text().splitlines() if l.strip()]


def read_fold(folds_dir, k):
    """-> (train stems, test stems) of fold k (1-based) from the committed files."""
    tr, te = fold_files(folds_dir, k)
    if not tr.exists() or not te.exists():
        raise FileNotFoundError(f"{tr} / {te} not found: write the folds once with "
                                f"stage2_dota.py --write_folds {folds_dir} (contract §12)")
    return _read(tr), _read(te)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_or_check_folds(folds, folds_dir, write=True):
    """Write fold_{k}_{train,test}.txt for k = 1..len(folds), or, where a file exists, check that it is identical
    (raise if not). write=False only checks (a missing file raises). Returns {file name: sha256}."""
    if write:
        Path(folds_dir).mkdir(parents=True, exist_ok=True)
    shas = {}
    for k, (train, test) in enumerate(folds, start=1):
        for p, lst in zip(fold_files(folds_dir, k), (train, test)):
            if p.exists():
                old = _read(p)
                if old != lst:
                    raise RuntimeError(f"{p} differs from the regenerated grouped folds ({len(old)} vs {len(lst)} "
                                       f"lines): same split.txt and seed? Do not overwrite committed folds silently.")
            elif write:
                p.write_text("\n".join(lst) + "\n")
            else:
                raise FileNotFoundError(f"{p} not found: write the folds once with --write_folds (contract §12)")
            shas[p.name] = sha256(p)
    return shas


def fold_report(folds):
    """Print the size, positive share and number of source videos of each fold; check the fold invariants."""
    all_test = [s for _, te in folds for s in te]
    if len(all_test) != len(set(all_test)):
        raise RuntimeError("a clip is in more than one test fold")
    for k, (tr, te) in enumerate(folds, start=1):
        if set(tr) & set(te):
            raise RuntimeError(f"fold {k}: clip on both sides")
        if {s[:11] for s in tr} & {s[:11] for s in te}:
            raise RuntimeError(f"fold {k}: a source video is on both sides")
        pos = sum("neg" not in s for s in te)
        print(f"fold {k}: train {len(tr):5d}  test {len(te):5d}  test positives {pos} ({pos / max(1, len(te)):.1%})  "
              f"test source videos {len({s[:11] for s in te})}")
    print(f"every clip tested exactly once: {len(all_test)} clips")


def folds_for_meta(meta_root, k=5, seed=42):
    """Regenerate the grouped folds from <meta_root>/splits_dota/split.txt."""
    split = Path(meta_root) / "splits_dota" / "split.txt"
    if not split.exists():
        raise FileNotFoundError(f"{split} not found")
    return make_folds_grouped(stems_from_split(split), k=k, seed=seed)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta_root", required=True)
    ap.add_argument("--folds_dir", required=True)
    ap.add_argument("--check_only", action="store_true")
    a = ap.parse_args()
    f = folds_for_meta(a.meta_root)
    fold_report(f)
    for name, h in write_or_check_folds(f, a.folds_dir, write=not a.check_only).items():
        print(f"{h}  {os.path.join(a.folds_dir, name)}")
