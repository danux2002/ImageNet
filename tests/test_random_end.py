"""Training clips with varying end points (strip_crop.py)."""

import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strip_crop import (crop_strip, load_strip_info, pick_offset,  # noqa: E402
                        split_train_val)
from tta_labels import tta_targets  # noqa: E402


@pytest.mark.parametrize("k", range(16))
def test_crop_and_label_agree(k):
    # each strip frame stores its own true time to the crash
    strip = (64 - np.arange(65))[:, None] / 10.0
    clip, toa = crop_strip(strip, k)
    assert clip.shape == (50, 1) and toa == 49 + k
    y = tta_targets(50, toa, 1, 10.0, horizon=10.0)
    np.testing.assert_allclose(y, clip[:, 0], atol=1e-6)
    assert y[-1] == pytest.approx(k / 10)


def test_crop_rejects_wrong_input():
    with pytest.raises(ValueError):
        crop_strip(np.zeros((50, 1)), 0)
    with pytest.raises(ValueError):
        crop_strip(np.zeros((65, 1)), 16)


def test_mix_has_both_kinds():
    r = random.Random(0)
    ks = [pick_offset("mix", 15, randint=r.randint, rand=r.random) for _ in range(8000)]
    assert np.mean(np.array(ks) == 0) == pytest.approx(0.5, abs=0.03)
    assert set(ks) == set(range(16))


def test_offset_limits():
    r = random.Random(0)
    assert {pick_offset("mix", 4, randint=r.randint, rand=r.random)
            for _ in range(500)} == set(range(5))
    assert pick_offset("mix", 0) == 0
    assert all(pick_offset("mix", 15, crash_end_prob=1.0) == 0 for _ in range(50))
    assert pick_offset("zero", 15) == 0
    with pytest.raises(ValueError):
        pick_offset("other", 15)


def test_testlike_is_fixed_and_test_shaped():
    ks = {c: pick_offset("testlike", 15, str(c)) for c in range(200)}
    assert set(ks.values()) == {5, 10, 15}
    assert all(pick_offset("testlike", 15, str(c)) == k for c, k in ks.items())
    assert {pick_offset("testlike", 12, str(c)) for c in range(100)} == {5, 10}
    assert pick_offset("testlike", 3, "x") == 3


def test_strip_info(tmp_path):
    p = tmp_path / "strip_info.csv"
    p.write_text("clip_id,split,label,event_time,alert_time,first_valid,max_offset\n"
                 "a,training,1,20,18,0,15\n"
                 "early,training,1,5.5,3,9,15\n"
                 "tooshort,training,1,3,2,34,9\n"
                 "t,testing,1,,,0,0\n")
    assert load_strip_info(str(p)) == {"a": 15, "early": 6}


def test_split_is_disjoint_balanced_and_repeatable():
    items = [f"{i:05d}" for i in range(748)] + [f"{i:05d}-neg" for i in range(750)]
    pos = lambda s: "neg" not in s
    tr, va = split_train_val(items, pos, 0.15, seed=0)
    assert not set(tr) & set(va) and set(tr) | set(va) == set(items)
    assert abs(sum(map(pos, va)) - sum(not pos(v) for v in va)) <= 1
    assert (tr, va) == split_train_val(items, pos, 0.15, seed=0)
    assert split_train_val(items, pos, 0.0) == (items, [])
