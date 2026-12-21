"""--hidden_toa_dir: real crash time of the Nexar testing accident clips."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from make_nexar_tta_manifest import (apply_hidden_toa, assign_toa,  # noqa: E402
                                     read_hidden_toa)
from tta_labels import tta_targets  # noqa: E402


def rec(clip_id, split, label):
    return assign_toa({"clip_id": clip_id, "split": split, "label": label,
                       "n_frames": 50, "fps": 10.0})


def test_reads_txt_files_only(tmp_path):
    (tmp_path / "00001.txt").write_text("0.5\n")
    (tmp_path / "02146.txt").write_text("1.0")
    (tmp_path / "notes.md").write_text("ignore me")
    assert read_hidden_toa(str(tmp_path)) == {"00001": 0.5, "02146": 1.0}


@pytest.mark.parametrize("offset, toa_frame", [(0.5, 54), (1.0, 59), (1.5, 64)])
def test_impact_moves_past_the_last_frame(offset, toa_frame):
    r = rec("00001", "testing", 1)
    assert apply_hidden_toa([r], {"00001": offset}) == 1
    assert (r["toa_frame"], r["toa_source"]) == (toa_frame, "hidden_toa_test")

    y = tta_targets(50, r["toa_frame"], 1, 10.0, 5.0)
    old = tta_targets(50, 49, 1, 10.0, 5.0)
    assert y[-1] == pytest.approx(offset)
    assert np.allclose(y, np.minimum(old + offset, 5.0), atol=1e-5)


def test_training_and_safe_clips_are_untouched():
    train, neg = rec("00000", "training", 1), rec("01044-neg", "testing", 0)
    before = (dict(train), dict(neg))
    assert apply_hidden_toa([train, neg], {"00000": 1.5, "01044": 1.5}) == 0
    assert (train, neg) == before


def test_missing_offset_is_an_error():
    with pytest.raises(ValueError, match="00002"):
        apply_hidden_toa([rec("00001", "testing", 1), rec("00002", "testing", 1)],
                         {"00001": 0.5})
