"""Integration checks against the real generated manifest.

Exercises every one of the 2842 rows through the labeling functions. Pure numpy,
so it runs without torch. Skips cleanly when the manifest has not been generated.
"""

import csv
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tta_labels import frame_valid_mask, tta_targets, tta_weights  # noqa: E402

MANIFEST = os.path.join(ROOT, "labels_nexar", "nexar_tta_manifest.csv")
pytestmark = pytest.mark.skipif(
    not os.path.isfile(MANIFEST),
    reason="run tools/make_nexar_tta_manifest.py first")

EXPECTED_COUNTS = {
    ("training", 1): 748, ("training", 0): 750,
    ("testing", 1): 672, ("testing", 0): 672,
}


@pytest.fixture(scope="module")
def rows():
    with open(MANIFEST, newline="") as f:
        rs = list(csv.DictReader(f))
    for r in rs:
        r["label"] = int(r["label"])
        r["n_frames"] = int(r["n_frames"])
        r["fps"] = float(r["fps"])
        r["toa_frame"] = int(r["toa_frame"])
    return rs


class TestManifestShape:
    def test_row_count(self, rows):
        assert len(rows) == 2842

    def test_split_label_counts(self, rows):
        got = {}
        for r in rows:
            k = (r["split"], r["label"])
            got[k] = got.get(k, 0) + 1
        assert got == EXPECTED_COUNTS

    def test_no_duplicate_clip_ids(self, rows):
        ids = [r["clip_id"] for r in rows]
        assert len(set(ids)) == len(ids)

    def test_all_clips_are_50_frames(self, rows):
        assert {r["n_frames"] for r in rows} == {50}

    def test_fps_uniform(self, rows):
        assert {r["fps"] for r in rows} == {10.0}


class TestToaColumns:
    def test_positives_end_at_impact(self, rows):
        pos = [r for r in rows if r["label"] == 1]
        assert len(pos) == 1420
        assert all(r["toa_frame"] == r["n_frames"] - 1 for r in pos)
        assert all(r["toa_source"] == "trim_convention" for r in pos)

    def test_negatives_have_no_impact(self, rows):
        neg = [r for r in rows if r["label"] == 0]
        assert len(neg) == 1422
        assert all(r["toa_frame"] == -1 for r in neg)
        assert all(r["toa_source"] == "negative" for r in neg)

    def test_label_matches_filename_rule(self, rows):
        """The manifest must agree with dataset_nexar.py:134, or the loader
        raises at training time."""
        for r in rows:
            assert r["label"] == (0 if "neg" in r["clip_id"] else 1)


class TestExpansionOverEveryRow:
    """Every row expanded to per-frame targets, checked for invariants."""

    @pytest.mark.parametrize("horizon", [5.0, 2.0, 1.0])
    def test_invariants_hold_for_all_rows(self, rows, horizon):
        for r in rows:
            y = tta_targets(r["n_frames"], r["toa_frame"], r["label"],
                            r["fps"], horizon)
            assert y.shape == (r["n_frames"],)
            assert y.min() >= 0.0 and y.max() <= horizon
            assert np.isfinite(y).all()
            if r["label"]:
                assert y[-1] == pytest.approx(0.0, abs=1e-6)
                assert np.all(np.diff(y) <= 1e-6)     # never increases
            else:
                assert np.allclose(y, horizon)

    def test_h5_gives_full_range_countdown(self, rows):
        for r in (x for x in rows if x["label"]):
            y = tta_targets(r["n_frames"], r["toa_frame"], 1, r["fps"], 5.0)
            assert y[0] == pytest.approx(4.9, abs=1e-5)
            assert np.allclose(np.diff(y), -0.1, atol=1e-5)

    def test_weights_bounded_and_oriented(self, rows):
        for r in rows[::37]:                          # every 37th row
            y = tta_targets(r["n_frames"], r["toa_frame"], r["label"],
                            r["fps"], 5.0)
            w = tta_weights(y, 5.0, w_max=5.0, mode="linear")
            assert w.min() >= 1.0 - 1e-6 and w.max() <= 5.0 + 1e-6
            if r["label"]:
                assert w[-1] > w[0]                   # heaviest at impact
            else:
                assert np.allclose(w, 1.0)

    def test_valid_mask_drops_only_impact_frame(self, rows):
        for r in rows[::53]:
            m = frame_valid_mask(r["n_frames"], r["toa_frame"], r["label"])
            assert m.sum() == (r["n_frames"] - 1 if r["label"] else r["n_frames"])


class TestDatasetImbalance:
    """The numbers that justify the weighted loss; they go in the write-up."""

    def test_safe_to_urgent_ratio_at_h5(self, rows):
        y = np.concatenate([
            tta_targets(r["n_frames"], r["toa_frame"], r["label"], r["fps"], 5.0)
            for r in rows])
        assert y.size == 142100
        urgent = (y < 1.0).sum()
        safe = (y >= 5.0 - 1e-6).sum()
        assert urgent == 14200                        # ~10% of all frames
        assert safe == 71100                          # every negative frame
        assert safe / urgent == pytest.approx(5.0, abs=0.1)

    def test_censoring_binds_only_below_clip_length(self, rows):
        pos = [r for r in rows if r["label"]]
        at_h5 = sum((tta_targets(r["n_frames"], r["toa_frame"], 1, r["fps"], 5.0)
                     >= 5.0 - 1e-6).sum() for r in pos)
        at_h2 = sum((tta_targets(r["n_frames"], r["toa_frame"], 1, r["fps"], 2.0)
                     >= 2.0 - 1e-6).sum() for r in pos)
        assert at_h5 == 0        # H equals clip length, never binds
        assert at_h2 == 42600    # 30 frames per clip pinned at the horizon


class TestTrimConventionCaveat:
    """Because every clip was trimmed to end at impact, all accident clips share
    one identical target vector. Documented here so the constraint is visible in
    the test suite, not just in prose."""

    def test_all_accident_targets_are_identical(self, rows):
        pos = [r for r in rows if r["label"]][:200]
        ref = tta_targets(pos[0]["n_frames"], pos[0]["toa_frame"], 1,
                          pos[0]["fps"], 5.0)
        for r in pos[1:]:
            y = tta_targets(r["n_frames"], r["toa_frame"], 1, r["fps"], 5.0)
            assert np.array_equal(y, ref)
