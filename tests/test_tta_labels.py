"""Unit tests for the TTA labeling functions.

Runs offline with no data. The first test reproduces the worked example from the
architecture document verbatim, so a regression there is unambiguous.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tta_labels import (  # noqa: E402
    describe,
    frame_valid_mask,
    tta_targets,
    tta_weights,
)

# Nexar: 50 frames @ 10 fps, trimmed so impact lands on the last frame (index 49)
N, FPS, TOA = 50, 10.0, 49


class TestDocWorkedExample:
    """'for a 50-frame accident clip with impact at frame 50 and H = 2 s,
    frames 1-30 are labelled 2.0, and frames 31-50 count down 1.9, 1.8, ... 0.0'

    The document counts frames from 1; the code counts from 0. Document frame k
    is array index k-1.
    """

    def test_accident_clip_H2(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=2.0)
        assert y.shape == (N,)
        # document frames 1..30 -> indices 0..29, all at the horizon
        assert np.allclose(y[:30], 2.0)
        # document frame 31 -> index 30 -> 1.9
        assert y[30] == pytest.approx(1.9, abs=1e-5)
        assert y[31] == pytest.approx(1.8, abs=1e-5)
        # document frame 50 -> index 49 -> impact
        assert y[-1] == pytest.approx(0.0, abs=1e-6)
        # strictly counting down once inside the horizon
        assert np.all(np.diff(y[30:]) < 0)

    def test_non_accident_clip_H2(self):
        y = tta_targets(N, -1, label=0, fps=FPS, horizon=2.0)
        assert np.allclose(y, 2.0)


class TestNexarDefaults:
    """H = 5.0 with a 5.0 s clip: censoring never binds, targets span 4.9 -> 0.0."""

    def test_accident_spans_full_range(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0)
        assert y[0] == pytest.approx(4.9, abs=1e-5)
        assert y[-1] == pytest.approx(0.0, abs=1e-6)
        # perfectly linear, no plateau -- a plateau would mean H is binding
        assert np.allclose(np.diff(y), -0.1, atol=1e-5)

    def test_negative_is_constant_horizon(self):
        y = tta_targets(N, -1, label=0, fps=FPS, horizon=5.0)
        assert np.allclose(y, 5.0)

    def test_safe_and_impact_are_at_opposite_ends(self):
        pos = tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0)
        neg = tta_targets(N, -1, label=0, fps=FPS, horizon=5.0)
        assert pos.min() == pytest.approx(0.0)
        assert neg.max() == pytest.approx(5.0)

    def test_always_within_range(self):
        for label, toa in ((1, TOA), (0, -1)):
            y = tta_targets(N, toa, label=label, fps=FPS, horizon=5.0)
            assert y.min() >= 0.0 and y.max() <= 5.0
            assert y.dtype == np.float32


class TestCensoringAblation:
    """censor=False is the countdown-to-zero convention: safe frames get 0."""

    def test_negative_becomes_zero(self):
        y = tta_targets(N, -1, label=0, fps=FPS, horizon=2.0, censor=False)
        assert np.allclose(y, 0.0)

    def test_accident_clip_uncensored_is_clipped_not_plateaued(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=2.0, censor=False)
        # without censoring the raw value exceeds H early on, then clip() caps it
        assert y[0] == pytest.approx(2.0)
        assert y[-1] == pytest.approx(0.0)

    def test_ambiguity_the_censored_design_avoids(self):
        """Uncensored, a safe frame and the impact frame both read 0.0."""
        neg = tta_targets(N, -1, label=0, fps=FPS, horizon=5.0, censor=False)
        pos = tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0, censor=False)
        assert neg[0] == pos[-1] == pytest.approx(0.0)


class TestWeights:
    def test_linear_ramps_from_one_to_wmax(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0)
        w = tta_weights(y, horizon=5.0, w_max=5.0, mode="linear")
        assert w[-1] == pytest.approx(5.0, abs=1e-4)   # impact
        assert w[0] == pytest.approx(1.08, abs=1e-2)   # y=4.9, nearly safe
        assert np.all(np.diff(w) > 0)                  # rises toward impact

    def test_negative_clip_is_all_ones(self):
        y = tta_targets(N, -1, label=0, fps=FPS, horizon=5.0)
        w = tta_weights(y, horizon=5.0, w_max=5.0, mode="linear")
        assert np.allclose(w, 1.0)

    def test_step_mode(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=2.0)
        w = tta_weights(y, horizon=2.0, w_max=4.0, mode="step")
        assert np.allclose(w[:30], 1.0)    # at the horizon -> safe
        assert np.allclose(w[30:], 4.0)    # inside the horizon -> up-weighted

    def test_exp_mode_bounds(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0)
        w = tta_weights(y, horizon=5.0, w_max=5.0, mode="exp")
        assert w[-1] == pytest.approx(5.0, abs=1e-4)
        assert w.min() >= 1.0 and w.max() <= 5.0 + 1e-4

    def test_none_mode_is_unweighted(self):
        y = tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0)
        assert np.allclose(tta_weights(y, mode="none"), 1.0)

    def test_rejects_bad_args(self):
        y = tta_targets(N, TOA, label=1)
        with pytest.raises(ValueError):
            tta_weights(y, mode="bogus")
        with pytest.raises(ValueError):
            tta_weights(y, w_max=0.5)


class TestValidMask:
    def test_drops_impact_frame_only(self):
        m = frame_valid_mask(N, TOA, label=1)
        assert m[:TOA].all()
        assert not m[TOA:].any()
        assert m.sum() == N - 1

    def test_negative_keeps_everything(self):
        assert frame_valid_mask(N, -1, label=0).all()


class TestValidation:
    def test_accident_without_toa_raises(self):
        with pytest.raises(ValueError, match="toa_frame"):
            tta_targets(N, -1, label=1, fps=FPS, horizon=5.0)

    @pytest.mark.parametrize("kwargs", [
        {"n_frames": 0}, {"fps": 0}, {"horizon": 0}, {"horizon": -1},
    ])
    def test_bad_params_raise(self, kwargs):
        base = dict(n_frames=N, toa_frame=TOA, label=1, fps=FPS, horizon=5.0)
        base.update(kwargs)
        with pytest.raises(ValueError):
            tta_targets(**base)


class TestDescribe:
    def test_counts(self):
        d = describe(tta_targets(N, TOA, label=1, fps=FPS, horizon=5.0), horizon=5.0)
        assert d["n"] == N
        assert d["n_at_zero"] == 1        # only the impact frame
        assert d["n_at_horizon"] == 0     # 4.9 never reaches 5.0

    def test_negative_all_at_horizon(self):
        d = describe(tta_targets(N, -1, label=0, horizon=5.0), horizon=5.0)
        assert d["n_at_horizon"] == N
