"""Per-frame time-to-accident (TTA) targets and loss weights.

Turns a single accident-onset annotation into a continuous per-frame target in
seconds, for the regression head that replaces VAGNet's 2-way classifier.

Pure numpy, no torch and no I/O, so it can be unit-tested offline and imported
unchanged from a Kaggle notebook.

Labeling convention (horizon-censored)
--------------------------------------
    accident clip:      y_t = min( (toa_frame - t) / fps , H )
    non-accident clip:  y_t = H  for every frame

Safe frames sit at H and impact sits at 0, at opposite ends of the range, so a
small prediction unambiguously means "urgent". Non-accident frames are treated
as right-censored: their true TTA is unbounded and H is a bounded stand-in.

The countdown-to-zero ablation (``censor=False``) labels safe frames 0 instead,
which reintroduces the ambiguity of 0 meaning both "safe" and "impact now".
"""

import numpy as np

# Nexar clips are trimmed to end at impact: 50 frames @ 10 fps = 5.0 s.
DEFAULT_FPS = 10.0
DEFAULT_HORIZON = 5.0
DEFAULT_N_FRAMES = 50

WEIGHT_MODES = ("linear", "step", "exp", "none")


def tta_targets(n_frames, toa_frame, label, fps=DEFAULT_FPS,
                horizon=DEFAULT_HORIZON, censor=True):
    """Per-frame time-to-accident target in seconds.

    Args:
        n_frames:  number of frames in the clip (50 for Nexar).
        toa_frame: 0-based frame index of impact. Ignored when ``label == 0``;
                   the manifest stores -1 there.
        label:     1 for an accident clip, 0 for a non-accident clip.
        fps:       frames per second, to convert frame counts into seconds.
        horizon:   anticipation horizon H, the value assigned to safe frames.
        censor:    True  -> safe frames get H (the horizon-censored design).
                   False -> safe frames get 0 (the countdown-to-zero ablation).

    Returns:
        float32 array of shape (n_frames,), every value within [0, horizon].
    """
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    if label > 0:
        if toa_frame is None or toa_frame < 0:
            raise ValueError(
                f"accident clip needs a valid toa_frame, got {toa_frame}")
        t = np.arange(n_frames, dtype=np.float64)
        y = (float(toa_frame) - t) / float(fps)
        if censor:
            y = np.minimum(y, horizon)
        # Frames at or after impact clamp to 0 by the clip below. They carry no
        # anticipation signal; use frame_valid_mask() to drop them if desired.
    else:
        fill = horizon if censor else 0.0
        y = np.full(n_frames, fill, dtype=np.float64)

    return np.clip(y, 0.0, horizon).astype(np.float32)


def tta_weights(y, horizon=DEFAULT_HORIZON, w_max=5.0, mode="linear"):
    """Per-frame loss weight, 1.0 at the safe end rising to ``w_max`` at impact.

    Most frames carry the safe target, so an unweighted loss is minimised by
    predicting "safe" everywhere and never warning -- the collapse failure mode.
    Up-weighting the scarce pre-accident frames removes that incentive.

    Args:
        y:       per-frame targets from :func:`tta_targets`.
        horizon: the same H used to build ``y``.
        w_max:   weight at impact (y == 0). The tunable weighting ratio.
        mode:    'linear' -> 1 + (w_max-1) * (1 - y/H), a smooth ramp.
                 'step'   -> w_max strictly inside the horizon, else 1.0.
                 'exp'    -> exponential ramp, most aggressive near impact.
                 'none'   -> all ones, for the unweighted baseline.

    Returns:
        float32 array of the same shape as ``y``.
    """
    if mode not in WEIGHT_MODES:
        raise ValueError(f"mode must be one of {WEIGHT_MODES}, got {mode!r}")
    if w_max < 1.0:
        raise ValueError(f"w_max must be >= 1.0, got {w_max}")

    y = np.asarray(y, dtype=np.float64)

    if mode == "none":
        return np.ones_like(y, dtype=np.float32)

    # urgency: 0.0 at the safe end, 1.0 at impact
    u = 1.0 - np.clip(y / horizon, 0.0, 1.0)

    if mode == "linear":
        w = 1.0 + (w_max - 1.0) * u
    elif mode == "exp":
        w = np.exp(np.log(w_max) * u)
    else:  # step
        w = np.where(y < horizon, w_max, 1.0)

    return w.astype(np.float32)


def frame_valid_mask(n_frames, toa_frame, label):
    """Frames that carry usable anticipation signal.

    Frames at or after impact are excluded: the accident is already happening,
    so there is nothing left to anticipate. This mirrors the ``logits[:toa]``
    slice at train_nexar.py:329 in the classification baseline.

    For Nexar this drops exactly the final frame of each accident clip, since
    clips are trimmed so impact lands on the last frame.

    Returns:
        bool array of shape (n_frames,).
    """
    mask = np.ones(n_frames, dtype=bool)
    if label > 0 and toa_frame is not None and toa_frame >= 0:
        mask[int(toa_frame):] = False
    return mask


def describe(y, horizon=DEFAULT_HORIZON):
    """Summary stats for a target vector, for audit printouts."""
    y = np.asarray(y)
    return {
        "n": int(y.size),
        "min": float(y.min()),
        "max": float(y.max()),
        "mean": float(y.mean()),
        "n_at_horizon": int((y >= horizon - 1e-6).sum()),
        "n_at_zero": int((y <= 1e-6).sum()),
    }
