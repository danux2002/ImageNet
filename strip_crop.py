"""Cut 5 s training clips with varying end points out of longer feature strips.

Nexar test accident clips end 0.5 / 1.0 / 1.5 s BEFORE the crash, while the original
training clips all end AT the crash. A strip holds the 65 feature frames (6.5 s at
10 fps) up to and including the crash; a clip is any 50 consecutive frames of it.

    offset k = frames between the end of the clip and the crash (0..15)
    clip     = strip[15 - k : 65 - k]
    crash    = frame 49 + k of the clip (the same rule as the test labels)

Strips and strip_info.csv come from notebooks/nexar_random_end_feature_extraction.ipynb.
Pure Python, no torch, so it can be unit-tested offline.
"""

import csv
import random

CLIP_FRAMES = 50
MAX_OFFSET = 15
STRIP_FRAMES = CLIP_FRAMES + MAX_OFFSET
TEST_OFFSETS = (5, 10, 15)          # how Nexar cut the test clips, in frames
MODES = ("zero", "mix", "testlike")


def load_strip_info(path):
    """Read strip_info.csv into {clip_id: largest usable offset}, training clips only.

    A video that starts too late to fill 50 frames is left out.
    """
    info = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != "training":
                continue
            # a clip starts at strip frame 15 - k, which must exist in the video
            hi = min(int(row["max_offset"]), MAX_OFFSET - int(row["first_valid"]))
            if hi >= 0:
                info[row["clip_id"]] = min(hi, MAX_OFFSET)
    return info


def pick_offset(mode, hi, clip_id="", crash_end_prob=0.5, seed=0, randint=None, rand=None):
    """Choose the end offset k (0..hi) of one clip.

    zero      always 0: the clip ends at the crash
    mix       0 with probability crash_end_prob, otherwise uniform in 1..hi
    testlike  0.5 / 1.0 / 1.5 s, always the same for a given clip and seed

    randint(lo, hi_inclusive) and rand() supply the randomness for "mix".
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "zero" or hi <= 0:
        return 0
    if mode == "testlike":
        options = [k for k in TEST_OFFSETS if k <= hi] or [hi]
        return random.Random(f"{seed}-{clip_id}").choice(options)
    if (rand or random.random)() < crash_end_prob:
        return 0
    return (randint or random.randint)(1, hi)


def crop_strip(strip, k):
    """Return (50-frame clip, crash frame index within that clip)."""
    if len(strip) != STRIP_FRAMES:
        raise ValueError(f"expected a {STRIP_FRAMES}-frame strip, got {len(strip)} frames")
    if not 0 <= k <= MAX_OFFSET:
        raise ValueError(f"offset must be in 0..{MAX_OFFSET}, got {k}")
    start = MAX_OFFSET - k
    return strip[start:start + CLIP_FRAMES], CLIP_FRAMES - 1 + k


def split_train_val(items, is_positive, val_frac, seed=0):
    """Split into (train, val), taking val_frac of each class. One item = one video."""
    if not 0 <= val_frac < 1:
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")
    rng, val = random.Random(seed), set()
    for wanted in (True, False):
        group = sorted(x for x in items if bool(is_positive(x)) == wanted)
        rng.shuffle(group)
        val.update(group[:round(len(group) * val_frac)])
    return [x for x in items if x not in val], [x for x in items if x in val]
