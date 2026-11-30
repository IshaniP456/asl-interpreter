"""Shared feature definitions used by extraction, training, and (later) inference.

A sign is represented as a sequence of per-frame feature vectors. Each frame
holds up to two hands. Each hand is 21 landmarks x (x, y, z), normalized so the
same shape looks the same regardless of where the hand is or how big it is:
  - translate so the wrist sits at the origin
  - scale so the farthest landmark is at distance 1

Left hand goes in slot 0, right hand in slot 1 (consistent ordering matters).
A missing hand is all zeros.
"""

import numpy as np

NUM_HAND_LMS = 21
FEATS_PER_HAND = NUM_HAND_LMS * 3          # 63
FEATURE_DIM = FEATS_PER_HAND * 2           # 126 (two hands)
SEQ_LEN = 32                               # every clip is resampled to this many frames


def normalize_hand(landmarks):
    """landmarks: (21, 3) array -> (63,) normalized vector."""
    landmarks = np.asarray(landmarks, dtype=np.float32)
    wrist = landmarks[0]
    shifted = landmarks - wrist
    scale = float(np.linalg.norm(shifted, axis=1).max())
    if scale < 1e-6:
        scale = 1e-6
    return (shifted / scale).reshape(-1)


def resample_sequence(seq, length=SEQ_LEN):
    """Stretch/squeeze a (T, FEATURE_DIM) sequence to exactly `length` frames."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] == 0:
        return np.zeros((length, FEATURE_DIM), dtype=np.float32)
    n = seq.shape[0]
    if n == length:
        return seq
    idx = np.linspace(0, n - 1, length)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    frac = (idx - lo)[:, None]
    return (seq[lo] * (1 - frac) + seq[hi] * frac).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature version 2: shape + MOVEMENT.
#
# Version 1 (above) centres every hand on its own wrist, which keeps hand shape
# but erases where the hand travels. Many signs differ mainly by movement (up,
# down, circles, toward the body), so v2 adds, per frame:
#   - each hand's wrist path, relative to that hand's average position in the
#     clip and divided by the signer's hand size (so it doesn't matter where
#     you stand or how far from the camera you are)
#   - the right wrist's position relative to the left wrist (two-handed signs)
#   - which hands are visible
# Layout: 126 shape + 4 wrist path + 2 hand-to-hand + 2 visible = 134 numbers.
# Built from RAW landmarks (lms (T, 2, 21, 3), slot 0 = MediaPipe "Left").
# ---------------------------------------------------------------------------

FEATURE_DIM_V2 = FEATURE_DIM + 4 + 2 + 2   # 134


def build_features(lms, present, aspect=4 / 3):
    """Raw landmarks -> (T, 134) v2 features. `aspect` = frame width / height
    (MediaPipe x is a fraction of the width; scaling by aspect makes x and y
    the same units). Pass aspect=1.0 if x is already scaled."""
    pts = np.asarray(lms, dtype=np.float32).copy()
    present = np.asarray(present, dtype=bool)
    T = len(pts)
    if T == 0:
        return np.zeros((0, FEATURE_DIM_V2), np.float32)
    pts[..., 0] *= aspect

    shifted = pts - pts[:, :, :1, :]                       # wrist at origin
    size = np.linalg.norm(shifted, axis=-1).max(-1)        # (T, 2) hand size
    shape = shifted / np.maximum(size, 1e-6)[..., None, None]
    shape[~present] = 0.0

    ref = float(np.median(size[present])) if present.any() else 1.0
    ref = max(ref, 1e-6)
    wrist = pts[:, :, 0, :2]                               # (T, 2, 2)
    path = np.zeros((T, 2, 2), np.float32)
    for h in range(2):
        m = present[:, h]
        if m.any():
            path[m, h] = (wrist[m, h] - wrist[m, h].mean(0)) / ref
    both = present.all(1)
    between = np.zeros((T, 2), np.float32)
    between[both] = (wrist[both, 1] - wrist[both, 0]) / ref

    feats = np.concatenate([
        shape.reshape(T, FEATURE_DIM),
        np.clip(path.reshape(T, 4), -6, 6),
        np.clip(between, -12, 12),
        present.astype(np.float32),
    ], axis=1)
    return feats.astype(np.float32)
