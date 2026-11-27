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
