"""Shared inference helpers: load the trained model and predict a word from a
landmark sequence. Used by test_video.py and test_webcam.py.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from common import (resample_sequence, SEQ_LEN, normalize_hand, FEATS_PER_HAND, FEATURE_DIM,
                    build_features)
from train import GRUClassifier, device, resample_sequence_any

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"                    # where train.py writes (gitignored)
RELEASE = ROOT / "release" / "wlasl100"     # the shipped model (committed)


def model_dir(path=None):
    """Which model to load: an explicit path, else $ASL_MODEL_DIR, else a model
    you trained locally in ml/models, else the shipped ml/release/wlasl100."""
    if path:
        return Path(path)
    if os.environ.get("ASL_MODEL_DIR"):
        return Path(os.environ["ASL_MODEL_DIR"])
    return MODELS if (MODELS / "model.pt").exists() else RELEASE


def load_model(path=None):
    d = model_dir(path)
    labels = json.loads((d / "labels.json").read_text())
    cfg = json.loads((d / "config.json").read_text())
    dev = device()
    model = GRUClassifier(cfg["feature_dim"], cfg["classes"], cfg["hidden"], cfg["layers"]).to(dev)
    model.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    model.eval()
    model.features = cfg.get("features", "v1")   # v1 = shape only, v2 = shape + movement
    return model, labels, dev


def predict(model, labels, dev, seq, topk=5):
    if len(seq) < 2:
        return []
    x = torch.from_numpy(resample_sequence_any(seq, SEQ_LEN)).unsqueeze(0).to(dev)
    with torch.no_grad():
        probs = torch.softmax(model(x)[0], dim=0).cpu().numpy()
    order = probs.argsort()[::-1][:topk]
    return [(labels[i], float(probs[i])) for i in order]


def raw_to_features(model, lms, present, aspect=4 / 3):
    """Raw landmarks (T, 2, 21, 3) + visibility (T, 2) -> the features this
    model was trained on (v1: per-hand shape; v2: shape + movement)."""
    lms = np.asarray(lms, dtype=np.float32)
    present = np.asarray(present, dtype=bool)
    if getattr(model, "features", "v1") == "v2":
        return build_features(lms, present, aspect)
    out = np.zeros((len(lms), FEATURE_DIM), dtype=np.float32)
    for t in range(len(lms)):
        for h in range(2):
            if present[t, h]:
                out[t, h * FEATS_PER_HAND:(h + 1) * FEATS_PER_HAND] = normalize_hand(lms[t, h])
    return out


def predict_raw(model, labels, dev, lms, present, aspect=4 / 3, topk=5):
    return predict(model, labels, dev, raw_to_features(model, lms, present, aspect), topk)


def result_to_vec(hand_landmarks, handedness):
    """A MediaPipe HandLandmarker result -> one 126-dim frame vector."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    if hand_landmarks:
        for lms, handed in zip(hand_landmarks, handedness):
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            slot = 0 if handed[0].category_name == "Left" else 1
            vec[slot * FEATS_PER_HAND:(slot + 1) * FEATS_PER_HAND] = normalize_hand(arr)
    return vec
