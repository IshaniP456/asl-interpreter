"""Word-model API for the web app (Job 2: integration).

The browser already runs MediaPipe. While someone signs, it collects each
frame's raw hand landmarks plus MediaPipe's "Left"/"Right" label and POSTs the
whole gesture here. We build the 126-number frame vectors with the SAME code
used in training (common.normalize_hand, Left -> slot 0, Right -> slot 1), run
the trained model, and return the top guesses.

  python api.py                                  # serves on http://localhost:5002
  ASL_MODEL_DIR=../release/wlasl300 python api.py  # use a bigger vocabulary

Endpoints
  GET  /health   -> {"ok": true, "words": 100, "labels": [...], "model": "..."}
  POST /predict  <- {"frames": [ {"hands": [ {"handedness": "Left",
                                              "landmarks": [[x, y, z] x 21]} ]} ],
                     "topk": 5}
                 -> {"guesses": [{"word": "book", "prob": 0.81}, ...],
                     "frames_used": 37}

The web app reaches this through the Vite proxy (/ml/* -> :5002), so no CORS
setup is needed. If this server is not running, the app works as before.
"""

import os
import threading

import numpy as np
from flask import Flask, jsonify, request

from common import normalize_hand, FEATURE_DIM, FEATS_PER_HAND, NUM_HAND_LMS
from infer import load_model, model_dir, predict

PORT = int(os.environ.get("ASL_API_PORT", 5002))
MAX_FRAMES = 300            # ~10 s at 30 fps; anything longer is not one sign

app = Flask(__name__)
MODEL, LABELS, DEV = load_model()
MODEL_DIR = str(model_dir())
LOCK = threading.Lock()     # one prediction at a time (keeps MPS/torch happy)


def frame_to_vec(frame):
    """One browser frame -> (126,) vector, or None if it has no usable hand."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    seen = False
    for hand in (frame or {}).get("hands", [])[:2]:
        lms = hand.get("landmarks")
        if not isinstance(lms, list) or len(lms) != NUM_HAND_LMS:
            continue
        arr = np.asarray(lms, dtype=np.float32)
        if arr.shape != (NUM_HAND_LMS, 3) or not np.isfinite(arr).all():
            continue
        slot = 0 if hand.get("handedness") == "Left" else 1
        vec[slot * FEATS_PER_HAND:(slot + 1) * FEATS_PER_HAND] = normalize_hand(arr)
        seen = True
    return vec if seen else None


def frames_to_seq(frames):
    vecs = [v for v in (frame_to_vec(f) for f in frames[:MAX_FRAMES]) if v is not None]
    return np.asarray(vecs, dtype=np.float32).reshape(-1, FEATURE_DIM)


@app.get("/health")
def health():
    return jsonify(ok=True, words=len(LABELS), labels=LABELS, model=MODEL_DIR)


@app.post("/predict")
def predict_route():
    body = request.get_json(silent=True) or {}
    frames = body.get("frames")
    if not isinstance(frames, list):
        return jsonify(error="body must be {frames: [...]}"), 400
    topk = max(1, min(int(body.get("topk", 5)), len(LABELS)))
    seq = frames_to_seq(frames)
    if len(seq) < 2:
        return jsonify(guesses=[], frames_used=len(seq))
    with LOCK:
        guesses = predict(MODEL, LABELS, DEV, seq, topk=topk)
    return jsonify(guesses=[{"word": w, "prob": round(p, 4)} for w, p in guesses],
                   frames_used=len(seq))


if __name__ == "__main__":
    print(f"Loaded {len(LABELS)}-word model from {MODEL_DIR}")
    print(f"Word-model API on http://localhost:{PORT}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
