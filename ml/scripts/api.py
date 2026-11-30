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

from common import NUM_HAND_LMS
from infer import load_model, model_dir, predict_raw

PORT = int(os.environ.get("ASL_API_PORT", 5002))
MAX_FRAMES = 300            # ~10 s at 30 fps; anything longer is not one sign

app = Flask(__name__)
MODEL, LABELS, DEV = load_model()
MODEL_DIR = str(model_dir())
LOCK = threading.Lock()     # one prediction at a time (keeps MPS/torch happy)


def frames_to_raw(frames):
    """Browser frames -> raw landmarks (T, 2, 21, 3) + visibility (T, 2).
    Frames with no usable hand are dropped (same rule as training)."""
    lms, present = [], []
    for frame in frames[:MAX_FRAMES]:
        f = np.zeros((2, NUM_HAND_LMS, 3), np.float32)
        p = np.zeros(2, bool)
        for hand in (frame or {}).get("hands", [])[:2]:
            pts = hand.get("landmarks")
            if not isinstance(pts, list) or len(pts) != NUM_HAND_LMS:
                continue
            arr = np.asarray(pts, dtype=np.float32)
            if arr.shape != (NUM_HAND_LMS, 3) or not np.isfinite(arr).all():
                continue
            slot = 0 if hand.get("handedness") == "Left" else 1
            f[slot], p[slot] = arr, True
        if p.any():
            lms.append(f)
            present.append(p)
    return (np.asarray(lms, np.float32).reshape(-1, 2, NUM_HAND_LMS, 3),
            np.asarray(present, bool).reshape(-1, 2))


def frame_aspect(frames, default=4 / 3):
    """Camera width / height, sent by the browser (needed for v2 movement features)."""
    for f in frames:
        a = (f or {}).get("aspect")
        if isinstance(a, (int, float)) and 0.3 < a < 4:
            return float(a)
    return default


# Optional: save every live attempt (landmarks only, no video) so live accuracy
# can be measured and the model improved on real webcam data.
#   ASL_CAPTURE_DIR=../data/live python api.py
CAPTURE_DIR = os.environ.get("ASL_CAPTURE_DIR")


def capture(frames, guesses):
    if not CAPTURE_DIR:
        return
    import json, time
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    with open(os.path.join(CAPTURE_DIR, "attempts.jsonl"), "a") as f:
        f.write(json.dumps({"t": time.time(), "frames": frames,
                            "guesses": [[w, round(p, 4)] for w, p in guesses]}) + "\n")


@app.get("/health")
def health():
    return jsonify(ok=True, words=len(LABELS), labels=LABELS, model=MODEL_DIR,
                   features=getattr(MODEL, "features", "v1"), capturing=bool(CAPTURE_DIR))


@app.post("/predict")
def predict_route():
    body = request.get_json(silent=True) or {}
    frames = body.get("frames")
    if not isinstance(frames, list):
        return jsonify(error="body must be {frames: [...]}"), 400
    topk = max(1, min(int(body.get("topk", 5)), len(LABELS)))
    lms, present = frames_to_raw(frames)
    if len(lms) < 2:
        return jsonify(guesses=[], frames_used=len(lms))
    with LOCK:
        guesses = predict_raw(MODEL, LABELS, DEV, lms, present, frame_aspect(frames), topk=topk)
    capture(frames, guesses)
    return jsonify(guesses=[{"word": w, "prob": round(p, 4)} for w, p in guesses],
                   frames_used=len(lms))


if __name__ == "__main__":
    print(f"Loaded {len(LABELS)}-word model from {MODEL_DIR}")
    print(f"Word-model API on http://localhost:{PORT}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
