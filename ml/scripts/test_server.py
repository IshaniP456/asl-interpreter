"""See the camera + live predictions in your BROWSER.

macOS makes OpenCV's desktop window unreliable, so instead we read the webcam
here, draw the hand tracking and the model's top guesses onto each frame, and
stream it to a web page as MJPEG. Open the printed URL in your browser.

  python test_server.py           # auto-pick camera
  python test_server.py 1         # force camera index 1

Then open http://localhost:5001  (Ctrl+C here to stop).
"""

import sys
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, Response

from extract_landmarks import make_landmarker, ensure_model
from infer import load_model, predict, result_to_vec
from common import SEQ_LEN
from test_webcam import open_camera, WINDOW, PREDICT_EVERY

app = Flask(__name__)

PAGE = """
<!doctype html><html><head><title>ASL model test</title>
<style>body{background:#0f172a;color:#e2e8f0;font-family:system-ui;text-align:center;margin:0;padding:20px}
img{max-width:95vw;border-radius:12px;border:1px solid #334155}
h1{font-weight:600}</style></head>
<body><h1>ASL model &mdash; live test</h1>
<img src="/stream"><p style="color:#94a3b8">Known words: %s. Move/sign in front of the camera.</p>
</body></html>
"""


def frames(model, labels, dev, landmarker, cap):
    buf = deque(maxlen=WINDOW)
    guesses = []
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        # Detect on the RAW (un-mirrored) frame to match training; mirror only
        # the picture we display (see the flip after drawing below).
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t * 33)
        t += 1

        if res.hand_landmarks:
            buf.append(result_to_vec(res.hand_landmarks, res.handedness))
            for lms in res.hand_landmarks:
                for p in lms:
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (182, 114, 244), -1)

        frame = cv2.flip(frame, 1)  # mirror for display only, after detection + dots

        if t % PREDICT_EVERY == 0 and len(buf) >= SEQ_LEN // 2:
            guesses = predict(model, labels, dev, np.array(buf), topk=3)

        cv2.rectangle(frame, (0, 0), (300, 12 + 30 * max(1, len(guesses))), (15, 23, 42), -1)
        if guesses:
            for i, (word, p) in enumerate(guesses):
                cv2.putText(frame, f"{word} {p*100:4.1f}%", (10, 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (238, 211, 34), 2)
        else:
            cv2.putText(frame, "show a hand...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (148, 163, 184), 2)

        ok, jpg = cv2.imencode(".jpg", frame)
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")


def main():
    ensure_model()
    model, labels, dev = load_model()
    print(f"Loaded model. Known words: {labels}")
    landmarker = make_landmarker()
    index = int(sys.argv[1]) if len(sys.argv) > 1 else None
    cap = open_camera(index)
    if cap is None:
        raise SystemExit("No webcam delivered frames. Try forcing an index: python test_server.py 1")

    @app.route("/")
    def home():
        return PAGE % ", ".join(labels)

    @app.route("/stream")
    def stream():
        return Response(frames(model, labels, dev, landmarker, cap),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    print("\n  Open  http://localhost:5001  in your browser\n")
    app.run(host="127.0.0.1", port=5001, threaded=True)


if __name__ == "__main__":
    main()
