"""Live webcam test of the trained model.

Opens your webcam, tracks your hands, and continuously predicts which known
word you're signing. A rolling window of recent hand-frames is fed to the
model; the top guesses are drawn on the video.

  python test_webcam.py

Keys:  q = quit   c = clear the rolling window
Note: you'll be asked for camera permission the first time.
"""

from collections import deque

import cv2
import numpy as np
import mediapipe as mp

from extract_landmarks import make_landmarker, ensure_model
from infer import load_model, predict, result_to_vec
from common import SEQ_LEN

WINDOW = 48            # how many recent hand-frames to keep
PREDICT_EVERY = 6      # re-predict every N processed frames


def main():
    ensure_model()
    model, labels, dev = load_model()
    print(f"Loaded model. Known words: {labels}")

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    buf = deque(maxlen=WINDOW)
    guesses = []
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(mp_img, t * 33)
        t += 1

        if res.hand_landmarks:
            buf.append(result_to_vec(res.hand_landmarks, res.handedness))
            # draw dots
            h, w = frame.shape[:2]
            for lms in res.hand_landmarks:
                for p in lms:
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (244, 114, 182), -1)

        if t % PREDICT_EVERY == 0 and len(buf) >= SEQ_LEN // 2:
            guesses = predict(model, labels, dev, np.array(buf), topk=3)

        # overlay guesses
        cv2.rectangle(frame, (0, 0), (360, 20 + 26 * len(guesses)), (15, 23, 42), -1)
        for i, (word, p) in enumerate(guesses):
            cv2.putText(frame, f"{word}  {p*100:4.1f}%", (12, 28 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (34, 211, 238), 2)
        cv2.putText(frame, f"frames: {len(buf)}  (q quit, c clear)",
                    (12, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1)

        cv2.imshow("ASL model test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            buf.clear()

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
