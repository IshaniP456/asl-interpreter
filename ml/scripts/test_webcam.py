"""Live webcam test of the trained model.

By default this runs HEADLESS: it reads your webcam, tracks your hands, and
prints the top guesses live in the terminal (no GUI window, which is unreliable
on macOS). Add --show to try an on-screen video window instead.

  python test_webcam.py              # headless, auto-pick camera
  python test_webcam.py 1            # headless, force camera index 1
  python test_webcam.py --show       # try the video window

Ctrl+C to quit. You'll be asked for camera permission the first time.
"""

import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

from extract_landmarks import make_landmarker, ensure_model
from infer import load_model, predict, result_to_vec
from common import SEQ_LEN

WINDOW = 48
PREDICT_EVERY = 6


def open_camera(preferred=None):
    """Open a webcam that actually delivers frames (skips a dead iPhone cam)."""
    indices = [preferred] if preferred is not None else [0, 1, 2, 3]
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            continue
        got = 0
        for _ in range(40):
            ok, _ = cap.read()
            if ok:
                got += 1
                if got >= 3:          # need a few real frames, not just one
                    print(f"Using camera index {idx}")
                    return cap
            time.sleep(0.1)
        cap.release()
        print(f"camera index {idx}: opened but no steady frames, trying next...")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", nargs="?", type=int, default=None)
    ap.add_argument("--show", action="store_true", help="show a video window")
    args = ap.parse_args()

    ensure_model()
    model, labels, dev = load_model()
    print(f"Loaded model. Known words: {labels}")
    print("Move/sign in front of the camera. Ctrl+C to quit.\n")

    landmarker = make_landmarker()
    cap = open_camera(args.index)
    if cap is None:
        raise SystemExit(
            "No webcam delivered frames. Close Photo Booth/Zoom/FaceTime, "
            "disconnect your iPhone, or force an index, e.g. `python scripts/test_webcam.py 1`."
        )

    buf = deque(maxlen=WINDOW)
    guesses = []
    t = 0
    fails = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails > 60:
                    print("\nCamera stopped delivering frames.")
                    break
                time.sleep(0.02)
                continue
            fails = 0
            # Run MediaPipe on the RAW (un-mirrored) frame, exactly like the
            # training extractor does. Mirroring before detection flips
            # MediaPipe's Left/Right label and puts hands in the wrong slot.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, t * 33)
            t += 1

            hands_seen = bool(res.hand_landmarks)
            if hands_seen:
                buf.append(result_to_vec(res.hand_landmarks, res.handedness))

            if t % PREDICT_EVERY == 0 and len(buf) >= SEQ_LEN // 2:
                guesses = predict(model, labels, dev, np.array(buf), topk=3)

            if args.show:
                h, w = frame.shape[:2]
                if hands_seen:
                    for lms in res.hand_landmarks:
                        for p in lms:
                            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (244, 114, 182), -1)
                frame = cv2.flip(frame, 1)  # mirror for display only, after detection
                for i, (word, p) in enumerate(guesses):
                    cv2.putText(frame, f"{word} {p*100:4.1f}%", (12, 28 + i * 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (34, 211, 238), 2)
                cv2.imshow("ASL model test", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            else:
                top = "  ".join(f"{w}:{p*100:4.1f}%" for w, p in guesses) or "(need a hand in view)"
                hand = "HAND" if hands_seen else "----"
                sys.stdout.write(f"\r[{hand}] frames:{len(buf):2d}  {top}            ")
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        if args.show:
            cv2.destroyAllWindows()
        print("\ndone.")


if __name__ == "__main__":
    main()
