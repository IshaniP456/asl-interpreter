"""Test the trained model on a video file (no ASL knowledge needed).

Point it at any clip of someone signing one of the known words and it prints
the model's top guesses. A quick way to sanity-check on a held-out WLASL clip:

  python test_video.py ../ml/data/videos/book/<id>.mp4
  python test_video.py /path/to/your_clip.mp4
"""

import sys
from pathlib import Path

from extract_landmarks import make_landmarker, extract_clip, ensure_model
from infer import load_model, predict


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python test_video.py <video_file>")
    video = Path(sys.argv[1])
    if not video.exists():
        sys.exit(f"no such file: {video}")

    ensure_model()
    landmarker = make_landmarker()
    seq = extract_clip(video, 0, -1, landmarker, 25)
    landmarker.close()
    print(f"extracted {len(seq)} hand-frames from {video.name}")

    model, labels, dev = load_model()
    guesses = predict(model, labels, dev, seq)
    print("\nTop guesses:")
    for word, p in guesses:
        bar = "#" * int(p * 30)
        print(f"  {word:12s} {p*100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()
