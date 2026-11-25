"""Stage 2b: turn downloaded clips into landmark sequences.

For each clip in the manifest we run MediaPipe Hands over the relevant frame
span and save a (T, 126) array of normalized two-hand landmarks. Videos are
huge; landmark arrays are tiny, so with --delete-videos we drop the mp4 after
extraction to save disk.

Usage:
  python extract_landmarks.py            # keep videos
  python extract_landmarks.py --delete-videos
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

from common import normalize_hand, FEATURE_DIM, FEATS_PER_HAND

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.json"
LANDMARKS = DATA / "landmarks"
INDEX = DATA / "dataset_index.json"

mp_hands = mp.solutions.hands


def extract_clip(video_path, frame_start, frame_end, hands):
    cap = cv2.VideoCapture(str(video_path))
    feats = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        i += 1
        if frame_start and frame_start > 0 and i < frame_start:
            continue
        if frame_end and frame_end > 0 and i > frame_end:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        if res.multi_hand_landmarks and res.multi_handedness:
            for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                arr = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
                slot = 0 if handed.classification[0].label == "Left" else 1
                vec[slot * FEATS_PER_HAND:(slot + 1) * FEATS_PER_HAND] = normalize_hand(arr)
            feats.append(vec)  # only keep frames where at least one hand was seen
    cap.release()
    return np.asarray(feats, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-videos", action="store_true")
    ap.add_argument("--min-frames", type=int, default=4)
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    LANDMARKS.mkdir(parents=True, exist_ok=True)

    index = []
    if INDEX.exists():
        index = json.loads(INDEX.read_text())
    done = {(e["gloss"], e["video_id"]) for e in index}

    kept, skipped = 0, 0
    with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        for m in tqdm(manifest, desc="extracting"):
            key = (m["gloss"], m["video_id"])
            if key in done:
                continue
            video_path = ROOT / m["path"]
            if not video_path.exists():
                continue
            seq = extract_clip(video_path, m["frame_start"], m["frame_end"], hands)
            if len(seq) < args.min_frames:
                skipped += 1
            else:
                out_dir = LANDMARKS / m["gloss"]
                out_dir.mkdir(parents=True, exist_ok=True)
                out = out_dir / f"{m['video_id']}.npy"
                np.save(out, seq)
                index.append({
                    "gloss": m["gloss"],
                    "video_id": m["video_id"],
                    "npy": str(out.relative_to(ROOT)),
                    "frames": int(len(seq)),
                    "split": m["split"],
                })
                kept += 1
            if args.delete_videos and video_path.exists():
                video_path.unlink()
            INDEX.write_text(json.dumps(index, indent=2))

    glosses = sorted({e["gloss"] for e in index})
    print(f"\nExtracted {kept} new clips ({skipped} too short / no hands skipped).")
    print(f"Index now holds {len(index)} clips across {len(glosses)} glosses.")


if __name__ == "__main__":
    main()
