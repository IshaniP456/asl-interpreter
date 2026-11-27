"""Stage 2b: turn downloaded clips into landmark sequences.

For each clip in the manifest we run MediaPipe's HandLandmarker (Tasks API, the
same model the browser app uses) over the relevant frame span and save a
(T, 126) array of normalized two-hand landmarks. Videos are huge; landmark
arrays are tiny, so with --delete-videos we drop the mp4 after extraction.

Usage:
  python extract_landmarks.py
  python extract_landmarks.py --delete-videos
  python extract_landmarks.py --workers 6      # parallel, much faster
"""

import argparse
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, RunningMode,
)
from tqdm import tqdm

from common import normalize_hand, FEATURE_DIM, FEATS_PER_HAND

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.json"
LANDMARKS = DATA / "landmarks"
INDEX = DATA / "dataset_index.json"
MODEL = DATA / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def ensure_model():
    if not MODEL.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        print("Downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)


def make_landmarker():
    return HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ))


def extract_clip(video_path, frame_start, frame_end, landmarker, fps):
    cap = cv2.VideoCapture(str(video_path))
    feats = []
    i = 0
    step_ms = 1000.0 / max(1, fps)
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
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(mp_img, int(i * step_ms))
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        if res.hand_landmarks:
            for lms, handed in zip(res.hand_landmarks, res.handedness):
                arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
                slot = 0 if handed[0].category_name == "Left" else 1
                vec[slot * FEATS_PER_HAND:(slot + 1) * FEATS_PER_HAND] = normalize_hand(arr)
            feats.append(vec)  # keep frames where at least one hand was seen
    cap.release()
    return np.asarray(feats, dtype=np.float32)


def _extract_one(m):
    """Worker: extract one manifest entry. Returns (entry, seq or None)."""
    video_path = ROOT / m["path"]
    if not video_path.exists():
        return m, None
    # A fresh landmarker per clip keeps the VIDEO-mode timestamps clean.
    landmarker = make_landmarker()
    try:
        seq = extract_clip(video_path, m["frame_start"], m["frame_end"], landmarker, m.get("fps", 25))
    finally:
        landmarker.close()
    return m, seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-videos", action="store_true")
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes (e.g. 6 on an M-series Mac)")
    args = ap.parse_args()

    ensure_model()
    manifest = json.loads(MANIFEST.read_text())
    LANDMARKS.mkdir(parents=True, exist_ok=True)

    index = json.loads(INDEX.read_text()) if INDEX.exists() else []
    done = {(e["gloss"], e["video_id"]) for e in index}
    todo = [m for m in manifest
            if (m["gloss"], m["video_id"]) not in done and (ROOT / m["path"]).exists()]

    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(args.workers)
        results = pool.map(_extract_one, todo, chunksize=4)
    else:
        pool = None
        results = map(_extract_one, todo)

    kept, skipped = 0, 0
    for n, (m, seq) in enumerate(tqdm(results, total=len(todo), desc="extracting"), 1):
        video_path = ROOT / m["path"]
        if seq is None or len(seq) < args.min_frames:
            skipped += 1
        else:
            out_dir = LANDMARKS / m["gloss"]
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{m['video_id']}.npy"
            np.save(out, seq)
            index.append({
                "gloss": m["gloss"], "video_id": m["video_id"],
                "npy": str(out.relative_to(ROOT)), "frames": int(len(seq)),
                "split": m["split"],
            })
            kept += 1
        if args.delete_videos and video_path.exists():
            video_path.unlink()
        if n % 50 == 0:
            INDEX.write_text(json.dumps(index, indent=2))   # save progress
    INDEX.write_text(json.dumps(index, indent=2))
    if pool:
        pool.shutdown()

    glosses = sorted({e["gloss"] for e in index})
    print(f"\nExtracted {kept} new clips ({skipped} too short / no hands skipped).")
    print(f"Index now holds {len(index)} clips across {len(glosses)} glosses.")


if __name__ == "__main__":
    main()
