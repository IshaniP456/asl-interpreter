"""Stage 2b (v2): extract RAW hand landmarks, keeping where the hands are.

extract_landmarks.py stores each hand already normalized (wrist at the origin,
scaled to size 1). That keeps hand SHAPE but throws away hand MOVEMENT: a sign
that moves the hand up, down, in a circle or toward the body looks the same as
a still hand. This version saves the raw MediaPipe output instead, and the
features are built later (common.build_features), so we can use the movement
path too.

For every clip in data/manifest.json (re-downloading Hugging Face clips whose
video was deleted) we save data/raw/<gloss>/<video_id>.npz with:
  lms      (T, 2, 21, 3) float16  raw landmarks, slot 0 = MediaPipe "Left"
  present  (T, 2) bool            which hands were seen in each frame
  aspect   float                  frame width / height (x is scaled by this)
Only frames with at least one hand are kept (same rule as before).

Usage:
  python extract_raw.py --workers 6
  python extract_raw.py --workers 6 --delete-videos
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

from extract_landmarks import make_landmarker, ensure_model
from download_hf import fetch, REPO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.json"
RAW = DATA / "raw"
RAW_INDEX = DATA / "raw_index.json"


def _video_path(m):
    """Return the clip on disk, re-downloading a deleted Hugging Face clip."""
    path = ROOT / m["path"]
    if path.exists():
        return path
    url = m.get("hf_url")
    if url:
        path.parent.mkdir(parents=True, exist_ok=True)
        if fetch(url, path):
            return path
    return None


def extract_one(m):
    path = _video_path(m)
    if path is None:
        return m, None
    landmarker = make_landmarker()
    cap = cv2.VideoCapture(str(path))
    lms, present = [], []
    aspect = 4 / 3
    fps = m.get("fps", 25) or 25
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            fs, fe = m.get("frame_start", 1), m.get("frame_end", -1)
            if fs and fs > 0 and i < fs:
                continue
            if fe and fe > 0 and i > fe:
                break
            h, w = frame.shape[:2]
            aspect = w / h
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                int(i * 1000 / fps))
            if not res.hand_landmarks:
                continue
            f = np.zeros((2, 21, 3), np.float32)
            p = np.zeros(2, bool)
            for hand, handed in zip(res.hand_landmarks, res.handedness):
                slot = 0 if handed[0].category_name == "Left" else 1
                f[slot] = [[q.x, q.y, q.z] for q in hand]
                p[slot] = True
            lms.append(f)
            present.append(p)
    finally:
        cap.release()
        landmarker.close()
    if not lms:
        return m, None
    return m, (np.asarray(lms, np.float16), np.asarray(present, bool), float(aspect))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--delete-videos", action="store_true")
    args = ap.parse_args()

    ensure_model()
    manifest = json.loads(MANIFEST.read_text())

    # Hugging Face clips: find each one's file path in the HF sample index so a
    # deleted video can be fetched again.
    samples_file = DATA / "hf_wlasl" / "samples.json"
    if samples_file.exists():
        by_vid = {Path(s["filepath"]).stem: s["filepath"]
                  for s in json.loads(samples_file.read_text())["samples"]}
        for m in manifest:
            if m.get("source") == "hf" and m["video_id"] in by_vid:
                m["hf_url"] = f"{REPO}/{by_vid[m['video_id']]}"

    index = json.loads(RAW_INDEX.read_text()) if RAW_INDEX.exists() else []
    done = {(e["gloss"], e["video_id"]) for e in index}
    todo = [m for m in manifest if (m["gloss"], m["video_id"]) not in done]
    print(f"{len(todo)} clips to extract ({len(done)} already done)")

    from concurrent.futures import ProcessPoolExecutor
    kept = skipped = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (m, out) in enumerate(tqdm(pool.map(extract_one, todo, chunksize=4),
                                         total=len(todo), desc="extracting raw"), 1):
            if out is None or len(out[0]) < args.min_frames:
                skipped += 1
            else:
                lms, present, aspect = out
                dest = RAW / m["gloss"] / f"{m['video_id']}.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest, lms=lms, present=present, aspect=aspect)
                index.append({"gloss": m["gloss"], "video_id": m["video_id"],
                              "npz": str(dest.relative_to(ROOT)), "frames": int(len(lms)),
                              "split": m["split"]})
                kept += 1
            if args.delete_videos:
                (ROOT / m["path"]).unlink(missing_ok=True)
            if n % 100 == 0:
                RAW_INDEX.write_text(json.dumps(index))
    RAW_INDEX.write_text(json.dumps(index))
    print(f"\nKept {kept}, skipped {skipped}. Raw index: {len(index)} clips, "
          f"{len({e['gloss'] for e in index})} words.")


if __name__ == "__main__":
    main()
