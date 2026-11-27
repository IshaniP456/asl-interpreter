"""Build a pre-trained A-Z alphabet for the web app (no teaching step needed).

Data: ASL-HG (CC-BY-4.0), 36,000 smartphone photos of A-Z and 0-9 by 10
people, mirrored on Hugging Face as juanjodurillo/asl-hg. Its split is by
person: train = P1-P8, test = P9-P10, so test accuracy is on people the model
has never seen.

Steps:
  1. Run MediaPipe on every photo -> 21 hand landmarks -> the SAME 63-number
     normalization the app uses (client/src/lib/landmarks.js == common.normalize_hand).
  2. Score the app's own recognizer (KNN, k=5, Euclidean, its confidence formula)
     on the held-out people, with and without the app's confidence gate.
  3. Export a seed file the app loads at startup:
       client/public/alphabet-seed.json  ->  [{ "label": "A", "samples": [[63], ...] }, ...]
     Each letter gets left- and right-hand versions, because the app reads
     whichever hand MediaPipe sees first.

J and Z are motion letters; the photos show one still frame of each, so they
are the least reliable.

Usage:
  python build_alphabet.py                     # extract (cached), evaluate, export
  python build_alphabet.py --per-letter 80     # samples per letter per hand in the seed
  python build_alphabet.py --digits            # also include 0-9 (they clash with V/W/F...)
"""

import argparse
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from tqdm import tqdm

from common import normalize_hand
from extract_landmarks import ensure_model, MODEL

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
HG = ROOT / "data" / "asl_hg"
CACHE = HG / "landmarks.npz"
SEED = REPO_ROOT / "client" / "public" / "alphabet-seed.json"
REPORT = ROOT / "models" / "alphabet_report.md"
HF = "https://huggingface.co/datasets/juanjodurillo/asl-hg/resolve/main/data"
CLASSES = [str(d) for d in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]

# Mirror the app's settings (client/src/App.jsx + lib/classifier.js).
K = 5
CONFIDENCE_GATE = 0.55


def ensure_data():
    HG.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        dest = HG / f"{split}.parquet"
        if not dest.exists():
            print(f"Downloading ASL-HG {split} split ...")
            urllib.request.urlretrieve(f"{HF}/{split}-00000-of-00001.parquet", dest)


def extract():
    import pyarrow.parquet as pq
    ensure_model()
    lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=0.3,
    ))
    vecs, labels, people, splits = [], [], [], []
    missed = 0
    for split in ("train", "test"):
        table = pq.read_table(HG / f"{split}.parquet")
        for row in tqdm(table.to_pylist(), desc=f"extracting {split}"):
            img = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            # Photos are tight crops; MediaPipe finds hands far more reliably with a margin.
            p = int(max(img.shape[:2]) * 0.5)
            img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            if not res.hand_landmarks:
                missed += 1
                continue
            pts = np.array([[q.x, q.y, q.z] for q in res.hand_landmarks[0]], dtype=np.float32)
            vecs.append(normalize_hand(pts))
            labels.append(CLASSES[row["label"]])
            people.append(row["participant_id"])
            splits.append(split)
    lm.close()
    np.savez_compressed(CACHE, vecs=np.array(vecs), labels=np.array(labels),
                        people=np.array(people), splits=np.array(splits))
    print(f"Extracted {len(vecs)} hands ({missed} photos with no hand found).")


def mirror(v):
    """Left hand <-> right hand: negate x of every landmark."""
    v = v.reshape(-1, 21, 3).copy()
    v[..., 0] *= -1
    return v.reshape(len(v), 63)


def knn_predict(train_x, train_y, test_x):
    """Exactly the app's KNN: k nearest by Euclidean distance, majority vote,
    confidence = voteShare * max(0, 1 - nearest / 1.1)."""
    preds, confs = [], []
    tx = train_x.astype(np.float32)
    for i in range(0, len(test_x), 256):
        q = test_x[i:i + 256].astype(np.float32)
        d = np.sqrt(np.maximum(((q[:, None, :] - tx[None]) ** 2).sum(-1), 0))
        nn = np.argsort(d, axis=1)[:, :K]
        for row, idx in zip(d, nn):
            votes = Counter(train_y[idx])
            label, n = votes.most_common(1)[0]   # ties: first seen, like the app
            preds.append(label)
            confs.append(n / K * max(0.0, 1 - row[idx[0]] / 1.1))
    return np.array(preds), np.array(confs)


def subsample(x, y, per_label, seed=0):
    rng = random.Random(seed)
    keep = []
    for lab in sorted(set(y)):
        idx = list(np.where(y == lab)[0])
        rng.shuffle(idx)
        keep += idx[:per_label]
    keep = np.array(sorted(keep))
    return x[keep], y[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-letter", type=int, default=60,
                    help="seed samples per letter per hand (x2 with mirroring)")
    ap.add_argument("--digits", action="store_true")
    ap.add_argument("--re-extract", action="store_true")
    args = ap.parse_args()

    ensure_data()
    if args.re_extract or not CACHE.exists():
        extract()
    d = np.load(CACHE)
    x, y, splits = d["vecs"], d["labels"], d["splits"]
    letters = [c for c in CLASSES if args.digits or not c.isdigit()]
    keep = np.isin(y, letters)
    x, y, splits = x[keep], y[keep], splits[keep]

    tr, te = splits == "train", splits == "test"
    # Seed = a subsample of the TRAINING people only, plus mirrored copies.
    sx, sy = subsample(x[tr], y[tr], args.per_letter)
    seed_x = np.concatenate([sx, mirror(sx)])
    seed_y = np.concatenate([sy, sy])

    # Evaluate on held-out people, both as photographed and mirrored
    # (the mirrored set stands in for signers using the other hand).
    test_x = np.concatenate([x[te], mirror(x[te])])
    test_y = np.concatenate([y[te], y[te]])
    pred, conf = knn_predict(seed_x, seed_y, test_x)
    acc = (pred == test_y).mean()
    gated = conf >= CONFIDENCE_GATE
    gated_acc = (pred[gated] == test_y[gated]).mean() if gated.any() else 0.0

    per = defaultdict(lambda: [0, 0])
    confusions = Counter()
    for t, p in zip(test_y, pred):
        per[t][1] += 1
        if t == p:
            per[t][0] += 1
        else:
            confusions[(t, p)] += 1
    rows = sorted(((lab, c / n) for lab, (c, n) in per.items()), key=lambda r: -r[1])

    print(f"Seed: {len(seed_x)} samples ({args.per_letter}/letter/hand), {len(letters)} labels")
    print(f"Held-out people: accuracy {acc:.1%} | with app confidence gate "
          f"({CONFIDENCE_GATE}): {gated_acc:.1%} on the {gated.mean():.0%} of frames it answers")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    md = [
        "# Alphabet report (ASL-HG, held-out people P9-P10)",
        "",
        f"- Recognizer: the app's KNN (k={K}), seed of {len(seed_x)} samples "
        f"({args.per_letter} per letter per hand, left + right)",
        f"- Test: {len(test_x)} photos of 2 people never in the seed (as shot + mirrored)",
        f"- **Accuracy: {acc:.1%}** (random: {1/len(letters):.1%})",
        f"- With the app's confidence gate ({CONFIDENCE_GATE}): **{gated_acc:.1%}** correct, "
        f"answering {gated.mean():.0%} of the time (stays quiet otherwise)",
        "",
        "Photos are still images from 10 people; live webcam accuracy will differ.",
        "J and Z involve motion, so a single photo only approximates them.",
        "",
        "| letter | accuracy |", "|---|---|",
        *[f"| {lab} | {a:.0%} |" for lab, a in rows],
        "", "## Most common confusions", "| signed | recognized as | times |", "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for (a, b), c in confusions.most_common(12)],
    ]
    REPORT.write_text("\n".join(md) + "\n")

    seed = [{"label": lab,
             "samples": [[round(float(v), 4) for v in vec] for vec in seed_x[seed_y == lab]]}
            for lab in letters]
    SEED.parent.mkdir(parents=True, exist_ok=True)
    SEED.write_text(json.dumps({
        "source": "ASL-HG (CC-BY-4.0), https://huggingface.co/datasets/juanjodurillo/asl-hg",
        "normalization": "wrist at origin, scaled so farthest landmark = 1 (lib/landmarks.js)",
        "test_accuracy_heldout_people": round(float(acc), 4),
        "signs": seed,
    }, separators=(",", ":")))
    print(f"Wrote {SEED.relative_to(REPO_ROOT)} ({SEED.stat().st_size/1e6:.1f} MB) "
          f"and {REPORT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
