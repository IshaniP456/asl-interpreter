# ASL model training (WLASL)

A pipeline that trains a word-level sign classifier from the public **WLASL**
dataset, instead of teaching each sign by hand. WLASL maps ~2,000 ASL words to
labeled video clips; we convert those clips to hand-landmark sequences and
train a small sequence model on them.

## Why landmarks, not raw video
Training directly on video is slow and heavy. Instead we run each clip through
MediaPipe once, keep only the 126-number per-frame hand landmarks, and train on
those. The model stays small, trains in minutes on Apple Silicon (MPS), and
matches what the browser app already produces at runtime.

## Setup
```bash
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements.txt
# ffmpeg must be installed (brew install ffmpeg)
```

## Pipeline
```bash
# 1. Download clips. Recommended: the Hugging Face mirror (no dead links,
#    pre-trimmed, keeps WLASL's official splits; waits out HF rate limits).
venv/bin/python scripts/download_hf.py --num-glosses 100     # or 300 / 1000 / 2000
#    Original source (YouTube links, ~40% dead) still works too:
# venv/bin/python scripts/download.py --num-glosses 10 --max-per-gloss 12

# 2. Convert clips to landmark sequences (parallel; optionally delete videos).
venv/bin/python scripts/extract_landmarks.py --workers 6 --delete-videos

# 3. Train. Train split fits, val picks the best epoch, test gives the final score.
venv/bin/python scripts/train.py --epochs 200                 # every word available
venv/bin/python scripts/train.py --top-n 100                  # the 100 words with most clips
venv/bin/python scripts/train.py --glosses book drink help    # a hand-picked set

# 4. Measure: top-1/top-5, per-word accuracy, most common confusions.
venv/bin/python scripts/evaluate.py                           # writes models/report.md
```

Outputs land in `models/`: `model.pt`, `labels.json`, `config.json`,
`metrics.json`, `report.md`.

Live check: `venv/bin/python scripts/test_server.py`, then open
http://localhost:5001. (MediaPipe runs on the raw camera frame, same as
training; only the displayed picture is mirrored.)

## Pre-trained alphabet (A-Z) for the app
```bash
venv/bin/python scripts/build_alphabet.py
```
Extracts hand landmarks from ASL-HG (36,000 photos of 10 people, CC-BY-4.0,
Hugging Face `juanjodurillo/asl-hg`), scores the app's own KNN on two held-out
people, and writes `client/public/alphabet-seed.json`, which the app loads at
startup. Held-out accuracy: 81% overall, 95% when above the app's confidence
gate. Hardest letters: N/M/S/T, R/U, and the motion letters J/Z.

## Data and licenses
- WLASL (incl. the Voxel51 Hugging Face mirror): academic / computational use
  only, no commercial use (C-UDA).
- ASL-HG: CC-BY-4.0 (credit the authors).

## Scaling up
Start with a handful of glosses to confirm the pipeline end to end, then raise
`--num-glosses` (e.g. 100) and re-run. Each stage is resumable and only
processes what is new, so you can grow the dataset incrementally.

## Notes
- WLASL links date from 2020; a meaningful fraction are dead. The downloader
  reports how many succeeded and keeps going.
- Accuracy scales with data. A few clips per word is enough to prove the
  pipeline; robust recognition needs more clips and more signers per word.
- This trains on front-facing dataset video. Wiring the model into the webcam
  app requires matching the same landmark features at inference time (tracked
  as integration work).
