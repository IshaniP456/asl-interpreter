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
# 1. Download a subset of clips (resumable; dead links are skipped).
venv/bin/python scripts/download.py --num-glosses 10 --max-per-gloss 12

# 2. Convert clips to landmark sequences (optionally delete videos to save disk).
venv/bin/python scripts/extract_landmarks.py --delete-videos

# 3. Train the sequence model.
venv/bin/python scripts/train.py --epochs 60
```

Outputs land in `models/`: `model.pt`, `labels.json`, `config.json`.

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
