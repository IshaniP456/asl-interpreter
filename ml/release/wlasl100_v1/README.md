# WLASL-100 word model, v1 (backup)

> Superseded by `../wlasl100` (v2: shape + movement, 65.0% / 82.5%). Kept as a
> fallback: `ASL_MODEL_DIR=ml/release/wlasl100_v1`.

A trained sign-word classifier for the app's integration (Job 2). It
recognizes 100 common ASL words from a sequence of two-hand landmarks.

## Files
| file | what it is |
|---|---|
| `model.pt` | PyTorch weights (`GRUClassifier` in `ml/scripts/train.py`) |
| `labels.json` | the 100 words, in output order |
| `config.json` | `feature_dim` 126, `seq_len` 32, `hidden` 256, `layers` 2, `classes` 100 |
| `metrics.json` | training settings and val/test scores |
| `report.md` | per-word accuracy and most common confusions |

## Accuracy (WLASL test split, signers' clips never used in training)
- **Top-1: 59.9%** (random guessing: 1%)
- **Top-5: 80.8%**, which meets our agreed bar (top-5 >= 80%)
- 69 of the 98 scored words have top-5 >= 80% (see `report.md`)
- Not yet measured on a live webcam. Pick demo words from live testing.

Data: WLASL via the Voxel51 Hugging Face mirror (academic / non-commercial use
only, C-UDA). Settings: `--top-n 100 --epochs 150 --hidden 256 --mirror-p 0.5 --dropout 0.4`.

## How to call it (Python)
```python
from infer import load_model, predict      # ml/scripts/
model, labels, dev = load_model()           # loads this folder by default
guesses = predict(model, labels, dev, seq, topk=5)   # [(word, prob), ...]
```
`load_model()` loads `ml/release/wlasl100` (v2) by default; point
`$ASL_MODEL_DIR` here to use this one.

## Input contract (must match training exactly)
`seq` is a `(T, 126)` float array, one row per video frame **in which at least
one hand was detected** (skip hand-less frames). `T` can be any length >= 2;
`predict` resamples to 32 frames. Use about 1-2 seconds of signing.

Each row = two hands x 21 landmarks x (x, y, z):
- **slot 0 (numbers 0-62) = the hand MediaPipe labels "Left"**, slot 1 (63-125) = "Right"
- a missing hand = 63 zeros
- each hand normalized with `common.normalize_hand`: subtract the wrist, divide
  by the farthest landmark's distance from the wrist
- run MediaPipe on the **un-mirrored** camera frame (mirror only the display)
- MediaPipe must track **2 hands** (`numHands: 2`); the app currently uses 1

Easiest way to guarantee this: send the raw 21x3 landmarks plus each hand's
"Left"/"Right" label from the browser, and build the vector in Python with
`infer.result_to_vec`-style code / `common.normalize_hand`.

## Bigger vocabularies
Also trained (not shipped yet): 300 words (top-5 ~70%), 1,000 words (~61%),
2,000 words (~52%). Retrain any size with `train.py --top-n N`.
