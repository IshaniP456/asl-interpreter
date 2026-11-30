# WLASL-100 word model, v2 (release, default)

Recognizes 100 common ASL words from two-hand landmark sequences. This is the
model the app uses (`ml/scripts/api.py` loads it by default).

## Files
| file | what it is |
|---|---|
| `model.pt` | PyTorch weights (`GRUClassifier` in `ml/scripts/train.py`) |
| `labels.json` | the 100 words, in output order |
| `config.json` | `features: v2`, `feature_dim` 134, `seq_len` 32, `hidden` 256, `layers` 2 |
| `metrics.json` | training settings and val/test scores |
| `report.md` | per-word accuracy and most common confusions |

## Accuracy (WLASL test split)
| | Top-1 | Top-5 |
|---|---|---|
| **v2 (this model): shape + movement** | **65.0%** | **82.5%** |
| v1 (`../wlasl100_v1`): shape only | 59.9% | 80.8% |

A second training run with a different seed scored 64.4% / 83.6%, so the gain is
not luck. Live webcam accuracy is still to be measured.

## What v2 adds
v1 described each frame only by hand **shape** (each hand centred on its own
wrist), which erases **where the hands move**. v2 keeps the shape and adds, per
frame: each wrist's path (relative to its average position, divided by hand
size), the right wrist relative to the left, and which hands are visible.
134 numbers per frame (`common.build_features`).

## Input contract
The API builds the features from raw MediaPipe output, so the browser sends,
per frame with at least one hand:
```json
{"aspect": 1.333, "hands": [{"handedness": "Left", "landmarks": [[x, y, z], ... 21]}]}
```
- `handedness` exactly as MediaPipe reports it, on the **un-mirrored** frame
- `aspect` = camera width / height (x and y are fractions of width and height)
- MediaPipe set to track **2 hands**

Settings: `train.py --features v2 --top-n 100 --epochs 150 --hidden 256 --mirror-p 0.5 --dropout 0.4`
(raw data from `extract_raw.py`). Data: WLASL via the Voxel51 Hugging Face
mirror (academic / non-commercial use only, C-UDA).
