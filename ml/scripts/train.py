"""Stage 3: train a sequence model on the extracted landmark clips.

Each clip is a (T, 126) landmark sequence; we resample every clip to a fixed
length and feed it to a small bidirectional GRU that outputs a word. This is
the standard lightweight approach: training on *landmarks* (not raw video)
keeps the model tiny and fast, and it runs on Apple Silicon via MPS.

Splits (WLASL provides them per clip):
  train -> fit the model
  val   -> pick the best epoch
  test  -> report final accuracy (never used for choosing anything)

Usage:
  python train.py --epochs 200
  python train.py --top-n 20                 # only the 20 words with most clips
  python train.py --glosses book drink help  # only these words
  python train.py --min-clips 6              # drop words with fewer clips
Outputs: ml/models/model.pt, labels.json, config.json, metrics.json
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from common import (resample_sequence, FEATURE_DIM, FEATS_PER_HAND, SEQ_LEN,
                    FEATURE_DIM_V2, build_features)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = DATA / "dataset_index.json"          # v1: pre-normalized clips
RAW_INDEX = DATA / "raw_index.json"          # v2: raw landmarks (extract_raw.py)
MODELS = ROOT / "models"


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --- augmentation ----------------------------------------------------------
# Landmarks are already wrist-centred and scaled, so we perturb them in ways a
# different signer / camera would: small rotations, size changes, timing
# changes, jitter, and occasionally a left/right mirror (left-handed signers).

def _rotate_xy(seq, angle):
    """Rotate every hand's (x, y) around its wrist (the origin) by `angle` rad."""
    c, s = np.cos(angle), np.sin(angle)
    out = seq.copy().reshape(len(seq), 2, 21, 3)
    x, y = out[..., 0].copy(), out[..., 1].copy()
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out.reshape(len(seq), FEATURE_DIM)


def _mirror(seq):
    """Mirror left<->right: negate x and swap the two hand slots."""
    out = seq.copy().reshape(len(seq), 2, 21, 3)
    out[..., 0] *= -1
    out = out[:, ::-1]
    return np.ascontiguousarray(out).reshape(len(seq), FEATURE_DIM)


def _time_warp(seq, low=0.8, high=1.2):
    """Randomly crop/stretch the clip in time (signers move at different speeds)."""
    n = len(seq)
    if n < 4:
        return seq
    keep = int(n * np.random.uniform(low, 1.0))
    start = np.random.randint(0, n - keep + 1)
    seq = seq[start:start + keep]
    new_len = max(2, int(len(seq) * np.random.uniform(low, high)))
    return resample_sequence(seq, new_len)


def augment(seq, mirror_p=0.0):
    seq = _time_warp(seq)
    seq = resample_sequence(seq, SEQ_LEN)
    hands_present = np.abs(seq.reshape(SEQ_LEN, 2, FEATS_PER_HAND)).sum(-1) > 1e-8  # (T, 2)
    seq = _rotate_xy(seq, np.random.uniform(-0.25, 0.25))          # about +/-15 degrees
    seq = seq * np.random.uniform(0.9, 1.1)
    seq = seq + np.random.normal(0, 0.01, seq.shape).astype(np.float32)
    # keep missing hands at exactly zero, as at inference time
    seq = (seq.reshape(SEQ_LEN, 2, FEATS_PER_HAND) * hands_present[..., None]).reshape(SEQ_LEN, FEATURE_DIM)
    if mirror_p and np.random.rand() < mirror_p:
        seq = _mirror(seq)
    return seq.astype(np.float32)


class ClipDataset(Dataset):
    def __init__(self, items, label_to_idx, augment=False, mirror_p=0.0):
        self.items = items
        self.label_to_idx = label_to_idx
        self.augment = augment
        self.mirror_p = mirror_p
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def _load(self, e):
        if e["npy"] not in self.cache:
            self.cache[e["npy"]] = np.load(ROOT / e["npy"]).astype(np.float32)
        return self.cache[e["npy"]]

    def __getitem__(self, i):
        e = self.items[i]
        seq = self._load(e)
        if self.augment:
            seq = augment(seq, self.mirror_p)
        else:
            seq = resample_sequence(seq, SEQ_LEN)
        return torch.from_numpy(seq), self.label_to_idx[e["gloss"]]


# --- v2: raw landmarks -> augment the scene -> shape + movement features -----

def load_raw(path):
    d = np.load(path)
    pts = d["lms"].astype(np.float32)
    pts[..., 0] *= float(d["aspect"])          # x in the same units as y
    return pts, d["present"].astype(bool)


def augment_raw(pts, present, mirror_p=0.0):
    """Perturb raw landmarks the way another signer / camera would."""
    n = len(pts)
    if n >= 4:                                  # timing: crop + speed change
        keep = int(n * np.random.uniform(0.8, 1.0))
        start = np.random.randint(0, n - keep + 1)
        new_len = max(2, int(keep * np.random.uniform(0.8, 1.2)))
        idx = np.round(np.linspace(start, start + keep - 1, new_len)).astype(int)
        pts, present = pts[idx], present[idx]
    pts = pts.copy()
    xy = pts[..., :2]
    centre = xy[present].reshape(-1, 2).mean(0) if present.any() else np.zeros(2)
    a = np.random.uniform(-0.2, 0.2)            # about +/-11 degrees
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    xy = (xy - centre) @ rot.T * np.random.uniform(0.9, 1.1) + centre
    xy += np.random.normal(0, 0.002, xy.shape).astype(np.float32)
    pts[..., :2] = xy
    if mirror_p and np.random.rand() < mirror_p:    # left-handed signer
        pts[..., 0] *= -1
        pts, present = pts[:, ::-1].copy(), present[:, ::-1].copy()
    return pts, present


class RawClipDataset(Dataset):
    def __init__(self, items, label_to_idx, augment=False, mirror_p=0.0):
        self.items, self.label_to_idx = items, label_to_idx
        self.augment, self.mirror_p = augment, mirror_p
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        if e["npz"] not in self.cache:
            self.cache[e["npz"]] = load_raw(ROOT / e["npz"])
        pts, present = self.cache[e["npz"]]
        if self.augment:
            pts, present = augment_raw(pts, present, self.mirror_p)
        feats = resample_sequence_any(build_features(pts, present, aspect=1.0), SEQ_LEN)
        return torch.from_numpy(feats), self.label_to_idx[e["gloss"]]


def resample_sequence_any(seq, length=SEQ_LEN):
    """resample_sequence for any feature width."""
    seq = np.asarray(seq, dtype=np.float32)
    n = len(seq)
    if n == length:
        return seq
    if n == 0:
        return np.zeros((length, seq.shape[1] if seq.ndim == 2 else FEATURE_DIM_V2), np.float32)
    idx = np.linspace(0, n - 1, length)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    frac = (idx - lo)[:, None]
    return (seq[lo] * (1 - frac) + seq[hi] * frac).astype(np.float32)


class GRUClassifier(nn.Module):
    def __init__(self, feat_dim, n_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        pooled = out.mean(dim=1)       # average over time
        return self.head(pooled)


def select_items(index, glosses=None, top_n=None, min_clips=1):
    counts = Counter(e["gloss"] for e in index)
    words = [g for g, c in counts.items() if c >= min_clips]
    if glosses:
        missing = set(glosses) - set(words)
        if missing:
            print(f"Warning: not available (or under --min-clips): {sorted(missing)}")
        words = [g for g in words if g in set(glosses)]
    if top_n:
        words = sorted(words, key=lambda g: (-counts[g], g))[:top_n]
    keep = set(words)
    return [e for e in index if e["gloss"] in keep]


def split_items(items):
    """Use WLASL's own splits; guarantee every word has val/test where possible."""
    train = [e for e in items if e["split"] == "train"]
    val = [e for e in items if e["split"] == "val"]
    test = [e for e in items if e["split"] == "test"]
    if not val or not test:                      # data without splits: 70/15/15
        rng = random.Random(0)
        shuffled = items[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        train = shuffled[: int(n * 0.7)]
        val = shuffled[int(n * 0.7): int(n * 0.85)]
        test = shuffled[int(n * 0.85):]
    return train, val, test


@torch.no_grad()
def topk_accuracy(model, dl, dev, ks=(1, 5)):
    model.eval()
    hits = {k: 0 for k in ks}
    n = 0
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        logits = model(x)
        for k in ks:
            kk = min(k, logits.shape[1])
            top = logits.topk(kk, dim=1).indices
            hits[k] += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    return {k: hits[k] / max(1, n) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--glosses", nargs="*", default=None, help="train only on these words")
    ap.add_argument("--top-n", type=int, default=None, help="only the N words with the most clips")
    ap.add_argument("--min-clips", type=int, default=1, help="drop words with fewer clips")
    ap.add_argument("--mirror-p", type=float, default=0.0,
                    help="chance of a left/right mirror augmentation (helps left-handed signers)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", choices=["v1", "v2"], default="v1",
                    help="v1 = hand shape only; v2 = shape + movement (needs extract_raw.py)")
    ap.add_argument("--out", type=str, default=str(MODELS), help="output folder")
    args = ap.parse_args()
    seed_everything(args.seed)

    index = json.loads((RAW_INDEX if args.features == "v2" else INDEX).read_text())
    items = select_items(index, args.glosses, args.top_n, args.min_clips)
    glosses = sorted({e["gloss"] for e in items})
    label_to_idx = {g: i for i, g in enumerate(glosses)}
    train_items, val_items, test_items = split_items(items)
    print(f"{len(items)} clips, {len(glosses)} words")
    print(f"train={len(train_items)}  val={len(val_items)}  test={len(test_items)}")

    dev = device()
    print(f"device: {dev}")

    DS = RawClipDataset if args.features == "v2" else ClipDataset
    feat_dim = FEATURE_DIM_V2 if args.features == "v2" else FEATURE_DIM
    train_dl = DataLoader(DS(train_items, label_to_idx, True, args.mirror_p),
                          batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(DS(val_items, label_to_idx), batch_size=args.batch_size)
    test_dl = DataLoader(DS(test_items, label_to_idx), batch_size=args.batch_size)

    model = GRUClassifier(feat_dim, len(glosses), args.hidden, args.layers, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = (-1.0, -1.0)
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        train_loss = tot / max(1, len(train_items))

        acc = topk_accuracy(model, val_dl, dev)
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train_loss {train_loss:.3f}  "
                  f"val_top1 {acc[1]:.3f}  val_top5 {acc[5]:.3f}")
        score = (acc[1], acc[5])
        if score >= best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / "model.pt")

    # Final, honest numbers: reload the best checkpoint and score the TEST split.
    model.load_state_dict(torch.load(out / "model.pt", map_location=dev))
    test_acc = topk_accuracy(model, test_dl, dev)

    (out / "labels.json").write_text(json.dumps(glosses, indent=2))
    (out / "config.json").write_text(json.dumps({
        "feature_dim": feat_dim, "seq_len": SEQ_LEN, "features": args.features,
        "hidden": args.hidden, "layers": args.layers, "classes": len(glosses),
    }, indent=2))
    metrics = {
        "words": len(glosses), "clips": len(items),
        "train": len(train_items), "val": len(val_items), "test": len(test_items),
        "best_epoch": best_epoch,
        "val_top1": best[0], "val_top5": best[1],
        "test_top1": test_acc[1], "test_top5": test_acc[5],
        "args": vars(args),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nBest epoch {best_epoch}: val top-1 {best[0]:.3f}, top-5 {best[1]:.3f}")
    print(f"TEST  top-1 {test_acc[1]:.3f}   top-5 {test_acc[5]:.3f}")
    print(f"Saved model + labels + config + metrics to {out}")


if __name__ == "__main__":
    main()
