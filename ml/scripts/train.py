"""Stage 3: train a sequence model on the extracted landmark clips.

Each clip is a (T, 126) landmark sequence; we resample every clip to a fixed
length and feed it to a small bidirectional GRU that outputs a word. This is
the standard lightweight approach: training on *landmarks* (not raw video)
keeps the model tiny and fast, and it runs on Apple Silicon via MPS.

Usage:
  python train.py --epochs 60
Outputs: ml/models/model.pt, ml/models/labels.json, ml/models/config.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from common import resample_sequence, FEATURE_DIM, SEQ_LEN

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = DATA / "dataset_index.json"
MODELS = ROOT / "models"


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ClipDataset(Dataset):
    def __init__(self, items, label_to_idx, augment=False):
        self.items = items
        self.label_to_idx = label_to_idx
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        seq = np.load(ROOT / e["npy"])
        seq = resample_sequence(seq, SEQ_LEN)
        if self.augment:
            seq = seq + np.random.normal(0, 0.01, seq.shape).astype(np.float32)  # jitter
        x = torch.from_numpy(seq)
        y = self.label_to_idx[e["gloss"]]
        return x, y


class GRUClassifier(nn.Module):
    def __init__(self, feat_dim, n_classes, hidden=128, layers=2):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=0.3 if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        pooled = out.mean(dim=1)       # average over time
        return self.head(pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    index = json.loads(INDEX.read_text())
    glosses = sorted({e["gloss"] for e in index})
    label_to_idx = {g: i for i, g in enumerate(glosses)}
    print(f"{len(index)} clips, {len(glosses)} classes: {glosses}")

    # WLASL provides splits; fall back to a simple split if a class lacks val/test.
    train_items = [e for e in index if e["split"] == "train"]
    val_items = [e for e in index if e["split"] in ("val", "test")]
    if not val_items:
        val_items = train_items[::5]
        train_items = [e for i, e in enumerate(index) if i % 5 != 0]
    print(f"train={len(train_items)}  val={len(val_items)}")

    dev = device()
    print(f"device: {dev}")

    train_ds = ClipDataset(train_items, label_to_idx, augment=True)
    val_ds = ClipDataset(val_items, label_to_idx, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    model = GRUClassifier(FEATURE_DIM, len(glosses)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    MODELS.mkdir(parents=True, exist_ok=True)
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
        train_loss = tot / max(1, len(train_ds))

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
        acc = correct / max(1, len(val_ds))
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train_loss {train_loss:.3f}  val_acc {acc:.3f}")

        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), MODELS / "model.pt")

    (MODELS / "labels.json").write_text(json.dumps(glosses, indent=2))
    (MODELS / "config.json").write_text(json.dumps({
        "feature_dim": FEATURE_DIM, "seq_len": SEQ_LEN,
        "hidden": 128, "layers": 2, "classes": len(glosses),
    }, indent=2))
    print(f"\nBest val accuracy: {best_acc:.3f}")
    print(f"Saved model + labels + config to {MODELS}")


if __name__ == "__main__":
    main()
