"""Stage 4: measure a trained model properly.

Scores the model on held-out clips (the TEST split by default) and writes a
report with:
  - overall top-1 / top-5 accuracy
  - per-word accuracy (best and worst words)
  - the most common confusions ("signed X, model said Y")
  - a suggested list of reliable words (for pruning and for the demo)

Usage:
  python evaluate.py                       # model in ml/models, test split
  python evaluate.py --split val test      # score several splits together
  python evaluate.py --models ../models_5word
Outputs: <models>/report.md and <models>/report.json
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from common import SEQ_LEN, build_features
from train import GRUClassifier, device, resample_sequence_any, load_raw

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "dataset_index.json"
RAW_INDEX = ROOT / "data" / "raw_index.json"


def load(models_dir, dev):
    labels = json.loads((models_dir / "labels.json").read_text())
    cfg = json.loads((models_dir / "config.json").read_text())
    model = GRUClassifier(cfg["feature_dim"], cfg["classes"], cfg["hidden"], cfg["layers"]).to(dev)
    model.load_state_dict(torch.load(models_dir / "model.pt", map_location=dev))
    model.eval()
    model.features = cfg.get("features", "v1")
    return model, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--split", nargs="+", default=["test"])
    ap.add_argument("--reliable", type=float, default=0.8,
                    help="top-5 accuracy a word needs to count as reliable")
    args = ap.parse_args()

    models_dir = Path(args.models).resolve()
    dev = device()
    model, labels = load(models_dir, dev)
    known = set(labels)
    idx = {g: i for i, g in enumerate(labels)}

    v2 = model.features == "v2"
    index = json.loads((RAW_INDEX if v2 else INDEX).read_text())
    items = [e for e in index if e["gloss"] in known and e["split"] in args.split]
    if not items:
        raise SystemExit(f"No clips for split(s) {args.split} among this model's words.")

    per_word = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0})
    confusions = Counter()
    with torch.no_grad():
        for e in items:
            if v2:
                pts, present = load_raw(ROOT / e["npz"])
                seq = resample_sequence_any(build_features(pts, present, aspect=1.0), SEQ_LEN)
            else:
                seq = resample_sequence_any(np.load(ROOT / e["npy"]), SEQ_LEN)
            logits = model(torch.from_numpy(seq).unsqueeze(0).to(dev))[0]
            top = logits.topk(min(5, len(labels))).indices.cpu().tolist()
            w = per_word[e["gloss"]]
            w["n"] += 1
            truth = idx[e["gloss"]]
            if top[0] == truth:
                w["top1"] += 1
            else:
                confusions[(e["gloss"], labels[top[0]])] += 1
            if truth in top:
                w["top5"] += 1

    n = sum(w["n"] for w in per_word.values())
    top1 = sum(w["top1"] for w in per_word.values()) / n
    top5 = sum(w["top5"] for w in per_word.values()) / n
    rows = sorted(
        ({"word": g, "clips": w["n"], "top1": w["top1"] / w["n"], "top5": w["top5"] / w["n"]}
         for g, w in per_word.items()),
        key=lambda r: (-r["top5"], -r["top1"], r["word"]),
    )
    reliable = [r["word"] for r in rows if r["top5"] >= args.reliable]
    untested = sorted(known - set(per_word))

    report = {
        "split": args.split, "clips": n, "words_in_model": len(labels),
        "words_scored": len(rows), "top1": top1, "top5": top5,
        "reliable_threshold_top5": args.reliable, "reliable_words": reliable,
        "untested_words": untested, "per_word": rows,
        "confusions": [{"signed": a, "predicted": b, "count": c}
                       for (a, b), c in confusions.most_common(30)],
    }
    (models_dir / "report.json").write_text(json.dumps(report, indent=2))

    def table(rs):
        lines = ["| word | clips | top-1 | top-5 |", "|---|---|---|---|"]
        lines += [f"| {r['word']} | {r['clips']} | {r['top1']:.0%} | {r['top5']:.0%} |" for r in rs]
        return "\n".join(lines)

    md = [
        f"# Model report ({', '.join(args.split)} split)",
        "",
        f"- Words in model: **{len(labels)}** (scored: {len(rows)})",
        f"- Clips scored: **{n}**",
        f"- **Top-1 accuracy: {top1:.1%}**  (random guessing: {1/len(labels):.1%})",
        f"- **Top-5 accuracy: {top5:.1%}**",
        f"- Reliable words (top-5 >= {args.reliable:.0%}): **{len(reliable)}**",
        "",
        "Per-word numbers rest on very few clips each, so treat them as rough.",
        "",
        "## Best words",
        table(rows[:20]),
        "",
        "## Worst words",
        table(rows[-20:][::-1]),
        "",
        "## Most common confusions",
        "| signed | model said | times |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for (a, b), c in confusions.most_common(15)],
    ]
    if untested:
        md += ["", f"Words with no clips in this split (not scored): {', '.join(untested)}"]
    (models_dir / "report.md").write_text("\n".join(md) + "\n")

    print(f"{n} clips, {len(rows)} words  |  top-1 {top1:.1%}  top-5 {top5:.1%}  "
          f"|  reliable words: {len(reliable)}")
    print(f"Report: {models_dir / 'report.md'}")


if __name__ == "__main__":
    main()
