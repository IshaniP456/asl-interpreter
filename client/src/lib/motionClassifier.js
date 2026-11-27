// ---------------------------------------------------------------------------
// The MOTION bouncer.
//
// Same idea as the static KNN, but for flipbooks instead of single photos:
//   - Teaching stores an example flipbook (resampled to a fixed length) under
//     a label. You can store several per label for robustness.
//   - To recognise a live gesture, we DTW-compare it to every stored flipbook
//     and pick the closest label — if it's close enough to be believable.
//
// Keeps the "add instantly, no training" property, just over sequences.
// ---------------------------------------------------------------------------

import { resampleSequence, dtwDistance } from "./sequence.js";

export const SEQ_LEN = 24; // every flipbook is squished/stretched to 24 pages

// Below this normalized DTW distance we consider it a confident match.
// Raise if it fires on the wrong motion; lower if it never fires. (Tunable.)
const MATCH_DISTANCE = 0.6;

export class MotionClassifier {
  constructor() {
    this.templates = []; // { label, seq } where seq has SEQ_LEN frames
  }

  addTemplate(label, seq) {
    const fixed = resampleSequence(seq, SEQ_LEN);
    if (fixed.length) this.templates.push({ label, seq: fixed });
  }

  addMany(label, seqs) {
    for (const s of seqs) this.addTemplate(label, s);
  }

  removeLabel(label) {
    this.templates = this.templates.filter((t) => t.label !== label);
  }

  clear() {
    this.templates = [];
  }

  labels() {
    return [...new Set(this.templates.map((t) => t.label))];
  }

  // Returns { label, confidence } (confidence 0..1).
  predict(seq) {
    if (!seq || seq.length < 2 || this.templates.length === 0) {
      return { label: null, confidence: 0 };
    }
    const query = resampleSequence(seq, SEQ_LEN);

    let best = null;
    let bestDist = Infinity;
    for (const t of this.templates) {
      const d = dtwDistance(query, t.seq);
      if (d < bestDist) {
        bestDist = d;
        best = t.label;
      }
    }

    const confidence = Math.max(0, 1 - bestDist / MATCH_DISTANCE);
    return { label: best, confidence: +confidence.toFixed(3) };
  }
}
