// ---------------------------------------------------------------------------
// The "bouncer" — a K-Nearest-Neighbours (KNN) classifier.
//
// How it works, in donkey terms:
//   - Every time you TEACH a sign, we store its 63-number fingerprint with a
//     label ("A", "Ishani", "hello"...). The bouncer keeps a big guest list.
//   - To RECOGNISE a live hand, we measure how "far" its fingerprint is from
//     every guest on the list, grab the K closest guests, and let them vote.
//     Whichever label wins the vote is our guess.
//   - We also check the single closest guest isn't TOO far away. If your hand
//     looks like nothing it has ever seen, it stays quiet instead of guessing.
//
// Why KNN instead of a giant trained neural net?
//   - You can add a brand-new sign INSTANTLY (just append to the guest list) —
//     no slow retraining. That's exactly what "add a name" needs.
// ---------------------------------------------------------------------------

function distance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

export class KNNClassifier {
  constructor(k = 5) {
    this.k = k;
    this.samples = []; // array of { label, vec }
  }

  addSample(label, vec) {
    this.samples.push({ label, vec });
  }

  addMany(label, vecs) {
    for (const v of vecs) this.addSample(label, v);
  }

  removeLabel(label) {
    this.samples = this.samples.filter((s) => s.label !== label);
  }

  // Rename a sign but keep its trained hand-shape samples.
  renameLabel(oldLabel, newLabel) {
    for (const s of this.samples) if (s.label === oldLabel) s.label = newLabel;
  }

  // Throw away a sign's old samples and give it fresh ones.
  replaceLabel(label, vecs) {
    this.removeLabel(label);
    this.addMany(label, vecs);
  }

  clear() {
    this.samples = [];
  }

  labels() {
    return [...new Set(this.samples.map((s) => s.label))];
  }

  // Returns { label, confidence } where confidence is 0..1.
  // `allow` (optional) is a function(label) -> bool to restrict which taught
  // signs are considered (e.g. only letters, or only custom signs).
  predict(vec, allow) {
    if (!vec || this.samples.length === 0) return { label: null, confidence: 0 };

    const pool = allow ? this.samples.filter((s) => allow(s.label)) : this.samples;
    if (pool.length === 0) return { label: null, confidence: 0 };

    // Distance from this hand to every candidate sample.
    const scored = pool.map((s) => ({
      label: s.label,
      d: distance(vec, s.vec),
    }));
    scored.sort((a, b) => a.d - b.d);

    const k = Math.min(this.k, scored.length);
    const neighbours = scored.slice(0, k);

    // Let the K nearest neighbours vote.
    const votes = {};
    for (const n of neighbours) votes[n.label] = (votes[n.label] || 0) + 1;

    let best = null;
    let bestVotes = 0;
    for (const [label, count] of Object.entries(votes)) {
      if (count > bestVotes) {
        bestVotes = count;
        best = label;
      }
    }

    // Confidence combines two ideas:
    //   voteShare  — how unanimous the neighbours were.
    //   closeness  — how near the single closest match is (far = unsure).
    const voteShare = bestVotes / k;
    const nearest = neighbours[0].d;
    const closeness = Math.max(0, 1 - nearest / 1.1); // ~1.1 = "too different"
    const confidence = +(voteShare * closeness).toFixed(3);

    return { label: best, confidence };
  }
}
