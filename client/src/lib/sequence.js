// ---------------------------------------------------------------------------
// Sequence math for MOTION signs.
//
// A motion sign = a "flipbook": an ordered list of hand fingerprints (each 63
// numbers) captured over time. This file knows how to:
//   - resample a flipbook to a fixed number of pages (so every one is the same
//     length and easy to compare),
//   - measure how different two single pages are,
//   - measure how different two whole flipbooks are, using DTW.
// ---------------------------------------------------------------------------

// Straight-line distance between two single frames (63-dim).
export function frameDist(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

// How much the hand moved between two frames (0 = still). Normalized per-number
// so the threshold is easy to reason about regardless of vector length.
export function movementEnergy(a, b) {
  return frameDist(a, b) / Math.sqrt(a.length);
}

// Stretch/squeeze a variable-length flipbook to exactly L pages via linear
// interpolation. e.g. a 33-frame gesture and a 12-frame gesture both become L.
export function resampleSequence(frames, L) {
  const n = frames.length;
  if (n === 0) return [];
  if (n === 1) return Array.from({ length: L }, () => [...frames[0]]);
  const out = [];
  for (let i = 0; i < L; i++) {
    const t = (i * (n - 1)) / (L - 1); // where we land in the original
    const lo = Math.floor(t);
    const hi = Math.min(n - 1, lo + 1);
    const frac = t - lo;
    const a = frames[lo];
    const b = frames[hi];
    const f = new Array(a.length);
    for (let j = 0; j < a.length; j++) f[j] = a[j] + (b[j] - a[j]) * frac;
    out.push(f);
  }
  return out;
}

// Dynamic Time Warping distance between two flipbooks.
//
// It finds the cheapest way to "align" the pages of A with the pages of B,
// allowing one page to stretch across several (that's how it forgives speed
// differences). Lower = more similar. We divide by the path length so the
// number is comparable across sequences.
export function dtwDistance(seqA, seqB) {
  const n = seqA.length;
  const m = seqB.length;
  if (n === 0 || m === 0) return Infinity;

  // Rolling two-row dynamic-programming table.
  let prev = new Array(m + 1).fill(Infinity);
  let curr = new Array(m + 1).fill(Infinity);
  prev[0] = 0; // dp[0][0] = 0; everything else on row 0 is Infinity

  for (let i = 1; i <= n; i++) {
    curr[0] = Infinity;
    for (let j = 1; j <= m; j++) {
      const cost = frameDist(seqA[i - 1], seqB[j - 1]);
      const best = Math.min(prev[j], curr[j - 1], prev[j - 1]);
      curr[j] = cost + best;
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  return prev[m] / (n + m);
}
