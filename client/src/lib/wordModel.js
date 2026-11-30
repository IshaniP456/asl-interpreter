// ---------------------------------------------------------------------------
// Talking to the trained WORD model (ml/scripts/api.py, a small Python server).
//
// The model was trained on WLASL videos of real signers. To make live input
// match training exactly, the browser sends RAW MediaPipe output — each hand's
// 21 (x, y, z) dots plus its "Left"/"Right" label — and Python builds the
// features with the same code used in training (ml/scripts/common.py).
//
// Vite forwards /ml/* to the Python server on :5002 (see vite.config.js).
// If that server isn't running, everything here fails quietly and the app
// keeps working with letters, taught signs, and motion signs as before.
// ---------------------------------------------------------------------------

// Turn one MediaPipe result into a compact frame:
//   { hands: [{handedness, landmarks}], aspect }
// aspect = camera width / height, so the model can measure movement in equal
// x/y units (MediaPipe x and y are fractions of width and height).
export function toRawFrame(result, aspect = 4 / 3) {
  const hands = [];
  const lms = result?.landmarks || [];
  const handed = result?.handedness || result?.handednesses || [];
  for (let i = 0; i < lms.length && i < 2; i++) {
    hands.push({
      handedness: handed[i]?.[0]?.categoryName || "Right",
      landmarks: lms[i].map((p) => [p.x, p.y, p.z ?? 0]),
    });
  }
  return { hands, aspect };
}

// How much the hands moved between two raw frames (mean dot displacement in
// screen units). Unlike the normalized fingerprint, this DOES see the hand
// travelling across the frame — many word signs are mostly travel.
export function rawMotion(frame, prev) {
  if (!frame?.hands.length || !prev?.hands.length) return 0;
  let total = 0;
  let count = 0;
  for (const h of frame.hands) {
    const p = prev.hands.find((q) => q.handedness === h.handedness);
    if (!p) continue;
    for (let i = 0; i < h.landmarks.length; i++) {
      const a = h.landmarks[i];
      const b = p.landmarks[i];
      total += Math.hypot(a[0] - b[0], a[1] - b[1]);
      count++;
    }
  }
  return count ? total / count : 0;
}

export async function checkWordModel() {
  try {
    const res = await fetch("/ml/health");
    if (!res.ok) return null;
    const data = await res.json();
    return data.ok ? data : null; // { words, labels, model }
  } catch {
    return null;
  }
}

// frames: array of toRawFrame() results. Returns [{ word, prob }, ...] or null.
export async function predictWord(frames, topk = 5) {
  try {
    const res = await fetch("/ml/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames, topk }),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return data.guesses || [];
  } catch {
    return null;
  }
}
