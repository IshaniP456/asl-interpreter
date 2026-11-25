// ---------------------------------------------------------------------------
// Hand-math.
//
// MediaPipe hands us 21 dots per hand, each with x/y/z (0..1 across the frame).
// But raw dots are useless for comparing signs, because the SAME sign looks
// different if your hand is bigger, or closer to the camera, or in the corner.
//
// So we "normalize" every hand into a standard form:
//   1. Slide the whole hand so the WRIST sits at (0,0,0).      -> kills position
//   2. Shrink/grow it so the biggest finger-spread is length 1. -> kills size
//
// After that, the same sign always produces nearly the same 63 numbers
// (21 dots x 3 coords), no matter where/how big your hand was. Those 63
// numbers are the "fingerprint" of a sign.
// ---------------------------------------------------------------------------

export function normalizeLandmarks(landmarks) {
  if (!landmarks || landmarks.length !== 21) return null;

  const wrist = landmarks[0];

  // 1. Move hand so the wrist is the origin.
  const shifted = landmarks.map((p) => ({
    x: p.x - wrist.x,
    y: p.y - wrist.y,
    z: (p.z ?? 0) - (wrist.z ?? 0),
  }));

  // 2. Find the farthest dot from the wrist = the hand's "size".
  let maxDist = 0;
  for (const p of shifted) {
    const d = Math.hypot(p.x, p.y, p.z);
    if (d > maxDist) maxDist = d;
  }
  if (maxDist === 0) maxDist = 1e-6; // avoid divide-by-zero

  // 3. Flatten into a single list of 63 numbers, scaled by hand size.
  const vec = [];
  for (const p of shifted) {
    vec.push(p.x / maxDist, p.y / maxDist, p.z / maxDist);
  }
  return vec; // length 63
}
