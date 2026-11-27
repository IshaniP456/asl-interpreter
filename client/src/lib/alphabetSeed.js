// ---------------------------------------------------------------------------
// Pre-trained A-Z alphabet.
//
// public/alphabet-seed.json holds hand "fingerprints" (the same 63 numbers
// lib/landmarks.js makes) for every letter, extracted from ASL-HG — 36,000
// photos of 10 different people (CC-BY-4.0). It is built by
// ml/scripts/build_alphabet.py.
//
// Loading it into the KNN means the app recognises letters the moment it
// opens, with no teaching step. Signs the user teaches still work as before,
// and a letter the user has taught themselves REPLACES the built-in version,
// so anyone can re-record a letter to match their own hand.
// ---------------------------------------------------------------------------

export async function loadAlphabetSeed() {
  try {
    const res = await fetch("/alphabet-seed.json");
    if (!res.ok) return [];
    const data = await res.json();
    return Array.isArray(data.signs) ? data.signs : [];
  } catch {
    return []; // no seed file -> app works exactly as before
  }
}

// Add every built-in letter the user hasn't taught their own version of.
export async function addAlphabetSeed(classifier, taughtLabels) {
  const taught = new Set(taughtLabels);
  const seed = await loadAlphabetSeed();
  for (const s of seed) {
    if (!taught.has(s.label)) classifier.addMany(s.label, s.samples);
  }
  return seed.length;
}
