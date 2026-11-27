// ---------------------------------------------------------------------------
// Pre-trained A-Z alphabet.
//
// public/alphabet-seed.json holds hand "fingerprints" (the same 63 numbers
// lib/landmarks.js makes) for every letter, extracted from ASL-HG — 36,000
// photos of 10 different people (CC-BY-4.0). It is built by
// ml/scripts/build_alphabet.py.
//
// Loading it into the KNN means the app recognises letters the moment it
// opens, with no teaching step. If a letter has also been taught by hand
// (e.g. "a" in server/signs.json), the built-in samples are MERGED into that
// label (case-insensitive), so there is one "a", not "a" and "A". Tested on
// two people neither set had seen: taught letters alone 25%, built-in 81%,
// merged 83% — the KNN simply uses whichever samples are nearest your hand.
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

// Add the built-in letters, merging into any taught label with the same
// letter (keeping the taught label's spelling, e.g. lowercase "a").
export async function addAlphabetSeed(classifier, taughtLabels) {
  const taughtByKey = new Map(taughtLabels.map((l) => [l.toLowerCase(), l]));
  const seed = await loadAlphabetSeed();
  for (const s of seed) {
    const label = taughtByKey.get(s.label.toLowerCase()) ?? s.label;
    classifier.addMany(label, s.samples);
  }
  return seed.length;
}
