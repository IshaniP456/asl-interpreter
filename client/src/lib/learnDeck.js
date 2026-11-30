// ---------------------------------------------------------------------------
// Practice decks for Learn mode.
//
// Only signs the app recognizes RELIABLY go in a deck, otherwise a learner who
// signs correctly gets told "try again", which is worse than no feedback.
//   - Letters: the ones the built-in alphabet gets right 90-100% of the time on
//     people it never saw (see ml/models/alphabet_report.md / README Results).
//     Hard letters (R, N, S, T, K, F, Z, I, J, M) are left out on purpose.
//   - Words: the most reliable words for the trained model (docs/DEMO.md),
//     limited to words the running model actually knows.
//   - My signs: whatever the user has taught the app.
// ---------------------------------------------------------------------------

export const LETTER_HINTS = {
  A: "Fist, thumb resting against the side of your index finger.",
  B: "Flat hand, fingers together pointing up, thumb folded across the palm.",
  C: "Curve your fingers and thumb into a C shape.",
  D: "Index finger up; other fingertips touch the thumb, making a circle.",
  E: "Fingertips curled down to rest on the thumb, tucked across the palm.",
  G: "Index finger and thumb point sideways, parallel; other fingers closed.",
  H: "Index and middle fingers together, pointing sideways.",
  L: "Thumb and index finger make an L; other fingers closed.",
  O: "All fingertips touch the thumb, making an O.",
  P: "Like K, but pointing down: index forward, middle finger down, thumb between.",
  Q: "Like G, but pointing down: index finger and thumb toward the floor.",
  U: "Index and middle fingers up and together.",
  V: "Index and middle fingers up and apart (a peace sign).",
  W: "Index, middle and ring fingers up and spread.",
  X: "Index finger raised and hooked; other fingers closed.",
  Y: "Thumb and pinky out; other fingers closed.",
};

export const RELIABLE_LETTERS = Object.keys(LETTER_HINTS);

export const RELIABLE_WORDS = [
  "help", "who", "yes", "no", "dog", "apple", "candy", "basketball",
  "bowling", "accident", "pull", "laugh", "cousin", "but", "fish",
];

// A public ASL video dictionary page for a word (opened in a new tab).
export function signVideoUrl(word) {
  return `https://www.signasl.org/sign/${encodeURIComponent(word.toLowerCase())}`;
}

export const SESSION_LENGTH = 10;

function shuffle(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// Build one practice session: [{ label, kind, hint, videoUrl }].
// kind decides which recognizer judges the attempt.
export function buildSession(deck, { modelLabels = [], mySigns = [] } = {}) {
  let items = [];
  if (deck === "letters") {
    items = RELIABLE_LETTERS.map((l) => ({ label: l, kind: "letters", hint: LETTER_HINTS[l] }));
  } else if (deck === "words") {
    const known = new Set(modelLabels);
    items = RELIABLE_WORDS.filter((w) => known.has(w)).map((w) => ({
      label: w, kind: "words", hint: "Sign it clearly, then drop your hands.",
      videoUrl: signVideoUrl(w),
    }));
  } else if (deck === "mysigns") {
    items = mySigns.map((l) => ({
      label: l, kind: "mysigns", hint: "Sign it the way you taught it.",
    }));
  }
  const picked = shuffle(items);
  // Short decks repeat signs so a session is always SESSION_LENGTH long.
  const session = [];
  while (picked.length && session.length < SESSION_LENGTH) {
    session.push(...picked.slice(0, SESSION_LENGTH - session.length));
  }
  return session;
}

// Judge one attempt against the target.
//   perfect: recognizer's top answer is the target
//   close:   target is in the top 3 suggestions (words only)
//   wrong:   anything else
export function judgeAttempt(target, label, guesses) {
  const same = (a, b) => String(a || "").toLowerCase() === String(b || "").toLowerCase();
  if (same(label, target.label)) return "perfect";
  if (Array.isArray(guesses) && guesses.slice(0, 3).some((g) => same(g.word, target.label))) {
    return "close";
  }
  return "wrong";
}

// Best score per deck, remembered in this browser (optional; never required).
export function loadBest(deck) {
  try {
    return Number(localStorage.getItem(`learn-best-${deck}`)) || 0;
  } catch {
    return 0;
  }
}

export function saveBest(deck, score) {
  try {
    if (score > loadBest(deck)) localStorage.setItem(`learn-best-${deck}`, String(score));
  } catch {
    /* storage unavailable: fine */
  }
}
