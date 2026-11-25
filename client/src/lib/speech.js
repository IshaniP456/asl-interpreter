// ---------------------------------------------------------------------------
// Text-to-speech, using the browser's built-in voice (free, no API key).
// Your browser already knows how to talk — we just hand it words.
// ---------------------------------------------------------------------------

export function speak(text) {
  if (!text || !("speechSynthesis" in window)) return;
  // Cancel anything mid-sentence so letters/words don't pile up.
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1.0;
  utterance.pitch = 1.0;
  window.speechSynthesis.speak(utterance);
}

export function speechSupported() {
  return "speechSynthesis" in window;
}
