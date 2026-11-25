// ---------------------------------------------------------------------------
// The RIGHT panel: shows the live guess + the running sentence, plus controls
// (speak, auto-speak toggle, add space, clear).
// ---------------------------------------------------------------------------

import { speak } from "../lib/speech.js";

export default function TranslationPanel({
  current,          // { label, confidence } live guess
  transcript,       // the built-up sentence string
  autoSpeak,
  setAutoSpeak,
  onSpace,
  onClear,
  onBackspace,
  knownLabels,
}) {
  const confPct = Math.round((current?.confidence || 0) * 100);

  return (
    <div className="panel translation-panel">
      <h2>📝 Translation</h2>

      <div className="live-guess">
        <span className="live-label">{current?.label || "—"}</span>
        <div className="conf-bar">
          <div className="conf-fill" style={{ width: `${confPct}%` }} />
        </div>
        <span className="conf-text">{confPct}% sure</span>
      </div>

      <div className="transcript-box">
        {transcript || <span className="placeholder">Your translation will appear here…</span>}
      </div>

      <div className="controls">
        <button onClick={() => speak(transcript)} disabled={!transcript}>
          🔊 Speak
        </button>
        <button onClick={onSpace}>␣ Space</button>
        <button onClick={onBackspace} disabled={!transcript}>⌫ Delete</button>
        <button onClick={onClear} disabled={!transcript}>🗑 Clear</button>
        <label className="toggle">
          <input
            type="checkbox"
            checked={autoSpeak}
            onChange={(e) => setAutoSpeak(e.target.checked)}
          />
          Auto-speak
        </label>
      </div>

      <div className="vocab">
        <h3>Knows {knownLabels.length} sign{knownLabels.length === 1 ? "" : "s"}</h3>
        <div className="vocab-chips">
          {knownLabels.length === 0 && (
            <span className="placeholder">Nothing yet — teach it with “+ Add sign”.</span>
          )}
          {knownLabels.map((l) => (
            <span key={l} className="chip">{l}</span>
          ))}
        </div>
      </div>
    </div>
  );
}
