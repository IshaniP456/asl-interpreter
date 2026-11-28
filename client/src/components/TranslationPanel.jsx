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
  wordModel,        // { words } when the trained word model is reachable, else null
  wordGuesses = [], // [{ word, prob }] for the last word-sized movement
  onPickWord,
  onAiCleanup,
  aiBusy,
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

      <div className="word-model">
        <div className="word-model-head">
          <span className={wordModel ? "dot on" : "dot"} />
          {wordModel
            ? `Word model: ${wordModel.words} words`
            : "Word model offline (start ml/scripts/api.py)"}
        </div>
        {wordModel && wordGuesses.length > 0 && (
          <div className="word-guesses">
            {wordGuesses.map((g) => (
              <button
                key={g.word}
                className="chip guess"
                onClick={() => onPickWord?.(g.word)}
                title="Add this word"
              >
                {g.word} <span className="pct">{Math.round(g.prob * 100)}%</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="transcript-box">
        {transcript || <span className="placeholder">Your translation will appear here…</span>}
      </div>

      <div className="controls">
        <button onClick={() => speak(transcript)} disabled={!transcript}>
          🔊 Speak
        </button>
        <button className="primary" onClick={onAiCleanup} disabled={!transcript || aiBusy}>
          {aiBusy ? "✨ Cleaning…" : "✨ AI clean up"}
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
