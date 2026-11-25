// ---------------------------------------------------------------------------
// The "+ Add sign" trainer popup.
//
// This is the magic behind custom NAMES and custom words. You:
//   1. Type a label ("Ishani", "hello", "A"...).
//   2. Hold the hand shape and hit Record.
//   3. We grab ~40 fingerprints over ~2 seconds (lots of samples = sturdier
//      recognition, since your hand wobbles a little).
//   4. We save them to the bouncer's guest list + the backend.
//
// Names and ordinary words use the exact SAME mechanism — to the app, a name
// is just another label you taught it.
// ---------------------------------------------------------------------------

import { useRef, useState } from "react";

const SAMPLES_TO_COLLECT = 40;
const MS_BETWEEN_SAMPLES = 50; // 40 * 50ms = ~2 seconds

export default function TrainModal({ latestVecRef, onSave, onClose, knownLabels, onDelete }) {
  const [label, setLabel] = useState("");
  const [recording, setRecording] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const intervalRef = useRef(null);

  function startRecording() {
    const clean = label.trim();
    if (!clean) {
      setError("Give it a name first (e.g. a letter, or a person’s name).");
      return;
    }
    setError("");
    setRecording(true);
    setProgress(0);
    const collected = [];

    intervalRef.current = setInterval(() => {
      const vec = latestVecRef.current;
      if (vec) collected.push([...vec]); // snapshot the current hand

      setProgress(collected.length);

      if (collected.length >= SAMPLES_TO_COLLECT) {
        clearInterval(intervalRef.current);
        setRecording(false);
        if (collected.length === 0) {
          setError("No hand was visible — try again with your hand in frame.");
          return;
        }
        onSave(clean, collected);
        setLabel("");
        setProgress(0);
      }
    }, MS_BETWEEN_SAMPLES);
  }

  function cancelRecording() {
    clearInterval(intervalRef.current);
    setRecording(false);
    setProgress(0);
  }

  return (
    <div className="modal-backdrop" onClick={recording ? undefined : onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>➕ Teach a new sign</h2>
        <p className="hint">
          Works for letters, words, or a person’s custom name-sign. Type the
          label, hold the hand shape, then record.
        </p>

        <input
          type="text"
          placeholder="Label (e.g. A, hello, Ishani)"
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          disabled={recording}
        />

        {error && <p className="error">{error}</p>}

        {recording ? (
          <>
            <div className="record-progress">
              <div
                className="record-fill"
                style={{ width: `${(progress / SAMPLES_TO_COLLECT) * 100}%` }}
              />
            </div>
            <p className="hint">Hold the shape steady… {progress}/{SAMPLES_TO_COLLECT}</p>
            <button className="danger" onClick={cancelRecording}>Cancel</button>
          </>
        ) : (
          <div className="modal-actions">
            <button className="primary" onClick={startRecording}>● Record (2s)</button>
            <button onClick={onClose}>Done</button>
          </div>
        )}

        {knownLabels.length > 0 && (
          <div className="known-list">
            <h3>Already taught</h3>
            <div className="vocab-chips">
              {knownLabels.map((l) => (
                <span key={l} className="chip deletable">
                  {l}
                  <button title={`Forget ${l}`} onClick={() => onDelete(l)}>×</button>
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
