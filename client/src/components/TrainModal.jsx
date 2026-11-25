// ---------------------------------------------------------------------------
// The "+ Add sign" trainer popup — now with EDIT support.
//
// Add mode:  type a label, hold the shape, Record ~2s of samples -> save.
// Edit mode: click ✎ on a taught sign to either
//              • Save name   -> rename it (keeps the trained shape), or
//              • Re-record    -> replace its hand-shape samples.
//
// Names and words share the exact same mechanism — a name is just a label.
// ---------------------------------------------------------------------------

import { useRef, useState } from "react";

const SAMPLES_TO_COLLECT = 40;
const MS_BETWEEN_SAMPLES = 50; // 40 * 50ms = ~2 seconds

export default function TrainModal({
  latestVecRef,
  onSave,
  onUpdate,
  onDelete,
  onClose,
  knownLabels,
}) {
  const [label, setLabel] = useState("");
  const [editing, setEditing] = useState(null); // label being edited, or null
  const [recording, setRecording] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const intervalRef = useRef(null);

  // ---- shared recorder: collects ~2s of samples then calls onDone(samples) --
  function recordSamples(onDone) {
    setRecording(true);
    setProgress(0);
    const collected = [];
    intervalRef.current = setInterval(() => {
      const vec = latestVecRef.current;
      if (vec) collected.push([...vec]);
      setProgress(collected.length);
      if (collected.length >= SAMPLES_TO_COLLECT) {
        clearInterval(intervalRef.current);
        setRecording(false);
        setProgress(0);
        if (collected.length === 0) {
          setError("No hand was visible — keep your hand in frame and retry.");
          return;
        }
        onDone(collected);
      }
    }, MS_BETWEEN_SAMPLES);
  }

  function cancelRecording() {
    clearInterval(intervalRef.current);
    setRecording(false);
    setProgress(0);
  }

  // ---- add mode ----
  function handleRecordNew() {
    const clean = label.trim();
    if (!clean) return setError("Give it a name first (letter, word, or person’s name).");
    setError("");
    recordSamples((samples) => {
      onSave(clean, samples);
      setLabel("");
    });
  }

  // ---- edit mode ----
  function beginEdit(l) {
    setEditing(l);
    setLabel(l);
    setError("");
  }
  function cancelEdit() {
    setEditing(null);
    setLabel("");
    setError("");
  }
  function handleRenameOnly() {
    const clean = label.trim();
    if (!clean) return setError("Name can’t be empty.");
    if (clean !== editing) onUpdate(editing, { newLabel: clean });
    cancelEdit();
  }
  function handleReRecord() {
    const clean = label.trim();
    if (!clean) return setError("Name can’t be empty.");
    setError("");
    recordSamples((samples) => {
      onUpdate(editing, { newLabel: clean, samples });
      cancelEdit();
    });
  }

  const inEdit = editing !== null;

  return (
    <div className="modal-backdrop" onClick={recording ? undefined : onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>{inEdit ? `✎ Edit “${editing}”` : "➕ Teach a new sign"}</h2>
        <p className="hint">
          {inEdit
            ? "Change the name, or re-record the hand shape if the old one was shaky."
            : "Works for letters, words, or a person’s custom name-sign."}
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
        ) : inEdit ? (
          <div className="modal-actions">
            <button className="primary" onClick={handleRenameOnly}>💾 Save name</button>
            <button onClick={handleReRecord}>● Re-record shape (2s)</button>
            <button onClick={cancelEdit}>Cancel</button>
          </div>
        ) : (
          <div className="modal-actions">
            <button className="primary" onClick={handleRecordNew}>● Record (2s)</button>
            <button onClick={onClose}>Done</button>
          </div>
        )}

        {!recording && knownLabels.length > 0 && (
          <div className="known-list">
            <h3>Already taught — click ✎ to edit, × to forget</h3>
            <div className="vocab-chips">
              {knownLabels.map((l) => (
                <span key={l} className={`chip deletable ${editing === l ? "editing" : ""}`}>
                  {l}
                  <button className="edit" title={`Edit ${l}`} onClick={() => beginEdit(l)}>✎</button>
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
