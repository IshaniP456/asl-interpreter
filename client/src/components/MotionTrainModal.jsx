// ---------------------------------------------------------------------------
// "Add motion sign" popup.
//
// Unlike the static trainer (which grabs a cloud of still poses), this records
// an ORDERED flipbook: it samples the live hand fingerprint every ~40ms while
// you perform the whole movement, then saves that sequence under a label.
//
// Record the same motion a few times for sturdier recognition.
// ---------------------------------------------------------------------------

import { useRef, useState } from "react";

const SAMPLE_MS = 40;      // ~25 frames/second
const MIN_FRAMES = 6;      // shorter than this isn't really a motion
const MAX_MS = 4000;       // auto-stop after 4s so it can't run forever

export default function MotionTrainModal({
  latestVecRef,
  onSave,
  onDelete,
  onClose,
  knownLabels,
}) {
  const [label, setLabel] = useState("");
  const [recording, setRecording] = useState(false);
  const [frameCount, setFrameCount] = useState(0);
  const [error, setError] = useState("");
  const [savedMsg, setSavedMsg] = useState("");
  const intervalRef = useRef(null);
  const bufferRef = useRef([]);
  const startedRef = useRef(0);

  function start() {
    const clean = label.trim();
    if (!clean) return setError("Name the motion sign first.");
    setError("");
    setSavedMsg("");
    bufferRef.current = [];
    setFrameCount(0);
    setRecording(true);
    startedRef.current = Date.now();

    intervalRef.current = setInterval(() => {
      const v = latestVecRef.current;
      if (v) bufferRef.current.push([...v]); // snapshot this page of the flipbook
      setFrameCount(bufferRef.current.length);
      if (Date.now() - startedRef.current > MAX_MS) finish();
    }, SAMPLE_MS);
  }

  function finish() {
    clearInterval(intervalRef.current);
    setRecording(false);
    const seq = bufferRef.current;
    if (seq.length < MIN_FRAMES) {
      setError("Too short / no hand seen — keep your hand in frame and perform the whole motion.");
      return;
    }
    onSave(label.trim(), [seq]); // one recording = one example sequence
    setSavedMsg(`✓ Saved “${label.trim()}” (${seq.length} frames). Record again to add another example.`);
    setFrameCount(0);
  }

  function cancel() {
    clearInterval(intervalRef.current);
    setRecording(false);
    setFrameCount(0);
  }

  return (
    <div className="modal-backdrop" onClick={recording ? undefined : onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>🌀 Add a motion sign</h2>
        <p className="hint">
          For signs that <strong>move</strong> (hello, thank you, J, Z…). Hit
          Record, perform the whole movement, then Stop.
        </p>

        <input
          type="text"
          placeholder="Label (e.g. hello, thank you)"
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          disabled={recording}
        />

        {error && <p className="error">{error}</p>}
        {savedMsg && <p className="success">{savedMsg}</p>}

        {recording ? (
          <>
            <div className="record-progress">
              <div
                className="record-fill"
                style={{ width: `${Math.min(100, (frameCount / (MAX_MS / SAMPLE_MS)) * 100)}%` }}
              />
            </div>
            <p className="hint">Recording… {frameCount} frames — perform the motion.</p>
            <div className="modal-actions">
              <button className="primary" onClick={finish}>■ Stop &amp; save</button>
              <button className="danger" onClick={cancel}>Cancel</button>
            </div>
          </>
        ) : (
          <div className="modal-actions">
            <button className="primary" onClick={start}>● Record motion</button>
            <button onClick={onClose}>Done</button>
          </div>
        )}

        {!recording && knownLabels.length > 0 && (
          <div className="known-list">
            <h3>Motion signs — × to forget</h3>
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
