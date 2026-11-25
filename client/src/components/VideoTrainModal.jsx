// ---------------------------------------------------------------------------
// "Train from a video clip" popup.
//
// You pick a short video that shows ONE sign, give it a label, and hit Extract.
// We scrub through the clip frame-by-frame, run each frame through the same
// Google hand tracker, and collect a landmark "fingerprint" wherever a hand is
// visible. Those become training samples — exactly like recording live, just
// sourced from a file instead of your webcam.
//
// HONEST LIMITATION: this captures hand POSES, not MOTION. So it's great for
// the alphabet / static signs, and weak for signs defined by movement.
// ---------------------------------------------------------------------------

import { useEffect, useRef, useState } from "react";
import { HandLandmarker, DrawingUtils } from "@mediapipe/tasks-vision";
import { createHandLandmarker } from "../lib/handModel.js";
import { normalizeLandmarks } from "../lib/landmarks.js";

const STEP_SECONDS = 0.1; // sample 10 frames per second of video

// Wait for the video to finish seeking to a given time.
function seekTo(video, t) {
  return new Promise((resolve) => {
    const onSeeked = () => {
      video.removeEventListener("seeked", onSeeked);
      resolve();
    };
    video.addEventListener("seeked", onSeeked);
    video.currentTime = Math.min(t, Math.max(0, video.duration - 0.001));
  });
}

export default function VideoTrainModal({ onSave, onClose, knownLabels }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const landmarkerRef = useRef(null);

  const [modelReady, setModelReady] = useState(false);
  const [fileChosen, setFileChosen] = useState(false);
  const [label, setLabel] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [found, setFound] = useState(0);
  const [done, setDone] = useState(null);
  const [error, setError] = useState("");

  // Load a dedicated hand tracker for this modal.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const lm = await createHandLandmarker({ numHands: 1 });
        if (cancelled) return;
        landmarkerRef.current = lm;
        setModelReady(true);
      } catch (err) {
        setError("⚠️ " + (err?.message || "Could not load hand model"));
      }
    })();
    return () => {
      cancelled = true;
      landmarkerRef.current?.close?.();
    };
  }, []);

  function handleFile(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError("");
    setDone(null);
    setFound(0);
    setProgress(0);
    const url = URL.createObjectURL(file);
    const video = videoRef.current;
    video.src = url;
    video.onloadeddata = () => setFileChosen(true);
    // Pre-fill the label with the file name (minus extension) as a convenience.
    if (!label) setLabel(file.name.replace(/\.[^.]+$/, ""));
  }

  async function extract() {
    const clean = label.trim();
    const video = videoRef.current;
    const landmarker = landmarkerRef.current;
    if (!clean) return setError("Give the sign a label first.");
    if (!video?.duration || !isFinite(video.duration)) return setError("Load a video first.");

    setBusy(true);
    setError("");
    setDone(null);

    const canvas = canvasRef.current;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    const drawer = new DrawingUtils(ctx);

    const samples = [];
    const totalSteps = Math.max(1, Math.floor(video.duration / STEP_SECONDS));
    let step = 0;

    for (let t = 0; t < video.duration; t += STEP_SECONDS) {
      await seekTo(video, t);
      const result = landmarker.detectForVideo(video, Math.round(t * 1000) + 1);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (result.landmarks && result.landmarks.length > 0) {
        drawer.drawConnectors(result.landmarks[0], HandLandmarker.HAND_CONNECTIONS, {
          color: "#22d3ee",
          lineWidth: 3,
        });
        drawer.drawLandmarks(result.landmarks[0], { color: "#f472b6", radius: 3 });
        const vec = normalizeLandmarks(result.landmarks[0]);
        if (vec) samples.push(vec);
      }

      step++;
      setProgress(Math.min(100, Math.round((step / totalSteps) * 100)));
      setFound(samples.length);
    }

    setBusy(false);
    if (samples.length === 0) {
      setError("No hand was detected in that clip. Try a clearer video where the hand is large and well-lit.");
      return;
    }
    await onSave(clean, samples);
    setDone(samples.length);
  }

  return (
    <div className="modal-backdrop" onClick={busy ? undefined : onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>🎞 Train from a video clip</h2>
        <p className="hint">
          Pick a short clip showing <strong>one</strong> sign. Best for the
          alphabet &amp; still hand shapes — motion signs won’t fully transfer.
        </p>

        <input type="file" accept="video/*" onChange={handleFile} disabled={busy} />

        <div className="video-wrap small">
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
          {!fileChosen && <div className="status-overlay">No clip loaded</div>}
        </div>

        <input
          type="text"
          placeholder="Label (e.g. A, hello, Ishani)"
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          disabled={busy}
        />

        {error && <p className="error">{error}</p>}
        {done !== null && (
          <p className="success">✓ Trained “{label}” from {done} frames with a hand.</p>
        )}

        {busy && (
          <>
            <div className="record-progress">
              <div className="record-fill" style={{ width: `${progress}%` }} />
            </div>
            <p className="hint">Scanning… {progress}% — {found} usable frames so far</p>
          </>
        )}

        <div className="modal-actions">
          <button
            className="primary"
            onClick={extract}
            disabled={busy || !modelReady || !fileChosen}
          >
            {modelReady ? "⤓ Extract & train" : "Loading model…"}
          </button>
          <button onClick={onClose} disabled={busy}>Done</button>
        </div>

        {knownLabels.length > 0 && (
          <div className="known-list">
            <h3>Knows {knownLabels.length} signs</h3>
            <div className="vocab-chips">
              {knownLabels.map((l) => <span key={l} className="chip">{l}</span>)}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
