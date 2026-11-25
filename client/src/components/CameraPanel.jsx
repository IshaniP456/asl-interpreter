// ---------------------------------------------------------------------------
// The LEFT panel: your webcam + Google's MediaPipe hand tracker.
//
// Each video frame we:
//   1. Ask MediaPipe "where are the hands?" -> it returns 21 dots per hand.
//   2. Draw those dots + the skeleton on top of the video (the cool overlay).
//   3. Normalize the first hand into 63 numbers and hand them UP to App via
//      the onVector() callback, which decides what to do with them.
//
// The camera can be turned OFF — this fully releases the webcam (the little
// camera light goes dark) and stops any translation.
// ---------------------------------------------------------------------------

import { useEffect, useRef, useState } from "react";
import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "@mediapipe/tasks-vision";
import { normalizeLandmarks } from "../lib/landmarks.js";

// Where MediaPipe downloads its brain (wasm + the hand model) from.
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export default function CameraPanel({ onVector }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const landmarkerRef = useRef(null);
  const rafRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);
  const onVectorRef = useRef(onVector);
  onVectorRef.current = onVector; // always call the freshest callback

  const [ready, setReady] = useState(false); // hand model finished loading?
  const [cameraOn, setCameraOn] = useState(true);
  const [status, setStatus] = useState("Loading hand model…");

  // The per-frame detection loop (hoisted; used by the camera effect below).
  function loop() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker) return;

    if (canvas.width !== video.videoWidth && video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    // Only run detection on a genuinely new frame.
    if (video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      const result = landmarker.detectForVideo(video, performance.now());

      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const drawer = new DrawingUtils(ctx);

      if (result.landmarks && result.landmarks.length > 0) {
        for (const hand of result.landmarks) {
          drawer.drawConnectors(hand, HandLandmarker.HAND_CONNECTIONS, {
            color: "#22d3ee",
            lineWidth: 3,
          });
          drawer.drawLandmarks(hand, { color: "#f472b6", radius: 4 });
        }
        onVectorRef.current?.(normalizeLandmarks(result.landmarks[0]));
      } else {
        onVectorRef.current?.(null); // no hand in view
      }
    }

    rafRef.current = requestAnimationFrame(loop);
  }

  // 1. Load the hand model once, on mount.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_URL);
        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 1,
        });
        if (cancelled) return;
        landmarkerRef.current = landmarker;
        setReady(true);
      } catch (err) {
        console.error(err);
        setStatus("⚠️ " + (err?.message || "Could not load hand model"));
      }
    })();
    return () => {
      cancelled = true;
      landmarkerRef.current?.close?.();
    };
  }, []);

  // 2. Start / stop the webcam whenever the toggle flips (once model is ready).
  useEffect(() => {
    if (!ready || !cameraOn) return;
    let cancelled = false;

    (async () => {
      try {
        setStatus("Requesting camera…");
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480 },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const video = videoRef.current;
        video.srcObject = stream;
        await video.play();
        setStatus("");
        loop();
      } catch (err) {
        console.error(err);
        setStatus("⚠️ " + (err?.message || "Could not start camera"));
      }
    })();

    // Cleanup = "turn the camera off": stop the loop, release the webcam,
    // wipe the overlay, and tell App there's no hand anymore.
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      const stream = videoRef.current?.srcObject;
      stream?.getTracks().forEach((t) => t.stop());
      if (videoRef.current) videoRef.current.srcObject = null;
      const canvas = canvasRef.current;
      if (canvas) canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
      lastVideoTimeRef.current = -1;
      onVectorRef.current?.(null);
    };
  }, [ready, cameraOn]);

  return (
    <div className="panel camera-panel">
      <div className="panel-head">
        <h2>👋 Signer</h2>
        <button
          className={cameraOn ? "" : "primary"}
          onClick={() => setCameraOn((v) => !v)}
          disabled={!ready}
        >
          {cameraOn ? "⏸ Turn camera off" : "▶ Turn camera on"}
        </button>
      </div>
      <div className="video-wrap">
        {/* Both video + overlay are mirrored so it feels like a mirror. */}
        <video ref={videoRef} playsInline muted />
        <canvas ref={canvasRef} />
        {!cameraOn && <div className="status-overlay">📷 Camera off</div>}
        {cameraOn && status && <div className="status-overlay">{status}</div>}
      </div>
      <p className="hint">
        Hold a hand shape steady for about a second to "type" it.
      </p>
    </div>
  );
}
