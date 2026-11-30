// ---------------------------------------------------------------------------
// The LEFT panel: your webcam + Google's MediaPipe hand tracker.
//
// Each video frame we:
//   1. Ask MediaPipe "where are the hands?" -> it returns 21 dots per hand.
//   2. Draw those dots + the skeleton on top of the video (the cool overlay).
//   3. Normalize the first hand into 63 numbers and hand them UP to App via
//      the onVector() callback, which decides what to do with them.
//   4. Also hand App the RAW dots of up to two hands + their Left/Right
//      labels via onFrame(), for the trained word model (lib/wordModel.js).
//
// The camera can be turned OFF — this fully releases the webcam (the little
// camera light goes dark) and stops any translation.
// ---------------------------------------------------------------------------

import { useEffect, useRef, useState } from "react";
import { HandLandmarker, DrawingUtils } from "@mediapipe/tasks-vision";
import { createHandLandmarker } from "../lib/handModel.js";
import { normalizeLandmarks } from "../lib/landmarks.js";
import { toRawFrame } from "../lib/wordModel.js";

export default function CameraPanel({ onVector, onFrame }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const landmarkerRef = useRef(null);
  const rafRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);
  const onVectorRef = useRef(onVector);
  onVectorRef.current = onVector; // always call the freshest callback
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;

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

      // Raw two-hand frame for the word model (sent before onVector so App
      // can pair this frame with the fingerprint that follows).
      const aspect = video.videoWidth && video.videoHeight
        ? video.videoWidth / video.videoHeight : 4 / 3;
      onFrameRef.current?.(toRawFrame(result, aspect));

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
        // Two hands: many word signs use both. Letters still read the first hand.
        const landmarker = await createHandLandmarker({ numHands: 2 });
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
      onFrameRef.current?.({ hands: [] });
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
