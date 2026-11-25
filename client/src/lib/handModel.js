// ---------------------------------------------------------------------------
// Shared setup for Google's MediaPipe hand tracker, so both the live camera
// AND the video-file trainer can spin up their own copy of the same brain.
// (The browser caches the downloaded model, so making a second one is cheap.)
// ---------------------------------------------------------------------------

import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

export const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
export const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export async function createHandLandmarker({ numHands = 1 } = {}) {
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands,
  });
}
