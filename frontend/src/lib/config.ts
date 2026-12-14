const wsDefault = "ws://localhost:8000/ws/predict";
const apiDefault = "http://localhost:8000";

export const WS_URL: string = import.meta.env.VITE_WS_URL || wsDefault;
export const API_URL: string = (import.meta.env.VITE_API_URL || apiDefault).replace(/\/$/, "");

// WASM runtime is copied from node_modules into /public/mediapipe by scripts/copy-wasm.mjs
// and served from your own origin.
export const WASM_URL = `${import.meta.env.BASE_URL}mediapipe/wasm`;

// Hand landmark model (~7 MB, fetched once and cached by the browser). Override with
// VITE_HAND_MODEL_URL to self-host: put hand_landmarker.task in /public and set it to /hand_landmarker.task
export const HAND_MODEL_URL: string =
  import.meta.env.VITE_HAND_MODEL_URL ||
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
