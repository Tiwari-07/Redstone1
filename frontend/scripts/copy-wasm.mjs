// Copies the MediaPipe WASM runtime from node_modules into public/ so it is served
// from your own origin (no CDN dependency, always version-matched to the npm package).
import { cpSync, mkdirSync, existsSync } from "node:fs";

const src = "node_modules/@mediapipe/tasks-vision/wasm";
const dest = "public/mediapipe/wasm";
if (!existsSync(src)) {
  console.error("Run `npm install` first (tasks-vision not found).");
  process.exit(1);
}
mkdirSync(dest, { recursive: true });
cpSync(src, dest, { recursive: true });
console.log("MediaPipe WASM copied to", dest);
