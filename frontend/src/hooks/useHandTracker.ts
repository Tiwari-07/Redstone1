import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker, type NormalizedLandmark } from "@mediapipe/tasks-vision";
import { HAND_MODEL_URL, WASM_URL } from "../lib/config";
import { drawHands, toVector } from "../lib/landmarks";

export type TrackerStatus = "idle" | "loading" | "ready" | "error";

interface Options {
  videoRef: React.RefObject<HTMLVideoElement>;
  canvasRef: React.RefObject<HTMLCanvasElement>;
  running: boolean;
  /** Called at most `maxFps` times per second with the 126-float vector and hand count. */
  onFrame: (vector: number[], hands: number) => void;
  maxFps?: number;
}

async function createLandmarker(): Promise<HandLandmarker> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const make = (delegate: "GPU" | "CPU") =>
    HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate },
      runningMode: "VIDEO",
      numHands: 2,
    });
  try {
    return await make("GPU");
  } catch {
    return await make("CPU"); // Safari / older GPUs
  }
}

export function useHandTracker({ videoRef, canvasRef, running, onFrame, maxFps = 20 }: Options) {
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;
  const [status, setStatus] = useState<TrackerStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [hands, setHands] = useState(0);

  // Load the model lazily, once, the first time the camera starts.
  useEffect(() => {
    if (!running || landmarkerRef.current) return;
    let cancelled = false;
    setStatus("loading");
    createLandmarker()
      .then((lm) => {
        if (cancelled) return lm.close();
        landmarkerRef.current = lm;
        setStatus("ready");
      })
      .catch((e) => {
        if (cancelled) return;
        setStatus("error");
        setError(`Could not load the hand-tracking model${e instanceof Error ? ` (${e.message})` : ""}. Check your internet connection and reload.`);
      });
    return () => {
      cancelled = true;
    };
  }, [running]);

  useEffect(() => () => landmarkerRef.current?.close(), []);

  useEffect(() => {
    if (!running || status !== "ready") return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker) return;

    let raf = 0;
    let lastVideoTime = -1;
    let lastSend = 0;
    let lastTs = 0;
    let lastCount = -1;
    const interval = 1000 / maxFps;
    const ctx = canvas.getContext("2d");

    const loop = () => {
      raf = requestAnimationFrame(loop);
      if (!ctx || video.readyState < 2 || video.videoWidth === 0) return;
      if (video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;

      if (canvas.width !== video.videoWidth) canvas.width = video.videoWidth;
      if (canvas.height !== video.videoHeight) canvas.height = video.videoHeight;

      const now = performance.now();
      const ts = now <= lastTs ? lastTs + 1 : now; // timestamps must strictly increase
      lastTs = ts;

      let found: NormalizedLandmark[][] = [];
      try {
        found = landmarker.detectForVideo(video, ts).landmarks;
      } catch {
        return;
      }
      drawHands(ctx, found, canvas.width, canvas.height);
      if (found.length !== lastCount) {
        lastCount = found.length;
        setHands(found.length);
      }
      if (now - lastSend >= interval) {
        lastSend = now;
        onFrameRef.current(toVector(found), found.length);
      }
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [running, status, videoRef, canvasRef, maxFps]);

  return { status, error, hands };
}
