import { useCallback, useRef, useState } from "react";
import SpeechPanel from "./components/SpeechPanel";
import TeachPanel, { type FrameListener } from "./components/TeachPanel";
import { useCamera } from "./hooks/useCamera";
import { useHandTracker } from "./hooks/useHandTracker";
import { usePredictionSocket, type Prediction } from "./hooks/usePredictionSocket";
import { useSpeech } from "./hooks/useSpeech";
import { API_URL, WS_URL } from "./lib/config";
import { appendSign, copyText } from "./lib/text";

const STATUS_STYLE = {
  open: "bg-emerald-500",
  connecting: "bg-amber-400 animate-pulse",
  closed: "bg-rose-500",
} as const;

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [text, setText] = useState("");
  const [autoAdd, setAutoAdd] = useState(true);
  const [copied, setCopied] = useState(false);

  const speech = useSpeech();
  const camera = useCamera(videoRef);

  const addSign = useCallback(
    (label: string) => {
      if (!label) return;
      setText((t) => appendSign(t, label));
      if (speech.autoSpeak) speech.speak(label);
    },
    [speech],
  );

  // Latest-value refs so socket callbacks never use stale state.
  const autoAddRef = useRef(autoAdd);
  autoAddRef.current = autoAdd;
  const addSignRef = useRef(addSign);
  addSignRef.current = addSign;

  const onPrediction = useCallback((p: Prediction) => {
    if (p.event && autoAddRef.current) addSignRef.current(p.label);
  }, []);

  const socket = usePredictionSocket(camera.active, onPrediction);

  // Lets the Teach panel listen to the same landmark frames that go to the backend.
  const listenersRef = useRef(new Set<FrameListener>());
  const subscribe = useCallback((fn: FrameListener) => {
    listenersRef.current.add(fn);
    return () => {
      listenersRef.current.delete(fn);
    };
  }, []);
  const tracker = useHandTracker({
    videoRef,
    canvasRef,
    running: camera.active,
    onFrame: (vector, handCount) => {
      socket.send(vector);
      listenersRef.current.forEach((fn) => fn(vector, handCount));
    },
  });

  const handleStart = async () => {
    speech.prime(); // inside a click: unlocks speech on strict browsers
    await camera.start(camera.deviceId || undefined);
  };

  const handleCopy = async () => {
    if (await copyText(text)) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    }
  };

  const handleSpeak = () => {
    speech.prime();
    speech.speak(text);
  };

  const label = socket.prediction?.label ?? "";
  const confidence = socket.prediction?.confidence ?? 0;
  const hands = camera.active ? tracker.hands : 0;
  const error = camera.error || tracker.error;

  return (
    <div className="mx-auto max-w-6xl p-4 sm:p-6">
      <header className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold">ISL Live Recognition</h1>
          <p className="text-sm text-slate-400">Indian Sign Language &amp; hand tracking with speech output</p>
        </div>
        <div className="flex items-center gap-2 text-sm text-slate-300" title={WS_URL}>
          <span className={`h-3 w-3 rounded-full ${STATUS_STYLE[socket.status]}`} />
          Backend: {socket.status === "open" ? "connected" : socket.status === "connecting" ? "connecting…" : "offline"}
        </div>
      </header>

      {!camera.secure && (
        <p className="mb-4 rounded-lg bg-rose-500/10 p-3 text-sm text-rose-300">
          Camera access requires HTTPS or <code>localhost</code>. Open this app at <code>http://localhost:5173</code> or a
          deployed <code>https://</code> URL.
        </p>
      )}
      {error && <p role="alert" className="mb-4 rounded-lg bg-rose-500/10 p-3 text-sm text-rose-300">{error}</p>}
      {socket.serverError && (
        <p className="mb-4 rounded-lg bg-amber-500/10 p-3 text-sm text-amber-300">Server: {socket.serverError}</p>
      )}

      <div className="grid gap-4 lg:grid-cols-[1.6fr_1fr]">
        {/* Camera */}
        <section className="space-y-3">
          <div className="relative aspect-video overflow-hidden rounded-2xl border border-slate-800 bg-black">
            <video ref={videoRef} className="absolute inset-0 h-full w-full -scale-x-100 object-contain" playsInline muted />
            <canvas ref={canvasRef} className="absolute inset-0 h-full w-full -scale-x-100 object-contain" />
            {!camera.active && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-slate-400">
                <span className="text-5xl">🖐️</span>
                <span>Camera is off</span>
              </div>
            )}
            {camera.active && tracker.status === "loading" && (
              <div className="absolute left-3 top-3 rounded bg-black/70 px-2 py-1 text-xs">Loading hand-tracking model…</div>
            )}
            {camera.active && (
              <div className="absolute bottom-3 left-3 right-3 flex items-end justify-between">
                <div className="rounded-xl bg-black/70 px-4 py-2">
                  <div className="text-xs uppercase tracking-wide text-slate-400">Detected</div>
                  <div className="text-4xl font-bold text-cyan-300">{hands > 0 && label ? label : "—"}</div>
                </div>
                <div className="rounded-xl bg-black/70 px-3 py-2 text-right text-sm">
                  <div>{hands} hand{hands === 1 ? "" : "s"}</div>
                  <div className="text-slate-300">{(confidence * 100).toFixed(0)}% conf.</div>
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {!camera.active ? (
              <button onClick={handleStart} disabled={!camera.supported}
                className="rounded-lg bg-cyan-500 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-40">
                Start Camera
              </button>
            ) : (
              <button onClick={camera.stop} className="rounded-lg bg-rose-600 px-4 py-2 font-semibold hover:bg-rose-500">
                Stop Camera
              </button>
            )}
            {camera.devices.length > 1 && (
              <select
                aria-label="Select camera"
                value={camera.deviceId}
                onChange={(e) => camera.switchTo(e.target.value)}
                className="max-w-[16rem] rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm"
              >
                {camera.devices.map((d) => (
                  <option key={d.deviceId} value={d.deviceId}>{d.label}</option>
                ))}
              </select>
            )}
            <label className="ml-auto flex cursor-pointer items-center gap-2 text-sm">
              <input type="checkbox" checked={autoAdd} onChange={(e) => setAutoAdd(e.target.checked)}
                className="h-4 w-4 accent-cyan-400" />
              Auto-add held signs
            </label>
          </div>
          <p className="text-xs text-slate-500">
            Backend: <code>{API_URL}</code>. Without a trained model the server uses a simple finger-counting fallback
            (numbers 0–10 and a few gestures). Train your own model for real ISL signs.
          </p>
        </section>

        {/* Sentence + speech */}
        <section className="space-y-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-2 font-semibold">Sentence</h2>
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={5}
              placeholder="Detected signs appear here. You can also type or edit."
              className="w-full resize-y rounded-lg border border-slate-700 bg-slate-950 p-3 text-lg"
            />
            <div className="mt-2 grid grid-cols-3 gap-2 text-sm">
              <button onClick={() => addSign(label)} disabled={!label || hands === 0}
                className="rounded-lg bg-slate-700 px-2 py-2 hover:bg-slate-600 disabled:opacity-40">＋ Add Sign</button>
              <button onClick={() => setText((t) => t + " ")} className="rounded-lg bg-slate-700 px-2 py-2 hover:bg-slate-600">␣ Space</button>
              <button onClick={() => setText((t) => t.slice(0, -1))} className="rounded-lg bg-slate-700 px-2 py-2 hover:bg-slate-600">⌫ Backspace</button>
              <button onClick={() => { setText(""); speech.stop(); }} className="rounded-lg bg-slate-700 px-2 py-2 hover:bg-slate-600">Clear</button>
              <button onClick={handleCopy} className="rounded-lg bg-slate-700 px-2 py-2 hover:bg-slate-600">{copied ? "✓ Copied" : "Copy"}</button>
              <button onClick={handleSpeak} disabled={!text.trim() || !speech.supported || speech.muted}
                className="rounded-lg bg-cyan-500 px-2 py-2 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-40">
                {speech.speaking ? "🔊 Speaking…" : "🔊 Speak Aloud"}
              </button>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-3 font-semibold">Speech</h2>
            <SpeechPanel speech={speech} />
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-3 font-semibold">Teach a gesture</h2>
            <TeachPanel cameraActive={camera.active} subscribe={subscribe} />
          </div>
        </section>
      </div>
    </div>
  );
}
