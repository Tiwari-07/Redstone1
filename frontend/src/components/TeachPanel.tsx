import { useCallback, useEffect, useRef, useState } from "react";
import { addSamples, deleteLabel, getLabels, resetModel, trainModel, type LabelCounts } from "../lib/teachApi";

export type FrameListener = (vector: number[], hands: number) => void;

interface Props {
  cameraActive: boolean;
  subscribe: (fn: FrameListener) => () => void;
}

const TARGET_SAMPLES = 80;
const COUNTDOWN_SECONDS = 3;
const RECORD_TIMEOUT_MS = 25000;

type Phase = "idle" | "countdown" | "recording" | "saving";

export default function TeachPanel({ cameraActive, subscribe }: Props) {
  const [label, setLabel] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [count, setCount] = useState(0);
  const [secs, setSecs] = useState(COUNTDOWN_SECONDS);
  const [labels, setLabels] = useState<LabelCounts>({});
  const [classifier, setClassifier] = useState("");
  const [training, setTraining] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  const refresh = useCallback(async () => {
    try {
      const r = await getLabels();
      setLabels(r.labels);
      setClassifier(r.classifier);
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
  }, []);

  useEffect(() => {
    void refresh();
    return () => cancelRef.current?.();
  }, [refresh]);

  const record = () => {
    const name = label.trim();
    if (!name) return setMsg({ ok: false, text: "Type what this gesture means first (e.g. HELLO)." });
    if (!cameraActive) return setMsg({ ok: false, text: "Start the camera first." });
    setMsg(null);
    setCount(0);
    setPhase("countdown");

    let remaining = COUNTDOWN_SECONDS;
    setSecs(remaining);
    const buffer: number[][] = [];
    let unsub: (() => void) | null = null;
    let timeout: number | undefined;
    let tick: number | undefined;
    let done = false;

    const cleanup = () => {
      window.clearInterval(tick);
      window.clearTimeout(timeout);
      unsub?.();
      cancelRef.current = null;
    };

    const finish = async () => {
      if (done) return;
      done = true;
      cleanup();
      if (buffer.length < 10) {
        setPhase("idle");
        return setMsg({ ok: false, text: "Not enough hand frames captured. Keep your hand clearly in view and try again." });
      }
      setPhase("saving");
      try {
        const r = await addSamples(name, buffer);
        setLabels(r.labels);
        setMsg({ ok: true, text: `Saved ${r.added} samples for "${name}". Teach at least 2 gestures, then press Train.` });
      } catch (e) {
        setMsg({ ok: false, text: (e as Error).message });
      }
      setPhase("idle");
    };

    cancelRef.current = () => {
      done = true;
      cleanup();
      setPhase("idle");
    };

    tick = window.setInterval(() => {
      remaining -= 1;
      if (remaining > 0) return setSecs(remaining);
      window.clearInterval(tick);
      setPhase("recording");
      unsub = subscribe((vector, hands) => {
        if (hands === 0 || done) return;
        buffer.push(vector);
        setCount(buffer.length);
        if (buffer.length >= TARGET_SAMPLES) void finish();
      });
      timeout = window.setTimeout(() => void finish(), RECORD_TIMEOUT_MS);
    }, 1000);
  };

  const cancel = () => {
    cancelRef.current?.();
    setMsg(null);
  };

  const train = async () => {
    setTraining(true);
    setMsg(null);
    try {
      const r = await trainModel();
      setClassifier(r.classifier);
      setMsg({
        ok: true,
        text: `Trained on ${r.samples} samples (${r.classes.join(", ")}). Test accuracy ${(r.accuracy * 100).toFixed(0)}%. It is live now. Show your gestures!`,
      });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
    setTraining(false);
  };

  const remove = async (name: string) => {
    try {
      setLabels((await deleteLabel(name)).labels);
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
  };

  const reset = async () => {
    if (!window.confirm("Remove the trained model and go back to the built-in finger-counting? (Your recorded samples stay.)")) return;
    try {
      setClassifier((await resetModel()).classifier);
      setMsg({ ok: true, text: "Back to the built-in finger-counting classifier." });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    }
  };

  const names = Object.keys(labels);
  const busy = phase !== "idle";

  return (
    <div className="space-y-3 text-sm">
      <p className="text-slate-400">
        Type the meaning, hold the gesture in view, press <b>Record</b>, and slowly move/rotate your hand a little.
        Teach <b>at least 2</b> gestures, then press <b>Train</b>.
      </p>

      <div className="flex gap-2">
        <input
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          placeholder="Meaning, e.g. HELLO"
          maxLength={40}
          disabled={busy}
          className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2"
        />
        {phase === "idle" ? (
          <button onClick={record} className="rounded-lg bg-cyan-500 px-3 py-2 font-semibold text-slate-950 hover:bg-cyan-400">
            ● Record
          </button>
        ) : (
          <button onClick={cancel} disabled={phase === "saving"} className="rounded-lg bg-slate-700 px-3 py-2 hover:bg-slate-600">
            Cancel
          </button>
        )}
      </div>

      {phase === "countdown" && (
        <div className="rounded-lg bg-amber-500/10 p-3 text-amber-300">
          Get your hand ready… recording starts in <b>{secs}</b>
        </div>
      )}
      {phase === "recording" && (
        <div className="rounded-lg bg-rose-500/10 p-3 text-rose-300">
          <div className="mb-1">● Recording — keep the gesture in view ({count}/{TARGET_SAMPLES})</div>
          <div className="h-2 overflow-hidden rounded bg-slate-800">
            <div className="h-full bg-rose-400 transition-all" style={{ width: `${(count / TARGET_SAMPLES) * 100}%` }} />
          </div>
        </div>
      )}
      {phase === "saving" && <div className="rounded-lg bg-slate-800 p-3">Saving…</div>}

      {msg && (
        <p role="status" className={`rounded-lg p-3 ${msg.ok ? "bg-emerald-500/10 text-emerald-300" : "bg-rose-500/10 text-rose-300"}`}>
          {msg.text}
        </p>
      )}

      <div>
        <div className="mb-1 text-slate-400">Taught gestures</div>
        {names.length === 0 ? (
          <p className="text-slate-500">None yet.</p>
        ) : (
          <ul className="space-y-1">
            {names.map((n) => (
              <li key={n} className="flex items-center justify-between rounded-lg bg-slate-950 px-3 py-1.5">
                <span><b>{n}</b> <span className="text-slate-500">· {labels[n]} samples</span></span>
                <button onClick={() => remove(n)} className="text-rose-400 hover:text-rose-300" aria-label={`Delete ${n}`}>✕</button>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button onClick={train} disabled={training || busy || names.length < 2}
          className="rounded-lg bg-emerald-500 px-3 py-2 font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-40">
          {training ? "Training…" : "Train model"}
        </button>
        <button onClick={reset} className="rounded-lg bg-slate-700 px-3 py-2 hover:bg-slate-600">Use built-in</button>
        <span className="text-xs text-slate-500">Active: {classifier || "…"}</span>
      </div>
    </div>
  );
}
