import type { useSpeech } from "../hooks/useSpeech";

type Speech = ReturnType<typeof useSpeech>;

export default function SpeechPanel({ speech }: { speech: Speech }) {
  if (!speech.supported) {
    return (
      <p className="rounded-lg bg-amber-500/10 p-3 text-sm text-amber-300">
        Text-to-speech is not supported in this browser. Try Chrome, Edge, Safari or Firefox.
      </p>
    );
  }
  const indian = speech.voices.filter((v) => v.priority);
  const others = speech.voices.filter((v) => !v.priority);
  return (
    <div className="space-y-3">
      <label className="block text-sm">
        <span className="mb-1 block text-slate-400">Voice</span>
        <select
          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2"
          value={speech.voiceUri}
          onChange={(e) => speech.setVoiceUri(e.target.value)}
          disabled={!speech.voices.length}
        >
          {!speech.voices.length && <option>Loading voices…</option>}
          {indian.length > 0 && (
            <optgroup label="Indian English / Hindi">
              {indian.map((v) => (
                <option key={v.uri} value={v.uri}>{v.name} ({v.lang})</option>
              ))}
            </optgroup>
          )}
          {others.length > 0 && (
            <optgroup label="Other voices">
              {others.map((v) => (
                <option key={v.uri} value={v.uri}>{v.name} ({v.lang})</option>
              ))}
            </optgroup>
          )}
        </select>
        {speech.voices.length > 0 && !speech.hasIndian && (
          <span className="mt-1 block text-xs text-slate-500">
            No en-IN / hi-IN voice found. Install one in your OS speech settings (e.g. Windows: Settings → Time &amp; language → Speech).
          </span>
        )}
      </label>

      <div className="grid grid-cols-2 gap-3 text-sm">
        <label>
          <span className="mb-1 flex justify-between text-slate-400">Rate <b className="text-slate-200">{speech.rate.toFixed(1)}</b></span>
          <input type="range" min={0.5} max={2} step={0.1} value={speech.rate}
            onChange={(e) => speech.setRate(+e.target.value)} className="w-full accent-cyan-400" />
        </label>
        <label>
          <span className="mb-1 flex justify-between text-slate-400">Pitch <b className="text-slate-200">{speech.pitch.toFixed(1)}</b></span>
          <input type="range" min={0.5} max={2} step={0.1} value={speech.pitch}
            onChange={(e) => speech.setPitch(+e.target.value)} className="w-full accent-cyan-400" />
        </label>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-sm">
        <button onClick={speech.toggleMute}
          className={`rounded-lg px-3 py-1.5 ${speech.muted ? "bg-rose-600" : "bg-slate-700 hover:bg-slate-600"}`}>
          {speech.muted ? "🔇 Unmute" : "🔈 Mute"}
        </button>
        <button onClick={speech.stop} className="rounded-lg bg-slate-700 px-3 py-1.5 hover:bg-slate-600">
          ⏹ Stop
        </button>
        <label className="ml-auto flex cursor-pointer items-center gap-2">
          <input type="checkbox" checked={speech.autoSpeak} onChange={(e) => speech.setAutoSpeak(e.target.checked)}
            className="h-4 w-4 accent-cyan-400" />
          Auto-speak each sign
        </label>
      </div>
    </div>
  );
}
