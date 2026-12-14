import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface VoiceOption {
  uri: string;
  name: string;
  lang: string;
  priority: boolean; // en-IN / hi-IN
}

const PRIORITY_LANGS = ["en-in", "hi-in"];
const norm = (l: string) => l.toLowerCase().replace("_", "-");

/**
 * Web Speech API wrapper.
 *  - Voices load asynchronously in Chrome/Edge/Safari: we listen to `voiceschanged`
 *    AND poll briefly, because Firefox/Safari sometimes never fire the event.
 *  - Browsers only allow speech after a user gesture: `prime()` must be called from a
 *    click handler (we call it from Start Camera / Speak buttons).
 *  - Chrome silently stops long utterances and can stay "paused", so we cancel()
 *    before every speak().
 */
export function useSpeech() {
  const supported = typeof window !== "undefined" && "speechSynthesis" in window;
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [voiceUri, setVoiceUri] = useState("");
  const [rate, setRate] = useState(1);
  const [pitch, setPitch] = useState(1);
  const [muted, setMuted] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const mapRef = useRef(new Map<string, SpeechSynthesisVoice>());
  const primedRef = useRef(false);

  const load = useCallback(() => {
    if (!supported) return;
    const list = window.speechSynthesis.getVoices();
    if (!list.length) return;
    const map = new Map<string, SpeechSynthesisVoice>();
    list.forEach((v) => map.set(v.voiceURI, v));
    mapRef.current = map;
    const opts = list
      .map<VoiceOption>((v) => ({
        uri: v.voiceURI,
        name: v.name,
        lang: v.lang,
        priority: PRIORITY_LANGS.includes(norm(v.lang)),
      }))
      .sort((a, b) => Number(b.priority) - Number(a.priority) || a.lang.localeCompare(b.lang) || a.name.localeCompare(b.name));
    setVoices(opts);
    setVoiceUri((cur) => {
      if (cur && map.has(cur)) return cur;
      return (opts.find((o) => norm(o.lang) === "en-in") ?? opts.find((o) => norm(o.lang).startsWith("en")) ?? opts[0]).uri;
    });
  }, [supported]);

  useEffect(() => {
    if (!supported) return;
    load();
    window.speechSynthesis.addEventListener?.("voiceschanged", load);
    let tries = 0;
    const poll = window.setInterval(() => {
      load();
      if (mapRef.current.size || ++tries > 20) window.clearInterval(poll);
    }, 250);
    return () => {
      window.speechSynthesis.removeEventListener?.("voiceschanged", load);
      window.clearInterval(poll);
      window.speechSynthesis.cancel();
    };
  }, [supported, load]);

  /** Call from a user gesture to unlock speech on Safari/iOS and strict autoplay policies. */
  const prime = useCallback(() => {
    if (!supported || primedRef.current) return;
    primedRef.current = true;
    const u = new SpeechSynthesisUtterance(" ");
    u.volume = 0;
    window.speechSynthesis.speak(u);
  }, [supported]);

  const stop = useCallback(() => {
    if (!supported) return;
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }, [supported]);

  const speak = useCallback(
    (text: string, opts?: { force?: boolean }) => {
      const clean = text.trim();
      if (!supported || !clean || (muted && !opts?.force)) return;
      const synth = window.speechSynthesis;
      synth.cancel();
      if (synth.paused) synth.resume();
      const u = new SpeechSynthesisUtterance(clean);
      const voice = mapRef.current.get(voiceUri);
      if (voice) {
        u.voice = voice;
        u.lang = voice.lang;
      }
      u.rate = rate;
      u.pitch = pitch;
      u.onstart = () => setSpeaking(true);
      u.onend = () => setSpeaking(false);
      u.onerror = () => setSpeaking(false);
      synth.speak(u);
    },
    [supported, muted, voiceUri, rate, pitch],
  );

  const toggleMute = useCallback(() => {
    setMuted((m) => {
      if (!m) stop();
      return !m;
    });
  }, [stop]);

  const hasIndian = useMemo(() => voices.some((v) => v.priority), [voices]);

  return {
    supported, voices, voiceUri, setVoiceUri, rate, setRate, pitch, setPitch,
    muted, toggleMute, autoSpeak, setAutoSpeak, speaking, speak, stop, prime, hasIndian,
  };
}
