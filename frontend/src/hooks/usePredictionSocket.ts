import { useCallback, useEffect, useRef, useState } from "react";
import { WS_URL } from "../lib/config";

export interface Prediction {
  label: string;
  confidence: number;
  hands_detected: number;
  stable?: boolean;
  event?: boolean;
}

export type SocketStatus = "connecting" | "open" | "closed";

/** Keeps a WebSocket to the backend open (with backoff reconnect) while `enabled`. */
export function usePredictionSocket(enabled: boolean, onEvent: (p: Prediction) => void) {
  const wsRef = useRef<WebSocket | null>(null);
  const onEventRef = useRef(onEvent);
  onEventRef.current = onEvent;
  const [status, setStatus] = useState<SocketStatus>("closed");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [serverError, setServerError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) {
      setStatus("closed");
      return;
    }
    let stopped = false;
    let retry = 0;
    let timer: number | undefined;

    const connect = () => {
      if (stopped) return;
      setStatus("connecting");
      let ws: WebSocket;
      try {
        ws = new WebSocket(WS_URL);
      } catch {
        setServerError(`Invalid WebSocket URL: ${WS_URL}`);
        setStatus("closed");
        return;
      }
      wsRef.current = ws;
      ws.onopen = () => {
        retry = 0;
        setServerError(null);
        setStatus("open");
      };
      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.error) {
            setServerError(String(data.error));
            return;
          }
          const p = data as Prediction;
          setPrediction(p);
          onEventRef.current(p);
        } catch {
          /* ignore malformed frame */
        }
      };
      ws.onclose = () => {
        wsRef.current = null;
        setStatus("closed");
        if (stopped) return;
        const delay = Math.min(1000 * 2 ** retry++, 8000);
        timer = window.setTimeout(connect, delay);
      };
      ws.onerror = () => ws.close();
    };
    connect();

    return () => {
      stopped = true;
      window.clearTimeout(timer);
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [enabled]);

  const send = useCallback((vector: number[]) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount < 64 * 1024) {
      ws.send(JSON.stringify(vector));
    }
  }, []);

  const reset = useCallback(() => setPrediction(null), []);

  return { status, prediction, serverError, send, reset };
}
