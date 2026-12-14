import { useCallback, useEffect, useRef, useState } from "react";

export interface CameraDevice {
  deviceId: string;
  label: string;
}

function describeError(err: unknown): string {
  const name = (err as DOMException)?.name;
  switch (name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission was denied. Click the camera icon in the address bar, allow access, then press Start Camera again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No matching camera was found. Plug in a webcam or choose another camera.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is in use by another app or tab. Close it and try again.";
    default:
      return `Could not start the camera${name ? ` (${name})` : ""}.`;
  }
}

export function useCamera(videoRef: React.RefObject<HTMLVideoElement>) {
  const streamRef = useRef<MediaStream | null>(null);
  const [active, setActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [deviceId, setDeviceId] = useState<string>("");

  const supported =
    typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
  const secure = typeof window !== "undefined" && window.isSecureContext;

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const all = await navigator.mediaDevices.enumerateDevices();
    setDevices(
      all
        .filter((d) => d.kind === "videoinput")
        .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Camera ${i + 1}` })),
    );
  }, []);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setActive(false);
  }, [videoRef]);

  const start = useCallback(
    async (id?: string) => {
      setError(null);
      if (!secure) {
        setError("Camera access needs HTTPS or http://localhost. Open the app via https:// or localhost.");
        return false;
      }
      if (!supported) {
        setError("This browser does not support camera access (getUserMedia).");
        return false;
      }
      streamRef.current?.getTracks().forEach((t) => t.stop());
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            ...(id ? { deviceId: { exact: id } } : { facingMode: "user" }),
          },
        });
        streamRef.current = stream;
        const video = videoRef.current;
        if (!video) throw new Error("video element missing");
        video.srcObject = stream;
        video.muted = true;
        video.playsInline = true;
        await video.play();
        const active = stream.getVideoTracks()[0]?.getSettings().deviceId;
        if (active) setDeviceId(active);
        await refreshDevices(); // labels are only available after permission is granted
        setActive(true);
        return true;
      } catch (err) {
        setError(describeError(err));
        setActive(false);
        return false;
      }
    },
    [refreshDevices, secure, supported, videoRef],
  );

  const switchTo = useCallback(
    async (id: string) => {
      setDeviceId(id);
      if (active) await start(id);
    },
    [active, start],
  );

  useEffect(() => {
    const md = navigator.mediaDevices;
    md?.addEventListener?.("devicechange", refreshDevices);
    return () => md?.removeEventListener?.("devicechange", refreshDevices);
  }, [refreshDevices]);

  useEffect(() => stop, [stop]);

  return { active, error, devices, deviceId, supported, secure, start, stop, switchTo };
}
