import { API_URL } from "./config";

export interface LabelCounts {
  [label: string]: number;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/teach${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new Error("Cannot reach the backend. Is the ISL Backend window running?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = (data as { detail?: unknown }).detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`);
  }
  return data as T;
}

export const getLabels = () => call<{ labels: LabelCounts; classifier: string }>("/labels");

export const addSamples = (label: string, samples: number[][]) =>
  call<{ added: number; labels: LabelCounts }>("/samples", {
    method: "POST",
    body: JSON.stringify({ label, samples }),
  });

export const deleteLabel = (label: string) =>
  call<{ labels: LabelCounts }>(`/labels/${encodeURIComponent(label)}`, { method: "DELETE" });

export const trainModel = () =>
  call<{ accuracy: number; classes: string[]; samples: number; classifier: string }>("/train", { method: "POST" });

export const resetModel = () => call<{ classifier: string }>("/reset", { method: "POST" });
