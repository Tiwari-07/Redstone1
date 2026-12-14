/// <reference types="vite/client" />
interface ImportMetaEnv {
  readonly VITE_WS_URL?: string;
  readonly VITE_API_URL?: string;
  readonly VITE_HAND_MODEL_URL?: string;
}
interface ImportMeta {
  readonly env: ImportMetaEnv;
}
