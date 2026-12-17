interface ImportMetaEnv {
  /** Where the API is, if not the page's own origin (see src/api/client.ts). */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
