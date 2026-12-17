import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

/**
 * Where the dev server and `vite preview` forward `/api` (HTTP and the
 * WebSocket stream): the service started by `make serve`. Set
 * OHMSIGHT_API_URL to use another one.
 */
const apiTarget = process.env.OHMSIGHT_API_URL ?? 'http://127.0.0.1:8000';
const proxy = { '/api': { target: apiTarget, ws: true } };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, strictPort: true, proxy },
  preview: { port: 4173, strictPort: true, proxy },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    // Vitest blanks CSS files; the contrast tests read tokens.css?raw.
    css: { include: [/\.css\?raw$/] },
    include: ['src/**/*.test.{ts,tsx}', 'scripts/**/*.test.ts'],
    restoreMocks: true,
    unstubGlobals: true,
  },
});
