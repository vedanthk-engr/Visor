import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built bundle is committed (visor/app/frontend/dist) so the app runs without Node.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 3000 },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/robot": "http://127.0.0.1:8765",
      "/results": "http://127.0.0.1:8765",
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
});
