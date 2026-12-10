import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The API is reached through /api so the browser never talks to the backend origin directly
// (no CORS in dev; the production nginx container applies the same rewrite).
// LMF_API_TARGET: another API for a preview (e.g. an isolated one on another port); default = the local API.
export default defineConfig(({ mode }) => {
  const target = loadEnv(mode, ".", "LMF_").LMF_API_TARGET ?? "http://localhost:8000";
  return {
    plugins: [react(), tailwindcss()],
    server: {
      port: 5173,
      proxy: {
        "/api": { target, rewrite: (p) => p.replace(/^\/api/, "") },
      },
    },
  };
});
