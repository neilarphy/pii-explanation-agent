import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// dev: API на 8100 (uvicorn backend.api.app:app --port 8100); prod: статику отдает тот же FastAPI
export default defineConfig({
  plugins: [react()],
  // 127.0.0.1, а не localhost: на Windows localhost у Vite — только IPv6
  server: { host: "127.0.0.1", port: 5173, strictPort: true, proxy: { "/api": "http://127.0.0.1:8100" } },
});
