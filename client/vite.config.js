import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server runs the website on :5173.
// The "proxy" line means: any request the website makes to /api/... gets
// quietly forwarded to the backend on :3001. So the frontend never has to
// care what port the backend lives on — it just says "/api/signs".
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:3001",
      // Trained word model (ml/scripts/api.py). /ml/predict -> :5002/predict
      "/ml": {
        target: "http://localhost:5002",
        rewrite: (path) => path.replace(/^\/ml/, ""),
      },
    },
  },
});
