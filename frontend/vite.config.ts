import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Port 3000 : celui de la consigne (séance 5) et des origines CORS autorisées par l'API.
export default defineConfig({
  plugins: [react()],
  server: { port: 3000, strictPort: true },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
