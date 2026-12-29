import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { miresVitePlugin } from "unplugin-mires/vite";

export default defineConfig({
  plugins: [
    react(),
    miresVitePlugin({
      crateDir: ".",
      reactRefresh: "auto",
      debounceMs: 50,
      ...(process.env.CARGO_MIRES_BIN ? { cargoMiresBin: process.env.CARGO_MIRES_BIN } : {}),
      ...(process.env.MIRES_ROOT ? { miresRoot: process.env.MIRES_ROOT } : {}),
      ...(process.env.MIRES_E2E_TARGET_DIR ? { targetDir: process.env.MIRES_E2E_TARGET_DIR } : {}),
    }),
  ],
});
