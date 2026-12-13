import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { miresVitePlugin } from "unplugin-mires/vite";

export default defineConfig({
  plugins: [
    react(),
    miresVitePlugin({
      crateDir: ".",
      reactRefresh: "auto",
    }),
  ],
});
