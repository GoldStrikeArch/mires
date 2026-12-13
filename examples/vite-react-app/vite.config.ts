import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import miresPlugin from "vite-plugin-mires";

export default defineConfig({
  plugins: [
    react(),
    miresPlugin({
      crateDir: ".",
      reactRefresh: "auto",
    }),
  ],
});
