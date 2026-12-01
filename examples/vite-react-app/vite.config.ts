import { defineConfig } from "vite";
import miresPlugin from "vite-plugin-mires";

export default defineConfig({
  plugins: [
    miresPlugin({
      crateDir: ".",
      reactRefresh: "auto",
    }),
  ],
});
