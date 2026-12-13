import { defineConfig } from "vite";
import { miresVitePlugin } from "unplugin-mires/vite";

export default defineConfig({
  plugins: [
    miresVitePlugin({
      crateDir: ".",
      reactRefresh: "auto",
    }),
  ],
});
