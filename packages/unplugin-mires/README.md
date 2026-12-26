# `unplugin-mires`

Zero-dependency JavaScript bundler adapters for compiling Rust crates directly to native ES modules with [Mires](../../README.md) (`cargo mires build --message-format=json`).

All adapters share a single core (`unplugin-mires/core`) using only Node built-ins (`node:child_process`, `node:fs`, `node:path`) and provide:

- **Virtual module resolution**: `import { ... } from "virtual:mires"` and code-split chunks `import { ... } from "virtual:mires/<chunk>"`.
- **Zero-config TypeScript declarations**: auto-generates `src/mires-env.d.ts` (configurable via `dtsShim`) pointing at emitted `.d.mts` files.
- **External npm imports & crate-local assets**: leaves bare npm specifiers (`react`, `@mui/material`, ...) to your bundler while safely resolving relative assets copied inside `out_dir`.
- **Rust source maps & watch tracking**: composes `.mjs.map` files and registers every Rust source file in `dep_files` with your bundler's watcher.

## Bundler Adapters

### Vite (`unplugin-mires/vite`)

Includes automatic React Fast Refresh HMR (`reactRefresh: "auto"`).

```ts
import { defineConfig } from "vite";
import mires from "unplugin-mires/vite";

export default defineConfig({
  plugins: [mires({ crateDir: "." })],
});
```

### Next.js (`unplugin-mires/next`)

Use `withMires` for Webpack and Turbopack. Next loads its config again at `next start`. Skip the plugin in that phase so the production server can run without Cargo or dev dependencies.

```js
// next.config.mjs
import { PHASE_DEVELOPMENT_SERVER, PHASE_PRODUCTION_BUILD } from "next/constants.js";

export default async function nextConfig(phase) {
  const config = { reactStrictMode: true };
  // Next.js also validates the dev config during Turbopack production startup.
  const dev = phase === PHASE_DEVELOPMENT_SERVER && process.env.NODE_ENV !== "production";
  if (!dev && phase !== PHASE_PRODUCTION_BUILD) return config;

  const { withMires } = await import("unplugin-mires/next");
  return withMires(config, { crateDir: "./rust" });
}
```

Import the Rust exports from `virtual:mires`. If you set up Turbopack aliases manually, call `getMiresTurbopackAliases` inside the same phase guard. It runs the compiler synchronously.

### Webpack 5 (`unplugin-mires/webpack`)

```js
import miresWebpackPlugin from "unplugin-mires/webpack";

export default {
  plugins: [miresWebpackPlugin({ crateDir: "./rust" })],
};
```

### esbuild (`unplugin-mires/esbuild`)

```js
import * as esbuild from "esbuild";
import miresEsbuildPlugin from "unplugin-mires/esbuild";

await esbuild.build({
  entryPoints: ["src/index.ts"],
  bundle: true,
  format: "esm",
  outfile: "dist/bundle.mjs",
  sourcemap: true,
  plugins: [miresEsbuildPlugin({ crateDir: "." })],
});
```

### Rollup (`unplugin-mires/rollup`)

```js
import miresRollupPlugin from "unplugin-mires/rollup";

export default {
  input: "src/index.js",
  output: { file: "dist/bundle.mjs", format: "esm", sourcemap: true },
  plugins: [miresRollupPlugin({ crateDir: "." })],
};
```

### Bun (`unplugin-mires/bun`)

Works in both `Bun.build` and `Bun.plugin` runtime preloading:

```ts
import miresBunPlugin from "unplugin-mires/bun";

await Bun.build({
  entrypoints: ["src/index.ts"],
  outdir: "dist",
  plugins: [miresBunPlugin({ crateDir: "." })],
});
```

## Sibling Directories, pnpm Monorepos & `@mires/cli`

- **Sibling / monorepo crates**: Pointing `crateDir` outside the JS app root (for example `crateDir: "../rust"` or `crateDir: "../../crates/ui"`) works out of the box across all adapters, including strict `pnpm` workspaces. `unplugin-mires` automatically re-anchors bare npm imports emitted from out-of-root Rust output back to your JS project root (and honors `[package.metadata.mires].js-dir`), while `unplugin-mires/next` stages out-of-root Turbopack outputs inside the project root automatically. Pass `outDir` to override where compiled artifacts are written.
- **Automatic `@mires/cli` discovery**: When `cargoMiresBin` is not explicitly set, `unplugin-mires` checks for a local `node_modules/.bin/cargo-mires` (installed via `npm i -D @mires/cli`) before falling back to `cargo-mires` on `PATH`.

## Testing

```bash
node --test packages/unplugin-mires/test.mjs
```
