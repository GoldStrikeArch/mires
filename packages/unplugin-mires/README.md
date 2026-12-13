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

Wraps Next.js Webpack builds (sharing one Mires build session across client/server builds) and also provides `getMiresTurbopackAliases` for Next.js 15+ Turbopack:

```js
// next.config.mjs
import { withMires } from "unplugin-mires/next";

export default withMires(
  { reactStrictMode: true },
  { crateDir: "./rust" }
);
```

```js
// Turbopack alias helper (next.config.mjs)
import { getMiresTurbopackAliases } from "unplugin-mires/next";

export default {
  turbopack: {
    resolveAlias: getMiresTurbopackAliases({ crateDir: "./rust" }),
  },
};
```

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

## Testing

```bash
node --test packages/unplugin-mires/test.mjs
```
