# `vite-plugin-mires`

Thin, zero-dependency Vite plugin for compiling Rust crates to native JavaScript ESM with [Mires](../../README.md) (`cargo mires build --message-format=json`).

## Features

- **Zero runtime dependencies** — uses only `node:child_process`, `node:fs`, and `node:path`.
- **Virtual module resolution** — imports `virtual:mires` (entry module) and `virtual:mires/<chunk>` (auto-discovered islands / code-split chunks).
- **External npm imports** — bare module imports emitted by Rust `#[js(module = "solid-js", ...)]` / `#[js(module = "react", ...)]` are listed in `external_imports` and passed straight through to Vite's normal `node_modules` resolver.
- **Crate-local JS assets** — resolves relative `./...` / `../...` helper modules copied by `cargo-mires` into `out_dir` (while blocking traversal outside `out_dir`) and watches their source paths in `dep_files` for live rebuilds.
- **React Fast Refresh HMR** — automatically enables React Fast Refresh in Vite `serve` mode when `react/jsx-runtime` or `react/jsx-dev-runtime` is detected (`reactRefresh: "auto"`), injects the Fast Refresh preamble idempotently via `transformIndexHtml`, registers exported PascalCase components and `window.__miresRefreshRegister` without shifting source-map line numbers, and sends targeted `js-update` HMR payloads instead of full page reloads.
- **Zero-config TypeScript declarations** — automatically writes `src/mires-env.d.ts` (configurable via `dtsShim`) declaring `virtual:mires` and `virtual:mires/<chunk>` against the emitted `.d.mts` files so TSX/TS consumers get strict autocompletion and prop checking without writing manual shims.
- **Rust source map composition** — loads adjacent `.mjs.map` files and strips trailing `//# sourceMappingURL=...` comments so Vite composes Rust line/column mappings cleanly.
- **Dev watch & live reload** — tracks every Rust source file and `Cargo.toml` reported in `dep_files`, debounces edits, rebuilds via `cargo mires build`, invalidates Vite's module graph, and triggers reload.
- **Mode-aware profiles** — defaults to `dev` in `vite` dev server and `release-speed` in `vite build` (matching `cargo mires build --release`; pass `profile: "release-size"` for smallest bundles).

## Usage

### `vite.config.ts` (SolidJS / React)

```ts
import { defineConfig } from "vite";
import solidPlugin from "vite-plugin-solid";
import miresPlugin from "vite-plugin-mires";

export default defineConfig({
  plugins: [
    solidPlugin(),
    miresPlugin({
      crateDir: "./rust-app",
      // Optional overrides:
      // package: "my-ui",
      // virtualId: "virtual:mires",
      // profile: "release-speed",
      // cfgs: ["client_hydration"],
    }),
  ],
});
```

### Importing from TypeScript / JavaScript

```ts
// Main entry module (external imports like `solid-js` or `react` are resolved by Vite)
import App, { createCounterStore } from "virtual:mires";

// Code-split chunk declared with `#[js_export(chunk = "counter")]`
import { mountCounter } from "virtual:mires/counter";
```

## Options

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `crateDir` | `string` | `process.cwd()` | Working directory for running `cargo-mires` |
| `manifestPath` | `string` | — | Path to crate or workspace `Cargo.toml` |
| `package` | `string` | — | Cargo workspace package name (`-p`) |
| `outDir` | `string` | — | Output directory (`--out-dir`) |
| `virtualId` | `string` | `"virtual:mires"` | Virtual module prefix (`<virtualId>` and `<virtualId>/<chunk>`) |
| `profile` | `"dev" \| "release" \| "release-speed" \| "release-size"` | `"dev"` in serve, `"release-speed"` in build | Mires optimization profile (matches `cargo mires build --release`; set `"release-size"` for minimum bundle size) |
| `cfgs` | `string[]` | `[]` | Extra `--cfg` specifications |
| `extraArgs` | `string[]` | `[]` | Additional CLI flags forwarded to `cargo mires build` |
| `cargoMiresBin` | `string \| string[]` | `"cargo-mires"` (fallback `["cargo", "mires"]`) | Binary or command tuple to execute |
| `emitDts` | `boolean` | `true` | Emit `.d.mts` TypeScript declarations (`--dts` / `--no-dts`) |
| `dtsShim` | `boolean \| string` | `true` | Auto-generate `src/mires-env.d.ts` (or custom path) for `virtual:mires` TypeScript types; `false` to disable |
| `sourceMap` | `boolean` | `true` | Emit and compose Rust source maps (`--source-map` / `--no-source-map`) |
| `debounceMs` | `number` | `100` | Debounce window (ms) for dev-server Rust rebuilds |
| `reactRefresh` | `"auto" \| boolean` | `"auto"` | Enable React Fast Refresh HMR in Vite `serve` mode (`"auto"` checks for `react/jsx-runtime` / `react/jsx-dev-runtime`) |
| `refreshRuntimeId` | `string` | `"/@react-refresh"` | Runtime module specifier imported by the Fast Refresh preamble and module wrapper |

## Testing

```bash
node --test packages/vite-plugin-mires/test.mjs
```
