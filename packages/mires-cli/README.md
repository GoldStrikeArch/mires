# `@mires/cli`

Prebuilt [`cargo-mires`](https://github.com/GoldStrikeArch/mires) CLI binaries distributed via npm `optionalDependencies` with **zero `postinstall` scripts** (compatible with pnpm v10 and `npm install --ignore-scripts`).

## Install

```sh
npm install --save-dev @mires/cli
npx cargo-mires setup
```

`unplugin-mires` (and `vite-plugin-mires`) automatically discover the local `@mires/cli` binary from your project's `node_modules` before falling back to a global `cargo-mires` on `PATH`.

## Supported Prebuilt Platforms

| OS | CPU | libc | Optional Package |
| --- | --- | --- | --- |
| macOS | arm64 | — | `@mires/cli-darwin-arm64` |
| macOS | x64 | — | `@mires/cli-darwin-x64` |
| Linux | x64 | glibc | `@mires/cli-linux-x64-gnu` |
| Linux | arm64 | glibc | `@mires/cli-linux-arm64-gnu` |
| Windows | x64 | MSVC | `@mires/cli-win32-x64-msvc` |
| Windows | arm64 | MSVC | `@mires/cli-win32-arm64-msvc` |

On unsupported platforms (including Linux musl), install from source with `cargo install cargo-mires` or point `MIRES_CLI_BINARY` at a locally built `cargo-mires` executable.

## Requirements & Scope

- **Compiling Rust crates locally** still uses [`rustup`](https://rustup.rs/) and a Mires compiler toolchain installed under `MIRES_HOME` (via `npx cargo-mires setup`).
- **Consuming prebuilt npm packages** emitted with `cargo mires build --release --npm` requires neither `@mires/cli`, `rustup`, nor `MIRES_HOME`.

## Environment Overrides

- `MIRES_CLI_BINARY`: path to a `cargo-mires` executable that overrides platform package resolution.

## Testing

```sh
node --test packages/mires-cli/test.mjs
```
