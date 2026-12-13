#!/usr/bin/env bash
# End-to-end JS bundler & Rust source-map verification for `packages/unplugin-mires`.
#
# Default (zero-network, CI-safe):
#   1. Compiles a real Rust crate with entry exports, a code-split chunk (`chunk = "math"`),
#      and an intentional Rust panic helper (`trigger_boom`).
#   2. Bundles with real Rollup (`node_modules/rollup`) via `unplugin-mires/rollup`, executes the
#      output, checks composed source maps for `src/lib.rs`, and verifies `node --enable-source-maps`
#      stack traces map the panic frame back to `src/lib.rs`.
#   3. Bundles & preloads with real Bun (`Bun.build` + `Bun.plugin`) via `unplugin-mires/bun`
#      when `bun` is installed.
#   4. Typechecks the auto-generated `src/mires-env.d.ts` (entry + `/math` chunk) with strict `tsc`.
#
# Optional: pass `--live-bundlers <dir-with-node_modules>` containing real `esbuild`, `webpack`,
# and/or `vite` to also run real end-to-end builds through `unplugin-mires/esbuild`,
# `unplugin-mires/webpack`, `unplugin-mires/next`, and `unplugin-mires/vite`.

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
tsc_bin="$root/node_modules/.bin/tsc"
live_bundlers_dir=""

while [ $# -gt 0 ]; do
	case "$1" in
		--live-bundlers)
			shift
			live_bundlers_dir="${1:?missing directory after --live-bundlers}"
			shift
			;;
		*)
			echo "usage: $0 [--live-bundlers <dir-with-node_modules>]" >&2
			exit 2
			;;
	esac
done

if [ ! -x "$cargo_mires" ]; then
	echo "bundler-e2e.sh: missing $cargo_mires (run bash scripts/build.sh --locked)" >&2
	exit 1
fi

if [ ! -x "$tsc_bin" ]; then
	echo "bundler-e2e.sh: missing $tsc_bin (run npm ci --ignore-scripts)" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

crate_dir="$tmp/crate"
target_dir="$tmp/target"
mkdir -p "$crate_dir/src" "$target_dir"

cat >"$crate_dir/Cargo.toml" <<EOF
[workspace]

[package]
name = "bundler-probe"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
dts = true
source-map = true
discover-chunks = "on"
EOF
cp "$root/Cargo.lock" "$crate_dir/Cargo.lock"

cat >"$crate_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_export]
pub fn greet(name: &str) -> String {
    format!("Bundled hello, {name}!")
}

#[js_export(name = "triggerBoom")]
pub fn trigger_boom(reason: &str) -> u32 {
    if reason.is_empty() {
        return 0;
    }
    panic!("mires-source-map-probe: {reason}");
}

#[js_export(chunk = "math")]
pub fn cube(n: i32) -> i32 {
    n * n * n
}
EOF

cat >"$crate_dir/src/entry.ts" <<'EOF'
import { greet, triggerBoom } from "virtual:mires";
import { cube } from "virtual:mires/math";

export const greeting: string = greet("Mires");
export const cubed: number = cube(4);

export function captureBoomStack(): string {
  try {
    triggerBoom("stack-check");
    return "no-throw";
  } catch (err) {
    return err instanceof Error ? (err.stack ?? String(err)) : String(err);
  }
}
EOF

cat >"$crate_dir/tsconfig.json" <<'EOF'
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "strict": true,
    "noEmit": true,
    "skipLibCheck": false
  },
  "include": ["src"]
}
EOF

echo "==> [bundler-e2e] 1. Real Rollup + Rust source map stack-trace verification"
CRATE_DIR="$crate_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
	node --enable-source-maps --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.MIRES_ROOT;
const crateDir = process.env.CRATE_DIR;
const { rollup } = await import(
  pathToFileURL(path.join(root, "node_modules", "rollup", "dist", "es", "rollup.js")).href
);
const { miresRollupPlugin } = await import(
  pathToFileURL(path.join(root, "packages", "unplugin-mires", "rollup.mjs")).href
);

// Write a plain JS wrapper so Rollup bundles without needing a TS loader plugin.
const jsEntry = path.join(crateDir, "src", "entry.mjs");
fs.writeFileSync(
  jsEntry,
  [
    'import { greet, triggerBoom } from "virtual:mires";',
    'import { cube } from "virtual:mires/math";',
    'export const greeting = greet("Rollup");',
    "export const cubed = cube(4);",
    "export function captureBoomStack() {",
    "  try {",
    '    triggerBoom("rollup-stack");',
    '    return "no-throw";',
    "  } catch (err) {",
    "    return err instanceof Error ? (err.stack ?? String(err)) : String(err);",
    "  }",
    "}",
    "",
  ].join("\n"),
  "utf8"
);

const bundle = await rollup({
  input: jsEntry,
  plugins: [
    miresRollupPlugin({
      crateDir,
      projectRoot: crateDir,
      targetDir: process.env.TARGET_DIR,
      cargoMiresBin: process.env.CARGO_MIRES,
      miresRoot: root,
      profile: "dev",
      discoverChunks: "on",
    }),
  ],
});

const outFile = path.join(crateDir, "dist-rollup", "bundle.mjs");
const { output } = await bundle.write({
  file: outFile,
  format: "esm",
  sourcemap: true,
});
await bundle.close();

assert.ok(output[0].map, "expected Rollup to emit composed source map");
assert.ok(
  output[0].map.sources.some((s) => s.endsWith("src/lib.rs") || s.endsWith("lib.rs")),
  `expected composed Rollup source map to contain src/lib.rs, got: ${JSON.stringify(output[0].map.sources)}`
);

const mod = await import(pathToFileURL(outFile).href);
assert.equal(mod.greeting, "Bundled hello, Rollup!");
assert.equal(mod.cubed, 64);
const stack = mod.captureBoomStack();
assert.match(stack, /lib\.rs:\d+/, `expected Node --enable-source-maps stack to map back to lib.rs:\n${stack}`);
console.log("BUNDLER_ROLLUP_AND_SOURCEMAP_OK");
EOF

echo "==> [bundler-e2e] 2. Strict tsc check on auto-generated src/mires-env.d.ts (entry + chunk)"
test -f "$crate_dir/src/mires-env.d.ts"
"$tsc_bin" -p "$crate_dir/tsconfig.json"
echo "BUNDLER_DTS_SHIM_STRICT_TSC_OK"

if command -v bun >/dev/null 2>&1; then
	echo "==> [bundler-e2e] 3. Real Bun.build + Bun.plugin against real Rust crate"
	CRATE_DIR="$crate_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
		bun -e '
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.MIRES_ROOT;
const crateDir = process.env.CRATE_DIR;
const { miresBunPlugin } = await import(
  pathToFileURL(path.join(root, "packages", "unplugin-mires", "bun.mjs")).href
);

const opts = {
  crateDir,
  projectRoot: crateDir,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot: root,
  profile: "dev",
  discoverChunks: "on",
};

const res = await Bun.build({
  entrypoints: [path.join(crateDir, "src", "entry.ts")],
  outdir: path.join(crateDir, "dist-bun"),
  sourcemap: "external",
  plugins: [miresBunPlugin(opts)],
});
if (!res.success) {
  console.error("Bun.build failed:", res.logs);
  process.exit(1);
}
const built = await import(pathToFileURL(res.outputs[0].path).href);
assert.equal(built.greeting, "Bundled hello, Mires!");
assert.equal(built.cubed, 64);

Bun.plugin(miresBunPlugin(opts));
const dynEntry = await import("virtual:mires");
const dynMath = await import("virtual:mires/math");
assert.equal(dynEntry.greet("BunPlugin"), "Bundled hello, BunPlugin!");
assert.equal(dynMath.cube(5), 125);
console.log("BUNDLER_BUN_OK");
'
fi

if [ -n "$live_bundlers_dir" ]; then
	echo "==> [bundler-e2e] 4. Live real esbuild, Webpack 5 (+ Next.js wrapper), and Vite builds"
	CRATE_DIR="$crate_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" \
		MIRES_ROOT="$root" LIVE_BUNDLERS="$live_bundlers_dir" \
		node --enable-source-maps --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.MIRES_ROOT;
const crateDir = process.env.CRATE_DIR;
const liveDir = path.resolve(process.env.LIVE_BUNDLERS);
const req = createRequire(path.join(liveDir, "package.json"));

const commonOpts = {
  crateDir,
  projectRoot: crateDir,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot: root,
  profile: "dev",
  discoverChunks: "on",
};

// 4a. Real esbuild
if (fs.existsSync(path.join(liveDir, "node_modules", "esbuild"))) {
  const esbuild = req("esbuild");
  const { miresEsbuildPlugin } = await import(
    pathToFileURL(path.join(root, "packages", "unplugin-mires", "esbuild.mjs")).href
  );
  const outFile = path.join(crateDir, "dist-esbuild", "bundle.mjs");
  await esbuild.build({
    entryPoints: [path.join(crateDir, "src", "entry.ts")],
    bundle: true,
    format: "esm",
    platform: "node",
    sourcemap: true,
    outfile: outFile,
    absWorkingDir: crateDir,
    plugins: [miresEsbuildPlugin(commonOpts)],
  });
  const map = JSON.parse(fs.readFileSync(`${outFile}.map`, "utf8"));
  assert.ok(
    map.sources.some((s) => s.endsWith("src/lib.rs") || s.endsWith("lib.rs")),
    `expected esbuild source map to compose src/lib.rs, got: ${JSON.stringify(map.sources)}`
  );
  const mod = await import(pathToFileURL(outFile).href);
  assert.equal(mod.greeting, "Bundled hello, Mires!");
  assert.equal(mod.cubed, 64);
  const stack = mod.captureBoomStack();
  assert.match(stack, /lib\.rs:\d+/, `expected esbuild Node stack to map to lib.rs:\n${stack}`);
  console.log("LIVE_ESBUILD_OK");
}

// 4b. Real Webpack 5 (exercising both MiresWebpackPlugin and Next.js withMires wrapper!)
if (fs.existsSync(path.join(liveDir, "node_modules", "webpack"))) {
  const webpack = req("webpack");
  const { withMires } = await import(
    pathToFileURL(path.join(root, "packages", "unplugin-mires", "next.mjs")).href
  );

  const nextWrapped = withMires({}, commonOpts);
  const baseWpConfig = {
    mode: "development",
    context: crateDir,
    entry: path.join(crateDir, "src", "entry.mjs"),
    devtool: "source-map",
    target: "node",
    output: {
      path: path.join(crateDir, "dist-webpack"),
      filename: "bundle.mjs",
      module: true,
      library: { type: "module" },
    },
    experiments: { outputModule: true },
    plugins: [],
  };
  const wpConfig = nextWrapped.webpack(baseWpConfig, {
    dev: true,
    isServer: false,
    dir: crateDir,
  });

  await new Promise((resolve, reject) => {
    webpack(wpConfig, (err, stats) => {
      if (err) {
        reject(err);
        return;
      }
      if (stats.hasErrors()) {
        reject(new Error(stats.toString({ all: false, errors: true })));
        return;
      }
      resolve();
    });
  });

  const wpOut = path.join(crateDir, "dist-webpack", "bundle.mjs");
  const mod = await import(pathToFileURL(wpOut).href);
  assert.equal(mod.greeting, "Bundled hello, Rollup!");
  assert.equal(mod.cubed, 64);
  console.log("LIVE_WEBPACK_AND_NEXT_OK");
}

// 4c. Real Vite
if (fs.existsSync(path.join(liveDir, "node_modules", "vite"))) {
  const vite = await import(
    pathToFileURL(path.join(liveDir, "node_modules", "vite", "dist", "node", "index.js")).href
  );
  const { miresVitePlugin } = await import(
    pathToFileURL(path.join(root, "packages", "unplugin-mires", "vite.mjs")).href
  );
  await vite.build({
    root: crateDir,
    logLevel: "silent",
    build: {
      outDir: path.join(crateDir, "dist-vite"),
      sourcemap: true,
      lib: {
        entry: path.join(crateDir, "src", "entry.ts"),
        formats: ["es"],
        fileName: () => "bundle.mjs",
      },
    },
    plugins: [miresVitePlugin(commonOpts)],
  });
  const viteOut = path.join(crateDir, "dist-vite", "bundle.mjs");
  const mod = await import(pathToFileURL(viteOut).href);
  assert.equal(mod.greeting, "Bundled hello, Mires!");
  assert.equal(mod.cubed, 64);
  const stack = mod.captureBoomStack();
  assert.match(stack, /lib\.rs:\d+/, `expected Vite Node stack to map to lib.rs:\n${stack}`);
  console.log("LIVE_VITE_OK");
}
EOF
fi

echo "=== BUNDLER & SOURCE MAP E2E PASSED ==="
