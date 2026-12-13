#!/usr/bin/env node
// Minimal zero-dependency WASI preview1 runner using Node's built-in `node:wasi`.
//
// Designed for use as `CARGO_TARGET_WASM32_WASIP1_RUNNER="node scripts/wasi-runner.mjs"`
// (or directly: `node scripts/wasi-runner.mjs <binary.wasm> [args...]`) to execute
// 32-bit `wasm32-wasip1` Rust test binaries and programs as a 32-bit reference oracle.

import fs from "node:fs";
import path from "node:path";
import process from "node:process";

const origEmitWarning = process.emitWarning.bind(process);
process.emitWarning = (warning, ...rest) => {
  const msg = typeof warning === "string" ? warning : warning?.message ?? "";
  const type = typeof rest[0] === "string" ? rest[0] : rest[0]?.type ?? warning?.name ?? "";
  if (type === "ExperimentalWarning" && msg.includes("WASI")) {
    return;
  }
  return origEmitWarning(warning, ...rest);
};

const { WASI } = await import("node:wasi");

function printUsage() {
  process.stderr.write(
    "Usage: node scripts/wasi-runner.mjs <module.wasm> [args...]\n",
  );
}

async function main() {
  const argv = process.argv.slice(2);
  if (argv.length === 0 || argv[0] === "-h" || argv[0] === "--help") {
    printUsage();
    process.exit(argv.length === 0 ? 2 : 0);
  }

  const wasmPath = path.resolve(argv[0]);
  if (!fs.existsSync(wasmPath)) {
    process.stderr.write(`wasi-runner: wasm file not found: ${wasmPath}\n`);
    process.exit(2);
  }

  const cwd = process.cwd();
  const env = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (typeof v === "string") {
      env[k] = v;
    }
  }

  const preopens = { ".": cwd };
  if (cwd && cwd !== ".") {
    preopens[cwd] = cwd;
  }
  if (process.env.CARGO_MANIFEST_DIR && fs.existsSync(process.env.CARGO_MANIFEST_DIR)) {
    const manifestDir = path.resolve(process.env.CARGO_MANIFEST_DIR);
    preopens[manifestDir] = manifestDir;
  }

  const wasi = new WASI({
    version: "preview1",
    args: [wasmPath, ...argv.slice(1)],
    env,
    preopens,
    returnOnExit: true,
  });

  const wasmBytes = fs.readFileSync(wasmPath);
  const wasmModule = await WebAssembly.compile(wasmBytes);
  const instance = await WebAssembly.instantiate(
    wasmModule,
    wasi.getImportObject(),
  );

  let exitCode = 0;
  try {
    const rc = wasi.start(instance);
    exitCode = typeof rc === "number" ? rc : 0;
  } catch (err) {
    if (err instanceof WebAssembly.RuntimeError) {
      process.stderr.write(`wasi-runner: WebAssembly trap: ${err.message}\n`);
      process.exit(101);
    }
    throw err;
  }

  process.exit(exitCode);
}

main().catch((err) => {
  process.stderr.write(
    `wasi-runner: ${err instanceof Error ? err.stack ?? err.message : String(err)}\n`,
  );
  process.exit(1);
});
