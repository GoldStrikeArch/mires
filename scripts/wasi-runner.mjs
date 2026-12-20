#!/usr/bin/env node
// Minimal zero-dependency WASI preview1 runner using Node's built-in `node:wasi`.
//
// Designed for use as `CARGO_TARGET_WASM32_WASIP1_RUNNER="node scripts/wasi-runner.mjs"`
// (or directly: `node scripts/wasi-runner.mjs <binary.wasm> [args...]`) to execute
// 32-bit `wasm32-wasip1` Rust test binaries and programs as a 32-bit reference oracle.

import fs from "node:fs";
import os from "node:os";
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

function writeAll(stream, data) {
  if (!data || data.length === 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    stream.write(data, (err) => {
      if (err) reject(err);
      else resolve();
    });
  });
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

  // Node's libuv may mark piped stdout/stderr fds O_NONBLOCK on Linux; `node:wasi`'s uvwasi
  // writes directly via writev without retrying EAGAIN, causing Rust's test harness `--list`
  // output (>64 KB) to abort with `Os { code: 6, kind: WouldBlock }`. Spooling guest stdio to
  // regular temp files guarantees blocking writes and then flushes cleanly to Node's streams.
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "mires-wasi-"));
  const stdoutPath = path.join(tmpDir, "stdout");
  const stderrPath = path.join(tmpDir, "stderr");
  const stdoutFd = fs.openSync(stdoutPath, "w+");
  const stderrFd = fs.openSync(stderrPath, "w+");

  let exitCode = 0;
  let trapMessage = null;
  try {
    const wasi = new WASI({
      version: "preview1",
      args: [wasmPath, ...argv.slice(1)],
      env,
      preopens,
      stdout: stdoutFd,
      stderr: stderrFd,
      returnOnExit: true,
    });

    const wasmBytes = fs.readFileSync(wasmPath);
    const wasmModule = await WebAssembly.compile(wasmBytes);
    const instance = await WebAssembly.instantiate(
      wasmModule,
      wasi.getImportObject(),
    );

    try {
      const rc = wasi.start(instance);
      exitCode = typeof rc === "number" ? rc : 0;
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        trapMessage = `wasi-runner: WebAssembly trap: ${err.message}\n`;
        exitCode = 101;
      } else {
        throw err;
      }
    }
  } finally {
    try {
      fs.closeSync(stdoutFd);
    } catch {}
    try {
      fs.closeSync(stderrFd);
    } catch {}
    try {
      const outBuf = fs.existsSync(stdoutPath) ? fs.readFileSync(stdoutPath) : null;
      const errBuf = fs.existsSync(stderrPath) ? fs.readFileSync(stderrPath) : null;
      await writeAll(process.stdout, outBuf);
      await writeAll(process.stderr, errBuf);
      if (trapMessage) {
        await writeAll(process.stderr, trapMessage);
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  process.exit(exitCode);
}

main().catch((err) => {
  process.stderr.write(
    `wasi-runner: ${err instanceof Error ? err.stack ?? err.message : String(err)}\n`,
  );
  process.exit(1);
});
