#!/usr/bin/env node
import { spawn } from "node:child_process";
import os from "node:os";

import { resolveBinaryPath } from "../index.mjs";

let binaryPath;
try {
  binaryPath = resolveBinaryPath();
} catch (err) {
  const msg = err instanceof Error ? err.message : String(err);
  process.stderr.write(`error: ${msg}\n`);
  process.exit(1);
}

const child = spawn(binaryPath, process.argv.slice(2), {
  stdio: "inherit",
});

const forwardSignal = (signal) => {
  if (!child.killed) {
    try {
      child.kill(signal);
    } catch {
      // child already exited
    }
  }
};

const onSigterm = () => forwardSignal("SIGTERM");
const onSighup = () => forwardSignal("SIGHUP");
const onSigint = () => {
  // Interactive terminals send SIGINT to the foreground process group directly; only forward
  // explicitly when stdin is not a TTY so Ctrl-C is not delivered twice.
  if (!process.stdin.isTTY) {
    forwardSignal("SIGINT");
  }
};

process.on("SIGTERM", onSigterm);
process.on("SIGHUP", onSighup);
process.on("SIGINT", onSigint);

const cleanupSignalHandlers = () => {
  process.off("SIGTERM", onSigterm);
  process.off("SIGHUP", onSighup);
  process.off("SIGINT", onSigint);
};

child.on("error", (err) => {
  cleanupSignalHandlers();
  const msg = err instanceof Error ? err.message : String(err);
  process.stderr.write(`error: failed to execute \`${binaryPath}\`: ${msg}\n`);
  process.exit(1);
});

child.on("exit", (code, signal) => {
  cleanupSignalHandlers();
  if (signal) {
    try {
      process.kill(process.pid, signal);
      return;
    } catch {
      const sigNum = os.constants?.signals?.[signal] ?? 0;
      process.exit(sigNum > 0 ? 128 + sigNum : 1);
    }
  }
  process.exit(code ?? 1);
});
