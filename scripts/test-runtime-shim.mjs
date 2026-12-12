// Thin Node test helper delegating runtime shim extraction to `mires-link --emit-runtime`
// (`mires-runtime::runtime_emit`), replacing the retired JS reimplementation (`minimal-shim.mjs`).
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DEFAULT_SHIM_PATH = path.join(REPO_ROOT, "runtime", "shim.js");

function resolveJscLink() {
  const candidates = [
    process.env.MIRES_LINK_BIN,
    path.join(REPO_ROOT, "target", "release", "mires-link"),
    path.join(REPO_ROOT, "target", "debug", "mires-link"),
  ].filter(Boolean);
  for (const bin of candidates) {
    if (existsSync(bin)) return bin;
  }
  throw new Error(
    "test-runtime-shim.mjs: mires-link binary not found; run `bash scripts/build.sh --locked` or `cargo build -p mires-link`",
  );
}

export function minimalShim(programs, _shimSource, options = {}) {
  const direct = new Set(options.direct ?? []);
  const re = /\b__rt\.([A-Za-z_$][A-Za-z0-9_$]*)/g;
  for (const program of programs) {
    for (const match of program.matchAll(re)) {
      direct.add(match[1]);
    }
  }
  const args = [
    "--emit-runtime",
    "--source",
    DEFAULT_SHIM_PATH,
    "--members",
    [...direct].sort().join(","),
    "--json",
  ];
  if (options.module) args.push("--module");
  if (options.minify) args.push("--minify");
  args.push("-");

  const res = spawnSync(resolveJscLink(), args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  if (res.status !== 0) {
    throw new Error(
      `mires-link --emit-runtime failed (exit ${res.status}): ${(res.stderr || res.stdout || "").trim()}`,
    );
  }
  return JSON.parse(res.stdout);
}
