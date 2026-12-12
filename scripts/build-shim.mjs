// Assembles `runtime/shim.js` deterministically from `runtime/shim/manifest.json`.
//
//   node scripts/build-shim.mjs          # write runtime/shim.js from runtime/shim/*.js
//   node scripts/build-shim.mjs --check  # verify runtime/shim.js matches byte-for-byte
//
// `runtime/shim/*.js` are plain-JS fragments concatenated in manifest order with no
// separator bytes inserted. `mires-runtime/src/runtime_shim.rs` embeds the exact same
// ordered fragments via `concat!(include_str!(...), ...)` and tests verify lockstep
// between `runtime/shim/manifest.json`, `SHIM_PARTS`, and `runtime/shim.js`.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const shimDir = path.join(root, "runtime", "shim");
const manifestPath = path.join(shimDir, "manifest.json");
const outPath = path.join(root, "runtime", "shim.js");

const args = process.argv.slice(2);
let checkOnly = false;
if (args.length === 1 && args[0] === "--check") {
  checkOnly = true;
} else if (args.length !== 0) {
  console.error("usage: build-shim.mjs [--check]");
  process.exit(2);
}

const rawManifest = readFileSync(manifestPath, "utf8");
const manifest = JSON.parse(rawManifest);
if (!Array.isArray(manifest) || manifest.length === 0) {
  console.error("build-shim.mjs: runtime/shim/manifest.json must be a non-empty JSON array");
  process.exit(1);
}

const seen = new Set();
for (const entry of manifest) {
  if (typeof entry !== "string" || !/^[0-9]{2}_[a-z0-9_]+\.js$/.test(entry)) {
    console.error(`build-shim.mjs: invalid manifest entry \`${String(entry)}\``);
    process.exit(1);
  }
  if (seen.has(entry)) {
    console.error(`build-shim.mjs: duplicate manifest entry \`${entry}\``);
    process.exit(1);
  }
  seen.add(entry);
}

const onDiskJs = readdirSync(shimDir)
  .filter((name) => name.endsWith(".js"))
  .sort();
const listedJs = [...manifest].sort();
if (
  onDiskJs.length !== listedJs.length ||
  onDiskJs.some((name, i) => name !== listedJs[i])
) {
  const unlisted = onDiskJs.filter((name) => !seen.has(name));
  const missing = listedJs.filter((name) => !onDiskJs.includes(name));
  console.error("build-shim.mjs: runtime/shim/*.js does not match runtime/shim/manifest.json");
  if (unlisted.length > 0) console.error(`  unlisted: ${unlisted.join(", ")}`);
  if (missing.length > 0) console.error(`  missing:  ${missing.join(", ")}`);
  process.exit(1);
}

const chunks = manifest.map((name) => readFileSync(path.join(shimDir, name)));
const assembled = Buffer.concat(chunks);
const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");

if (checkOnly) {
  let existing;
  try {
    existing = readFileSync(outPath);
  } catch (err) {
    console.error(`build-shim.mjs: failed to read runtime/shim.js: ${err.message}`);
    process.exit(1);
  }
  if (!existing.equals(assembled)) {
    console.error("build-shim.mjs: runtime/shim.js is out of sync with runtime/shim/*.js");
    console.error(`  expected sha256: ${sha256(assembled)} (${assembled.length} bytes)`);
    console.error(`  actual   sha256: ${sha256(existing)} (${existing.length} bytes)`);
    console.error("  run `node scripts/build-shim.mjs` to regenerate runtime/shim.js");
    process.exit(1);
  }
} else {
  writeFileSync(outPath, assembled);
}
