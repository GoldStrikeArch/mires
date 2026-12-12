#!/usr/bin/env bash
# Differentially checks native f64 formatting against Rust's Display implementation: the shim's
# shortest writer itself, and every call shape the compiler routes to it
# (examples/native-tests/301_f64_format_paths_js.rs), compiled with release-speed and proven to
# have taken the native route.
#
# Set SKIP_BUILD=1 to reuse an already-built compiler.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
# Default `MIRES_PANIC` to `abort`.
export MIRES_PANIC="${MIRES_PANIC:-abort}"
oracle="$root/examples/native-tests/f64_to_string_oracle.rs"
fixture="$root/examples/native-tests/301_f64_format_paths_js.rs"
work=$(mktemp -d)
cleanup() {
	rm -rf -- "$work"
}
trap cleanup EXIT

channel=$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' \
	"$root/rust-toolchain.toml" | head -n 1)
: "${channel:=nightly}"

rustc "+$channel" --edition=2024 -O "$oracle" -o "$work/oracle"

if [ "${SKIP_BUILD:-0}" != 1 ]; then
	"$script_dir/build.sh" >/dev/null
fi

mires_link="${MIRES_LINK_BIN:-$root/target/release/mires-link}"
"$mires_link" --emit-runtime --module --full --source "$root/runtime/shim.js" "$work/shim.mjs"
cat >"$work/test-shim.mjs" <<'EOF'
export * from "./shim.mjs";
export function js_log_str(text) {
  globalThis.__test_js_log_str(text);
}
EOF

"$root/target/release/cargo-mires" sysroot \
	--profile dev \
	--panic "$MIRES_PANIC" \
	--panic-fmt "${MIRES_PANIC_FMT:-full}" \
	--mires-root "$root" >/dev/null

args="js-profile=release-speed js-shim-module=./test-shim.mjs"
JS_EXTRA_ARGS="$args js-opt-report=$work/paths.report.json" \
	"$script_dir/compile_core.sh" "$fixture" "$work/paths.mjs" >/dev/null

# Every comparison below would also pass on core's own float formatting, so first prove the call
# shapes took the native route: no emitted item is float formatting machinery (the report names
# items by Rust path; `js-minify` shortens them in the program text), and the native writer is
# what they call.
node - "$work/paths.report.json" "$work/paths.mjs" <<'NODE'
const fs = require("node:fs");
const [reportPath, programPath] = process.argv.slice(2);
const report = JSON.parse(fs.readFileSync(reportPath, "utf8"));
const machinery = report.items
  .map((item) => item.path ?? "")
  .filter((path) => /flt2dec|bignum|diy_float/.test(path));
if (machinery.length > 0) {
  throw new Error(`the f64 call shapes still link float formatting: ${machinery.join(", ")}`);
}
if (!fs.readFileSync(programPath, "utf8").includes("native_f64_to_string")) {
  throw new Error("the f64 call shapes do not call __rt.native_f64_to_string");
}
NODE

check="$work/check.mjs"
cat >"$check" <<'NODE'
import crypto from "node:crypto";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const [shimPath, programPath] = process.argv.slice(2);
const rt = await import(pathToFileURL(shimPath).href);
let sent;
globalThis.__test_js_log_str = (text) => {
  sent = text;
};
const mod = await import(pathToFileURL(programPath).href);
const shapes = ["f64_debug_line", "f64_text", "f64_reciprocal_text"];
function shown(shape, value) {
  sent = undefined;
  mod[shape](value);
  return sent;
}

const bytes = new ArrayBuffer(8);
const view = new DataView(bytes);
const hash = crypto.createHash("sha256");
const started = process.hrtime.bigint();
let count = 0;

const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
lines.on("line", (line) => {
  const columns = line.split("\t");
  if (columns.length !== 2 + shapes.length) throw new Error(`malformed oracle line ${count + 1}`);

  const [hex, expected, ...shapeTexts] = columns;
  view.setBigUint64(0, BigInt(`0x${hex}`), false);
  const value = view.getFloat64(0, false);
  const actual = rt.native_f64_to_string(value).text;
  count += 1;
  if (actual !== expected) {
    throw new Error(
      `f64 mismatch at case ${count}, bits 0x${hex}: Rust ${JSON.stringify(expected)}, JS ${JSON.stringify(actual)}`,
    );
  }
  shapes.forEach((shape, index) => {
    const text = shown(shape, value);
    if (text !== shapeTexts[index]) {
      throw new Error(
        `${shape} mismatch at case ${count}, bits 0x${hex}: Rust ${JSON.stringify(shapeTexts[index])}, JS ${JSON.stringify(text)}`,
      );
    }
  });
  hash.update(line);
  hash.update("\n");
});
lines.on("close", () => {
  if (count < 1_000_000) throw new Error(`oracle produced only ${count} cases`);
  const elapsed = Number(process.hrtime.bigint() - started) / 1e9;
  console.log(
    `native f64 differential: PASS (${count} cases, writer + ${shapes.join(", ")} through the native route, ${elapsed.toFixed(3)}s, sha256 ${hash.digest("hex")})`,
  );
});
NODE

"$work/oracle" | node "$check" "$work/shim.mjs" "$work/paths.mjs"
