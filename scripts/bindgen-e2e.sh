#!/usr/bin/env bash
# Live end-to-end verification of `cargo mires bindgen` (.d.ts -> js_bindings! + #[js_interface]):
#   1. Single-file `mini-chart` fixture (classes, generics, `extends`, interfaces, getters/setters,
#      statics, nullable returns, variadics, constants, `--use-mires-web`, `--include` filtering).
#   2. Multi-file npm package fixture (`multi-kit`: nested conditional `package.json` `exports`,
#      `export * from './types.js'`, `export { X as Y } from`, `export * as Ns from`, `import type`,
#      named string-literal union enum with `ToJs`/`FromJs`, `Partial<T>`/`Pick<T, K>`/`Omit<T, K>`
#      expansion, invoked by bare package specifier + `--no-follow` verification).
#   3. Real `node_modules/` npm packages (`magic-string`, `fflate`, `minisearch`, `marked`)
#      generated UNEDITED by bare package name, compiled with `cargo-mires build` (dev + release,
#      `#![forbid(unsafe_code)]` + `#![deny(warnings)]`), and executed LIVE in Node.js ESM against
#      the real installed packages.
#   4. Parse & clean generation checks on `rollup`, `moment`, and `commander`.
#   5. Strict TypeScript `.d.mts` verification via `tsc` on compiled outputs.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "bindgen-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked' from the repository root)" >&2
	exit 1
fi

tsc_bin=""
if [ -x "$root/node_modules/.bin/tsc" ]; then
	tsc_bin="$root/node_modules/.bin/tsc"
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

# ==============================================================================
# PART 1: Existing `mini-chart` single-file fixture (dev + release + Node + tsc)
# ==============================================================================

app="$tmp/bindgen-app"
pkg="$tmp/out-dev/node_modules/mini-chart"
pkg_rel="$tmp/out-rel/node_modules/mini-chart"
dts_dir="$tmp/node_modules/mini-chart"

mkdir -p "$app/src" "$dts_dir" "$pkg" "$pkg_rel"

cat >"$dts_dir/package.json" <<'EOF'
{
  "name": "mini-chart",
  "version": "1.0.0",
  "type": "module",
  "main": "./index.mjs",
  "types": "./index.d.ts"
}
EOF

cat >"$dts_dir/index.d.ts" <<'EOF'
/** Shared base options for visual widgets. */
export interface BaseOptions {
  /** Optional widget identifier. */
  id?: string;
}

/** Configuration passed when constructing a MiniChart. */
export interface ChartOptions extends BaseOptions {
  /** Chart heading text. */
  title: string;
  /** Chart visualization type (tests Rust keyword `type`). */
  type: "line" | "bar";
  /** Whether the chart scales automatically. */
  responsive?: boolean;
  /** Invoked whenever a numeric point is appended. */
  onPoint?: (value: number) => void;
}

/** Generic data series container. */
export interface SeriesData<T> {
  label: string;
  values: T[];
}

/** Interactive chart widget class. */
export declare class Chart<T = number> {
  constructor(target: HTMLElement, options: ChartOptions);
  /** Read-only chart title. */
  readonly title: string;
  /** Mutable series count property. */
  get count(): number;
  set count(next: number);
  /** Appends a point and returns the new point count. */
  addPoint(value: T): number;
  /** Looks up a label by index, returning null if out of bounds. */
  findLabel(index: number): string | null;
  /** Returns the library version string. */
  static version(): string;
}

/** Formats a summary header from variadic parts. */
export declare function formatSummary(prefix: string, ...parts: string[]): string;

/** Default built-in theme name. */
export declare const DEFAULT_THEME: string;

/** Unreferenced helper to test `--include` filtering. */
export declare function unusedHelper(x: number): number;
EOF

cat >"$dts_dir/index.mjs" <<'EOF'
export const DEFAULT_THEME = "midnight";

export function formatSummary(prefix, ...parts) {
  return `${prefix}: ${parts.join(" | ")}`;
}

export class Chart {
  constructor(target, options) {
    this._target = target;
    this.title = options.title;
    this._type = options.type;
    this._id = options.id ?? "auto";
    this._responsive = options.responsive ?? false;
    this._onPoint = options.onPoint ?? null;
    this._points = [];
    this._labels = ["alpha", "beta"];
    this._count = 0;
  }

  get count() {
    return this._count;
  }

  set count(next) {
    this._count = next;
  }

  addPoint(value) {
    this._points.push(value);
    this._count = this._points.length;
    if (typeof this._onPoint === "function") {
      this._onPoint(value);
    }
    return this._count;
  }

  findLabel(index) {
    return index >= 0 && index < this._labels.length ? this._labels[index] : null;
  }

  static version() {
    return "1.0.0-mini";
  }
}

export function unusedHelper(x) {
  return x * 2;
}
EOF

cp "$dts_dir/package.json" "$dts_dir/index.mjs" "$pkg/"
cp "$dts_dir/package.json" "$dts_dir/index.mjs" "$pkg_rel/"

echo "==> 1. Generating bindings via cargo-mires bindgen (auto-inferred module + --use-mires-web)"
"$cargo_mires" bindgen "$dts_dir/index.d.ts" \
	--use-mires-web \
	-o "$app/src/mini_chart.rs"

echo "==> 2. Verifying --include transitive closure filtering"
filtered=$("$cargo_mires" bindgen "$dts_dir/index.d.ts" --use-mires-web --include Chart)
echo "$filtered" | grep -q "pub type Chart" || { echo "missing Chart in --include output"; exit 1; }
echo "$filtered" | grep -q "pub struct ChartOptions" || { echo "missing transitive ChartOptions in --include output"; exit 1; }
echo "$filtered" | grep -q "pub struct BaseOptions" || { echo "missing transitive BaseOptions in --include output"; exit 1; }
if echo "$filtered" | grep -q "unused_helper"; then
	echo "ERROR: unusedHelper should have been excluded by --include Chart" >&2
	exit 1
fi
echo "BINDGEN_FILTER_OK"

# A project can have the TypeScript 7 CLI and a separate compiler API. Requiring
# that API must never silently substitute a different set of generated bindings.
if [ -n "$tsc_bin" ]; then
	mkdir -p "$tmp/ts/node_modules/typescript" "$tmp/ts/node_modules/@typescript"
	echo 'exports.version = "7.0.0";' >"$tmp/ts/node_modules/typescript/index.js"
	cat >"$tmp/ts/types.d.ts" <<'EOF'
type FirstArg<T> = T extends (x: infer A) => unknown ? A : never;
export type Input = FirstArg<(x: number) => void>;
EOF
	(
		cd "$tmp/ts"
		generate=("$cargo_mires" bindgen ./types.d.ts --module probe --ts-resolve -o bindings.rs)
		if "${generate[@]}" 2>error.log; then
			echo "expected missing compiler API to fail" >&2
			exit 1
		fi
		grep -q '@typescript/typescript6' error.log
		test ! -e bindings.rs
		ln -s "$root/node_modules/typescript" node_modules/@typescript/typescript6
		"${generate[@]}"
		grep -q 'pub type Input = f64;' bindings.rs
		"${generate[@]}" --check
	)
fi

cat >"$app/Cargo.toml" <<EOF
[package]
name = "bindgen-app"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF

cat >"$app/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

mod mini_chart;

use mires::prelude::*;
use mires_web::Element;

use crate::mini_chart::{
    default_theme, format_summary, Chart, ChartOptions,
};

#[js_export(rename_all = "camelCase")]
pub struct ChartReport {
    pub title: String,
    pub version: String,
    pub theme: String,
    pub count_after_add: f64,
    pub count_after_set: f64,
    pub found_label: Option<String>,
    pub missing_label: Option<String>,
    pub summary: String,
    pub callback_sum: f64,
}

#[js_export(rename_all = "camelCase")]
pub fn run_chart_demo(target: Element) -> ChartReport {
    let seen = HostBox::new(0.0_f64);
    let seen_cb = seen.clone();
    let on_point = JsFn::new(move |val: f64| {
        seen_cb.with_mut(|total| *total += val);
    });

    let opts = ChartOptions::builder()
        .title(JsString::new("Revenue"))
        .r#type(JsString::new("line"))
        .responsive(Some(true))
        .on_point(Some(on_point))
        .build();

    let chart: Chart<f64> = Chart::new(target, opts);
    let count_after_add = chart.add_point(10.5) + chart.add_point(20.0) * 0.0;
    let _ = chart.add_point(4.5);
    chart.set_count(99.0);
    let count_after_set = chart.count();

    let found_label = chart.find_label(1.0).map(|s| s.to_rust_string());
    let missing_label = chart.find_label(99.0).map(|s| s.to_rust_string());
    let summary = format_summary("Stats", &["q1", "q2", "q3"]).to_rust_string();
    let theme = default_theme().to_rust_string();
    let version = Chart::<f64>::version().to_rust_string();
    let title = chart.title().to_rust_string();
    let callback_sum = seen.get_cloned();

    ChartReport {
        title,
        version,
        theme,
        count_after_add,
        count_after_set,
        found_label,
        missing_label,
        summary,
        callback_sum,
    }
}
EOF

echo "==> 3. Compiling mini-chart generated bindings with cargo-mires (dev + release)"
dev_json=$("$cargo_mires" build \
	--manifest-path "$app/Cargo.toml" \
	--message-format json \
	--out-dir "$tmp/out-dev" \
	--target-dir "$tmp/target")

rel_json=$("$cargo_mires" build \
	--manifest-path "$app/Cargo.toml" \
	--release \
	--message-format json \
	--out-dir "$tmp/out-rel" \
	--target-dir "$tmp/target")

echo "==> 4. Executing mini-chart ESM live in Node.js"
DEV_JSON="$dev_json" REL_JSON="$rel_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";

const devReport = JSON.parse(process.env.DEV_JSON);
const relReport = JSON.parse(process.env.REL_JSON);

assert.ok(
  devReport.external_imports.includes("mini-chart"),
  "expected auto-inferred mini-chart external import: " + JSON.stringify(devReport.external_imports)
);

for (const [label, rep] of [["dev", devReport], ["release", relReport]]) {
  const mod = await import(rep.program);
  const fakeEl = { tagName: "CANVAS" };
  const result = mod.runChartDemo(fakeEl);
  assert.deepEqual(
    result,
    {
      title: "Revenue",
      version: "1.0.0-mini",
      theme: "midnight",
      countAfterAdd: 1,
      countAfterSet: 99,
      foundLabel: "beta",
      missingLabel: undefined,
      summary: "Stats: q1 | q2 | q3",
      callbackSum: 35,
    },
    `${label}: unexpected ChartReport`
  );
}

console.log("BINDGEN_E2E_MINI_CHART_OK");
EOF

# ==============================================================================
# PART 2: Multi-file npm package (`multi-kit`: conditional exports, re-exports,
#         named string-union enum, Partial/Pick/Omit expansion, bare specifier)
# ==============================================================================

multi_app="$tmp/multi-app"
multi_pkg="$tmp/node_modules/multi-kit"
mkdir -p "$multi_app/src" "$multi_pkg/dist" \
	"$tmp/multi-out-dev/node_modules/multi-kit/dist" \
	"$tmp/multi-out-rel/node_modules/multi-kit/dist"

cat >"$multi_pkg/package.json" <<'EOF'
{
  "name": "multi-kit",
  "version": "2.0.0",
  "type": "module",
  "exports": {
    ".": {
      "import": {
        "types": "./dist/index.d.mts",
        "default": "./dist/index.mjs"
      }
    }
  }
}
EOF

cat >"$multi_pkg/dist/types.d.ts" <<'EOF'
export type Severity = "info" | "warn" | "error";

export interface CardConfig {
  title: string;
  severity: Severity;
  retries?: number;
  secret: string;
}

export type PartialCard = Partial<CardConfig>;
export type CardSummary = Pick<CardConfig, "title" | "severity">;
export type PublicCard = Omit<CardConfig, "secret">;
EOF

cat >"$multi_pkg/dist/internal.d.ts" <<'EOF'
export interface InternalTheme {
  palette: string;
}

export function internalOnlyHelper(): string;
EOF

cat >"$multi_pkg/dist/badge.d.ts" <<'EOF'
import type { Severity } from "./types.js";
export function buildBadge(label: string, severity: Severity): string;
EOF

cat >"$multi_pkg/dist/text.d.ts" <<'EOF'
export function shout(input: string): string;
EOF

cat >"$multi_pkg/dist/index.d.mts" <<'EOF'
import type { InternalTheme } from "./internal.js";
export * from "./types.js";
export { buildBadge as makeBadge } from "./badge.js";
export * as TextOps from "./text.js";
export function renderCard(
  summary: CardSummary,
  patch: PartialCard,
  pubCard: PublicCard,
  theme: InternalTheme
): string;
EOF

cat >"$multi_pkg/dist/index.mjs" <<'EOF'
export function makeBadge(label, severity) {
  return `[${severity.toUpperCase()}] ${label}`;
}

export const TextOps = {
  shout(input) {
    return `${input.toUpperCase()}!`;
  },
};

export function renderCard(summary, patch, pubCard, theme) {
  const retries = patch.retries ?? pubCard.retries ?? 0;
  return `${summary.title}|${summary.severity}|retries=${retries}|theme=${theme.palette}`;
}
EOF

cp "$multi_pkg/package.json" "$tmp/multi-out-dev/node_modules/multi-kit/"
cp "$multi_pkg/dist/index.mjs" "$tmp/multi-out-dev/node_modules/multi-kit/dist/"
cp "$multi_pkg/package.json" "$tmp/multi-out-rel/node_modules/multi-kit/"
cp "$multi_pkg/dist/index.mjs" "$tmp/multi-out-rel/node_modules/multi-kit/dist/"

echo "==> 5. Generating multi-file bindings via bare package specifier (multi-kit)"
(cd "$tmp" && "$cargo_mires" bindgen multi-kit -o "$multi_app/src/multi_kit.rs")

# Verify internal-only function did NOT leak, while re-exports, enums, and utility structs exist.
if grep -q "internal_only_helper" "$multi_app/src/multi_kit.rs"; then
	echo "ERROR: internalOnlyHelper leaked from imported sub-file!" >&2
	exit 1
fi
grep -q "pub enum Severity" "$multi_app/src/multi_kit.rs" || { echo "missing Severity enum"; exit 1; }
grep -q "pub struct PartialCard" "$multi_app/src/multi_kit.rs" || { echo "missing PartialCard"; exit 1; }
grep -q "pub struct CardSummary" "$multi_app/src/multi_kit.rs" || { echo "missing CardSummary"; exit 1; }
grep -q "pub struct PublicCard" "$multi_app/src/multi_kit.rs" || { echo "missing PublicCard"; exit 1; }

# Verify --no-follow keeps single-file mode isolated.
no_follow_out=$(cd "$tmp" && "$cargo_mires" bindgen multi-kit --no-follow)
if echo "$no_follow_out" | grep -q "pub enum Severity"; then
	echo "ERROR: --no-follow should not have pulled Severity from ./types.d.ts" >&2
	exit 1
fi
echo "BINDGEN_MULTI_FILE_GEN_OK"

cat >"$multi_app/Cargo.toml" <<EOF
[package]
name = "multi-app"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
EOF

cat >"$multi_app/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

mod multi_kit;

use mires::prelude::*;

use crate::multi_kit::{
    make_badge, render_card, text_ops, CardSummary, InternalTheme, PartialCard, PublicCard,
    Severity,
};

#[js_export(rename_all = "camelCase")]
pub struct MultiReport {
    pub badge: String,
    pub shouted: String,
    pub card: String,
    pub severity: Severity,
    pub parsed_ok: bool,
}

#[js_export(rename_all = "camelCase")]
pub fn run_multi_demo() -> MultiReport {
    let sev = Severity::Warn;
    let badge = make_badge("Deploy", sev).to_rust_string();
    let shouted = text_ops::shout("ship it").to_rust_string();

    let summary = CardSummary::builder()
        .title(JsString::new("Release"))
        .severity(sev.into())
        .build();
    let patch = PartialCard::builder().retries(Some(3.0)).build();
    let pub_card = PublicCard::builder()
        .title(JsString::new("Release"))
        .severity(Severity::Info.into())
        .retries(Some(1.0))
        .build();
    let theme = InternalTheme::builder()
        .palette(JsString::new("nord"))
        .build();

    let card = render_card(summary, patch, pub_card, theme).to_rust_string();
    let parsed_ok = Severity::from_js_str("error") == Some(Severity::Error);

    MultiReport {
        badge,
        shouted,
        card,
        severity: sev,
        parsed_ok,
    }
}
EOF

echo "==> 6. Compiling multi-kit generated bindings with cargo-mires (dev + release)"
multi_dev_json=$("$cargo_mires" build \
	--manifest-path "$multi_app/Cargo.toml" \
	--message-format json \
	--out-dir "$tmp/multi-out-dev" \
	--target-dir "$tmp/target")

multi_rel_json=$("$cargo_mires" build \
	--manifest-path "$multi_app/Cargo.toml" \
	--release \
	--message-format json \
	--out-dir "$tmp/multi-out-rel" \
	--target-dir "$tmp/target")

echo "==> 7. Executing multi-kit ESM live in Node.js"
MULTI_DEV="$multi_dev_json" MULTI_REL="$multi_rel_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";

for (const [label, raw] of [["dev", process.env.MULTI_DEV], ["release", process.env.MULTI_REL]]) {
  const rep = JSON.parse(raw);
  assert.ok(rep.external_imports.includes("multi-kit"), `${label}: missing multi-kit import`);
  const mod = await import(rep.program);
  const res = mod.runMultiDemo();
  assert.deepEqual(
    res,
    {
      badge: "[WARN] Deploy",
      shouted: "SHIP IT!",
      card: "Release|warn|retries=3|theme=nord",
      severity: "warn",
      parsedOk: true,
    },
    `${label}: unexpected MultiReport`
  );
}

console.log("BINDGEN_E2E_MULTI_KIT_OK");
EOF

# ==============================================================================
# PART 3: Real `node_modules/` npm packages compiled UNEDITED and run LIVE
#         (`magic-string`, `fflate`, `minisearch`, `marked`)
# ==============================================================================

if [ -d "$root/node_modules/magic-string" ] \
	&& [ -d "$root/node_modules/fflate" ] \
	&& [ -d "$root/node_modules/minisearch" ] \
	&& [ -d "$root/node_modules/marked" ]; then
	real_app="$tmp/real-npm-app"
	mkdir -p "$real_app/src" "$tmp/real-out-dev" "$tmp/real-out-rel"
	ln -s "$root/node_modules" "$tmp/real-out-dev/node_modules"
	ln -s "$root/node_modules" "$tmp/real-out-rel/node_modules"

	echo "==> 8. Generating UNEDITED bindings from real repo node_modules (magic-string, fflate, minisearch, marked)"
	(cd "$root" && "$cargo_mires" bindgen magic-string -o "$real_app/src/magic_string.rs")
	(cd "$root" && "$cargo_mires" bindgen fflate -o "$real_app/src/fflate.rs")
	(cd "$root" && "$cargo_mires" bindgen minisearch -o "$real_app/src/minisearch.rs")
	(cd "$root" && "$cargo_mires" bindgen marked -o "$real_app/src/marked.rs")

	cat >"$real_app/Cargo.toml" <<EOF
[package]
name = "real-npm-app"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
EOF

	cat >"$real_app/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

mod fflate;
mod magic_string;
mod marked;
mod minisearch;

use mires::prelude::*;

#[js_export(rename_all = "camelCase")]
pub struct RealNpmReport {
    pub magic_result: String,
    pub magic_changed: bool,
    pub gzip_roundtrip: String,
    pub compressed_len: usize,
    pub search_hits: usize,
    pub top_hit_id: f64,
    pub marked_html: String,
}

#[js_export(rename_all = "camelCase")]
pub fn run_real_npm_demo() -> RealNpmReport {
    // 1. magic-string (real ESM default export class!)
    let ms = magic_string::MagicString::new("problems = 99", None);
    let _ = ms.overwrite(0.0, 8.0, "answer", None);
    let _ = ms.overwrite(11.0, 13.0, "42", None);
    let _ = ms.prepend("const ");
    let _ = ms.append(";");
    let magic_result = ms.to_string().to_rust_string();
    let magic_changed = ms.has_changed();

    // 2. fflate (real Uint8Array gzip/gunzip roundtrip!)
    let raw = fflate::str_to_u8("hello from mires + fflate compression!", None);
    let gz = fflate::gzip_sync(raw, None);
    let compressed_len = gz.len();
    let restored = fflate::gunzip_sync(gz);
    let gzip_roundtrip = fflate::str_from_u8(restored, None).to_rust_string();

    // 3. minisearch (real ESM default export generic class + #[js_interface] Options!)
    let mut fields = JsArray::<JsString>::new();
    fields.push(JsString::new("title"));
    let opts = minisearch::Options::<JsObject>::builder()
        .fields(fields)
        .build();
    let engine = minisearch::MiniSearch::<JsObject>::new(opts);

    let doc1 = JsObject::new();
    doc1.set_typed("id", &1.0_f64);
    doc1.set_typed("title", &"Mires Rust to JavaScript compiler");
    let doc2 = JsObject::new();
    doc2.set_typed("id", &2.0_f64);
    doc2.set_typed("title", &"TypeScript bindgen stress test");
    engine.add(doc1);
    engine.add(doc2);

    let hits = engine.search(JsValue::erase("bindgen"), None);
    let search_hits = hits.len();
    let top_hit_id = hits.get(0).id().try_read::<f64>().unwrap_or(-1.0);

    // 4. marked (real markdown -> HTML rendering!)
    let html_val = marked::marked_4("# Hello **Mires**", None);
    let marked_html = html_val
        .try_read::<JsString>()
        .map(|s| s.to_rust_string().trim().to_owned())
        .unwrap_or_default();

    RealNpmReport {
        magic_result,
        magic_changed,
        gzip_roundtrip,
        compressed_len,
        search_hits,
        top_hit_id,
        marked_html,
    }
}
EOF

	echo "==> 9. Compiling real node_modules bindings with cargo-mires (dev + release, #![forbid(unsafe_code)] #![deny(warnings)])"
	real_dev_json=$("$cargo_mires" build \
		--manifest-path "$real_app/Cargo.toml" \
		--message-format json \
		--out-dir "$tmp/real-out-dev" \
		--target-dir "$tmp/target")

	real_rel_json=$("$cargo_mires" build \
		--manifest-path "$real_app/Cargo.toml" \
		--release \
		--message-format json \
		--out-dir "$tmp/real-out-rel" \
		--target-dir "$tmp/target")

	echo "==> 10. Executing compiled ESM live in Node.js against real magic-string, fflate, minisearch, marked"
	REAL_DEV="$real_dev_json" REAL_REL="$real_rel_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";

for (const [label, raw] of [["dev", process.env.REAL_DEV], ["release", process.env.REAL_REL]]) {
  const rep = JSON.parse(raw);
  for (const pkg of ["magic-string", "fflate", "minisearch", "marked"]) {
    assert.ok(
      rep.external_imports.includes(pkg),
      `${label}: expected external import ${pkg}, got ${JSON.stringify(rep.external_imports)}`
    );
  }
  const mod = await import(rep.program);
  const res = mod.runRealNpmDemo();
  assert.equal(res.magicResult, "const answer = 42;", `${label}: magic-string result`);
  assert.equal(res.magicChanged, true, `${label}: magic-string changed`);
  assert.equal(
    res.gzipRoundtrip,
    "hello from mires + fflate compression!",
    `${label}: fflate roundtrip`
  );
  assert.ok(res.compressedLen > 0, `${label}: fflate compressedLen`);
  assert.equal(res.searchHits, 1, `${label}: minisearch hit count`);
  assert.equal(res.topHitId, 2, `${label}: minisearch top hit id`);
  assert.equal(
    res.markedHtml,
    "<h1>Hello <strong>Mires</strong></h1>",
    `${label}: marked HTML output`
  );
}

console.log("BINDGEN_E2E_REAL_NPM_OK");
EOF
fi

# ==============================================================================
# PART 4: Verify rollup, moment, and commander generate cleanly with 0 errors
# ==============================================================================

if [ -f "$root/node_modules/rollup/dist/rollup.d.ts" ] \
	&& [ -f "$root/node_modules/moment/moment.d.ts" ] \
	&& [ -f "$root/node_modules/commander/typings/index.d.ts" ]; then
	echo "==> 11. Verifying zero-error generation on rollup, moment, and commander"
	(cd "$root" && "$cargo_mires" bindgen "$root/node_modules/rollup/dist/rollup.d.ts" >/dev/null)
	(cd "$root" && "$cargo_mires" bindgen "$root/node_modules/moment/moment.d.ts" >/dev/null)
	(cd "$root" && "$cargo_mires" bindgen "$root/node_modules/commander/typings/index.d.ts" >/dev/null)
	(cd "$root" && "$cargo_mires" bindgen rollup >/dev/null)
	(cd "$root" && "$cargo_mires" bindgen moment >/dev/null)
	(cd "$root" && "$cargo_mires" bindgen commander >/dev/null)
	echo "BINDGEN_E2E_PARSE_COMPLEX_OK"
fi

# ==============================================================================
# PART 5: Strict TypeScript `.d.mts` verification
# ==============================================================================

if [ -n "$tsc_bin" ]; then
	echo "==> 12. Strict TypeScript verification on generated .d.mts ($tsc_bin)"
	cat >"$tmp/check.mts" <<'EOF'
import { runChartDemo } from "./out-rel/bindgen_app.mjs";
import type { ChartReport } from "./out-rel/bindgen_app.mjs";
import { runMultiDemo } from "./multi-out-rel/multi_app.mjs";
import type { MultiReport, Severity } from "./multi-out-rel/multi_app.mjs";

declare const el: HTMLElement;
const rep: ChartReport = runChartDemo(el);
const sum: number = rep.callbackSum;
const found: string | undefined = rep.foundLabel;

const multi: MultiReport = runMultiDemo();
const sev: Severity = multi.severity;
const sevLiteralCheck: "info" | "warn" | "error" = sev;
console.log(rep.title, sum, found, multi.card, sevLiteralCheck);
EOF
	"$tsc_bin" --noEmit --strict --lib es2022,dom --module nodenext --moduleResolution nodenext "$tmp/check.mts"
	echo "BINDGEN_E2E_TSC_OK"
fi

echo "=== BINDGEN E2E PASSED ==="
