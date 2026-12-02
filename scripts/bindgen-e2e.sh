#!/usr/bin/env bash
# Live end-to-end verification of `cargo mires bindgen` (.d.ts -> js_bindings! + #[js_interface]):
#   1. Generates Rust bindings from a realistic npm-package `.d.ts` (classes, generics, `extends`,
#      interfaces with optional/callback/keyword fields, getters/setters, statics, nullable returns,
#      variadic functions, constants, DOM types via `--use-mires-web`, and `--include` filtering).
#   2. Compiles a `#![forbid(unsafe_code)]` + `#![deny(warnings)]` Rust crate consuming the
#      UNEDITED generated Rust file via `cargo-mires build` (dev + release).
#   3. Executes the compiled ESM live in Node.js against a real JS implementation of the package,
#      verifying every class, getter/setter, method, static, interface, callback, variadic, and
#      nullable return works end to end, plus strict TypeScript `.d.mts` verification.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "bindgen-e2e.sh: missing $cargo_mires (run cargo build --release -p cargo-mires)" >&2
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

cat >"$app/Cargo.toml" <<EOF
[package]
name = "bindgen-app"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
mires-web = { path = "$root/mires-web" }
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

echo "==> 3. Compiling generated bindings with cargo-mires (dev + release, #![forbid(unsafe_code)] #![deny(warnings)])"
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

echo "==> 4. Executing compiled ESM live in Node.js against real mini-chart JS package"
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

console.log("BINDGEN_E2E_NODE_OK");
EOF

if [ -n "$tsc_bin" ]; then
	echo "==> 5. Strict TypeScript verification on generated .d.mts ($tsc_bin)"
	cat >"$tmp/check.mts" <<'EOF'
import { runChartDemo } from "./out-rel/bindgen_app.mjs";
import type { ChartReport } from "./out-rel/bindgen_app.mjs";

declare const el: HTMLElement;
const rep: ChartReport = runChartDemo(el);
const sum: number = rep.callbackSum;
const found: string | undefined = rep.foundLabel;
console.log(rep.title, sum, found);
EOF
	"$tsc_bin" --noEmit --strict --lib es2022,dom --module nodenext --moduleResolution nodenext "$tmp/check.mts"
	echo "BINDGEN_E2E_TSC_OK"
fi

echo "=== BINDGEN E2E PASSED ==="
