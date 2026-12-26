#!/usr/bin/env bash
# End-to-end verification of the Mires Framework Embedding SDK:
#   - 100% stable Rust host builds (`cargo +stable test` / `cargo +stable run`)
#   - `cfg(mires)` target isolation (no `wasm32` collision, zero `unexpected_cfgs` warnings)
#   - Cross-crate `#[js_opaque]` & `#[js_opaque(ts = "...")]` + `HostHandle`
#   - `JsFn<Args, Ret>` typed callbacks (Rust->JS & JS->Rust) with exact TS arrow signatures
#   - `#[js_export(rename_all = "camelCase")]` & `#[js_export(rename = "...")]` on structs & enums
#   - Attribute-discovered chunks (`#[js_export(chunk = "...")]`), multi-root
#     chunked ES6 classes, per-chunk `.mjs` + `.d.mts`, and `--npm` subpath `"exports"`
#   - Static and thread-local identity across imports with external and inline runtimes
#   - `#[js_export(rename_all = "camelCase")]`, `#[js_export(skip)]`, safe `async` class methods
#   - Rust `///` doc comments -> `.d.mts` JSDoc, short TS type names, `[Symbol.dispose]` compat
#   - `cargo-mires build --message-format=json --cfg ...`
#   - `mires_build::Crate` + `is_target_build()` + workspace dep tracking + `emit_rust_module()`

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "framework-sdk-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked' from the repository root)" >&2
	exit 1
fi

tsc_bin=""
if [ -x "$root/node_modules/.bin/tsc" ]; then
	tsc_bin="$root/node_modules/.bin/tsc"
elif [ -x "$root/../../../node_modules/.bin/tsc" ]; then
	tsc_bin="$root/../../../node_modules/.bin/tsc"
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

ws="$tmp/fw-workspace"
mkdir -p \
	"$ws/shared/src" \
	"$ws/fw-dom/src" \
	"$ws/islands/src" \
	"$ws/server/src" \
	"$ws/store-lib/src"

cat >"$ws/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = ["shared", "fw-dom", "islands", "server", "store-lib"]
EOF

cat >"$ws/shared/Cargo.toml" <<'EOF'
[package]
name = "shared"
version = "0.1.0"
edition = "2021"
publish = false
EOF

cat >"$ws/shared/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadgeData {
    pub label: String,
    pub count: i32,
}

pub fn format_badge(label: &str, count: i32) -> String {
    format!("[{label}:{count}]")
}
EOF

cat >"$ws/fw-dom/Cargo.toml" <<EOF
[package]
name = "fw-dom"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
EOF

cat >"$ws/fw-dom/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

use mires::prelude::*;
use mires::HostHandle;

/// Explicit TypeScript spelling for an external framework element handle.
#[js_opaque(ts = "HTMLElement")]
#[derive(Clone, Copy)]
pub struct DomNode(pub HostHandle);

/// Branded opaque handle (empty TS spelling -> unique symbol type alias).
#[js_opaque]
#[derive(Clone, Copy)]
pub struct ReactiveOwner(pub HostHandle);

/// Cross-crate struct with `camelCase` + explicit `rename = "type"` field names.
#[js_export(rename_all = "camelCase")]
pub struct CounterProps {
    pub initial_count: i32,
    pub label_text: String,
    #[js_export(rename = "type")]
    pub kind: String,
    pub on_click: Option<JsFn<(DomNode,), ()>>,
    pub on_change: JsFn<(JsString,), i32>,
}

/// Cross-crate enum with `camelCase` + explicit `rename` on struct-variant fields.
#[js_export]
pub enum UiAction {
    Reset,
    SetValue {
        new_value: String,
        #[js_export(rename = "key")]
        field_key: String,
    },
}

js_bindings! {
    #[js(call = "String")]
    pub fn to_js_string(value: JsValue) -> JsString;

    #[js(get = "tagName")]
    pub fn node_tag(node: DomNode) -> JsString;
}
EOF

cat >"$ws/islands/Cargo.toml" <<EOF
[package]
name = "islands"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
shared = { path = "../shared" }
fw-dom = { path = "../fw-dom" }
mires = { path = "$root/mires" }

[lints.rust]
unexpected_cfgs = { level = "warn", check-cfg = ['cfg(web_client)'] }
EOF

cat >"$ws/islands/src/lib.rs" <<'EOF'
#![deny(warnings)]

use fw_dom::{CounterProps, DomNode, ReactiveOwner, UiAction};
use mires::prelude::*;
use shared::{format_badge, BadgeData};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

// The atomic is reachable from three entries. Only the primary and counter use the log.
static VALUE: AtomicU32 = AtomicU32::new(0);
thread_local! { static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) }; }

#[js_export]
pub fn record(value: u32) {
    VALUE.store(value, Ordering::Relaxed);
    LOG.with(|log| log.borrow_mut().push(value));
}

#[js_export]
pub fn snapshot() -> (u32, usize) {
    (VALUE.load(Ordering::Relaxed), LOG.with(|log| log.borrow().len()))
}

#[js_export(chunk = "counter")]
pub fn replace(value: u32) -> (u32, usize) {
    let previous = VALUE.swap(value, Ordering::Relaxed);
    let len = LOG.with(|log| {
        let mut log = log.borrow_mut();
        let len = log.len();
        log.push(value);
        len
    });
    (previous, len)
}

#[js_export(chunk = "search")]
pub fn latest() -> u32 {
    VALUE.load(Ordering::Relaxed)
}

/// Mounts the counter island and formats a badge using shared logic.
#[js_export(chunk = "counter", rename_all = "camelCase")]
pub fn mount_counter(root: DomNode, data: BadgeData) -> (DomNode, String) {
    let prefix = {
        #[cfg(web_client)]
        {
            "client:"
        }
        #[cfg(not(web_client))]
        {
            "server:"
        }
    };
    let text = format!("{prefix}{}", format_badge(&data.label, data.count + 1));
    (root, text)
}

/// Exercises camelCase struct props, `JsFn` callbacks, and renamed enum variant fields in `counter`.
#[js_export(chunk = "counter", rename_all = "camelCase")]
pub fn run_counter_props(root: DomNode, props: CounterProps, action: UiAction) -> (i32, UiAction) {
    if let Some(cb) = props.on_click {
        cb.call1(root);
    }
    let summary = format!("{}:{}:{}", props.kind, props.label_text, props.initial_count);
    let score = props.on_change.call1(JsString::new(&summary));
    let next_action = match action {
        UiAction::Reset => UiAction::Reset,
        UiAction::SetValue {
            new_value,
            field_key,
        } => UiAction::SetValue {
            new_value: format!("{new_value}!"),
            field_key,
        },
    };
    (score, next_action)
}

/// Mounts the search island, sharing `format_badge` with `counter` so `shared.mjs` is emitted.
#[js_export(chunk = "search", rename_all = "camelCase")]
pub fn mount_search(owner: ReactiveOwner, query: &str, hits: i32) -> (ReactiveOwner, String) {
    let text = format_badge(query, hits);
    (owner, text)
}

/// Stateful widget class placed in its own auto-discovered `widget` island chunk.
#[js_export]
pub struct Widget {
    value: i32,
}

#[js_export(chunk = "widget", rename_all = "camelCase")]
impl Widget {
    /// Creates a new Widget.
    pub fn new(start: i32) -> Self {
        Self { value: start }
    }

    /// Increments the widget value and returns it.
    pub fn bump_value(&mut self, delta: i32) -> i32 {
        self.value += delta;
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_badge_logic_runs_on_stable_host() {
        assert_eq!(format_badge("ok", 3), "[ok:3]");
    }
}
EOF

cat >"$ws/store-lib/Cargo.toml" <<EOF
[package]
name = "store-lib"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
shared = { path = "../shared" }
EOF

cat >"$ws/store-lib/src/lib.rs" <<'EOF'
#![deny(warnings)]

use mires::prelude::*;
use shared::{format_badge, BadgeData};

/// Builds a typed JS adder callback using `JsFn::new`.
#[js_export(rename_all = "camelCase")]
pub fn make_adder(offset: i32) -> JsFn<(i32,), i32> {
    JsFn::new(move |x: i32| x + offset)
}

/// Builds a stateful typed JS counter callback using `JsFn::new_mut`.
#[js_export(rename_all = "camelCase")]
pub fn make_counter(start: i32) -> JsFn<(i32,), i32> {
    let mut count = start;
    JsFn::new_mut(move |delta: i32| {
        count += delta;
        count
    })
}

/// Applies a slice of typed JS transforms and optionally returns the first one.
#[js_export(rename_all = "camelCase")]
pub fn apply_pipeline(start: i32, steps: Vec<JsFn<(i32,), i32>>) -> (i32, Option<JsFn<(i32,), i32>>) {
    let mut value = start;
    for step in &steps {
        value = step.call1(value);
    }
    (value, steps.first().copied())
}

/// Stateful store exported as a camelCase ES6 class with skip + async methods.
#[js_export]
pub struct Store {
    label: String,
    count: i32,
}

#[js_export(rename_all = "camelCase")]
impl Store {
    /// Creates a new Store.
    pub fn new(initial: BadgeData) -> Self {
        Self {
            label: initial.label,
            count: initial.count,
        }
    }

    /// Increments the store counter and returns the formatted badge.
    pub fn add_item(&mut self, delta: i32) -> String {
        self.count += delta;
        format_badge(&self.label, self.count)
    }

    #[js_export(skip)]
    pub fn rust_only_secret(&self) -> i32 {
        self.count * 999
    }

    /// Asynchronously fetches a formatted banner string.
    pub async fn fetch_banner(prefix: &str) -> String {
        let _ = Promise::resolve(JsValue::erase(1_i32)).await;
        format!("{prefix}:ready")
    }

    /// Consumes the store asynchronously and returns the final summary.
    pub async fn into_final_summary(self) -> String {
        let _ = Promise::resolve(JsValue::erase(2_i32)).await;
        format_badge(&self.label, self.count)
    }
}
EOF

cat >"$ws/server/Cargo.toml" <<EOF
[package]
name = "server"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
shared = { path = "../shared" }

[build-dependencies]
mires-build = { path = "$root/mires-build" }
EOF

cat >"$ws/server/build.rs" <<'EOF'
use mires_build::DiscoverChunks;

fn main() {
    if mires_build::is_target_build() {
        return;
    }
    let artifacts = mires_build::Crate::new("../islands")
        .release()
        .cfg("web_client")
        .runtime(mires_build::RuntimeMode::External)
        .discover_chunks(DiscoverChunks::On)
        .emit_rust_module("islands_assets.rs")
        .build()
        .expect("compile islands via mires-build");

    assert!(artifacts.program.is_file(), "primary program missing");
    assert!(artifacts.manifest_path.as_ref().is_some_and(|p| p.is_file()));
    assert!(
        artifacts.chunks.len() >= 2,
        "expected >= 2 discovered chunks, got {:?}",
        artifacts.chunks
    );
}
EOF

cat >"$ws/server/src/main.rs" <<'EOF'
mod islands_assets {
    include!(concat!(env!("OUT_DIR"), "/islands_assets.rs"));
}

fn main() {
    assert!(!islands_assets::ENTRY_JS.is_empty());
    assert_eq!(islands_assets::ENTRY_SHA256.len(), 64);
    assert!(islands_assets::MANIFEST_JSON.is_some());

    let chunk_names: Vec<&str> = islands_assets::CHUNKS.iter().map(|c| c.name).collect();
    assert!(chunk_names.contains(&"counter"), "missing counter chunk: {chunk_names:?}");
    assert!(chunk_names.contains(&"search"), "missing search chunk: {chunk_names:?}");
    assert!(chunk_names.contains(&"widget"), "missing widget chunk: {chunk_names:?}");
    let counter = islands_assets::CHUNKS.iter().find(|c| c.name == "counter").unwrap();
    assert_eq!(counter.kind, "entry");
    assert!(counter.file_name.ends_with(".mjs"), "expected .mjs chunk, got {}", counter.file_name);
    assert!(!counter.bytes.is_empty());
    assert_eq!(counter.sha256.len(), 64);
    assert!(
        counter.dts.is_some_and(|d| d.contains("export declare function mountCounter")),
        "missing counter ChunkAsset.dts: {:?}",
        counter.dts
    );
    println!("SERVER_EMBEDDED_CHUNKS_OK: {:?}", chunk_names);
}
EOF

echo "==> 1. Stable Rust workspace tests (zero nightly features, zero warnings)"
RUSTFLAGS="-D warnings" cargo +stable test \
	--manifest-path "$ws/Cargo.toml" \
	-p shared -p fw-dom -p islands -p store-lib \
	--target-dir "$tmp/stable-host"

echo "==> 2. Stable Rust server build.rs embedding islands via mires-build + cargo-mires JSON"
MIRES_ROOT="$root" cargo +stable run \
	--manifest-path "$ws/server/Cargo.toml" \
	--target-dir "$tmp/stable-server"

echo "==> 3. cargo-mires --message-format=json --npm on islands (discovered chunks + .d.mts + --cfg web_client)"
json_out=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p islands \
	--release \
	--runtime external \
	--npm \
	--cfg web_client \
	--discover-chunks on \
	--message-format json \
	--out-dir "$tmp/islands-out" \
	--target-dir "$tmp/mires-target")

echo "==> 4. cargo-mires --message-format=json on store-lib (JsFn, camelCase, skip, async methods)"
store_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p store-lib \
	--release \
	--message-format json \
	--out-dir "$tmp/store-out" \
	--target-dir "$tmp/mires-target")

echo "==> 5. Node.js runtime + JSON manifest + per-chunk .d.mts + package.json subpath verification"
JSON_OUT="$json_out" STORE_JSON="$store_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const islandsBuild = JSON.parse(process.env.JSON_OUT);
assert.equal(islandsBuild.schema, 2);
assert.equal(islandsBuild.package, "islands");
assert.ok(islandsBuild.manifest && islandsBuild.manifest.entries, "embedded manifest missing");
assert.ok(
  islandsBuild.dep_files.some((p) => p.endsWith(path.join("shared", "src", "lib.rs"))),
  "dep_files must track workspace path dependency shared/src/lib.rs: " + JSON.stringify(islandsBuild.dep_files)
);
assert.ok(
  islandsBuild.dep_files.some((p) => p.endsWith(path.join("fw-dom", "src", "lib.rs"))),
  "dep_files must track workspace path dependency fw-dom/src/lib.rs"
);

const chunkNames = islandsBuild.chunks.map((c) => c.name);
assert.ok(chunkNames.includes("counter"), "counter chunk missing: " + JSON.stringify(chunkNames));
assert.ok(chunkNames.includes("search"), "search chunk missing: " + JSON.stringify(chunkNames));
assert.ok(chunkNames.includes("widget"), "widget chunk missing: " + JSON.stringify(chunkNames));

const counterChunk = islandsBuild.chunks.find((c) => c.name === "counter");
assert.equal(counterChunk.kind, "entry");
assert.ok(counterChunk.path.endsWith("counter.mjs"), counterChunk.path);
assert.ok(counterChunk.dts && counterChunk.dts.endsWith("counter.d.mts"), JSON.stringify(counterChunk));

const widgetChunk = islandsBuild.chunks.find((c) => c.name === "widget");
assert.equal(widgetChunk.kind, "entry");
assert.ok(widgetChunk.path.endsWith("widget.mjs"), widgetChunk.path);
assert.ok(widgetChunk.dts && widgetChunk.dts.endsWith("widget.d.mts"), JSON.stringify(widgetChunk));

// Verify package.json subpath exports for non-shared chunks (types before import).
const pkgJson = JSON.parse(fs.readFileSync(islandsBuild.package_json, "utf8"));
assert.deepEqual(pkgJson.exports["./counter"], {
  types: "./counter.d.mts",
  import: "./counter.mjs",
  default: "./counter.mjs",
});
assert.deepEqual(pkgJson.exports["./search"], {
  types: "./search.d.mts",
  import: "./search.mjs",
  default: "./search.mjs",
});
assert.deepEqual(pkgJson.exports["./widget"], {
  types: "./widget.d.mts",
  import: "./widget.mjs",
  default: "./widget.mjs",
});
assert.equal(pkgJson.exports["./shared"], undefined, "shared internal chunk must not be a public subpath export");

// Verify external runtime shim is minified in release mode (no unminified header comments).
const shimText = fs.readFileSync(islandsBuild.runtime_file, "utf8");
assert.ok(!shimText.includes("// The subset of runtime/shim.js"), "release external shim.mjs should be minified");

// Execute auto-discovered island chunks directly in Node ESM!
const primaryMod = await import(islandsBuild.program);
primaryMod.record(17);
const counterMod = await import(counterChunk.path);
assert.deepEqual(counterMod.replace(33), [17, 1]);
assert.deepEqual(primaryMod.snapshot(), [33, 2]);
assert.equal("replace" in primaryMod, false);
assert.equal("record" in counterMod, false);
const fakeEl = { tagName: "DIV" };
const [returnedEl, counterText] = counterMod.mountCounter(fakeEl, { label: "clicks", count: 4 });
assert.strictEqual(returnedEl, fakeEl, "#[js_opaque] DomNode must pass through by JS identity");
assert.equal(counterText, "client:[clicks:5]", "--cfg web_client must be active");

// Exercise camelCase struct fields, explicit rename = "type", JsFn callbacks, and renamed enum variant fields!
let clickedEl = null;
let changedSummary = null;
const [score, nextAction] = counterMod.runCounterProps(
  fakeEl,
  {
    initialCount: 7,
    labelText: "likes",
    type: "primary",
    onClick: (el) => { clickedEl = el; },
    onChange: (summary) => { changedSummary = summary; return summary.length; },
  },
  { TAG: "SetValue", newValue: "hello", key: "title" }
);
assert.strictEqual(clickedEl, fakeEl, "JsFn onClick must receive exact DomNode identity");
assert.equal(changedSummary, "primary:likes:7", "camelCase struct fields and rename=\"type\" must map cleanly");
assert.equal(score, "primary:likes:7".length);
assert.deepEqual(nextAction, { TAG: "SetValue", newValue: "hello!", key: "title" });

const searchChunk = islandsBuild.chunks.find((c) => c.name === "search");
const searchMod = await import(searchChunk.path);
assert.equal(searchMod.latest(), 33);
primaryMod.record(45);
assert.equal(searchMod.latest(), 45);
const fakeOwner = { id: 7 };
const [returnedOwner, searchText] = searchMod.mountSearch(fakeOwner, "rust", 12);
assert.strictEqual(returnedOwner, fakeOwner, "#[js_opaque] ReactiveOwner must pass through by JS identity");
assert.equal(searchText, "[rust:12]");

// Execute chunked ES6 class from widget.mjs!
const widgetMod = await import(widgetChunk.path);
const w = new widgetMod.Widget(10);
assert.equal(w.bumpValue(5), 15);
w.free();
assert.throws(() => w.bumpValue(1), /already freed/);

// Check per-chunk .d.mts contents!
const counterDts = fs.readFileSync(counterChunk.dts, "utf8");
assert.ok(counterDts.includes("export declare function mountCounter("), counterDts);
assert.ok(counterDts.includes("export declare function runCounterProps("), counterDts);
assert.ok(!counterDts.includes("mountSearch"), "counter.d.mts must only describe counter chunk:\n" + counterDts);
assert.ok(counterDts.includes("initialCount: number"), "camelCase struct field missing:\n" + counterDts);
assert.ok(counterDts.includes("labelText: string"), "camelCase struct field missing:\n" + counterDts);
assert.ok(counterDts.includes("type: string"), "renamed field `type` missing:\n" + counterDts);
assert.ok(counterDts.includes("onClick?: ((domNode: HTMLElement) => void) | undefined"), "typed JsFn onClick missing:\n" + counterDts);
assert.ok(counterDts.includes("onChange: (value: string) => number"), "typed JsFn onChange missing:\n" + counterDts);
assert.ok(counterDts.includes("newValue: string; key: string"), "renamed enum variant fields missing:\n" + counterDts);

const widgetDts = fs.readFileSync(widgetChunk.dts, "utf8");
assert.ok(widgetDts.includes("export declare class Widget extends __MiresDisposableBase"), widgetDts);
assert.ok(widgetDts.includes("bumpValue(delta: number): number;"), widgetDts);

const searchDts = fs.readFileSync(searchChunk.dts, "utf8");
assert.ok(counterDts.includes("HTMLElement"), "explicit #[js_opaque(ts = \"HTMLElement\")] missing:\n" + counterDts);
assert.ok(searchDts.includes("unique symbol"), "branded #[js_opaque] unique symbol missing:\n" + searchDts);
assert.ok(counterDts.includes("export type BadgeData ="), "short type name BadgeData missing:\n" + counterDts);
assert.ok(!counterDts.includes("SharedBadgeData"), "legacy full-path SharedBadgeData leaked:\n" + counterDts);
assert.ok(counterDts.includes("Mounts the counter island"), "JSDoc from /// missing:\n" + counterDts);

const islandsDts = fs.readFileSync(islandsBuild.dts, "utf8");
assert.ok(!islandsDts.includes("mountCounter"), "chunk-only export must not leak into primary islands.d.mts:\n" + islandsDts);

// Execute store-lib (JsFn return & array/Option parenthesization, camelCase class, skip, async methods, Symbol.dispose)
const storeBuild = JSON.parse(process.env.STORE_JSON);
const storeMod = await import(storeBuild.program);
const add10 = storeMod.makeAdder(10);
assert.equal(typeof add10, "function");
assert.equal(add10(32), 42);

const counter = storeMod.makeCounter(5);
assert.equal(typeof counter, "function");
assert.equal(counter(2), 7);
assert.equal(counter(3), 10);

const [piped, firstStep] = storeMod.applyPipeline(3, [(x) => x * 2, (x) => x + 1]);
assert.equal(piped, 7);
assert.equal(typeof firstStep, "function");
assert.equal(firstStep(5), 10);

const s = new storeMod.Store({ label: "items", count: 2 });
assert.equal(s.addItem(3), "[items:5]");
assert.equal(typeof s.rustOnlySecret, "undefined", "#[js_export(skip)] method must not be exported");
assert.equal(typeof s.rust_only_secret, "undefined", "#[js_export(skip)] method must not be exported");
assert.equal(await storeMod.Store.fetchBanner("v1"), "v1:ready");
assert.equal(await s.intoFinalSummary(), "[items:5]");
assert.throws(() => s.addItem(1), /already freed/);

const s2 = new storeMod.Store({ label: "disp", count: 1 });
if (typeof Symbol.dispose !== "undefined") {
  s2[Symbol.dispose]();
  assert.throws(() => s2.addItem(1), /already freed/);
}

const storeDts = fs.readFileSync(storeBuild.dts, "utf8");
assert.ok(storeDts.includes("export declare function makeAdder(offset: number): (value: number) => number;"), storeDts);
assert.ok(storeDts.includes("((value: number) => number)[]"), "parenthesized fn array type missing:\n" + storeDts);
assert.ok(storeDts.includes("((value: number) => number) | undefined"), "parenthesized optional fn type missing:\n" + storeDts);
assert.ok(storeDts.includes("__MiresDisposableBase"), "conditional Symbol.dispose base missing from .d.mts:\n" + storeDts);
assert.ok(storeDts.includes("export declare class Store extends __MiresDisposableBase"), "Store must extend __MiresDisposableBase:\n" + storeDts);
assert.ok(storeDts.includes("addItem("), "camelCase method addItem missing:\n" + storeDts);
assert.ok(storeDts.includes("static fetchBanner("), "async static method missing:\n" + storeDts);
assert.ok(storeDts.includes("intoFinalSummary(): Promise<string>;"), "async consuming method missing:\n" + storeDts);
assert.ok(!storeDts.includes("rustOnlySecret") && !storeDts.includes("rust_only_secret"), "skipped method leaked into .d.mts:\n" + storeDts);
assert.ok(storeDts.includes("Increments the store counter"), "method JSDoc missing:\n" + storeDts);

console.log("FRAMEWORK_SDK_E2E_NODE_OK");
EOF

echo "==> Checking split dev output with the inline runtime and chunk-first imports"
inline_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p islands \
	--profile dev \
	--runtime inline \
	--npm \
	--cfg web_client \
	--message-format json \
	--out-dir "$tmp/islands-inline" \
	--target-dir "$tmp/mires-target")

INLINE_JSON="$inline_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";

const build = JSON.parse(process.env.INLINE_JSON);
const pkg = JSON.parse(fs.readFileSync(build.package_json, "utf8"));
for (const chunk of build.chunks.filter(c => c.kind === "shared")) {
  assert.equal(pkg.exports["./" + chunk.name], undefined, "private chunk leaked to npm exports");
}
const load = name => import(build.chunks.find(c => c.name === name).path);
const runtime = build.manifest.entries["shared.runtime"].program;
assert.deepEqual(Object.keys(await load("shared.runtime")), build.manifest.artifacts[runtime].exports);
const counter = await load("counter");
assert.deepEqual(counter.replace(1), [0, 0]);
const search = await load("search");
assert.equal(search.latest(), 1);
const primary = await import(build.program);
// Grow the same Vec through both modules, exercising the runtime's allocation tables.
for (let i = 2; i <= 64; i += 2) {
  primary.record(i);
  assert.deepEqual(counter.replace(i + 1), [i, i]);
}
assert.deepEqual(primary.snapshot(), [65, 65]);
assert.equal(search.latest(), 65);
assert.equal(counter.mountCounter({}, { label: "count", count: 1 })[1], "client:[count:2]");
EOF

if [ -n "$tsc_bin" ]; then
	echo "==> 6. TypeScript strict nodenext verification (main + per-chunk .d.mts) ($tsc_bin)"
	cat >"$tmp/check.mts" <<'EOF'
import { mountCounter, runCounterProps } from "./islands-out/counter.mjs";
import type { BadgeData, CounterProps, UiAction } from "./islands-out/counter.mjs";
import { mountSearch } from "./islands-out/search.mjs";
import type { ReactiveOwner } from "./islands-out/search.mjs";
import { Widget } from "./islands-out/widget.mjs";
import { makeAdder, makeCounter, applyPipeline, Store } from "./store-out/store_lib.mjs";

const data: BadgeData = { label: "ts", count: 1 };
declare const el: HTMLElement;
declare const owner: ReactiveOwner;

const [el2, txt]: [HTMLElement, string] = mountCounter(el, data);
const props: CounterProps = {
  initialCount: 1,
  labelText: "ok",
  type: "btn",
  onClick: (node: HTMLElement) => { console.log(node.tagName); },
  onChange: (text: string) => text.length,
};
const action: UiAction = { TAG: "SetValue", newValue: "hi", key: "k" };
const [score, nextAction]: [number, UiAction] = runCounterProps(el, props, action);
const [owner2, q]: [ReactiveOwner, string] = mountSearch(owner, "ok", 2);
const widget = new Widget(4);
const bumped: number = widget.bumpValue(2);
widget.free();

const fn: (x: number) => number = makeAdder(5);
const sum: number = fn(3);
const ctr: (d: number) => number = makeCounter(1);
const ticked: number = ctr(4);
const [piped, first]: [number, ((x: number) => number) | undefined] = applyPipeline(1, [fn]);
const store = new Store(data);
const badge: string = store.addItem(1);
const banner: Promise<string> = Store.fetchBanner("hi");
const summary: Promise<string> = store.intoFinalSummary();
store.free();
console.log(el2, txt, score, nextAction, owner2, q, bumped, sum, ticked, piped, first, badge, banner, summary);
EOF
	"$tsc_bin" --noEmit --strict --lib es2022,dom --module nodenext --moduleResolution nodenext "$tmp/check.mts"

	# Also verify TS 5.2+ esnext.disposable compatibility (Store & chunked Widget satisfy Disposable).
	cat >"$tmp/disposable.d.ts" <<'EOF'
interface SymbolConstructor {
  readonly dispose: unique symbol;
}
interface Disposable {
  [Symbol.dispose](): void;
}
EOF
	cat >"$tmp/check-disposable.mts" <<'EOF'
import { Store } from "./store-out/store_lib.mjs";
import { Widget } from "./islands-out/widget.mjs";
const s = new Store({ label: "disp", count: 0 });
const w = new Widget(1);
const d1: Disposable = s;
const d2: Disposable = w;
s[Symbol.dispose]();
w[Symbol.dispose]();
console.log(d1, d2);
EOF
	"$tsc_bin" --noEmit --strict --lib es2022,dom --module nodenext --moduleResolution nodenext "$tmp/disposable.d.ts" "$tmp/check-disposable.mts"
	echo "FRAMEWORK_SDK_E2E_TSC_OK"
else
	echo "warning: tsc not found; skipped TypeScript check" >&2
fi

echo "=== FRAMEWORK SDK E2E PASSED ==="
