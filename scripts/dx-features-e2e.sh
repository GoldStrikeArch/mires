#!/usr/bin/env bash
# End-to-end verification of DX & correctness features:
#   1. `mires::js!{}` explicit `#{expr}` holes, reserved JS keys (`class`), raw templates, `Into<JsValue>`
#   2. `mires-std` const `panic!("...")` & `panic!("{}", msg)` (unblocking chrono-style `const fn` crates)
#   3. Type-attached `js_bindings! { pub type ...; impl ... { ... } }` (constructor, methods, getter/setter, static)
#   4. Dev-mode `overflow-checks=on`, `debug-assertions=on`, and `#[js_export]` `TypeError` boundary checks vs release
#   5. Dependency crate `--reexport` / `[package.metadata.mires] reexport`, crate-local `./helper.js` copying,
#      and clear `wasm-bindgen` link diagnostics.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "dx-features-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked' from the repository root)" >&2
	exit 1
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

ws="$tmp/dx-ws"
mkdir -p "$ws/dep-ui/src" "$ws/app/src" "$ws/wbg-fail/src"

cat >"$ws/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = ["dep-ui", "app", "wbg-fail"]
EOF

cat >"$ws/dep-ui/Cargo.toml" <<EOF
[package]
name = "dep-ui"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
EOF

cat >"$ws/dep-ui/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;

/// Exported from a dependency crate and preserved via `[package.metadata.mires] reexport`.
#[js_export(rename_all = "camelCase")]
pub fn dep_badge(label: &str, count: i32) -> String {
    format!("[dep:{label}={count}]")
}
EOF

cat >"$ws/app/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
dep-ui = { path = "../dep-ui" }
mires = { path = "$root/mires" }

[package.metadata.mires]
reexport = ["dep-ui"]
EOF

cat >"$ws/app/helper.js" <<'EOF'
export function decorate(tag, n) {
  return `<${tag}>${n}</${tag}>`;
}

export class Meter {
  constructor(initial) {
    this._value = initial;
  }
  get value() {
    return this._value;
  }
  set value(next) {
    this._value = next;
  }
  add(delta) {
    this._value += delta;
    return this._value;
  }
  static fromDouble(n) {
    return new Meter(n * 2);
  }
}
EOF

cat >"$ws/app/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;
// Keep dep_ui linked so its #[js_export] items enter the link graph.
pub use dep_ui::dep_badge as _keep_dep_ui;

js_bindings! {
    module = "./helper.js";

    #[js(call = "decorate")]
    fn helper_decorate(tag: &str, n: i32) -> JsString;

    pub type Meter;

    impl Meter {
        #[js(constructor)]
        pub fn new(initial: i32) -> Self;

        #[js(getter)]
        pub fn value(&self) -> i32;

        #[js(setter)]
        pub fn set_value(&self, next: i32);

        pub fn add(&self, delta: i32) -> i32;

        #[js(static_method = "fromDouble")]
        pub fn from_double(n: i32) -> Self;
    }
}

pub const fn checked_day(day: u32) -> u32 {
    if day == 0 {
        panic!("day must be non-zero");
    }
    if day > 31 {
        let msg = "day out of range";
        panic!("{}", msg);
    }
    day
}

#[js_export(rename_all = "camelCase")]
pub struct UserInput {
    pub user_name: String,
    pub age: u32,
}

#[js_export(rename_all = "camelCase")]
pub fn exercise_js_macro(cls: &str, a: i32, b: i32) -> JsValue {
    let tpl = js!(r#"`${#{a}}+${#{b}}=${#{a + b}}`"#);
    js!({
        class: #{cls},
        sum: #{a + b},
        tpl: #{tpl},
        ok: #{true}
    })
}

#[js_export(rename_all = "camelCase")]
pub fn exercise_type_bindings_and_local_asset(tag: &str, start: i32) -> (JsString, i32, i32) {
    let m = Meter::new(start);
    let after_add = m.add(5);
    m.set_value(after_add + 10);
    let m2 = Meter::from_double(m.value());
    let decorated = helper_decorate(tag, m2.value());
    (decorated, m.value(), m2.value())
}

#[js_export(rename_all = "camelCase")]
pub fn exercise_const_panic(day: u32) -> u32 {
    const VALID_DAY: u32 = checked_day(15);
    checked_day(day) + VALID_DAY
}

#[js_export(rename_all = "camelCase")]
pub fn add_checked(a: i32, b: i32) -> i32 {
    a + b
}

#[js_export(rename_all = "camelCase")]
pub fn check_debug_assert(flag: bool) -> bool {
    debug_assert!(flag, "debug assertion tripped");
    flag
}

#[js_export(rename_all = "camelCase")]
pub fn greet_user(user: UserInput) -> String {
    format!("{}:{}", user.user_name, user.age)
}
EOF

cat >"$ws/wbg-fail/Cargo.toml" <<EOF
[package]
name = "wbg-fail"
version = "0.1.0"
edition = "2021"
publish = false
EOF

cat >"$ws/wbg-fail/src/lib.rs" <<'EOF'
extern "C" {
    fn __wbg_alert_1234(ptr: i32);
}

#[no_mangle]
pub extern "C" fn trigger() {
    unsafe {
        __wbg_alert_1234(1);
    }
}
EOF

echo "==> 1. Building app in dev mode (overflow-checks, debug-assertions, boundary-checks, reexport, local JS asset)"
dev_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p app \
	--message-format json \
	--out-dir "$tmp/out-dev" \
	--target-dir "$tmp/target")

echo "==> 2. Building app in release mode (checks off)"
rel_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p app \
	--release \
	--message-format json \
	--out-dir "$tmp/out-rel" \
	--target-dir "$tmp/target")

echo "==> 3. Verifying dev + release ESM behavior, boundary TypeErrors, overflow checks, reexports & local assets"
DEV_JSON="$dev_json" REL_JSON="$rel_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const devReport = JSON.parse(process.env.DEV_JSON);
const relReport = JSON.parse(process.env.REL_JSON);

// Local ./helper.js copied next to output and tracked in dep_files (not external_imports).
assert.ok(fs.existsSync(path.join(devReport.out_dir, "helper.js")), "helper.js must be copied to dev out_dir");
assert.ok(fs.existsSync(path.join(relReport.out_dir, "helper.js")), "helper.js must be copied to rel out_dir");
assert.ok(!devReport.external_imports.includes("./helper.js"), "local ./helper.js must not be in external_imports");
assert.ok(
  devReport.dep_files.some((p) => p.endsWith("helper.js")),
  "helper.js must be tracked in dep_files: " + JSON.stringify(devReport.dep_files)
);

const devMod = await import(devReport.program);
const relMod = await import(relReport.program);

for (const [label, mod] of [["dev", devMod], ["release", relMod]]) {
  // 1. js! explicit holes + reserved `class` key + raw template literal
  const obj = mod.exerciseJsMacro("btn primary", 20, 22);
  assert.deepEqual(obj, { class: "btn primary", sum: 42, tpl: "20+22=42", ok: true }, `${label}: js! mismatch`);

  // 2. Type-attached js_bindings! + copied ./helper.js
  const [decorated, mVal, m2Val] = mod.exerciseTypeBindingsAndLocalAsset("span", 7);
  assert.equal(mVal, 22, `${label}: Meter getter/setter/add`);
  assert.equal(m2Val, 44, `${label}: Meter static fromDouble`);
  assert.equal(decorated, "<span>44</span>", `${label}: local ./helper.js decorate`);

  // 3. const fn panic! works at compile time (VALID_DAY) and runtime
  assert.equal(mod.exerciseConstPanic(10), 25, `${label}: const fn valid path`);
  assert.throws(() => mod.exerciseConstPanic(0), /day must be non-zero/, `${label}: const fn literal panic`);
  const expectedDisplayPanic = label === "dev" ? /day out of range/ : /panicked/;
  assert.throws(() => mod.exerciseConstPanic(99), expectedDisplayPanic, `${label}: const fn display panic`);

  // 4. Dependency crate #[js_export] preserved via [package.metadata.mires] reexport
  assert.equal(typeof mod.depBadge, "function", `${label}: reexported depBadge missing`);
  assert.equal(mod.depBadge("ok", 3), "[dep:ok=3]", `${label}: depBadge result`);

  // 5. Normal struct call works in both modes
  assert.equal(mod.greetUser({ userName: "ada", age: 36 }), "ada:36");
}

// 6. Dev-mode overflow checks, debug assertions, and #[js_export] TypeError boundary validation!
assert.throws(() => devMod.addChecked(2147483647, 1), /overflow/i, "dev build must panic on i32 overflow");
assert.throws(() => devMod.checkDebugAssert(false), /debug assertion tripped/, "dev build must run debug_assert!");
assert.throws(() => devMod.addChecked("not-a-number", 1), TypeError, "dev build must throw TypeError on bad i32");
assert.throws(() => devMod.greetUser({ userName: 123, age: 1 }), TypeError, "dev build must throw TypeError on bad struct field");
assert.throws(() => devMod.greetUser(null), TypeError, "dev build must throw TypeError on null struct");

// 7. Release-mode elides overflow checks & debug assertions, while keeping boundary validation ON by default!
assert.equal(relMod.addChecked(2147483647, 1), -2147483648, "release build wraps on i32 overflow");
assert.equal(relMod.checkDebugAssert(false), false, "release build elides debug_assert!");
assert.throws(() => relMod.addChecked("not-a-number", 1), TypeError, "release build must throw TypeError on bad i32 by default");
assert.throws(() => relMod.greetUser({ userName: 123, age: 1 }), TypeError, "release build must throw TypeError on bad struct field by default");
assert.throws(() => relMod.greetUser(null), TypeError, "release build must throw TypeError on null struct by default");

// 8. Reexported depBadge is in .d.mts
const devDts = fs.readFileSync(devReport.dts, "utf8");
assert.ok(devDts.includes("export declare function depBadge("), "depBadge missing from .d.mts:\n" + devDts);

console.log("DX_FEATURES_E2E_NODE_OK");
EOF

echo "==> 4. Verifying wasm-bindgen link diagnostic"
set +e
wbg_out=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p wbg-fail \
	--out-dir "$tmp/out-wbg" \
	--target-dir "$tmp/target" 2>&1)
wbg_rc=$?
set -e
if [ "$wbg_rc" -eq 0 ]; then
	echo "ERROR: expected wbg-fail build to fail with wasm-bindgen diagnostic" >&2
	exit 1
fi
echo "$wbg_out" | grep -q "wasm-bindgen" || {
	echo "ERROR: expected wasm-bindgen diagnostic, got:" >&2
	echo "$wbg_out" >&2
	exit 1
}
echo "DX_FEATURES_WBG_DIAGNOSTIC_OK"
echo "=== DX FEATURES E2E PASSED ==="
