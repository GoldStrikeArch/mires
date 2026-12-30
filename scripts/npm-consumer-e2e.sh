#!/usr/bin/env bash
# End-to-end clean-consumer npm tarball verification:
#   1. Verify `cargo-mires build --npm` rejects non-portable app-local `@/...` imports
#      and fails closed on raw `.tsx` local assets when no JS bundler is installed.
#   2. Build a real Rust library + React component crate with `--release --npm --verify` containing:
#        - `Option<u32>` without `skip_if_none` (own key emitted as `undefined`)
#        - `Option<String>` with `#[js_export(skip_if_none)]` (key omitted on `None`)
#        - `&[u32]` export accepting both `Uint32Array` and `number[]` under strict TS + Node
#        - A multi-file local `.mjs` asset graph (`./helper.mjs` -> `./leaf.mjs`)
#        - A server-safe `chunk = "logic"` export alongside a `"use client"` React entry with `RestProps`
#   3. Pack and verify a real `.tgz` tarball with `cargo mires pack --verify`.
#   4. Unpack the tarball into an isolated consumer directory with ZERO Cargo/Rust files and
#      `CARGO`/`RUSTC` unset, verify `"use client"` separation, type-check with
#      `tsc --noEmit --strict --exactOptionalPropertyTypes` (including `@ts-expect-error` on
#      the `"overflow" in line` counterexample), and execute both subpaths live in Node.js.

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
tsc_bin="$root/node_modules/.bin/tsc"

if [ ! -x "$cargo_mires" ]; then
	echo "npm-consumer-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked')" >&2
	exit 1
fi

if [ ! -x "$tsc_bin" ]; then
	echo "npm-consumer-e2e.sh: missing $tsc_bin (run 'npm ci --ignore-scripts')" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

target_dir="$tmp/target"
mkdir -p "$target_dir"

echo "==> [npm-consumer-e2e] 1/4: Verify --npm rejects app-local @/... alias imports"
bad_dir="$tmp/bad_alias_pkg"
mkdir -p "$bad_dir/src"
cat >"$bad_dir/Cargo.toml" <<EOF
[package]
name = "bad_alias_pkg"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
EOF
cp "$root/Cargo.lock" "$bad_dir/Cargo.lock"
cat >"$bad_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;

js_bindings! {
    #[js(module = "@/components/Widgets", call = "formatWidget")]
    fn format_widget(name: &str) -> JsString;
}

#[js_export]
pub fn render_widget(name: &str) -> String {
    format_widget(name).to_rust_string()
}
EOF

set +e
bad_out=$("$cargo_mires" build \
	--manifest-path "$bad_dir/Cargo.toml" \
	--release \
	--npm \
	--out-dir "$tmp/out-bad" \
	--target-dir "$target_dir" \
	--mires-root "$root" 2>&1)
bad_status=$?
set -e
if [ "$bad_status" -eq 0 ]; then
	echo "npm-consumer-e2e.sh: expected --npm build with '@/components/Widgets' to fail" >&2
	exit 1
fi
if ! printf '%s\n' "$bad_out" | grep -q '@/components/Widgets' \
	|| ! printf '%s\n' "$bad_out" | grep -q 'non-portable' \
	|| ! printf '%s\n' "$bad_out" | grep -q 'app-local path alias'; then
	echo "npm-consumer-e2e.sh: expected portable npm import rejection for '@/components/Widgets' (non-portable / app-local path alias), got:" >&2
	printf '%s\n' "$bad_out" >&2
	exit 1
fi
echo "NPM_NON_PORTABLE_REJECT_OK"

echo "==> [npm-consumer-e2e] 1b/4: Verify --npm fails closed on raw .tsx when unbundled"
raw_tsx_dir="$tmp/raw_tsx_pkg"
out_raw_tsx="$tmp/out-raw-tsx"
mkdir -p "$raw_tsx_dir/src"
cat >"$raw_tsx_dir/Cargo.toml" <<EOF
[package]
name = "raw_tsx_pkg"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
EOF
cp "$root/Cargo.lock" "$raw_tsx_dir/Cargo.lock"
cat >"$raw_tsx_dir/src/widget.tsx" <<'EOF'
export function RawWidget() {
  return <span data-raw="true">raw</span>;
}
EOF
cat >"$raw_tsx_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires_react::prelude::*;

extern_components! {
    module = "./widget.tsx";
    pub fn RawWidget();
}

#[component(export)]
pub fn RawWidgetHost() -> Element {
    rsx! { <RawWidget /> }
}
EOF

set +e
raw_tsx_out=$(
	cd "$raw_tsx_dir" && "$cargo_mires" build \
		--manifest-path "$raw_tsx_dir/Cargo.toml" \
		--release \
		--npm \
		--verify \
		--out-dir "$out_raw_tsx" \
		--target-dir "$target_dir" \
		--mires-root "$root" 2>&1
)
raw_tsx_status=$?
set -e
if [ "$raw_tsx_status" -eq 0 ]; then
	echo "npm-consumer-e2e.sh: expected unbundled raw .tsx --npm build to fail closed" >&2
	exit 1
fi
if ! printf '%s\n' "$raw_tsx_out" | grep -q 'cannot compile local TS/TSX/JSX assets'; then
	echo "npm-consumer-e2e.sh: expected bundler-required failure for unbundled raw .tsx, got:" >&2
	printf '%s\n' "$raw_tsx_out" >&2
	exit 1
fi
if [ -e "$out_raw_tsx/package.json" ] || [ -e "$out_raw_tsx/widget.tsx" ]; then
	echo "npm-consumer-e2e.sh: failed raw .tsx build must not leave package.json or raw widget.tsx behind" >&2
	exit 1
fi
echo "NPM_RAW_TSX_FAIL_CLOSED_OK"

echo "==> [npm-consumer-e2e] 2/4: Build portable Rust+React package with --release --npm --verify (including ./helper.mjs -> ./leaf.mjs)"
pkg_dir="$tmp/demo_npm_pkg"
out_pkg="$tmp/out-pkg"
mkdir -p "$pkg_dir/src"
cat >"$pkg_dir/leaf.mjs" <<'EOF'
export function decorateLeaf(text) {
  return `[leaf:${text}]`;
}
EOF
cat >"$pkg_dir/helper.mjs" <<'EOF'
import { decorateLeaf } from "./leaf.mjs";

export function formatWithHelper(text) {
  return decorateLeaf(text.trim());
}
EOF
cat >"$pkg_dir/Cargo.toml" <<EOF
[package]
name = "demo-npm-pkg"
version = "0.1.0"
edition = "2021"
description = "Clean-consumer npm packaging E2E fixture"
license = "MIT"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }

[package.metadata.mires]
format = "esm"
dts = true
npm = true
use-client = true
EOF
cp "$root/Cargo.lock" "$pkg_dir/Cargo.lock"
cat >"$pkg_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;
use mires_react::prelude::*;

js_bindings! {
    #[js(module = "./helper.mjs", call = "formatWithHelper")]
    fn format_with_helper(text: &str) -> JsString;
}

#[js_export(name = "decorateText", chunk = "logic")]
pub fn decorate_text(text: &str) -> String {
    format_with_helper(text).to_rust_string()
}

#[js_export]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinePreview {
    pub text: String,
    pub overflow: Option<u32>,
    #[js_export(skip_serializing_if_none)]
    pub note: Option<String>,
}

#[js_export(name = "preview", chunk = "logic")]
pub fn preview(text: &str, max_len: usize) -> LinePreview {
    let char_count = text.chars().count();
    if char_count <= max_len {
        LinePreview {
            text: text.to_owned(),
            overflow: None,
            note: None,
        }
    } else {
        let clipped: String = text.chars().take(max_len).collect();
        let excess = u32::try_from(char_count - max_len).unwrap_or(u32::MAX);
        LinePreview {
            text: clipped,
            overflow: Some(excess),
            note: Some("trimmed".to_owned()),
        }
    }
}

#[js_export(name = "sumU32", chunk = "logic")]
pub fn sum_u32(xs: &[u32]) -> u32 {
    xs.iter().copied().sum()
}

#[component(export)]
pub fn RestActionButton(
    label: String,
    on_press: Option<Callback<String>>,
    #[props(html = "button")] rest: RestProps,
) -> Element {
    let (clicks, set_clicks) = use_state(|| 0_i32);
    let click_label = label.clone();
    let display = format!("{label}:{}", clicks.get());
    rsx! {
        <button
            {...rest}
            type="button"
            on_click={move |_| {
                set_clicks.update(|n| *n + 1);
                if let Some(cb) = on_press {
                    cb.emit(click_label.clone());
                }
            }}
        >
            {display}
        </button>
    }
}
EOF

"$cargo_mires" build \
	--manifest-path "$pkg_dir/Cargo.toml" \
	--release \
	--npm \
	--verify \
	--out-dir "$out_pkg" \
	--target-dir "$target_dir" \
	--mires-root "$root"

for expected_asset in helper.mjs leaf.mjs package.json; do
	if [ ! -f "$out_pkg/$expected_asset" ]; then
		echo "npm-consumer-e2e.sh: expected $expected_asset in $out_pkg" >&2
		exit 1
	fi
done
echo "NPM_BUILD_VERIFY_OK"

echo "==> [npm-consumer-e2e] 3/4: Pack and verify tarball via cargo mires pack --verify"
out_pack="$tmp/out-pack"
consumer_dir="$tmp/clean-consumer"
mkdir -p "$consumer_dir/node_modules/demo-npm-pkg"

"$cargo_mires" pack \
	--verify \
	--manifest-path "$pkg_dir/Cargo.toml" \
	--out-dir "$out_pack" \
	--target-dir "$target_dir" \
	--mires-root "$root"

tarball_path=$(find "$out_pack" -maxdepth 1 -type f -name '*.tgz' | head -n 1)
if [ -z "$tarball_path" ] || [ ! -f "$tarball_path" ]; then
	echo "npm-consumer-e2e.sh: cargo mires pack --verify failed to create a .tgz tarball in $out_pack" >&2
	exit 1
fi
tar -xzf "$tarball_path" --strip-components=1 -C "$consumer_dir/node_modules/demo-npm-pkg"
echo "NPM_PACK_VERIFY_OK"

# Install zero-network React 19 runtime + @types/react in the clean consumer directory.
mkdir -p \
	"$consumer_dir/node_modules/react" \
	"$consumer_dir/node_modules/@types/react"

cat >"$consumer_dir/node_modules/react/package.json" <<'EOF'
{
  "name": "react",
  "version": "19.0.0",
  "type": "module",
  "exports": {
    ".": "./index.mjs",
    "./jsx-runtime": "./jsx-runtime.mjs",
    "./compiler-runtime": "./compiler-runtime.mjs"
  }
}
EOF
cat >"$consumer_dir/node_modules/react/index.mjs" <<'EOF'
let activeInst = null;
let cursor = 0;

export function __withInstance(inst, fn) {
  const prevInst = activeInst;
  const prevCursor = cursor;
  activeInst = inst;
  cursor = 0;
  try {
    return fn();
  } finally {
    activeInst = prevInst;
    cursor = prevCursor;
  }
}

export function __nextHook(init) {
  const idx = cursor++;
  if (idx >= activeInst.hooks.length) {
    activeInst.hooks.push(init());
  }
  return activeInst.hooks[idx];
}

export function useState(init) {
  const slot = __nextHook(() => ({
    value: typeof init === "function" ? init() : init,
  }));
  const inst = activeInst;
  return [
    slot.value,
    (next) => {
      slot.value = typeof next === "function" ? next(slot.value) : next;
      if (inst.onUpdate) inst.onUpdate();
    },
  ];
}
export function useRef(v) { return __nextHook(() => ({ current: v })); }
export function useMemo(fn) { return fn(); }
export function useCallback(fn) { return fn; }
export function useId() { return ":r0:"; }
export function useEffect() {}
export function useLayoutEffect() {}
EOF
cat >"$consumer_dir/node_modules/react/compiler-runtime.mjs" <<'EOF'
import { __nextHook } from "./index.mjs";
const SENTINEL = Symbol.for("react.memo_cache_sentinel");
export function c(size) {
  return __nextHook(() => new Array(size).fill(SENTINEL));
}
EOF
cat >"$consumer_dir/node_modules/react/jsx-runtime.mjs" <<'EOF'
export const Fragment = Symbol.for("react.fragment");
const EL = Symbol.for("react.transitional.element");
export function jsx(type, props, key) {
  return { $$typeof: EL, type, key: key === undefined ? null : String(key), props: props ?? {} };
}
export const jsxs = jsx;
export const jsxDEV = jsx;
EOF

cat >"$consumer_dir/node_modules/@types/react/package.json" <<'EOF'
{
  "name": "@types/react",
  "version": "19.0.0",
  "types": "index.d.ts",
  "exports": {
    ".": { "types": "./index.d.ts" },
    "./jsx-runtime": { "types": "./jsx-runtime.d.ts" }
  }
}
EOF
cat >"$consumer_dir/node_modules/@types/react/index.d.ts" <<'EOF'
export type ReactNode = ReactElement<any> | string | number | boolean | null | undefined;
export interface ReactElement<P = any, T = any> {
  type: T;
  props: P;
  key: string | null;
}
export type Ref<T> = ((instance: T | null) => void) | { current: T | null } | null;
export interface RefAttributes<T> {
  ref?: Ref<T> | undefined;
}
export interface HTMLAttributes<T> {
  id?: string | undefined;
  className?: string | undefined;
  "aria-label"?: string | undefined;
  onPointerEnter?: ((ev: any) => void) | undefined;
  children?: ReactNode;
}
export interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> {
  disabled?: boolean | undefined;
  type?: "submit" | "reset" | "button" | undefined;
}
export namespace JSX {
  export interface Element extends ReactElement<any> {}
  export interface IntrinsicAttributes {
    key?: string | number | null;
  }
  export interface IntrinsicElements {
    [elemName: string]: any;
  }
}
EOF
cat >"$consumer_dir/node_modules/@types/react/jsx-runtime.d.ts" <<'EOF'
import type { JSX, ReactElement } from "./index.js";
export { JSX };
export declare function jsx(type: any, props: any, key?: any): ReactElement;
export declare function jsxs(type: any, props: any, key?: any): ReactElement;
EOF

cat >"$consumer_dir/package.json" <<'EOF'
{
  "name": "clean-consumer",
  "private": true,
  "type": "module"
}
EOF

cat >"$consumer_dir/tsconfig.json" <<'EOF'
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "strict": true,
    "exactOptionalPropertyTypes": true,
    "jsx": "react-jsx",
    "noEmit": true
  },
  "include": ["check.tsx"]
}
EOF

cat >"$consumer_dir/check.tsx" <<'EOF'
import { RestActionButton } from "demo-npm-pkg";
import { decorateText, preview, sumU32, type LinePreview } from "demo-npm-pkg/logic";

const line: LinePreview = preview("coffee", 10);
const decorated: string = decorateText("  coffee  ");
const sumFromTypedArray: number = sumU32(new Uint32Array([1, 2, 3]));
const sumFromArray: number = sumU32([1, 2, 3]);
void decorated;
void sumFromTypedArray;
void sumFromArray;

// Sound check: explicit undefined guard passes under --exactOptionalPropertyTypes.
if (line.overflow !== undefined) {
  const fixed: string = line.overflow.toFixed(0);
  void fixed;
}

// Sound check: `skip_if_none` omits key on None, so `"note" in line` safely narrows to `string`.
if ("note" in line) {
  const upper: string = line.note.toUpperCase();
  void upper;
}

// Regression check for Option<T> without skip_if_none: presence check MUST NOT narrow away undefined!
if ("overflow" in line) {
  // @ts-expect-error overflow is number | undefined even when the own key is present
  const unsafeExcess: number = line.overflow;
  void unsafeExcess;
}

const el = (
  <RestActionButton
    label="Order"
    aria-label="Order coffee"
    data-state="ready"
    disabled={false}
    onPress={(s: string) => { void s.toUpperCase(); }}
  />
);
void el;
EOF

echo "==> [npm-consumer-e2e] 4/4: Run strict tsc (--exactOptionalPropertyTypes) and live Node execution without Cargo"
(
	cd "$consumer_dir"
	env -u CARGO -u RUSTC "$tsc_bin" -p "$consumer_dir/tsconfig.json"
)
echo "CLEAN_CONSUMER_TSC_OK"

cat >"$consumer_dir/run.mjs" <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { __withInstance } from "react";
import { RestActionButton } from "demo-npm-pkg";
import { decorateText, preview, sumU32 } from "demo-npm-pkg/logic";

const pkgRoot = path.resolve("node_modules/demo-npm-pkg");
const pkgJson = JSON.parse(fs.readFileSync(path.join(pkgRoot, "package.json"), "utf8"));
const mainCode = fs.readFileSync(path.join(pkgRoot, pkgJson.exports["."].import), "utf8");
const logicCode = fs.readFileSync(path.join(pkgRoot, pkgJson.exports["./logic"].import), "utf8");

assert.ok(pkgJson.files.includes("helper.mjs"), `expected helper.mjs in files: ${JSON.stringify(pkgJson.files)}`);
assert.ok(pkgJson.files.includes("leaf.mjs"), `expected leaf.mjs in files: ${JSON.stringify(pkgJson.files)}`);
assert.ok(fs.existsSync(path.join(pkgRoot, "helper.mjs")), "expected helper.mjs unpacked from tarball");
assert.ok(fs.existsSync(path.join(pkgRoot, "leaf.mjs")), "expected leaf.mjs unpacked from tarball");
assert.equal(decorateText("  coffee  "), "[leaf:coffee]");

assert.ok(mainCode.startsWith('"use client";\n'), "React entry must start with \"use client\"");
assert.ok(!logicCode.includes("use client"), "server-safe ./logic chunk must not carry \"use client\"");

const shortLine = preview("coffee", 10);
assert.equal(shortLine.text, "coffee");
assert.equal("overflow" in shortLine, true);
assert.equal(shortLine.overflow, undefined);
assert.equal("note" in shortLine, false, "skip_if_none must omit None key at runtime");

const longLine = preview("espresso-roast", 8);
assert.equal(longLine.text, "espresso");
assert.equal(longLine.overflow, 6);
assert.equal(longLine.note, "trimmed");
assert.equal(sumU32(new Uint32Array([1, 2, 3])), 6);
assert.equal(sumU32([1, 2, 3]), 6);

// Render the packaged React component with forwarded RestProps + state updates.
const pressed = [];
let rendered = null;
const inst = {
  hooks: [],
  onUpdate: () => {
    rendered = __withInstance(inst, () =>
      RestActionButton({
        label: "Buy",
        onPress: (s) => pressed.push(s),
        "aria-label": "Buy coffee",
        "data-state": "open",
        disabled: false,
      })
    );
  },
};
inst.onUpdate();
assert.equal(rendered.type, "button");
assert.equal(rendered.props["aria-label"], "Buy coffee");
assert.equal(rendered.props["data-state"], "open");
assert.equal(rendered.props.children, "Buy:0");
assert.equal("label" in rendered.props, false);

rendered.props.onClick({});
assert.deepEqual(pressed, ["Buy"]);
assert.equal(rendered.props.children, "Buy:1");
console.log("CLEAN_CONSUMER_RUNTIME_OK");
EOF

(
	cd "$consumer_dir"
	env -u CARGO -u RUSTC node "$consumer_dir/run.mjs"
)

echo "==> [npm-consumer-e2e] 5/5: Verify --npm selective staging (import.meta.url), symlink dedup, and CJS namespace exports"
# 5a. Selective --out-dir . staging preserves import.meta.url sibling access and leaves source helpers untouched.
pkg_url_dir="$tmp/npm_package_url"
mkdir -p "$pkg_url_dir/src"
cat >"$pkg_url_dir/Cargo.toml" <<EOF
[package]
name = "alpha_url"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
EOF
cp "$root/Cargo.lock" "$pkg_url_dir/Cargo.lock"
cat >"$pkg_url_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires::prelude::*;
js_bindings! {
    module = "./helper.mjs";
    #[js(call = "value")]
    fn read_helper() -> u32;
}
js_bindings! {
    module = "./shared.mjs";
    #[js(call = "next")]
    fn read_shared() -> u32;
}
#[js_export]
pub fn answer() -> u32 {
    read_helper() * 10 + read_shared()
}
EOF
echo '{"offset":0}' >"$pkg_url_dir/data.json"
echo '{"name":"alpha_url","version":"0.1.0","type":"module"}' >"$pkg_url_dir/package.json"
cat >"$pkg_url_dir/shared.mjs" <<'EOF'
import { readFileSync } from "node:fs";
export function next() {
  const pkg = JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf-8"));
  return pkg.name === "alpha_url" ? 12 : 15;
}
EOF
echo 'export function value() { return 0; }' >"$pkg_url_dir/helper.mjs"
for mode in native-overlay staged-overlay separate; do
	out_rel="."
	if [ "$mode" = "staged-overlay" ]; then
		echo 'import cfg from "./data.json"; export function value() { return cfg.offset; }' >"$pkg_url_dir/helper.mjs"
	elif [ "$mode" = "separate" ]; then
		out_rel="./dist"
	fi
	cp "$pkg_url_dir/helper.mjs" "$pkg_url_dir/helper.backup"
	(
		cd "$pkg_url_dir"
		"$cargo_mires" build \
			--manifest-path "$pkg_url_dir/Cargo.toml" \
			--npm \
			--verify \
			--out-dir "$out_rel" \
			--target-dir "$target_dir" \
			--mires-root "$root" >/dev/null
		cmp "$pkg_url_dir/helper.backup" "$pkg_url_dir/helper.mjs"
		got=$(node --input-type=module -e "import { answer } from '$out_rel/alpha_url.mjs'; console.log(answer());")
		if [ "$got" != "12" ]; then
			echo "npm-consumer-e2e.sh: npm-package-url ($mode) expected 12, got $got" >&2
			exit 1
		fi
	)
done
echo "NPM_PACKAGE_URL_STAGING_OK"

# 5b. Symlinked local module aliases deduplicate to one stateful module instance.
pkg_alias_dir="$tmp/npm_alias_state"
mkdir -p "$pkg_alias_dir/src"
cat >"$pkg_alias_dir/Cargo.toml" <<EOF
[package]
name = "alpha_alias"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
EOF
cp "$root/Cargo.lock" "$pkg_alias_dir/Cargo.lock"
cat >"$pkg_alias_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires::prelude::*;
js_bindings! {
    module = "./helper.mjs";
    #[js(call = "value")]
    fn read_helper() -> u32;
}
js_bindings! {
    module = "./shared.mjs";
    #[js(call = "next")]
    fn read_shared() -> u32;
}
#[js_export]
pub fn answer() -> u32 {
    read_helper() * 10 + read_shared()
}
EOF
echo '{"offset":0}' >"$pkg_alias_dir/data.json"
echo 'let n = 0; export function inc() { return ++n; }' >"$pkg_alias_dir/state.mjs"
ln -s state.mjs "$pkg_alias_dir/alias.mjs"
cat >"$pkg_alias_dir/shared.mjs" <<'EOF'
import { inc as a } from "./alias.mjs";
import { inc as b } from "./state.mjs";
export function next() { return a() * 10 + b(); }
EOF
echo 'export function value() { return 0; }' >"$pkg_alias_dir/helper.mjs"
for mode in native-overlay staged-overlay separate; do
	out_rel="."
	if [ "$mode" = "staged-overlay" ]; then
		echo 'import cfg from "./data.json"; export function value() { return cfg.offset; }' >"$pkg_alias_dir/helper.mjs"
	elif [ "$mode" = "separate" ]; then
		out_rel="./dist"
	fi
	cp "$pkg_alias_dir/helper.mjs" "$pkg_alias_dir/helper.backup"
	(
		cd "$pkg_alias_dir"
		"$cargo_mires" build \
			--manifest-path "$pkg_alias_dir/Cargo.toml" \
			--npm \
			--verify \
			--out-dir "$out_rel" \
			--target-dir "$target_dir" \
			--mires-root "$root" >/dev/null
		cmp "$pkg_alias_dir/helper.backup" "$pkg_alias_dir/helper.mjs"
		got=$(node --input-type=module -e "import { answer } from '$out_rel/alpha_alias.mjs'; console.log(answer());")
		if [ "$got" != "12" ]; then
			echo "npm-consumer-e2e.sh: npm-alias-state ($mode) expected 12, got $got" >&2
			exit 1
		fi
	)
done
echo "NPM_SYMLINK_ALIAS_DEDUP_OK"

# 5c. CommonJS namespace imports preserve bracket, defineProperty, and require re-exports.
pkg_cjs_dir="$tmp/npm_cjs_namespace"
mkdir -p "$pkg_cjs_dir/src"
cat >"$pkg_cjs_dir/Cargo.toml" <<EOF
[package]
name = "alpha_cjs"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
EOF
cp "$root/Cargo.lock" "$pkg_cjs_dir/Cargo.lock"
cat >"$pkg_cjs_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires::prelude::*;
js_bindings! {
    module = "./helper.mjs";
    #[js(call = "value")]
    fn read_value() -> u32;
}
#[js_export]
pub fn answer() -> u32 {
    read_value()
}
EOF
cat >"$pkg_cjs_dir/helper.mjs" <<'EOF'
import * as data from "./data.cjs";
export function value() { return data.known + (data.other ?? 0); }
EOF
for variant in dot bracket define reexport exportstar getter_throw getter_side_effect obj_getter; do
	echo 'exports.known = 10;' >"$pkg_cjs_dir/data.cjs"
	want="11"
	case "$variant" in
		dot) echo 'exports.other = 1;' >>"$pkg_cjs_dir/data.cjs" ;;
		bracket) echo 'exports["other"] = 1;' >>"$pkg_cjs_dir/data.cjs" ;;
		define) echo 'Object.defineProperty(exports, "other", { value: 1, enumerable: true });' >>"$pkg_cjs_dir/data.cjs" ;;
		reexport)
			echo 'module.exports = require("./sub.cjs");' >"$pkg_cjs_dir/data.cjs"
			echo 'exports.known = 10; exports.other = 1;' >"$pkg_cjs_dir/sub.cjs"
			;;
		exportstar)
			echo 'function __exportStar(m, o) { for (var p in m) if (p !== "default" && !Object.prototype.hasOwnProperty.call(o, p)) o[p] = m[p]; }' >"$pkg_cjs_dir/data.cjs"
			echo '__exportStar(require("./sub.cjs"), exports);' >>"$pkg_cjs_dir/data.cjs"
			echo 'exports.known = 10; exports.other = 1;' >"$pkg_cjs_dir/sub.cjs"
			;;
		getter_throw)
			echo 'Object.defineProperty(exports, "lazy", { enumerable: true, get() { throw new Error("must not run at import"); } });' >>"$pkg_cjs_dir/data.cjs"
			want="10"
			;;
		getter_side_effect)
			cat >"$pkg_cjs_dir/data.cjs" <<'EOF'
let calls = 0;
Object.defineProperty(exports, "known", { value: 10, enumerable: true });
Object.defineProperty(exports, "lazy", { enumerable: true, get() { calls += 1; return 99; } });
exports.other = 0;
Object.defineProperty(exports, "readCalls", { value: () => calls, enumerable: true });
EOF
			want="10"
			;;
		obj_getter)
			cat >"$pkg_cjs_dir/data.cjs" <<'EOF'
module.exports = {
  known: 10,
  get lazy() { throw new Error("object getter must not run at import"); },
};
EOF
			want="10"
			;;
	esac
	(
		cd "$pkg_cjs_dir"
		out_rel="./out-$variant"
		"$cargo_mires" build \
			--manifest-path "$pkg_cjs_dir/Cargo.toml" \
			--npm \
			--verify \
			--out-dir "$out_rel" \
			--target-dir "$target_dir" \
			--mires-root "$root" >/dev/null
		got=$(node --input-type=module -e "import { answer } from '$out_rel/alpha_cjs.mjs'; console.log(answer());")
		if [ "$got" != "$want" ]; then
			echo "npm-consumer-e2e.sh: npm-cjs-namespace ($variant) expected $want, got $got" >&2
			exit 1
		fi
		if [ "$variant" = "getter_side_effect" ]; then
			calls=$(node --input-type=module -e "import * as d from '$out_rel/_mires_local/data.cjs.mjs'; console.log(d.readCalls());")
			if [ "$calls" != "0" ]; then
				echo "npm-consumer-e2e.sh: getter_side_effect fired lazy getter ($calls times)" >&2
				exit 1
			fi
		fi
	)
done
echo "NPM_CJS_NAMESPACE_EXPORTS_OK"

# 5d. Plain JS lexer handles division after `from`/`of`/`as`, and `--out-dir .` restores prior
# package.json when `--verify` fails.
pkg_lex_dir="$tmp/npm_lex_and_guard"
mkdir -p "$pkg_lex_dir/src"
cat >"$pkg_lex_dir/Cargo.toml" <<EOF
[package]
name = "alpha_lex"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
EOF
cp "$root/Cargo.lock" "$pkg_lex_dir/Cargo.lock"
cat >"$pkg_lex_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires::prelude::*;
js_bindings! {
    module = "./helper.mjs";
    #[js(call = "calc")]
    fn calc() -> u32;
}
#[js_export]
pub fn answer() -> u32 {
    calc()
}
EOF
cat >"$pkg_lex_dir/helper.mjs" <<'EOF'
import { base } from "./leaf.mjs";
export function calc() {
  const from = 20, of = 12, as = 8;
  return base + from / 2 + of / 3 + as / 4;
}
EOF
cat >"$pkg_lex_dir/leaf.mjs" <<'EOF'
export const base = 1;
EOF
(
	cd "$pkg_lex_dir"
	"$cargo_mires" build \
		--manifest-path "$pkg_lex_dir/Cargo.toml" \
		--npm \
		--verify \
		--out-dir ./dist \
		--target-dir "$target_dir" \
		--mires-root "$root" >/dev/null
	got=$(node --input-type=module -e "import { answer } from './dist/alpha_lex.mjs'; console.log(answer());")
	if [ "$got" != "17" ]; then
		echo "npm-consumer-e2e.sh: from/of/as division expected 17, got $got" >&2
		exit 1
	fi
)

# Verify `--out-dir .` preserves an existing user package.json if verification fails.
pkg_guard_dir="$tmp/npm_pkgjson_guard"
mkdir -p "$pkg_guard_dir/src"
cat >"$pkg_guard_dir/Cargo.toml" <<EOF
[package]
name = "alpha_guard"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires.npm]
files = ["does-not-exist.mjs"]
EOF
cp "$root/Cargo.lock" "$pkg_guard_dir/Cargo.lock"
cat >"$pkg_guard_dir/package.json" <<'EOF'
{"name":"user-original-pkg","private":true}
EOF
cat >"$pkg_guard_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires::prelude::*;
js_bindings! {
    module = "unlisted-phantom-pkg-xyz";
    #[js(call = "nope")]
    fn nope() -> u32;
}
#[js_export]
pub fn answer() -> u32 {
    nope()
}
EOF
(
	cd "$pkg_guard_dir"
	if "$cargo_mires" build \
		--manifest-path "$pkg_guard_dir/Cargo.toml" \
		--npm \
		--verify \
		--out-dir . \
		--target-dir "$target_dir" \
		--mires-root "$root" >/dev/null 2>&1; then
		echo "npm-consumer-e2e.sh: expected unlisted package --verify failure" >&2
		exit 1
	fi
	if ! grep -q '"user-original-pkg"' "$pkg_guard_dir/package.json"; then
		echo "npm-consumer-e2e.sh: existing package.json was lost or corrupted on --verify failure" >&2
		exit 1
	fi
)
echo "NPM_LEX_AND_PKGJSON_GUARD_OK"

echo "=== CLEAN CONSUMER NPM TARBALL E2E PASSED ==="
