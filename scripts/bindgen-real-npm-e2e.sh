#!/usr/bin/env bash
# Real-world npm package bindgen compile-check and live runtime smoke suite for Mires.
#
# Generates Rust bindings from ~19 real popular npm packages installed in
# `oracle/bindgen-real-npm/` plus targeted `--include` slices and local TSX / `.d.ts` fixtures
# using `target/release/cargo-mires bindgen`, compiles ALL generated modules together in one
# `#![forbid(unsafe_code)]` Rust crate via `cargo check`, and runs a live `cargo-mires` + Node
# runtime smoke check against `dayjs` and `lodash-es`.
#
# Usage:
#   bash scripts/bindgen-real-npm-e2e.sh
#   bash scripts/bindgen-real-npm-e2e.sh --skip-install
#   bash scripts/bindgen-real-npm-e2e.sh --skip-install --target-dir target/bindgen-real-npm

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
oracle_dir="$root/oracle/bindgen-real-npm"
cargo_mires="$root/target/release/cargo-mires"

skip_install=0
custom_target_dir="${CARGO_TARGET_DIR:-}"

usage() {
	cat <<'EOF'
usage: bash scripts/bindgen-real-npm-e2e.sh [options]

Options:
  --skip-install       Skip `npm ci --ignore-scripts` in oracle/bindgen-real-npm
  --target-dir <dir>   Reuse a persistent Cargo target directory for `cargo check`
  -h, --help           Show this help text
EOF
}

while [ "$#" -gt 0 ]; do
	case "$1" in
		--skip-install)
			skip_install=1
			shift
			;;
		--target-dir)
			if [ "$#" -lt 2 ]; then
				echo "bindgen-real-npm-e2e.sh: --target-dir requires a path" >&2
				exit 2
			fi
			custom_target_dir="$2"
			shift 2
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			echo "bindgen-real-npm-e2e.sh: unknown option: $1" >&2
			usage >&2
			exit 2
			;;
	esac
done

if [ ! -x "$cargo_mires" ]; then
	echo "bindgen-real-npm-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked')" >&2
	exit 1
fi

for cmd in node npm cargo; do
	if ! command -v "$cmd" >/dev/null 2>&1; then
		echo "bindgen-real-npm-e2e.sh: required command '$cmd' not found on PATH" >&2
		exit 1
	fi
done

if [ "$skip_install" -eq 0 ]; then
	echo "==> [bindgen-real-npm] Installing pinned npm packages in oracle/bindgen-real-npm"
	npm --prefix "$oracle_dir" ci --ignore-scripts
elif [ ! -d "$oracle_dir/node_modules" ]; then
	echo "bindgen-real-npm-e2e.sh: --skip-install set but $oracle_dir/node_modules is missing" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

crate_dir="$tmp/bindgen-real-npm-check"
mkdir -p "$crate_dir/src"

if [ -n "$custom_target_dir" ]; then
	mkdir -p "$custom_target_dir"
	target_dir=$(cd -- "$custom_target_dir" && pwd -P)
else
	target_dir="$tmp/target"
	mkdir -p "$target_dir"
fi

modules=()

generate_binding() {
	local mod_name=$1
	shift
	local out_file="$crate_dir/src/${mod_name}.rs"
	local err_file="$tmp/${mod_name}.stderr"

	if ! (cd -- "$oracle_dir" && "$cargo_mires" bindgen "$@" -o "$out_file") 2>"$err_file"; then
		echo "bindgen-real-npm-e2e.sh: bindgen FAILED for '$mod_name' ($*)" >&2
		cat "$err_file" >&2
		exit 1
	fi

	if [ ! -s "$out_file" ]; then
		echo "bindgen-real-npm-e2e.sh: bindgen produced empty output for '$mod_name'" >&2
		exit 1
	fi

	local line_count
	line_count=$(wc -l < "$out_file" | tr -d ' ')
	printf '  %-28s %6s lines\n' "$mod_name" "$line_count"
	modules+=("$mod_name")
}

echo "==> [bindgen-real-npm] Generating bindings for 19 real npm packages, targeted --include slices, + 2 local fixtures"

# Full-package generation
generate_binding zod zod
generate_binding react_day_picker react-day-picker --react
generate_binding styled_components styled-components --react
generate_binding sonner sonner --react
generate_binding zustand zustand --react
generate_binding tanstack_react_query @tanstack/react-query --react
generate_binding react_hook_form react-hook-form --react
generate_binding i18next i18next
generate_binding swr swr --react
generate_binding clsx clsx
generate_binding class_variance_authority class-variance-authority
generate_binding dayjs dayjs
generate_binding lodash_es lodash-es

# Targeted `--include` hook & default-component slices
generate_binding react_hook_form_use_form react-hook-form --react --include useForm
generate_binding tanstack_use_mutation @tanstack/react-query --react --include useMutation
generate_binding react_select react-select --react --include default

# Realistic component/hook selections for large icon & UI libraries
generate_binding radix_dialog @radix-ui/react-dialog --react \
	--include Root,Trigger,Portal,Overlay,Content,Title,Description,Close
generate_binding radix_switch @radix-ui/react-switch --react \
	--include Root,Thumb
generate_binding lucide_react lucide-react --react \
	--include Check,ArrowRight,Search,Calendar,X
generate_binding mui_material @mui/material --react \
	--include Button,Chip,Dialog,DialogTitle,DialogContent,TextField,Switch
generate_binding framer_motion framer-motion --react \
	--include AnimatePresence,MotionConfig,LazyMotion,useAnimation,useScroll,useSpring

# Local fixtures (--strict: zero warnings, zero degraded JsValue types)
generate_binding fixture_button fixtures/button.tsx --react --strict
generate_binding fixture_web_events fixtures/web-events.d.ts \
	--module "./fixtures/web-events.js" --use-mires-web --strict
# Plain (no --use-mires-web) retains compact Request/Response members while degrading
# Headers/Response to JsValue instead of silently stripping inherited Web APIs.
generate_binding fixture_web_events_plain fixtures/web-events.d.ts \
	--module "./fixtures/web-events.js"

echo "==> [bindgen-real-npm] Verifying strict fixture and targeted --include shape assertions"
rhf_use_form_rs="$crate_dir/src/react_hook_form_use_form.rs"
for pattern in 'pub fn register' 'pub fn handle_submit' 'pub fn watch'; do
	if ! grep -Fq -- "$pattern" "$rhf_use_form_rs"; then
		echo "bindgen-real-npm-e2e.sh: missing typed '$pattern' in $rhf_use_form_rs" >&2
		exit 1
	fi
done
use_form_struct=$(awk '/^pub struct UseFormReturn\b/,/^}/' "$rhf_use_form_rs")
for degraded in 'pub register: JsValue' 'pub handle_submit: JsValue' 'pub watch: JsValue'; do
	if printf '%s\n' "$use_form_struct" | grep -Fq -- "$degraded"; then
		echo "bindgen-real-npm-e2e.sh: unexpected bare JsValue field '$degraded' on UseFormReturn in $rhf_use_form_rs" >&2
		exit 1
	fi
done

rq_use_mutation_rs="$crate_dir/src/tanstack_use_mutation.rs"
for pattern in 'pub fn mutate(' 'pub fn mutate_async('; do
	if ! grep -Fq -- "$pattern" "$rq_use_mutation_rs"; then
		echo "bindgen-real-npm-e2e.sh: missing typed '$pattern' in $rq_use_mutation_rs" >&2
		exit 1
	fi
done
for degraded in 'pub mutate: JsValue' 'pub mutate_async: JsValue'; do
	if grep -Fq -- "$degraded" "$rq_use_mutation_rs"; then
		echo "bindgen-real-npm-e2e.sh: unexpected bare JsValue field '$degraded' in $rq_use_mutation_rs" >&2
		exit 1
	fi
done

react_select_rs="$crate_dir/src/react_select.rs"
if ! grep -Eq 'pub fn (StateManagedSelect|Select|Default)\b|extern_components!' "$react_select_rs"; then
	echo "bindgen-real-npm-e2e.sh: expected default component binding in $react_select_rs" >&2
	head -n 80 "$react_select_rs" >&2
	exit 1
fi
button_rs="$crate_dir/src/fixture_button.rs"
for pattern in \
	'#[props(html = "button")]' \
	'pub fn Button(' \
	'as_child: Option<bool>,' \
	'variant: Option<String>,' \
	'size: Option<String>,' \
	'color: Option<String>,'
do
	if ! grep -Fq -- "$pattern" "$button_rs"; then
		echo "bindgen-real-npm-e2e.sh: missing expected '$pattern' in $button_rs" >&2
		cat "$button_rs" >&2
		exit 1
	fi
done

web_events_rs="$crate_dir/src/fixture_web_events.rs"
for pattern in \
	'#[js_interface(extends = mires_web::Event)]' \
	'pub struct PointerDownOutsideEvent' \
	'pub on_done: JsFn<(), ()>,' \
	'pub method: Option<JsString>,'
do
	if ! grep -Fq -- "$pattern" "$web_events_rs"; then
		echo "bindgen-real-npm-e2e.sh: missing expected '$pattern' in $web_events_rs" >&2
		cat "$web_events_rs" >&2
		exit 1
	fi
done

cat >"$crate_dir/Cargo.toml" <<EOF
[workspace]

[package]
name = "bindgen-real-npm-check"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF
cp "$root/Cargo.lock" "$crate_dir/Cargo.lock"

{
	echo '#![forbid(unsafe_code)]'
	echo ''
	for mod_name in "${modules[@]}"; do
		printf 'pub mod %s;\n' "$mod_name"
	done
	cat <<'EOF'

/// Compile-time check that shadcn CVA `Button` exposes `variant`, `size`, `color`, and `as_child`
/// alongside `#[props(html = "button")]` setters, and that `ButtonProps` generates `size`/`color`
/// builders and getters without colliding with HTML attributes.
pub fn verify_cva_button_api() -> mires_react::Element {
    use mires::prelude::*;
    use mires_react::rsx;
    use crate::fixture_button::{Button, ButtonProps};

    let props = ButtonProps::builder()
        .variant(Some(JsString::new("outline")))
        .size(Some(JsString::new("sm")))
        .color(Some(JsString::new("brand")))
        .as_child(Some(false))
        .build();
    let _size: Option<JsString> = props.size();
    let _color: Option<JsString> = props.color();

    rsx! {
        <Button
            variant="outline"
            size="sm"
            color="brand"
            as_child={false}
            disabled={false}
        >
            "Confirm"
        </Button>
    }
}

/// Compile-time check that `RequestInit` extension, `CustomEvent` subclassing, and required
/// callback fields compile cleanly.
pub fn verify_web_events_api() {
    use mires::prelude::*;
    use crate::fixture_web_events::{
        create_dismissable_layer, perform_request, ApiRequestOptions, DismissableLayerProps,
    };

    let on_done = JsFn::new(|| {});
    let req_opts = ApiRequestOptions::builder()
        .endpoint(JsString::new("/api/ping"))
        .on_done(on_done.clone())
        .method(Some(JsString::new("POST")))
        .build();
    let _promise = perform_request(req_opts);

    let layer_props = DismissableLayerProps::builder()
        .disable_outside_pointer_events(Some(true))
        .on_done(|| {})
        .build();
    create_dismissable_layer(layer_props);

    // Blocker #5: BOTH builder setters AND `this`-preserving callable methods on `CallbackDualOpts`
    let dual = crate::fixture_web_events::CallbackDualOpts::builder()
        .label(JsString::new("alpha"))
        .on_change(|_v: JsString, _ev: JsValue| {})
        .refetch(|| TypedPromise::<f64>::resolve(42.0))
        .build();
    dual.on_change("hello");
    dual.on_change_with("hello", 7.0);
    let _refetch_p: TypedPromise<f64> = dual.refetch();

    // Blocker #6: `interface Query extends Promise<Row[]>` compiles and implements IntoFuture
    let q = crate::fixture_web_events::fetch_query();
    let _tag: JsString = q.tag();
    let _fut = core::future::IntoFuture::into_future(q);

    // Blocker #7: `extends Request` and `extends Response` retain compact Web API members both
    // with and without `--use-mires-web`.
    fn _check_web_inherited(
        req_web: crate::fixture_web_events::MyReq,
        res_web: crate::fixture_web_events::MyRes,
        req_plain: crate::fixture_web_events_plain::MyReq,
        res_plain: crate::fixture_web_events_plain::MyRes,
    ) {
        let _: JsString = req_web.user_id();
        let _: JsString = req_web.url();
        let _: JsString = req_web.method();
        let _: JsString = res_web.trace_id();
        let _: f64 = res_web.status();
        let _: bool = res_web.ok();
        let _: JsString = req_plain.user_id();
        let _: JsString = req_plain.url();
        let _: JsString = req_plain.method();
        let _: JsString = res_plain.trace_id();
        let _: f64 = res_plain.status();
        let _: bool = res_plain.ok();
    }
}

/// Compile-time check for real-package ergonomics: plain values and closures in generated
/// functions/methods (`sonner`, `react-hook-form`), common `use_query` overload
/// (`@tanstack/react-query`), `export =` (`dayjs`), and re-exported CJS methods (`lodash-es`).
pub fn verify_real_npm_dx_ergonomics(
    nums: mires::JsArray<f64>,
) {
    use mires::prelude::*;

    // sonner: plain string literal into optional JsValue param
    let _ = crate::sonner::toast::success("Saved!");

    // react-hook-form: plain closure directly into handle_submit and `<form on_submit={...}>`
    let form = crate::react_hook_form::use_form();
    let _submit = form.handle_submit(|_data| {});

    // react-hook-form `--include useForm`: typed register/watch/handle_submit + rsx! form on_submit
    let inc_form = crate::react_hook_form_use_form::use_form();
    let _reg = inc_form.register(JsString::new("email"));
    let _watched = inc_form.watch();
    let _form_el: mires_react::Element = mires_react::rsx! {
        <form on_submit={inc_form.handle_submit(|_data| {})}>
            <button type="submit">"Submit"</button>
        </form>
    };

    // @tanstack/react-query: JsArray::from_iter query_key, bare use_query, refetch(), and
    // mutation_fn returning TypedPromise<JsValue>
    let query_opts = crate::tanstack_react_query::UseQueryOptions::<JsValue>::builder()
        .query_key(JsArray::from_iter(["users"]))
        .query_fn(|_ctx| TypedPromise::<JsValue>::resolve(JsValue::from(1.0)))
        .build();
    let res = crate::tanstack_react_query::use_query(query_opts);
    let _refetched = res.refetch();

    let mut_opts = crate::tanstack_react_query::UseMutationOptions::<JsValue>::builder()
        .mutation_fn(|_vars: JsValue| TypedPromise::<JsValue>::resolve(JsValue::from(true)))
        .build();
    let mut_res = crate::tanstack_react_query::use_mutation(mut_opts);
    mut_res.mutate("x".into());

    // dayjs: default call, plain-string arg, and default namespace member
    let _now = crate::dayjs::dayjs();
    let _parsed = crate::dayjs::dayjs_with("2026-01-01");
    let _unix = crate::dayjs::dayjs::unix(0.0);

    // lodash-es: direct named function exports
    let _: JsArray<JsArray<f64>> = crate::lodash_es::chunk(Some(nums.as_value()));
    let _: JsArray<f64> = crate::lodash_es::uniq(Some(nums.as_value()));
}
EOF
} >"$crate_dir/src/lib.rs"

echo "==> [bindgen-real-npm] Running cargo check across all ${#modules[@]} generated modules"
(cd -- "$root" && cargo check --manifest-path "$crate_dir/Cargo.toml" --target-dir "$target_dir")

echo "==> [bindgen-real-npm] Running live cargo-mires + Node runtime smoke check (dayjs + lodash-es)"
smoke_crate="$tmp/bindgen-runtime-smoke"
smoke_out="$tmp/bindgen-runtime-smoke-out"
smoke_target_dir="$target_dir/runtime-smoke"
mkdir -p "$smoke_crate/src" "$smoke_out" "$smoke_target_dir"

cp "$crate_dir/src/dayjs.rs" "$smoke_crate/src/dayjs.rs"
cp "$crate_dir/src/lodash_es.rs" "$smoke_crate/src/lodash_es.rs"
cp "$crate_dir/src/fixture_web_events_plain.rs" "$smoke_crate/src/fixture_web_events_plain.rs"
cp "$root/Cargo.lock" "$smoke_crate/Cargo.lock"

mkdir -p "$smoke_out/fixtures"
cat >"$smoke_out/fixtures/web-events.js" <<'EOF'
export function makeDualOpts(label) {
  return {
    label,
    calls: [],
    refetchCount: 0,
    onChange(value, event) {
      this.calls.push(`${this.label}:${value}:${event ?? "none"}`);
    },
    async refetch() {
      this.refetchCount += 1;
      return this.refetchCount * 10 + this.label.length;
    },
  };
}
export function performRequest() { return Promise.resolve(new Response("ok")); }
export function createDismissableLayer() {}
export function fetchQuery() { return Object.assign(Promise.resolve([{ id: 1 }]), { tag: "q" }); }
export function inspectReq(req) { return req.userId; }
export function inspectRes(res) { return res.status; }
EOF

cat >"$smoke_crate/Cargo.toml" <<EOF
[workspace]

[package]
name = "bindgen-runtime-smoke"
version = "0.1.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
EOF

cat >"$smoke_crate/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

pub mod dayjs;
pub mod fixture_web_events_plain;
pub mod lodash_es;

use mires::prelude::*;

#[mires::js_export]
pub fn smoke_dayjs_year() -> f64 {
    crate::dayjs::dayjs_with("2026-06-15T00:00:00Z").year()
}

#[mires::js_export]
pub fn smoke_lodash_chunk(nums: JsArray<f64>) -> JsArray<JsArray<f64>> {
    crate::lodash_es::chunk_with(Some(nums.as_value()), 2.0)
}

#[mires::js_export]
pub fn smoke_lodash_uniq(nums: JsArray<f64>) -> JsArray<f64> {
    crate::lodash_es::uniq(Some(nums.as_value()))
}

#[mires::js_export]
pub fn smoke_dual_method_this_binding() -> TypedPromise<JsObject> {
    let obj = crate::fixture_web_events_plain::make_dual_opts("ok");
    obj.on_change("a");
    obj.on_change_with("b", 5.0);
    let p = obj.refetch();
    let raw = obj.as_object();
    raw.set("refetchPromise", p.as_value());
    TypedPromise::resolve(raw)
}
EOF

(
	cd -- "$smoke_crate"
	"$cargo_mires" build \
		--manifest-path "$smoke_crate/Cargo.toml" \
		--target-dir "$smoke_target_dir" \
		--out-dir "$smoke_out" \
		--profile dev \
		--mires-root "$root"
)

ln -s "$oracle_dir/node_modules" "$smoke_out/node_modules"
(
	cd -- "$smoke_out"
	node --input-type=module -e '
import assert from "node:assert/strict";
import {
  smokeDayjsYear,
  smokeDualMethodThisBinding,
  smokeLodashChunk,
  smokeLodashUniq,
} from "./bindgen_runtime_smoke.mjs";

assert.equal(smokeDayjsYear(), 2026);
assert.deepEqual(smokeLodashChunk([1, 2, 3, 4, 5]), [[1, 2], [3, 4], [5]]);
assert.deepEqual(smokeLodashUniq([3, 1, 2, 1, 3]), [3, 1, 2]);
const dual = await smokeDualMethodThisBinding();
assert.deepEqual(dual.calls, ["ok:a:none", "ok:b:5"]);
assert.equal(await dual.refetchPromise, 12);
assert.equal(dual.refetchCount, 1);
console.log("  live Node runtime smoke OK: dayjs, lodash-es, and this-preserving generated methods verified");
'
)

echo "=== REAL-NPM BINDGEN E2E PASSED (${#modules[@]} modules + live Node runtime smoke) ==="
