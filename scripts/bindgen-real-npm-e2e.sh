#!/usr/bin/env bash
# Real-world npm package bindgen compile-check suite for Mires.
#
# Generates Rust bindings from ~18 real popular npm packages installed in
# `oracle/bindgen-real-npm/` plus realistic local TSX / `.d.ts` fixtures using
# `target/release/cargo-mires bindgen`, then compiles ALL generated modules
# together in one `#![forbid(unsafe_code)]` Rust crate via `cargo check`.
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

echo "==> [bindgen-real-npm] Generating bindings for 18 real npm packages + 2 local fixtures"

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

echo "==> [bindgen-real-npm] Verifying strict fixture shape assertions"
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
}

/// Compile-time check for real-package ergonomics: plain values and closures in generated
/// functions/methods (`sonner`, `react-hook-form`), common `use_query` overload
/// (`@tanstack/react-query`), `export =` (`dayjs`), and re-exported CJS methods (`lodash-es`).
pub fn verify_real_npm_dx_ergonomics(
    query_opts: crate::tanstack_react_query::UseQueryOptions<mires::JsValue>,
    nums: mires::JsArray<f64>,
) {
    use mires::prelude::*;

    // sonner: plain string literal into optional JsValue param
    let _ = crate::sonner::toast::success("Saved!");

    // react-hook-form: plain closure directly into handle_submit
    let form = crate::react_hook_form::use_form();
    let _submit = form.handle_submit(|_data| {});

    // @tanstack/react-query: bare use_query selects general UseQueryOptions overload
    let _res = crate::tanstack_react_query::use_query(query_opts);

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

echo "=== REAL-NPM BINDGEN E2E PASSED (${#modules[@]} modules) ==="
