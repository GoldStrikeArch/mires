#!/usr/bin/env bash
#
# Compiles one `#![no_std]` Rust source file to JavaScript against the real
# `core`, using the sysroot `cargo-mires sysroot` installed.
#
#   scripts/compile_core.sh <src.rs> <out.js> [--extern NAME=PATH]... [--crate-type KIND] [--crate-name NAME] [--cfg NAME]... [--search DIR]...
#
# `--extern` puts another crate on the search path, which is what a client fixture
# Extra rustc flags (for example `--extern` library paths) can be passed via `RUSTC_EXTRA_ARGS`.
# backend into an rlib first. `--crate-type` overrides the default `cdylib`, so
# that a dependency can be built as an `rlib` through the same command.
# `--crate-name` overrides the name rustc derives from the file, which every
# `src/lib.rs` derives as `lib`: two such crates in one program are otherwise
# indistinguishable to rustc and refused.
#
# `--search` adds a library search directory. `--extern` names the crates THIS
# source mentions; a crate those crates in turn depend on is found by filename on
# the search path instead, so a dependency two deep needs one of these. A proc
# macro is found the same way and must sit in a directory of its own: rustc loads
# it for the HOST, and a directory holding host rlibs beside it offers those for
# the target too and reports the wrong triple.
#
#   * `--sysroot` puts our own `core` on the search path, so the source is an
#     ordinary `#![no_std]` crate;
#   * `--crate-type cdylib` means rustc runs `CodegenBackend::link`, which is
#     where whole-program dead code elimination and zombie reporting happen;
#   * `--remap-path-prefix` makes the `#[track_caller]` locations `core` builds —
#     which a `#[panic_handler]` can print — repository relative, so a test's
#     expected output does not depend on where the checkout lives;
#   * `MIRES_REMAP_ROOT`, when set, gives an additional source tree stable relative
#     paths. Package builders use it for sources outside this compiler checkout.
#
# Everything reachable from a `#[no_mangle]` item in this crate is emitted;
# everything else — which is nearly all of `core` — is dropped.
#
# $JS_EXTRA_ARGS is passed on to the backend as `-Cllvm-args`.
#
# $MIRES_RUST_MIR_INLINE=on adds `-Zinline-mir` to this crate. The sysroot is
# always built with it, so this only adds the app-crate half: a `core` body
# small enough for rustc's cost model lands inside the caller instead of behind
# a call, which is what lets the backend's own passes see one body. It does not
# take part in the sysroot cache key, because it changes nothing the sysroot
# build does. It is off by default; turning it on changes the emitted JavaScript
# in every optimizer mode, so it is a build setting rather than an optimizer
# pass.
#
# $MIRES_PANIC=unwind (the default) compiles for targets/mires32-unwind.json with
# `-Cpanic=unwind`; $MIRES_PANIC=abort selects wasm32-unknown-unknown with
# `-Cpanic=abort`. Both resolve their matching cached sysroot via `cargo-mires sysroot`.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

if [ "$#" -lt 2 ]; then
	echo "usage: compile_core.sh <src.rs> <out.js> [--extern NAME=PATH]... [--crate-type KIND] [--crate-name NAME] [--cfg NAME]... [--search DIR]..." >&2
	exit 2
fi

src=$1
out=$2
shift 2

crate_type=cdylib
crate_name=""
externs=()
cfgs=()
searches=()
while [ "$#" -gt 0 ]; do
	case "$1" in
	--extern)
		if [ "$#" -lt 2 ]; then
			echo "compile_core.sh: --extern needs a NAME=PATH" >&2
			exit 2
		fi
		externs+=(--extern "$2")
		shift 2
		;;
	--crate-type)
		if [ "$#" -lt 2 ]; then
			echo "compile_core.sh: --crate-type needs a kind" >&2
			exit 2
		fi
		crate_type=$2
		shift 2
		;;
	--search)
		if [ "$#" -lt 2 ]; then
			echo "compile_core.sh: --search needs a directory" >&2
			exit 2
		fi
		searches+=(-L "dependency=$2")
		shift 2
		;;
	--cfg)
		if [ "$#" -lt 2 ]; then
			echo "compile_core.sh: --cfg needs a name" >&2
			exit 2
		fi
		cfgs+=(--cfg "$2")
		shift 2
		;;
	--crate-name)
		if [ "$#" -lt 2 ]; then
			echo "compile_core.sh: --crate-name needs a name" >&2
			exit 2
		fi
		crate_name=$2
		shift 2
		;;
	*)
		echo "compile_core.sh: unknown option: $1" >&2
		exit 2
		;;
	esac
done

if [ ! -f "$src" ]; then
	echo "compile_core.sh: no such source file: $src" >&2
	exit 1
fi

src=$(cd -- "$(dirname -- "$src")" && pwd)/$(basename -- "$src")

out_dir=$(dirname -- "$out")
mkdir -p "$out_dir"
out_dir=$(cd -- "$out_dir" && pwd)
out="$out_dir/$(basename -- "$out")"

case "$(uname -s)" in
Darwin) dylib="$root/target/release/librustc_codegen_mires.dylib" ;;
*) dylib="$root/target/release/librustc_codegen_mires.so" ;;
esac

if [ ! -f "$dylib" ]; then
	echo "compile_core.sh: backend not built: $dylib" >&2
	echo "compile_core.sh: run scripts/build.sh first" >&2
	exit 1
fi

# The consumer half of the compiler. The dylib finds it as its own sibling, which
# is where scripts/build.sh puts it; exporting the path says so outright, so a
# stale or relocated build tree fails here with a name rather than inside rustc.
: "${MIRES_LINK_BIN:=$root/target/release/mires-link}"
export MIRES_LINK_BIN

if [ ! -f "$MIRES_LINK_BIN" ]; then
	echo "compile_core.sh: linker not built: $MIRES_LINK_BIN" >&2
	echo "compile_core.sh: run scripts/build.sh first" >&2
	exit 1
fi

cargo_mires="$root/target/release/cargo-mires"
if [ ! -f "$cargo_mires" ]; then
	echo "compile_core.sh: cargo-mires not built: $cargo_mires" >&2
	echo "compile_core.sh: run scripts/build.sh first" >&2
	exit 1
fi

case "${MIRES_RUST_OPT_LEVEL:-}" in
"" | 0 | 1 | 2 | 3 | s | z) ;;
*)
	echo "compile_core.sh: invalid MIRES_RUST_OPT_LEVEL: $MIRES_RUST_OPT_LEVEL" >&2
	exit 2
	;;
esac

case "${MIRES_RUST_MIR_INLINE:-off}" in
off | on) ;;
*)
	echo "compile_core.sh: invalid MIRES_RUST_MIR_INLINE: $MIRES_RUST_MIR_INLINE" >&2
	exit 2
	;;
esac

jsc_panic_mode=${MIRES_PANIC:-unwind}
case "$jsc_panic_mode" in
unwind)
	jsc_target_name=mires32-unwind
	jsc_target="$root/targets/mires32-unwind.json"
	jsc_panic_flag=-Cpanic=unwind
	jsc_unstable_args=(-Zunstable-options)
	;;
abort)
	jsc_target_name=wasm32-unknown-unknown
	jsc_target=wasm32-unknown-unknown
	jsc_panic_flag=-Cpanic=abort
	jsc_unstable_args=()
	;;
*)
	echo "compile_core.sh: invalid MIRES_PANIC: $jsc_panic_mode (expected unwind or abort)" >&2
	exit 2
	;;
esac

jsc_panic_fmt=${MIRES_PANIC_FMT:-full}
case "$jsc_panic_fmt" in
full | minimal) ;;
*)
	echo "compile_core.sh: invalid MIRES_PANIC_FMT: $jsc_panic_fmt (expected full or minimal)" >&2
	exit 2
	;;
esac

sysroot=$("$cargo_mires" sysroot --print-path \
	--profile dev \
	--panic "$jsc_panic_mode" \
	--panic-fmt "$jsc_panic_fmt" \
	--mires-root "$root") || exit 1
if [ ! -d "$sysroot/lib/rustlib/$jsc_target_name/lib" ]; then
	echo "compile_core.sh: no sysroot at $sysroot" >&2
	echo "compile_core.sh: build matching settings with target/release/cargo-mires sysroot --profile dev --panic $jsc_panic_mode --panic-fmt $jsc_panic_fmt --mires-root $root" >&2
	exit 1
fi

channel=$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' \
	"$root/rust-toolchain.toml" | head -n 1)
: "${channel:=nightly}"

rm -f "$out"

stderr_file="$out_dir/.compile-core-stderr.$$"
cleanup() {
	rm -f "$stderr_file"
}
trap cleanup EXIT

if command -v sha256sum >/dev/null 2>&1; then
	producer_sha256=$(sha256sum "$dylib" | awk '{print $1}')
else
	producer_sha256=$(shasum -a 256 "$dylib" | awk '{print $1}')
fi

# Rustc tracks the path but not the backend file's contents.
backend_args=(-Cllvm-args="js-producer=$producer_sha256")
if [ -n "${JS_EXTRA_ARGS:-}" ]; then
	backend_args+=(-Cllvm-args="$JS_EXTRA_ARGS")
fi

rust_opt_args=()
if [ -n "${MIRES_RUST_OPT_LEVEL:-}" ]; then
	rust_opt_args=(-Copt-level="$MIRES_RUST_OPT_LEVEL")
fi

mir_inline_args=()
if [ "${MIRES_RUST_MIR_INLINE:-off}" = on ]; then
	mir_inline_args=(-Zinline-mir)
fi

name_args=()
if [ -n "$crate_name" ]; then
	name_args=(--crate-name "$crate_name")
fi

remap_args=(--remap-path-prefix "$root/=")
if [ -n "${MIRES_REMAP_ROOT:-}" ]; then
	if [ ! -d "$MIRES_REMAP_ROOT" ]; then
		echo "compile_core.sh: no such MIRES_REMAP_ROOT: $MIRES_REMAP_ROOT" >&2
		exit 2
	fi
	remap_root=$(cd -- "$MIRES_REMAP_ROOT" && pwd)
	remap_args+=(--remap-path-prefix "$remap_root/=")
fi

set +e
(
	cd "$out_dir" &&
		rustc "+$channel" \
			-Zcodegen-backend="$dylib" \
			--edition 2021 \
			--target "$jsc_target" \
			${jsc_unstable_args[@]+"${jsc_unstable_args[@]}"} \
			--sysroot "$sysroot" \
			--crate-type "$crate_type" \
			${name_args[@]+"${name_args[@]}"} \
			-Ccodegen-units=1 "$jsc_panic_flag" -Coverflow-checks=off -Cdebug-assertions=off -Cdebuginfo=0 \
			${rust_opt_args[@]+"${rust_opt_args[@]}"} \
			${mir_inline_args[@]+"${mir_inline_args[@]}"} \
			${remap_args[@]+"${remap_args[@]}"} \
			--cfg mires --check-cfg='cfg(mires)' \
			${externs[@]+"${externs[@]}"} \
			${cfgs[@]+"${cfgs[@]}"} \
			${searches[@]+"${searches[@]}"} \
			${backend_args[@]+"${backend_args[@]}"} \
			-o "$out" "$src"
) >/dev/null 2>"$stderr_file"
status=$?
set -e

if [ "$status" -ne 0 ]; then
	# rustc may have copied a provisional object onto -o before the custom link failed.
	# Never leave it looking like a successfully linked JavaScript artifact.
	rm -f -- "$out"
	echo "compile_core.sh: rustc failed (exit $status) compiling $src" >&2
	cat "$stderr_file" >&2
	exit "$status"
fi

if [ -s "$stderr_file" ]; then
	cat "$stderr_file" >&2
fi

if [ ! -f "$out" ]; then
	echo "compile_core.sh: rustc produced no output for $src" >&2
	exit 1
fi

echo "$out"
