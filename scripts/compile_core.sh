#!/usr/bin/env bash
# Compile a core fixture against the matching cargo-mires sysroot. JS_EXTRA_ARGS
# goes to the backend. MIRES_RUST_MIR_INLINE controls rustc inlining in this crate.
#
# --extern names a direct dependency. Use --search for transitive dependencies.
# Isolate host proc macros from host rlibs so rustc cannot select a host rlib
# while resolving target crates. Give multiple lib.rs inputs distinct crate names.
#
# Remap source paths to keep observable track_caller locations independent of
# the checkout. MIRES_REMAP_ROOT extends this to fixtures outside the repo.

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
