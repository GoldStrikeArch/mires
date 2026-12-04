#!/usr/bin/env bash
#
# Builds a `wasm32-unknown-unknown` sysroot whose `core` was compiled by
# rustc_codegen_js, so that ordinary `#![no_std]` crates can be compiled to
# JavaScript against the real standard library core.
#
#   scripts/build_sysroot.sh            # incremental (cargo decides)
#   scripts/build_sysroot.sh --clean    # re-copy the sources and rebuild
#
# Set SKIP_BUILD=1 to reuse an already-built backend dylib.
#
# Set JSC_PANIC=unwind for the unwind build mode: the sysroot is built for
# targets/mires32-unwind.json with `-Cpanic=unwind`, `js-cleanup=off` follows
# $JS_EXTRA_ARGS, and it is keyed apart from every default sysroot (see
# `jsc_panic` in scripts/sysroot-cache.sh).
#
# $JS_EXTRA_ARGS is passed on to the backend as `-Cllvm-args`, exactly as
# scripts/compile.sh does. Any option that changes what the backend emits has to
# be given to BOTH this script and the crate build that uses the sysroot, or the
# same instantiation comes out spelled two ways and link.rs rejects the program
# as two different definitions of one item. `js-names` and `js-structure` are the
# ones that bite; see CONTRACT.md. The sysroot is rebuilt from scratch whenever
# these change, because cargo's fingerprint covers rustflags.
#
# What it does
# ------------
#
#   1. copies `library/` out of the pinned toolchain's `rust-src` component into
#      the keyed cache under build/sysroot-cache/; the toolchain's own copy is
#      never touched, so a patch cannot corrupt the installed sources;
#   2. applies every patches/*.patch, in name order, with `patch -p1` rooted at
#      build/stdlib (so a patch's paths start with `library/`), and with
#      JSC_PANIC=unwind every patches/unwind/*.patch after them;
#   3. builds `library/core`, `library/compiler-builtins` and `library/alloc`
#      with cargo, with `-Zcodegen-backend` pointed at our dylib;
#   4. installs the three rlibs into build/sysroots/<key>/, laid out the way
#      `--sysroot` expects.
#
# Why `compiler_builtins` too
# ---------------------------
#
# rustc injects a dependency on it into every `#![no_std]` crate that produces a
# final artifact, so a sysroot with `core` alone is rejected with E0463 before
# codegen ever starts. Nothing in it is ever *called* from emitted JavaScript —
# there are no `memcpy`s in a value model — but the crate has to exist. It is
# cheap: like every rlib it only codegens its non-generic items, and the ones
# this backend cannot express become zombies, which stay silent unless a program
# actually reaches them.
#
# Why `core` and `alloc` and not `library/sysroot`
# ------------------------------------------------
#
# `std` needs an operating system. `core` and `alloc` are what a program in this
# model can have: `alloc` brings `Box`, `Vec` and `String`, and every allocation
# it makes lands on the JavaScript heap the runtime shim keeps (CONTRACT.md,
# "Allocation"). `patches/0002-alloc-default-lib-allocator.patch` is what makes
# that heap the *default* allocator, so a crate using `alloc` needs no
# `#[global_allocator]` of its own.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
# shellcheck source=integration-lock.sh
source "$script_dir/integration-lock.sh"
# shellcheck source=sysroot-cache.sh
source "$script_dir/sysroot-cache.sh"

clean=0
for arg in "$@"; do
	case "$arg" in
	--clean) clean=1 ;;
	*)
		echo "usage: build_sysroot.sh [--clean]" >&2
		exit 2
		;;
	esac
done

# Unset or `JSC_PANIC=unwind` builds for targets/mires32-unwind.json with `-Cpanic=unwind` (see
# `jsc_panic` in sysroot-cache.sh); `JSC_PANIC=abort` selects wasm32-unknown-unknown instead.
# `$target` is the target's name, which keys the cache and names the sysroot's library directory.
jsc_select_mode "$root" || exit 2
target=$jsc_target_name

channel=$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' \
	"$root/rust-toolchain.toml" | head -n 1)
: "${channel:=nightly}"

case "$(uname -s)" in
Darwin) dylib="$root/target/release/librustc_codegen_mires.dylib" ;;
*) dylib="$root/target/release/librustc_codegen_mires.so" ;;
esac

# ---------------------------------------------------------------------------
# 0. the backend itself
# ---------------------------------------------------------------------------

if [ "${SKIP_BUILD:-0}" != "1" ]; then
	echo "==> building backend"
	"$script_dir/build.sh" >/dev/null
fi

if [ ! -f "$dylib" ]; then
	echo "build_sysroot.sh: backend not built: $dylib" >&2
	echo "build_sysroot.sh: run scripts/build.sh first" >&2
	exit 1
fi

case "${JSC_RUST_OPT_LEVEL:-}" in
"" | 0 | 1 | 2 | 3 | s | z) ;;
*)
	echo "build_sysroot.sh: invalid JSC_RUST_OPT_LEVEL: $JSC_RUST_OPT_LEVEL" >&2
	exit 2
	;;
esac

# Equivalent option sets share a cache entry and are also passed to rustc in
# this canonical order. This avoids a key that claims two differently ordered
# invocations are identical while compiling them differently.
JS_EXTRA_ARGS=$(jsc_sysroot_args) || exit 2
export JS_EXTRA_ARGS
key=$(jsc_sysroot_key "$root" "$target" "$dylib")
case "$key" in
*[!0-9a-f]* | "")
	echo "build_sysroot.sh: invalid sysroot cache key: $key" >&2
	exit 1
	;;
esac

cache="$root/build/sysroot-cache/$key"
stdlib="$cache/stdlib"
sysroot="$root/build/sysroots/$key"
libdir="$sysroot/lib/rustlib/$target/lib"

# One writer per immutable key. Different settings build in separate trees;
# the same settings either reuse the completed entry or fail clearly instead
# of racing cargo and the final install.
lock_parent="$root/build/sysroot-cache/.locks"
lock="$lock_parent/$key"
legacy_lock=""
mkdir -p "$lock_parent"
if ! mkdir "$lock" 2>/dev/null; then
	owner=""
	[ -f "$lock/pid" ] && owner=$(cat "$lock/pid")
	if [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; then
		rm -rf "$lock"
		mkdir "$lock"
	else
		echo "build_sysroot.sh: sysroot $key is already being built${owner:+ by pid $owner}" >&2
		exit 75
	fi
fi
printf '%s' "$$" >"$lock/pid"
# This trap replaces the one integration-lock.sh installed, so it releases the lock itself. A nested
# invocation runs under its caller's lock, defines no release function, and leaves the lock alone.
# EXIT alone: integration-lock.sh's INT and TERM traps exit through it, and bash runs it on a
# signal with no trap of its own; a cleanup trapped on the signal itself would resume the build
# with both locks released.
cleanup() {
	[ -z "${install:-}" ] || rm -rf "$install"
	[ -z "$legacy_lock" ] || rm -rf "$legacy_lock"
	rm -rf "$lock"
	if declare -F release_integration_lock >/dev/null; then release_integration_lock; fi
}
trap cleanup EXIT

if [ "$clean" = 1 ]; then
	rm -rf "$cache" "$sysroot"
fi

activate_legacy_default() {
	[ "$jsc_panic_mode" = unwind ] || return 0
	[ "$JS_EXTRA_ARGS" = "js-cleanup=off" ] || return 0
	[ -z "${JSC_RUST_OPT_LEVEL:-}" ] || return 0
	local legacy="$root/build/sysroot"
	local link="$root/build/.sysroot-link.$$"
	legacy_lock="$lock_parent/legacy-default"
	if ! mkdir "$legacy_lock" 2>/dev/null; then
		echo "build_sysroot.sh: the default sysroot link is already being updated" >&2
		exit 75
	fi
	mkdir -p "$root/build/sysroots"
	if [ -e "$legacy" ] && [ ! -L "$legacy" ]; then
		mv "$legacy" "$root/build/sysroots/legacy-unkeyed-$$"
	fi
	ln -s "sysroots/$key" "$link"
	# BSD `mv -f link existing-directory-symlink` follows the destination and moves `link`
	# inside the old sysroot. Unlink it under the cross-key activation lock, then install the new
	# link, so a successful default build can never leave the compatibility path stale.
	jsc_replace_symlink "$link" "$legacy"
	rmdir "$legacy_lock"
	legacy_lock=""
}

if [ -d "$libdir" ] && [ -f "$sysroot/.cache-key" ] && \
	[ "$(cat "$sysroot/.cache-key")" = "$key" ] && \
	[ "$(cat "$sysroot/.js-args" 2>/dev/null || true)" = "$JS_EXTRA_ARGS" ] && \
	[ "$(cat "$sysroot/.rust-opt-level" 2>/dev/null || true)" = "${JSC_RUST_OPT_LEVEL:-}" ] && \
	[ "$(cat "$sysroot/.target" 2>/dev/null || true)" = "$target" ]; then
	activate_legacy_default
	echo "==> reusing sysroot: $sysroot"
	exit 0
fi

# ---------------------------------------------------------------------------
# 1. a private copy of the standard library sources
# ---------------------------------------------------------------------------

src_root=$(rustc "+$channel" --print sysroot)/lib/rustlib/src/rust
if [ ! -d "$src_root/library/core" ]; then
	echo "build_sysroot.sh: no rust-src for $channel at $src_root" >&2
	echo "build_sysroot.sh: run  rustup component add rust-src --toolchain $channel" >&2
	exit 1
fi

echo "==> copying $src_root/library"
mkdir -p "$stdlib"
# --delete so a removed patch cannot leave its output behind.
rsync -a --delete \
	--exclude 'target/' \
	"$src_root/library/" "$stdlib/library/"

# ---------------------------------------------------------------------------
# 2. patches
# ---------------------------------------------------------------------------

shopt -s nullglob
patches=("$root"/patches/*.patch)
# The unwind mode's own patches (patches/unwind/) go last, and only in that mode, which is also the
# only mode whose cache key digests them.
if [ "$jsc_panic_mode" = unwind ]; then
	patches+=("$root"/patches/unwind/*.patch)
fi
shopt -u nullglob

if [ ${#patches[@]} -eq 0 ]; then
	echo "==> no patches"
else
	for p in "${patches[@]}"; do
		echo "==> applying $(basename -- "$p")"
		if ! (cd "$stdlib" && patch -p1 --forward --silent <"$p"); then
			echo "build_sysroot.sh: patch failed: $p" >&2
			exit 1
		fi
	done
fi

# ---------------------------------------------------------------------------
# 3. the build
# ---------------------------------------------------------------------------
#
# The flags go in CARGO_TARGET_<TARGET>_RUSTFLAGS rather than RUSTFLAGS on
# purpose: a build script is compiled for the *host*, and handing the host
# compilation a JavaScript codegen backend would produce an executable that
# cannot run. Target-specific rustflags reach only the cross compilation.
#
#   -Zinline-mir             more of core lands as one MIR body, which this
#                            backend turns into one JS function
#   -Cpanic=abort            no unwinding: `Drop` on the panic path is out.
#                            `JSC_PANIC=unwind` passes `-Cpanic=unwind` (and the
#                            `-Zunstable-options` a target spec file needs)
#                            instead, so `core` and `alloc` keep their unwind
#                            edges for the backend to lower
#   -Zforce-unstable-if-unmarked  the sysroot crate rule
#   -Ccodegen-units=1        one object per crate, which is what link.rs reads
#   -Cdebuginfo=0            there is no debug info format to emit
#   -Cllvm-args=$JS_EXTRA_ARGS  the backend's own options, when asked for

# One `-Cllvm-args=` per option: rustflags are split on whitespace, so a single
# occurrence carrying two options would arrive as one unknown flag.
backend_args=" -Cllvm-args=js-producer=$(jsc_sha256_file "$dylib")"
if [ -n "${JS_EXTRA_ARGS:-}" ]; then
	for arg in $JS_EXTRA_ARGS; do
		backend_args="$backend_args -Cllvm-args=$arg"
	done
fi

rust_opt_arg=""
if [ -n "${JSC_RUST_OPT_LEVEL:-}" ]; then
	rust_opt_arg=" -Copt-level=$JSC_RUST_OPT_LEVEL"
fi

panic_fmt_mode=$(jsc_panic_fmt) || exit 2
panic_fmt_rustflags=" --check-cfg=cfg(mires_panic_fmt_minimal)"
panic_fmt_rustc_args=(--check-cfg='cfg(mires_panic_fmt_minimal)')
if [ "$panic_fmt_mode" = minimal ]; then
	panic_fmt_rustflags="$panic_fmt_rustflags --cfg mires_panic_fmt_minimal"
	panic_fmt_rustc_args+=(--cfg mires_panic_fmt_minimal)
fi

rustflags="\
-Zcodegen-backend=$dylib \
-Zinline-mir \
$jsc_panic_flag \
-Zforce-unstable-if-unmarked \
-Ccodegen-units=1 \
-Coverflow-checks=off \
-Cdebug-assertions=off \
-Cdebuginfo=0$backend_args$rust_opt_arg$panic_fmt_rustflags"
if [ ${#jsc_unstable_args[@]} -gt 0 ]; then
	rustflags="${jsc_unstable_args[*]} $rustflags"
fi
# Cargo names the variable after the target: the triple, or a spec file's stem.
rustflags_variable=CARGO_TARGET_$(printf '%s' "$target" | tr 'a-z.-' 'A-Z__')_RUSTFLAGS
export "$rustflags_variable=$rustflags"

# Almost every dependency is a path dependency inside the copied tree, but not
# quite all: compiler-builtins pulls cfg-if from crates.io. A machine that has
# never built a stdlib has an empty registry cache, so those few are fetched
# while the network is still allowed. With a warm cache this is a no-op.
echo "==> fetching stdlib dependencies"
cargo "+$channel" fetch --manifest-path "$stdlib/library/core/Cargo.toml"
cargo "+$channel" fetch \
	--manifest-path "$stdlib/library/compiler-builtins/compiler-builtins/Cargo.toml"
cargo "+$channel" fetch --manifest-path "$stdlib/library/alloc/Cargo.toml"

# Offline from here on, so the builds below cannot drift from what was just
# fetched by reaching crates.io to refresh the index mid-build.
export CARGO_NET_OFFLINE=true

# Cargo's fingerprint covers the rustc version and the flags, but not the file a
# `-Zcodegen-backend` path points at. Without this the sysroot silently keeps the
# JavaScript an older backend emitted, and every zombie recorded inside `core`
# stays frozen at whatever that build thought was unsupported.
#
# $JS_EXTRA_ARGS is in the stamp too. Cargo does notice a rustflags change, but it
# keeps the rlibs of *both* builds in its deps directory under different metadata
# hashes, and two `libcore-*.rlib` in one sysroot is an error at every later use
# of it. Throwing the build directory away is what keeps exactly one.
stamp="$stdlib/.backend-stamp"
digest=$key
if [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$digest" ]; then
	echo "==> backend or options changed, discarding the previous sysroot build"
	rm -rf "$stdlib/library/target"
fi

start=$(date +%s)

echo "==> building core"
cargo "+$channel" ${jsc_cargo_args[@]+"${jsc_cargo_args[@]}"} build --release --target "$jsc_target" \
	--manifest-path "$stdlib/library/core/Cargo.toml"

echo "==> building compiler_builtins"
cargo "+$channel" ${jsc_cargo_args[@]+"${jsc_cargo_args[@]}"} build --release --target "$jsc_target" \
	--manifest-path "$stdlib/library/compiler-builtins/compiler-builtins/Cargo.toml" \
	--features compiler-builtins,mem

echo "==> building alloc"
cargo "+$channel" ${jsc_cargo_args[@]+"${jsc_cargo_args[@]}"} build --release --target "$jsc_target" \
	--manifest-path "$stdlib/library/alloc/Cargo.toml"

printf '%s' "$digest" >"$stamp"

# ---------------------------------------------------------------------------
# 4. installation (and thin `std` sysroot crate)
# ---------------------------------------------------------------------------

deps="$stdlib/library/target/$target/release/deps"
install="$root/build/sysroots/.install-$key-$$"
install_lib="$install/lib/rustlib/$target/lib"

rm -rf "$install"
mkdir -p "$install_lib"

# The newest of each, never every match: a stale rlib from an earlier set of flags
# would make `--sysroot` ambiguous, which rustc rejects outright.
found=0
for pattern in 'libcore-*.rlib' 'libcompiler_builtins-*.rlib' 'liballoc-*.rlib'; do
	newest=$(find "$deps" -maxdepth 1 -name "$pattern" -type f 2>/dev/null |
		tr '\n' '\0' | xargs -0 ls -t 2>/dev/null | head -n 1)
	[ -n "$newest" ] || continue
	cp "$newest" "$install_lib/"
	found=$((found + 1))
done

if [ "$found" -lt 3 ]; then
	echo "build_sysroot.sh: expected a core, a compiler_builtins and an alloc rlib in $deps" >&2
	ls -la "$deps" >&2 || true
	exit 1
fi

# Build the thin `mires-std` sysroot crate as `std` against the newly installed
# `core`, `compiler_builtins`, and `alloc`. Compiled WITHOUT `-Zforce-unstable-if-unmarked`
# so ordinary crates can use `std::*` without `#![feature(...)]`.
if [ -f "$root/mires-std/src/lib.rs" ]; then
	echo "==> building std (mires-std)"
	std_hash=$(printf '%s' "$key" | cut -c1-16)
	std_backend_args=(-Cllvm-args="js-producer=$(jsc_sha256_file "$dylib")")
	if [ -n "${JS_EXTRA_ARGS:-}" ]; then
		for arg in $JS_EXTRA_ARGS; do
			std_backend_args+=(-Cllvm-args="$arg")
		done
	fi
	rustc "+$channel" \
		--crate-name std \
		--crate-type rlib \
		--edition 2024 \
		--target "$jsc_target" \
		${jsc_unstable_args[@]+"${jsc_unstable_args[@]}"} \
		--sysroot "$install" \
		-Zcodegen-backend="$dylib" \
		-Zinline-mir \
		"$jsc_panic_flag" \
		-Ccodegen-units=1 \
		-Coverflow-checks=off \
		-Cdebug-assertions=off \
		-Cdebuginfo=0 \
		-Copt-level="${JSC_RUST_OPT_LEVEL:-3}" \
		-Cmetadata="mires_std_$std_hash" \
		-Cextra-filename="-$std_hash" \
		--remap-path-prefix "$root/=" \
		"${panic_fmt_rustc_args[@]}" \
		"${std_backend_args[@]}" \
		--out-dir "$install_lib" \
		"$root/mires-std/src/lib.rs"
	if [ ! -f "$install_lib/libstd-$std_hash.rlib" ]; then
		echo "build_sysroot.sh: expected libstd-$std_hash.rlib in $install_lib" >&2
		exit 1
	fi
fi

# Build the lightweight `mires-test` sysroot crate as `test` (`libtest`) against
# `core`, `compiler_builtins`, `alloc`, and `std` so `rustc --test` works natively.
if [ -f "$root/mires-test/src/lib.rs" ]; then
	echo "==> building test (mires-test)"
	test_hash=$(printf '%s' "$key" | cut -c1-16)
	test_backend_args=(-Cllvm-args="js-producer=$(jsc_sha256_file "$dylib")")
	if [ -n "${JS_EXTRA_ARGS:-}" ]; then
		for arg in $JS_EXTRA_ARGS; do
			test_backend_args+=(-Cllvm-args="$arg")
		done
	fi
	rustc "+$channel" \
		--crate-name test \
		--crate-type rlib \
		--edition 2024 \
		--target "$jsc_target" \
		${jsc_unstable_args[@]+"${jsc_unstable_args[@]}"} \
		--sysroot "$install" \
		-Zcodegen-backend="$dylib" \
		-Zinline-mir \
		"$jsc_panic_flag" \
		-Ccodegen-units=1 \
		-Coverflow-checks=off \
		-Cdebug-assertions=off \
		-Cdebuginfo=0 \
		-Copt-level="${JSC_RUST_OPT_LEVEL:-3}" \
		-Cmetadata="mires_test_$test_hash" \
		-Cextra-filename="-$test_hash" \
		--remap-path-prefix "$root/=" \
		"${panic_fmt_rustc_args[@]}" \
		"${test_backend_args[@]}" \
		--out-dir "$install_lib" \
		"$root/mires-test/src/lib.rs"
	if [ ! -f "$install_lib/libtest-$test_hash.rlib" ]; then
		echo "build_sysroot.sh: expected libtest-$test_hash.rlib in $install_lib" >&2
		exit 1
	fi
fi

elapsed=$(($(date +%s) - start))

# The backend options this sysroot was built with, for scripts/test.sh to compare
# against its own $JS_EXTRA_ARGS. An option that changes the JavaScript an item
# prints — js-minify, js-structure, js-queue — has to be the same for every object
# in a program: a generic instantiation codegenned both here and in the crate
# linking against it must come out spelled identically, or link.rs reports the two
# spellings as two different definitions of one item.
printf '%s' "${JS_EXTRA_ARGS:-}" >"$install/.js-args"
printf '%s' "${JSC_RUST_OPT_LEVEL:-}" >"$install/.rust-opt-level"
printf '%s' "$key" >"$install/.cache-key"
printf '%s' "$target" >"$install/.target"
mkdir -p "$root/build/sysroots"
rm -rf "$sysroot"
mv "$install" "$sysroot"
activate_legacy_default

echo
echo "==> sysroot: $sysroot"
for rlib in "$libdir"/*.rlib; do
	printf '    %-44s %10d bytes\n' "$(basename -- "$rlib")" "$(wc -c <"$rlib" | tr -d ' ')"
done
printf '    built in %ds\n' "$elapsed"
echo
echo "Compile a no_std crate against it with:"
echo "    scripts/compile_core.sh <src.rs> <out.js>"
