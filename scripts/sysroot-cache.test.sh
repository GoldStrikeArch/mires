#!/usr/bin/env bash

set -euo pipefail
# The checks below describe the abort mode's keys (selected explicitly with `JSC_PANIC=abort`); the
# default unwind mode's keys (unset / `JSC_PANIC=unwind`) are checked at the end.
export JSC_PANIC=abort

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=sysroot-cache.sh
source "$script_dir/sysroot-cache.sh"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/root/target/release" "$work/bin"
printf 'channel = "nightly-test"\n' >"$work/root/rust-toolchain.toml"
printf 'backend-a' >"$work/root/target/release/backend"
mkdir -p "$work/root/patches"
printf 'patch-a' >"$work/root/patches/0001.patch"
cat >"$work/bin/rustc" <<'EOF'
#!/usr/bin/env bash
printf 'rustc 1.99.0\ncommit-hash: %s\nhost: test-host\n' "${FAKE_RUSTC_COMMIT:-aaa}"
EOF
chmod +x "$work/bin/rustc"
export PATH="$work/bin:$PATH"

key() {
	jsc_sysroot_key "$work/root" "${JSC_TARGET:-wasm32-unknown-unknown}" \
		"$work/root/target/release/backend"
}

baseline=$(JS_EXTRA_ARGS='' key)

# Single-sysroot invariant: all valid profiles and all link-only options share ONE cache key
# because JIR-S object contents do not depend on optimization, minification, ECMA target, string
# representation, or lane/report flags.
for profile in dev release release-speed release-size release-balanced; do
	[ "$(JS_EXTRA_ARGS="js-profile=$profile" key)" = "$baseline" ]
done

for link_only in \
	'js-opt=off' \
	'js-opt=on' \
	'js-opt=on js-opt-passes=sroa' \
	'js-opt=on js-opt-passes=ast-dce,future-poller' \
	'js-opt=on js-opt-passes=all' \
	'js-opt=on js-opt-passes=none' \
	'js-minify=off' \
	'js-minify=locals' \
	'js-minify=on' \
	'js-ecma-target=2018' \
	'js-ecma-target=latest' \
	'js-cleanup=on' \
	'js-cleanup=off' \
	'js-jir=on' \
	'js-lane=jir' \
	'js-lane-sidecar=on' \
	'js-lane-report=/tmp/lane.json' \
	'js-jir-dump-conflicts=/tmp/c.json' \
	'js-opt-weight-alloc=40' \
	'js-str=bytes' \
	'js-comments=off js-source-map=on js-modules=esm' \
	'js-profile=release-speed js-minify=locals js-opt=off js-ecma-target=latest js-cleanup=off'; do
	[ "$(JS_EXTRA_ARGS="$link_only" key)" = "$baseline" ]
done

# `js-names` is the sole emit-affecting option and busts the cache, with whitespace normalization
# and last-value-wins semantics.
mangled=$(JS_EXTRA_ARGS='js-names=mangled' key)
readable=$(JS_EXTRA_ARGS='js-names=readable' key)
[ "$mangled" != "$baseline" ]
[ "$readable" != "$mangled" ]

reordered=$(JS_EXTRA_ARGS='  js-minify=on   js-names=mangled  js-opt=on ' key)
[ "$mangled" = "$reordered" ]

last_mangled=$(JS_EXTRA_ARGS='js-names=readable js-names=mangled' key)
last_readable=$(JS_EXTRA_ARGS='js-names=mangled js-names=readable' key)
[ "$last_mangled" = "$mangled" ]
[ "$last_readable" = "$readable" ]

selected=$(JSC_SYSROOT_ARGS='js-names=mangled' JS_EXTRA_ARGS='js-comments=off' key)
[ "$selected" = "$mangled" ]
selected_profile=$(JSC_SYSROOT_ARGS='js-profile=release-balanced js-opt=on' key)
[ "$selected_profile" = "$baseline" ]

# Unknown profiles keep a key of their own rather than quietly sharing the default sysroot.
bad_profile=$(JS_EXTRA_ARGS='js-profile=bogus' key)
[ "$bad_profile" != "$baseline" ]
[ "$bad_profile" != "$mangled" ]
removed_profile=$(JS_EXTRA_ARGS='js-profile=report' key)
[ "$removed_profile" != "$baseline" ]

opt_one=$(JS_EXTRA_ARGS='js-profile=release-speed' JSC_RUST_OPT_LEVEL=1 key)
[ "$opt_one" != "$baseline" ]

printf 'backend-b' >"$work/root/target/release/backend"
backend_b=$(JS_EXTRA_ARGS='' key)
[ "$backend_b" != "$baseline" ]

printf 'patch-b' >"$work/root/patches/0001.patch"
patch_b=$(JS_EXTRA_ARGS='' key)
[ "$patch_b" != "$baseline" ]
[ "$patch_b" != "$backend_b" ]
printf 'patch-a' >"$work/root/patches/0001.patch"

printf 'backend-a' >"$work/root/target/release/backend"
mkdir -p "$work/root/mires-test/src"
printf '[package]\nname = "mires-test"\n' >"$work/root/mires-test/Cargo.toml"
printf 'pub fn a() {}\n' >"$work/root/mires-test/src/lib.rs"
mires_test_a=$(JS_EXTRA_ARGS='' key)
[ "$mires_test_a" != "$baseline" ]
printf 'pub fn b() {}\n' >"$work/root/mires-test/src/lib.rs"
mires_test_b=$(JS_EXTRA_ARGS='' key)
[ "$mires_test_b" != "$mires_test_a" ]
rm -rf "$work/root/mires-test"
[ "$(JS_EXTRA_ARGS='' key)" = "$baseline" ]

rustc_b=$(FAKE_RUSTC_COMMIT=bbb JS_EXTRA_ARGS='' key)
[ "$rustc_b" != "$baseline" ]

target_b=$(JSC_TARGET=test-target JS_EXTRA_ARGS='' key)
[ "$target_b" != "$baseline" ]

path=$(JS_EXTRA_ARGS='js-names=mangled' \
	jsc_sysroot_path "$work/root" wasm32-unknown-unknown "$work/root/target/release/backend")
[ "$path" = "$work/root/build/sysroots/$mangled" ]

resolve_sysroot() {
	jsc_resolve_sysroot "$work/root" wasm32-unknown-unknown "$work/root/target/release/backend"
}
mkdir -p "$path/lib/rustlib/wasm32-unknown-unknown/lib"
[ "$(JS_EXTRA_ARGS='js-names=mangled' resolve_sysroot)" = "$path" ]
[ ! -e "$work/root/build/sysroot" ]
mkdir -p "$work/root/build/sysroot/lib/rustlib/wasm32-unknown-unknown/lib"
[ "$(JS_EXTRA_ARGS='' resolve_sysroot)" = "$work/root/build/sysroot" ]
[ "$(JS_EXTRA_ARGS='js-opt=on js-profile=release-speed' resolve_sysroot)" = "$work/root/build/sysroot" ]
[ "$(JS_EXTRA_ARGS='js-names=mangled' resolve_sysroot)" != "$work/root/build/sysroot" ]
[ "$(JS_EXTRA_ARGS='' JSC_RUST_OPT_LEVEL=1 resolve_sysroot)" != "$work/root/build/sysroot" ]
mv "$work/root/build/sysroot" "$work/root/build/old-default"
ln -s "$path" "$work/root/build/sysroot"
[ "$(JS_EXTRA_ARGS='' resolve_sysroot)" != "$work/root/build/sysroot" ]

mkdir -p "$work/links/old" "$work/links/new"
ln -s old "$work/links/current"
ln -s new "$work/links/replacement"
jsc_replace_symlink "$work/links/replacement" "$work/links/current"
[ "$(readlink "$work/links/current")" = new ]
[ ! -e "$work/links/old/replacement" ]

# The compiler is two programs, and only one of them decides what an object file contains. The
# key digests the backend dylib alone, so editing `jsc-link` -- the whole linker and optimizer --
# leaves every cached sysroot valid, and editing the backend invalidates them. That is the property
# the producer/consumer split exists for; `scripts/build.sh` builds both binaries into the same
# directory, which is what makes it worth pinning here.
printf 'linker-a' >"$work/root/target/release/jsc-link"
with_linker_a=$(JS_EXTRA_ARGS='js-profile=release-speed js-minify=on' key)
[ "$with_linker_a" = "$baseline" ]
printf 'linker-b' >"$work/root/target/release/jsc-link"
with_linker_b=$(JS_EXTRA_ARGS='js-profile=release-speed js-minify=on' key)
[ "$with_linker_b" = "$baseline" ]

printf 'backend-b' >"$work/root/target/release/backend"
with_backend_b=$(JS_EXTRA_ARGS='js-profile=release-speed js-minify=on' key)
[ "$with_backend_b" != "$baseline" ]
printf 'backend-a' >"$work/root/target/release/backend"

printf 'sysroot cache key checks passed\n'

# The unwind build mode (unset or `JSC_PANIC=unwind`, the default) is keyed apart from every
# abort sysroot (`JSC_PANIC=abort`): its panic strategy, its target and the target spec's content
# join the key. All valid profiles and link-only flags share one unwind sysroot, while `js-names`
# and unknown profiles still bust it. `abort` is the opt-in override, and anything else is refused.
unset JSC_PANIC
mkdir -p "$work/root/targets"
printf 'spec-a' >"$work/root/targets/mires32-unwind.json"
unwind_key() { JSC_TARGET=mires32-unwind key; }
[ "$(JSC_PANIC=abort JS_EXTRA_ARGS='js-profile=release-speed js-minify=on' key)" = "$baseline" ]
unwind=$(JS_EXTRA_ARGS='' unwind_key)
[ "$unwind" = "$(JSC_PANIC=unwind JS_EXTRA_ARGS='' unwind_key)" ]
[ "$unwind" != "$baseline" ]
[ "$unwind" != "$(JSC_PANIC=unwind JS_EXTRA_ARGS='' key)" ]
for profile in dev release release-speed release-size release-balanced; do
	[ "$(JS_EXTRA_ARGS="js-profile=$profile" unwind_key)" = "$unwind" ]
done
[ "$(JS_EXTRA_ARGS='js-opt=on js-minify=on js-cleanup=on' unwind_key)" = "$unwind" ]
[ "$(JS_EXTRA_ARGS='js-names=mangled' unwind_key)" != "$unwind" ]
[ "$(JS_EXTRA_ARGS='js-profile=bogus' unwind_key)" != "$unwind" ]
[ "$(JS_EXTRA_ARGS='js-profile=release-balanced js-cleanup=on' jsc_sysroot_args)" = '' ]
[ "$(JSC_PANIC=unwind JS_EXTRA_ARGS='js-profile=release-balanced js-cleanup=on' jsc_sysroot_args)" = '' ]
[ "$(JSC_SYSROOT_ARGS='js-cleanup=on' JS_EXTRA_ARGS='js-opt=on' jsc_sysroot_args)" = '' ]
[ "$(JS_EXTRA_ARGS='' jsc_sysroot_args)" = '' ]
[ "$(JS_EXTRA_ARGS='js-profile=release-speed js-names=mangled' jsc_sysroot_args)" = 'js-names=mangled' ]
[ "$(jsc_mode_backend_args 'js-profile=release-balanced js-lane=jir')" = \
	'js-profile=release-balanced js-lane=jir js-cleanup=off' ]
[ "$(JSC_PANIC=abort jsc_mode_backend_args '  js-opt=on ')" = '  js-opt=on ' ]
printf 'spec-b' >"$work/root/targets/mires32-unwind.json"
[ "$(JS_EXTRA_ARGS='' unwind_key)" != "$unwind" ]
[ "$(JSC_PANIC=abort JS_EXTRA_ARGS='' key)" = "$baseline" ]
rm "$work/root/targets/mires32-unwind.json"
refused() { if ("$@") >/dev/null 2>&1; then echo "not refused: $*" >&2; exit 1; fi; }
refused unwind_key
JSC_PANIC=unwind refused unwind_key
refused env JSC_PANIC=Unwind bash -c "source '$script_dir/sysroot-cache.sh' && jsc_sysroot_args"
JSC_PANIC=Unwind refused key
printf 'unwind mode cache key checks passed\n'
