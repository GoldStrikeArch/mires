#!/usr/bin/env bash
# End-to-end dynamic shadow witness (`MIRES_DYNAMIC_WITNESS=1`) verification suite.
#
# Usage:
#   bash scripts/dynamic-witness-test.sh               # rebuilds mires-link, then verifies
#   bash scripts/dynamic-witness-test.sh --skip-build  # reuses target/release/mires-link
#   bash scripts/dynamic-witness-test.sh --core-only   # skips standalone-diff oracle

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

skip_build=0
core_only=0
for arg in "$@"; do
	case "$arg" in
	--skip-build) skip_build=1 ;;
	--core-only) core_only=1 ;;
	-h | --help)
		echo "Usage: bash scripts/dynamic-witness-test.sh [--skip-build] [--core-only]"
		exit 0
		;;
	*)
		echo "dynamic-witness-test.sh: unknown argument: $arg" >&2
		exit 2
		;;
	esac
done

unset CARGO_INCREMENTAL

if [ "$skip_build" -eq 0 ]; then
	echo "==> building release mires-link"
	(cd "$root" && cargo build --release --locked -p mires-link)
fi

if [ ! -x "$root/target/release/mires-link" ]; then
	echo "dynamic-witness-test.sh: missing $root/target/release/mires-link (re-run without --skip-build)" >&2
	exit 1
fi

export MIRES_DYNAMIC_WITNESS=1
export MIRES_WITNESS_CHECK=1
export MIRES_WITNESS_STRICT=1

core_fixtures=(
	05_slice_index
	12_slice_iter
	13_sort
	21_vec
	24_enum_repr
	29_rc
	37_native_vec
	65_flat_abi_spill
	75_repr_native_vec
	81_bounds_range
	97_slice_lanes
	98_product_lanes
	105_slice_iterator_cursor
	320_r3_loops_bounds
	421_safe_rust_regressions
	442_nested_array_raw_eq
	465_pod_homogeneous_byte_views
)

echo "==> running core-tests under release-speed with MIRES_DYNAMIC_WITNESS=1"
(
	cd "$root"
	SKIP_BUILD=1 JS_EXTRA_ARGS='js-profile=release-speed' \
		bash scripts/test.sh --require-core "${core_fixtures[@]}"
)

echo "==> verifying dynamic shadow witnesses were emitted in compiled JS"
emitted_checks=0
check_pattern='__rt\.js_abort\(([1-9]|1[0-4])(e6|[0-9]{6})\)|dynamic witness \[(bce|gvn|licm|slice_forward|abi_flat|enum_repr|pod_flat|static_fold|js_string|slice_sort|scalar_cmp|native_rc|native_vec|soa_vec)\]|mires: entered unreachable code'
for f in "${core_fixtures[@]}"; do
	js_file="$root/build/core/$f.js"
	if [ -f "$js_file" ] && grep -qE "$check_pattern" "$js_file"; then
		emitted_checks=$((emitted_checks + 1))
	fi
done
if [ "$emitted_checks" -eq 0 ]; then
	echo "dynamic-witness-test.sh: expected dynamic shadow witness checks in compiled core-tests JS, found 0" >&2
	exit 1
fi
echo "    verified live dynamic shadow checks present in $emitted_checks/${#core_fixtures[@]} core-tests JS outputs"

assert_file_family_emitted() {
	local js_file="$1"
	local display_name="$2"
	local label="$3"
	local pattern="$4"
	if [ ! -f "$js_file" ] || ! grep -qE "$pattern" "$js_file"; then
		echo "dynamic-witness-test.sh: expected $label shadow checks in $display_name" >&2
		exit 1
	fi
	echo "    verified $label shadow checks active in $display_name"
}

assert_family_emitted() {
	local fixture="$1"
	local label="$2"
	local pattern="$3"
	assert_file_family_emitted "$root/build/core/$fixture.js" "$fixture.js" "$label" "$pattern"
}

assert_family_emitted "24_enum_repr" "enum_repr" '__rt\.js_abort\((6e6|6[0-9]{6})\)|dynamic witness \[enum_repr\]'
assert_family_emitted "421_safe_rust_regressions" "slice_forward" '__rt\.js_abort\((4e6|4[0-9]{6})\)|dynamic witness \[slice_forward\]'
assert_family_emitted "21_vec" "abi_flat" '__rt\.js_abort\((5e6|5[0-9]{6})\)|dynamic witness \[abi_flat\]'
assert_family_emitted "421_safe_rust_regressions" "abi_flat (niche product)" 'dynamic witness \[abi_flat\]'
assert_family_emitted "465_pod_homogeneous_byte_views" "pod_flat" '__rt\.js_abort\((7e6|7[0-9]{6})\)|dynamic witness \[pod_flat\]'
assert_family_emitted "13_sort" "slice_sort/bce/licm" '__rt\.js_abort\(([13]|10)(e6|[0-9]{6})\)|dynamic witness \[(slice_sort|bce|licm)\]'
assert_family_emitted "29_rc" "native_rc" '__rt\.js_abort\((12e6|12[0-9]{6})\)|dynamic witness \[native_rc\]'
assert_family_emitted "75_repr_native_vec" "native_vec" '__rt\.js_abort\((13e6|13[0-9]{6})\)|dynamic witness \[native_vec\]'

if [ "$core_only" -eq 0 ]; then
	dw_standalone_dir=$(mktemp -d "${TMPDIR:-/tmp}/mires-dw-standalone.XXXXXX")
	trap 'rm -rf "$dw_standalone_dir"' EXIT
	echo "==> running oracle/run-standalone-diff.mjs under release-speed with MIRES_DYNAMIC_WITNESS=1"
	(
		cd "$root"
		node oracle/run-standalone-diff.mjs \
			--profiles release-speed \
			--dynamic-witness \
			--dump-js "$dw_standalone_dir"
	)
	assert_file_family_emitted \
		"$dw_standalone_dir/release-speed/i05_soa_vec_active_tier_pin.mjs" \
		"i05_soa_vec_active_tier_pin.mjs" \
		"soa_vec" \
		'__rt\.js_abort\((14e6|14[0-9]{6})\)|dynamic witness \[soa_vec\]'
fi

echo "==> running oracle/adversarial-safe (all targets) under release-speed with MIRES_DYNAMIC_WITNESS=1"
(
	cd "$root"
	node oracle/run-adversarial-safe.mjs \
		--profiles=release-speed \
		--engines=node \
		--dynamic-witness
)

echo "==> dynamic-witness-test.sh: ALL PASS"
