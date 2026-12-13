#!/usr/bin/env bash
# End-to-end dynamic shadow witness (`MIRES_DYNAMIC_WITNESS=1`) verification suite.
#
# Usage:
#   bash scripts/dynamic-witness-test.sh               # rebuilds mires-link, then verifies
#   bash scripts/dynamic-witness-test.sh --skip-build  # reuses target/release/mires-link

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

skip_build=0
for arg in "$@"; do
	case "$arg" in
	--skip-build) skip_build=1 ;;
	-h | --help)
		echo "Usage: bash scripts/dynamic-witness-test.sh [--skip-build]"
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
	37_native_vec
	81_bounds_range
	105_slice_iterator_cursor
	320_r3_loops_bounds
	421_safe_rust_regressions
)

echo "==> running core-tests under release-speed with MIRES_DYNAMIC_WITNESS=1"
(
	cd "$root"
	SKIP_BUILD=1 JS_EXTRA_ARGS='js-profile=release-speed' \
		bash scripts/test.sh --require-core "${core_fixtures[@]}"
)

echo "==> verifying dynamic shadow witnesses were emitted in compiled JS"
emitted_checks=0
for f in "${core_fixtures[@]}"; do
	js_file="$root/build/core/$f.js"
	if [ -f "$js_file" ] && grep -qE '__rt\.js_abort\(([123]e6|[123][0-9]{6})\)|mires: entered unreachable code' "$js_file"; then
		emitted_checks=$((emitted_checks + 1))
	fi
done
if [ "$emitted_checks" -eq 0 ]; then
	echo "dynamic-witness-test.sh: expected dynamic shadow witness checks in compiled core-tests JS, found 0" >&2
	exit 1
fi
echo "    verified live dynamic shadow checks present in $emitted_checks/${#core_fixtures[@]} core-tests JS outputs"

echo "==> running oracle/adversarial-safe (priority1_soundness_regressions) under release-speed with MIRES_DYNAMIC_WITNESS=1"
(
	cd "$root"
	node oracle/run-adversarial-safe.mjs \
		--profiles=release-speed \
		--only=priority1_soundness_regressions
)

echo "==> dynamic-witness-test.sh: ALL PASS"
