#!/usr/bin/env bash
# Runs every test natively and through Mires and compares results and output.
# Usage: run.sh [--regressions] [profile...]   (default: release-speed release-size dev)
#   --regressions  run just the compiler regressions and the no_memo probe
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
case "${1:-}" in
	--regressions|--open) regressions=1; shift ;;
	*) regressions=0 ;;
esac
[ $# -gt 0 ] || set -- release-speed release-size dev
unset CARGO_INCREMENTAL
compiler="$repo/target/release/cargo-mires"
for profile in "$@"; do
	case "$profile" in
		release) profile=release-speed ;;
		release-speed|release-size|release-fast|dev) ;;
		*) echo "Unknown profile: $profile" >&2; exit 2 ;;
	esac
	echo "==> $profile"
	out="$repo/build/library-matrix/native-diff/$profile"
	args=(test --manifest-path "$here/Cargo.toml" --mires-root "$repo" --profile "$profile"
		--target-dir "$out" --compare-stdout)
	if [ "$regressions" = 1 ]; then
		args+=(--test regressions --test maps)
	fi
	"$compiler" "${args[@]}"
	"$compiler" build --manifest-path "$here/no-memo/Cargo.toml" --mires-root "$repo" \
		--profile "$profile" --panic abort --ecma-target 2020 --runtime inline \
		--out-dir "$out/no-memo/dist" --no-dts --no-source-map --target-dir "$out/no-memo/target"
	node "$here/no-memo/check.mjs" "$profile" "$out/no-memo/dist/no_memo_probe.mjs"
done
