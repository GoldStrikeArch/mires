#!/usr/bin/env bash
# Runs every test natively and through Mires and compares results and output.
# Usage: run.sh [--open] [profile...]   (default: release-speed release-size dev)
#   --open  require exactly the known failures and their passing controls in each profile
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
open=0
if [ "${1:-}" = "--open" ]; then
	open=1
	shift
fi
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
	if [ "$open" = 0 ]; then
		"$compiler" "${args[@]}"
		continue
	fi
	node "$here/check-open.mjs" "$profile" "$compiler" "${args[@]}" --test open_bugs -- --ignored
	"$compiler" build --manifest-path "$here/no-memo/Cargo.toml" --mires-root "$repo" \
		--profile "$profile" --panic abort --ecma-target 2020 --runtime inline \
		--out-dir "$out/no-memo/dist" --no-dts --no-source-map --target-dir "$out/no-memo/target"
	node "$here/no-memo/check.mjs" "$profile" "$out/no-memo/dist/no_memo_probe.mjs"
done
