#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cd "$root"

# Seed the corpus on a clean checkout so optimizer property tests cannot
# pass after examining zero functions.
if ! find build/corpus -type f -name '*.o' -print -quit 2>/dev/null | grep -q .; then
	if [ "${SKIP_BUILD:-0}" != "1" ]; then
		scripts/build.sh >/dev/null
	fi
	target/release/cargo-mires sysroot --profile dev --panic unwind --panic-fmt full --mires-root "$root" >/dev/null
	for fixture in 60_virtual_struct_merge 77_pea_merge_materialize 81_bounds_range; do
		JS_EXTRA_ARGS='js-opt=on' \
			scripts/compile_core.sh "examples/core-tests/$fixture.rs" \
			"build/corpus/$fixture.js" >/dev/null
	done
fi
export MIRES_SSA_FIXTURES_REQUIRED=1
export MIRES_WITNESS_CHECK=1

cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export MIRES_WITNESS_STRICT=1
node --test scripts/native-values.test.mjs scripts/host-future-driver.test.mjs \
    scripts/runtime-*.test.mjs \
    packages/unplugin-mires/test.mjs packages/vite-plugin-mires/test.mjs \
    packages/mires-cli/test.mjs
# Removing no-op landing pads must not change which bodies keep executable cleanup.
bash scripts/noop-landing-pads-test.sh
# A single module cannot expose import collisions or initialization cycles across chunks.
JS_EXTRA_ARGS='js-opt=on' bash scripts/chunk-test.sh
