#!/usr/bin/env bash
#
# The cheap pre-landing check every workstream runs before it reports done:
# formatting, clippy with warnings denied, and the workspace unit tests. The
# fixture suites (test.sh, emit-test.sh, ...) are separate because they need
# sysroots. This one needs cargo and the one `js-opt=on` sysroot
# it builds itself for the property-test corpus, which is also what the small
# chunk suite at the end (scripts/chunk-test.sh) links against.
#
#   scripts/check.sh

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cd "$root"

# The property tests take their corpus from `build/`. Seed a clean checkout with three small,
# complementary real-core fixtures before running them; otherwise PEA, range, DCE, and summary
# tests can all report success after examining zero functions.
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
# The UI integration is not part of the standalone compiler workspace.
node --test scripts/native-values.test.mjs scripts/host-future-driver.test.mjs \
    scripts/runtime-*.test.mjs \
    packages/unplugin-mires/test.mjs packages/vite-plugin-mires/test.mjs
# Removing no-op landing pads must not change which bodies keep executable cleanup.
bash scripts/noop-landing-pads-test.sh
# The core fixtures that carry a `.chunks` file, built split and run (or refused), in the one mode
# the corpus above uses. What a split can get wrong -- a chunk declaring a name it also imports, a
# cycle of statics printed as plain `let`s, a split that has to be refused -- shows only when the
# program is split, and no other suite here splits one. About a minute.
JS_EXTRA_ARGS='js-opt=on' bash scripts/chunk-test.sh
