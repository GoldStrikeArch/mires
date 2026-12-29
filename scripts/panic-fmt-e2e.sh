#!/usr/bin/env bash
# End-to-end verification for Wave 6A: `--panic-fmt minimal|full`.
#
# Verifies:
#   1. Single-export `Option::unwrap()` in release-size & release-speed (default minimal)
#      is < 2 KB, contains zero `core::fmt::Formatter` / `core::fmt::write`, and preserves
#      the static panic message on null/undefined.
#   2. Single-export `Result::unwrap()` in release-size & release-speed (default minimal)
#      contains zero `core::fmt::write` / `fmt::Debug`, shrinks dramatically vs `--panic-fmt full`,
#      and preserves the caller's message (`Result::unwrap()`) in minimal vs formatted `/boom/` in full.
#   3. Full 5-export crate (`add`, `opt_unwrap`, `res_unwrap`, `slice_get`, `dyn_panic`)
#      across `release-speed` (default minimal), `release-speed --panic-fmt full`, and
#      `dev` (default full).
#   4. `cargo-mires test --release` defaults to `full` panic formatting so
#      `#[should_panic(expected = "negative: -7")]` passes out of the box.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="${CARGO_MIRES_BIN:-$root/target/release/cargo-mires}"

if [ ! -x "$cargo_mires" ]; then
	echo "panic-fmt-e2e.sh: missing release cargo-mires at $cargo_mires" >&2
	echo "panic-fmt-e2e.sh: run 'bash scripts/build.sh --locked' from the repository root" >&2
	exit 1
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/mires-panic-fmt-e2e.XXXXXX")
trap 'rm -rf "$work"' EXIT

shared_target="$work/target"

write_crate() {
	local dir=$1
	local name=$2
	local body=$3
	mkdir -p "$dir/src"
	cat >"$dir/Cargo.toml" <<EOF
[package]
name = "$name"
version = "0.1.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
EOF
	printf '%s\n' "$body" >"$dir/src/lib.rs"
}

file_size() {
	wc -c <"$1" | tr -d '[:space:]'
}

assert_no_core_fmt() {
	local file=$1
	local label=$2
	if grep -Eq 'core\$fmt\$Formatter|core\$fmt\$write|fmt\$Debug|alloc\$fmt\$format' "$file"; then
		echo "FAIL [$label]: unexpected core::fmt / Debug formatting symbols found in $file:" >&2
		grep -Eo '[A-Za-z0-9_$]*(fmt\$Formatter|fmt\$write|fmt\$Debug|fmt\$format)[A-Za-z0-9_$]*' "$file" | sort -u >&2
		exit 1
	fi
}

echo "==> [1/4] Single-export Option::unwrap() bundle size & runtime verification"
opt_dir="$work/opt_unwrap_crate"
write_crate "$opt_dir" "opt_unwrap_crate" 'use mires::prelude::*;

#[js_export]
pub fn opt_unwrap(x: Option<i32>) -> i32 {
    x.unwrap()
}'

"$cargo_mires" build --manifest-path "$opt_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-size --no-source-map --no-dts \
	--out-dir "$work/out/opt-rel-size-min" >/dev/null
"$cargo_mires" build --manifest-path "$opt_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-size --panic-fmt full --no-source-map --no-dts \
	--out-dir "$work/out/opt-rel-size-full" >/dev/null
"$cargo_mires" build --manifest-path "$opt_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --no-source-map --no-dts \
	--out-dir "$work/out/opt-rel-speed-min" >/dev/null
"$cargo_mires" build --manifest-path "$opt_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --panic-fmt full --no-source-map --no-dts \
	--out-dir "$work/out/opt-rel-speed-full" >/dev/null
"$cargo_mires" build --manifest-path "$opt_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-size --debug-names --no-source-map --no-dts \
	--out-dir "$work/out/opt-rel-size-min-names" >/dev/null

opt_size_min_mjs="$work/out/opt-rel-size-min/opt_unwrap_crate.mjs"
opt_size_full_mjs="$work/out/opt-rel-size-full/opt_unwrap_crate.mjs"
opt_speed_min_mjs="$work/out/opt-rel-speed-min/opt_unwrap_crate.mjs"
opt_speed_full_mjs="$work/out/opt-rel-speed-full/opt_unwrap_crate.mjs"
opt_names_mjs="$work/out/opt-rel-size-min-names/opt_unwrap_crate.mjs"

opt_size_min_bytes=$(file_size "$opt_size_min_mjs")
opt_size_full_bytes=$(file_size "$opt_size_full_mjs")
opt_speed_min_bytes=$(file_size "$opt_speed_min_mjs")
opt_speed_full_bytes=$(file_size "$opt_speed_full_mjs")

echo "    Option::unwrap() release-size:  minimal=${opt_size_min_bytes} B  vs  full=${opt_size_full_bytes} B"
echo "    Option::unwrap() release-speed: minimal=${opt_speed_min_bytes} B  vs  full=${opt_speed_full_bytes} B"

assert_no_core_fmt "$opt_size_min_mjs" "opt release-size minimal"
assert_no_core_fmt "$opt_speed_min_mjs" "opt release-speed minimal"
assert_no_core_fmt "$opt_names_mjs" "opt release-size minimal --debug-names"

if [ "$opt_size_min_bytes" -ge 2048 ]; then
	echo "FAIL: opt_unwrap release-size minimal is ${opt_size_min_bytes} B (expected < 2048 B)" >&2
	exit 1
fi
if [ "$opt_speed_min_bytes" -ge 2048 ]; then
	echo "FAIL: opt_unwrap release-speed minimal is ${opt_speed_min_bytes} B (expected < 2048 B)" >&2
	exit 1
fi

node --input-type=module -e '
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

for (const file of process.argv.slice(1)) {
  const mod = await import(pathToFileURL(file).href);
  assert.equal(mod.optUnwrap(42), 42);
  assert.throws(() => mod.optUnwrap(null), /called `Option::unwrap\(\)` on a `None` value/);
  assert.throws(() => mod.optUnwrap(undefined), /called `Option::unwrap\(\)` on a `None` value/);
}
' "$opt_size_min_mjs" "$opt_speed_min_mjs"

echo "==> [2/4] Single-export Result::unwrap() bundle size & runtime verification"
res_dir="$work/res_unwrap_crate"
write_crate "$res_dir" "res_unwrap_crate" 'use mires::prelude::*;

#[js_export]
pub fn res_unwrap(ok: bool) -> i32 {
    if ok { Ok(42) } else { Err(String::from("boom")) }.unwrap()
}'

"$cargo_mires" build --manifest-path "$res_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-size --no-source-map --no-dts \
	--out-dir "$work/out/res-rel-size-min" >/dev/null
"$cargo_mires" build --manifest-path "$res_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-size --panic-fmt full --no-source-map --no-dts \
	--out-dir "$work/out/res-rel-size-full" >/dev/null
"$cargo_mires" build --manifest-path "$res_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --no-source-map --no-dts \
	--out-dir "$work/out/res-rel-speed-min" >/dev/null
"$cargo_mires" build --manifest-path "$res_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --panic-fmt full --no-source-map --no-dts \
	--out-dir "$work/out/res-rel-speed-full" >/dev/null
"$cargo_mires" build --manifest-path "$res_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --debug-names --no-source-map --no-dts \
	--out-dir "$work/out/res-rel-speed-min-names" >/dev/null

res_size_min_mjs="$work/out/res-rel-size-min/res_unwrap_crate.mjs"
res_size_full_mjs="$work/out/res-rel-size-full/res_unwrap_crate.mjs"
res_speed_min_mjs="$work/out/res-rel-speed-min/res_unwrap_crate.mjs"
res_speed_full_mjs="$work/out/res-rel-speed-full/res_unwrap_crate.mjs"
res_names_mjs="$work/out/res-rel-speed-min-names/res_unwrap_crate.mjs"

res_size_min_bytes=$(file_size "$res_size_min_mjs")
res_size_full_bytes=$(file_size "$res_size_full_mjs")
res_speed_min_bytes=$(file_size "$res_speed_min_mjs")
res_speed_full_bytes=$(file_size "$res_speed_full_mjs")

echo "    Result::unwrap() release-size:  minimal=${res_size_min_bytes} B  vs  full=${res_size_full_bytes} B"
echo "    Result::unwrap() release-speed: minimal=${res_speed_min_bytes} B  vs  full=${res_speed_full_bytes} B"

assert_no_core_fmt "$res_size_min_mjs" "res release-size minimal"
assert_no_core_fmt "$res_speed_min_mjs" "res release-speed minimal"
assert_no_core_fmt "$res_names_mjs" "res release-speed minimal --debug-names"

if [ "$((res_size_min_bytes * 3))" -ge "$res_size_full_bytes" ]; then
	echo "FAIL: res_unwrap release-size minimal (${res_size_min_bytes} B) did not shrink dramatically vs full (${res_size_full_bytes} B)" >&2
	exit 1
fi

node --input-type=module -e '
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const [minFile, fullFile] = process.argv.slice(1);
const minMod = await import(pathToFileURL(minFile).href);
assert.equal(minMod.resUnwrap(true), 42);
assert.throws(() => minMod.resUnwrap(false), /called `Result::unwrap\(\)` on an `Err` value/);

const fullMod = await import(pathToFileURL(fullFile).href);
assert.equal(fullMod.resUnwrap(true), 42);
assert.throws(() => fullMod.resUnwrap(false), /boom/);
' "$res_speed_min_mjs" "$res_speed_full_mjs"

echo "==> [3/4] Full 5-export crate across release-speed (minimal), release-speed --panic-fmt full, and dev (full)"
full_dir="$work/panic_fmt_full_crate"
write_crate "$full_dir" "panic_fmt_full_crate" 'use mires::prelude::*;

#[js_export]
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[js_export]
pub fn opt_unwrap(x: Option<i32>) -> i32 {
    x.unwrap()
}

#[js_export]
pub fn res_unwrap(ok: bool) -> i32 {
    if ok { Ok(42) } else { Err(String::from("boom")) }.unwrap()
}

#[js_export]
pub fn slice_get(xs: &[i32], i: usize) -> i32 {
    xs[i]
}

#[js_export]
pub fn dyn_panic(n: i32) -> i32 {
    if n < 0 {
        panic!("negative: {n}");
    }
    n
}'

"$cargo_mires" build --manifest-path "$full_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --no-source-map --no-dts \
	--out-dir "$work/out/full-rel-min" >/dev/null
"$cargo_mires" build --manifest-path "$full_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --debug-names --no-source-map --no-dts \
	--out-dir "$work/out/full-rel-min-names" >/dev/null
"$cargo_mires" build --manifest-path "$full_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile release-speed --panic-fmt full --no-source-map --no-dts \
	--out-dir "$work/out/full-rel-full" >/dev/null
"$cargo_mires" build --manifest-path "$full_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --profile dev --no-source-map --no-dts \
	--out-dir "$work/out/full-dev" >/dev/null

full_rel_min_mjs="$work/out/full-rel-min/panic_fmt_full_crate.mjs"
full_rel_min_names_mjs="$work/out/full-rel-min-names/panic_fmt_full_crate.mjs"
full_rel_full_mjs="$work/out/full-rel-full/panic_fmt_full_crate.mjs"
full_dev_mjs="$work/out/full-dev/panic_fmt_full_crate.mjs"

full_min_bytes=$(file_size "$full_rel_min_mjs")
full_full_bytes=$(file_size "$full_rel_full_mjs")
full_dev_bytes=$(file_size "$full_dev_mjs")
echo "    Full crate release-speed: minimal=${full_min_bytes} B  vs  full=${full_full_bytes} B  (dev=${full_dev_bytes} B)"

assert_no_core_fmt "$full_rel_min_mjs" "full crate release-speed minimal"
assert_no_core_fmt "$full_rel_min_names_mjs" "full crate release-speed minimal --debug-names"

if [ "$((full_min_bytes * 2))" -ge "$full_full_bytes" ]; then
	echo "FAIL: full crate minimal (${full_min_bytes} B) did not shrink dramatically vs full (${full_full_bytes} B)" >&2
	exit 1
fi

node --input-type=module -e '
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const [minFile, fullRelFile, devFile] = process.argv.slice(1);

const minMod = await import(pathToFileURL(minFile).href);
assert.equal(minMod.add(3, 4), 7);
assert.equal(minMod.optUnwrap(9), 9);
assert.throws(() => minMod.optUnwrap(null), /called .*Option::unwrap.*None/);
assert.equal(minMod.resUnwrap(true), 42);
assert.throws(() => minMod.resUnwrap(false), /called `Result::unwrap\(\)` on an `Err` value/);
assert.equal(minMod.sliceGet([10, 20], 1), 20);
assert.throws(() => minMod.sliceGet([1, 2], 5), /index out of bounds/);
assert.equal(minMod.dynPanic(5), 5);
assert.throws(() => minMod.dynPanic(-7), /panicked/);

for (const fullFile of [fullRelFile, devFile]) {
  const mod = await import(pathToFileURL(fullFile).href);
  assert.equal(mod.add(3, 4), 7);
  assert.equal(mod.optUnwrap(9), 9);
  assert.throws(() => mod.optUnwrap(null), /called .*Option::unwrap.*None/);
  assert.equal(mod.resUnwrap(true), 42);
  assert.throws(() => mod.resUnwrap(false), /boom/);
  assert.equal(mod.sliceGet([10, 20], 1), 20);
  assert.throws(() => mod.sliceGet([1, 2], 5), /index out of bounds/);
  assert.equal(mod.dynPanic(5), 5);
  assert.throws(() => mod.dynPanic(-7), /negative: -7/);
}
' "$full_rel_min_mjs" "$full_rel_full_mjs" "$full_dev_mjs"

echo "==> [4/4] cargo-mires test --release defaults to full panic formatting"
test_dir="$work/panic_fmt_test_crate"
mkdir -p "$test_dir/src"
cat >"$test_dir/Cargo.toml" <<EOF
[package]
name = "panic_fmt_test_crate"
version = "0.1.0"
edition = "2021"
publish = false
EOF
cat >"$test_dir/src/lib.rs" <<'EOF'
pub fn check_non_negative(n: i32) -> i32 {
    if n < 0 {
        panic!("negative: {n}");
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_non_negative() {
        assert_eq!(check_non_negative(5), 5);
    }

    #[test]
    #[should_panic(expected = "negative: -7")]
    fn dynamic_panic_message_preserved_in_release_test() {
        let _ = check_non_negative(-7);
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn result_unwrap_debug_payload_preserved_in_release_test() {
        let r: Result<i32, String> = Err(String::from("boom"));
        let _ = r.unwrap();
    }
}
EOF

"$cargo_mires" test --manifest-path "$test_dir/Cargo.toml" --mires-root "$root" \
	--target-dir "$shared_target" --release

echo "panic-fmt-e2e.sh: ALL CHECKS PASSED"
