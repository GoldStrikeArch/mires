#!/usr/bin/env bash
# End-to-end regression suite for incremental edit-then-rebuild parity across
# `release-fast`, `release-speed`, `release-size`, and `dev`:
# - Default mode (`MIRES_LEAF_FASTPATH` unset -> Cargo + `mires-link --daemon`):
#   verifies leaf replay stays OFF by default, edit-then-rebuild byte-for-byte
#   parity across all 4 profiles, same-package `lib.rs` + `main.rs` (`--bin`),
#   and simultaneous different-`--features` builds sharing a target dir.
# - Explicit opt-in mode (`MIRES_LEAF_FASTPATH=1`): enforces via `--verbose`
#   logs that `leaf_replay` records plans, hits zero-change skips, executes
#   direct `rustc` replays, invalidates on `.cargo/config.toml` includes and
#   nested path deps, scrubs secrets, preserves Cargo fingerprint coherence on
#   env revert, and isolates subdirectory `.cargo/config.toml` invocations.

set -euo pipefail
unset CARGO_INCREMENTAL MIRES_DAEMON_DISABLE MIRES_CACHE_DISABLE MIRES_CACHE_DIR MIRES_LEAF_FASTPATH MIRES_NO_LEAF_FASTPATH

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="${CARGO_MIRES_BIN:-$root/target/release/cargo-mires}"
mires_link="$root/target/release/mires-link"

if [ ! -x "$cargo_mires" ] || [ ! -x "$mires_link" ]; then
	echo "incremental-rebuild-e2e.sh: missing release binaries (run 'bash scripts/build.sh --locked')" >&2
	exit 1
fi

if ! command -v node >/dev/null 2>&1; then
	echo "incremental-rebuild-e2e.sh: node is required" >&2
	exit 1
fi

tmp=$(mktemp -d)
daemon_pid=""
daemon_sock="/tmp/mires-inc-e2e-$$.sock"
conc_pids=()

cleanup() {
	local pid
	for pid in "${conc_pids[@]:-}"; do
		if [ -n "$pid" ]; then
			kill "$pid" 2>/dev/null || true
			wait "$pid" 2>/dev/null || true
		fi
	done
	if [ -n "$daemon_pid" ]; then
		kill "$daemon_pid" 2>/dev/null || true
		wait "$daemon_pid" 2>/dev/null || true
	fi
	rm -f "$daemon_sock"
	rm -rf "$tmp"
}
trap cleanup EXIT

"$mires_link" --daemon --socket "$daemon_sock" --idle-timeout 120 >/dev/null 2>&1 &
daemon_pid=$!

wait_tries=0
while [ "$wait_tries" -lt 50 ]; do
	if [ -S "$daemon_sock" ]; then
		break
	fi
	sleep 0.05
	wait_tries=$((wait_tries + 1))
done
if [ ! -S "$daemon_sock" ]; then
	echo "incremental-rebuild-e2e.sh: daemon socket did not appear at $daemon_sock" >&2
	exit 1
fi

proj="$tmp/proj"
mkdir -p "$proj/.cargo" "$proj/helper/src" "$proj/app/src"

cat >"$proj/Cargo.toml" <<'EOF'
[workspace]
members = ["helper", "app"]
resolver = "2"
EOF
cp "$root/Cargo.lock" "$proj/Cargo.lock"

cat >"$proj/helper/Cargo.toml" <<'EOF'
[package]
name = "helper"
version = "0.1.0"
edition = "2021"
EOF

cat >"$proj/helper/src/lib.rs" <<'EOF'
use std::cell::Cell;
use std::collections::BTreeMap;

thread_local! {
    static TLS_SEED: Cell<u32> = const { Cell::new(17) };
}

#[inline(never)]
pub fn pair_score(input: &str, bias: u32) -> Result<(u32, u32), u32> {
    if input.is_empty() {
        return Err(bias.wrapping_add(1));
    }
    let mut map: BTreeMap<u8, u32> = BTreeMap::new();
    for &b in input.as_bytes() {
        *map.entry(b).or_insert(0) += 1;
    }
    let seed = TLS_SEED.with(|c| {
        let cur = c.get();
        c.set(cur.wrapping_add(1));
        cur
    });
    let mut acc = seed.wrapping_add(bias);
    let mut distinct = 0u32;
    for (k, v) in map {
        acc = acc.wrapping_mul(31).wrapping_add(u32::from(k) ^ v);
        distinct += 1;
    }
    Ok((acc, distinct))
}
EOF

cat >"$proj/app/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
helper = { path = "../helper" }
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF

cat >"$proj/.cargo/config.toml" <<'EOF'
include = [
    "extra_env.toml",
    { path = "opt_env.toml", optional = true },
]
EOF

cat >"$proj/.cargo/extra_env.toml" <<'EOF'
[env]
INC_CFG_VAR = "cfg_v1"
EOF

write_app_v1() {
	cat >"$proj/app/src/lib.rs" <<'EOF'
use std::cell::Cell;

thread_local! {
    static LOCAL_ACC: Cell<u32> = const { Cell::new(3) };
}

#[inline(never)]
fn combine_pair(s: &str, k: u32) -> (u32, u32) {
    match helper::pair_score(s, k) {
        Ok((a, b)) => (a.wrapping_add(b), b),
        Err(e) => (e, 0),
    }
}

#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    let base = LOCAL_ACC.with(|c| c.get());
    let (a, b) = combine_pair("alpha-beta-gamma", bias.wrapping_add(base));
    let (c, d) = combine_pair("", bias);
    let env_tag: u32 = match option_env!("INC_CFG_VAR") {
        Some("cfg_v1") => 100,
        Some("cfg_v2") => 200,
        Some(_) => 300,
        None => 0,
    };
    let opt_tag: u32 = match option_env!("OPT_CFG_VAR") {
        Some("opt_on") => 50,
        Some(_) => 25,
        None => 0,
    };
    a ^ b.wrapping_mul(7) ^ c ^ d ^ env_tag ^ opt_tag
}
EOF
}

write_app_v2() {
	cat >"$proj/app/src/lib.rs" <<'EOF'
use std::cell::Cell;

thread_local! {
    static LOCAL_ACC: Cell<u32> = const { Cell::new(9) };
}

#[inline(never)]
fn combine_pair(s: &str, k: u32) -> (u32, u32) {
    match helper::pair_score(s, k.wrapping_add(5)) {
        Ok((a, b)) => (a ^ b.wrapping_mul(13), b.wrapping_add(1)),
        Err(e) => (e.wrapping_mul(3), 1),
    }
}

#[mires::js_export]
pub fn extra_probe(x: u32) -> u32 {
    let mut vals = vec![x, x.wrapping_add(1), x.wrapping_mul(3)];
    vals.sort_unstable();
    vals.into_iter().fold(11u32, |acc, v| acc.wrapping_mul(33) ^ v)
}

#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    let base = LOCAL_ACC.with(|c| c.get());
    let (a, b) = combine_pair("delta-epsilon-zeta", bias.wrapping_add(base));
    let (c, d) = combine_pair("x", bias);
    let env_tag: u32 = match option_env!("INC_CFG_VAR") {
        Some("cfg_v1") => 100,
        Some("cfg_v2") => 200,
        Some(_) => 300,
        None => 0,
    };
    let opt_tag: u32 = match option_env!("OPT_CFG_VAR") {
        Some("opt_on") => 50,
        Some(_) => 25,
        None => 0,
    };
    a ^ b.wrapping_mul(11) ^ c ^ d ^ env_tag ^ opt_tag ^ extra_probe(bias)
}
EOF
}

run_js_check() {
	local js_file="$1"
	node -e '
		import(process.argv[1]).then((m) => {
			process.stdout.write(String(m.run_check(42)));
		});
	' "$js_file"
}

assert_log_contains() {
	local log_file="$1"
	local needle="$2"
	local label="$3"
	if ! grep -Fq -- "$needle" "$log_file"; then
		echo "FAIL [$label]: expected verbose log to contain '$needle'" >&2
		echo "--- verbose stderr ($log_file) ---" >&2
		cat "$log_file" >&2
		exit 1
	fi
}

assert_log_not_contains() {
	local log_file="$1"
	local needle="$2"
	local label="$3"
	if grep -Fq -- "$needle" "$log_file"; then
		echo "FAIL [$label]: expected verbose log NOT to contain '$needle'" >&2
		echo "--- verbose stderr ($log_file) ---" >&2
		cat "$log_file" >&2
		exit 1
	fi
}

build_default_inc() {
	local profile="$1"
	local target_dir="$2"
	local out_dir="$3"
	local log_file="$out_dir.stderr.log"
	rm -rf "$out_dir" "$log_file"
	if ! (
		cd "$proj"
		MIRES_DAEMON_SOCK="$daemon_sock" \
			CARGO_REGISTRY_TOKEN="super-secret-ci-token" \
			"$cargo_mires" build \
			--manifest-path "$proj/Cargo.toml" \
			-p app \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$target_dir" \
			--out-dir "$out_dir" \
			--verbose >/dev/null 2>"$log_file"
	); then
		cat "$log_file" >&2
		exit 1
	fi
}

build_inc() {
	local profile="$1"
	local target_dir="$2"
	local out_dir="$3"
	local log_file="$out_dir.stderr.log"
	rm -rf "$out_dir" "$log_file"
	if ! (
		cd "$proj"
		MIRES_DAEMON_SOCK="$daemon_sock" \
			MIRES_LEAF_FASTPATH=1 \
			CARGO_REGISTRY_TOKEN="super-secret-ci-token" \
			"$cargo_mires" build \
			--manifest-path "$proj/Cargo.toml" \
			-p app \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$target_dir" \
			--out-dir "$out_dir" \
			--verbose >/dev/null 2>"$log_file"
	); then
		cat "$log_file" >&2
		exit 1
	fi
}

build_clean() {
	local profile="$1"
	local target_dir="$2"
	local out_dir="$3"
	rm -rf "$out_dir"
	if [ "$profile" = "dev" ]; then
		local fresh_cache="$out_dir.cache"
		rm -rf "$fresh_cache"
		mkdir -p "$fresh_cache"
		(
			cd "$proj"
			MIRES_DAEMON_DISABLE=1 \
				MIRES_CACHE_DIR="$fresh_cache" \
				MIRES_NO_LEAF_FASTPATH=1 \
				"$cargo_mires" build \
				--manifest-path "$proj/Cargo.toml" \
				-p app \
				--profile "$profile" \
				--mires-root "$root" \
				--target-dir "$target_dir" \
				--out-dir "$out_dir" >/dev/null
		)
		rm -rf "$fresh_cache"
	else
		(
			cd "$proj"
			MIRES_DAEMON_DISABLE=1 \
				MIRES_CACHE_DISABLE=1 \
				MIRES_NO_LEAF_FASTPATH=1 \
				"$cargo_mires" build \
				--manifest-path "$proj/Cargo.toml" \
				-p app \
				--profile "$profile" \
				--mires-root "$root" \
				--target-dir "$target_dir" \
				--out-dir "$out_dir" >/dev/null
		)
	fi
}

assert_parity() {
	local label="$1"
	local dir_a="$2"
	local dir_b="$3"
	local val_a val_b
	val_a=$(run_js_check "$dir_a/app.mjs")
	val_b=$(run_js_check "$dir_b/app.mjs")
	if [ "$val_a" != "$val_b" ]; then
		echo "FAIL [$label]: runtime mismatch inc=$val_a vs clean=$val_b" >&2
		exit 1
	fi
	if ! cmp -s "$dir_a/app.mjs" "$dir_b/app.mjs"; then
		echo "FAIL [$label]: .mjs bytes differ between incremental and clean builds" >&2
		exit 1
	fi
	if ! cmp -s "$dir_a/app.artifacts.json" "$dir_b/app.artifacts.json"; then
		echo "FAIL [$label]: .artifacts.json differs between incremental and clean builds" >&2
		diff -u "$dir_b/app.artifacts.json" "$dir_a/app.artifacts.json" | head -n 40 >&2 || true
		exit 1
	fi
	echo "  PASS [$label]: output=$val_a (JS + artifacts.json byte-identical)"
}

echo "==> Mires default-mode (Cargo + daemon, leaf-replay OFF by default) edit-rebuild parity E2E"

for profile in release-fast release-speed release-size dev; do
	t_def="$tmp/target-def-$profile"
	t_cln="$tmp/target-cln-$profile"

	write_app_v1
	build_default_inc "$profile" "$t_def" "$tmp/out-def-$profile-v1"
	assert_log_not_contains "$tmp/out-def-$profile-v1.stderr.log" "recorded leaf compile plan" "$profile default replay off"
	build_clean "$profile" "$t_cln" "$tmp/out-$profile-v1-cln"
	assert_parity "$profile default v1 base" "$tmp/out-def-$profile-v1" "$tmp/out-$profile-v1-cln"

	write_app_v2
	build_default_inc "$profile" "$t_def" "$tmp/out-def-$profile-v2"
	assert_log_not_contains "$tmp/out-def-$profile-v2.stderr.log" "direct rustc replay for" "$profile default replay off"
	build_clean "$profile" "$t_cln" "$tmp/out-$profile-v2-cln"
	assert_parity "$profile default v2 edited" "$tmp/out-def-$profile-v2" "$tmp/out-$profile-v2-cln"

	write_app_v1
	build_default_inc "$profile" "$t_def" "$tmp/out-def-$profile-v3"
	assert_parity "$profile default v3 reverted" "$tmp/out-def-$profile-v3" "$tmp/out-$profile-v1-cln"
done

echo "==> Checking default-mode same-package lib.rs + main.rs (--bin) invalidation"
ownlib_proj="$tmp/proj-ownlib"
mkdir -p "$ownlib_proj/src"
cp "$root/Cargo.lock" "$ownlib_proj/Cargo.lock"
cat >"$ownlib_proj/Cargo.toml" <<EOF
[package]
name = "ownapp"
version = "0.1.0"
edition = "2021"

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF
cat >"$ownlib_proj/src/lib.rs" <<'EOF'
pub fn answer() -> u32 { 11 }
EOF
cat >"$ownlib_proj/src/main.rs" <<'EOF'
#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    bias.wrapping_add(ownapp::answer())
}
fn main() {
    let _ = ownapp::answer();
}
EOF
t_ownlib="$tmp/target-ownlib"
(
	cd "$ownlib_proj"
	MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
		--manifest-path "$ownlib_proj/Cargo.toml" --bin ownapp \
		--profile release-fast --mires-root "$root" \
		--target-dir "$t_ownlib" --out-dir "$tmp/out-ownlib-1" >/dev/null
)
val_own1=$(run_js_check "$tmp/out-ownlib-1/ownapp.mjs")
if [ "$val_own1" != "53" ]; then
	echo "FAIL [ownlib v1]: expected 53, got $val_own1" >&2
	exit 1
fi
cat >"$ownlib_proj/src/lib.rs" <<'EOF'
pub fn answer() -> u32 { 22 }
EOF
(
	cd "$ownlib_proj"
	MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
		--manifest-path "$ownlib_proj/Cargo.toml" --bin ownapp \
		--profile release-fast --mires-root "$root" \
		--target-dir "$t_ownlib" --out-dir "$tmp/out-ownlib-2" >/dev/null
)
val_own2=$(run_js_check "$tmp/out-ownlib-2/ownapp.mjs")
if [ "$val_own2" != "64" ]; then
	echo "FAIL [ownlib v2]: expected 64 after lib.rs edit, got $val_own2" >&2
	exit 1
fi
echo "  PASS [ownlib]: default --bin rebuild picks up src/lib.rs edits ($val_own1 -> $val_own2)"

echo "==> Checking opt-in leaf-replay invalidation for quoted [lib] \"name\" with env! and include_bytes!"
quoted_lib_proj="$tmp/proj-quoted-lib"
mkdir -p "$quoted_lib_proj/src"
cp "$root/Cargo.lock" "$quoted_lib_proj/Cargo.lock"
cat >"$quoted_lib_proj/Cargo.toml" <<EOF
[package]
name = "qalpha"
version = "0.1.0"
edition = "2021"

[lib]
"name" = "domain"

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF
cat >"$quoted_lib_proj/src/main.rs" <<'EOF'
#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    bias.wrapping_add(domain::get_val())
}
fn main() {
    let _ = domain::get_val();
}
EOF
cat >"$quoted_lib_proj/src/lib.rs" <<'EOF'
pub fn get_val() -> u32 {
    u32::from(env!("QALPHA_N").as_bytes()[0] - b'0') * 10
        + u32::from(include_bytes!("../n.txt")[0] - b'0')
}
EOF
printf '1\n' >"$quoted_lib_proj/n.txt"
t_qlib="$tmp/target-qlib"
run_qlib_build() {
	local out_dir="$1"
	local env_n="$2"
	local use_leaf="$3"
	rm -rf "$out_dir"
	(
		cd "$quoted_lib_proj"
		if [ "$use_leaf" = "1" ]; then
			MIRES_DAEMON_DISABLE=1 MIRES_LEAF_FASTPATH=1 QALPHA_N="$env_n" "$cargo_mires" build \
				--manifest-path "$quoted_lib_proj/Cargo.toml" --bin qalpha \
				--profile dev --mires-root "$root" \
				--target-dir "$t_qlib" --out-dir "$out_dir" >/dev/null
		else
			MIRES_DAEMON_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1 QALPHA_N="$env_n" "$cargo_mires" build \
				--manifest-path "$quoted_lib_proj/Cargo.toml" --bin qalpha \
				--profile dev --mires-root "$root" \
				--target-dir "$t_qlib" --out-dir "$out_dir" >/dev/null
		fi
	)
	run_js_check "$out_dir/qalpha.mjs"
}
val_q1=$(run_qlib_build "$tmp/out-qlib-1" 1 1)
val_q1b=$(run_qlib_build "$tmp/out-qlib-1b" 1 1)
val_q2=$(run_qlib_build "$tmp/out-qlib-2" 2 1)
printf '2\n' >"$quoted_lib_proj/n.txt"
val_q3=$(run_qlib_build "$tmp/out-qlib-3" 2 1)
val_q3_clean=$(run_qlib_build "$tmp/out-qlib-3-clean" 2 0)
# bias=42: 42+11=53, 42+21=63, 42+22=64
if [ "$val_q1" != "53" ] || [ "$val_q1b" != "53" ] || [ "$val_q2" != "63" ] || [ "$val_q3" != "64" ] || [ "$val_q3_clean" != "64" ]; then
	echo "FAIL [quoted-lib leaf-replay]: expected 53/53/63/64/64, got $val_q1/$val_q1b/$val_q2/$val_q3/$val_q3_clean" >&2
	exit 1
fi
echo "  PASS [quoted-lib leaf-replay]: env! + include_bytes! invalidation ($val_q1 -> $val_q2 -> $val_q3)"

echo "==> Checking default-mode simultaneous different-features builds sharing target dir"
feat_proj="$tmp/proj-feat"
mkdir -p "$feat_proj/src"
cp "$root/Cargo.lock" "$feat_proj/Cargo.lock"
cat >"$feat_proj/Cargo.toml" <<EOF
[package]
name = "featapp"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[features]
extra = []

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF
cat >"$feat_proj/src/lib.rs" <<'EOF'
#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    if cfg!(feature = "extra") { bias.wrapping_add(100) } else { bias.wrapping_add(1) }
}
EOF
t_feat="$tmp/target-feat"
for fround in 1 2 3; do
	(
		cd "$feat_proj"
		MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
			--manifest-path "$feat_proj/Cargo.toml" --profile release-fast \
			--mires-root "$root" --target-dir "$t_feat" \
			--out-dir "$tmp/out-feat-plain-$fround" >/dev/null
	) &
	pid_a=$!
	conc_pids+=("$pid_a")
	(
		cd "$feat_proj"
		MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
			--manifest-path "$feat_proj/Cargo.toml" --profile release-fast \
			--features extra --mires-root "$root" --target-dir "$t_feat" \
			--out-dir "$tmp/out-feat-extra-$fround" >/dev/null
	) &
	pid_b=$!
	conc_pids+=("$pid_b")
	wait "$pid_a"
	wait "$pid_b"
	conc_pids=()
	vp=$(run_js_check "$tmp/out-feat-plain-$fround/featapp.mjs")
	ve=$(run_js_check "$tmp/out-feat-extra-$fround/featapp.mjs")
	if [ "$vp" != "43" ] || [ "$ve" != "142" ]; then
		echo "FAIL [simultaneous features round $fround]: plain=$vp (want 43) extra=$ve (want 142)" >&2
		exit 1
	fi
done
echo "  PASS [simultaneous features]: 3/3 parallel different-feature rounds produced exact bundles"

echo "==> Mires opt-in leaf-replay (MIRES_LEAF_FASTPATH=1) & daemon parity E2E"

for profile in release-fast release-speed release-size dev; do
	t_inc="$tmp/target-inc-$profile"

	write_app_v1
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v1-inc"
	assert_log_contains "$tmp/out-$profile-v1-inc.stderr.log" "recorded leaf compile plan" "$profile v1 record"
	assert_parity "$profile v1 base" "$tmp/out-$profile-v1-inc" "$tmp/out-$profile-v1-cln"

	# Repeat with zero edits -> MUST hit zero-change skip (never invoke Cargo or rustc).
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v1-zero"
	assert_log_contains "$tmp/out-$profile-v1-zero.stderr.log" "zero-change hit for" "$profile v1 zero-change"
	assert_log_not_contains "$tmp/out-$profile-v1-zero.stderr.log" "falling back to cargo rustc" "$profile v1 zero-change"
	assert_log_not_contains "$tmp/out-$profile-v1-zero.stderr.log" "direct rustc replay for" "$profile v1 zero-change"
	assert_parity "$profile v1 zero-change" "$tmp/out-$profile-v1-zero" "$tmp/out-$profile-v1-cln"

	# Leaf source edit -> MUST execute direct `rustc` replay (never fall back to Cargo).
	write_app_v2
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v2-inc"
	assert_log_contains "$tmp/out-$profile-v2-inc.stderr.log" "direct rustc replay for" "$profile v2 direct-replay"
	assert_log_not_contains "$tmp/out-$profile-v2-inc.stderr.log" "falling back to cargo rustc" "$profile v2 direct-replay"
	assert_parity "$profile v2 edited" "$tmp/out-$profile-v2-inc" "$tmp/out-$profile-v2-cln"

	# Leaf source revert -> MUST execute direct `rustc` replay and match v1 byte-for-byte.
	write_app_v1
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v3-revert"
	assert_log_contains "$tmp/out-$profile-v3-revert.stderr.log" "direct rustc replay for" "$profile v3 direct-replay"
	assert_log_not_contains "$tmp/out-$profile-v3-revert.stderr.log" "falling back to cargo rustc" "$profile v3 direct-replay"
	assert_parity "$profile v3 reverted" "$tmp/out-$profile-v3-revert" "$tmp/out-$profile-v1-cln"
done

echo "==> Checking .cargo/config.toml include invalidation & secret scrubbing"
t_cfg="$tmp/target-inc-release-fast"
write_app_v1
val_before=$(run_js_check "$tmp/out-release-fast-v1-cln/app.mjs")

# 1. Edit included [env] file -> must invalidate leaf replay immediately.
cat >"$proj/.cargo/extra_env.toml" <<'EOF'
[env]
INC_CFG_VAR = "cfg_v2"
EOF
build_inc release-fast "$t_cfg" "$tmp/out-cfg-v2-inc"
assert_log_contains "$tmp/out-cfg-v2-inc.stderr.log" "falling back to cargo rustc" "included [env] edit"
assert_log_contains "$tmp/out-cfg-v2-inc.stderr.log" "recorded leaf compile plan" "included [env] re-record"
build_clean release-fast "$tmp/target-cln-cfg-v2" "$tmp/out-cfg-v2-cln"
assert_parity "included [env] edit" "$tmp/out-cfg-v2-inc" "$tmp/out-cfg-v2-cln"
val_after=$(run_js_check "$tmp/out-cfg-v2-inc/app.mjs")
if [ "$val_before" = "$val_after" ]; then
	echo "FAIL [included env edit]: output did not change after editing included extra_env.toml" >&2
	exit 1
fi

# 2. Create previously absent optional included file -> must invalidate leaf replay.
cat >"$proj/.cargo/opt_env.toml" <<'EOF'
[env]
OPT_CFG_VAR = "opt_on"
EOF
build_inc release-fast "$t_cfg" "$tmp/out-cfg-opt-inc"
assert_log_contains "$tmp/out-cfg-opt-inc.stderr.log" "falling back to cargo rustc" "optional include created"
assert_log_contains "$tmp/out-cfg-opt-inc.stderr.log" "recorded leaf compile plan" "optional include re-record"
build_clean release-fast "$tmp/target-cln-cfg-opt" "$tmp/out-cfg-opt-cln"
assert_parity "optional include created" "$tmp/out-cfg-opt-inc" "$tmp/out-cfg-opt-cln"
val_opt=$(run_js_check "$tmp/out-cfg-opt-inc/app.mjs")
if [ "$val_after" = "$val_opt" ]; then
	echo "FAIL [optional include]: output did not change after creating opt_env.toml" >&2
	exit 1
fi

# 3. Verify CARGO_REGISTRY_TOKEN was never persisted anywhere under target dir.
if grep -rq -- "super-secret-ci-token" "$t_cfg" 2>/dev/null; then
	echo "FAIL [secret scrub]: CARGO_REGISTRY_TOKEN leaked into $t_cfg" >&2
	exit 1
fi
echo "  PASS [secret scrub]: zero token occurrences in target dir"

echo "==> Checking concurrent leaf-replay vs Cargo builds sharing target dir"
for round in 1 2 3 4; do
	(
		cd "$proj"
		MIRES_DAEMON_SOCK="$daemon_sock" MIRES_LEAF_FASTPATH=1 "$cargo_mires" build \
			--manifest-path "$proj/Cargo.toml" -p app --profile release-fast \
			--mires-root "$root" --target-dir "$t_cfg" \
			--out-dir "$tmp/out-conc-a-$round" >/dev/null
	) &
	pid_a=$!
	conc_pids+=("$pid_a")

	(
		cd "$proj"
		MIRES_DAEMON_SOCK="$daemon_sock" MIRES_NO_LEAF_FASTPATH=1 "$cargo_mires" build \
			--manifest-path "$proj/Cargo.toml" -p app --profile release-fast \
			--mires-root "$root" --target-dir "$t_cfg" \
			--out-dir "$tmp/out-conc-b-$round" >/dev/null
	) &
	pid_b=$!
	conc_pids+=("$pid_b")

	wait "$pid_a"
	wait "$pid_b"
	conc_pids=()
	va=$(run_js_check "$tmp/out-conc-a-$round/app.mjs")
	vb=$(run_js_check "$tmp/out-conc-b-$round/app.mjs")
	if [ "$va" != "$val_opt" ] || [ "$vb" != "$val_opt" ]; then
		echo "FAIL [concurrent round $round]: unexpected output a=$va b=$vb expected=$val_opt" >&2
		exit 1
	fi
done
echo "  PASS [concurrent builds]: 4/4 parallel leaf-replay vs Cargo rounds succeeded"

echo "==> Checking nested path dependency edit invalidation"
nested_proj="$tmp/proj-nested"
mkdir -p "$nested_proj/app/src" "$nested_proj/app/nested_dep/src"
cp "$root/Cargo.lock" "$nested_proj/app/Cargo.lock"

cat >"$nested_proj/app/nested_dep/Cargo.toml" <<'EOF'
[package]
name = "nested_dep"
version = "0.1.0"
edition = "2021"
EOF

cat >"$nested_proj/app/nested_dep/src/lib.rs" <<'EOF'
#[inline(never)]
pub fn nested_val() -> u32 { 11 }
EOF

cat >"$nested_proj/app/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
nested_dep = { path = "nested_dep" }
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF

cat >"$nested_proj/app/src/lib.rs" <<'EOF'
#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    bias.wrapping_add(nested_dep::nested_val())
}
EOF

t_nested="$tmp/target-nested"
run_nested_build() {
	local out_dir="$1"
	local log_file="$out_dir.stderr.log"
	rm -rf "$out_dir" "$log_file"
	if ! (
		cd "$nested_proj/app"
		MIRES_DAEMON_SOCK="$daemon_sock" MIRES_LEAF_FASTPATH=1 "$cargo_mires" build \
			--manifest-path "$nested_proj/app/Cargo.toml" \
			--profile release-fast \
			--mires-root "$root" \
			--target-dir "$t_nested" \
			--out-dir "$out_dir" \
			--verbose >/dev/null 2>"$log_file"
	); then
		cat "$log_file" >&2
		exit 1
	fi
}

run_nested_build "$tmp/out-nested-v1"
assert_log_contains "$tmp/out-nested-v1.stderr.log" "recorded leaf compile plan" "nested dep v1 record"
val_nested_v1=$(run_js_check "$tmp/out-nested-v1/app.mjs")
if [ "$val_nested_v1" != "53" ]; then
	echo "FAIL [nested dep v1]: expected 53, got $val_nested_v1" >&2
	exit 1
fi

run_nested_build "$tmp/out-nested-v1-zero"
assert_log_contains "$tmp/out-nested-v1-zero.stderr.log" "zero-change hit for" "nested dep zero-change"

cat >"$nested_proj/app/nested_dep/src/lib.rs" <<'EOF'
#[inline(never)]
pub fn nested_val() -> u32 { 29 }
EOF

run_nested_build "$tmp/out-nested-v2"
assert_log_contains "$tmp/out-nested-v2.stderr.log" "falling back to cargo rustc" "nested dep edit fallback"
assert_log_not_contains "$tmp/out-nested-v2.stderr.log" "direct rustc replay for" "nested dep edit no direct replay"
assert_log_contains "$tmp/out-nested-v2.stderr.log" "recorded leaf compile plan" "nested dep v2 re-record"
(
	cd "$nested_proj/app"
	MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1 \
		"$cargo_mires" build \
		--manifest-path "$nested_proj/app/Cargo.toml" \
		--profile release-fast \
		--mires-root "$root" \
		--target-dir "$tmp/target-nested-cln" \
		--out-dir "$tmp/out-nested-v2-cln" >/dev/null
)
assert_parity "nested path dep edited" "$tmp/out-nested-v2" "$tmp/out-nested-v2-cln"
val_nested_v2=$(run_js_check "$tmp/out-nested-v2/app.mjs")
if [ "$val_nested_v2" != "71" ]; then
	echo "FAIL [nested dep v2]: expected 71, got $val_nested_v2" >&2
	exit 1
fi

echo "==> Checking env A -> replay env B -> revert env A + Cargo fallback fingerprint coherence"
env_proj="$tmp/proj-env-fp"
mkdir -p "$env_proj/src"
cp "$root/Cargo.lock" "$env_proj/Cargo.lock"

cat >"$env_proj/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF

cat >"$env_proj/src/lib.rs" <<'EOF'
#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    let tag: u32 = match option_env!("API_URL") {
        Some("one") => 101,
        Some("two") => 202,
        Some(_) => 999,
        None => 0,
    };
    bias.wrapping_add(tag)
}
EOF

t_env="$tmp/target-env-fp"
run_env_build() {
	local api_val="$1"
	local extra_no_fp="$2"
	local out_dir="$3"
	local log_file="$out_dir.stderr.log"
	rm -rf "$out_dir" "$log_file"
	if ! (
		cd "$env_proj"
		API_URL="$api_val" \
			MIRES_DAEMON_SOCK="$daemon_sock" \
			MIRES_LEAF_FASTPATH=1 \
			MIRES_NO_LEAF_FASTPATH="$extra_no_fp" \
			"$cargo_mires" build \
			--manifest-path "$env_proj/Cargo.toml" \
			--profile release-fast \
			--mires-root "$root" \
			--target-dir "$t_env" \
			--out-dir "$out_dir" \
			--verbose >/dev/null 2>"$log_file"
	); then
		cat "$log_file" >&2
		exit 1
	fi
}

# Clean reference builds for API_URL=one and API_URL=two.
(
	cd "$env_proj"
	API_URL="one" MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1 \
		"$cargo_mires" build --manifest-path "$env_proj/Cargo.toml" --profile release-fast \
		--mires-root "$root" --target-dir "$tmp/target-env-cln-1" --out-dir "$tmp/out-env-cln-1" >/dev/null
	API_URL="two" MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1 \
		"$cargo_mires" build --manifest-path "$env_proj/Cargo.toml" --profile release-fast \
		--mires-root "$root" --target-dir "$tmp/target-env-cln-2" --out-dir "$tmp/out-env-cln-2" >/dev/null
)

# 1. Cargo build with API_URL=one.
run_env_build "one" "" "$tmp/out-env-step1"
assert_log_contains "$tmp/out-env-step1.stderr.log" "recorded leaf compile plan" "env fp step1 record"
assert_parity "env fp step1 (API_URL=one)" "$tmp/out-env-step1" "$tmp/out-env-cln-1"

# 2. Direct replay with API_URL=two (isolated under mires-leaf-cache; must NOT overwrite Cargo's artifacts!).
run_env_build "two" "" "$tmp/out-env-step2"
assert_log_contains "$tmp/out-env-step2.stderr.log" "direct rustc replay for" "env fp step2 direct-replay"
assert_log_not_contains "$tmp/out-env-step2.stderr.log" "falling back to cargo rustc" "env fp step2 direct-replay"
assert_parity "env fp step2 (replay API_URL=two)" "$tmp/out-env-step2" "$tmp/out-env-cln-2"

# 2b. Zero-change hit right after direct replay MUST return isolated `two` outputs.
run_env_build "two" "" "$tmp/out-env-step2b"
assert_log_contains "$tmp/out-env-step2b.stderr.log" "zero-change hit for" "env fp step2b zero-change"
assert_parity "env fp step2b (zero-change API_URL=two)" "$tmp/out-env-step2b" "$tmp/out-env-cln-2"

# 3a. Revert to API_URL=one + Cargo fallback via MIRES_NO_LEAF_FASTPATH=1 -> MUST ship `one`!
run_env_build "one" "1" "$tmp/out-env-step3a"
assert_parity "env fp step3a (revert one + MIRES_NO_LEAF_FASTPATH=1)" "$tmp/out-env-step3a" "$tmp/out-env-cln-1"

# 3b. Replay API_URL=two again, then harmless Cargo.toml comment edit + revert API_URL=one -> Cargo fallback MUST ship `one`!
run_env_build "two" "" "$tmp/out-env-step3b-two"
assert_parity "env fp step3b-two" "$tmp/out-env-step3b-two" "$tmp/out-env-cln-2"
printf '\n# harmless comment triggering Cargo fallback\n' >>"$env_proj/Cargo.toml"
run_env_build "one" "" "$tmp/out-env-step3b-one"
assert_log_contains "$tmp/out-env-step3b-one.stderr.log" "falling back to cargo rustc" "env fp step3b Cargo fallback"
assert_parity "env fp step3b (revert one + Cargo.toml edit fallback)" "$tmp/out-env-step3b-one" "$tmp/out-env-cln-1"

echo "==> Checking subdirectory .cargo/config.toml invocation-directory isolation"
cwd_proj="$tmp/proj-cwd"
mkdir -p "$cwd_proj/src" "$cwd_proj/.cargo" "$cwd_proj/sub/.cargo"
cp "$root/Cargo.lock" "$cwd_proj/Cargo.lock"

cat >"$cwd_proj/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF

cat >"$cwd_proj/src/lib.rs" <<'EOF'
#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    let tag: u32 = match option_env!("SUB_MODE") {
        Some("root") => 10,
        Some("sub_v1") => 20,
        Some("sub_v2") => 30,
        Some(_) => 90,
        None => 0,
    };
    bias.wrapping_add(tag)
}
EOF

cat >"$cwd_proj/.cargo/config.toml" <<'EOF'
[env]
SUB_MODE = "root"
EOF

cat >"$cwd_proj/sub/.cargo/config.toml" <<'EOF'
include = ["sub_env.toml"]
EOF

cat >"$cwd_proj/sub/.cargo/sub_env.toml" <<'EOF'
[env]
SUB_MODE = "sub_v1"
EOF

t_cwd="$tmp/target-cwd"
run_cwd_build() {
	local work_dir="$1"
	local out_dir="$2"
	local log_file="$out_dir.stderr.log"
	rm -rf "$out_dir" "$log_file"
	if ! (
		cd "$work_dir"
		MIRES_DAEMON_SOCK="$daemon_sock" MIRES_LEAF_FASTPATH=1 "$cargo_mires" build \
			--manifest-path "$cwd_proj/Cargo.toml" \
			--profile release-fast \
			--mires-root "$root" \
			--target-dir "$t_cwd" \
			--out-dir "$out_dir" \
			--verbose >/dev/null 2>"$log_file"
	); then
		cat "$log_file" >&2
		exit 1
	fi
}

# 1. Build from root dir -> SUB_MODE="root" (42 + 10 = 52).
run_cwd_build "$cwd_proj" "$tmp/out-cwd-root-1"
assert_log_contains "$tmp/out-cwd-root-1.stderr.log" "recorded leaf compile plan" "cwd root record"
val_cwd_root=$(run_js_check "$tmp/out-cwd-root-1/app.mjs")
if [ "$val_cwd_root" != "52" ]; then
	echo "FAIL [cwd root]: expected 52, got $val_cwd_root" >&2
	exit 1
fi

# 2. Build from sub dir sharing target dir -> distinct cache key, SUB_MODE="sub_v1" (42 + 20 = 62).
run_cwd_build "$cwd_proj/sub" "$tmp/out-cwd-sub-1"
assert_log_contains "$tmp/out-cwd-sub-1.stderr.log" "falling back to cargo rustc" "cwd sub distinct key"
assert_log_contains "$tmp/out-cwd-sub-1.stderr.log" "recorded leaf compile plan" "cwd sub record"
val_cwd_sub1=$(run_js_check "$tmp/out-cwd-sub-1/app.mjs")
if [ "$val_cwd_sub1" != "62" ]; then
	echo "FAIL [cwd sub v1]: expected 62, got $val_cwd_sub1" >&2
	exit 1
fi

# 3. Repeat from sub dir -> zero-change hit with SUB_MODE="sub_v1".
run_cwd_build "$cwd_proj/sub" "$tmp/out-cwd-sub-zero"
assert_log_contains "$tmp/out-cwd-sub-zero.stderr.log" "zero-change hit for" "cwd sub zero-change"
val_cwd_sub_zero=$(run_js_check "$tmp/out-cwd-sub-zero/app.mjs")
if [ "$val_cwd_sub_zero" != "62" ]; then
	echo "FAIL [cwd sub zero]: expected 62, got $val_cwd_sub_zero" >&2
	exit 1
fi

# 3b. Returning to root dir MUST NOT serve sub's `62` (must still produce root's `52`).
run_cwd_build "$cwd_proj" "$tmp/out-cwd-root-2"
val_cwd_root2=$(run_js_check "$tmp/out-cwd-root-2/app.mjs")
if [ "$val_cwd_root2" != "52" ]; then
	echo "FAIL [cwd root return]: expected 52, got $val_cwd_root2" >&2
	exit 1
fi

# 4. Edit included config inside sub/.cargo/sub_env.toml -> invalidates sub plan immediately!
cat >"$cwd_proj/sub/.cargo/sub_env.toml" <<'EOF'
[env]
SUB_MODE = "sub_v2"
EOF
run_cwd_build "$cwd_proj/sub" "$tmp/out-cwd-sub-2"
assert_log_contains "$tmp/out-cwd-sub-2.stderr.log" "falling back to cargo rustc" "cwd sub include edit"
(
	cd "$cwd_proj/sub"
	MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1 \
		"$cargo_mires" build --manifest-path "$cwd_proj/Cargo.toml" --profile release-fast \
		--mires-root "$root" --target-dir "$tmp/target-cwd-cln" --out-dir "$tmp/out-cwd-sub-2-cln" >/dev/null
)
assert_parity "cwd sub include edit (SUB_MODE=sub_v2)" "$tmp/out-cwd-sub-2" "$tmp/out-cwd-sub-2-cln"
val_cwd_sub2=$(run_js_check "$tmp/out-cwd-sub-2/app.mjs")
if [ "$val_cwd_sub2" != "72" ]; then
	echo "FAIL [cwd sub v2]: expected 72, got $val_cwd_sub2" >&2
	exit 1
fi

echo "==> Checking HashSet::retain closure constant-edit cache invalidation (post_o_cache)"
retain_proj="$tmp/proj-retain"
mkdir -p "$retain_proj/src"
cp "$root/Cargo.lock" "$retain_proj/Cargo.lock"
cat >"$retain_proj/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF

write_retain_app() {
	local target_val="$1"
	cat >"$retain_proj/src/lib.rs" <<EOF
use std::collections::HashSet;

#[mires::js_export(name = "run_check")]
pub fn run_check(_bias: u32) -> u32 {
    let mut s: HashSet<u32> = (0..50).collect();
    s.retain(|&x| x != ${target_val});
    (0..50).find(|x| !s.contains(x)).unwrap_or(999)
}
EOF
}

for profile in release-speed release-fast; do
	t_ret="$tmp/target-retain-$profile"
	c_ret="$tmp/cache-retain-$profile"
	mkdir -p "$c_ret"

	write_retain_app 19
	(
		cd "$retain_proj"
		MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DIR="$c_ret" "$cargo_mires" build \
			--manifest-path "$retain_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_ret" \
			--out-dir "$tmp/out-retain-$profile-v1" >/dev/null
	)
	val_ret1=$(run_js_check "$tmp/out-retain-$profile-v1/app.mjs")
	if [ "$val_ret1" != "19" ]; then
		echo "FAIL [retain $profile v1]: expected 19, got $val_ret1" >&2
		exit 1
	fi

	write_retain_app 29
	(
		cd "$retain_proj"
		MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DIR="$c_ret" "$cargo_mires" build \
			--manifest-path "$retain_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_ret" \
			--out-dir "$tmp/out-retain-$profile-v2" >/dev/null
	)
	val_ret2=$(run_js_check "$tmp/out-retain-$profile-v2/app.mjs")
	if [ "$val_ret2" != "29" ]; then
		echo "FAIL [retain $profile v2]: expected 29 after constant-only closure edit, got $val_ret2" >&2
		exit 1
	fi
	echo "  PASS [retain $profile]: constant-only closure edit 19 -> 29"
done

echo "==> Checking daemon incremental HashSet<*const T> slot-overwrite invariance"
ptrset_proj="$tmp/proj-ptrset"
mkdir -p "$ptrset_proj/src"
cp "$root/Cargo.lock" "$ptrset_proj/Cargo.lock"
cat >"$ptrset_proj/Cargo.toml" <<EOF
[package]
name = "app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF

write_ptrset_app() {
	local bonus="$1"
	cat >"$ptrset_proj/src/lib.rs" <<EOF
use std::collections::HashSet;

struct Slot {
    a: u32,
    b: u32,
}

#[inline(never)]
fn check_slots() -> (u32, u32, u32) {
    let mut v = vec![Slot { a: 1, b: 2 }, Slot { a: 3, b: 4 }];
    let mut set: HashSet<*const Slot> = HashSet::new();
    let p0: *const Slot = &v[0];
    set.insert(p0);
    v[0] = Slot { a: 90, b: 7 };
    let p0_after: *const Slot = &v[0];
    set.insert(p0_after);
    let same = u32::from(p0 == p0_after);
    (set.len() as u32, same, v[0].a + v[0].b)
}

#[mires::js_export(name = "run_check")]
pub fn run_check(bias: u32) -> u32 {
    let (len, same, sum) = check_slots();
    bias.wrapping_add(${bonus}).wrapping_add(len * 1000).wrapping_add(same * 100).wrapping_add(sum)
}
EOF
}

for profile in release-fast release-speed; do
	t_ps="$tmp/target-ptrset-$profile"
	write_ptrset_app 100
	(
		cd "$ptrset_proj"
		MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
			--manifest-path "$ptrset_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_ps" \
			--out-dir "$tmp/out-ptrset-$profile-v1" >/dev/null
	)
	val_ps1=$(run_js_check "$tmp/out-ptrset-$profile-v1/app.mjs")
	# 42 + 100 + 1*1000 + 1*100 + 97 = 1339
	if [ "$val_ps1" != "1339" ]; then
		echo "FAIL [ptrset $profile v1]: expected 1339, got $val_ps1" >&2
		exit 1
	fi

	write_ptrset_app 196
	(
		cd "$ptrset_proj"
		MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
			--manifest-path "$ptrset_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_ps" \
			--out-dir "$tmp/out-ptrset-$profile-v2" >/dev/null
	)
	val_ps2=$(run_js_check "$tmp/out-ptrset-$profile-v2/app.mjs")
	# 42 + 196 + 1*1000 + 1*100 + 97 = 1435
	if [ "$val_ps2" != "1435" ]; then
		echo "FAIL [ptrset $profile v2]: expected 1435 after unrelated edit via daemon, got $val_ps2" >&2
		exit 1
	fi
	echo "  PASS [ptrset $profile]: daemon incremental slot-overwrite HashSet<*const T> (1339 -> 1435)"
done

echo "==> Checking ThinLTO warm-cache NullNiche #[js_export] facade parity"
niche_proj="$tmp/proj-niche-export"
mkdir -p "$niche_proj/src"
cp "$root/Cargo.lock" "$niche_proj/Cargo.lock"
cat >"$niche_proj/Cargo.toml" <<EOF
[package]
name = "niche_app"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF
cat >"$niche_proj/src/detail.rs" <<'EOF'
#[derive(Clone)]
#[mires::js_export]
pub struct Detail {
    pub id: u32,
    pub label: String,
}

#[mires::js_export(name = "inspect_detail")]
pub fn inspect_detail(present: bool) -> Option<Detail> {
    if present {
        Some(Detail {
            id: 7,
            label: "ok".to_owned(),
        })
    } else {
        None
    }
}
EOF
write_niche_lib() {
	local rev="$1"
	cat >"$niche_proj/src/lib.rs" <<EOF
pub mod detail;

#[mires::js_export(name = "bump_rev")]
pub fn bump_rev() -> u32 {
    ${rev}
}
EOF
}

for profile in release-fast release-speed release-size; do
	t_nc="$tmp/target-niche-$profile"
	c_nc="$tmp/cache-niche-$profile"
	write_niche_lib 1
	(
		cd "$niche_proj"
		MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DIR="$c_nc" "$cargo_mires" build \
			--manifest-path "$niche_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_nc" \
			--out-dir "$tmp/out-niche-$profile-v1" >/dev/null
	)
	# Warm full-hit rebuild AND warm partial-hit rebuild after editing another module.
	(
		cd "$niche_proj"
		MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DIR="$c_nc" "$cargo_mires" build \
			--manifest-path "$niche_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_nc" \
			--out-dir "$tmp/out-niche-$profile-hit" >/dev/null
	)
	write_niche_lib 2
	(
		cd "$niche_proj"
		MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DIR="$c_nc" "$cargo_mires" build \
			--manifest-path "$niche_proj/Cargo.toml" \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$t_nc" \
			--out-dir "$tmp/out-niche-$profile-partial" >/dev/null
	)
	for stage in v1 hit partial; do
		want_rev=1
		if [ "$stage" = "partial" ]; then want_rev=2; fi
		node --input-type=module -e "
			import assert from 'node:assert/strict';
			import { inspect_detail, bump_rev } from '$tmp/out-niche-$profile-$stage/niche_app.mjs';
			assert.equal(bump_rev(), $want_rev);
			assert.equal(inspect_detail(false), undefined);
			assert.deepEqual(inspect_detail(true), { id: 7, label: 'ok' });
		"
	done
	echo "  PASS [niche-export $profile]: cold, full-hit, and partial-hit Option<Detail> facades"
done

echo "==> Checking opt-in leaf-replay invalidation for aliased same-crate-name path deps"
alias_ws="$tmp/proj-leaf-alias"
mkdir -p "$alias_ws/old/src" "$alias_ws/new/src" "$alias_ws/app/src"
cp "$root/Cargo.lock" "$alias_ws/app/Cargo.lock"
cat >"$alias_ws/old/Cargo.toml" <<'EOF'
[package]
name = "domain_compat"
version = "1.0.0"
edition = "2021"

[lib]
"name" = "domain"
EOF
cat >"$alias_ws/old/src/lib.rs" <<'EOF'
pub fn read() -> u32 {
    u32::from(env!("LEGACY_N").as_bytes()[0] - b'0') * 10
        + u32::from(include_bytes!("../digit.txt")[0] - b'0')
}
EOF
printf '1\n' >"$alias_ws/old/digit.txt"

cat >"$alias_ws/new/Cargo.toml" <<'EOF'
[package]
name = "domain"
version = "2.0.0"
edition = "2021"

[dependencies]
legacy = { path = "../old", package = "domain_compat" }
EOF
cat >"$alias_ws/new/src/lib.rs" <<'EOF'
pub fn read() -> u32 {
    legacy::read()
}
EOF

cat >"$alias_ws/app/Cargo.toml" <<EOF
[package]
name = "alpha_leaf_alias"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
domain = { path = "../new" }

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = false
EOF
cat >"$alias_ws/app/src/lib.rs" <<'EOF'
#[mires::js_export]
pub fn answer() -> u32 {
    domain::read()
}
EOF

t_la="$tmp/target-leaf-alias"
run_leaf_alias() {
	local legacy_n="$1"
	local expected="$2"
	local out_dir="$3"
	(
		cd "$alias_ws/app"
		MIRES_DAEMON_DISABLE=1 MIRES_LEAF_FASTPATH=1 LEGACY_N="$legacy_n" "$cargo_mires" build \
			--manifest-path "$alias_ws/app/Cargo.toml" \
			--mires-root "$root" \
			--target-dir "$t_la" \
			--out-dir "$out_dir" >/dev/null
	)
	local got
	got=$(node --input-type=module -e "import { answer } from '$out_dir/alpha_leaf_alias.mjs'; console.log(answer());")
	if [ "$got" != "$expected" ]; then
		echo "FAIL [leaf-alias LEGACY_N=$legacy_n]: expected $expected, got $got" >&2
		exit 1
	fi
}
run_leaf_alias 1 11 "$tmp/out-leaf-alias-1"
run_leaf_alias 1 11 "$tmp/out-leaf-alias-2"
run_leaf_alias 2 21 "$tmp/out-leaf-alias-3"
printf '2\n' >"$alias_ws/old/digit.txt"
run_leaf_alias 2 22 "$tmp/out-leaf-alias-4"
echo "  PASS [leaf-alias]: env and include_bytes changes invalidate aliased same-crate-name path dep"

echo "==> incremental-rebuild-e2e.sh PASSED"
