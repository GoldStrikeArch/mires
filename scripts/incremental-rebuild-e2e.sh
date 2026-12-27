#!/usr/bin/env bash
# End-to-end regression suite for incremental edit-then-rebuild parity across
# `release-fast`, `release-speed`, `release-size`, and `dev`:
# - Scoped `mires-link --daemon` + `leaf_replay` incremental rebuilds match
#   clean (`MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1`)
#   builds in runtime behavior, exact `.mjs` bytes, and exact `.artifacts.json` bytes.
# - Covers `thread_local! { ... = const { ... } }`, ABI-flattened `$n1` clones on
#   edit-and-revert, `.cargo/config.toml` `include` + optional include + secret
#   scrubbing, and concurrent leaf-replay vs Cargo builds sharing a target dir.

set -euo pipefail
unset CARGO_INCREMENTAL MIRES_DAEMON_DISABLE MIRES_CACHE_DISABLE MIRES_CACHE_DIR MIRES_NO_LEAF_FASTPATH

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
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

build_inc() {
	local profile="$1"
	local target_dir="$2"
	local out_dir="$3"
	rm -rf "$out_dir"
	(
		cd "$proj"
		MIRES_DAEMON_SOCK="$daemon_sock" \
			CARGO_REGISTRY_TOKEN="super-secret-ci-token" \
			"$cargo_mires" build \
			--manifest-path "$proj/Cargo.toml" \
			-p app \
			--profile "$profile" \
			--mires-root "$root" \
			--target-dir "$target_dir" \
			--out-dir "$out_dir" >/dev/null
	)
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

echo "==> Mires incremental edit-then-rebuild & daemon parity E2E"

for profile in release-fast release-speed release-size dev; do
	t_inc="$tmp/target-inc-$profile"
	t_cln="$tmp/target-cln-$profile"

	write_app_v1
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v1-inc"
	build_clean "$profile" "$t_cln" "$tmp/out-$profile-v1-cln"
	assert_parity "$profile v1 base" "$tmp/out-$profile-v1-inc" "$tmp/out-$profile-v1-cln"

	write_app_v2
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v2-inc"
	build_clean "$profile" "$t_cln" "$tmp/out-$profile-v2-cln"
	assert_parity "$profile v2 edited" "$tmp/out-$profile-v2-inc" "$tmp/out-$profile-v2-cln"

	write_app_v1
	build_inc "$profile" "$t_inc" "$tmp/out-$profile-v3-revert"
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
		MIRES_DAEMON_SOCK="$daemon_sock" "$cargo_mires" build \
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

echo "==> incremental-rebuild-e2e.sh PASSED"
