#!/usr/bin/env bash
# End-to-end verification of Phase 4C Multi-Crate Composed Stress Applications (`examples/apps/`):
#   1. `sql-notebook`     — sqlparser + csv + rust_decimal + chrono + serde + serde_json + mires
#   2. `collab-markdown`  — ropey + pulldown-cmark + similar + taffy + mires (ES6 class)
#   3. `vector-workbench` — glam + lyon_tessellation + rstar + mires (typed Vec & JsUint8Array)
#   4. `crypto-vault`     — ed25519-dalek + chacha20poly1305 + hkdf + sha2 + hmac + postcard +
#                           uuid + zeroize + getrandom + mires (deterministic + live WebCrypto CSPRNG)
#
# Usage:
#   bash scripts/apps-e2e.sh [--skip-known-bugs] [app ...]
#
# Environment variables:
#   APPS_E2E_PROFILES           Space-separated profiles (default: "dev release-size release-speed")
#   APPS_E2E_BUILD_TIMEOUT_SECS Per-build timeout in seconds (default: 300)
#   APPS_E2E_REPORT_JSON        Optional path to write JSON metrics & status report
#   CARGO_NET_OFFLINE           Passed through to Cargo when set
#
# For each app:
#   - Runs native `cargo test` and captures its deterministic digest.
#   - Runs `cargo mires test --diff --compare-stdout` (with `RCGJS_WITNESS_CHECK=1`).
#   - Compiles with `cargo mires build` in `dev`, `release-size`, and `release-speed`
#     (with `RCGJS_WITNESS_CHECK=1`, plus `--npm` / `.d.mts` checks on `sql-notebook` & `crypto-vault`).
#   - Runs `harness.mjs` under BOTH Node.js (V8) and Bun (JSC, when installed), asserting
#     bit-identical native-vs-JS digest parity across profiles, and logs raw + gzip sizes.
#   - In default strict mode, exits non-zero if ANY app/profile fails (including known bugs).
#     Pass `--skip-known-bugs` to skip only cells documented in `examples/apps/discovered-bugs.json`.

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "apps-e2e.sh: missing $cargo_mires (run \`bash scripts/build.sh --locked && cargo build --release --locked -p cargo-mires\`)" >&2
	exit 1
fi

if ! command -v node >/dev/null 2>&1; then
	echo "apps-e2e.sh: node is required" >&2
	exit 1
fi

has_bun=0
if command -v bun >/dev/null 2>&1; then
	has_bun=1
fi

if [ -n "${CARGO_NET_OFFLINE:-}" ]; then
	export CARGO_NET_OFFLINE
fi

skip_known_bugs=0
APPS=()
for arg in "$@"; do
	case "$arg" in
	--skip-known-bugs)
		skip_known_bugs=1
		;;
	-*)
		echo "apps-e2e.sh: unknown option '$arg'" >&2
		exit 2
		;;
	*)
		APPS+=("$arg")
		;;
	esac
done

if [ "${#APPS[@]}" -eq 0 ]; then
	APPS=(sql-notebook collab-markdown vector-workbench crypto-vault)
fi

read -r -a PROFILES <<<"${APPS_E2E_PROFILES:-dev release-size release-speed}"
BUILD_TIMEOUT_SECS="${APPS_E2E_BUILD_TIMEOUT_SECS:-300}"

tmp=$(mktemp -d)
preexisting_locks=()
for app in "${APPS[@]}"; do
	if [ -f "$root/examples/apps/$app/Cargo.lock" ]; then
		preexisting_locks+=("$app")
	fi
done

had_preexisting_lock() {
	local target="$1"
	local item
	for item in ${preexisting_locks[@]+"${preexisting_locks[@]}"}; do
		if [ "$item" = "$target" ]; then
			return 0
		fi
	done
	return 1
}

cleanup() {
	rm -rf "$tmp"
	for app in "${APPS[@]}"; do
		if ! had_preexisting_lock "$app"; then
			rm -f "$root/examples/apps/$app/Cargo.lock"
		fi
	done
}
trap cleanup EXIT

digest_key_for_app() {
	case "$1" in
	sql-notebook) echo "SQL_NOTEBOOK_DIGEST" ;;
	collab-markdown) echo "COLLAB_MARKDOWN_DIGEST" ;;
	vector-workbench) echo "VECTOR_WORKBENCH_DIGEST" ;;
	crypto-vault) echo "CRYPTO_VAULT_DIGEST" ;;
	*)
		echo "apps-e2e.sh: unknown app '$1'" >&2
		exit 2
		;;
	esac
}

wants_npm_check() {
	case "$1" in
	sql-notebook | crypto-vault) return 0 ;;
	*) return 1 ;;
	esac
}

# Cross-referenced with examples/apps/discovered-bugs.json.
known_bug_for_cell() {
	case "$1:$2" in
	sql-notebook:release-size | sql-notebook:release-speed) echo "MIRES-4C-001" ;;
	collab-markdown:release-size | collab-markdown:release-speed) echo "MIRES-4C-002" ;;
	*) echo "" ;;
	esac
}

fmt_kb() {
	if [ "$1" = "-" ]; then
		printf "%s" "-"
		return
	fi
	node -e "process.stdout.write((Number(process.argv[1]) / 1024).toFixed(1) + ' KB')" "$1"
}

# Run cargo-mires build with a portable process-group timeout via Node.
run_build_with_timeout() {
	local timeout_secs="$1"
	local stdout_file="$2"
	local stderr_file="$3"
	shift 3
	node -e '
const fs = require("node:fs");
const { spawn } = require("node:child_process");
const timeoutMs = Number(process.argv[1]) * 1000;
const stdoutFile = process.argv[2];
const stderrFile = process.argv[3];
const cmd = process.argv[4];
const args = process.argv.slice(5);

const outFd = fs.openSync(stdoutFile, "w");
const errFd = fs.openSync(stderrFile, "w");
const child = spawn(cmd, args, {
  stdio: ["ignore", outFd, errFd],
  detached: true,
  env: { ...process.env, RCGJS_WITNESS_CHECK: "1" },
});

let timedOut = false;
const timer = setTimeout(() => {
  timedOut = true;
  try { process.kill(-child.pid, "SIGKILL"); } catch {}
}, timeoutMs);

child.on("exit", (code, signal) => {
  clearTimeout(timer);
  fs.closeSync(outFd);
  fs.closeSync(errFd);
  if (timedOut) process.exit(124);
  if (signal) process.exit(128);
  process.exit(code ?? 1);
});
' "$timeout_secs" "$stdout_file" "$stderr_file" "$@"
}

echo "=== Phase 4C Multi-Crate Stress Apps E2E ==="
echo "Node:    $(node --version)"
if [ "$has_bun" -eq 1 ]; then
	echo "Bun:     $(bun --version)"
else
	echo "Bun:     (not installed — skipping Bun checks)"
fi
echo "Apps:    ${APPS[*]}"
echo "Profiles:${PROFILES[*]}"
echo "Timeout: ${BUILD_TIMEOUT_SECS}s per build"
if [ "$skip_known_bugs" -eq 1 ]; then
	echo "Mode:    --skip-known-bugs (skipping cells recorded in examples/apps/discovered-bugs.json)"
else
	echo "Mode:    strict (all apps x profiles required to pass)"
fi
echo ""

summary_rows="$tmp/summary.tsv"
: >"$summary_rows"
failures=0

for app in "${APPS[@]}"; do
	app_dir="$root/examples/apps/$app"
	manifest="$app_dir/Cargo.toml"
	harness="$app_dir/harness.mjs"
	digest_key=$(digest_key_for_app "$app")

	if [ ! -f "$manifest" ] || [ ! -f "$harness" ]; then
		echo "apps-e2e.sh: missing manifest or harness for '$app' under $app_dir" >&2
		exit 1
	fi

	app_target_dir="$tmp/target-$app"

	echo "========================================================================"
	echo "APP: $app"
	echo "========================================================================"

	echo "==> [$app] 1. Native cargo test + deterministic digest capture"
	native_log="$tmp/native-$app.log"
	cargo test \
		--manifest-path "$manifest" \
		--target-dir "$app_target_dir" \
		-- --nocapture | tee "$native_log"

	native_digest=$(grep -Eo "${digest_key}=[0-9a-f]+" "$native_log" | head -n 1 | cut -d= -f2 || true)
	if [ -z "$native_digest" ]; then
		echo "apps-e2e.sh: failed to extract ${digest_key} from native test output of $app" >&2
		exit 1
	fi
	echo "    native ${digest_key}=${native_digest}"

	echo "==> [$app] 2. Differential unit test parity (cargo mires test --diff --compare-stdout)"
	RCGJS_WITNESS_CHECK=1 "$cargo_mires" test \
		--diff --compare-stdout \
		--manifest-path "$manifest" \
		--target-dir "$app_target_dir"

	for profile in "${PROFILES[@]}"; do
		known_bug=$(known_bug_for_cell "$app" "$profile")
		if [ "$skip_known_bugs" -eq 1 ] && [ -n "$known_bug" ]; then
			echo "==> [$app] 3.${profile} SKIPPED known compiler bug $known_bug (see examples/apps/discovered-bugs.json)"
			printf "%s\t%s\t%s\t-\t-\tXFAIL(%s)\tXFAIL(%s)\n" \
				"$app" "$profile" "$native_digest" "$known_bug" "$known_bug" \
				>>"$summary_rows"
			continue
		fi

		out_dir="$tmp/out-$app-$profile"
		extra_flags=()
		check_npm_dir=""
		if wants_npm_check "$app"; then
			extra_flags+=(--npm)
			check_npm_dir="$out_dir"
		fi

		flags_label="RCGJS_WITNESS_CHECK=1"
		if [ "${#extra_flags[@]}" -gt 0 ]; then
			flags_label="${flags_label} ${extra_flags[*]}"
		fi
		echo "==> [$app] 3.${profile} Building with cargo mires build --profile $profile (${flags_label})"
		build_json_file="$tmp/build-$app-$profile.json"
		build_err_file="$tmp/build-$app-$profile.err"

		set +e
		run_build_with_timeout "$BUILD_TIMEOUT_SECS" "$build_json_file" "$build_err_file" \
			"$cargo_mires" build \
			--manifest-path "$manifest" \
			--profile "$profile" \
			${extra_flags[@]+"${extra_flags[@]}"} \
			--message-format json \
			--out-dir "$out_dir" \
			--target-dir "$app_target_dir"
		build_rc=$?
		set -e

		if [ "$build_rc" -ne 0 ]; then
			failures=$((failures + 1))
			if [ "$build_rc" -eq 124 ]; then
				fail_tag="TIMEOUT(${BUILD_TIMEOUT_SECS}s)"
				echo "    ERROR: build timed out after ${BUILD_TIMEOUT_SECS}s" >&2
			elif grep -q "Proof(Witness)" "$build_err_file" 2>/dev/null; then
				fail_tag="FAIL(WITNESS)"
				echo "    ERROR: JS-AST witness invariant failed:" >&2
				grep -E "invariant verification failed|failed \(Some\(Proof" "$build_err_file" | head -n 8 >&2 || true
			else
				fail_tag="FAIL(BUILD)"
				echo "    ERROR: build failed (exit $build_rc):" >&2
				tail -n 20 "$build_err_file" >&2 || true
			fi
			printf "%s\t%s\t%s\t-\t-\t%s\t%s\n" \
				"$app" "$profile" "$native_digest" "$fail_tag" "$fail_tag" \
				>>"$summary_rows"
			continue
		fi

		program=$(node -e 'const fs = require("node:fs"); const r = JSON.parse(fs.readFileSync(process.argv[1], "utf8")); process.stdout.write(r.program);' "$build_json_file")
		dts_path=$(node -e 'const fs = require("node:fs"); const r = JSON.parse(fs.readFileSync(process.argv[1], "utf8")); process.stdout.write(r.dts ?? "");' "$build_json_file")

		if [ ! -f "$program" ]; then
			echo "apps-e2e.sh: missing compiled bundle $program" >&2
			failures=$((failures + 1))
			printf "%s\t%s\t%s\t-\t-\tFAIL(MISSING)\tFAIL(MISSING)\n" "$app" "$profile" "$native_digest" >>"$summary_rows"
			continue
		fi
		if [ -n "$dts_path" ] && [ ! -f "$dts_path" ]; then
			echo "apps-e2e.sh: missing declared .d.mts $dts_path" >&2
			failures=$((failures + 1))
			printf "%s\t%s\t%s\t-\t-\tFAIL(DTS)\tFAIL(DTS)\n" "$app" "$profile" "$native_digest" >>"$summary_rows"
			continue
		fi

		raw_bytes=$(wc -c <"$program" | tr -d ' ')
		gz_bytes=$(gzip -9 -c "$program" | wc -c | tr -d ' ')
		echo "    bundle: $(fmt_kb "$raw_bytes") raw / $(fmt_kb "$gz_bytes") gzip (${raw_bytes} B / ${gz_bytes} B)"

		echo "    running Node (V8) harness..."
		set +e
		EXPECTED_DIGEST="$native_digest" CHECK_NPM_DIR="$check_npm_dir" node "$harness" "$program"
		node_rc=$?
		set -e
		if [ "$node_rc" -eq 0 ]; then
			node_status="PASS"
		else
			node_status="FAIL(RUNTIME)"
			failures=$((failures + 1))
		fi

		bun_status="SKIP"
		if [ "$has_bun" -eq 1 ]; then
			echo "    running Bun (JSC) harness..."
			set +e
			EXPECTED_DIGEST="$native_digest" CHECK_NPM_DIR="$check_npm_dir" bun "$harness" "$program"
			bun_rc=$?
			set -e
			if [ "$bun_rc" -eq 0 ]; then
				bun_status="PASS"
			else
				bun_status="FAIL(RUNTIME)"
				failures=$((failures + 1))
			fi
		fi

		printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
			"$app" "$profile" "$native_digest" "$raw_bytes" "$gz_bytes" "$node_status" "$bun_status" \
			>>"$summary_rows"
	done
	echo ""
done

echo "========================================================================"
echo "SUMMARY: Phase 4C Multi-Crate Composed Stress Apps"
echo "========================================================================"
printf "%-18s %-14s %-18s %11s %11s %-19s %-19s\n" \
	"APP" "PROFILE" "DIGEST" "RAW" "GZIP" "NODE" "BUN"
printf "%-18s %-14s %-18s %11s %11s %-19s %-19s\n" \
	"------------------" "--------------" "------------------" "-----------" "-----------" "-------------------" "-------------------"

while IFS=$'\t' read -r app profile digest raw_b gz_b n_st b_st; do
	short_digest="$digest"
	if [ "${#short_digest}" -gt 16 ]; then
		short_digest="${short_digest:0:16}.."
	fi
	printf "%-18s %-14s %-18s %11s %11s %-19s %-19s\n" \
		"$app" "$profile" "$short_digest" "$(fmt_kb "$raw_b")" "$(fmt_kb "$gz_b")" "$n_st" "$b_st"
done <"$summary_rows"

if [ -n "${APPS_E2E_REPORT_JSON:-}" ]; then
	node -e '
const fs = require("node:fs");
const lines = fs.readFileSync(process.argv[1], "utf8").trim().split("\n").filter(Boolean);
const rows = lines.map((l) => {
  const [app, profile, digest, rawBytes, gzipBytes, node, bun] = l.split("\t");
  return {
    app,
    profile,
    digest,
    rawBytes: rawBytes === "-" ? null : Number(rawBytes),
    gzipBytes: gzipBytes === "-" ? null : Number(gzipBytes),
    node,
    bun,
  };
});
fs.writeFileSync(process.argv[2], JSON.stringify({ rows }, null, 2) + "\n");
' "$summary_rows" "$APPS_E2E_REPORT_JSON"
	echo ""
	echo "Wrote JSON metrics report to $APPS_E2E_REPORT_JSON"
fi

echo ""
if [ "$failures" -gt 0 ]; then
	echo "=== PHASE 4C STRESS APPS E2E FAILED ($failures failure(s); see examples/apps/discovered-bugs.json) ===" >&2
	exit 1
fi
echo "=== ALL PHASE 4C STRESS APPS E2E PASSED ==="
