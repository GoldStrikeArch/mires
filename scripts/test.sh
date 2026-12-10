#!/usr/bin/env bash
#
# Builds the backend, compiles every test in `examples/core-tests/` to
# JavaScript against the real `core` sysroot, runs it under node, and diffs
# stdout against the matching .expected file.
#
#   scripts/test.sh                  # run every test
#   scripts/test.sh --require-core   # explicit (always required)
#   scripts/test.sh 03_structs       # run one test (name, file name or path)
#
# A core test may also name `mires_js`, the host collections crate, which this
# script builds through the backend into an rlib and offers to every one of them
# with `--extern`. A test that does not name it links nothing.
#
# Set SKIP_BUILD=1 to reuse an already-built backend dylib.
#
# Per test companion files, all optional except the first:
#
#   NN.expected     exact expected stdout (required for a normal test)
#   NN.maxbytes     a byte budget for the emitted .js; catches size regressions
#                   from a lost dead-code elimination. Defaults to
#                   $DEFAULT_CORE_MAXBYTES below. NOT enforced when $JS_EXTRA_ARGS
#                   asks for `js-source-map` or `js-minify` or under unwind mode.
#                   Sizes are still reported.
#   NN.absent       one grep -F pattern per line; none may appear in the .js.
#                   This is how a "the dead item is really gone" test is written.
#   NN.expect_fail  marks a test that MUST fail to compile; every non-empty line
#                   is a substring the compiler output has to contain. Such a
#                   test is never run under node and has no .expected.
#   NN.expect_abort marks a test that MUST compile, print its .expected and then
#                   exit non-zero: a panic that reaches the `#[panic_handler]`.
#                   A clean exit is a failure.
#   NN.unwind_only  marks a test that requires `-Cpanic=unwind` (e.g. Drop guards
#                   running across core panics via patches/unwind/*). Skipped when
#                   `JSC_PANIC=abort`.
#   NN.no_bigint    the program runs a second time on an engine without `BigInt`:
#                   the global is deleted before anything loads. Its stdout must be
#                   this file's lines up to an optional last line `-- throws [<text>]`;
#                   with that line the run must exit non-zero, with <text> in its
#                   stderr when a text is given; without it the run must exit 0.
#                   Only for ES2018 output (`js-ecma-target=2018`).
#   NN.late_bigint  the same, except that after the module has loaded and before
#                   its entry runs the host defines `globalThis.BigInt = Number`, a
#                   stand-in whose zero-argument call returns instead of throwing.
#
# Every program is compiled as an ES module and executed through scripts/run-esm.sh.

set -uo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

jsc_panic_mode=${JSC_PANIC:-unwind}
case "$jsc_panic_mode" in
unwind) jsc_target_name=mires32-unwind ;;
abort) jsc_target_name=wasm32-unknown-unknown ;;
*)
	echo "test.sh: invalid JSC_PANIC: $jsc_panic_mode (expected unwind or abort)" >&2
	exit 2
	;;
esac

jsc_panic_fmt=${JSC_PANIC_FMT:-full}
case "$jsc_panic_fmt" in
full | minimal) ;;
*)
	echo "test.sh: invalid JSC_PANIC_FMT: $jsc_panic_fmt (expected full or minimal)" >&2
	exit 2
	;;
esac

require_core=${REQUIRE_CORE:-1}
if [ "${1:-}" = --require-core ]; then
	require_core=1
	shift
fi
case "$require_core" in
0 | 1) ;;
*)
	echo "test.sh: REQUIRE_CORE must be 0 or 1" >&2
	exit 2
	;;
esac

# The integration suite exercises the release linker, where debug assertions do not enable proof
# replay. CI must check the optimizer's witnesses there too.
: "${RCGJS_WITNESS_CHECK:=1}"
export RCGJS_WITNESS_CHECK

core_dir="$root/examples/core-tests"
build_dir="$root/build"
# Logs and captured output live beside, not inside, the directory rustc emits
# into, so nothing here can be mistaken for a compiler artifact.
log_dir="$build_dir/logs"
shim="$root/runtime/shim.js"

# Nothing is pending: every test is expected to pass.
PENDING=""

# run_program <program.js> <name> <stdout> <stderr>: runs a compiled ES module program.
run_program() {
	"$script_dir/run-esm.sh" "$1" "$2" >"$3" 2>"$4"
}

# The ECMAScript target the programs are printed for, which decides whether NN.no_bigint applies:
# release-size selects 2018, release-speed/release-fast select 2020, dev selects latest, and an
# explicit `js-ecma-target=` overrides a profile wherever it is written (the backend expands a
# profile in front of the explicit options).
ecma_target=latest
for arg in ${JS_EXTRA_ARGS:-}; do
	case $arg in
	js-profile=release-size) ecma_target=2018 ;;
	js-profile=release | js-profile=release-speed | js-profile=release-fast)
		ecma_target=2020
		;;
	js-profile=dev)
		ecma_target=latest
		;;
	esac
done
for arg in ${JS_EXTRA_ARGS:-}; do
	case $arg in
	js-ecma-target=es2018) ecma_target=2018 ;;
	js-ecma-target=es2020) ecma_target=2020 ;;
	js-ecma-target=*) ecma_target=${arg#*=} ;;
	esac
done

# check_without_bigint <program.js> <name> <NN.no_bigint|NN.late_bigint> <log prefix> [late]:
# runs a compiled program on an engine without `BigInt` (the global deleted by a module node
# imports before anything else) and holds it to the file, as the header describes; with `late`,
# `globalThis.BigInt = Number` is defined after module load and before `rust_entry()`.
check_without_bigint() {
	local expected=$3 log=$4 late=${5:-} status fails=0 throws="" what="without BigInt"
	local options="${NODE_OPTIONS:+$NODE_OPTIONS }--import=data:text/javascript,delete%20globalThis.BigInt"
	if [ -n "$late" ]; then
		what="without BigInt at load, BigInt = Number after"
		local esm_dir="$root/build/esm"
		local jsc_link="${JSC_LINK_BIN:-$root/target/release/jsc-link}"
		mkdir -p "$esm_dir"
		if [ ! -f "$esm_dir/package.json" ]; then
			printf '{ "type": "module" }\n' >"$esm_dir/package.json"
		fi
		if [ ! -f "$esm_dir/shim.js" ] || [ "$shim" -nt "$esm_dir/shim.js" ] || [ "$jsc_link" -nt "$esm_dir/shim.js" ]; then
			"$jsc_link" --emit-runtime --module --full --source "$shim" "$esm_dir/shim.js" || return 1
		fi
		cp "$1" "$esm_dir/$2-late-bigint.js"
		cat >"$esm_dir/$2-late-bigint.main.js" <<EOF
const mod = await import("./$2-late-bigint.js");
globalThis.BigInt = Number;
mod.rust_entry();
EOF
		NODE_OPTIONS="$options" node "$esm_dir/$2-late-bigint.main.js" >"$log.actual" 2>"$log.stderr"
	else
		NODE_OPTIONS="$options" run_program "$1" "$2-no-bigint" "$log.actual" "$log.stderr"
	fi
	status=$?
	if tail -n 1 "$expected" | grep -q '^-- throws'; then
		fails=1
		throws=$(tail -n 1 "$expected" | sed 's/^-- throws *//')
	fi
	grep -v '^-- throws' "$expected" >"$log.expected"
	if ! diff -u "$log.expected" "$log.actual" >"$log.diff"; then
		echo "    $what, output mismatch (- expected, + actual):"
		sed 's/^/    /' "$log.diff"
		return 1
	fi
	if [ "$fails" -eq 1 ]; then
		if [ "$status" -eq 0 ] || { [ -n "$throws" ] && ! grep -qF -- "$throws" "$log.stderr"; }; then
			echo "    $what, expected a failure${throws:+ saying \"$throws\"} (exit $status):"
			sed 's/^/    /' "$log.stderr"
			return 1
		fi
	elif [ "$status" -ne 0 ]; then
		echo "    $what, runtime error:"
		sed 's/^/    /' "$log.stderr"
		return 1
	fi
}

# The byte budgets describe the abort-mode default output. Modes that deliberately
# emit more (including unwind-mode cleanup handlers) are exempt from them; see
# the .maxbytes note in the header.
enforce_budgets=1
case " ${JS_EXTRA_ARGS:-} " in
*js-source-map* | *js-minify*) enforce_budgets=0 ;;
esac
if [ "$jsc_panic_mode" = unwind ]; then
	enforce_budgets=0
	echo "note: byte budgets are baselined against JSC_PANIC=abort; skipping budget checks under unwind"
elif [ "$enforce_budgets" -eq 0 ]; then
	echo "note: byte budgets are not enforced under JS_EXTRA_ARGS='${JS_EXTRA_ARGS:-}'"
fi

# A core test carries whatever slice of the real `core` it reaches; each test pins
# its own budget in NN.maxbytes when tighter bounds matter.
DEFAULT_CORE_MAXBYTES=131072

mkdir -p "$build_dir" "$log_dir"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
	echo "==> building backend"
	if ! "$script_dir/build.sh"; then
		echo "test.sh: backend build failed" >&2
		exit 1
	fi
	echo
fi

is_pending() {
	case " $PENDING " in
	*" $1 "*) return 0 ;;
	*) return 1 ;;
	esac
}

# Collect the tests to run. `prelude.rs` is the core suite's shared header, not a
# test of its own.
all_core_sources() {
	ls "$core_dir"/*.rs 2>/dev/null | grep -v '/prelude\.rs$' | sort
}

core_sources=""
if [ "$#" -gt 0 ]; then
	for selected in "$@"; do
		name=$(basename -- "$selected")
		name=${name%.rs}
		if [ -f "$core_dir/$name.rs" ] && [ "$name" != prelude ]; then
			core_sources="${core_sources:+$core_sources
}$core_dir/$name.rs"
			require_core=1
		else
			echo "test.sh: no such test: $name" >&2
			echo "test.sh: available:" >&2
			all_core_sources | while read -r f; do
				echo "  $(basename -- "${f%.rs}")" >&2
			done
			exit 2
		fi
	done
else
	core_sources=$(all_core_sources)
	if [ "$require_core" = 1 ] && [ -z "$core_sources" ]; then
		echo "test.sh: no core tests found in $core_dir" >&2
		exit 1
	fi
fi

results=""
failures=0
pending=0
skipped=0
total=0

# record <name> <result> <detail>: appends a summary row and counts it. A
# failure of a pending test is downgraded rather than counted.
record() {
	local result=$2
	if [ "$result" = FAIL ] && is_pending "$1"; then
		result=PENDING
		pending=$((pending + 1))
	elif [ "$result" = FAIL ]; then
		failures=$((failures + 1))
	fi
	results="$results$1 $result $3"$'\n'
}

cargo_mires="$root/target/release/cargo-mires"
if [ -n "$core_sources" ]; then
	sysroot=$("$cargo_mires" sysroot --print-path \
		--profile dev \
		--panic "$jsc_panic_mode" \
		--panic-fmt "$jsc_panic_fmt" \
		--mires-root "$root") || exit 1
	if [ ! -d "$sysroot/lib/rustlib/$jsc_target_name/lib" ]; then
		echo "==> building matching keyed sysroot: $sysroot"
		if ! "$cargo_mires" sysroot \
			--profile dev \
			--panic "$jsc_panic_mode" \
			--panic-fmt "$jsc_panic_fmt" \
			--mires-root "$root" \
			>"$log_dir/build_sysroot.log" 2>&1; then
			echo "    sysroot build failed, see $log_dir/build_sysroot.log"
		fi
	fi
fi

if [ -n "$core_sources" ] && [ ! -d "$sysroot/lib/rustlib/$jsc_target_name/lib" ]; then
	echo
	echo "==> core suite skipped: no sysroot at $sysroot"
	echo "    build one with target/release/cargo-mires sysroot --profile dev --panic $jsc_panic_mode --panic-fmt $jsc_panic_fmt --mires-root ."
	if [ "$require_core" = 1 ]; then
		echo "test.sh: the real-core suite is required" >&2
		exit 1
	fi
	core_sources=""
fi

core_build_dir="$build_dir/core"
mkdir -p "$core_build_dir"

# `mires-js` is compiled by THIS backend into an rlib and offered to every core test.
# A test that never names it links nothing: `--extern` only puts the crate on the search path,
# so the budgets of the other tests do not move.
mires_js_rlib="$core_build_dir/libmires_js.rlib"
proc_macro_dir="$core_build_dir/proc-macro"
if [ -n "$core_sources" ]; then
	echo
	echo "==> building js-extern-macro for mires-js"
	if (cd "$root" && cargo build -p js-extern-macro) >"$log_dir/js-extern-macro.log" 2>&1; then
		mkdir -p "$proc_macro_dir"
		case "$(uname -s)" in
		Darwin) proc_macro="$root/target/debug/libjs_extern_macro.dylib" ;;
		*) proc_macro="$root/target/debug/libjs_extern_macro.so" ;;
		esac
		ln -sf "$proc_macro" "$proc_macro_dir/$(basename -- "$proc_macro")"
		echo "    ok"
	else
		echo "    failed, see $log_dir/js-extern-macro.log"
		sed 's/^/    /' "$log_dir/js-extern-macro.log"
		if [ "$require_core" = 1 ]; then
			echo "test.sh: the real-core suite is required" >&2
			exit 1
		fi
		echo "==> core suite skipped"
		core_sources=""
	fi
fi
if [ -n "$core_sources" ]; then
	echo
	echo "==> building mires-js through the backend"
	if JS_EXTRA_ARGS="" "$script_dir/compile_core.sh" \
		"$root/mires-js/src/lib.rs" "$mires_js_rlib" \
		--crate-type rlib --crate-name mires_js \
		--extern js_extern_macro="$proc_macro" >"$log_dir/mires-js.log" 2>&1; then
		echo "    ok"
	else
		echo "    failed, see $log_dir/mires-js.log"
		sed 's/^/    /' "$log_dir/mires-js.log"
		if [ "$require_core" = 1 ]; then
			echo "test.sh: the real-core suite is required" >&2
			exit 1
		fi
		echo "==> core suite skipped"
		core_sources=""
	fi
fi
core_externs=(--extern "mires_js=$mires_js_rlib" --search "$proc_macro_dir")

for src in $core_sources; do
	name=$(basename -- "${src%.rs}")
	out="$core_build_dir/$name.js"
	expected="$core_dir/$name.expected"
	expect_fail="$core_dir/$name.expect_fail"
	expect_abort="$core_dir/$name.expect_abort"
	unwind_only="$core_dir/$name.unwind_only"
	maxbytes_file="$core_dir/$name.maxbytes"
	absent="$core_dir/$name.absent"
	actual="$log_dir/$name.actual"
	compile_log="$log_dir/$name.compile.log"
	run_log="$log_dir/$name.run.log"
	diff_log="$log_dir/$name.diff"

	if [ "$jsc_panic_mode" = abort ] && [ -f "$unwind_only" ]; then
		echo "==> $name (core)"
		echo "    SKIP (JSC_PANIC=abort: test requires -Cpanic=unwind)"
		record "core/$name" SKIP unwind-only
		skipped=$((skipped + 1))
		continue
	fi

	total=$((total + 1))

	echo "==> $name (core)"

	if [ -f "$expect_fail" ]; then
		if "$script_dir/compile_core.sh" "$src" "$out" "${core_externs[@]}" \
			>"$compile_log" 2>&1; then
			echo "    compiled, but was expected to fail"
			record "core/$name" FAIL unexpected-success
			continue
		fi

		missing=""
		while IFS= read -r pattern; do
			[ -z "$pattern" ] && continue
			if ! grep -qF -- "$pattern" "$compile_log"; then
				missing="$missing$pattern"$'\n'
			fi
		done <"$expect_fail"

		if [ -n "$missing" ]; then
			echo "    failed as expected, but the message is missing:"
			printf '%s' "$missing" | sed 's/^/      /'
			echo "    actual output:"
			sed 's/^/      /' "$compile_log"
			record "core/$name" FAIL wrong-message
		else
			echo "    ok (failed as expected)"
			record "core/$name" PASS expected-failure
		fi
		continue
	fi

	if [ ! -f "$expected" ]; then
		echo "    missing expectation: $expected"
		record "core/$name" FAIL no-.expected-file
		continue
	fi

	if ! "$script_dir/compile_core.sh" "$src" "$out" "${core_externs[@]}" \
		>"$compile_log" 2>&1; then
		echo "    compile failed:"
		sed 's/^/    /' "$compile_log"
		record "core/$name" FAIL compile-error
		continue
	fi

	run_program "$out" "core-$name" "$actual" "$run_log"
	status=$?

	# An `.expect_abort` test panics on purpose: node must report a failure, and
	# the output printed *before* the abort still has to match.
	if [ -f "$expect_abort" ]; then
		if [ "$status" -eq 0 ]; then
			echo "    ran to completion, but was expected to abort"
			record "core/$name" FAIL unexpected-success
			continue
		fi
	elif [ "$status" -ne 0 ]; then
		echo "    runtime error:"
		sed 's/^/    /' "$run_log"
		record "core/$name" FAIL runtime-error
		continue
	fi

	if ! diff -u "$expected" "$actual" >"$diff_log"; then
		echo "    output mismatch (- expected, + actual):"
		sed 's/^/    /' "$diff_log"
		record "core/$name" FAIL output-mismatch
		continue
	fi

	size=$(wc -c <"$out" | tr -d ' ')
	budget=$DEFAULT_CORE_MAXBYTES
	if [ -f "$maxbytes_file" ]; then
		budget=$(tr -dc '0-9' <"$maxbytes_file")
	fi
	if [ "$enforce_budgets" -eq 1 ] && [ "$size" -gt "$budget" ]; then
		echo "    over budget: $size bytes > $budget (see $maxbytes_file)"
		record "core/$name" FAIL "over-budget-$size"
		continue
	fi

	if [ -f "$absent" ]; then
		present=""
		while IFS= read -r pattern; do
			[ -z "$pattern" ] && continue
			if grep -qF -- "$pattern" "$out"; then
				present="$present$pattern"$'\n'
			fi
		done <"$absent"
		if [ -n "$present" ]; then
			echo "    these should have been eliminated, but are in the output:"
			printf '%s' "$present" | sed 's/^/      /'
			record "core/$name" FAIL not-eliminated
			continue
		fi
	fi

	if [ "$ecma_target" = 2018 ] && [ -f "$core_dir/$name.no_bigint" ] &&
		! check_without_bigint "$out" "core-$name" "$core_dir/$name.no_bigint" "$log_dir/$name.no_bigint"; then
		record "core/$name" FAIL without-bigint
		continue
	fi
	if [ "$ecma_target" = 2018 ] && [ -f "$core_dir/$name.late_bigint" ] &&
		! check_without_bigint "$out" "core-$name" "$core_dir/$name.late_bigint" "$log_dir/$name.late_bigint" late; then
		record "core/$name" FAIL late-bigint
		continue
	fi

	if [ -f "$expect_abort" ]; then
		echo "    ok ($size bytes, aborted as expected)"
		record "core/$name" PASS "$size bytes, aborted"
	else
		echo "    ok ($size bytes)"
		record "core/$name" PASS "$size bytes"
	fi
done

echo
echo "================================================================"
printf '%-22s %-8s %s\n' "TEST" "RESULT" "DETAIL"
echo "----------------------------------------------------------------"
printf '%s' "$results" | while read -r name result detail; do
	printf '%-22s %-8s %s\n' "$name" "$result" "$detail"
done
echo "----------------------------------------------------------------"
printf '%d/%d passed' "$((total - failures - pending))" "$((total - pending))"
if [ "$pending" -ne 0 ]; then
	printf ' (%d pending)' "$pending"
fi
printf '\n'
if [ "$skipped" -ne 0 ]; then
	printf '%d skipped\n' "$skipped"
fi
echo "================================================================"

if [ "$failures" -ne 0 ]; then
	exit 1
fi
