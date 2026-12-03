#!/usr/bin/env bash
#
# Differential fuzzer for `rustc_codegen_mires` (LLVM wasm32 & native rustc oracles).
#
# Usage:
#   scripts/fuzz/run.sh <count> [options]
#   scripts/fuzz/run.sh --ci-smoke [options]
#
# Examples:
#   scripts/fuzz/run.sh 200                                   # seeds 0..199, all 10 template families
#   scripts/fuzz/run.sh 30 --all-profiles -j 4                # 3 seeds/family across all release profiles
#   scripts/fuzz/run.sh --ci-smoke -j 4                       # 30 seeds (3/family) across dev, release-size, release-speed
#   scripts/fuzz/run.sh 10 --family j --all-profiles --verify-passes -j 4
#   scripts/fuzz/run.sh 20 --ast --all-profiles -j 4          # random Rust AST/CFG fuzzer vs LLVM wasm32
#   scripts/fuzz/run.sh 15 --std-ast -j 4                     # random Rust std AST fuzzer vs native rustc
#   scripts/fuzz/run.sh 15 --ast --flag-matrix --all-profiles # orthogonal flag-fuzzing presets
#
# Generator modes:
#   * default (template): scripts/fuzz/gen.mjs writes defined-behaviour `#![no_std]` programs across
#     10 families (`a`..`j`) compared against LLVM `wasm32-unknown-unknown`.
#   * --ast: scripts/fuzz/gen-ast.mjs --mode no_std generates grammar/type-directed random Rust
#     AST/CFG programs compared against LLVM `wasm32-unknown-unknown`.
#   * --std-ast: scripts/fuzz/gen-ast.mjs --mode std generates full `std` Rust programs compared
#     against a native `rustc` host binary across `dev`, `release-size`, and `release-speed`.
#
# Any mismatch keeps `build/fuzz/<seed>/` and structurally shrinks the failing repro via
# `scripts/fuzz/shrink.mjs` (automatically using fast `--shrink-opt-diff` when `dev` agrees with
# the oracle and only a release profile diverges, verifying once against the oracle at the end).

set -uo pipefail

fuzz_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
script_dir=$(cd -- "$fuzz_dir/.." && pwd)
root=$(cd -- "$script_dir/.." && pwd)
# shellcheck source=../sysroot-cache.sh disable=SC1091
source "$script_dir/sysroot-cache.sh"

# Always enable optimizer witness verification by default during fuzzing.
: "${RCGJS_WITNESS_CHECK:=1}"
export RCGJS_WITNESS_CHECK

SHRINK_BUDGET=${SHRINK_BUDGET:-150}
MIRES_RUN_TIMEOUT=${MIRES_RUN_TIMEOUT:-30}
MIRES_JS_ENGINE=${MIRES_JS_ENGINE:-node}

usage() {
	cat <<'EOF'
usage: run.sh [<count>] [options]

Options:
  --seed <first>                     First seed index (default: 0)
  --family <a|b|c|d|e|f|g|h|i|j>     Restrict template generation to one family (default: seed % 10)
  --ast                              Use grammar/type-directed no_std AST generator (gen-ast.mjs) vs LLVM wasm32
  --std-ast                          Use grammar/type-directed std AST generator (gen-ast.mjs --mode std) vs native rustc
  --verify-passes                    Emit js-lane-report/sidecar & assert targeted passes actually fire in the batch
  --flag-matrix                      Cycle orthogonal flag-fuzzing presets per seed (opt-level, js-str, fat_str, panic, ecma)
  --profile <name>                   Profile: dev | release-size | release-speed (legacy alias: release-balanced)
  --profiles <p1,p2,...>             Comma-separated profile list
  --all-profiles                     Compare oracle vs dev, release-size, release-speed
  --mir-inline                       Also compare release-speed with JSC_RUST_MIR_INLINE=on
  --rust-opt-level <0|1|2|3|s|z>     Pass JSC_RUST_OPT_LEVEL to compile_core.sh
  --engine <node|bun|deno>           JS engine for executing compiled Mires output (default: node)
  --timeout <secs>                   Per-execution timeout in seconds (default: 30, 0 disables)
  --ci-smoke                         Preset: 30 seeds (3/family) across dev, release-size, release-speed
  --fast-smoke                       Preset: 10 seeds (1/family) across dev, release-speed with --no-shrink
  --shrink-opt-diff                  Force fast opt-diff shrinking (dev vs failing profile, verified once vs oracle)
  --no-shrink                        Skip shrinking on mismatch (still prints diff & keeps repro)
  --max-shrinks-per-family <N>       Shrink at most N failing seeds per family (0 = disable shrinking)
  -j, --jobs <N>                     Parallel worker count (default: 1)
  --keep                             Keep build/fuzz/<seed>/ for passing seeds too
  --include-large-enums              Also generate 10-variant enums in family b
  --lane <baseline|jir>              Legacy backend lane flag
  --opt <off|report|on>              Legacy optimizer mode flag
  -h, --help                         Show this help text
EOF
}

item_in_list() {
	local needle=$1
	shift
	local item
	for item in "$@"; do
		if [ "$item" = "$needle" ]; then
			return 0
		fi
	done
	return 1
}

normalize_profile() {
	case "$1" in
	release-balanced | release) printf '%s' 'release-speed' ;;
	*) printf '%s' "$1" ;;
	esac
}

resolve_engine_bin() {
	local eng=$1
	if command -v "$eng" >/dev/null 2>&1; then
		command -v "$eng"
		return 0
	fi
	local candidate
	for candidate in "/opt/homebrew/bin/$eng" "/usr/local/bin/$eng"; do
		if [ -x "$candidate" ]; then
			printf '%s' "$candidate"
			return 0
		fi
	done
	return 1
}

run_with_timeout() {
	local secs=$1
	shift
	if [ "$secs" -le 0 ] 2>/dev/null; then
		"$@"
		return $?
	fi
	if command -v timeout >/dev/null 2>&1; then
		timeout "$secs" "$@"
		return $?
	fi
	if command -v gtimeout >/dev/null 2>&1; then
		gtimeout "$secs" "$@"
		return $?
	fi
	if command -v perl >/dev/null 2>&1; then
		perl -e '
			my $t = shift @ARGV;
			my $pid = fork();
			die "fork: $!" unless defined $pid;
			if ($pid == 0) { exec @ARGV or die "exec: $!"; }
			local $SIG{ALRM} = sub {
				kill "TERM", $pid;
				select(undef, undef, undef, 0.2);
				kill "KILL", $pid;
				waitpid($pid, 0);
				exit 124;
			};
			alarm $t;
			waitpid($pid, 0);
			alarm 0;
			exit($? == -1 ? 127 : ($? & 127 ? 128 + ($? & 127) : $? >> 8));
		' "$secs" "$@"
		return $?
	fi
	"$@"
}

run_js_bundle() {
	local eng=$1 eng_bin=$2 bundle=$3 secs=$4
	case "$eng" in
	node | bun) run_with_timeout "$secs" "$eng_bin" "$bundle" ;;
	deno) run_with_timeout "$secs" "$eng_bin" run --no-lock "$bundle" ;;
	*)
		echo "run.sh: unsupported JS engine: $eng" >&2
		return 2
		;;
	esac
}

# Maps a named profile label to its JS_EXTRA_ARGS string.
# Profile comes first, followed by base_args and override_args (last option wins in jsc-link).
profile_extra_args() {
	local prof=$1 base=${2:-} override=${3:-}
	local out=""
	case "$prof" in
	default)
		out="$base"
		;;
	dev | release-size | release-speed)
		out="js-profile=$prof${base:+ $base}"
		;;
	release-balanced | release)
		out="js-profile=release-speed${base:+ $base}"
		;;
	release-speed-mir-inline)
		out="js-profile=release-speed${base:+ $base}"
		;;
	*)
		return 1
		;;
	esac
	if [ -n "$override" ]; then
		out="${out:+$out }$override"
	fi
	printf '%s' "$out"
}

profile_mir_inline() {
	case "$1" in
	release-speed-mir-inline) printf '%s' 'on' ;;
	*) printf '%s' "${JSC_RUST_MIR_INLINE:-off}" ;;
	esac
}

# Orthogonal flag-matrix presets.
# Outputs pipe-separated (non-whitespace IFS so empty opt-level never collapses):
#   preset_name|rust_opt|panic_mode|str_prov|extra_js_args
flag_matrix_preset() {
	local gen_mode=$1 seed=$2
	local slot=$((seed % 5))
	if [ "$gen_mode" = "std-ast" ]; then
		# `catch_unwind` requires unwind mode; omit JSC_PANIC=abort in std-ast.
		case "$slot" in
		0) printf 'bytes-latest||unwind|auto|js-str=bytes js-ecma-target=latest' ;;
		1) printf 'utf16-es2018||unwind|auto|js-str=utf16 js-ecma-target=2018' ;;
		2) printf 'fat-opt2|2|unwind|fat|js-str=bytes js-ecma-target=latest' ;;
		3) printf 'opt2-es2018|2|unwind|auto|js-str=bytes js-ecma-target=2018' ;;
		4) printf 'fat-utf16||unwind|fat|js-str=utf16 js-ecma-target=latest' ;;
		esac
	else
		case "$slot" in
		0) printf 'bytes-latest||unwind|auto|js-str=bytes js-ecma-target=latest' ;;
		1) printf 'utf16-es2018||unwind|auto|js-str=utf16 js-ecma-target=2018' ;;
		2) printf 'fat-opt2|2|unwind|fat|js-str=bytes js-ecma-target=latest' ;;
		3) printf 'abort-es2018||abort|auto|js-str=bytes js-ecma-target=2018' ;;
		4) printf 'fat-utf16||unwind|fat|js-str=utf16 js-ecma-target=latest' ;;
		esac
	fi
}

# compile_llvm <channel> <src.rs> <out.wasm> <log>
compile_llvm() {
	local ch=$1 src=$2 out=$3 log=$4
	rustc "+$ch" \
		--edition 2021 \
		--target wasm32-unknown-unknown \
		--crate-type cdylib \
		--cfg fuzz_wasm_alloc \
		-Ccodegen-units=1 -Cpanic=abort -Coverflow-checks=off -Cdebug-assertions=off \
		-Cdebuginfo=0 -O \
		-Clink-arg=--import-undefined \
		--remap-path-prefix "$root/=" \
		-o "$out" "$src" >"$log" 2>&1
}

# compile_native <channel> <src.rs> <out_bin> <log>
compile_native() {
	local ch=$1 src=$2 out=$3 log=$4
	rustc "+$ch" \
		--edition 2021 \
		-O \
		-Cdebuginfo=0 \
		--remap-path-prefix "$root/=" \
		-o "$out" "$src" >"$log" 2>&1
}

# classify_exit <status>
classify_exit() {
	if [ "$1" -eq 124 ]; then
		printf 'timeout'
	elif [ "$1" -ne 0 ]; then
		printf 'aborted'
	else
		printf 'ok'
	fi
}

# run_oracle <oracle_mode> <channel> <src.rs> <dir>
# Sets stdout to <dir>/oracle.out, stderr to <dir>/oracle.err, prints exit class on stdout.
# Returns 0 on compiled+ran, 2 on compile error.
compile_and_run_oracle() {
	local oracle_mode=$1 ch=$2 src=$3 dir=$4
	local secs="${MIRES_RUN_TIMEOUT:-30}"
	mkdir -p "$dir"
	if [ "$oracle_mode" = "native" ]; then
		if ! compile_native "$ch" "$src" "$dir/native-oracle" "$dir/oracle.compile.log"; then
			return 2
		fi
		run_with_timeout "$secs" "$dir/native-oracle" >"$dir/oracle.out" 2>"$dir/oracle.err"
		classify_exit $?
		return 0
	else
		if ! compile_llvm "$ch" "$src" "$dir/prog.wasm" "$dir/oracle.compile.log"; then
			return 2
		fi
		run_with_timeout "$secs" node "$fuzz_dir/shim.mjs" "$dir/prog.wasm" >"$dir/oracle.out" 2>"$dir/oracle.err"
		classify_exit $?
		return 0
	fi
}

# compile_and_run_js <src.rs> <pdir> <extra_args> <mir_inline> <rust_opt> <panic_mode> <str_prov> <emit_pass_logs>
# Prints exit class on stdout. Returns 0 on compiled+ran, 2 on compile error.
compile_and_run_js() {
	local src=$1 pdir=$2 extra_args=$3 mir_inline=$4 rust_opt=$5 panic_mode=$6 str_prov=$7 emit_pass_logs=${8:-0}
	local shim="$root/runtime/shim.js"
	local entry="$script_dir/entry.js"
	local eng="${MIRES_JS_ENGINE:-node}"
	local eng_bin="${MIRES_JS_ENGINE_BIN:-$eng}"
	local secs="${MIRES_RUN_TIMEOUT:-30}"
	mkdir -p "$pdir"

	local final_extra="$extra_args"
	local env_cmd=(
		env
		"JS_EXTRA_ARGS=$final_extra"
		"JSC_RUST_MIR_INLINE=$mir_inline"
		"JSC_RUST_OPT_LEVEL=$rust_opt"
		"JSC_PANIC=$panic_mode"
		"JSC_STR_PROVENANCE=$str_prov"
	)
	if [ "$emit_pass_logs" -eq 1 ]; then
		final_extra="${final_extra:+$final_extra }js-lane-report=$pdir/prog.lane-report.json"
		env_cmd=(
			env
			"JS_EXTRA_ARGS=$final_extra"
			"JSC_RUST_MIR_INLINE=$mir_inline"
			"JSC_RUST_OPT_LEVEL=$rust_opt"
			"JSC_PANIC=$panic_mode"
			"JSC_STR_PROVENANCE=$str_prov"
			"RCGJS_SOA_DEBUG=1"
			"RCGJS_STR_PROV_DEBUG=1"
		)
	fi

	if ! "${env_cmd[@]}" \
		"$script_dir/compile_core.sh" "$src" "$pdir/prog.js" \
		>"$pdir/js.compile.log" 2>&1; then
		return 2
	fi

	cat "$shim" "$pdir/prog.js" "$entry" >"$pdir/bundle.js"
	run_js_bundle "$eng" "$eng_bin" "$pdir/bundle.js" "$secs" >"$pdir/js.out" 2>"$pdir/js.err"
	classify_exit $?
	return 0
}

# Internal shrinker predicate: compare oracle (llvm or native) vs failing JS profile.
# Returns 0 iff oracle and JS disagree (bug still reproduces).
pred_oracle() {
	local oracle_mode=$1 ch=$2 extra_args=$3 mir_inline=$4 rust_opt=$5 panic_mode=$6 str_prov=$7 src=$8
	local work
	work=$(mktemp -d "${TMPDIR:-/tmp}/mires-shrink-oracle.XXXXXX")
	local o_class j_class
	o_class=$(compile_and_run_oracle "$oracle_mode" "$ch" "$src" "$work/oracle") || {
		rm -rf "$work"
		return 2
	}
	j_class=$(compile_and_run_js "$src" "$work/js" "$extra_args" "$mir_inline" "$rust_opt" "$panic_mode" "$str_prov" 0) || {
		rm -rf "$work"
		return 2
	}
	local rc=1
	if [ "$o_class" = "timeout" ] || [ "$j_class" = "timeout" ] || [ "$o_class" != "$j_class" ] || ! cmp -s "$work/oracle/oracle.out" "$work/js/js.out"; then
		rc=0
	fi
	rm -rf "$work"
	return "$rc"
}

# Internal shrinker predicate for `--shrink-opt-diff`: compare `dev` JS vs failing JS profile
# (skips LLVM/native compilation on every shrink step!).
# Returns 0 iff `dev` and failing JS profile disagree.
pred_opt_diff() {
	local dev_extra=$1 dev_mir=$2 fail_extra=$3 fail_mir=$4 rust_opt=$5 panic_mode=$6 str_prov=$7 src=$8
	local work
	work=$(mktemp -d "${TMPDIR:-/tmp}/mires-shrink-optdiff.XXXXXX")
	local d_class f_class
	d_class=$(compile_and_run_js "$src" "$work/dev" "$dev_extra" "$dev_mir" "$rust_opt" "$panic_mode" "$str_prov" 0) || {
		rm -rf "$work"
		return 2
	}
	f_class=$(compile_and_run_js "$src" "$work/fail" "$fail_extra" "$fail_mir" "$rust_opt" "$panic_mode" "$str_prov" 0) || {
		rm -rf "$work"
		return 2
	}
	local rc=1
	if [ "$d_class" = "timeout" ] || [ "$f_class" = "timeout" ] || [ "$d_class" != "$f_class" ] || ! cmp -s "$work/dev/js.out" "$work/fail/js.out"; then
		rc=0
	fi
	rm -rf "$work"
	return "$rc"
}

# Inspect `.js.lane.json`, `js.compile.log`, and `prog.js` for pass-trigger telemetry.
record_pass_telemetry() {
	local pdir=$1 out_json=$2 seed=$3 family=$4 prof=$5
	node - "$pdir" "$out_json" "$seed" "$family" "$prof" <<'NODE'
const fs = require('node:fs')
const path = require('node:path')
const [pdir, outJson, seedStr, family, prof] = process.argv.slice(2)
const lanePath = path.join(pdir, 'prog.js.lane.json')
const logPath = path.join(pdir, 'js.compile.log')
const jsPath = path.join(pdir, 'prog.js')

const lane = fs.existsSync(lanePath) ? JSON.parse(fs.readFileSync(lanePath, 'utf8')) : null
const log = fs.existsSync(logPath) ? fs.readFileSync(logPath, 'utf8') : ''
const js = fs.existsSync(jsPath) ? fs.readFileSync(jsPath, 'utf8') : ''

const soa_vec = /\[soa\] SELECTED /.test(log)
const fat_str = /\[str-prov\] result: fat_str=true/.test(log)
const enum_null_or_sentinel = /\$sn|===\s*null|!==\s*null/.test(js)
const enum_int_tag = /TAG:\s*-?\d+/.test(js)
const enum_repr = enum_null_or_sentinel && enum_int_tag
const abi_flat = Boolean(lane && lane.abi && lane.abi.applied && Array.isArray(lane.abi.flat) && lane.abi.flat.length > 0)
const abi_registers = Number((lane && lane.abi && lane.abi.registers) || 0)
const range_asserts = Number((lane && lane.range && lane.range.asserts_removed) || 0)
const slice_iter_emitted = Number((lane && lane.slice_iter && lane.slice_iter.final_emitted) || 0)
const has_copy_within = js.includes('copyWithin(')
const has_index_of = /\.indexOf\(/.test(js)
const loop_opt = range_asserts > 0 || slice_iter_emitted > 0 || has_copy_within || has_index_of
const sroa = Number((lane && lane.passes && lane.passes.applied && lane.passes.applied.sroa) || 0)
const ast_dce = Number((lane && lane.passes && lane.passes.applied && lane.passes.applied.ast_dce) || 0)
const inline_applied = Number((lane && lane.passes && lane.passes.applied && lane.passes.applied.inline) || 0)
const witnesses_recorded = Number((lane && lane.witnesses && lane.witnesses.recorded) || 0)
const witnesses_failed = Number((lane && lane.witnesses && lane.witnesses.failed) || 0)
const has_lut = /new Uint8Array\(\[/.test(js)
const has_switch = /switch\s*\(/.test(js)
const has_math_minmax = /Math\.(?:min|max)\(/.test(js)
const post_opt = sroa > 0 && ast_dce > 0 && witnesses_failed === 0

const rec = {
  seed: Number(seedStr),
  family,
  profile: prof,
  soa_vec,
  enum_repr,
  enum_null_or_sentinel,
  enum_int_tag,
  abi_flat,
  abi_registers,
  loop_opt,
  range_asserts,
  slice_iter_emitted,
  has_copy_within,
  has_index_of,
  post_opt,
  sroa,
  ast_dce,
  inline_applied,
  has_lut,
  has_switch,
  has_math_minmax,
  fat_str,
  witnesses_recorded,
  witnesses_failed,
  fallback_count: Number((lane && lane.fallback_count) || 0),
}
fs.writeFileSync(outJson, JSON.stringify(rec) + '\n', 'utf8')
NODE
}

# shrink_profile <oracle_mode> <ch> <seed_dir> <prof> <extra_args> <mir_inline> <rust_opt> <panic_mode> <str_prov> <use_opt_diff> <dev_extra> <dev_mir>
shrink_profile() {
	local oracle_mode=$1 ch=$2 seed_dir=$3 prof=$4 extra_args=$5 mir_inline=$6
	local rust_opt=$7 panic_mode=$8 str_prov=$9 use_opt_diff=${10} dev_extra=${11} dev_mir=${12}
	local out_rs="$seed_dir/shrunk.$prof.rs"
	local work="$seed_dir/.shrink-work-$prof"

	# Quote arguments safely for bash -c predicate templates.
	local q_run q_extra q_mir q_ropt q_panic q_prov q_dev_extra q_dev_mir
	printf -v q_run '%q' "$fuzz_dir/run.sh"
	printf -v q_extra '%q' "$extra_args"
	printf -v q_mir '%q' "$mir_inline"
	printf -v q_ropt '%q' "$rust_opt"
	printf -v q_panic '%q' "$panic_mode"
	printf -v q_prov '%q' "$str_prov"
	printf -v q_dev_extra '%q' "$dev_extra"
	printf -v q_dev_mir '%q' "$dev_mir"

	local verify_cmd="$q_run --_pred-oracle $oracle_mode $ch $q_extra $q_mir $q_ropt $q_panic $q_prov {file}"
	local summary=""
	if [ "$use_opt_diff" -eq 1 ]; then
		local fast_cmd="$q_run --_pred-opt-diff $q_dev_extra $q_dev_mir $q_extra $q_mir $q_ropt $q_panic $q_prov {file}"
		summary=$(node "$fuzz_dir/shrink.mjs" "$seed_dir/prog.rs" "$out_rs" \
			--fast-cmd "$fast_cmd" \
			--verify-cmd "$verify_cmd" \
			--budget "$SHRINK_BUDGET" \
			--work-dir "$work" \
			--quiet)
	else
		summary=$(node "$fuzz_dir/shrink.mjs" "$seed_dir/prog.rs" "$out_rs" \
			--cmd "$verify_cmd" \
			--budget "$SHRINK_BUDGET" \
			--work-dir "$work" \
			--quiet)
	fi

	if [ ! -f "$seed_dir/shrunk.rs" ] && [ -f "$out_rs" ]; then
		cp "$out_rs" "$seed_dir/shrunk.rs"
	fi
	printf '      [%s] %s\n' "$prof" "$summary"
}

# try_claim_shrink_slot <work_root> <family> <shrink_cap>
try_claim_shrink_slot() {
	local work_root=$1 family=$2 shrink_cap=$3
	if [ "$shrink_cap" = "unlimited" ]; then
		return 0
	fi
	if [ "$shrink_cap" -le 0 ] 2>/dev/null; then
		return 1
	fi
	local slot=1
	while [ "$slot" -le "$shrink_cap" ]; do
		if mkdir "$work_root/.shrinks/${family}.${slot}" 2>/dev/null; then
			return 0
		fi
		slot=$((slot + 1))
	done
	return 1
}

# run_seed_worker <work_root> <channel> <gen_mode> <profiles_csv> <base_args> <family_opt> <large_enums> <keep> <shrink_cap> <verify_passes> <flag_matrix> <force_opt_diff> <seed>
run_seed_worker() {
	local work_root=$1
	local ch=$2
	local gen_mode=$3
	local profiles_csv=$4
	local base_args=$5
	local family_opt=$6
	local large_enums=$7
	local keep=$8
	local shrink_cap=$9
	local verify_passes=${10}
	local flag_matrix=${11}
	local force_opt_diff=${12}
	local seed=${13}

	local dir="$work_root/$seed"
	local res_file="$work_root/.results/$seed.tsv"
	local oracle_mode="llvm"
	if [ "$gen_mode" = "std-ast" ]; then
		oracle_mode="native"
	fi

	rm -rf "$dir"
	mkdir -p "$dir"

	# 1. Generate source file
	local family="?"
	case "$gen_mode" in
	template)
		local gen_args=()
		if [ "$family_opt" != "-" ]; then
			gen_args+=(--family "$family_opt")
		fi
		if [ "$large_enums" -eq 1 ]; then
			gen_args+=(--include-large-enums)
		fi
		if ! node "$fuzz_dir/gen.mjs" "$seed" ${gen_args[@]+"${gen_args[@]}"} >"$dir/prog.rs" 2>"$dir/gen.err"; then
			printf '%s\t?\tREJECTED\tgenerator-error\n' "$seed" >"$res_file"
			printf '%6d  ?  GENERATOR ERROR (kept in %s)\n' "$seed" "$dir"
			return 0
		fi
		family=$(sed -n '1s/.*family \([a-j]\).*/\1/p' "$dir/prog.rs")
		: "${family:=?}"
		;;
	ast)
		family="ast"
		if ! node "$fuzz_dir/gen-ast.mjs" "$seed" --mode no_std >"$dir/prog.rs" 2>"$dir/gen.err"; then
			printf '%s\tast\tREJECTED\tgenerator-error\n' "$seed" >"$res_file"
			printf '%6d  ast  GENERATOR ERROR (kept in %s)\n' "$seed" "$dir"
			return 0
		fi
		;;
	std-ast)
		family="std-ast"
		if ! node "$fuzz_dir/gen-ast.mjs" "$seed" --mode std >"$dir/prog.rs" 2>"$dir/gen.err"; then
			printf '%s\tstd-ast\tREJECTED\tgenerator-error\n' "$seed" >"$res_file"
			printf '%6d  std-ast  GENERATOR ERROR (kept in %s)\n' "$seed" "$dir"
			return 0
		fi
		;;
	esac

	# 2. Resolve per-seed flag-matrix settings (or inherited env)
	local preset_label=""
	local seed_rust_opt="${JSC_RUST_OPT_LEVEL:-}"
	local seed_panic="${JSC_PANIC:-unwind}"
	local seed_str_prov="${JSC_STR_PROVENANCE:-auto}"
	local seed_override_args=""
	if [ "$flag_matrix" -eq 1 ]; then
		IFS='|' read -r preset_label seed_rust_opt seed_panic seed_str_prov seed_override_args <<<"$(flag_matrix_preset "$gen_mode" "$seed")"
	fi

	# 3. Compile & run oracle ONCE per seed
	local oracle_class
	if ! oracle_class=$(compile_and_run_oracle "$oracle_mode" "$ch" "$dir/prog.rs" "$dir"); then
		printf '%s\t%s\tREJECTED\t%s-compile-error\n' "$seed" "$family" "$oracle_mode" >"$res_file"
		printf '%6d  %-7s  COMPILE ERROR [%s] (kept in %s)\n' "$seed" "$family" "$oracle_mode" "$dir"
		return 0
	fi
	# Keep legacy llvm.out symlink/copy name when using llvm oracle for compatibility
	if [ "$oracle_mode" = "llvm" ]; then
		cp "$dir/oracle.out" "$dir/llvm.out"
	fi

	# 4. Run every selected JS profile
	local raw_profiles=()
	IFS=, read -r -a raw_profiles <<<"$profiles_csv"
	local profiles=()
	local p
	for p in ${raw_profiles[@]+"${raw_profiles[@]}"}; do
		[ -n "$p" ] && profiles+=("$p")
	done

	# Pick which profile records pass-trigger telemetry under --verify-passes (prefer release-speed).
	local telemetry_prof=""
	if [ "$verify_passes" -eq 1 ]; then
		if item_in_list "release-speed" "${profiles[@]}"; then
			telemetry_prof="release-speed"
		elif item_in_list "release-speed-mir-inline" "${profiles[@]}"; then
			telemetry_prof="release-speed-mir-inline"
		else
			telemetry_prof="${profiles[${#profiles[@]} - 1]}"
		fi
	fi

	local seed_status=AGREED
	local detail_notes=""
	local dev_agreed=0
	local dev_extra=""
	local dev_mir=""
	local first_mismatch_prof=""
	local first_mismatch_extra=""
	local first_mismatch_mir=""

	local prof
	for prof in "${profiles[@]}"; do
		local pdir="$dir/$prof"
		local extra_args=""
		extra_args=$(profile_extra_args "$prof" "$base_args" "$seed_override_args")
		local mir_inline=""
		mir_inline=$(profile_mir_inline "$prof")

		local emit_pass_logs=0
		if [ "$verify_passes" -eq 1 ] && [ "$prof" = "$telemetry_prof" ]; then
			emit_pass_logs=1
		fi

		local js_class
		if ! js_class=$(compile_and_run_js "$dir/prog.rs" "$pdir" "$extra_args" "$mir_inline" "$seed_rust_opt" "$seed_panic" "$seed_str_prov" "$emit_pass_logs"); then
			if [ "$seed_status" != "MISMATCH" ]; then
				seed_status=REJECTED
			fi
			detail_notes="${detail_notes:+$detail_notes,}$prof:compile-error"
			continue
		fi

		if [ "$emit_pass_logs" -eq 1 ]; then
			record_pass_telemetry "$pdir" "$work_root/.passes/$seed.json" "$seed" "$family" "$prof"
		fi

		if [ "$oracle_class" != "timeout" ] && [ "$js_class" != "timeout" ] && [ "$oracle_class" = "$js_class" ] && cmp -s "$dir/oracle.out" "$pdir/js.out"; then
			if [ "$prof" = "dev" ]; then
				dev_agreed=1
				dev_extra=$extra_args
				dev_mir=$mir_inline
			fi
			continue
		fi

		diff -u "$dir/oracle.out" "$pdir/js.out" >"$pdir/stdout.diff"
		seed_status=MISMATCH
		detail_notes="${detail_notes:+$detail_notes,}$prof:mismatch($oracle_mode=$oracle_class,js=$js_class)"
		if [ -z "$first_mismatch_prof" ]; then
			first_mismatch_prof=$prof
			first_mismatch_extra=$extra_args
			first_mismatch_mir=$mir_inline
		fi
	done

	local preset_tag="${preset_label:+ [$preset_label]}"

	case "$seed_status" in
	AGREED)
		local plural="s"
		if [ "${#profiles[@]}" -eq 1 ]; then
			plural=""
		fi
		printf '%s\t%s\tAGREED\t%s\n' "$seed" "$family" "$oracle_class" >"$res_file"
		printf '%6d  %-7s  agree (%s=%s, %d profile%s)%s\n' \
			"$seed" "$family" "$oracle_mode" "$oracle_class" "${#profiles[@]}" "$plural" "$preset_tag"
		if [ "$keep" -eq 0 ]; then
			rm -rf "$dir"
		fi
		;;
	REJECTED)
		printf '%s\t%s\tREJECTED\t%s\n' "$seed" "$family" "$detail_notes" >"$res_file"
		printf '%6d  %-7s  COMPILE ERROR (%s)%s — %s\n' "$seed" "$family" "$detail_notes" "$preset_tag" "$dir"
		;;
	MISMATCH)
		printf '%s\t%s\tMISMATCH\t%s\n' "$seed" "$family" "$detail_notes" >"$res_file"
		printf '%6d  %-7s  MISMATCH (%s)%s — %s\n' "$seed" "$family" "$detail_notes" "$preset_tag" "$dir"
		if [ -f "$dir/$first_mismatch_prof/stdout.diff" ]; then
			sed 's/^/      /' "$dir/$first_mismatch_prof/stdout.diff" | head -n 20
		fi
		if try_claim_shrink_slot "$work_root" "$family" "$shrink_cap"; then
			local use_opt_diff=0
			if [ "$first_mismatch_prof" != "dev" ]; then
				if [ "$dev_agreed" -eq 1 ]; then
					use_opt_diff=1
				elif [ "$force_opt_diff" -eq 1 ]; then
					dev_extra=$(profile_extra_args "dev" "$base_args" "$seed_override_args")
					dev_mir=$(profile_mir_inline "dev")
					use_opt_diff=1
				fi
			fi
			shrink_profile "$oracle_mode" "$ch" "$dir" "$first_mismatch_prof" \
				"$first_mismatch_extra" "$first_mismatch_mir" \
				"$seed_rust_opt" "$seed_panic" "$seed_str_prov" \
				"$use_opt_diff" "$dev_extra" "$dev_mir"
		elif [ "$shrink_cap" = "0" ]; then
			printf '      shrinking disabled (--no-shrink); repro kept in %s/prog.rs\n' "$dir"
		else
			printf '      skipping shrink (family %s cap=%s reached); repro kept in %s/prog.rs\n' \
				"$family" "$shrink_cap" "$dir"
		fi
		;;
	esac
}

# ---------------------------------------------------------------------------
# Internal entrypoints (parallel workers & shrink.mjs predicates)
# ---------------------------------------------------------------------------
case "${1:-}" in
--_worker)
	shift
	run_seed_worker "$@"
	exit 0
	;;
--_pred-oracle)
	shift
	pred_oracle "$@"
	exit $?
	;;
--_pred-opt-diff)
	shift
	pred_opt_diff "$@"
	exit $?
	;;
esac

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

count=""
first_seed=0
family_opt="-"
gen_mode="template"
verify_passes=0
flag_matrix=0
force_opt_diff=0
keep=0
lane=""
opt=""
profile=""
profiles_opt=""
all_profiles=0
mir_inline_flag=0
ci_smoke=0
fast_smoke=0
shrink_cap="unlimited"
shrink_cap_explicit=0
large_enums=0
jobs=1

if [ "$#" -gt 0 ] && [ "$1" -ge 1 ] 2>/dev/null; then
	count=$1
	shift
fi

while [ "$#" -gt 0 ]; do
	case "$1" in
	--seed)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --seed requires an integer" >&2
			exit 2
		fi
		first_seed=$2
		shift 2
		;;
	--family)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --family requires a family letter (a|b|c|d|e|f|g|h|i|j)" >&2
			exit 2
		fi
		case "$2" in
		a | b | c | d | e | f | g | h | i | j) family_opt=$2 ;;
		*)
			echo "run.sh: --family must be a..j, got: $2" >&2
			exit 2
			;;
		esac
		shift 2
		;;
	--ast)
		gen_mode="ast"
		shift
		;;
	--std-ast)
		gen_mode="std-ast"
		shift
		;;
	--verify-passes)
		verify_passes=1
		shift
		;;
	--flag-matrix)
		flag_matrix=1
		shift
		;;
	--shrink-opt-diff)
		force_opt_diff=1
		shift
		;;
	--keep)
		keep=1
		shift
		;;
	--include-large-enums)
		large_enums=1
		shift
		;;
	--lane)
		lane=${2:-}
		case "$lane" in
		baseline | jir) ;;
		*)
			echo "run.sh: --lane must be baseline or jir, got: $lane" >&2
			exit 2
			;;
		esac
		shift 2
		;;
	--opt)
		opt=${2:-}
		case "$opt" in
		off | report | on) ;;
		*)
			echo "run.sh: --opt must be off, report or on, got: $opt" >&2
			exit 2
			;;
		esac
		shift 2
		;;
	--profile)
		profile=$(normalize_profile "${2:-}")
		case "$profile" in
		dev | release-size | release-speed) ;;
		*)
			echo "run.sh: --profile must be dev, release-size, or release-speed (legacy alias: release-balanced), got: ${2:-}" >&2
			exit 2
			;;
		esac
		shift 2
		;;
	--profiles)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --profiles requires a comma-separated list" >&2
			exit 2
		fi
		profiles_opt=$2
		shift 2
		;;
	--all-profiles)
		all_profiles=1
		shift
		;;
	--mir-inline)
		mir_inline_flag=1
		shift
		;;
	--rust-opt-level)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --rust-opt-level requires a value (0|1|2|3|s|z)" >&2
			exit 2
		fi
		JSC_RUST_OPT_LEVEL=$2
		shift 2
		;;
	--engine)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --engine requires one of: node, bun, deno" >&2
			exit 2
		fi
		MIRES_JS_ENGINE=$2
		shift 2
		;;
	--timeout)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --timeout requires a non-negative integer (seconds)" >&2
			exit 2
		fi
		MIRES_RUN_TIMEOUT=$2
		shift 2
		;;
	--ci-smoke)
		ci_smoke=1
		shift
		;;
	--fast-smoke)
		fast_smoke=1
		shift
		;;
	--no-shrink)
		shrink_cap=0
		shrink_cap_explicit=1
		shift
		;;
	--max-shrinks-per-family)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: --max-shrinks-per-family requires a non-negative integer" >&2
			exit 2
		fi
		if ! [ "$2" -ge 0 ] 2>/dev/null; then
			echo "run.sh: --max-shrinks-per-family must be a non-negative integer, got: $2" >&2
			exit 2
		fi
		shrink_cap=$2
		shrink_cap_explicit=1
		shift 2
		;;
	-j | --jobs)
		if [ "$#" -lt 2 ]; then
			echo "run.sh: $1 requires an integer" >&2
			exit 2
		fi
		jobs=$2
		shift 2
		;;
	-j[0-9]*)
		jobs=${1#-j}
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	[0-9]*)
		if [ -z "$count" ] && [ "$1" -ge 1 ] 2>/dev/null; then
			count=$1
			shift
		else
			echo "run.sh: unexpected argument: $1" >&2
			usage >&2
			exit 2
		fi
		;;
	*)
		echo "run.sh: unknown option: $1" >&2
		usage >&2
		exit 2
		;;
	esac
done

if [ "$ci_smoke" -eq 1 ] && [ -z "$count" ]; then
	count=30
fi
if [ "$fast_smoke" -eq 1 ]; then
	if [ -z "$count" ]; then
		count=10
	fi
	if [ "$shrink_cap_explicit" -eq 0 ]; then
		shrink_cap=0
	fi
fi

if [ -z "$count" ] || ! [ "$count" -ge 1 ] 2>/dev/null; then
	usage >&2
	exit 2
fi

if ! [ "$first_seed" -ge 0 ] 2>/dev/null; then
	echo "run.sh: --seed must be a non-negative integer, got: $first_seed" >&2
	exit 2
fi

if ! [ "$jobs" -ge 1 ] 2>/dev/null; then
	echo "run.sh: --jobs must be a positive integer, got: $jobs" >&2
	exit 2
fi

case "${JSC_RUST_OPT_LEVEL:-}" in
"" | 0 | 1 | 2 | 3 | s | z) ;;
*)
	echo "run.sh: invalid JSC_RUST_OPT_LEVEL / --rust-opt-level: ${JSC_RUST_OPT_LEVEL}" >&2
	exit 2
	;;
esac
export JSC_RUST_OPT_LEVEL="${JSC_RUST_OPT_LEVEL:-}"

if ! [ "$MIRES_RUN_TIMEOUT" -ge 0 ] 2>/dev/null; then
	echo "run.sh: --timeout / MIRES_RUN_TIMEOUT must be a non-negative integer, got: $MIRES_RUN_TIMEOUT" >&2
	exit 2
fi
export MIRES_RUN_TIMEOUT

case "$MIRES_JS_ENGINE" in
node | bun | deno) ;;
*)
	echo "run.sh: --engine must be node, bun, or deno, got: $MIRES_JS_ENGINE" >&2
	exit 2
	;;
esac
if ! MIRES_JS_ENGINE_BIN=$(resolve_engine_bin "$MIRES_JS_ENGINE"); then
	echo "run.sh: JS engine '$MIRES_JS_ENGINE' not found in PATH" >&2
	exit 1
fi
export MIRES_JS_ENGINE MIRES_JS_ENGINE_BIN

# Compose base JS_EXTRA_ARGS (honoring caller's $JS_EXTRA_ARGS plus legacy --lane/--opt).
base_extra_args=${JS_EXTRA_ARGS:-}
if [ -n "$lane" ]; then
	base_extra_args="${base_extra_args:+$base_extra_args }js-lane=$lane"
fi
if [ -n "$opt" ]; then
	base_extra_args="${base_extra_args:+$base_extra_args }js-opt=$opt"
fi

# Resolve active profile list.
selected_profiles=()
if [ -n "$profiles_opt" ]; then
	raw_sel=()
	IFS=, read -r -a raw_sel <<<"$profiles_opt"
	for p in ${raw_sel[@]+"${raw_sel[@]}"}; do
		[ -z "$p" ] && continue
		p=$(normalize_profile "$p")
		case "$p" in
		dev | release-size | release-speed | release-speed-mir-inline)
			if ! item_in_list "$p" ${selected_profiles[@]+"${selected_profiles[@]}"}; then
				selected_profiles+=("$p")
			fi
			;;
		*)
			echo "run.sh: unknown profile in --profiles: $p" >&2
			exit 2
			;;
		esac
	done
	if [ "${#selected_profiles[@]}" -eq 0 ]; then
		echo "run.sh: --profiles must list at least one profile" >&2
		exit 2
	fi
elif [ "$all_profiles" -eq 1 ]; then
	selected_profiles=(dev release-size release-speed)
elif [ "$ci_smoke" -eq 1 ]; then
	selected_profiles=(dev release-size release-speed)
elif [ "$fast_smoke" -eq 1 ]; then
	selected_profiles=(dev release-speed)
elif [ -n "$profile" ]; then
	selected_profiles=("$profile")
elif [ "$mir_inline_flag" -eq 1 ]; then
	selected_profiles=()
elif [ "$gen_mode" = "std-ast" ] || [ "$verify_passes" -eq 1 ]; then
	selected_profiles=(dev release-size release-speed)
else
	selected_profiles=(default)
fi

if [ "$mir_inline_flag" -eq 1 ] && ! item_in_list "release-speed-mir-inline" ${selected_profiles[@]+"${selected_profiles[@]}"}; then
	selected_profiles+=(release-speed-mir-inline)
fi

profiles_csv=""
for p in "${selected_profiles[@]}"; do
	profiles_csv="${profiles_csv:+$profiles_csv,}$p"
done

# ---------------------------------------------------------------------------
# Setup: lock, backend check, sequential sysroot pre-build, wasm target check
# ---------------------------------------------------------------------------

# Hold integration-lock.sh once in the parent so sequential sysroot builds never
# race external scripts while parallel compile_core.sh workers run without contention.
# shellcheck source=../integration-lock.sh disable=SC1091
source "$script_dir/integration-lock.sh"
jsc_target_name=""
jsc_panic_mode=""
jsc_select_mode "$root" || exit 2

work_root="$root/build/fuzz"
mkdir -p "$work_root"
rm -rf "$work_root/.results" "$work_root/.shrinks" "$work_root/.passes"
mkdir -p "$work_root/.results" "$work_root/.shrinks" "$work_root/.passes"

channel=$(jsc_pinned_channel "$root")

case "$(uname -s)" in
Darwin) dylib="$root/target/release/librustc_codegen_mires.dylib" ;;
*) dylib="$root/target/release/librustc_codegen_mires.so" ;;
esac
if [ ! -f "$dylib" ]; then
	echo "run.sh: backend not built: $dylib (run scripts/build.sh)" >&2
	exit 1
fi

# Collect all (panic_mode, rust_opt, override_args) tuples that will run so every needed
# keyed sysroot is pre-built sequentially BEFORE spawning parallel workers.
last=$((first_seed + count - 1))
sysroot_combos=()
if [ "$flag_matrix" -eq 1 ]; then
	seed=$first_seed
	while [ "$seed" -le "$last" ]; do
		IFS='|' read -r _ fm_opt fm_panic _ fm_extra <<<"$(flag_matrix_preset "$gen_mode" "$seed")"
		combo="${fm_panic}|${fm_opt}|${fm_extra}"
		if ! item_in_list "$combo" ${sysroot_combos[@]+"${sysroot_combos[@]}"}; then
			sysroot_combos+=("$combo")
		fi
		seed=$((seed + 1))
	done
else
	sysroot_combos+=("${JSC_PANIC:-unwind}|${JSC_RUST_OPT_LEVEL:-}|")
fi

built_keys=()
for combo in "${sysroot_combos[@]}"; do
	IFS='|' read -r c_panic c_opt c_override <<<"$combo"
	JSC_PANIC="$c_panic" jsc_select_mode "$root" || exit 2
	for p in "${selected_profiles[@]}"; do
		extra_args=$(profile_extra_args "$p" "$base_extra_args" "$c_override")
		sysroot_args=$(JSC_PANIC="$c_panic" JS_EXTRA_ARGS="$extra_args" jsc_sysroot_args) || exit 1
		sysroot_key=$(JSC_PANIC="$c_panic" JSC_RUST_OPT_LEVEL="$c_opt" JS_EXTRA_ARGS="$extra_args" jsc_sysroot_key "$root" "$jsc_target_name" "$dylib") || exit 1
		sysroot=$(JSC_PANIC="$c_panic" JSC_RUST_OPT_LEVEL="$c_opt" JS_EXTRA_ARGS="$extra_args" jsc_sysroot_path "$root" "$jsc_target_name" "$dylib") || exit 1

		if ! item_in_list "$sysroot_key" ${built_keys[@]+"${built_keys[@]}"}; then
			if [ ! -d "$sysroot/lib/rustlib/$jsc_target_name/lib" ]; then
				echo "==> building keyed sysroot for '$p' (panic=$c_panic opt=${c_opt:-default} args='${sysroot_args:-<default>}', key=${sysroot_key:0:12})"
				if ! SKIP_BUILD=1 JSC_PANIC="$c_panic" JSC_RUST_OPT_LEVEL="$c_opt" JS_EXTRA_ARGS="$extra_args" \
					"$script_dir/build_sysroot.sh" \
					>"$work_root/build_sysroot.$sysroot_key.log" 2>&1; then
					echo "run.sh: could not build sysroot for '$p' (panic=$c_panic opt=${c_opt:-default})" >&2
					echo "run.sh: see $work_root/build_sysroot.$sysroot_key.log" >&2
					exit 1
				fi
			fi
			if [ ! -d "$sysroot/lib/rustlib/$jsc_target_name/lib" ]; then
				echo "run.sh: no sysroot at $sysroot" >&2
				exit 1
			fi
			built_keys+=("$sysroot_key")
		fi
		echo "==> profile '$p' (panic=$c_panic opt=${c_opt:-default}): args='${extra_args:-<default>}' mir_inline=$(profile_mir_inline "$p") sysroot=${sysroot_key:0:12}"
	done
done

if [ "$gen_mode" != "std-ast" ]; then
	if ! rustup "+$channel" target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
		echo "==> installing the wasm32-unknown-unknown target for $channel"
		if ! rustup "+$channel" target add wasm32-unknown-unknown >/dev/null 2>&1; then
			echo "run.sh: could not install the wasm32-unknown-unknown target" >&2
			exit 1
		fi
	fi
fi

oracle_label="llvm-wasm32"
[ "$gen_mode" = "std-ast" ] && oracle_label="native-rustc"
echo "==> fuzzing seeds $first_seed..$last ($count seeds), mode=$gen_mode, oracle=$oracle_label, profiles=[$profiles_csv], engine=$MIRES_JS_ENGINE, timeout=${MIRES_RUN_TIMEOUT}s, verify_passes=$verify_passes, flag_matrix=$flag_matrix, jobs=$jobs, witness=$RCGJS_WITNESS_CHECK, shrink_cap=$shrink_cap"

# ---------------------------------------------------------------------------
# Run seeds (sequential or parallel via xargs -P)
# ---------------------------------------------------------------------------

start_ts=$(date +%s)

if [ "$jobs" -le 1 ]; then
	seed=$first_seed
	while [ "$seed" -le "$last" ]; do
		run_seed_worker "$work_root" "$channel" "$gen_mode" "$profiles_csv" "$base_extra_args" \
			"$family_opt" "$large_enums" "$keep" "$shrink_cap" "$verify_passes" "$flag_matrix" "$force_opt_diff" "$seed"
		seed=$((seed + 1))
	done
else
	seeds=()
	seed=$first_seed
	while [ "$seed" -le "$last" ]; do
		seeds+=("$seed")
		seed=$((seed + 1))
	done
	printf '%s\0' "${seeds[@]}" |
		xargs -0 -P "$jobs" -n 1 \
			"$fuzz_dir/run.sh" --_worker \
			"$work_root" "$channel" "$gen_mode" "$profiles_csv" "$base_extra_args" \
			"$family_opt" "$large_enums" "$keep" "$shrink_cap" "$verify_passes" "$flag_matrix" "$force_opt_diff"
fi

# ---------------------------------------------------------------------------
# Aggregate, pass-trigger verification, and report
# ---------------------------------------------------------------------------

elapsed=$(($(date +%s) - start_ts))
agreed=0
mismatched=0
rejected=0
mismatch_seeds=""
reject_seeds=""

seed=$first_seed
while [ "$seed" -le "$last" ]; do
	rfile="$work_root/.results/$seed.tsv"
	if [ ! -f "$rfile" ]; then
		rejected=$((rejected + 1))
		reject_seeds="$reject_seeds $seed"
	else
		IFS=$'\t' read -r _ _ r_status _ <"$rfile"
		case "$r_status" in
		AGREED) agreed=$((agreed + 1)) ;;
		MISMATCH)
			mismatched=$((mismatched + 1))
			mismatch_seeds="$mismatch_seeds $seed"
			;;
		*)
			rejected=$((rejected + 1))
			reject_seeds="$reject_seeds $seed"
			;;
		esac
	fi
	seed=$((seed + 1))
done

pass_verify_rc=0
if [ "$verify_passes" -eq 1 ]; then
	echo
	echo "--- Pass-Trigger Verification ---"
	if ! node - "$work_root/.passes" "$family_opt" "$gen_mode" <<'NODE'
const fs = require('node:fs')
const path = require('node:path')
const [passDir, familyOpt, genMode] = process.argv.slice(2)
const files = fs.existsSync(passDir) ? fs.readdirSync(passDir).filter((f) => f.endsWith('.json')) : []
const rows = files.map((f) => JSON.parse(fs.readFileSync(path.join(passDir, f), 'utf8')))
const total = rows.length

if (total === 0) {
  console.error('PASS VERIFY FAILED: no pass-telemetry files were collected')
  process.exit(1)
}

const count = (pred) => rows.filter(pred).length
const stats = {
  soa_vec: count((r) => r.soa_vec),
  enum_repr: count((r) => r.enum_repr),
  abi_flat: count((r) => r.abi_flat),
  abi_registers: count((r) => r.abi_registers > 0),
  loop_opt: count((r) => r.loop_opt),
  post_opt: count((r) => r.post_opt),
  fat_str: count((r) => r.fat_str),
  copyWithin: count((r) => r.has_copy_within),
  indexOf: count((r) => r.has_index_of),
  ascii_lut: count((r) => r.has_lut),
  switch_stmt: count((r) => r.has_switch),
  math_minmax: count((r) => r.has_math_minmax),
  witnesses_failed: rows.reduce((a, r) => a + r.witnesses_failed, 0),
}

for (const [k, v] of Object.entries(stats)) {
  if (k === 'witnesses_failed') {
    console.log(`  ${k.padEnd(18)} ${v}`)
  } else {
    console.log(`  ${k.padEnd(18)} ${v}/${total} seeds`)
  }
}

const required = ['soa_vec', 'enum_repr', 'abi_flat', 'loop_opt', 'post_opt']
if (familyOpt === 'j') {
  required.push('fat_str', 'abi_registers', 'copyWithin', 'indexOf', 'ascii_lut', 'switch_stmt', 'math_minmax')
}
const missing = required.filter((k) => stats[k] === 0)
if (stats.witnesses_failed > 0) {
  console.error(`PASS VERIFY FAILED: ${stats.witnesses_failed} optimizer witness failure(s)`)
  process.exit(1)
}
if (missing.length > 0) {
  console.error(`PASS VERIFY FAILED: required passes did not fire on any seed: ${missing.join(', ')}`)
  process.exit(1)
}
console.log(`PASS VERIFY OK: all required passes [${required.join(', ')}] fired!`)
NODE
	then
		pass_verify_rc=1
	fi
fi

rm -rf "$work_root/.results" "$work_root/.shrinks" "$work_root/.passes"

echo
echo "================================================================"
printf 'seeds %d..%d (%ds, mode=%s, oracle=%s): %d agreed, %d mismatched, %d rejected\n' \
	"$first_seed" "$last" "$elapsed" "$gen_mode" "$oracle_label" "$agreed" "$mismatched" "$rejected"
[ -n "$mismatch_seeds" ] && echo "mismatched seeds:$mismatch_seeds"
[ -n "$reject_seeds" ] && echo "rejected seeds:$reject_seeds"
[ "$pass_verify_rc" -ne 0 ] && echo "pass verification: FAILED"
echo "================================================================"

[ "$mismatched" -eq 0 ] && [ "$rejected" -eq 0 ] && [ "$pass_verify_rc" -eq 0 ]
