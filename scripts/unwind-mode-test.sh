#!/usr/bin/env bash
# The unwind build mode's own fixtures (examples/unwind-tests/), in the mode JSC_PANIC selects:
# run it once unset (`unwind` default) and once with `JSC_PANIC=abort`. Each fixture compiles on the JIR lane under
# js-profile=release-balanced in optimizer modes off and on, in two settings (rustc's defaults, and
# JSC_RUST_MIR_INLINE=on JSC_RUST_OPT_LEVEL=z), then runs normally and with the host throwing
# (scripts/unwind-mode-check.mjs): the guard must drop and the thrown value must leave unchanged.
#
#   290  a foreign import declared extern "C".
#   291  the same import declared extern "C-unwind": both modes keep the drop.
#   292  an exported `extern "C" fn` holding a guard, whose cleanup path ends in
#        UnwindTerminate(Abi) under -Cpanic=unwind: both modes keep the drop.
#   293  a Rust-defined `extern "C" fn` called from a guard-holding Rust frame.
#   294  the same `extern "C" fn` marked #[inline(always)], which rustc inlines in the second
#        setting, leaving its UnwindTerminate(Abi) edge in the caller.
#   295  an `extern "C" fn` reached through an `extern "C" fn` pointer and as a `dyn` method.
#   296  a foreign import declared extern "cdecl".
#   297  an extern "C" import called only through a function pointer.
#   298  an extern "C" import declared in a dependency compiled as `--crate-name compiler_builtins`.
#   299  a dependency's non-generic `extern "C" fn`.
#   310  Audit F02: an `extern "C" fn` calling an `extern "C"` import across a live guard.
#   311  2-hop `extern "C" fn` -> `extern "Rust" fn` -> `extern "C"` import across a live guard.
#   312  `extern "C" fn` calling an `extern "C" fn` pointer or dropping a local whose `Drop`
#        calls an `extern "C"` import.
#   313  positive control: mutually recursive pure `extern "C"` cycle (`even`/`odd`), accepted in
#        both modes and followed by an `extern "C-unwind"` throw verifying `[9, 1]`.
#
# 290, 293-299, and 310-312 lose a destructor on a host exception if they build in unwind mode, so
# there each must be refused, with messages that contain every fragment `refusal` lists (each names
# the fix, extern "C-unwind"), and nothing may be linked. In abort mode every fixture compiles
# cleanly (no unwind_check refusal), passes normal-path drops, and propagates the host exception
# marker untouched without landing-pad drops (`js-cleanup` is a compatibility no-op). 313 compiles
# and passes in both modes. A fixture that `dependency` names is compiled against that crate, built
# from examples/unwind-tests/deps/ first.
#
# Every result is retained. SKIP_BUILD=1 reuses the backend.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
# shellcheck source=sysroot-cache.sh
source "$script_dir/sysroot-cache.sh"
panic=$(jsc_panic) || exit 2
if [ "${SKIP_BUILD:-0}" != 1 ]; then "$script_dir/build.sh" >/dev/null; fi

# The fragments the unwind-mode refusal of fixture $1 must contain in setting $2, one per line;
# nothing for a fixture unwind mode builds.
refusal() {
	local fix='Declare it `extern "C-unwind"`'
	case "$1" in
	290_extern_c_import_rejected)
		printf '%s\n' 'is a foreign import with the "C" ABI, which cannot unwind' "$fix"
		;;
	293_extern_c_fn_called_from_rust | 299_extern_c_fn_of_dependency)
		local path=middle
		[ "$1" = 299_extern_c_fn_of_dependency ] && path=unwind_dep::middle
		printf '%s\n' "\`$path\` has the \"C\" ABI, which cannot unwind" "$fix"
		;;
	294_extern_c_fn_inlined)
		printf '%s\n' '`middle` has the "C" ABI, which cannot unwind' "$fix"
		if [ "$2" = inline-z ]; then printf '%s\n' 'rustc inlined it here'; fi
		;;
	295_extern_c_fn_pointer_and_dyn)
		printf '%s\n' 'this call goes through a `extern "C" fn(bool)`, whose "C" ABI cannot unwind' \
			'Use an `extern "C-unwind"` function pointer type' \
			'this call of the `dyn` method `Act::act` has the "C" ABI, which cannot unwind' \
			'Declare the method `extern "C-unwind"`'
		;;
	296_cdecl_import_rejected)
		printf '%s\n' 'is a foreign import with the "cdecl" ABI, which cannot unwind' "$fix"
		;;
	297_extern_c_import_through_pointer)
		printf '%s\n' 'this call goes through a `unsafe extern "C" fn(f64)`, whose "C" ABI cannot unwind' \
			'Use an `extern "C-unwind"` function pointer type'
		;;
	298_import_from_sysroot_named_crate)
		printf '%s\n' '`compiler_builtins::host_note` is a foreign import with the "C" ABI, which cannot unwind' "$fix"
		;;
	310_transitive_extern_c_import_rejected)
		printf '%s\n' '`bridge` has the "C" ABI, which cannot unwind' "$fix"
		;;
	311_transitive_c_rust_c_rejected)
		printf '%s\n' '`bridge` has the "C" ABI, which cannot unwind' "$fix"
		;;
	312_transitive_c_fn_ptr_and_drop_rejected)
		printf '%s\n' '`bridge_fn_ptr` has the "C" ABI, which cannot unwind' \
			'`bridge_drop` has the "C" ABI, which cannot unwind' \
			"$fix"
		;;
	esac
}

# Runs the compiled fixture $1 in node; uses scripts/unwind-mode-check.mjs for 290..299 and
# handles 310..313 locally so this script stays self-contained for the qualification fixtures.
run_fixture_check() {
	local program=$1 shim=$2 name=$3 panic_mode=${4:-unwind}
	case "$name" in
	310_* | 311_* | 312_* | 313_*)
		node --input-type=module - "$program" "$shim" "$name" "$panic_mode" <<'EOF'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'

const [program, shim, name, panicMode = 'unwind'] = process.argv.slice(2)
const fixtures = {
  '310_transitive_extern_c_import_rejected': { exports: ['audit_entry'], throwNote: -1 },
  '311_transitive_c_rust_c_rejected': { exports: ['guarded_c_rust_c'], throwNote: -1 },
  '312_transitive_c_fn_ptr_and_drop_rejected': { exports: ['guarded_c_fn_ptr', 'guarded_c_drop'], throwNote: -1 },
  '313_transitive_c_pure_cycle_accepted': { exports: ['guarded_pure_cycle'], throwNote: 9 },
}
const spec = fixtures[name]
if (!spec) throw new Error(`unknown fixture ${name}`)
const context = vm.createContext({ TextDecoder, TextEncoder })
vm.runInContext(readFileSync(shim, 'utf8'), context)
const marker = new Error('unwind-mode host marker')
let notes
context.__rt.host_note = (value) => {
  const n = Number(value)
  notes.push(n)
  if (n === -1 || (spec.throwNote === 9 && n === 9)) throw marker
}
context.__rt.host_throw = (throwing) => {
  if (throwing) {
    notes.push(-1)
    throw marker
  }
  notes.push(2)
}
vm.runInContext(readFileSync(program, 'utf8'), context)
const rows = []
for (const fn of spec.exports) {
  for (const throwing of [false, true]) {
    notes = []
    let returned
    let caught
    try {
      returned = context[fn](throwing)
    } catch (error) {
      caught = error
    }
    const expected = throwing
      ? (panicMode === 'abort' ? [spec.throwNote] : [spec.throwNote, 1])
      : [2, 1]
    const passed = JSON.stringify(notes) === JSON.stringify(expected)
      && (throwing ? caught === marker && returned === undefined : caught === undefined && returned === 3)
    rows.push({
      export: fn,
      row: throwing ? 'host-throw' : 'normal',
      passed,
      notes,
      expected,
      returned: returned ?? null,
      thrownIsMarker: caught === marker,
      thrown: caught === undefined || caught === marker ? null : String(caught),
    })
  }
}
const report = { program, fixture: name, passed: rows.every((row) => row.passed), rows }
console.log(JSON.stringify(report))
if (!report.passed) process.exitCode = 1
EOF
		;;
	314_* | 315_* | 316_* | 317_*)
		node - "$program" "$shim" "$name" "$panic_mode" <<'EOF'
const { readFileSync } = require('node:fs')
const vm = require('node:vm')

const [program, shim, name, panicMode = 'unwind'] = process.argv.slice(2)
const context = vm.createContext({ TextDecoder, TextEncoder })
vm.runInContext(readFileSync(shim, 'utf8'), context)
const notes = []
const marker = name.startsWith('316_') ? 'boom-indirect' : 'boom'
const hostNote = (value) => {
  const n = Number(value)
  notes.push(n)
  if (n === -1) throw marker
}
context.host_note = hostNote
context.__rt.host_note = hostNote
vm.runInContext(readFileSync(program, 'utf8'), context)

let passed = false
let detail = {}
if (name.startsWith('314_')) {
  const got = context.bench_enum_state(4096)
  passed = got === 71197732
  detail = { got, expected: 71197732 }
} else if (name.startsWith('315_') || name.startsWith('316_')) {
  const fn = name.startsWith('315_') ? 'run_unwind_observer' : 'run_indirect_observer'
  let caught = null
  try {
    context[fn](true)
  } catch (error) {
    caught = error
  }
  const expected = panicMode === 'abort' ? [-1] : [-1, 99, 77]
  passed = caught === marker && JSON.stringify(notes) === JSON.stringify(expected)
  detail = { caught, expectedMarker: marker, notes, expected }
} else if (name.startsWith('317_')) {
  const idRes = context.test_ptr_identity()
  const aliasRes = context.test_shared_alias()
  passed = idRes === 7 && aliasRes === 42
  detail = { idRes, aliasRes }
}
console.log(JSON.stringify({ program, fixture: name, passed, ...detail }))
if (!passed) process.exitCode = 1
EOF
		;;
	*)
		node "$script_dir/unwind-mode-check.mjs" "$program" "$shim" "$name" "$panic_mode"
		;;
	esac
}

# The dependency fixture $1 is compiled against: <source in deps/> <crate name> <extern name>.
dependency() {
	case "$1" in
	298_import_from_sysroot_named_crate) echo "298_dep.rs compiler_builtins sysroot_named" ;;
	299_extern_c_fn_of_dependency) echo "299_dep.rs unwind_dep unwind_dep" ;;
	esac
}

mkdir -p "$root/build"
work=$(mktemp -d "$root/build/unwind-mode.XXXXXX")
echo "unwind mode tests ($panic): retained output at $work"
failures=0
for setting in defaults inline-z; do
	if [ "$setting" = inline-z ]; then
		export JSC_RUST_MIR_INLINE=on JSC_RUST_OPT_LEVEL=z
	else
		unset JSC_RUST_MIR_INLINE JSC_RUST_OPT_LEVEL
	fi
	for mode in off on; do
		# `UNWIND_MODE_LINK_ARGS` adds link-only options (`js-str=bytes`) to every build.
		export JS_EXTRA_ARGS="js-profile=release-balanced js-opt=$mode${UNWIND_MODE_LINK_ARGS:+ $UNWIND_MODE_LINK_ARGS}"
		SKIP_BUILD=1 "$script_dir/build_sysroot.sh" >"$work/sysroot-$setting-$mode.log" 2>&1
		for source in "$root"/examples/unwind-tests/*.rs; do
			name=$(basename -- "$source" .rs)
			tag="$panic/$setting/$mode $name"
			program="$work/$name-$setting-$mode.js"
			externs=()
			compiled=1
			read -r dep_source dep_crate dep_name <<<"$(dependency "$name")" || true
			if [ -n "${dep_source:-}" ]; then
				dep_dir="$work/deps-$name-$setting-$mode"
				mkdir -p "$dep_dir"
				JS_EXTRA_ARGS="$JS_EXTRA_ARGS js-lane=jir" "$script_dir/compile_core.sh" \
					"$root/examples/unwind-tests/deps/$dep_source" "$dep_dir/lib$dep_crate.rlib" \
					--crate-type rlib --crate-name "$dep_crate" >"$program.dep.log" 2>&1 || {
					echo "$tag: FAILED to compile its dependency; see $program.dep.log" >&2
					failures=$((failures + 1))
					continue
				}
				externs=(--extern "$dep_name=$dep_dir/lib$dep_crate.rlib")
			fi
			JS_EXTRA_ARGS="$JS_EXTRA_ARGS js-lane=jir" "$script_dir/compile_core.sh" "$source" "$program" \
				${externs[@]+"${externs[@]}"} >"$program.compile.log" 2>&1 || compiled=0
			expected=$(refusal "$name" "$setting")
			if [ "$panic" = unwind ] && [ -n "$expected" ]; then
				missing=""
				while IFS= read -r fragment; do
					grep -qF -- "$fragment" "$program.compile.log" || missing="$missing [$fragment]"
				done <<<"$expected"
				if [ "$compiled" = 0 ] && [ ! -e "$program" ] && [ -z "$missing" ]; then
					echo "$tag: refused as expected"
				else
					echo "$tag: FAILED, expected the refusal naming extern \"C-unwind\"${missing:+ (missing:$missing)}; see $program.compile.log" >&2
					failures=$((failures + 1))
				fi
				continue
			fi
			if [ "$compiled" = 0 ]; then
				echo "$tag: FAILED to compile; see $program.compile.log" >&2
				failures=$((failures + 1))
				continue
			fi
			if run_fixture_check "$program" "$root/runtime/shim.js" "$name" "$panic" \
				>"$program.result.json" 2>"$program.result.log"; then
				echo "$tag: normal and host-throw rows passed"
			else
				echo "$tag: FAILED; see $program.result.json" >&2
				failures=$((failures + 1))
			fi
		done
	done
done
test "$failures" = 0
