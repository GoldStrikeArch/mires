#!/usr/bin/env bash
# Run with MIRES_PANIC=unwind and MIRES_PANIC=abort. Both modes must
# preserve the thrown host value. Only unwind runs cleanup on that path,
# and it must reject calls where rustc omitted required cleanup edges.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
panic=${MIRES_PANIC:-unwind}
case "$panic" in
unwind | abort) ;;
*)
	echo "unwind-mode-test.sh: invalid MIRES_PANIC: $panic (expected unwind or abort)" >&2
	exit 2
	;;
esac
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
		printf '%s\n' '`sysroot_named::host_note` is a foreign import with the "C" ABI, which cannot unwind' "$fix"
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

# Runs the compiled ESM fixture $1 in node; uses scripts/unwind-mode-check.mjs for 290..299 and
# handles 310..317 locally so this script stays self-contained for the qualification fixtures.
run_fixture_check() {
	local program=$1 name=$2 panic_mode=${3:-unwind}
	case "$name" in
	310_* | 311_* | 312_* | 313_*)
		node --input-type=module - "$program" "$name" "$panic_mode" <<'EOF'
import { pathToFileURL } from 'node:url'

const [program, name, panicMode = 'unwind'] = process.argv.slice(2)
const fixtures = {
  '310_transitive_extern_c_import_rejected': { exports: ['audit_entry'], throwNote: -1 },
  '311_transitive_c_rust_c_rejected': { exports: ['guarded_c_rust_c'], throwNote: -1 },
  '312_transitive_c_fn_ptr_and_drop_rejected': { exports: ['guarded_c_fn_ptr', 'guarded_c_drop'], throwNote: -1 },
  '313_transitive_c_pure_cycle_accepted': { exports: ['guarded_pure_cycle'], throwNote: 9 },
}
const spec = fixtures[name]
if (!spec) throw new Error(`unknown fixture ${name}`)
const marker = new Error('unwind-mode host marker')
let notes = []
globalThis.__test_host_note = (value) => {
  const n = Number(value)
  notes.push(n)
  if (n === -1 || (spec.throwNote === 9 && n === 9)) throw marker
}
globalThis.__test_host_throw = (throwing) => {
  if (throwing) {
    notes.push(-1)
    throw marker
  }
  notes.push(2)
}
const mod = await import(pathToFileURL(program).href)
const rows = []
for (const fn of spec.exports) {
  for (const throwing of [false, true]) {
    notes = []
    let returned
    let caught
    try {
      returned = mod[fn](throwing)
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
		node --input-type=module - "$program" "$name" "$panic_mode" <<'EOF'
import { pathToFileURL } from 'node:url'

const [program, name, panicMode = 'unwind'] = process.argv.slice(2)
const notes = []
const marker = name.startsWith('316_') ? 'boom-indirect' : 'boom'
const hostNote = (value) => {
  const n = Number(value)
  notes.push(n)
  if (n === -1) throw marker
}
globalThis.host_note = hostNote
globalThis.__test_host_note = hostNote
const mod = await import(pathToFileURL(program).href)

let passed = false
let detail = {}
if (name.startsWith('314_')) {
  const got = mod.bench_enum_state(4096)
  passed = got === 71197732
  detail = { got, expected: 71197732 }
} else if (name.startsWith('315_') || name.startsWith('316_')) {
  const fn = name.startsWith('315_') ? 'run_unwind_observer' : 'run_indirect_observer'
  let caught = null
  try {
    mod[fn](true)
  } catch (error) {
    caught = error
  }
  const expected = panicMode === 'abort' ? [-1] : [-1, 99, 77]
  passed = caught === marker && JSON.stringify(notes) === JSON.stringify(expected)
  detail = { caught, expectedMarker: marker, notes, expected }
} else if (name.startsWith('317_')) {
  const idRes = mod.test_ptr_identity()
  const aliasRes = mod.test_shared_alias()
  passed = idRes === 7 && aliasRes === 42
  detail = { idRes, aliasRes }
}
console.log(JSON.stringify({ program, fixture: name, passed, ...detail }))
if (!passed) process.exitCode = 1
EOF
		;;
	*)
		node "$script_dir/unwind-mode-check.mjs" "$program" "$name" "$panic_mode"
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
mires_link="${MIRES_LINK_BIN:-$root/target/release/mires-link}"
"$mires_link" --emit-runtime --module --full --source "$root/runtime/shim.js" "$work/shim.mjs"
cat >"$work/test-shim.mjs" <<'EOF'
export * from './shim.mjs'
export function host_note(v) { return globalThis.__test_host_note(v) }
export function host_throw(v) { return globalThis.__test_host_throw(v) }
EOF
echo "unwind mode tests ($panic): retained output at $work"
failures=0
for setting in defaults inline-z; do
	if [ "$setting" = inline-z ]; then
		export MIRES_RUST_MIR_INLINE=on MIRES_RUST_OPT_LEVEL=z
	else
		unset MIRES_RUST_MIR_INLINE MIRES_RUST_OPT_LEVEL
	fi
	"$root/target/release/cargo-mires" sysroot \
		--profile dev \
		--panic "$panic" \
		--panic-fmt "${MIRES_PANIC_FMT:-full}" \
		--mires-root "$root" >"$work/sysroot-$setting.log" 2>&1
	for mode in off on; do
		# `UNWIND_MODE_LINK_ARGS` adds link-only options (e.g. `js-ecma-target=2018`) to every build.
		export JS_EXTRA_ARGS="js-profile=release-speed js-opt=$mode js-shim-module=./test-shim.mjs${UNWIND_MODE_LINK_ARGS:+ $UNWIND_MODE_LINK_ARGS}"
		for source in "$root"/examples/unwind-tests/*.rs; do
			name=$(basename -- "$source" .rs)
			tag="$panic/$setting/$mode $name"
			program="$work/$name-$setting-$mode.mjs"
			externs=()
			compiled=1
			read -r dep_source dep_crate dep_name <<<"$(dependency "$name")" || true
			if [ -n "${dep_source:-}" ]; then
				dep_dir="$work/deps-$name-$setting-$mode"
				mkdir -p "$dep_dir"
				"$script_dir/compile_core.sh" \
					"$root/examples/unwind-tests/deps/$dep_source" "$dep_dir/lib$dep_crate.rlib" \
					--crate-type rlib --crate-name "$dep_crate" >"$program.dep.log" 2>&1 || {
					echo "$tag: FAILED to compile its dependency; see $program.dep.log" >&2
					failures=$((failures + 1))
					continue
				}
				externs=(--extern "$dep_name=$dep_dir/lib$dep_crate.rlib")
			fi
			"$script_dir/compile_core.sh" "$source" "$program" \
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
			if run_fixture_check "$program" "$name" "$panic" \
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
