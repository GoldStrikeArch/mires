#!/usr/bin/env bash
#
# Cross-profile metamorphic test oracle for `examples/core-tests/`.
#
# Compiles and executes `examples/core-tests/` fixtures across all mires
# compiler profiles AND against the LLVM `wasm32-unknown-unknown` oracle,
# asserting that every profile agrees byte-for-byte on stdout and exit class
# (normal exit vs. abort) and matches each fixture's `.expected` golden file.
#
# Usage:
#   scripts/metamorphic-test.sh [--fast | --full] [--ablate] [--emi] [--thin-lto] [--shipped]
#                               [--seed <N>] [--profiles <csv>] [-j <N>]
#                               [--engine <node|bun|deno>] [--timeout <secs>]
#                               [--rust-opt-level <0|1|2|3|s|z>]
#                               [--skip-build] [--keep] [<fixture>...]
#
# Options:
#   --fast                         Run curated high-signal fixtures across all profiles (default when no fixtures given)
#   --full                         Run every fixture in examples/core-tests/ across all profiles
#   --ablate                       Run pass-ablation & mode-equivalence oracle (via scripts/metamorphic-emi.mjs)
#   --emi                          Run source-level EMI perturbation oracle (via scripts/metamorphic-emi.mjs)
#   --thin-lto                     Run ThinLTO partitioned vs whole-program parity oracle (via scripts/metamorphic-emi.mjs)
#   --shipped                      Run shipped no-witness (fast_dev/release-fast) vs witness parity oracle (via scripts/metamorphic-emi.mjs)
#   --seed <N>                     Deterministic PRNG seed for --ablate / --emi
#   --profiles <csv>               Comma-separated profiles to check (default: all 5)
#                                  Valid: dev,release-size,release-speed,
#                                         release-speed-mir-inline,llvm-wasm32
#                                         (legacy alias: release-balanced -> release-speed)
#   --engine <node|bun|deno>       JS engine for executing Mires bundles (default: node)
#   --timeout <secs>               Per-execution timeout in seconds (default: 30, 0 disables)
#   --rust-opt-level <0|1|2|3|s|z> Pass MIRES_RUST_OPT_LEVEL to compile_core.sh
#   -j, --jobs <N>                 Run up to N fixture workers in parallel (default: 1)
#   --skip-build                   Reuse existing target/release compiler binaries
#   --keep                         Keep compiled .js/.wasm artifacts even for passing fixtures
#   -h, --help                     Show this help text
#   <fixture>...                   One or more fixture names, file names, or paths

set -uo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)

# Always replay optimizer proof witnesses during metamorphic checks.
: "${MIRES_WITNESS_CHECK:=1}"
export MIRES_WITNESS_CHECK
MIRES_RUN_TIMEOUT=${MIRES_RUN_TIMEOUT:-30}
MIRES_JS_ENGINE=${MIRES_JS_ENGINE:-node}

ALL_PROFILES=(
	dev
	release-size
	release-speed
	release-speed-mir-inline
	llvm-wasm32
)

# Curated high-signal subset for PR CI (`--fast`), covering every major language
# feature, runtime subsystem, and optimizer pass.
FAST_FIXTURES=(
	01_option
	02_result
	04_iter_range
	05_slice_index
	06_num
	07_mem
	08_dyn
	09_closure
	10_panic
	11_fmt
	12_slice_iter
	13_sort
	14_str
	15_ptr
	19_float_fmt
	20_alloc_box
	21_vec
	22_string
	23_format
	24_enum_repr
	26_async
	29_rc
	30_hashmap
	37_native_vec
	38_native_string
	52_sroa
	60_virtual_struct_merge
	65_flat_abi_spill
	77_pea_merge_materialize
	81_bounds_range
	97_slice_lanes
	98_product_lanes
	101_btree_map_nodes
	105_slice_iterator_cursor
	117_overflow_arith
	214_copy_writes_through_borrows
	260_static_cycles
	271_bigint_shift_rotate
	310_i64_pair_arith
	320_r3_loops_bounds
	330_r3_inline_cells
	364_multi_wrapping_niche_transmute
	366_byte_views_wider_scalars
	402_byte_views_analysis_soundness
	413_bstr_chars_bytes_cursor
	419_native_vec_typed_array
	421_safe_rust_regressions
	422_seam2_btreemap_maybe_uninit_zst_box
	423_binary_heap_pop_and_field_copy
	424_seam4_box_dyn_dealloc_const_vec
	426_union_clone_map_windows_arc_zst
	430_track_caller_explicit_abi
	431_dyn_trait_upcast
	432_ptr_from_raw_parts_and_rc_unsized
	433_str_tail_dst
	434_const_decoding_completeness
	440_ipv6_pod_transmute
	441_slice_rotate_vecdeque
	442_nested_array_raw_eq
	443_scalar_memrchr_rsplit
	444_linked_list_box_transmute
	445_nonzero_niche_and_prefix_casts
	455_vtable_const_metadata
	456_manually_drop_zst_unsize
	457_slice_rotate_windowed_offset
	458_byte_struct_heap_clone_from_drop
	459_string_retain_utf8
	465_pod_homogeneous_byte_views
	466_pod_mixed_byte_ptr_view
	467_option_as_slice_and_field_offset
	468_window_ptr_add_large_rotate
	469_empty_chunk_slice_vec
	470_fat_ptr_pair_transmute
	471_array_each_ref_and_ptr_expose_u64
	475_static_interior_const_provenance
	476_static_subslice_and_pod_stride_align_to
	477_union_consts_and_prefix_realloc
	478_arc_rc_from_raw_sized
	479_split_region_rawtable_alloc
	480_union_subfield_and_arc_from_box_dyn
	481_zst_slice_and_u32_max_len_loop
	482_tagged_ptr_live_addr_roundtrip
	483_slice_as_chunks_pod
	484_generic_array_scalar_and_tinystr_byte_view
	485_nested_chunks_and_offset0_prefix_erasure
	486_str_subslice_ptr_provenance
	guard_as_chunks
	guard_custom_allocator
	guard_heap_retype
)

# Fixtures that intentionally trigger mires-specific runtime safety refusals
# (use-after-free, non-scalar byte view / heap retype). In
# LLVM wasm32 linear memory these either exhibit UB or permit raw byte access
# rather than trapping, so they are cross-checked across all 5 mires profiles
# and skipped only for the llvm-wasm32 oracle.
LLVM_WASM32_RUNTIME_GUARD_SKIP=(
	367_byte_view_non_scalar_abort
	370_retyped_alloc_write_bytes_abort
	396_lazy_proxy_non_scalar_abort
	404_realloc_scaled_non_scalar_abort
	guard_heap_retype
	guard_rc_str
	guard_use_after_free
	guard_zeroed_retype
)

# Fixtures that intentionally recurse past V8's default WebAssembly call-stack
# limit to verify Mires's SSA self-tail-call elimination and iterative recursive
# `Box<T>` drop-glue lowering (`opt/tail_call.rs`). LLVM wasm32 does not loopify
# recursive drop glue, so V8 traps with `RangeError: Maximum call stack size
# exceeded`; all 4 Mires profiles still run and cross-check against `.expected`.
LLVM_WASM32_TCO_DEPTH_SKIP=(
	523_tail_call_and_deep_drop
)

# Explicit, documented skip list for genuine pre-existing `MIRES_RUST_MIR_INLINE=on`
# failures, kept empty unless verified and documented with exact failure reasons.
KNOWN_MIR_INLINE_SKIP=()

usage() {
	sed -n '3,37p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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
		echo "metamorphic-test.sh: unsupported JS engine: $eng" >&2
		return 2
		;;
	esac
}

profile_extra_args() {
	case "$1" in
	dev) printf '%s' 'js-profile=dev' ;;
	release-size) printf '%s' 'js-profile=release-size' ;;
	release-balanced | release | release-speed) printf '%s' 'js-profile=release-speed' ;;
	release-speed-mir-inline) printf '%s' 'js-profile=release-speed' ;;
	*) return 1 ;;
	esac
}

profile_mir_inline() {
	case "$1" in
	release-speed-mir-inline) printf '%s' 'on' ;;
	*) printf '%s' 'off' ;;
	esac
}

# Appends a small static bump #[global_allocator] to the end of a scratch copy
# of a `#![no_std]` + `extern crate alloc` fixture so LLVM wasm32 can execute
# heap-allocating core-tests without shifting any source line numbers.
append_wasm_bump_allocator() {
	cat >>"$1" <<'EOF'

// --- llvm-wasm32 scratch allocator (appended at EOF to preserve line numbers) ---
mod __metamorphic_wasm_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;
    use core::ptr;
    use core::sync::atomic::{AtomicUsize, Ordering};

    const HEAP_SIZE: usize = 32 * 1024 * 1024;

    #[repr(align(16))]
    struct Heap(UnsafeCell<[u8; HEAP_SIZE]>);
    unsafe impl Sync for Heap {}

    static HEAP: Heap = Heap(UnsafeCell::new([0; HEAP_SIZE]));
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Bump;

    unsafe impl GlobalAlloc for Bump {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let align = layout.align().max(1);
            let size = layout.size();
            let base = unsafe { (*HEAP.0.get()).as_mut_ptr() as usize };
            let mut cur = NEXT.load(Ordering::Relaxed);
            loop {
                let Some(addr) = base.checked_add(cur) else {
                    return ptr::null_mut();
                };
                let rem = addr & (align - 1);
                let pad = if rem == 0 { 0 } else { align - rem };
                let Some(aligned) = cur.checked_add(pad) else {
                    return ptr::null_mut();
                };
                let end = match aligned.checked_add(size) {
                    Some(e) if e <= HEAP_SIZE => e,
                    _ => return ptr::null_mut(),
                };
                match NEXT.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return unsafe { (*HEAP.0.get()).as_mut_ptr().add(aligned) },
                    Err(v) => cur = v,
                }
            }
        }

        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
    }

    #[global_allocator]
    static ALLOC: Bump = Bump;
}
EOF
}

# Determines whether a fixture is eligible for the llvm-wasm32 oracle.
# Prints the skip reason and returns 1 if ineligible; returns 0 if eligible.
llvm_wasm32_skip_reason() {
	local core_dir=$1
	local name=$2
	local src="$core_dir/$name.rs"

	if [ -f "$core_dir/$name.expect_fail" ]; then
		printf 'expect-fail'
		return 1
	fi
	if item_in_list "$name" "${LLVM_WASM32_RUNTIME_GUARD_SKIP[@]}"; then
		printf 'mires-runtime-guard'
		return 1
	fi
	if item_in_list "$name" "${LLVM_WASM32_TCO_DEPTH_SKIP[@]}"; then
		printf 'mires-tco-deep-drop'
		return 1
	fi
	if grep -qE '\bmires::|\buse mires\b' "$src"; then
		printf 'uses-mires'
		return 1
	fi
	if grep -q 'host_throw' "$src"; then
		printf 'uses-host-throw'
		return 1
	fi
	if grep -qE 'js_catch_unwind|js_panic_error' "$src"; then
		printf 'uses-js-unwind'
		return 1
	fi
	return 0
}

# Worker entrypoint: runs all selected profiles for a single fixture, writes
# per-profile results to `$work_dir/results/<fixture>.tsv`, and prints one
# concise progress line.
run_fixture_worker() {
	local work_dir=$1
	local profiles_csv=$2
	local channel=$3
	local keep=$4
	local name=$5

	local core_dir="$root/examples/core-tests"
	local esm_shim="$work_dir/shim.mjs"
	local src="$core_dir/$name.rs"
	local expected="$core_dir/$name.expected"
	local expect_fail="$core_dir/$name.expect_fail"
	local expect_abort="$core_dir/$name.expect_abort"
	local result_file="$work_dir/results/$name.tsv"
	local fixture_dir="$work_dir/runs/$name"
	local diffs_dir="$work_dir/diffs"
	local proc_macro_dir="$work_dir/proc-macro"

	mkdir -p "$fixture_dir" "$diffs_dir"
	: >"$result_file"

	local raw_profiles=()
	IFS=, read -r -a raw_profiles <<<"$profiles_csv"
	local profiles=()
	local p
	for p in ${raw_profiles[@]+"${raw_profiles[@]}"}; do
		[ -n "$p" ] && profiles+=("$p")
	done

	local uses_mires=0
	if grep -qE '\bmires::|\buse mires\b' "$src"; then
		uses_mires=1
	fi

	local expected_class=ok
	if [ -f "$expect_abort" ]; then
		expected_class=aborted
	fi

	local eng="${MIRES_JS_ENGINE:-node}"
	local eng_bin="${MIRES_JS_ENGINE_BIN:-$eng}"
	local secs="${MIRES_RUN_TIMEOUT:-30}"

	local fixture_failed=0
	local ran_count=0
	local pass_count=0
	local skip_count=0
	local fail_notes=""
	local comparable_profiles=()

	local prof
	for prof in "${profiles[@]}"; do
		local prof_dir="$fixture_dir/$prof"
		mkdir -p "$prof_dir"

		if [ "$prof" = "release-speed-mir-inline" ] && item_in_list "$name" ${KNOWN_MIR_INLINE_SKIP[@]+"${KNOWN_MIR_INLINE_SKIP[@]}"}; then
			printf '%s\t%s\tSKIP\tknown-mir-inline-skip\n' "$name" "$prof" >>"$result_file"
			skip_count=$((skip_count + 1))
			continue
		fi

		if [ "$prof" = "llvm-wasm32" ]; then
			local skip_reason=""
			if ! skip_reason=$(llvm_wasm32_skip_reason "$core_dir" "$name"); then
				printf '%s\t%s\tSKIP\t%s\n' "$name" "$prof" "$skip_reason" >>"$result_file"
				skip_count=$((skip_count + 1))
				continue
			fi
			ran_count=$((ran_count + 1))

			local llvm_src="$work_dir/llvm-src/examples/core-tests/$name.rs"
			cp "$src" "$llvm_src"
			if grep -q 'extern crate alloc' "$llvm_src" && ! grep -q 'global_allocator' "$llvm_src"; then
				append_wasm_bump_allocator "$llvm_src"
			fi

			if ! rustc "+$channel" \
				--edition 2021 \
				--target wasm32-unknown-unknown \
				--crate-type cdylib \
				-Ccodegen-units=1 -Cpanic=abort -Coverflow-checks=off \
				-Cdebug-assertions=off -Cdebuginfo=0 -O \
				-Clink-arg=--import-undefined \
				--remap-path-prefix "$work_dir/llvm-src/=" \
				-o "$prof_dir/prog.wasm" "$llvm_src" \
				>"$prof_dir/compile.log" 2>&1; then
				printf '%s\t%s\tFAIL\tcompile-error\n' "$name" "$prof" >>"$result_file"
				fixture_failed=1
				fail_notes="${fail_notes:+$fail_notes, }$prof:compile-error"
				continue
			fi

			run_with_timeout "$secs" node "$script_dir/fuzz/shim.mjs" "$prof_dir/prog.wasm" \
				>"$prof_dir/stdout" 2>"$prof_dir/stderr"
			local run_status=$?
			local exit_class=ok
			if [ "$run_status" -eq 124 ]; then
				exit_class=timeout
			elif [ "$run_status" -ne 0 ]; then
				exit_class=aborted
			fi
			printf '%s' "$exit_class" >"$prof_dir/exit_class"
			comparable_profiles+=("$prof")

			if [ "$exit_class" != "$expected_class" ]; then
				printf '%s\t%s\tFAIL\texit-class(%s,expected=%s)\n' \
					"$name" "$prof" "$exit_class" "$expected_class" >>"$result_file"
				fixture_failed=1
				fail_notes="${fail_notes:+$fail_notes, }$prof:exit-class($exit_class)"
				continue
			fi

			if ! diff -u "$expected" "$prof_dir/stdout" >"$diffs_dir/$name.$prof.expected.diff"; then
				printf '%s\t%s\tFAIL\tgolden-mismatch\n' "$name" "$prof" >>"$result_file"
				fixture_failed=1
				fail_notes="${fail_notes:+$fail_notes, }$prof:golden-mismatch"
				continue
			fi
			rm -f "$diffs_dir/$name.$prof.expected.diff"
			printf '%s\t%s\tPENDING_XCHECK\tok\n' "$name" "$prof" >>"$result_file"
			continue
		fi

		# Mires compiler profile
		ran_count=$((ran_count + 1))
		local extra_args=""
		extra_args=$(profile_extra_args "$prof")
		local mir_inline=""
		mir_inline=$(profile_mir_inline "$prof")

		local extern_args=()
		if [ "$uses_mires" -eq 1 ]; then
			local mires_rlib=""
			IFS= read -r mires_rlib <"$work_dir/meta/mires.$prof"
			extern_args=(--extern "mires=$mires_rlib" --search "$proc_macro_dir")
		fi

		if [ -f "$expect_fail" ]; then
			if JS_EXTRA_ARGS="$extra_args js-shim-module=./shim.mjs" MIRES_RUST_MIR_INLINE="$mir_inline" \
				MIRES_RUST_OPT_LEVEL="${MIRES_RUST_OPT_LEVEL:-}" \
				"$script_dir/compile_core.sh" "$src" "$prof_dir/prog.mjs" \
				${extern_args[@]+"${extern_args[@]}"} \
				>"$prof_dir/compile.log" 2>&1; then
				printf '%s\t%s\tFAIL\tunexpected-compile-success\n' "$name" "$prof" >>"$result_file"
				fixture_failed=1
				fail_notes="${fail_notes:+$fail_notes, }$prof:unexpected-compile-success"
				continue
			fi

			local missing=0
			local pattern
			while IFS= read -r pattern; do
				[ -z "$pattern" ] && continue
				if ! grep -qF -- "$pattern" "$prof_dir/compile.log"; then
					missing=1
					break
				fi
			done <"$expect_fail"

			if [ "$missing" -ne 0 ]; then
				printf '%s\t%s\tFAIL\texpect-fail-wrong-message\n' "$name" "$prof" >>"$result_file"
				fixture_failed=1
				fail_notes="${fail_notes:+$fail_notes, }$prof:wrong-error-message"
			else
				printf '%s\t%s\tPASS\texpected-failure\n' "$name" "$prof" >>"$result_file"
				pass_count=$((pass_count + 1))
			fi
			continue
		fi

		if ! JS_EXTRA_ARGS="$extra_args js-shim-module=./shim.mjs" MIRES_RUST_MIR_INLINE="$mir_inline" \
			MIRES_RUST_OPT_LEVEL="${MIRES_RUST_OPT_LEVEL:-}" \
			"$script_dir/compile_core.sh" "$src" "$prof_dir/prog.mjs" \
			${extern_args[@]+"${extern_args[@]}"} \
			>"$prof_dir/compile.log" 2>&1; then
			printf '%s\t%s\tFAIL\tcompile-error\n' "$name" "$prof" >>"$result_file"
			fixture_failed=1
			fail_notes="${fail_notes:+$fail_notes, }$prof:compile-error"
			continue
		fi

		ln -sf "$esm_shim" "$prof_dir/shim.mjs"
		printf 'import { rust_entry } from "./prog.mjs";\nrust_entry();\n' >"$prof_dir/bundle.mjs"
		run_js_bundle "$eng" "$eng_bin" "$prof_dir/bundle.mjs" "$secs" >"$prof_dir/stdout" 2>"$prof_dir/stderr"
		local js_status=$?
		local js_class=ok
		if [ "$js_status" -eq 124 ]; then
			js_class=timeout
		elif [ "$js_status" -ne 0 ]; then
			js_class=aborted
		fi
		printf '%s' "$js_class" >"$prof_dir/exit_class"
		comparable_profiles+=("$prof")

		if [ "$js_class" != "$expected_class" ]; then
			printf '%s\t%s\tFAIL\texit-class(%s,expected=%s)\n' \
				"$name" "$prof" "$js_class" "$expected_class" >>"$result_file"
			fixture_failed=1
			fail_notes="${fail_notes:+$fail_notes, }$prof:exit-class($js_class)"
			continue
		fi

		if ! diff -u "$expected" "$prof_dir/stdout" >"$diffs_dir/$name.$prof.expected.diff"; then
			printf '%s\t%s\tFAIL\tgolden-mismatch\n' "$name" "$prof" >>"$result_file"
			fixture_failed=1
			fail_notes="${fail_notes:+$fail_notes, }$prof:golden-mismatch"
			continue
		fi
		rm -f "$diffs_dir/$name.$prof.expected.diff"
		printf '%s\t%s\tPENDING_XCHECK\tok\n' "$name" "$prof" >>"$result_file"
	done

	# Cross-profile oracle check across every profile that compiled & executed.
	# Prefer llvm-wasm32 as the canonical reference when present, else dev, else first.
	if [ "${#comparable_profiles[@]}" -gt 0 ]; then
		local ref_prof="${comparable_profiles[0]}"
		for prof in "${comparable_profiles[@]}"; do
			if [ "$prof" = "dev" ]; then
				ref_prof="dev"
			fi
		done
		for prof in "${comparable_profiles[@]}"; do
			if [ "$prof" = "llvm-wasm32" ]; then
				ref_prof="llvm-wasm32"
			fi
		done

		local ref_class=""
		IFS= read -r ref_class <"$fixture_dir/$ref_prof/exit_class"
		local ref_out="$fixture_dir/$ref_prof/stdout"

		local finalized_file="$result_file.final"
		: >"$finalized_file"
		local r_name r_prof r_status r_detail
		while IFS=$'\t' read -r r_name r_prof r_status r_detail; do
			if [ "$r_status" = "PENDING_XCHECK" ]; then
				local p_class=""
				IFS= read -r p_class <"$fixture_dir/$r_prof/exit_class"
				local p_out="$fixture_dir/$r_prof/stdout"
				if [ "$p_class" != "$ref_class" ]; then
					printf '%s\t%s\tFAIL\texit-diverge-vs-%s(%s!=%s)\n' \
						"$r_name" "$r_prof" "$ref_prof" "$p_class" "$ref_class" >>"$finalized_file"
					fixture_failed=1
					fail_notes="${fail_notes:+$fail_notes, }$r_prof:diverge-vs-$ref_prof"
				elif ! cmp -s "$ref_out" "$p_out"; then
					diff -u "$ref_out" "$p_out" >"$diffs_dir/$name.$r_prof.vs-$ref_prof.diff"
					printf '%s\t%s\tFAIL\tstdout-diverge-vs-%s\n' \
						"$r_name" "$r_prof" "$ref_prof" >>"$finalized_file"
					fixture_failed=1
					fail_notes="${fail_notes:+$fail_notes, }$r_prof:diverge-vs-$ref_prof"
				else
					printf '%s\t%s\tPASS\t%s\n' "$r_name" "$r_prof" "$r_detail" >>"$finalized_file"
					pass_count=$((pass_count + 1))
				fi
			else
				printf '%s\t%s\t%s\t%s\n' "$r_name" "$r_prof" "$r_status" "$r_detail" >>"$finalized_file"
			fi
		done <"$result_file"
		mv "$finalized_file" "$result_file"
	fi

	if [ "$fixture_failed" -eq 0 ]; then
		local skip_note=""
		if [ "$skip_count" -gt 0 ]; then
			skip_note=", $skip_count skipped"
		fi
		printf '  PASS  %-42s (%d/%d passed%s)\n' \
			"$name" "$pass_count" "$ran_count" "$skip_note"
		if [ "$keep" -eq 0 ]; then
			rm -rf "$fixture_dir"
			rm -f "$work_dir/llvm-src/examples/core-tests/$name.rs"
		fi
	else
		printf '  FAIL  %-42s (%s)\n' "$name" "$fail_notes"
	fi
}

# Internal worker dispatch (used by xargs -P for parallel runs).
if [ "${1:-}" = "--_worker" ]; then
	shift
	run_fixture_worker "$@"
	exit 0
fi

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

mode=""
run_ablate=0
run_emi=0
run_thin_lto=0
run_shipped=0
emi_seed=""
profiles_csv=""
jobs=1
skip_build=0
keep=0
filters=()

while [ "$#" -gt 0 ]; do
	case "$1" in
	--fast)
		mode=fast
		shift
		;;
	--full)
		mode=full
		shift
		;;
	--ablate)
		run_ablate=1
		shift
		;;
	--emi)
		run_emi=1
		shift
		;;
	--thin-lto)
		run_thin_lto=1
		shift
		;;
	--shipped)
		run_shipped=1
		shift
		;;
	--seed)
		if [ "$#" -lt 2 ]; then
			echo "metamorphic-test.sh: --seed requires an integer argument" >&2
			exit 2
		fi
		emi_seed=$2
		shift 2
		;;
	--seed=*)
		emi_seed=${1#--seed=}
		shift
		;;
	--profiles)
		if [ "$#" -lt 2 ]; then
			echo "metamorphic-test.sh: --profiles requires a comma-separated list" >&2
			exit 2
		fi
		profiles_csv=$2
		shift 2
		;;
	--engine)
		if [ "$#" -lt 2 ]; then
			echo "metamorphic-test.sh: --engine requires one of: node, bun, deno" >&2
			exit 2
		fi
		MIRES_JS_ENGINE=$2
		shift 2
		;;
	--timeout)
		if [ "$#" -lt 2 ]; then
			echo "metamorphic-test.sh: --timeout requires a non-negative integer (seconds)" >&2
			exit 2
		fi
		MIRES_RUN_TIMEOUT=$2
		shift 2
		;;
	--rust-opt-level)
		if [ "$#" -lt 2 ]; then
			echo "metamorphic-test.sh: --rust-opt-level requires a value (0|1|2|3|s|z)" >&2
			exit 2
		fi
		MIRES_RUST_OPT_LEVEL=$2
		shift 2
		;;
	-j | --jobs)
		if [ "$#" -lt 2 ]; then
			echo "metamorphic-test.sh: $1 requires an integer argument" >&2
			exit 2
		fi
		jobs=$2
		shift 2
		;;
	-j[0-9]*)
		jobs=${1#-j}
		shift
		;;
	--skip-build)
		skip_build=1
		shift
		;;
	--keep)
		keep=1
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	-*)
		echo "metamorphic-test.sh: unknown option: $1" >&2
		usage >&2
		exit 2
		;;
	*)
		filters+=("$1")
		shift
		;;
	esac
done

if ! [ "$jobs" -ge 1 ] 2>/dev/null; then
	echo "metamorphic-test.sh: --jobs must be a positive integer, got: $jobs" >&2
	exit 2
fi

if [ "$run_ablate" -eq 1 ] || [ "$run_emi" -eq 1 ] || [ "$run_thin_lto" -eq 1 ] || [ "$run_shipped" -eq 1 ]; then
	emi_args=()
	if [ "$run_ablate" -eq 1 ]; then
		emi_args+=(--ablate)
	fi
	if [ "$run_emi" -eq 1 ]; then
		emi_args+=(--emi)
	fi
	if [ "$run_thin_lto" -eq 1 ]; then
		emi_args+=(--thin-lto)
	fi
	if [ "$run_shipped" -eq 1 ]; then
		emi_args+=(--shipped)
	fi
	emi_args+=(--jobs "$jobs" --timeout "$MIRES_RUN_TIMEOUT")
	if [ "$mode" = "full" ]; then
		emi_args+=(--full)
	else
		emi_args+=(--fast)
	fi
	if [ -n "$emi_seed" ]; then
		emi_args+=(--seed "$emi_seed")
	fi
	if [ -n "$profiles_csv" ]; then
		emi_args+=(--profiles "$profiles_csv")
	fi
	if [ "$skip_build" -eq 1 ]; then
		emi_args+=(--skip-build)
	fi
	if [ "$keep" -eq 1 ]; then
		emi_args+=(--keep)
	fi
	if [ "${#filters[@]}" -gt 0 ]; then
		only_csv=""
		for raw in "${filters[@]}"; do
			fname=$(basename -- "$raw")
			fname=${fname%.rs}
			only_csv="${only_csv:+$only_csv,}$fname"
		done
		emi_args+=(--only "$only_csv")
	fi
	exec node "$script_dir/metamorphic-emi.mjs" "${emi_args[@]}"
fi

case "${MIRES_RUST_OPT_LEVEL:-}" in
"" | 0 | 1 | 2 | 3 | s | z) ;;
*)
	echo "metamorphic-test.sh: invalid MIRES_RUST_OPT_LEVEL / --rust-opt-level: ${MIRES_RUST_OPT_LEVEL}" >&2
	exit 2
	;;
esac
export MIRES_RUST_OPT_LEVEL="${MIRES_RUST_OPT_LEVEL:-}"

if ! [ "$MIRES_RUN_TIMEOUT" -ge 0 ] 2>/dev/null; then
	echo "metamorphic-test.sh: --timeout / MIRES_RUN_TIMEOUT must be a non-negative integer, got: $MIRES_RUN_TIMEOUT" >&2
	exit 2
fi
export MIRES_RUN_TIMEOUT

case "$MIRES_JS_ENGINE" in
node | bun | deno) ;;
*)
	echo "metamorphic-test.sh: --engine must be node, bun, or deno, got: $MIRES_JS_ENGINE" >&2
	exit 2
	;;
esac
if ! MIRES_JS_ENGINE_BIN=$(resolve_engine_bin "$MIRES_JS_ENGINE"); then
	echo "metamorphic-test.sh: JS engine '$MIRES_JS_ENGINE' not found in PATH" >&2
	exit 1
fi
export MIRES_JS_ENGINE MIRES_JS_ENGINE_BIN

if [ -z "$profiles_csv" ]; then
	for p in "${ALL_PROFILES[@]}"; do
		profiles_csv="${profiles_csv:+$profiles_csv,}$p"
	done
fi

# Validate selected profiles (accepting legacy release-balanced alias) and deduplicate in order.
raw_profiles=()
IFS=, read -r -a raw_profiles <<<"$profiles_csv"
selected_profiles=()
for p in ${raw_profiles[@]+"${raw_profiles[@]}"}; do
	[ -z "$p" ] && continue
	p=$(normalize_profile "$p")
	if ! item_in_list "$p" "${ALL_PROFILES[@]}"; then
		echo "metamorphic-test.sh: unknown profile: $p" >&2
		echo "metamorphic-test.sh: valid profiles: ${ALL_PROFILES[*]} (legacy alias: release-balanced)" >&2
		exit 2
	fi
	if ! item_in_list "$p" ${selected_profiles[@]+"${selected_profiles[@]}"}; then
		selected_profiles+=("$p")
	fi
done

if [ "${#selected_profiles[@]}" -eq 0 ]; then
	echo "metamorphic-test.sh: no profiles selected" >&2
	exit 2
fi

normalized_profiles_csv=""
for p in "${selected_profiles[@]}"; do
	normalized_profiles_csv="${normalized_profiles_csv:+$normalized_profiles_csv,}$p"
done

# Collect target fixtures.
core_dir="$root/examples/core-tests"
fixtures=()
if [ "${#filters[@]}" -gt 0 ]; then
	for raw in "${filters[@]}"; do
		name=$(basename -- "$raw")
		name=${name%.rs}
		if [ ! -f "$core_dir/$name.rs" ] || [ "$name" = "prelude" ]; then
			echo "metamorphic-test.sh: no such core-test fixture: $raw" >&2
			exit 2
		fi
		fixtures+=("$name")
	done
elif [ "$mode" = "full" ]; then
	for src in "$core_dir"/*.rs; do
		[ -f "$src" ] || continue
		name=$(basename -- "${src%.rs}")
		[ "$name" = "prelude" ] && continue
		fixtures+=("$name")
	done
else
	for name in "${FAST_FIXTURES[@]}"; do
		if [ ! -f "$core_dir/$name.rs" ]; then
			echo "metamorphic-test.sh: curated fast fixture missing: $name" >&2
			exit 1
		fi
		fixtures+=("$name")
	done
fi

if [ "${#fixtures[@]}" -eq 0 ]; then
	echo "metamorphic-test.sh: no fixtures selected" >&2
	exit 1
fi

# ---------------------------------------------------------------------------
# Setup: lock, compiler build, sequential sysroots, mires-js rlibs, wasm target
# ---------------------------------------------------------------------------

jsc_panic_mode=${MIRES_PANIC:-unwind}
case "$jsc_panic_mode" in
unwind | abort) ;;
*)
	echo "metamorphic-test.sh: invalid MIRES_PANIC: $jsc_panic_mode (expected unwind or abort)" >&2
	exit 2
	;;
esac
jsc_panic_fmt=${MIRES_PANIC_FMT:-full}

work_dir="$root/build/metamorphic"
rm -rf "$work_dir"
mkdir -p "$work_dir/results" "$work_dir/runs" "$work_dir/diffs" "$work_dir/meta"

start_ts=$(date +%s)

if [ "$skip_build" -eq 0 ]; then
	echo "==> building backend"
	if ! "$script_dir/build.sh" --locked; then
		echo "metamorphic-test.sh: backend build failed" >&2
		exit 1
	fi
fi

case "$(uname -s)" in
Darwin) dylib="$root/target/release/librustc_codegen_mires.dylib" ;;
*) dylib="$root/target/release/librustc_codegen_mires.so" ;;
esac

if [ ! -f "$dylib" ]; then
	echo "metamorphic-test.sh: backend not built: $dylib (run scripts/build.sh)" >&2
	exit 1
fi

channel=$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' \
	"$root/rust-toolchain.toml" | head -n 1)
: "${channel:=nightly}"

# Check whether any selected fixture needs mires or llvm-wasm32.
need_mires=0
need_llvm=0
for p in "${selected_profiles[@]}"; do
	if [ "$p" = "llvm-wasm32" ]; then
		need_llvm=1
	fi
done

for name in "${fixtures[@]}"; do
	if grep -qE '\bmires::|\buse mires\b' "$core_dir/$name.rs"; then
		need_mires=1
		break
	fi
done

if [ "$need_llvm" -eq 1 ]; then
	if ! rustup "+$channel" target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
		echo "==> installing wasm32-unknown-unknown target for $channel"
		if ! rustup "+$channel" target add wasm32-unknown-unknown >/dev/null 2>&1; then
			echo "metamorphic-test.sh: could not install wasm32-unknown-unknown target" >&2
			exit 1
		fi
	fi
	mkdir -p "$work_dir/llvm-src/examples/core-tests"
	cp "$core_dir/prelude.rs" "$work_dir/llvm-src/examples/core-tests/prelude.rs"
fi

# Pre-build mires-macro once if any selected fixture imports mires.
proc_macro=""
proc_macro_dir="$work_dir/proc-macro"
has_mires_profile=0
for p in "${selected_profiles[@]}"; do
	if [ "$p" != "llvm-wasm32" ]; then
		has_mires_profile=1
		break
	fi
done

if [ "$need_mires" -eq 1 ] && [ "$has_mires_profile" -eq 1 ]; then
	echo "==> building mires-macro for mires"
	if ! (cd -- "$root" && cargo build -p mires-macro) >"$work_dir/mires-macro.log" 2>&1; then
		echo "metamorphic-test.sh: failed to build mires-macro (see $work_dir/mires-macro.log)" >&2
		cat "$work_dir/mires-macro.log" >&2
		exit 1
	fi
	mkdir -p "$proc_macro_dir"
	case "$(uname -s)" in
	Darwin) proc_macro="$root/target/debug/libmires_macro.dylib" ;;
	*) proc_macro="$root/target/debug/libmires_macro.so" ;;
	esac
	ln -sf "$proc_macro" "$proc_macro_dir/$(basename -- "$proc_macro")"
fi

# Pre-build the shared ESM runtime shim, keyed sysroot, and mires rlib once
# before spawning parallel fixture workers.
if [ "$has_mires_profile" -eq 1 ]; then
	mires_link="${MIRES_LINK_BIN:-$root/target/release/mires-link}"
	if ! "$mires_link" --emit-runtime --module --full --source "$root/runtime/shim.js" "$work_dir/shim.mjs"; then
		echo "metamorphic-test.sh: failed emitting ES module runtime shim" >&2
		exit 1
	fi
	if ! sysroot=$("$root/target/release/cargo-mires" sysroot \
		--profile dev \
		--panic "$jsc_panic_mode" \
		--panic-fmt "$jsc_panic_fmt" \
		--mires-root "$root" 2>"$work_dir/build_sysroot.log"); then
		echo "metamorphic-test.sh: failed building sysroot (see $work_dir/build_sysroot.log)" >&2
		cat "$work_dir/build_sysroot.log" >&2
		exit 1
	fi
	sysroot_key=$(basename -- "$sysroot")
	if [ "$need_mires" -eq 1 ]; then
		mires_dir="$work_dir/mires/$sysroot_key"
		mkdir -p "$mires_dir"
		mires_rlib="$mires_dir/libmires.rlib"
		echo "==> building mires rlib for sysroot ${sysroot_key:0:12}"
		if ! JS_EXTRA_ARGS="" "$script_dir/compile_core.sh" \
			"$root/mires/src/lib.rs" "$mires_rlib" \
			--crate-type rlib --crate-name mires \
			--extern "mires_macro=$proc_macro" \
			>"$mires_dir/build.log" 2>&1; then
			echo "metamorphic-test.sh: failed building mires" >&2
			cat "$mires_dir/build.log" >&2
			exit 1
		fi
		for p in "${selected_profiles[@]}"; do
			[ "$p" = "llvm-wasm32" ] && continue
			printf '%s\n' "$mires_rlib" >"$work_dir/meta/mires.$p"
		done
	fi
fi

echo "==> metamorphic oracle: ${#fixtures[@]} fixture(s), profiles=[$normalized_profiles_csv], engine=$MIRES_JS_ENGINE, timeout=${MIRES_RUN_TIMEOUT}s, rust_opt=${MIRES_RUST_OPT_LEVEL:-default}, jobs=$jobs, panic=$jsc_panic_mode, witness=$MIRES_WITNESS_CHECK"

# ---------------------------------------------------------------------------
# Execute fixtures (sequential or parallel via xargs -P)
# ---------------------------------------------------------------------------

if [ "$jobs" -le 1 ]; then
	for name in "${fixtures[@]}"; do
		run_fixture_worker "$work_dir" "$normalized_profiles_csv" "$channel" "$keep" "$name"
	done
else
	printf '%s\0' "${fixtures[@]}" |
		xargs -0 -P "$jobs" -n 1 \
			"$script_dir/metamorphic-test.sh" --_worker \
			"$work_dir" "$normalized_profiles_csv" "$channel" "$keep"
fi

# ---------------------------------------------------------------------------
# Aggregate results and print summary matrix
# ---------------------------------------------------------------------------

elapsed=$(($(date +%s) - start_ts))
total_fixtures=${#fixtures[@]}
failed_fixtures=0
total_failures=0
failure_report="$work_dir/failures.tsv"
: >"$failure_report"

for name in "${fixtures[@]}"; do
	rfile="$work_dir/results/$name.tsv"
	if [ ! -f "$rfile" ]; then
		failed_fixtures=$((failed_fixtures + 1))
		total_failures=$((total_failures + 1))
		printf '%s\tALL\tFAIL\tmissing-worker-result\n' "$name" >>"$failure_report"
		continue
	fi
	f_fail=0
	while IFS=$'\t' read -r r_name r_prof r_status r_detail; do
		if [ "$r_status" = "FAIL" ]; then
			f_fail=1
			total_failures=$((total_failures + 1))
			printf '%s\t%s\t%s\t%s\n' "$r_name" "$r_prof" "$r_status" "$r_detail" >>"$failure_report"
		fi
	done <"$rfile"
	if [ "$f_fail" -ne 0 ]; then
		failed_fixtures=$((failed_fixtures + 1))
	fi
done

echo
echo "========================================================================"
printf '%-26s %8s %8s %8s\n' "PROFILE" "PASSED" "FAILED" "SKIPPED"
echo "------------------------------------------------------------------------"
for p in "${selected_profiles[@]}"; do
	p_pass=0
	p_fail=0
	p_skip=0
	for name in "${fixtures[@]}"; do
		rfile="$work_dir/results/$name.tsv"
		[ -f "$rfile" ] || continue
		while IFS=$'\t' read -r _ r_prof r_status _; do
			[ "$r_prof" = "$p" ] || continue
			case "$r_status" in
			PASS) p_pass=$((p_pass + 1)) ;;
			FAIL) p_fail=$((p_fail + 1)) ;;
			SKIP) p_skip=$((p_skip + 1)) ;;
			esac
		done <"$rfile"
	done
	printf '%-26s %8d %8d %8d\n' "$p" "$p_pass" "$p_fail" "$p_skip"
done
echo "------------------------------------------------------------------------"
printf 'fixtures: %d total, %d passed, %d failed (elapsed: %ds)\n' \
	"$total_fixtures" "$((total_fixtures - failed_fixtures))" "$failed_fixtures" "$elapsed"
echo "========================================================================"

if [ "$total_failures" -ne 0 ]; then
	echo
	echo "FAILURES ($total_failures profile failure(s) across $failed_fixtures fixture(s)):"
	while IFS=$'\t' read -r f_name f_prof _ f_detail; do
		printf '  - %-40s %-25s %s\n' "$f_name" "$f_prof" "$f_detail"
		for dfile in "$work_dir/diffs/$f_name.$f_prof."*.diff; do
			[ -f "$dfile" ] || continue
			echo "      diff: $dfile"
			sed 's/^/        /' "$dfile" | head -n 20
		done
		if [ "$f_detail" = "compile-error" ] && [ -f "$work_dir/runs/$f_name/$f_prof/compile.log" ]; then
			echo "      compile log: $work_dir/runs/$f_name/$f_prof/compile.log"
			sed 's/^/        /' "$work_dir/runs/$f_name/$f_prof/compile.log" | tail -n 15
		fi
		if [ -s "$work_dir/runs/$f_name/$f_prof/stderr" ]; then
			echo "      stderr: $work_dir/runs/$f_name/$f_prof/stderr"
			sed 's/^/        /' "$work_dir/runs/$f_name/$f_prof/stderr" | head -n 10
		fi
	done <"$failure_report"
	echo
	echo "Logs and diffs preserved in: $work_dir"
	exit 1
fi
