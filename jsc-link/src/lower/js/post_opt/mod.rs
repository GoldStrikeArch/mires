//! Post-lowering JavaScript AST speed optimizations (`ReleaseSpeed`).
//!
//! Runs after `rcgjs_object::sroa::analyze_jir` and `rcgjs_object::optimizer::analyze` inside
//! [`super::function::finish`] so passes see SROA-exposed patterns (`[1][0]`, single-assign
//! literal temps like `k = "Some"` / `E = "children"` / `ah = 14`, `Reflect.get(a, "children")`,
//! and adjacent `$__mires_i64_div` rem+div pairs).

mod bigint_array;
mod coalesce;
mod dce_copy;
mod float_opt;
mod fold;
mod guards;
mod outline;
mod shape;
mod switch_lut;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};

use rcgjs_object::jsast::{self, Expr, Stmt};

use super::ast_util::collect_fn_locals;
use super::loop_opt;

pub(crate) use coalesce::{coalesce_disjoint_locals_decl, recursive_function_names};
pub(super) use fold::{is_already_i32_expr, is_proven_nonneg_i31};
pub(crate) use outline::outline_large_switch_arms;

/// Mode governing which post-lowering AST passes run on a `Stmt::FunctionDecl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PostOptMode {
    /// Inline / ABI cost-pricing trial: run only cheap allocation-sensitive folding (`fold_const`
    /// and `elide_dead_fresh_slice_clones`).
    Probe,
    /// `Profile::ReleaseSize`: run all size-shrinking and size-neutral cleanups, while skipping
    /// code-duplicating / table-expanding speed passes (loop unrolling, loop-versioned BCE,
    /// counted-push hoisting, inline `compare_bytes` loops, dense 128/256-byte ASCII LUTs,
    /// `Reflect.get` ternary expansion, and speculative LICM hoisting).
    SizeFirst,
    /// `Profile::ReleaseSpeed` (and default optimized builds): run all speed post-optimizations.
    SpeedFirst,
}

/// Entry point called from unit tests (runs all speed post-opts including code-duplicating
/// loop unrolling and loop-versioned BCE).
#[cfg(test)]
pub(super) fn run_speed_post_opts(decl: &mut Stmt) {
    let empty = HashSet::new();
    run_speed_post_opts_with_mode(decl, PostOptMode::SpeedFirst, &empty);
}

/// Entry point called from `function::finish` on a lowered `Stmt::FunctionDecl`.
pub(super) fn run_speed_post_opts_with_mode(
    decl: &mut Stmt,
    mode: PostOptMode,
    immutable_slices: &HashSet<String>,
) {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return;
    };
    let (mut local_names, uninit_locals) = collect_fn_locals(params, body);
    let run_loop_opt = !super::pass_disabled("loop_opt");

    // 1. Fold constant expressions, constant array indexing (`[1][0]`), single-assign literal
    //    propagation (`ah = 14`, `E = "children"`, `k = "Some"`), and constant switches.
    crate::profile::time("post_opt.fold_const", || {
        dce_copy::fold_constants_and_switches(body, &uninit_locals, &local_names);
    });

    // 3. Elide redundant `.slice()` clones on single-use fresh array literals (`compress256`).
    //    Runs on pricing probes too so ABI screening sees accurate allocation deltas.
    if run_loop_opt {
        crate::profile::time("post_opt.slice_clones", || {
            loop_opt::elide_dead_fresh_slice_clones(body, &local_names);
        });
    }

    // During inline / ABI cost-pricing probes (`PostOptMode::Probe`), skip the remaining
    // post-lowering passes: they do not eliminate allocations, and running them on tens of
    // thousands of throwaway probe lowerings burns link time with zero change to final code.
    if mode == PostOptMode::Probe {
        return;
    }
    let speed_first = mode == PostOptMode::SpeedFirst;

    // 1b. Fast-path dead-`lo` `$__mires_i64_f64_to_bits(x)` sign-bit tests (`f64::is_sign_negative`
    //     in `f64::min`/`f64::max`), then re-fold any exposed constant branches (`c === 1`).
    if crate::profile::time("post_opt.f64_sign", || {
        float_opt::fast_path_f64_sign_bit(body)
    }) {
        crate::profile::time("post_opt.fold_const", || {
            dce_copy::fold_constants_and_switches(body, &uninit_locals, &local_names);
        });
    }

    // 1c. Fold IEEE-754 `Math.max` / `Math.min` labeled-block idioms (`d3-hierarchy`).
    if !local_names.contains("Math") {
        crate::profile::time("post_opt.ieee_max_min", || {
            float_opt::fold_ieee_max_min(body);
        });
    }

    // 2. Collapse nested `if (a) { if (b) { ... } }` and fold guarded `f2i` i32 clamps (`earcut`).
    if run_loop_opt {
        crate::profile::time("post_opt.guarded_f2i", || {
            loop_opt::fold_guarded_f2i(body);
        });
    }

    // 2b. Scalarize single-block non-escaping `{ $b, $o, $l }` slice literals (`d3-hierarchy`
    //     `enclose` / `prepare`), elide redundant field-by-field clones on Copy-struct swaps
    //     (`slice::swap`), CSE dominated `Map.get` lookups, and elide dead fresh-object
    //     shallow-clone + IIFE wrappers.
    crate::profile::time("post_opt.slice_sroa", || {
        dce_copy::sroa_straight_line_slice_lits(body, &local_names);
    });
    crate::profile::time("post_opt.swap_clones", || {
        dce_copy::elide_copy_struct_swap_clones(body, &local_names);
    });
    crate::profile::time("post_opt.map_get_cse", || {
        dce_copy::cse_dominating_map_get(body);
    });
    crate::profile::time("post_opt.fresh_clones", || {
        dce_copy::elide_dead_fresh_shallow_clones(body, &local_names);
    });

    // 4. Unroll small pure constant-trip loops (`2..=10` iters, `sha3::permute`), then re-fold
    //    exposed constant arithmetic (`Math.imul`, `% 10`, `+ 1`) and dead bounds guards.
    if speed_first
        && run_loop_opt
        && crate::profile::time("post_opt.unroll", || {
            loop_opt::unroll_small_const_loops(body)
        })
    {
        dce_copy::prop_straight_line_lits(body, &local_names);
        dce_copy::fold_constants_and_switches(body, &uninit_locals, &local_names);
    }

    // 5. Eliminate redundant dominated panic guards (`if (!aD)`, `if (!H)`, `if (bi)`) and
    //    constant-table / bitmask-proven bounds checks.
    if run_loop_opt {
        crate::profile::time("post_opt.dom_guards", || {
            loop_opt::eliminate_dominated_guards(body);
        });
    }

    // 6. Hoist loop-invariant `.buf`/`.off`/`.len` and SoA `.f<N>` property loads across cold
    //    diverging panic calls (LICM), CSE repeated dominating `s.charCodeAt(idx)` and
    //    `__rt.tail_ref(x).$p` loads, sink pure index loads past short-circuit guards, then
    //    version hot checked loops with a single exact pre-loop guard.
    let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();
    // 5b. Scalarize non-escaping constant-indexed local `BigInt` arrays (e.g. SHA-512's
    //     `w: [u64; 16]`) into signed-`Int32` `(lo, hi)` register pairs. Shrinks both code size
    //     and runtime, so enabled in both `SizeFirst` and `SpeedFirst`.
    if !super::pass_disabled("i64_pair") {
        crate::profile::time("post_opt.bigint_array", || {
            bigint_array::scalarize_const_bigint_arrays(
                params,
                body,
                &mut local_names,
                &mut extra_decls,
            );
        });
    }
    // 5c. Elide `.subarray(0, N)` view allocations on full-buffer `raw_array_to_ref` window slots
    //     (`Box<[T; N]>`). Runs after inline pricing (`mode != Probe`) so inline probes stay
    //     unchanged while both `SizeFirst` and `SpeedFirst` (and downstream LICM) get zero-alloc
    //     direct buffer access.
    crate::profile::time("post_opt.raw_array_subarray", || {
        dce_copy::elide_full_length_raw_array_subarray(body);
    });
    if speed_first {
        crate::profile::time("post_opt.cse_charcode", || {
            dce_copy::cse_dominating_char_code_at(body, &mut local_names, &mut extra_decls);
        });
    }
    crate::profile::time("post_opt.cse_tail_ref", || {
        dce_copy::cse_tail_ref_props(body, &mut local_names, &mut extra_decls);
    });
    if speed_first {
        crate::profile::time("post_opt.hoist_soa", || {
            dce_copy::hoist_immutable_soa_props(
                body,
                immutable_slices,
                &mut local_names,
                &mut extra_decls,
            );
        });
        if run_loop_opt {
            crate::profile::time("post_opt.hoist_props", || {
                loop_opt::hoist_loop_invariant_props(
                    body,
                    &mut local_names,
                    &mut extra_decls,
                    immutable_slices,
                );
            });
        }
        crate::profile::time("post_opt.sink_index_load", || {
            dce_copy::sink_pure_index_load_past_guard(body, &local_names);
        });
        if run_loop_opt {
            crate::profile::time("post_opt.version_loops", || {
                loop_opt::version_checked_loops(body);
            });
        }
    }
    crate::profile::time("post_opt.cleanup_loop_copies", || {
        dce_copy::cleanup_dead_local_assigns_and_loop_copies(body, &local_names);
    });
    if speed_first {
        crate::profile::time("post_opt.cse_env_slice", || {
            dce_copy::cse_straight_line_env_slice_loads(body, &mut local_names, &mut extra_decls);
        });
        crate::profile::time("post_opt.counted_vec_push", || {
            dce_copy::hoist_counted_vec_push_loops(body, &mut local_names, &mut extra_decls);
        });
        crate::profile::time("post_opt.ta_cmp_eq", || {
            dce_copy::inline_typed_array_compare_bytes_eq(body, &mut local_names, &mut extra_decls);
        });
    }

    // 6b. Fold proven-integer two-sided range checks `(c >= A && c <= B)` -> `(c - A >>> 0) <= (B - A)`
    //     (including `if (A <= c) { b = c <= B; } else { b = false; }` and negated `||` forms).
    //     Runs before `smi_ize_counted_loop_steps` so `m = m + 1 >>> 0` retains its exact `U32`
    //     non-negativity proof for in-bounds `s.charCodeAt(m)` recognition.
    crate::profile::time("post_opt.range_checks", || {
        guards::fold_unsigned_range_checks(body, &local_names);
    });

    // 6c. Lower dense ASCII delimiter membership (`>= 6` byte constants in `0..=255` tested against
    //     a proven-numeric value, in `||`/`&&` chains or 2-arm `switch` statements) into a 128- or
    //     256-byte `Uint8Array` LUT (hoisted & deduplicated to module scope by `hoist_consts`).
    if speed_first && !local_names.contains("Uint8Array") {
        crate::profile::time("post_opt.ascii_luts", || {
            switch_lut::lower_dense_ascii_luts(body);
        });
    }

    // 6d. Lower chained string/integer equality `if / else if` and labeled guard chains (`>= 4`
    //     arms on the same pure identifier) into `switch (x)`.
    crate::profile::time("post_opt.chained_eq", || {
        switch_lut::lower_chained_eq_to_switch(body);
    });

    // 6e. Smi-ize counted loop steps (`i = i + 1 >>> 0` -> `i = i + 1 | 0`) and demote
    //     bit-exact 32-bit loop-carried registers (`x + z >>> 0` -> `x + z | 0`, `compress256`).
    if run_loop_opt {
        crate::profile::time("post_opt.smi_loops", || {
            loop_opt::smi_ize_counted_loop_steps(body);
            loop_opt::demote_bitexact_u32_wraps(body, params);
        });
    }

    // 6f. Fold Rust `ToInt32` labeled-block diamonds (`earcut` `zorder` in `earcut_linked` and
    //     `is_ear_hashed_sl`) to `dst = src | 0` (or `dst = src >>> 0`) when all intermediate
    //     temporaries written in the slow path are dead after the block.
    if !local_names.contains("Math") {
        crate::profile::time("post_opt.int32_diamonds", || {
            shape::fold_to_int32_diamonds(body, &local_names);
        });
    }

    // 7. Spec-identical `Reflect.get(o, k)` fast-path + dominated object-guard CSE, and zero-alloc
    //    inline `$w` window-slot fast-path for remaining non-hoisted `__rt.unwindow` accesses.
    if speed_first {
        if !local_names.contains("Reflect") {
            crate::profile::time("post_opt.reflect_get", || {
                dce_copy::optimize_reflect_get(body);
            });
        }
        crate::profile::time("post_opt.unwindow_fast", || {
            dce_copy::inline_unwindow_fast_path(body);
        });
    }

    // 8. Fuse adjacent `$__mires_i64_div(..., rem) + $__mires_i64_div(..., div)` pairs on
    //    identical unchanged operands into a single `$__mires_i64_divrem` call.
    if !super::pass_disabled("i64_pair") {
        crate::profile::time("post_opt.i64_div_rem", || {
            shape::fuse_i64_div_rem(body, &mut local_names, &mut extra_decls);
        });
    }

    // 9. Rewrite single-assignment `__rt.addr(p, size)` locals whose reads only observe low
    //    alignment bits (`align_offset(2|4|8|16)`, `is_aligned`, `& mask`) to zero-mint
    //    `__rt.ptr_align_mask(p, size, mask)`, and guard non-16-aligned constant comparisons
    //    (`__rt.addr(p, 1) >>> 0 !== 4294967295` in `Weak::drop`) with `ptr_align_mask(..., 15)`.
    crate::profile::time("post_opt.addr_align_mask", || {
        shape::lower_addr_align_mask_locals(body, params, &local_names);
        shape::lower_addr_nonaligned_const_eq(body, &mut local_names, &mut extra_decls);
    });
    // 9b. Reuse `_ap = __rt.tail_ref(a.ptr).$p` exposed by `lower_addr_nonaligned_const_eq` inside
    //     `Weak::drop` and fold/scalarize `{ weak: { $b: _ap, $o: "weak" }, ... }.weak`.
    crate::profile::time("post_opt.cse_tail_ref_post", || {
        dce_copy::cse_tail_ref_props(body, &mut local_names, &mut extra_decls);
    });

    if !extra_decls.is_empty() {
        prepend_decls(body, extra_decls);
    }
}

/// Minimal post-SROA constant folding for throwaway inline-sizing probes when JS SROA changed
/// the declaration (skips `elide_dead_fresh_slice_clones`, which only affects ABI allocation
/// screening and final emission).
pub(super) fn run_inline_probe_fold_const(decl: &mut Stmt) {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        return;
    };
    let (local_names, uninit_locals) = collect_fn_locals(params, body);
    crate::profile::time("post_opt.fold_const", || {
        dce_copy::fold_constants_and_switches(body, &uninit_locals, &local_names);
    });
}

/// Parallel version of [`recursive_function_names`] for link-time commit preparation.
pub(crate) fn recursive_function_names_par(decls: &[&Stmt]) -> HashSet<String> {
    let mut fn_decls: Vec<(&str, &[Stmt])> = Vec::new();
    let mut name_to_idx: HashMap<&str, usize> = HashMap::new();
    for &decl in decls {
        if let Stmt::FunctionDecl { name, body, .. } = decl {
            let idx = fn_decls.len();
            if name_to_idx.insert(name.as_str(), idx).is_none() {
                fn_decls.push((name.as_str(), body.as_slice()));
            }
        }
    }
    let n = fn_decls.len();
    if n == 0 {
        return HashSet::new();
    }
    let edges: Vec<Vec<usize>> = crate::par::map(&fn_decls, |&(_, body)| {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let _ = jsast::try_visit_each_expr(body, |expr| {
            if let Expr::Call(callee, _) = expr {
                if let Expr::Ident(id) = callee.as_ref() {
                    if let Some(&target) = name_to_idx.get(id.as_str()) {
                        if seen.insert(target) {
                            out.push(target);
                        }
                    }
                }
            }
            std::ops::ControlFlow::<()>::Continue(())
        });
        out
    });
    let cyclic = crate::analysis::graph::cyclic_nodes(n, |i| edges[i].iter().copied());
    fn_decls
        .into_iter()
        .zip(cyclic)
        .filter(|&(_, is_cyclic)| is_cyclic)
        .map(|((name, _), _)| name.to_owned())
        .collect()
}

/// Re-runs dead fresh-object / move-out-overwrite shallow-clone elision after
/// `fn_opt::run_post_speed_cleanup` has exposed copy-propagated clones (e.g. `HostHashMap::insert`
/// and `HostHashMap::remove` in `minisearch`). Returns `true` if any clone was elided.
pub(crate) fn elide_post_cleanup_shallow_clones(params: &[String], body: &mut Vec<Stmt>) -> bool {
    let (local_names, _) = collect_fn_locals(params, body);
    dce_copy::elide_dead_fresh_shallow_clones(body, &local_names)
}

fn prepend_decls(body: &mut Vec<Stmt>, extra: Vec<(String, Option<Expr>)>) {
    if let Some(Stmt::Lets(existing)) = body.first_mut() {
        existing.extend(extra);
    } else {
        body.insert(0, jsast::lets(extra));
    }
}
