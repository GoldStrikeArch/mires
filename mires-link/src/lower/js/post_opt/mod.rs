//! Post-lowering JavaScript AST passes for JS-engine-level optimization and syntactic cleanup.
//!
//! Runs after `mires_jsast::sroa::analyze_jir` and `mires_jsast::optimizer::analyze` inside
//! [`super::function::finish`] so passes see SROA-exposed patterns (`[1][0]`, single-assign
//! literal temps, constant switches, dense ASCII membership tables, chained equality tests, and
//! loop-invariant property loads).

mod coalesce;
mod dce_copy;
mod fold;
mod outline;
mod switch_lut;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{self, ArrowBody, BinOp, Expr, Stmt, Visit};
use mires_object::item::JsName;
use mires_runtime::rt_helper::ShimHelper;

use super::ast_util::collect_fn_locals;
use super::loop_opt;

pub(crate) use coalesce::{
    coalesce_disjoint_locals_decl, recursive_function_names, CoalescePolicy,
};
#[expect(
    unused_imports,
    reason = "preserved post_opt helper API for sibling JS AST passes"
)]
pub(super) use fold::{is_already_i32_expr, is_proven_nonneg_i31};
#[cfg(test)]
pub(crate) use outline::outline_large_switch_arms;
pub(crate) use outline::outline_large_switch_arms_with_spills;

/// Mode governing which post-lowering AST passes run on a `Stmt::FunctionDecl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PostOptMode {
    /// `Profile::ReleaseSize`: run size-shrinking and size-neutral cleanups, skipping
    /// code- or table-expanding speed passes (dense ASCII LUTs and speculative LICM hoisting).
    SizeFirst,
    /// `Profile::ReleaseSpeed` / `Profile::ReleaseFast` (and default optimized builds): run all
    /// JS-engine post-passes.
    SpeedFirst,
}

/// Entry point called from unit tests (runs all speed post-opts).
#[cfg(test)]
pub(super) fn run_speed_post_opts(decl: &mut Stmt) {
    let empty = HashSet::new();
    run_speed_post_opts_with_mode(decl, PostOptMode::SpeedFirst, &empty, None);
}

/// Compact bitset of AST features gating individual post-lowering passes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PostOptFeatures(u8);

impl PostOptFeatures {
    const LOOP: u8 = 1 << 0;
    const IF: u8 = 1 << 1;
    const UNWINDOW: u8 = 1 << 2;
    const ARRAY_REF: u8 = 1 << 3;
    const ASCII_LUT_CAND: u8 = 1 << 4;
    const ALL: u8 = Self::LOOP | Self::IF | Self::UNWINDOW | Self::ARRAY_REF | Self::ASCII_LUT_CAND;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    const fn all_set(self) -> bool {
        self.0 == Self::ALL
    }
}

fn scan_post_opt_features(body: &[Stmt]) -> PostOptFeatures {
    struct Scanner {
        in_fn: bool,
        out: PostOptFeatures,
    }
    impl Visit for Scanner {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.out.all_set() {
                return;
            }
            match stmt {
                Stmt::FunctionDecl { body, .. } => {
                    if !self.out.has(PostOptFeatures::IF)
                        || !self.out.has(PostOptFeatures::ASCII_LUT_CAND)
                    {
                        let prev = self.in_fn;
                        self.in_fn = true;
                        self.visit_stmts(body);
                        self.in_fn = prev;
                    }
                }
                Stmt::If(..) => {
                    self.out.set(PostOptFeatures::IF);
                    if !self.out.all_set() {
                        jsast::walk_stmt(self, stmt);
                    }
                }
                Stmt::While(..) | Stmt::LoopForever(..) => {
                    if !self.in_fn {
                        self.out.set(PostOptFeatures::LOOP);
                    }
                    if !self.out.all_set() {
                        jsast::walk_stmt(self, stmt);
                    }
                }
                Stmt::Labeled(..) => {
                    self.out.set(PostOptFeatures::ASCII_LUT_CAND);
                    if !self.out.all_set() {
                        jsast::walk_stmt(self, stmt);
                    }
                }
                Stmt::Switch(_, cases) => {
                    if !self.out.has(PostOptFeatures::ASCII_LUT_CAND) {
                        let mut tests = 0usize;
                        for case in cases {
                            tests += case.tests().count();
                            if tests >= 6 {
                                self.out.set(PostOptFeatures::ASCII_LUT_CAND);
                                break;
                            }
                        }
                    }
                    if !self.out.all_set() {
                        jsast::walk_stmt(self, stmt);
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            let need_shim = !self.in_fn
                && !(self.out.has(PostOptFeatures::UNWINDOW)
                    && self.out.has(PostOptFeatures::ARRAY_REF));
            let need_lut = !self.out.has(PostOptFeatures::ASCII_LUT_CAND);
            if !need_shim && !need_lut {
                return;
            }
            match expr {
                Expr::Ident(_)
                | Expr::Num(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Null
                | Expr::Undefined
                | Expr::BigInt(_)
                | Expr::Raw(_) => {}
                Expr::Arrow(_, arrow_body) => {
                    if need_lut {
                        let prev = self.in_fn;
                        self.in_fn = true;
                        match arrow_body {
                            ArrowBody::Expr(e) => self.visit_expr(e),
                            ArrowBody::Block(stmts) => self.visit_stmts(stmts),
                        }
                        self.in_fn = prev;
                    }
                }
                Expr::Call(callee, _) => {
                    if need_shim {
                        if let Expr::Member(recv, prop) = callee.as_ref() {
                            if matches!(recv.as_ref(), Expr::Ident(id) if id == "__rt") {
                                if prop == ShimHelper::Unwindow.name() {
                                    self.out.set(PostOptFeatures::UNWINDOW);
                                } else if prop == ShimHelper::ArrayRef.name() {
                                    self.out.set(PostOptFeatures::ARRAY_REF);
                                }
                            }
                        }
                    }
                    if (!self.in_fn
                        && !(self.out.has(PostOptFeatures::UNWINDOW)
                            && self.out.has(PostOptFeatures::ARRAY_REF)))
                        || !self.out.has(PostOptFeatures::ASCII_LUT_CAND)
                    {
                        jsast::walk_expr(self, expr);
                    }
                }
                Expr::Binary(op @ (BinOp::And | BinOp::Or), l, r) => {
                    if need_lut
                        && (matches!(l.as_ref(), Expr::Binary(lop, _, _) if lop == op)
                            || matches!(r.as_ref(), Expr::Binary(rop, _, _) if rop == op))
                    {
                        self.out.set(PostOptFeatures::ASCII_LUT_CAND);
                    }
                    if (!self.in_fn
                        && !(self.out.has(PostOptFeatures::UNWINDOW)
                            && self.out.has(PostOptFeatures::ARRAY_REF)))
                        || !self.out.has(PostOptFeatures::ASCII_LUT_CAND)
                    {
                        jsast::walk_expr(self, expr);
                    }
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut scanner = Scanner {
        in_fn: false,
        out: PostOptFeatures::default(),
    };
    scanner.visit_stmts(body);
    scanner.out
}

/// Entry point called from `function::finish` on a lowered `Stmt::FunctionDecl`.
///
/// Returns `true` if any pass modified expressions/statements in a way that may expose follow-up
/// `fn_opt` cleanups.
#[cfg(test)]
pub(super) fn run_speed_post_opts_with_mode(
    decl: &mut Stmt,
    mode: PostOptMode,
    immutable_slices: &HashSet<String>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    let facts = loop_opt::ImmutableSliceFacts {
        descriptors: immutable_slices.clone(),
        ..loop_opt::ImmutableSliceFacts::default()
    };
    run_speed_post_opts_with_slice_facts(decl, mode, &facts, readonly_callees)
}

pub(super) fn run_speed_post_opts_with_slice_facts(
    decl: &mut Stmt,
    mode: PostOptMode,
    slice_facts: &loop_opt::ImmutableSliceFacts,
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> bool {
    let Stmt::FunctionDecl {
        name, params, body, ..
    } = decl
    else {
        return false;
    };
    let (mut local_names, uninit_locals) = collect_fn_locals(params, body);

    // 1. Fold constant expressions, constant array indexing, single-assign literal propagation,
    //    redundant fresh-array `.slice()` calls, and constant switches.
    let mut changed = crate::profile::time("post_opt.fold_const", || {
        dce_copy::fold_constants_and_switches_with_slices(
            body,
            &uninit_locals,
            &local_names,
            &slice_facts.descriptors,
        )
    });

    // 1a. Propagate straight-line local copy chains (e.g. `s = g; w = s.$b[s.$o]` -> `w = g.$b[g.$o]`)
    //     so pre-LICM slot deref fusion and LICM see unaliased slot/member roots directly, then
    //     collapse identical-key computed member accesses and fuse non-escaping local slot-offset
    //     derefs (`u === 0 ? s : { $b, $o: ... + u }; v.$b[v.$o]` -> `B[O + u]`).
    changed |= crate::profile::time("post_opt.copy_prop_pre", || {
        dce_copy::propagate_straight_line_copy_chains(body, &local_names)
    });
    changed |= crate::profile::time("post_opt.same_key", || {
        dce_copy::fold_identical_key_member_access(body, &local_names)
            | dce_copy::cse_straight_line_index_loads(body, &local_names)
    });
    let slot_deref_changed = crate::profile::time("post_opt.slot_deref", || {
        dce_copy::fuse_local_slot_offset_derefs_with_slices(
            body,
            &local_names,
            &slice_facts.descriptors,
        )
    });
    changed |= slot_deref_changed;
    changed |= crate::profile::time("post_opt.nullable_field_slot", || {
        dce_copy::fuse_nullable_field_ref_slots(body, &local_names)
    });

    let speed_first = mode == PostOptMode::SpeedFirst;
    let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();
    let features = scan_post_opt_features(body);

    // 1b. Elide `.subarray(0, N)` view allocations on full-buffer `raw_array_to_ref` window slots.
    //     Runs in both `SizeFirst` and `SpeedFirst` so downstream LICM also hoists the zero-alloc form.
    if features.has(PostOptFeatures::ARRAY_REF) {
        changed |= crate::profile::time("post_opt.raw_array_subarray", || {
            dce_copy::elide_full_length_raw_array_subarray(body)
        });
    }

    // 2. Hoist loop-invariant property loads across cold diverging calls (LICM).
    let mut hoisted = false;
    if speed_first
        && features.has(PostOptFeatures::LOOP)
        && !crate::opt::pass_config::PassGroupMask::disabled_from_env()
            .contains(crate::opt::pass_config::PassGroup::LoopOpt)
        && crate::opt::bisect::enabled("loop_opt", name.as_str())
    {
        hoisted = crate::profile::time("post_opt.hoist_props", || {
            loop_opt::hoist_loop_invariant_props_with_facts(
                body,
                &mut local_names,
                &mut extra_decls,
                slice_facts,
                readonly_callees,
            )
        });
        changed |= hoisted;
    }

    if !extra_decls.is_empty() {
        prepend_decls(body, std::mem::take(&mut extra_decls));
        changed = true;
    }

    // 2b. Inline zero-alloc `$w` fast path for remaining non-hoisted `__rt.unwindow` accesses.
    if speed_first && features.has(PostOptFeatures::UNWINDOW) {
        changed |= crate::profile::time("post_opt.unwindow_fast", || {
            dce_copy::inline_unwindow_fast_path(body, &local_names)
        });
    }

    // 3. Clean up dead pure expression statements, redundant entry `x = void 0;` assignments,
    //    and dead pure local assignments / single-write copies inside loops.
    changed |= crate::profile::time("post_opt.dead_pure_stmts", || {
        dce_copy::propagate_straight_line_copy_chains(body, &local_names)
            | dce_copy::drop_dead_pure_expr_stmts(body, &local_names)
            | dce_copy::drop_redundant_entry_undef_assigns(body, &uninit_locals)
    });
    let mut ran_post_fold = false;
    if features.has(PostOptFeatures::LOOP) {
        let loop_copies_changed = crate::profile::time("post_opt.cleanup_loop_copies", || {
            dce_copy::cleanup_dead_local_assigns(body, &local_names)
        });
        if loop_copies_changed {
            changed = true;
            ran_post_fold = true;
            // Single-write loop copy substitution (`p = obj; q = "field"` -> `obj["field"]`)
            // can expose dead write-only fields, fresh TypedArray zero-fill loops, and
            // single-field object wrappers that Step 1 could not see before substitution.
            changed |= crate::profile::time("post_opt.fold_const_post_copy", || {
                dce_copy::fold_constants_and_switches_with_slices(
                    body,
                    &uninit_locals,
                    &local_names,
                    &slice_facts.descriptors,
                )
            });
        }
    }

    // 3b. Sink single-use 1-byte pointer-offset `{ $b, $o [, $s] }` allocations into cold `else`
    //     fallbacks of guarded byte `copy_nonoverlapping` / `read_unaligned` fast paths, fuse any
    //     remaining LICM-exposed local slot-offset derefs, and sink cold `{ $b, $o }` slot
    //     allocations into single escaping `if` arms.
    let mut post_licm_slot_changed = false;
    if speed_first && features.has(PostOptFeatures::LOOP) {
        post_licm_slot_changed = crate::profile::time("post_opt.slot_deref_post_licm", || {
            dce_copy::fuse_local_slot_offset_derefs_with_slices(
                body,
                &local_names,
                &slice_facts.descriptors,
            )
        });
        changed |= post_licm_slot_changed;
    }
    if post_licm_slot_changed {
        changed |= crate::profile::time("post_opt.copy_prop_post_slot", || {
            dce_copy::propagate_straight_line_copy_chains(body, &local_names)
        });
        // Post-LICM nullable slot elision can remove the only unsafe dynamic index (`g.$b[g.$o]`)
        // that forced a mid-loop scalar-counter spill (`f.pos = $lp_0;`). Re-run `hoist_props`
        // once so bracketed counter spill pruning can drop those now-redundant mid-loop stores.
        if hoisted
            && speed_first
            && features.has(PostOptFeatures::LOOP)
            && !crate::opt::pass_config::PassGroupMask::disabled_from_env()
                .contains(crate::opt::pass_config::PassGroup::LoopOpt)
            && crate::opt::bisect::enabled("loop_opt", name.as_str())
        {
            changed |= crate::profile::time("post_opt.hoist_props_post_slot", || {
                loop_opt::hoist_loop_invariant_props_with_facts(
                    body,
                    &mut local_names,
                    &mut extra_decls,
                    slice_facts,
                    readonly_callees,
                )
            });
            if !extra_decls.is_empty() {
                prepend_decls(body, std::mem::take(&mut extra_decls));
                changed = true;
            }
        }
    }
    if (slot_deref_changed || hoisted || post_licm_slot_changed) && !ran_post_fold {
        changed |= crate::profile::time("post_opt.fold_post_licm", || {
            fold::fold_stmt_list_with_slices(body, &local_names, None, &slice_facts.descriptors)
        });
    }
    if hoisted || post_licm_slot_changed {
        changed |= crate::profile::time("post_opt.same_key_post_licm", || {
            dce_copy::cse_straight_line_index_loads(body, &local_names)
        });
    }
    changed |= crate::profile::time("post_opt.ephemeral_box", || {
        dce_copy::collapse_overwritten_ephemeral_rt_box(params, body)
    });
    if speed_first && features.has(PostOptFeatures::IF) {
        changed |= crate::profile::time("post_opt.sink_byte_offset", || {
            dce_copy::sink_guarded_byte_offset_allocs(body, &local_names)
        });
        changed |= crate::profile::time("post_opt.sink_cold_slot", || {
            dce_copy::sink_cold_slot_allocs(body, &local_names)
        });
    }

    // 4. Lower dense ASCII byte membership (`>= 6` byte constants in `0..=255` tested against a
    //    proven-numeric value) into a 128- or 256-byte `Uint8Array` LUT.
    if speed_first
        && (features.has(PostOptFeatures::LOOP) || features.has(PostOptFeatures::ASCII_LUT_CAND))
        && !local_names.contains("Uint8Array")
    {
        crate::profile::time("post_opt.ascii_luts", || {
            switch_lut::lower_dense_ascii_luts(body);
        });
    }

    // 5. Lower chained string/integer equality `if / else if` and guard chains (`>= 4` arms on
    //    the same pure identifier) into `switch (x)`.
    if features.has(PostOptFeatures::IF) {
        crate::profile::time("post_opt.chained_eq", || {
            switch_lut::lower_chained_eq_to_switch(body);
        });
    }

    changed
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

fn prepend_decls(body: &mut Vec<Stmt>, extra: Vec<(String, Option<Expr>)>) {
    if let Some(Stmt::Lets(existing)) = body.first_mut() {
        existing.extend(extra);
    } else {
        body.insert(0, jsast::lets(extra));
    }
}
