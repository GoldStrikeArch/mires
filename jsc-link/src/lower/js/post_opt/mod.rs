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

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, Expr, Stmt};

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
pub(crate) use outline::outline_large_switch_arms;

/// Mode governing which post-lowering AST passes run on a `Stmt::FunctionDecl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PostOptMode {
    /// Inline / ABI cost-pricing trial: run only cheap constant/switch folding.
    Probe,
    /// `Profile::ReleaseSize`: run size-shrinking and size-neutral cleanups, skipping
    /// code- or table-expanding speed passes (dense ASCII LUTs and speculative LICM hoisting).
    SizeFirst,
    /// `Profile::ReleaseSpeed` (and default optimized builds): run all JS-engine post-passes.
    SpeedFirst,
}

/// Entry point called from unit tests (runs all speed post-opts).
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

    // 1. Fold constant expressions, constant array indexing, single-assign literal propagation,
    //    redundant fresh-array `.slice()` calls, and constant switches.
    crate::profile::time("post_opt.fold_const", || {
        dce_copy::fold_constants_and_switches(body, &uninit_locals, &local_names);
    });

    if mode == PostOptMode::Probe {
        return;
    }
    let speed_first = mode == PostOptMode::SpeedFirst;
    let mut extra_decls: Vec<(String, Option<Expr>)> = Vec::new();

    // 1b. Elide `.subarray(0, N)` view allocations on full-buffer `raw_array_to_ref` window slots.
    //     Runs after inline pricing (`mode != Probe`) in both `SizeFirst` and `SpeedFirst` so
    //     downstream LICM also hoists the zero-alloc form.
    crate::profile::time("post_opt.raw_array_subarray", || {
        dce_copy::elide_full_length_raw_array_subarray(body);
    });

    // 2. Hoist loop-invariant property loads across cold diverging calls (LICM).
    if speed_first && !super::PassGroup::LoopOpt.is_disabled() {
        crate::profile::time("post_opt.hoist_props", || {
            loop_opt::hoist_loop_invariant_props(
                body,
                &mut local_names,
                &mut extra_decls,
                immutable_slices,
            );
        });
    }

    // 2b. Inline zero-alloc `$w` fast path for remaining non-hoisted `__rt.unwindow` accesses.
    if speed_first {
        crate::profile::time("post_opt.unwindow_fast", || {
            dce_copy::inline_unwindow_fast_path(body);
        });
    }

    // 3. Clean up dead pure local assignments and single-write copies inside loops.
    crate::profile::time("post_opt.cleanup_loop_copies", || {
        dce_copy::cleanup_dead_local_assigns(body, &local_names);
    });

    // 4. Lower dense ASCII byte membership (`>= 6` byte constants in `0..=255` tested against a
    //    proven-numeric value) into a 128- or 256-byte `Uint8Array` LUT.
    if speed_first && !local_names.contains("Uint8Array") {
        crate::profile::time("post_opt.ascii_luts", || {
            switch_lut::lower_dense_ascii_luts(body);
        });
    }

    // 5. Lower chained string/integer equality `if / else if` and guard chains (`>= 4` arms on
    //    the same pure identifier) into `switch (x)`.
    crate::profile::time("post_opt.chained_eq", || {
        switch_lut::lower_chained_eq_to_switch(body);
    });

    if !extra_decls.is_empty() {
        prepend_decls(body, extra_decls);
    }
}

/// Minimal post-SROA constant folding for throwaway inline-sizing probes when JS SROA changed
/// the declaration.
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

fn prepend_decls(body: &mut Vec<Stmt>, extra: Vec<(String, Option<Expr>)>) {
    if let Some(Stmt::Lets(existing)) = body.first_mut() {
        existing.extend(extra);
    } else {
        body.insert(0, jsast::lets(extra));
    }
}
