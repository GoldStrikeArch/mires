//! Single-arm speculative loop statement sinking.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, AssignTarget, Expr, Stmt, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::ast_util::{
    any_local_expr_in_stmts, collect_written_idents_expr, collect_written_idents_stmts_with,
    count_ident_reads_stmts, expr_has_call, expr_mentions_any_local_ident, expr_reads_ident,
    rt_shim_call, scan_local_rw_usage, stmts_read_ident, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts, expr_has_non_panic_call,
    stmts_have_non_panic_call,
};

// =================================================================================================
// Single-Arm Loop Statement Sinking
// =================================================================================================

pub(super) fn flatten_seq_expr_into(expr: Expr, out: &mut Vec<Stmt>) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                flatten_seq_expr_into(item, out);
            }
        }
        other => out.push(Stmt::ExprStmt(other)),
    }
}

pub(super) fn split_seq_stmts_in_block(block: &mut Vec<Stmt>) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < block.len() {
        if matches!(&block[i], Stmt::ExprStmt(Expr::Seq(_))) {
            let Stmt::ExprStmt(seq_expr) = block.remove(i) else {
                unreachable!()
            };
            let mut expanded = Vec::new();
            flatten_seq_expr_into(seq_expr, &mut expanded);
            let n = expanded.len();
            block.splice(i..i, expanded);
            changed = true;
            i += n;
            continue;
        }
        match &mut block[i] {
            Stmt::If(_, a, b) => {
                changed |= split_seq_stmts_in_block(a);
                if let Some(eb) = b {
                    changed |= split_seq_stmts_in_block(eb);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                changed |= split_seq_stmts_in_block(b);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    changed |= split_seq_stmts_in_block(b);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    changed |= split_seq_stmts_in_block(c.body_mut());
                }
            }
            _ => {}
        }
        i += 1;
    }
    changed
}

/// Checks if `expr` is completely pure and non-throwing to sink into a branch (assuming no
/// referenced local or object property is mutated across the intervening statements).
pub(super) fn is_sinkable_pure_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Null
        | Expr::Undefined => true,
        Expr::Unary(_, inner) => is_sinkable_pure_rhs(inner),
        Expr::Binary(_, l, r) => is_sinkable_pure_rhs(l) && is_sinkable_pure_rhs(r),
        Expr::Cond(c, t, e) => {
            is_sinkable_pure_rhs(c) && is_sinkable_pure_rhs(t) && is_sinkable_pure_rhs(e)
        }
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_sinkable_pure_rhs(v)),
        Expr::Array(items) => items
            .iter()
            .all(|it| it.as_value().is_some_and(is_sinkable_pure_rhs)),
        // Member read on a pure base (`u.$b`, `C.$o`, `e.$l`) is pure when the base is non-null
        // (verified by caller or same-block def).
        Expr::Member(obj, prop) => {
            matches!(
                prop.as_str(),
                mires_jsast::ptr::BUF
                    | mires_jsast::ptr::OFF
                    | mires_jsast::ptr::LEN
                    | "buf"
                    | "len"
                    | "length"
            ) && is_sinkable_pure_rhs(obj)
        }
        _ => false,
    }
}

pub(super) fn expr_reads_any_member_or_index(expr: &Expr) -> bool {
    let mut hit = false;
    struct Check<'a>(&'a mut bool);
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.0 || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if matches!(e, Expr::Member(..) | Expr::Index(..)) {
                *self.0 = true;
                return;
            }
            jsast::walk_expr(self, e);
        }
    }
    Check(&mut hit).visit_expr(expr);
    hit
}

/// Returns `true` when `expr` reads any non-local identifier (module-scope globals such as
/// `$__mires_i64_hi`, flat-ABI spill registers `$r1..$rN`, or mutable `static` bindings) that
/// an intervening function call could overwrite.
pub(super) fn expr_reads_non_local_ident(expr: &Expr, local_names: &HashSet<String>) -> bool {
    let mut hit = false;
    struct Check<'a> {
        local_names: &'a HashSet<String>,
        hit: &'a mut bool,
    }
    impl Visit for Check<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.hit || matches!(e, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Ident(id) = e {
                if !self.local_names.contains(id)
                    && !matches!(
                        id.as_str(),
                        "undefined"
                            | "NaN"
                            | "Infinity"
                            | "Math"
                            | "Number"
                            | "BigInt"
                            | "Object"
                            | "Array"
                            | "String"
                            | "Boolean"
                            | "Symbol"
                            | "Uint8Array"
                            | "Int8Array"
                            | "Uint16Array"
                            | "Int16Array"
                            | "Uint32Array"
                            | "Int32Array"
                            | "Float32Array"
                            | "Float64Array"
                            | "BigInt64Array"
                            | "BigUint64Array"
                            | "DataView"
                            | "ArrayBuffer"
                            | "__rt"
                    )
                {
                    *self.hit = true;
                    return;
                }
            }
            jsast::walk_expr(self, e);
        }
    }
    Check {
        local_names,
        hit: &mut hit,
    }
    .visit_expr(expr);
    hit
}

pub(super) fn stmts_have_any_call(stmts: &[Stmt]) -> bool {
    any_local_expr_in_stmts(stmts, |e| {
        matches!(e, Expr::Call(..) | Expr::New(..) | Expr::Raw(_))
    })
}

/// Checks whether a speculative `__rt.slice_from_parts`/`__rt.sfp`/`__rt.byte_slice_ref` call is
/// dominated in side-effects by another call of the same kind in `between` on the same buffer.
pub(super) fn is_sinkable_speculative_slice_call(rhs: &Expr, between: &[Stmt]) -> bool {
    let Some((helper, args)) = rt_shim_call(rhs) else {
        return false;
    };
    if !matches!(
        helper,
        ShimHelper::SliceFromParts | ShimHelper::Sfp | ShimHelper::ByteSliceRef
    ) {
        return false;
    }
    if !args
        .iter()
        .all(|a| a.as_value().is_some_and(is_sinkable_pure_rhs))
    {
        return false;
    }
    // Check that `between` contains another `slice_from_parts`/`sfp`/`byte_slice_ref` call
    // (which validates any `$s` / `_blk_get` / `_view_sym` invariant on the buffer) without any
    // non-slice side-effecting call.
    let mut has_matching_call = false;
    let mut has_other_call = false;
    struct CallScan<'a> {
        want_helper: ShimHelper,
        has_matching: &'a mut bool,
        has_other: &'a mut bool,
    }
    impl Visit for CallScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(..) = expr {
                if let Some((h, _)) = rt_shim_call(expr) {
                    if h == self.want_helper
                        || (matches!(
                            self.want_helper,
                            ShimHelper::SliceFromParts | ShimHelper::Sfp
                        ) && matches!(h, ShimHelper::SliceFromParts | ShimHelper::Sfp))
                    {
                        *self.has_matching = true;
                    } else if !matches!(
                        h,
                        ShimHelper::SliceFromParts | ShimHelper::Sfp | ShimHelper::ByteSliceRef
                    ) {
                        *self.has_other = true;
                    }
                } else {
                    *self.has_other = true;
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    CallScan {
        want_helper: helper,
        has_matching: &mut has_matching_call,
        has_other: &mut has_other_call,
    }
    .visit_stmts(between);
    has_matching_call && !has_other_call
}

/// Sinks dead-on-hot-path speculative pure definitions and slice wrapper allocations (`split_at`,
/// `split_first`) inside loop bodies into the single `if`/`else` arm that actually consumes them,
/// and prunes newly-dead zero-read pure local assignments.
pub(super) fn sink_speculative_loop_stmts(
    stmts: &mut [Stmt],
    local_names: &HashSet<String>,
) -> bool {
    // First ensure `Expr::Seq` statements inside loops are split so `A = ..., B = ...;` can sink
    // `A` independently of `B`.
    let mut seq_changed = false;
    struct SeqSplit<'a>(&'a mut bool);
    impl VisitMut for SeqSplit<'_> {
        fn visit_stmt_mut(&mut self, s: &mut Stmt) {
            if matches!(s, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = s.as_loop_mut() {
                *self.0 |= split_seq_stmts_in_block(lp.body);
                return;
            }
            jsast::walk_stmt_mut(self, s);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    SeqSplit(&mut seq_changed).visit_stmts_mut(stmts);

    let rw = scan_local_rw_usage(stmts, Some(local_names));
    if rw.has_raw {
        return seq_changed;
    }

    let mut sunk_any = false;
    struct LoopSinker<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, crate::lower::js::ast_util::LocalRwUsage>,
        sunk_any: &'a mut bool,
    }
    impl VisitMut for LoopSinker<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                *self.sunk_any |= sink_in_loop_block(lp.body, self.local_names, self.usage);
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    LoopSinker {
        local_names,
        usage: &rw.usage,
        sunk_any: &mut sunk_any,
    }
    .visit_stmts_mut(stmts);

    // Final dead-pure-local sweep inside loops (cleaning up object literals like `h`, `v`, `B`
    // whose field reads were scalarized above and now have 0 remaining reads).
    // Reuse `rw.usage` when `LoopSinker` made no changes, avoiding a second full-function scan.
    let rescan;
    let final_usage = if sunk_any {
        rescan = scan_local_rw_usage(stmts, Some(local_names));
        if rescan.has_raw {
            return true;
        }
        &rescan.usage
    } else {
        &rw.usage
    };

    let has_dead_local = final_usage
        .iter()
        .any(|(k, u)| local_names.contains(k) && u.reads == 0 && !u.in_closure && !u.shadowed);
    if !has_dead_local {
        return seq_changed || sunk_any;
    }

    let mut pruned_any = false;
    struct DeadPureSweep<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, crate::lower::js::ast_util::LocalRwUsage>,
        pruned_any: &'a mut bool,
    }
    impl DeadPureSweep<'_> {
        fn prune_block(&mut self, block: &mut Vec<Stmt>) {
            let before = block.len();
            block.retain(|s| {
                if let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = s {
                    if self.local_names.contains(dst)
                        && is_sinkable_pure_rhs(rhs)
                        && !expr_reads_any_member_or_index(rhs)
                        && self
                            .usage
                            .get(dst)
                            .is_some_and(|u| u.reads == 0 && !u.in_closure && !u.shadowed)
                    {
                        return false;
                    }
                }
                true
            });
            if block.len() != before {
                *self.pruned_any = true;
            }
            for s in block.iter_mut() {
                match s {
                    Stmt::If(_, a, b) => {
                        self.prune_block(a);
                        if let Some(eb) = b {
                            self.prune_block(eb);
                        }
                    }
                    Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                        self.prune_block(b);
                    }
                    Stmt::Labeled(_, inner) => match inner.as_mut() {
                        Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                            self.prune_block(b);
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }
    impl VisitMut for DeadPureSweep<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                self.prune_block(lp.body);
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    DeadPureSweep {
        local_names,
        usage: final_usage,
        pruned_any: &mut pruned_any,
    }
    .visit_stmts_mut(stmts);
    seq_changed || sunk_any || pruned_any
}

pub(super) fn sink_in_loop_block(
    block: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    usage: &HashMap<String, crate::lower::js::ast_util::LocalRwUsage>,
) -> bool {
    let mut sunk_any = false;
    let mut i = 0usize;
    while i < block.len() {
        if matches!(&block[i], Stmt::If(_, _, Some(_)))
            && i > 0
            && block[..i].iter().any(|s| {
                matches!(
                    s,
                    Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), _))
                        if local_names.contains(dst)
                            && usage
                                .get(dst)
                                .is_some_and(|u| u.reads > 0 && !u.in_closure && !u.shadowed)
                )
            })
        {
            // Walk backwards from `i - 1` down to `0`, sinking any pure or dominated slice-wrapper
            // local definition whose ONLY reads in the entire function live inside one arm.
            let mut sunk_then_rev: Vec<Stmt> = Vec::new();
            let mut sunk_else_rev: Vec<Stmt> = Vec::new();
            let mut removed_indices: Vec<usize> = Vec::new();
            let mut kept_between: Vec<usize> = Vec::new();

            let (cond_clone, then_clone, else_clone) = match &block[i] {
                Stmt::If(c, t, Some(e)) => (c.clone(), t.clone(), e.clone()),
                _ => unreachable!(),
            };
            // Mutable working copies of arms so transitive chains (e.g. `az = C.$b` sunk first,
            // then `C = ...` becomes single-arm-only!) cascade in a single backwards pass.
            let mut then_work = then_clone;
            let mut else_work = else_clone;

            let mut k = i;
            while k > 0 {
                k -= 1;
                let sink_decision = (|| -> Option<bool> {
                    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) = &block[k]
                    else {
                        return None;
                    };
                    if !local_names.contains(dst) {
                        return None;
                    }
                    let u = usage.get(dst)?;
                    if u.in_closure || u.shadowed || u.reads == 0 {
                        return None;
                    }
                    // Every read of `dst` across the entire function must sit strictly inside ONE
                    // arm (`then_work` OR `else_work`) and NOT in `cond` or `kept_between`.
                    let reads_then = count_ident_reads_stmts(&then_work, dst);
                    let reads_else = count_ident_reads_stmts(&else_work, dst);
                    let target_is_then = if reads_then == u.reads && reads_else == 0 {
                        true
                    } else if reads_else == u.reads && reads_then == 0 {
                        false
                    } else {
                        return None;
                    };
                    // Also check `dst` is not read by `cond` or any kept statement between `k` and `i`.
                    if expr_reads_ident(&cond_clone, dst) {
                        return None;
                    }
                    let between: Vec<Stmt> = kept_between
                        .iter()
                        .rev()
                        .map(|&idx| block[idx].clone())
                        .collect();
                    if stmts_read_ident(&between, dst) {
                        return None;
                    }
                    let pure = is_sinkable_pure_rhs(rhs);
                    let dom_slice = !pure && is_sinkable_speculative_slice_call(rhs, &between);
                    if !pure && !dom_slice {
                        return None;
                    }
                    // Ensure neither `dst` itself (WAW hazard: e.g. `had_errors = false` sunk past
                    // an inner loop setting `had_errors = true`) nor any operand read by `rhs` is
                    // overwritten in `between` or `cond`.
                    let mut written_between = HashSet::new();
                    collect_written_idents_stmts_with(
                        &between,
                        &mut written_between,
                        WriteScanMode::ALL,
                    );
                    collect_written_idents_expr(&cond_clone, &mut written_between);
                    if written_between.contains(dst)
                        || expr_mentions_any_local_ident(rhs, &written_between)
                    {
                        return None;
                    }
                    if expr_reads_non_local_ident(rhs, local_names)
                        && (stmts_have_any_call(&between) || expr_has_call(&cond_clone))
                    {
                        return None;
                    }
                    if expr_reads_any_member_or_index(rhs) {
                        let mut prop_w = HashSet::new();
                        collect_any_prop_name_writes_stmts(&between, &mut prop_w);
                        collect_any_prop_name_writes_expr(&cond_clone, &mut prop_w);
                        if !prop_w.is_empty()
                            || stmts_have_non_panic_call(&between)
                            || expr_has_non_panic_call(&cond_clone)
                        {
                            return None;
                        }
                    }
                    Some(target_is_then)
                })();

                if let Some(target_is_then) = sink_decision {
                    let s = block[k].clone();
                    if target_is_then {
                        then_work.insert(0, s.clone());
                        sunk_then_rev.push(s);
                    } else {
                        else_work.insert(0, s.clone());
                        sunk_else_rev.push(s);
                    }
                    removed_indices.push(k);
                } else {
                    kept_between.push(k);
                }
            }

            if !removed_indices.is_empty() {
                sunk_any = true;
                if let Stmt::If(_, then_b, Some(else_b)) = &mut block[i] {
                    if !sunk_then_rev.is_empty() {
                        sunk_then_rev.reverse();
                        then_b.splice(0..0, sunk_then_rev);
                    }
                    if !sunk_else_rev.is_empty() {
                        sunk_else_rev.reverse();
                        else_b.splice(0..0, sunk_else_rev);
                    }
                }
                // `removed_indices` is already strictly descending (`i-1` down to `0`).
                let removed_count = removed_indices.len();
                for idx in removed_indices {
                    block.remove(idx);
                }
                i -= removed_count;
            }
        }

        // Recurse top-down into nested blocks so newly-sunk statements cascade into inner branches.
        match &mut block[i] {
            Stmt::If(_, then_b, else_b) => {
                sunk_any |= sink_in_loop_block(then_b, local_names, usage);
                if let Some(eb) = else_b {
                    sunk_any |= sink_in_loop_block(eb, local_names, usage);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                sunk_any |= sink_in_loop_block(b, local_names, usage);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    sunk_any |= sink_in_loop_block(b, local_names, usage);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    sunk_any |= sink_in_loop_block(c.body_mut(), local_names, usage);
                }
            }
            _ => {}
        }
        i += 1;
    }
    sunk_any
}
