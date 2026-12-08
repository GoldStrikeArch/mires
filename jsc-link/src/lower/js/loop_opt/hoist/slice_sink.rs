//! Clean `bstr_bytes` slice-wrapper simplification and single-arm speculative loop statement sinking.

use std::collections::{HashMap, HashSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut};

use crate::lower::js::ast_util::{
    any_local_expr_in_stmts, collect_written_idents_expr, collect_written_idents_stmts_with,
    count_ident_reads_stmts, exact_u32, expr_has_call, expr_has_side_effect,
    expr_mentions_any_local_ident, expr_reads_ident, rt_shim_call, scan_local_rw_usage,
    stmts_read_ident, WriteScanMode,
};
use crate::lower::js::loop_opt::util::{
    collect_any_prop_name_writes_expr, collect_any_prop_name_writes_stmts, expr_has_non_panic_call,
    stmts_have_non_panic_call,
};

// =================================================================================================
// Clean `bstr_bytes` Slice-Wrapper Simplification & Single-Arm Loop Statement Sinking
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

pub(super) fn split_seq_stmts_in_block(block: &mut Vec<Stmt>) {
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
            i += n;
            continue;
        }
        match &mut block[i] {
            Stmt::If(_, a, b) => {
                split_seq_stmts_in_block(a);
                if let Some(eb) = b {
                    split_seq_stmts_in_block(eb);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                split_seq_stmts_in_block(b);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    split_seq_stmts_in_block(b);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    split_seq_stmts_in_block(c.body_mut());
                }
            }
            _ => {}
        }
        i += 1;
    }
}

pub(super) fn match_slice_obj_fields(expr: &Expr) -> Option<(&Expr, &Expr, Option<&Expr>)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() < 2 || entries.len() > 4 {
        return None;
    }
    let mut buf = None;
    let mut off = None;
    let mut len = None;
    for (k, v) in entries {
        if k == mires_jsast::ptr::BUF {
            buf = Some(v);
        } else if k == mires_jsast::ptr::OFF {
            off = Some(v);
        } else if k == mires_jsast::ptr::LEN {
            len = Some(v);
        } else if k != mires_jsast::ptr::SCALE {
            return None;
        }
    }
    Some((buf?, off?, len))
}

pub(super) fn is_bstr_bytes_call(expr: &Expr) -> bool {
    matches!(
        rt_shim_call(expr),
        Some((ShimHelper::BstrBytes | ShimHelper::BstrBytesConst, _))
    )
}

/// Checks if `expr` is a clean slice expression given currently known `clean_slices` and
/// `clean_bufs` sets.
pub(super) fn is_clean_slice_expr(
    expr: &Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
) -> bool {
    if is_bstr_bytes_call(expr) {
        return true;
    }
    if let Expr::Ident(id) = expr {
        return clean_slices.contains(id);
    }
    if let Some((buf, _, _)) = match_slice_obj_fields(expr) {
        return is_clean_buf_expr(buf, clean_slices, clean_bufs);
    }
    if let Expr::Cond(_, t, e) = expr {
        return is_clean_slice_expr(t, clean_slices, clean_bufs)
            && is_clean_slice_expr(e, clean_slices, clean_bufs);
    }
    if let Some((helper, args)) = rt_shim_call(expr) {
        if matches!(helper, ShimHelper::Sfp | ShimHelper::SliceFromParts) {
            // `slice_from_parts(p, len, 1)` or `sfp(p, len)`: clean if `p` is clean and byte arg
            // is absent or `1` (u8 byte slice).
            return match args {
                [ArgOrElem::Value(a0), ArgOrElem::Value(_)] => {
                    is_clean_slice_expr(a0, clean_slices, clean_bufs)
                }
                [ArgOrElem::Value(a0), ArgOrElem::Value(_), ArgOrElem::Value(a2)] => {
                    exact_u32(a2) == Some(1) && is_clean_slice_expr(a0, clean_slices, clean_bufs)
                }
                _ => false,
            };
        }
        if helper == ShimHelper::ByteSliceRef {
            if let [ArgOrElem::Value(a0)] = args {
                return is_clean_slice_expr(a0, clean_slices, clean_bufs);
            }
        }
    }
    false
}

pub(super) fn is_clean_buf_expr(
    expr: &Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Ident(id) => clean_bufs.contains(id),
        Expr::Member(obj, prop) if prop == mires_jsast::ptr::BUF => {
            is_clean_slice_expr(obj, clean_slices, clean_bufs)
        }
        _ => false,
    }
}

/// Identifies local slice variables rooted at `__rt.bstr_bytes` / `__rt.bstr_bytes_const` whose
/// underlying `$b` buffer is guaranteed to be a plain `Uint8Array` (never a scaled pointer, wide
/// byte view, dangling address, or freed heap block), then simplifies `__rt.slice_from_parts(..., 1)`,
/// `__rt.sfp(...)`, and `__rt.byte_slice_ref(...)` inside loops into direct object literals and
/// scalarizes immediate `.$b`/`$o`/`$l` field reads on those literals.
pub(super) fn simplify_clean_bstr_slice_ops(stmts: &mut [Stmt], local_names: &HashSet<String>) {
    // Quick bail if the function never calls `bstr_bytes`/`bstr_bytes_const`.
    let mut has_bstr_bytes = false;
    struct BstrCheck<'a>(&'a mut bool);
    impl Visit for BstrCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !*self.0 && !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if *self.0 || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if is_bstr_bytes_call(expr) {
                *self.0 = true;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    BstrCheck(&mut has_bstr_bytes).visit_stmts(stmts);
    if !has_bstr_bytes {
        return;
    }

    // Flatten top-level `Expr::Seq` statements inside loops first so `A = ..., B = ...;` and
    // `(ax = O, ay = Q), C = ...;` are clean individual statements.
    for stmt in stmts.iter_mut() {
        if let Some(lp) = stmt.as_loop_mut() {
            split_seq_stmts_in_block(lp.body);
        } else {
            struct LoopSplitter;
            impl VisitMut for LoopSplitter {
                fn visit_stmt_mut(&mut self, s: &mut Stmt) {
                    if matches!(s, Stmt::FunctionDecl { .. }) {
                        return;
                    }
                    if let Some(lp) = s.as_loop_mut() {
                        split_seq_stmts_in_block(lp.body);
                        return;
                    }
                    jsast::walk_stmt_mut(self, s);
                }
                fn visit_expr_mut(&mut self, _: &mut Expr) {}
            }
            LoopSplitter.visit_stmt_mut(stmt);
        }
    }

    // Collect every assignment to every local variable across the function and track any property
    // mutations (`x.$b = ...`, `x.$s = ...`).
    let mut writes: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut prop_mutated: HashSet<String> = HashSet::new();
    struct WriteScan<'a> {
        writes: &'a mut HashMap<String, Vec<Expr>>,
        prop_mutated: &'a mut HashSet<String>,
    }
    impl Visit for WriteScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => return,
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    self.writes.entry(n.clone()).or_default().push(rhs.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.writes.entry(n.clone()).or_default().push(rhs.clone());
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Assign(lhs, rhs) => match lhs {
                    AssignTarget::Ident(n) => {
                        self.writes
                            .entry(n.clone())
                            .or_default()
                            .push(rhs.as_ref().clone());
                    }
                    AssignTarget::Member(obj, _) => {
                        if let Expr::Ident(n) = obj.as_ref() {
                            self.prop_mutated.insert(n.clone());
                        }
                    }
                    AssignTarget::Index(..) => {}
                },
                Expr::CompoundAssign(_, lhs, _) => match lhs {
                    AssignTarget::Ident(n) => {
                        self.prop_mutated.insert(n.clone());
                    }
                    AssignTarget::Member(obj, _) => {
                        if let Expr::Ident(n) = obj.as_ref() {
                            self.prop_mutated.insert(n.clone());
                        }
                    }
                    AssignTarget::Index(..) => {}
                },
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    WriteScan {
        writes: &mut writes,
        prop_mutated: &mut prop_mutated,
    }
    .visit_stmts(stmts);

    // Greatest fixed point: keep only locals in `local_names` (not prop-mutated) whose EVERY
    // assignment is a clean slice or clean buffer expression.
    let mut clean_slices: HashSet<String> = writes
        .keys()
        .filter(|k| local_names.contains(*k) && !prop_mutated.contains(*k))
        .cloned()
        .collect();
    let mut clean_bufs: HashSet<String> = clean_slices.clone();
    loop {
        let next_slices: HashSet<String> = clean_slices
            .iter()
            .filter(|k| {
                writes.get(*k).is_some_and(|ws| {
                    !ws.is_empty()
                        && ws
                            .iter()
                            .all(|e| is_clean_slice_expr(e, &clean_slices, &clean_bufs))
                })
            })
            .cloned()
            .collect();
        let next_bufs: HashSet<String> = clean_bufs
            .iter()
            .filter(|k| {
                writes.get(*k).is_some_and(|ws| {
                    !ws.is_empty()
                        && ws
                            .iter()
                            .all(|e| is_clean_buf_expr(e, &next_slices, &clean_bufs))
                })
            })
            .cloned()
            .collect();
        let changed =
            next_slices.len() != clean_slices.len() || next_bufs.len() != clean_bufs.len();
        clean_slices = next_slices;
        clean_bufs = next_bufs;
        if !changed {
            break;
        }
    }

    // Least-fixed-point reachability check: ensure every surviving clean slice/buf is actually
    // rooted at a `bstr_bytes` / `bstr_bytes_const` call (ruling out self-referential empty cycles).
    let mut rooted_slices: HashSet<String> = HashSet::new();
    let mut rooted_bufs: HashSet<String> = HashSet::new();
    loop {
        let mut grew = false;
        for k in &clean_slices {
            if !rooted_slices.contains(k)
                && writes.get(k).is_some_and(|ws| {
                    ws.iter()
                        .any(|e| is_clean_slice_expr(e, &rooted_slices, &rooted_bufs))
                })
            {
                rooted_slices.insert(k.clone());
                grew = true;
            }
        }
        for k in &clean_bufs {
            if !rooted_bufs.contains(k)
                && writes.get(k).is_some_and(|ws| {
                    ws.iter()
                        .any(|e| is_clean_buf_expr(e, &rooted_slices, &rooted_bufs))
                })
            {
                rooted_bufs.insert(k.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    clean_slices.retain(|k| rooted_slices.contains(k));
    clean_bufs.retain(|k| rooted_bufs.contains(k));
    if clean_slices.is_empty() {
        return;
    }

    // Rewrite clean `slice_from_parts`/`sfp`/`byte_slice_ref` calls and scalarize immediate
    // slice-object field reads inside loops.
    struct LoopCleanRewriter<'a> {
        clean_slices: &'a HashSet<String>,
        clean_bufs: &'a HashSet<String>,
    }
    impl VisitMut for LoopCleanRewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                let mut fields: HashMap<String, (Expr, Expr, Option<Expr>)> = HashMap::new();
                simplify_clean_slice_block(
                    lp.body,
                    self.clean_slices,
                    self.clean_bufs,
                    &mut fields,
                );
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    LoopCleanRewriter {
        clean_slices: &clean_slices,
        clean_bufs: &clean_bufs,
    }
    .visit_stmts_mut(stmts);
}

pub(super) fn is_cheap_slice_field_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) => true,
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            matches!(l.as_ref(), Expr::Ident(_) | Expr::Num(_))
                && matches!(r.as_ref(), Expr::Ident(_) | Expr::Num(_))
        }
        Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if exact_u32(r) == Some(0) => {
            is_cheap_slice_field_expr(l)
        }
        _ => false,
    }
}

pub(super) fn resolve_clean_ptr_parts(
    ptr: &Expr,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) -> Option<(Expr, Expr)> {
    match ptr {
        Expr::Ident(id) => {
            if let Some((b, o, _)) = fields.get(id) {
                return Some((b.clone(), o.clone()));
            }
            Some((
                jsast::member(jsast::id(id), mires_jsast::ptr::BUF),
                jsast::member(jsast::id(id), mires_jsast::ptr::OFF),
            ))
        }
        Expr::Cond(cond, t, e) => {
            let zero_var = match cond.as_ref() {
                Expr::Binary(BinOp::StrictEq, l, r) if exact_u32(r) == Some(0) => Some(l.as_ref()),
                Expr::Binary(BinOp::StrictEq, l, r) if exact_u32(l) == Some(0) => Some(r.as_ref()),
                _ => None,
            }?;
            let (bt, ot) = resolve_clean_ptr_parts(t, fields)?;
            let (be, oe) = resolve_clean_ptr_parts(e, fields)?;
            if bt != be {
                return None;
            }
            // `d === 0 ? { $b: ao, $o: aq } : { $b: ao, $o: aq + d }` -> `(ao, aq + d)`.
            let matches_add = matches!(
                &oe,
                Expr::Binary(BinOp::Add, l, r)
                    if (l.as_ref() == &ot && r.as_ref() == zero_var)
                        || (r.as_ref() == &ot && l.as_ref() == zero_var)
            );
            if matches_add {
                Some((be, oe))
            } else {
                None
            }
        }
        other => {
            let (b, o, _) = match_slice_obj_fields(other)?;
            let mut b_res = b.clone();
            let mut o_res = o.clone();
            subst_slice_fields_expr(&mut b_res, fields);
            subst_slice_fields_expr(&mut o_res, fields);
            Some((b_res, o_res))
        }
    }
}

pub(super) struct SliceFieldSub<'a>(&'a HashMap<String, (Expr, Expr, Option<Expr>)>);
impl VisitMut for SliceFieldSub<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if matches!(e, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Member(obj, prop) = e {
            if let Expr::Ident(id) = obj.as_ref() {
                if let Some((b, o, l)) = self.0.get(id) {
                    if prop == mires_jsast::ptr::BUF && is_cheap_slice_field_expr(b) {
                        *e = b.clone();
                        return;
                    }
                    if prop == mires_jsast::ptr::OFF && is_cheap_slice_field_expr(o) {
                        *e = o.clone();
                        return;
                    }
                    if prop == mires_jsast::ptr::LEN {
                        if let Some(len_e) = l {
                            if is_cheap_slice_field_expr(len_e) {
                                *e = len_e.clone();
                                return;
                            }
                        }
                    }
                }
            }
        }
        jsast::walk_expr_mut(self, e);
    }
}

pub(super) fn subst_slice_fields_expr(
    expr: &mut Expr,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) {
    SliceFieldSub(fields).visit_expr_mut(expr);
}

pub(super) fn subst_slice_fields_assign_target(
    target: &mut AssignTarget,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) {
    SliceFieldSub(fields).visit_assign_target_mut(target);
}

pub(super) fn simplify_clean_slice_expr(
    expr: &mut Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) {
    // 1. Simplify `__rt.byte_slice_ref(x)` -> `x` when `x` is clean.
    if let Some((ShimHelper::ByteSliceRef, [ArgOrElem::Value(arg0)])) = rt_shim_call(expr) {
        if is_clean_slice_expr(arg0, clean_slices, clean_bufs) {
            let mut inner = arg0.clone();
            simplify_clean_slice_expr(&mut inner, clean_slices, clean_bufs, fields);
            *expr = inner;
            return;
        }
    }
    // 2. Simplify `__rt.slice_from_parts(p, len, 1)` / `__rt.sfp(p, len)` -> `{ $b, $o, $l }`.
    if let Some((helper, args)) = rt_shim_call(expr) {
        let matched_pair = match (helper, args) {
            (
                ShimHelper::Sfp | ShimHelper::SliceFromParts,
                [ArgOrElem::Value(a0), ArgOrElem::Value(a1)],
            ) => Some((a0, a1)),
            (
                ShimHelper::SliceFromParts,
                [ArgOrElem::Value(a0), ArgOrElem::Value(a1), ArgOrElem::Value(a2)],
            ) if exact_u32(a2) == Some(1) => Some((a0, a1)),
            _ => None,
        };
        if let Some((a0, a1)) = matched_pair {
            if is_clean_slice_expr(a0, clean_slices, clean_bufs) {
                if let Some((b, o)) = resolve_clean_ptr_parts(a0, fields) {
                    let mut len = a1.clone();
                    subst_slice_fields_expr(&mut len, fields);
                    *expr = jsast::object_of(vec![
                        (mires_jsast::ptr::BUF, b),
                        (mires_jsast::ptr::OFF, o),
                        (mires_jsast::ptr::LEN, len),
                    ]);
                    return;
                }
            }
        }
    }
    // 3. Substitute tracked object-literal slice fields (`h.$b`, `u.$o`, `B.$l`, `C.$b`).
    subst_slice_fields_expr(expr, fields);
}

pub(super) fn invalidate_slice_fields(
    fields: &mut HashMap<String, (Expr, Expr, Option<Expr>)>,
    written: &str,
) {
    fields.remove(written);
    fields.retain(|_, (b, o, l)| {
        !expr_reads_ident(b, written)
            && !expr_reads_ident(o, written)
            && l.as_ref().is_none_or(|e| !expr_reads_ident(e, written))
    });
}

pub(super) fn simplify_clean_slice_block(
    stmts: &mut [Stmt],
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
    fields: &mut HashMap<String, (Expr, Expr, Option<Expr>)>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                simplify_clean_slice_expr(rhs, clean_slices, clean_bufs, fields);
                if let AssignTarget::Ident(dst) = lhs {
                    let dst = dst.clone();
                    let new_entry = match_slice_obj_fields(rhs).and_then(|(b, o, l)| {
                        (!expr_has_side_effect(b)
                            && !expr_has_side_effect(o)
                            && l.is_none_or(|e| !expr_has_side_effect(e))
                            && !expr_reads_ident(b, &dst)
                            && !expr_reads_ident(o, &dst)
                            && l.is_none_or(|e| !expr_reads_ident(e, &dst)))
                        .then(|| (b.clone(), o.clone(), l.cloned()))
                    });
                    if expr_has_non_panic_call(rhs) {
                        fields.clear();
                    }
                    invalidate_slice_fields(fields, &dst);
                    if let Some(entry) = new_entry {
                        fields.insert(dst, entry);
                    }
                } else {
                    subst_slice_fields_assign_target(lhs, fields);
                    fields.clear();
                }
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                simplify_clean_slice_expr(rhs, clean_slices, clean_bufs, fields);
                let n = n.clone();
                let new_entry = match_slice_obj_fields(rhs).and_then(|(b, o, l)| {
                    (!expr_has_side_effect(b)
                        && !expr_has_side_effect(o)
                        && l.is_none_or(|e| !expr_has_side_effect(e))
                        && !expr_reads_ident(b, &n)
                        && !expr_reads_ident(o, &n)
                        && l.is_none_or(|e| !expr_reads_ident(e, &n)))
                    .then(|| (b.clone(), o.clone(), l.cloned()))
                });
                if expr_has_non_panic_call(rhs) {
                    fields.clear();
                }
                invalidate_slice_fields(fields, &n);
                if let Some(entry) = new_entry {
                    fields.insert(n, entry);
                }
            }
            Stmt::If(c, then_b, else_b) => {
                subst_slice_fields_expr(c, fields);
                let mut t_fields = fields.clone();
                simplify_clean_slice_block(then_b, clean_slices, clean_bufs, &mut t_fields);
                if let Some(eb) = else_b {
                    let mut e_fields = fields.clone();
                    simplify_clean_slice_block(eb, clean_slices, clean_bufs, &mut e_fields);
                }
                let mut w = HashSet::new();
                collect_written_idents_stmts_with(then_b, &mut w, WriteScanMode::ALL);
                if let Some(eb) = else_b {
                    collect_written_idents_stmts_with(eb, &mut w, WriteScanMode::ALL);
                }
                if stmts_have_non_panic_call(then_b)
                    || else_b.as_deref().is_some_and(stmts_have_non_panic_call)
                {
                    fields.clear();
                } else {
                    for id in w {
                        invalidate_slice_fields(fields, &id);
                    }
                }
            }
            Stmt::Block(b) => simplify_clean_slice_block(b, clean_slices, clean_bufs, fields),
            Stmt::Labeled(_, inner) => {
                simplify_clean_slice_block(
                    std::slice::from_mut(inner.as_mut()),
                    clean_slices,
                    clean_bufs,
                    fields,
                );
            }
            Stmt::LoopForever(b) | Stmt::While(_, b) => {
                fields.clear();
                let mut inner_fields = HashMap::new();
                simplify_clean_slice_block(b, clean_slices, clean_bufs, &mut inner_fields);
            }
            Stmt::ExprStmt(e) => {
                subst_slice_fields_expr(e, fields);
                if expr_has_non_panic_call(e) {
                    fields.clear();
                }
            }
            _ => {
                fields.clear();
            }
        }
    }
}

/// Checks if `expr` is completely pure and non-throwing to sink into a branch (assuming no
/// referenced local or object property is mutated across the intervening statements).
pub(super) fn is_sinkable_pure_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::RawNum(_)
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
pub(super) fn sink_speculative_loop_stmts(stmts: &mut [Stmt], local_names: &HashSet<String>) {
    // First ensure `Expr::Seq` statements inside loops are split so `A = ..., B = ...;` can sink
    // `A` independently of `B`.
    struct SeqSplit;
    impl VisitMut for SeqSplit {
        fn visit_stmt_mut(&mut self, s: &mut Stmt) {
            if matches!(s, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = s.as_loop_mut() {
                split_seq_stmts_in_block(lp.body);
                return;
            }
            jsast::walk_stmt_mut(self, s);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    SeqSplit.visit_stmts_mut(stmts);

    let rw = scan_local_rw_usage(stmts, Some(local_names));
    if rw.has_raw {
        return;
    }
    let usage = rw.usage;

    struct LoopSinker<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, crate::lower::js::ast_util::LocalRwUsage>,
    }
    impl VisitMut for LoopSinker<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                sink_in_loop_block(lp.body, self.local_names, self.usage);
                return;
            }
            jsast::walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, _: &mut Expr) {}
    }
    LoopSinker {
        local_names,
        usage: &usage,
    }
    .visit_stmts_mut(stmts);

    // Final dead-pure-local sweep inside loops (cleaning up object literals like `h`, `v`, `B`
    // whose field reads were scalarized above and now have 0 remaining reads).
    let rw2 = scan_local_rw_usage(stmts, Some(local_names));
    if rw2.has_raw {
        return;
    }
    struct DeadPureSweep<'a> {
        local_names: &'a HashSet<String>,
        usage: &'a HashMap<String, crate::lower::js::ast_util::LocalRwUsage>,
    }
    impl DeadPureSweep<'_> {
        fn prune_block(&self, block: &mut Vec<Stmt>) {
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
        usage: &rw2.usage,
    }
    .visit_stmts_mut(stmts);
}

pub(super) fn sink_in_loop_block(
    block: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
    usage: &HashMap<String, crate::lower::js::ast_util::LocalRwUsage>,
) {
    let mut i = 0usize;
    while i < block.len() {
        if matches!(&block[i], Stmt::If(_, _, Some(_))) && i > 0 {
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
                sink_in_loop_block(then_b, local_names, usage);
                if let Some(eb) = else_b {
                    sink_in_loop_block(eb, local_names, usage);
                }
            }
            Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                sink_in_loop_block(b, local_names, usage);
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) | Stmt::LoopForever(b) | Stmt::While(_, b) => {
                    sink_in_loop_block(b, local_names, usage);
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    sink_in_loop_block(c.body_mut(), local_names, usage);
                }
            }
            _ => {}
        }
        i += 1;
    }
}
