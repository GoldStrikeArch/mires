//! Clean `bstr_bytes` slice-wrapper simplification and single-arm speculative loop statement sinking.

use std::collections::{HashMap, HashSet};

use mires_jsast::jsast::{self, ArgOrElem, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut};
use mires_runtime::rt_helper::ShimHelper;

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
pub(super) fn is_clean_slice_expr<S>(
    expr: &Expr,
    clean_slices: &HashSet<S>,
    clean_bufs: &HashSet<S>,
) -> bool
where
    S: std::borrow::Borrow<str> + Eq + std::hash::Hash,
{
    if is_bstr_bytes_call(expr) {
        return true;
    }
    if let Expr::Ident(id) = expr {
        return clean_slices.contains(id.as_str());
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

pub(super) fn is_clean_buf_expr<S>(
    expr: &Expr,
    clean_slices: &HashSet<S>,
    clean_bufs: &HashSet<S>,
) -> bool
where
    S: std::borrow::Borrow<str> + Eq + std::hash::Hash,
{
    match expr {
        Expr::Ident(id) => clean_bufs.contains(id.as_str()),
        Expr::Member(obj, prop) if prop == mires_jsast::ptr::BUF => {
            is_clean_slice_expr(obj, clean_slices, clean_bufs)
        }
        _ => false,
    }
}

fn scan_borrowed_writes_stmts<'a>(
    stmts: &'a [Stmt],
    writes: &mut HashMap<&'a str, Vec<&'a Expr>>,
    prop_mutated: &mut HashSet<&'a str>,
) {
    for stmt in stmts {
        scan_borrowed_writes_stmt(stmt, writes, prop_mutated);
    }
}

fn scan_borrowed_writes_stmt<'a>(
    stmt: &'a Stmt,
    writes: &mut HashMap<&'a str, Vec<&'a Expr>>,
    prop_mutated: &mut HashSet<&'a str>,
) {
    match stmt {
        Stmt::FunctionDecl { .. }
        | Stmt::Import { .. }
        | Stmt::Comment(_)
        | Stmt::Loc(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Return(None) => {}
        Stmt::Let(n, init) => {
            if let Some(rhs) = init {
                writes.entry(n.as_str()).or_default().push(rhs);
                scan_borrowed_writes_expr(rhs, writes, prop_mutated);
            }
        }
        Stmt::Const(n, rhs) => {
            writes.entry(n.as_str()).or_default().push(rhs);
            scan_borrowed_writes_expr(rhs, writes, prop_mutated);
        }
        Stmt::Lets(decls) => {
            for (n, init) in decls {
                if let Some(rhs) = init {
                    writes.entry(n.as_str()).or_default().push(rhs);
                    scan_borrowed_writes_expr(rhs, writes, prop_mutated);
                }
            }
        }
        Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
            scan_borrowed_writes_expr(e, writes, prop_mutated);
        }
        Stmt::If(c, a, b) => {
            scan_borrowed_writes_expr(c, writes, prop_mutated);
            scan_borrowed_writes_stmts(a, writes, prop_mutated);
            if let Some(eb) = b {
                scan_borrowed_writes_stmts(eb, writes, prop_mutated);
            }
        }
        Stmt::While(c, b) => {
            scan_borrowed_writes_expr(c, writes, prop_mutated);
            scan_borrowed_writes_stmts(b, writes, prop_mutated);
        }
        Stmt::LoopForever(b) | Stmt::Block(b) => {
            scan_borrowed_writes_stmts(b, writes, prop_mutated);
        }
        Stmt::Labeled(_, inner) => scan_borrowed_writes_stmt(inner, writes, prop_mutated),
        Stmt::Switch(d, cases) => {
            scan_borrowed_writes_expr(d, writes, prop_mutated);
            for c in cases {
                for t in c.tests() {
                    scan_borrowed_writes_expr(t, writes, prop_mutated);
                }
                scan_borrowed_writes_stmts(c.body(), writes, prop_mutated);
            }
        }
        Stmt::TryCatch { body, handler, .. } => {
            scan_borrowed_writes_stmts(body, writes, prop_mutated);
            scan_borrowed_writes_stmts(handler, writes, prop_mutated);
        }
    }
}

fn scan_borrowed_writes_target<'a>(
    target: &'a AssignTarget,
    writes: &mut HashMap<&'a str, Vec<&'a Expr>>,
    prop_mutated: &mut HashSet<&'a str>,
) {
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member(obj, _) => scan_borrowed_writes_expr(obj, writes, prop_mutated),
        AssignTarget::Index(obj, key) => {
            scan_borrowed_writes_expr(obj, writes, prop_mutated);
            scan_borrowed_writes_expr(key, writes, prop_mutated);
        }
    }
}

fn scan_borrowed_writes_expr<'a>(
    expr: &'a Expr,
    writes: &mut HashMap<&'a str, Vec<&'a Expr>>,
    prop_mutated: &mut HashSet<&'a str>,
) {
    match expr {
        Expr::Arrow(..)
        | Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Raw(_) => {}
        Expr::Assign(lhs, rhs) => {
            match lhs {
                AssignTarget::Ident(n) => {
                    writes.entry(n.as_str()).or_default().push(rhs.as_ref());
                }
                AssignTarget::Member(obj, _) => {
                    if let Expr::Ident(n) = obj.as_ref() {
                        prop_mutated.insert(n.as_str());
                    }
                }
                AssignTarget::Index(..) => {}
            }
            scan_borrowed_writes_target(lhs, writes, prop_mutated);
            scan_borrowed_writes_expr(rhs, writes, prop_mutated);
        }
        Expr::CompoundAssign(_, lhs, rhs) => {
            match lhs {
                AssignTarget::Ident(n) => {
                    prop_mutated.insert(n.as_str());
                }
                AssignTarget::Member(obj, _) => {
                    if let Expr::Ident(n) = obj.as_ref() {
                        prop_mutated.insert(n.as_str());
                    }
                }
                AssignTarget::Index(..) => {}
            }
            scan_borrowed_writes_target(lhs, writes, prop_mutated);
            scan_borrowed_writes_expr(rhs, writes, prop_mutated);
        }
        Expr::Unary(_, e) | Expr::Member(e, _) => {
            scan_borrowed_writes_expr(e, writes, prop_mutated);
        }
        Expr::Binary(_, l, r) | Expr::Index(l, r) => {
            scan_borrowed_writes_expr(l, writes, prop_mutated);
            scan_borrowed_writes_expr(r, writes, prop_mutated);
        }
        Expr::Cond(c, t, e) => {
            scan_borrowed_writes_expr(c, writes, prop_mutated);
            scan_borrowed_writes_expr(t, writes, prop_mutated);
            scan_borrowed_writes_expr(e, writes, prop_mutated);
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            scan_borrowed_writes_expr(callee, writes, prop_mutated);
            for a in args {
                scan_borrowed_writes_expr(a.expr(), writes, prop_mutated);
            }
        }
        Expr::Array(items) => {
            for a in items {
                scan_borrowed_writes_expr(a.expr(), writes, prop_mutated);
            }
        }
        Expr::Object(fields) => {
            for (_, v) in fields {
                scan_borrowed_writes_expr(v, writes, prop_mutated);
            }
        }
        Expr::Seq(items) => {
            for it in items {
                scan_borrowed_writes_expr(it, writes, prop_mutated);
            }
        }
    }
}

fn compute_clean_bstr_sets(
    stmts: &[Stmt],
    local_names: &HashSet<String>,
) -> Option<(HashSet<String>, HashSet<String>)> {
    let mut writes: HashMap<&str, Vec<&Expr>> = HashMap::new();
    let mut prop_mutated: HashSet<&str> = HashSet::new();
    scan_borrowed_writes_stmts(stmts, &mut writes, &mut prop_mutated);

    // Greatest fixed point: keep only locals in `local_names` (not prop-mutated) whose EVERY
    // assignment is a clean slice or clean buffer expression.
    let mut clean_slices: HashSet<&str> = writes
        .keys()
        .copied()
        .filter(|k| local_names.contains(*k) && !prop_mutated.contains(*k))
        .collect();
    let mut clean_bufs: HashSet<&str> = clean_slices.clone();
    loop {
        let next_slices: HashSet<&str> = clean_slices
            .iter()
            .copied()
            .filter(|k| {
                writes.get(k).is_some_and(|ws| {
                    !ws.is_empty()
                        && ws
                            .iter()
                            .all(|e| is_clean_slice_expr(e, &clean_slices, &clean_bufs))
                })
            })
            .collect();
        let next_bufs: HashSet<&str> = clean_bufs
            .iter()
            .copied()
            .filter(|k| {
                writes.get(k).is_some_and(|ws| {
                    !ws.is_empty()
                        && ws
                            .iter()
                            .all(|e| is_clean_buf_expr(e, &next_slices, &clean_bufs))
                })
            })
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
    let mut rooted_slices: HashSet<&str> = HashSet::new();
    let mut rooted_bufs: HashSet<&str> = HashSet::new();
    loop {
        let mut grew = false;
        for &k in &clean_slices {
            if !rooted_slices.contains(k)
                && writes.get(k).is_some_and(|ws| {
                    ws.iter()
                        .any(|e| is_clean_slice_expr(e, &rooted_slices, &rooted_bufs))
                })
            {
                rooted_slices.insert(k);
                grew = true;
            }
        }
        for &k in &clean_bufs {
            if !rooted_bufs.contains(k)
                && writes.get(k).is_some_and(|ws| {
                    ws.iter()
                        .any(|e| is_clean_buf_expr(e, &rooted_slices, &rooted_bufs))
                })
            {
                rooted_bufs.insert(k);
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
        return None;
    }
    Some((
        clean_slices.into_iter().map(str::to_owned).collect(),
        clean_bufs.into_iter().map(str::to_owned).collect(),
    ))
}

/// Identifies local slice variables rooted at `__rt.bstr_bytes` / `__rt.bstr_bytes_const` whose
/// underlying `$b` buffer is guaranteed to be a plain `Uint8Array` (never a scaled pointer, wide
/// byte view, dangling address, or freed heap block), then simplifies `__rt.slice_from_parts(..., 1)`,
/// `__rt.sfp(...)`, and `__rt.byte_slice_ref(...)` inside loops into direct object literals and
/// scalarizes immediate `.$b`/`$o`/`$l` field reads on those literals.
///
/// Returns `(did_split_seqs, changed)`.
pub(super) fn simplify_clean_bstr_slice_ops(
    stmts: &mut [Stmt],
    local_names: &HashSet<String>,
) -> (bool, bool) {
    // Quick bail if the function never calls `bstr_bytes`/`bstr_bytes_const` OR has no loop-body
    // slice ops/literals that could possibly be simplified.
    struct BstrCheck {
        has_bstr_bytes: bool,
        has_loop_slice_target: bool,
        loop_depth: u32,
    }
    impl Visit for BstrCheck {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if (self.has_bstr_bytes && self.has_loop_slice_target)
                || matches!(stmt, Stmt::FunctionDecl { .. })
            {
                return;
            }
            if matches!(stmt, Stmt::LoopForever(..) | Stmt::While(..)) {
                self.loop_depth += 1;
                jsast::walk_stmt(self, stmt);
                self.loop_depth -= 1;
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if (self.has_bstr_bytes && self.has_loop_slice_target)
                || matches!(expr, Expr::Arrow(..))
            {
                return;
            }
            if !self.has_bstr_bytes && is_bstr_bytes_call(expr) {
                self.has_bstr_bytes = true;
            }
            if self.loop_depth > 0 && !self.has_loop_slice_target {
                let is_target = matches!(
                    rt_shim_call(expr),
                    Some((
                        ShimHelper::ByteSliceRef | ShimHelper::Sfp | ShimHelper::SliceFromParts,
                        _
                    ))
                ) || match_slice_obj_fields(expr).is_some();
                if is_target {
                    self.has_loop_slice_target = true;
                }
            }
            if self.has_bstr_bytes && self.has_loop_slice_target {
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut check = BstrCheck {
        has_bstr_bytes: false,
        has_loop_slice_target: false,
        loop_depth: 0,
    };
    check.visit_stmts(stmts);
    if !check.has_bstr_bytes || !check.has_loop_slice_target {
        return (false, false);
    }

    // Flatten top-level `Expr::Seq` statements inside loops first so `A = ..., B = ...;` and
    // `(ax = O, ay = Q), C = ...;` are clean individual statements.
    let mut seq_changed = false;
    for stmt in stmts.iter_mut() {
        if let Some(lp) = stmt.as_loop_mut() {
            seq_changed |= split_seq_stmts_in_block(lp.body);
        } else {
            struct LoopSplitter<'a>(&'a mut bool);
            impl VisitMut for LoopSplitter<'_> {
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
            LoopSplitter(&mut seq_changed).visit_stmt_mut(stmt);
        }
    }

    let Some((clean_slices, clean_bufs)) = compute_clean_bstr_sets(stmts, local_names) else {
        return (true, seq_changed);
    };

    // Rewrite clean `slice_from_parts`/`sfp`/`byte_slice_ref` calls and scalarize immediate
    // slice-object field reads inside loops.
    let mut rewrote = false;
    struct LoopCleanRewriter<'a> {
        clean_slices: &'a HashSet<String>,
        clean_bufs: &'a HashSet<String>,
        changed: &'a mut bool,
    }
    impl VisitMut for LoopCleanRewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            if let Some(lp) = stmt.as_loop_mut() {
                let mut fields: HashMap<String, (Expr, Expr, Option<Expr>)> = HashMap::new();
                *self.changed |= simplify_clean_slice_block(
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
        changed: &mut rewrote,
    }
    .visit_stmts_mut(stmts);
    (true, seq_changed || rewrote)
}

pub(super) fn is_cheap_slice_field_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) => true,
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

pub(super) struct SliceFieldSub<'a> {
    fields: &'a HashMap<String, (Expr, Expr, Option<Expr>)>,
    changed: bool,
}
impl VisitMut for SliceFieldSub<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if matches!(e, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Member(obj, prop) = e {
            if let Expr::Ident(id) = obj.as_ref() {
                if let Some((b, o, l)) = self.fields.get(id) {
                    if prop == mires_jsast::ptr::BUF && is_cheap_slice_field_expr(b) {
                        *e = b.clone();
                        self.changed = true;
                        return;
                    }
                    if prop == mires_jsast::ptr::OFF && is_cheap_slice_field_expr(o) {
                        *e = o.clone();
                        self.changed = true;
                        return;
                    }
                    if prop == mires_jsast::ptr::LEN {
                        if let Some(len_e) = l {
                            if is_cheap_slice_field_expr(len_e) {
                                *e = len_e.clone();
                                self.changed = true;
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
) -> bool {
    if fields.is_empty() {
        return false;
    }
    let mut sub = SliceFieldSub {
        fields,
        changed: false,
    };
    sub.visit_expr_mut(expr);
    sub.changed
}

pub(super) fn subst_slice_fields_assign_target(
    target: &mut AssignTarget,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) -> bool {
    if fields.is_empty() {
        return false;
    }
    let mut sub = SliceFieldSub {
        fields,
        changed: false,
    };
    sub.visit_assign_target_mut(target);
    sub.changed
}

pub(super) fn simplify_clean_slice_expr(
    expr: &mut Expr,
    clean_slices: &HashSet<String>,
    clean_bufs: &HashSet<String>,
    fields: &HashMap<String, (Expr, Expr, Option<Expr>)>,
) -> bool {
    // 1. Simplify `__rt.byte_slice_ref(x)` -> `x` when `x` is clean.
    if let Some((ShimHelper::ByteSliceRef, [ArgOrElem::Value(arg0)])) = rt_shim_call(expr) {
        if is_clean_slice_expr(arg0, clean_slices, clean_bufs) {
            let mut inner = arg0.clone();
            simplify_clean_slice_expr(&mut inner, clean_slices, clean_bufs, fields);
            *expr = inner;
            return true;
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
                    return true;
                }
            }
        }
    }
    // 3. Substitute tracked object-literal slice fields (`h.$b`, `u.$o`, `B.$l`, `C.$b`).
    subst_slice_fields_expr(expr, fields)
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
) -> bool {
    let mut changed = false;
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                changed |= simplify_clean_slice_expr(rhs, clean_slices, clean_bufs, fields);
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
                    changed |= subst_slice_fields_assign_target(lhs, fields);
                    fields.clear();
                }
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                changed |= simplify_clean_slice_expr(rhs, clean_slices, clean_bufs, fields);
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
                changed |= subst_slice_fields_expr(c, fields);
                let mut t_fields = fields.clone();
                changed |=
                    simplify_clean_slice_block(then_b, clean_slices, clean_bufs, &mut t_fields);
                if let Some(eb) = else_b {
                    let mut e_fields = fields.clone();
                    changed |=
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
            Stmt::Block(b) => {
                changed |= simplify_clean_slice_block(b, clean_slices, clean_bufs, fields);
            }
            Stmt::Labeled(_, inner) => {
                changed |= simplify_clean_slice_block(
                    std::slice::from_mut(inner.as_mut()),
                    clean_slices,
                    clean_bufs,
                    fields,
                );
            }
            Stmt::LoopForever(b) | Stmt::While(_, b) => {
                fields.clear();
                let mut inner_fields = HashMap::new();
                changed |=
                    simplify_clean_slice_block(b, clean_slices, clean_bufs, &mut inner_fields);
            }
            Stmt::ExprStmt(e) => {
                changed |= subst_slice_fields_expr(e, fields);
                if expr_has_non_panic_call(e) {
                    fields.clear();
                }
            }
            _ => {
                fields.clear();
            }
        }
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
    already_split_seqs: bool,
) -> bool {
    // First ensure `Expr::Seq` statements inside loops are split so `A = ..., B = ...;` can sink
    // `A` independently of `B`.
    let mut seq_changed = false;
    if !already_split_seqs {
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
    }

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
