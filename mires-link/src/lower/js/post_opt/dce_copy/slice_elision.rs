//! Fresh-array `.slice()` stripping, single-use ordered-element IIFE folding,
//! and dead-source `.slice()` elision.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::jsast::{
    self, ArgOrElem, ArrowBody, AssignTarget, BinOp, Expr, Stmt, Visit, VisitMut,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{
    exact_u32, rt_shim_call, rt_shim_member, scan_local_rw_usage, visit_local_blocks_mut,
    visit_local_writes_stmts, LocalRwUsage, LocalWrite, TypedArrayKind,
};
use super::super::fold::is_guaranteed_int_expr;
use super::{
    extract_obj_lit_defs, is_valid_plain_obj_lit, static_ident_prop_expr, static_ident_prop_target,
    visit_ident_reads_stmt,
};

// =============================================================================================
// Fresh-array `.slice()` stripping & single-use ordered-element IIFE folding
// =============================================================================================

fn is_non_undefined_window_val(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Num(_) | Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::BigInt(_)
    )
}

fn is_window_slot_expr(expr: &Expr) -> bool {
    let tail = match expr {
        Expr::Seq(items) => match items.last() {
            Some(last) => last,
            None => return false,
        },
        other => other,
    };
    let Expr::Object(entries) = tail else {
        return false;
    };
    entries
        .iter()
        .rev()
        .find(|(k, _)| k == mires_jsast::ptr::WINDOW)
        .is_some_and(|(_, v)| is_non_undefined_window_val(v))
}

fn is_fresh_read_array_or_literal(expr: &Expr, window_locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::Seq(items) => matches!(items.last(), Some(Expr::Array(_))),
        Expr::Call(callee, args) => {
            rt_shim_member(callee) == Some(ShimHelper::ReadArray)
                && matches!(
                    args.as_slice(),
                    [ArgOrElem::Value(arg0), ArgOrElem::Value(_)]
                        if is_window_slot_expr(arg0)
                            || matches!(arg0, Expr::Ident(id) if window_locals.contains(id))
                )
        }
        _ => false,
    }
}

/// Collects single-write local variables initialized exclusively to a window slot literal
/// (`{ $b, $o, $w: N }`) whose reads only appear as arg 0 of `__rt.read_array(w, N)`, so
/// `__rt.read_array(w, N).slice()` can strip `.slice()` even when `w` was not inlined.
fn collect_window_slot_locals(body: &[Stmt], local_names: &HashSet<String>) -> HashSet<String> {
    if local_names.is_empty() {
        return HashSet::new();
    }
    struct ReadArrayArgCollector<'a> {
        local_names: &'a HashSet<String>,
        args: HashSet<String>,
    }
    impl Visit for ReadArrayArgCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Call(callee, args) = expr {
                if rt_shim_member(callee) == Some(ShimHelper::ReadArray) {
                    if let [ArgOrElem::Value(Expr::Ident(id)), ArgOrElem::Value(_)] =
                        args.as_slice()
                    {
                        if self.local_names.contains(id) && !self.args.contains(id) {
                            self.args.insert(id.clone());
                        }
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut arg_scan = ReadArrayArgCollector {
        local_names,
        args: HashSet::new(),
    };
    arg_scan.visit_stmts(body);
    if arg_scan.args.is_empty() {
        return HashSet::new();
    }
    let rw = scan_local_rw_usage(body, Some(&arg_scan.args));
    if rw.has_raw {
        return HashSet::new();
    }
    let mut candidates: HashSet<String> = HashSet::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        let Some(u) = rw.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.reads == 0 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if is_window_slot_expr(rhs) {
            candidates.insert(name.to_owned());
        }
    });
    if candidates.is_empty() {
        return candidates;
    }

    struct OnlyReadArrayArg<'a> {
        candidates: &'a mut HashSet<String>,
    }
    impl Visit for OnlyReadArrayArg<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Call(callee, args)
                    if rt_shim_member(callee) == Some(ShimHelper::ReadArray) =>
                {
                    if let [ArgOrElem::Value(Expr::Ident(id)), ArgOrElem::Value(arg1)] =
                        args.as_slice()
                    {
                        if self.candidates.contains(id) {
                            self.visit_expr(arg1);
                            return;
                        }
                    }
                    jsast::walk_expr(self, expr);
                }
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs, AssignTarget::Ident(_)) {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Ident(id) => {
                    self.candidates.remove(id);
                }
                Expr::Arrow(..) => {}
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    OnlyReadArrayArg {
        candidates: &mut candidates,
    }
    .visit_stmts(body);
    candidates
}

fn indexed_reads_in_order(expr: &Expr, param: &str, reads: &mut Vec<usize>) -> bool {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            let Expr::Num(index) = index.as_ref() else {
                return false;
            };
            if *index < 0.0 || index.fract() != 0.0 {
                return false;
            }
            reads.push(*index as usize);
            return true;
        }
    }
    match expr {
        Expr::Ident(name) => name != param,
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => true,
        Expr::Member(obj, _) => indexed_reads_in_order(obj, param, reads),
        Expr::Index(obj, index) => {
            indexed_reads_in_order(obj, param, reads) && indexed_reads_in_order(index, param, reads)
        }
        Expr::Unary(_, operand) => indexed_reads_in_order(operand, param, reads),
        Expr::Binary(BinOp::And | BinOp::Or, ..) => false,
        Expr::Binary(_, lhs, rhs) => {
            indexed_reads_in_order(lhs, param, reads) && indexed_reads_in_order(rhs, param, reads)
        }
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, value)| indexed_reads_in_order(value, param, reads)),
        Expr::Array(items) => items.iter().all(|item| {
            item.as_value()
                .is_some_and(|e| indexed_reads_in_order(e, param, reads))
        }),
        Expr::Seq(items) => items
            .iter()
            .all(|item| indexed_reads_in_order(item, param, reads)),
        Expr::Call(..)
        | Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Cond(..)
        | Expr::Arrow(..)
        | Expr::Raw(_) => false,
    }
}

fn subst_indexed_param(expr: &mut Expr, param: &str, replacements: &mut [Option<Expr>]) {
    if let Expr::Index(obj, index) = expr {
        if matches!(obj.as_ref(), Expr::Ident(name) if name == param) {
            if let Expr::Num(index) = index.as_ref() {
                if let Some(replacement) =
                    replacements.get_mut(*index as usize).and_then(Option::take)
                {
                    *expr = replacement;
                    return;
                }
            }
        }
    }
    match expr {
        Expr::Member(obj, _) | Expr::Unary(_, obj) => subst_indexed_param(obj, param, replacements),
        Expr::Index(obj, index) | Expr::Binary(_, obj, index) => {
            subst_indexed_param(obj, param, replacements);
            subst_indexed_param(index, param, replacements);
        }
        Expr::Object(entries) => {
            for (_, value) in entries {
                subst_indexed_param(value, param, replacements);
            }
        }
        Expr::Array(items) => {
            for item in items {
                subst_indexed_param(item.expr_mut(), param, replacements);
            }
        }
        Expr::Seq(items) => {
            for item in items {
                subst_indexed_param(item, param, replacements);
            }
        }
        _ => {}
    }
}

fn try_fold_seq_array_iife(expr: &mut Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    let [ArgOrElem::Value(arg)] = args.as_slice() else {
        return false;
    };
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return false;
    };
    let [param] = params.as_slice() else {
        return false;
    };
    let items_len = match arg {
        Expr::Array(items) if items.iter().all(|it| it.as_value().is_some()) => items.len(),
        Expr::Seq(seq_items) => match seq_items.last() {
            Some(Expr::Array(items)) if items.iter().all(|it| it.as_value().is_some()) => {
                items.len()
            }
            _ => return false,
        },
        _ => return false,
    };
    let mut reads = Vec::with_capacity(items_len);
    if !indexed_reads_in_order(body, param, &mut reads)
        || reads.len() != items_len
        || reads.iter().copied().ne(0..items_len)
    {
        return false;
    }

    let taken = std::mem::replace(expr, Expr::Undefined);
    let Expr::Call(callee, mut args) = taken else {
        unreachable!()
    };
    let Expr::Arrow(params, ArrowBody::Expr(mut body)) = *callee else {
        unreachable!()
    };
    let param = params.into_iter().next().expect("1 param");
    let Some(ArgOrElem::Value(arg)) = args.pop() else {
        unreachable!()
    };
    let (mut prefix, items) = match arg {
        Expr::Array(items) => (Vec::new(), items),
        Expr::Seq(mut seq_items) => {
            let Some(Expr::Array(items)) = seq_items.pop() else {
                unreachable!()
            };
            (seq_items, items)
        }
        _ => unreachable!(),
    };
    let mut replacements: Vec<Option<Expr>> = items
        .into_iter()
        .map(|it| match it {
            ArgOrElem::Value(e) => Some(e),
            ArgOrElem::Spread(_) => unreachable!(),
        })
        .collect();
    subst_indexed_param(&mut body, &param, &mut replacements);
    *expr = if prefix.is_empty() {
        *body
    } else {
        prefix.push(*body);
        jsast::seq(prefix)
    };
    true
}

/// Strips redundant 0-arg `.slice()` calls on fresh detached arrays (`__rt.read_array(win, N)`
/// where `win` has a statically non-`undefined` `$w`, or fresh array literals including `Seq`-tailed
/// ones), and folds single-use `(b => ...)(..., [e0, e1, ...])` array-element IIFEs.
pub(super) fn strip_redundant_read_array_slices(
    body: &mut [Stmt],
    local_names: &HashSet<String>,
    check_window_locals: bool,
) -> bool {
    let window_locals = if check_window_locals {
        collect_window_slot_locals(body, local_names)
    } else {
        HashSet::new()
    };
    struct SliceStripper<'a> {
        window_locals: &'a HashSet<String>,
        changed: bool,
    }
    impl VisitMut for SliceStripper<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            jsast::walk_expr_mut(self, expr);
            let strip_slice = matches!(
                expr,
                Expr::Call(callee, args)
                    if args.is_empty()
                        && matches!(
                            callee.as_ref(),
                            Expr::Member(recv, prop)
                                if prop == "slice"
                                    && is_fresh_read_array_or_literal(recv, self.window_locals)
                        )
            );
            if strip_slice {
                let taken = std::mem::replace(expr, Expr::Undefined);
                let Expr::Call(callee, _) = taken else {
                    unreachable!()
                };
                let Expr::Member(recv, _) = *callee else {
                    unreachable!()
                };
                *expr = *recv;
                self.changed = true;
            }
            if try_fold_seq_array_iife(expr) {
                self.changed = true;
            }
        }
    }
    let mut v = SliceStripper {
        window_locals: &window_locals,
        changed: false,
    };
    for stmt in body.iter_mut() {
        v.visit_stmt_mut(stmt);
    }
    v.changed
}

fn is_array_buffer_is_view(expr: &Expr, target: &Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    matches!(
        (callee.as_ref(), args.as_slice()),
        (
            Expr::Member(obj, prop),
            [ArgOrElem::Value(arg)]
        ) if prop == "isView"
            && matches!(obj.as_ref(), Expr::Ident(id) if id == "ArrayBuffer")
            && arg == target
    )
}

fn is_typed_array_ctor_ident(expr: &Expr, local_names: &HashSet<String>) -> bool {
    matches!(
        expr,
        Expr::Ident(ctor)
            if TypedArrayKind::from_ctor_name(ctor).is_some() && !local_names.contains(ctor)
    )
}

fn is_buf_ctor_eq_typed_array(expr: &Expr, buf: &Expr, local_names: &HashSet<String>) -> bool {
    let Expr::Binary(BinOp::StrictEq, lhs, rhs) = expr else {
        return false;
    };
    let is_ctor_prop = |e: &Expr| matches!(e, Expr::Member(obj, prop) if prop == "constructor" && obj.as_ref() == buf);
    (is_ctor_prop(lhs) && is_typed_array_ctor_ident(rhs, local_names))
        || (is_ctor_prop(rhs) && is_typed_array_ctor_ident(lhs, local_names))
}

fn cond_proves_typed_array(cond: &Expr, buf: &Expr, local_names: &HashSet<String>) -> bool {
    let mut has_is_view = false;
    let mut has_ta_ctor = false;
    let mut stack = vec![cond];
    while let Some(cur) = stack.pop() {
        if let Expr::Binary(BinOp::And, lhs, rhs) = cur {
            stack.push(lhs);
            stack.push(rhs);
            continue;
        }
        if is_array_buffer_is_view(cur, buf) {
            has_is_view = true;
        } else if is_buf_ctor_eq_typed_array(cur, buf, local_names) {
            has_ta_ctor = true;
        }
        if has_is_view && has_ta_ctor {
            return true;
        }
    }
    false
}

fn slice_call_receiver(expr: &Expr) -> Option<&Expr> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if !args.is_empty() && args.len() != 2 {
        return None;
    }
    if let Expr::Member(recv, prop) = callee.as_ref() {
        if prop == "slice" {
            return Some(recv.as_ref());
        }
    }
    None
}

/// Matches `(k = __rt.read_array(...), ArrayBuffer.isView(k) ? k : new <TA>(k))` (when
/// `require_slice_on_view == false`) or `... ? k.slice() : new <TA>(k)` (when `true`).
fn is_coerced_pod_flat_read(
    expr: &Expr,
    local_names: &HashSet<String>,
    require_slice_on_view: bool,
) -> bool {
    let Expr::Seq(items) = expr else {
        return false;
    };
    let [Expr::Assign(AssignTarget::Ident(tmp), rhs), Expr::Cond(cond, then_e, else_e)] =
        items.as_slice()
    else {
        return false;
    };
    if !matches!(rt_shim_call(rhs), Some((ShimHelper::ReadArray, _))) {
        return false;
    }
    let tmp_expr = Expr::Ident(tmp.clone());
    if !is_array_buffer_is_view(cond, &tmp_expr) {
        return false;
    }
    let then_ok = if require_slice_on_view {
        zero_arg_slice_ident(then_e) == Some(tmp.as_str())
    } else {
        then_e.as_ref() == &tmp_expr
    };
    let else_ok = matches!(
        else_e.as_ref(),
        Expr::New(callee, args)
            if is_typed_array_ctor_ident(callee, local_names)
                && matches!(args.as_slice(), [ArgOrElem::Value(a)] if a == &tmp_expr)
    );
    then_ok && else_ok
}

/// Returns `true` iff the fallback branch of a guarded `PodFlat` window read is ALSO guaranteed
/// to return a fresh, detached, non-`undefined` TypedArray (failing closed on uncloned
/// `read_array` results that may alias a plain slot `{ $b, $o }`).
fn is_detached_pod_flat_cond_else(
    else_e: &Expr,
    then_buf: &Expr,
    local_names: &HashSet<String>,
) -> bool {
    if is_fresh_unaliased_array_alloc(else_e, local_names) {
        return true;
    }
    // `emit_pod_flat_slice`: `new <TA>(buf.slice(o, e))` matching the same `buf` as `then_e`.
    if let Expr::New(callee, args) = else_e {
        if is_typed_array_ctor_ident(callee, local_names) {
            if let [ArgOrElem::Value(arg0)] = args.as_slice() {
                if slice_call_receiver(arg0) == Some(then_buf) {
                    return true;
                }
            }
        }
    }
    // `deref_read_copy_pod_flat`: `(k = __rt.read_array(...), ArrayBuffer.isView(k) ? k : new <TA>(k)).slice()`.
    if let Expr::Call(callee, args) = else_e {
        if args.is_empty() {
            if let Expr::Member(recv, prop) = callee.as_ref() {
                if prop == "slice" && is_coerced_pod_flat_read(recv, local_names, false) {
                    return true;
                }
            }
        }
    }
    is_coerced_pod_flat_read(else_e, local_names, true)
}

fn is_fresh_unaliased_array_alloc(expr: &Expr, local_names: &HashSet<String>) -> bool {
    match expr {
        Expr::Array(_) => true,
        Expr::Seq(items) => items
            .last()
            .is_some_and(|last| is_fresh_unaliased_array_alloc(last, local_names)),
        Expr::New(callee, args) => {
            if !is_typed_array_ctor_ident(callee, local_names) {
                return false;
            }
            match args.as_slice() {
                [] => true,
                // Only accept guaranteed-numeric lengths, fresh array literals, or
                // `__rt.read_array(...)` (never an arbitrary expression that could be a shared
                // `ArrayBuffer`!).
                [ArgOrElem::Value(arg0)] => {
                    matches!(arg0, Expr::Array(_))
                        || exact_u32(arg0).is_some()
                        || is_guaranteed_int_expr(arg0)
                        || matches!(rt_shim_call(arg0), Some((ShimHelper::ReadArray, _)))
                }
                _ => false,
            }
        }
        Expr::Cond(cond, then_e, else_e) => slice_call_receiver(then_e).is_some_and(|buf| {
            cond_proves_typed_array(cond, buf, local_names)
                && is_detached_pod_flat_cond_else(else_e, buf, local_names)
        }),
        Expr::Call(callee, args) if args.is_empty() => matches!(
            callee.as_ref(),
            Expr::Member(recv, prop)
                if prop == "slice" && is_coerced_pod_flat_read(recv, local_names, false)
        ),
        _ => false,
    }
}

fn zero_arg_slice_ident(expr: &Expr) -> Option<&str> {
    if let Expr::Call(callee, args) = expr {
        if args.is_empty() {
            if let Expr::Member(obj, prop) = callee.as_ref() {
                if prop == "slice" {
                    if let Expr::Ident(id) = obj.as_ref() {
                        return Some(id.as_str());
                    }
                }
            }
        }
    }
    None
}

fn is_zero_arg_ident_slice(expr: &Expr, ident: &str) -> bool {
    zero_arg_slice_ident(expr) == Some(ident)
}

/// Matches the `MaybeUninit<PodFlat>` clone idiom `n !== void 0 ? n.slice() : void 0` (and
/// symmetric `void 0 !== n` / `n === void 0 ? void 0 : n.slice()` forms).
fn maybe_uninit_slice_ident(expr: &Expr) -> Option<&str> {
    let Expr::Cond(cond, then_e, else_e) = expr else {
        return None;
    };
    let Expr::Binary(op, lhs, rhs) = cond.as_ref() else {
        return None;
    };
    let cmp_ident = match (lhs.as_ref(), rhs.as_ref()) {
        (Expr::Ident(id), Expr::Undefined) | (Expr::Undefined, Expr::Ident(id)) => id.as_str(),
        _ => return None,
    };
    match op {
        BinOp::StrictNe | BinOp::Ne
            if matches!(else_e.as_ref(), Expr::Undefined)
                && zero_arg_slice_ident(then_e) == Some(cmp_ident) =>
        {
            Some(cmp_ident)
        }
        BinOp::StrictEq | BinOp::Eq
            if matches!(then_e.as_ref(), Expr::Undefined)
                && zero_arg_slice_ident(else_e) == Some(cmp_ident) =>
        {
            Some(cmp_ident)
        }
        _ => None,
    }
}

fn is_flat_non_looping_stmt(stmt: &Stmt) -> bool {
    matches!(
        stmt,
        Stmt::ExprStmt(_)
            | Stmt::Return(Some(_))
            | Stmt::Let(_, Some(_))
            | Stmt::Lets(_)
            | Stmt::Const(_, _)
            | Stmt::Throw(_)
    )
}

struct ObjFieldSource {
    obj: String,
    field: String,
    aliases: Vec<String>,
    total_field_reads: usize,
}

fn stmt_defines_fresh_alloc_local<'a>(
    stmt: &'a Stmt,
    candidates: &HashSet<String>,
    obj_sources: &BTreeMap<String, ObjFieldSource>,
    local_names: &HashSet<String>,
) -> Vec<&'a str> {
    let matches_rhs = |name: &str, rhs: &Expr| -> bool {
        if !candidates.contains(name) {
            return false;
        }
        if let Some(src) = obj_sources.get(name) {
            static_ident_prop_expr(rhs) == Some((src.obj.as_str(), src.field.as_str()))
        } else {
            is_fresh_unaliased_array_alloc(rhs, local_names)
        }
    };
    let mut out = Vec::new();
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs)) if matches_rhs(name, rhs) => {
            out.push(name.as_str());
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) if matches_rhs(name, rhs) => {
            out.push(name.as_str());
        }
        Stmt::Lets(decls) => {
            for (name, init) in decls {
                if let Some(rhs) = init {
                    if matches_rhs(name, rhs) {
                        out.push(name.as_str());
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn replace_ident_slice_in_stmt(stmt: &mut Stmt, target: &str) -> bool {
    struct Replacer<'a> {
        target: &'a str,
        replaced: bool,
    }
    impl VisitMut for Replacer<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if maybe_uninit_slice_ident(expr) == Some(self.target)
                || is_zero_arg_ident_slice(expr, self.target)
            {
                *expr = Expr::Ident(self.target.to_owned());
                self.replaced = true;
                return;
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut r = Replacer {
        target,
        replaced: false,
    };
    r.visit_stmt_mut(stmt);
    r.replaced
}

/// Verifies globally that each identifier in `candidates` is strictly non-escaping (only indexed,
/// length-checked, `.fill`/`.set`-mutated, or 0-arg `.slice()`'d) and counts its `.slice()` calls
/// (including `n !== void 0 ? n.slice() : void 0`).
fn run_slice_escape_check(
    body: &[Stmt],
    candidates: &mut HashSet<String>,
) -> HashMap<String, usize> {
    struct EscapeCheck<'a> {
        candidates: &'a mut HashSet<String>,
        slice_calls: HashMap<String, usize>,
    }
    impl Visit for EscapeCheck<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::ExprStmt(Expr::Call(callee, args))
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == "fill" || prop == "set")
                                && matches!(obj.as_ref(), Expr::Ident(id) if self.candidates.contains(id))
                    ) =>
                {
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Index(base, idx) if matches!(base.as_ref(), Expr::Ident(id) if self.candidates.contains(id)) =>
                {
                    self.visit_expr(idx);
                }
                _ => jsast::walk_assign_target(self, target),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Some(id) = maybe_uninit_slice_ident(expr) {
                if self.candidates.contains(id) {
                    *self.slice_calls.entry(id.to_owned()).or_default() += 1;
                    return;
                }
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::Index(base, idx) if matches!(base.as_ref(), Expr::Ident(id) if self.candidates.contains(id)) =>
                {
                    self.visit_expr(idx);
                }
                Expr::Member(obj, prop)
                    if (prop == "length" || prop == "byteLength")
                        && matches!(obj.as_ref(), Expr::Ident(id) if self.candidates.contains(id)) =>
                    {}
                Expr::Call(callee, args)
                    if args.is_empty()
                        && matches!(
                            callee.as_ref(),
                            Expr::Member(obj, prop)
                                if prop == "slice"
                                    && matches!(obj.as_ref(), Expr::Ident(id) if self.candidates.contains(id))
                        ) =>
                {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if let Expr::Ident(id) = obj.as_ref() {
                            *self.slice_calls.entry(id.clone()).or_default() += 1;
                        }
                    }
                }
                Expr::Ident(id) => {
                    self.candidates.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut check = EscapeCheck {
        candidates,
        slice_calls: HashMap::new(),
    };
    check.visit_stmts(body);
    check.slice_calls
}

struct ObjFieldAuditResult {
    valid_objs: BTreeSet<String>,
    valid_fields: BTreeSet<(String, String)>,
    field_aliases: BTreeMap<(String, String), BTreeSet<String>>,
    field_reads: BTreeMap<(String, String), usize>,
}

fn audit_obj_field_sources(
    body: &[Stmt],
    valid_objs: BTreeSet<String>,
    valid_fields: BTreeSet<(String, String)>,
    local_names: &HashSet<String>,
    total_decls: &HashMap<String, usize>,
    usage: &HashMap<String, LocalRwUsage>,
) -> ObjFieldAuditResult {
    struct Audit<'a> {
        local_names: &'a HashSet<String>,
        total_decls: &'a HashMap<String, usize>,
        usage: &'a HashMap<String, LocalRwUsage>,
        valid_objs: BTreeSet<String>,
        valid_fields: BTreeSet<(String, String)>,
        field_aliases: BTreeMap<(String, String), BTreeSet<String>>,
        field_reads: BTreeMap<(String, String), usize>,
    }

    impl Audit<'_> {
        fn check_alias_def(&mut self, alias: &str, rhs: &Expr) {
            if let Some((g, field)) = static_ident_prop_expr(rhs) {
                let key = (g.to_owned(), field.to_owned());
                if self.valid_fields.contains(&key) {
                    let alias_ok = alias != g
                        && self.local_names.contains(alias)
                        && self.total_decls.get(alias).copied().unwrap_or(0) <= 1
                        && self
                            .usage
                            .get(alias)
                            .is_some_and(|u| u.writes == 1 && !u.in_closure && !u.shadowed);
                    if alias_ok {
                        *self.field_reads.entry(key.clone()).or_default() += 1;
                        self.field_aliases
                            .entry(key)
                            .or_default()
                            .insert(alias.to_owned());
                    } else {
                        self.valid_fields.remove(&key);
                    }
                    return;
                }
            }
            self.visit_expr(rhs);
        }
    }

    impl Visit for Audit<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(alias, Some(rhs)) | Stmt::Const(alias, rhs) => {
                    self.check_alias_def(alias, rhs);
                }
                Stmt::Lets(decls) => {
                    for (alias, init) in decls {
                        if let Some(rhs) = init {
                            self.check_alias_def(alias, rhs);
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(alias), rhs)) => {
                    self.check_alias_def(alias, rhs);
                }
                Stmt::ExprStmt(Expr::Call(callee, args))
                    if matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if (prop == "fill" || prop == "set")
                                && static_ident_prop_expr(obj).is_some_and(|(g, f)| {
                                    self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                                })
                    ) =>
                {
                    if let Expr::Member(obj, _) = callee.as_ref() {
                        if let Some((g, f)) = static_ident_prop_expr(obj) {
                            *self
                                .field_reads
                                .entry((g.to_owned(), f.to_owned()))
                                .or_default() += 1;
                        }
                    }
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }

        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Index(base, idx)
                    if static_ident_prop_expr(base).is_some_and(|(g, f)| {
                        self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                    }) =>
                {
                    if let Some((g, f)) = static_ident_prop_expr(base) {
                        *self
                            .field_reads
                            .entry((g.to_owned(), f.to_owned()))
                            .or_default() += 1;
                    }
                    self.visit_expr(idx);
                }
                _ => {
                    if let Some((g, prop)) = static_ident_prop_target(target) {
                        if self.valid_objs.contains(g) {
                            self.valid_fields.remove(&(g.to_owned(), prop.to_owned()));
                            return;
                        }
                    }
                    jsast::walk_assign_target(self, target);
                }
            }
        }

        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    if let Some((g, _)) = static_ident_prop_expr(callee) {
                        self.valid_objs.remove(g);
                    }
                    self.visit_expr(callee);
                    for a in args {
                        self.visit_expr(a.expr());
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    self.visit_assign_target(lhs);
                    self.visit_expr(rhs);
                }
                Expr::CompoundAssign(_, lhs, rhs) => {
                    if let AssignTarget::Ident(id) = lhs {
                        self.valid_objs.remove(id);
                    } else {
                        self.visit_assign_target(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Index(base, idx)
                    if static_ident_prop_expr(base).is_some_and(|(g, f)| {
                        self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                    }) =>
                {
                    if let Some((g, f)) = static_ident_prop_expr(base) {
                        *self
                            .field_reads
                            .entry((g.to_owned(), f.to_owned()))
                            .or_default() += 1;
                    }
                    self.visit_expr(idx);
                }
                Expr::Member(base, prop)
                    if (prop == "length" || prop == "byteLength")
                        && static_ident_prop_expr(base).is_some_and(|(g, f)| {
                            self.valid_fields.contains(&(g.to_owned(), f.to_owned()))
                        }) =>
                {
                    if let Some((g, f)) = static_ident_prop_expr(base) {
                        *self
                            .field_reads
                            .entry((g.to_owned(), f.to_owned()))
                            .or_default() += 1;
                    }
                }
                Expr::Member(..) | Expr::Index(..)
                    if static_ident_prop_expr(expr)
                        .is_some_and(|(g, _)| self.valid_objs.contains(g)) =>
                {
                    if let Some((g, prop)) = static_ident_prop_expr(expr) {
                        self.valid_fields.remove(&(g.to_owned(), prop.to_owned()));
                    }
                }
                Expr::Ident(id) => {
                    self.valid_objs.remove(id);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }

    let mut audit = Audit {
        local_names,
        total_decls,
        usage,
        valid_objs,
        valid_fields,
        field_aliases: BTreeMap::new(),
        field_reads: BTreeMap::new(),
    };
    audit.visit_stmts(body);
    ObjFieldAuditResult {
        valid_objs: audit.valid_objs,
        valid_fields: audit.valid_fields,
        field_aliases: audit.field_aliases,
        field_reads: audit.field_reads,
    }
}

fn collect_obj_field_slice_sources(
    body: &[Stmt],
    prop_slice_defs: &BTreeMap<String, (String, String)>,
    local_names: &HashSet<String>,
) -> Option<(
    BTreeMap<String, ObjFieldSource>,
    HashMap<String, LocalRwUsage>,
)> {
    let rw_all = scan_local_rw_usage(body, None);
    if rw_all.has_raw {
        return None;
    }

    let mut total_decls: HashMap<String, usize> = HashMap::new();
    let mut obj_fields_init: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let wanted_objs: BTreeSet<&str> = prop_slice_defs.values().map(|(g, _)| g.as_str()).collect();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() {
            return;
        }
        if matches!(
            kind,
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)
        ) {
            *total_decls.entry(name.to_owned()).or_default() += 1;
        }
        if !wanted_objs.contains(name) {
            return;
        }
        let Some(u) = rw_all.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if let Expr::Object(entries) = rhs {
            if is_valid_plain_obj_lit(entries) {
                let mut fresh_fields = BTreeSet::new();
                for (k, v) in entries {
                    if is_fresh_unaliased_array_alloc(v, local_names) {
                        fresh_fields.insert(k.as_str().to_owned());
                    }
                }
                obj_fields_init.insert(name.to_owned(), fresh_fields);
            }
        }
    });

    let mut valid_fields: BTreeSet<(String, String)> = BTreeSet::new();
    let mut valid_objs: BTreeSet<String> = BTreeSet::new();
    for (g, field) in prop_slice_defs.values() {
        if total_decls.get(g).copied() == Some(1)
            && obj_fields_init.get(g).is_some_and(|fs| fs.contains(field))
        {
            valid_objs.insert(g.clone());
            valid_fields.insert((g.clone(), field.clone()));
        }
    }
    if valid_fields.is_empty() {
        return None;
    }

    let audit = audit_obj_field_sources(
        body,
        valid_objs,
        valid_fields,
        local_names,
        &total_decls,
        &rw_all.usage,
    );

    let mut alias_pool: HashSet<String> = HashSet::new();
    for (key, aliases) in &audit.field_aliases {
        if audit.valid_objs.contains(&key.0) && audit.valid_fields.contains(key) {
            alias_pool.extend(aliases.iter().cloned());
        }
    }
    if alias_pool.is_empty() {
        return None;
    }
    let slice_calls = run_slice_escape_check(body, &mut alias_pool);

    let mut sources: BTreeMap<String, ObjFieldSource> = BTreeMap::new();
    for (cand, key) in prop_slice_defs {
        if !audit.valid_objs.contains(&key.0) || !audit.valid_fields.contains(key) {
            continue;
        }
        if !alias_pool.contains(cand) || slice_calls.get(cand).copied() != Some(1) {
            continue;
        }
        let Some(all_aliases) = audit.field_aliases.get(key) else {
            continue;
        };
        let mut sibling_aliases = Vec::new();
        let mut all_siblings_ok = true;
        for alias in all_aliases {
            if alias == cand {
                continue;
            }
            if !alias_pool.contains(alias) || slice_calls.get(alias).copied().unwrap_or(0) != 0 {
                all_siblings_ok = false;
                break;
            }
            sibling_aliases.push(alias.clone());
        }
        if all_siblings_ok {
            sources.insert(
                cand.clone(),
                ObjFieldSource {
                    obj: key.0.clone(),
                    field: key.1.clone(),
                    aliases: sibling_aliases,
                    total_field_reads: audit.field_reads.get(key).copied().unwrap_or(0),
                },
            );
        }
    }
    if sources.is_empty() {
        None
    } else {
        Some((sources, rw_all.usage))
    }
}

fn count_static_prop_reads_stmts(stmts: &[Stmt], obj: &str, field: &str) -> usize {
    struct Counter<'a> {
        obj: &'a str,
        field: &'a str,
        count: usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if static_ident_prop_expr(expr) == Some((self.obj, self.field)) {
                self.count += 1;
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut c = Counter {
        obj,
        field,
        count: 0,
    };
    c.visit_stmts(stmts);
    c.count
}

fn stmt_defines_obj_field_alias(stmt: &Stmt, alias: &str, obj: &str, field: &str) -> bool {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(name), rhs))
            if name == alias && static_ident_prop_expr(rhs) == Some((obj, field)) =>
        {
            true
        }
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs)
            if name == alias && static_ident_prop_expr(rhs) == Some((obj, field)) =>
        {
            true
        }
        Stmt::Lets(decls) => decls.iter().any(|(name, init)| {
            name == alias
                && init
                    .as_ref()
                    .is_some_and(|rhs| static_ident_prop_expr(rhs) == Some((obj, field)))
        }),
        _ => false,
    }
}

fn verify_obj_field_source_dead_before_slice(
    stmts: &[Stmt],
    n_def_i: usize,
    slice_j: usize,
    src: &ObjFieldSource,
    usage: &HashMap<String, LocalRwUsage>,
) -> bool {
    let Some(g_def_i) =
        (0..n_def_i).find(|&i| !extract_obj_lit_defs(&stmts[i], |name| name == src.obj).is_empty())
    else {
        return false;
    };
    let mut g_reads_in_def = 0usize;
    visit_ident_reads_stmt(&stmts[g_def_i], |id| {
        if id == src.obj {
            g_reads_in_def += 1;
        }
    });
    if g_reads_in_def != 0 {
        return false;
    }

    let field_reads_in_range =
        count_static_prop_reads_stmts(&stmts[g_def_i + 1..slice_j], &src.obj, &src.field);
    if field_reads_in_range != src.total_field_reads {
        return false;
    }

    for alias in &src.aliases {
        let Some(a_def_i) = ((g_def_i + 1)..slice_j)
            .find(|&i| stmt_defines_obj_field_alias(&stmts[i], alias, &src.obj, &src.field))
        else {
            return false;
        };
        let mut reads_in_def = 0usize;
        visit_ident_reads_stmt(&stmts[a_def_i], |id| {
            if id == alias {
                reads_in_def += 1;
            }
        });
        if reads_in_def != 0 {
            return false;
        }
        let mut reads_in_range = 0usize;
        for s in &stmts[a_def_i + 1..slice_j] {
            visit_ident_reads_stmt(s, |id| {
                if id == alias {
                    reads_in_range += 1;
                }
            });
        }
        let total_alias_reads = usage.get(alias).map_or(0, |u| u.reads);
        if reads_in_range != total_alias_reads {
            return false;
        }
    }
    true
}

/// Elides 0-arg `.slice()` calls (and `n !== void 0 ? n.slice() : void 0`) on freshly allocated or
/// detached local TypedArrays / Array literals — including non-escaping local object literal fields
/// (`g = { array: new Uint8Array(N) }; ... n = g.array; p = n.slice();`) — whenever the source and
/// all its aliases never escape and have no reads or writes at or after `.slice()`.
pub(super) fn elide_dead_source_slices(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    struct SlicedLocalCollector<'a> {
        local_names: &'a HashSet<String>,
        sliced: HashSet<String>,
    }
    impl Visit for SlicedLocalCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some(id) = zero_arg_slice_ident(expr) {
                if self.local_names.contains(id) && !self.sliced.contains(id) {
                    self.sliced.insert(id.to_owned());
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut slice_scan = SlicedLocalCollector {
        local_names,
        sliced: HashSet::new(),
    };
    slice_scan.visit_stmts(body);
    let sliced_locals = slice_scan.sliced;
    if sliced_locals.is_empty() {
        return false;
    }

    let rw = scan_local_rw_usage(body, Some(&sliced_locals));
    if rw.has_raw {
        return false;
    }

    let mut direct_candidates: HashSet<String> = HashSet::new();
    let mut prop_slice_defs: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut total_decls: HashMap<String, usize> = HashMap::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.is_direct() || !sliced_locals.contains(name) {
            return;
        }
        if matches!(
            kind,
            LocalWrite::LetUninit | LocalWrite::LetInit(_) | LocalWrite::ConstInit(_)
        ) {
            *total_decls.entry(name.to_owned()).or_default() += 1;
        }
        let Some(u) = rw.usage.get(name) else {
            return;
        };
        if u.writes != 1 || u.reads == 0 || u.in_closure || u.shadowed {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if is_fresh_unaliased_array_alloc(rhs, local_names) {
            direct_candidates.insert(name.to_owned());
        } else if let Some((g, field)) = static_ident_prop_expr(rhs) {
            if g != name && local_names.contains(g) {
                prop_slice_defs.insert(name.to_owned(), (g.to_owned(), field.to_owned()));
            }
        }
    });
    direct_candidates.retain(|n| total_decls.get(n).copied().unwrap_or(0) <= 1);
    prop_slice_defs.retain(|n, _| total_decls.get(n).copied().unwrap_or(0) <= 1);

    let (obj_sources, all_usage) = if prop_slice_defs.is_empty() {
        (BTreeMap::new(), None)
    } else {
        match collect_obj_field_slice_sources(body, &prop_slice_defs, local_names) {
            Some((srcs, usage)) => (srcs, Some(usage)),
            None => (BTreeMap::new(), None),
        }
    };

    if !direct_candidates.is_empty() {
        let slice_calls = run_slice_escape_check(body, &mut direct_candidates);
        direct_candidates.retain(|name| slice_calls.get(name).copied() == Some(1));
    }

    let mut candidates = direct_candidates;
    candidates.extend(obj_sources.keys().cloned());
    if candidates.is_empty() {
        return false;
    }

    let usage_map = all_usage.as_ref().unwrap_or(&rw.usage);
    let mut changed = false;
    visit_local_blocks_mut(body, false, |stmts| {
        changed |= elide_dead_source_slices_in_block(
            stmts,
            &candidates,
            &obj_sources,
            local_names,
            usage_map,
        );
    });
    changed
}

fn elide_dead_source_slices_in_block(
    stmts: &mut [Stmt],
    candidates: &HashSet<String>,
    obj_sources: &BTreeMap<String, ObjFieldSource>,
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
) -> bool {
    struct SliceTrack {
        name: String,
        def_idx: usize,
        reads_in_def: usize,
        reads_between: usize,
        slice_j: Option<usize>,
        reads_in_slice: usize,
        slice_expected_reads: u8,
    }
    let mut tracks: Vec<SliceTrack> = Vec::new();
    let mut def_id: HashMap<String, usize> = HashMap::new();
    for (i, stmt) in stmts.iter().enumerate() {
        for name in stmt_defines_fresh_alloc_local(stmt, candidates, obj_sources, local_names) {
            if !def_id.contains_key(name) {
                let id = tracks.len();
                def_id.insert(name.to_owned(), id);
                tracks.push(SliceTrack {
                    name: name.to_owned(),
                    def_idx: i,
                    reads_in_def: 0,
                    reads_between: 0,
                    slice_j: None,
                    reads_in_slice: 0,
                    slice_expected_reads: 0,
                });
            }
        }
    }
    if tracks.is_empty() {
        return false;
    }
    let mut stmt_reads = vec![0usize; tracks.len()];
    let mut stmt_slice_reads = vec![0u8; tracks.len()];
    let mut touched: Vec<usize> = Vec::new();
    for (j, stmt) in stmts.iter().enumerate() {
        let flat = is_flat_non_looping_stmt(stmt);
        struct StmtScan<'a> {
            def_id: &'a HashMap<String, usize>,
            flat: bool,
            in_closure: bool,
            stmt_reads: &'a mut [usize],
            stmt_slice_reads: &'a mut [u8],
            touched: &'a mut Vec<usize>,
        }
        impl StmtScan<'_> {
            fn mark_read(&mut self, name: &str) {
                if let Some(&id) = self.def_id.get(name) {
                    if self.stmt_reads[id] == 0 && self.stmt_slice_reads[id] == 0 {
                        self.touched.push(id);
                    }
                    self.stmt_reads[id] += 1;
                }
            }
        }
        impl Visit for StmtScan<'_> {
            fn visit_stmt(&mut self, s: &Stmt) {
                if matches!(s, Stmt::FunctionDecl { .. }) {
                    let prev = self.in_closure;
                    self.in_closure = true;
                    jsast::walk_stmt(self, s);
                    self.in_closure = prev;
                } else {
                    jsast::walk_stmt(self, s);
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                if self.flat && !self.in_closure {
                    if let Some(name) = maybe_uninit_slice_ident(expr) {
                        if let Some(&id) = self.def_id.get(name) {
                            if self.stmt_reads[id] == 0 && self.stmt_slice_reads[id] == 0 {
                                self.touched.push(id);
                            }
                            self.stmt_slice_reads[id] = 2;
                            self.stmt_reads[id] += 2;
                            return;
                        }
                    }
                    if let Some(name) = zero_arg_slice_ident(expr) {
                        if let Some(&id) = self.def_id.get(name) {
                            if self.stmt_reads[id] == 0 && self.stmt_slice_reads[id] == 0 {
                                self.touched.push(id);
                            }
                            self.stmt_slice_reads[id] = 1;
                        }
                    }
                }
                match expr {
                    Expr::Arrow(..) => {
                        let prev = self.in_closure;
                        self.in_closure = true;
                        jsast::walk_expr(self, expr);
                        self.in_closure = prev;
                    }
                    Expr::Ident(id) => self.mark_read(id),
                    Expr::Assign(lhs, rhs) => {
                        jsast::walk_assign_target(self, lhs);
                        self.visit_expr(rhs);
                    }
                    Expr::CompoundAssign(_, lhs, rhs) => {
                        if let AssignTarget::Ident(id) = lhs {
                            self.mark_read(id);
                        } else {
                            jsast::walk_assign_target(self, lhs);
                        }
                        self.visit_expr(rhs);
                    }
                    _ => jsast::walk_expr(self, expr),
                }
            }
        }
        StmtScan {
            def_id: &def_id,
            flat,
            in_closure: false,
            stmt_reads: &mut stmt_reads,
            stmt_slice_reads: &mut stmt_slice_reads,
            touched: &mut touched,
        }
        .visit_stmt(stmt);
        for id in touched.drain(..) {
            let reads = stmt_reads[id];
            let slice_expected = stmt_slice_reads[id];
            stmt_reads[id] = 0;
            stmt_slice_reads[id] = 0;
            let tr = &mut tracks[id];
            if j == tr.def_idx {
                tr.reads_in_def += reads;
            } else if j > tr.def_idx && tr.slice_j.is_none() {
                if slice_expected > 0 {
                    tr.slice_j = Some(j);
                    tr.reads_in_slice = reads;
                    tr.slice_expected_reads = slice_expected;
                } else {
                    tr.reads_between += reads;
                }
            }
        }
    }
    let mut changed = false;
    for tr in tracks {
        let expected = usize::from(tr.slice_expected_reads);
        let total_reads = usage[&tr.name].reads;
        if expected > 0
            && tr.reads_in_def == 0
            && tr.reads_in_slice == expected
            && tr.reads_between + expected == total_reads
        {
            if let Some(slice_j) = tr.slice_j {
                let obj_ok = obj_sources.get(&tr.name).is_none_or(|src| {
                    verify_obj_field_source_dead_before_slice(
                        stmts, tr.def_idx, slice_j, src, usage,
                    )
                });
                if obj_ok && replace_ident_slice_in_stmt(&mut stmts[slice_j], &tr.name) {
                    changed = true;
                }
            }
        }
    }
    changed
}

// =============================================================================================
// Non-escaping JS string `.slice(start, end)` elision & linear `charCodeAt` -> `indexOf` folding
// =============================================================================================

/// Unwraps optional `| 0` or `>>> 0` 32-bit normalization around `expr`.
fn unwrap_i32_u32_norm(expr: &Expr) -> &Expr {
    match expr {
        Expr::Binary(BinOp::BitOr | BinOp::UShr, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0 && !n.is_sign_negative()) => {
            l.as_ref()
        }
        other => other,
    }
}

/// Returns `Some(v)` if `expr` is an exact non-negative finite integer literal `0..=0x7fff_ffff`.
fn exact_nonneg_i31(expr: &Expr) -> Option<u32> {
    exact_u32(expr).filter(|&v| v <= 0x7fff_ffff)
}

/// Returns `Some((base_ident, start_expr, opt_end_expr))` if `rhs` is `base.slice(start)` or
/// `base.slice(start, end)` on a local identifier `base`.
fn match_local_range_slice_call<'a>(
    rhs: &'a Expr,
    local_names: &HashSet<String>,
) -> Option<(&'a str, &'a Expr, Option<&'a Expr>)> {
    let Expr::Call(callee, args) = rhs else {
        return None;
    };
    let Expr::Member(recv, method) = callee.as_ref() else {
        return None;
    };
    if method != "slice" {
        return None;
    }
    let Expr::Ident(base) = recv.as_ref() else {
        return None;
    };
    if !local_names.contains(base) {
        return None;
    }
    match args.as_slice() {
        [ArgOrElem::Value(start)] => Some((base.as_str(), start, None)),
        [ArgOrElem::Value(start), ArgOrElem::Value(end)] => Some((base.as_str(), start, Some(end))),
        _ => None,
    }
}

/// Returns `Some((l, r))` if `expr` is `l + r` (ignoring an outer `| 0` / `>>> 0`).
fn match_add_pair(expr: &Expr) -> Option<(&Expr, &Expr)> {
    match unwrap_i32_u32_norm(expr) {
        Expr::Binary(BinOp::Add, l, r) => Some((l.as_ref(), r.as_ref())),
        _ => None,
    }
}

/// Returns `true` if `expr` is `base.length - start` (with optional `| 0` / `>>> 0`).
fn is_length_minus_start(expr: &Expr, base: &str, start: &Expr) -> bool {
    match unwrap_i32_u32_norm(expr) {
        Expr::Binary(BinOp::Sub, l, r) => {
            matches!(l.as_ref(), Expr::Member(obj, prop) if prop == "length" && matches!(obj.as_ref(), Expr::Ident(id) if id == base))
                && r.as_ref() == start
        }
        _ => false,
    }
}

/// Collects local identifiers whose every assignment in `body` is provably a non-negative integer
/// (`>= 0`) and not captured/shadowed.
fn collect_nonneg_locals(
    body: &[Stmt],
    local_names: &HashSet<String>,
    usage: &HashMap<String, LocalRwUsage>,
) -> HashSet<String> {
    let mut deps_by_local: HashMap<String, Vec<String>> = HashMap::new();
    let mut bad: HashSet<String> = HashSet::new();
    let res = visit_local_writes_stmts(body, |name, kind, ctx| {
        if !ctx.scope.targets_outer() || !local_names.contains(name) {
            return;
        }
        if !ctx.scope.is_direct() {
            bad.insert(name.to_owned());
            return;
        }
        match kind {
            LocalWrite::Assign(rhs) | LocalWrite::LetInit(rhs) | LocalWrite::ConstInit(rhs) => {
                if bad.contains(name) {
                    return;
                }
                let entry = deps_by_local.entry(name.to_owned()).or_default();
                if !collect_nonneg_expr_deps(rhs, Some(name), entry) {
                    bad.insert(name.to_owned());
                }
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                bad.insert(name.to_owned());
            }
            LocalWrite::LetUninit => {}
        }
    });
    if res.has_raw {
        return HashSet::new();
    }
    let mut known: HashSet<String> = HashSet::new();
    for _ in 0..8 {
        let mut grew = false;
        for (name, deps) in &deps_by_local {
            if bad.contains(name) || known.contains(name) {
                continue;
            }
            if usage
                .get(name)
                .is_none_or(|u| u.in_closure || u.shadowed || u.writes == 0)
            {
                continue;
            }
            if deps.iter().all(|dep| known.contains(dep)) {
                known.insert(name.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    known
}

/// Collects local identifier dependencies required for `expr` to be guaranteed `>= 0`.
/// Returns `false` (fail closed) if `expr` cannot be proved non-negative.
fn collect_nonneg_expr_deps(expr: &Expr, self_name: Option<&str>, deps: &mut Vec<String>) -> bool {
    if exact_nonneg_i31(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Ident(id) => {
            if Some(id.as_str()) != self_name {
                deps.push(id.clone());
            }
            true
        }
        Expr::Member(_, prop) if prop == "length" => true,
        Expr::Binary(BinOp::UShr, _, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0 && !n.is_sign_negative()) => {
            true
        }
        Expr::Binary(BinOp::Add, l, r) => {
            collect_nonneg_expr_deps(l, self_name, deps)
                && collect_nonneg_expr_deps(r, self_name, deps)
        }
        Expr::Cond(_, t, e) => {
            collect_nonneg_expr_deps(t, self_name, deps)
                && collect_nonneg_expr_deps(e, self_name, deps)
        }
        _ => false,
    }
}

/// Whether `expr` is guaranteed to evaluate to a non-negative integer `>= 0`.
fn is_expr_nonneg_int(expr: &Expr, self_name: Option<&str>, known: &HashSet<String>) -> bool {
    if exact_nonneg_i31(expr).is_some() {
        return true;
    }
    match expr {
        Expr::Ident(id) => Some(id.as_str()) == self_name || known.contains(id),
        Expr::Member(_, prop) if prop == "length" => true,
        Expr::Binary(BinOp::UShr, _, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0 && !n.is_sign_negative()) => {
            true
        }
        Expr::Binary(BinOp::Add, l, r) => {
            is_expr_nonneg_int(l, self_name, known) && is_expr_nonneg_int(r, self_name, known)
        }
        Expr::Cond(_, t, e) => {
            is_expr_nonneg_int(t, self_name, known) && is_expr_nonneg_int(e, self_name, known)
        }
        _ => false,
    }
}

struct StrSliceReadAudit<'a> {
    sub: &'a str,
    len_var: Option<&'a str>,
    len_var_nonneg: bool,
    nonneg_locals: &'a HashSet<String>,
    total_reads: usize,
    char_code_reads: usize,
    length_reads: usize,
    bad: bool,
    all_char_code_in_guarded_loop: bool,
    guarded_counters: Vec<String>,
}

fn stmt_zero_init_ident(stmt: &Stmt) -> Option<&str> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs))
            if exact_nonneg_i31(rhs) == Some(0) =>
        {
            Some(lhs.as_str())
        }
        Stmt::Let(lhs, Some(rhs)) | Stmt::Const(lhs, rhs) if exact_nonneg_i31(rhs) == Some(0) => {
            Some(lhs.as_str())
        }
        _ => None,
    }
}

fn loop_only_increments_counter_by_one(body: &[Stmt], counter: &str) -> bool {
    let mut writes = 0usize;
    let mut bad = false;
    let res = visit_local_writes_stmts(body, |name, kind, ctx| {
        if name != counter || !ctx.scope.targets_outer() {
            return;
        }
        if !ctx.scope.is_direct() {
            bad = true;
            return;
        }
        match kind {
            LocalWrite::Assign(rhs) => {
                let is_inc = match_add_pair(rhs).is_some_and(|(l, r)| {
                    (matches!(l, Expr::Ident(id) if id == counter)
                        && exact_nonneg_i31(r) == Some(1))
                        || (matches!(r, Expr::Ident(id) if id == counter)
                            && exact_nonneg_i31(l) == Some(1))
                });
                if is_inc {
                    writes += 1;
                } else {
                    bad = true;
                }
            }
            _ => bad = true,
        }
    });
    !res.has_raw && !bad && writes == 1
}

impl StrSliceReadAudit<'_> {
    fn audit_stmts(&mut self, stmts: &[Stmt]) {
        let mut prev_zero: Option<&str> = None;
        for stmt in stmts {
            if self.bad {
                return;
            }
            match stmt {
                Stmt::LoopForever(lp_body) => {
                    let guard = self.check_loop_guard_counter(lp_body, prev_zero);
                    if let Some(ref cnt) = guard {
                        self.guarded_counters.push(cnt.clone());
                    }
                    self.audit_stmts(lp_body);
                    if guard.is_some() {
                        self.guarded_counters.pop();
                    }
                    prev_zero = None;
                }
                Stmt::Block(inner) => {
                    self.audit_stmts(inner);
                    prev_zero = None;
                }
                Stmt::If(cond, then_b, else_b) => {
                    self.visit_expr(cond);
                    self.audit_stmts(then_b);
                    if let Some(eb) = else_b {
                        self.audit_stmts(eb);
                    }
                    prev_zero = None;
                }
                _ => {
                    self.visit_stmt(stmt);
                    prev_zero = stmt_zero_init_ident(stmt);
                }
            }
        }
    }

    fn check_loop_guard_counter(&self, stmts: &[Stmt], prev_zero: Option<&str>) -> Option<String> {
        let first = stmts.first()?;
        let Stmt::If(cond, then_b, None) = first else {
            return None;
        };
        if !matches!(then_b.last(), Some(Stmt::Break(_) | Stmt::Return(_))) {
            return None;
        }
        let matches_limit = |e: &Expr| -> Option<bool> {
            match e {
                Expr::Member(obj, prop) if prop == "length" => {
                    matches!(obj.as_ref(), Expr::Ident(id) if id == self.sub).then_some(true)
                }
                Expr::Ident(id) if self.len_var == Some(id.as_str()) => Some(self.len_var_nonneg),
                _ => None,
            }
        };
        let accept_cnt = |cnt: &str, lim_nonneg: bool, is_ge: bool| -> Option<String> {
            if self.nonneg_locals.contains(cnt) {
                return Some(cnt.to_owned());
            }
            if prev_zero == Some(cnt)
                && (lim_nonneg || is_ge)
                && loop_only_increments_counter_by_one(stmts, cnt)
            {
                return Some(cnt.to_owned());
            }
            None
        };
        match cond {
            Expr::Binary(BinOp::StrictEq, l, r) => {
                if let Some(lim_nonneg) = matches_limit(r) {
                    let Expr::Ident(cnt) = l.as_ref() else {
                        return None;
                    };
                    accept_cnt(cnt, lim_nonneg, false)
                } else if let Some(lim_nonneg) = matches_limit(l) {
                    let Expr::Ident(cnt) = r.as_ref() else {
                        return None;
                    };
                    accept_cnt(cnt, lim_nonneg, false)
                } else {
                    None
                }
            }
            Expr::Binary(BinOp::Ge, l, r) => {
                let lim_nonneg = matches_limit(r)?;
                let Expr::Ident(cnt) = l.as_ref() else {
                    return None;
                };
                accept_cnt(cnt, lim_nonneg, true)
            }
            Expr::Binary(BinOp::Le, l, r) => {
                let lim_nonneg = matches_limit(l)?;
                let Expr::Ident(cnt) = r.as_ref() else {
                    return None;
                };
                accept_cnt(cnt, lim_nonneg, true)
            }
            _ => None,
        }
    }
}

impl Visit for StrSliceReadAudit<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if self.bad {
            return;
        }
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::LoopForever(body) => {
                let guard = self.check_loop_guard_counter(body, None);
                if let Some(ref cnt) = guard {
                    self.guarded_counters.push(cnt.clone());
                }
                self.audit_stmts(body);
                if guard.is_some() {
                    self.guarded_counters.pop();
                }
            }
            Stmt::While(cond, body) => {
                self.visit_expr(cond);
                let guard = match cond {
                    Expr::Binary(BinOp::Lt, l, r)
                        if matches!(r.as_ref(), Expr::Member(obj, p) if p == "length" && matches!(obj.as_ref(), Expr::Ident(id) if id == self.sub))
                            || self.len_var.is_some_and(
                                |lv| matches!(r.as_ref(), Expr::Ident(id) if id == lv),
                            ) =>
                    {
                        if let Expr::Ident(cnt) = l.as_ref() {
                            self.nonneg_locals.contains(cnt).then(|| cnt.clone())
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(ref cnt) = guard {
                    self.guarded_counters.push(cnt.clone());
                }
                self.audit_stmts(body);
                if guard.is_some() {
                    self.guarded_counters.pop();
                }
            }
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.bad {
            return;
        }
        match expr {
            Expr::Call(callee, args) => {
                if let Expr::Member(recv, prop) = callee.as_ref() {
                    if prop == "charCodeAt"
                        && matches!(recv.as_ref(), Expr::Ident(id) if id == self.sub)
                    {
                        if let [ArgOrElem::Value(idx)] = args.as_slice() {
                            let idx_guarded = matches!(
                                idx,
                                Expr::Ident(id) if self.guarded_counters.iter().any(|g| g == id)
                            );
                            if !idx_guarded && !is_expr_nonneg_int(idx, None, self.nonneg_locals) {
                                self.bad = true;
                                return;
                            }
                            self.total_reads += 1;
                            self.char_code_reads += 1;
                            if !idx_guarded {
                                self.all_char_code_in_guarded_loop = false;
                            }
                            self.visit_expr(idx);
                            return;
                        }
                        self.bad = true;
                        return;
                    }
                }
                jsast::walk_expr(self, expr);
            }
            Expr::Member(obj, prop)
                if prop == "length"
                    && matches!(obj.as_ref(), Expr::Ident(id) if id == self.sub) =>
            {
                self.total_reads += 1;
                self.length_reads += 1;
            }
            Expr::Ident(id) if id == self.sub => {
                self.bad = true;
            }
            Expr::Assign(AssignTarget::Ident(id), rhs) if id == self.sub => {
                self.bad = true;
                self.visit_expr(rhs);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

struct StrSliceRewriter<'a> {
    sub: &'a str,
    base: &'a str,
    start: Expr,
    len_repl: Option<Expr>,
}

impl VisitMut for StrSliceRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Call(callee, args) => {
                if let Expr::Member(recv, prop) = callee.as_mut() {
                    if prop == "charCodeAt"
                        && matches!(recv.as_ref(), Expr::Ident(id) if id == self.sub)
                    {
                        if let [ArgOrElem::Value(idx)] = args.as_mut_slice() {
                            self.visit_expr_mut(idx);
                            **recv = jsast::id(self.base);
                            let orig_idx = std::mem::replace(idx, Expr::Undefined);
                            *idx = if exact_nonneg_i31(&self.start) == Some(0) {
                                orig_idx
                            } else if exact_nonneg_i31(&orig_idx) == Some(0) {
                                self.start.clone()
                            } else {
                                jsast::binary(BinOp::Add, self.start.clone(), orig_idx)
                            };
                            return;
                        }
                    }
                }
                jsast::walk_expr_mut(self, expr);
            }
            Expr::Member(obj, prop)
                if prop == "length"
                    && matches!(obj.as_ref(), Expr::Ident(id) if id == self.sub) =>
            {
                if let Some(repl) = &self.len_repl {
                    *expr = repl.clone();
                }
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }
}

/// Elides non-escaping local JS string `.slice(start[, end])` allocations whose sole consumers
/// are `.charCodeAt(idx)` (and optionally `.length`), rewriting `sub.charCodeAt(idx)` directly
/// to `base.charCodeAt(start + idx)` with zero string allocation.
pub(super) fn elide_non_escaping_str_slices(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let nonneg_locals = collect_nonneg_locals(body, local_names, &rw.usage);
    let mut changed = false;

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i < stmts.len() {
            let candidate = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(sub), rhs)) => {
                    match_local_range_slice_call(rhs, local_names)
                        .map(|(b, s, e)| (sub.clone(), b.to_owned(), s.clone(), e.cloned(), false))
                }
                Stmt::Let(sub, Some(rhs)) | Stmt::Const(sub, rhs) => {
                    match_local_range_slice_call(rhs, local_names)
                        .map(|(b, s, e)| (sub.clone(), b.to_owned(), s.clone(), e.cloned(), true))
                }
                _ => None,
            };
            let Some((sub, base, start, end_opt, is_decl)) = candidate else {
                i += 1;
                continue;
            };
            if sub == base
                || !local_names.contains(&sub)
                || rw
                    .usage
                    .get(&sub)
                    .is_none_or(|u| u.writes != 1 || u.reads == 0 || u.in_closure || u.shadowed)
            {
                i += 1;
                continue;
            }
            let start_ident = match &start {
                Expr::Ident(id) if local_names.contains(id) && id != &sub => Some(id.clone()),
                _ => None,
            };
            let start_nonneg = exact_nonneg_i31(&start).is_some()
                || start_ident
                    .as_ref()
                    .is_some_and(|id| nonneg_locals.contains(id));
            if !start_nonneg || (start_ident.is_none() && exact_nonneg_i31(&start).is_none()) {
                i += 1;
                continue;
            }

            let mut is_suffix_slice = false;
            let mut len_ident: Option<String> = None;
            let mut len_nonneg = false;
            let mut suffix_len_expr: Option<Expr> = None;
            match &end_opt {
                None => {
                    is_suffix_slice = true;
                    suffix_len_expr = Some(jsast::cond(
                        jsast::binary(
                            BinOp::Gt,
                            jsast::member(jsast::id(&base), "length"),
                            start.clone(),
                        ),
                        jsast::binary(
                            BinOp::Sub,
                            jsast::member(jsast::id(&base), "length"),
                            start.clone(),
                        ),
                        jsast::num(0),
                    ));
                }
                Some(end_expr) => {
                    if matches!(end_expr, Expr::Member(obj, p) if p == "length" && matches!(obj.as_ref(), Expr::Ident(id) if id == &base))
                    {
                        is_suffix_slice = true;
                        suffix_len_expr = Some(jsast::cond(
                            jsast::binary(
                                BinOp::Gt,
                                jsast::member(jsast::id(&base), "length"),
                                start.clone(),
                            ),
                            jsast::binary(
                                BinOp::Sub,
                                jsast::member(jsast::id(&base), "length"),
                                start.clone(),
                            ),
                            jsast::num(0),
                        ));
                    } else if let Some((a, b)) = match_add_pair(end_expr) {
                        let other = if a == &start {
                            Some(b)
                        } else if b == &start {
                            Some(a)
                        } else {
                            None
                        };
                        if let Some(Expr::Ident(lid)) = other {
                            if local_names.contains(lid) && lid != &sub {
                                len_ident = Some(lid.clone());
                                len_nonneg = nonneg_locals.contains(lid);
                                for prev in stmts[..i].iter().rev() {
                                    let assigned_lid = match prev {
                                        Stmt::ExprStmt(Expr::Assign(
                                            AssignTarget::Ident(lhs),
                                            rhs,
                                        )) if lhs == lid => Some(rhs.as_ref()),
                                        Stmt::Let(lhs, Some(rhs)) | Stmt::Const(lhs, rhs)
                                            if lhs == lid =>
                                        {
                                            Some(rhs)
                                        }
                                        _ => None,
                                    };
                                    if let Some(rhs) = assigned_lid {
                                        if is_length_minus_start(rhs, &base, &start) {
                                            is_suffix_slice = true;
                                            suffix_len_expr = Some(jsast::cond(
                                                jsast::binary(
                                                    BinOp::Gt,
                                                    jsast::id(lid),
                                                    jsast::num(0),
                                                ),
                                                jsast::id(lid),
                                                jsast::num(0),
                                            ));
                                        }
                                        break;
                                    }
                                    let mut clobbered = false;
                                    let wres = visit_local_writes_stmts(
                                        std::slice::from_ref(prev),
                                        |w, _, ctx| {
                                            if ctx.scope.targets_outer()
                                                && (w == base
                                                    || w == lid
                                                    || start_ident.as_deref() == Some(w))
                                            {
                                                clobbered = true;
                                            }
                                        },
                                    );
                                    if wres.has_raw || clobbered {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !is_suffix_slice && !(len_ident.is_some() && len_nonneg) {
                i += 1;
                continue;
            }

            let tail = &stmts[i + 1..];
            if tail.is_empty() {
                i += 1;
                continue;
            }
            let mut dep_written = false;
            let wres = visit_local_writes_stmts(tail, |w, _, ctx| {
                if ctx.scope.targets_outer()
                    && (w == base
                        || start_ident.as_deref() == Some(w)
                        || len_ident.as_deref() == Some(w))
                {
                    dep_written = true;
                }
            });
            if wres.has_raw || dep_written {
                i += 1;
                continue;
            }

            let len_var_nonneg = len_nonneg
                || len_ident
                    .as_deref()
                    .is_some_and(|lid| limit_is_guarded_suffix_len(stmts, i, lid, &base, &start));
            let mut audit = StrSliceReadAudit {
                sub: &sub,
                len_var: len_ident.as_deref(),
                len_var_nonneg,
                nonneg_locals: &nonneg_locals,
                total_reads: 0,
                char_code_reads: 0,
                length_reads: 0,
                bad: false,
                all_char_code_in_guarded_loop: true,
                guarded_counters: Vec::new(),
            };
            audit.audit_stmts(tail);
            let total_fn_reads = rw.usage[&sub].reads;
            let ok = !audit.bad
                && audit.char_code_reads >= 1
                && audit.total_reads == total_fn_reads
                && (is_suffix_slice
                    || (audit.length_reads == 0 && audit.all_char_code_in_guarded_loop));
            if !ok {
                i += 1;
                continue;
            }

            let mut rewriter = StrSliceRewriter {
                sub: &sub,
                base: &base,
                start,
                len_repl: if is_suffix_slice {
                    suffix_len_expr
                } else {
                    None
                },
            };
            for s in &mut stmts[i + 1..] {
                rewriter.visit_stmt_mut(s);
            }
            if is_decl {
                stmts[i] = Stmt::Let(sub, None);
                i += 1;
            } else {
                stmts.remove(i);
            }
            changed = true;
        }
    });
    changed
}

fn strip_linear_search_arm_break(arm: &[Stmt]) -> Option<Vec<Stmt>> {
    fn has_bad_ctrl(stmts: &[Stmt], in_nested_loop: bool) -> bool {
        for s in stmts {
            match s {
                Stmt::Continue(_) => return true,
                Stmt::Break(None) if !in_nested_loop => return true,
                Stmt::FunctionDecl { .. } => {}
                Stmt::Block(b) => {
                    if has_bad_ctrl(b, in_nested_loop) {
                        return true;
                    }
                }
                Stmt::While(_, b) | Stmt::LoopForever(b) => {
                    if has_bad_ctrl(b, true) {
                        return true;
                    }
                }
                Stmt::If(_, tb, eb) => {
                    if has_bad_ctrl(tb, in_nested_loop)
                        || eb.as_ref().is_some_and(|e| has_bad_ctrl(e, in_nested_loop))
                    {
                        return true;
                    }
                }
                Stmt::Labeled(_, inner) => {
                    if has_bad_ctrl(std::slice::from_ref(inner), in_nested_loop) {
                        return true;
                    }
                }
                Stmt::Switch(_, cases) => {
                    for c in cases {
                        if has_bad_ctrl(c.body(), true) {
                            return true;
                        }
                    }
                }
                Stmt::TryCatch { body, handler, .. }
                    if has_bad_ctrl(body, in_nested_loop)
                        || has_bad_ctrl(handler, in_nested_loop) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }
    let last = arm.last()?;
    let (prefix, keep_last) = match last {
        Stmt::Break(None) => (&arm[..arm.len() - 1], false),
        Stmt::Break(Some(_)) | Stmt::Return(_) | Stmt::Throw(_) => (&arm[..arm.len() - 1], true),
        _ => return None,
    };
    if has_bad_ctrl(prefix, false) {
        return None;
    }
    let mut out = prefix.to_vec();
    if keep_last {
        out.push(last.clone());
    }
    Some(out)
}

fn is_counter_inc_by_one(stmt: &Stmt, counter: &str) -> bool {
    let Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) = stmt else {
        return false;
    };
    if lhs != counter {
        return false;
    }
    let Some((l, r)) = match_add_pair(rhs) else {
        return false;
    };
    (matches!(l, Expr::Ident(id) if id == counter) && exact_nonneg_i31(r) == Some(1))
        || (matches!(r, Expr::Ident(id) if id == counter) && exact_nonneg_i31(l) == Some(1))
}

/// Checks whether `stmts[..idx]` defines `limit_id = (str_id.length - base_off) | 0` (or plain
/// subtraction) preceded by a terminating bounds guard `if (base_off > str_id.length) { break/return/throw }`
/// (or symmetric `str_id.length < base_off`), proving `limit_id >= 0`.
fn limit_is_guarded_suffix_len(
    stmts: &[Stmt],
    idx: usize,
    limit_id: &str,
    str_id: &str,
    base_off: &Expr,
) -> bool {
    let mut def_pos = None;
    for (k, prev) in stmts[..idx].iter().enumerate().rev() {
        let assigned = match prev {
            Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(lhs), rhs)) if lhs == limit_id => {
                Some(rhs.as_ref())
            }
            Stmt::Let(lhs, Some(rhs)) | Stmt::Const(lhs, rhs) if lhs == limit_id => Some(rhs),
            _ => None,
        };
        if let Some(rhs) = assigned {
            if is_length_minus_start(rhs, str_id, base_off) {
                def_pos = Some(k);
            }
            break;
        }
        let mut clobbered = false;
        let wres = visit_local_writes_stmts(std::slice::from_ref(prev), |w, _, ctx| {
            if ctx.scope.targets_outer()
                && (w == limit_id || w == str_id || matches!(base_off, Expr::Ident(b) if b == w))
            {
                clobbered = true;
            }
        });
        if wres.has_raw || clobbered {
            return false;
        }
    }
    let Some(def_pos) = def_pos else {
        return false;
    };
    let is_str_len = |e: &Expr| matches!(e, Expr::Member(obj, p) if p == "length" && matches!(obj.as_ref(), Expr::Ident(id) if id == str_id));
    for prev in stmts[..def_pos].iter().rev() {
        if let Stmt::If(cond, then_b, None) = prev {
            if matches!(
                then_b.last(),
                Some(Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_) | Stmt::Throw(_))
            ) {
                let guards_oob = match cond {
                    Expr::Binary(BinOp::Gt | BinOp::Ge, l, r) => {
                        l.as_ref() == base_off && is_str_len(r)
                    }
                    Expr::Binary(BinOp::Lt | BinOp::Le, l, r) => {
                        is_str_len(l) && r.as_ref() == base_off
                    }
                    _ => false,
                };
                if guards_oob {
                    return true;
                }
            }
        }
        let mut clobbered = false;
        let wres = visit_local_writes_stmts(std::slice::from_ref(prev), |w, _, ctx| {
            if ctx.scope.targets_outer()
                && (w == str_id || matches!(base_off, Expr::Ident(b) if b == w))
            {
                clobbered = true;
            }
        });
        if wres.has_raw || clobbered {
            return false;
        }
    }
    false
}

/// Folds canonical linear single-code-unit `charCodeAt` search loops
/// (`n = 0; for (;;) { if (n === limit) { ...; break; } if (s.charCodeAt([b + ]n) === wanted) { ...; break; } n = n + 1 | 0; }`)
/// into `s.indexOf(String.fromCharCode(wanted), b)` with an exact `(wanted & 65535) === wanted`
/// guard so out-of-range/NaN values never falsely match.
pub(super) fn fold_char_code_linear_search_to_index_of(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    if local_names.is_empty() {
        return false;
    }
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return false;
    }
    let nonneg_locals = collect_nonneg_locals(body, local_names, &rw.usage);
    let mut changed = false;

    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let init_counter = match &stmts[i] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(n), rhs))
                    if local_names.contains(n) && exact_nonneg_i31(rhs) == Some(0) =>
                {
                    Some(n.clone())
                }
                _ => None,
            };
            let Some(counter) = init_counter else {
                i += 1;
                continue;
            };
            let Stmt::LoopForever(lp_body) = &stmts[i + 1] else {
                i += 1;
                continue;
            };
            if lp_body.len() != 3 || !is_counter_inc_by_one(&lp_body[2], &counter) {
                i += 1;
                continue;
            }
            let (Stmt::If(lim_cond, not_found_arm, None), Stmt::If(eq_cond, found_arm, None)) =
                (&lp_body[0], &lp_body[1])
            else {
                i += 1;
                continue;
            };
            let limit_expr = match lim_cond {
                Expr::Binary(BinOp::StrictEq | BinOp::Ge, l, r) if matches!(l.as_ref(), Expr::Ident(id) if id == &counter) => {
                    Some(r.as_ref().clone())
                }
                Expr::Binary(BinOp::StrictEq | BinOp::Le, l, r) if matches!(r.as_ref(), Expr::Ident(id) if id == &counter) => {
                    Some(l.as_ref().clone())
                }
                _ => None,
            };
            let Some(limit_expr) = limit_expr else {
                i += 1;
                continue;
            };

            let extract_char_eq = |cond: &Expr| -> Option<(String, Option<Expr>, Expr)> {
                let Expr::Binary(BinOp::StrictEq, l, r) = cond else {
                    return None;
                };
                let parse_cc = |e: &Expr| -> Option<(String, Option<Expr>)> {
                    let Expr::Call(callee, args) = e else {
                        return None;
                    };
                    let Expr::Member(recv, prop) = callee.as_ref() else {
                        return None;
                    };
                    if prop != "charCodeAt" {
                        return None;
                    }
                    let Expr::Ident(s_id) = recv.as_ref() else {
                        return None;
                    };
                    if s_id == &counter || !local_names.contains(s_id) {
                        return None;
                    }
                    let [ArgOrElem::Value(idx)] = args.as_slice() else {
                        return None;
                    };
                    if matches!(idx, Expr::Ident(id) if id == &counter) {
                        return Some((s_id.clone(), None));
                    }
                    let (a, b) = match_add_pair(idx)?;
                    if matches!(a, Expr::Ident(id) if id == &counter) {
                        Some((s_id.clone(), Some(b.clone())))
                    } else if matches!(b, Expr::Ident(id) if id == &counter) {
                        Some((s_id.clone(), Some(a.clone())))
                    } else {
                        None
                    }
                };
                if let Some((s_id, off)) = parse_cc(l) {
                    Some((s_id, off, r.as_ref().clone()))
                } else if let Some((s_id, off)) = parse_cc(r) {
                    Some((s_id, off, l.as_ref().clone()))
                } else {
                    None
                }
            };
            let Some((str_id, base_off_opt, wanted_expr)) = extract_char_eq(eq_cond) else {
                i += 1;
                continue;
            };
            let limit_ok = match &limit_expr {
                Expr::Ident(id) => {
                    id != &counter
                        && local_names.contains(id)
                        && (nonneg_locals.contains(id)
                            || base_off_opt.as_ref().is_some_and(|off| {
                                limit_is_guarded_suffix_len(stmts, i, id, &str_id, off)
                            }))
                }
                Expr::Member(obj, p) if p == "length" => {
                    matches!(obj.as_ref(), Expr::Ident(id) if id != &counter && local_names.contains(id))
                }
                other => exact_nonneg_i31(other).is_some(),
            };
            if !limit_ok {
                i += 1;
                continue;
            }
            let base_off_ok = match &base_off_opt {
                None => true,
                Some(Expr::Ident(id)) => {
                    id != &counter && local_names.contains(id) && nonneg_locals.contains(id)
                }
                Some(other) => exact_nonneg_i31(other).is_some(),
            };
            let wanted_ok = match &wanted_expr {
                Expr::Ident(id) => id != &counter && local_names.contains(id),
                other => exact_nonneg_i31(other).is_some_and(|v| v <= 0xffff),
            };
            if !base_off_ok || !wanted_ok {
                i += 1;
                continue;
            }
            let (Some(mut nf_body), Some(mut f_body)) = (
                strip_linear_search_arm_break(not_found_arm),
                strip_linear_search_arm_break(found_arm),
            ) else {
                i += 1;
                continue;
            };

            let valid_u16_guard = if exact_nonneg_i31(&wanted_expr).is_some_and(|v| v <= 0xffff) {
                jsast::binary(BinOp::Gt, limit_expr.clone(), jsast::num(0))
            } else {
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(BinOp::BitAnd, wanted_expr.clone(), jsast::num(65535)),
                        wanted_expr.clone(),
                    ),
                    jsast::binary(BinOp::Gt, limit_expr.clone(), jsast::num(0)),
                )
            };
            let needle_expr = if let Some(code) = exact_nonneg_i31(&wanted_expr) {
                if let Some(ch) = char::from_u32(code) {
                    jsast::string(ch.to_string())
                } else {
                    jsast::method_call(jsast::id("String"), "fromCharCode", vec![wanted_expr])
                }
            } else {
                jsast::method_call(jsast::id("String"), "fromCharCode", vec![wanted_expr])
            };
            let index_of_call = match &base_off_opt {
                None => jsast::method_call(jsast::id(&str_id), "indexOf", vec![needle_expr]),
                Some(off) => jsast::method_call(
                    jsast::id(&str_id),
                    "indexOf",
                    vec![needle_expr, off.clone()],
                ),
            };
            let search_assign = jsast::assign_stmt(
                AssignTarget::ident(&counter),
                jsast::cond(valid_u16_guard, index_of_call, jsast::num(-1)),
            );
            let upper_bound = match &base_off_opt {
                None => limit_expr.clone(),
                Some(off) => jsast::binary(BinOp::Add, off.clone(), limit_expr.clone()),
            };
            let hit_cond = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, jsast::id(&counter), jsast::num(-1)),
                jsast::binary(BinOp::Lt, jsast::id(&counter), upper_bound),
            );
            if let Some(off) = base_off_opt {
                f_body.insert(
                    0,
                    jsast::assign_stmt(
                        AssignTarget::ident(&counter),
                        jsast::binary(BinOp::Sub, jsast::id(&counter), off),
                    ),
                );
            }
            nf_body.insert(
                0,
                jsast::assign_stmt(AssignTarget::ident(&counter), limit_expr),
            );
            stmts[i] = search_assign;
            stmts[i + 1] = jsast::if_else(hit_cond, f_body, nf_body);
            changed = true;
            i += 2;
        }
    });
    changed
}
