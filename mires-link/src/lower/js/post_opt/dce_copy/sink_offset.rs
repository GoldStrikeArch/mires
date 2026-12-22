//! Sinking single-use 1-byte pointer-offset allocations into guarded byte-op `else` fallbacks.

use std::collections::HashSet;

use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt, UnOp, Visit};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::{
    any_local_expr_in_stmts, expr_has_call, expr_has_side_effect, expr_mentions_ident,
    rt_shim_call, scan_local_rw_usage, visit_local_blocks_mut, visit_local_writes_expr_with,
    WriteScanMode,
};

// =============================================================================================
// Sinking single-use 1-byte pointer-offset allocations into guarded byte-op `else` fallbacks
// =============================================================================================

struct MatchedOffsetRhs {
    base: Expr,
    base_root: String,
    base_is_member: bool,
    delta: Expr,
    delta_ident: Option<String>,
    keep_scale: bool,
}

fn match_offset_base(expr: &Expr) -> Option<(String, bool)> {
    match expr {
        Expr::Ident(id) => Some((id.clone(), false)),
        Expr::Member(obj, _) => match obj.as_ref() {
            Expr::Ident(id) => Some((id.clone(), true)),
            _ => None,
        },
        _ => None,
    }
}

fn match_offset_obj_lit<'a>(
    fields: &'a [(jsast::PropKey, Expr)],
    expected_base: Option<&Expr>,
    expected_delta: Option<&Expr>,
) -> Option<(&'a Expr, &'a Expr, bool)> {
    use mires_jsast::ptr;
    let keep_scale = match fields.len() {
        2 => false,
        3 => true,
        _ => return None,
    };
    let buf = fields.iter().find(|(k, _)| k == ptr::BUF).map(|(_, v)| v)?;
    let off = fields.iter().find(|(k, _)| k == ptr::OFF).map(|(_, v)| v)?;
    let Expr::Member(base, b_prop) = buf else {
        return None;
    };
    if b_prop != ptr::BUF {
        return None;
    }
    if let Some(exp) = expected_base {
        if base.as_ref() != exp {
            return None;
        }
    }
    let Expr::Binary(BinOp::Add, off_lhs, delta) = off else {
        return None;
    };
    if !matches!(off_lhs.as_ref(), Expr::Member(o_base, o_prop) if o_prop == ptr::OFF && o_base == base)
    {
        return None;
    }
    if let Some(exp_d) = expected_delta {
        if delta.as_ref() != exp_d {
            return None;
        }
    } else if !matches!(delta.as_ref(), Expr::Num(n) if n.is_finite() && *n != 0.0) {
        return None;
    }
    if keep_scale {
        let scale = fields
            .iter()
            .find(|(k, _)| k == ptr::SCALE)
            .map(|(_, v)| v)?;
        if !matches!(scale, Expr::Member(s_base, s_prop) if s_prop == ptr::SCALE && s_base == base)
        {
            return None;
        }
    }
    Some((base.as_ref(), delta.as_ref(), keep_scale))
}

fn match_byte_offset_rhs(rhs: &Expr, k: &str) -> Option<MatchedOffsetRhs> {
    let (base, delta, keep_scale) = match rhs {
        Expr::Cond(cond, then_e, else_e) => {
            let Expr::Binary(BinOp::StrictEq, delta_cond, zero) = cond.as_ref() else {
                return None;
            };
            if !matches!(zero.as_ref(), Expr::Num(n) if *n == 0.0) {
                return None;
            }
            let Expr::Object(fields) = else_e.as_ref() else {
                return None;
            };
            match_offset_obj_lit(fields, Some(then_e), Some(delta_cond))?
        }
        Expr::Object(fields) => match_offset_obj_lit(fields, None, None)?,
        _ => return None,
    };
    let (base_root, base_is_member) = match_offset_base(base)?;
    if base_root == k {
        return None;
    }
    let delta_ident = match delta {
        Expr::Ident(id) if id != k => Some(id.clone()),
        Expr::Num(n) if n.is_finite() => None,
        _ => return None,
    };
    Some(MatchedOffsetRhs {
        base: base.clone(),
        base_root,
        base_is_member,
        delta: delta.clone(),
        delta_ident,
        keep_scale,
    })
}

fn materialize_offset_expr(slot_name: &str, delta: &Expr, keep_scale: bool) -> Expr {
    use mires_jsast::ptr;
    let base = jsast::id(slot_name);
    let mut fields = vec![
        (ptr::BUF, jsast::member(base.clone(), ptr::BUF)),
        (
            ptr::OFF,
            jsast::binary(
                BinOp::Add,
                jsast::member(base.clone(), ptr::OFF),
                delta.clone(),
            ),
        ),
    ];
    if keep_scale {
        fields.push((ptr::SCALE, jsast::member(base.clone(), ptr::SCALE)));
    }
    let obj = jsast::object_of(fields);
    if matches!(delta, Expr::Num(n) if *n != 0.0) {
        obj
    } else {
        jsast::cond(
            jsast::binary(BinOp::StrictEq, delta.clone(), jsast::num(0)),
            base,
            obj,
        )
    }
}

fn is_safe_offset_intervening_stmt(
    stmt: &Stmt,
    k: &str,
    base_root: &str,
    delta_ident: Option<&str>,
) -> bool {
    let is_safe_call = |expr: &Expr| -> bool {
        if !expr_has_call(expr) {
            return !expr_has_side_effect(expr);
        }
        matches!(
            rt_shim_call(expr),
            Some((ShimHelper::SliceFromParts | ShimHelper::Sfp, args))
                if args.iter().all(|a| !expr_has_call(a.expr()) && !expr_has_side_effect(a.expr()))
        )
    };
    match stmt {
        Stmt::Comment(_) | Stmt::Loc(_) => true,
        Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(dst), rhs)) => {
            dst != k
                && dst != base_root
                && delta_ident != Some(dst.as_str())
                && !expr_mentions_ident(rhs, k)
                && is_safe_call(rhs)
        }
        Stmt::ExprStmt(expr) => !expr_mentions_ident(expr, k) && is_safe_call(expr),
        _ => false,
    }
}

fn flatten_and_refs<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary(BinOp::And, lhs, rhs) = expr {
        flatten_and_refs(lhs, out);
        flatten_and_refs(rhs, out);
    } else {
        out.push(expr);
    }
}

fn flatten_and_owned(expr: Expr, out: &mut Vec<Expr>) {
    if let Expr::Binary(BinOp::And, lhs, rhs) = expr {
        flatten_and_owned(*lhs, out);
        flatten_and_owned(*rhs, out);
    } else {
        out.push(expr);
    }
}

fn fold_and_chain(terms: Vec<Expr>) -> Expr {
    terms
        .into_iter()
        .reduce(|acc, e| jsast::binary(BinOp::And, acc, e))
        .expect("non-empty && chain")
}

fn is_typeof_eq_str(expr: &Expr, ident: &str, ty: &str) -> bool {
    matches!(
        expr,
        Expr::Binary(BinOp::StrictEq, lhs, rhs)
            if matches!(lhs.as_ref(), Expr::Unary(UnOp::TypeOf, inner) if matches!(inner.as_ref(), Expr::Ident(id) if id == ident))
                && matches!(rhs.as_ref(), Expr::Str(s) if s == ty)
    )
}

fn is_guarded_tag_undef_check(expr: &Expr, k: &str) -> Option<&'static str> {
    use mires_jsast::ptr;
    let Expr::Binary(BinOp::StrictEq, lhs, rhs) = expr else {
        return None;
    };
    if !matches!(rhs.as_ref(), Expr::Undefined) {
        return None;
    }
    let Expr::Member(obj, prop) = lhs.as_ref() else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == k) {
        return None;
    }
    match prop.as_str() {
        p if p == ptr::SCALE => Some(ptr::SCALE),
        p if p == ptr::WINDOW => Some(ptr::WINDOW),
        "$es" => Some("$es"),
        "$f" => Some("$f"),
        "$pv" => Some("$pv"),
        "$pr" => Some("$pr"),
        _ => None,
    }
}

fn validate_guarded_offset_cond(
    cond: &Expr,
    k: &str,
    slot_name: &str,
    delta_ident: Option<&str>,
) -> bool {
    use mires_jsast::ptr;
    let mut writes_protected = false;
    visit_local_writes_expr_with(cond, WriteScanMode::ALL, |name, _, _| {
        if name == slot_name || delta_ident == Some(name) {
            writes_protected = true;
        }
    });
    if writes_protected {
        return false;
    }

    let mut terms = Vec::new();
    flatten_and_refs(cond, &mut terms);

    let mut has_not_null = false;
    let mut has_typeof_obj = false;
    let mut has_scale_undef = false;
    let mut buf_count = 0usize;
    let mut off_count = 0usize;

    for term in terms {
        if !expr_mentions_ident(term, k) {
            continue;
        }
        if matches!(
            term,
            Expr::Binary(BinOp::StrictNe, lhs, rhs)
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == k)
                    && matches!(rhs.as_ref(), Expr::Null)
        ) {
            has_not_null = true;
            continue;
        }
        if is_typeof_eq_str(term, k, "object") {
            has_typeof_obj = true;
            continue;
        }
        if let Some(tag) = is_guarded_tag_undef_check(term, k) {
            if tag == ptr::SCALE {
                has_scale_undef = true;
            }
            continue;
        }
        if let Expr::Seq(items) = term {
            if items.len() == 2 {
                if let Expr::Assign(AssignTarget::Ident(var), rhs) = &items[0] {
                    if let Expr::Member(obj, prop) = rhs.as_ref() {
                        if matches!(obj.as_ref(), Expr::Ident(id) if id == k)
                            && var != k
                            && var != slot_name
                            && delta_ident != Some(var.as_str())
                        {
                            if prop == ptr::BUF && !expr_mentions_ident(&items[1], k) {
                                buf_count += 1;
                                continue;
                            }
                            if prop == ptr::OFF && !expr_mentions_ident(&items[1], k) {
                                let mut off_terms = Vec::new();
                                flatten_and_refs(&items[1], &mut off_terms);
                                if off_terms.len() >= 2
                                    && is_typeof_eq_str(off_terms[0], var, "number")
                                {
                                    off_count += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    has_not_null && has_typeof_obj && has_scale_undef && buf_count == 1 && off_count == 1
}

fn rewrite_guarded_offset_cond(cond: &mut Expr, k: &str, slot_name: &str, delta: &Expr) {
    use mires_jsast::ptr;
    fn walk(expr: &mut Expr, k: &str, slot_name: &str, delta: &Expr) {
        if let Expr::Binary(BinOp::And, lhs, rhs) = expr {
            walk(lhs, k, slot_name, delta);
            walk(rhs, k, slot_name, delta);
            return;
        }
        if !expr_mentions_ident(expr, k) {
            return;
        }
        match expr {
            Expr::Binary(BinOp::StrictNe, lhs, _) => {
                if let Expr::Ident(id) = lhs.as_mut() {
                    if id == k {
                        *id = slot_name.to_owned();
                    }
                }
            }
            Expr::Binary(BinOp::StrictEq, lhs, _) => match lhs.as_mut() {
                Expr::Unary(UnOp::TypeOf, inner) => {
                    if let Expr::Ident(id) = inner.as_mut() {
                        if id == k {
                            *id = slot_name.to_owned();
                        }
                    }
                }
                Expr::Member(obj, _) => {
                    if let Expr::Ident(id) = obj.as_mut() {
                        if id == k {
                            *id = slot_name.to_owned();
                        }
                    }
                }
                _ => {}
            },
            Expr::Seq(items) if items.len() == 2 => {
                let mut is_off_var: Option<String> = None;
                if let Expr::Assign(AssignTarget::Ident(var), rhs) = &mut items[0] {
                    if let Expr::Member(obj, prop) = rhs.as_mut() {
                        if let Expr::Ident(id) = obj.as_mut() {
                            if id == k {
                                *id = slot_name.to_owned();
                                if prop == ptr::OFF {
                                    is_off_var = Some(var.clone());
                                }
                            }
                        }
                    }
                }
                if let Some(off_var) = is_off_var {
                    let old_tail = std::mem::replace(&mut items[1], Expr::Undefined);
                    let mut parts = Vec::new();
                    flatten_and_owned(old_tail, &mut parts);
                    let typeof_off = parts.remove(0);
                    let rest = fold_and_chain(parts);
                    let add_and_rest = jsast::seq(vec![
                        jsast::assign(
                            AssignTarget::ident(off_var.clone()),
                            jsast::binary(BinOp::Add, jsast::id(off_var), delta.clone()),
                        ),
                        rest,
                    ]);
                    let check = if matches!(delta, Expr::Num(_)) {
                        jsast::binary(BinOp::And, typeof_off, add_and_rest)
                    } else {
                        let typeof_delta = jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, delta.clone()),
                            jsast::string("number"),
                        );
                        jsast::binary(
                            BinOp::And,
                            typeof_off,
                            jsast::binary(BinOp::And, typeof_delta, add_and_rest),
                        )
                    };
                    items[1] = check;
                }
            }
            _ => {}
        }
    }
    walk(cond, k, slot_name, delta);
}

fn count_ident_reads_expr_local(expr: &Expr, target: &str) -> usize {
    let mut count = 0usize;
    struct Counter<'a> {
        target: &'a str,
        count: &'a mut usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) if id == self.target => *self.count += 1,
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Counter {
        target,
        count: &mut count,
    }
    .visit_expr(expr);
    count
}

fn count_ident_reads_stmts_local(stmts: &[Stmt], target: &str) -> usize {
    let mut count = 0usize;
    struct Counter<'a> {
        target: &'a str,
        count: &'a mut usize,
    }
    impl Visit for Counter<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) if id == self.target => *self.count += 1,
                Expr::Assign(AssignTarget::Ident(_), rhs) => self.visit_expr(rhs),
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    Counter {
        target,
        count: &mut count,
    }
    .visit_stmts(stmts);
    count
}

/// Sinks single-write 1-byte pointer-offset allocations (`k = d === 0 ? p : { $b: p.$b, $o: p.$o +
/// d [, $s: p.$s] }`) into the cold `else` fallback of an immediately following guarded byte
/// `copy_nonoverlapping` / `read_unaligned` `if`, validating `p` directly in the guard and
/// computing `p.$o + d` in place after checking `typeof p.$o === "number"` (and `typeof d ===
/// "number"` for non-constant `d`).
pub(in super::super) fn sink_guarded_byte_offset_allocs(
    body: &mut Vec<Stmt>,
    local_names: &HashSet<String>,
) -> bool {
    let has_slot_obj = any_local_expr_in_stmts(body, |e| {
        matches!(
            e,
            Expr::Object(entries)
                if (entries.len() == 2 || entries.len() == 3)
                    && entries.iter().any(|(k, _)| k == mires_jsast::ptr::BUF)
                    && entries.iter().any(|(k, _)| k == mires_jsast::ptr::OFF)
        )
    });
    if !has_slot_obj {
        return false;
    }
    let rw = scan_local_rw_usage(body, Some(local_names));
    if rw.has_raw {
        return false;
    }

    let mut changed = false;
    visit_local_blocks_mut(body, false, |block| {
        let mut idx = 0usize;
        while idx < block.len() {
            let Some((k, matched)) = (match &block[idx] {
                Stmt::ExprStmt(Expr::Assign(AssignTarget::Ident(k), rhs))
                    if local_names.contains(k)
                        && rw.usage.get(k).is_some_and(|u| {
                            u.writes == 1 && u.reads > 0 && !u.in_closure && !u.shadowed
                        }) =>
                {
                    match_byte_offset_rhs(rhs, k).map(|m| (k.clone(), m))
                }
                _ => None,
            }) else {
                idx += 1;
                continue;
            };

            let total_reads = rw.usage[&k].reads;
            let mut target_if: Option<usize> = None;
            let scan_end = block.len().min(idx + 5);
            for (j, stmt) in block.iter().enumerate().take(scan_end).skip(idx + 1) {
                if matches!(stmt, Stmt::If(_, _, Some(_))) {
                    target_if = Some(j);
                    break;
                }
                if !is_safe_offset_intervening_stmt(
                    stmt,
                    &k,
                    &matched.base_root,
                    matched.delta_ident.as_deref(),
                ) {
                    break;
                }
            }
            let Some(if_idx) = target_if else {
                idx += 1;
                continue;
            };

            let slot_name = if matched.base_is_member {
                k.as_str()
            } else {
                matched.base_root.as_str()
            };

            let can_sink = match &block[if_idx] {
                Stmt::If(cond, then_b, Some(else_b)) => {
                    let cond_reads = count_ident_reads_expr_local(cond, &k);
                    let else_reads = count_ident_reads_stmts_local(else_b, &k);
                    cond_reads > 0
                        && cond_reads + else_reads == total_reads
                        && count_ident_reads_stmts_local(then_b, &k) == 0
                        && validate_guarded_offset_cond(
                            cond,
                            &k,
                            slot_name,
                            matched.delta_ident.as_deref(),
                        )
                }
                _ => false,
            };
            if !can_sink {
                idx += 1;
                continue;
            }

            if let Stmt::If(cond, _, Some(else_b)) = &mut block[if_idx] {
                rewrite_guarded_offset_cond(cond, &k, slot_name, &matched.delta);
                if count_ident_reads_stmts_local(else_b, &k) > 0 {
                    let mat =
                        materialize_offset_expr(slot_name, &matched.delta, matched.keep_scale);
                    else_b.insert(0, jsast::assign_stmt(AssignTarget::ident(k.clone()), mat));
                }
            }
            if matched.base_is_member {
                block[idx] = jsast::assign_stmt(AssignTarget::ident(k), matched.base);
                idx += 1;
            } else {
                block.remove(idx);
            }
            changed = true;
        }
    });
    changed
}
