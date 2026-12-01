//! Post-lowering shape/idiom optimizations: `$__mires_i64_div` rem+div fusion into
//! `$__mires_i64_divrem` and `ToInt32` / `ToUint32` labeled-block diamond folding.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut};

use super::super::ast_util::{
    alloc_fresh_local, any_local_expr_in_stmts, collect_closure_captured,
    collect_written_idents_stmts, count_ident_reads_expr, count_ident_reads_stmts, exact_f64_lit,
    exact_i32, exact_u32, expr_has_side_effect, is_panic_callee, is_pos_zero, is_pure_atom,
    is_pure_math_callee, is_zero_num, math_call, rt_member, scan_local_rw_usage,
    stmt_may_exit_non_throw, stmts_definitely_diverge, tally_ident_mentions_in,
    tally_ident_reads_stmt, to_i32_bits, visit_local_blocks_mut, visit_local_writes_stmts,
    ClosureShadowMode, LocalWrite,
};
use super::super::i64_pair;

// =============================================================================================
// `$__mires_i64_div` rem + div fusion into `$__mires_i64_divrem`
// =============================================================================================

#[derive(Clone, Debug, PartialEq)]
struct I64DivCall {
    dst_lo: String,
    dst_hi: Option<String>,
    al: Expr,
    ah: Expr,
    bl: Expr,
    bh: Expr,
    signed: bool,
    rem: bool,
    /// Number of consecutive statements covered (1 if hi wasn't read, 2 if followed by `hi = $__mires_i64_hi`).
    span: usize,
}

fn match_i64_div_at(stmts: &[Stmt], idx: usize) -> Option<I64DivCall> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmts.get(idx)? else {
        return None;
    };
    let Expr::Ident(dst_lo) = lhs.as_ref() else {
        return None;
    };
    let Expr::Call(callee, args) = rhs.as_ref() else {
        return None;
    };
    let (signed, rem) = match callee.as_ref() {
        Expr::Ident(id) if id == i64_pair::HELPER_DIV && args.len() == 6 => {
            let (Expr::Bool(signed), Expr::Bool(rem)) = (&args[4], &args[5]) else {
                return None;
            };
            (*signed, *rem)
        }
        Expr::Ident(id) if id == i64_pair::HELPER_SDIV && args.len() == 4 => (true, false),
        Expr::Ident(id) if id == i64_pair::HELPER_UDIV && args.len() == 4 => (false, false),
        Expr::Ident(id) if id == i64_pair::HELPER_SREM && args.len() == 4 => (true, true),
        Expr::Ident(id) if id == i64_pair::HELPER_UREM && args.len() == 4 => (false, true),
        _ => return None,
    };
    if !is_pure_atom(&args[0])
        || !is_pure_atom(&args[1])
        || !is_pure_atom(&args[2])
        || !is_pure_atom(&args[3])
    {
        return None;
    }
    let mut dst_hi = None;
    let mut span = 1;
    if let Some(Stmt::ExprStmt(Expr::Assign(hi_lhs, hi_rhs))) = stmts.get(idx + 1) {
        if let (Expr::Ident(hi_name), Expr::Ident(src)) = (hi_lhs.as_ref(), hi_rhs.as_ref()) {
            if src == i64_pair::HELPER_HI {
                dst_hi = Some(hi_name.clone());
                span = 2;
            }
        }
    }
    Some(I64DivCall {
        dst_lo: dst_lo.clone(),
        dst_hi,
        al: args[0].clone(),
        ah: args[1].clone(),
        bl: args[2].clone(),
        bh: args[3].clone(),
        signed,
        rem,
        span,
    })
}

fn expr_clobbers_divrem(expr: &Expr, operands: &HashSet<String>) -> bool {
    struct ClobberScan<'a>(&'a HashSet<String>);
    impl TryVisit for ClobberScan<'_> {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Ident(n) = lhs.as_ref() {
                        if self.0.contains(n)
                            || n == i64_pair::HELPER_HI
                            || n == i64_pair::HELPER_RL
                            || n == i64_pair::HELPER_RH
                        {
                            return ControlFlow::Break(());
                        }
                    }
                    self.visit_expr(lhs)?;
                    self.visit_expr(rhs)
                }
                Expr::Call(callee, args) => {
                    // Only cold diverging `core$panicking$*` calls are guaranteed not to clobber
                    // scratch registers and return.
                    if !is_panic_callee(callee) {
                        return ControlFlow::Break(());
                    }
                    for arg in args {
                        self.visit_expr(arg)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::New(..) => ControlFlow::Break(()),
                Expr::Arrow(..) => ControlFlow::Continue(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    ClobberScan(operands).visit_expr(expr).is_break()
}

fn stmt_clobbers_divrem(stmt: &Stmt, operands: &HashSet<String>) -> bool {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
            expr_clobbers_divrem(e, operands)
        }
        Stmt::Let(n, init) => {
            operands.contains(n)
                || init
                    .as_ref()
                    .is_some_and(|e| expr_clobbers_divrem(e, operands))
        }
        Stmt::Const(n, e) => operands.contains(n) || expr_clobbers_divrem(e, operands),
        Stmt::Lets(decls) => decls.iter().any(|(n, init)| {
            operands.contains(n)
                || init
                    .as_ref()
                    .is_some_and(|e| expr_clobbers_divrem(e, operands))
        }),
        Stmt::If(t, a, b) => {
            if expr_clobbers_divrem(t, operands) {
                return true;
            }
            let a_clobbers =
                !stmts_definitely_diverge(a) && a.iter().any(|s| stmt_clobbers_divrem(s, operands));
            let b_clobbers = b.as_ref().is_some_and(|b| {
                !stmts_definitely_diverge(b) && b.iter().any(|s| stmt_clobbers_divrem(s, operands))
            });
            a_clobbers || b_clobbers
        }
        Stmt::Switch(..) | Stmt::LoopForever(..) | Stmt::While(..) | Stmt::TryCatch { .. } => true,
        Stmt::Block(b) => b.iter().any(|s| stmt_clobbers_divrem(s, operands)),
        Stmt::Labeled(_, inner) => stmt_clobbers_divrem(inner, operands),
        _ => false,
    }
}

fn build_divrem_replacement(
    first: &I64DivCall,
    second: &I64DivCall,
    tmp_lo: String,
    tmp_hi: Option<String>,
) -> (Vec<Stmt>, Vec<Stmt>) {
    let divrem_helper = if first.signed {
        i64_pair::HELPER_SDIVREM
    } else {
        i64_pair::HELPER_UDIVREM
    };
    let divrem_call = jsast::call(
        jsast::id(divrem_helper),
        vec![
            first.al.clone(),
            first.ah.clone(),
            first.bl.clone(),
            first.bh.clone(),
        ],
    );

    let mut first_repl = Vec::new();
    let mut second_repl = Vec::new();
    if first.rem {
        // First is rem, second is div: divrem returns ql, writes qh to HELPER_HI, rl/rh to HELPER_RL/RH.
        first_repl.push(jsast::assign_stmt(jsast::id(tmp_lo.clone()), divrem_call));
        if let Some(ref th) = tmp_hi {
            first_repl.push(jsast::assign_stmt(
                jsast::id(th.clone()),
                jsast::id(i64_pair::HELPER_HI),
            ));
        }
        first_repl.push(jsast::assign_stmt(
            jsast::id(first.dst_lo.clone()),
            jsast::id(i64_pair::HELPER_RL),
        ));
        if let Some(ref dh) = first.dst_hi {
            first_repl.push(jsast::assign_stmt(
                jsast::id(dh.clone()),
                jsast::id(i64_pair::HELPER_RH),
            ));
        }
    } else {
        // First is div, second is rem.
        first_repl.push(jsast::assign_stmt(
            jsast::id(first.dst_lo.clone()),
            divrem_call,
        ));
        if let Some(ref dh) = first.dst_hi {
            first_repl.push(jsast::assign_stmt(
                jsast::id(dh.clone()),
                jsast::id(i64_pair::HELPER_HI),
            ));
        }
        first_repl.push(jsast::assign_stmt(
            jsast::id(tmp_lo.clone()),
            jsast::id(i64_pair::HELPER_RL),
        ));
        if let Some(ref th) = tmp_hi {
            first_repl.push(jsast::assign_stmt(
                jsast::id(th.clone()),
                jsast::id(i64_pair::HELPER_RH),
            ));
        }
    }
    second_repl.push(jsast::assign_stmt(
        jsast::id(second.dst_lo.clone()),
        jsast::id(tmp_lo),
    ));
    if let (Some(dh), Some(th)) = (second.dst_hi.as_ref(), tmp_hi) {
        second_repl.push(jsast::assign_stmt(jsast::id(dh.clone()), jsast::id(th)));
    }
    (first_repl, second_repl)
}

fn fuse_i64_div_rem_block(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    let mut i = 0;
    while i < stmts.len() {
        let Some(first) = match_i64_div_at(stmts, i) else {
            i += 1;
            continue;
        };
        let mut operands: HashSet<String> = HashSet::new();
        for e in [&first.al, &first.ah, &first.bl, &first.bh] {
            if let Expr::Ident(n) = e {
                operands.insert(n.clone());
            }
        }
        // Make sure `first`'s destination writes didn't overwrite its own operands before call 2!
        if operands.contains(&first.dst_lo)
            || first.dst_hi.as_ref().is_some_and(|h| operands.contains(h))
        {
            i += first.span;
            continue;
        }
        let mut found: Option<(usize, I64DivCall)> = None;
        let mut j = i + first.span;
        while j < stmts.len() {
            if let Some(second) = match_i64_div_at(stmts, j) {
                if second.al == first.al
                    && second.ah == first.ah
                    && second.bl == first.bl
                    && second.bh == first.bh
                    && second.signed == first.signed
                    && second.rem == !first.rem
                {
                    found = Some((j, second));
                }
                break;
            }
            if stmt_clobbers_divrem(&stmts[j], &operands) {
                break;
            }
            j += 1;
        }
        let Some((j, second)) = found else {
            i += first.span;
            continue;
        };

        let tmp_lo = alloc_fresh_local(local_names, extra_decls, "$dr_lo");
        let tmp_hi = second
            .dst_hi
            .as_ref()
            .map(|_| alloc_fresh_local(local_names, extra_decls, "$dr_hi"));
        let (first_repl, second_repl) = build_divrem_replacement(&first, &second, tmp_lo, tmp_hi);

        // Splice second first so index `i` stays valid.
        stmts.splice(j..j + second.span, second_repl);
        let first_new_len = first_repl.len();
        stmts.splice(i..i + first.span, first_repl);
        i += first_new_len;
    }
}

pub(super) fn fuse_i64_div_rem(
    stmts: &mut Vec<Stmt>,
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    visit_local_blocks_mut(stmts, false, |block| {
        fuse_i64_div_rem_block(block, local_names, extra_decls);
    });
}

// =============================================================================================
// `ToInt32` / `ToUint32` labeled-block diamond folding (`earcut` zorder)
// =============================================================================================

/// Matches `var | 0` (or `0 | var`) returning `Some((var, false))`, or `var >>> 0` (or
/// `(var | 0) >>> 0`) returning `Some((var, true))`.
fn match_ident_bit32_wrap(expr: &Expr) -> Option<(&str, bool)> {
    match expr {
        Expr::Binary(BinOp::BitOr, l, r) => {
            if exact_i32(r) == Some(0) {
                if let Expr::Ident(id) = l.as_ref() {
                    return Some((id.as_str(), false));
                }
            }
            if exact_i32(l) == Some(0) {
                if let Expr::Ident(id) = r.as_ref() {
                    return Some((id.as_str(), false));
                }
            }
            None
        }
        Expr::Binary(BinOp::UShr, l, r) if exact_i32(r) == Some(0) => match l.as_ref() {
            Expr::Ident(id) => Some((id.as_str(), true)),
            Expr::Binary(BinOp::BitOr, il, ir) => {
                if exact_i32(ir) == Some(0) {
                    if let Expr::Ident(id) = il.as_ref() {
                        return Some((id.as_str(), true));
                    }
                }
                if exact_i32(il) == Some(0) {
                    if let Expr::Ident(id) = ir.as_ref() {
                        return Some((id.as_str(), true));
                    }
                }
                None
            }
            _ => None,
        },
        _ => None,
    }
}

/// Matches `src >= -2147483648 && src <= 2147483647` (in either conjunct/operand order).
fn match_i32_range_guard(expr: &Expr) -> Option<&str> {
    fn match_lo(e: &Expr) -> Option<&str> {
        let Expr::Binary(op, a, b) = e else {
            return None;
        };
        match op {
            BinOp::Ge if exact_f64_lit(b) == Some(-2147483648.0) => match a.as_ref() {
                Expr::Ident(id) => Some(id.as_str()),
                _ => None,
            },
            BinOp::Le if exact_f64_lit(a) == Some(-2147483648.0) => match b.as_ref() {
                Expr::Ident(id) => Some(id.as_str()),
                _ => None,
            },
            _ => None,
        }
    }
    fn match_hi(e: &Expr) -> Option<&str> {
        let Expr::Binary(op, a, b) = e else {
            return None;
        };
        match op {
            BinOp::Le if exact_f64_lit(b) == Some(2147483647.0) => match a.as_ref() {
                Expr::Ident(id) => Some(id.as_str()),
                _ => None,
            },
            BinOp::Ge if exact_f64_lit(a) == Some(2147483647.0) => match b.as_ref() {
                Expr::Ident(id) => Some(id.as_str()),
                _ => None,
            },
            _ => None,
        }
    }
    let Expr::Binary(BinOp::And, l, r) = expr else {
        return None;
    };
    if let (Some(a), Some(b)) = (match_lo(l), match_hi(r)) {
        if a == b {
            return Some(a);
        }
    }
    if let (Some(a), Some(b)) = (match_hi(l), match_lo(r)) {
        if a == b {
            return Some(a);
        }
    }
    None
}

fn match_math_abs_call(expr: &Expr) -> Option<&str> {
    match math_call(expr) {
        Some(("abs", [Expr::Ident(id)])) => Some(id.as_str()),
        _ => None,
    }
}

/// Matches `rem_var >= 4294967295 ? 4294967295 : (rem_var > 0 ? rem_var (| 0 | >>> 0) : 0)`.
fn match_u32_clamp_ternary(expr: &Expr, rem_var: &str) -> bool {
    let Expr::Cond(c1, t1, e1) = expr else {
        return false;
    };
    let ge_max = match c1.as_ref() {
        Expr::Binary(BinOp::Ge, a, b) => {
            matches!(a.as_ref(), Expr::Ident(id) if id == rem_var)
                && exact_f64_lit(b) == Some(4294967295.0)
        }
        Expr::Binary(BinOp::Le, a, b) => {
            exact_f64_lit(a) == Some(4294967295.0)
                && matches!(b.as_ref(), Expr::Ident(id) if id == rem_var)
        }
        _ => false,
    };
    if !ge_max || exact_f64_lit(t1) != Some(4294967295.0) {
        return false;
    }
    let Expr::Cond(c2, t2, e2) = e1.as_ref() else {
        return false;
    };
    let gt_zero = match c2.as_ref() {
        Expr::Binary(BinOp::Gt, a, b) => {
            matches!(a.as_ref(), Expr::Ident(id) if id == rem_var) && exact_f64_lit(b) == Some(0.0)
        }
        Expr::Binary(BinOp::Lt, a, b) => {
            exact_f64_lit(a) == Some(0.0) && matches!(b.as_ref(), Expr::Ident(id) if id == rem_var)
        }
        _ => false,
    };
    if !gt_zero || !is_pos_zero(e2) {
        return false;
    }
    matches!(match_ident_bit32_wrap(t2), Some((v, _)) if v == rem_var)
}

/// Matches `(0 - mag) | 0`, `(-mag) | 0`, `(0 - mag) >>> 0`, or `(-mag) >>> 0`.
/// Returns `Some(is_unsigned)` on match.
fn match_neg_bit32(expr: &Expr, mag_var: &str) -> Option<bool> {
    let (inner, unsigned) = match expr {
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(r) == Some(0) => (l.as_ref(), false),
        Expr::Binary(BinOp::BitOr, l, r) if exact_i32(l) == Some(0) => (r.as_ref(), false),
        Expr::Binary(BinOp::UShr, l, r) if exact_i32(r) == Some(0) => (l.as_ref(), true),
        _ => return None,
    };
    let is_neg_mag = match inner {
        Expr::Unary(UnOp::Neg, x) => matches!(x.as_ref(), Expr::Ident(id) if id == mag_var),
        Expr::Binary(BinOp::Sub, z, x) => {
            is_pos_zero(z) && matches!(x.as_ref(), Expr::Ident(id) if id == mag_var)
        }
        _ => false,
    };
    is_neg_mag.then_some(unsigned)
}

fn match_lt_zero(expr: &Expr, src: &str) -> bool {
    match expr {
        Expr::Binary(BinOp::Lt, a, b) => {
            matches!(a.as_ref(), Expr::Ident(id) if id == src) && exact_f64_lit(b) == Some(0.0)
        }
        Expr::Binary(BinOp::Gt, a, b) => {
            exact_f64_lit(a) == Some(0.0) && matches!(b.as_ref(), Expr::Ident(id) if id == src)
        }
        _ => false,
    }
}

fn match_to_int32_fast_path(stmt: &Stmt, label: &str) -> Option<(String, String, bool)> {
    let Stmt::If(guard, fast_then, None) = stmt else {
        return None;
    };
    let src = match_i32_range_guard(guard)?.to_owned();
    if fast_then.len() != 2 {
        return None;
    }
    let Stmt::ExprStmt(Expr::Assign(fast_lhs, fast_rhs)) = &fast_then[0] else {
        return None;
    };
    let Expr::Ident(dst) = fast_lhs.as_ref() else {
        return None;
    };
    let (wrap_src, fast_unsigned) = match_ident_bit32_wrap(fast_rhs)?;
    if wrap_src != src || !matches!(&fast_then[1], Stmt::Break(Some(b)) if b == label) {
        return None;
    }
    Some((src, dst.clone(), fast_unsigned))
}

fn match_to_int32_magnitude(block: &[Stmt], idx: &mut usize, src: &str) -> Option<String> {
    let mut abs_var: Option<String> = None;
    if let Some(Stmt::ExprStmt(Expr::Assign(lhs, rhs))) = block.get(*idx) {
        if let (Expr::Ident(a_name), Some(arg)) = (lhs.as_ref(), match_math_abs_call(rhs)) {
            if arg == src && a_name != src {
                abs_var = Some(a_name.clone());
                *idx += 1;
            }
        }
    }

    let is_mod_2p32 = |e: &Expr| -> bool {
        let Expr::Binary(BinOp::Rem, l, r) = e else {
            return false;
        };
        if exact_f64_lit(r) != Some(4294967296.0) {
            return false;
        }
        match (&abs_var, l.as_ref()) {
            (Some(a), Expr::Ident(id)) => id == a,
            (None, other) => match_math_abs_call(other) == Some(src),
            _ => false,
        }
    };

    // Match either:
    //   `mag_var = (rem_var = <abs> % 4294967296, clamp(rem_var));`
    // or separate statements:
    //   `rem_var = <abs> % 4294967296; mag_var = clamp(rem_var);`
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = block.get(*idx)? else {
        return None;
    };
    let Expr::Ident(lhs_name) = lhs.as_ref() else {
        return None;
    };
    if let Expr::Seq(items) = rhs.as_ref() {
        if items.len() != 2 {
            return None;
        }
        let Expr::Assign(rl, rr) = &items[0] else {
            return None;
        };
        let Expr::Ident(rem_name) = rl.as_ref() else {
            return None;
        };
        if rem_name == src
            || lhs_name == src
            || !is_mod_2p32(rr)
            || !match_u32_clamp_ternary(&items[1], rem_name)
        {
            return None;
        }
        *idx += 1;
        Some(lhs_name.clone())
    } else if is_mod_2p32(rhs) {
        let rem_name = lhs_name.clone();
        if rem_name == src {
            return None;
        }
        *idx += 1;
        let Stmt::ExprStmt(Expr::Assign(ml, mr)) = block.get(*idx)? else {
            return None;
        };
        let Expr::Ident(m_name) = ml.as_ref() else {
            return None;
        };
        if m_name == src || !match_u32_clamp_ternary(mr, &rem_name) {
            return None;
        }
        *idx += 1;
        Some(m_name.clone())
    } else {
        None
    }
}

fn match_to_int32_sign_and_final(
    block: &[Stmt],
    mut idx: usize,
    src: &str,
    dst: &str,
    mag_var: &str,
    fast_unsigned: bool,
) -> bool {
    let Some(Stmt::If(sign_cond, neg_b, Some(pos_b))) = block.get(idx) else {
        return false;
    };
    if !match_lt_zero(sign_cond, src) || pos_b.len() != 1 {
        return false;
    }
    let Stmt::ExprStmt(Expr::Assign(pl, pr)) = &pos_b[0] else {
        return false;
    };
    let Expr::Ident(res_var) = pl.as_ref() else {
        return false;
    };
    let Some((pos_mag, pos_unsigned)) = match_ident_bit32_wrap(pr) else {
        return false;
    };
    if pos_mag != mag_var {
        return false;
    }

    let Some(neg_unsigned) = (match neg_b.as_slice() {
        [Stmt::ExprStmt(Expr::Assign(nl, nr))] => {
            if !matches!(nl.as_ref(), Expr::Ident(n_dst) if n_dst == res_var) {
                return false;
            }
            match_neg_bit32(nr, mag_var)
        }
        [Stmt::ExprStmt(Expr::Assign(n1l, n1r)), Stmt::ExprStmt(Expr::Assign(n2l, n2r))] => {
            let (Expr::Ident(neg_tmp), Expr::Ident(n2_dst)) = (n1l.as_ref(), n2l.as_ref()) else {
                return false;
            };
            if n2_dst != res_var {
                return false;
            }
            let Some(first_unsigned) = match_neg_bit32(n1r, mag_var) else {
                return false;
            };
            match n2r.as_ref() {
                Expr::Ident(v) if v == neg_tmp => Some(first_unsigned),
                other => match_ident_bit32_wrap(other)
                    .filter(|(v, _)| *v == neg_tmp)
                    .map(|(_, u)| u),
            }
        }
        _ => None,
    }) else {
        return false;
    };
    idx += 1;

    // Final assignment to `dst` (optional if `res_var == dst` with matching signedness).
    if idx == block.len() {
        return res_var == dst && neg_unsigned == fast_unsigned && pos_unsigned == fast_unsigned;
    }
    if idx + 1 != block.len() {
        return false;
    }
    let Stmt::ExprStmt(Expr::Assign(fl, fr)) = &block[idx] else {
        return false;
    };
    if !matches!(fl.as_ref(), Expr::Ident(id) if id == dst) {
        return false;
    }
    match fr.as_ref() {
        Expr::Ident(v) => {
            v == res_var && neg_unsigned == fast_unsigned && pos_unsigned == fast_unsigned
        }
        other => matches!(
            match_ident_bit32_wrap(other),
            Some((v, u)) if v == res_var && u == fast_unsigned
        ),
    }
}

/// Recognizes a Rust `ToInt32`/`ToUint32` labeled-block diamond:
/// ```js
/// d: {
///   if (m >= -2147483648 && m <= 2147483647) { k = m | 0; break d; }
///   j = Math.abs(m);
///   k = (j = j % 4294967296, j >= 4294967295 ? 4294967295 : j > 0 ? j | 0 : 0);
///   if (m < 0) { m = -k | 0; m = m | 0; } else m = k | 0;
///   k = m;
/// }
/// ```
/// Because `4294967296 = 2^32` is an exact power of two in IEEE-754 binary64, this diamond is
/// bit-identical to `k = m | 0` (or `k = m >>> 0` when both fast and slow paths emit `>>> 0`) for
/// every IEEE-754 `f64` value (NaN, `±0`, `±Infinity`, subnormals, large floats, integers).
/// Returns `(dst, src, unsigned_dst)` if the labeled block matches structurally.
fn match_to_int32_diamond(stmt: &Stmt) -> Option<(String, String, bool)> {
    let Stmt::Labeled(label, inner) = stmt else {
        return None;
    };
    let Stmt::Block(block) = inner.as_ref() else {
        return None;
    };
    if block.len() < 3 || block.len() > 6 {
        return None;
    }
    let (src, dst, fast_unsigned) = match_to_int32_fast_path(&block[0], label)?;
    let mut idx = 1usize;
    let mag_var = match_to_int32_magnitude(block, &mut idx, &src)?;
    match_to_int32_sign_and_final(block, idx, &src, &dst, &mag_var, fast_unsigned).then_some((
        dst,
        src,
        fast_unsigned,
    ))
}

fn stmt_may_throw(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Throw(_) => true,
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
            expr_has_side_effect(e)
        }
        Stmt::Lets(decls) => decls
            .iter()
            .filter_map(|(_, init)| init.as_ref())
            .any(expr_has_side_effect),
        Stmt::If(c, t, e) => {
            expr_has_side_effect(c)
                || t.iter().any(stmt_may_throw)
                || e.as_ref().is_some_and(|eb| eb.iter().any(stmt_may_throw))
        }
        Stmt::Block(b) | Stmt::LoopForever(_, b) => b.iter().any(stmt_may_throw),
        Stmt::While(c, b) => expr_has_side_effect(c) || b.iter().any(stmt_may_throw),
        Stmt::Labeled(_, inner) => stmt_may_throw(inner),
        Stmt::Switch(..) | Stmt::TryCatch { .. } => true,
        _ => false,
    }
}

/// Returns `true` iff `var` is guaranteed to be overwritten (or the function exits) before any
/// subsequent read along `trailing`.
fn is_definitely_dead_in_trailing(
    var: &str,
    trailing: &[Stmt],
    at_fn_top_level: bool,
    in_try: bool,
) -> bool {
    for stmt in trailing {
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt {
            if count_ident_reads_expr(rhs, var) > 0 {
                return false;
            }
            if matches!(lhs.as_ref(), Expr::Ident(id) if id == var) {
                return true;
            }
            if count_ident_reads_expr(lhs, var) > 0 {
                return false;
            }
            if in_try && (expr_has_side_effect(lhs) || expr_has_side_effect(rhs)) {
                return false;
            }
            continue;
        }
        if let Stmt::Return(opt_e) = stmt {
            return opt_e
                .as_ref()
                .is_none_or(|e| count_ident_reads_expr(e, var) == 0);
        }
        if let Stmt::Throw(e) = stmt {
            if in_try {
                return false;
            }
            return count_ident_reads_expr(e, var) == 0;
        }
        if count_ident_reads_stmts(std::slice::from_ref(stmt), var) > 0
            || stmt_may_exit_non_throw(stmt)
            || (in_try && stmt_may_throw(stmt))
        {
            return false;
        }
    }
    at_fn_top_level && !in_try
}

struct Int32DiamondFolder<'a> {
    local_names: &'a HashSet<String>,
    total_reads: HashMap<String, usize>,
    closure_vars: HashSet<String>,
    at_fn_top_level: bool,
    in_try: bool,
}

impl Int32DiamondFolder<'_> {
    fn fold_slice(&mut self, stmts: &mut [Stmt]) {
        // Recurse into nested control flow first.
        jsast::walk_block_mut(self, stmts);

        // Walk back-to-front so folding a later diamond removes its slow-path reads of reused
        // scratch locals before checking whether an earlier diamond's clobbered locals are dead.
        for i in (0..stmts.len()).rev() {
            let Some((dst, src, unsigned_dst)) = match_to_int32_diamond(&stmts[i]) else {
                continue;
            };
            let Stmt::Labeled(_, inner) = &stmts[i] else {
                continue;
            };
            let Stmt::Block(block) = inner.as_ref() else {
                continue;
            };
            let mut slow_writes: HashSet<String> = HashSet::new();
            collect_written_idents_stmts(&block[1..], &mut slow_writes);
            slow_writes.remove(&dst);

            let mut block_reads: HashMap<String, usize> = HashMap::new();
            tally_ident_reads_stmt(&stmts[i], &mut block_reads);

            let trailing = &stmts[i + 1..];
            let all_dead = slow_writes.iter().all(|v| {
                if !self.local_names.contains(v) || self.closure_vars.contains(v) {
                    return false;
                }
                let tot = self.total_reads.get(v).copied().unwrap_or(0);
                let blk = block_reads.get(v).copied().unwrap_or(0);
                if tot <= blk {
                    return true;
                }
                is_definitely_dead_in_trailing(v, trailing, self.at_fn_top_level, self.in_try)
            });
            if !all_dead {
                continue;
            }

            // Update read counts to reflect replacing the diamond with `dst = src (| 0 | >>> 0);`.
            for (var, cnt) in block_reads {
                if let Some(entry) = self.total_reads.get_mut(&var) {
                    *entry = entry.saturating_sub(cnt);
                }
            }
            *self.total_reads.entry(src.clone()).or_insert(0) += 1;

            let op = if unsigned_dst {
                BinOp::UShr
            } else {
                BinOp::BitOr
            };
            stmts[i] = jsast::assign_stmt(
                jsast::id(dst),
                Expr::Binary(op, Box::new(jsast::id(src)), Box::new(Expr::Num(0.0))),
            );
        }
    }
}

impl VisitMut for Int32DiamondFolder<'_> {
    fn visit_block_mut(&mut self, stmts: &mut Vec<Stmt>) {
        self.fold_slice(stmts);
    }

    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Block(b) => self.fold_slice(b),
            Stmt::Labeled(_, inner) => {
                if let Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) = inner.as_mut()
                {
                    let prev = self.at_fn_top_level;
                    self.at_fn_top_level = false;
                    self.fold_slice(b);
                    self.at_fn_top_level = prev;
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                let prev_top = self.at_fn_top_level;
                let prev_try = self.in_try;
                self.at_fn_top_level = false;
                self.in_try = true;
                self.fold_slice(body);
                self.in_try = prev_try;
                self.fold_slice(handler);
                self.at_fn_top_level = prev_top;
            }
            _ => {
                let prev = self.at_fn_top_level;
                self.at_fn_top_level = false;
                jsast::walk_stmt_mut(self, stmt);
                self.at_fn_top_level = prev;
            }
        }
    }

    fn visit_expr_mut(&mut self, _expr: &mut Expr) {}
}

pub(super) fn fold_to_int32_diamonds(body: &mut [Stmt], local_names: &HashSet<String>) {
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return;
    }
    let mut total_reads: HashMap<String, usize> = HashMap::with_capacity(rw.usage.len());
    let mut closure_vars: HashSet<String> = HashSet::new();
    for (name, u) in rw.usage {
        if u.reads > 0 {
            total_reads.insert(name.clone(), u.reads);
        }
        if (u.in_closure || u.shadowed) && local_names.contains(&name) {
            closure_vars.insert(name);
        }
    }
    let mut folder = Int32DiamondFolder {
        local_names,
        total_reads,
        closure_vars,
        at_fn_top_level: true,
        in_try: false,
    };
    folder.fold_slice(body);
}

// =============================================================================================
// Zero-mint `ptr_align_mask` rewriting for `addr` locals (`align_offset`, `is_aligned`, `& mask`)
// =============================================================================================

fn strip_u32_or_i32(mut expr: &Expr) -> &Expr {
    loop {
        match expr {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if is_zero_num(r) => {
                expr = l.as_ref();
            }
            _ => return expr,
        }
    }
}

fn is_wrapped_u32_or_i32(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Binary(BinOp::UShr | BinOp::BitOr, l, r) if is_zero_num(r) => Some(l.as_ref()),
        _ => None,
    }
}

/// Extracts `(ptr, size, is_unsigned)` from `__rt.addr(ptr, size)` (optionally `>>> 0` or `| 0`).
fn match_addr_call_rhs(expr: &Expr) -> Option<(Expr, Expr, bool)> {
    let (inner, unsigned) = match expr {
        Expr::Binary(BinOp::UShr, l, r) if is_zero_num(r) => (l.as_ref(), true),
        Expr::Binary(BinOp::BitOr, l, r) if is_zero_num(r) => (l.as_ref(), false),
        other => (other, false),
    };
    let Expr::Call(callee, args) = inner else {
        return None;
    };
    if args.len() == 2 && rt_member(callee) == Some("addr") && jsast::is_droppable(&args[1]) {
        Some((args[0].clone(), args[1].clone(), unsigned))
    } else {
        None
    }
}

/// Matches `((a + m) & neg_align)` (with optional `>>> 0` / `| 0` wrappers) where `m` is in
/// `{1, 3, 7, 15}` and `neg_align` has 32-bit bits `-(m + 1)`. Returns `(a_name, m)`.
fn match_align_round_up(expr: &Expr) -> Option<(&str, u32)> {
    let Expr::Binary(BinOp::BitAnd, lhs, rhs) = strip_u32_or_i32(expr) else {
        return None;
    };
    let (sum_expr, neg_bits) = if let Some(b) = to_i32_bits(rhs) {
        (lhs.as_ref(), b)
    } else {
        let b = to_i32_bits(lhs)?;
        (rhs.as_ref(), b)
    };
    let Expr::Binary(BinOp::Add, add_l, add_r) = strip_u32_or_i32(sum_expr) else {
        return None;
    };
    let (ident_expr, m) = if let Some(c) = exact_u32(add_r) {
        (add_l.as_ref(), c)
    } else {
        let c = exact_u32(add_l)?;
        (add_r.as_ref(), c)
    };
    if !matches!(m, 1 | 3 | 7 | 15) || neg_bits != -(m as i32 + 1) {
        return None;
    }
    let Expr::Ident(name) = strip_u32_or_i32(ident_expr) else {
        return None;
    };
    Some((name.as_str(), m))
}

fn mask_covering_u32(c: u32) -> Option<u32> {
    match c {
        0 | 1 => Some(1),
        2 | 3 => Some(3),
        4..=7 => Some(7),
        8..=15 => Some(15),
        _ => None,
    }
}

struct InlineAddrMaskRewriter;

impl VisitMut for InlineAddrMaskRewriter {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        jsast::walk_expr_mut(self, expr);
        match expr {
            Expr::Binary(BinOp::BitAnd, l, r) => {
                if let Some(m) = exact_u32(r) {
                    if let Some(call) = super::super::ptr::simplify_addr_align_mask(l, m) {
                        *expr = call;
                        return;
                    }
                }
                if let Some(m) = exact_u32(l) {
                    if let Some(call) = super::super::ptr::simplify_addr_align_mask(r, m) {
                        *expr = call;
                    }
                }
            }
            Expr::Binary(BinOp::Rem, l, r) => {
                if matches!(l.as_ref(), Expr::Binary(BinOp::UShr, _, z) if is_zero_num(z)) {
                    if let Some(c) = exact_u32(r) {
                        if matches!(c, 2 | 4 | 8 | 16) {
                            if let Some(call) =
                                super::super::ptr::simplify_addr_align_mask(l, c - 1)
                            {
                                *expr = call;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

struct AddrReadChecker<'a> {
    addr_defs: &'a HashMap<String, (Expr, Expr, bool)>,
    align_temps: &'a HashMap<String, (String, u32)>,
    /// Mask required for each candidate local (0 = no reads seen yet).
    req_mask: HashMap<String, u32>,
    invalid: HashSet<String>,
    /// Aligned temps defined earlier in the current straight-line statement slice so
    /// `t = (a + m) & ~m; ... (t - a) >>> 0` cannot span a loop back-edge or outer branch.
    active_temps: HashSet<String>,
}

impl AddrReadChecker<'_> {
    fn note_mask(&mut self, name: &str, m: u32) {
        let entry = self.req_mask.entry(name.to_owned()).or_insert(0);
        if m > *entry {
            *entry = m;
        }
    }

    fn invalidate(&mut self, name: &str) {
        self.invalid.insert(name.to_owned());
    }

    fn clear_temps_for_addr(&mut self, addr_name: &str) {
        self.active_temps.retain(|t| {
            self.align_temps
                .get(t.as_str())
                .is_none_or(|(ta, _)| ta != addr_name)
        });
    }

    fn check_named_def(&mut self, name: &str, rhs: &Expr) {
        if let Some((a, m)) = self.align_temps.get(name) {
            self.note_mask(a, *m);
            self.active_temps.insert(name.to_owned());
            return;
        }
        if self.addr_defs.contains_key(name) {
            self.clear_temps_for_addr(name);
        }
        self.visit_expr(rhs);
    }

    fn with_empty_temps(&mut self, f: impl FnOnce(&mut Self)) {
        let prev = std::mem::take(&mut self.active_temps);
        f(self);
        self.active_temps = prev;
    }
}

impl jsast::Visit for AddrReadChecker<'_> {
    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        self.with_empty_temps(|s| {
            for stmt in stmts {
                s.visit_stmt(stmt);
            }
        });
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(name, Some(e)) | Stmt::Const(name, e) => self.check_named_def(name, e),
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(e) = init {
                        self.check_named_def(name, e);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(name) = lhs.as_ref() {
                    self.check_named_def(name, rhs);
                } else {
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
            }
            Stmt::Labeled(_, inner) => self.with_empty_temps(|s| s.visit_stmt(inner)),
            Stmt::While(cond, body) => self.with_empty_temps(|s| {
                s.visit_expr(cond);
                s.visit_stmts(body);
            }),
            Stmt::FunctionDecl { .. } => {}
            _ => jsast::walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        // 1. Wrapped `align_offset` difference: `(aligned - a) >>> 0` or `(aligned - a) | 0`.
        if let Some(Expr::Binary(BinOp::Sub, lhs, rhs)) = is_wrapped_u32_or_i32(expr) {
            if let Expr::Ident(a) = strip_u32_or_i32(rhs) {
                if self.addr_defs.contains_key(a.as_str()) {
                    if let Expr::Ident(t) = strip_u32_or_i32(lhs) {
                        if self.active_temps.contains(t.as_str()) {
                            if let Some((ta, m)) = self.align_temps.get(t.as_str()) {
                                if ta == a {
                                    self.note_mask(a, *m);
                                    return;
                                }
                            }
                        }
                    }
                    if let Some((ta, m)) = match_align_round_up(lhs) {
                        if ta == a {
                            self.note_mask(a, m);
                            return;
                        }
                    }
                }
            }
        }

        // 2. Masked low-bit read: `a & k` or `k & a` with `k <= 15`.
        if let Expr::Binary(BinOp::BitAnd, lhs, rhs) = expr {
            if let (Expr::Ident(a), Some(c)) = (strip_u32_or_i32(lhs), exact_u32(rhs)) {
                if self.addr_defs.contains_key(a.as_str()) {
                    if let Some(m) = mask_covering_u32(c) {
                        self.note_mask(a, m);
                        return;
                    }
                }
            }
            if let (Some(c), Expr::Ident(a)) = (exact_u32(lhs), strip_u32_or_i32(rhs)) {
                if self.addr_defs.contains_key(a.as_str()) {
                    if let Some(m) = mask_covering_u32(c) {
                        self.note_mask(a, m);
                        return;
                    }
                }
            }
        }

        // 3. Unsigned remainder mod 2/4/8/16: `a % c` where `a` was defined with `>>> 0`.
        if let Expr::Binary(BinOp::Rem, lhs, rhs) = expr {
            if let (Expr::Ident(a), Some(c)) = (strip_u32_or_i32(lhs), exact_u32(rhs)) {
                if matches!(c, 2 | 4 | 8 | 16)
                    && self
                        .addr_defs
                        .get(a.as_str())
                        .is_some_and(|(_, _, unsigned)| *unsigned)
                {
                    self.note_mask(a, c - 1);
                    return;
                }
            }
        }

        // Default recursion: any other read of a candidate or aligned temp invalidates it.
        match expr {
            Expr::Ident(name) => {
                if self.addr_defs.contains_key(name.as_str()) {
                    self.invalidate(name);
                }
                if let Some((a, _)) = self.align_temps.get(name.as_str()) {
                    self.invalidate(a);
                }
            }
            Expr::Assign(lhs, rhs) => {
                if !matches!(lhs.as_ref(), Expr::Ident(_)) {
                    self.visit_expr(lhs);
                }
                self.visit_expr(rhs);
            }
            Expr::Arrow(_, jsast::ArrowBody::Expr(e)) => self.with_empty_temps(|s| s.visit_expr(e)),
            _ => jsast::walk_expr(self, expr),
        }
    }
}

struct AddrLocalRewriter<'a> {
    replacements: &'a HashMap<String, Expr>,
}

impl VisitMut for AddrLocalRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Let(name, Some(expr)) | Stmt::Const(name, expr) => {
                if let Some(repl) = self.replacements.get(name.as_str()) {
                    *expr = repl.clone();
                } else {
                    self.visit_expr_mut(expr);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(expr) = init {
                        if let Some(repl) = self.replacements.get(name.as_str()) {
                            *expr = repl.clone();
                        } else {
                            self.visit_expr_mut(expr);
                        }
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                if let Expr::Ident(name) = lhs.as_ref() {
                    if let Some(repl) = self.replacements.get(name.as_str()) {
                        **rhs = repl.clone();
                        return;
                    }
                }
                jsast::walk_stmt_mut(self, stmt);
            }
            _ => jsast::walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Assign(lhs, rhs) = expr {
            if let Expr::Ident(name) = lhs.as_ref() {
                if let Some(repl) = self.replacements.get(name.as_str()) {
                    **rhs = repl.clone();
                    return;
                }
            }
        }
        jsast::walk_expr_mut(self, expr);
    }
}

/// Rewrites single-assignment `__rt.addr(ptr, size)` locals whose reads only observe the low
/// `<= 4` alignment bits (such as `core::ptr::align_offset(2|4|8|16)`, `is_aligned`, and `& mask`)
/// to zero-mint `__rt.ptr_align_mask(ptr, size, mask)`, then eliminates any dead bare or
/// unread-local `__rt.ptr_align_mask` statements with side-effect-free arguments.
pub(super) fn lower_addr_align_mask_locals(
    body: &mut Vec<Stmt>,
    params: &[String],
    local_names: &HashSet<String>,
) {
    rewrite_addr_align_mask_locals(body, params, local_names);
    eliminate_dead_ptr_align_mask(body, params);
}

fn rewrite_addr_align_mask_locals(
    body: &mut [Stmt],
    params: &[String],
    local_names: &HashSet<String>,
) {
    let mut inline = InlineAddrMaskRewriter;
    for stmt in body.iter_mut() {
        inline.visit_stmt_mut(stmt);
    }

    let mut writes: HashMap<String, usize> = HashMap::new();
    let mut escaped: HashSet<String> = HashSet::new();
    let mut addr_defs: HashMap<String, (Expr, Expr, bool)> = HashMap::new();
    let mut align_temps: HashMap<String, (String, u32)> = HashMap::new();
    let scan_res = visit_local_writes_stmts(body, |name, kind, ctx| {
        if ctx.in_closure {
            escaped.insert(name.to_owned());
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => Some(e),
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                None
            }
            LocalWrite::LetUninit => return,
        };
        let count = writes.entry(name.to_owned()).or_insert(0);
        *count += 1;
        if *count > 1 {
            addr_defs.remove(name);
            align_temps.remove(name);
            return;
        }
        if let Some(rhs_expr) = rhs {
            if let Some(info) = match_addr_call_rhs(rhs_expr) {
                addr_defs.insert(name.to_owned(), info);
            } else if let Some((a, m)) = match_align_round_up(rhs_expr) {
                if a != name {
                    align_temps.insert(name.to_owned(), (a.to_owned(), m));
                }
            }
        }
    });
    if scan_res.has_raw {
        return;
    }
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    addr_defs.retain(|name, _| {
        local_names.contains(name)
            && !param_set.contains(name.as_str())
            && !escaped.contains(name)
            && writes.get(name).copied() == Some(1)
    });
    if addr_defs.is_empty() {
        return;
    }
    align_temps.retain(|name, (a, _)| {
        local_names.contains(name)
            && !param_set.contains(name.as_str())
            && !escaped.contains(name)
            && writes.get(name).copied() == Some(1)
            && addr_defs.contains_key(a.as_str())
    });

    // Exclude any surviving candidate referenced (even read-only) inside a nested closure.
    let mut tracked: HashSet<String> = addr_defs.keys().cloned().collect();
    tracked.extend(align_temps.keys().cloned());
    let captured = collect_closure_captured(body, &tracked, ClosureShadowMode::Conservative);
    if !captured.is_empty() {
        addr_defs.retain(|name, _| !captured.contains(name));
        align_temps
            .retain(|name, (a, _)| !captured.contains(name) && addr_defs.contains_key(a.as_str()));
        if addr_defs.is_empty() {
            return;
        }
    }

    let mut checker = AddrReadChecker {
        addr_defs: &addr_defs,
        align_temps: &align_temps,
        req_mask: HashMap::new(),
        invalid: HashSet::new(),
        active_temps: HashSet::new(),
    };
    jsast::Visit::visit_stmts(&mut checker, body);

    let mut replacements: HashMap<String, Expr> = HashMap::new();
    for (name, (ptr, size, _)) in &addr_defs {
        if checker.invalid.contains(name) {
            continue;
        }
        let Some(&mask) = checker.req_mask.get(name) else {
            continue;
        };
        if !matches!(mask, 1 | 3 | 7 | 15) {
            continue;
        }
        replacements.insert(
            name.clone(),
            jsast::rt_call(
                "ptr_align_mask",
                vec![ptr.clone(), size.clone(), jsast::num(f64::from(mask))],
            ),
        );
    }
    if replacements.is_empty() {
        return;
    }
    let mut rewriter = AddrLocalRewriter {
        replacements: &replacements,
    };
    for stmt in body.iter_mut() {
        rewriter.visit_stmt_mut(stmt);
    }
}

fn is_pure_ptr_align_mask_call(expr: &Expr) -> bool {
    let Expr::Call(callee, args) = expr else {
        return false;
    };
    args.len() == 3
        && rt_member(callee) == Some("ptr_align_mask")
        && args.iter().all(|arg| !expr_has_side_effect(arg))
}

fn contains_ptr_align_mask(expr: &Expr) -> bool {
    struct Finder;
    impl TryVisit for Finder {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            if let Expr::Call(callee, _) = expr {
                if rt_member(callee) == Some("ptr_align_mask") {
                    return ControlFlow::Break(());
                }
            }
            if matches!(expr, Expr::Arrow(..)) {
                return ControlFlow::Continue(());
            }
            jsast::try_walk_expr(self, expr)
        }
    }
    Finder.visit_expr(expr).is_break()
}

fn is_droppable_align_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_)
        | Expr::Arrow(..) => true,
        Expr::Member(obj, _) | Expr::Unary(_, obj) => is_droppable_align_expr(obj),
        Expr::Index(l, r) | Expr::Binary(_, l, r) => {
            is_droppable_align_expr(l) && is_droppable_align_expr(r)
        }
        Expr::Cond(c, t, e) => {
            is_droppable_align_expr(c) && is_droppable_align_expr(t) && is_droppable_align_expr(e)
        }
        Expr::Array(items) | Expr::Seq(items) => items.iter().all(is_droppable_align_expr),
        Expr::Object(entries) => entries.iter().all(|(_, v)| is_droppable_align_expr(v)),
        Expr::Call(callee, args) => {
            is_pure_ptr_align_mask_call(expr)
                || (is_pure_math_callee(callee) && args.iter().all(is_droppable_align_expr))
        }
        Expr::New(..)
        | Expr::Assign(..)
        | Expr::CompoundAssign(..)
        | Expr::Spread(..)
        | Expr::Raw(_) => false,
    }
}

fn collect_unique_declared_locals(body: &[Stmt], params: &[String]) -> HashSet<String> {
    struct DeclCounter(HashMap<String, usize>);
    impl Visit for DeclCounter {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    *self.0.entry(n.clone()).or_insert(0) += 1;
                    jsast::walk_stmt(self, stmt);
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        *self.0.entry(n.clone()).or_insert(0) += 1;
                    }
                    jsast::walk_stmt(self, stmt);
                }
                Stmt::TryCatch {
                    body,
                    binding,
                    handler,
                } => {
                    *self.0.entry(binding.clone()).or_insert(0) += 1;
                    self.visit_stmts(body);
                    self.visit_stmts(handler);
                }
                Stmt::FunctionDecl { name, .. } => {
                    *self.0.entry(name.clone()).or_insert(0) += 1;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, _expr: &Expr) {}
    }
    let mut counter = DeclCounter(HashMap::new());
    for p in params {
        *counter.0.entry(p.clone()).or_insert(0) += 1;
    }
    counter.visit_stmts(body);
    counter
        .0
        .into_iter()
        .filter_map(|(name, count)| (count == 1).then_some(name))
        .collect()
}

fn collect_read_locals_in_expr(
    expr: &Expr,
    candidates: &HashSet<String>,
    out: &mut HashSet<String>,
) {
    struct ReadCollector<'a> {
        candidates: &'a HashSet<String>,
        out: &'a mut HashSet<String>,
    }
    impl Visit for ReadCollector<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(n) => {
                    if self.candidates.contains(n) {
                        self.out.insert(n.clone());
                    }
                }
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Arrow(..) => {}
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    ReadCollector { candidates, out }.visit_expr(expr);
}

fn compute_align_tainted_locals(body: &[Stmt], unique_locals: &HashSet<String>) -> HashSet<String> {
    let mut tainted: HashSet<String> = HashSet::new();
    let mut edges: Vec<(String, HashSet<String>)> = Vec::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if ctx.in_closure || !unique_locals.contains(name) {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if contains_ptr_align_mask(rhs) {
            tainted.insert(name.to_owned());
        } else {
            let mut reads = HashSet::new();
            collect_read_locals_in_expr(rhs, unique_locals, &mut reads);
            if !reads.is_empty() {
                edges.push((name.to_owned(), reads));
            }
        }
    });
    if tainted.is_empty() {
        return tainted;
    }
    loop {
        let mut grew = false;
        for (dst, reads) in &edges {
            if !tainted.contains(dst) && reads.iter().any(|r| tainted.contains(r)) {
                tainted.insert(dst.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    tainted
}

fn strip_dead_ptr_align_expr(
    expr: Expr,
    dead_tainted: &HashMap<String, usize>,
    eliminated: &mut HashSet<String>,
    changed: &mut bool,
) -> Option<Expr> {
    match expr {
        Expr::Assign(lhs, rhs)
            if matches!(lhs.as_ref(), Expr::Ident(name) if dead_tainted.contains_key(name))
                && is_droppable_align_expr(&rhs) =>
        {
            if let Expr::Ident(name) = *lhs {
                eliminated.insert(name);
            }
            *changed = true;
            None
        }
        Expr::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Some(kept) =
                    strip_dead_ptr_align_expr(item, dead_tainted, eliminated, changed)
                {
                    out.push(kept);
                }
            }
            match out.len() {
                0 => None,
                1 => out.pop(),
                _ => Some(Expr::Seq(out)),
            }
        }
        other if contains_ptr_align_mask(&other) && is_droppable_align_expr(&other) => {
            *changed = true;
            None
        }
        other => Some(other),
    }
}

/// Eliminates dead bare `__rt.ptr_align_mask(p, size, mask);` expression statements and unread
/// local definitions/assignments whose values derive purely from `__rt.ptr_align_mask` (with
/// side-effect-free arguments). Runs to a fixed point so dead `align_offset` / `is_aligned`
/// temp chains disappear completely.
fn eliminate_dead_ptr_align_mask(body: &mut Vec<Stmt>, params: &[String]) {
    let has_align_mask = any_local_expr_in_stmts(
        body,
        |expr| matches!(expr, Expr::Call(callee, _) if rt_member(callee) == Some("ptr_align_mask")),
    );
    if !has_align_mask {
        return;
    }

    let unique_locals = collect_unique_declared_locals(body, params);
    let mut eliminated_locals: HashSet<String> = HashSet::new();

    loop {
        let rw = scan_local_rw_usage(body, Some(&unique_locals));
        let dead_tainted: HashMap<String, usize> = if rw.has_raw {
            HashMap::new()
        } else {
            let tainted = compute_align_tainted_locals(body, &unique_locals);
            tainted
                .into_iter()
                .filter_map(|name| {
                    let u = rw.usage.get(&name)?;
                    (u.reads == 0 && !u.in_closure && !u.shadowed).then_some((name, u.writes))
                })
                .collect()
        };

        let mut changed = false;
        visit_local_blocks_mut(body, false, |block| {
            let mut kept = Vec::with_capacity(block.len());
            for stmt in std::mem::take(block) {
                match stmt {
                    Stmt::ExprStmt(expr) => {
                        if let Some(next) = strip_dead_ptr_align_expr(
                            expr,
                            &dead_tainted,
                            &mut eliminated_locals,
                            &mut changed,
                        ) {
                            kept.push(Stmt::ExprStmt(next));
                        }
                    }
                    Stmt::Let(name, Some(init))
                        if is_droppable_align_expr(&init) && dead_tainted.contains_key(&name) =>
                    {
                        let writes = dead_tainted[&name];
                        changed = true;
                        eliminated_locals.insert(name.clone());
                        if writes > 1 {
                            kept.push(Stmt::Let(name, None));
                        }
                    }
                    Stmt::Const(name, init)
                        if dead_tainted.get(&name).copied() == Some(1)
                            && is_droppable_align_expr(&init) =>
                    {
                        changed = true;
                        eliminated_locals.insert(name);
                    }
                    Stmt::Lets(decls) => {
                        let mut new_decls = Vec::with_capacity(decls.len());
                        for (name, init) in decls {
                            if let Some(expr) = init {
                                if let Some(&writes) = dead_tainted.get(&name) {
                                    if is_droppable_align_expr(&expr) {
                                        changed = true;
                                        eliminated_locals.insert(name.clone());
                                        if writes > 1 {
                                            new_decls.push((name, None));
                                        }
                                        continue;
                                    }
                                }
                                new_decls.push((name, Some(expr)));
                            } else {
                                new_decls.push((name, None));
                            }
                        }
                        if !new_decls.is_empty() {
                            kept.push(Stmt::Lets(new_decls));
                        }
                    }
                    other => kept.push(other),
                }
            }
            *block = kept;
        });

        if !changed {
            break;
        }
    }

    if !eliminated_locals.is_empty() {
        let remaining = tally_ident_mentions_in(body, &eliminated_locals);
        let dead_decls: HashSet<String> = eliminated_locals
            .into_iter()
            .filter(|name| remaining.get(name).copied().unwrap_or(0) == 0)
            .collect();
        if !dead_decls.is_empty() {
            visit_local_blocks_mut(body, false, |block| {
                let mut kept = Vec::with_capacity(block.len());
                for stmt in std::mem::take(block) {
                    match stmt {
                        Stmt::Let(name, None) if dead_decls.contains(&name) => {}
                        Stmt::Lets(mut decls) => {
                            decls.retain(|(name, init)| {
                                !(init.is_none() && dead_decls.contains(name))
                            });
                            if !decls.is_empty() {
                                kept.push(Stmt::Lets(decls));
                            }
                        }
                        other => kept.push(other),
                    }
                }
                *block = kept;
            });
        }
    }
}
