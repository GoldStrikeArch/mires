//! Post-lowering shape/idiom optimizations: `$__mires_i64_div` rem+div fusion into
//! `$__mires_i64_divrem` and `ToInt32` / `ToUint32` labeled-block diamond folding.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, TryVisit, UnOp, Visit, VisitMut};

use super::super::ast_util::{
    alloc_fresh_local, any_local_expr_in_stmts, collect_closure_captured,
    collect_written_idents_stmts, count_ident_reads_expr, count_ident_reads_stmts, exact_f64_lit,
    exact_i32, exact_u32, expr_has_side_effect, expr_mentions_ident, is_one_num, is_panic_callee,
    is_pos_zero, is_pure_atom, is_pure_math_callee, is_zero_num, math_call, rt_member,
    scan_local_rw_usage, stmt_may_exit_non_throw, stmts_definitely_diverge, stmts_definitely_exit,
    tally_ident_mentions_in, tally_ident_reads_stmt, to_i32_bits, visit_local_blocks_mut,
    visit_local_writes_stmts, ClosureShadowMode, LocalWrite,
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
        // If either call did not immediately capture `HELPER_HI` into a local, verify no later
        // statement in this block reads `HELPER_HI` directly — otherwise fusing into `divrem`
        // would overwrite `rem_hi` with `quot_hi` or route `rem_hi` to `HELPER_RH`.
        if first.dst_hi.is_none() || second.dst_hi.is_none() {
            let mut reads_helper_hi = false;
            for stmt in &stmts[i + first.span..] {
                jsast::visit_idents(stmt, &mut |id| {
                    if id == i64_pair::HELPER_HI {
                        reads_helper_hi = true;
                    }
                });
                if reads_helper_hi {
                    break;
                }
            }
            if reads_helper_hi {
                i += first.span;
                continue;
            }
        }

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

/// Recognizes a cheap, side-effect-free dynamic alignment mask expression: either an `Ident`
/// (`m`) or `align - 1` (optionally wrapped in `>>> 0` or `| 0`) where `align` is an `Ident`.
fn is_pure_dynamic_mask(expr: &Expr) -> bool {
    if exact_u32(expr).is_some() {
        return false;
    }
    match strip_u32_or_i32(expr) {
        Expr::Ident(_) => true,
        Expr::Binary(BinOp::Sub, lhs, rhs) => {
            matches!(strip_u32_or_i32(lhs), Expr::Ident(_)) && is_one_num(rhs)
        }
        _ => false,
    }
}

/// Builds `(mask & 15) === mask ? __rt.ptr_align_mask(ptr, size, mask) : fallback`.
fn build_dynamic_mask_cond(ptr: &Expr, size: &Expr, mask: &Expr, fallback: Expr) -> Expr {
    let cond = jsast::binary(
        BinOp::StrictEq,
        jsast::binary(BinOp::BitAnd, mask.clone(), jsast::num(15.0)),
        mask.clone(),
    );
    let fast = jsast::rt_call(
        "ptr_align_mask",
        vec![ptr.clone(), size.clone(), mask.clone()],
    );
    jsast::cond(cond, fast, fallback)
}

/// Builds `((mask & 15) === mask && ((mask + 1) & mask) === 0) ? __rt.ptr_align_mask(ptr, size, mask) : fallback`
/// for dynamic `align_offset` round-up sequences where `mask + 1` must be a power of two in `{1, 2, 4, 8, 16}`.
fn build_dynamic_pow2_mask_cond(ptr: &Expr, size: &Expr, mask: &Expr, fallback: Expr) -> Expr {
    let in_low_bits = jsast::binary(
        BinOp::StrictEq,
        jsast::binary(BinOp::BitAnd, mask.clone(), jsast::num(15.0)),
        mask.clone(),
    );
    let pow2_minus_1 = jsast::binary(
        BinOp::StrictEq,
        jsast::binary(
            BinOp::BitAnd,
            jsast::binary(BinOp::Add, mask.clone(), jsast::num(1.0)),
            mask.clone(),
        ),
        jsast::num(0.0),
    );
    let cond = jsast::binary(BinOp::And, in_low_bits, pow2_minus_1);
    let fast = jsast::rt_call(
        "ptr_align_mask",
        vec![ptr.clone(), size.clone(), mask.clone()],
    );
    jsast::cond(cond, fast, fallback)
}

/// Builds `((align & 31) === align && align > 0 && align <= 16 && (align & (align - 1)) === 0)
/// ? __rt.ptr_align_mask(ptr, size, align - 1) : fallback`.
fn build_dynamic_rem_cond(ptr: &Expr, size: &Expr, align: &Expr, fallback: Expr) -> Expr {
    let align_m1 = jsast::binary(BinOp::Sub, align.clone(), jsast::num(1.0));
    let is_small_int = jsast::binary(
        BinOp::StrictEq,
        jsast::binary(BinOp::BitAnd, align.clone(), jsast::num(31.0)),
        align.clone(),
    );
    let gt_zero = jsast::binary(BinOp::Gt, align.clone(), jsast::num(0.0));
    let le_16 = jsast::binary(BinOp::Le, align.clone(), jsast::num(16.0));
    let is_pow2 = jsast::binary(
        BinOp::StrictEq,
        jsast::binary(BinOp::BitAnd, align.clone(), align_m1.clone()),
        jsast::num(0.0),
    );
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, is_small_int, gt_zero),
            le_16,
        ),
        is_pow2,
    );
    let fast = jsast::rt_call("ptr_align_mask", vec![ptr.clone(), size.clone(), align_m1]);
    jsast::cond(cond, fast, fallback)
}

fn is_already_guarded_dynamic_align(expr: &Expr) -> bool {
    let Expr::Cond(_, then_e, _) = expr else {
        return false;
    };
    matches!(then_e.as_ref(), Expr::Call(callee, args) if args.len() == 3 && rt_member(callee) == Some("ptr_align_mask"))
}

struct InlineAddrMaskRewriter;

impl VisitMut for InlineAddrMaskRewriter {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        // Keep dynamic-align rewrites idempotent if the pass is ever re-run.
        if is_already_guarded_dynamic_align(expr) {
            return;
        }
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
                        return;
                    }
                }
                // Inline dynamic mask: `(__rt.addr(p, sz) [>>> 0 | | 0]) & mask` (or commuted).
                if is_pure_dynamic_mask(r) {
                    if let Some((ptr, size, _)) = match_addr_call_rhs(l) {
                        if !expr_has_side_effect(&ptr) && !expr_has_side_effect(&size) {
                            let fallback = jsast::binary(
                                BinOp::BitAnd,
                                jsast::rt_call("addr", vec![ptr.clone(), size.clone()]),
                                (**r).clone(),
                            );
                            *expr = build_dynamic_mask_cond(&ptr, &size, r, fallback);
                            return;
                        }
                    }
                }
                if is_pure_dynamic_mask(l) {
                    if let Some((ptr, size, _)) = match_addr_call_rhs(r) {
                        if !expr_has_side_effect(&ptr) && !expr_has_side_effect(&size) {
                            let fallback = jsast::binary(
                                BinOp::BitAnd,
                                jsast::rt_call("addr", vec![ptr.clone(), size.clone()]),
                                (**l).clone(),
                            );
                            *expr = build_dynamic_mask_cond(&ptr, &size, l, fallback);
                        }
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
                                return;
                            }
                        }
                    }
                    // Inline dynamic unsigned remainder: `(__rt.addr(p, sz) >>> 0) % align`.
                    if matches!(r.as_ref(), Expr::Ident(_)) {
                        if let Some((ptr, size, true)) = match_addr_call_rhs(l) {
                            if !expr_has_side_effect(&ptr) && !expr_has_side_effect(&size) {
                                let fallback =
                                    jsast::binary(BinOp::Rem, (**l).clone(), (**r).clone());
                                *expr = build_dynamic_rem_cond(&ptr, &size, r, fallback);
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
/// `<= 4` alignment bits (such as `core::ptr::align_offset(2|4|8|16)`, `is_aligned`, and `& mask`),
/// dynamic `align_offset` masks/remainders, guarded lazy `addr` locals (e.g. `core::fmt::write`),
/// and `size === 1` address differences (`addr_diff`), then eliminates any dead bare or
/// unread-local `__rt.ptr_align_mask` statements with side-effect-free arguments.
pub(super) fn lower_addr_align_mask_locals(
    body: &mut Vec<Stmt>,
    params: &[String],
    local_names: &HashSet<String>,
) {
    rewrite_addr_align_mask_locals(body, params, local_names);
    lower_dynamic_addr_align_locals(body, params, local_names);
    lower_guarded_lazy_addr_locals(body, params, local_names);
    lower_addr_diff_stmts(body);
    eliminate_dead_ptr_align_mask(body, params);
    inline_known_slot_sfp(body, params, local_names);
    elide_redundant_shallow_clones(body, params, local_names);
}

/// Fast-paths `__rt.addr(p, size) [>>> 0] !== K` (and `=== K`) when `K` is an exact `u32`
/// constant with `(K & 15) != 0` (such as `usize::MAX = 4294967295` in `alloc::rc::Weak::drop` /
/// `alloc::sync::Weak::drop` `is_dangling` checks, or non-16-aligned dangling sentinels).
///
/// Every minted base address in `runtime/shim.js` is at least 16-byte aligned (`base & 15 === 0`),
/// so `__rt.ptr_align_mask(p, size, 15)` computes the exact low 4 bits `(__rt.addr(p, size) >>> 0)
/// & 15` without ever minting a synthetic address or inserting into `_addrs`/`_live_addrs`/
/// `FinalizationRegistry`. Only when the low 4 bits match `(K & 15)` does it fall back to exact
/// `__rt.addr(p, size)`.
pub(super) fn lower_addr_nonaligned_const_eq(
    body: &mut [Stmt],
    local_names: &mut HashSet<String>,
    extra_decls: &mut Vec<(String, Option<Expr>)>,
) {
    let has_addr = any_local_expr_in_stmts(
        body,
        |e| matches!(e, Expr::Call(c, _) if rt_member(c) == Some("addr")),
    );
    if !has_addr {
        return;
    }
    struct Rewriter<'a> {
        local_names: &'a mut HashSet<String>,
        extra_decls: &'a mut Vec<(String, Option<Expr>)>,
    }
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt_mut(self, stmt);
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) = expr {
                let is_ne = *op == BinOp::StrictNe;
                let matched = match (match_addr_call_rhs(l), exact_u32(r)) {
                    (Some((p, sz, has_ushr)), Some(k))
                        if (k & 15) != 0 && matches!(&sz, Expr::Num(n) if *n >= 1.0) =>
                    {
                        Some((p, sz, has_ushr, k))
                    }
                    _ => match (exact_u32(l), match_addr_call_rhs(r)) {
                        (Some(k), Some((p, sz, has_ushr)))
                            if (k & 15) != 0 && matches!(&sz, Expr::Num(n) if *n >= 1.0) =>
                        {
                            Some((p, sz, has_ushr, k))
                        }
                        _ => None,
                    },
                };
                if let Some((ptr_expr, size_expr, has_ushr, k)) = matched {
                    let low = f64::from(k & 15);
                    let k_num = f64::from(k);
                    let build_check = |p_ref: Expr| -> Expr {
                        let mask_call = jsast::rt_call(
                            "ptr_align_mask",
                            vec![p_ref.clone(), size_expr.clone(), jsast::num(15.0)],
                        );
                        let addr_call = jsast::rt_call("addr", vec![p_ref, size_expr.clone()]);
                        let addr_val = if has_ushr {
                            jsast::u32_wrap(addr_call)
                        } else {
                            addr_call
                        };
                        if is_ne {
                            jsast::binary(
                                BinOp::Or,
                                jsast::binary(BinOp::StrictNe, mask_call, jsast::num(low)),
                                jsast::binary(BinOp::StrictNe, addr_val, jsast::num(k_num)),
                            )
                        } else {
                            jsast::binary(
                                BinOp::And,
                                jsast::binary(BinOp::StrictEq, mask_call, jsast::num(low)),
                                jsast::binary(BinOp::StrictEq, addr_val, jsast::num(k_num)),
                            )
                        }
                    };
                    if matches!(ptr_expr, Expr::Ident(_)) {
                        *expr = build_check(ptr_expr);
                    } else {
                        let ap = alloc_fresh_local(self.local_names, self.extra_decls, "_ap");
                        let ap_id = jsast::id(&ap);
                        *expr = jsast::seq(vec![
                            jsast::assign(ap_id.clone(), ptr_expr),
                            build_check(ap_id),
                        ]);
                    }
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    let mut rw = Rewriter {
        local_names,
        extra_decls,
    };
    for stmt in body.iter_mut() {
        rw.visit_stmt_mut(stmt);
    }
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

// =============================================================================================
// Shared helpers for guarded lazy `addr`, dynamic `align_offset`, and `addr_diff`
// =============================================================================================

#[derive(Clone, Debug)]
struct PtrDeps {
    idents: HashSet<String>,
    reads_heap: bool,
    has_non_local_or_captured: bool,
}

fn analyze_ptr_deps(
    exprs: &[&Expr],
    local_names: &HashSet<String>,
    param_set: &HashSet<&str>,
    closure_captured: &HashSet<String>,
) -> PtrDeps {
    struct Collector {
        idents: HashSet<String>,
        reads_heap: bool,
    }
    impl Visit for Collector {
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Ident(n) => {
                    self.idents.insert(n.clone());
                }
                Expr::Member(obj, _) => {
                    self.reads_heap = true;
                    self.visit_expr(obj);
                }
                Expr::Index(obj, idx) => {
                    self.reads_heap = true;
                    self.visit_expr(obj);
                    self.visit_expr(idx);
                }
                Expr::Arrow(..) => {}
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut c = Collector {
        idents: HashSet::new(),
        reads_heap: false,
    };
    for e in exprs {
        c.visit_expr(e);
    }
    let has_non_local_or_captured = c.idents.iter().any(|n| {
        closure_captured.contains(n)
            || (!local_names.contains(n) && !param_set.contains(n.as_str()))
    });
    PtrDeps {
        idents: c.idents,
        reads_heap: c.reads_heap,
        has_non_local_or_captured,
    }
}

fn is_non_mutating_addr_helper_call(callee: &Expr) -> bool {
    is_pure_math_callee(callee)
        || matches!(
            rt_member(callee),
            Some("addr" | "ptr_align_mask" | "ptr_is_null" | "addr_diff")
        )
}

fn expr_clobbers_ptr(expr: &Expr, deps: &PtrDeps) -> bool {
    struct Clobber<'a>(&'a PtrDeps);
    impl TryVisit for Clobber<'_> {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Raw(_) => ControlFlow::Break(()),
                Expr::New(..) => {
                    if self.0.reads_heap || self.0.has_non_local_or_captured {
                        ControlFlow::Break(())
                    } else {
                        jsast::try_walk_expr(self, expr)
                    }
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if let Expr::Ident(n) = lhs.as_ref() {
                        if self.0.idents.contains(n) {
                            return ControlFlow::Break(());
                        }
                        self.visit_expr(rhs)
                    } else if self.0.reads_heap {
                        ControlFlow::Break(())
                    } else {
                        self.visit_expr(lhs)?;
                        self.visit_expr(rhs)
                    }
                }
                Expr::Call(callee, args) => {
                    if (self.0.reads_heap || self.0.has_non_local_or_captured)
                        && !is_non_mutating_addr_helper_call(callee)
                    {
                        return ControlFlow::Break(());
                    }
                    for arg in args {
                        self.visit_expr(arg)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::Arrow(..) => ControlFlow::Continue(()),
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    Clobber(deps).visit_expr(expr).is_break()
}

fn stmt_clobbers_ptr(stmt: &Stmt, deps: &PtrDeps) -> bool {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) => expr_clobbers_ptr(e, deps),
        Stmt::Let(n, init) => {
            deps.idents.contains(n) || init.as_ref().is_some_and(|e| expr_clobbers_ptr(e, deps))
        }
        Stmt::Const(n, e) => deps.idents.contains(n) || expr_clobbers_ptr(e, deps),
        Stmt::Lets(decls) => decls.iter().any(|(n, init)| {
            deps.idents.contains(n) || init.as_ref().is_some_and(|e| expr_clobbers_ptr(e, deps))
        }),
        Stmt::If(c, a, b) => {
            expr_clobbers_ptr(c, deps)
                || a.iter().any(|s| stmt_clobbers_ptr(s, deps))
                || b.as_ref()
                    .is_some_and(|b| b.iter().any(|s| stmt_clobbers_ptr(s, deps)))
        }
        Stmt::Block(b) => b.iter().any(|s| stmt_clobbers_ptr(s, deps)),
        Stmt::Labeled(_, inner) => stmt_clobbers_ptr(inner, deps),
        Stmt::FunctionDecl { name, .. } => deps.idents.contains(name),
        Stmt::LoopForever(..)
        | Stmt::While(..)
        | Stmt::Switch(..)
        | Stmt::TryCatch { .. }
        | Stmt::Raw(_) => true,
        Stmt::Return(None)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Comment(_)
        | Stmt::Loc(_)
        | Stmt::Import { .. } => false,
    }
}

/// Whether `expr` cannot throw or produce side effects (no calls, no property/index dereferences,
/// no assignments, no constructors, no raw JS).
fn expr_is_pure_non_throwing(expr: &Expr) -> bool {
    struct Check;
    impl TryVisit for Check {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Num(_)
                | Expr::RawNum(_)
                | Expr::BigInt(_)
                | Expr::Str(_)
                | Expr::Bool(_)
                | Expr::Undefined
                | Expr::Null
                | Expr::Ident(_)
                | Expr::Arrow(..) => ControlFlow::Continue(()),
                Expr::Unary(_, e) => self.visit_expr(e),
                Expr::Binary(_, l, r) => {
                    self.visit_expr(l)?;
                    self.visit_expr(r)
                }
                Expr::Cond(c, t, f) => {
                    self.visit_expr(c)?;
                    self.visit_expr(t)?;
                    self.visit_expr(f)
                }
                Expr::Array(items) | Expr::Seq(items) => {
                    for it in items {
                        self.visit_expr(it)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.visit_expr(v)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::Call(callee, args) if is_pure_math_callee(callee) => {
                    for arg in args {
                        self.visit_expr(arg)?;
                    }
                    ControlFlow::Continue(())
                }
                _ => ControlFlow::Break(()),
            }
        }
    }
    Check.visit_expr(expr).is_continue()
}

/// Whether `stmt` is a straight-line local assignment/declaration that cannot throw or exit.
fn stmt_is_pure_non_exiting_for_sink(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let(_, init) => init.as_ref().is_none_or(expr_is_pure_non_throwing),
        Stmt::Const(_, init) => expr_is_pure_non_throwing(init),
        Stmt::Lets(decls) => decls
            .iter()
            .all(|(_, init)| init.as_ref().is_none_or(expr_is_pure_non_throwing)),
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            matches!(lhs.as_ref(), Expr::Ident(_)) && expr_is_pure_non_throwing(rhs)
        }
        Stmt::Comment(_) | Stmt::Loc(_) => true,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DefKind {
    Assign,
    Let,
    Const,
    Lets(usize),
}

fn match_local_def_stmt<'a>(stmt: &'a Stmt, target: &str) -> Option<(DefKind, &'a Expr)> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(n) if n == target) => {
            Some((DefKind::Assign, rhs.as_ref()))
        }
        Stmt::Let(n, Some(rhs)) if n == target => Some((DefKind::Let, rhs)),
        Stmt::Const(n, rhs) if n == target => Some((DefKind::Const, rhs)),
        Stmt::Lets(decls) => decls.iter().enumerate().find_map(|(i, (n, init))| {
            (n == target)
                .then_some(init.as_ref())
                .flatten()
                .map(|rhs| (DefKind::Lets(i), rhs))
        }),
        _ => None,
    }
}

fn match_any_local_def_stmt(stmt: &Stmt) -> Option<(&str, DefKind, &Expr)> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            let Expr::Ident(n) = lhs.as_ref() else {
                return None;
            };
            Some((n.as_str(), DefKind::Assign, rhs.as_ref()))
        }
        Stmt::Let(n, Some(rhs)) => Some((n.as_str(), DefKind::Let, rhs)),
        Stmt::Const(n, rhs) => Some((n.as_str(), DefKind::Const, rhs)),
        Stmt::Lets(decls) if decls.len() == 1 => {
            let (n, Some(rhs)) = &decls[0] else {
                return None;
            };
            Some((n.as_str(), DefKind::Lets(0), rhs))
        }
        _ => None,
    }
}

fn remove_def_at(stmts: &mut Vec<Stmt>, idx: usize, kind: DefKind, keep_let_decl: bool) {
    match kind {
        DefKind::Assign => {
            stmts.remove(idx);
        }
        DefKind::Let | DefKind::Const => {
            if keep_let_decl {
                let name = match &stmts[idx] {
                    Stmt::Let(n, _) | Stmt::Const(n, _) => n.clone(),
                    _ => unreachable!(),
                };
                stmts[idx] = Stmt::Let(name, None);
            } else {
                stmts.remove(idx);
            }
        }
        DefKind::Lets(slot) => {
            if let Stmt::Lets(decls) = &mut stmts[idx] {
                if keep_let_decl {
                    decls[slot].1 = None;
                } else {
                    decls.remove(slot);
                    if decls.is_empty() {
                        stmts.remove(idx);
                    }
                }
            }
        }
    }
}

fn replace_def_rhs_at(
    stmts: &mut [Stmt],
    idx: usize,
    kind: DefKind,
    new_rhs: Expr,
    make_let: bool,
) {
    match (&mut stmts[idx], kind) {
        (Stmt::ExprStmt(Expr::Assign(_, rhs)), DefKind::Assign) => **rhs = new_rhs,
        (Stmt::Let(_, init), DefKind::Let) => *init = Some(new_rhs),
        (stmt @ Stmt::Const(_, _), DefKind::Const) => {
            if make_let {
                let name = match stmt {
                    Stmt::Const(n, _) => n.clone(),
                    _ => unreachable!(),
                };
                *stmt = Stmt::Let(name, Some(new_rhs));
            } else if let Stmt::Const(_, init) = stmt {
                *init = new_rhs;
            }
        }
        (Stmt::Lets(decls), DefKind::Lets(slot)) => {
            decls[slot].1 = Some(new_rhs);
        }
        _ => {}
    }
}

fn cleanup_unused_let_decls(body: &mut Vec<Stmt>, removed: &HashSet<String>) {
    if removed.is_empty() {
        return;
    }
    let remaining = tally_ident_mentions_in(body, removed);
    let dead: HashSet<String> = removed
        .iter()
        .filter(|name| remaining.get(name.as_str()).copied().unwrap_or(0) == 0)
        .cloned()
        .collect();
    if dead.is_empty() {
        return;
    }
    visit_local_blocks_mut(body, false, |block| {
        let mut kept = Vec::with_capacity(block.len());
        for stmt in std::mem::take(block) {
            match stmt {
                Stmt::Let(name, None) if dead.contains(&name) => {}
                Stmt::Lets(mut decls) => {
                    decls.retain(|(name, init)| !(init.is_none() && dead.contains(name)));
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

type AddrLocalDefMap = HashMap<String, (Expr, Expr, bool, Expr)>;
type AddrLocalDefAnalysis = (AddrLocalDefMap, HashMap<String, usize>, HashSet<String>);

/// Collects single-assignment, non-parameter, non-captured `__rt.addr(ptr, size)` local
/// definitions `(ptr, size, unsigned, orig_rhs)` in `body`.
fn collect_single_addr_local_defs(
    body: &[Stmt],
    params: &[String],
    local_names: &HashSet<String>,
) -> Option<AddrLocalDefAnalysis> {
    let mut writes: HashMap<String, usize> = HashMap::new();
    let mut escaped: HashSet<String> = HashSet::new();
    let mut addr_defs: HashMap<String, (Expr, Expr, bool, Expr)> = HashMap::new();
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
            return;
        }
        if let Some(rhs_expr) = rhs {
            if let Some((ptr, size, unsigned)) = match_addr_call_rhs(rhs_expr) {
                if !expr_has_side_effect(&ptr)
                    && !expr_has_side_effect(&size)
                    && !expr_mentions_ident(&ptr, name)
                    && !expr_mentions_ident(&size, name)
                {
                    addr_defs.insert(name.to_owned(), (ptr, size, unsigned, rhs_expr.clone()));
                }
            }
        }
    });
    if scan_res.has_raw {
        return None;
    }
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    addr_defs.retain(|name, _| {
        local_names.contains(name)
            && !param_set.contains(name.as_str())
            && !escaped.contains(name)
            && writes.get(name).copied() == Some(1)
    });
    if addr_defs.is_empty() {
        return None;
    }
    let all_tracked: HashSet<String> = local_names
        .iter()
        .cloned()
        .chain(params.iter().cloned())
        .collect();
    let captured = collect_closure_captured(body, &all_tracked, ClosureShadowMode::Conservative);
    addr_defs.retain(|name, _| !captured.contains(name));
    if addr_defs.is_empty() {
        return None;
    }
    Some((addr_defs, writes, captured))
}

// =============================================================================================
// Dynamic `align_offset` zero-mint & single-use local `addr === C` folding
// =============================================================================================

#[derive(Clone, Debug, PartialEq)]
enum DynAddrUseKind {
    /// Every read is `o & m` (where `m` is an `Ident`).
    Mask(String),
    /// Every read is unsigned `o % align` (where `align` is an `Ident`).
    Rem(String),
    /// Every read is dynamic round-up `t = (o + m) & ~m; (t - o) >>> 0`.
    RoundUpMask(String),
}

fn match_bit_not_ident(expr: &Expr, target: &str) -> bool {
    match strip_u32_or_i32(expr) {
        Expr::Unary(UnOp::BitNot, inner) => {
            matches!(strip_u32_or_i32(inner), Expr::Ident(n) if n == target)
        }
        Expr::Binary(BinOp::BitXor, l, r) => {
            (matches!(strip_u32_or_i32(l), Expr::Ident(n) if n == target)
                && to_i32_bits(r) == Some(-1))
                || (matches!(strip_u32_or_i32(r), Expr::Ident(n) if n == target)
                    && to_i32_bits(l) == Some(-1))
        }
        _ => false,
    }
}

/// Matches `((a + m) & ~m)` (optionally `>>> 0` / `| 0`) where `a` and `m` are idents (`a != m`).
fn match_dynamic_align_round_up(expr: &Expr) -> Option<(&str, &str)> {
    fn try_order<'a>(sum_e: &'a Expr, not_e: &Expr) -> Option<(&'a str, &'a str)> {
        let Expr::Binary(BinOp::Add, al, ar) = strip_u32_or_i32(sum_e) else {
            return None;
        };
        let (Expr::Ident(x), Expr::Ident(y)) = (strip_u32_or_i32(al), strip_u32_or_i32(ar)) else {
            return None;
        };
        if x == y {
            return None;
        }
        if match_bit_not_ident(not_e, y) {
            return Some((x.as_str(), y.as_str()));
        }
        if match_bit_not_ident(not_e, x) {
            return Some((y.as_str(), x.as_str()));
        }
        None
    }
    let Expr::Binary(BinOp::BitAnd, lhs, rhs) = strip_u32_or_i32(expr) else {
        return None;
    };
    try_order(lhs, rhs).or_else(|| try_order(rhs, lhs))
}

fn is_unsigned_addr_use(lhs: &Expr, addr_name: &str, def_unsigned: bool) -> bool {
    match lhs {
        Expr::Ident(n) => n == addr_name && def_unsigned,
        Expr::Binary(BinOp::UShr, inner, z) if is_zero_num(z) => {
            matches!(strip_u32_or_i32(inner), Expr::Ident(n) if n == addr_name)
        }
        _ => false,
    }
}

struct DynAddrReadChecker<'a> {
    addr_defs: &'a HashMap<String, (Expr, Expr, bool, Expr)>,
    dyn_align_temps: &'a HashMap<String, (String, String)>,
    use_kind: HashMap<String, DynAddrUseKind>,
    invalid: HashSet<String>,
    active_temps: HashSet<String>,
}

impl DynAddrReadChecker<'_> {
    fn note_use(&mut self, name: &str, kind: DynAddrUseKind) {
        if self.invalid.contains(name) {
            return;
        }
        match self.use_kind.get(name) {
            None => {
                self.use_kind.insert(name.to_owned(), kind);
            }
            Some(existing) if existing == &kind => {}
            Some(DynAddrUseKind::Mask(m1)) if matches!(&kind, DynAddrUseKind::RoundUpMask(m2) if m1 == m2) =>
            {
                self.use_kind.insert(name.to_owned(), kind);
            }
            Some(DynAddrUseKind::RoundUpMask(m1)) if matches!(&kind, DynAddrUseKind::Mask(m2) if m1 == m2) =>
                {}
            Some(_) => {
                self.invalid.insert(name.to_owned());
            }
        }
    }

    fn invalidate(&mut self, name: &str) {
        self.invalid.insert(name.to_owned());
    }

    fn with_empty_temps(&mut self, f: impl FnOnce(&mut Self)) {
        let prev = std::mem::take(&mut self.active_temps);
        f(self);
        self.active_temps = prev;
    }

    fn check_named_def(&mut self, name: &str, rhs: &Expr) {
        if let Some((a, m)) = self.dyn_align_temps.get(name) {
            self.note_use(a, DynAddrUseKind::RoundUpMask(m.clone()));
            self.active_temps.insert(name.to_owned());
            return;
        }
        if self.addr_defs.contains_key(name) {
            self.active_temps.retain(|t| {
                self.dyn_align_temps
                    .get(t.as_str())
                    .is_none_or(|(ta, _)| ta != name)
            });
        }
        self.visit_expr(rhs);
    }
}

impl Visit for DynAddrReadChecker<'_> {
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
        // 1. Dynamic align_offset difference: `(aligned - a) >>> 0` or `| 0`.
        if let Some(Expr::Binary(BinOp::Sub, lhs, rhs)) = is_wrapped_u32_or_i32(expr) {
            if let Expr::Ident(a) = strip_u32_or_i32(rhs) {
                if self.addr_defs.contains_key(a.as_str()) {
                    if let Expr::Ident(t) = strip_u32_or_i32(lhs) {
                        if self.active_temps.contains(t.as_str()) {
                            if let Some((ta, m)) = self.dyn_align_temps.get(t.as_str()) {
                                if ta == a {
                                    self.note_use(a, DynAddrUseKind::RoundUpMask(m.clone()));
                                    return;
                                }
                            }
                        }
                    }
                    if let Some((ta, m)) = match_dynamic_align_round_up(lhs) {
                        if ta == a {
                            self.note_use(a, DynAddrUseKind::RoundUpMask(m.to_owned()));
                            return;
                        }
                    }
                }
            }
        }

        // 2. Dynamic mask read: `a & m` or `m & a` where `m` is an `Ident`.
        if let Expr::Binary(BinOp::BitAnd, lhs, rhs) = expr {
            if let (Expr::Ident(a), Expr::Ident(m)) = (strip_u32_or_i32(lhs), strip_u32_or_i32(rhs))
            {
                if a != m {
                    if self.addr_defs.contains_key(a.as_str())
                        && !self.addr_defs.contains_key(m.as_str())
                    {
                        self.note_use(a, DynAddrUseKind::Mask(m.clone()));
                        return;
                    }
                    if self.addr_defs.contains_key(m.as_str())
                        && !self.addr_defs.contains_key(a.as_str())
                    {
                        self.note_use(m, DynAddrUseKind::Mask(a.clone()));
                        return;
                    }
                }
            }
        }

        // 3. Dynamic unsigned remainder: `a % align` where `align` is an `Ident`.
        if let Expr::Binary(BinOp::Rem, lhs, rhs) = expr {
            if let (Expr::Ident(a), Expr::Ident(align)) = (strip_u32_or_i32(lhs), rhs.as_ref()) {
                if a != align {
                    if let Some((_, _, unsigned, _)) = self.addr_defs.get(a.as_str()) {
                        if is_unsigned_addr_use(lhs, a, *unsigned) {
                            self.note_use(a, DynAddrUseKind::Rem(align.clone()));
                            return;
                        }
                    }
                }
            }
        }

        match expr {
            Expr::Ident(name) => {
                if self.addr_defs.contains_key(name.as_str()) {
                    self.invalidate(name);
                }
                if let Some((a, _)) = self.dyn_align_temps.get(name.as_str()) {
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

/// Checks whether `var` is definitely initialized and invariant at `addr_name`'s definition site
/// (either an unmodified function parameter, or a single-assignment local defined strictly before
/// `addr_name` in the same statement slice).
fn is_invariant_before_def(
    body: &[Stmt],
    addr_name: &str,
    var: &str,
    param_set: &HashSet<&str>,
    writes: &HashMap<String, usize>,
    captured: &HashSet<String>,
) -> bool {
    if captured.contains(var) {
        return false;
    }
    let w = writes.get(var).copied().unwrap_or(0);
    if param_set.contains(var) && w == 0 {
        return true;
    }
    if w != 1 {
        return false;
    }
    fn find_in_slice(stmts: &[Stmt], addr_name: &str, var: &str) -> Option<bool> {
        let mut saw_var = false;
        for stmt in stmts {
            if match_local_def_stmt(stmt, addr_name).is_some() {
                return Some(saw_var);
            }
            if match_local_def_stmt(stmt, var).is_some() {
                saw_var = true;
            }
            let nested = match stmt {
                Stmt::If(_, a, b) => find_in_slice(a, addr_name, var).or_else(|| {
                    b.as_deref()
                        .and_then(|eb| find_in_slice(eb, addr_name, var))
                }),
                Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    find_in_slice(b, addr_name, var)
                }
                Stmt::Labeled(_, inner) => {
                    find_in_slice(std::slice::from_ref(inner), addr_name, var)
                }
                Stmt::Switch(_, cases) => cases
                    .iter()
                    .find_map(|c| find_in_slice(&c.body, addr_name, var)),
                Stmt::TryCatch { body, handler, .. } => find_in_slice(body, addr_name, var)
                    .or_else(|| find_in_slice(handler, addr_name, var)),
                _ => None,
            };
            if let Some(res) = nested {
                return Some(res);
            }
        }
        None
    }
    find_in_slice(body, addr_name, var).unwrap_or(false)
}

/// Attempts to rewrite the single read of `target` inside `expr` (which is guaranteed to contain
/// `target` in an unconditional, side-effect-free position) for dynamic `& mask`, `% align`, or
/// constant `=== C` / `!== C` zero-mint lowering.
fn try_rewrite_single_addr_read_expr(
    expr: &mut Expr,
    target: &str,
    ptr: &Expr,
    size: &Expr,
    unsigned: bool,
    orig_rhs: &Expr,
) -> bool {
    // Do not sink into short-circuited RHS or nested closures.
    match expr {
        Expr::Arrow(..) => return false,
        Expr::Binary(BinOp::And | BinOp::Or, l, _) => {
            if expr_mentions_ident(l, target) {
                return try_rewrite_single_addr_read_expr(l, target, ptr, size, unsigned, orig_rhs);
            }
            return false;
        }
        Expr::Cond(c, _, _) => {
            if expr_mentions_ident(c, target) {
                return try_rewrite_single_addr_read_expr(c, target, ptr, size, unsigned, orig_rhs);
            }
            return false;
        }
        Expr::Binary(BinOp::BitAnd, l, r) => {
            if matches!(strip_u32_or_i32(l), Expr::Ident(n) if n == target)
                && is_pure_dynamic_mask(r)
                && !expr_mentions_ident(r, target)
            {
                let fallback = jsast::binary(
                    BinOp::BitAnd,
                    jsast::rt_call("addr", vec![ptr.clone(), size.clone()]),
                    (**r).clone(),
                );
                *expr = build_dynamic_mask_cond(ptr, size, r, fallback);
                return true;
            }
            if matches!(strip_u32_or_i32(r), Expr::Ident(n) if n == target)
                && is_pure_dynamic_mask(l)
                && !expr_mentions_ident(l, target)
            {
                let fallback = jsast::binary(
                    BinOp::BitAnd,
                    jsast::rt_call("addr", vec![ptr.clone(), size.clone()]),
                    (**l).clone(),
                );
                *expr = build_dynamic_mask_cond(ptr, size, l, fallback);
                return true;
            }
        }
        Expr::Binary(BinOp::Rem, l, r) => {
            if is_unsigned_addr_use(l, target, unsigned)
                && matches!(r.as_ref(), Expr::Ident(a) if a != target)
            {
                let fallback = jsast::binary(
                    BinOp::Rem,
                    jsast::u32_wrap(jsast::rt_call("addr", vec![ptr.clone(), size.clone()])),
                    (**r).clone(),
                );
                *expr = build_dynamic_rem_cond(ptr, size, r, fallback);
                return true;
            }
        }
        Expr::Binary(op @ (BinOp::StrictEq | BinOp::StrictNe), l, r) => {
            let build_addr_expr = |side: &Expr| -> Option<Expr> {
                match side {
                    Expr::Ident(n) if n == target => Some(orig_rhs.clone()),
                    Expr::Binary(BinOp::UShr, inner, z)
                        if is_zero_num(z)
                            && matches!(strip_u32_or_i32(inner), Expr::Ident(n) if n == target) =>
                    {
                        Some(jsast::u32_wrap(jsast::rt_call(
                            "addr",
                            vec![ptr.clone(), size.clone()],
                        )))
                    }
                    Expr::Binary(BinOp::BitOr, inner, z)
                        if is_zero_num(z)
                            && matches!(strip_u32_or_i32(inner), Expr::Ident(n) if n == target) =>
                    {
                        Some(jsast::binary(
                            BinOp::BitOr,
                            jsast::rt_call("addr", vec![ptr.clone(), size.clone()]),
                            jsast::num(0.0),
                        ))
                    }
                    _ => None,
                }
            };
            let simplified = if let Some(addr_e) = build_addr_expr(l) {
                super::super::ptr::simplify_addr_zero_eq(&addr_e, r)
            } else if let Some(addr_e) = build_addr_expr(r) {
                super::super::ptr::simplify_addr_zero_eq(l, &addr_e)
            } else {
                None
            };
            if let Some(check) = simplified {
                *expr = if *op == BinOp::StrictNe {
                    jsast::not(check)
                } else {
                    check
                };
                return true;
            }
        }
        Expr::Assign(lhs, rhs) => {
            if matches!(lhs.as_ref(), Expr::Ident(_)) && !expr_mentions_ident(lhs, target) {
                return try_rewrite_single_addr_read_expr(
                    rhs, target, ptr, size, unsigned, orig_rhs,
                );
            }
            return false;
        }
        _ => {}
    }

    // Recurse only into side-effect-free children that actually contain `target`.
    match expr {
        Expr::Unary(_, e) => {
            try_rewrite_single_addr_read_expr(e, target, ptr, size, unsigned, orig_rhs)
        }
        Expr::Binary(_, l, r) => {
            if expr_mentions_ident(l, target) {
                try_rewrite_single_addr_read_expr(l, target, ptr, size, unsigned, orig_rhs)
            } else if !expr_has_side_effect(l) && expr_mentions_ident(r, target) {
                try_rewrite_single_addr_read_expr(r, target, ptr, size, unsigned, orig_rhs)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn try_rewrite_single_addr_read_stmt(
    stmt: &mut Stmt,
    target: &str,
    ptr: &Expr,
    size: &Expr,
    unsigned: bool,
    orig_rhs: &Expr,
) -> bool {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) => {
            try_rewrite_single_addr_read_expr(e, target, ptr, size, unsigned, orig_rhs)
        }
        Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
            try_rewrite_single_addr_read_expr(e, target, ptr, size, unsigned, orig_rhs)
        }
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(e) = init {
                    if expr_mentions_ident(e, target) {
                        return try_rewrite_single_addr_read_expr(
                            e, target, ptr, size, unsigned, orig_rhs,
                        );
                    }
                    if expr_has_side_effect(e) {
                        return false;
                    }
                }
            }
            false
        }
        Stmt::If(cond, _, _) | Stmt::Switch(cond, _) => {
            try_rewrite_single_addr_read_expr(cond, target, ptr, size, unsigned, orig_rhs)
        }
        _ => false,
    }
}

fn lower_dynamic_addr_align_locals(
    body: &mut Vec<Stmt>,
    params: &[String],
    local_names: &HashSet<String>,
) {
    let Some((addr_defs, writes, captured)) =
        collect_single_addr_local_defs(body, params, local_names)
    else {
        return;
    };
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();

    // 1. In-place lowering when every read of `o` uses the same dynamic mask/align ident
    //    that is already defined and invariant before `o`'s definition.
    let mut dyn_align_temps: HashMap<String, (String, String)> = HashMap::new();
    visit_local_writes_stmts(body, |name, kind, ctx| {
        if ctx.in_closure
            || !local_names.contains(name)
            || param_set.contains(name)
            || captured.contains(name)
            || writes.get(name).copied() != Some(1)
        {
            return;
        }
        let rhs = match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => e,
            _ => return,
        };
        if let Some((a, m)) = match_dynamic_align_round_up(rhs) {
            if a != name && m != name && addr_defs.contains_key(a) {
                dyn_align_temps.insert(name.to_owned(), (a.to_owned(), m.to_owned()));
            }
        }
    });

    let mut checker = DynAddrReadChecker {
        addr_defs: &addr_defs,
        dyn_align_temps: &dyn_align_temps,
        use_kind: HashMap::new(),
        invalid: HashSet::new(),
        active_temps: HashSet::new(),
    };
    jsast::Visit::visit_stmts(&mut checker, body);

    let mut replacements: HashMap<String, Expr> = HashMap::new();
    for (name, (ptr, size, _, orig_rhs)) in &addr_defs {
        if checker.invalid.contains(name) {
            continue;
        }
        let Some(kind) = checker.use_kind.get(name) else {
            continue;
        };
        let dep_var = match kind {
            DynAddrUseKind::Mask(v) | DynAddrUseKind::Rem(v) | DynAddrUseKind::RoundUpMask(v) => {
                v.as_str()
            }
        };
        if !is_invariant_before_def(body, name, dep_var, &param_set, &writes, &captured) {
            continue;
        }
        let repl = match kind {
            DynAddrUseKind::Mask(m) => {
                build_dynamic_mask_cond(ptr, size, &jsast::id(m), orig_rhs.clone())
            }
            DynAddrUseKind::Rem(a) => {
                build_dynamic_rem_cond(ptr, size, &jsast::id(a), orig_rhs.clone())
            }
            DynAddrUseKind::RoundUpMask(m) => {
                build_dynamic_pow2_mask_cond(ptr, size, &jsast::id(m), orig_rhs.clone())
            }
        };
        replacements.insert(name.clone(), repl);
    }
    if !replacements.is_empty() {
        let mut rewriter = AddrLocalRewriter {
            replacements: &replacements,
        };
        for stmt in body.iter_mut() {
            rewriter.visit_stmt_mut(stmt);
        }
    }

    // 2. Single-read sinking within the same block for `o = __rt.addr(p, sz); m = align - 1; r = o & m;`
    //    (where `m` is computed after `o`), `o % align`, and single-use `o === C` / `o !== C`.
    let rw = scan_local_rw_usage(body, None);
    if rw.has_raw {
        return;
    }
    let single_use: HashMap<String, (Expr, Expr, bool, Expr)> = addr_defs
        .into_iter()
        .filter(|(name, _)| {
            !replacements.contains_key(name)
                && rw
                    .usage
                    .get(name)
                    .is_some_and(|u| u.writes == 1 && u.reads == 1 && !u.in_closure && !u.shadowed)
        })
        .collect();
    if single_use.is_empty() {
        return;
    }

    let mut removed_locals: HashSet<String> = HashSet::new();
    visit_local_blocks_mut(body, false, |stmts| {
        let mut i = 0;
        while i < stmts.len() {
            let candidate = single_use.iter().find_map(|(name, info)| {
                match_local_def_stmt(&stmts[i], name).map(|(k, _)| (name.clone(), k, info))
            });
            let Some((name, def_kind, (ptr, size, unsigned, orig_rhs))) = candidate else {
                i += 1;
                continue;
            };
            let deps = analyze_ptr_deps(&[ptr, size], local_names, &param_set, &captured);
            let mut matched_use = None;
            for j in (i + 1)..stmts.len() {
                if count_ident_reads_stmts(&stmts[j..=j], &name) > 0 {
                    matched_use = Some(j);
                    break;
                }
                if !stmt_is_pure_non_exiting_for_sink(&stmts[j])
                    || stmt_clobbers_ptr(&stmts[j], &deps)
                {
                    break;
                }
            }
            if let Some(use_idx) = matched_use {
                if try_rewrite_single_addr_read_stmt(
                    &mut stmts[use_idx],
                    &name,
                    ptr,
                    size,
                    *unsigned,
                    orig_rhs,
                ) {
                    remove_def_at(stmts, i, def_kind, false);
                    removed_locals.insert(name);
                    continue;
                }
            }
            i += 1;
        }
    });
    cleanup_unused_let_decls(body, &removed_locals);
}

// =============================================================================================
// Guarded lazy `addr` via `ptr_align_mask` (`core::fmt::write`, tagged pointers)
// =============================================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GuardPolarity {
    /// When `cond` is truthy, `(o & mask) !== 0` is guaranteed (cold/tagged branch is `then`).
    ThenIsNonZero,
    /// When `cond` is falsy, `(o & mask) !== 0` is guaranteed (cold/tagged branch is `else` or fallthrough).
    ElseIsNonZero,
}

impl GuardPolarity {
    fn flip(self) -> Self {
        match self {
            GuardPolarity::ThenIsNonZero => GuardPolarity::ElseIsNonZero,
            GuardPolarity::ElseIsNonZero => GuardPolarity::ThenIsNonZero,
        }
    }
}

/// Extracts `mask` in `{1, 3, 7, 15}` from `(o & mask)` or `(mask & o)` (stripping `| 0` / `>>> 0`).
fn match_masked_addr_expr(expr: &Expr, target: &str) -> Option<u32> {
    let Expr::Binary(BinOp::BitAnd, l, r) = strip_u32_or_i32(expr) else {
        return None;
    };
    if let (Expr::Ident(a), Some(c)) = (strip_u32_or_i32(l), exact_u32(r)) {
        if a == target && matches!(c, 1 | 3 | 7 | 15) {
            return Some(c);
        }
    }
    if let (Some(c), Expr::Ident(a)) = (exact_u32(l), strip_u32_or_i32(r)) {
        if a == target && matches!(c, 1 | 3 | 7 | 15) {
            return Some(c);
        }
    }
    None
}

fn match_masked_expr_or_local(
    expr: &Expr,
    target: &str,
    masked_locals: &HashMap<String, u32>,
) -> Option<u32> {
    if let Some(m) = match_masked_addr_expr(expr, target) {
        return Some(m);
    }
    if let Expr::Ident(n) = strip_u32_or_i32(expr) {
        return masked_locals.get(n).copied();
    }
    None
}

/// Classifies `cond` to determine whether one branch guarantees `(target & mask) !== 0`
/// for a low-bit power-of-two-minus-one `mask` in `{1, 3, 7, 15}`.
fn classify_addr_guard(
    cond: &Expr,
    target: &str,
    masked_locals: &HashMap<String, u32>,
    bool_guards: &HashMap<String, (u32, GuardPolarity)>,
) -> Option<(u32, GuardPolarity)> {
    match cond {
        Expr::Unary(UnOp::Not, inner) => {
            let (m, pol) = classify_addr_guard(inner, target, masked_locals, bool_guards)?;
            Some((m, pol.flip()))
        }
        Expr::Ident(n) => {
            if let Some(&(m, pol)) = bool_guards.get(n) {
                return Some((m, pol));
            }
            if let Some(&m) = masked_locals.get(n) {
                return Some((m, GuardPolarity::ThenIsNonZero));
            }
            None
        }
        Expr::Binary(BinOp::StrictEq, l, r) => {
            let try_side = |m_expr: &Expr, c_expr: &Expr| -> Option<(u32, GuardPolarity)> {
                let m = match_masked_expr_or_local(m_expr, target, masked_locals)?;
                let c = exact_u32(c_expr)?;
                if c == 0 {
                    Some((m, GuardPolarity::ElseIsNonZero))
                } else if c <= m {
                    Some((m, GuardPolarity::ThenIsNonZero))
                } else {
                    None
                }
            };
            try_side(l, r).or_else(|| try_side(r, l))
        }
        Expr::Binary(BinOp::StrictNe, l, r) => {
            let try_side = |m_expr: &Expr, c_expr: &Expr| -> Option<(u32, GuardPolarity)> {
                let m = match_masked_expr_or_local(m_expr, target, masked_locals)?;
                let c = exact_u32(c_expr)?;
                if c == 0 {
                    Some((m, GuardPolarity::ThenIsNonZero))
                } else if m == 1 && c == 1 {
                    Some((1, GuardPolarity::ElseIsNonZero))
                } else {
                    None
                }
            };
            try_side(l, r).or_else(|| try_side(r, l))
        }
        Expr::Binary(BinOp::And, l, r) => {
            if let Some((m, GuardPolarity::ThenIsNonZero)) =
                classify_addr_guard(l, target, masked_locals, bool_guards)
            {
                return Some((m, GuardPolarity::ThenIsNonZero));
            }
            if let Some((m, GuardPolarity::ThenIsNonZero)) =
                classify_addr_guard(r, target, masked_locals, bool_guards)
            {
                return Some((m, GuardPolarity::ThenIsNonZero));
            }
            None
        }
        Expr::Binary(BinOp::Or, l, r) => {
            if let Some((m, GuardPolarity::ElseIsNonZero)) =
                classify_addr_guard(l, target, masked_locals, bool_guards)
            {
                return Some((m, GuardPolarity::ElseIsNonZero));
            }
            if let Some((m, GuardPolarity::ElseIsNonZero)) =
                classify_addr_guard(r, target, masked_locals, bool_guards)
            {
                return Some((m, GuardPolarity::ElseIsNonZero));
            }
            None
        }
        other => match_masked_addr_expr(other, target).map(|m| (m, GuardPolarity::ThenIsNonZero)),
    }
}

/// Checks whether every read of `target` outside the dominated `skip_slices` / `skip_from_stmt`
/// region is a low-bit masked read (`<= 15`), and counts reads inside the guarded region.
struct GuardedAddrRegionChecker<'a> {
    target: &'a str,
    unsigned: bool,
    /// Exact `(slice.as_ptr(), slice.len())` slices that are dominated by the non-zero guard.
    skip_slices: Vec<(*const Stmt, usize)>,
    /// Optional statement pointer inside a parent slice from which all remaining statements in that
    /// slice are dominated by the non-zero guard (e.g. fallthrough after an exiting `if`).
    skip_tail_from: Option<*const Stmt>,
    in_guarded: bool,
    outside_req_mask: u32,
    outside_masked_reads: usize,
    outside_invalid: bool,
    inside_reads: usize,
}

impl GuardedAddrRegionChecker<'_> {
    fn is_skip_slice(&self, stmts: &[Stmt]) -> bool {
        !stmts.is_empty()
            && self
                .skip_slices
                .iter()
                .any(|&(ptr, len)| ptr == stmts.as_ptr() && len == stmts.len())
    }
}

impl Visit for GuardedAddrRegionChecker<'_> {
    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        if self.is_skip_slice(stmts) {
            let prev = self.in_guarded;
            self.in_guarded = true;
            for s in stmts {
                self.visit_stmt(s);
            }
            self.in_guarded = prev;
            return;
        }
        let mut entered_tail = false;
        let prev = self.in_guarded;
        for s in stmts {
            if !entered_tail && self.skip_tail_from == Some(s as *const Stmt) {
                entered_tail = true;
                self.in_guarded = true;
            }
            self.visit_stmt(s);
        }
        if entered_tail {
            self.in_guarded = prev;
        }
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        if matches!(stmt, Stmt::FunctionDecl { .. }) {
            return;
        }
        jsast::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if self.in_guarded {
            match expr {
                Expr::Ident(n) if n == self.target => self.inside_reads += 1,
                Expr::Assign(lhs, rhs) => {
                    if !matches!(lhs.as_ref(), Expr::Ident(n) if n == self.target) {
                        self.visit_expr(lhs);
                    }
                    self.visit_expr(rhs);
                }
                Expr::Arrow(..) => {}
                _ => jsast::walk_expr(self, expr),
            }
            return;
        }

        // Outside the guarded region: only masked low-bit reads (`<= 15`) are permitted.
        if let Expr::Binary(BinOp::BitAnd, l, r) = expr {
            if let (Expr::Ident(a), Some(c)) = (strip_u32_or_i32(l), exact_u32(r)) {
                if a == self.target {
                    if let Some(m) = mask_covering_u32(c) {
                        self.outside_req_mask = self.outside_req_mask.max(m);
                        self.outside_masked_reads += 1;
                        return;
                    }
                }
            }
            if let (Some(c), Expr::Ident(a)) = (exact_u32(l), strip_u32_or_i32(r)) {
                if a == self.target {
                    if let Some(m) = mask_covering_u32(c) {
                        self.outside_req_mask = self.outside_req_mask.max(m);
                        self.outside_masked_reads += 1;
                        return;
                    }
                }
            }
        }
        if let Expr::Binary(BinOp::Rem, l, r) = expr {
            if let (Expr::Ident(a), Some(c)) = (strip_u32_or_i32(l), exact_u32(r)) {
                if a == self.target
                    && matches!(c, 2 | 4 | 8 | 16)
                    && is_unsigned_addr_use(l, self.target, self.unsigned)
                {
                    self.outside_req_mask = self.outside_req_mask.max(c - 1);
                    self.outside_masked_reads += 1;
                    return;
                }
            }
        }

        match expr {
            Expr::Ident(n) if n == self.target => {
                self.outside_invalid = true;
            }
            Expr::Assign(lhs, rhs) => {
                if !matches!(lhs.as_ref(), Expr::Ident(n) if n == self.target) {
                    self.visit_expr(lhs);
                }
                self.visit_expr(rhs);
            }
            Expr::Arrow(..) => {}
            _ => jsast::walk_expr(self, expr),
        }
    }
}

/// Checks whether `cond` contains a single unconditionally-evaluated `(target & guard_mask)` read
/// and replaces it with `__rt.ptr_align_mask(ptr, size, guard_mask)`.
fn try_inline_ptr_align_mask_in_cond(
    cond: &mut Expr,
    target: &str,
    guard_mask: u32,
    ptr: &Expr,
    size: &Expr,
) -> bool {
    fn can_replace_uncond(expr: &Expr, target: &str, guard_mask: u32) -> bool {
        if count_ident_reads_expr(expr, target) != 1 {
            return false;
        }
        if match_masked_addr_expr(expr, target) == Some(guard_mask) {
            return true;
        }
        match expr {
            Expr::Unary(_, e) => can_replace_uncond(e, target, guard_mask),
            Expr::Binary(BinOp::And | BinOp::Or, l, _) => can_replace_uncond(l, target, guard_mask),
            Expr::Binary(_, l, r) => {
                if expr_mentions_ident(l, target) {
                    can_replace_uncond(l, target, guard_mask)
                } else {
                    !expr_has_side_effect(l) && can_replace_uncond(r, target, guard_mask)
                }
            }
            Expr::Cond(c, _, _) => can_replace_uncond(c, target, guard_mask),
            _ => false,
        }
    }
    fn replace_in(expr: &mut Expr, target: &str, guard_mask: u32, repl: &Expr) -> bool {
        if match_masked_addr_expr(expr, target) == Some(guard_mask) {
            *expr = repl.clone();
            return true;
        }
        match expr {
            Expr::Unary(_, e) => replace_in(e, target, guard_mask, repl),
            Expr::Binary(BinOp::And | BinOp::Or, l, _) => replace_in(l, target, guard_mask, repl),
            Expr::Binary(_, l, r) => {
                replace_in(l, target, guard_mask, repl) || replace_in(r, target, guard_mask, repl)
            }
            Expr::Cond(c, _, _) => replace_in(c, target, guard_mask, repl),
            _ => false,
        }
    }
    if !can_replace_uncond(cond, target, guard_mask) {
        return false;
    }
    let repl = jsast::rt_call(
        "ptr_align_mask",
        vec![ptr.clone(), size.clone(), jsast::num(f64::from(guard_mask))],
    );
    replace_in(cond, target, guard_mask, &repl)
}

#[derive(Clone, Copy, Debug)]
enum GuardRewriteTarget {
    ThenBranch { also_tail: bool },
    ElseBranch { also_tail: bool },
    FallthroughAfterIf,
    LabeledBlockThen,
    LabeledBlockElse,
    LabeledBlockFallthrough,
    SwitchArms,
}

struct GuardRewritePlan {
    block_ptr: *const Stmt,
    block_len: usize,
    def_idx: usize,
    def_kind: DefKind,
    guard_idx: usize,
    target: GuardRewriteTarget,
    switch_arm_indices: Vec<usize>,
    req_mask: u32,
    can_clean_fold_cond: bool,
    guard_mask: u32,
    local_name: String,
    ptr: Expr,
    size: Expr,
    orig_rhs: Expr,
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "cohesive guarded-lazy-addr pattern matcher across if/else/switch/labeled-block shapes"
)]
fn find_guarded_lazy_addr_plan_in_slice(
    full_body: &[Stmt],
    stmts: &[Stmt],
    addr_defs: &HashMap<String, (Expr, Expr, bool, Expr)>,
    processed: &HashSet<String>,
    local_names: &HashSet<String>,
    param_set: &HashSet<&str>,
    captured: &HashSet<String>,
) -> Option<GuardRewritePlan> {
    for (i, stmt) in stmts.iter().enumerate() {
        // Check if `stmts[i]` defines a candidate `addr` local.
        let found_def = addr_defs.iter().find_map(|(name, info)| {
            if processed.contains(name) {
                return None;
            }
            match_local_def_stmt(stmt, name).map(|(k, _)| (name, k, info))
        });

        if let Some((name, def_kind, (ptr, size, unsigned, orig_rhs))) = found_def {
            let deps = analyze_ptr_deps(&[ptr, size], local_names, param_set, captured);
            let mut masked_locals: HashMap<String, u32> = HashMap::new();
            let mut bool_guards: HashMap<String, (u32, GuardPolarity)> = HashMap::new();
            let mut all_intervening_pure = true;

            for (k, cur) in stmts.iter().enumerate().skip(i + 1) {
                if let Stmt::If(cond, then_body, else_body) = cur {
                    if !expr_clobbers_ptr(cond, &deps) {
                        if let Some((guard_mask, polarity)) =
                            classify_addr_guard(cond, name, &masked_locals, &bool_guards)
                        {
                            let try_target =
                                |target: GuardRewriteTarget,
                                 skip_slices: Vec<(*const Stmt, usize)>,
                                 skip_tail_from: Option<*const Stmt>|
                                 -> Option<GuardRewritePlan> {
                                    let mut checker = GuardedAddrRegionChecker {
                                        target: name,
                                        unsigned: *unsigned,
                                        skip_slices,
                                        skip_tail_from,
                                        in_guarded: false,
                                        outside_req_mask: 0,
                                        outside_masked_reads: 0,
                                        outside_invalid: false,
                                        inside_reads: 0,
                                    };
                                    checker.visit_stmts(full_body);
                                    if checker.outside_invalid || checker.inside_reads == 0 {
                                        return None;
                                    }
                                    let req_mask = checker.outside_req_mask.max(guard_mask);
                                    if !matches!(req_mask, 1 | 3 | 7 | 15) {
                                        return None;
                                    }
                                    let cond_reads = count_ident_reads_expr(cond, name);
                                    let can_clean_fold_cond = all_intervening_pure
                                        && cond_reads == 1
                                        && checker.outside_masked_reads == 1;
                                    Some(GuardRewritePlan {
                                        block_ptr: stmts.as_ptr(),
                                        block_len: stmts.len(),
                                        def_idx: i,
                                        def_kind,
                                        guard_idx: k,
                                        target,
                                        switch_arm_indices: Vec::new(),
                                        req_mask,
                                        can_clean_fold_cond,
                                        guard_mask,
                                        local_name: name.clone(),
                                        ptr: ptr.clone(),
                                        size: size.clone(),
                                        orig_rhs: orig_rhs.clone(),
                                    })
                                };

                            match polarity {
                                GuardPolarity::ThenIsNonZero => {
                                    let also_tail =
                                        else_body.as_deref().is_some_and(stmts_definitely_exit)
                                            && k + 1 < stmts.len();
                                    let skip_slices = if then_body.is_empty() {
                                        Vec::new()
                                    } else {
                                        vec![(then_body.as_ptr(), then_body.len())]
                                    };
                                    let skip_tail = also_tail.then(|| &stmts[k + 1] as *const Stmt);
                                    if let Some(plan) = try_target(
                                        GuardRewriteTarget::ThenBranch { also_tail },
                                        skip_slices,
                                        skip_tail,
                                    ) {
                                        return Some(plan);
                                    }
                                }
                                GuardPolarity::ElseIsNonZero => {
                                    if let Some(eb) = else_body.as_deref() {
                                        let also_tail =
                                            stmts_definitely_exit(then_body) && k + 1 < stmts.len();
                                        let skip_slices = if eb.is_empty() {
                                            Vec::new()
                                        } else {
                                            vec![(eb.as_ptr(), eb.len())]
                                        };
                                        let skip_tail =
                                            also_tail.then(|| &stmts[k + 1] as *const Stmt);
                                        if let Some(plan) = try_target(
                                            GuardRewriteTarget::ElseBranch { also_tail },
                                            skip_slices,
                                            skip_tail,
                                        ) {
                                            return Some(plan);
                                        }
                                    } else if stmts_definitely_exit(then_body)
                                        && k + 1 < stmts.len()
                                    {
                                        if let Some(plan) = try_target(
                                            GuardRewriteTarget::FallthroughAfterIf,
                                            Vec::new(),
                                            Some(&stmts[k + 1] as *const Stmt),
                                        ) {
                                            return Some(plan);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if let Stmt::Switch(disc, cases) = cur {
                    if !expr_clobbers_ptr(disc, &deps) {
                        if let Some(guard_mask) =
                            match_masked_expr_or_local(disc, name, &masked_locals)
                        {
                            // Require an explicit `case 0:` arm that does not fall through.
                            let zero_arm = cases
                                .iter()
                                .enumerate()
                                .find(|(_, c)| c.tests.iter().any(|t| exact_u32(t) == Some(0)));
                            if let Some((z_idx, z_case)) = zero_arm {
                                let zero_no_fallthrough = z_case.tests.len() == 1
                                    && (z_idx + 1 == cases.len()
                                        || stmts_definitely_exit(&z_case.body));
                                if zero_no_fallthrough {
                                    let mut skip_slices = Vec::new();
                                    let mut arm_indices = Vec::new();
                                    let mut fallthrough_ok = true;
                                    let mut prev_non_exiting = false;
                                    for (ci, c) in cases.iter().enumerate() {
                                        let is_zero = ci == z_idx;
                                        if !is_zero && !c.body.is_empty() {
                                            if prev_non_exiting {
                                                fallthrough_ok = false;
                                                break;
                                            }
                                            if count_ident_reads_stmts(&c.body, name) > 0 {
                                                skip_slices.push((c.body.as_ptr(), c.body.len()));
                                                arm_indices.push(ci);
                                            }
                                        }
                                        prev_non_exiting =
                                            !c.body.is_empty() && !stmts_definitely_exit(&c.body);
                                    }
                                    if fallthrough_ok && !arm_indices.is_empty() {
                                        let mut checker = GuardedAddrRegionChecker {
                                            target: name,
                                            unsigned: *unsigned,
                                            skip_slices,
                                            skip_tail_from: None,
                                            in_guarded: false,
                                            outside_req_mask: 0,
                                            outside_masked_reads: 0,
                                            outside_invalid: false,
                                            inside_reads: 0,
                                        };
                                        checker.visit_stmts(full_body);
                                        let req_mask = checker.outside_req_mask.max(guard_mask);
                                        if !checker.outside_invalid
                                            && checker.inside_reads > 0
                                            && matches!(req_mask, 1 | 3 | 7 | 15)
                                        {
                                            return Some(GuardRewritePlan {
                                                block_ptr: stmts.as_ptr(),
                                                block_len: stmts.len(),
                                                def_idx: i,
                                                def_kind,
                                                guard_idx: k,
                                                target: GuardRewriteTarget::SwitchArms,
                                                switch_arm_indices: arm_indices,
                                                req_mask,
                                                can_clean_fold_cond: false,
                                                guard_mask,
                                                local_name: name.clone(),
                                                ptr: ptr.clone(),
                                                size: size.clone(),
                                                orig_rhs: orig_rhs.clone(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(inner) = match cur {
                    Stmt::Block(b) => Some(b.as_slice()),
                    Stmt::Labeled(_, bx) => match bx.as_ref() {
                        Stmt::Block(b) => Some(b.as_slice()),
                        _ => None,
                    },
                    _ => None,
                } {
                    if let Some(Stmt::If(cond, then_body, else_body)) = inner.first() {
                        if !expr_clobbers_ptr(cond, &deps) {
                            if let Some((guard_mask, polarity)) =
                                classify_addr_guard(cond, name, &masked_locals, &bool_guards)
                            {
                                let try_wrapped =
                                    |target: GuardRewriteTarget,
                                     skip_slices: Vec<(*const Stmt, usize)>,
                                     skip_tail_from: Option<*const Stmt>|
                                     -> Option<GuardRewritePlan> {
                                        let mut checker = GuardedAddrRegionChecker {
                                            target: name,
                                            unsigned: *unsigned,
                                            skip_slices,
                                            skip_tail_from,
                                            in_guarded: false,
                                            outside_req_mask: 0,
                                            outside_masked_reads: 0,
                                            outside_invalid: false,
                                            inside_reads: 0,
                                        };
                                        checker.visit_stmts(full_body);
                                        if checker.outside_invalid || checker.inside_reads == 0 {
                                            return None;
                                        }
                                        let req_mask = checker.outside_req_mask.max(guard_mask);
                                        if !matches!(req_mask, 1 | 3 | 7 | 15) {
                                            return None;
                                        }
                                        let cond_reads = count_ident_reads_expr(cond, name);
                                        let can_clean_fold_cond = all_intervening_pure
                                            && cond_reads == 1
                                            && checker.outside_masked_reads == 1;
                                        Some(GuardRewritePlan {
                                            block_ptr: stmts.as_ptr(),
                                            block_len: stmts.len(),
                                            def_idx: i,
                                            def_kind,
                                            guard_idx: k,
                                            target,
                                            switch_arm_indices: Vec::new(),
                                            req_mask,
                                            can_clean_fold_cond,
                                            guard_mask,
                                            local_name: name.clone(),
                                            ptr: ptr.clone(),
                                            size: size.clone(),
                                            orig_rhs: orig_rhs.clone(),
                                        })
                                    };
                                match polarity {
                                    GuardPolarity::ThenIsNonZero => {
                                        let skip_slices = if then_body.is_empty() {
                                            Vec::new()
                                        } else {
                                            vec![(then_body.as_ptr(), then_body.len())]
                                        };
                                        if let Some(plan) = try_wrapped(
                                            GuardRewriteTarget::LabeledBlockThen,
                                            skip_slices,
                                            None,
                                        ) {
                                            return Some(plan);
                                        }
                                    }
                                    GuardPolarity::ElseIsNonZero => {
                                        if let Some(eb) = else_body.as_deref() {
                                            let skip_slices = if eb.is_empty() {
                                                Vec::new()
                                            } else {
                                                vec![(eb.as_ptr(), eb.len())]
                                            };
                                            if let Some(plan) = try_wrapped(
                                                GuardRewriteTarget::LabeledBlockElse,
                                                skip_slices,
                                                None,
                                            ) {
                                                return Some(plan);
                                            }
                                        } else if stmts_definitely_exit(then_body)
                                            && inner.len() > 1
                                        {
                                            if let Some(plan) = try_wrapped(
                                                GuardRewriteTarget::LabeledBlockFallthrough,
                                                Vec::new(),
                                                Some(&inner[1] as *const Stmt),
                                            ) {
                                                return Some(plan);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Track pure masked/guard helper locals before checking clobber.
                if stmt_clobbers_ptr(cur, &deps) {
                    break;
                }
                if !stmt_is_pure_non_exiting_for_sink(cur) {
                    all_intervening_pure = false;
                }
                // Record or invalidate helper locals written by `cur`.
                let mut written_in_cur = HashSet::new();
                collect_written_idents_stmts(std::slice::from_ref(cur), &mut written_in_cur);
                for w in &written_in_cur {
                    masked_locals.remove(w);
                    bool_guards.remove(w);
                }
                if let Some((hname, _, hrhs)) = match_any_local_def_stmt(cur) {
                    if hname != name {
                        if let Some(m) = match_masked_addr_expr(hrhs, name) {
                            masked_locals.insert(hname.to_owned(), m);
                        } else if let Some(guard) =
                            classify_addr_guard(hrhs, name, &masked_locals, &bool_guards)
                        {
                            bool_guards.insert(hname.to_owned(), guard);
                        }
                    }
                }
            }
        }

        // Recurse into nested statement blocks.
        let nested = match stmt {
            Stmt::If(_, a, b) => find_guarded_lazy_addr_plan_in_slice(
                full_body,
                a,
                addr_defs,
                processed,
                local_names,
                param_set,
                captured,
            )
            .or_else(|| {
                b.as_deref().and_then(|eb| {
                    find_guarded_lazy_addr_plan_in_slice(
                        full_body,
                        eb,
                        addr_defs,
                        processed,
                        local_names,
                        param_set,
                        captured,
                    )
                })
            }),
            Stmt::Block(b) | Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                find_guarded_lazy_addr_plan_in_slice(
                    full_body,
                    b,
                    addr_defs,
                    processed,
                    local_names,
                    param_set,
                    captured,
                )
            }
            Stmt::Labeled(_, inner) => find_guarded_lazy_addr_plan_in_slice(
                full_body,
                std::slice::from_ref(inner),
                addr_defs,
                processed,
                local_names,
                param_set,
                captured,
            ),
            Stmt::Switch(_, cases) => cases.iter().find_map(|c| {
                find_guarded_lazy_addr_plan_in_slice(
                    full_body,
                    &c.body,
                    addr_defs,
                    processed,
                    local_names,
                    param_set,
                    captured,
                )
            }),
            Stmt::TryCatch { body, handler, .. } => find_guarded_lazy_addr_plan_in_slice(
                full_body,
                body,
                addr_defs,
                processed,
                local_names,
                param_set,
                captured,
            )
            .or_else(|| {
                find_guarded_lazy_addr_plan_in_slice(
                    full_body,
                    handler,
                    addr_defs,
                    processed,
                    local_names,
                    param_set,
                    captured,
                )
            }),
            _ => None,
        };
        if nested.is_some() {
            return nested;
        }
    }
    None
}

fn apply_guarded_lazy_addr_plan(body: &mut Vec<Stmt>, plan: GuardRewritePlan) -> bool {
    let mut applied = false;
    visit_local_blocks_mut(body, false, |stmts| {
        if applied || stmts.as_ptr() != plan.block_ptr || stmts.len() != plan.block_len {
            return;
        }
        applied = true;

        let make_sunk_stmt = |move_decl: bool| -> Stmt {
            if move_decl {
                match plan.def_kind {
                    DefKind::Const => Stmt::Const(plan.local_name.clone(), plan.orig_rhs.clone()),
                    DefKind::Let | DefKind::Lets(_) => {
                        Stmt::Let(plan.local_name.clone(), Some(plan.orig_rhs.clone()))
                    }
                    DefKind::Assign => {
                        jsast::assign_stmt(jsast::id(&plan.local_name), plan.orig_rhs.clone())
                    }
                }
            } else {
                jsast::assign_stmt(jsast::id(&plan.local_name), plan.orig_rhs.clone())
            }
        };

        let mut clean_folded = false;
        if plan.can_clean_fold_cond {
            match &mut stmts[plan.guard_idx] {
                Stmt::If(cond, _, _) => {
                    clean_folded = try_inline_ptr_align_mask_in_cond(
                        cond,
                        &plan.local_name,
                        plan.guard_mask,
                        &plan.ptr,
                        &plan.size,
                    );
                }
                Stmt::Block(inner) => {
                    if let Some(Stmt::If(cond, _, _)) = inner.first_mut() {
                        clean_folded = try_inline_ptr_align_mask_in_cond(
                            cond,
                            &plan.local_name,
                            plan.guard_mask,
                            &plan.ptr,
                            &plan.size,
                        );
                    }
                }
                Stmt::Labeled(_, bx) => {
                    if let Stmt::Block(inner) = bx.as_mut() {
                        if let Some(Stmt::If(cond, _, _)) = inner.first_mut() {
                            clean_folded = try_inline_ptr_align_mask_in_cond(
                                cond,
                                &plan.local_name,
                                plan.guard_mask,
                                &plan.ptr,
                                &plan.size,
                            );
                        }
                    }
                }
                _ => {}
            }
        }

        let move_decl = clean_folded
            && matches!(
                plan.target,
                GuardRewriteTarget::ThenBranch { also_tail: false }
                    | GuardRewriteTarget::ElseBranch { also_tail: false }
                    | GuardRewriteTarget::FallthroughAfterIf
                    | GuardRewriteTarget::LabeledBlockThen
                    | GuardRewriteTarget::LabeledBlockElse
                    | GuardRewriteTarget::LabeledBlockFallthrough
            );

        // Insert the sunk `__rt.addr(...)` assignment first (at `guard_idx` or `guard_idx + 1`,
        // strictly after `def_idx`), so `def_idx` remains valid for the update/removal below.
        fn inner_block_mut(stmt: &mut Stmt) -> Option<&mut Vec<Stmt>> {
            match stmt {
                Stmt::Block(b) => Some(b),
                Stmt::Labeled(_, bx) => match bx.as_mut() {
                    Stmt::Block(b) => Some(b),
                    _ => None,
                },
                _ => None,
            }
        }
        match plan.target {
            GuardRewriteTarget::ThenBranch { .. } => {
                if let Stmt::If(_, then_body, _) = &mut stmts[plan.guard_idx] {
                    then_body.insert(0, make_sunk_stmt(move_decl));
                }
            }
            GuardRewriteTarget::ElseBranch { .. } => {
                if let Stmt::If(_, _, Some(else_body)) = &mut stmts[plan.guard_idx] {
                    else_body.insert(0, make_sunk_stmt(move_decl));
                }
            }
            GuardRewriteTarget::FallthroughAfterIf => {
                stmts.insert(plan.guard_idx + 1, make_sunk_stmt(move_decl));
            }
            GuardRewriteTarget::LabeledBlockThen => {
                if let Some(inner) = inner_block_mut(&mut stmts[plan.guard_idx]) {
                    if let Some(Stmt::If(_, then_body, _)) = inner.first_mut() {
                        then_body.insert(0, make_sunk_stmt(move_decl));
                    }
                }
            }
            GuardRewriteTarget::LabeledBlockElse => {
                if let Some(inner) = inner_block_mut(&mut stmts[plan.guard_idx]) {
                    if let Some(Stmt::If(_, _, Some(else_body))) = inner.first_mut() {
                        else_body.insert(0, make_sunk_stmt(move_decl));
                    }
                }
            }
            GuardRewriteTarget::LabeledBlockFallthrough => {
                if let Some(inner) = inner_block_mut(&mut stmts[plan.guard_idx]) {
                    inner.insert(1, make_sunk_stmt(move_decl));
                }
            }
            GuardRewriteTarget::SwitchArms => {
                if let Stmt::Switch(_, cases) = &mut stmts[plan.guard_idx] {
                    for &ci in &plan.switch_arm_indices {
                        cases[ci].body.insert(0, make_sunk_stmt(false));
                    }
                }
            }
        }

        if clean_folded {
            let keep_let_decl = !move_decl && !matches!(plan.def_kind, DefKind::Assign);
            remove_def_at(stmts, plan.def_idx, plan.def_kind, keep_let_decl);
        } else {
            let mask_call = jsast::rt_call(
                "ptr_align_mask",
                vec![
                    plan.ptr.clone(),
                    plan.size.clone(),
                    jsast::num(f64::from(plan.req_mask)),
                ],
            );
            replace_def_rhs_at(stmts, plan.def_idx, plan.def_kind, mask_call, true);
        }
    });
    applied
}

fn lower_guarded_lazy_addr_locals(
    body: &mut Vec<Stmt>,
    params: &[String],
    local_names: &HashSet<String>,
) {
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    let mut processed: HashSet<String> = HashSet::new();
    for _ in 0..32 {
        let Some((addr_defs, _writes, captured)) =
            collect_single_addr_local_defs(body, params, local_names)
        else {
            break;
        };
        let Some(plan) = find_guarded_lazy_addr_plan_in_slice(
            body,
            body,
            &addr_defs,
            &processed,
            local_names,
            &param_set,
            &captured,
        ) else {
            break;
        };
        processed.insert(plan.local_name.clone());
        if !apply_guarded_lazy_addr_plan(body, plan) {
            break;
        }
    }
}

// =============================================================================================
// Byte-pointer `addr_diff` peephole (`(__rt.addr(a, 1) - __rt.addr(b, 1)) >>> 0`)
// =============================================================================================

/// Matches `__rt.addr(ptr, 1)` (optionally wrapped in `>>> 0` or `| 0`) with side-effect-free `ptr`.
fn match_byte_addr_call(expr: &Expr) -> Option<Expr> {
    let inner = strip_u32_or_i32(expr);
    let Expr::Call(callee, args) = inner else {
        return None;
    };
    if args.len() == 2
        && rt_member(callee) == Some("addr")
        && is_one_num(&args[1])
        && !expr_has_side_effect(&args[0])
    {
        Some(args[0].clone())
    } else {
        None
    }
}

fn wrap_addr_diff(a: Expr, b: Expr, signed_i32: bool) -> Expr {
    let call = jsast::rt_call("addr_diff", vec![a, b]);
    if signed_i32 {
        jsast::binary(BinOp::BitOr, call, jsast::num(0.0))
    } else {
        call
    }
}

struct InlineAddrDiffRewriter;

impl VisitMut for InlineAddrDiffRewriter {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if !matches!(stmt, Stmt::FunctionDecl { .. }) {
            jsast::walk_stmt_mut(self, stmt);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        jsast::walk_expr_mut(self, expr);
        let replacement = match &*expr {
            Expr::Binary(op @ (BinOp::UShr | BinOp::BitOr), l, r) if is_zero_num(r) => {
                if let Expr::Binary(BinOp::Sub, sl, sr) = l.as_ref() {
                    match (match_byte_addr_call(sl), match_byte_addr_call(sr)) {
                        (Some(a), Some(b)) => Some(wrap_addr_diff(a, b, *op == BinOp::BitOr)),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(repl) = replacement {
            *expr = repl;
        }
    }
}

struct ActiveAddr1 {
    def_idx: usize,
    def_kind: DefKind,
    ptr: Expr,
    deps: PtrDeps,
}

/// Rewrites `(X - Y) >>> 0` or `(X - Y) | 0` inside a straight-line expression where at least one
/// operand is a single-use local in `active` and the other is either a distinct local in `active`
/// or an inline `__rt.addr(p, 1)`. Returns any consumed local names.
fn try_rewrite_addr_diff_expr(
    expr: &mut Expr,
    active: &HashMap<String, ActiveAddr1>,
    consumed: &mut Vec<String>,
) -> bool {
    match expr {
        Expr::Arrow(..) => return false,
        Expr::Binary(BinOp::And | BinOp::Or, l, _) => {
            return try_rewrite_addr_diff_expr(l, active, consumed);
        }
        Expr::Cond(c, _, _) => {
            return try_rewrite_addr_diff_expr(c, active, consumed);
        }
        Expr::Assign(lhs, rhs) => {
            if matches!(lhs.as_ref(), Expr::Ident(_)) {
                return try_rewrite_addr_diff_expr(rhs, active, consumed);
            }
            return false;
        }
        Expr::Binary(op @ (BinOp::UShr | BinOp::BitOr), l, r) if is_zero_num(r) => {
            let signed_i32 = *op == BinOp::BitOr;
            let matched = if let Expr::Binary(BinOp::Sub, sl, sr) = l.as_ref() {
                let lhs_local = match strip_u32_or_i32(sl) {
                    Expr::Ident(n) if active.contains_key(n) => Some(n.as_str()),
                    _ => None,
                };
                let rhs_local = match strip_u32_or_i32(sr) {
                    Expr::Ident(n) if active.contains_key(n) => Some(n.as_str()),
                    _ => None,
                };
                if (lhs_local.is_some() || rhs_local.is_some())
                    && !(lhs_local.is_some() && lhs_local == rhs_local)
                {
                    let a_ptr = match lhs_local {
                        Some(n) => Some(active[n].ptr.clone()),
                        None => match_byte_addr_call(sl),
                    };
                    let b_ptr = match rhs_local {
                        Some(n) => Some(active[n].ptr.clone()),
                        None => match_byte_addr_call(sr),
                    };
                    if let (Some(a), Some(b)) = (a_ptr, b_ptr) {
                        let cross_dep = lhs_local.is_some_and(|n| expr_mentions_ident(&b, n))
                            || rhs_local.is_some_and(|n| expr_mentions_ident(&a, n));
                        if !cross_dep {
                            Some((
                                wrap_addr_diff(a, b, signed_i32),
                                lhs_local.map(str::to_owned),
                                rhs_local.map(str::to_owned),
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((repl, lhs_name, rhs_name)) = matched {
                *expr = repl;
                if let Some(n) = lhs_name {
                    consumed.push(n);
                }
                if let Some(n) = rhs_name {
                    consumed.push(n);
                }
                return true;
            }
        }
        _ => {}
    }

    match expr {
        Expr::Unary(_, e) => try_rewrite_addr_diff_expr(e, active, consumed),
        Expr::Binary(_, l, r) => {
            if try_rewrite_addr_diff_expr(l, active, consumed) {
                return true;
            }
            !expr_has_side_effect(l) && try_rewrite_addr_diff_expr(r, active, consumed)
        }
        Expr::Call(callee, args) => {
            if expr_has_side_effect(callee) {
                return false;
            }
            for arg in args {
                if try_rewrite_addr_diff_expr(arg, active, consumed) {
                    return true;
                }
                if expr_has_side_effect(arg) {
                    return false;
                }
            }
            false
        }
        Expr::Array(items) => {
            for item in items {
                if try_rewrite_addr_diff_expr(item, active, consumed) {
                    return true;
                }
                if expr_has_side_effect(item) {
                    return false;
                }
            }
            false
        }
        Expr::Object(entries) => {
            for (_, val) in entries {
                if try_rewrite_addr_diff_expr(val, active, consumed) {
                    return true;
                }
                if expr_has_side_effect(val) {
                    return false;
                }
            }
            false
        }
        _ => false,
    }
}

fn try_rewrite_addr_diff_stmt(
    stmt: &mut Stmt,
    active: &HashMap<String, ActiveAddr1>,
    consumed: &mut Vec<String>,
) -> bool {
    match stmt {
        Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) => {
            try_rewrite_addr_diff_expr(e, active, consumed)
        }
        Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
            try_rewrite_addr_diff_expr(e, active, consumed)
        }
        Stmt::Lets(decls) => {
            for (_, init) in decls {
                if let Some(e) = init {
                    if try_rewrite_addr_diff_expr(e, active, consumed) {
                        return true;
                    }
                    if expr_has_side_effect(e) {
                        return false;
                    }
                }
            }
            false
        }
        Stmt::If(cond, _, _) | Stmt::Switch(cond, _) => {
            try_rewrite_addr_diff_expr(cond, active, consumed)
        }
        _ => false,
    }
}

fn stmt_allows_addr_diff_carry(stmt: &Stmt) -> bool {
    let ok_rhs = |e: &Expr| !expr_has_side_effect(e) || match_byte_addr_call(e).is_some();
    match stmt {
        Stmt::Let(_, init) => init.as_ref().is_none_or(ok_rhs),
        Stmt::Const(_, init) => ok_rhs(init),
        Stmt::Lets(decls) => decls
            .iter()
            .all(|(_, init)| init.as_ref().is_none_or(ok_rhs)),
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
            matches!(lhs.as_ref(), Expr::Ident(_)) && ok_rhs(rhs)
        }
        Stmt::Comment(_) | Stmt::Loc(_) => true,
        _ => false,
    }
}

/// Rewrites byte-pointer address differences `((__rt.addr(a, 1) >>> 0) - (__rt.addr(b, 1) >>> 0)) >>> 0`
/// (as well as `| 0` variants and intermediate single-use locals `t1 = __rt.addr(a, 1); t2 = __rt.addr(b, 1);
/// (t1 - t2) >>> 0` when no side effects intervene) into zero-mint `__rt.addr_diff(a, b)`.
pub(crate) fn lower_addr_diff_stmts(stmts: &mut Vec<Stmt>) {
    let mut inline = InlineAddrDiffRewriter;
    for stmt in stmts.iter_mut() {
        inline.visit_stmt_mut(stmt);
    }

    let rw = scan_local_rw_usage(stmts, None);
    if rw.has_raw {
        return;
    }
    let declared_locals = collect_unique_declared_locals(stmts, &[]);
    let single_use_names: HashSet<String> = rw
        .usage
        .iter()
        .filter(|(name, u)| {
            declared_locals.contains(name.as_str())
                && u.writes == 1
                && u.reads == 1
                && !u.in_closure
                && !u.shadowed
        })
        .map(|(name, _)| name.clone())
        .collect();
    if single_use_names.is_empty() {
        return;
    }
    let empty_params: HashSet<&str> = HashSet::new();
    let captured =
        collect_closure_captured(stmts, &declared_locals, ClosureShadowMode::Conservative);
    let mut removed_locals: HashSet<String> = HashSet::new();

    visit_local_blocks_mut(stmts, false, |block| {
        let mut active: HashMap<String, ActiveAddr1> = HashMap::new();
        let mut removals: Vec<(usize, DefKind)> = Vec::new();

        for (i, stmt) in block.iter_mut().enumerate() {
            let mut consumed = Vec::new();
            if !active.is_empty() && try_rewrite_addr_diff_stmt(stmt, &active, &mut consumed) {
                for name in consumed {
                    if let Some(entry) = active.remove(&name) {
                        removals.push((entry.def_idx, entry.def_kind));
                        removed_locals.insert(name);
                    }
                }
            }

            if !stmt_allows_addr_diff_carry(stmt) {
                active.clear();
            } else {
                active.retain(|_, entry| !stmt_clobbers_ptr(stmt, &entry.deps));
            }

            let mut record_addr1_def = |name: &str, def_kind: DefKind, rhs: &Expr| {
                if single_use_names.contains(name) && !removed_locals.contains(name) {
                    if let Some(ptr) = match_byte_addr_call(rhs) {
                        if !expr_mentions_ident(&ptr, name) {
                            let deps = analyze_ptr_deps(
                                &[&ptr],
                                &declared_locals,
                                &empty_params,
                                &captured,
                            );
                            active.insert(
                                name.to_owned(),
                                ActiveAddr1 {
                                    def_idx: i,
                                    def_kind,
                                    ptr,
                                    deps,
                                },
                            );
                        }
                    }
                }
            };
            match &*stmt {
                Stmt::Lets(decls) => {
                    for (slot, (name, init)) in decls.iter().enumerate() {
                        if let Some(rhs) = init {
                            record_addr1_def(name, DefKind::Lets(slot), rhs);
                        }
                    }
                }
                stmt => {
                    if let Some((name, def_kind, rhs)) = match_any_local_def_stmt(stmt) {
                        record_addr1_def(name, def_kind, rhs);
                    }
                }
            }
        }

        if !removals.is_empty() {
            // Sort by statement index descending (and `Lets` slot descending) so removals do not
            // invalidate earlier indices or slots.
            let rank = |k: DefKind| match k {
                DefKind::Lets(slot) => slot,
                _ => 0,
            };
            removals.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| rank(b.1).cmp(&rank(a.1))));
            for (idx, kind) in removals {
                remove_def_at(block, idx, kind, false);
            }
        }
    });

    cleanup_unused_let_decls(stmts, &removed_locals);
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

// =============================================================================================
// Inline tiny `__rt.sfp(slot, len)` calls on provably object-backed slot objects
// =============================================================================================

fn is_proven_obj_buf_rt_helper(name: &str) -> bool {
    matches!(
        name,
        "_nv_ea" | "_nv_et" | "_mk_arr" | "arr_repeat" | "arr_repeat_fn"
    )
}

fn is_proven_slot_rt_helper(name: &str) -> bool {
    matches!(
        name,
        "bstr_bytes"
            | "bstr_bytes_const"
            | "bstr_bytes_mut"
            | "str_bytes"
            | "str_bytes_mut"
            | "_dangling"
            | "box"
    )
}

fn is_proven_native_vec_rt_helper(name: &str) -> bool {
    matches!(
        name,
        "nv_with_cap_arr"
            | "nv_zeroed_arr"
            | "nv_zeroed_arr_fn"
            | "nv_zeroed_arr_fn_tracked"
            | "nv_zeroed_arr_p"
            | "nv_zeroed_arr_fn_p"
            | "nv_zeroed_arr_fn_tracked_p"
            | "nv_with_cap_u8"
            | "nv_with_cap_i8"
            | "nv_with_cap_u16"
            | "nv_with_cap_i16"
            | "nv_with_cap_u32"
            | "nv_with_cap_i32"
            | "nv_with_cap_f32"
            | "nv_with_cap_f64"
            | "nv_zeroed_u8"
            | "nv_zeroed_i8"
            | "nv_zeroed_u16"
            | "nv_zeroed_i16"
            | "nv_zeroed_u32"
            | "nv_zeroed_i32"
            | "nv_zeroed_f32"
            | "nv_zeroed_f64"
    )
}

fn is_safe_native_vec_mutator(name: &str) -> bool {
    name.starts_with("nv_grow_")
        || name.starts_with("nv_reserve_")
        || name.starts_with("nv_try_reserve_")
        || name.starts_with("nv_shrink_")
}

struct SfpProvenance {
    known_obj_bufs: HashSet<String>,
    known_native_vecs: HashSet<String>,
    known_slots: HashSet<String>,
    single_use_slots: HashSet<String>,
    declared_in_fn: HashSet<String>,
    mutated_slots: HashSet<String>,
    captured: HashSet<String>,
}

#[derive(Clone, Default)]
struct SfpFlowState {
    init: HashSet<String>,
    flow_slots: HashSet<String>,
    flow_obj_bufs: HashSet<String>,
    slice_len_of: HashMap<String, String>,
    slice_alias_of: HashMap<String, String>,
    seen_len_slices: HashSet<String>,
    nonzero_len_slices: HashSet<String>,
}

impl SfpFlowState {
    fn is_slot(&self, name: &str, ctx: &SfpProvenance) -> bool {
        (name == "$es_esl" && !ctx.declared_in_fn.contains(name))
            || (ctx.known_slots.contains(name) && self.init.contains(name))
            || self.flow_slots.contains(name)
    }

    fn is_obj_buf(&self, name: &str, ctx: &SfpProvenance) -> bool {
        (name == "$es_ebuf" && !ctx.declared_in_fn.contains(name))
            || (ctx.known_obj_bufs.contains(name) && self.init.contains(name))
            || self.flow_obj_bufs.contains(name)
    }

    fn invalidate(&mut self, name: &str) {
        self.flow_slots.remove(name);
        self.flow_obj_bufs.remove(name);
        self.seen_len_slices.remove(name);
        self.nonzero_len_slices.remove(name);
        self.slice_len_of.remove(name);
        self.slice_len_of.retain(|_, slice| slice != name);
        self.slice_alias_of.remove(name);
        self.slice_alias_of.retain(|_, root| root != name);
    }

    fn invalidate_many(&mut self, names: &HashSet<String>) {
        for name in names {
            self.invalidate(name);
        }
    }

    fn record_assign(&mut self, name: &str, rhs: &Expr, ctx: &SfpProvenance) {
        let can_track = !ctx.captured.contains(name) && !ctx.mutated_slots.contains(name);
        let rhs_is_slot = can_track && is_proven_slot_expr_flow(rhs, ctx, self);
        let rhs_is_buf =
            !ctx.captured.contains(name) && is_proven_obj_buf_expr_flow(rhs, ctx, self);
        let rhs_len_slice = match rhs {
            Expr::Member(obj, prop) if prop == rcgjs_object::ptr::LEN => match obj.as_ref() {
                Expr::Ident(s) if s != name && !ctx.captured.contains(s) => Some(s.clone()),
                _ => None,
            },
            _ => None,
        };
        let rhs_alias = match rhs {
            Expr::Ident(src) if src != name && can_track && !ctx.captured.contains(src) => {
                let root = self
                    .slice_alias_of
                    .get(src)
                    .cloned()
                    .unwrap_or_else(|| src.clone());
                let seen_len = self.seen_len_slices.contains(src);
                let nonzero = self.nonzero_len_slices.contains(src);
                Some((root, seen_len, nonzero))
            }
            _ => None,
        };

        self.invalidate(name);
        self.init.insert(name.to_owned());
        if rhs_is_slot {
            self.flow_slots.insert(name.to_owned());
        }
        if rhs_is_buf {
            self.flow_obj_bufs.insert(name.to_owned());
        }
        if let Some(slice) = rhs_len_slice {
            self.seen_len_slices.insert(slice.clone());
            self.slice_len_of.insert(name.to_owned(), slice);
        }
        if let Some((root, seen_len, nonzero)) = rhs_alias {
            if seen_len {
                self.seen_len_slices.insert(name.to_owned());
            }
            if nonzero {
                self.nonzero_len_slices.insert(name.to_owned());
            }
            self.slice_alias_of.insert(name.to_owned(), root);
        }
    }

    fn intersect(a: &Self, b: &Self) -> Self {
        let slice_len_of = a
            .slice_len_of
            .iter()
            .filter(|(k, v)| b.slice_len_of.get(*k) == Some(*v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let slice_alias_of = a
            .slice_alias_of
            .iter()
            .filter(|(k, v)| b.slice_alias_of.get(*k) == Some(*v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            init: a.init.intersection(&b.init).cloned().collect(),
            flow_slots: a.flow_slots.intersection(&b.flow_slots).cloned().collect(),
            flow_obj_bufs: a
                .flow_obj_bufs
                .intersection(&b.flow_obj_bufs)
                .cloned()
                .collect(),
            slice_len_of,
            slice_alias_of,
            seen_len_slices: a
                .seen_len_slices
                .intersection(&b.seen_len_slices)
                .cloned()
                .collect(),
            nonzero_len_slices: a
                .nonzero_len_slices
                .intersection(&b.nonzero_len_slices)
                .cloned()
                .collect(),
        }
    }
}

fn match_sfp_two_args(expr: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if args.len() == 2 && rt_member(callee) == Some("sfp") {
        Some((&args[0], &args[1]))
    } else {
        None
    }
}

/// Matches a plain slot object literal `{ $b: b, $o: o }` (in exact `$b, $o` order), or
/// `{ $b: b, $o: o, $l: l }` when `allow_drop_len` is true and `l` is droppable (or when only
/// checking provenance with `!allow_drop_len`).
fn match_slot_literal(expr: &Expr, require_droppable_len: bool) -> Option<(&Expr, &Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    match entries.as_slice() {
        [(k0, b), (k1, o)] if k0 == rcgjs_object::ptr::BUF && k1 == rcgjs_object::ptr::OFF => {
            Some((b, o))
        }
        [(k0, b), (k1, o), (k2, l)]
            if k0 == rcgjs_object::ptr::BUF
                && k1 == rcgjs_object::ptr::OFF
                && k2 == rcgjs_object::ptr::LEN
                && (!require_droppable_len || jsast::is_droppable(l)) =>
        {
            Some((b, o))
        }
        _ => None,
    }
}

fn is_proven_obj_buf_expr(
    expr: &Expr,
    known_obj_bufs: &HashSet<String>,
    known_slots: &HashSet<String>,
    known_native_vecs: &HashSet<String>,
    init: Option<&HashSet<String>>,
) -> bool {
    let init_ok = |name: &str| init.is_none_or(|set| set.contains(name));
    match expr {
        Expr::Array(..) | Expr::Object(..) | Expr::New(..) => true,
        Expr::Call(callee, _) => rt_member(callee).is_some_and(is_proven_obj_buf_rt_helper),
        Expr::Ident(name) => name == "$es_ebuf" || (known_obj_bufs.contains(name) && init_ok(name)),
        Expr::Member(obj, prop) if prop == rcgjs_object::ptr::BUF => {
            is_proven_slot_expr(obj, known_obj_bufs, known_slots, known_native_vecs, init)
        }
        Expr::Member(obj, prop) if prop == "buf" => {
            matches!(obj.as_ref(), Expr::Ident(name) if known_native_vecs.contains(name) && init_ok(name))
        }
        Expr::Cond(_, t, e) => {
            is_proven_obj_buf_expr(t, known_obj_bufs, known_slots, known_native_vecs, init)
                && is_proven_obj_buf_expr(e, known_obj_bufs, known_slots, known_native_vecs, init)
        }
        _ => false,
    }
}

fn is_proven_slot_expr(
    expr: &Expr,
    known_obj_bufs: &HashSet<String>,
    known_slots: &HashSet<String>,
    known_native_vecs: &HashSet<String>,
    init: Option<&HashSet<String>>,
) -> bool {
    let init_ok = |name: &str| init.is_none_or(|set| set.contains(name));
    if let Some((b, _)) = match_slot_literal(expr, false) {
        return is_proven_obj_buf_expr(b, known_obj_bufs, known_slots, known_native_vecs, init);
    }
    match expr {
        Expr::Ident(name) => name == "$es_esl" || (known_slots.contains(name) && init_ok(name)),
        Expr::Call(callee, args) => {
            if let Some(m) = rt_member(callee) {
                if is_proven_slot_rt_helper(m) {
                    return true;
                }
                if (m == "sfp" && args.len() == 2) || (m == "byte_slice_ref" && !args.is_empty()) {
                    return is_proven_slot_expr(
                        &args[0],
                        known_obj_bufs,
                        known_slots,
                        known_native_vecs,
                        init,
                    );
                }
            }
            false
        }
        Expr::Cond(_, t, e) => {
            is_proven_slot_expr(t, known_obj_bufs, known_slots, known_native_vecs, init)
                && is_proven_slot_expr(e, known_obj_bufs, known_slots, known_native_vecs, init)
        }
        _ => false,
    }
}

fn is_proven_obj_buf_expr_flow(expr: &Expr, ctx: &SfpProvenance, state: &SfpFlowState) -> bool {
    match expr {
        Expr::Array(..) | Expr::Object(..) | Expr::New(..) => true,
        Expr::Call(callee, _) => rt_member(callee).is_some_and(is_proven_obj_buf_rt_helper),
        Expr::Ident(name) => {
            (name == "$es_ebuf" && !ctx.declared_in_fn.contains(name))
                || state.is_obj_buf(name, ctx)
        }
        Expr::Member(obj, prop) if prop == rcgjs_object::ptr::BUF => {
            is_proven_slot_expr_flow(obj, ctx, state)
        }
        Expr::Member(obj, prop) if prop == "buf" => {
            matches!(obj.as_ref(), Expr::Ident(name) if ctx.known_native_vecs.contains(name) && state.init.contains(name))
        }
        Expr::Cond(_, t, e) => {
            is_proven_obj_buf_expr_flow(t, ctx, state) && is_proven_obj_buf_expr_flow(e, ctx, state)
        }
        _ => false,
    }
}

fn is_proven_slot_expr_flow(expr: &Expr, ctx: &SfpProvenance, state: &SfpFlowState) -> bool {
    if let Some((b, _)) = match_slot_literal(expr, false) {
        return is_proven_obj_buf_expr_flow(b, ctx, state);
    }
    match expr {
        Expr::Ident(name) => {
            (name == "$es_esl" && !ctx.declared_in_fn.contains(name)) || state.is_slot(name, ctx)
        }
        Expr::Call(callee, args) => {
            if let Some(m) = rt_member(callee) {
                if is_proven_slot_rt_helper(m) {
                    return true;
                }
                if (m == "sfp" && args.len() == 2) || (m == "byte_slice_ref" && !args.is_empty()) {
                    return is_proven_slot_expr_flow(&args[0], ctx, state);
                }
            }
            false
        }
        Expr::Cond(_, t, e) => {
            is_proven_slot_expr_flow(t, ctx, state) && is_proven_slot_expr_flow(e, ctx, state)
        }
        _ => false,
    }
}

fn is_proven_native_vec_expr(
    expr: &Expr,
    known_obj_bufs: &HashSet<String>,
    known_slots: &HashSet<String>,
    known_native_vecs: &HashSet<String>,
) -> bool {
    match expr {
        Expr::Call(callee, _) => rt_member(callee).is_some_and(is_proven_native_vec_rt_helper),
        Expr::Object(entries) => match entries.as_slice() {
            [(k0, b), (k1, _)] if k0 == "buf" && k1 == "len" => {
                is_proven_obj_buf_expr(b, known_obj_bufs, known_slots, known_native_vecs, None)
            }
            _ => false,
        },
        Expr::Ident(name) => known_native_vecs.contains(name),
        Expr::Cond(_, t, e) => {
            is_proven_native_vec_expr(t, known_obj_bufs, known_slots, known_native_vecs)
                && is_proven_native_vec_expr(e, known_obj_bufs, known_slots, known_native_vecs)
        }
        _ => false,
    }
}

/// Scans for slot property mutations (`t.$b = ...`, `t.$o = ...`, `t[...] = ...`) and any
/// non-`nv_*` escape or property mutation of candidate native-vec locals.
fn scan_sfp_mutations_and_vec_escapes(body: &[Stmt]) -> (HashSet<String>, HashSet<String>) {
    struct Scanner {
        mutated_slots: HashSet<String>,
        escaped_vecs: HashSet<String>,
    }
    impl Visit for Scanner {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => {}
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    match lhs.as_ref() {
                        Expr::Member(obj, prop) => {
                            if let Expr::Ident(name) = obj.as_ref() {
                                if prop == rcgjs_object::ptr::BUF || prop == rcgjs_object::ptr::OFF
                                {
                                    self.mutated_slots.insert(name.clone());
                                }
                                if prop == "buf" {
                                    self.escaped_vecs.insert(name.clone());
                                }
                            }
                            self.visit_expr(lhs);
                        }
                        Expr::Index(obj, idx) => {
                            if let Expr::Ident(name) = obj.as_ref() {
                                self.mutated_slots.insert(name.clone());
                                self.escaped_vecs.insert(name.clone());
                            }
                            self.visit_expr(obj);
                            self.visit_expr(idx);
                        }
                        Expr::Ident(_) => {
                            // Direct rebinding of the local is handled by the write collector.
                        }
                        other => self.visit_expr(other),
                    }
                    self.visit_expr(rhs);
                }
                Expr::Member(obj, prop) if prop == "buf" || prop == "len" => {
                    if !matches!(obj.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(obj);
                    }
                }
                Expr::Call(callee, args) => {
                    self.visit_expr(callee);
                    let safe_first_arg = rt_member(callee).is_some_and(is_safe_native_vec_mutator);
                    for (idx, arg) in args.iter().enumerate() {
                        if idx == 0 && safe_first_arg && matches!(arg, Expr::Ident(_)) {
                            continue;
                        }
                        self.visit_expr(arg);
                    }
                }
                Expr::Ident(name) => {
                    // Any remaining direct reference to a local escapes it as a native vec
                    // (since `v.buf`, `v.len`, `v = ...`, and `nv_grow_*(v, ...)` were handled above).
                    self.escaped_vecs.insert(name.clone());
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    let mut s = Scanner {
        mutated_slots: HashSet::new(),
        escaped_vecs: HashSet::new(),
    };
    s.visit_stmts(body);
    (s.mutated_slots, s.escaped_vecs)
}

/// Matches `cond ? p : { $b: p.$b, $o: off }` (or symmetric) where `p` is a definitely-initialized
/// proven slot local and `cond`/`off` have no side effects.
fn match_cond_offset_slot(
    expr: &Expr,
    ctx: &SfpProvenance,
    state: &SfpFlowState,
) -> Option<(String, Expr)> {
    let Expr::Cond(cond, t_br, e_br) = expr else {
        return None;
    };
    if expr_has_side_effect(cond) {
        return None;
    }
    let match_pair = |ident_arm: &Expr, obj_arm: &Expr| -> Option<(String, Expr)> {
        let Expr::Ident(p) = ident_arm else {
            return None;
        };
        if !state.is_slot(p, ctx) {
            return None;
        }
        let (b, o) = match_slot_literal(obj_arm, true)?;
        let Expr::Member(b_obj, b_prop) = b else {
            return None;
        };
        if b_prop != rcgjs_object::ptr::BUF
            || !matches!(b_obj.as_ref(), Expr::Ident(bp) if bp == p)
            || expr_has_side_effect(o)
        {
            return None;
        }
        Some((p.clone(), o.clone()))
    };
    if let Some((p, off)) = match_pair(t_br, e_br) {
        let off_expr = jsast::cond(
            (**cond).clone(),
            jsast::member(jsast::id(p.clone()), rcgjs_object::ptr::OFF),
            off,
        );
        return Some((p, off_expr));
    }
    if let Some((p, off)) = match_pair(e_br, t_br) {
        let off_expr = jsast::cond(
            (**cond).clone(),
            off,
            jsast::member(jsast::id(p.clone()), rcgjs_object::ptr::OFF),
        );
        return Some((p, off_expr));
    }
    None
}

fn try_inline_sfp_call(expr: &Expr, ctx: &SfpProvenance, state: &SfpFlowState) -> Option<Expr> {
    let (arg0, len) = match_sfp_two_args(expr)?;
    // 1. Direct `{ $b: b, $o: o }` literal where `b` is provably a non-null JS object.
    if let Some((b, o)) = match_slot_literal(arg0, true) {
        if is_proven_obj_buf_expr_flow(b, ctx, state) {
            return Some(jsast::object_of(vec![
                (rcgjs_object::ptr::BUF, b.clone()),
                (rcgjs_object::ptr::OFF, o.clone()),
                (rcgjs_object::ptr::LEN, len.clone()),
            ]));
        }
    }
    // 2. Conditional offset `cond ? p : { $b: p.$b, $o: off }` over a known slot `p`.
    if let Some((p, off_expr)) = match_cond_offset_slot(arg0, ctx, state) {
        return Some(jsast::object_of(vec![
            (
                rcgjs_object::ptr::BUF,
                jsast::member(jsast::id(p), rcgjs_object::ptr::BUF),
            ),
            (rcgjs_object::ptr::OFF, off_expr),
            (rcgjs_object::ptr::LEN, len.clone()),
        ]));
    }
    // 3. Proven definitely-initialized slot local `t` with side-effect-free length expression.
    if let Expr::Ident(t_name) = arg0 {
        if state.is_slot(t_name, ctx) && !expr_has_side_effect(len) {
            return Some(jsast::object_of(vec![
                (
                    rcgjs_object::ptr::BUF,
                    jsast::member(jsast::id(t_name.clone()), rcgjs_object::ptr::BUF),
                ),
                (
                    rcgjs_object::ptr::OFF,
                    jsast::member(jsast::id(t_name.clone()), rcgjs_object::ptr::OFF),
                ),
                (rcgjs_object::ptr::LEN, len.clone()),
            ]));
        }
    }
    None
}

struct SfpExprRewriter<'a> {
    ctx: &'a SfpProvenance,
    state: &'a mut SfpFlowState,
}

impl VisitMut for SfpExprRewriter<'_> {
    fn visit_stmt_mut(&mut self, _stmt: &mut Stmt) {}

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Arrow(..)) {
            return;
        }
        if let Expr::Seq(items) = expr {
            for item in items.iter_mut() {
                self.visit_expr_mut(item);
                match item {
                    Expr::Assign(lhs, rhs) => {
                        if let Expr::Ident(name) = lhs.as_ref() {
                            self.state.record_assign(name, rhs, self.ctx);
                        }
                    }
                    Expr::CompoundAssign(_, lhs, _) => {
                        if let Expr::Ident(name) = lhs.as_ref() {
                            self.state.invalidate(name);
                        }
                    }
                    _ => {}
                }
            }
            return;
        }
        jsast::walk_expr_mut(self, expr);
        if let Some(replacement) = try_inline_sfp_call(expr, self.ctx, self.state) {
            *expr = replacement;
        }
        match expr {
            Expr::Assign(lhs, rhs) => {
                if let Expr::Ident(name) = lhs.as_ref() {
                    self.state.record_assign(name, rhs, self.ctx);
                }
            }
            Expr::CompoundAssign(_, lhs, _) => {
                if let Expr::Ident(name) = lhs.as_ref() {
                    self.state.invalidate(name);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_expr_with_sfp(expr: &mut Expr, ctx: &SfpProvenance, state: &SfpFlowState) {
    let mut local_state = state.clone();
    let mut rw = SfpExprRewriter {
        ctx,
        state: &mut local_state,
    };
    rw.visit_expr_mut(expr);
}

fn is_non_throwing_pure_expr(expr: &Expr, ctx: &SfpProvenance, state: &SfpFlowState) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null => true,
        Expr::Ident(name) => ctx.declared_in_fn.contains(name),
        Expr::Member(obj, prop) => match obj.as_ref() {
            Expr::Ident(name)
                if (prop == rcgjs_object::ptr::BUF
                    || prop == rcgjs_object::ptr::OFF
                    || prop == rcgjs_object::ptr::LEN)
                    && state.is_slot(name, ctx) =>
            {
                true
            }
            Expr::Ident(name)
                if (prop == "buf" || prop == "len")
                    && ctx.known_native_vecs.contains(name)
                    && state.init.contains(name) =>
            {
                true
            }
            _ => false,
        },
        Expr::Unary(UnOp::Neg | UnOp::BitNot | UnOp::Not, inner) => {
            is_non_throwing_pure_expr(inner, ctx, state)
        }
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr
            | BinOp::StrictEq
            | BinOp::StrictNe,
            l,
            r,
        ) => is_non_throwing_pure_expr(l, ctx, state) && is_non_throwing_pure_expr(r, ctx, state),
        Expr::Cond(c, t, e) => {
            is_non_throwing_pure_expr(c, ctx, state)
                && is_non_throwing_pure_expr(t, ctx, state)
                && is_non_throwing_pure_expr(e, ctx, state)
        }
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| is_non_throwing_pure_expr(v, ctx, state)),
        Expr::Array(items) => items
            .iter()
            .all(|item| is_non_throwing_pure_expr(item, ctx, state)),
        _ => false,
    }
}

/// Resolves an expression standing for a slice length (`aZ` where `aZ = bE.$l`, or direct `bE.$l`)
/// to its underlying slice local name.
fn resolve_slice_len_expr(expr: &Expr, state: &SfpFlowState) -> Option<String> {
    match expr {
        Expr::Ident(name) => state.slice_len_of.get(name).cloned(),
        Expr::Member(obj, prop) if prop == rcgjs_object::ptr::LEN => match obj.as_ref() {
            Expr::Ident(name) => Some(name.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Collects slice locals whose `.$l` is proven `>= 1` when `cond` evaluates to `expected`.
fn collect_nonzero_len_slices_from_cond(
    cond: &Expr,
    expected: bool,
    state: &SfpFlowState,
    out: &mut HashSet<String>,
) {
    match cond {
        Expr::Unary(UnOp::Not, inner) => {
            collect_nonzero_len_slices_from_cond(inner, !expected, state, out);
        }
        Expr::Binary(BinOp::And, l, r) if expected => {
            collect_nonzero_len_slices_from_cond(l, true, state, out);
            collect_nonzero_len_slices_from_cond(r, true, state, out);
        }
        Expr::Binary(BinOp::Or, l, r) if !expected => {
            collect_nonzero_len_slices_from_cond(l, false, state, out);
            collect_nonzero_len_slices_from_cond(r, false, state, out);
        }
        Expr::Binary(op, l, r) => {
            let mut record_if = |slice_expr: &Expr, c_expr: &Expr, ge_one_needed: bool| {
                if let (Some(slice), Some(c)) =
                    (resolve_slice_len_expr(slice_expr, state), exact_u32(c_expr))
                {
                    if !ge_one_needed || c >= 1 {
                        out.insert(slice);
                    }
                }
            };
            match (op, expected) {
                (BinOp::Le, true) | (BinOp::Gt, false) => record_if(r, l, true),
                (BinOp::Ge, true) | (BinOp::Lt, false) => record_if(l, r, true),
                (BinOp::Lt, true) | (BinOp::Ge, false) => record_if(r, l, false),
                (BinOp::Gt, true) | (BinOp::Le, false) => record_if(l, r, false),
                (BinOp::StrictNe | BinOp::Ne, true) | (BinOp::StrictEq | BinOp::Eq, false) => {
                    if is_zero_num(l) {
                        if let Some(s) = resolve_slice_len_expr(r, state) {
                            out.insert(s);
                        }
                    } else if is_zero_num(r) {
                        if let Some(s) = resolve_slice_len_expr(l, state) {
                            out.insert(s);
                        }
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}

/// Checks whether `expr` unconditionally evaluates `v.$b[...]` for any `v` in `targets`.
fn expr_uncond_indexes_slice_buf(expr: &Expr, targets: &HashSet<String>) -> bool {
    match expr {
        Expr::Index(arr, idx) => {
            let hit = matches!(
                arr.as_ref(),
                Expr::Member(obj, prop)
                    if prop == rcgjs_object::ptr::BUF
                        && matches!(obj.as_ref(), Expr::Ident(id) if targets.contains(id))
            );
            hit || expr_uncond_indexes_slice_buf(arr, targets)
                || expr_uncond_indexes_slice_buf(idx, targets)
        }
        Expr::Member(obj, _) | Expr::Unary(_, obj) => expr_uncond_indexes_slice_buf(obj, targets),
        Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
            expr_uncond_indexes_slice_buf(l, targets) || expr_uncond_indexes_slice_buf(r, targets)
        }
        Expr::Binary(BinOp::And | BinOp::Or, l, _) => expr_uncond_indexes_slice_buf(l, targets),
        Expr::Binary(_, l, r) => {
            expr_uncond_indexes_slice_buf(l, targets) || expr_uncond_indexes_slice_buf(r, targets)
        }
        Expr::Cond(c, _, _) => expr_uncond_indexes_slice_buf(c, targets),
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            expr_uncond_indexes_slice_buf(callee, targets)
                || args
                    .iter()
                    .any(|a| expr_uncond_indexes_slice_buf(a, targets))
        }
        Expr::Object(entries) => entries
            .iter()
            .any(|(_, v)| expr_uncond_indexes_slice_buf(v, targets)),
        Expr::Array(items) | Expr::Seq(items) => items
            .iter()
            .any(|it| expr_uncond_indexes_slice_buf(it, targets)),
        _ => false,
    }
}

/// Records dominating `v.$b[...]` element accesses on `v` whose `v.$l` was already read, proving
/// `v` is an object-backed slice slot on the dominating path.
fn record_dominating_slice_buf_indexes(expr: &Expr, ctx: &SfpProvenance, state: &mut SfpFlowState) {
    struct IndexScanner<'a> {
        ctx: &'a SfpProvenance,
        state: &'a mut SfpFlowState,
    }
    impl IndexScanner<'_> {
        fn scan(&mut self, expr: &Expr) {
            match expr {
                Expr::Index(arr, idx) => {
                    if let Expr::Member(obj, prop) = arr.as_ref() {
                        if prop == rcgjs_object::ptr::BUF {
                            if let Expr::Ident(id) = obj.as_ref() {
                                if self.state.seen_len_slices.contains(id)
                                    && !self.ctx.captured.contains(id)
                                    && !self.ctx.mutated_slots.contains(id)
                                {
                                    self.state.flow_slots.insert(id.clone());
                                }
                            }
                        }
                    }
                    self.scan(arr);
                    self.scan(idx);
                }
                Expr::Member(obj, prop) if prop == rcgjs_object::ptr::LEN => {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if !self.ctx.captured.contains(id) && !self.ctx.mutated_slots.contains(id) {
                            self.state.seen_len_slices.insert(id.clone());
                        }
                    }
                    self.scan(obj);
                }
                Expr::Member(obj, _) | Expr::Unary(_, obj) => self.scan(obj),
                Expr::Assign(l, r) | Expr::CompoundAssign(_, l, r) => {
                    self.scan(l);
                    self.scan(r);
                }
                Expr::Binary(BinOp::And | BinOp::Or, l, _) => self.scan(l),
                Expr::Binary(_, l, r) => {
                    self.scan(l);
                    self.scan(r);
                }
                Expr::Cond(c, _, _) => self.scan(c),
                Expr::Call(callee, args) | Expr::New(callee, args) => {
                    self.scan(callee);
                    for a in args {
                        self.scan(a);
                    }
                }
                Expr::Object(entries) => {
                    for (_, v) in entries {
                        self.scan(v);
                    }
                }
                Expr::Array(items) | Expr::Seq(items) => {
                    for it in items {
                        self.scan(it);
                    }
                }
                _ => {}
            }
        }
    }
    IndexScanner { ctx, state }.scan(expr);
}

fn stmts_definitely_throw(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Throw(_) => return true,
            Stmt::Return(_) | Stmt::Break(_) | Stmt::Continue(_) => return false,
            Stmt::If(_, then_b, Some(else_b)) => {
                if stmts_definitely_throw(then_b) && stmts_definitely_throw(else_b) {
                    return true;
                }
            }
            Stmt::Block(inner) => {
                if stmts_definitely_throw(inner) {
                    return true;
                }
            }
            Stmt::Labeled(_, inner) => {
                if stmts_definitely_throw(std::slice::from_ref(inner.as_ref())) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Checks whether a slice `candidate` (already proven to have `.$l >= 1` on this path) or a slice
/// derived from it via `__rt.sfp` / local alias is unconditionally indexed (`v.$b[...]`) in
/// `stmts` before being overwritten. Because `slice_from_parts` already resolved any live address
/// or dangling alignment into an object `$b` when `candidate` was formed with `len >= 1`, indexing
/// `v.$b[...]` certifies `candidate` holds a non-null JS object `$b`.
fn block_indexes_nonzero_slice_buf(stmts: &[Stmt], candidate: &str, state: &SfpFlowState) -> bool {
    let mut derived: HashSet<String> = HashSet::from([candidate.to_owned()]);
    if let Some(root) = state.slice_alias_of.get(candidate) {
        derived.insert(root.clone());
    }
    for stmt in stmts {
        if derived.is_empty() {
            return false;
        }
        match stmt {
            Stmt::Loc(_) | Stmt::Comment(_) => {}
            Stmt::ExprStmt(expr) => {
                if expr_uncond_indexes_slice_buf(expr, &derived) {
                    return true;
                }
                if let Expr::Assign(lhs, rhs) = expr {
                    if let Expr::Ident(name) = lhs.as_ref() {
                        update_derived_slice_set(&mut derived, name, rhs);
                    }
                }
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                if expr_uncond_indexes_slice_buf(rhs, &derived) {
                    return true;
                }
                update_derived_slice_set(&mut derived, name, rhs);
            }
            Stmt::If(cond, then_b, None) if stmts_definitely_throw(then_b) => {
                // Bounds-check guard `if (!(0 < J)) throw ...;` — throws on the taken branch, so
                // any normal return must fall through to subsequent `v.$b[...]` indexing.
                if expr_uncond_indexes_slice_buf(cond, &derived) {
                    return true;
                }
            }
            Stmt::If(cond, then_b, Some(else_b)) => {
                if expr_uncond_indexes_slice_buf(cond, &derived) {
                    return true;
                }
                let then_exits = stmts_definitely_exit(then_b);
                let else_exits = stmts_definitely_exit(else_b);
                let then_idx = block_indexes_derived_set(then_b, derived.clone());
                let else_idx = block_indexes_derived_set(else_b, derived.clone());
                if (then_idx && else_idx) || (then_exits && else_idx) || (else_exits && then_idx) {
                    return true;
                }
                return false;
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                return expr_uncond_indexes_slice_buf(expr, &derived);
            }
            _ => return false,
        }
    }
    false
}

fn block_indexes_derived_set(stmts: &[Stmt], mut derived: HashSet<String>) -> bool {
    for stmt in stmts {
        if derived.is_empty() {
            return false;
        }
        match stmt {
            Stmt::Loc(_) | Stmt::Comment(_) => {}
            Stmt::ExprStmt(expr) => {
                if expr_uncond_indexes_slice_buf(expr, &derived) {
                    return true;
                }
                if let Expr::Assign(lhs, rhs) = expr {
                    if let Expr::Ident(name) = lhs.as_ref() {
                        update_derived_slice_set(&mut derived, name, rhs);
                    }
                }
            }
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                if expr_uncond_indexes_slice_buf(rhs, &derived) {
                    return true;
                }
                update_derived_slice_set(&mut derived, name, rhs);
            }
            Stmt::If(cond, then_b, None) if stmts_definitely_exit(then_b) => {
                if expr_uncond_indexes_slice_buf(cond, &derived) {
                    return true;
                }
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                return expr_uncond_indexes_slice_buf(expr, &derived);
            }
            _ => return false,
        }
    }
    false
}

fn update_derived_slice_set(derived: &mut HashSet<String>, lhs: &str, rhs: &Expr) {
    let slot_lit_derives = |lit: &Expr| {
        match_slot_literal(lit, true).is_some_and(|(b, _)| {
            matches!(
                b,
                Expr::Member(obj, prop)
                    if prop == rcgjs_object::ptr::BUF
                        && matches!(obj.as_ref(), Expr::Ident(src) if derived.contains(src))
            )
        })
    };
    let derives_from = match rhs {
        Expr::Ident(src) => derived.contains(src),
        other => {
            slot_lit_derives(other)
                || match_sfp_two_args(other).is_some_and(|(a0, _)| match a0 {
                    Expr::Ident(src) => derived.contains(src),
                    lit => slot_lit_derives(lit),
                })
        }
    };
    if derives_from {
        derived.insert(lhs.to_owned());
    } else {
        derived.remove(lhs);
    }
}

/// Promotes nonzero-length slice locals referenced by `__rt.sfp` calls in `stmts[idx]` to
/// `state.flow_slots` when `stmts[idx..]` unconditionally indexes their `$b[...]` buffer.
fn promote_indexed_nonzero_slices_at(
    stmts: &[Stmt],
    idx: usize,
    ctx: &SfpProvenance,
    state: &mut SfpFlowState,
) {
    if state.nonzero_len_slices.is_empty() {
        return;
    }
    let mut candidates: Vec<String> = Vec::new();
    struct SfpArgCollector<'a> {
        state: &'a SfpFlowState,
        out: &'a mut Vec<String>,
    }
    impl Visit for SfpArgCollector<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt, Stmt::FunctionDecl { .. }) {
                return;
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some((arg0, _)) = match_sfp_two_args(expr) {
                match arg0 {
                    Expr::Ident(id) if self.state.nonzero_len_slices.contains(id) => {
                        self.out.push(id.clone());
                    }
                    lit => {
                        if let Some((Expr::Member(obj, prop), _)) = match_slot_literal(lit, true) {
                            if prop == rcgjs_object::ptr::BUF {
                                if let Expr::Ident(id) = obj.as_ref() {
                                    if self.state.nonzero_len_slices.contains(id) {
                                        self.out.push(id.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    SfpArgCollector {
        state,
        out: &mut candidates,
    }
    .visit_stmt(&stmts[idx]);
    if let Some((t_name, rhs)) = match_single_local_def(&stmts[idx]) {
        if ctx.single_use_slots.contains(t_name) {
            if let Some((Expr::Member(obj, prop), _)) = match_slot_literal(rhs, true) {
                if prop == rcgjs_object::ptr::BUF {
                    if let Expr::Ident(id) = obj.as_ref() {
                        if state.nonzero_len_slices.contains(id) {
                            candidates.push(id.clone());
                        }
                    }
                }
            }
        }
    }

    for name in candidates {
        if state.is_slot(&name, ctx)
            || ctx.captured.contains(&name)
            || ctx.mutated_slots.contains(&name)
        {
            continue;
        }
        if block_indexes_nonzero_slice_buf(&stmts[idx..], &name, state) {
            state.flow_slots.insert(name.clone());
            if let Some(root) = state.slice_alias_of.get(&name).cloned() {
                if !ctx.captured.contains(&root) && !ctx.mutated_slots.contains(&root) {
                    state.flow_slots.insert(root);
                }
            }
        }
    }
}

fn match_single_local_def(stmt: &Stmt) -> Option<(&str, &Expr)> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => match lhs.as_ref() {
            Expr::Ident(name) => Some((name.as_str(), rhs.as_ref())),
            _ => None,
        },
        Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => Some((name.as_str(), rhs)),
        _ => None,
    }
}

fn match_sfp_use_stmt_mut(stmt: &mut Stmt) -> Option<&mut Expr> {
    match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
            Some(rhs.as_mut())
        }
        Stmt::Let(_, Some(rhs)) | Stmt::Const(_, rhs) | Stmt::Return(Some(rhs)) => Some(rhs),
        _ => None,
    }
}

fn is_safe_intervening_for_sfp_fusion(stmt: &Stmt, slot_var: &str, rhs: &Expr) -> bool {
    if matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_)) {
        return true;
    }
    let Some((written, expr)) = match_single_local_def(stmt) else {
        return false;
    };
    written != slot_var
        && !expr_has_side_effect(expr)
        && !expr_mentions_ident(expr, slot_var)
        && !expr_mentions_ident(rhs, written)
}

enum FusedSlotDef {
    Direct(Expr, Expr),
    CondOffset(String, Expr),
}

fn try_fuse_single_use_slot_in_block(
    stmts: &mut Vec<Stmt>,
    idx: usize,
    ctx: &SfpProvenance,
    state: &SfpFlowState,
    eliminated: &mut HashSet<String>,
) -> bool {
    let Some((t_name, rhs)) = match_single_local_def(&stmts[idx]) else {
        return false;
    };
    if !ctx.single_use_slots.contains(t_name) {
        return false;
    }
    let fused = if let Some((b, o)) = match_slot_literal(rhs, true) {
        if !is_proven_obj_buf_expr_flow(b, ctx, state) {
            return false;
        }
        FusedSlotDef::Direct(b.clone(), o.clone())
    } else if let Some((p, off_expr)) = match_cond_offset_slot(rhs, ctx, state) {
        FusedSlotDef::CondOffset(p, off_expr)
    } else {
        return false;
    };
    let t_owned = t_name.to_owned();
    let rhs_clone = rhs.clone();
    let rhs_can_float = is_non_throwing_pure_expr(&rhs_clone, ctx, state);

    let mut target_idx = None;
    for (j, stmt) in stmts.iter().enumerate().skip(idx + 1) {
        let is_match = match stmt {
            Stmt::ExprStmt(Expr::Assign(lhs, call_rhs))
                if matches!(lhs.as_ref(), Expr::Ident(_)) =>
            {
                match_sfp_two_args(call_rhs).is_some_and(|(a0, len)| {
                    matches!(a0, Expr::Ident(id) if id == &t_owned)
                        && !expr_mentions_ident(len, &t_owned)
                })
            }
            Stmt::Let(dst, Some(call_rhs)) | Stmt::Const(dst, call_rhs) => {
                !expr_mentions_ident(&rhs_clone, dst)
                    && match_sfp_two_args(call_rhs).is_some_and(|(a0, len)| {
                        matches!(a0, Expr::Ident(id) if id == &t_owned)
                            && !expr_mentions_ident(len, &t_owned)
                    })
            }
            Stmt::Return(Some(call_rhs)) => {
                match_sfp_two_args(call_rhs).is_some_and(|(a0, len)| {
                    matches!(a0, Expr::Ident(id) if id == &t_owned)
                        && !expr_mentions_ident(len, &t_owned)
                })
            }
            _ => false,
        };
        if is_match {
            target_idx = Some(j);
            break;
        }
        if matches!(stmt, Stmt::Loc(_) | Stmt::Comment(_)) {
            continue;
        }
        if !rhs_can_float || !is_safe_intervening_for_sfp_fusion(stmt, &t_owned, &rhs_clone) {
            return false;
        }
    }
    let Some(j) = target_idx else {
        return false;
    };
    let Some(rhs_slot) = match_sfp_use_stmt_mut(&mut stmts[j]) else {
        return false;
    };
    let Some((_, len)) = match_sfp_two_args(rhs_slot) else {
        return false;
    };
    let len_cloned = len.clone();
    *rhs_slot = match fused {
        FusedSlotDef::Direct(b, o) => jsast::object_of(vec![
            (rcgjs_object::ptr::BUF, b),
            (rcgjs_object::ptr::OFF, o),
            (rcgjs_object::ptr::LEN, len_cloned),
        ]),
        FusedSlotDef::CondOffset(p, off_expr) => jsast::object_of(vec![
            (
                rcgjs_object::ptr::BUF,
                jsast::member(jsast::id(p), rcgjs_object::ptr::BUF),
            ),
            (rcgjs_object::ptr::OFF, off_expr),
            (rcgjs_object::ptr::LEN, len_cloned),
        ]),
    };
    stmts.remove(idx);
    eliminated.insert(t_owned);
    true
}

fn written_idents_of(stmts: &[Stmt]) -> HashSet<String> {
    let mut out = HashSet::new();
    let _ = collect_written_idents_stmts(stmts, &mut out);
    out
}

fn read_idents_of_stmt(stmt: &Stmt) -> HashSet<String> {
    let mut counts = HashMap::new();
    tally_ident_reads_stmt(stmt, &mut counts);
    counts.into_keys().collect()
}

fn rewrite_block_sfp(
    stmts: &mut Vec<Stmt>,
    ctx: &SfpProvenance,
    state: &mut SfpFlowState,
    eliminated: &mut HashSet<String>,
) {
    let mut i = 0;
    while i < stmts.len() {
        promote_indexed_nonzero_slices_at(stmts, i, ctx, state);
        if try_fuse_single_use_slot_in_block(stmts, i, ctx, state, eliminated) {
            continue;
        }
        match &mut stmts[i] {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Let(name, Some(rhs)) => {
                rewrite_expr_with_sfp(rhs, ctx, state);
                record_dominating_slice_buf_indexes(rhs, ctx, state);
                state.record_assign(name, rhs, ctx);
            }
            Stmt::Const(name, rhs) => {
                rewrite_expr_with_sfp(rhs, ctx, state);
                record_dominating_slice_buf_indexes(rhs, ctx, state);
                state.record_assign(name, rhs, ctx);
            }
            Stmt::Lets(decls) => {
                for (name, opt_rhs) in decls.iter_mut() {
                    if let Some(rhs) = opt_rhs {
                        rewrite_expr_with_sfp(rhs, ctx, state);
                        record_dominating_slice_buf_indexes(rhs, ctx, state);
                        state.record_assign(name, rhs, ctx);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Seq(items)) => {
                for item in items.iter_mut() {
                    rewrite_expr_with_sfp(item, ctx, state);
                    record_dominating_slice_buf_indexes(item, ctx, state);
                    if let Expr::Assign(lhs, rhs) = item {
                        if let Expr::Ident(name) = lhs.as_ref() {
                            state.record_assign(name, rhs, ctx);
                        }
                    } else if let Expr::CompoundAssign(_, lhs, _) = item {
                        if let Expr::Ident(name) = lhs.as_ref() {
                            state.invalidate(name);
                        }
                    }
                }
            }
            Stmt::ExprStmt(expr) => {
                rewrite_expr_with_sfp(expr, ctx, state);
                record_dominating_slice_buf_indexes(expr, ctx, state);
                if let Expr::Assign(lhs, rhs) = expr {
                    if let Expr::Ident(name) = lhs.as_ref() {
                        state.record_assign(name, rhs, ctx);
                    }
                } else if let Expr::CompoundAssign(_, lhs, _) = expr {
                    if let Expr::Ident(name) = lhs.as_ref() {
                        state.invalidate(name);
                    }
                }
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                rewrite_expr_with_sfp(expr, ctx, state);
                record_dominating_slice_buf_indexes(expr, ctx, state);
            }
            Stmt::If(cond, then_b, else_b) => {
                rewrite_expr_with_sfp(cond, ctx, state);
                record_dominating_slice_buf_indexes(cond, ctx, state);
                let mut then_state = state.clone();
                collect_nonzero_len_slices_from_cond(
                    cond,
                    true,
                    state,
                    &mut then_state.nonzero_len_slices,
                );
                let mut else_state = state.clone();
                collect_nonzero_len_slices_from_cond(
                    cond,
                    false,
                    state,
                    &mut else_state.nonzero_len_slices,
                );
                rewrite_block_sfp(then_b, ctx, &mut then_state, eliminated);
                if let Some(eb) = else_b {
                    rewrite_block_sfp(eb, ctx, &mut else_state, eliminated);
                    if stmts_definitely_exit(then_b) {
                        *state = else_state;
                    } else if stmts_definitely_exit(eb) {
                        *state = then_state;
                    } else {
                        *state = SfpFlowState::intersect(&then_state, &else_state);
                    }
                } else if stmts_definitely_exit(then_b) {
                    *state = else_state;
                } else {
                    *state = SfpFlowState::intersect(&then_state, &else_state);
                }
            }
            Stmt::Block(inner) => {
                let mut block_state = state.clone();
                rewrite_block_sfp(inner, ctx, &mut block_state, eliminated);
                let written = written_idents_of(inner);
                state.invalidate_many(&written);
            }
            Stmt::Labeled(_, inner) => {
                let mut sub = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                let mut lbl_state = state.clone();
                rewrite_block_sfp(&mut sub, ctx, &mut lbl_state, eliminated);
                let written = written_idents_of(&sub);
                *inner.as_mut() = sub.pop().expect("single labeled stmt");
                state.invalidate_many(&written);
            }
            Stmt::LoopForever(_, body) => {
                let written = written_idents_of(body);
                state.invalidate_many(&written);
                let mut loop_state = state.clone();
                rewrite_block_sfp(body, ctx, &mut loop_state, eliminated);
                state.invalidate_many(&written);
            }
            Stmt::While(cond, body) => {
                let written = written_idents_of(body);
                state.invalidate_many(&written);
                rewrite_expr_with_sfp(cond, ctx, state);
                let mut loop_state = state.clone();
                collect_nonzero_len_slices_from_cond(
                    cond,
                    true,
                    state,
                    &mut loop_state.nonzero_len_slices,
                );
                rewrite_block_sfp(body, ctx, &mut loop_state, eliminated);
                state.invalidate_many(&written);
            }
            Stmt::Switch(disc, cases) => {
                rewrite_expr_with_sfp(disc, ctx, state);
                let mut written = HashSet::new();
                for case in cases.iter_mut() {
                    let _ = collect_written_idents_stmts(&case.body, &mut written);
                    let mut case_state = state.clone();
                    rewrite_block_sfp(&mut case.body, ctx, &mut case_state, eliminated);
                }
                state.invalidate_many(&written);
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut written = written_idents_of(body);
                let _ = collect_written_idents_stmts(handler, &mut written);
                let mut try_state = state.clone();
                rewrite_block_sfp(body, ctx, &mut try_state, eliminated);
                let mut catch_state = state.clone();
                catch_state.invalidate_many(&written);
                rewrite_block_sfp(handler, ctx, &mut catch_state, eliminated);
                state.invalidate_many(&written);
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_)
            | Stmt::Raw(_) => {}
        }
        i += 1;
    }
}

/// Inlines `__rt.sfp(arg, len)` -> `{ $b, $o, $l }` when `arg` is provably a non-null,
/// object-backed slot record (`{ $b: <object>, $o }` literal, conditional offset over a proven
/// slot, a definitely-initialized local assigned proven object-backed slots, or a nonzero-length
/// slice whose `$b[...]` buffer is indexed on the same path), and fuses single-use temporary slot
/// locals (`t = { $b, $o }`) directly into `{ $b, $o, $l }` so V8 can escape-analyze the slice
/// without call overhead.
///
/// Conservative on soundness: never rewrites when `$b` could be a numeric dangling pointer, raw
/// integer address, `null`, `undefined`, or an uninitialized conditional local.
fn inline_known_slot_sfp(body: &mut Vec<Stmt>, params: &[String], local_names: &HashSet<String>) {
    let has_sfp = any_local_expr_in_stmts(body, |expr| match_sfp_two_args(expr).is_some());
    if !has_sfp {
        return;
    }
    let param_set: HashSet<&str> = params.iter().map(String::as_str).collect();
    if local_names.contains("__rt") || param_set.contains("__rt") {
        return;
    }

    let unique_locals = collect_unique_declared_locals(body, params);
    let mut local_writes: HashMap<String, Vec<Expr>> = HashMap::new();
    let mut invalid_locals: HashSet<String> = HashSet::new();
    let scan_res = visit_local_writes_stmts(body, |name, kind, ctx| {
        if ctx.in_closure {
            invalid_locals.insert(name.to_owned());
            return;
        }
        match kind {
            LocalWrite::Assign(e) | LocalWrite::LetInit(e) | LocalWrite::ConstInit(e) => {
                local_writes
                    .entry(name.to_owned())
                    .or_default()
                    .push(e.clone());
            }
            LocalWrite::CompoundAssign | LocalWrite::CatchBinding | LocalWrite::FunctionDecl => {
                invalid_locals.insert(name.to_owned());
            }
            LocalWrite::LetUninit => {}
        }
    });
    if scan_res.has_raw {
        return;
    }

    let candidates: HashSet<String> = local_writes
        .keys()
        .filter(|name| {
            unique_locals.contains(*name)
                && local_names.contains(*name)
                && !param_set.contains(name.as_str())
                && !invalid_locals.contains(*name)
        })
        .cloned()
        .collect();
    let mut all_trackable: HashSet<String> = unique_locals.clone();
    all_trackable.extend(params.iter().cloned());
    let captured = collect_closure_captured(body, &all_trackable, ClosureShadowMode::Conservative);
    let (mutated_slots, escaped_vecs) = scan_sfp_mutations_and_vec_escapes(body);

    let mut known_obj_bufs: HashSet<String> = HashSet::new();
    let mut known_native_vecs: HashSet<String> = HashSet::new();
    let mut known_slots: HashSet<String> = HashSet::new();
    loop {
        let mut grew = false;
        for name in &candidates {
            if captured.contains(name) {
                continue;
            }
            let Some(writes) = local_writes.get(name) else {
                continue;
            };
            if writes.is_empty() {
                continue;
            }
            if !known_obj_bufs.contains(name)
                && writes.iter().all(|rhs| {
                    is_proven_obj_buf_expr(
                        rhs,
                        &known_obj_bufs,
                        &known_slots,
                        &known_native_vecs,
                        None,
                    )
                })
            {
                known_obj_bufs.insert(name.clone());
                grew = true;
            }
            if !known_native_vecs.contains(name)
                && !escaped_vecs.contains(name)
                && writes.iter().all(|rhs| {
                    is_proven_native_vec_expr(
                        rhs,
                        &known_obj_bufs,
                        &known_slots,
                        &known_native_vecs,
                    )
                })
            {
                known_native_vecs.insert(name.clone());
                grew = true;
            }
            if !known_slots.contains(name)
                && !mutated_slots.contains(name)
                && writes.iter().all(|rhs| {
                    is_proven_slot_expr(
                        rhs,
                        &known_obj_bufs,
                        &known_slots,
                        &known_native_vecs,
                        None,
                    )
                })
            {
                known_slots.insert(name.clone());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let rw = scan_local_rw_usage(body, Some(&unique_locals));
    let single_use_slots: HashSet<String> = if rw.has_raw {
        HashSet::new()
    } else {
        unique_locals
            .iter()
            .filter(|name| {
                !captured.contains(*name)
                    && !mutated_slots.contains(*name)
                    && rw.usage.get(name.as_str()).is_some_and(|u| {
                        u.writes == 1 && u.reads == 1 && !u.in_closure && !u.shadowed
                    })
            })
            .cloned()
            .collect()
    };

    let mut declared_in_fn: HashSet<String> = local_names.clone();
    declared_in_fn.extend(params.iter().cloned());
    let ctx = SfpProvenance {
        known_obj_bufs,
        known_native_vecs,
        known_slots,
        single_use_slots,
        declared_in_fn,
        mutated_slots,
        captured,
    };

    let mut state = SfpFlowState::default();
    state.init.extend(params.iter().cloned());
    let mut eliminated: HashSet<String> = HashSet::new();
    rewrite_block_sfp(body, &ctx, &mut state, &mut eliminated);

    if !eliminated.is_empty() {
        let remaining = tally_ident_mentions_in(body, &eliminated);
        let dead_decls: HashSet<String> = eliminated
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

// =============================================================================================
// Redundant shallow `Copy` struct clone elision (`pulldown-cmark` `Option<TreeIndex>`, etc.)
// =============================================================================================

struct ShallowCloneMatch {
    src: String,
    keys: Vec<String>,
    null_guarded: bool,
}

fn match_direct_shallow_clone(expr: &Expr) -> Option<(String, Vec<String>)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.is_empty() || entries.len() > 8 {
        return None;
    }
    let mut src_name: Option<&str> = None;
    let mut keys = Vec::with_capacity(entries.len());
    let mut seen = HashSet::with_capacity(entries.len());
    for (k, v) in entries {
        if k == "__proto__" || !seen.insert(k.as_str()) {
            return None;
        }
        let Expr::Member(obj, prop) = v else {
            return None;
        };
        if prop != k {
            return None;
        }
        let Expr::Ident(id) = obj.as_ref() else {
            return None;
        };
        match src_name {
            None => src_name = Some(id.as_str()),
            Some(prev) if prev == id => {}
            Some(_) => return None,
        }
        keys.push(k.clone());
    }
    Some((src_name?.to_owned(), keys))
}

fn match_shallow_object_clone(expr: &Expr) -> Option<ShallowCloneMatch> {
    if let Some((src, keys)) = match_direct_shallow_clone(expr) {
        return Some(ShallowCloneMatch {
            src,
            keys,
            null_guarded: false,
        });
    }
    let Expr::Cond(cond, then_e, else_e) = expr else {
        return None;
    };
    let Expr::Binary(op, l, r) = cond.as_ref() else {
        return None;
    };
    let cmp_ident = match (l.as_ref(), r.as_ref()) {
        (Expr::Ident(id), Expr::Null) | (Expr::Null, Expr::Ident(id)) => id.as_str(),
        _ => return None,
    };
    let body = match op {
        BinOp::StrictNe if matches!(else_e.as_ref(), Expr::Null) => then_e.as_ref(),
        BinOp::StrictEq if matches!(then_e.as_ref(), Expr::Null) => else_e.as_ref(),
        _ => return None,
    };
    let (src, keys) = match_direct_shallow_clone(body)?;
    (src == cmp_ident).then_some(ShallowCloneMatch {
        src,
        keys,
        null_guarded: true,
    })
}

fn match_fresh_plain_object_keys(expr: &Expr) -> Option<Vec<String>> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.is_empty() || entries.len() > 8 {
        return None;
    }
    let mut keys = Vec::with_capacity(entries.len());
    let mut seen = HashSet::with_capacity(entries.len());
    for (k, _) in entries {
        if k == "__proto__" || !seen.insert(k.as_str()) {
            return None;
        }
        keys.push(k.clone());
    }
    Some(keys)
}

/// Collects locals that may be read in `stmts` before being unconditionally overwritten.
fn collect_may_read_before_write(
    stmts: &[Stmt],
    killed: &mut HashSet<String>,
    out: &mut HashSet<String>,
) {
    let add_expr_reads = |expr: &Expr, killed: &HashSet<String>, out: &mut HashSet<String>| {
        for name in read_idents_of_stmt(&Stmt::ExprStmt(expr.clone())) {
            if !killed.contains(&name) {
                out.insert(name);
            }
        }
    };
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDecl { .. }
            | Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                add_expr_reads(rhs, killed, out);
                killed.insert(name.clone());
            }
            Stmt::Lets(decls) => {
                for (name, opt_rhs) in decls {
                    if let Some(rhs) = opt_rhs {
                        add_expr_reads(rhs, killed, out);
                        killed.insert(name.clone());
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
                add_expr_reads(rhs, killed, out);
                if let Expr::Ident(name) = lhs.as_ref() {
                    killed.insert(name.clone());
                }
            }
            Stmt::ExprStmt(expr) => add_expr_reads(expr, killed, out),
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                add_expr_reads(expr, killed, out);
                return;
            }
            Stmt::If(cond, then_b, else_b) => {
                add_expr_reads(cond, killed, out);
                let mut then_killed = killed.clone();
                collect_may_read_before_write(then_b, &mut then_killed, out);
                if let Some(eb) = else_b {
                    let mut else_killed = killed.clone();
                    collect_may_read_before_write(eb, &mut else_killed, out);
                    if stmts_definitely_exit(then_b) {
                        *killed = else_killed;
                    } else if stmts_definitely_exit(eb) {
                        *killed = then_killed;
                    } else {
                        *killed = then_killed.intersection(&else_killed).cloned().collect();
                    }
                }
            }
            Stmt::Block(inner) => collect_may_read_before_write(inner, killed, out),
            _ => {
                for name in read_idents_of_stmt(stmt) {
                    if !killed.contains(&name) {
                        out.insert(name);
                    }
                }
            }
        }
    }
}

fn may_read_before_write_stmts(stmts: &[Stmt]) -> HashSet<String> {
    let mut killed = HashSet::new();
    let mut out = HashSet::new();
    collect_may_read_before_write(stmts, &mut killed, &mut out);
    out
}

/// Returns `true` when `target` is definitely never read along any path starting at `rest`
/// (with `live_after` naming every local that may be read after `rest` falls through).
fn local_dead_in_tail(rest: &[Stmt], target: &str, live_after: &HashSet<String>) -> bool {
    for stmt in rest {
        match stmt {
            Stmt::FunctionDecl { .. }
            | Stmt::Let(_, None)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
            Stmt::Return(None) => return true,
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                return count_ident_reads_expr(expr, target) == 0;
            }
            Stmt::Break(_) | Stmt::Continue(_) => return !live_after.contains(target),
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                if count_ident_reads_expr(rhs, target) > 0 {
                    return false;
                }
                if name == target {
                    return true;
                }
            }
            Stmt::Lets(decls) => {
                for (name, opt_rhs) in decls {
                    if let Some(rhs) = opt_rhs {
                        if count_ident_reads_expr(rhs, target) > 0 {
                            return false;
                        }
                        if name == target {
                            return true;
                        }
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
                if count_ident_reads_expr(rhs, target) > 0 {
                    return false;
                }
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == target) {
                    return true;
                }
            }
            Stmt::If(cond, then_b, Some(else_b)) => {
                if count_ident_reads_expr(cond, target) > 0 {
                    return false;
                }
                let then_reads = count_ident_reads_stmts(then_b, target);
                let else_reads = count_ident_reads_stmts(else_b, target);
                if then_reads > 0 || else_reads > 0 {
                    return false;
                }
                if stmts_definitely_exit(then_b) && stmts_definitely_exit(else_b) {
                    return !live_after.contains(target);
                }
            }
            other => {
                if count_ident_reads_stmts(std::slice::from_ref(other), target) > 0 {
                    return false;
                }
            }
        }
    }
    !live_after.contains(target)
}

/// Checks whether an expression may mutate heap/object properties or invoke a non-pure call.
fn expr_may_mutate_heap(expr: &Expr) -> bool {
    struct HeapMutScan;
    impl TryVisit for HeapMutScan {
        type Break = ();
        fn visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
            match expr {
                Expr::Arrow(..) => ControlFlow::Continue(()),
                Expr::New(..) | Expr::Raw(_) => ControlFlow::Break(()),
                Expr::Call(callee, args) => {
                    if !is_pure_math_callee(callee) {
                        return ControlFlow::Break(());
                    }
                    for a in args {
                        self.visit_expr(a)?;
                    }
                    ControlFlow::Continue(())
                }
                Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) => {
                    if !matches!(lhs.as_ref(), Expr::Ident(_)) {
                        return ControlFlow::Break(());
                    }
                    self.visit_expr(rhs)
                }
                _ => jsast::try_walk_expr(self, expr),
            }
        }
    }
    HeapMutScan.visit_expr(expr).is_break()
}

/// Checks that every occurrence of `target` inside `expr` is strictly read-only:
/// `target === null`, `target !== null`, plain `target.k` (for `k` in `keys`), or a shallow clone
/// of `target` over `keys`.
fn expr_uses_target_only_readonly(expr: &Expr, target: &str, keys: &[String]) -> bool {
    match expr {
        Expr::Ident(id) => id != target,
        Expr::Member(obj, prop) => {
            if matches!(obj.as_ref(), Expr::Ident(id) if id == target) {
                keys.iter().any(|k| k == prop)
            } else {
                expr_uses_target_only_readonly(obj, target, keys)
            }
        }
        Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(id), Expr::Null) | (Expr::Null, Expr::Ident(id)) if id == target => true,
            _ => {
                expr_uses_target_only_readonly(l, target, keys)
                    && expr_uses_target_only_readonly(r, target, keys)
            }
        },
        Expr::Binary(_, l, r) => {
            expr_uses_target_only_readonly(l, target, keys)
                && expr_uses_target_only_readonly(r, target, keys)
        }
        Expr::Unary(_, inner) => expr_uses_target_only_readonly(inner, target, keys),
        Expr::Index(a, b) => {
            expr_uses_target_only_readonly(a, target, keys)
                && expr_uses_target_only_readonly(b, target, keys)
        }
        Expr::Assign(lhs, rhs) => {
            let lhs_ok = match lhs.as_ref() {
                Expr::Ident(id) if id == target => true,
                Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(id) if id == target) => {
                    false
                }
                other => expr_uses_target_only_readonly(other, target, keys),
            };
            lhs_ok && expr_uses_target_only_readonly(rhs, target, keys)
        }
        Expr::CompoundAssign(_, lhs, rhs) => {
            !expr_mentions_ident(lhs, target) && expr_uses_target_only_readonly(rhs, target, keys)
        }
        Expr::Cond(c, t, e) => {
            expr_uses_target_only_readonly(c, target, keys)
                && expr_uses_target_only_readonly(t, target, keys)
                && expr_uses_target_only_readonly(e, target, keys)
        }
        Expr::Call(callee, args) | Expr::New(callee, args) => {
            expr_uses_target_only_readonly(callee, target, keys)
                && args
                    .iter()
                    .all(|a| expr_uses_target_only_readonly(a, target, keys))
        }
        Expr::Object(entries) => entries
            .iter()
            .all(|(_, v)| expr_uses_target_only_readonly(v, target, keys)),
        Expr::Array(items) | Expr::Seq(items) => items
            .iter()
            .all(|it| expr_uses_target_only_readonly(it, target, keys)),
        Expr::Arrow(..) => !expr_mentions_ident(expr, target),
        Expr::Raw(_) => false,
        _ => true,
    }
}

/// Checks whether a self-clone `f = f !== null ? { k: f.k, ... } : null;` (or `f = { k: f.k }`)
/// can be deleted because `f` is only ever read via `f === null` / `f !== null` / `f.k` with no
/// intervening heap mutations or calls before `f` dies.
fn self_clone_is_readonly_until_dead(
    rest: &[Stmt],
    target: &str,
    keys: &[String],
    live_after: &HashSet<String>,
) -> bool {
    for (idx, stmt) in rest.iter().enumerate() {
        let tail = &rest[idx + 1..];
        match stmt {
            Stmt::FunctionDecl { .. }
            | Stmt::Let(_, None)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_) => {}
            Stmt::Return(None) => return true,
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                return expr_uses_target_only_readonly(expr, target, keys)
                    && (!expr_may_mutate_heap(expr) || count_ident_reads_expr(expr, target) == 0);
            }
            Stmt::Break(_) | Stmt::Continue(_) => return !live_after.contains(target),
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                if !expr_uses_target_only_readonly(rhs, target, keys) {
                    return false;
                }
                if expr_may_mutate_heap(rhs) {
                    if count_ident_reads_expr(rhs, target) > 0 {
                        return false;
                    }
                    if name == target {
                        return true;
                    }
                    return local_dead_in_tail(tail, target, live_after);
                }
                if name == target {
                    return true;
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
                if !expr_uses_target_only_readonly(rhs, target, keys) {
                    return false;
                }
                if expr_may_mutate_heap(rhs) {
                    if count_ident_reads_expr(rhs, target) > 0 {
                        return false;
                    }
                    if matches!(lhs.as_ref(), Expr::Ident(id) if id == target) {
                        return true;
                    }
                    return local_dead_in_tail(tail, target, live_after);
                }
                if matches!(lhs.as_ref(), Expr::Ident(id) if id == target) {
                    return true;
                }
            }
            Stmt::ExprStmt(expr) => {
                if !expr_uses_target_only_readonly(expr, target, keys) {
                    return false;
                }
                if expr_may_mutate_heap(expr) {
                    if count_ident_reads_expr(expr, target) > 0 {
                        return false;
                    }
                    return local_dead_in_tail(tail, target, live_after);
                }
            }
            Stmt::If(cond, then_b, else_b) => {
                if !expr_uses_target_only_readonly(cond, target, keys) {
                    return false;
                }
                let mut after_if = live_after.clone();
                after_if.extend(may_read_before_write_stmts(tail));
                if expr_may_mutate_heap(cond) {
                    if count_ident_reads_expr(cond, target) > 0 {
                        return false;
                    }
                    return local_dead_in_tail(then_b, target, &after_if)
                        && else_b
                            .as_ref()
                            .is_none_or(|eb| local_dead_in_tail(eb, target, &after_if))
                        && local_dead_in_tail(tail, target, live_after);
                }
                let then_ok = self_clone_is_readonly_until_dead(then_b, target, keys, &after_if);
                let else_ok = else_b.as_ref().map_or_else(
                    || local_dead_in_tail(tail, target, live_after) || !after_if.contains(target),
                    |eb| self_clone_is_readonly_until_dead(eb, target, keys, &after_if),
                );
                if !then_ok || !else_ok {
                    return false;
                }
                if local_dead_in_tail(tail, target, live_after) {
                    return true;
                }
                // If `target` is still live after the `if`, ensure neither branch mutated heap.
                let branch_mutates =
                    |stmts: &[Stmt]| any_local_expr_in_stmts(stmts, expr_may_mutate_heap);
                if branch_mutates(then_b) || else_b.as_ref().is_some_and(|eb| branch_mutates(eb)) {
                    return false;
                }
            }
            _ => return local_dead_in_tail(&rest[idx..], target, live_after),
        }
    }
    !live_after.contains(target)
}

/// Drops null-guards on shallow clones of provably non-null object locals inside `expr`:
/// `c !== null ? { _0: c._0 } : null` -> `{ _0: c._0 }`.
fn strip_non_null_shallow_clones_in_expr(expr: &mut Expr, non_null_objs: &HashSet<String>) {
    if non_null_objs.is_empty() {
        return;
    }
    struct Rewriter<'a>(&'a HashSet<String>);
    impl VisitMut for Rewriter<'_> {
        fn visit_stmt_mut(&mut self, _stmt: &mut Stmt) {}
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            jsast::walk_expr_mut(self, expr);
            if let Some(m) = match_shallow_object_clone(expr) {
                if m.null_guarded && self.0.contains(&m.src) {
                    let entries = m
                        .keys
                        .into_iter()
                        .map(|k| (k.clone(), jsast::member(jsast::id(m.src.clone()), k)))
                        .collect();
                    *expr = jsast::object(entries);
                }
            }
        }
    }
    Rewriter(non_null_objs).visit_expr_mut(expr);
}

#[derive(Clone, Default)]
struct ShallowCloneState {
    init: HashSet<String>,
    non_null_objs: HashSet<String>,
    fresh_objs: HashMap<String, Vec<String>>,
}

impl ShallowCloneState {
    fn invalidate_var(&mut self, name: &str) {
        self.non_null_objs.remove(name);
        self.fresh_objs.remove(name);
    }

    fn invalidate_many(&mut self, names: &HashSet<String>) {
        for n in names {
            self.invalidate_var(n);
        }
    }

    /// Removes any local from `fresh_objs` if `expr` escapes or mutates it (any use other than
    /// `v.k`, `v === null`, `v !== null`).
    fn escape_fresh_in_expr(&mut self, expr: &Expr) {
        if self.fresh_objs.is_empty() {
            return;
        }
        let escaped: Vec<String> = self
            .fresh_objs
            .iter()
            .filter(|(name, keys)| !expr_uses_target_only_readonly(expr, name, keys))
            .map(|(name, _)| name.clone())
            .collect();
        for name in escaped {
            self.fresh_objs.remove(&name);
        }
    }

    fn record_assign(
        &mut self,
        name: &str,
        rhs: &Expr,
        unique_locals: &HashSet<String>,
        captured: &HashSet<String>,
    ) {
        let can_track = unique_locals.contains(name) && !captured.contains(name);
        let fresh_keys = can_track
            .then(|| match_fresh_plain_object_keys(rhs))
            .flatten();
        let is_non_null = can_track
            && (fresh_keys.is_some()
                || matches!(rhs, Expr::Object(_))
                || matches!(rhs, Expr::Ident(src) if self.non_null_objs.contains(src)));
        self.escape_fresh_in_expr(rhs);
        self.invalidate_var(name);
        self.init.insert(name.to_owned());
        if is_non_null {
            self.non_null_objs.insert(name.to_owned());
        }
        if let Some(keys) = fresh_keys {
            self.fresh_objs.insert(name.to_owned(), keys);
        }
    }

    fn intersect(a: &Self, b: &Self) -> Self {
        let fresh_objs = a
            .fresh_objs
            .iter()
            .filter(|(k, v)| b.fresh_objs.get(*k) == Some(*v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            init: a.init.intersection(&b.init).cloned().collect(),
            non_null_objs: a
                .non_null_objs
                .intersection(&b.non_null_objs)
                .cloned()
                .collect(),
            fresh_objs,
        }
    }
}

fn invalidate_nested_assigns_shallow(expr: &Expr, state: &mut ShallowCloneState) {
    struct AssignScanner<'a>(&'a mut ShallowCloneState);
    impl Visit for AssignScanner<'_> {
        fn visit_stmt(&mut self, _stmt: &Stmt) {}
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) => {
                    if let Expr::Ident(name) = lhs.as_ref() {
                        self.0.invalidate_var(name);
                    }
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    AssignScanner(state).visit_expr(expr);
}

fn try_elide_dead_fresh_move(
    stmt: &mut Stmt,
    tail: &[Stmt],
    state: &mut ShallowCloneState,
    live_after: &HashSet<String>,
) {
    let (lhs_guard, rhs_slot): (Option<Expr>, &mut Expr) = match stmt {
        Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => (Some(lhs.as_ref().clone()), rhs.as_mut()),
        Stmt::Let(_, Some(rhs)) | Stmt::Const(_, rhs) | Stmt::Return(Some(rhs)) => (None, rhs),
        _ => return,
    };
    let Some((src, keys)) = match_direct_shallow_clone(rhs_slot) else {
        return;
    };
    if lhs_guard
        .as_ref()
        .is_some_and(|lhs| expr_mentions_ident(lhs, &src))
    {
        return;
    }
    if state.fresh_objs.get(&src) != Some(&keys) {
        return;
    }
    if !local_dead_in_tail(tail, &src, live_after) {
        return;
    }
    *rhs_slot = jsast::id(src.clone());
    state.fresh_objs.remove(&src);
}

fn rewrite_block_shallow_clones(
    stmts: &mut Vec<Stmt>,
    unique_locals: &HashSet<String>,
    captured: &HashSet<String>,
    state: &mut ShallowCloneState,
    live_after: &HashSet<String>,
) {
    let mut i = 0;
    while i < stmts.len() {
        // Transform C: delete read-only self-clone `f = f !== null ? { _0: f._0 } : null;`
        // (or `f = { _0: f._0 };`) when `f` is initialized and read-only until dead.
        if let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = &stmts[i] {
            if let Expr::Ident(f) = lhs.as_ref() {
                if state.init.contains(f) && unique_locals.contains(f) && !captured.contains(f) {
                    if let Some(m) = match_shallow_object_clone(rhs) {
                        if m.src == *f
                            && self_clone_is_readonly_until_dead(
                                &stmts[i + 1..],
                                f,
                                &m.keys,
                                live_after,
                            )
                        {
                            stmts.remove(i);
                            continue;
                        }
                    }
                }
            }
        }

        // Transform A: strip redundant `c !== null ? { _0: c._0 } : null` -> `{ _0: c._0 }`
        // on locals known to hold a non-null JS object.
        match &mut stmts[i] {
            Stmt::ExprStmt(e) | Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                strip_non_null_shallow_clones_in_expr(e, &state.non_null_objs);
            }
            Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
                strip_non_null_shallow_clones_in_expr(e, &state.non_null_objs);
            }
            Stmt::Lets(decls) => {
                for (_, opt_e) in decls.iter_mut() {
                    if let Some(e) = opt_e {
                        strip_non_null_shallow_clones_in_expr(e, &state.non_null_objs);
                    }
                }
            }
            Stmt::If(c, _, _) | Stmt::While(c, _) | Stmt::Switch(c, _) => {
                strip_non_null_shallow_clones_in_expr(c, &state.non_null_objs);
            }
            _ => {}
        }

        // Transform B: move a freshly allocated dead local `c` directly into `dst = c` instead
        // of allocating a second `{ _0: c._0 }` copy.
        {
            let (head, tail) = stmts.split_at_mut(i + 1);
            try_elide_dead_fresh_move(&mut head[i], tail, state, live_after);
        }

        // Advance flow state / recurse into nested control flow.
        let mut after_stmt = live_after.clone();
        after_stmt.extend(may_read_before_write_stmts(&stmts[i + 1..]));
        match &mut stmts[i] {
            Stmt::FunctionDecl { .. } => {}
            Stmt::Let(name, Some(rhs)) | Stmt::Const(name, rhs) => {
                invalidate_nested_assigns_shallow(rhs, state);
                state.record_assign(name, rhs, unique_locals, captured);
            }
            Stmt::Lets(decls) => {
                for (name, opt_rhs) in decls.iter_mut() {
                    if let Some(rhs) = opt_rhs {
                        invalidate_nested_assigns_shallow(rhs, state);
                        state.record_assign(name, rhs, unique_locals, captured);
                    }
                }
            }
            Stmt::ExprStmt(Expr::Assign(lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(_)) => {
                if let Expr::Ident(name) = lhs.as_ref() {
                    invalidate_nested_assigns_shallow(rhs, state);
                    state.record_assign(name, rhs, unique_locals, captured);
                }
            }
            Stmt::ExprStmt(expr) => {
                state.escape_fresh_in_expr(expr);
                invalidate_nested_assigns_shallow(expr, state);
            }
            Stmt::Return(Some(expr)) | Stmt::Throw(expr) => {
                state.escape_fresh_in_expr(expr);
                invalidate_nested_assigns_shallow(expr, state);
            }
            Stmt::If(cond, then_b, else_b) => {
                state.escape_fresh_in_expr(cond);
                invalidate_nested_assigns_shallow(cond, state);
                let mut then_state = state.clone();
                rewrite_block_shallow_clones(
                    then_b,
                    unique_locals,
                    captured,
                    &mut then_state,
                    &after_stmt,
                );
                if let Some(eb) = else_b {
                    let mut else_state = state.clone();
                    rewrite_block_shallow_clones(
                        eb,
                        unique_locals,
                        captured,
                        &mut else_state,
                        &after_stmt,
                    );
                    if stmts_definitely_exit(then_b) {
                        *state = else_state;
                    } else if stmts_definitely_exit(eb) {
                        *state = then_state;
                    } else {
                        *state = ShallowCloneState::intersect(&then_state, &else_state);
                    }
                } else if stmts_definitely_exit(then_b) {
                    // `state` stays unchanged on fallthrough.
                } else {
                    *state = ShallowCloneState::intersect(&then_state, state);
                }
            }
            Stmt::Block(inner) => {
                let mut inner_state = state.clone();
                rewrite_block_shallow_clones(
                    inner,
                    unique_locals,
                    captured,
                    &mut inner_state,
                    &after_stmt,
                );
                let written = written_idents_of(inner);
                state.invalidate_many(&written);
                state.fresh_objs.clear();
            }
            Stmt::Labeled(_, inner) => {
                let mut sub = vec![std::mem::replace(inner.as_mut(), Stmt::Block(Vec::new()))];
                let mut inner_state = state.clone();
                rewrite_block_shallow_clones(
                    &mut sub,
                    unique_locals,
                    captured,
                    &mut inner_state,
                    &after_stmt,
                );
                let written = written_idents_of(&sub);
                *inner.as_mut() = sub.pop().expect("single labeled stmt");
                state.invalidate_many(&written);
                state.fresh_objs.clear();
            }
            Stmt::LoopForever(_, body) => {
                let written = written_idents_of(body);
                state.invalidate_many(&written);
                state.fresh_objs.clear();
                let mut loop_live = after_stmt;
                loop_live.extend(may_read_before_write_stmts(body));
                let mut loop_state = state.clone();
                rewrite_block_shallow_clones(
                    body,
                    unique_locals,
                    captured,
                    &mut loop_state,
                    &loop_live,
                );
                state.invalidate_many(&written);
            }
            Stmt::While(cond, body) => {
                let written = written_idents_of(body);
                state.invalidate_many(&written);
                state.fresh_objs.clear();
                let mut loop_live = after_stmt;
                loop_live.extend(read_idents_of_stmt(&Stmt::ExprStmt(cond.clone())));
                loop_live.extend(may_read_before_write_stmts(body));
                let mut loop_state = state.clone();
                rewrite_block_shallow_clones(
                    body,
                    unique_locals,
                    captured,
                    &mut loop_state,
                    &loop_live,
                );
                state.invalidate_many(&written);
            }
            Stmt::Switch(disc, cases) => {
                state.escape_fresh_in_expr(disc);
                let mut written = HashSet::new();
                for case in cases.iter_mut() {
                    let _ = collect_written_idents_stmts(&case.body, &mut written);
                    let mut case_state = state.clone();
                    case_state.fresh_objs.clear();
                    rewrite_block_shallow_clones(
                        &mut case.body,
                        unique_locals,
                        captured,
                        &mut case_state,
                        &after_stmt,
                    );
                }
                state.invalidate_many(&written);
                state.fresh_objs.clear();
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut written = written_idents_of(body);
                let _ = collect_written_idents_stmts(handler, &mut written);
                state.fresh_objs.clear();
                let mut try_state = state.clone();
                rewrite_block_shallow_clones(
                    body,
                    unique_locals,
                    captured,
                    &mut try_state,
                    &after_stmt,
                );
                let mut catch_state = state.clone();
                catch_state.invalidate_many(&written);
                rewrite_block_shallow_clones(
                    handler,
                    unique_locals,
                    captured,
                    &mut catch_state,
                    &after_stmt,
                );
                state.invalidate_many(&written);
            }
            Stmt::Let(_, None)
            | Stmt::Return(None)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Import { .. }
            | Stmt::Comment(_)
            | Stmt::Loc(_)
            | Stmt::Raw(_) => {}
        }
        i += 1;
    }
}

/// Eliminates redundant shallow `Copy` struct clones (`f = f !== null ? { _0: f._0 } : null;`
/// when read-only until dead, `c !== null ? { _0: c._0 } : null` on fresh non-null objects, and
/// `c = { _0: e }; f.cur = { _0: c._0 };` -> `f.cur = c;` when `c` is dead).
fn elide_redundant_shallow_clones(
    body: &mut Vec<Stmt>,
    params: &[String],
    _local_names: &HashSet<String>,
) {
    let has_clone = any_local_expr_in_stmts(body, |e| match_shallow_object_clone(e).is_some());
    if !has_clone {
        return;
    }
    let has_raw = any_local_expr_in_stmts(body, |e| matches!(e, Expr::Raw(_)))
        || super::super::ast_util::any_local_stmt(body, |s| matches!(s, Stmt::Raw(_)));
    if has_raw {
        return;
    }
    let unique_locals = collect_unique_declared_locals(body, params);
    let captured = collect_closure_captured(body, &unique_locals, ClosureShadowMode::Conservative);
    let mut state = ShallowCloneState::default();
    state.init.extend(params.iter().cloned());
    let empty_live = HashSet::new();
    rewrite_block_shallow_clones(body, &unique_locals, &captured, &mut state, &empty_live);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt_addr(ptr: Expr, size: f64) -> Expr {
        jsast::rt_call("addr", vec![ptr, jsast::num(size)])
    }

    fn run_addr_pass(body: &mut Vec<Stmt>, params: &[&str], locals: &[&str]) -> String {
        let p: Vec<String> = params.iter().map(|s| (*s).to_owned()).collect();
        let l: HashSet<String> = locals.iter().map(|s| (*s).to_owned()).collect();
        lower_addr_align_mask_locals(body, &p, &l);
        jsast::program_to_string(body)
    }

    #[test]
    fn guarded_lazy_addr_sinks_fmt_write_and_executes_zero_mint_in_node() {
        // Exact `core::fmt::write` / `alloc::fmt::format` pattern:
        //   let o;
        //   o = __rt.addr(a.args, 8) | 0;
        //   if ((o & 1) === 1) { return o >>> 1; }
        //   return 0;
        let a_args = jsast::member(jsast::id("a"), "args");
        let mut body = vec![
            Stmt::Let("o".to_owned(), None),
            jsast::assign_stmt(
                jsast::id("o"),
                jsast::binary(BinOp::BitOr, rt_addr(a_args, 8.0), jsast::num(0.0)),
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                    jsast::num(1.0),
                ),
                vec![jsast::ret(jsast::binary(
                    BinOp::UShr,
                    jsast::id("o"),
                    jsast::num(1.0),
                ))],
            ),
            jsast::ret(jsast::num(0.0)),
        ];
        let printed = run_addr_pass(&mut body, &["a"], &["o"]);
        assert!(
            printed.contains("__rt.ptr_align_mask(a.args, 8, 1) === 1"),
            "expected ptr_align_mask guard first:\n{printed}"
        );
        let mask_pos = printed.find("__rt.ptr_align_mask").unwrap();
        let addr_pos = printed.find("__rt.addr(").unwrap();
        assert!(
            mask_pos < addr_pos,
            "expected __rt.addr to be sunk inside the guarded branch:\n{printed}"
        );

        // Execute in Node against the real runtime shim and prove zero minting on aligned pointers.
        let fn_decl = Stmt::FunctionDecl {
            name: "fmt_probe".to_owned(),
            params: vec!["a".to_owned()],
            body,
        };
        let fn_js = jsast::stmt_to_string(&fn_decl);
        let script = format!(
            "{shim}\n{fn_js}\n\
             const buf = [1, 2, 3, 4];\n\
             const aligned = {{ args: {{ $b: buf, $o: 0 }} }};\n\
             if (fmt_probe(aligned) !== 0) throw new Error('aligned mismatch');\n\
             if (globalThis.__rt._addrs.has(buf)) throw new Error('aligned pointer must NOT mint');\n\
             const tagged = {{ args: (42 << 1) | 1 }};\n\
             if (fmt_probe(tagged) !== 42) throw new Error('tagged mismatch');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn guarded_lazy_addr_handles_negated_else_early_exit_helper_and_labeled_block() {
        // 1. Negated early-exit: `if ((o & 1) === 0) { return 0; } return o >>> 1;`
        let mut b1 = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::binary(
                    BinOp::BitOr,
                    rt_addr(jsast::member(jsast::id("a"), "args"), 8.0),
                    jsast::num(0.0),
                )),
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                    jsast::num(0.0),
                ),
                vec![jsast::ret(jsast::num(0.0))],
            ),
            jsast::ret(jsast::binary(BinOp::UShr, jsast::id("o"), jsast::num(1.0))),
        ];
        let p1 = run_addr_pass(&mut b1, &["a"], &["o"]);
        assert!(
            p1.contains("__rt.ptr_align_mask(a.args, 8, 1) === 0"),
            "{p1}"
        );
        assert!(
            p1.find("ptr_align_mask").unwrap() < p1.find("__rt.addr(").unwrap(),
            "{p1}"
        );

        // 2. Else branch: `if ((o & 1) === 0) { r = 0; } else { r = o >>> 1; }`
        let mut b2 = vec![
            Stmt::Lets(vec![("o".to_owned(), None), ("r".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("o"),
                jsast::binary(BinOp::BitOr, rt_addr(jsast::id("p"), 8.0), jsast::num(0.0)),
            ),
            jsast::if_else(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                    jsast::num(0.0),
                ),
                vec![jsast::assign_stmt(jsast::id("r"), jsast::num(0.0))],
                vec![jsast::assign_stmt(
                    jsast::id("r"),
                    jsast::binary(BinOp::UShr, jsast::id("o"), jsast::num(1.0)),
                )],
            ),
            jsast::ret(jsast::id("r")),
        ];
        let p2 = run_addr_pass(&mut b2, &["p"], &["o", "r"]);
        assert!(p2.contains("__rt.ptr_align_mask(p, 8, 1) === 0"), "{p2}");
        assert!(
            p2.find("else").unwrap() < p2.find("__rt.addr(").unwrap(),
            "{p2}"
        );

        // 3. Intermediate masked helper local: `t = o & 1; if (t === 1) { return o >>> 1; }`
        let mut b3 = vec![
            Stmt::Lets(vec![("o".to_owned(), None), ("t".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("o"),
                jsast::binary(BinOp::BitOr, rt_addr(jsast::id("p"), 8.0), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
            ),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("t"), jsast::num(1.0)),
                vec![jsast::ret(jsast::binary(
                    BinOp::UShr,
                    jsast::id("o"),
                    jsast::num(1.0),
                ))],
            ),
            jsast::ret(jsast::id("t")),
        ];
        let p3 = run_addr_pass(&mut b3, &["p"], &["o", "t"]);
        assert!(p3.contains("o = __rt.ptr_align_mask(p, 8, 1);"), "{p3}");
        assert!(
            p3.find("if (t === 1)").unwrap() < p3.find("__rt.addr(").unwrap(),
            "{p3}"
        );

        // 4. Labeled block guard: `o = __rt.addr(a.args, 8) | 0; $b0: { if ((o & 1) === 1) { r = o >>> 1; break $b0; } r = 0; }`
        let mut b4 = vec![
            Stmt::Lets(vec![("o".to_owned(), None), ("r".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("o"),
                jsast::binary(
                    BinOp::BitOr,
                    rt_addr(jsast::member(jsast::id("a"), "args"), 8.0),
                    jsast::num(0.0),
                ),
            ),
            Stmt::Labeled(
                "$b0".to_owned(),
                Box::new(Stmt::Block(vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                            jsast::num(1.0),
                        ),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("r"),
                                jsast::binary(BinOp::UShr, jsast::id("o"), jsast::num(1.0)),
                            ),
                            Stmt::Break(Some("$b0".to_owned())),
                        ],
                    ),
                    jsast::assign_stmt(jsast::id("r"), jsast::num(0.0)),
                ])),
            ),
            jsast::ret(jsast::id("r")),
        ];
        let p4 = run_addr_pass(&mut b4, &["a"], &["o", "r"]);
        assert!(
            p4.contains("__rt.ptr_align_mask(a.args, 8, 1) === 1"),
            "{p4}"
        );
        assert!(
            p4.find("ptr_align_mask").unwrap() < p4.find("__rt.addr(").unwrap(),
            "{p4}"
        );
    }

    #[test]
    fn guarded_lazy_addr_rejects_clobbered_ptr_unguarded_use_and_zero_branch() {
        // 1. Intervening mutation of `a.args` via impure call must NOT sink `addr`.
        let mut b_clobber = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::binary(
                    BinOp::BitOr,
                    rt_addr(jsast::member(jsast::id("a"), "args"), 8.0),
                    jsast::num(0.0),
                )),
            ),
            jsast::expr_stmt(jsast::call(jsast::id("mutate"), vec![jsast::id("a")])),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                    jsast::num(1.0),
                ),
                vec![jsast::ret(jsast::binary(
                    BinOp::UShr,
                    jsast::id("o"),
                    jsast::num(1.0),
                ))],
            ),
            jsast::ret(jsast::num(0.0)),
        ];
        let p_clobber = run_addr_pass(&mut b_clobber, &["a"], &["o"]);
        assert!(!p_clobber.contains("ptr_align_mask"), "{p_clobber}");

        // 2. Unmasked use outside the guarded branch must NOT sink.
        let mut b_escape = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::binary(
                    BinOp::BitOr,
                    rt_addr(jsast::id("p"), 8.0),
                    jsast::num(0.0),
                )),
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                    jsast::num(1.0),
                ),
                vec![jsast::ret(jsast::binary(
                    BinOp::UShr,
                    jsast::id("o"),
                    jsast::num(1.0),
                ))],
            ),
            jsast::ret(jsast::id("o")),
        ];
        let p_escape = run_addr_pass(&mut b_escape, &["p"], &["o"]);
        assert!(!p_escape.contains("ptr_align_mask"), "{p_escape}");

        // 3. Unmasked use inside the `=== 0` (aligned/hot) branch must NOT sink.
        let mut b_zero = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::binary(
                    BinOp::BitOr,
                    rt_addr(jsast::id("p"), 8.0),
                    jsast::num(0.0),
                )),
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::num(1.0)),
                    jsast::num(0.0),
                ),
                vec![jsast::ret(jsast::binary(
                    BinOp::UShr,
                    jsast::id("o"),
                    jsast::num(1.0),
                ))],
            ),
            jsast::ret(jsast::num(0.0)),
        ];
        let p_zero = run_addr_pass(&mut b_zero, &["p"], &["o"]);
        assert!(!p_zero.contains("ptr_align_mask"), "{p_zero}");
    }

    #[test]
    fn dynamic_align_offset_lowers_mask_rem_roundup_and_executes_in_node() {
        // 1. Single-use local with `m = align - 1 >>> 0` computed AFTER `o = __rt.addr(p, 1) >>> 0`:
        let mut b_mask = vec![
            Stmt::Lets(vec![("o".to_owned(), None), ("m".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("o"),
                jsast::u32_wrap(rt_addr(jsast::id("p"), 1.0)),
            ),
            jsast::assign_stmt(
                jsast::id("m"),
                jsast::u32_wrap(jsast::binary(
                    BinOp::Sub,
                    jsast::id("align"),
                    jsast::num(1.0),
                )),
            ),
            jsast::ret(jsast::binary(BinOp::BitAnd, jsast::id("o"), jsast::id("m"))),
        ];
        let p_mask = run_addr_pass(&mut b_mask, &["p", "align"], &["o", "m"]);
        assert!(p_mask.contains("__rt.ptr_align_mask(p, 1, m)"), "{p_mask}");
        assert!(p_mask.contains("(m & 15) === m"), "{p_mask}");

        // 2. Dynamic unsigned remainder `o % align`:
        let mut b_rem = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::u32_wrap(rt_addr(jsast::id("p"), 1.0))),
            ),
            jsast::ret(jsast::binary(
                BinOp::Rem,
                jsast::id("o"),
                jsast::id("align"),
            )),
        ];
        let p_rem = run_addr_pass(&mut b_rem, &["p", "align"], &["o"]);
        assert!(
            p_rem.contains("__rt.ptr_align_mask(p, 1, align - 1)"),
            "{p_rem}"
        );

        // 3. Dynamic round-up `t = (o + m) & ~m; return (t - o) >>> 0;` where `m` is param:
        let mut b_round = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::u32_wrap(rt_addr(jsast::id("p"), 1.0))),
            ),
            Stmt::Let(
                "t".to_owned(),
                Some(jsast::u32_wrap(jsast::binary(
                    BinOp::BitAnd,
                    jsast::binary(BinOp::Add, jsast::id("o"), jsast::id("m")),
                    jsast::unary(UnOp::BitNot, jsast::id("m")),
                ))),
            ),
            jsast::ret(jsast::u32_wrap(jsast::binary(
                BinOp::Sub,
                jsast::id("t"),
                jsast::id("o"),
            ))),
        ];
        let p_round = run_addr_pass(&mut b_round, &["p", "m"], &["o", "t"]);
        assert!(
            p_round.contains("__rt.ptr_align_mask(p, 1, m)"),
            "{p_round}"
        );

        // 4. Single-use local `o = __rt.addr(p, 1) >>> 0; return o === 4294967295;`:
        let mut b_max = vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::u32_wrap(rt_addr(jsast::id("p"), 1.0))),
            ),
            jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::id("o"),
                jsast::num(4_294_967_295.0),
            )),
        ];
        let p_max = run_addr_pass(&mut b_max, &["p"], &["o"]);
        assert!(
            p_max.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
            "{p_max}"
        );

        // Verify exact Node runtime semantics + zero mint for align <= 16 across edge cases.
        let f_mask = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "dyn_mask".to_owned(),
            params: vec!["p".to_owned(), "align".to_owned()],
            body: b_mask,
        });
        let f_rem = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "dyn_rem".to_owned(),
            params: vec!["p".to_owned(), "align".to_owned()],
            body: b_rem,
        });
        let f_round = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "dyn_round".to_owned(),
            params: vec!["p".to_owned(), "m".to_owned()],
            body: b_round,
        });
        let script = format!(
            "{shim}\n{f_mask}\n{f_rem}\n{f_round}\n\
             const b1 = new Uint8Array(64);\n\
             const p1 = {{ $b: b1, $o: 5 }};\n\
             for (const a of [1, 2, 4, 8, 16]) {{\n\
               if (dyn_mask(p1, a) !== (5 & (a - 1))) throw new Error('mask ' + a);\n\
               if (dyn_rem(p1, a) !== (5 % a)) throw new Error('rem ' + a);\n\
               if (dyn_round(p1, a - 1) !== (((5 + a - 1) & ~(a - 1)) - 5)) throw new Error('round ' + a);\n\
             }}\n\
             if (globalThis.__rt._addrs.has(b1)) throw new Error('align <= 16 must NOT mint');\n\
             // Negative/non-pow2/large align must match exact __rt.addr fallback.\n\
             const b2 = new Uint8Array(64);\n\
             const p2 = {{ $b: b2, $o: 5 }};\n\
             const exact = __rt.addr(p2, 1) >>> 0;\n\
             for (const a of [0, 3, 6, 32, 64]) {{\n\
               const m = (a - 1) >>> 0;\n\
               if (dyn_mask(p2, a) !== (exact & m)) throw new Error('fallback mask ' + a);\n\
               if (a !== 0 && dyn_rem(p2, a) !== (exact % a)) throw new Error('fallback rem ' + a);\n\
               if (dyn_round(p2, a - 1) !== ((((exact + (a - 1)) & ~(a - 1)) - exact) >>> 0)) throw new Error('fallback round ' + a);\n\
             }}\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn addr_diff_lowers_inline_and_single_use_locals_and_rejects_unsafe() {
        // 1. Inline unsigned difference -> `__rt.addr_diff(a, b)`
        let mut b_inline = vec![jsast::ret(jsast::u32_wrap(jsast::binary(
            BinOp::Sub,
            jsast::u32_wrap(rt_addr(jsast::id("a"), 1.0)),
            jsast::u32_wrap(rt_addr(jsast::id("b"), 1.0)),
        )))];
        lower_addr_diff_stmts(&mut b_inline);
        let p_inline = jsast::program_to_string(&b_inline);
        assert_eq!(
            p_inline.trim(),
            "return __rt.addr_diff(a, b);",
            "{p_inline}"
        );

        // 2. Inline signed `| 0` difference -> `__rt.addr_diff(a, b) | 0`
        let mut b_i32 = vec![jsast::ret(jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::Sub,
                rt_addr(jsast::id("a"), 1.0),
                rt_addr(jsast::id("b"), 1.0),
            ),
            jsast::num(0.0),
        ))];
        lower_addr_diff_stmts(&mut b_i32);
        let p_i32 = jsast::program_to_string(&b_i32);
        assert_eq!(p_i32.trim(), "return __rt.addr_diff(a, b) | 0;", "{p_i32}");

        // 3. Single-use locals with pure intervening statement -> eliminates `t1`, `t2`.
        let mut b_locals = vec![
            Stmt::Lets(vec![("t1".to_owned(), None), ("t2".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("t1"),
                jsast::u32_wrap(rt_addr(jsast::id("a"), 1.0)),
            ),
            Stmt::Let(
                "bp".to_owned(),
                Some(jsast::object_of(vec![
                    ("$b", jsast::member(jsast::id("b"), "$b")),
                    ("$o", jsast::member(jsast::id("b"), "$o")),
                ])),
            ),
            jsast::assign_stmt(
                jsast::id("t2"),
                jsast::u32_wrap(rt_addr(jsast::id("bp"), 1.0)),
            ),
            jsast::ret(jsast::u32_wrap(jsast::binary(
                BinOp::Sub,
                jsast::id("t1"),
                jsast::id("t2"),
            ))),
        ];
        lower_addr_diff_stmts(&mut b_locals);
        let p_locals = jsast::program_to_string(&b_locals);
        assert!(
            p_locals.contains("return __rt.addr_diff(a, bp);"),
            "{p_locals}"
        );
        assert!(!p_locals.contains("__rt.addr("), "{p_locals}");
        assert!(
            !p_locals.contains("t1") && !p_locals.contains("t2"),
            "{p_locals}"
        );

        // 4. Negative: bare subtraction without `>>> 0` or `| 0` must NOT rewrite.
        let mut b_bare = vec![jsast::ret(jsast::binary(
            BinOp::Sub,
            jsast::u32_wrap(rt_addr(jsast::id("a"), 1.0)),
            jsast::u32_wrap(rt_addr(jsast::id("b"), 1.0)),
        ))];
        lower_addr_diff_stmts(&mut b_bare);
        assert!(
            !jsast::program_to_string(&b_bare).contains("addr_diff"),
            "bare subtraction must not use addr_diff"
        );

        // 5. Negative: `size != 1` must NOT rewrite.
        let mut b_sz4 = vec![jsast::ret(jsast::u32_wrap(jsast::binary(
            BinOp::Sub,
            jsast::u32_wrap(rt_addr(jsast::id("a"), 4.0)),
            jsast::u32_wrap(rt_addr(jsast::id("b"), 4.0)),
        )))];
        lower_addr_diff_stmts(&mut b_sz4);
        assert!(
            !jsast::program_to_string(&b_sz4).contains("addr_diff"),
            "size=4 must not use addr_diff"
        );

        // 6. Negative: multi-use `t1` or intervening clobber must NOT rewrite.
        let mut b_multi = vec![
            Stmt::Let(
                "t1".to_owned(),
                Some(jsast::u32_wrap(rt_addr(jsast::id("a"), 1.0))),
            ),
            Stmt::Let(
                "t2".to_owned(),
                Some(jsast::u32_wrap(rt_addr(jsast::id("b"), 1.0))),
            ),
            jsast::if_(
                jsast::binary(BinOp::Lt, jsast::id("t1"), jsast::id("t2")),
                vec![jsast::ret(jsast::num(0.0))],
            ),
            jsast::ret(jsast::u32_wrap(jsast::binary(
                BinOp::Sub,
                jsast::id("t1"),
                jsast::id("t2"),
            ))),
        ];
        lower_addr_diff_stmts(&mut b_multi);
        assert!(
            !jsast::program_to_string(&b_multi).contains("addr_diff"),
            "multi-use t1/t2 must not use addr_diff"
        );

        let mut b_clobber = vec![
            Stmt::Let(
                "t1".to_owned(),
                Some(jsast::u32_wrap(rt_addr(
                    jsast::member(jsast::id("a"), "p"),
                    1.0,
                ))),
            ),
            jsast::expr_stmt(jsast::call(jsast::id("clobber"), vec![jsast::id("a")])),
            Stmt::Let(
                "t2".to_owned(),
                Some(jsast::u32_wrap(rt_addr(jsast::id("b"), 1.0))),
            ),
            jsast::ret(jsast::u32_wrap(jsast::binary(
                BinOp::Sub,
                jsast::id("t1"),
                jsast::id("t2"),
            ))),
        ];
        lower_addr_diff_stmts(&mut b_clobber);
        assert!(
            !jsast::program_to_string(&b_clobber).contains("addr_diff"),
            "intervening clobber must prevent addr_diff sinking"
        );
    }

    #[test]
    fn inline_known_slot_sfp_folds_literals_single_use_and_cond_slots_in_node() {
        let rt_sfp = |p: Expr, l: Expr| jsast::rt_call("sfp", vec![p, l]);

        // 1. Direct literal `{ $b: [10, 20, 30], $o: 1 }` -> `{ $b: [10, 20, 30], $o: 1, $l: n }`.
        let mut b_lit = vec![jsast::ret(rt_sfp(
            jsast::object_of(vec![
                (
                    "$b",
                    jsast::array(vec![jsast::num(10.0), jsast::num(20.0), jsast::num(30.0)]),
                ),
                ("$o", jsast::num(1.0)),
            ]),
            jsast::id("n"),
        ))];
        let p_lit = run_addr_pass(&mut b_lit, &["n"], &[]);
        assert_eq!(
            p_lit.trim(),
            "return { $b: [10, 20, 30], $o: 1, $l: n };",
            "{p_lit}"
        );

        // 2. Single-use `t = { $b: a, $o: i }` with pure intervening length calculation fuses & eliminates `t`.
        let mut b_fuse = vec![
            Stmt::Lets(vec![
                ("a".to_owned(), None),
                ("t".to_owned(), None),
                ("l".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("a"),
                jsast::array(vec![jsast::num(1.0), jsast::num(2.0), jsast::num(3.0)]),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::object_of(vec![("$b", jsast::id("a")), ("$o", jsast::id("i"))]),
            ),
            jsast::assign_stmt(
                jsast::id("l"),
                jsast::u32_wrap(jsast::binary(BinOp::Sub, jsast::num(3.0), jsast::id("i"))),
            ),
            jsast::ret(rt_sfp(jsast::id("t"), jsast::id("l"))),
        ];
        let p_fuse = run_addr_pass(&mut b_fuse, &["i"], &["a", "t", "l"]);
        assert!(!p_fuse.contains("__rt.sfp"), "{p_fuse}");
        assert!(
            !p_fuse.contains("t ="),
            "dead slot temp must be removed:\n{p_fuse}"
        );
        assert!(
            p_fuse.contains("return { $b: a, $o: i, $l: l };"),
            "{p_fuse}"
        );

        // 3. Conditional offset `t = c === 0 ? p : { $b: p.$b, $o: p.$o + c }` over `bstr_bytes(s)`.
        let mut b_cond = vec![
            Stmt::Lets(vec![("p".to_owned(), None), ("t".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("p"),
                jsast::rt_call("bstr_bytes", vec![jsast::id("s")]),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("c"), jsast::num(0.0)),
                    jsast::id("p"),
                    jsast::object_of(vec![
                        ("$b", jsast::member(jsast::id("p"), "$b")),
                        (
                            "$o",
                            jsast::binary(
                                BinOp::Add,
                                jsast::member(jsast::id("p"), "$o"),
                                jsast::id("c"),
                            ),
                        ),
                    ]),
                ),
            ),
            jsast::ret(rt_sfp(jsast::id("t"), jsast::id("len"))),
        ];
        let p_cond = run_addr_pass(&mut b_cond, &["s", "c", "len"], &["p", "t"]);
        assert!(!p_cond.contains("__rt.sfp"), "{p_cond}");
        assert!(
            p_cond.contains("return { $b: p.$b, $o: c === 0 ? p.$o : p.$o + c, $l: len };"),
            "{p_cond}"
        );

        // 4. `if/else` definite init of proven slot local folds to `{ $b: t.$b, $o: t.$o, $l: n }`.
        let mut b_if = vec![
            Stmt::Let("t".to_owned(), None),
            jsast::if_else(
                jsast::id("flag"),
                vec![jsast::assign_stmt(
                    jsast::id("t"),
                    jsast::rt_call("bstr_bytes", vec![jsast::id("a")]),
                )],
                vec![jsast::assign_stmt(
                    jsast::id("t"),
                    jsast::rt_call("bstr_bytes", vec![jsast::id("b")]),
                )],
            ),
            jsast::ret(rt_sfp(jsast::id("t"), jsast::id("n"))),
        ];
        let p_if = run_addr_pass(&mut b_if, &["flag", "a", "b", "n"], &["t"]);
        assert!(!p_if.contains("__rt.sfp"), "{p_if}");
        assert!(
            p_if.contains("return { $b: t.$b, $o: t.$o, $l: n };"),
            "{p_if}"
        );

        // Execute folded functions against the real runtime shim in Node.
        let f_fuse = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "f_fuse".to_owned(),
            params: vec!["i".to_owned()],
            body: b_fuse,
        });
        let f_cond = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "f_cond".to_owned(),
            params: vec!["s".to_owned(), "c".to_owned(), "len".to_owned()],
            body: b_cond,
        });
        let script = format!(
            "{shim}\n{f_fuse}\n{f_cond}\n\
             const r1 = f_fuse(1);\n\
             if (r1.$b[r1.$o] !== 2 || r1.$l !== 2) throw new Error('f_fuse mismatch');\n\
             const r2 = f_cond('hello', 2, 3);\n\
             if (r2.$b[r2.$o] !== 108 || r2.$l !== 3) throw new Error('f_cond mismatch');\n\
             const r3 = f_cond('hello', 0, 5);\n\
             if (r3.$b[r3.$o] !== 104 || r3.$l !== 5) throw new Error('f_cond 0 mismatch');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn inline_known_slot_sfp_rejects_dangling_unknown_param_and_uninit_slot() {
        let rt_sfp = |p: Expr, l: Expr| jsast::rt_call("sfp", vec![p, l]);

        // 1. Numeric dangling `$b: 1` MUST keep `__rt.sfp` (needs `_dangling(1)` normalization).
        let mut b_dangling = vec![jsast::ret(rt_sfp(
            jsast::object_of(vec![("$b", jsast::num(1.0)), ("$o", jsast::num(0.0))]),
            jsast::num(0.0),
        ))];
        let p_dangling = run_addr_pass(&mut b_dangling, &[], &[]);
        assert!(p_dangling.contains("__rt.sfp("), "{p_dangling}");

        // 2. Unknown param `p` and `{ $b: p.$b, $o: p.$o + 1 }` MUST keep `__rt.sfp` (`p.$b` may be raw addr).
        let mut b_param = vec![jsast::ret(rt_sfp(
            jsast::object_of(vec![
                ("$b", jsast::member(jsast::id("p"), "$b")),
                (
                    "$o",
                    jsast::binary(
                        BinOp::Add,
                        jsast::member(jsast::id("p"), "$o"),
                        jsast::num(1.0),
                    ),
                ),
            ]),
            jsast::id("n"),
        ))];
        let p_param = run_addr_pass(&mut b_param, &["p", "n"], &[]);
        assert!(p_param.contains("__rt.sfp("), "{p_param}");

        // 3. Conditionally uninitialized local `t` MUST keep `__rt.sfp` (preserves `sfp(undefined, 0)`).
        let mut b_uninit = vec![
            Stmt::Let("t".to_owned(), None),
            jsast::if_(
                jsast::id("flag"),
                vec![jsast::assign_stmt(
                    jsast::id("t"),
                    jsast::object_of(vec![
                        ("$b", jsast::array(vec![jsast::num(1.0)])),
                        ("$o", jsast::num(0.0)),
                    ]),
                )],
            ),
            jsast::ret(rt_sfp(jsast::id("t"), jsast::num(0.0))),
        ];
        let p_uninit = run_addr_pass(&mut b_uninit, &["flag"], &["t"]);
        assert!(p_uninit.contains("__rt.sfp("), "{p_uninit}");

        // 4. Intervening mutation of `i` prevents floating `t`'s RHS past `i = i + 1`, while still
        //    safely folding `__rt.sfp(t, n)` -> `{ $b: t.$b, $o: t.$o, $l: n }`!
        let mut b_clobber = vec![
            Stmt::Lets(vec![("a".to_owned(), None), ("t".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("a"),
                jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
            ),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::object_of(vec![("$b", jsast::id("a")), ("$o", jsast::id("i"))]),
            ),
            jsast::assign_stmt(
                jsast::id("i"),
                jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
            ),
            jsast::ret(rt_sfp(jsast::id("t"), jsast::id("n"))),
        ];
        let p_clobber = run_addr_pass(&mut b_clobber, &["i", "n"], &["a", "t"]);
        assert!(
            p_clobber.contains("t = { $b: a, $o: i };"),
            "must NOT float `t` past `i = i + 1`:\n{p_clobber}"
        );
        assert!(
            p_clobber.contains("return { $b: t.$b, $o: t.$o, $l: n };"),
            "must still safely inline __rt.sfp(t, n) using saved `t`:\n{p_clobber}"
        );
    }

    #[test]
    fn inline_known_slot_sfp_handles_encoding_rs_split_at_mut_and_hoisted_empty_in_node() {
        let rt_sfp = |p: Expr, l: Expr| jsast::rt_call("sfp", vec![p, l]);
        let mem = |id: &str, p: &str| jsast::member(jsast::id(id), p);
        let add = |a: Expr, b: Expr| jsast::binary(BinOp::Add, a, b);

        // 1. Exact `encoding_rs $db` `split_at_mut(2)` pattern: slice read from `f.slice`,
        //    length checked `2 <= aZ`, aliased to `ak`, split into `t` (len 2) and `b7` (tail),
        //    with `t.$b[t.$o] = 130` indexing on the same path.
        let mut b_split = vec![
            Stmt::Lets(vec![
                ("bE".to_owned(), None),
                ("aZ".to_owned(), None),
                ("ak".to_owned(), None),
                ("t".to_owned(), None),
                ("tmp".to_owned(), None),
                ("b7".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("bE"), mem("f", "slice")),
            jsast::assign_stmt(jsast::id("aZ"), mem("bE", "$l")),
            jsast::if_(
                jsast::binary(BinOp::Le, jsast::num(2.0), jsast::id("aZ")),
                vec![
                    jsast::assign_stmt(jsast::id("ak"), jsast::id("bE")),
                    jsast::assign_stmt(jsast::id("t"), rt_sfp(jsast::id("ak"), jsast::num(2.0))),
                    jsast::assign_stmt(
                        jsast::id("tmp"),
                        jsast::object_of(vec![
                            ("$b", mem("ak", "$b")),
                            ("$o", add(mem("ak", "$o"), jsast::num(2.0))),
                        ]),
                    ),
                    jsast::assign_stmt(
                        jsast::id("b7"),
                        rt_sfp(
                            jsast::id("tmp"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Sub, jsast::id("aZ"), jsast::num(2.0)),
                                jsast::num(0.0),
                            ),
                        ),
                    ),
                    jsast::assign_stmt(mem("f", "slice"), jsast::id("b7")),
                    jsast::if_(
                        jsast::unary(
                            UnOp::Not,
                            jsast::binary(BinOp::Lt, jsast::num(0.0), mem("t", "$l")),
                        ),
                        vec![Stmt::Throw(jsast::string("oob"))],
                    ),
                    jsast::assign_stmt(
                        jsast::index(mem("t", "$b"), mem("t", "$o")),
                        jsast::num(130.0),
                    ),
                    jsast::assign_stmt(
                        jsast::index(mem("t", "$b"), add(mem("t", "$o"), jsast::num(1.0))),
                        jsast::id("cy"),
                    ),
                ],
            ),
        ];
        let p_split = run_addr_pass(
            &mut b_split,
            &["f", "cy"],
            &["bE", "aZ", "ak", "t", "tmp", "b7"],
        );
        assert!(
            !p_split.contains("__rt.sfp"),
            "both split_at_mut sfp calls must inline:\n{p_split}"
        );
        assert!(
            !p_split.contains("tmp ="),
            "single-use offset slot tmp must fuse directly into b7:\n{p_split}"
        );
        assert!(
            p_split.contains("t = { $b: ak.$b, $o: ak.$o, $l: 2 };")
                && p_split.contains("b7 = { $b: ak.$b, $o: ak.$o + 2, $l: aZ - 2 >>> 0 };"),
            "unexpected split_at_mut lowering:\n{p_split}"
        );

        // 2. Hoisted `$es_esl` / `$es_ebuf` are recognized as proven slots/buffers.
        let mut b_hoisted = vec![jsast::ret(rt_sfp(jsast::id("$es_esl"), jsast::num(0.0)))];
        let p_hoisted = run_addr_pass(&mut b_hoisted, &[], &[]);
        assert!(
            !p_hoisted.contains("__rt.sfp"),
            "$es_esl must inline sfp:\n{p_hoisted}"
        );

        // 3. Fail-closed: `2 <= bE.$l` WITHOUT `$b[...]` indexing MUST keep `__rt.sfp`.
        let mut b_no_idx = vec![
            Stmt::Lets(vec![("bE".to_owned(), None), ("aZ".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("bE"), mem("f", "slice")),
            jsast::assign_stmt(jsast::id("aZ"), mem("bE", "$l")),
            jsast::if_(
                jsast::binary(BinOp::Le, jsast::num(2.0), jsast::id("aZ")),
                vec![jsast::ret(rt_sfp(jsast::id("bE"), jsast::num(2.0)))],
            ),
        ];
        let p_no_idx = run_addr_pass(&mut b_no_idx, &["f"], &["bE", "aZ"]);
        assert!(
            p_no_idx.contains("__rt.sfp("),
            "unindexed slice from unknown field must stay conservative:\n{p_no_idx}"
        );

        let f_split = jsast::stmt_to_string(&Stmt::FunctionDecl {
            name: "f_split".to_owned(),
            params: vec!["f".to_owned(), "cy".to_owned()],
            body: b_split,
        });
        let script = format!(
            "{f_split}\n\
             const buf = new Uint8Array(5);\n\
             const st = {{ slice: {{ $b: buf, $o: 1, $l: 4 }} }};\n\
             f_split(st, 77);\n\
             if (buf[1] !== 130 || buf[2] !== 77 || st.slice.$o !== 3 || st.slice.$l !== 2)\n\
               throw new Error('split mismatch');\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn elide_redundant_shallow_clones_handles_pulldown_cmark_and_rejects_mutations_in_node() {
        let null_clone = |v: &str| {
            jsast::cond(
                jsast::binary(BinOp::StrictNe, jsast::id(v), Expr::Null),
                jsast::object_of(vec![("_0", jsast::member(jsast::id(v), "_0"))]),
                Expr::Null,
            )
        };
        let obj_clone = |v: &str| jsast::object_of(vec![("_0", jsast::member(jsast::id(v), "_0"))]);

        // 1. Positive (`pulldown-cmark $bB`): read-only self-clone deleted, non-null guard
        //    stripped, and dead fresh local `c` moved directly into `a.cur = c`.
        let mut b_pos = vec![
            Stmt::Lets(vec![
                ("f".to_owned(), None),
                ("c".to_owned(), None),
                ("x".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("f"), jsast::member(jsast::id("a"), "cur")),
            jsast::assign_stmt(jsast::id("f"), null_clone("f")),
            jsast::if_else(
                jsast::binary(BinOp::StrictNe, jsast::id("f"), Expr::Null),
                vec![jsast::assign_stmt(
                    jsast::id("x"),
                    jsast::member(jsast::id("f"), "_0"),
                )],
                vec![jsast::assign_stmt(jsast::id("x"), jsast::num(0.0))],
            ),
            jsast::assign_stmt(
                jsast::id("c"),
                jsast::object_of(vec![(
                    "_0",
                    jsast::binary(BinOp::Add, jsast::id("x"), jsast::num(1.0)),
                )]),
            ),
            jsast::assign_stmt(jsast::member(jsast::id("a"), "cur"), null_clone("c")),
            jsast::ret(jsast::id("x")),
        ];
        let p_pos = run_addr_pass(&mut b_pos, &["a"], &["f", "c", "x"]);
        assert!(
            !p_pos.contains("{ _0: f._0 }") && !p_pos.contains("{ _0: c._0 }"),
            "all redundant shallow clones must be elided:\n{p_pos}"
        );
        assert!(
            p_pos.contains("a.cur = c;"),
            "dead fresh local c must move directly:\n{p_pos}"
        );

        // 2. Negative: intervening heap mutation `a.cur._0 = 99` before reading `f._0` MUST keep
        //    the self-clone so `f` keeps the pre-mutation value!
        let mut b_heap_mut = vec![
            Stmt::Let("f".to_owned(), None),
            jsast::assign_stmt(jsast::id("f"), jsast::member(jsast::id("a"), "cur")),
            jsast::assign_stmt(jsast::id("f"), null_clone("f")),
            jsast::assign_stmt(
                jsast::member(jsast::member(jsast::id("a"), "cur"), "_0"),
                jsast::num(99.0),
            ),
            jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictNe, jsast::id("f"), Expr::Null),
                jsast::member(jsast::id("f"), "_0"),
                jsast::num(-1.0),
            )),
        ];
        let p_heap_mut = run_addr_pass(&mut b_heap_mut, &["a"], &["f"]);
        assert!(
            p_heap_mut.contains("{ _0: f._0 }"),
            "intervening heap mutation must preserve self-clone:\n{p_heap_mut}"
        );

        // 3. Negative: mutating `f._0 = 7` MUST keep the self-clone so `a.cur._0` is untouched!
        let mut b_self_mut = vec![
            Stmt::Let("f".to_owned(), None),
            jsast::assign_stmt(jsast::id("f"), jsast::member(jsast::id("a"), "cur")),
            jsast::assign_stmt(jsast::id("f"), obj_clone("f")),
            jsast::assign_stmt(jsast::member(jsast::id("f"), "_0"), jsast::num(7.0)),
            jsast::ret(jsast::member(jsast::id("f"), "_0")),
        ];
        let p_self_mut = run_addr_pass(&mut b_self_mut, &["a"], &["f"]);
        assert!(
            p_self_mut.contains("{ _0: f._0 }"),
            "mutated local must preserve self-clone:\n{p_self_mut}"
        );

        // 4. Negative: `c` still read after `a.cur = { _0: c._0 }` MUST keep the clone!
        let mut b_live_c = vec![
            Stmt::Let("c".to_owned(), None),
            jsast::assign_stmt(
                jsast::id("c"),
                jsast::object_of(vec![("_0", jsast::id("v"))]),
            ),
            jsast::assign_stmt(jsast::member(jsast::id("a"), "cur"), obj_clone("c")),
            jsast::assign_stmt(
                jsast::member(jsast::member(jsast::id("a"), "cur"), "_0"),
                jsast::num(42.0),
            ),
            jsast::ret(jsast::member(jsast::id("c"), "_0")),
        ];
        let p_live_c = run_addr_pass(&mut b_live_c, &["a", "v"], &["c"]);
        assert!(
            p_live_c.contains("{ _0: c._0 }"),
            "live local c must NOT be moved without cloning:\n{p_live_c}"
        );

        // Execute all four rewritten functions in Node to verify exact runtime semantics.
        let mk_fn = |name: &str, params: &[&str], body: Vec<Stmt>| {
            jsast::stmt_to_string(&Stmt::FunctionDecl {
                name: name.to_owned(),
                params: params.iter().map(|s| (*s).to_owned()).collect(),
                body,
            })
        };
        let script = format!(
            "{}\n{}\n{}\n{}\n\
             const a1 = {{ cur: {{ _0: 5 }} }};\n\
             if (f_pos(a1) !== 5 || a1.cur._0 !== 6) throw new Error('pos 1');\n\
             const a2 = {{ cur: null }};\n\
             if (f_pos(a2) !== 0 || a2.cur._0 !== 1) throw new Error('pos 2');\n\
             const a3 = {{ cur: {{ _0: 10 }} }};\n\
             if (f_heap_mut(a3) !== 10 || a3.cur._0 !== 99) throw new Error('heap_mut');\n\
             const a4 = {{ cur: {{ _0: 10 }} }};\n\
             if (f_self_mut(a4) !== 7 || a4.cur._0 !== 10) throw new Error('self_mut');\n\
             const a5 = {{ cur: null }};\n\
             if (f_live_c(a5, 3) !== 3 || a5.cur._0 !== 42) throw new Error('live_c');\n\
             console.log('OK');\n",
            mk_fn("f_pos", &["a"], b_pos),
            mk_fn("f_heap_mut", &["a"], b_heap_mut),
            mk_fn("f_self_mut", &["a"], b_self_mut),
            mk_fn("f_live_c", &["a", "v"], b_live_c),
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
