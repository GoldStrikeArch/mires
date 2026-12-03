//! 64-bit integer (`i64` / `u64`) scalar-pair lowering to signed 32-bit `Int32` lanes.
//!
//! Inside lowered JIR functions, every `i64` and `u64` SSA value lives as two normalized signed
//! `Int32` JavaScript expressions `(lo, hi)` (where `lo` holds bits `0..31` signed via `| 0` and
//! `hi` holds bits `32..63` signed via `| 0`). Keeping both lanes strictly in signed `Int32` avoids
//! JavaScriptCore's `>>> 0` + `+` `DoubleRep` promotion cliff while matching Rust 64-bit two's
//! complement semantics identically across arithmetic, bitwise ops, shifts, rotates, comparisons,
//! overflow checks, bit intrinsics, casts, and `[u8; 8]` byte transmutations.
//!
//! `i128` and `u128` remain canonical `BigInt`, and explicit JS FFI / public export / memory /
//! aggregate boundaries convert seamlessly between `(lo, hi)` and canonical 64-bit `BigInt`.

use std::collections::{BTreeSet, HashMap, HashSet};

use rcgjs_object::item::{ItemMap, JsName, LinkItem, Linkage};
use rcgjs_object::jir::semantic::BinaryOp;
use rcgjs_object::jir::types::{TypeId, TypeKind, TypeTable};
use rcgjs_object::jsast::{
    self, ArrowBody, BinOp as JsBinOp, Expr, Stmt, UnOp as JsUnOp, Visit, VisitMut,
};
use rcgjs_object::object::ItemKind;
use rcgjs_object::opts::Profile;

use super::function::LoweringFacts;
use super::JsCx;

pub const HELPER_HI: &str = "$__mires_i64_hi";
pub const HELPER_OVF: &str = "$__mires_i64_ovf";
pub const HELPER_RL: &str = "$__mires_i64_rl";
pub const HELPER_RH: &str = "$__mires_i64_rh";
pub const HELPER_MUL: &str = "$__mires_i64_mul";
pub const HELPER_MUL_OVF: &str = "$__mires_i64_mul_ovf";
pub const HELPER_DIV: &str = "$__mires_i64_div";
pub const HELPER_DIVREM: &str = "$__mires_i64_divrem";
pub const HELPER_SDIV: &str = "$__mires_i64_sdiv";
pub const HELPER_UDIV: &str = "$__mires_i64_udiv";
pub const HELPER_SREM: &str = "$__mires_i64_srem";
pub const HELPER_UREM: &str = "$__mires_i64_urem";
pub const HELPER_SDIVREM: &str = "$__mires_i64_sdivrem";
pub const HELPER_UDIVREM: &str = "$__mires_i64_udivrem";
pub const HELPER_F2I: &str = "$__mires_i64_f2i";
pub const HELPER_F64_VIEW: &str = "$__mires_i64_f64_view";
pub const HELPER_I32_VIEW: &str = "$__mires_i64_i32_view";
pub const HELPER_F64_TO_BITS: &str = "$__mires_i64_f64_to_bits";
pub const HELPER_BITS_TO_F64: &str = "$__mires_i64_bits_to_f64";
pub const HELPER_U64_F32: &str = "$__mires_u64_f32";
pub const HELPER_I64_F32: &str = "$__mires_i64_f32";

/// All linker helper names that `i64_pair` lowering may reference.
pub const HELPER_NAMES: &[&str] = &[
    HELPER_HI,
    HELPER_OVF,
    HELPER_RL,
    HELPER_RH,
    HELPER_MUL,
    HELPER_MUL_OVF,
    HELPER_DIV,
    HELPER_DIVREM,
    HELPER_SDIV,
    HELPER_UDIV,
    HELPER_SREM,
    HELPER_UREM,
    HELPER_SDIVREM,
    HELPER_UDIVREM,
    HELPER_F2I,
    HELPER_F64_VIEW,
    HELPER_I32_VIEW,
    HELPER_F64_TO_BITS,
    HELPER_BITS_TO_F64,
    HELPER_U64_F32,
    HELPER_I64_F32,
];

/// Returns `Some(signed)` if `ty` peels to a 64-bit integer (`i64` or `u64`), `None` otherwise
/// (including `i128` / `u128`, smaller integers, enums, structs, etc.).
pub fn i64_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if let Some((signed, 64)) = table.int_info(ty) {
        return Some(signed);
    }
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Integer { signed, bits: 64 }) => Some(*signed),
        _ => None,
    }
}

/// Whether `ty` is lowered as a signed-`Int32` `(lo, hi)` pair inside JIR functions.
pub fn is_i64(table: &TypeTable, ty: TypeId) -> bool {
    i64_signedness(table, ty).is_some()
}

/// The `(lo, hi)` variable names for a named 64-bit SSA binding or temporary.
pub fn pair_names(base: &str) -> (String, String) {
    (format!("{base}$lo"), format!("{base}$hi"))
}

/// Splits a raw 64-bit bit pattern into normalized signed `Int32` literals `(lo, hi)`.
pub fn literal_pair(raw: u128) -> (Expr, Expr) {
    let lo = (raw as u32) as i32;
    let hi = ((raw as u64) >> 32) as i32;
    (jsast::num(f64::from(lo)), jsast::num(f64::from(hi)))
}

/// If `expr` is an integer numeric literal in signed/unsigned 32-bit range, returns its `i32` bits.
pub fn const_i32(expr: &Expr) -> Option<i32> {
    if let Some(v) = super::ast_util::exact_int_lit(expr) {
        return i32::try_from(v)
            .ok()
            .or_else(|| u32::try_from(v).ok().map(|u| u as i32));
    }
    match expr {
        Expr::Unary(JsUnOp::Neg, inner) => const_i32(inner).map(i32::wrapping_neg),
        Expr::Unary(JsUnOp::BitNot, inner) => const_i32(inner).map(|v| !v),
        Expr::Binary(JsBinOp::BitOr, lhs, rhs) if const_i32(rhs) == Some(0) => const_i32(lhs),
        _ => None,
    }
}

/// Whether `expr` is safe to evaluate multiple times without side effects or cost.
pub fn is_trivial(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_) | Expr::Undefined
    )
}

/// Captures `expr` into a `$tN` temporary in `stmts` unless it is already trivial.
pub fn materialize(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    cx.bind_atom(expr, stmts)
}

/// Materializes `(lo, hi)` only when either lane is non-trivial.
pub fn materialize_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (lo, hi): (Expr, Expr),
) -> (Expr, Expr) {
    (materialize(cx, stmts, lo), materialize(cx, stmts, hi))
}

/// Packs normalized signed-`Int32` `(lo, hi)` into a canonical 64-bit JS `BigInt`.
///
/// Uses `BigInt("32")` under `EcmaTarget::Es2018` via `jsast::bigint(32u32)` so both ES2018 and
/// latest JS syntax targets validate cleanly.
pub fn pack_bigint(signed: bool, lo: Expr, hi: Expr) -> Expr {
    let lo_u32 = jsast::call(jsast::id("BigInt"), vec![jsast::u32_wrap(lo)]);
    let hi_word = if signed { hi } else { jsast::u32_wrap(hi) };
    let hi_big = jsast::call(jsast::id("BigInt"), vec![hi_word]);
    let shifted_hi = jsast::binary(JsBinOp::Shl, hi_big, jsast::bigint(32u32));
    jsast::binary(JsBinOp::BitOr, shifted_hi, lo_u32)
}

/// Extracts `(lo_expr, hi_expr)` from a canonical `BigInt` expression `src` (already trivial).
pub fn unpack_bigint_exprs(src: Expr) -> (Expr, Expr) {
    let as_int_n = |arg: Expr| {
        jsast::call(
            jsast::member(jsast::id("BigInt"), "asIntN"),
            vec![jsast::num(32.0), arg],
        )
    };
    let lo = jsast::i32_wrap(jsast::to_number(as_int_n(src.clone())));
    let hi_shifted = jsast::binary(JsBinOp::Shr, src, jsast::bigint(32u32));
    let hi = jsast::i32_wrap(jsast::to_number(as_int_n(hi_shifted)));
    (lo, hi)
}

/// Emits statements unpacking a canonical `BigInt` expression `src` into `(dst_lo, dst_hi)`.
#[allow(
    dead_code,
    reason = "i64 pair unpacking helper retained for lowering tests and extensions"
)]
pub fn emit_unpack_bigint(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    dst_lo: &str,
    dst_hi: &str,
) {
    let src = materialize(cx, stmts, src);
    let (lo, hi) = unpack_bigint_exprs(src);
    stmts.push(jsast::assign_stmt(jsast::id(dst_lo), lo));
    stmts.push(jsast::assign_stmt(jsast::id(dst_hi), hi));
}

/// Assigns `(lo, hi)` into `(dst_lo, dst_hi)` without clobbering either lane if the other lane's
/// expression reads it (for example in-place `x = x + y` or `x = x.rotate_left(k)`).
pub fn emit_assign_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst_lo: &str,
    dst_hi: &str,
    (lo, hi): (Expr, Expr),
) {
    let hi_reads_dst_lo = super::ast_util::expr_mentions_ident(&hi, dst_lo);
    if !hi_reads_dst_lo {
        stmts.push(jsast::assign_stmt(jsast::id(dst_lo), lo));
        stmts.push(jsast::assign_stmt(jsast::id(dst_hi), hi));
        return;
    }
    if super::ast_util::expr_has_call(&lo) {
        let (bind_lo, tmp_lo) = cx.temp(lo);
        stmts.push(bind_lo);
        stmts.push(jsast::assign_stmt(jsast::id(dst_hi), hi));
        stmts.push(jsast::assign_stmt(jsast::id(dst_lo), tmp_lo));
        return;
    }
    if !super::ast_util::expr_mentions_ident(&lo, dst_hi) {
        stmts.push(jsast::assign_stmt(jsast::id(dst_hi), hi));
        stmts.push(jsast::assign_stmt(jsast::id(dst_lo), lo));
        return;
    }
    let (bind_hi, tmp_hi) = cx.temp(hi);
    stmts.push(bind_hi);
    stmts.push(jsast::assign_stmt(jsast::id(dst_lo), lo));
    stmts.push(jsast::assign_stmt(jsast::id(dst_hi), tmp_hi));
}

fn bool_to_i32(cond: Expr) -> Expr {
    // Always emit `cond ? 1 : 0` rather than `cond | 0`: bitwise-OR on a boolean records
    // `NumberOrOddball` feedback in V8 instead of pure `SignedSmall` Smi feedback.
    jsast::cond(cond, jsast::num(1.0), jsast::num(0.0))
}

/// Computes `(lo, hi)` for `Add`, emitting statements into `stmts` and returning the two `Expr`s.
pub fn add_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> (Expr, Expr) {
    if let (Some(alo), Some(ahi), Some(blo), Some(bhi)) = (
        const_i32(&al),
        const_i32(&ah),
        const_i32(&bl),
        const_i32(&bh),
    ) {
        let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        return literal_pair(u128::from(av.wrapping_add(bv)));
    }
    if const_i32(&bl) == Some(0) && const_i32(&bh) == Some(0) {
        return (al, ah);
    }
    if const_i32(&al) == Some(0) && const_i32(&ah) == Some(0) {
        return (bl, bh);
    }
    let al = materialize(cx, stmts, al);
    let sum_lo = jsast::i32_wrap(jsast::binary(JsBinOp::Add, al.clone(), bl));
    let (bind_lo, lo_var) = cx.temp(sum_lo);
    stmts.push(bind_lo);
    let carry = bool_to_i32(jsast::binary(
        JsBinOp::Lt,
        jsast::u32_wrap(lo_var.clone()),
        jsast::u32_wrap(al),
    ));
    let hi_sum = if const_i32(&bh) == Some(0) {
        jsast::binary(JsBinOp::Add, ah, carry)
    } else if const_i32(&ah) == Some(0) {
        jsast::binary(JsBinOp::Add, bh, carry)
    } else {
        jsast::binary(JsBinOp::Add, jsast::binary(JsBinOp::Add, ah, bh), carry)
    };
    (lo_var, jsast::i32_wrap(hi_sum))
}

/// Computes `(lo, hi)` for `Sub`.
pub fn sub_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> (Expr, Expr) {
    if let (Some(alo), Some(ahi), Some(blo), Some(bhi)) = (
        const_i32(&al),
        const_i32(&ah),
        const_i32(&bl),
        const_i32(&bh),
    ) {
        let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        return literal_pair(u128::from(av.wrapping_sub(bv)));
    }
    if const_i32(&bl) == Some(0) && const_i32(&bh) == Some(0) {
        return (al, ah);
    }
    let al = materialize(cx, stmts, al);
    let bl = materialize(cx, stmts, bl);
    let lo = jsast::i32_wrap(jsast::binary(JsBinOp::Sub, al.clone(), bl.clone()));
    let borrow = bool_to_i32(jsast::binary(
        JsBinOp::Lt,
        jsast::u32_wrap(al),
        jsast::u32_wrap(bl),
    ));
    let hi_base = if const_i32(&bh) == Some(0) {
        ah
    } else {
        jsast::binary(JsBinOp::Sub, ah, bh)
    };
    let hi = jsast::i32_wrap(jsast::binary(JsBinOp::Sub, hi_base, borrow));
    (lo, hi)
}

/// Computes `(lo, hi)` for two's complement `Neg` (`-x`).
pub fn neg_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, (al, ah): (Expr, Expr)) -> (Expr, Expr) {
    if let (Some(alo), Some(ahi)) = (const_i32(&al), const_i32(&ah)) {
        let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
        return literal_pair(u128::from(av.wrapping_neg()));
    }
    let lo = jsast::i32_wrap(jsast::neg(al));
    let lo_var = materialize(cx, stmts, lo);
    let carry = bool_to_i32(jsast::binary(
        JsBinOp::StrictEq,
        lo_var.clone(),
        jsast::num(0.0),
    ));
    let hi = jsast::i32_wrap(jsast::binary(JsBinOp::Add, jsast::bit_not(ah), carry));
    (lo_var, hi)
}

/// Computes `(lo, hi)` for 64-bit `Mul`. Under optimized non-`ReleaseSize` profiles, inlines
/// 16-bit `Math.imul` partial products directly into `stmts` (eliminating the `$__mires_i64_mul`
/// call and `$__mires_i64_hi` global spill while specializing away zero high halves and constant
/// 16-bit limbs); under `ReleaseSize` / debug falls back to `$__mires_i64_mul` + `$__mires_i64_hi`.
pub fn mul_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> (Expr, Expr) {
    if let (Some(alo), Some(ahi), Some(blo), Some(bhi)) = (
        const_i32(&al),
        const_i32(&ah),
        const_i32(&bl),
        const_i32(&bh),
    ) {
        let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        return literal_pair(u128::from(av.wrapping_mul(bv)));
    }
    if (const_i32(&al) == Some(0) && const_i32(&ah) == Some(0))
        || (const_i32(&bl) == Some(0) && const_i32(&bh) == Some(0))
    {
        discard_effect(stmts, al);
        discard_effect(stmts, ah);
        discard_effect(stmts, bl);
        discard_effect(stmts, bh);
        return (jsast::num(0.0), jsast::num(0.0));
    }
    if const_i32(&bl) == Some(1) && const_i32(&bh) == Some(0) {
        return (al, ah);
    }
    if const_i32(&al) == Some(1) && const_i32(&ah) == Some(0) {
        return (bl, bh);
    }
    if let Some((var, c)) = small_mul_const(&bl, &bh)
        .map(|c| ((al.clone(), ah.clone()), c))
        .or_else(|| small_mul_const(&al, &ah).map(|c| ((bl.clone(), bh.clone()), c)))
    {
        if c.is_power_of_two() {
            return shl_pair(cx, stmts, var, jsast::num(f64::from(c.trailing_zeros())));
        }
        let (vl, vh) = var;
        let vl = materialize(cx, stmts, vl);
        let c_expr = jsast::num(f64::from(c));
        let a0 = jsast::binary(JsBinOp::BitAnd, vl.clone(), jsast::num(65535.0));
        let a1 = jsast::binary(JsBinOp::UShr, vl, jsast::num(16.0));
        let p0 = materialize(
            cx,
            stmts,
            jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![a0, c_expr.clone()],
            ),
        );
        let p1_sum = jsast::binary(
            JsBinOp::Add,
            jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![a1, c_expr.clone()],
            ),
            jsast::binary(JsBinOp::UShr, p0.clone(), jsast::num(16.0)),
        );
        let p1 = materialize(cx, stmts, jsast::i32_wrap(p1_sum));
        let lo = jsast::binary(
            JsBinOp::BitOr,
            jsast::binary(JsBinOp::BitAnd, p0, jsast::num(65535.0)),
            jsast::binary(JsBinOp::Shl, p1.clone(), jsast::num(16.0)),
        );
        let hi = jsast::i32_wrap(jsast::binary(
            JsBinOp::Add,
            jsast::call(jsast::member(jsast::id("Math"), "imul"), vec![vh, c_expr]),
            jsast::binary(JsBinOp::UShr, p1, jsast::num(16.0)),
        ));
        return (lo, hi);
    }
    if cx.opts.is_optimized() && cx.opts.profile != Some(Profile::ReleaseSize) {
        return inline_mul_pair(cx, stmts, (al, ah), (bl, bh));
    }
    let call = jsast::call(jsast::id(HELPER_MUL), vec![al, ah, bl, bh]);
    let (bind, lo_var) = cx.temp(call);
    stmts.push(bind);
    (lo_var, jsast::id(HELPER_HI))
}

/// Inline bit-exact 64-bit wrapping multiplication via 16-bit `Math.imul` partial products with
/// zero global spills (`$__mires_i64_hi`), specializing away zero high halves and constant limbs.
fn inline_mul_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> (Expr, Expr) {
    let imul_opt = |x: Expr, y: Expr| -> Expr {
        match (const_i32(&x), const_i32(&y)) {
            (Some(0), _) | (_, Some(0)) => jsast::num(0.0),
            (Some(1), _) => y,
            (_, Some(1)) => x,
            (Some(xv), Some(yv)) => jsast::num(f64::from(xv.wrapping_mul(yv))),
            _ => jsast::imul(x, y),
        }
    };
    let ushr16_opt = |x: Expr| -> Expr {
        match const_i32(&x) {
            Some(v) => jsast::num(f64::from(((v as u32) >> 16) as i32)),
            None => jsast::binary(JsBinOp::UShr, x, jsast::num(16.0)),
        }
    };
    let mask16_opt = |x: Expr| -> Expr {
        match const_i32(&x) {
            Some(v) => jsast::num(f64::from(v & 0xffff)),
            None => jsast::binary(JsBinOp::BitAnd, x, jsast::num(65535.0)),
        }
    };

    let al = materialize(cx, stmts, al);
    let bl = materialize(cx, stmts, bl);
    let ah_zero = const_i32(&ah) == Some(0);
    let bh_zero = const_i32(&bh) == Some(0);
    let ah = if ah_zero {
        discard_effect(stmts, ah);
        jsast::num(0.0)
    } else {
        materialize(cx, stmts, ah)
    };
    let bh = if bh_zero {
        discard_effect(stmts, bh);
        jsast::num(0.0)
    } else {
        materialize(cx, stmts, bh)
    };

    let (a0, a1) = if let Some(av) = const_i32(&al) {
        (
            jsast::num(f64::from(av & 0xffff)),
            jsast::num(f64::from(((av as u32) >> 16) as i32)),
        )
    } else {
        let a0 = materialize(
            cx,
            stmts,
            jsast::binary(JsBinOp::BitAnd, al.clone(), jsast::num(65535.0)),
        );
        let a1 = materialize(
            cx,
            stmts,
            jsast::binary(JsBinOp::UShr, al.clone(), jsast::num(16.0)),
        );
        (a0, a1)
    };
    let (b0, b1) = if let Some(bv) = const_i32(&bl) {
        (
            jsast::num(f64::from(bv & 0xffff)),
            jsast::num(f64::from(((bv as u32) >> 16) as i32)),
        )
    } else {
        let b0 = materialize(
            cx,
            stmts,
            jsast::binary(JsBinOp::BitAnd, bl.clone(), jsast::num(65535.0)),
        );
        let b1 = materialize(
            cx,
            stmts,
            jsast::binary(JsBinOp::UShr, bl.clone(), jsast::num(16.0)),
        );
        (b0, b1)
    };

    // `p00 = a0 * b0` (unsigned 0..=0xfffe_0001).
    let p00 = materialize(cx, stmts, imul_opt(a0.clone(), b0.clone()));
    // `v = (p00 >>> 16) + a1 * b0 | 0` (exact unsigned 32-bit, <= 0xfffe_ffff).
    let p00_hi = ushr16_opt(p00.clone());
    let p10 = imul_opt(a1.clone(), b0);
    let v_expr = if const_i32(&p10) == Some(0) {
        p00_hi
    } else if const_i32(&p00_hi) == Some(0) {
        p10
    } else {
        jsast::i32_wrap(jsast::binary(JsBinOp::Add, p00_hi, p10))
    };
    let v = materialize(cx, stmts, v_expr);
    // `f = (v & 65535) + a0 * b1 | 0` (exact unsigned 32-bit, <= 0xffff_0000).
    let v_lo = mask16_opt(v.clone());
    let p01 = imul_opt(a0, b1.clone());
    let f_expr = if const_i32(&p01) == Some(0) {
        v_lo
    } else if const_i32(&v_lo) == Some(0) {
        p01
    } else {
        jsast::i32_wrap(jsast::binary(JsBinOp::Add, v_lo, p01))
    };
    let f = materialize(cx, stmts, f_expr);

    let lo = fold_bit_or_i32(mask16_opt(p00), fold_shl(f.clone(), jsast::num(16.0)));

    let mut hi_terms: Vec<Expr> = Vec::with_capacity(5);
    for term in [
        imul_opt(ah, bl),
        imul_opt(a1, b1),
        imul_opt(al, bh),
        ushr16_opt(v),
        ushr16_opt(f),
    ] {
        if const_i32(&term) != Some(0) {
            hi_terms.push(term);
        }
    }
    let hi = match hi_terms.len() {
        0 => jsast::num(0.0),
        1 => jsast::i32_wrap(hi_terms.pop().expect("len 1")),
        _ => {
            let mut iter = hi_terms.into_iter();
            let first = iter.next().expect("non-empty");
            let sum = iter.fold(first, |acc, t| jsast::binary(JsBinOp::Add, acc, t));
            jsast::i32_wrap(sum)
        }
    };
    (lo, hi)
}

fn small_mul_const(lo: &Expr, hi: &Expr) -> Option<u32> {
    if const_i32(hi) != Some(0) {
        return None;
    }
    let c = const_i32(lo)? as u32;
    (c <= 0xffff).then_some(c)
}

/// Computes `(lo, hi)` for `Div` or `Rem`, folding constants and unsigned power-of-two divisors
/// inline and otherwise dispatching to a monomorphic, V8-inlinable fast-path helper
/// (`$__mires_i64_{sdiv,udiv,srem,urem}`).
pub fn div_rem_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    is_rem: bool,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> (Expr, Expr) {
    if let (Some(blo), Some(bhi)) = (const_i32(&bl), const_i32(&bh)) {
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        if bv != 0 {
            if let (Some(alo), Some(ahi)) = (const_i32(&al), const_i32(&ah)) {
                let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
                if !(signed && av == (i64::MIN as u64) && bv == u64::MAX) {
                    let out = match (signed, is_rem) {
                        (true, false) => ((av as i64) / (bv as i64)) as u64,
                        (true, true) => ((av as i64) % (bv as i64)) as u64,
                        (false, false) => av / bv,
                        (false, true) => av % bv,
                    };
                    return literal_pair(u128::from(out));
                }
            }
            if bv == 1 {
                if is_rem {
                    discard_effect(stmts, al);
                    discard_effect(stmts, ah);
                    return (jsast::num(0.0), jsast::num(0.0));
                }
                return (al, ah);
            }
            if !signed && bhi == 0 && (blo as u32).is_power_of_two() {
                let b_u32 = blo as u32;
                if is_rem {
                    discard_effect(stmts, ah);
                    let mask = jsast::num(f64::from((b_u32 - 1) as i32));
                    let (lo, _) = bitwise_pair(
                        JsBinOp::BitAnd,
                        (al, jsast::num(0.0)),
                        (mask, jsast::num(0.0)),
                    );
                    return (lo, jsast::num(0.0));
                }
                return shr_pair(
                    cx,
                    stmts,
                    false,
                    (al, ah),
                    jsast::num(f64::from(b_u32.trailing_zeros())),
                );
            }
            if !signed && blo == 0 && (bhi as u32).is_power_of_two() {
                let bhi_u32 = bhi as u32;
                if is_rem {
                    let mask = jsast::num(f64::from((bhi_u32 - 1) as i32));
                    let (hi, _) = bitwise_pair(
                        JsBinOp::BitAnd,
                        (ah, jsast::num(0.0)),
                        (mask, jsast::num(0.0)),
                    );
                    return (al, hi);
                }
                return shr_pair(
                    cx,
                    stmts,
                    false,
                    (al, ah),
                    jsast::num(f64::from(32 + bhi_u32.trailing_zeros())),
                );
            }
            // Compile-time small positive unsigned constant divisor `2 <= v <= 2^21`:
            // `(uah % v) * 2^32 + ual < 2^21 * 2^32 = 2^53`, which is 100% exact in IEEE-754 f64.
            if !signed
                && bhi == 0
                && cx.opts.is_optimized()
                && cx.opts.profile != Some(Profile::ReleaseSize)
            {
                let v = blo as u32;
                if (2..=2_097_152).contains(&v) {
                    if const_i32(&ah) == Some(0) {
                        discard_effect(stmts, ah);
                        let op = if is_rem { JsBinOp::Rem } else { JsBinOp::Div };
                        let lo = jsast::i32_wrap(jsast::binary(
                            op,
                            jsast::u32_wrap(al),
                            jsast::num(f64::from(v)),
                        ));
                        return (lo, jsast::num(0.0));
                    }
                    let uah = jsast::u32_wrap(ah);
                    let ual = jsast::u32_wrap(al);
                    let v_expr = jsast::num(f64::from(v));
                    if is_rem {
                        let r0 = jsast::binary(JsBinOp::Rem, uah, v_expr.clone());
                        let mid = jsast::binary(
                            JsBinOp::Add,
                            jsast::binary(JsBinOp::Mul, r0, jsast::num(4_294_967_296.0)),
                            ual,
                        );
                        let rl = jsast::i32_wrap(jsast::binary(JsBinOp::Rem, mid, v_expr));
                        return (rl, jsast::num(0.0));
                    }
                    // `v >= 2`, so `qh = (uah / v) | 0` fits in `[0, 2^31 - 1]` and
                    // `qh * v <= uah < 2^32` is exact in IEEE-754 `f64` (unlike `Math.imul`,
                    // which wraps `>= 2^31` negative!).
                    let uah = materialize(cx, stmts, uah);
                    let qh = materialize(
                        cx,
                        stmts,
                        jsast::i32_wrap(jsast::binary(JsBinOp::Div, uah.clone(), v_expr.clone())),
                    );
                    let r0 = jsast::binary(
                        JsBinOp::Sub,
                        uah,
                        jsast::binary(JsBinOp::Mul, qh.clone(), v_expr.clone()),
                    );
                    let mid = jsast::binary(
                        JsBinOp::Add,
                        jsast::binary(JsBinOp::Mul, r0, jsast::num(4_294_967_296.0)),
                        ual,
                    );
                    let ql = jsast::i32_wrap(jsast::binary(JsBinOp::Div, mid, v_expr));
                    return (ql, qh);
                }
            }
        }
    }
    // Compile-time zero high halves for unsigned division/remainder: single JS 32-bit `/` or `%`.
    if !signed && const_i32(&ah) == Some(0) && const_i32(&bh) == Some(0) {
        discard_effect(stmts, ah);
        discard_effect(stmts, bh);
        let op = if is_rem { JsBinOp::Rem } else { JsBinOp::Div };
        let lo = jsast::i32_wrap(jsast::binary(op, jsast::u32_wrap(al), jsast::u32_wrap(bl)));
        return (lo, jsast::num(0.0));
    }
    let helper = match (signed, is_rem) {
        (true, false) => HELPER_SDIV,
        (false, false) => HELPER_UDIV,
        (true, true) => HELPER_SREM,
        (false, true) => HELPER_UREM,
    };
    let call = jsast::call(jsast::id(helper), vec![al, ah, bl, bh]);
    let (bind, lo_var) = cx.temp(call);
    stmts.push(bind);
    (lo_var, jsast::id(HELPER_HI))
}

/// Emits `expr` as a statement when it may have side effects (calls, assignments, raw JS).
fn discard_effect(stmts: &mut Vec<Stmt>, expr: Expr) {
    if !jsast::is_droppable(&expr) {
        stmts.push(Stmt::ExprStmt(expr));
    }
}

/// Returns `val` directly if `dropped` is droppable, otherwise `(dropped, val)`.
fn keep_effect(dropped: Expr, val: Expr) -> Expr {
    if jsast::is_droppable(&dropped) {
        val
    } else {
        jsast::seq(vec![dropped, val])
    }
}

/// Computes `(lo, hi)` for bitwise `&`, `|`, `^`.
pub fn bitwise_pair(op: JsBinOp, (al, ah): (Expr, Expr), (bl, bh): (Expr, Expr)) -> (Expr, Expr) {
    let half = |l: Expr, r: Expr| match (op, const_i32(&l), const_i32(&r)) {
        (JsBinOp::BitAnd, Some(0), _) => keep_effect(r, jsast::num(0.0)),
        (JsBinOp::BitAnd, _, Some(0)) => keep_effect(l, jsast::num(0.0)),
        (JsBinOp::BitAnd, Some(-1), _) => r,
        (JsBinOp::BitAnd, _, Some(-1)) => l,
        (JsBinOp::BitOr, Some(0), _) => r,
        (JsBinOp::BitOr, _, Some(0)) => l,
        (JsBinOp::BitOr, Some(-1), _) => keep_effect(r, jsast::num(-1.0)),
        (JsBinOp::BitOr, _, Some(-1)) => keep_effect(l, jsast::num(-1.0)),
        (JsBinOp::BitXor, Some(0), _) => r,
        (JsBinOp::BitXor, _, Some(0)) => l,
        (JsBinOp::BitXor, Some(-1), _) => jsast::bit_not(r),
        (JsBinOp::BitXor, _, Some(-1)) => jsast::bit_not(l),
        (_, Some(lv), Some(rv)) => {
            let v = match op {
                JsBinOp::BitAnd => lv & rv,
                JsBinOp::BitOr => lv | rv,
                JsBinOp::BitXor => lv ^ rv,
                _ => unreachable!(),
            };
            jsast::num(f64::from(v))
        }
        _ => jsast::binary(op, l, r),
    };
    (half(al, bl), half(ah, bh))
}

/// Computes `(lo, hi)` for bitwise `Not` (`~x`).
pub fn bit_not_pair((al, ah): (Expr, Expr)) -> (Expr, Expr) {
    let half = |x: Expr| match const_i32(&x) {
        Some(v) => jsast::num(f64::from(!v)),
        None => jsast::bit_not(x),
    };
    (half(al), half(ah))
}

/// Extracts shift amount masked `& 63` as a scalar Int32 expression.
fn mask_shift_63(amount: Expr, amount_is_i64: bool, amount_is_bigint: bool) -> Expr {
    if amount_is_i64 {
        jsast::binary(JsBinOp::BitAnd, amount, jsast::num(63.0))
    } else if amount_is_bigint {
        jsast::binary(
            JsBinOp::BitAnd,
            jsast::i32_wrap(jsast::to_number(jsast::bigint_mask(false, 6, amount))),
            jsast::num(63.0),
        )
    } else {
        jsast::binary(JsBinOp::BitAnd, amount, jsast::num(63.0))
    }
}

fn fold_shl(lhs: Expr, rhs: Expr) -> Expr {
    if const_i32(&lhs) == Some(0) {
        return keep_effect(rhs, jsast::num(0.0));
    }
    if let Some(k) = const_i32(&rhs) {
        let s = (k as u32) & 31;
        if let Some(v) = const_i32(&lhs) {
            return jsast::num(f64::from(v.wrapping_shl(s)));
        }
        if s == 0 {
            return lhs;
        }
        return jsast::binary(JsBinOp::Shl, lhs, jsast::num(f64::from(s)));
    }
    jsast::binary(JsBinOp::Shl, lhs, rhs)
}

fn fold_ushr_pos_shift(lhs: Expr, rhs: Expr) -> Expr {
    if const_i32(&lhs) == Some(0) {
        return keep_effect(rhs, jsast::num(0.0));
    }
    if let Some(k) = const_i32(&rhs) {
        let s = (k as u32) & 31;
        if let Some(v) = const_i32(&lhs) {
            return jsast::num(f64::from(((v as u32) >> s) as i32));
        }
        return jsast::binary(JsBinOp::UShr, lhs, jsast::num(f64::from(s)));
    }
    jsast::binary(JsBinOp::UShr, lhs, rhs)
}

fn fold_ushr_i32(lhs: Expr, rhs: Expr) -> Expr {
    if const_i32(&lhs) == Some(0) {
        return keep_effect(rhs, jsast::num(0.0));
    }
    if let Some(k) = const_i32(&rhs) {
        let s = (k as u32) & 31;
        if let Some(v) = const_i32(&lhs) {
            return jsast::num(f64::from(((v as u32) >> s) as i32));
        }
        if s == 0 {
            return lhs;
        }
        return jsast::binary(JsBinOp::UShr, lhs, jsast::num(f64::from(s)));
    }
    jsast::i32_wrap(jsast::binary(JsBinOp::UShr, lhs, rhs))
}

fn fold_shr_signed(lhs: Expr, rhs: Expr) -> Expr {
    match const_i32(&lhs) {
        Some(0) => return keep_effect(rhs, jsast::num(0.0)),
        Some(-1) => return keep_effect(rhs, jsast::num(-1.0)),
        _ => {}
    }
    if let Some(k) = const_i32(&rhs) {
        let s = (k as u32) & 31;
        if let Some(v) = const_i32(&lhs) {
            return jsast::num(f64::from(v >> s));
        }
        if s == 0 {
            return lhs;
        }
        return jsast::binary(JsBinOp::Shr, lhs, jsast::num(f64::from(s)));
    }
    jsast::binary(JsBinOp::Shr, lhs, rhs)
}

fn fold_bit_or_i32(lhs: Expr, rhs: Expr) -> Expr {
    match (const_i32(&lhs), const_i32(&rhs)) {
        (Some(0), _) => rhs,
        (_, Some(0)) => lhs,
        (Some(-1), _) => keep_effect(rhs, jsast::num(-1.0)),
        (_, Some(-1)) => keep_effect(lhs, jsast::num(-1.0)),
        (Some(a), Some(b)) => jsast::num(f64::from(a | b)),
        _ => jsast::binary(JsBinOp::BitOr, lhs, rhs),
    }
}

fn fold_cond_i32(cond: Expr, then_expr: Expr, else_expr: Expr) -> Expr {
    if let (Some(a), Some(b)) = (const_i32(&then_expr), const_i32(&else_expr)) {
        if a == b {
            return keep_effect(cond, then_expr);
        }
    }
    jsast::cond(cond, then_expr, else_expr)
}

/// Computes `(lo, hi)` for 64-bit left shift `(a << (amount & 63))`.
pub fn shl_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (al, ah): (Expr, Expr),
    shift_amount: Expr,
) -> (Expr, Expr) {
    if let Some(k) = const_i32(&shift_amount).map(|s| (s & 63) as u32) {
        if k == 0 {
            return (al, ah);
        }
        if let (Some(alo), Some(ahi)) = (const_i32(&al), const_i32(&ah)) {
            let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
            return literal_pair(u128::from(av.wrapping_shl(k)));
        }
        if k < 32 {
            if const_i32(&al) == Some(0) {
                return (jsast::num(0.0), fold_shl(ah, jsast::num(f64::from(k))));
            }
            let al = materialize(cx, stmts, al);
            let lo = fold_shl(al.clone(), jsast::num(f64::from(k)));
            let hi = fold_bit_or_i32(
                fold_shl(ah, jsast::num(f64::from(k))),
                fold_ushr_pos_shift(al, jsast::num(f64::from(32 - k))),
            );
            return (lo, hi);
        }
        if k == 32 {
            if !jsast::is_droppable(&ah) {
                let al = materialize(cx, stmts, al);
                stmts.push(Stmt::ExprStmt(ah));
                return (jsast::num(0.0), al);
            }
            return (jsast::num(0.0), al);
        }
        if !jsast::is_droppable(&ah) {
            let al = materialize(cx, stmts, al);
            stmts.push(Stmt::ExprStmt(ah));
            let hi = fold_shl(al, jsast::num(f64::from(k - 32)));
            return (jsast::num(0.0), hi);
        }
        let hi = fold_shl(al, jsast::num(f64::from(k - 32)));
        return (jsast::num(0.0), hi);
    }
    if const_i32(&al) == Some(0) && const_i32(&ah) == Some(0) {
        discard_effect(stmts, shift_amount);
        return (jsast::num(0.0), jsast::num(0.0));
    }
    let al = materialize(cx, stmts, al);
    let ah = materialize(cx, stmts, ah);
    let k = materialize(cx, stmts, mask_shift_63(shift_amount, true, false));
    let high_flag = jsast::binary(
        JsBinOp::StrictNe,
        jsast::binary(JsBinOp::BitAnd, k.clone(), jsast::num(32.0)),
        jsast::num(0.0),
    );
    let lo = fold_cond_i32(
        high_flag.clone(),
        jsast::num(0.0),
        fold_shl(al.clone(), k.clone()),
    );
    // `(al >>> 1) >>> (31 - k)` equals `al >>> (32 - k)` for `1..=31` and `0` when `k == 0`
    // because `(al >>> 1)` has only 31 significant bits, avoiding JS `x >>> 32 == x`.
    let al_shr1 = fold_ushr_pos_shift(al.clone(), jsast::num(1.0));
    let cross = fold_ushr_pos_shift(
        al_shr1,
        jsast::binary(JsBinOp::Sub, jsast::num(31.0), k.clone()),
    );
    let hi_lt32 = fold_bit_or_i32(fold_shl(ah, k.clone()), cross);
    let hi = fold_cond_i32(high_flag, fold_shl(al, k), hi_lt32);
    (lo, hi)
}

/// Computes `(lo, hi)` for 64-bit right shift (`>>` arithmetic if `signed`, `>>>` logical else).
pub fn shr_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    (al, ah): (Expr, Expr),
    shift_amount: Expr,
) -> (Expr, Expr) {
    let shift_hi = |expr: Expr, amt: Expr| {
        if signed {
            fold_shr_signed(expr, amt)
        } else {
            fold_ushr_i32(expr, amt)
        }
    };
    let fill_hi = |ah_expr: Expr| {
        if signed {
            fold_shr_signed(ah_expr, jsast::num(31.0))
        } else {
            jsast::num(0.0)
        }
    };

    if let Some(k) = const_i32(&shift_amount).map(|s| (s & 63) as u32) {
        if k == 0 {
            return (al, ah);
        }
        if let (Some(alo), Some(ahi)) = (const_i32(&al), const_i32(&ah)) {
            let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
            let shifted = if signed {
                (av as i64).wrapping_shr(k) as u64
            } else {
                av.wrapping_shr(k)
            };
            return literal_pair(u128::from(shifted));
        }
        if k < 32 {
            let ah = materialize(cx, stmts, ah);
            let lo = fold_bit_or_i32(
                fold_ushr_pos_shift(al, jsast::num(f64::from(k))),
                fold_shl(ah.clone(), jsast::num(f64::from(32 - k))),
            );
            let hi = shift_hi(ah, jsast::num(f64::from(k)));
            return (lo, hi);
        }
        discard_effect(stmts, al);
        if k == 32 {
            let ah = materialize(cx, stmts, ah);
            return (ah.clone(), fill_hi(ah));
        }
        let ah = materialize(cx, stmts, ah);
        let lo = shift_hi(ah.clone(), jsast::num(f64::from(k - 32)));
        let hi = fill_hi(ah);
        return (lo, hi);
    }

    if const_i32(&al) == Some(0) && const_i32(&ah) == Some(0) {
        discard_effect(stmts, shift_amount);
        return (jsast::num(0.0), jsast::num(0.0));
    }
    let al = materialize(cx, stmts, al);
    let ah = materialize(cx, stmts, ah);
    let k = materialize(cx, stmts, mask_shift_63(shift_amount, true, false));
    let high_flag = jsast::binary(
        JsBinOp::StrictNe,
        jsast::binary(JsBinOp::BitAnd, k.clone(), jsast::num(32.0)),
        jsast::num(0.0),
    );
    // `(ah << 1) << (31 - k)` equals `ah << (32 - k)` for `1..=31` and `0` when `k == 0`.
    let ah_shl1 = fold_shl(ah.clone(), jsast::num(1.0));
    let cross = fold_shl(
        ah_shl1,
        jsast::binary(JsBinOp::Sub, jsast::num(31.0), k.clone()),
    );
    let lo_lt32 = if const_i32(&cross) == Some(0) {
        fold_ushr_i32(al, k.clone())
    } else if const_i32(&al) == Some(0) {
        cross
    } else {
        jsast::binary(
            JsBinOp::BitOr,
            jsast::binary(JsBinOp::UShr, al, k.clone()),
            cross,
        )
    };
    let lo = fold_cond_i32(high_flag.clone(), shift_hi(ah.clone(), k.clone()), lo_lt32);
    let hi = fold_cond_i32(high_flag, fill_hi(ah.clone()), shift_hi(ah, k));
    (lo, hi)
}

/// Computes `(lo, hi)` for `rotate_left` or `rotate_right`.
pub fn rotate_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    left: bool,
    (al, ah): (Expr, Expr),
    shift_amount: Expr,
) -> (Expr, Expr) {
    if let Some(raw) = const_i32(&shift_amount) {
        let k = if left {
            (raw & 63) as u32
        } else {
            ((64 - (raw & 63)) & 63) as u32
        };
        if k == 0 {
            return (al, ah);
        }
        if let (Some(alo), Some(ahi)) = (const_i32(&al), const_i32(&ah)) {
            let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
            return literal_pair(u128::from(av.rotate_left(k)));
        }
        if k == 32 {
            return (ah, al);
        }
        let al = materialize(cx, stmts, al);
        let ah = materialize(cx, stmts, ah);
        let (a, b, r) = if k < 32 {
            (al, ah, k)
        } else {
            (ah, al, k - 32)
        };
        let lo = fold_bit_or_i32(
            fold_shl(a.clone(), jsast::num(f64::from(r))),
            fold_ushr_pos_shift(b.clone(), jsast::num(f64::from(32 - r))),
        );
        let hi = fold_bit_or_i32(
            fold_shl(b, jsast::num(f64::from(r))),
            fold_ushr_pos_shift(a, jsast::num(f64::from(32 - r))),
        );
        return (lo, hi);
    }

    if const_i32(&al) == Some(0) && const_i32(&ah) == Some(0) {
        discard_effect(stmts, shift_amount);
        return (jsast::num(0.0), jsast::num(0.0));
    }
    let al = materialize(cx, stmts, al);
    let ah = materialize(cx, stmts, ah);
    let raw_masked = mask_shift_63(shift_amount, true, false);
    let k = materialize(
        cx,
        stmts,
        if left {
            raw_masked
        } else {
            jsast::binary(JsBinOp::BitAnd, jsast::neg(raw_masked), jsast::num(63.0))
        },
    );
    let m = materialize(
        cx,
        stmts,
        jsast::binary(JsBinOp::BitAnd, k.clone(), jsast::num(31.0)),
    );
    let inv_m = materialize(
        cx,
        stmts,
        jsast::binary(JsBinOp::Sub, jsast::num(31.0), m.clone()),
    );
    let rot = |x: Expr, y: Expr| {
        let y_shr1 = fold_ushr_pos_shift(y, jsast::num(1.0));
        fold_bit_or_i32(
            fold_shl(x, m.clone()),
            fold_ushr_pos_shift(y_shr1, inv_m.clone()),
        )
    };
    let r_lo = materialize(cx, stmts, rot(al.clone(), ah.clone()));
    let r_hi = materialize(cx, stmts, rot(ah, al));
    let swap = jsast::binary(
        JsBinOp::StrictNe,
        jsast::binary(JsBinOp::BitAnd, k, jsast::num(32.0)),
        jsast::num(0.0),
    );
    let swap = materialize(cx, stmts, swap);
    let lo = fold_cond_i32(swap.clone(), r_hi.clone(), r_lo.clone());
    let hi = fold_cond_i32(swap, r_lo, r_hi);
    (lo, hi)
}

/// Computes a boolean comparison between two 64-bit `(lo, hi)` pairs.
pub fn cmp_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> Expr {
    if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
        let al_zero = const_i32(&al) == Some(0);
        let ah_zero = const_i32(&ah) == Some(0);
        let bl_zero = const_i32(&bl) == Some(0);
        let bh_zero = const_i32(&bh) == Some(0);
        if (bl_zero && bh_zero) || (al_zero && ah_zero) {
            let (xl, xh) = if bl_zero && bh_zero {
                (al, ah)
            } else {
                (bl, bh)
            };
            let cmp = if op == BinaryOp::Eq {
                JsBinOp::StrictEq
            } else {
                JsBinOp::StrictNe
            };
            return jsast::binary(cmp, jsast::binary(JsBinOp::BitOr, xl, xh), jsast::num(0.0));
        }
        let (cmp_op, join_op) = if op == BinaryOp::Eq {
            (JsBinOp::StrictEq, JsBinOp::And)
        } else {
            (JsBinOp::StrictNe, JsBinOp::Or)
        };
        return jsast::binary(
            join_op,
            jsast::binary(cmp_op, al, bl),
            jsast::binary(cmp_op, ah, bh),
        );
    }

    let ah = materialize(cx, stmts, ah);
    let bh = materialize(cx, stmts, bh);
    let js_ord = match op {
        BinaryOp::Lt => JsBinOp::Lt,
        BinaryOp::Le => JsBinOp::Le,
        BinaryOp::Gt => JsBinOp::Gt,
        BinaryOp::Ge => JsBinOp::Ge,
        _ => unreachable!(),
    };
    let hi_strict = match op {
        BinaryOp::Lt | BinaryOp::Le => JsBinOp::Lt,
        BinaryOp::Gt | BinaryOp::Ge => JsBinOp::Gt,
        _ => unreachable!(),
    };
    let hi_eq = jsast::binary(JsBinOp::StrictNe, ah.clone(), bh.clone());
    let hi_cmp = if signed {
        jsast::binary(hi_strict, ah, bh)
    } else {
        jsast::binary(hi_strict, jsast::u32_wrap(ah), jsast::u32_wrap(bh))
    };
    let lo_cmp = jsast::binary(js_ord, jsast::u32_wrap(al), jsast::u32_wrap(bl));
    jsast::cond(hi_eq, hi_cmp, lo_cmp)
}

/// Converts two 64-bit `(lo, hi)` pairs into `Ordering` variants (`[less, equal, greater]`).
pub fn three_way_ordering(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
    [less, equal, greater]: [Expr; 3],
) -> Expr {
    let al = materialize(cx, stmts, a.0);
    let ah = materialize(cx, stmts, a.1);
    let bl = materialize(cx, stmts, b.0);
    let bh = materialize(cx, stmts, b.1);
    let hi_lt = if signed {
        jsast::binary(JsBinOp::Lt, ah.clone(), bh.clone())
    } else {
        jsast::binary(
            JsBinOp::Lt,
            jsast::u32_wrap(ah.clone()),
            jsast::u32_wrap(bh.clone()),
        )
    };
    let lo_lt = jsast::binary(
        JsBinOp::Lt,
        jsast::u32_wrap(al.clone()),
        jsast::u32_wrap(bl.clone()),
    );
    jsast::cond(
        jsast::binary(JsBinOp::StrictNe, ah, bh),
        jsast::cond(hi_lt, less.clone(), greater.clone()),
        jsast::cond(
            jsast::binary(JsBinOp::StrictNe, al, bl),
            jsast::cond(lo_lt, less, greater),
            equal,
        ),
    )
}

/// Computes `-1 | 0 | 1` three-way ordering on two 64-bit `(lo, hi)` pairs.
#[allow(
    dead_code,
    reason = "i64 three-way ordering helper retained for lowering tests and extensions"
)]
pub fn three_way_sign_expr(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> Expr {
    let al = materialize(cx, stmts, al);
    let ah = materialize(cx, stmts, ah);
    let bl = materialize(cx, stmts, bl);
    let bh = materialize(cx, stmts, bh);
    let hi_lt = if signed {
        jsast::binary(JsBinOp::Lt, ah.clone(), bh.clone())
    } else {
        jsast::binary(
            JsBinOp::Lt,
            jsast::u32_wrap(ah.clone()),
            jsast::u32_wrap(bh.clone()),
        )
    };
    let lo_lt = jsast::binary(
        JsBinOp::Lt,
        jsast::u32_wrap(al.clone()),
        jsast::u32_wrap(bl.clone()),
    );
    jsast::cond(
        jsast::binary(JsBinOp::StrictNe, ah, bh),
        jsast::cond(hi_lt, jsast::num(-1.0), jsast::num(1.0)),
        jsast::cond(
            jsast::binary(JsBinOp::StrictNe, al, bl),
            jsast::cond(lo_lt, jsast::num(-1.0), jsast::num(1.0)),
            jsast::num(0.0),
        ),
    )
}

/// Computes `(lo, hi, ovf)` for `AddWithOverflow`, `SubWithOverflow`, or `MulWithOverflow`.
pub fn with_overflow_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> (Expr, Expr, Expr) {
    match op {
        BinaryOp::AddWithOverflow => {
            let al = materialize(cx, stmts, al);
            let ah = materialize(cx, stmts, ah);
            let bl = materialize(cx, stmts, bl);
            let bh = materialize(cx, stmts, bh);
            let (bind_lo, lo) =
                cx.temp(jsast::i32_wrap(jsast::binary(JsBinOp::Add, al.clone(), bl)));
            stmts.push(bind_lo);
            let (bind_c, c0) = cx.temp(jsast::cond(
                jsast::binary(
                    JsBinOp::Lt,
                    jsast::u32_wrap(lo.clone()),
                    jsast::u32_wrap(al),
                ),
                jsast::num(1.0),
                jsast::num(0.0),
            ));
            stmts.push(bind_c);
            let (bind_hi, hi) = cx.temp(jsast::i32_wrap(jsast::binary(
                JsBinOp::Add,
                jsast::binary(JsBinOp::Add, ah.clone(), bh.clone()),
                c0.clone(),
            )));
            stmts.push(bind_hi);
            let ovf = if signed {
                // `((ah ^ hi) & (bh ^ hi)) < 0`
                let ax = jsast::binary(JsBinOp::BitXor, ah, hi.clone());
                let bx = jsast::binary(JsBinOp::BitXor, bh, hi.clone());
                jsast::binary(
                    JsBinOp::Lt,
                    jsast::binary(JsBinOp::BitAnd, ax, bx),
                    jsast::num(0.0),
                )
            } else {
                // `(hi >>> 0) < (ah >>> 0) || (c0 !== 0 && bh === -1)`
                let hi_lt = jsast::binary(
                    JsBinOp::Lt,
                    jsast::u32_wrap(hi.clone()),
                    jsast::u32_wrap(ah),
                );
                let edge = jsast::binary(
                    JsBinOp::And,
                    jsast::binary(JsBinOp::StrictNe, c0, jsast::num(0.0)),
                    jsast::binary(JsBinOp::StrictEq, bh, jsast::num(-1.0)),
                );
                jsast::binary(JsBinOp::Or, hi_lt, edge)
            };
            (lo, hi, ovf)
        }
        BinaryOp::SubWithOverflow => {
            let al = materialize(cx, stmts, al);
            let ah = materialize(cx, stmts, ah);
            let bl = materialize(cx, stmts, bl);
            let bh = materialize(cx, stmts, bh);
            let (bind_lo, lo) = cx.temp(jsast::i32_wrap(jsast::binary(
                JsBinOp::Sub,
                al.clone(),
                bl.clone(),
            )));
            stmts.push(bind_lo);
            let (bind_b, b0) = cx.temp(jsast::cond(
                jsast::binary(JsBinOp::Lt, jsast::u32_wrap(al), jsast::u32_wrap(bl)),
                jsast::num(1.0),
                jsast::num(0.0),
            ));
            stmts.push(bind_b);
            let (bind_hi, hi) = cx.temp(jsast::i32_wrap(jsast::binary(
                JsBinOp::Sub,
                jsast::binary(JsBinOp::Sub, ah.clone(), bh.clone()),
                b0.clone(),
            )));
            stmts.push(bind_hi);
            let ovf = if signed {
                // `((ah ^ bh) & (ah ^ hi)) < 0`
                let ab = jsast::binary(JsBinOp::BitXor, ah.clone(), bh);
                let ah_hi = jsast::binary(JsBinOp::BitXor, ah, hi.clone());
                jsast::binary(
                    JsBinOp::Lt,
                    jsast::binary(JsBinOp::BitAnd, ab, ah_hi),
                    jsast::num(0.0),
                )
            } else {
                // `(ah >>> 0) < (bh >>> 0) || (b0 !== 0 && ah === bh)`
                let ah_lt = jsast::binary(
                    JsBinOp::Lt,
                    jsast::u32_wrap(ah.clone()),
                    jsast::u32_wrap(bh.clone()),
                );
                let edge = jsast::binary(
                    JsBinOp::And,
                    jsast::binary(JsBinOp::StrictNe, b0, jsast::num(0.0)),
                    jsast::binary(JsBinOp::StrictEq, ah, bh),
                );
                jsast::binary(JsBinOp::Or, ah_lt, edge)
            };
            (lo, hi, ovf)
        }
        BinaryOp::MulWithOverflow => {
            let call = jsast::call(
                jsast::id(HELPER_MUL_OVF),
                vec![al, ah, bl, bh, jsast::boolean(signed)],
            );
            let (bind_lo, lo) = cx.temp(call);
            stmts.push(bind_lo);
            let (bind_hi, hi) = cx.temp(jsast::id(HELPER_HI));
            stmts.push(bind_hi);
            let (bind_ovf, ovf) = cx.temp(jsast::id(HELPER_OVF));
            stmts.push(bind_ovf);
            (lo, hi, ovf)
        }
        _ => unreachable!(),
    }
}

/// Computes `(lo, hi)` for `saturating_add` / `saturating_sub`.
pub fn saturating_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    add: bool,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    let op = if add {
        BinaryOp::AddWithOverflow
    } else {
        BinaryOp::SubWithOverflow
    };
    let (lo, hi, ovf) = with_overflow_pair(cx, stmts, op, signed, a, b);
    let ovf = materialize(cx, stmts, ovf);
    let hi = materialize(cx, stmts, hi);
    if !signed {
        let sat = if add { -1.0 } else { 0.0 };
        return (
            jsast::cond(ovf.clone(), jsast::num(sat), lo),
            jsast::cond(ovf, jsast::num(sat), hi),
        );
    }
    // Signed overflow wrapped sign: `r_hi < 0` => positive overflow => `i64::MAX` `(-1, 2147483647)`.
    // `r_hi >= 0` => negative overflow => `i64::MIN` `(0, -2147483648)`.
    let sign_mask = materialize(
        cx,
        stmts,
        jsast::binary(JsBinOp::Shr, hi.clone(), jsast::num(31.0)),
    );
    let sat_lo = sign_mask.clone();
    let sat_hi = jsast::binary(JsBinOp::BitXor, sign_mask, jsast::num(f64::from(i32::MIN)));
    (
        jsast::cond(ovf.clone(), sat_lo, lo),
        jsast::cond(ovf, sat_hi, hi),
    )
}

/// 32-bit SWAR popcount of an arbitrary JS expression (consumed once into a temp).
fn ctpop32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Expr) -> Expr {
    let and = |l: Expr, mask: u32| jsast::binary(JsBinOp::BitAnd, l, jsast::num(f64::from(mask)));
    let ushr = |l: Expr, s: u32| jsast::binary(JsBinOp::UShr, l, jsast::num(f64::from(s)));
    let (bind, slot) = cx.temp(val);
    stmts.push(bind);
    stmts.push(jsast::assign_stmt(
        slot.clone(),
        jsast::binary(
            JsBinOp::Sub,
            slot.clone(),
            and(ushr(slot.clone(), 1), 0x5555_5555),
        ),
    ));
    stmts.push(jsast::assign_stmt(
        slot.clone(),
        jsast::binary(
            JsBinOp::Add,
            and(slot.clone(), 0x3333_3333),
            and(ushr(slot.clone(), 2), 0x3333_3333),
        ),
    ));
    stmts.push(jsast::assign_stmt(
        slot.clone(),
        and(
            jsast::binary(JsBinOp::Add, slot.clone(), ushr(slot.clone(), 4)),
            0x0f0f_0f0f,
        ),
    ));
    ushr(jsast::imul(slot, jsast::num(f64::from(0x0101_0101u32))), 24)
}

/// 32-bit byte swap returning signed `Int32`.
fn bswap32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Expr) -> Expr {
    let v = materialize(cx, stmts, val);
    let and = |l: Expr, mask: u32| jsast::binary(JsBinOp::BitAnd, l, jsast::num(f64::from(mask)));
    let ushr = |l: Expr, s: u32| jsast::binary(JsBinOp::UShr, l, jsast::num(f64::from(s)));
    let shl = |l: Expr, s: u32| jsast::binary(JsBinOp::Shl, l, jsast::num(f64::from(s)));
    let or = |l: Expr, r: Expr| jsast::binary(JsBinOp::BitOr, l, r);
    or(
        or(ushr(v.clone(), 24), and(ushr(v.clone(), 8), 0x0000_ff00)),
        or(and(shl(v.clone(), 8), 0x00ff_0000), shl(v, 24)),
    )
}

/// 32-bit bit reversal returning signed `Int32`.
fn bitreverse32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Expr) -> Expr {
    let and = |l: Expr, mask: u32| jsast::binary(JsBinOp::BitAnd, l, jsast::num(f64::from(mask)));
    let ushr = |l: Expr, s: u32| jsast::binary(JsBinOp::UShr, l, jsast::num(f64::from(s)));
    let shl = |l: Expr, s: u32| jsast::binary(JsBinOp::Shl, l, jsast::num(f64::from(s)));
    let or = |l: Expr, r: Expr| jsast::binary(JsBinOp::BitOr, l, r);
    let (bind, slot) = cx.temp(val);
    stmts.push(bind);
    let swap = |width: u32, pattern: u32| {
        or(
            and(ushr(slot.clone(), width), pattern),
            shl(and(slot.clone(), pattern), width),
        )
    };
    stmts.push(jsast::assign_stmt(slot.clone(), swap(1, 0x5555_5555)));
    stmts.push(jsast::assign_stmt(slot.clone(), swap(2, 0x3333_3333)));
    stmts.push(jsast::assign_stmt(slot.clone(), swap(4, 0x0f0f_0f0f)));
    stmts.push(jsast::assign_stmt(slot.clone(), swap(8, 0x00ff_00ff)));
    or(ushr(slot.clone(), 16), shl(slot, 16))
}

/// Scalar `u32` result of `ctlz` / `ctlz_nonzero` / `cttz` / `cttz_nonzero` / `ctpop`.
pub fn bit_count_intrinsic(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    (al, ah): (Expr, Expr),
) -> Expr {
    let clz = |x: Expr| jsast::call(jsast::member(jsast::id("Math"), "clz32"), vec![x]);
    match name {
        "ctlz" | "ctlz_nonzero" => {
            let ah = materialize(cx, stmts, ah);
            jsast::cond(
                jsast::binary(JsBinOp::StrictNe, ah.clone(), jsast::num(0.0)),
                clz(ah),
                jsast::binary(JsBinOp::Add, jsast::num(32.0), clz(al)),
            )
        }
        "cttz" | "cttz_nonzero" => {
            let al = materialize(cx, stmts, al);
            let ah = materialize(cx, stmts, ah);
            let low_lo = jsast::binary(JsBinOp::BitAnd, al.clone(), jsast::neg(al.clone()));
            let low_hi = jsast::binary(JsBinOp::BitAnd, ah.clone(), jsast::neg(ah.clone()));
            jsast::cond(
                jsast::binary(JsBinOp::StrictNe, al, jsast::num(0.0)),
                jsast::binary(JsBinOp::Sub, jsast::num(31.0), clz(low_lo)),
                jsast::cond(
                    jsast::binary(JsBinOp::StrictNe, ah, jsast::num(0.0)),
                    jsast::binary(JsBinOp::Sub, jsast::num(63.0), clz(low_hi)),
                    jsast::num(64.0),
                ),
            )
        }
        "ctpop" => jsast::binary(JsBinOp::Add, ctpop32(cx, stmts, al), ctpop32(cx, stmts, ah)),
        _ => unreachable!(),
    }
}

/// 64-bit pair result of `bswap` or `bitreverse`.
pub fn bit_permute_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    (al, ah): (Expr, Expr),
) -> (Expr, Expr) {
    match name {
        "bswap" => (bswap32(cx, stmts, ah), bswap32(cx, stmts, al)),
        "bitreverse" => (bitreverse32(cx, stmts, ah), bitreverse32(cx, stmts, al)),
        _ => unreachable!(),
    }
}

/// Widens a small integer / `bool` / `char` / `BigInt` (`i128`/`u128`) into `(lo, hi)`.
pub fn cast_to_i64_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    from_signed: bool,
    from_bits: u32,
    from_is_bool: bool,
    from_is_128: bool,
    val: Expr,
) -> (Expr, Expr) {
    if from_is_bool {
        let lo = bool_to_i32(val);
        return (lo, jsast::num(0.0));
    }
    if from_is_128 {
        let val = materialize(cx, stmts, val);
        return unpack_bigint_exprs(val);
    }
    let _ = from_bits;
    let lo = materialize(cx, stmts, jsast::i32_wrap(val));
    let hi = if from_signed {
        jsast::binary(JsBinOp::Shr, lo.clone(), jsast::num(31.0))
    } else {
        jsast::num(0.0)
    };
    (lo, hi)
}

/// Converts a 64-bit `(lo, hi)` pair into `f32` or `f64` with ZERO `BigInt` and without
/// `f64` intermediate double-rounding on `f32`.
pub fn i64_pair_to_float(signed: bool, float_bits: u32, (lo, hi): (Expr, Expr)) -> Expr {
    if float_bits == 32 {
        let helper = if signed {
            HELPER_I64_F32
        } else {
            HELPER_U64_F32
        };
        return jsast::call(jsast::id(helper), vec![lo, hi]);
    }
    let hi_num = if signed { hi } else { jsast::u32_wrap(hi) };
    let hi_scaled = jsast::binary(JsBinOp::Mul, hi_num, jsast::num(4294967296.0));
    jsast::binary(JsBinOp::Add, hi_scaled, jsast::u32_wrap(lo))
}

/// Converts an `f32`/`f64` expression into `(lo, hi)` using Rust saturating float-to-int rules.
pub fn float_to_i64_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    val: Expr,
) -> (Expr, Expr) {
    let call = jsast::call(jsast::id(HELPER_F2I), vec![val, jsast::boolean(signed)]);
    let (bind, lo) = cx.temp(call);
    stmts.push(bind);
    (lo, jsast::id(HELPER_HI))
}

/// Packs 8 byte (`u8`) expressions `[b0..b7]` (little endian) directly into signed `Int32` `(lo, hi)`.
pub fn pack_8_bytes(bytes: [Expr; 8]) -> (Expr, Expr) {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes;
    let mask_u8 = |e: Expr| -> Expr {
        if let Some(c) = const_i32(&e) {
            jsast::num(f64::from(c & 255))
        } else {
            jsast::binary(JsBinOp::BitAnd, e, jsast::num(255.0))
        }
    };
    let combine4 = |x0: Expr, x1: Expr, x2: Expr, x3: Expr| {
        let x0 = mask_u8(x0);
        let x1 = mask_u8(x1);
        let x2 = mask_u8(x2);
        let s1 = jsast::binary(JsBinOp::Shl, x1, jsast::num(8.0));
        let s2 = jsast::binary(JsBinOp::Shl, x2, jsast::num(16.0));
        let s3 = jsast::binary(JsBinOp::Shl, x3, jsast::num(24.0));
        let lo2 = jsast::binary(JsBinOp::BitOr, x0, s1);
        let hi2 = jsast::binary(JsBinOp::BitOr, s2, s3);
        jsast::binary(JsBinOp::BitOr, lo2, hi2)
    };
    (combine4(b0, b1, b2, b3), combine4(b4, b5, b6, b7))
}

/// Converts a `[u8; 8]` array expression into `(lo, hi)` with ZERO `BigInt` or `.slice()`.
pub fn bytes_expr_to_i64_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, arr: Expr) -> (Expr, Expr) {
    let arr = materialize(cx, stmts, arr);
    let idx = |i: usize| jsast::index(arr.clone(), jsast::num(i as f64));
    pack_8_bytes([
        idx(0),
        idx(1),
        idx(2),
        idx(3),
        idx(4),
        idx(5),
        idx(6),
        idx(7),
    ])
}

/// Converts a 64-bit `(lo, hi)` pair into a `[u8; 8]` array literal with ZERO `BigInt`.
pub fn i64_pair_to_bytes_expr(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    (lo, hi): (Expr, Expr),
) -> Expr {
    let lo = materialize(cx, stmts, lo);
    let hi = materialize(cx, stmts, hi);
    let extract = |word: &Expr, byte_idx: u32| {
        let shifted = if byte_idx == 0 {
            word.clone()
        } else {
            jsast::binary(
                JsBinOp::UShr,
                word.clone(),
                jsast::num(f64::from(byte_idx * 8)),
            )
        };
        if byte_idx == 3 {
            shifted
        } else {
            jsast::binary(JsBinOp::BitAnd, shifted, jsast::num(255.0))
        }
    };
    jsast::array(vec![
        extract(&lo, 0),
        extract(&lo, 1),
        extract(&lo, 2),
        extract(&lo, 3),
        extract(&hi, 0),
        extract(&hi, 1),
        extract(&hi, 2),
        extract(&hi, 3),
    ])
}

/// Bit-casts an `f64` expression to `(lo, hi)` via reusable 8-byte buffer views.
pub fn f64_to_bits_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Expr) -> (Expr, Expr) {
    let call = jsast::call(jsast::id(HELPER_F64_TO_BITS), vec![val]);
    let (bind, lo) = cx.temp(call);
    stmts.push(bind);
    (lo, jsast::id(HELPER_HI))
}

/// Bit-casts a 64-bit `(lo, hi)` pair back to `f64`.
pub fn bits_pair_to_f64((lo, hi): (Expr, Expr)) -> Expr {
    jsast::call(jsast::id(HELPER_BITS_TO_F64), vec![lo, hi])
}

/// Returns all helper [`LinkItem`]s needed to satisfy `referenced` (including transitive deps).
pub fn needed_helper_items(
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
) -> Vec<LinkItem> {
    let need = expand_needed_helpers(referenced);
    let mut out = Vec::new();
    for &name in HELPER_NAMES {
        if !need.contains(name) || existing.contains(&JsName::new(name.to_owned())) {
            continue;
        }
        let item = static_helper(name, &need, existing)
            .or_else(|| mul_helpers(name))
            .or_else(|| div_rem_helpers(name))
            .or_else(|| float_conv_helpers(name))
            .unwrap_or_else(|| unreachable!("unhandled i64 helper `{name}`"));
        out.push(item);
    }
    out
}

fn expand_needed_helpers(referenced: &BTreeSet<JsName>) -> BTreeSet<&'static str> {
    let mut need: BTreeSet<&'static str> = BTreeSet::new();
    for name in HELPER_NAMES {
        if referenced.contains(&JsName::new((*name).to_owned())) {
            need.insert(*name);
        }
    }
    if need.contains(HELPER_SDIV)
        || need.contains(HELPER_UDIV)
        || need.contains(HELPER_SREM)
        || need.contains(HELPER_UREM)
    {
        need.insert(HELPER_DIV);
    }
    if need.contains(HELPER_SDIVREM) || need.contains(HELPER_UDIVREM) {
        need.insert(HELPER_DIVREM);
    }
    if need.contains(HELPER_MUL)
        || need.contains(HELPER_MUL_OVF)
        || need.contains(HELPER_DIV)
        || need.contains(HELPER_DIVREM)
        || need.contains(HELPER_F2I)
        || need.contains(HELPER_F64_TO_BITS)
    {
        need.insert(HELPER_HI);
    }
    if need.contains(HELPER_DIVREM) {
        need.insert(HELPER_RL);
        need.insert(HELPER_RH);
    }
    if need.contains(HELPER_MUL_OVF) {
        need.insert(HELPER_OVF);
    }
    if need.contains(HELPER_F64_TO_BITS) || need.contains(HELPER_BITS_TO_F64) {
        need.insert(HELPER_F64_VIEW);
        need.insert(HELPER_I32_VIEW);
    }
    if need.contains(HELPER_I32_VIEW) {
        need.insert(HELPER_F64_VIEW);
    }
    need
}

fn synth_i64_item(
    name: &'static str,
    kind: ItemKind,
    refs: &[&'static str],
    js: String,
) -> LinkItem {
    LinkItem {
        js,
        name: JsName::new(name.to_owned()),
        kind,
        refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "i64 scalar-pair runtime helper".to_owned(),
        crate_name: "generated".to_owned(),
        order: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn synth_i64_helper(
    name: &'static str,
    refs: &[&'static str],
    params: &str,
    body_js: String,
) -> LinkItem {
    synth_i64_item(
        name,
        ItemKind::Fn,
        refs,
        format!("\nfunction {name}({params}) {{\n{body_js}}}\n"),
    )
}

fn active_writers(
    writers: &[&'static str],
    need: &BTreeSet<&'static str>,
    existing: &BTreeSet<JsName>,
) -> Vec<&'static str> {
    writers
        .iter()
        .copied()
        .filter(|w| need.contains(w) && !existing.contains(&JsName::new((*w).to_owned())))
        .collect()
}

fn static_helper(
    name: &'static str,
    need: &BTreeSet<&'static str>,
    existing: &BTreeSet<JsName>,
) -> Option<LinkItem> {
    // Co-locate shared mutable static registers with every active writer function so ESM chunk
    // splitting never separates a writer from its `let` binding (ESM imports are read-only).
    match name {
        HELPER_HI => {
            let writers = active_writers(
                &[
                    HELPER_MUL,
                    HELPER_MUL_OVF,
                    HELPER_DIV,
                    HELPER_DIVREM,
                    HELPER_SDIV,
                    HELPER_UDIV,
                    HELPER_SREM,
                    HELPER_UREM,
                    HELPER_SDIVREM,
                    HELPER_UDIVREM,
                    HELPER_F2I,
                    HELPER_F64_TO_BITS,
                ],
                need,
                existing,
            );
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("\nlet {HELPER_HI} = 0;\n"),
            ))
        }
        HELPER_OVF => {
            let writers = active_writers(&[HELPER_MUL_OVF], need, existing);
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("\nlet {HELPER_OVF} = false;\n"),
            ))
        }
        HELPER_RL => {
            let writers = active_writers(
                &[HELPER_DIVREM, HELPER_SDIVREM, HELPER_UDIVREM],
                need,
                existing,
            );
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("\nlet {HELPER_RL} = 0;\n"),
            ))
        }
        HELPER_RH => {
            let writers = active_writers(
                &[HELPER_DIVREM, HELPER_SDIVREM, HELPER_UDIVREM],
                need,
                existing,
            );
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("\nlet {HELPER_RH} = 0;\n"),
            ))
        }
        HELPER_F64_VIEW => Some(synth_i64_item(
            name,
            ItemKind::Static,
            &[],
            format!("\nconst {HELPER_F64_VIEW} = new Float64Array(new ArrayBuffer(8));\n"),
        )),
        HELPER_I32_VIEW => Some(synth_i64_item(
            name,
            ItemKind::Static,
            &[HELPER_F64_VIEW],
            format!("\nconst {HELPER_I32_VIEW} = new Int32Array({HELPER_F64_VIEW}.buffer);\n"),
        )),
        _ => None,
    }
}

fn mul_helpers(name: &'static str) -> Option<LinkItem> {
    match name {
        HELPER_MUL => Some(synth_i64_helper(
            name,
            &[HELPER_HI],
            "al, ah, bl, bh",
            format!(
                "  const a0 = al & 65535, a1 = (al >>> 16) | 0;\n  \
                 const b0 = bl & 65535, b1 = (bl >>> 16) | 0;\n  \
                 const p00 = Math.imul(a0, b0);\n  \
                 const v = (((p00 >>> 16) | 0) + Math.imul(a1, b0)) | 0;\n  \
                 const f = ((v & 65535) + Math.imul(a0, b1)) | 0;\n  \
                 {HELPER_HI} = (((Math.imul(ah, bl) + Math.imul(a1, b1)) | 0) + Math.imul(al, bh) + (v >>> 16) + (f >>> 16)) | 0;\n  \
                 return (p00 & 65535) | (f << 16);\n"
            ),
        )),
        HELPER_MUL_OVF => Some(synth_i64_helper(
            name,
            &[HELPER_HI, HELPER_OVF],
            "al, ah, bl, bh, signed",
            format!(
                "  let negA = false, negB = false, ual = al, uah = ah, ubl = bl, ubh = bh;\n  \
                 if (signed) {{\n    \
                   if (ah < 0) {{ negA = true; ual = (-al) | 0; uah = (~ah + (ual === 0 ? 1 : 0)) | 0; }}\n    \
                   if (bh < 0) {{ negB = true; ubl = (-bl) | 0; ubh = (~bh + (ubl === 0 ? 1 : 0)) | 0; }}\n  \
                 }}\n  \
                 const a0 = ual & 65535, a1 = (ual >>> 16) | 0;\n  \
                 const b0 = ubl & 65535, b1 = (ubl >>> 16) | 0;\n  \
                 const p00 = Math.imul(a0, b0);\n  \
                 const v = (((p00 >>> 16) | 0) + Math.imul(a1, b0)) | 0;\n  \
                 const f = ((v & 65535) + Math.imul(a0, b1)) | 0;\n  \
                 let lo = (p00 & 65535) | (f << 16);\n  \
                 const crossHi = (uah >>> 0) * (ubl >>> 0) + (ual >>> 0) * (ubh >>> 0) + a1 * b1 + (v >>> 16) + (f >>> 16);\n  \
                 let hi = (((Math.imul(uah, ubl) + Math.imul(a1, b1)) | 0) + Math.imul(ual, ubh) + (v >>> 16) + (f >>> 16)) | 0;\n  \
                 const uovf = (uah !== 0 && ubh !== 0) || crossHi > 4294967295;\n  \
                 if (signed) {{\n    \
                   const negRes = negA !== negB;\n    \
                   {HELPER_OVF} = uovf || (negRes ? (hi < 0 && (lo !== 0 || hi !== -2147483648)) : hi < 0);\n    \
                   if (negRes) {{ lo = (-lo) | 0; hi = (~hi + (lo === 0 ? 1 : 0)) | 0; }}\n  \
                 }} else {{\n    \
                   {HELPER_OVF} = uovf;\n  \
                 }}\n  \
                 {HELPER_HI} = hi;\n  \
                 return lo;\n"
            ),
        )),
        _ => None,
    }
}

fn div_rem_helpers(name: &'static str) -> Option<LinkItem> {
    match name {
        HELPER_DIV => Some(div_generic_helper()),
        HELPER_DIVREM => Some(divrem_generic_helper()),
        HELPER_SDIV | HELPER_UDIV | HELPER_SREM | HELPER_UREM => div_specialized_helpers(name),
        HELPER_SDIVREM | HELPER_UDIVREM => divrem_specialized_helpers(name),
        _ => None,
    }
}

fn div_generic_helper() -> LinkItem {
    synth_i64_helper(
        HELPER_DIV,
        &[HELPER_HI],
        "al, ah, bl, bh, signed, rem",
        format!(
            "  if (!signed && (ah | bh) === 0 && bl !== 0) {{\n    \
               const u = al >>> 0, v = bl >>> 0;\n    \
               {HELPER_HI} = 0;\n    \
               return rem ? (u % v) | 0 : ((u / v) >>> 0) | 0;\n  \
             }}\n  \
             if (signed && ah === (al >> 31) && bh === (bl >> 31) && (al !== -2147483648 || bl !== -1)) {{\n    \
               const r = rem ? (al % bl) | 0 : (al / bl) | 0;\n    \
               {HELPER_HI} = r >> 31;\n    \
               return r;\n  \
             }}\n  \
             if (signed && ((ah + 2097152) >>> 0) < 4194304 && ((bh + 2097152) >>> 0) < 4194304) {{\n    \
               const fa = ah * 4294967296 + (al >>> 0), fb = bh * 4294967296 + (bl >>> 0);\n    \
               const q = Math.trunc(fa / fb);\n    \
               const v = rem ? fa - q * fb : q;\n    \
               {HELPER_HI} = Math.floor(v / 4294967296) | 0;\n    \
               return v | 0;\n  \
             }}\n  \
             if (!signed && (ah >>> 0) < 2097152 && (bh >>> 0) < 2097152) {{\n    \
               const fa = (ah >>> 0) * 4294967296 + (al >>> 0), fb = (bh >>> 0) * 4294967296 + (bl >>> 0);\n    \
               const q = Math.floor(fa / fb);\n    \
               const v = rem ? fa - q * fb : q;\n    \
               {HELPER_HI} = Math.floor(v / 4294967296) | 0;\n    \
               return v | 0;\n  \
             }}\n  \
             let negA = false, negB = false;\n  \
             if (signed) {{\n    \
               if (ah < 0) {{ negA = true; al = (-al) | 0; ah = (~ah + (al === 0 ? 1 : 0)) | 0; }}\n    \
               if (bh < 0) {{ negB = true; bl = (-bl) | 0; bh = (~bh + (bl === 0 ? 1 : 0)) | 0; }}\n  \
             }}\n  \
             const ual = al >>> 0, uah = ah >>> 0, ubl = bl >>> 0, ubh = bh >>> 0;\n  \
             let ql = 0, qh = 0, rl = 0, rh = 0;\n  \
             if (ubh === 0) {{\n    \
               if (uah === 0) {{\n      \
                 if (rem) rl = ual % ubl; else ql = (ual / ubl) >>> 0;\n    \
               }} else if (ubl <= 2097152) {{\n      \
                 qh = (uah / ubl) >>> 0;\n      \
                 const mid = (uah - qh * ubl) * 4294967296 + ual;\n      \
                 ql = (mid / ubl) >>> 0;\n      \
                 if (rem) rl = (mid - ql * ubl) >>> 0;\n    \
               }} else {{\n      \
                 qh = (uah / ubl) >>> 0;\n      \
                 const r0 = uah - qh * ubl;\n      \
                 let est = Math.floor((r0 * 4294967296 + ual) / ubl);\n      \
                 if (est > 4294967295) est = 4294967295;\n      \
                 const t0 = est * (ubl & 65535);\n      \
                 const t1 = est * (ubl >>> 16) + Math.floor(t0 / 65536);\n      \
                 let plo = ((t1 & 65535) * 65536 + (t0 & 65535)) >>> 0;\n      \
                 let phi = Math.floor(t1 / 65536);\n      \
                 while (phi > r0 || (phi === r0 && plo > ual)) {{\n        \
                   est--;\n        \
                   if (plo < ubl) phi--;\n        \
                   plo = (plo - ubl) >>> 0;\n      \
                 }}\n      \
                 let rlo = (ual - plo) >>> 0;\n      \
                 let rhi = r0 - phi - (ual < plo ? 1 : 0);\n      \
                 while (rhi > 0 || rlo >= ubl) {{\n        \
                   est++;\n        \
                   if (rlo < ubl) rhi--;\n        \
                   rlo = (rlo - ubl) >>> 0;\n      \
                 }}\n      \
                 ql = est >>> 0;\n      \
                 rl = rlo;\n    \
               }}\n  \
             }} else if (ubh > uah || (ubh === uah && ubl > ual)) {{\n    \
               rl = ual; rh = uah;\n  \
             }} else if (uah < 2097152 && ubh < 2097152) {{\n    \
               const fa = uah * 4294967296 + ual;\n    \
               const fb = ubh * 4294967296 + ubl;\n    \
               const q = Math.floor(fa / fb);\n    \
               if (rem) {{\n      \
                 const r = fa - q * fb;\n      \
                 rh = Math.floor(r / 4294967296) >>> 0;\n      \
                 rl = (r - rh * 4294967296) >>> 0;\n    \
               }} else {{\n      \
                 ql = q >>> 0;\n    \
               }}\n  \
             }} else {{\n    \
               const fa = uah * 4294967296 + ual;\n    \
               const fb = ubh * 4294967296 + ubl;\n    \
               let est = Math.floor(fa / fb);\n    \
               if (est > 4294967295) est = 4294967295;\n    \
               const t0 = est * (ubl & 65535);\n    \
               const t1 = est * (ubl >>> 16) + Math.floor(t0 / 65536);\n    \
               let plo = ((t1 & 65535) * 65536 + (t0 & 65535)) >>> 0;\n    \
               let phi = est * ubh + Math.floor(t1 / 65536);\n    \
               while (phi > uah || (phi === uah && plo > ual)) {{\n      \
                 est--;\n      \
                 const b = plo < ubl ? 1 : 0;\n      \
                 plo = (plo - ubl) >>> 0;\n      \
                 phi -= ubh + b;\n    \
               }}\n    \
               let rlo = (ual - plo) >>> 0;\n    \
               let rhi = uah - phi - (ual < plo ? 1 : 0);\n    \
               while (rhi > ubh || (rhi === ubh && rlo >= ubl)) {{\n      \
                 est++;\n      \
                 const b = rlo < ubl ? 1 : 0;\n      \
                 rlo = (rlo - ubl) >>> 0;\n      \
                 rhi -= ubh + b;\n    \
               }}\n    \
               ql = est >>> 0;\n    \
               rl = rlo;\n    \
               rh = rhi >>> 0;\n  \
             }}\n  \
             let lo = (rem ? rl : ql) | 0;\n  \
             let hi = (rem ? rh : qh) | 0;\n  \
             if (signed && (rem ? negA : negA !== negB)) {{\n    \
               lo = (-lo) | 0;\n    \
               hi = (~hi + (lo === 0 ? 1 : 0)) | 0;\n  \
             }}\n  \
             {HELPER_HI} = hi;\n  \
             return lo;\n"
        ),
    )
}

fn divrem_generic_helper() -> LinkItem {
    synth_i64_helper(
        HELPER_DIVREM,
        &[HELPER_HI, HELPER_RL, HELPER_RH],
        "al, ah, bl, bh, signed",
        format!(
            "  if (!signed && (ah | bh) === 0 && bl !== 0) {{\n    \
               const u = al >>> 0, v = bl >>> 0;\n    \
               const q = (u / v) >>> 0;\n    \
               {HELPER_HI} = 0;\n    \
               {HELPER_RL} = (u - q * v) | 0;\n    \
               {HELPER_RH} = 0;\n    \
               return q | 0;\n  \
             }}\n  \
             if (signed && ah === (al >> 31) && bh === (bl >> 31) && (al !== -2147483648 || bl !== -1)) {{\n    \
               const q = (al / bl) | 0;\n    \
               const r = (al - Math.imul(q, bl)) | 0;\n    \
               {HELPER_HI} = q >> 31;\n    \
               {HELPER_RL} = r;\n    \
               {HELPER_RH} = r >> 31;\n    \
               return q;\n  \
             }}\n  \
             if (signed && ((ah + 2097152) >>> 0) < 4194304 && ((bh + 2097152) >>> 0) < 4194304) {{\n    \
               const fa = ah * 4294967296 + (al >>> 0), fb = bh * 4294967296 + (bl >>> 0);\n    \
               const q = Math.trunc(fa / fb);\n    \
               const r = fa - q * fb;\n    \
               {HELPER_HI} = Math.floor(q / 4294967296) | 0;\n    \
               {HELPER_RL} = r | 0;\n    \
               {HELPER_RH} = Math.floor(r / 4294967296) | 0;\n    \
               return q | 0;\n  \
             }}\n  \
             if (!signed && (ah >>> 0) < 2097152 && (bh >>> 0) < 2097152) {{\n    \
               const fa = (ah >>> 0) * 4294967296 + (al >>> 0), fb = (bh >>> 0) * 4294967296 + (bl >>> 0);\n    \
               const q = Math.floor(fa / fb);\n    \
               const r = fa - q * fb;\n    \
               {HELPER_HI} = Math.floor(q / 4294967296) | 0;\n    \
               {HELPER_RL} = r | 0;\n    \
               {HELPER_RH} = Math.floor(r / 4294967296) | 0;\n    \
               return q | 0;\n  \
             }}\n  \
             let negA = false, negB = false;\n  \
             if (signed) {{\n    \
               if (ah < 0) {{ negA = true; al = (-al) | 0; ah = (~ah + (al === 0 ? 1 : 0)) | 0; }}\n    \
               if (bh < 0) {{ negB = true; bl = (-bl) | 0; bh = (~bh + (bl === 0 ? 1 : 0)) | 0; }}\n  \
             }}\n  \
             const ual = al >>> 0, uah = ah >>> 0, ubl = bl >>> 0, ubh = bh >>> 0;\n  \
             let ql = 0, qh = 0, rl = 0, rh = 0;\n  \
             if (ubh === 0) {{\n    \
               if (uah === 0) {{\n      \
                 ql = (ual / ubl) >>> 0;\n      \
                 rl = (ual - ql * ubl) >>> 0;\n    \
               }} else if (ubl <= 2097152) {{\n      \
                 qh = (uah / ubl) >>> 0;\n      \
                 const mid = (uah - qh * ubl) * 4294967296 + ual;\n      \
                 ql = (mid / ubl) >>> 0;\n      \
                 rl = (mid - ql * ubl) >>> 0;\n    \
               }} else {{\n      \
                 qh = (uah / ubl) >>> 0;\n      \
                 const r0 = uah - qh * ubl;\n      \
                 let est = Math.floor((r0 * 4294967296 + ual) / ubl);\n      \
                 if (est > 4294967295) est = 4294967295;\n      \
                 const t0 = est * (ubl & 65535);\n      \
                 const t1 = est * (ubl >>> 16) + Math.floor(t0 / 65536);\n      \
                 let plo = ((t1 & 65535) * 65536 + (t0 & 65535)) >>> 0;\n      \
                 let phi = Math.floor(t1 / 65536);\n      \
                 while (phi > r0 || (phi === r0 && plo > ual)) {{\n        \
                   est--;\n        \
                   if (plo < ubl) phi--;\n        \
                   plo = (plo - ubl) >>> 0;\n      \
                 }}\n      \
                 let rlo = (ual - plo) >>> 0;\n      \
                 let rhi = r0 - phi - (ual < plo ? 1 : 0);\n      \
                 while (rhi > 0 || rlo >= ubl) {{\n        \
                   est++;\n        \
                   if (rlo < ubl) rhi--;\n        \
                   rlo = (rlo - ubl) >>> 0;\n      \
                 }}\n      \
                 ql = est >>> 0;\n      \
                 rl = rlo;\n    \
               }}\n  \
             }} else if (ubh > uah || (ubh === uah && ubl > ual)) {{\n    \
               rl = ual; rh = uah;\n  \
             }} else if (uah < 2097152 && ubh < 2097152) {{\n    \
               const fa = uah * 4294967296 + ual;\n    \
               const fb = ubh * 4294967296 + ubl;\n    \
               const q = Math.floor(fa / fb);\n    \
               ql = q >>> 0;\n    \
               const r = fa - q * fb;\n    \
               rh = Math.floor(r / 4294967296) >>> 0;\n    \
               rl = (r - rh * 4294967296) >>> 0;\n  \
             }} else {{\n    \
               const fa = uah * 4294967296 + ual;\n    \
               const fb = ubh * 4294967296 + ubl;\n    \
               let est = Math.floor(fa / fb);\n    \
               if (est > 4294967295) est = 4294967295;\n    \
               const t0 = est * (ubl & 65535);\n    \
               const t1 = est * (ubl >>> 16) + Math.floor(t0 / 65536);\n    \
               let plo = ((t1 & 65535) * 65536 + (t0 & 65535)) >>> 0;\n    \
               let phi = est * ubh + Math.floor(t1 / 65536);\n    \
               while (phi > uah || (phi === uah && plo > ual)) {{\n      \
                 est--;\n      \
                 const b = plo < ubl ? 1 : 0;\n      \
                 plo = (plo - ubl) >>> 0;\n      \
                 phi -= ubh + b;\n    \
               }}\n    \
               let rlo = (ual - plo) >>> 0;\n    \
               let rhi = uah - phi - (ual < plo ? 1 : 0);\n    \
               while (rhi > ubh || (rhi === ubh && rlo >= ubl)) {{\n      \
                 est++;\n      \
                 const b = rlo < ubl ? 1 : 0;\n      \
                 rlo = (rlo - ubl) >>> 0;\n      \
                 rhi -= ubh + b;\n    \
               }}\n    \
               ql = est >>> 0;\n    \
               rl = rlo;\n    \
               rh = rhi >>> 0;\n  \
             }}\n  \
             let qlo = ql | 0, qhi = qh | 0, rlo = rl | 0, rhi = rh | 0;\n  \
             if (signed) {{\n    \
               if (negA !== negB) {{\n      \
                 qlo = (-qlo) | 0;\n      \
                 qhi = (~qhi + (qlo === 0 ? 1 : 0)) | 0;\n    \
               }}\n    \
               if (negA) {{\n      \
                 rlo = (-rlo) | 0;\n      \
                 rhi = (~rhi + (rlo === 0 ? 1 : 0)) | 0;\n    \
               }}\n  \
             }}\n  \
             {HELPER_HI} = qhi;\n  \
             {HELPER_RL} = rlo;\n  \
             {HELPER_RH} = rhi;\n  \
             return qlo;\n"
        ),
    )
}

fn div_specialized_helpers(name: &'static str) -> Option<LinkItem> {
    let body = match name {
        HELPER_SDIV => format!(
            "  if (bh === 0 && bl > 0 && bl <= 2097152) {{\n    \
               const m = ah >> 31;\n    \
               const sal = ((al ^ m) - m) | 0;\n    \
               const sah = ((ah ^ m) + ((sal === 0 ? 1 : 0) & m)) >>> 0;\n    \
               const inv = 1 / bl;\n    \
               let qh = (sah * inv) | 0;\n    \
               let rh = (sah - Math.imul(qh, bl)) | 0;\n    \
               if (rh < 0) {{ qh = (qh - 1) | 0; rh = (rh + bl) | 0; }} else if (rh >= bl) {{ qh = (qh + 1) | 0; rh = (rh - bl) | 0; }}\n    \
               const mid = rh * 4294967296 + (sal >>> 0);\n    \
               let ql = (mid * inv) | 0;\n    \
               const rl = (sal - Math.imul(ql, bl)) | 0;\n    \
               if (rl < 0) ql = (ql - 1) | 0; else if (rl >= bl) ql = (ql + 1) | 0;\n    \
               const lo = ((ql ^ m) - m) | 0;\n    \
               {HELPER_HI} = ((qh ^ m) + ((lo === 0 ? 1 : 0) & m)) | 0;\n    \
               return lo;\n  \
             }}\n  \
             if (ah === (al >> 31) && bh === (bl >> 31) && (al !== -2147483648 || bl !== -1)) {{\n    \
               const q = (al / bl) | 0;\n    \
               {HELPER_HI} = q >> 31;\n    \
               return q;\n  \
             }}\n  \
             return {HELPER_DIV}(al, ah, bl, bh, true, false);\n"
        ),
        HELPER_UDIV => format!(
            "  if (bh === 0 && bl !== 0) {{\n    \
               const v = bl >>> 0;\n    \
               if (ah === 0) {{ {HELPER_HI} = 0; return ((al >>> 0) / v) | 0; }}\n    \
               if (v <= 2097152) {{\n      \
                 const inv = 1 / v;\n      \
                 const uh = ah >>> 0;\n      \
                 let qh = (uh * inv) | 0;\n      \
                 let rh = (uh - Math.imul(qh, v)) | 0;\n      \
                 if (rh < 0) {{ qh = (qh - 1) | 0; rh = (rh + v) | 0; }} else if (rh >= v) {{ qh = (qh + 1) | 0; rh = (rh - v) | 0; }}\n      \
                 const mid = rh * 4294967296 + (al >>> 0);\n      \
                 let ql = (mid * inv) | 0;\n      \
                 const rl = (al - Math.imul(ql, v)) | 0;\n      \
                 if (rl < 0) ql = (ql - 1) | 0; else if (rl >= v) ql = (ql + 1) | 0;\n      \
                 {HELPER_HI} = qh;\n      \
                 return ql;\n    \
               }}\n  \
             }}\n  \
             return {HELPER_DIV}(al, ah, bl, bh, false, false);\n"
        ),
        HELPER_SREM => format!(
            "  if (bh === 0 && bl > 0 && bl <= 2097152) {{\n    \
               const m = ah >> 31;\n    \
               const sal = ((al ^ m) - m) | 0;\n    \
               const sah = ((ah ^ m) + ((sal === 0 ? 1 : 0) & m)) >>> 0;\n    \
               const inv = 1 / bl;\n    \
               let qh = (sah * inv) | 0;\n    \
               let rh = (sah - Math.imul(qh, bl)) | 0;\n    \
               if (rh < 0) {{ rh = (rh + bl) | 0; }} else if (rh >= bl) {{ rh = (rh - bl) | 0; }}\n    \
               const mid = rh * 4294967296 + (sal >>> 0);\n    \
               const ql = (mid * inv) | 0;\n    \
               let r = (sal - Math.imul(ql, bl)) | 0;\n    \
               if (r < 0) r = (r + bl) | 0; else if (r >= bl) r = (r - bl) | 0;\n    \
               const lo = ((r ^ m) - m) | 0;\n    \
               {HELPER_HI} = lo >> 31;\n    \
               return lo;\n  \
             }}\n  \
             if (ah === (al >> 31) && bh === (bl >> 31) && (al !== -2147483648 || bl !== -1)) {{\n    \
               const r = (al % bl) | 0;\n    \
               {HELPER_HI} = r >> 31;\n    \
               return r;\n  \
             }}\n  \
             return {HELPER_DIV}(al, ah, bl, bh, true, true);\n"
        ),
        HELPER_UREM => format!(
            "  if (bh === 0 && bl !== 0) {{\n    \
               const v = bl >>> 0;\n    \
               if (ah === 0) {{ {HELPER_HI} = 0; return ((al >>> 0) % v) | 0; }}\n    \
               if (v <= 2097152) {{\n      \
                 const inv = 1 / v;\n      \
                 const uh = ah >>> 0;\n      \
                 let qh = (uh * inv) | 0;\n      \
                 let rh = (uh - Math.imul(qh, v)) | 0;\n      \
                 if (rh < 0) rh = (rh + v) | 0; else if (rh >= v) rh = (rh - v) | 0;\n      \
                 const mid = rh * 4294967296 + (al >>> 0);\n      \
                 const ql = (mid * inv) | 0;\n      \
                 let r = (al - Math.imul(ql, v)) | 0;\n      \
                 if (r < 0) r = (r + v) | 0; else if (r >= v) r = (r - v) | 0;\n      \
                 {HELPER_HI} = 0;\n      \
                 return r;\n    \
               }}\n  \
             }}\n  \
             return {HELPER_DIV}(al, ah, bl, bh, false, true);\n"
        ),
        _ => return None,
    };
    Some(synth_i64_helper(
        name,
        &[HELPER_HI, HELPER_DIV],
        "al, ah, bl, bh",
        body,
    ))
}

fn divrem_specialized_helpers(name: &'static str) -> Option<LinkItem> {
    let body = match name {
        HELPER_SDIVREM => format!(
            "  if (bh === 0 && bl > 0 && bl <= 2097152) {{\n    \
               const m = ah >> 31;\n    \
               const sal = ((al ^ m) - m) | 0;\n    \
               const sah = ((ah ^ m) + ((sal === 0 ? 1 : 0) & m)) >>> 0;\n    \
               const inv = 1 / bl;\n    \
               let qh = (sah * inv) | 0;\n    \
               let rh = (sah - Math.imul(qh, bl)) | 0;\n    \
               if (rh < 0) {{ qh = (qh - 1) | 0; rh = (rh + bl) | 0; }} else if (rh >= bl) {{ qh = (qh + 1) | 0; rh = (rh - bl) | 0; }}\n    \
               const mid = rh * 4294967296 + (sal >>> 0);\n    \
               let ql = (mid * inv) | 0;\n    \
               let r = (sal - Math.imul(ql, bl)) | 0;\n    \
               if (r < 0) {{ ql = (ql - 1) | 0; r = (r + bl) | 0; }} else if (r >= bl) {{ ql = (ql + 1) | 0; r = (r - bl) | 0; }}\n    \
               const rlo = ((r ^ m) - m) | 0;\n    \
               const qlo = ((ql ^ m) - m) | 0;\n    \
               {HELPER_HI} = ((qh ^ m) + ((qlo === 0 ? 1 : 0) & m)) | 0;\n    \
               {HELPER_RL} = rlo;\n    \
               {HELPER_RH} = rlo >> 31;\n    \
               return qlo;\n  \
             }}\n  \
             if (ah === (al >> 31) && bh === (bl >> 31) && (al !== -2147483648 || bl !== -1)) {{\n    \
               const q = (al / bl) | 0;\n    \
               const r = (al - Math.imul(q, bl)) | 0;\n    \
               {HELPER_HI} = q >> 31;\n    \
               {HELPER_RL} = r;\n    \
               {HELPER_RH} = r >> 31;\n    \
               return q;\n  \
             }}\n  \
             return {HELPER_DIVREM}(al, ah, bl, bh, true);\n"
        ),
        HELPER_UDIVREM => format!(
            "  if (bh === 0 && bl !== 0) {{\n    \
               const v = bl >>> 0;\n    \
               if ((v & (v - 1)) === 0) {{\n      \
                 const s = 31 - Math.clz32(v);\n      \
                 {HELPER_RL} = al & (v - 1);\n      \
                 {HELPER_RH} = 0;\n      \
                 {HELPER_HI} = (ah >>> s) | 0;\n      \
                 return s === 0 ? al | 0 : (al >>> s) | (ah << (32 - s));\n    \
               }}\n    \
               if (ah === 0) {{\n      \
                 const u = al >>> 0;\n      \
                 const q = (u / v) >>> 0;\n      \
                 {HELPER_HI} = 0;\n      \
                 {HELPER_RL} = (u - q * v) | 0;\n      \
                 {HELPER_RH} = 0;\n      \
                 return q | 0;\n    \
               }}\n    \
               if (v <= 2097152) {{\n      \
                 const inv = 1 / v;\n      \
                 const uh = ah >>> 0;\n      \
                 let qh = (uh * inv) | 0;\n      \
                 let rh = (uh - Math.imul(qh, v)) | 0;\n      \
                 if (rh < 0) {{ qh = (qh - 1) | 0; rh = (rh + v) | 0; }} else if (rh >= v) {{ qh = (qh + 1) | 0; rh = (rh - v) | 0; }}\n      \
                 const mid = rh * 4294967296 + (al >>> 0);\n      \
                 let ql = (mid * inv) | 0;\n      \
                 let r = (al - Math.imul(ql, v)) | 0;\n      \
                 if (r < 0) {{ ql = (ql - 1) | 0; r = (r + v) | 0; }} else if (r >= v) {{ ql = (ql + 1) | 0; r = (r - v) | 0; }}\n      \
                 {HELPER_HI} = qh;\n      \
                 {HELPER_RL} = r;\n      \
                 {HELPER_RH} = 0;\n      \
                 return ql;\n    \
               }}\n  \
             }}\n  \
             return {HELPER_DIVREM}(al, ah, bl, bh, false);\n"
        ),
        _ => return None,
    };
    Some(synth_i64_helper(
        name,
        &[HELPER_HI, HELPER_RL, HELPER_RH, HELPER_DIVREM],
        "al, ah, bl, bh",
        body,
    ))
}

fn float_conv_helpers(name: &'static str) -> Option<LinkItem> {
    match name {
        HELPER_F2I => Some(synth_i64_helper(
            name,
            &[HELPER_HI],
            "x, signed",
            format!(
                "  if (Number.isNaN(x)) {{ {HELPER_HI} = 0; return 0; }}\n  \
                 if (signed) {{\n    \
                   if (x <= -9223372036854775808) {{ {HELPER_HI} = -2147483648; return 0; }}\n    \
                   if (x >= 9223372036854775808) {{ {HELPER_HI} = 2147483647; return -1; }}\n  \
                 }} else {{\n    \
                   if (x <= 0) {{ {HELPER_HI} = 0; return 0; }}\n    \
                   if (x >= 18446744073709551616) {{ {HELPER_HI} = -1; return -1; }}\n  \
                 }}\n  \
                 const t = Math.trunc(x);\n  \
                 const h = Math.floor(t / 4294967296) | 0;\n  \
                 {HELPER_HI} = h;\n  \
                 return (t - (signed ? h : (h >>> 0)) * 4294967296) | 0;\n"
            ),
        )),
        HELPER_F64_TO_BITS => Some(synth_i64_helper(
            name,
            &[HELPER_HI, HELPER_F64_VIEW, HELPER_I32_VIEW],
            "x",
            format!(
                "  {HELPER_F64_VIEW}[0] = x;\n  \
                 {HELPER_HI} = {HELPER_I32_VIEW}[1];\n  \
                 return {HELPER_I32_VIEW}[0];\n"
            ),
        )),
        HELPER_BITS_TO_F64 => Some(synth_i64_helper(
            name,
            &[HELPER_F64_VIEW, HELPER_I32_VIEW],
            "lo, hi",
            format!(
                "  {HELPER_I32_VIEW}[0] = lo;\n  \
                 {HELPER_I32_VIEW}[1] = hi;\n  \
                 return {HELPER_F64_VIEW}[0];\n"
            ),
        )),
        HELPER_U64_F32 => Some(synth_i64_helper(
            name,
            &[],
            "lo, hi",
            "  const h = hi >>> 0;\n  \
             const l = h >= 2097152 ? (((lo & -4096) | ((lo & 4095) !== 0 ? 2048 : 0)) >>> 0) : (lo >>> 0);\n  \
             return Math.fround(h * 4294967296 + l);\n"
                .to_owned(),
        )),
        HELPER_I64_F32 => Some(synth_i64_helper(
            name,
            &[],
            "lo, hi",
            "  const h = hi | 0;\n  \
             const l = (((h + 2097152) | 0) >>> 0) >= 4194304 ? (((lo & -4096) | ((lo & 4095) !== 0 ? 2048 : 0)) >>> 0) : (lo >>> 0);\n  \
             return Math.fround(h * 4294967296 + l);\n"
                .to_owned(),
        )),
        _ => None,
    }
}

/// Concatenated JS text of all helper items, for standalone unit-test harnesses.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "standalone helper preamble used by unit-test harnesses"
    )
)]
pub fn helper_preamble_js() -> String {
    let all: BTreeSet<JsName> = HELPER_NAMES
        .iter()
        .map(|n| JsName::new((*n).to_owned()))
        .collect();
    let mut out = String::new();
    for item in needed_helper_items(&all, &BTreeSet::new()) {
        out.push_str(&item.js);
    }
    out
}

// =================================================================================================
// Post-Lowering `i64` Div/DivRem Fast-Path Specialization & Dead `BigInt` Unpack-Repack Elision
// =================================================================================================

fn is_pure_atom(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_))
}

#[derive(Clone, Copy)]
enum DivKind {
    Udiv,
    Urem,
    Sdiv,
    Srem,
    Udivrem,
    Sdivrem,
}

fn match_div_helper_assign(stmt: &Stmt) -> Option<(String, DivKind, [Expr; 4])> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
        return None;
    };
    let Expr::Ident(dst) = lhs.as_ref() else {
        return None;
    };
    let Expr::Call(callee, args) = rhs.as_ref() else {
        return None;
    };
    let Expr::Ident(name) = callee.as_ref() else {
        return None;
    };
    if args.len() != 4 || !args.iter().all(is_pure_atom) {
        return None;
    }
    let kind = match name.as_str() {
        HELPER_UDIV => DivKind::Udiv,
        HELPER_UREM => DivKind::Urem,
        HELPER_SDIV => DivKind::Sdiv,
        HELPER_SREM => DivKind::Srem,
        HELPER_UDIVREM => DivKind::Udivrem,
        HELPER_SDIVREM => DivKind::Sdivrem,
        _ => return None,
    };
    Some((
        dst.clone(),
        kind,
        [
            args[0].clone(),
            args[1].clone(),
            args[2].clone(),
            args[3].clone(),
        ],
    ))
}

fn match_helper_read_assign(stmt: &Stmt, helper_ident: &str) -> Option<String> {
    let Stmt::ExprStmt(Expr::Assign(lhs, rhs)) = stmt else {
        return None;
    };
    let (Expr::Ident(dst), Expr::Ident(src)) = (lhs.as_ref(), rhs.as_ref()) else {
        return None;
    };
    (src == helper_ident).then(|| dst.clone())
}

/// Returns `true` if `Math` is declared or written as a local binding inside `body` (as opposed
/// to normal free property accesses like `Math.imul` / `Math.clz32`).
fn math_is_locally_shadowed(body: &[Stmt]) -> bool {
    struct Scan(bool);
    impl Visit for Scan {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if self.0 {
                return;
            }
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) if n == "Math" => {
                    self.0 = true;
                    return;
                }
                Stmt::Lets(decls) if decls.iter().any(|(n, _)| n == "Math") => {
                    self.0 = true;
                    return;
                }
                Stmt::FunctionDecl { name, params, .. }
                    if name == "Math" || params.iter().any(|p| p == "Math") =>
                {
                    self.0 = true;
                    return;
                }
                Stmt::TryCatch { binding, .. } if binding == "Math" => {
                    self.0 = true;
                    return;
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.0 {
                return;
            }
            match expr {
                Expr::Arrow(params, _) if params.iter().any(|p| p == "Math") => {
                    self.0 = true;
                    return;
                }
                Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) if matches!(lhs.as_ref(), Expr::Ident(id) if id == "Math") =>
                {
                    self.0 = true;
                    return;
                }
                _ => {}
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut scan = Scan(false);
    scan.visit_stmts(body);
    scan.0
}

struct LoopDivHoist {
    written_in_loop: HashSet<String>,
    /// Maps `(bl_key, bh_key)` to the hoisted `const $dinvN = bh === 0 && bl > 0 && bl <= 2097152 ? 1 / bl : 0;` ident.
    hoisted_invs: HashMap<(String, String), String>,
    pre_loop_stmts: Vec<Stmt>,
}

fn collect_written_or_declared_idents(stmts: &[Stmt], out: &mut HashSet<String>) {
    struct Scan<'a>(&'a mut HashSet<String>);
    impl Visit for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    self.0.insert(n.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0.insert(n.clone());
                    }
                }
                Stmt::FunctionDecl { name, .. } => {
                    self.0.insert(name.clone());
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.clone());
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Assign(lhs, _) | Expr::CompoundAssign(_, lhs, _) = expr {
                if let Expr::Ident(id) = lhs.as_ref() {
                    self.0.insert(id.clone());
                }
            }
            jsast::walk_expr(self, expr);
        }
    }
    let mut scan = Scan(out);
    scan.visit_stmts(stmts);
}

fn loop_inv_key(expr: &Expr, written: &HashSet<String>) -> Option<String> {
    match expr {
        Expr::Ident(id) if !written.contains(id) => Some(format!("id:{id}")),
        _ => const_i32(expr).map(|c| format!("c:{c}")),
    }
}

fn emit_imul(a: Expr, b: Expr) -> Expr {
    jsast::method_call(jsast::id("Math"), "imul", vec![a, b])
}

/// Emits exact 1-fdiv small-divisor unsigned division/remainder steps given `inv_expr = 1 / bl`
/// (proven bit-exact for all 64-bit `(al, ah)` and `1 <= bl <= 2^21`).
#[allow(
    clippy::too_many_arguments,
    reason = "emits inline small-divisor unsigned div/rem/divrem fast path across all output slots"
)]
fn emit_small_unsigned_div_body(
    kind: DivKind,
    al: &Expr,
    ah: &Expr,
    bl: &Expr,
    inv_expr: Expr,
    qlo: &str,
    qhi: Option<&str>,
    rlo: Option<&str>,
    rhi: Option<&str>,
    fresh: &mut impl FnMut(&str) -> String,
) -> Vec<Stmt> {
    let mut st = Vec::with_capacity(14);
    let uh_v = fresh("$uh");
    let qh_v = fresh("$qh");
    let rh_v = fresh("$rh");
    let mid_v = fresh("$m");
    let ql_v = fresh("$ql");
    let rl_v = fresh("$rl");

    st.push(Stmt::Const(uh_v.clone(), jsast::u32_wrap(ah.clone())));
    st.push(Stmt::Let(
        qh_v.clone(),
        Some(jsast::i32_wrap(jsast::binary(
            JsBinOp::Mul,
            jsast::id(&uh_v),
            inv_expr.clone(),
        ))),
    ));
    st.push(Stmt::Let(
        rh_v.clone(),
        Some(jsast::i32_wrap(jsast::binary(
            JsBinOp::Sub,
            jsast::id(&uh_v),
            emit_imul(jsast::id(&qh_v), bl.clone()),
        ))),
    ));
    let need_qh = !matches!(kind, DivKind::Urem | DivKind::Srem);
    let mut rh_neg = Vec::with_capacity(2);
    if need_qh {
        rh_neg.push(jsast::assign_stmt(
            jsast::id(&qh_v),
            jsast::i32_wrap(jsast::binary(
                JsBinOp::Sub,
                jsast::id(&qh_v),
                jsast::num(1.0),
            )),
        ));
    }
    rh_neg.push(jsast::assign_stmt(
        jsast::id(&rh_v),
        jsast::i32_wrap(jsast::binary(JsBinOp::Add, jsast::id(&rh_v), bl.clone())),
    ));
    let mut rh_ge = Vec::with_capacity(2);
    if need_qh {
        rh_ge.push(jsast::assign_stmt(
            jsast::id(&qh_v),
            jsast::i32_wrap(jsast::binary(
                JsBinOp::Add,
                jsast::id(&qh_v),
                jsast::num(1.0),
            )),
        ));
    }
    rh_ge.push(jsast::assign_stmt(
        jsast::id(&rh_v),
        jsast::i32_wrap(jsast::binary(JsBinOp::Sub, jsast::id(&rh_v), bl.clone())),
    ));
    st.push(Stmt::If(
        jsast::binary(JsBinOp::Lt, jsast::id(&rh_v), jsast::num(0.0)),
        rh_neg,
        Some(vec![Stmt::If(
            jsast::binary(JsBinOp::Ge, jsast::id(&rh_v), bl.clone()),
            rh_ge,
            None,
        )]),
    ));

    st.push(Stmt::Const(
        mid_v.clone(),
        jsast::binary(
            JsBinOp::Add,
            jsast::binary(JsBinOp::Mul, jsast::id(&rh_v), jsast::num(4_294_967_296.0)),
            jsast::u32_wrap(al.clone()),
        ),
    ));
    let ql_init = jsast::i32_wrap(jsast::binary(JsBinOp::Mul, jsast::id(&mid_v), inv_expr));
    if matches!(kind, DivKind::Urem) {
        st.push(Stmt::Const(ql_v.clone(), ql_init));
    } else {
        st.push(Stmt::Let(ql_v.clone(), Some(ql_init)));
    }
    let rl_init = jsast::i32_wrap(jsast::binary(
        JsBinOp::Sub,
        al.clone(),
        emit_imul(jsast::id(&ql_v), bl.clone()),
    ));
    if matches!(kind, DivKind::Udiv) {
        st.push(Stmt::Const(rl_v.clone(), rl_init));
    } else {
        st.push(Stmt::Let(rl_v.clone(), Some(rl_init)));
    }

    let mut rl_neg = Vec::with_capacity(2);
    let mut rl_ge = Vec::with_capacity(2);
    if !matches!(kind, DivKind::Urem) {
        rl_neg.push(jsast::assign_stmt(
            jsast::id(&ql_v),
            jsast::i32_wrap(jsast::binary(
                JsBinOp::Sub,
                jsast::id(&ql_v),
                jsast::num(1.0),
            )),
        ));
        rl_ge.push(jsast::assign_stmt(
            jsast::id(&ql_v),
            jsast::i32_wrap(jsast::binary(
                JsBinOp::Add,
                jsast::id(&ql_v),
                jsast::num(1.0),
            )),
        ));
    }
    if !matches!(kind, DivKind::Udiv) {
        rl_neg.push(jsast::assign_stmt(
            jsast::id(&rl_v),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, jsast::id(&rl_v), bl.clone())),
        ));
        rl_ge.push(jsast::assign_stmt(
            jsast::id(&rl_v),
            jsast::i32_wrap(jsast::binary(JsBinOp::Sub, jsast::id(&rl_v), bl.clone())),
        ));
    }
    st.push(Stmt::If(
        jsast::binary(JsBinOp::Lt, jsast::id(&rl_v), jsast::num(0.0)),
        rl_neg,
        Some(vec![Stmt::If(
            jsast::binary(JsBinOp::Ge, jsast::id(&rl_v), bl.clone()),
            rl_ge,
            None,
        )]),
    ));

    match kind {
        DivKind::Udiv => {
            st.push(jsast::assign_stmt(jsast::id(qlo), jsast::id(&ql_v)));
            if let Some(qh_dst) = qhi {
                st.push(jsast::assign_stmt(jsast::id(qh_dst), jsast::id(&qh_v)));
            }
        }
        DivKind::Urem => {
            st.push(jsast::assign_stmt(jsast::id(qlo), jsast::id(&rl_v)));
            if let Some(qh_dst) = qhi {
                st.push(jsast::assign_stmt(jsast::id(qh_dst), jsast::num(0.0)));
            }
        }
        DivKind::Udivrem => {
            st.push(jsast::assign_stmt(jsast::id(qlo), jsast::id(&ql_v)));
            if let Some(qh_dst) = qhi {
                st.push(jsast::assign_stmt(jsast::id(qh_dst), jsast::id(&qh_v)));
            }
            if let Some(rl_dst) = rlo {
                st.push(jsast::assign_stmt(jsast::id(rl_dst), jsast::id(&rl_v)));
            }
            if let Some(rh_dst) = rhi {
                st.push(jsast::assign_stmt(jsast::id(rh_dst), jsast::num(0.0)));
            }
        }
        _ => unreachable!(),
    }
    st
}

/// Emits exact 1-fdiv small-divisor unsigned 32-bit `ah === 0` `Udivrem` using `inv_expr = 1 / bl`.
#[allow(
    clippy::too_many_arguments,
    reason = "emits inline 32-bit unsigned fast path across quotient and remainder slots"
)]
fn emit_small_u32_divrem_body(
    al: &Expr,
    bl: &Expr,
    inv_expr: Expr,
    qlo: &str,
    qhi: Option<&str>,
    rlo: Option<&str>,
    rhi: Option<&str>,
    fresh: &mut impl FnMut(&str) -> String,
) -> Vec<Stmt> {
    let ql_v = fresh("$ql");
    let rl_v = fresh("$rl");
    let mut st = Vec::with_capacity(8);
    st.push(Stmt::Let(
        ql_v.clone(),
        Some(jsast::i32_wrap(jsast::binary(
            JsBinOp::Mul,
            jsast::u32_wrap(al.clone()),
            inv_expr,
        ))),
    ));
    st.push(Stmt::Let(
        rl_v.clone(),
        Some(jsast::i32_wrap(jsast::binary(
            JsBinOp::Sub,
            al.clone(),
            emit_imul(jsast::id(&ql_v), bl.clone()),
        ))),
    ));
    st.push(Stmt::If(
        jsast::binary(JsBinOp::Lt, jsast::id(&rl_v), jsast::num(0.0)),
        vec![
            jsast::assign_stmt(
                jsast::id(&ql_v),
                jsast::i32_wrap(jsast::binary(
                    JsBinOp::Sub,
                    jsast::id(&ql_v),
                    jsast::num(1.0),
                )),
            ),
            jsast::assign_stmt(
                jsast::id(&rl_v),
                jsast::i32_wrap(jsast::binary(JsBinOp::Add, jsast::id(&rl_v), bl.clone())),
            ),
        ],
        Some(vec![Stmt::If(
            jsast::binary(JsBinOp::Ge, jsast::id(&rl_v), bl.clone()),
            vec![
                jsast::assign_stmt(
                    jsast::id(&ql_v),
                    jsast::i32_wrap(jsast::binary(
                        JsBinOp::Add,
                        jsast::id(&ql_v),
                        jsast::num(1.0),
                    )),
                ),
                jsast::assign_stmt(
                    jsast::id(&rl_v),
                    jsast::i32_wrap(jsast::binary(JsBinOp::Sub, jsast::id(&rl_v), bl.clone())),
                ),
            ],
            None,
        )]),
    ));
    st.push(jsast::assign_stmt(jsast::id(qlo), jsast::id(&ql_v)));
    if let Some(qh_dst) = qhi {
        st.push(jsast::assign_stmt(jsast::id(qh_dst), jsast::num(0.0)));
    }
    if let Some(rl_dst) = rlo {
        st.push(jsast::assign_stmt(jsast::id(rl_dst), jsast::id(&rl_v)));
    }
    if let Some(rh_dst) = rhi {
        st.push(jsast::assign_stmt(jsast::id(rh_dst), jsast::num(0.0)));
    }
    st
}

/// Wraps standalone `$__mires_i64_{udiv,urem,sdiv,srem}` and post-fusion
/// `$__mires_i64_{udivrem,sdivrem}` calls with compact 32-bit fast paths everywhere and, inside
/// loops, 1-fdiv small-divisor (`bh === 0 && 0 < bl <= 2^21`) fast paths (hoisting `1 / bl` before
/// the loop when `(bl, bh)` are loop-invariant).
///
/// Runs AFTER `post_opt::shape::fuse_i64_div_rem` so consecutive `div`+`rem` pairs fuse first.
pub(super) fn specialize_i64_div_fast_paths(body: &mut Vec<Stmt>) {
    let mut all_idents = HashSet::new();
    for s in body.iter() {
        jsast::visit_idents(s, &mut |id| {
            all_idents.insert(id.to_owned());
        });
    }
    if !all_idents.contains(HELPER_UDIV)
        && !all_idents.contains(HELPER_UREM)
        && !all_idents.contains(HELPER_SDIV)
        && !all_idents.contains(HELPER_SREM)
        && !all_idents.contains(HELPER_UDIVREM)
        && !all_idents.contains(HELPER_SDIVREM)
    {
        return;
    }
    let allow_math = !math_is_locally_shadowed(body);
    let helper_live = (
        all_idents.contains(HELPER_HI),
        all_idents.contains(HELPER_RL),
        all_idents.contains(HELPER_RH),
    );
    let mut tmp_counter = 0usize;
    let mut fresh = |prefix: &str| -> String {
        loop {
            let name = if tmp_counter == 0 {
                prefix.to_owned()
            } else {
                format!("{prefix}{tmp_counter}")
            };
            tmp_counter += 1;
            if all_idents.insert(name.clone()) {
                return name;
            }
        }
    };
    specialize_div_in_block(body, allow_math, helper_live, None, &mut fresh);
}

#[allow(
    clippy::too_many_lines,
    reason = "emits bit-exact inline small-divisor and 32-bit fast paths for all 6 i64 div/rem kinds"
)]
fn specialize_div_in_block(
    block: &mut Vec<Stmt>,
    allow_math: bool,
    helper_live: (bool, bool, bool),
    mut loop_ctx: Option<&mut LoopDivHoist>,
    fresh: &mut impl FnMut(&str) -> String,
) {
    let (has_helper_hi, has_helper_rl, has_helper_rh) = helper_live;
    let mut i = 0usize;
    while i < block.len() {
        if let Some((qlo, kind, [al, ah, bl, bh])) = match_div_helper_assign(&block[i]) {
            let mut end_idx = i;
            let mut qhi: Option<String> = None;
            let mut rlo: Option<String> = None;
            let mut rhi: Option<String> = None;
            if let Some(next) = block.get(end_idx + 1) {
                if let Some(d) = match_helper_read_assign(next, HELPER_HI) {
                    qhi = Some(d);
                    end_idx += 1;
                }
            }
            if matches!(kind, DivKind::Udivrem | DivKind::Sdivrem) {
                if let Some(next) = block.get(end_idx + 1) {
                    if let Some(d) = match_helper_read_assign(next, HELPER_RL) {
                        rlo = Some(d);
                        end_idx += 1;
                    }
                }
                if let Some(next) = block.get(end_idx + 1) {
                    if let Some(d) = match_helper_read_assign(next, HELPER_RH) {
                        rhi = Some(d);
                        end_idx += 1;
                    }
                }
            }

            let slow_stmts = block[i..=end_idx].to_vec();
            // If an output scratch register (`HELPER_HI`/`HELPER_RL`/`HELPER_RH`) was NOT
            // immediately captured into a local, downstream expressions in the function may still
            // read the global scratch directly. Write it in every specialized fast branch whenever
            // the function mentions that scratch global.
            if qhi.is_none() && has_helper_hi {
                qhi = Some(HELPER_HI.to_owned());
            }
            if matches!(kind, DivKind::Udivrem | DivKind::Sdivrem) {
                if rlo.is_none() && has_helper_rl {
                    rlo = Some(HELPER_RL.to_owned());
                }
                if rhi.is_none() && has_helper_rh {
                    rhi = Some(HELPER_RH.to_owned());
                }
            }
            let bl_nonzero = jsast::binary(JsBinOp::StrictNe, bl.clone(), jsast::num(0.0));

            // 1. Compact 32-bit fast path (emitted both inside and outside loops).
            let fast32_cond = match kind {
                DivKind::Udiv | DivKind::Urem | DivKind::Udivrem => {
                    let hi_zero = jsast::binary(
                        JsBinOp::StrictEq,
                        jsast::binary(JsBinOp::BitOr, ah.clone(), bh.clone()),
                        jsast::num(0.0),
                    );
                    if const_i32(&bl).is_some_and(|v| v != 0) {
                        hi_zero
                    } else {
                        jsast::binary(JsBinOp::And, hi_zero, bl_nonzero)
                    }
                }
                DivKind::Sdiv | DivKind::Srem | DivKind::Sdivrem => {
                    let a_i32 = jsast::binary(
                        JsBinOp::StrictEq,
                        ah.clone(),
                        jsast::binary(JsBinOp::Shr, al.clone(), jsast::num(31.0)),
                    );
                    let b_i32 = jsast::binary(
                        JsBinOp::StrictEq,
                        bh.clone(),
                        jsast::binary(JsBinOp::Shr, bl.clone(), jsast::num(31.0)),
                    );
                    let no_min_neg1 = jsast::binary(
                        JsBinOp::Or,
                        jsast::binary(JsBinOp::StrictNe, al.clone(), jsast::num(-2147483648.0)),
                        jsast::binary(JsBinOp::StrictNe, bl.clone(), jsast::num(-1.0)),
                    );
                    let core = jsast::binary(
                        JsBinOp::And,
                        jsast::binary(JsBinOp::And, a_i32, b_i32),
                        no_min_neg1,
                    );
                    if const_i32(&bl).is_some_and(|v| v != 0) {
                        core
                    } else {
                        jsast::binary(JsBinOp::And, core, bl_nonzero)
                    }
                }
            };

            let q_tmp = fresh("$q");
            let mut fast32_stmts = Vec::with_capacity(6);
            match kind {
                DivKind::Udiv => {
                    let q_expr = jsast::i32_wrap(jsast::binary(
                        JsBinOp::Div,
                        jsast::u32_wrap(al.clone()),
                        jsast::u32_wrap(bl.clone()),
                    ));
                    fast32_stmts.push(Stmt::Const(q_tmp.clone(), q_expr));
                    fast32_stmts.push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&q_tmp)));
                    if let Some(ref qh) = qhi {
                        fast32_stmts.push(jsast::assign_stmt(jsast::id(qh), jsast::num(0.0)));
                    }
                }
                DivKind::Urem => {
                    let r_expr = jsast::i32_wrap(jsast::binary(
                        JsBinOp::Rem,
                        jsast::u32_wrap(al.clone()),
                        jsast::u32_wrap(bl.clone()),
                    ));
                    fast32_stmts.push(Stmt::Const(q_tmp.clone(), r_expr));
                    fast32_stmts.push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&q_tmp)));
                    if let Some(ref qh) = qhi {
                        fast32_stmts.push(jsast::assign_stmt(jsast::id(qh), jsast::num(0.0)));
                    }
                }
                DivKind::Sdiv => {
                    let q_expr =
                        jsast::i32_wrap(jsast::binary(JsBinOp::Div, al.clone(), bl.clone()));
                    fast32_stmts.push(Stmt::Const(q_tmp.clone(), q_expr));
                    fast32_stmts.push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&q_tmp)));
                    if let Some(ref qh) = qhi {
                        fast32_stmts.push(jsast::assign_stmt(
                            jsast::id(qh),
                            jsast::binary(JsBinOp::Shr, jsast::id(&q_tmp), jsast::num(31.0)),
                        ));
                    }
                }
                DivKind::Srem => {
                    let r_expr =
                        jsast::i32_wrap(jsast::binary(JsBinOp::Rem, al.clone(), bl.clone()));
                    fast32_stmts.push(Stmt::Const(q_tmp.clone(), r_expr));
                    fast32_stmts.push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&q_tmp)));
                    if let Some(ref qh) = qhi {
                        fast32_stmts.push(jsast::assign_stmt(
                            jsast::id(qh),
                            jsast::binary(JsBinOp::Shr, jsast::id(&q_tmp), jsast::num(31.0)),
                        ));
                    }
                }
                DivKind::Udivrem => {
                    let u_tmp = fresh("$u");
                    let v_tmp = fresh("$v");
                    let r_tmp = fresh("$r");
                    fast32_stmts.push(Stmt::Const(u_tmp.clone(), jsast::u32_wrap(al.clone())));
                    fast32_stmts.push(Stmt::Const(v_tmp.clone(), jsast::u32_wrap(bl.clone())));
                    let q_expr = jsast::u32_wrap(jsast::binary(
                        JsBinOp::Div,
                        jsast::id(&u_tmp),
                        jsast::id(&v_tmp),
                    ));
                    let r_expr = jsast::i32_wrap(jsast::binary(
                        JsBinOp::Sub,
                        jsast::id(&u_tmp),
                        jsast::binary(JsBinOp::Mul, jsast::id(&q_tmp), jsast::id(&v_tmp)),
                    ));
                    fast32_stmts.push(Stmt::Const(q_tmp.clone(), q_expr));
                    fast32_stmts.push(Stmt::Const(r_tmp.clone(), r_expr));
                    fast32_stmts.push(jsast::assign_stmt(
                        jsast::id(&qlo),
                        jsast::i32_wrap(jsast::id(&q_tmp)),
                    ));
                    if let Some(ref qh) = qhi {
                        fast32_stmts.push(jsast::assign_stmt(jsast::id(qh), jsast::num(0.0)));
                    }
                    if let Some(ref rl) = rlo {
                        fast32_stmts.push(jsast::assign_stmt(jsast::id(rl), jsast::id(&r_tmp)));
                    }
                    if let Some(ref rh) = rhi {
                        fast32_stmts.push(jsast::assign_stmt(jsast::id(rh), jsast::num(0.0)));
                    }
                }
                DivKind::Sdivrem => {
                    let r_tmp = fresh("$r");
                    let q_expr =
                        jsast::i32_wrap(jsast::binary(JsBinOp::Div, al.clone(), bl.clone()));
                    let r_expr = jsast::i32_wrap(jsast::binary(
                        JsBinOp::Sub,
                        al.clone(),
                        jsast::binary(JsBinOp::Mul, jsast::id(&q_tmp), bl.clone()),
                    ));
                    fast32_stmts.push(Stmt::Const(q_tmp.clone(), q_expr));
                    fast32_stmts.push(Stmt::Const(r_tmp.clone(), r_expr));
                    fast32_stmts.push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&q_tmp)));
                    if let Some(ref qh) = qhi {
                        fast32_stmts.push(jsast::assign_stmt(
                            jsast::id(qh),
                            jsast::binary(JsBinOp::Shr, jsast::id(&q_tmp), jsast::num(31.0)),
                        ));
                    }
                    if let Some(ref rl) = rlo {
                        fast32_stmts.push(jsast::assign_stmt(jsast::id(rl), jsast::id(&r_tmp)));
                    }
                    if let Some(ref rh) = rhi {
                        fast32_stmts.push(jsast::assign_stmt(
                            jsast::id(rh),
                            jsast::binary(JsBinOp::Shr, jsast::id(&r_tmp), jsast::num(31.0)),
                        ));
                    }
                }
            }

            let fallback_if = Stmt::If(fast32_cond, fast32_stmts, Some(slow_stmts));

            // 2. Inside loops (when `Math` is unshadowed): wrap with the 1-fdiv small-divisor
            //    fast path (`bh === 0 && 0 < bl <= 2^21`), hoisting `1 / bl` before the enclosing
            //    loop when `(bl, bh)` are loop-invariant.
            let guarded = if allow_math && loop_ctx.is_some() {
                let small_div_cond_raw = jsast::binary(
                    JsBinOp::And,
                    jsast::binary(
                        JsBinOp::And,
                        jsast::binary(JsBinOp::StrictEq, bh.clone(), jsast::num(0.0)),
                        jsast::binary(JsBinOp::Gt, bl.clone(), jsast::num(0.0)),
                    ),
                    jsast::binary(JsBinOp::Le, bl.clone(), jsast::num(2_097_152.0)),
                );
                let hoisted_inv: Option<String> = loop_ctx.as_deref_mut().and_then(|ctx| {
                    let k_bl = loop_inv_key(&bl, &ctx.written_in_loop)?;
                    let k_bh = loop_inv_key(&bh, &ctx.written_in_loop)?;
                    let key = (k_bl, k_bh);
                    if let Some(existing) = ctx.hoisted_invs.get(&key) {
                        return Some(existing.clone());
                    }
                    let inv_name = fresh("$dinv");
                    ctx.pre_loop_stmts.push(Stmt::Const(
                        inv_name.clone(),
                        jsast::cond(
                            small_div_cond_raw.clone(),
                            jsast::binary(JsBinOp::Div, jsast::num(1.0), bl.clone()),
                            jsast::num(0.0),
                        ),
                    ));
                    ctx.hoisted_invs.insert(key, inv_name.clone());
                    Some(inv_name)
                });

                let (small_cond, pre_inv_stmt, inv_expr) = if let Some(ref inv_id) = hoisted_inv {
                    (
                        jsast::binary(JsBinOp::StrictNe, jsast::id(inv_id), jsast::num(0.0)),
                        None,
                        jsast::id(inv_id),
                    )
                } else {
                    let inv_local = fresh("$inv");
                    (
                        small_div_cond_raw,
                        Some(Stmt::Const(
                            inv_local.clone(),
                            jsast::binary(JsBinOp::Div, jsast::num(1.0), bl.clone()),
                        )),
                        jsast::id(&inv_local),
                    )
                };

                let mut small_stmts: Vec<Stmt> = Vec::with_capacity(18);
                match kind {
                    DivKind::Udiv | DivKind::Urem => {
                        if let Some(s) = pre_inv_stmt {
                            small_stmts.push(s);
                        }
                        small_stmts.extend(emit_small_unsigned_div_body(
                            kind,
                            &al,
                            &ah,
                            &bl,
                            inv_expr,
                            &qlo,
                            qhi.as_deref(),
                            rlo.as_deref(),
                            rhi.as_deref(),
                            fresh,
                        ));
                    }
                    DivKind::Udivrem => {
                        let pow2_cond = jsast::binary(
                            JsBinOp::StrictEq,
                            jsast::binary(
                                JsBinOp::BitAnd,
                                bl.clone(),
                                jsast::binary(JsBinOp::Sub, bl.clone(), jsast::num(1.0)),
                            ),
                            jsast::num(0.0),
                        );
                        let s_v = fresh("$s");
                        let ql_v = fresh("$ql");
                        let qh_v = fresh("$qh");
                        let rl_v = fresh("$rl");
                        let mut pow2_stmts = Vec::with_capacity(8);
                        pow2_stmts.push(Stmt::Const(
                            s_v.clone(),
                            jsast::binary(
                                JsBinOp::Sub,
                                jsast::num(31.0),
                                jsast::method_call(jsast::id("Math"), "clz32", vec![bl.clone()]),
                            ),
                        ));
                        let shifted_lo = jsast::binary(
                            JsBinOp::BitOr,
                            jsast::binary(JsBinOp::UShr, al.clone(), jsast::id(&s_v)),
                            jsast::binary(
                                JsBinOp::Shl,
                                ah.clone(),
                                jsast::binary(JsBinOp::Sub, jsast::num(32.0), jsast::id(&s_v)),
                            ),
                        );
                        pow2_stmts.push(Stmt::Const(
                            ql_v.clone(),
                            jsast::cond(
                                jsast::binary(JsBinOp::StrictEq, jsast::id(&s_v), jsast::num(0.0)),
                                jsast::i32_wrap(al.clone()),
                                shifted_lo,
                            ),
                        ));
                        pow2_stmts.push(Stmt::Const(
                            qh_v.clone(),
                            jsast::i32_wrap(jsast::binary(
                                JsBinOp::UShr,
                                ah.clone(),
                                jsast::id(&s_v),
                            )),
                        ));
                        pow2_stmts.push(Stmt::Const(
                            rl_v.clone(),
                            jsast::binary(
                                JsBinOp::BitAnd,
                                al.clone(),
                                jsast::binary(JsBinOp::Sub, bl.clone(), jsast::num(1.0)),
                            ),
                        ));
                        pow2_stmts.push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&ql_v)));
                        if let Some(ref qh_dst) = qhi {
                            pow2_stmts
                                .push(jsast::assign_stmt(jsast::id(qh_dst), jsast::id(&qh_v)));
                        }
                        if let Some(ref rl_dst) = rlo {
                            pow2_stmts
                                .push(jsast::assign_stmt(jsast::id(rl_dst), jsast::id(&rl_v)));
                        }
                        if let Some(ref rh_dst) = rhi {
                            pow2_stmts.push(jsast::assign_stmt(jsast::id(rh_dst), jsast::num(0.0)));
                        }

                        let mut non_pow2 = Vec::with_capacity(2);
                        if let Some(s) = pre_inv_stmt {
                            non_pow2.push(s);
                        }
                        let ah0_stmts = emit_small_u32_divrem_body(
                            &al,
                            &bl,
                            inv_expr.clone(),
                            &qlo,
                            qhi.as_deref(),
                            rlo.as_deref(),
                            rhi.as_deref(),
                            fresh,
                        );
                        let full64_stmts = emit_small_unsigned_div_body(
                            DivKind::Udivrem,
                            &al,
                            &ah,
                            &bl,
                            inv_expr,
                            &qlo,
                            qhi.as_deref(),
                            rlo.as_deref(),
                            rhi.as_deref(),
                            fresh,
                        );
                        non_pow2.push(Stmt::If(
                            jsast::binary(JsBinOp::StrictEq, ah.clone(), jsast::num(0.0)),
                            ah0_stmts,
                            Some(full64_stmts),
                        ));
                        small_stmts.push(Stmt::If(pow2_cond, pow2_stmts, Some(non_pow2)));
                    }
                    DivKind::Sdiv | DivKind::Srem | DivKind::Sdivrem => {
                        if let Some(s) = pre_inv_stmt {
                            small_stmts.push(s);
                        }
                        let m_v = fresh("$sm");
                        let sl_v = fresh("$sl");
                        let sh_v = fresh("$sh");
                        let qh_v = fresh("$qh");
                        let rh_v = fresh("$rh");
                        let mid_v = fresh("$m");
                        let ql_v = fresh("$ql");
                        let r_v = fresh("$r");
                        small_stmts.push(Stmt::Const(
                            m_v.clone(),
                            jsast::binary(JsBinOp::Shr, ah.clone(), jsast::num(31.0)),
                        ));
                        small_stmts.push(Stmt::Const(
                            sl_v.clone(),
                            jsast::i32_wrap(jsast::binary(
                                JsBinOp::Sub,
                                jsast::binary(JsBinOp::BitXor, al.clone(), jsast::id(&m_v)),
                                jsast::id(&m_v),
                            )),
                        ));
                        let sl_carry = jsast::binary(
                            JsBinOp::BitAnd,
                            jsast::cond(
                                jsast::binary(JsBinOp::StrictEq, jsast::id(&sl_v), jsast::num(0.0)),
                                jsast::num(1.0),
                                jsast::num(0.0),
                            ),
                            jsast::id(&m_v),
                        );
                        small_stmts.push(Stmt::Const(
                            sh_v.clone(),
                            jsast::u32_wrap(jsast::binary(
                                JsBinOp::Add,
                                jsast::binary(JsBinOp::BitXor, ah.clone(), jsast::id(&m_v)),
                                sl_carry,
                            )),
                        ));
                        small_stmts.push(Stmt::Let(
                            qh_v.clone(),
                            Some(jsast::i32_wrap(jsast::binary(
                                JsBinOp::Mul,
                                jsast::id(&sh_v),
                                inv_expr.clone(),
                            ))),
                        ));
                        small_stmts.push(Stmt::Let(
                            rh_v.clone(),
                            Some(jsast::i32_wrap(jsast::binary(
                                JsBinOp::Sub,
                                jsast::id(&sh_v),
                                emit_imul(jsast::id(&qh_v), bl.clone()),
                            ))),
                        ));
                        let need_qh = !matches!(kind, DivKind::Srem);
                        let mut rh_neg = Vec::with_capacity(2);
                        let mut rh_ge = Vec::with_capacity(2);
                        if need_qh {
                            rh_neg.push(jsast::assign_stmt(
                                jsast::id(&qh_v),
                                jsast::i32_wrap(jsast::binary(
                                    JsBinOp::Sub,
                                    jsast::id(&qh_v),
                                    jsast::num(1.0),
                                )),
                            ));
                            rh_ge.push(jsast::assign_stmt(
                                jsast::id(&qh_v),
                                jsast::i32_wrap(jsast::binary(
                                    JsBinOp::Add,
                                    jsast::id(&qh_v),
                                    jsast::num(1.0),
                                )),
                            ));
                        }
                        rh_neg.push(jsast::assign_stmt(
                            jsast::id(&rh_v),
                            jsast::i32_wrap(jsast::binary(
                                JsBinOp::Add,
                                jsast::id(&rh_v),
                                bl.clone(),
                            )),
                        ));
                        rh_ge.push(jsast::assign_stmt(
                            jsast::id(&rh_v),
                            jsast::i32_wrap(jsast::binary(
                                JsBinOp::Sub,
                                jsast::id(&rh_v),
                                bl.clone(),
                            )),
                        ));
                        small_stmts.push(Stmt::If(
                            jsast::binary(JsBinOp::Lt, jsast::id(&rh_v), jsast::num(0.0)),
                            rh_neg,
                            Some(vec![Stmt::If(
                                jsast::binary(JsBinOp::Ge, jsast::id(&rh_v), bl.clone()),
                                rh_ge,
                                None,
                            )]),
                        ));
                        small_stmts.push(Stmt::Const(
                            mid_v.clone(),
                            jsast::binary(
                                JsBinOp::Add,
                                jsast::binary(
                                    JsBinOp::Mul,
                                    jsast::id(&rh_v),
                                    jsast::num(4_294_967_296.0),
                                ),
                                jsast::u32_wrap(jsast::id(&sl_v)),
                            ),
                        ));
                        let ql_init = jsast::i32_wrap(jsast::binary(
                            JsBinOp::Mul,
                            jsast::id(&mid_v),
                            inv_expr,
                        ));
                        if matches!(kind, DivKind::Srem) {
                            small_stmts.push(Stmt::Const(ql_v.clone(), ql_init));
                        } else {
                            small_stmts.push(Stmt::Let(ql_v.clone(), Some(ql_init)));
                        }
                        let r_init = jsast::i32_wrap(jsast::binary(
                            JsBinOp::Sub,
                            jsast::id(&sl_v),
                            emit_imul(jsast::id(&ql_v), bl.clone()),
                        ));
                        if matches!(kind, DivKind::Sdiv) {
                            small_stmts.push(Stmt::Const(r_v.clone(), r_init));
                        } else {
                            small_stmts.push(Stmt::Let(r_v.clone(), Some(r_init)));
                        }
                        let mut r_neg = Vec::with_capacity(2);
                        let mut r_ge = Vec::with_capacity(2);
                        if !matches!(kind, DivKind::Srem) {
                            r_neg.push(jsast::assign_stmt(
                                jsast::id(&ql_v),
                                jsast::i32_wrap(jsast::binary(
                                    JsBinOp::Sub,
                                    jsast::id(&ql_v),
                                    jsast::num(1.0),
                                )),
                            ));
                            r_ge.push(jsast::assign_stmt(
                                jsast::id(&ql_v),
                                jsast::i32_wrap(jsast::binary(
                                    JsBinOp::Add,
                                    jsast::id(&ql_v),
                                    jsast::num(1.0),
                                )),
                            ));
                        }
                        if !matches!(kind, DivKind::Sdiv) {
                            r_neg.push(jsast::assign_stmt(
                                jsast::id(&r_v),
                                jsast::i32_wrap(jsast::binary(
                                    JsBinOp::Add,
                                    jsast::id(&r_v),
                                    bl.clone(),
                                )),
                            ));
                            r_ge.push(jsast::assign_stmt(
                                jsast::id(&r_v),
                                jsast::i32_wrap(jsast::binary(
                                    JsBinOp::Sub,
                                    jsast::id(&r_v),
                                    bl.clone(),
                                )),
                            ));
                        }
                        small_stmts.push(Stmt::If(
                            jsast::binary(JsBinOp::Lt, jsast::id(&r_v), jsast::num(0.0)),
                            r_neg,
                            Some(vec![Stmt::If(
                                jsast::binary(JsBinOp::Ge, jsast::id(&r_v), bl.clone()),
                                r_ge,
                                None,
                            )]),
                        ));

                        match kind {
                            DivKind::Sdiv => {
                                let lo_v = fresh("$lo");
                                small_stmts.push(Stmt::Const(
                                    lo_v.clone(),
                                    jsast::i32_wrap(jsast::binary(
                                        JsBinOp::Sub,
                                        jsast::binary(
                                            JsBinOp::BitXor,
                                            jsast::id(&ql_v),
                                            jsast::id(&m_v),
                                        ),
                                        jsast::id(&m_v),
                                    )),
                                ));
                                if let Some(ref qh_dst) = qhi {
                                    let hi_v = fresh("$hi");
                                    let lo_carry = jsast::binary(
                                        JsBinOp::BitAnd,
                                        jsast::cond(
                                            jsast::binary(
                                                JsBinOp::StrictEq,
                                                jsast::id(&lo_v),
                                                jsast::num(0.0),
                                            ),
                                            jsast::num(1.0),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id(&m_v),
                                    );
                                    small_stmts.push(Stmt::Const(
                                        hi_v.clone(),
                                        jsast::i32_wrap(jsast::binary(
                                            JsBinOp::Add,
                                            jsast::binary(
                                                JsBinOp::BitXor,
                                                jsast::id(&qh_v),
                                                jsast::id(&m_v),
                                            ),
                                            lo_carry,
                                        )),
                                    ));
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(&qlo),
                                        jsast::id(&lo_v),
                                    ));
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(qh_dst),
                                        jsast::id(&hi_v),
                                    ));
                                } else {
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(&qlo),
                                        jsast::id(&lo_v),
                                    ));
                                }
                            }
                            DivKind::Srem => {
                                let lo_v = fresh("$lo");
                                small_stmts.push(Stmt::Const(
                                    lo_v.clone(),
                                    jsast::i32_wrap(jsast::binary(
                                        JsBinOp::Sub,
                                        jsast::binary(
                                            JsBinOp::BitXor,
                                            jsast::id(&r_v),
                                            jsast::id(&m_v),
                                        ),
                                        jsast::id(&m_v),
                                    )),
                                ));
                                small_stmts
                                    .push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&lo_v)));
                                if let Some(ref qh_dst) = qhi {
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(qh_dst),
                                        jsast::binary(
                                            JsBinOp::Shr,
                                            jsast::id(&lo_v),
                                            jsast::num(31.0),
                                        ),
                                    ));
                                }
                            }
                            DivKind::Sdivrem => {
                                let rlo_v = fresh("$rl");
                                let qlo_v = fresh("$lo");
                                small_stmts.push(Stmt::Const(
                                    rlo_v.clone(),
                                    jsast::i32_wrap(jsast::binary(
                                        JsBinOp::Sub,
                                        jsast::binary(
                                            JsBinOp::BitXor,
                                            jsast::id(&r_v),
                                            jsast::id(&m_v),
                                        ),
                                        jsast::id(&m_v),
                                    )),
                                ));
                                small_stmts.push(Stmt::Const(
                                    qlo_v.clone(),
                                    jsast::i32_wrap(jsast::binary(
                                        JsBinOp::Sub,
                                        jsast::binary(
                                            JsBinOp::BitXor,
                                            jsast::id(&ql_v),
                                            jsast::id(&m_v),
                                        ),
                                        jsast::id(&m_v),
                                    )),
                                ));
                                small_stmts
                                    .push(jsast::assign_stmt(jsast::id(&qlo), jsast::id(&qlo_v)));
                                if let Some(ref qh_dst) = qhi {
                                    let lo_carry = jsast::binary(
                                        JsBinOp::BitAnd,
                                        jsast::cond(
                                            jsast::binary(
                                                JsBinOp::StrictEq,
                                                jsast::id(&qlo_v),
                                                jsast::num(0.0),
                                            ),
                                            jsast::num(1.0),
                                            jsast::num(0.0),
                                        ),
                                        jsast::id(&m_v),
                                    );
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(qh_dst),
                                        jsast::i32_wrap(jsast::binary(
                                            JsBinOp::Add,
                                            jsast::binary(
                                                JsBinOp::BitXor,
                                                jsast::id(&qh_v),
                                                jsast::id(&m_v),
                                            ),
                                            lo_carry,
                                        )),
                                    ));
                                }
                                if let Some(ref rl_dst) = rlo {
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(rl_dst),
                                        jsast::id(&rlo_v),
                                    ));
                                }
                                if let Some(ref rh_dst) = rhi {
                                    small_stmts.push(jsast::assign_stmt(
                                        jsast::id(rh_dst),
                                        jsast::binary(
                                            JsBinOp::Shr,
                                            jsast::id(&rlo_v),
                                            jsast::num(31.0),
                                        ),
                                    ));
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                Stmt::If(small_cond, small_stmts, Some(vec![fallback_if]))
            } else {
                fallback_if
            };

            block.splice(i..=end_idx, std::iter::once(guarded));
            i += 1;
            continue;
        }

        let mut pre_loop: Vec<Stmt> = Vec::new();
        match &mut block[i] {
            Stmt::If(_, then_b, else_b) => {
                specialize_div_in_block(
                    then_b,
                    allow_math,
                    helper_live,
                    loop_ctx.as_deref_mut(),
                    fresh,
                );
                if let Some(eb) = else_b {
                    specialize_div_in_block(
                        eb,
                        allow_math,
                        helper_live,
                        loop_ctx.as_deref_mut(),
                        fresh,
                    );
                }
            }
            Stmt::Block(b) => {
                specialize_div_in_block(b, allow_math, helper_live, loop_ctx.as_deref_mut(), fresh);
            }
            Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                let mut written = HashSet::new();
                collect_written_or_declared_idents(b, &mut written);
                let mut child_ctx = LoopDivHoist {
                    written_in_loop: written,
                    hoisted_invs: HashMap::new(),
                    pre_loop_stmts: Vec::new(),
                };
                specialize_div_in_block(b, allow_math, helper_live, Some(&mut child_ctx), fresh);
                pre_loop = child_ctx.pre_loop_stmts;
            }
            Stmt::Labeled(_, inner) => match inner.as_mut() {
                Stmt::Block(b) => {
                    specialize_div_in_block(
                        b,
                        allow_math,
                        helper_live,
                        loop_ctx.as_deref_mut(),
                        fresh,
                    );
                }
                Stmt::LoopForever(_, b) | Stmt::While(_, b) => {
                    let mut written = HashSet::new();
                    collect_written_or_declared_idents(b, &mut written);
                    let mut child_ctx = LoopDivHoist {
                        written_in_loop: written,
                        hoisted_invs: HashMap::new(),
                        pre_loop_stmts: Vec::new(),
                    };
                    specialize_div_in_block(
                        b,
                        allow_math,
                        helper_live,
                        Some(&mut child_ctx),
                        fresh,
                    );
                    pre_loop = child_ctx.pre_loop_stmts;
                }
                _ => {}
            },
            Stmt::Switch(_, cases) => {
                for c in cases {
                    specialize_div_in_block(
                        &mut c.body,
                        allow_math,
                        helper_live,
                        loop_ctx.as_deref_mut(),
                        fresh,
                    );
                }
            }
            Stmt::TryCatch { body, handler, .. } => {
                specialize_div_in_block(
                    body,
                    allow_math,
                    helper_live,
                    loop_ctx.as_deref_mut(),
                    fresh,
                );
                specialize_div_in_block(
                    handler,
                    allow_math,
                    helper_live,
                    loop_ctx.as_deref_mut(),
                    fresh,
                );
            }
            _ => {}
        }
        if !pre_loop.is_empty() {
            let n = pre_loop.len();
            block.splice(i..i, pre_loop);
            i += n + 1;
        } else {
            i += 1;
        }
    }
}

fn is_bigint_const(expr: &Expr, val: u64) -> bool {
    match expr {
        Expr::BigInt(s) => s.parse::<u64>().ok() == Some(val),
        Expr::Call(callee, args) if args.len() == 1 => {
            matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt")
                && super::ast_util::exact_u64(&args[0]) == Some(val)
        }
        _ => false,
    }
}

fn strip_i32_u32_wrap(expr: &Expr) -> &Expr {
    match expr {
        Expr::Binary(JsBinOp::BitOr, l, r) if const_i32(r) == Some(0) => l.as_ref(),
        Expr::Binary(JsBinOp::UShr, l, r) if const_i32(r) == Some(0) => l.as_ref(),
        other => other,
    }
}

fn match_bigint_as_32_inner(expr: &Expr) -> Option<(&Expr, bool)> {
    let (outer_unsigned, inner) = match expr {
        Expr::Binary(JsBinOp::UShr, l, r) if const_i32(r) == Some(0) => {
            (Some(true), strip_i32_u32_wrap(l))
        }
        Expr::Binary(JsBinOp::BitOr, l, r) if const_i32(r) == Some(0) => {
            (Some(false), strip_i32_u32_wrap(l))
        }
        other => (None, other),
    };
    let Expr::Call(num_callee, num_args) = inner else {
        return None;
    };
    if !matches!(num_callee.as_ref(), Expr::Ident(id) if id == "Number") || num_args.len() != 1 {
        return None;
    }
    let Expr::Call(as_callee, as_args) = &num_args[0] else {
        return None;
    };
    let Expr::Member(obj, prop) = as_callee.as_ref() else {
        return None;
    };
    if !matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt")
        || !matches!(prop.as_str(), "asIntN" | "asUintN")
        || as_args.len() != 2
        || const_i32(&as_args[0]) != Some(32)
    {
        return None;
    }
    let unsigned = outer_unsigned.unwrap_or(prop == "asUintN");
    Some((&as_args[1], unsigned))
}

fn wrap_32_word(word: Expr, unsigned: bool) -> Expr {
    if unsigned {
        jsast::u32_wrap(word)
    } else {
        jsast::i32_wrap(word)
    }
}

/// Matches `Number(BigInt.asIntN(32, X)) [| 0 | >>> 0]` (not shifted by 32n) -> `Some((X, unsigned))`.
fn match_bigint_unpack_lo(expr: &Expr) -> Option<(&Expr, bool)> {
    let (arg, unsigned) = match_bigint_as_32_inner(expr)?;
    if matches!(arg, Expr::Binary(JsBinOp::Shr, _, r) if is_bigint_const(r, 32)) {
        return None;
    }
    Some((arg, unsigned))
}

/// Matches `Number(BigInt.asIntN(32, X >> 32n)) [| 0 | >>> 0]` -> `Some((X, unsigned))`.
fn match_bigint_unpack_hi(expr: &Expr) -> Option<(&Expr, bool)> {
    let (arg, unsigned) = match_bigint_as_32_inner(expr)?;
    let Expr::Binary(JsBinOp::Shr, l, r) = arg else {
        return None;
    };
    is_bigint_const(r, 32).then_some((l.as_ref(), unsigned))
}

/// Matches `(BigInt(hi_word) << 32n) | BigInt(lo >>> 0)` (in either operand order) and returns
/// `(signed, lo_expr, hi_expr)`.
fn match_bigint_pack(expr: &Expr) -> Option<(bool, &Expr, &Expr)> {
    let Expr::Binary(JsBinOp::BitOr, a, b) = expr else {
        return None;
    };
    fn parse_hi(e: &Expr) -> Option<(bool, &Expr)> {
        let Expr::Binary(JsBinOp::Shl, l, r) = e else {
            return None;
        };
        if !is_bigint_const(r, 32) {
            return None;
        }
        let Expr::Call(callee, args) = l.as_ref() else {
            return None;
        };
        if !matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt") || args.len() != 1 {
            return None;
        }
        match &args[0] {
            Expr::Binary(JsBinOp::UShr, hi_inner, z) if const_i32(z) == Some(0) => {
                Some((false, hi_inner.as_ref()))
            }
            other => Some((true, other)),
        }
    }
    fn parse_lo(e: &Expr) -> Option<&Expr> {
        let Expr::Call(callee, args) = e else {
            return None;
        };
        if !matches!(callee.as_ref(), Expr::Ident(id) if id == "BigInt") || args.len() != 1 {
            return None;
        }
        match &args[0] {
            Expr::Binary(JsBinOp::UShr, lo_inner, z) if const_i32(z) == Some(0) => {
                Some(lo_inner.as_ref())
            }
            _ => None,
        }
    }
    if let (Some((signed, hi)), Some(lo)) = (parse_hi(a), parse_lo(b)) {
        return Some((signed, lo, hi));
    }
    if let (Some((signed, hi)), Some(lo)) = (parse_hi(b), parse_lo(a)) {
        return Some((signed, lo, hi));
    }
    None
}

/// Matches `(d => d === 0n ? null : d)(pack(lo, hi))` (NonZeroU64 niche wrapper).
fn match_nonzero_u64_pack_iife(expr: &Expr) -> Option<(bool, &Expr, &Expr)> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let Expr::Arrow(params, ArrowBody::Expr(body)) = callee.as_ref() else {
        return None;
    };
    let [p] = params.as_slice() else {
        return None;
    };
    let Expr::Cond(cond, t, f) = body.as_ref() else {
        return None;
    };
    let is_eq_zero = match cond.as_ref() {
        Expr::Binary(JsBinOp::StrictEq, l, r) => {
            (matches!(l.as_ref(), Expr::Ident(id) if id == p) && is_bigint_const(r, 0))
                || (is_bigint_const(l, 0) && matches!(r.as_ref(), Expr::Ident(id) if id == p))
        }
        _ => false,
    };
    if !is_eq_zero
        || !matches!(t.as_ref(), Expr::Null)
        || !matches!(f.as_ref(), Expr::Ident(id) if id == p)
    {
        return None;
    }
    match_bigint_pack(&args[0])
}

fn is_pure_bigint_source(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(obj, _) => is_pure_bigint_source(obj),
        Expr::Index(obj, idx) => is_pure_bigint_source(obj) && is_pure_atom(idx),
        _ => false,
    }
}

fn expr_is_canonical_u64(
    expr: &Expr,
    facts: &LoweringFacts,
    canon_u64_locals: &HashSet<String>,
) -> bool {
    if facts.all_bigints_u64 {
        return true;
    }
    match expr {
        Expr::Ident(id) => facts.u64_bigint_params.contains(id) || canon_u64_locals.contains(id),
        Expr::Member(_, prop) => facts.u64_only_fields.contains(prop),
        _ => false,
    }
}

fn expr_is_canonical_i64(
    expr: &Expr,
    facts: &LoweringFacts,
    canon_i64_locals: &HashSet<String>,
) -> bool {
    if facts.all_bigints_i64 {
        return true;
    }
    match expr {
        Expr::Ident(id) => facts.i64_bigint_params.contains(id) || canon_i64_locals.contains(id),
        Expr::Member(_, prop) => facts.i64_only_fields.contains(prop),
        _ => false,
    }
}

/// Elides dead `BigInt` unpack-repack, pack-unpack (including single-slot cell `c[0]`), and
/// local `NonZeroU64` niche pack-unpack round-trips (seen in `yaml-rust2`'s `foldhash` and
/// `hashbrown`). Uses MIR [`LoweringFacts`] to elide `BigInt.asUintN(64, X)` / `BigInt.asIntN(64, X)`
/// completely when `X` is proven canonical `u64` / `i64`, while failing closed to `asUintN`/`asIntN`
/// otherwise.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "direct helper used by i64_pair unit tests")
)]
pub(super) fn elide_dead_bigint_unpack_repack(body: &mut [Stmt], facts: &LoweringFacts) {
    elide_dead_bigint_unpack_repack_impl(body, facts, None);
}

/// Like [`elide_dead_bigint_unpack_repack`], lazily populating `u64_only_fields` /
/// `i64_only_fields` from `table` only when `body` actually mentions `BigInt` and reads named
/// properties (and only on final lowering or small tables, avoiding O(|TypeTable|) scans per
/// inliner probe).
pub(super) fn elide_dead_bigint_unpack_repack_with_table(
    body: &mut [Stmt],
    facts: &LoweringFacts,
    table: &rcgjs_object::jir::types::TypeTable,
    interns: &rcgjs_object::jir::Interns,
    final_lowering: bool,
) {
    let table_ctx =
        (final_lowering || table.descriptors().len() <= 256).then_some((table, interns));
    elide_dead_bigint_unpack_repack_impl(body, facts, table_ctx);
}

fn elide_dead_bigint_unpack_repack_impl(
    body: &mut [Stmt],
    facts: &LoweringFacts,
    table_ctx: Option<(
        &rcgjs_object::jir::types::TypeTable,
        &rcgjs_object::jir::Interns,
    )>,
) {
    let mut mentions_bigint = false;
    let mut has_raw = false;
    let mut shadowed_bigint_or_number = false;
    let mut member_props: HashSet<String> = HashSet::new();
    let collect_props =
        table_ctx.is_some() && facts.u64_only_fields.is_empty() && facts.i64_only_fields.is_empty();
    struct QuickScan<'a> {
        mentions_bigint: &'a mut bool,
        has_raw: &'a mut bool,
        shadowed: &'a mut bool,
        member_props: &'a mut HashSet<String>,
        collect_props: bool,
    }
    impl Visit for QuickScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => return,
                Stmt::Let(n, _) | Stmt::Const(n, _) if n == "BigInt" || n == "Number" => {
                    *self.shadowed = true;
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        if n == "BigInt" || n == "Number" {
                            *self.shadowed = true;
                        }
                    }
                }
                _ => {}
            }
            jsast::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &Expr) {
            match expr {
                Expr::Arrow(..) => jsast::walk_expr(self, expr),
                Expr::Raw(_) => *self.has_raw = true,
                Expr::Ident(id) if id == "BigInt" => *self.mentions_bigint = true,
                Expr::Member(obj, prop) => {
                    if self.collect_props {
                        self.member_props.insert(prop.clone());
                    }
                    self.visit_expr(obj);
                }
                _ => jsast::walk_expr(self, expr),
            }
        }
    }
    QuickScan {
        mentions_bigint: &mut mentions_bigint,
        has_raw: &mut has_raw,
        shadowed: &mut shadowed_bigint_or_number,
        member_props: &mut member_props,
        collect_props,
    }
    .visit_stmts(body);
    if !mentions_bigint || has_raw || shadowed_bigint_or_number {
        return;
    }

    let mut owned_facts: Option<LoweringFacts> = None;
    if let Some((table, interns)) = table_ctx {
        if collect_props && !member_props.is_empty() {
            use rcgjs_object::jir::types::FieldKey;
            let mut field_kinds: HashMap<&str, u8> = HashMap::new();
            for desc in table.descriptors() {
                for field in &desc.js.fields {
                    let FieldKey::Name(str_id) = field.key else {
                        continue;
                    };
                    let Some(fname) = interns.str(str_id) else {
                        continue;
                    };
                    if !member_props.contains(fname) {
                        continue;
                    }
                    let mask = match table.int_info(table.peeled(field.ty)) {
                        Some((false, 64)) => 1,
                        Some((true, 64)) => 2,
                        _ => 4,
                    };
                    *field_kinds.entry(fname).or_insert(0) |= mask;
                }
            }
            if !field_kinds.is_empty() {
                let mut populated = facts.clone();
                for (fname, mask) in field_kinds {
                    if mask == 1 {
                        populated.u64_only_fields.insert(fname.to_owned());
                    } else if mask == 2 {
                        populated.i64_only_fields.insert(fname.to_owned());
                    }
                }
                owned_facts = Some(populated);
            }
        }
    }
    let effective_facts = owned_facts.as_ref().unwrap_or(facts);

    // Phase 1: Elide non-escaping `NonZeroU64` niche pack-unpack locals (`n = (d => d === 0n ? null : d)(pack(lo, hi))`).
    elide_nonzero_u64_niche_packs(body, effective_facts);

    // Phase 2: Straight-line unpack-repack and pack-unpack elision across all blocks.
    let proven_locals = collect_proven_bigint_locals(body, effective_facts);
    let mut env = BigIntElideEnv::default();
    elide_bigint_in_block(body, &mut env, effective_facts, &proven_locals);
}

/// Returns `true` if `id` is a non-local runtime scratch / flat-ABI spill register (`$r1..$rN`,
/// `$__mires_i64_*`) that any function call can clobber.
fn is_scratch_or_spill_global(id: &str) -> bool {
    if id.starts_with("$__mires_") {
        return true;
    }
    if let Some(rest) = id.strip_prefix("$r") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Collects identifiers proven to be non-captured, unshadowed function-local bindings (declared at
/// the top level of `body` or listed as formal integer/BigInt params in `facts`). Only these
/// identifiers are invariant across arbitrary function calls; module-scope globals and flat-ABI
/// spill return registers (`$r1..$rN`) are NOT in this set and must be invalidated on every call.
fn collect_proven_bigint_locals(body: &[Stmt], facts: &LoweringFacts) -> HashSet<String> {
    let mut locals: HashSet<String> = HashSet::new();
    let mut shadowed: HashSet<String> = HashSet::new();
    for stmt in body {
        match stmt {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                locals.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    locals.insert(n.clone());
                }
            }
            Stmt::FunctionDecl { name, .. } => {
                shadowed.insert(name.clone());
            }
            _ => {}
        }
    }
    for p in facts
        .u64_bigint_params
        .iter()
        .chain(facts.i64_bigint_params.iter())
        .chain(facts.u32_int_params.iter())
        .chain(facts.i32_int_params.iter())
    {
        locals.insert(p.clone());
    }

    // Any block-scoped `let`/`const`/catch binding inside a nested statement could shadow a
    // top-level name; exclude those conservatively.
    struct NestedDeclScan<'a>(&'a mut HashSet<String>);
    impl Visit for NestedDeclScan<'_> {
        fn visit_stmt(&mut self, s: &Stmt) {
            match s {
                Stmt::FunctionDecl { name, .. } => {
                    self.0.insert(name.clone());
                    return;
                }
                Stmt::Let(n, _) | Stmt::Const(n, _) => {
                    self.0.insert(n.clone());
                }
                Stmt::Lets(decls) => {
                    for (n, _) in decls {
                        self.0.insert(n.clone());
                    }
                }
                Stmt::TryCatch { binding, .. } => {
                    self.0.insert(binding.clone());
                }
                _ => {}
            }
            jsast::walk_stmt(self, s);
        }
        fn visit_expr(&mut self, e: &Expr) {
            if !matches!(e, Expr::Arrow(..)) {
                jsast::walk_expr(self, e);
            }
        }
    }
    for stmt in body {
        match stmt {
            Stmt::Let(_, init) => {
                if let Some(e) = init {
                    NestedDeclScan(&mut shadowed).visit_expr(e);
                }
            }
            Stmt::Const(_, e) => NestedDeclScan(&mut shadowed).visit_expr(e),
            Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if let Some(e) = init {
                        NestedDeclScan(&mut shadowed).visit_expr(e);
                    }
                }
            }
            Stmt::FunctionDecl { .. } => {}
            other => NestedDeclScan(&mut shadowed).visit_stmt(other),
        }
    }

    for s in &shadowed {
        locals.remove(s);
    }
    let captured = super::ast_util::collect_closure_captured(
        body,
        &locals,
        super::ast_util::ClosureShadowMode::RespectShadowing,
    );
    for c in captured {
        locals.remove(&c);
    }
    locals
}

fn atom_is_call_invariant(expr: &Expr, proven_locals: &HashSet<String>) -> bool {
    match expr {
        Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_) | Expr::Undefined => true,
        Expr::Ident(id) => proven_locals.contains(id),
        _ => false,
    }
}

#[derive(Clone, Default)]
struct BigIntElideEnv {
    /// Local `id` holds `Number(BigInt.asIntN(32, src)) | 0` (low 32 bits of `src`).
    unpacked_lo: HashMap<String, Expr>,
    /// Local `id` holds `Number(BigInt.asIntN(32, src >> 32n)) | 0` (high 32 bits of `src`).
    unpacked_hi: HashMap<String, Expr>,
    /// Local `id` holds `pack(lo, hi)` where `lo` and `hi` are pure atoms.
    packed_var: HashMap<String, (Expr, Expr)>,
    /// Single-slot cell `c[0]` holds `pack(lo, hi)` where `lo` and `hi` are pure atoms.
    packed_cell0: HashMap<String, (Expr, Expr)>,
    /// Locals known to hold canonical `u64` / `i64` `BigInt` values.
    canon_u64_locals: HashSet<String>,
    canon_i64_locals: HashSet<String>,
}

impl BigIntElideEnv {
    fn invalidate_ident(&mut self, id: &str) {
        self.unpacked_lo.remove(id);
        self.unpacked_lo
            .retain(|_, src| !super::ast_util::expr_reads_ident(src, id));
        self.unpacked_hi.remove(id);
        self.unpacked_hi
            .retain(|_, src| !super::ast_util::expr_reads_ident(src, id));
        self.packed_var.remove(id);
        self.packed_var.retain(|_, (lo, hi)| {
            !super::ast_util::expr_reads_ident(lo, id) && !super::ast_util::expr_reads_ident(hi, id)
        });
        self.packed_cell0.remove(id);
        self.packed_cell0.retain(|_, (lo, hi)| {
            !super::ast_util::expr_reads_ident(lo, id) && !super::ast_util::expr_reads_ident(hi, id)
        });
        self.canon_u64_locals.remove(id);
        self.canon_i64_locals.remove(id);
    }

    /// Invalidates all heap-backed expressions AND all non-local / closure-captured identifiers
    /// (such as flat-ABI spill return registers `$r1..$rN`, `$__mires_i64_*` scratch globals, and
    /// module-level mutable statics) that an intervening call or heap store could overwrite.
    fn invalidate_heap(&mut self, proven_locals: &HashSet<String>) {
        self.unpacked_lo.retain(|dst, src| {
            proven_locals.contains(dst)
                && matches!(src, Expr::Ident(id) if proven_locals.contains(id))
        });
        self.unpacked_hi.retain(|dst, src| {
            proven_locals.contains(dst)
                && matches!(src, Expr::Ident(id) if proven_locals.contains(id))
        });
        self.packed_var.retain(|dst, (lo, hi)| {
            proven_locals.contains(dst)
                && atom_is_call_invariant(lo, proven_locals)
                && atom_is_call_invariant(hi, proven_locals)
        });
        self.packed_cell0.clear();
        self.canon_u64_locals
            .retain(|id| proven_locals.contains(id));
        self.canon_i64_locals
            .retain(|id| proven_locals.contains(id));
    }
}

/// Returns `true` when `expr` contains any call outside pure `BigInt`/`Number` pack/unpack helpers
/// or any embedded assignment / mutation that could alter evaluation-order state within `expr`.
fn expr_has_non_bigint_effect(expr: &Expr) -> bool {
    let mut hit = false;
    struct EffectScan<'a>(&'a mut bool);
    impl Visit for EffectScan<'_> {
        fn visit_expr(&mut self, e: &Expr) {
            if *self.0 || matches!(e, Expr::Arrow(..)) {
                return;
            }
            match e {
                Expr::Assign(..) | Expr::CompoundAssign(..) | Expr::New(..) | Expr::Raw(_) => {
                    *self.0 = true;
                }
                Expr::Call(callee, args) => {
                    let is_pure_builtin = matches!(
                        callee.as_ref(),
                        Expr::Ident(id) if id == "BigInt" || id == "Number"
                    ) || matches!(
                        callee.as_ref(),
                        Expr::Member(obj, prop)
                            if matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt")
                                && matches!(prop.as_str(), "asIntN" | "asUintN")
                    );
                    if !is_pure_builtin {
                        *self.0 = true;
                        return;
                    }
                    for a in args {
                        self.visit_expr(a);
                    }
                }
                _ => jsast::walk_expr(self, e),
            }
        }
    }
    EffectScan(&mut hit).visit_expr(expr);
    hit
}

fn rewrite_bigint_expr(
    expr: &mut Expr,
    env: &BigIntElideEnv,
    facts: &LoweringFacts,
    proven_locals: &HashSet<String>,
) {
    // If `expr` itself contains an impure call or nested assignment, avoid substituting mutable
    // heap/non-local sources or any ident written inside `expr` across intra-expression order.
    let safe_env;
    let effective_env = if expr_has_non_bigint_effect(expr) {
        let mut cloned = env.clone();
        cloned.invalidate_heap(proven_locals);
        let mut written = HashSet::new();
        super::ast_util::collect_written_idents_expr(expr, &mut written);
        for id in written {
            cloned.invalidate_ident(&id);
        }
        safe_env = cloned;
        &safe_env
    } else {
        env
    };
    // Bottom-up so nested packs/unpacks simplify cleanly first.
    struct Walk<'a> {
        env: &'a BigIntElideEnv,
        facts: &'a LoweringFacts,
    }
    impl VisitMut for Walk<'_> {
        fn visit_expr_mut(&mut self, e: &mut Expr) {
            if matches!(e, Expr::Arrow(..)) {
                return;
            }
            jsast::walk_expr_mut(self, e);

            // 1. Direct or tracked unpack of a packed local / cell / inline pack.
            if let Some((src, unsigned)) = match_bigint_unpack_lo(e) {
                let repl = if let Some((_, lo, _)) = match_bigint_pack(src) {
                    is_pure_atom(lo).then(|| wrap_32_word(lo.clone(), unsigned))
                } else if let Expr::Ident(id) = src {
                    self.env
                        .packed_var
                        .get(id)
                        .map(|(lo, _)| wrap_32_word(lo.clone(), unsigned))
                } else if let Expr::Index(base, idx) = src {
                    if let (Expr::Ident(c), Some(0)) = (base.as_ref(), const_i32(idx)) {
                        self.env
                            .packed_cell0
                            .get(c)
                            .map(|(lo, _)| wrap_32_word(lo.clone(), unsigned))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(r) = repl {
                    *e = r;
                    return;
                }
            }
            if let Some((src, unsigned)) = match_bigint_unpack_hi(e) {
                let repl = if let Some((_, _, hi)) = match_bigint_pack(src) {
                    is_pure_atom(hi).then(|| wrap_32_word(hi.clone(), unsigned))
                } else if let Expr::Ident(id) = src {
                    self.env
                        .packed_var
                        .get(id)
                        .map(|(_, hi)| wrap_32_word(hi.clone(), unsigned))
                } else if let Expr::Index(base, idx) = src {
                    if let (Expr::Ident(c), Some(0)) = (base.as_ref(), const_i32(idx)) {
                        self.env
                            .packed_cell0
                            .get(c)
                            .map(|(_, hi)| wrap_32_word(hi.clone(), unsigned))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(r) = repl {
                    *e = r;
                    return;
                }
            }

            // 2. Direct or tracked unpack-then-repack:
            //    `(BigInt(hi [>>> 0]) << 32n) | BigInt(lo >>> 0)` where `lo` and `hi` unpack the
            //    same pure `BigInt` source `X`.
            if let Some((signed, lo_raw, hi_raw)) = match_bigint_pack(e) {
                let lo_src = match_bigint_unpack_lo(lo_raw)
                    .map(|(s, _)| s.clone())
                    .or_else(|| {
                        if let Expr::Ident(id) = strip_i32_u32_wrap(lo_raw) {
                            self.env.unpacked_lo.get(id).cloned()
                        } else {
                            None
                        }
                    });
                let hi_src = match_bigint_unpack_hi(hi_raw)
                    .map(|(s, _)| s.clone())
                    .or_else(|| {
                        if let Expr::Ident(id) = strip_i32_u32_wrap(hi_raw) {
                            self.env.unpacked_hi.get(id).cloned()
                        } else {
                            None
                        }
                    });
                if let (Some(ls), Some(hs)) = (lo_src, hi_src) {
                    if ls == hs && is_pure_bigint_source(&ls) {
                        let is_canon = if signed {
                            expr_is_canonical_i64(&ls, self.facts, &self.env.canon_i64_locals)
                        } else {
                            expr_is_canonical_u64(&ls, self.facts, &self.env.canon_u64_locals)
                        };
                        if is_canon {
                            *e = ls;
                        } else {
                            let method = if signed { "asIntN" } else { "asUintN" };
                            *e = jsast::call(
                                jsast::member(jsast::id("BigInt"), method),
                                vec![jsast::num(64.0), ls],
                            );
                        }
                    }
                }
            }
        }
    }
    Walk {
        env: effective_env,
        facts,
    }
    .visit_expr_mut(expr);
}

fn record_bigint_binding(env: &mut BigIntElideEnv, dst: &str, rhs: &Expr) {
    let lo_src = match_bigint_unpack_lo(rhs)
        .map(|(e, _)| e)
        .filter(|e| is_pure_bigint_source(e))
        .cloned();
    let hi_src = match_bigint_unpack_hi(rhs)
        .map(|(e, _)| e)
        .filter(|e| is_pure_bigint_source(e))
        .cloned();
    let packed = match_bigint_pack(rhs).and_then(|(signed, lo, hi)| {
        let lo_s = strip_i32_u32_wrap(lo);
        let hi_s = strip_i32_u32_wrap(hi);
        (is_pure_atom(lo_s) && is_pure_atom(hi_s)).then(|| (signed, lo_s.clone(), hi_s.clone()))
    });
    let is_canon_u64 = matches!(
        rhs,
        Expr::Call(c, a) if a.len() == 2
            && matches!(c.as_ref(), Expr::Member(o, p) if matches!(o.as_ref(), Expr::Ident(i) if i == "BigInt") && p == "asUintN")
            && const_i32(&a[0]) == Some(64)
    ) || packed.as_ref().is_some_and(|(s, _, _)| !s);
    let is_canon_i64 = matches!(
        rhs,
        Expr::Call(c, a) if a.len() == 2
            && matches!(c.as_ref(), Expr::Member(o, p) if matches!(o.as_ref(), Expr::Ident(i) if i == "BigInt") && p == "asIntN")
            && const_i32(&a[0]) == Some(64)
    ) || packed.as_ref().is_some_and(|(s, _, _)| *s);

    env.invalidate_ident(dst);
    if let Some(src) = lo_src {
        if !super::ast_util::expr_reads_ident(&src, dst) {
            env.unpacked_lo.insert(dst.to_owned(), src);
        }
    }
    if let Some(src) = hi_src {
        if !super::ast_util::expr_reads_ident(&src, dst) {
            env.unpacked_hi.insert(dst.to_owned(), src);
        }
    }
    if let Some((_, lo, hi)) = packed {
        if !super::ast_util::expr_reads_ident(&lo, dst)
            && !super::ast_util::expr_reads_ident(&hi, dst)
        {
            env.packed_var.insert(dst.to_owned(), (lo, hi));
        }
    }
    if is_canon_u64 {
        env.canon_u64_locals.insert(dst.to_owned());
    }
    if is_canon_i64 {
        env.canon_i64_locals.insert(dst.to_owned());
    }
}

fn invalidate_expr_effects(expr: &Expr, env: &mut BigIntElideEnv, proven_locals: &HashSet<String>) {
    let mut written = HashSet::new();
    super::ast_util::collect_written_idents_expr(expr, &mut written);
    for id in written {
        env.invalidate_ident(&id);
    }
    if super::ast_util::expr_has_call(expr) && !is_pure_bigint_expr_call(expr) {
        env.invalidate_heap(proven_locals);
    }
}

fn process_bigint_stmt_expr(
    expr: &mut Expr,
    env: &mut BigIntElideEnv,
    facts: &LoweringFacts,
    proven_locals: &HashSet<String>,
) {
    match expr {
        Expr::Seq(items) => {
            for item in items {
                process_bigint_stmt_expr(item, env, facts, proven_locals);
            }
        }
        Expr::Assign(lhs, rhs) => {
            rewrite_bigint_expr(rhs, env, facts, proven_locals);
            invalidate_expr_effects(rhs, env, proven_locals);
            if let Expr::Ident(dst) = lhs.as_ref() {
                let dst = dst.clone();
                record_bigint_binding(env, &dst, rhs);
                return;
            }
            if let Expr::Index(base, idx) = lhs.as_ref() {
                if let (Expr::Ident(c), Some(0)) = (base.as_ref(), const_i32(idx)) {
                    let c = c.clone();
                    env.invalidate_heap(proven_locals);
                    if let Some((_, lo, hi)) = match_bigint_pack(rhs) {
                        let lo_s = strip_i32_u32_wrap(lo);
                        let hi_s = strip_i32_u32_wrap(hi);
                        if is_pure_atom(lo_s)
                            && is_pure_atom(hi_s)
                            && !super::ast_util::expr_reads_ident(lo_s, &c)
                            && !super::ast_util::expr_reads_ident(hi_s, &c)
                        {
                            env.packed_cell0.insert(c, (lo_s.clone(), hi_s.clone()));
                        }
                    }
                    return;
                }
            }
            rewrite_bigint_expr(lhs, env, facts, proven_locals);
            invalidate_expr_effects(lhs, env, proven_locals);
            env.invalidate_heap(proven_locals);
        }
        other => {
            rewrite_bigint_expr(other, env, facts, proven_locals);
            let mut w = HashSet::new();
            super::ast_util::collect_written_idents_expr(other, &mut w);
            for id in w {
                env.invalidate_ident(&id);
            }
            if super::ast_util::expr_has_call(other) {
                env.invalidate_heap(proven_locals);
            }
        }
    }
}

fn is_pure_bigint_expr_call(expr: &Expr) -> bool {
    if let Some((_, lo, hi)) = match_bigint_pack(expr) {
        return !expr_has_non_bigint_effect(lo) && !expr_has_non_bigint_effect(hi);
    }
    if let Some((src, _)) = match_bigint_unpack_lo(expr) {
        return !expr_has_non_bigint_effect(src);
    }
    if let Some((src, _)) = match_bigint_unpack_hi(expr) {
        return !expr_has_non_bigint_effect(src);
    }
    false
}

fn case_ends_without_fallthrough(body: &[Stmt]) -> bool {
    matches!(
        body.last(),
        Some(Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_) | Stmt::Throw(_))
    )
}

fn elide_bigint_in_block(
    stmts: &mut [Stmt],
    env: &mut BigIntElideEnv,
    facts: &LoweringFacts,
    proven_locals: &HashSet<String>,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::FunctionDecl { .. } => {}
            Stmt::ExprStmt(e) => process_bigint_stmt_expr(e, env, facts, proven_locals),
            Stmt::Let(n, None) => {
                env.invalidate_ident(n);
            }
            Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                rewrite_bigint_expr(rhs, env, facts, proven_locals);
                invalidate_expr_effects(rhs, env, proven_locals);
                let n = n.clone();
                record_bigint_binding(env, &n, rhs);
            }
            Stmt::Lets(decls) => {
                for (n, init) in decls {
                    if let Some(rhs) = init {
                        rewrite_bigint_expr(rhs, env, facts, proven_locals);
                        invalidate_expr_effects(rhs, env, proven_locals);
                        record_bigint_binding(env, n, rhs);
                    } else {
                        env.invalidate_ident(n);
                    }
                }
            }
            Stmt::Return(Some(e)) | Stmt::Throw(e) => {
                rewrite_bigint_expr(e, env, facts, proven_locals);
            }
            Stmt::If(c, then_b, else_b) => {
                rewrite_bigint_expr(c, env, facts, proven_locals);
                let mut w = HashSet::new();
                super::ast_util::collect_written_idents_expr(c, &mut w);
                for id in &w {
                    env.invalidate_ident(id);
                }
                if super::ast_util::expr_has_call(c) && !is_pure_bigint_expr_call(c) {
                    env.invalidate_heap(proven_locals);
                }
                let mut t_env = env.clone();
                elide_bigint_in_block(then_b, &mut t_env, facts, proven_locals);
                super::ast_util::collect_written_idents_stmts_with(
                    then_b,
                    &mut w,
                    super::ast_util::WriteScanMode::NON_DIVERGING,
                );
                if let Some(eb) = else_b {
                    let mut e_env = env.clone();
                    elide_bigint_in_block(eb, &mut e_env, facts, proven_locals);
                    super::ast_util::collect_written_idents_stmts_with(
                        eb,
                        &mut w,
                        super::ast_util::WriteScanMode::NON_DIVERGING,
                    );
                }
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_heap(proven_locals);
            }
            Stmt::Block(b) => elide_bigint_in_block(b, env, facts, proven_locals),
            Stmt::Labeled(_, inner) => {
                let mut inner_env = env.clone();
                elide_bigint_in_block(
                    std::slice::from_mut(inner.as_mut()),
                    &mut inner_env,
                    facts,
                    proven_locals,
                );
                let mut w = HashSet::new();
                super::ast_util::collect_written_idents_stmts_with(
                    std::slice::from_ref(inner.as_ref()),
                    &mut w,
                    super::ast_util::WriteScanMode::ALL,
                );
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_heap(proven_locals);
            }
            Stmt::LoopForever(_, b) => {
                let mut w = HashSet::new();
                super::ast_util::collect_written_idents_stmts_with(
                    b,
                    &mut w,
                    super::ast_util::WriteScanMode::ALL,
                );
                for id in &w {
                    env.invalidate_ident(id);
                }
                env.invalidate_heap(proven_locals);
                let mut inner_env = env.clone();
                elide_bigint_in_block(b, &mut inner_env, facts, proven_locals);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_heap(proven_locals);
            }
            Stmt::While(cond, b) => {
                let mut w = HashSet::new();
                super::ast_util::collect_written_idents_expr(cond, &mut w);
                super::ast_util::collect_written_idents_stmts_with(
                    b,
                    &mut w,
                    super::ast_util::WriteScanMode::ALL,
                );
                for id in &w {
                    env.invalidate_ident(id);
                }
                env.invalidate_heap(proven_locals);
                rewrite_bigint_expr(cond, env, facts, proven_locals);
                let mut inner_env = env.clone();
                invalidate_expr_effects(cond, &mut inner_env, proven_locals);
                elide_bigint_in_block(b, &mut inner_env, facts, proven_locals);
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_heap(proven_locals);
            }
            Stmt::Switch(d, cases) => {
                rewrite_bigint_expr(d, env, facts, proven_locals);
                invalidate_expr_effects(d, env, proven_locals);
                let mut w = HashSet::new();
                let mut prev_fell_through = false;
                let mut prev_writes: HashSet<String> = HashSet::new();
                for c in cases {
                    let mut c_env = env.clone();
                    if prev_fell_through {
                        for id in &prev_writes {
                            c_env.invalidate_ident(id);
                        }
                        c_env.invalidate_heap(proven_locals);
                    }
                    elide_bigint_in_block(&mut c.body, &mut c_env, facts, proven_locals);
                    let mut case_w = HashSet::new();
                    super::ast_util::collect_written_idents_stmts_with(
                        &c.body,
                        &mut case_w,
                        super::ast_util::WriteScanMode::ALL,
                    );
                    if !case_ends_without_fallthrough(&c.body) {
                        prev_fell_through = true;
                        prev_writes.extend(case_w.iter().cloned());
                    } else {
                        prev_fell_through = false;
                        prev_writes.clear();
                    }
                    w.extend(case_w);
                }
                for id in w {
                    env.invalidate_ident(&id);
                }
                env.invalidate_heap(proven_locals);
            }
            Stmt::TryCatch { body, handler, .. } => {
                let mut b_env = env.clone();
                elide_bigint_in_block(body, &mut b_env, facts, proven_locals);
                *env = BigIntElideEnv::default();
                let mut h_env = BigIntElideEnv::default();
                elide_bigint_in_block(handler, &mut h_env, facts, proven_locals);
            }
            _ => {}
        }
    }
}

/// Elides local `NonZeroU64` niche wrappers `n = (d => d === 0n ? null : d)(pack(lo, hi))`
/// when `n` is a single-def local that is ONLY ever compared against `null` (`=== null` /
/// `!== null`) and unpacked via `BigInt.asIntN(32, n)` / `n >> 32n` while `lo` and `hi` are
/// never reassigned or clobbered across the function.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass NonZeroU64 niche discovery, soundness filtering, and AST rewrite"
)]
fn elide_nonzero_u64_niche_packs(body: &mut [Stmt], facts: &LoweringFacts) {
    let mut local_names: HashSet<String> = HashSet::new();
    for s in body.iter() {
        match s {
            Stmt::Let(n, _) | Stmt::Const(n, _) => {
                local_names.insert(n.clone());
            }
            Stmt::Lets(decls) => {
                for (n, _) in decls {
                    local_names.insert(n.clone());
                }
            }
            _ => {}
        }
    }
    if local_names.is_empty() {
        return;
    }

    let proven_locals = collect_proven_bigint_locals(body, facts);
    let mut def_counts: HashMap<String, usize> = HashMap::new();
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    let mut last_write_ord: HashMap<String, usize> = HashMap::new();
    let mut cand_def_ord: HashMap<String, usize> = HashMap::new();
    let mut loop_written: HashSet<String> = HashSet::new();
    let mut closure_idents: HashSet<String> = HashSet::new();
    let mut candidates: HashMap<String, (Expr, Expr)> = HashMap::new();
    let mut disqualified: HashSet<String> = HashSet::new();
    let mut has_non_bigint_call = false;

    struct NicheScan<'a> {
        local_names: &'a HashSet<String>,
        def_counts: &'a mut HashMap<String, usize>,
        write_counts: &'a mut HashMap<String, usize>,
        last_write_ord: &'a mut HashMap<String, usize>,
        cand_def_ord: &'a mut HashMap<String, usize>,
        loop_written: &'a mut HashSet<String>,
        closure_idents: &'a mut HashSet<String>,
        candidates: &'a mut HashMap<String, (Expr, Expr)>,
        disqualified: &'a mut HashSet<String>,
        has_non_bigint_call: &'a mut bool,
        loop_depth: usize,
        ord: usize,
    }
    impl NicheScan<'_> {
        fn record_write(&mut self, dst: &str) {
            self.ord += 1;
            *self.write_counts.entry(dst.to_owned()).or_insert(0) += 1;
            self.last_write_ord.insert(dst.to_owned(), self.ord);
            if self.loop_depth > 0 {
                self.loop_written.insert(dst.to_owned());
            }
        }
        fn check_def(&mut self, dst: &str, rhs: &Expr) {
            *self.def_counts.entry(dst.to_owned()).or_insert(0) += 1;
            self.record_write(dst);
            let def_ord = self.ord;
            if let Some((_, lo, hi)) = match_nonzero_u64_pack_iife(rhs) {
                let lo_s = strip_i32_u32_wrap(lo);
                let hi_s = strip_i32_u32_wrap(hi);
                if self.local_names.contains(dst)
                    && is_pure_atom(lo_s)
                    && is_pure_atom(hi_s)
                    && !super::ast_util::expr_reads_ident(lo_s, dst)
                    && !super::ast_util::expr_reads_ident(hi_s, dst)
                {
                    if let Expr::Ident(id) = lo_s {
                        self.disqualified.insert(id.clone());
                    }
                    if let Expr::Ident(id) = hi_s {
                        self.disqualified.insert(id.clone());
                    }
                    self.cand_def_ord.insert(dst.to_owned(), def_ord);
                    self.candidates
                        .insert(dst.to_owned(), (lo_s.clone(), hi_s.clone()));
                    return;
                }
            }
            self.disqualified.insert(dst.to_owned());
            self.visit_expr(rhs);
        }
    }
    impl Visit for NicheScan<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            match stmt {
                Stmt::FunctionDecl { body, .. } => {
                    struct FnRead<'a>(&'a mut HashSet<String>, &'a mut HashSet<String>);
                    impl Visit for FnRead<'_> {
                        fn visit_expr(&mut self, e: &Expr) {
                            if let Expr::Ident(id) = e {
                                self.0.insert(id.clone());
                                self.1.insert(id.clone());
                            }
                            jsast::walk_expr(self, e);
                        }
                    }
                    FnRead(self.disqualified, self.closure_idents).visit_stmts(body);
                }
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => self.check_def(n, rhs),
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            self.check_def(n, rhs);
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let Expr::Ident(dst) = lhs.as_ref() {
                        self.check_def(dst, rhs);
                        return;
                    }
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
                Stmt::LoopForever(_, b) => {
                    self.loop_depth += 1;
                    self.visit_stmts(b);
                    self.loop_depth -= 1;
                }
                Stmt::While(c, b) => {
                    self.loop_depth += 1;
                    self.visit_expr(c);
                    self.visit_stmts(b);
                    self.loop_depth -= 1;
                }
                _ => jsast::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                // Any variable read inside a nested closure is disqualified.
                struct ClosureRead<'a>(&'a mut HashSet<String>, &'a mut HashSet<String>);
                impl Visit for ClosureRead<'_> {
                    fn visit_expr(&mut self, e: &Expr) {
                        if let Expr::Ident(id) = e {
                            self.0.insert(id.clone());
                            self.1.insert(id.clone());
                        }
                        jsast::walk_expr(self, e);
                    }
                }
                ClosureRead(self.disqualified, self.closure_idents).visit_expr(expr);
                return;
            }
            if let Expr::Call(callee, _) = expr {
                let is_pure_builtin = matches!(
                    callee.as_ref(),
                    Expr::Ident(id) if id == "BigInt" || id == "Number"
                ) || matches!(
                    callee.as_ref(),
                    Expr::Member(obj, prop)
                        if matches!(obj.as_ref(), Expr::Ident(id) if id == "BigInt")
                            && matches!(prop.as_str(), "asIntN" | "asUintN")
                );
                if !is_pure_builtin {
                    *self.has_non_bigint_call = true;
                }
            }
            // Allowed read 1: `n === null` / `n !== null` / `null === n` / `null !== n`.
            if let Expr::Binary(JsBinOp::StrictEq | JsBinOp::StrictNe, l, r) = expr {
                if (matches!(l.as_ref(), Expr::Ident(_)) && matches!(r.as_ref(), Expr::Null))
                    || (matches!(l.as_ref(), Expr::Null) && matches!(r.as_ref(), Expr::Ident(_)))
                {
                    return;
                }
            }
            // Allowed read 2: `Number(BigInt.asIntN(32, n))` / `Number(BigInt.asIntN(32, n >> 32n))`.
            if let Some((Expr::Ident(_), _)) = match_bigint_unpack_lo(expr) {
                return;
            }
            if let Some((Expr::Ident(_), _)) = match_bigint_unpack_hi(expr) {
                return;
            }
            if let Expr::Assign(lhs, rhs) | Expr::CompoundAssign(_, lhs, rhs) = expr {
                if let Expr::Ident(dst) = lhs.as_ref() {
                    self.record_write(dst);
                    self.disqualified.insert(dst.clone());
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
                return;
            }
            if let Expr::Ident(id) = expr {
                self.disqualified.insert(id.clone());
                return;
            }
            jsast::walk_expr(self, expr);
        }
    }
    NicheScan {
        local_names: &local_names,
        def_counts: &mut def_counts,
        write_counts: &mut write_counts,
        last_write_ord: &mut last_write_ord,
        cand_def_ord: &mut cand_def_ord,
        loop_written: &mut loop_written,
        closure_idents: &mut closure_idents,
        candidates: &mut candidates,
        disqualified: &mut disqualified,
        has_non_bigint_call: &mut has_non_bigint_call,
        loop_depth: 0,
        ord: 0,
    }
    .visit_stmts(body);

    // Retain only single-def candidates whose `lo`/`hi` atoms cannot change between `n`'s
    // definition and any unpack of `n`.
    candidates.retain(|name, (lo, hi)| {
        if disqualified.contains(name)
            || !proven_locals.contains(name)
            || def_counts.get(name).copied() != Some(1)
        {
            return false;
        }
        let Some(def_ord) = cand_def_ord.get(name).copied() else {
            return false;
        };
        let atom_stable = |e: &Expr| match e {
            Expr::Ident(id) => {
                if is_scratch_or_spill_global(id)
                    || closure_idents.contains(id)
                    || loop_written.contains(id)
                {
                    return false;
                }
                let writes = write_counts.get(id).copied().unwrap_or(0);
                if proven_locals.contains(id) {
                    writes == 0
                        || (writes == 1
                            && last_write_ord.get(id).copied().is_some_and(|w| w < def_ord))
                } else {
                    // Unclassified identifier (e.g. a formal parameter when `facts` is empty):
                    // never reassigned anywhere in `body`, and never clobbered by a call.
                    writes == 0 && !has_non_bigint_call
                }
            }
            Expr::Num(_) | Expr::RawNum(_) => true,
            _ => false,
        };
        atom_stable(lo) && atom_stable(hi)
    });
    if candidates.is_empty() {
        return;
    }

    struct NicheRewriter<'a>(&'a HashMap<String, (Expr, Expr)>);
    impl VisitMut for NicheRewriter<'_> {
        fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
            match stmt {
                Stmt::FunctionDecl { .. } => {}
                Stmt::Let(n, Some(rhs)) | Stmt::Const(n, rhs) => {
                    if let Some((lo, hi)) = self.0.get(n) {
                        *rhs = jsast::cond(
                            jsast::binary(
                                JsBinOp::StrictEq,
                                jsast::binary(JsBinOp::BitOr, lo.clone(), hi.clone()),
                                jsast::num(0.0),
                            ),
                            jsast::null(),
                            jsast::num(1.0),
                        );
                        return;
                    }
                    self.visit_expr_mut(rhs);
                }
                Stmt::Lets(decls) => {
                    for (n, init) in decls {
                        if let Some(rhs) = init {
                            if let Some((lo, hi)) = self.0.get(n) {
                                *rhs = jsast::cond(
                                    jsast::binary(
                                        JsBinOp::StrictEq,
                                        jsast::binary(JsBinOp::BitOr, lo.clone(), hi.clone()),
                                        jsast::num(0.0),
                                    ),
                                    jsast::null(),
                                    jsast::num(1.0),
                                );
                            } else {
                                self.visit_expr_mut(rhs);
                            }
                        }
                    }
                }
                Stmt::ExprStmt(Expr::Assign(lhs, rhs)) => {
                    if let Expr::Ident(n) = lhs.as_ref() {
                        if let Some((lo, hi)) = self.0.get(n) {
                            **rhs = jsast::cond(
                                jsast::binary(
                                    JsBinOp::StrictEq,
                                    jsast::binary(JsBinOp::BitOr, lo.clone(), hi.clone()),
                                    jsast::num(0.0),
                                ),
                                jsast::null(),
                                jsast::num(1.0),
                            );
                            return;
                        }
                    }
                    self.visit_expr_mut(lhs);
                    self.visit_expr_mut(rhs);
                }
                _ => jsast::walk_stmt_mut(self, stmt),
            }
        }
        fn visit_expr_mut(&mut self, expr: &mut Expr) {
            if matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if let Some((Expr::Ident(n), unsigned)) = match_bigint_unpack_lo(expr) {
                if let Some((lo, _)) = self.0.get(n) {
                    *expr = wrap_32_word(lo.clone(), unsigned);
                    return;
                }
            }
            if let Some((Expr::Ident(n), unsigned)) = match_bigint_unpack_hi(expr) {
                if let Some((_, hi)) = self.0.get(n) {
                    *expr = wrap_32_word(hi.clone(), unsigned);
                    return;
                }
            }
            jsast::walk_expr_mut(self, expr);
        }
    }
    NicheRewriter(&candidates).visit_stmts_mut(body);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::item::Availability;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::repr::{FuncBuilder, RTerm};
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use rcgjs_object::jir::summary::{ItemClass, ItemSummary, SemanticKey};
    use rcgjs_object::object::BlobRef;
    use rcgjs_object::opts::Opts;

    fn with_cx(f: impl FnOnce(&mut JsCx<'_>, &mut Vec<Stmt>)) {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: rcgjs_object::jir::semantic::InlineHint::None,
                },
                arguments: Vec::new(),
                result: TypeId(1),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let interns = Interns::new();
        let opts = Opts::default();
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary {
            key: SemanticKey {
                link_name: "test".to_owned(),
                item: None,
            },
            body_hash: None,
            semantic_hash: None,
            availability: Availability::Available,
            deps: Vec::new(),
            abi: None,
            physical: None,
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            order: None,
            dts: false,
            fallback: BlobRef {
                offset: 0,
                clen: 0,
                ulen: 0,
            },
            body: None,
            origin: None,
            estimated_bytes: 0,
            class: ItemClass::default(),
        };
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        let mut stmts = Vec::new();
        f(&mut cx, &mut stmts);
    }

    #[test]
    fn shl_shr_rotate_peepholes_fold_zero_lanes_and_one_u64_bitmask() {
        with_cx(|cx, stmts| {
            // 1u64 << f (byteset bitmask in TwoWaySearcher): no `0 <<` and no `1 >>> 1`
            let (lo, hi) = shl_pair(
                cx,
                stmts,
                (jsast::num(1.0), jsast::num(0.0)),
                jsast::id("f"),
            );
            let lo_s = jsast::expr_to_string(&lo);
            let hi_s = jsast::expr_to_string(&hi);
            assert!(
                !lo_s.contains("0 <<") && !hi_s.contains("0 <<"),
                "{lo_s} / {hi_s}"
            );
            assert!(!hi_s.contains(">>> 1"), "{hi_s}");

            // (v, 0) << 8: no `0 << 8 |`
            let (lo8, hi8) = shl_pair(
                cx,
                stmts,
                (jsast::id("v"), jsast::num(0.0)),
                jsast::num(8.0),
            );
            assert_eq!(jsast::expr_to_string(&lo8), "v << 8");
            assert_eq!(jsast::expr_to_string(&hi8), "v >>> 24");

            // (v, 0) >>> k (unsigned dynamic shift): folds hi to 0 and keeps | 0 on lo
            let (rlo, rhi) = shr_pair(
                cx,
                stmts,
                false,
                (jsast::id("v"), jsast::num(0.0)),
                jsast::id("k"),
            );
            let rlo_s = jsast::expr_to_string(&rlo);
            assert!(!rlo_s.contains("0 <<"), "{rlo_s}");
            assert!(
                rlo_s.contains("| 0"),
                "dynamic u32>>>k must stay Int32: {rlo_s}"
            );
            assert_eq!(jsast::expr_to_string(&rhi), "0");

            // rotate_left((v, 0), 8): folds zero lane terms away
            let (rot_lo, rot_hi) = rotate_pair(
                cx,
                stmts,
                true,
                (jsast::id("v"), jsast::num(0.0)),
                jsast::num(8.0),
            );
            assert_eq!(jsast::expr_to_string(&rot_lo), "v << 8");
            assert_eq!(jsast::expr_to_string(&rot_hi), "v >>> 24");
        });
    }

    #[test]
    fn peepholes_preserve_impure_call_operands() {
        let bump = |tag: f64| jsast::call(jsast::id("bump"), vec![jsast::num(tag)]);
        let stmts_contain = |stmts: &[Stmt], needle: &str| {
            stmts.iter().any(|s| match s {
                Stmt::ExprStmt(e) | Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
                    jsast::expr_to_string(e).contains(needle)
                }
                _ => false,
            })
        };

        // 0u64 << call(), 0u64 >> call(), 0i64 >> call(), rotate_pair(0, call())
        with_cx(|cx, stmts| {
            let (lo, hi) = shl_pair(cx, stmts, (jsast::num(0.0), jsast::num(0.0)), bump(1.0));
            assert_eq!(jsast::expr_to_string(&lo), "0");
            assert_eq!(jsast::expr_to_string(&hi), "0");
            assert!(stmts_contain(stmts, "bump(1)"), "{stmts:?}");
        });
        with_cx(|cx, stmts| {
            let (lo, hi) = shr_pair(
                cx,
                stmts,
                false,
                (jsast::num(0.0), jsast::num(0.0)),
                bump(2.0),
            );
            assert_eq!(jsast::expr_to_string(&lo), "0");
            assert_eq!(jsast::expr_to_string(&hi), "0");
            assert!(stmts_contain(stmts, "bump(2)"), "{stmts:?}");
        });
        with_cx(|cx, stmts| {
            let (lo, hi) = shr_pair(
                cx,
                stmts,
                true,
                (jsast::num(0.0), jsast::num(0.0)),
                bump(3.0),
            );
            assert_eq!(jsast::expr_to_string(&lo), "0");
            assert_eq!(jsast::expr_to_string(&hi), "0");
            assert!(stmts_contain(stmts, "bump(3)"), "{stmts:?}");
        });
        with_cx(|cx, stmts| {
            let (lo, hi) = rotate_pair(
                cx,
                stmts,
                true,
                (jsast::num(0.0), jsast::num(0.0)),
                bump(4.0),
            );
            assert_eq!(jsast::expr_to_string(&lo), "0");
            assert_eq!(jsast::expr_to_string(&hi), "0");
            assert!(stmts_contain(stmts, "bump(4)"), "{stmts:?}");
        });

        // Constant shifts dropping one lane (`k >= 32`) & `0u64 * call()`
        with_cx(|cx, stmts| {
            let (lo, hi) = shl_pair(cx, stmts, (bump(5.0), bump(6.0)), jsast::num(32.0));
            assert!(stmts_contain(stmts, "bump(5)"), "{stmts:?}");
            assert!(stmts_contain(stmts, "bump(6)"), "{stmts:?}");
            assert_eq!(jsast::expr_to_string(&lo), "0");
            assert!(!jsast::expr_to_string(&hi).is_empty());
        });
        with_cx(|cx, stmts| {
            let (lo, hi) = shr_pair(cx, stmts, false, (bump(7.0), bump(8.0)), jsast::num(40.0));
            assert!(stmts_contain(stmts, "bump(7)"), "{stmts:?}");
            assert!(stmts_contain(stmts, "bump(8)"), "{stmts:?}");
            assert_eq!(jsast::expr_to_string(&hi), "0");
            assert!(jsast::expr_to_string(&lo).contains(">>> 8"));
        });
        with_cx(|cx, stmts| {
            let (lo, hi) = mul_pair(
                cx,
                stmts,
                (jsast::num(0.0), jsast::num(0.0)),
                (bump(9.0), bump(10.0)),
            );
            assert_eq!(jsast::expr_to_string(&lo), "0");
            assert_eq!(jsast::expr_to_string(&hi), "0");
            assert!(stmts_contain(stmts, "bump(9)"), "{stmts:?}");
            assert!(stmts_contain(stmts, "bump(10)"), "{stmts:?}");
        });

        // Pure expression helpers: fold_bit_or_i32, fold_shl, fold_shr_signed, fold_cond_i32, bitwise_pair
        let bor = fold_bit_or_i32(jsast::num(-1.0), bump(11.0));
        assert!(jsast::expr_to_string(&bor).contains("bump(11)"), "{bor:?}");
        let fshl = fold_shl(jsast::num(0.0), bump(12.0));
        assert!(
            jsast::expr_to_string(&fshl).contains("bump(12)"),
            "{fshl:?}"
        );
        let fshr = fold_shr_signed(jsast::num(-1.0), bump(13.0));
        assert!(
            jsast::expr_to_string(&fshr).contains("bump(13)"),
            "{fshr:?}"
        );
        let fcond = fold_cond_i32(bump(14.0), jsast::num(0.0), jsast::num(0.0));
        assert!(
            jsast::expr_to_string(&fcond).contains("bump(14)"),
            "{fcond:?}"
        );
        let (and_lo, and_hi) = bitwise_pair(
            JsBinOp::BitAnd,
            (jsast::num(0.0), jsast::num(0.0)),
            (bump(15.0), bump(16.0)),
        );
        assert!(jsast::expr_to_string(&and_lo).contains("bump(15)"));
        assert!(jsast::expr_to_string(&and_hi).contains("bump(16)"));
        let (or_lo, or_hi) = bitwise_pair(
            JsBinOp::BitOr,
            (jsast::num(-1.0), jsast::num(-1.0)),
            (bump(17.0), bump(18.0)),
        );
        assert!(jsast::expr_to_string(&or_lo).contains("bump(17)"));
        assert!(jsast::expr_to_string(&or_hi).contains("bump(18)"));
    }

    #[test]
    fn div_rem_pair_folds_constants_and_pow2_and_dispatches_specialized_helpers() {
        with_cx(|cx, stmts| {
            // Compile-time constant fold
            let (lo, hi) = div_rem_pair(
                cx,
                stmts,
                true,
                false,
                literal_pair((-100i64) as u64 as u128),
                literal_pair(7u128),
            );
            assert_eq!(const_i32(&lo), Some(-14));
            assert_eq!(const_i32(&hi), Some(-1));

            // Unsigned power-of-two div & rem strength-reduce inline (zero helper calls)
            let (qlo, qhi) = div_rem_pair(
                cx,
                stmts,
                false,
                false,
                (jsast::id("al"), jsast::id("ah")),
                literal_pair(16u128),
            );
            assert!(!jsast::expr_to_string(&qlo).contains("$__mires_i64_"));
            assert_eq!(jsast::expr_to_string(&qhi), "ah >>> 4");

            let (rlo, rhi) = div_rem_pair(
                cx,
                stmts,
                false,
                true,
                (jsast::id("al"), jsast::id("ah")),
                literal_pair(16u128),
            );
            assert_eq!(jsast::expr_to_string(&rlo), "al & 15");
            assert_eq!(jsast::expr_to_string(&rhi), "0");

            // Dynamic divisor dispatches to monomorphic 4-arg helpers
            stmts.clear();
            let _ = div_rem_pair(
                cx,
                stmts,
                true,
                false,
                (jsast::id("al"), jsast::id("ah")),
                (jsast::id("bl"), jsast::id("bh")),
            );
            let s0 = jsast::stmt_to_string(&stmts[0]);
            assert!(
                s0.contains("$__mires_i64_sdiv(al, ah, bl, bh)"),
                "expected specialized sdiv: {s0}"
            );

            stmts.clear();
            let _ = div_rem_pair(
                cx,
                stmts,
                false,
                true,
                (jsast::id("al"), jsast::id("ah")),
                (jsast::id("bl"), jsast::id("bh")),
            );
            let s1 = jsast::stmt_to_string(&stmts[0]);
            assert!(
                s1.contains("$__mires_i64_urem(al, ah, bl, bh)"),
                "expected specialized urem: {s1}"
            );
        });
    }

    #[test]
    fn div_and_divrem_helpers_are_bit_exact_and_es2018_valid_in_node() {
        let referenced: BTreeSet<JsName> = [
            HELPER_DIV,
            HELPER_DIVREM,
            HELPER_SDIV,
            HELPER_UDIV,
            HELPER_SREM,
            HELPER_UREM,
            HELPER_SDIVREM,
            HELPER_UDIVREM,
        ]
        .into_iter()
        .map(|n| JsName::new(n.to_owned()))
        .collect();
        let items = needed_helper_items(&referenced, &BTreeSet::new());
        let preamble: String = items
            .iter()
            .map(|it| it.js.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !preamble.contains("BigInt"),
            "i64 div/divrem helpers must be BigInt-free:\n{preamble}"
        );
        // Verify co-location of shared statics with all specialized writers.
        let hi = items
            .iter()
            .find(|it| it.name.as_str() == HELPER_HI)
            .expect("HELPER_HI");
        let hi_refs: BTreeSet<&str> = hi.refs.iter().map(|r| r.as_str()).collect();
        for w in [
            HELPER_DIV,
            HELPER_DIVREM,
            HELPER_SDIV,
            HELPER_UDIV,
            HELPER_SREM,
            HELPER_UREM,
            HELPER_SDIVREM,
            HELPER_UDIVREM,
        ] {
            assert!(hi_refs.contains(w), "HELPER_HI missing writer ref {w}");
        }
        let rl = items
            .iter()
            .find(|it| it.name.as_str() == HELPER_RL)
            .expect("HELPER_RL");
        let rl_refs: BTreeSet<&str> = rl.refs.iter().map(|r| r.as_str()).collect();
        for w in [HELPER_DIVREM, HELPER_SDIVREM, HELPER_UDIVREM] {
            assert!(rl_refs.contains(w), "HELPER_RL missing writer ref {w}");
        }

        // Verify ES2018 syntax (no BigInt literals `123n`, no `??`, no `?.`) and exhaustive
        // bit-exactness across all 8 helpers in Node.
        assert!(
            !preamble.contains("?.") && !preamble.contains("??"),
            "helpers must remain ES2018 compatible"
        );
        let script = format!(
            r#"{preamble}
function checkI32(v, label) {{
  if (typeof v !== "number" || (v | 0) !== v || Object.is(v, -0)) {{
    throw new Error("non-normalized i32 for " + label + ": " + String(v));
  }}
}}
function toPair(x) {{
  return [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
}}
function fromPair(lo, hi, signed) {{
  const h = signed ? BigInt(hi) : BigInt(hi >>> 0);
  return (h << 32n) | BigInt(lo >>> 0);
}}
const signedEdges = [
  0n, 1n, -1n, 2n, -2n, 3n, -3n, 7n, -7n, 10n, -10n, 16n, -16n, 255n, -255n, 256n, -256n,
  2097151n, -2097151n, 2097152n, -2097152n, 2097153n, -2097153n,
  0x7fffffffn, -0x7fffffffn, -0x80000000n, 0x80000000n, 0x80000001n, -0x80000001n,
  0xffffffffn, -0xffffffffn, 0x100000000n, -0x100000000n, 0x100000001n, -0x100000001n,
  (1n << 52n) - 1n, 1n << 52n, (1n << 53n) - 1n, 1n << 53n, (1n << 53n) + 1n,
  -(1n << 53n), -((1n << 53n) - 1n), -((1n << 53n) + 1n),
  0x4000000000000000n, -0x4000000000000000n,
  0x7fffffffffffffffn, -0x7fffffffffffffffn, -0x8000000000000000n,
];
const unsignedEdges = [
  0n, 1n, 2n, 3n, 4n, 7n, 8n, 10n, 16n, 32n, 36n, 255n, 256n,
  2097151n, 2097152n, 2097153n,
  0x7fffffffn, 0x80000000n, 0x80000001n, 0xffffffffn,
  0x100000000n, 0x100000001n,
  (1n << 52n) - 1n, (1n << 53n) - 1n, 1n << 53n, (1n << 53n) + 1n,
  0x4000000000000001n, 0x8000000000000000n, 0x8000000000000001n,
  0xfffffffffffffffen, 0xffffffffffffffffn,
];
for (let p = 0; p < 64; p++) unsignedEdges.push(1n << BigInt(p));

function verifyCase(signed, a, b) {{
  if (b === 0n) return;
  if (signed && a === -0x8000000000000000n && b === -1n) return;
  const [al, ah] = toPair(a);
  const [bl, bh] = toPair(b);
  const expQ = a / b;
  const expR = a % b;

  // 1. Generic HELPER_DIV
  const qLo1 = $__mires_i64_div(al, ah, bl, bh, signed, false);
  const qHi1 = $__mires_i64_hi;
  checkI32(qLo1, "div qLo"); checkI32(qHi1, "div qHi");
  if (fromPair(qLo1, qHi1, signed) !== expQ) {{
    throw new Error(`div mismatch (${{signed}}) ${{a}} / ${{b}}: got ${{fromPair(qLo1, qHi1, signed)}} exp ${{expQ}}`);
  }}
  const rLo1 = $__mires_i64_div(al, ah, bl, bh, signed, true);
  const rHi1 = $__mires_i64_hi;
  checkI32(rLo1, "rem rLo"); checkI32(rHi1, "rem rHi");
  if (fromPair(rLo1, rHi1, signed) !== expR) {{
    throw new Error(`rem mismatch (${{signed}}) ${{a}} % ${{b}}: got ${{fromPair(rLo1, rHi1, signed)}} exp ${{expR}}`);
  }}

  // 2. Specialized sdiv/udiv & srem/urem
  const qLo2 = signed ? $__mires_i64_sdiv(al, ah, bl, bh) : $__mires_i64_udiv(al, ah, bl, bh);
  const qHi2 = $__mires_i64_hi;
  checkI32(qLo2, "spec div qLo"); checkI32(qHi2, "spec div qHi");
  if (fromPair(qLo2, qHi2, signed) !== expQ) {{
    throw new Error(`spec div mismatch (${{signed}}) ${{a}} / ${{b}}: got ${{fromPair(qLo2, qHi2, signed)}} exp ${{expQ}}`);
  }}
  const rLo2 = signed ? $__mires_i64_srem(al, ah, bl, bh) : $__mires_i64_urem(al, ah, bl, bh);
  const rHi2 = $__mires_i64_hi;
  checkI32(rLo2, "spec rem rLo"); checkI32(rHi2, "spec rem rHi");
  if (fromPair(rLo2, rHi2, signed) !== expR) {{
    throw new Error(`spec rem mismatch (${{signed}}) ${{a}} % ${{b}}: got ${{fromPair(rLo2, rHi2, signed)}} exp ${{expR}}`);
  }}

  // 3. Generic HELPER_DIVREM & specialized sdivrem/udivrem
  for (const [tag, fn] of [
    ["divrem", (x, y, z, w) => $__mires_i64_divrem(x, y, z, w, signed)],
    ["spec_divrem", signed ? $__mires_i64_sdivrem : $__mires_i64_udivrem],
  ]) {{
    const dql = fn(al, ah, bl, bh);
    const dqh = $__mires_i64_hi, drl = $__mires_i64_rl, drh = $__mires_i64_rh;
    checkI32(dql, tag + " ql"); checkI32(dqh, tag + " qh");
    checkI32(drl, tag + " rl"); checkI32(drh, tag + " rh");
    if (fromPair(dql, dqh, signed) !== expQ || fromPair(drl, drh, signed) !== expR) {{
      throw new Error(`${{tag}} mismatch (${{signed}}) ${{a}} /% ${{b}}: got (${{fromPair(dql, dqh, signed)}}, ${{fromPair(drl, drh, signed)}}) exp (${{expQ}}, ${{expR}})`);
    }}
  }}
}}

for (const a of signedEdges) for (const b of signedEdges) verifyCase(true, a, b);
for (const a of unsignedEdges) for (const b of unsignedEdges) verifyCase(false, a, b);

// Deterministic pseudo-random fuzz across 32-bit, 53-bit, small-divisor, and full 64-bit regimes
let s = 0x13579bdf;
const rnd32 = () => (s = (Math.imul(s, 1664525) + 1013904223) | 0);
for (let i = 0; i < 4000; i++) {{
  const regime = i & 3;
  let al = rnd32(), ah = rnd32(), bl = rnd32(), bh = rnd32();
  if (regime === 0) {{ ah = al >> 31; bh = bl >> 31; }}
  else if (regime === 1) {{ ah >>= 11; bh >>= 11; }}
  else if (regime === 2) {{ bh = 0; bl = (bl & 0x1fffff) + 1; }}
  const sa = fromPair(al, ah, true), sb = fromPair(bl, bh, true);
  verifyCase(true, sa, sb);
  const ua = fromPair(al, ah, false), ub = fromPair(bl, bh, false);
  verifyCase(false, ua, ub);
}}
"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run i64 div/divrem verification");
        assert!(
            out.status.success(),
            "i64 div/divrem Node verification failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn with_speed_cx(f: impl FnOnce(&mut JsCx<'_>, &mut Vec<Stmt>)) {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: rcgjs_object::jir::semantic::DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: rcgjs_object::jir::semantic::InlineHint::None,
                },
                arguments: Vec::new(),
                result: TypeId(1),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let interns = Interns::new();
        let opts = Opts {
            optimizer: rcgjs_object::opts::OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary {
            key: SemanticKey {
                link_name: "test".to_owned(),
                item: None,
            },
            body_hash: None,
            semantic_hash: None,
            availability: Availability::Available,
            deps: Vec::new(),
            abi: None,
            physical: None,
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            order: None,
            dts: false,
            fallback: BlobRef {
                offset: 0,
                clen: 0,
                ulen: 0,
            },
            body: None,
            origin: None,
            estimated_bytes: 0,
            class: ItemClass::default(),
        };
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        let mut stmts = Vec::new();
        f(&mut cx, &mut stmts);
    }

    #[test]
    fn inline_mul_pair_is_spill_free_and_bit_exact_in_node() {
        let mut full_js = String::new();
        let mut lo32_js = String::new();
        with_speed_cx(|cx, stmts| {
            let (lo, hi) = mul_pair(
                cx,
                stmts,
                (jsast::id("al"), jsast::id("ah")),
                (jsast::id("bl"), jsast::id("bh")),
            );
            let mut body = vec![jsast::lets(
                cx.temps().into_iter().map(|t| (t, None)).collect(),
            )];
            body.extend(std::mem::take(stmts));
            body.push(Stmt::Return(Some(jsast::array(vec![lo, hi]))));
            full_js = jsast::stmt_to_string(&jsast::function(
                "mul64",
                vec!["al".into(), "ah".into(), "bl".into(), "bh".into()],
                body,
            ));

            // Zero high halves (`foldhash` u32*u32 -> u64): no `ah`/`bh` imul terms!
            let (lo2, hi2) = mul_pair(
                cx,
                stmts,
                (jsast::id("al"), jsast::num(0.0)),
                (jsast::id("bl"), jsast::num(0.0)),
            );
            let mut body2 = vec![jsast::lets(
                cx.temps().into_iter().map(|t| (t, None)).collect(),
            )];
            body2.extend(std::mem::take(stmts));
            body2.push(Stmt::Return(Some(jsast::array(vec![lo2, hi2]))));
            lo32_js = jsast::stmt_to_string(&jsast::function(
                "mul32to64",
                vec!["al".into(), "bl".into()],
                body2,
            ));
        });

        assert!(
            !full_js.contains(HELPER_MUL) && !full_js.contains(HELPER_HI),
            "inline mul_pair must not call HELPER_MUL or spill HELPER_HI:\n{full_js}"
        );
        assert!(
            !lo32_js.contains(HELPER_MUL) && !lo32_js.contains(HELPER_HI),
            "zero-hi mul_pair must inline cleanly:\n{lo32_js}"
        );

        let script = format!(
            r#"{full_js}
{lo32_js}
const toPair = x => [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
const fromPair = (lo, hi) => (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
const edges = [
  0n, 1n, 2n, 3n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn,
  0x100000000n, 0x100000001n, 0x7fffffffffffffffn, 0x8000000000000000n,
  0xffffffffffffffffn, 0x9e3779b97f4a7c15n, 0xfffeffff0001ffffn,
];
for (const a of edges) {{
  for (const b of edges) {{
    const [al, ah] = toPair(a), [bl, bh] = toPair(b);
    const [rl, rh] = mul64(al, ah, bl, bh);
    const exp = BigInt.asUintN(64, a * b);
    if (fromPair(rl, rh) !== exp) {{
      throw new Error(`mul64 mismatch ${{a}} * ${{b}}: got ${{fromPair(rl, rh)}} exp ${{exp}}`);
    }}
  }}
}}
for (const a of [0n, 1n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn]) {{
  for (const b of [0n, 1n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn]) {{
    const [rl, rh] = mul32to64(Number(BigInt.asIntN(32, a)), Number(BigInt.asIntN(32, b)));
    if (fromPair(rl, rh) !== a * b) throw new Error(`mul32to64 mismatch ${{a}} * ${{b}}`);
  }}
}}"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "inline mul_pair Node test failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn specialized_div_and_divrem_fast_paths_are_bit_exact_in_node() {
        let referenced: BTreeSet<JsName> =
            [HELPER_UDIV, HELPER_SDIV, HELPER_UDIVREM, HELPER_SDIVREM]
                .into_iter()
                .map(|n| JsName::new(n.to_owned()))
                .collect();
        let helpers_js: String = needed_helper_items(&referenced, &BTreeSet::new())
            .into_iter()
            .map(|it| it.js)
            .collect::<Vec<_>>()
            .join("\n");

        // Build functions with aliased destinations (`al = udiv(al, ah, bl, bh); ah = hi;`) and
        // fused `udivrem` / `sdivrem`, run `specialize_i64_div_fast_paths`, and verify in Node.
        let mut udivrem_body = vec![
            jsast::lets(vec![("rl".into(), None), ("rh".into(), None)]),
            jsast::assign_stmt(
                jsast::id("al"),
                jsast::call(
                    jsast::id(HELPER_UDIVREM),
                    vec![
                        jsast::id("al"),
                        jsast::id("ah"),
                        jsast::id("bl"),
                        jsast::id("bh"),
                    ],
                ),
            ),
            jsast::assign_stmt(jsast::id("ah"), jsast::id(HELPER_HI)),
            jsast::assign_stmt(jsast::id("rl"), jsast::id(HELPER_RL)),
            jsast::assign_stmt(jsast::id("rh"), jsast::id(HELPER_RH)),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("al"),
                jsast::id("ah"),
                jsast::id("rl"),
                jsast::id("rh"),
            ]))),
        ];
        specialize_i64_div_fast_paths(&mut udivrem_body);
        let udivrem_js = jsast::stmt_to_string(&jsast::function(
            "fast_udivrem",
            vec!["al".into(), "ah".into(), "bl".into(), "bh".into()],
            udivrem_body,
        ));
        assert!(
            udivrem_js.contains("(ah | bh) === 0"),
            "expected inline u32 fast path:\n{udivrem_js}"
        );

        let mut sdivrem_body = vec![
            jsast::lets(vec![("rl".into(), None), ("rh".into(), None)]),
            jsast::assign_stmt(
                jsast::id("al"),
                jsast::call(
                    jsast::id(HELPER_SDIVREM),
                    vec![
                        jsast::id("al"),
                        jsast::id("ah"),
                        jsast::id("bl"),
                        jsast::id("bh"),
                    ],
                ),
            ),
            jsast::assign_stmt(jsast::id("ah"), jsast::id(HELPER_HI)),
            jsast::assign_stmt(jsast::id("rl"), jsast::id(HELPER_RL)),
            jsast::assign_stmt(jsast::id("rh"), jsast::id(HELPER_RH)),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("al"),
                jsast::id("ah"),
                jsast::id("rl"),
                jsast::id("rh"),
            ]))),
        ];
        specialize_i64_div_fast_paths(&mut sdivrem_body);
        let sdivrem_js = jsast::stmt_to_string(&jsast::function(
            "fast_sdivrem",
            vec!["al".into(), "ah".into(), "bl".into(), "bh".into()],
            sdivrem_body,
        ));
        assert!(
            sdivrem_js.contains("ah === al >> 31"),
            "expected inline i32 fast path:\n{sdivrem_js}"
        );

        // Compile-time small positive constant divisors (`10` and boundary `2_097_151 = 2^21 - 1`).
        let mut div10_js = String::new();
        let mut rem10_js = String::new();
        let mut divmax_js = String::new();
        let mut remmax_js = String::new();
        with_speed_cx(|cx, stmts| {
            let mut emit_const_div = |name: &str, v: u128, is_rem: bool| -> String {
                let (lo, hi) = div_rem_pair(
                    cx,
                    stmts,
                    false,
                    is_rem,
                    (jsast::id("al"), jsast::id("ah")),
                    literal_pair(v),
                );
                let mut body = vec![jsast::lets(
                    cx.temps().into_iter().map(|t| (t, None)).collect(),
                )];
                body.extend(std::mem::take(stmts));
                body.push(Stmt::Return(Some(jsast::array(vec![lo, hi]))));
                jsast::stmt_to_string(&jsast::function(name, vec!["al".into(), "ah".into()], body))
            };
            div10_js = emit_const_div("udiv10", 10, false);
            rem10_js = emit_const_div("urem10", 10, true);
            divmax_js = emit_const_div("udivmax", 2_097_151, false);
            remmax_js = emit_const_div("uremmax", 2_097_151, true);
        });
        assert!(
            !div10_js.contains(HELPER_UDIV)
                && !rem10_js.contains(HELPER_UREM)
                && !divmax_js.contains(HELPER_UDIV)
                && !remmax_js.contains(HELPER_UREM),
            "small const udiv/urem must inline:\n{div10_js}\n{rem10_js}\n{divmax_js}\n{remmax_js}"
        );

        let script = format!(
            r#"{helpers_js}
{udivrem_js}
{sdivrem_js}
{div10_js}
{rem10_js}
{divmax_js}
{remmax_js}
const toPair = x => [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
const fromPair = (lo, hi, s) => ((s ? BigInt(hi) : BigInt(hi >>> 0)) << 32n) | BigInt(lo >>> 0);
const uEdges = [
  0n, 1n, 2n, 10n, 0x7fffffffn, 0x80000000n, 0xffffffffn, 0x100000000n,
  0xffffffffn * 2097151n - 1n, 0xffffffffn * 2097151n,
  0x80000001n * 2097151n - 1n, 0x80000000n * 2097151n - 1n,
  0xffffffffffffffffn
];
for (const a of uEdges) {{
  const [al, ah] = toPair(a);
  const [q10l, q10h] = udiv10(al, ah);
  const [r10l, r10h] = urem10(al, ah);
  if (fromPair(q10l, q10h, false) !== a / 10n || fromPair(r10l, r10h, false) !== a % 10n) {{
    throw new Error(`div10 mismatch on ${{a}}`);
  }}
  const [qml, qmh] = udivmax(al, ah);
  const [rml, rmh] = uremmax(al, ah);
  if (fromPair(qml, qmh, false) !== a / 2097151n || fromPair(rml, rmh, false) !== a % 2097151n) {{
    throw new Error(`divmax mismatch on ${{a}}`);
  }}
  for (const b of uEdges) {{
    if (b === 0n) continue;
    const [bl, bh] = toPair(b);
    const [ql, qh, rl, rh] = fast_udivrem(al, ah, bl, bh);
    if (fromPair(ql, qh, false) !== a / b || fromPair(rl, rh, false) !== a % b) {{
      throw new Error(`fast_udivrem mismatch ${{a}} / ${{b}}`);
    }}
  }}
}}
const sEdges = [0n, 1n, -1n, 2n, -2n, 0x7fffffffn, -0x80000000n, 0x100000000n, -0x100000000n, 0x7fffffffffffffffn, -0x8000000000000000n];
for (const a of sEdges) {{
  for (const b of sEdges) {{
    if (b === 0n || (a === -0x8000000000000000n && b === -1n)) continue;
    const [al, ah] = toPair(a), [bl, bh] = toPair(b);
    const [ql, qh, rl, rh] = fast_sdivrem(al, ah, bl, bh);
    if (fromPair(ql, qh, true) !== a / b || fromPair(rl, rh, true) !== a % b) {{
      throw new Error(`fast_sdivrem mismatch ${{a}} / ${{b}}`);
    }}
  }}
}}"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "div fast-path Node test failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn elides_dead_bigint_unpack_repack_cell_and_nonzero_u64_safely() {
        // 1. Canonical u64 field unpack-repack (`yaml-rust2` foldhash) folds to bare `a.seed`.
        let (lo_e, hi_e) = unpack_bigint_exprs(jsast::member(jsast::id("a"), "seed"));
        let mut canon_body = vec![
            jsast::lets(vec![
                ("e".into(), None),
                ("f".into(), None),
                ("out".into(), None),
            ]),
            jsast::assign_stmt(jsast::id("e"), lo_e),
            jsast::assign_stmt(jsast::id("f"), hi_e),
            jsast::assign_stmt(
                jsast::id("out"),
                pack_bigint(false, jsast::id("e"), jsast::id("f")),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        let mut facts = LoweringFacts::default();
        facts.u64_only_fields.insert("seed".into());
        elide_dead_bigint_unpack_repack(&mut canon_body, &facts);
        let canon_js = jsast::stmt_to_string(&jsast::function("f", vec!["a".into()], canon_body));
        assert!(
            canon_js.contains("out = a.seed;"),
            "canonical u64 field unpack-repack must fold to bare `a.seed`:\n{canon_js}"
        );

        // 2. Unproved signed-to-unsigned (`i64 as u64`) MUST fail closed to `BigInt.asUintN(64, x)`
        //    so negative BigInt `-1n` becomes `0xffff_ffff_ffff_ffffn`, NOT `-1n`.
        let (lo_x, hi_x) = unpack_bigint_exprs(jsast::id("x"));
        let mut unproved_body = vec![
            jsast::lets(vec![
                ("e".into(), None),
                ("f".into(), None),
                ("out".into(), None),
            ]),
            jsast::assign_stmt(jsast::id("e"), lo_x),
            jsast::assign_stmt(jsast::id("f"), hi_x),
            jsast::assign_stmt(
                jsast::id("out"),
                pack_bigint(false, jsast::id("e"), jsast::id("f")),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        elide_dead_bigint_unpack_repack(&mut unproved_body, &LoweringFacts::default());
        let unproved_js = jsast::stmt_to_string(&jsast::function(
            "cast_u64",
            vec!["x".into()],
            unproved_body,
        ));
        assert!(
            unproved_js.contains("BigInt.asUintN(64, x)"),
            "unproved unpack-repack must fail closed to BigInt.asUintN(64, x):\n{unproved_js}"
        );

        // 3. Pack-then-unpack via single-slot cell `c[0]` and `NonZeroU64` niche IIFE.
        let (cell_lo, cell_hi) = unpack_bigint_exprs(Expr::Index(
            Box::new(jsast::id("c")),
            Box::new(jsast::num(0.0)),
        ));
        let (nz_lo, nz_hi) = unpack_bigint_exprs(jsast::id("nz"));
        let nz_iife = jsast::call(
            Expr::Arrow(
                vec!["d".into()],
                ArrowBody::Expr(Box::new(jsast::cond(
                    jsast::binary(JsBinOp::StrictEq, jsast::id("d"), jsast::bigint(0u32)),
                    jsast::null(),
                    jsast::id("d"),
                ))),
            ),
            vec![pack_bigint(false, jsast::id("lo"), jsast::id("hi"))],
        );
        let mut cell_nz_body = vec![
            jsast::lets(vec![
                ("c".into(), Some(jsast::array(Vec::new()))),
                ("nz".into(), None),
                ("r1".into(), None),
                ("r2".into(), None),
            ]),
            jsast::assign_stmt(
                Expr::Index(Box::new(jsast::id("c")), Box::new(jsast::num(0.0))),
                pack_bigint(false, jsast::id("lo"), jsast::id("hi")),
            ),
            jsast::assign_stmt(jsast::id("r1"), cell_lo),
            jsast::assign_stmt(jsast::id("r2"), cell_hi),
            jsast::assign_stmt(jsast::id("nz"), nz_iife),
            Stmt::If(
                jsast::binary(JsBinOp::StrictNe, jsast::id("nz"), jsast::null()),
                vec![
                    jsast::assign_stmt(jsast::id("r1"), nz_lo),
                    jsast::assign_stmt(jsast::id("r2"), nz_hi),
                ],
                None,
            ),
            Stmt::Return(Some(jsast::array(vec![jsast::id("r1"), jsast::id("r2")]))),
        ];
        elide_dead_bigint_unpack_repack(&mut cell_nz_body, &LoweringFacts::default());
        let cell_nz_js = jsast::stmt_to_string(&jsast::function(
            "cell_nz",
            vec!["lo".into(), "hi".into()],
            cell_nz_body,
        ));
        assert!(
            !cell_nz_js.contains("BigInt.asIntN"),
            "cell[0] and NonZeroU64 niche unpacks should elide BigInt.asIntN:\n{cell_nz_js}"
        );
        assert!(
            cell_nz_js.contains("(lo | hi) === 0 ? null : 1"),
            "NonZeroU64 niche should lower to (lo | hi) === 0 ? null : 1:\n{cell_nz_js}"
        );

        // 4. Unsigned `>>> 0` wrapper around `Number(BigInt.asIntN(32, nz))` (as emitted inside
        //    `pack_bigint(false, ...)`) must stay unsigned `>>> 0`, never degrading to `| 0`.
        let (nz_lo2, nz_hi2) = unpack_bigint_exprs(jsast::id("nz"));
        let nz_iife2 = jsast::call(
            Expr::Arrow(
                vec!["d".into()],
                ArrowBody::Expr(Box::new(jsast::cond(
                    jsast::binary(JsBinOp::StrictEq, jsast::id("d"), jsast::bigint(0u32)),
                    jsast::null(),
                    jsast::id("d"),
                ))),
            ),
            vec![pack_bigint(false, jsast::id("lo"), jsast::id("hi"))],
        );
        let mut unsigned_nz_body = vec![
            jsast::lets(vec![("nz".into(), None), ("out".into(), None)]),
            jsast::assign_stmt(jsast::id("nz"), nz_iife2),
            Stmt::If(
                jsast::binary(JsBinOp::StrictNe, jsast::id("nz"), jsast::null()),
                vec![jsast::assign_stmt(
                    jsast::id("out"),
                    pack_bigint(false, nz_lo2, nz_hi2),
                )],
                None,
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        elide_dead_bigint_unpack_repack(&mut unsigned_nz_body, &LoweringFacts::default());
        let unsigned_nz_js = jsast::stmt_to_string(&jsast::function(
            "unsigned_nz",
            vec!["lo".into(), "hi".into()],
            unsigned_nz_body,
        ));
        assert!(
            unsigned_nz_js.contains("BigInt(lo >>> 0)")
                && unsigned_nz_js.contains("BigInt(hi >>> 0)"),
            "NonZeroU64 repack must preserve unsigned >>> 0 inside BigInt(...):\n{unsigned_nz_js}"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "regression suite covering MIRES-ECO-028 spill-global invalidation, NonZeroU64 niche guards, and control-flow soundness"
    )]
    fn bigint_elide_invalidates_spill_globals_and_control_flow_across_calls() {
        // 1. MIRES-ECO-028 (`ropey` RopeSlice::new_with_range): unpacking a non-local flat-ABI
        //    spill global `$r1` into locals `(s_lo, s_hi)` BEFORE a second call that overwrites
        //    `$r1` MUST NOT rewrite the post-call repack back to `$r1`, while a genuine local `r`
        //    unpacked across the same call still elides safely!
        let (r_lo, r_hi) = unpack_bigint_exprs(jsast::id("r"));
        let (sp_lo, sp_hi) = unpack_bigint_exprs(jsast::id("$r1"));
        let mut spill_body = vec![
            jsast::lets(vec![
                ("r".into(), None),
                ("r_lo".into(), None),
                ("r_hi".into(), None),
                ("s_lo".into(), None),
                ("s_hi".into(), None),
                ("r2".into(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("r"),
                jsast::call(jsast::id("get_pair"), vec![jsast::num(1.0)]),
            ),
            jsast::assign_stmt(jsast::id("r_lo"), r_lo),
            jsast::assign_stmt(jsast::id("r_hi"), r_hi),
            jsast::assign_stmt(jsast::id("s_lo"), sp_lo),
            jsast::assign_stmt(jsast::id("s_hi"), sp_hi),
            jsast::assign_stmt(
                jsast::id("r2"),
                jsast::call(jsast::id("get_pair"), vec![jsast::num(2.0)]),
            ),
            Stmt::Return(Some(jsast::array(vec![
                pack_bigint(false, jsast::id("r_lo"), jsast::id("r_hi")),
                pack_bigint(false, jsast::id("s_lo"), jsast::id("s_hi")),
                jsast::id("r2"),
                jsast::id("$r1"),
            ]))),
        ];
        let u64_facts = LoweringFacts {
            all_bigints_u64: true,
            ..Default::default()
        };
        elide_dead_bigint_unpack_repack(&mut spill_body, &u64_facts);
        let spill_js = jsast::stmt_to_string(&jsast::function("two_calls", vec![], spill_body));
        assert!(
            spill_js.contains("return [r,"),
            "true local `r` should still elide across call:\n{spill_js}"
        );
        assert!(
            !spill_js.contains("return [r, $r1,"),
            "non-local spill global `$r1` MUST NOT be reused across overwriting call:\n{spill_js}"
        );

        // 2. Non-local spill atom inside `packed_var`: `p = pack($r1, hi); clobber(); unpack(p)`
        //    must NOT replace `unpack(p)` with `$r1` after `clobber()`.
        let (p_lo, _p_hi) = unpack_bigint_exprs(jsast::id("p"));
        let mut packed_spill_body = vec![
            jsast::lets(vec![("p".into(), None), ("out".into(), None)]),
            jsast::assign_stmt(
                jsast::id("p"),
                pack_bigint(false, jsast::id("$r1"), jsast::num(0.0)),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("clobber_r1"), vec![])),
            jsast::assign_stmt(jsast::id("out"), p_lo),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        elide_dead_bigint_unpack_repack(&mut packed_spill_body, &LoweringFacts::default());
        let packed_spill_js =
            jsast::stmt_to_string(&jsast::function("packed_spill", vec![], packed_spill_body));
        assert!(
            packed_spill_js.contains("BigInt.asIntN(32, p)"),
            "packed_var referencing `$r1` must be invalidated by intervening call:\n{packed_spill_js}"
        );

        // 3. `NonZeroU64` niche pack whose `lo` is a spill global `$r1` must NOT elide.
        let (nz_lo, nz_hi) = unpack_bigint_exprs(jsast::id("nz"));
        let nz_spill_iife = jsast::call(
            Expr::Arrow(
                vec!["d".into()],
                ArrowBody::Expr(Box::new(jsast::cond(
                    jsast::binary(JsBinOp::StrictEq, jsast::id("d"), jsast::bigint(0u32)),
                    jsast::null(),
                    jsast::id("d"),
                ))),
            ),
            vec![pack_bigint(false, jsast::id("$r1"), jsast::num(0.0))],
        );
        let mut nz_spill_body = vec![
            jsast::lets(vec![("nz".into(), None), ("out".into(), None)]),
            jsast::assign_stmt(jsast::id("nz"), nz_spill_iife),
            Stmt::ExprStmt(jsast::call(jsast::id("clobber_r1"), vec![])),
            Stmt::If(
                jsast::binary(JsBinOp::StrictNe, jsast::id("nz"), jsast::null()),
                vec![jsast::assign_stmt(
                    jsast::id("out"),
                    pack_bigint(false, nz_lo, nz_hi),
                )],
                None,
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ];
        elide_dead_bigint_unpack_repack(&mut nz_spill_body, &LoweringFacts::default());
        let nz_spill_js =
            jsast::stmt_to_string(&jsast::function("nz_spill", vec![], nz_spill_body));
        assert!(
            !nz_spill_js.contains("($r1 | 0) === 0 ? null : 1"),
            "NonZeroU64 niche pack reading `$r1` must not elide across call:\n{nz_spill_js}"
        );

        // 4. `Stmt::Labeled` with early `break` after mutating a local must invalidate that local
        //    at label exit so a following repack does not use a stale pre-label source.
        let (l_lo, l_hi) = unpack_bigint_exprs(jsast::id("x"));
        let mut labeled_body = vec![
            jsast::lets(vec![("lo".into(), None), ("hi".into(), None)]),
            jsast::assign_stmt(jsast::id("lo"), l_lo),
            jsast::assign_stmt(jsast::id("hi"), l_hi),
            Stmt::Labeled(
                "blk".into(),
                Box::new(Stmt::Block(vec![Stmt::If(
                    jsast::id("flag"),
                    vec![
                        jsast::assign_stmt(jsast::id("lo"), jsast::num(7.0)),
                        Stmt::Break(Some("blk".into())),
                    ],
                    None,
                )])),
            ),
            Stmt::Return(Some(pack_bigint(false, jsast::id("lo"), jsast::id("hi")))),
        ];
        elide_dead_bigint_unpack_repack(&mut labeled_body, &u64_facts);
        let labeled_js = jsast::stmt_to_string(&jsast::function(
            "labeled_break",
            vec!["x".into(), "flag".into()],
            labeled_body,
        ));
        assert!(
            !labeled_js.contains("return x;"),
            "labeled block break writing `lo` must prevent folding repack to `x`:\n{labeled_js}"
        );

        // Execute all 4 scenarios in Node to prove exact runtime semantics!
        let script = format!(
            "let $r1 = 0n;\n\
             function get_pair(k) {{ $r1 = k === 1 ? 100n : 200n; return k === 1 ? 10n : 20n; }}\n\
             function clobber_r1() {{ $r1 = 999; }}\n\
             {spill_js}\n{packed_spill_js}\n{nz_spill_js}\n{labeled_js}\n\
             const [a, b, c, d] = two_calls();\n\
             if (a !== 10n || b !== 100n || c !== 20n || d !== 200n) throw new Error('two_calls: ' + [a,b,c,d]);\n\
             $r1 = 42;\n\
             if (packed_spill() !== 42) throw new Error('packed_spill: ' + packed_spill());\n\
             $r1 = 77;\n\
             if (nz_spill() !== 77n) throw new Error('nz_spill: ' + nz_spill());\n\
             if (labeled_break(0x0000000100000005n, true) !== 0x0000000100000007n) throw new Error('labeled_break true');\n\
             if (labeled_break(0x0000000100000005n, false) !== 0x0000000100000005n) throw new Error('labeled_break false');\n\
             console.log('OK');\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "Node verification failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn specializes_loop_i64_divrem_with_hoisted_reciprocal_and_guards_shadowed_math() {
        let make_loop_body = || -> Vec<Stmt> {
            vec![
                jsast::lets(vec![
                    ("acc".into(), Some(jsast::num(0.0))),
                    ("qlo".into(), None),
                    ("qhi".into(), None),
                    ("rlo".into(), None),
                    ("rhi".into(), None),
                ]),
                Stmt::While(
                    jsast::binary(
                        JsBinOp::StrictNe,
                        jsast::binary(JsBinOp::BitOr, jsast::id("al"), jsast::id("ah")),
                        jsast::num(0.0),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("qlo"),
                            jsast::call(
                                jsast::id(HELPER_UDIVREM),
                                vec![
                                    jsast::id("al"),
                                    jsast::id("ah"),
                                    jsast::id("bl"),
                                    jsast::id("bh"),
                                ],
                            ),
                        ),
                        jsast::assign_stmt(jsast::id("qhi"), jsast::id(HELPER_HI)),
                        jsast::assign_stmt(jsast::id("rlo"), jsast::id(HELPER_RL)),
                        jsast::assign_stmt(jsast::id("rhi"), jsast::id(HELPER_RH)),
                        jsast::assign_stmt(
                            jsast::id("acc"),
                            jsast::binary(
                                JsBinOp::BitOr,
                                jsast::binary(JsBinOp::Add, jsast::id("acc"), jsast::id("rlo")),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(jsast::id("al"), jsast::id("qlo")),
                        jsast::assign_stmt(jsast::id("ah"), jsast::id("qhi")),
                    ],
                ),
                Stmt::Return(Some(jsast::id("acc"))),
            ]
        };

        // Positive: unshadowed Math hoists `1 / bl` before the loop and emits Math.imul fast path.
        let mut body = make_loop_body();
        specialize_i64_div_fast_paths(&mut body);
        let js = jsast::stmt_to_string(&jsast::function(
            "sum_digits",
            vec!["al".into(), "ah".into(), "bl".into(), "bh".into()],
            body,
        ));
        assert!(
            js.contains("1 / bl") && js.contains("Math.imul") && js.contains("ah === 0"),
            "expected loop-invariant 1/bl reciprocal hoist and inline Math.imul fast path:\n{js}"
        );

        // Negative: locally shadowed `Math` must NOT emit `Math.imul`.
        let mut shadowed_body = vec![Stmt::Let("Math".into(), Some(jsast::object_of(Vec::new())))];
        shadowed_body.extend(make_loop_body());
        specialize_i64_div_fast_paths(&mut shadowed_body);
        let shadowed_js = jsast::stmt_to_string(&jsast::function(
            "shadowed_sum",
            vec!["al".into(), "ah".into(), "bl".into(), "bh".into()],
            shadowed_body,
        ));
        assert!(
            !shadowed_js.contains("Math.imul"),
            "shadowed local `Math` must suppress `Math.imul` emission:\n{shadowed_js}"
        );

        // Execute the specialized loop in Node against BigInt reference across edge cases.
        let referenced: BTreeSet<JsName> = [HELPER_UDIVREM]
            .into_iter()
            .map(|n| JsName::new(n.to_owned()))
            .collect();
        let helpers: String = needed_helper_items(&referenced, &BTreeSet::new())
            .into_iter()
            .map(|it| it.js)
            .collect::<Vec<_>>()
            .join("\n");
        let script = format!(
            "{helpers}\n{js}\n\
             function refSum(a, b) {{\n\
               let acc = 0;\n\
               while (a !== 0n) {{ acc = (acc + Number(a % b)) | 0; a = a / b; }}\n\
               return acc;\n\
             }}\n\
             for (const a of [0n, 1n, 999999n, 0xffffffffn, 0x100000000n, 0x123456789abcdef0n, 0xffffffffffffffffn]) {{\n\
               for (const b of [2n, 3n, 7n, 10n, 16n, 36n, 2097151n, 2097152n, 0x100000001n]) {{\n\
                 const al = Number(a & 0xffffffffn) | 0, ah = Number((a >> 32n) & 0xffffffffn) | 0;\n\
                 const bl = Number(b & 0xffffffffn) | 0, bh = Number((b >> 32n) & 0xffffffffn) | 0;\n\
                 const got = sum_digits(al, ah, bl, bh);\n\
                 const exp = refSum(a, b);\n\
                 if (got !== exp) throw new Error(`mismatch a=${{a}} b=${{b}} got=${{got}} exp=${{exp}}`);\n\
               }}\n\
             }}\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "loop i64 divrem Node test failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn bool_to_i32_always_emits_smi_ternary() {
        let cond = jsast::binary(
            JsBinOp::Lt,
            jsast::u32_wrap(jsast::id("a")),
            jsast::u32_wrap(jsast::id("b")),
        );
        assert_eq!(
            jsast::expr_to_string(&bool_to_i32(cond)),
            "a >>> 0 < b >>> 0 ? 1 : 0"
        );
    }
}
