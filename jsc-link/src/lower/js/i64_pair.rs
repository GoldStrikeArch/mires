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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jir_ssa::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt, UnOp as JsUnOp};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::item::{ItemMap, JsName, LinkItem, Linkage};
use rcgjs_object::jir::semantic::{BinaryOp, Callee, CastKind, ConstTree, DropGlue};
use rcgjs_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};
use rcgjs_object::object::ItemKind;
use rcgjs_object::opts::Profile;

use super::super::plan::Plan;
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

/// Computes BOTH quotient `(q_lo, q_hi)` and remainder `(r_lo, r_hi)` for a fused same-block
/// 64-bit `Div` + `Rem` pair on identical operands, folding constants, power-of-two divisors,
/// small unsigned constant divisors (under non-`ReleaseSize` optimization), and 32-bit zero-high
/// unsigned division inline, and otherwise issuing ONE call to `$__mires_i64_{u,s}divrem`.
pub fn div_rem_both_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    (al, ah): (Expr, Expr),
    (bl, bh): (Expr, Expr),
) -> ((Expr, Expr), (Expr, Expr)) {
    if let (Some(blo), Some(bhi)) = (const_i32(&bl), const_i32(&bh)) {
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        if bv != 0 {
            if let (Some(alo), Some(ahi)) = (const_i32(&al), const_i32(&ah)) {
                let av = u64::from(alo as u32) | (u64::from(ahi as u32) << 32);
                if !(signed && av == (i64::MIN as u64) && bv == u64::MAX) {
                    let (q, r) = if signed {
                        (
                            ((av as i64) / (bv as i64)) as u64,
                            ((av as i64) % (bv as i64)) as u64,
                        )
                    } else {
                        (av / bv, av % bv)
                    };
                    return (literal_pair(u128::from(q)), literal_pair(u128::from(r)));
                }
            }
            if bv == 1 {
                return ((al, ah), (jsast::num(0.0), jsast::num(0.0)));
            }
            if !signed && bhi == 0 && (blo as u32).is_power_of_two() {
                let b_u32 = blo as u32;
                let (al, ah) = materialize_pair(cx, stmts, (al, ah));
                let q = shr_pair(
                    cx,
                    stmts,
                    false,
                    (al.clone(), ah),
                    jsast::num(f64::from(b_u32.trailing_zeros())),
                );
                let mask = jsast::num(f64::from((b_u32 - 1) as i32));
                let (rlo, _) = bitwise_pair(
                    JsBinOp::BitAnd,
                    (al, jsast::num(0.0)),
                    (mask, jsast::num(0.0)),
                );
                return (q, (rlo, jsast::num(0.0)));
            }
            if !signed && blo == 0 && (bhi as u32).is_power_of_two() {
                let bhi_u32 = bhi as u32;
                let (al, ah) = materialize_pair(cx, stmts, (al, ah));
                let q = shr_pair(
                    cx,
                    stmts,
                    false,
                    (al.clone(), ah.clone()),
                    jsast::num(f64::from(32 + bhi_u32.trailing_zeros())),
                );
                let mask = jsast::num(f64::from((bhi_u32 - 1) as i32));
                let (rhi, _) = bitwise_pair(
                    JsBinOp::BitAnd,
                    (ah, jsast::num(0.0)),
                    (mask, jsast::num(0.0)),
                );
                return (q, (al, rhi));
            }
            // Compile-time small positive unsigned constant divisor `2 <= v <= 2^21`:
            // `(uah % v) * 2^32 + ual < 2^21 * 2^32 = 2^53` and `qlu * v < 2^53`, so both
            // quotient and remainder are 100% exact in IEEE-754 f64 with one division per limb.
            if !signed
                && bhi == 0
                && cx.opts.is_optimized()
                && cx.opts.profile != Some(Profile::ReleaseSize)
            {
                let v = blo as u32;
                if (2..=2_097_152).contains(&v) {
                    let v_expr = jsast::num(f64::from(v));
                    if const_i32(&ah) == Some(0) {
                        discard_effect(stmts, ah);
                        let ual = materialize(cx, stmts, jsast::u32_wrap(al));
                        let ql = materialize(
                            cx,
                            stmts,
                            jsast::i32_wrap(jsast::binary(
                                JsBinOp::Div,
                                ual.clone(),
                                v_expr.clone(),
                            )),
                        );
                        let rl = jsast::i32_wrap(jsast::binary(
                            JsBinOp::Sub,
                            ual,
                            jsast::binary(JsBinOp::Mul, ql.clone(), v_expr),
                        ));
                        return ((ql, jsast::num(0.0)), (rl, jsast::num(0.0)));
                    }
                    let uah = materialize(cx, stmts, jsast::u32_wrap(ah));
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
                    let mid = materialize(
                        cx,
                        stmts,
                        jsast::binary(
                            JsBinOp::Add,
                            jsast::binary(JsBinOp::Mul, r0, jsast::num(4_294_967_296.0)),
                            jsast::u32_wrap(al),
                        ),
                    );
                    let qlu = materialize(
                        cx,
                        stmts,
                        jsast::u32_wrap(jsast::binary(JsBinOp::Div, mid.clone(), v_expr.clone())),
                    );
                    let ql = jsast::i32_wrap(qlu.clone());
                    let rl = jsast::i32_wrap(jsast::binary(
                        JsBinOp::Sub,
                        mid,
                        jsast::binary(JsBinOp::Mul, qlu, v_expr),
                    ));
                    return ((ql, qh), (rl, jsast::num(0.0)));
                }
            }
        }
    }
    if !signed && const_i32(&ah) == Some(0) && const_i32(&bh) == Some(0) {
        discard_effect(stmts, ah);
        discard_effect(stmts, bh);
        let u = materialize(cx, stmts, jsast::u32_wrap(al));
        let v = materialize(cx, stmts, jsast::u32_wrap(bl));
        let qu = materialize(
            cx,
            stmts,
            jsast::u32_wrap(jsast::binary(JsBinOp::Div, u.clone(), v.clone())),
        );
        let ql = jsast::i32_wrap(qu.clone());
        let rl = jsast::i32_wrap(jsast::binary(
            JsBinOp::Sub,
            u,
            jsast::binary(JsBinOp::Mul, qu, v),
        ));
        return ((ql, jsast::num(0.0)), (rl, jsast::num(0.0)));
    }
    let helper = if signed {
        HELPER_SDIVREM
    } else {
        HELPER_UDIVREM
    };
    let call = jsast::call(jsast::id(helper), vec![al, ah, bl, bh]);
    let (bind, qlo) = cx.temp(call);
    stmts.push(bind);
    (
        (qlo, jsast::id(HELPER_HI)),
        (jsast::id(HELPER_RL), jsast::id(HELPER_RH)),
    )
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

// ---------------------------------------------------------------------------------------------
// Per-function typed SSA analyses for `i64`/`u64`:
//   1. Non-escaping `[u64; N]` / `[i64; N]` array `(lo, hi)` scalarization (`PairArrayAnalysis`)
//   2. BigInt-native passthrough `ValueId`s (`bigint_native`)
//   3. Same-block `Div` + `Rem` fusion (`fused_divrem`)
// ---------------------------------------------------------------------------------------------

/// Maximum array length eligible for per-slot `(arr$k$lo, arr$k$hi)` scalarization.
const MAX_SCALAR_ARRAY_LEN: usize = 32;

/// Maximum array length eligible for paired `Int32Array(N)` `(arr$lo, arr$hi)` lowering.
const MAX_PAIR_ARRAY_LEN: usize = 256;

/// Backing storage root of a scalarized non-escaping `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum PairArrayRoot {
    /// An unboxed storage cell of type `[u64; N]` / `[i64; N]`.
    Cell(CellId),
    /// A non-parameter SSA value of type `[u64; N]` / `[i64; N]`.
    Value(ValueId),
}

/// Physical JavaScript storage chosen for a scalarized `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Debug)]
pub(super) enum PairArrayStorage {
    /// Constant-indexed only (`1 <= len <= 32`): each accessed slot `k` lives in two signed-`Int32`
    /// JS locals `(arr$k$lo, arr$k$hi)`.
    ScalarSlots {
        slots: BTreeMap<usize, (String, String)>,
    },
    /// Dynamically indexed (or `32 < len <= 256`): lives in two `Int32Array(len)` JS locals
    /// `(arr$lo, arr$hi)`.
    TypedArrays { lo_arr: String, hi_arr: String },
}

/// Lowering metadata for one scalarized non-escaping `[u64; N]` / `[i64; N]` array.
#[derive(Clone, Debug)]
pub(super) struct PairArrayInfo {
    pub len: usize,
    pub elem_ty: TypeId,
    pub storage: PairArrayStorage,
    /// For `PairArrayRoot::Cell`, whether every `CellAlloc` is immediately followed in the same
    /// block by a `CellStore` before any other op on the cell (so `CellAlloc` can omit redundant
    /// `Int32Array` allocation).
    pub skip_alloc_init: bool,
}

/// How an element pointer (`&u64` / `&mut u64` / `&i64` / `&mut i64`) indexes into its scalarized
/// array root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PairArrayElemIndex {
    /// Compile-time constant index `0 <= k < len`.
    Const(usize),
    /// Runtime `usize` index evaluated inline from `ValueId` at its single `Deref`/`StoreThrough`.
    InlineDynamic(ValueId),
    /// Runtime `usize` index captured into the JS local of `ValueId` at its definition site.
    CapturedDynamic(ValueId),
}

/// Scalarized element pointer descriptor keyed by the pointer's `ValueId`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PairArrayElemPtr {
    pub root: PairArrayRoot,
    pub index: PairArrayElemIndex,
}

/// How a non-inline dynamic element pointer initializes its captured index local at its def site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DynElemPtrInit {
    FromIndexValue(ValueId),
    FromCapturedPtr(ValueId),
}

/// Per-function analysis results for non-escaping `[u64; N]` / `[i64; N]` array scalarization.
#[derive(Clone, Debug, Default)]
pub(super) struct PairArrayAnalysis {
    pub arrays: BTreeMap<PairArrayRoot, PairArrayInfo>,
    /// `Move` aliases of a `PairArrayRoot::Value` (emit nothing at definition).
    pub whole_val_aliases: BTreeMap<ValueId, PairArrayRoot>,
    /// Whole-array `&[u64; N]` / `&mut [u64; N]` pointers to a scalarized root.
    pub whole_ptrs: BTreeMap<ValueId, PairArrayRoot>,
    /// Element `&u64` / `&mut u64` / `&i64` / `&mut i64` pointers into a scalarized root.
    pub elem_ptrs: BTreeMap<ValueId, PairArrayElemPtr>,
    /// Initialization sources for non-inline dynamic element pointers (`CapturedDynamic`).
    pub dyn_ptr_inits: BTreeMap<ValueId, DynElemPtrInit>,
    /// Single-use whole-array initializers (`Repeat`/`Aggregate`/`Const`/inline `Copy`) consumed
    /// directly by a `CellStore`/`StoreThrough` into a scalarized root without allocating a JS array.
    pub virtual_inits: BTreeSet<ValueId>,
}

impl PairArrayAnalysis {
    pub(super) fn get(&self, root: PairArrayRoot) -> Option<&PairArrayInfo> {
        self.arrays.get(&root)
    }

    pub(super) fn is_skipped_decl(&self, v: ValueId) -> bool {
        self.arrays.contains_key(&PairArrayRoot::Value(v))
            || self.whole_val_aliases.contains_key(&v)
            || self.whole_ptrs.contains_key(&v)
            || self.virtual_inits.contains(&v)
            || self.elem_ptrs.get(&v).is_some_and(
                |ep| !matches!(ep.index, PairArrayElemIndex::CapturedDynamic(c) if c == v),
            )
    }
}

/// Metadata attached to the first op of a fused same-block `(Div, Rem)` pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FusedDivRemFirst {
    pub partner: ValueId,
    pub first_is_rem: bool,
    pub assign_partner_eagerly: bool,
}

/// Participation role of a `BinaryOp::{Div, Rem}` result in same-block divrem fusion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FusedDivRemRole {
    First(FusedDivRemFirst),
    Second { assigned_eagerly: bool },
}

/// Consolidated per-function `i64`/`u64` SSA analyses built once when constructing [`JsCx`].
#[derive(Clone, Debug, Default)]
pub(super) struct I64FuncAnalysis {
    pub pair_arrays: PairArrayAnalysis,
    pub bigint_native: BTreeSet<ValueId>,
    pub fused_divrem: BTreeMap<ValueId, FusedDivRemRole>,
    pub setfield_bases: BTreeSet<ValueId>,
}

/// Precomputed per-function SSA use/def tables shared by the `i64_pair` analyses.
struct FuncUseIndex {
    val_uses: Vec<Vec<(RBlockId, usize)>>,
    term_used: Vec<bool>,
    cell_ops: Vec<Vec<(RBlockId, usize)>>,
    setfield_bases: BTreeSet<ValueId>,
}

impl FuncUseIndex {
    fn build(func: &Func) -> Self {
        let mut val_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
        let mut term_used = vec![false; func.values.len()];
        let mut cell_ops: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.cells.len()];
        let mut setfield_bases = BTreeSet::new();

        for (bi, block) in func.blocks.iter_enumerated() {
            block.term.for_each_use(|u| {
                if let Some(slot) = term_used.get_mut(u.0 as usize) {
                    *slot = true;
                }
            });
            for (oi, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|u| {
                    if let Some(list) = val_uses.get_mut(u.0 as usize) {
                        if list.last().copied() != Some((bi, oi)) {
                            list.push((bi, oi));
                        }
                    }
                });
                match &op.kind {
                    OpKind::SetField { base, .. } => {
                        setfield_bases.insert(*base);
                    }
                    OpKind::CellAlloc(c)
                    | OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if let Some(list) = cell_ops.get_mut(c.0 as usize) {
                            if list.last().copied() != Some((bi, oi)) {
                                list.push((bi, oi));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self {
            val_uses,
            term_used,
            cell_ops,
            setfield_bases,
        }
    }
}

/// Runs the three typed `i64`/`u64` SSA analyses in dependency order:
/// 1. Non-escaping `[u64; N]` / `[i64; N]` array scalarization,
/// 2. BigInt-native passthrough `ValueId` detection (respecting scalarized arrays),
/// 3. Same-block `Div` + `Rem` fusion.
pub(super) fn analyze_i64_function(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, super::rvalue::CarriedPair>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
    target_abi: Option<&crate::plan::abi_flat::FlatSig>,
) -> I64FuncAnalysis {
    let uses = FuncUseIndex::build(func);
    let pair_arrays = analyze_pair_arrays(func, plan, table, defs, &uses);
    let bigint_native = compute_bigint_native(&BigIntNativeCx {
        func,
        table,
        defs,
        carried_pairs,
        abi,
        target_abi,
        uses: &uses,
        pair_arrays: &pair_arrays,
    });
    let fused_divrem = compute_fused_divrem(func, plan, table, defs, carried_pairs, &uses);
    I64FuncAnalysis {
        pair_arrays,
        bigint_native,
        fused_divrem,
        setfield_bases: uses.setfield_bases,
    }
}

/// Returns `Some((signed, len, elem_ty))` if `ty` is a fixed-size `[u64; N]` / `[i64; N]` array
/// with `1 <= N <= MAX_PAIR_ARRAY_LEN` whose elements are non-union 64-bit integers.
fn pair_array_ty_info(table: &TypeTable, ty: TypeId) -> Option<(bool, usize, TypeId)> {
    let TypeKind::Array { element, length } = &table.get(ty)?.kind else {
        return None;
    };
    if *length == 0 || *length > MAX_PAIR_ARRAY_LEN as u64 {
        return None;
    }
    if table.crosses_transparent_union(*element) {
        return None;
    }
    let signed = i64_signedness(table, *element)?;
    Some((signed, *length as usize, *element))
}

/// Resolves a compile-time `usize` / integer constant index from a `ValueId`.
fn const_usize_index(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
    len: usize,
) -> Option<usize> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks.get(RBlockId(bi))?.op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let idx = usize::try_from(*bits).ok()?;
                return (idx < len).then_some(idx);
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

/// Checks whether `tail` consists solely of transparent `Proj::Field` projections preserving an
/// `i64`/`u64` type.
fn trailing_transparent_i64_fields(table: &TypeTable, mut ty: TypeId, tail: &[Proj]) -> bool {
    for step in tail {
        let Proj::Field {
            field,
            ty: field_ty,
        } = *step
        else {
            return false;
        };
        let is_transparent = table
            .field(ty, None, field)
            .is_some_and(|fd| fd.key == FieldKey::Transparent);
        if !is_transparent || !is_i64(table, field_ty) {
            return false;
        }
        ty = field_ty;
    }
    true
}

/// Classifies a single array indexing projection step (plus optional trailing transparent `i64`
/// fields) into either a compile-time slot `k < len` or a runtime index `ValueId`.
enum RawArrayStep {
    Const(usize),
    Dynamic(ValueId),
}

fn classify_array_elem_path(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    elem_ty: TypeId,
    len: usize,
    path: &[Proj],
) -> Option<RawArrayStep> {
    let (first, tail) = path.split_first()?;
    if !trailing_transparent_i64_fields(table, elem_ty, tail) {
        return None;
    }
    match *first {
        Proj::ConstantIndex {
            offset, from_end, ..
        } => {
            let idx = if from_end {
                (len as u64).checked_sub(offset)? as usize
            } else {
                usize::try_from(offset).ok()?
            };
            (idx < len).then_some(RawArrayStep::Const(idx))
        }
        Proj::Index(idx_val) => {
            if let Some(k) = const_usize_index(func, defs, idx_val, len) {
                Some(RawArrayStep::Const(k))
            } else {
                Some(RawArrayStep::Dynamic(idx_val))
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum ElemPtrOrigin {
    Const(usize),
    DynamicDirect(ValueId),
    DynamicAlias(ValueId),
}

struct PairArrayCandidate {
    len: usize,
    skip_alloc_init: bool,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
}

struct PairArrayAnalyzeCx<'a> {
    func: &'a Func,
    plan: &'a Plan,
    table: &'a TypeTable,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &'a FuncUseIndex,
}

struct PairArrayWorklist {
    len: usize,
    elem_ty: TypeId,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    has_elem_access: bool,
    skip_alloc_init: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
    q_vals: Vec<ValueId>,
    q_whole_ptrs: Vec<ValueId>,
    q_elem_ptrs: Vec<ValueId>,
}

impl PairArrayWorklist {
    fn new(len: usize, elem_ty: TypeId) -> Self {
        Self {
            len,
            elem_ty,
            whole_vals: BTreeSet::new(),
            whole_ptrs: BTreeSet::new(),
            elem_ptrs: BTreeMap::new(),
            const_slots: BTreeSet::new(),
            has_dynamic_index: false,
            has_elem_access: false,
            skip_alloc_init: false,
            store_sources: Vec::new(),
            q_vals: Vec::new(),
            q_whole_ptrs: Vec::new(),
            q_elem_ptrs: Vec::new(),
        }
    }

    fn record_borrow(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        res: ValueId,
        path: &[Proj],
    ) -> Option<()> {
        if cx.plan.physical_slots.contains(&res) || cx.plan.physical_slices.contains(&res) {
            return None;
        }
        if path.is_empty() {
            if self.whole_ptrs.insert(res) {
                self.q_whole_ptrs.push(res);
            }
            return Some(());
        }
        let step =
            classify_array_elem_path(cx.func, cx.table, cx.defs, self.elem_ty, self.len, path)?;
        let origin = match step {
            RawArrayStep::Const(k) => {
                self.const_slots.insert(k);
                ElemPtrOrigin::Const(k)
            }
            RawArrayStep::Dynamic(idx_v) => {
                self.has_dynamic_index = true;
                ElemPtrOrigin::DynamicDirect(idx_v)
            }
        };
        self.elem_ptrs.insert(res, origin);
        self.q_elem_ptrs.push(res);
        Some(())
    }

    fn seed(&mut self, cx: &PairArrayAnalyzeCx<'_>, root: PairArrayRoot) -> Option<()> {
        match root {
            PairArrayRoot::Value(v) => {
                self.whole_vals.insert(v);
                self.q_vals.push(v);
            }
            PairArrayRoot::Cell(cell) => {
                let ops = &cx.uses.cell_ops[cell.0 as usize];
                let mut saw_alloc = false;
                let mut all_allocs_have_store = true;
                for (pos, &(bi, oi)) in ops.iter().enumerate() {
                    let op = cx.func.blocks[bi].op(oi)?;
                    match &op.kind {
                        OpKind::CellAlloc(c) if *c == cell => {
                            saw_alloc = true;
                            let next_is_same_block_store =
                                ops.get(pos + 1).is_some_and(|&(nbi, noi)| {
                                    nbi == bi
                                        && matches!(
                                            cx.func.blocks[nbi].op(noi).map(|o| &o.kind),
                                            Some(OpKind::CellStore { cell: sc, .. }) if *sc == cell
                                        )
                                });
                            if !next_is_same_block_store {
                                all_allocs_have_store = false;
                            }
                        }
                        OpKind::CellStore { cell: c, v } if *c == cell => {
                            self.store_sources.push((bi, oi, *v));
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            glue: DropGlue::None,
                            ..
                        } if *c == cell => {}
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if *c == cell => {
                            self.record_borrow(cx, op.result?, path)?;
                        }
                        _ => return None,
                    }
                }
                self.skip_alloc_init = saw_alloc && all_allocs_have_store;
            }
        }
        Some(())
    }

    fn drain_vals(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(w) = self.q_vals.pop() {
            if cx.uses.term_used[w.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Move(src) if *src == w => {
                        let res = op.result?;
                        if self.whole_vals.insert(res) {
                            self.q_vals.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == w && path.is_empty() => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == w => {
                        self.record_borrow(cx, op.result?, path)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_whole_ptrs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(p) = self.q_whole_ptrs.pop() {
            if cx.uses.term_used[p.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[p.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == p => {
                        let res = op.result?;
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == p && path.is_empty() => {}
                    OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                        self.store_sources.push((bi, oi, *v));
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == p => {
                        let (Proj::Deref, rest) = path.split_first()? else {
                            return None;
                        };
                        self.record_borrow(cx, op.result?, rest)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_elem_ptrs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(ep) = self.q_elem_ptrs.pop() {
            if cx.uses.term_used[ep.0 as usize] {
                return None;
            }
            let origin = *self.elem_ptrs.get(&ep)?;
            if !cx.uses.val_uses[ep.0 as usize].is_empty()
                && !cx.plan.inline.contains(&ep)
                && !cx.plan.names.contains_key(&ep)
            {
                return None;
            }
            let next_origin = match origin {
                ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
                ElemPtrOrigin::DynamicDirect(_) | ElemPtrOrigin::DynamicAlias(_) => {
                    ElemPtrOrigin::DynamicAlias(ep)
                }
            };
            for &(bi, oi) in &cx.uses.val_uses[ep.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == ep => {
                        let res = op.result?;
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
                            return None;
                        }
                        self.elem_ptrs.insert(res, next_origin);
                        self.q_elem_ptrs.push(res);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == ep => {
                        let (Proj::Deref, rest) = path.split_first()? else {
                            return None;
                        };
                        let pt = super::value::pointee_of(cx.table, cx.func.values[ep].ty)
                            .unwrap_or(self.elem_ty);
                        if !trailing_transparent_i64_fields(cx.table, pt, rest) {
                            return None;
                        }
                        let res = op.result?;
                        if cx.plan.physical_slots.contains(&res)
                            || cx.plan.physical_slices.contains(&res)
                        {
                            return None;
                        }
                        self.elem_ptrs.insert(res, next_origin);
                        self.q_elem_ptrs.push(res);
                    }
                    OpKind::Deref(ptr) if *ptr == ep => {
                        if !is_i64(cx.table, cx.func.values[op.result?].ty) {
                            return None;
                        }
                        self.has_elem_access = true;
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == ep && *v != ep => {
                        if !is_i64(cx.table, cx.func.values[*v].ty) {
                            return None;
                        }
                        self.has_elem_access = true;
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == ep && path.is_empty() => {}
                    _ => return None,
                }
            }
        }
        Some(())
    }
}

fn analyze_one_pair_array(
    cx: &PairArrayAnalyzeCx<'_>,
    root: PairArrayRoot,
    len: usize,
    elem_ty: TypeId,
) -> Option<PairArrayCandidate> {
    let mut wl = PairArrayWorklist::new(len, elem_ty);
    wl.seed(cx, root)?;
    while !wl.q_vals.is_empty() || !wl.q_whole_ptrs.is_empty() || !wl.q_elem_ptrs.is_empty() {
        wl.drain_vals(cx)?;
        wl.drain_whole_ptrs(cx)?;
        wl.drain_elem_ptrs(cx)?;
    }
    if !wl.has_elem_access {
        return None;
    }
    if wl.store_sources.iter().any(|(_, _, v)| {
        wl.whole_vals.contains(v) || wl.whole_ptrs.contains(v) || wl.elem_ptrs.contains_key(v)
    }) {
        return None;
    }
    Some(PairArrayCandidate {
        len,
        skip_alloc_init: wl.skip_alloc_init,
        whole_vals: wl.whole_vals,
        whole_ptrs: wl.whole_ptrs,
        elem_ptrs: wl.elem_ptrs,
        const_slots: wl.const_slots,
        has_dynamic_index: wl.has_dynamic_index,
        store_sources: wl.store_sources,
    })
}

fn alloc_unique_pair_base(
    preferred: &str,
    reserved: &mut HashSet<String>,
    slots: Option<&BTreeSet<usize>>,
) -> String {
    let collides = |base: &str, reserved: &HashSet<String>| match slots {
        Some(ks) => ks.iter().any(|k| {
            reserved.contains(&format!("{base}${k}$lo"))
                || reserved.contains(&format!("{base}${k}$hi"))
        }),
        None => {
            reserved.contains(&format!("{base}$lo")) || reserved.contains(&format!("{base}$hi"))
        }
    };
    let mut base = preferred.to_owned();
    let mut suffix = 0u32;
    while collides(&base, reserved) {
        suffix += 1;
        base = format!("{preferred}$pa{suffix}");
    }
    match slots {
        Some(ks) => {
            for k in ks {
                reserved.insert(format!("{base}${k}$lo"));
                reserved.insert(format!("{base}${k}$hi"));
            }
        }
        None => {
            reserved.insert(format!("{base}$lo"));
            reserved.insert(format!("{base}$hi"));
        }
    }
    base
}

fn is_const_pair_array_tree(tree: &ConstTree, len: usize) -> bool {
    match tree {
        ConstTree::Aggregate(elems) | ConstTree::Slice(elems) => elems.len() == len,
        ConstTree::Unit => true,
        _ => false,
    }
}

fn analyze_pair_arrays(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
) -> PairArrayAnalysis {
    let mut out = PairArrayAnalysis::default();
    let mut reserved: HashSet<String> = plan.globals.iter().cloned().collect();
    reserved.extend(plan.names.values().cloned());
    reserved.extend(plan.cell_names.values().cloned());
    reserved.extend(plan.copy_temps.iter().cloned());
    reserved.extend(plan.invoke_names.values().cloned());
    if let Some(exc) = &plan.exception_name {
        reserved.insert(exc.clone());
    }
    if let Some(catch) = &plan.catch_name {
        reserved.insert(catch.clone());
    }

    let mut candidate_roots: Vec<(PairArrayRoot, usize, TypeId)> = Vec::new();
    for (ci, cell_def) in func.cells.iter().enumerate() {
        let cell = CellId(ci as u32);
        if cell_def.boxed || !plan.cell_names.contains_key(&cell) {
            continue;
        }
        if let Some((_, len, elem_ty)) = pair_array_ty_info(table, cell_def.ty) {
            candidate_roots.push((PairArrayRoot::Cell(cell), len, elem_ty));
        }
    }
    let param_set: BTreeSet<ValueId> = func.params.iter().copied().collect();
    for (vi, vdef) in func.values.iter().enumerate() {
        let v = ValueId(vi as u32);
        if param_set.contains(&v)
            || vdef.carrier != Carrier::Baseline
            || defs.get(v).copied().flatten().is_none()
        {
            continue;
        }
        if let Some((bi, oi)) = defs[v] {
            if let Some(Op {
                kind: OpKind::Move(src),
                ..
            }) = func.blocks[RBlockId(bi)].op(oi as usize)
            {
                if defs.get(*src).copied().flatten().is_some()
                    && pair_array_ty_info(table, func.values[*src].ty).is_some()
                {
                    continue;
                }
            }
        }
        if let Some((_, len, elem_ty)) = pair_array_ty_info(table, vdef.ty) {
            candidate_roots.push((PairArrayRoot::Value(v), len, elem_ty));
        }
    }

    let acx = PairArrayAnalyzeCx {
        func,
        plan,
        table,
        defs,
        uses,
    };
    for (root, len, elem_ty) in candidate_roots {
        if let PairArrayRoot::Value(v) = root {
            if out.whole_val_aliases.contains_key(&v) || out.virtual_inits.contains(&v) {
                continue;
            }
        }
        let Some(cand) = analyze_one_pair_array(&acx, root, len, elem_ty) else {
            continue;
        };
        let preferred = match root {
            PairArrayRoot::Cell(c) => plan
                .cell_names
                .get(&c)
                .cloned()
                .unwrap_or_else(|| format!("$pc{}", c.0)),
            PairArrayRoot::Value(v) => plan
                .names
                .get(&v)
                .cloned()
                .unwrap_or_else(|| format!("$pa{}", v.0)),
        };
        let storage = if !cand.has_dynamic_index && len <= MAX_SCALAR_ARRAY_LEN {
            let base = alloc_unique_pair_base(&preferred, &mut reserved, Some(&cand.const_slots));
            let slots = cand
                .const_slots
                .iter()
                .map(|&k| (k, (format!("{base}${k}$lo"), format!("{base}${k}$hi"))))
                .collect();
            PairArrayStorage::ScalarSlots { slots }
        } else {
            let base = alloc_unique_pair_base(&preferred, &mut reserved, None);
            PairArrayStorage::TypedArrays {
                lo_arr: format!("{base}$lo"),
                hi_arr: format!("{base}$hi"),
            }
        };

        // Resolve element pointer index modes (fixpoint over alias DAG).
        let mut resolved: BTreeMap<ValueId, PairArrayElemIndex> = BTreeMap::new();
        for (&ep, &origin) in &cand.elem_ptrs {
            match origin {
                ElemPtrOrigin::Const(k) => {
                    resolved.insert(ep, PairArrayElemIndex::Const(k));
                }
                ElemPtrOrigin::DynamicDirect(idx_v) => {
                    if plan.inline.contains(&ep) {
                        resolved.insert(ep, PairArrayElemIndex::InlineDynamic(idx_v));
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        out.dyn_ptr_inits
                            .insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                    }
                }
                ElemPtrOrigin::DynamicAlias(_) => {}
            }
        }
        let mut progress = true;
        while progress && resolved.len() < cand.elem_ptrs.len() {
            progress = false;
            for (&ep, &origin) in &cand.elem_ptrs {
                if resolved.contains_key(&ep) {
                    continue;
                }
                if let ElemPtrOrigin::DynamicAlias(parent) = origin {
                    let Some(&parent_idx) = resolved.get(&parent) else {
                        continue;
                    };
                    if plan.inline.contains(&ep) {
                        resolved.insert(ep, parent_idx);
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        match parent_idx {
                            PairArrayElemIndex::InlineDynamic(idx_v) => {
                                out.dyn_ptr_inits
                                    .insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                            }
                            PairArrayElemIndex::CapturedDynamic(cap_v) => {
                                out.dyn_ptr_inits
                                    .insert(ep, DynElemPtrInit::FromCapturedPtr(cap_v));
                            }
                            PairArrayElemIndex::Const(_) => {}
                        }
                    }
                    progress = true;
                }
            }
        }
        if resolved.len() != cand.elem_ptrs.len() {
            continue;
        }

        // Adopt single-use pure array initializers consumed only by a whole-array store to `root`.
        for (store_bi, store_oi, src_v) in cand.store_sources {
            if uses.term_used[src_v.0 as usize] || uses.val_uses[src_v.0 as usize].len() != 1 {
                continue;
            }
            let Some((def_bi, def_oi)) = defs.get(src_v).copied().flatten() else {
                continue;
            };
            if RBlockId(def_bi) != store_bi || (def_oi as usize) >= store_oi {
                continue;
            }
            let Some(def_op) = func.blocks[store_bi].op(def_oi as usize) else {
                continue;
            };
            let eligible_init = match &def_op.kind {
                OpKind::Repeat { count, .. } => *count as usize == len,
                OpKind::Aggregate { fields, .. } => fields.len() == len,
                OpKind::Const(tree) => is_const_pair_array_tree(tree, len),
                OpKind::Copy(_) => plan.inline.contains(&src_v),
                _ => false,
            };
            if !eligible_init {
                continue;
            }
            let order_safe = plan.inline.contains(&src_v)
                || ((def_oi as usize) + 1..store_oi).all(|mid| {
                    func.blocks[store_bi]
                        .op(mid)
                        .is_some_and(|op| match op.result {
                            None => matches!(
                                op.kind,
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                }
                            ),
                            Some(mid_res) => {
                                plan.inline.contains(&mid_res)
                                    || cand.whole_ptrs.contains(&mid_res)
                                    || cand.whole_vals.contains(&mid_res)
                                    || matches!(
                                        resolved.get(&mid_res),
                                        Some(PairArrayElemIndex::Const(_))
                                    )
                            }
                        })
                });
            if order_safe {
                out.virtual_inits.insert(src_v);
            }
        }

        for w in cand.whole_vals {
            if root != PairArrayRoot::Value(w) {
                out.whole_val_aliases.insert(w, root);
            }
        }
        for p in cand.whole_ptrs {
            out.whole_ptrs.insert(p, root);
        }
        for (ep, index) in resolved {
            out.elem_ptrs.insert(ep, PairArrayElemPtr { root, index });
        }
        out.arrays.insert(
            root,
            PairArrayInfo {
                len: cand.len,
                elem_ty,
                storage,
                skip_alloc_init: cand.skip_alloc_init,
            },
        );
    }
    out
}

struct BigIntNativeCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &'a BTreeMap<ValueId, super::rvalue::CarriedPair>,
    abi: Option<&'a crate::plan::abi_flat::AbiPlan>,
    target_abi: Option<&'a crate::plan::abi_flat::FlatSig>,
    uses: &'a FuncUseIndex,
    pair_arrays: &'a PairArrayAnalysis,
}

fn is_carried_overflow_root(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, super::rvalue::CarriedPair>,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        if carried_pairs.contains_key(&v) {
            return true;
        }
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return false;
        };
        let Some(op) = func
            .blocks
            .get(RBlockId(bi))
            .and_then(|b| b.op(oi as usize))
        else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return false,
        }
    }
    carried_pairs.contains_key(&v)
}

/// Identifies `i64`/`u64` SSA values that remain canonical JS `BigInt` end-to-end because both
/// their producer and every consumer are BigInt-native (avoiding redundant unpack -> repack pairs).
fn compute_bigint_native(cx: &BigIntNativeCx<'_>) -> BTreeSet<ValueId> {
    let BigIntNativeCx {
        func,
        table,
        defs,
        carried_pairs,
        abi,
        target_abi,
        uses,
        pair_arrays,
    } = *cx;
    let entry_i64_pair_params: BTreeSet<usize> = target_abi
        .map(|sig| sig.i64_pair_jir_positions().into_iter().collect())
        .unwrap_or_default();
    let target_returns_i64_pair = target_abi
        .and_then(|sig| sig.result.as_ref())
        .is_some_and(|r| r.is_i64_pair());

    let call_returns_i64_pair = |op: &Op| -> bool {
        let OpKind::Call {
            callee: Callee::Direct { item, .. },
            host: None,
            ..
        } = &op.kind
        else {
            return false;
        };
        abi.and_then(|a| a.call_signature(*item))
            .and_then(|sig| sig.result.as_ref())
            .is_some_and(|r| r.is_i64_pair())
    };

    let mut set: BTreeSet<ValueId> = BTreeSet::new();

    // 1. Seed candidate BigInt-native producers (direct and propagated).
    for (pos, &param) in func.params.iter().enumerate() {
        if !entry_i64_pair_params.contains(&pos)
            && func.values[param].carrier == Carrier::Baseline
            && is_i64(table, func.values[param].ty)
            && !uses.setfield_bases.contains(&param)
        {
            set.insert(param);
        }
    }
    for block in &func.blocks {
        if block.id.0 > 0 {
            for &param in &block.params {
                if func.values[param].carrier == Carrier::Baseline
                    && is_i64(table, func.values[param].ty)
                    && !uses.setfield_bases.contains(&param)
                {
                    set.insert(param);
                }
            }
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if func.values[res].carrier != Carrier::Baseline
                || !is_i64(table, func.values[res].ty)
                || uses.setfield_bases.contains(&res)
            {
                continue;
            }
            let eligible_def = match &op.kind {
                OpKind::Const(_)
                | OpKind::CellLoad(_)
                | OpKind::Host { .. }
                | OpKind::SpillRead(_) => true,
                OpKind::Deref(ptr) => !pair_arrays.elem_ptrs.contains_key(ptr),
                OpKind::Call { .. } => !call_returns_i64_pair(op),
                OpKind::Field { base, .. } => {
                    !is_carried_overflow_root(func, defs, carried_pairs, *base)
                }
                OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Aggregate { ty, .. } => {
                    table.get(*ty).and_then(|d| d.js.transparent).is_some()
                }
                _ => false,
            };
            if eligible_def {
                set.insert(res);
            }
        }
    }
    if set.is_empty() {
        return set;
    }

    // Precompute incoming edge arguments per block for BlockParam producer checking.
    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }

    // Terminator non-edge uses: Switch scrutinees always use pair lowering; Return requires
    // canonical BigInt return ABI.
    for block in &func.blocks {
        match &block.term {
            RTerm::Switch { scrut, .. } => {
                set.remove(scrut);
            }
            RTerm::Return(Some(v)) if target_returns_i64_pair => {
                set.remove(v);
            }
            _ => {}
        }
    }

    // 2. Greatest fixpoint: prune any value with a non-BigInt-native producer or consumer.
    loop {
        let mut removed = false;

        // 2a. Prune propagated producers whose inputs dropped out of `set`.
        for block in &func.blocks {
            if block.id.0 > 0 {
                let preds = &incoming[block.id.0 as usize];
                for (pos, &param) in block.params.iter().enumerate() {
                    if !set.contains(&param) {
                        continue;
                    }
                    let all_ok = !preds.is_empty()
                        && preds
                            .iter()
                            .all(|args| args.get(pos).is_some_and(|arg| set.contains(arg)));
                    if !all_ok {
                        set.remove(&param);
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if !set.contains(&res) {
                    continue;
                }
                let def_ok = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => set.contains(src),
                    OpKind::Field { base, .. } if is_i64(table, func.values[*base].ty) => {
                        set.contains(base)
                    }
                    OpKind::Aggregate {
                        ty,
                        active_field,
                        fields,
                        ..
                    } => {
                        if let Some(desc) = table.get(*ty) {
                            if let Some(inner) = desc.js.transparent {
                                let is_union = matches!(
                                    desc.kind,
                                    TypeKind::Adt {
                                        form: rcgjs_object::jir::types::NominalForm::Union,
                                        ..
                                    }
                                );
                                if is_union && active_field.is_some_and(|a| a != inner.field) {
                                    true
                                } else {
                                    let idx = if is_union { 0 } else { inner.field as usize };
                                    fields.get(idx).is_none_or(|src| set.contains(src))
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => true,
                };
                if !def_ok {
                    set.remove(&res);
                    removed = true;
                }
            }
        }

        // 2b. Prune any candidate that has a non-BigInt-native consumer.
        for block in &func.blocks {
            for (target, args) in block.term.edges() {
                let target_params = &func.blocks[target].params;
                for (pos, arg) in args.iter().enumerate() {
                    if !set.contains(arg) {
                        continue;
                    }
                    if target == RBlockId(0)
                        || !target_params.get(pos).is_some_and(|p| set.contains(p))
                    {
                        set.remove(arg);
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                let op_uses = op.kind.uses();
                if op_uses.is_empty() {
                    continue;
                }
                for u in op_uses {
                    if !set.contains(&u) {
                        continue;
                    }
                    if !bigint_native_op_consumer_ok(cx, op, u, &set) {
                        set.remove(&u);
                        removed = true;
                    }
                }
            }
        }

        if !removed {
            break;
        }
    }

    set
}

fn bigint_native_op_consumer_ok(
    cx: &BigIntNativeCx<'_>,
    op: &Op,
    u: ValueId,
    set: &BTreeSet<ValueId>,
) -> bool {
    let BigIntNativeCx {
        func,
        table,
        abi,
        pair_arrays,
        ..
    } = *cx;
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) => op.result.is_some_and(|r| set.contains(&r)),
        OpKind::Field { base, .. } if *base == u => op.result.is_some_and(|r| set.contains(&r)),
        OpKind::Aggregate { ty, .. } => {
            if let Some(res) = op.result {
                if pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                    || pair_arrays.virtual_inits.contains(&res)
                {
                    return false;
                }
                if is_i64(table, *ty) {
                    return set.contains(&res);
                }
            }
            true
        }
        OpKind::Repeat { .. } => !op.result.is_some_and(|res| {
            pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                || pair_arrays.virtual_inits.contains(&res)
        }),
        OpKind::SetField { base, v, .. } => {
            *v == u && *base != u && !is_i64(table, func.values[*base].ty)
        }
        OpKind::CellStore { v, .. } => *v == u,
        OpKind::StoreThrough { ptr, v } => {
            *v == u && *ptr != u && !pair_arrays.elem_ptrs.contains_key(ptr)
        }
        OpKind::SpillWrite { v, .. } => *v == u,
        OpKind::BorrowView {
            root: Root::Value(r),
            path,
            mutable: false,
        } if *r == u
            && !path
                .iter()
                .any(|p| matches!(p, Proj::Index(iv) if *iv == u)) =>
        {
            true
        }
        OpKind::Host { .. } | OpKind::Assert { .. } => true,
        OpKind::Drop {
            root: Root::Value(r),
            path,
            glue: DropGlue::None,
        } if *r == u && path.is_empty() => true,
        OpKind::Call {
            callee,
            function,
            args,
            host,
            ..
        } => {
            if *function == Some(u) {
                return false;
            }
            if host.is_none() {
                if let Callee::Direct { item, .. } = callee {
                    if let Some(sig) = abi.and_then(|a| a.call_signature(*item)) {
                        let i64_pos = sig.i64_pair_jir_positions();
                        for (pos, arg) in args.iter().enumerate() {
                            if *arg == u && i64_pos.contains(&pos) {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        }
        _ => false,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DivRemOperandKey {
    Const(u64),
    Value(ValueId),
}

fn canonical_divrem_operand(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    setfield_bases: &BTreeSet<ValueId>,
    mut v: ValueId,
) -> Option<DivRemOperandKey> {
    for _ in 0..8 {
        if setfield_bases.contains(&v) {
            return None;
        }
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return Some(DivRemOperandKey::Value(v));
        };
        let Some(op) = func.blocks.get(RBlockId(bi))?.op(oi as usize) else {
            return Some(DivRemOperandKey::Value(v));
        };
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                return Some(DivRemOperandKey::Const(*bits as u64));
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return Some(DivRemOperandKey::Value(v)),
        }
    }
    (!setfield_bases.contains(&v)).then_some(DivRemOperandKey::Value(v))
}

fn op_clobbers_divrem_fusion(op: &Op, table: &TypeTable) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Unary { .. }
        | OpKind::Deref(_)
        | OpKind::CellLoad(_)
        | OpKind::Assert { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::CellStore { .. }
        | OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => false,
        OpKind::Binary { op: bin, ty, .. } => {
            if is_i64(table, *ty) {
                matches!(
                    bin,
                    BinaryOp::Mul
                        | BinaryOp::MulUnchecked
                        | BinaryOp::MulWithOverflow
                        | BinaryOp::Div
                        | BinaryOp::Rem
                )
            } else {
                matches!(bin, BinaryOp::Div | BinaryOp::Rem)
            }
        }
        OpKind::Cast { kind, from, to, .. } => match kind {
            CastKind::FloatToInt => is_i64(table, *to),
            CastKind::Transmute => {
                is_i64(table, *to) && super::value::float_bits(table, *from) == Some(64)
            }
            _ => false,
        },
        _ => true,
    }
}

/// Detects same-block `(Div, Rem)` / `(Rem, Div)` pairs on identical `i64`/`u64` SSA operands
/// separated only by non-trapping, non-scratch-clobbering ops.
fn compute_fused_divrem(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, super::rvalue::CarriedPair>,
    uses: &FuncUseIndex,
) -> BTreeMap<ValueId, FusedDivRemRole> {
    let mut name_counts: HashMap<&str, usize> = HashMap::new();
    for name in plan.names.values() {
        *name_counts.entry(name.as_str()).or_insert(0) += 1;
    }
    let param_names: HashSet<&str> = func
        .params
        .iter()
        .filter_map(|p| plan.names.get(p).map(String::as_str))
        .collect();
    let cell_names: HashSet<&str> = plan.cell_names.values().map(String::as_str).collect();

    struct PendingDivRem {
        result: ValueId,
        is_rem: bool,
        signed: bool,
        lhs: DivRemOperandKey,
        rhs: DivRemOperandKey,
    }

    let mut out: BTreeMap<ValueId, FusedDivRemRole> = BTreeMap::new();
    for block in &func.blocks {
        let mut active: Vec<PendingDivRem> = Vec::new();
        for op in &block.plain_ops {
            if let (
                Some(res),
                OpKind::Binary {
                    op: bin @ (BinaryOp::Div | BinaryOp::Rem),
                    l,
                    r,
                    ty,
                },
            ) = (op.result, &op.kind)
            {
                if let Some(signed) = i64_signedness(table, *ty) {
                    if is_i64(table, func.values[res].ty) && !carried_pairs.contains_key(&res) {
                        let is_rem = *bin == BinaryOp::Rem;
                        if let (Some(lhs), Some(rhs)) = (
                            canonical_divrem_operand(func, defs, &uses.setfield_bases, *l),
                            canonical_divrem_operand(func, defs, &uses.setfield_bases, *r),
                        ) {
                            if let Some(pos) = active.iter().position(|c| {
                                c.signed == signed
                                    && c.is_rem != is_rem
                                    && c.lhs == lhs
                                    && c.rhs == rhs
                            }) {
                                let first = active.remove(pos);
                                let assign_partner_eagerly = !plan.inline.contains(&res)
                                    && plan.names.get(&res).is_some_and(|n| {
                                        name_counts.get(n.as_str()) == Some(&1)
                                            && !param_names.contains(n.as_str())
                                            && !cell_names.contains(n.as_str())
                                    });
                                out.insert(
                                    first.result,
                                    FusedDivRemRole::First(FusedDivRemFirst {
                                        partner: res,
                                        first_is_rem: first.is_rem,
                                        assign_partner_eagerly,
                                    }),
                                );
                                out.insert(
                                    res,
                                    FusedDivRemRole::Second {
                                        assigned_eagerly: assign_partner_eagerly,
                                    },
                                );
                                active.clear();
                                continue;
                            }
                            active.clear();
                            active.push(PendingDivRem {
                                result: res,
                                is_rem,
                                signed,
                                lhs,
                                rhs,
                            });
                            continue;
                        }
                    }
                }
            }
            if op_clobbers_divrem_fusion(op, table) {
                active.clear();
            }
        }
    }
    out
}

/// Emits `(lo_arr[idx] = lo; hi_arr[idx] = hi;)` while snapshotting `hi` first if it reads
/// `lo_arr` (avoiding clobbering `lo_arr` before reading it on self-updates like `w[i] = w[j]`).
pub(super) fn emit_assign_typed_array_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lo_arr: &str,
    hi_arr: &str,
    idx: Expr,
    (lo, hi): (Expr, Expr),
) {
    let idx = materialize(cx, stmts, idx);
    let hi = if super::ast_util::expr_mentions_ident(&hi, lo_arr) {
        let (bind, tmp) = cx.temp(hi);
        stmts.push(bind);
        tmp
    } else {
        hi
    };
    stmts.push(jsast::assign_stmt(
        jsast::index(jsast::id(lo_arr), idx.clone()),
        lo,
    ));
    stmts.push(jsast::assign_stmt(jsast::index(jsast::id(hi_arr), idx), hi));
}

/// Emits parallel scalar-slot assignments `[(dst_name, src_expr), ...]` safely without clobbering
/// any slot read by a later assignment (e.g. `*state = [a1, a, b, c, e1, e, f, g]`).
pub(super) fn emit_parallel_scalar_assigns(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    mut assigns: Vec<(String, Expr)>,
) {
    assigns.retain(|(dst, src)| !matches!(src, Expr::Ident(id) if id == dst));
    let mut pre: Vec<Stmt> = Vec::new();
    for j in 1..assigns.len() {
        if assigns[..j]
            .iter()
            .any(|(d, _)| super::ast_util::expr_mentions_ident(&assigns[j].1, d))
        {
            let tmp = jsast::id(cx.alloc_temp());
            let expr = std::mem::replace(&mut assigns[j].1, tmp.clone());
            pre.push(jsast::assign_stmt(tmp, expr));
        }
    }
    stmts.extend(pre);
    for (dst, src) in assigns {
        stmts.push(jsast::assign_stmt(jsast::id(dst), src));
    }
}

/// Unpacks a canonical `BigInt[]` expression into accessed `(arr$k$lo, arr$k$hi)` scalar slots.
pub(super) fn emit_unpack_bigint_array_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    slots: &BTreeMap<usize, (String, String)>,
) {
    if slots.is_empty() {
        discard_effect(stmts, src);
        return;
    }
    if let Expr::Array(mut elems) = src {
        if elems.len() == len {
            let elem_tmp = cx.alloc_temp();
            let elem_id = jsast::id(elem_tmp);
            for (k, elem) in elems.drain(..).enumerate() {
                let Some((lo_name, hi_name)) = slots.get(&k) else {
                    discard_effect(stmts, elem);
                    continue;
                };
                if is_trivial(&elem) {
                    let (lo, hi) = unpack_bigint_exprs(elem);
                    stmts.push(jsast::assign_stmt(jsast::id(lo_name), lo));
                    stmts.push(jsast::assign_stmt(jsast::id(hi_name), hi));
                } else {
                    stmts.push(jsast::assign_stmt(elem_id.clone(), elem));
                    let (lo, hi) = unpack_bigint_exprs(elem_id.clone());
                    stmts.push(jsast::assign_stmt(jsast::id(lo_name), lo));
                    stmts.push(jsast::assign_stmt(jsast::id(hi_name), hi));
                }
            }
            return;
        }
        // Fallback if length did not match `len`.
        let src = materialize(cx, stmts, Expr::Array(elems));
        emit_unpack_materialized_to_slots(cx, stmts, src, slots);
        return;
    }
    let src = materialize(cx, stmts, src);
    emit_unpack_materialized_to_slots(cx, stmts, src, slots);
}

fn emit_unpack_materialized_to_slots(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    slots: &BTreeMap<usize, (String, String)>,
) {
    let elem_tmp = jsast::id(cx.alloc_temp());
    for (&k, (lo_name, hi_name)) in slots {
        stmts.push(jsast::assign_stmt(
            elem_tmp.clone(),
            jsast::index(src.clone(), jsast::num(k as f64)),
        ));
        let (lo, hi) = unpack_bigint_exprs(elem_tmp.clone());
        stmts.push(jsast::assign_stmt(jsast::id(lo_name), lo));
        stmts.push(jsast::assign_stmt(jsast::id(hi_name), hi));
    }
}

/// Unpacks a canonical `BigInt[]` expression into paired `Int32Array(len)` locals via a compact
/// `while` loop.
pub(super) fn emit_unpack_bigint_array_to_typed_arrays(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
    len: usize,
    lo_arr: &str,
    hi_arr: &str,
) {
    let src = materialize(cx, stmts, src);
    let alloc = || jsast::new(jsast::id("Int32Array"), vec![jsast::num(len as f64)]);
    stmts.push(jsast::assign_stmt(jsast::id(lo_arr), alloc()));
    stmts.push(jsast::assign_stmt(jsast::id(hi_arr), alloc()));
    let idx = jsast::id(cx.alloc_temp());
    let elem = jsast::id(cx.alloc_temp());
    stmts.push(jsast::assign_stmt(idx.clone(), jsast::num(0.0)));
    let (lo, hi) = unpack_bigint_exprs(elem.clone());
    let body = vec![
        jsast::assign_stmt(elem, jsast::index(src, idx.clone())),
        jsast::assign_stmt(jsast::index(jsast::id(lo_arr), idx.clone()), lo),
        jsast::assign_stmt(jsast::index(jsast::id(hi_arr), idx.clone()), hi),
        jsast::assign_stmt(
            idx.clone(),
            jsast::i32_wrap(jsast::binary(JsBinOp::Add, idx.clone(), jsast::num(1.0))),
        ),
    ];
    stmts.push(jsast::while_(
        jsast::binary(JsBinOp::Lt, idx, jsast::num(len as f64)),
        body,
    ));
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

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use rcgjs_object::item::Availability;
    use rcgjs_object::jir::interns::Interns;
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
    fn small_const_div_rem_pair_is_bit_exact_in_node() {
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
            r#"{div10_js}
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
}}"#
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "small const div/rem Node test failed:\n{}\n{}",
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

#[cfg(test)]
mod workstream_b_tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{
        Func, FuncBuilder, OpKind, Proj, RAssertMessage, RTerm, Root, ValueId,
    };
    use mires_jsast::jsast;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::JsName;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodyKind, BodySemantic, CallSemantic, Callee, ConstTree,
        DefinitionId, InlineHint, ItemId, Signature, TypeId,
    };
    use rcgjs_object::jir::summary::{Availability, ItemClass, ItemSummary, SemanticKey};
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        PointerForm, TypeDescriptor, TypeKind, TypeMeta, VariantDescriptor,
    };
    use rcgjs_object::object::{BlobRef, ItemKind, Linkage};
    use rcgjs_object::opts::{OptimizerMode, Opts, Profile};

    use super::*;
    use crate::lower::{fuse, js::function, structure, LowerInput};

    const NO_ORIGIN: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const U64: TypeId = TypeId(4);
    const I64: TypeId = TypeId(5);
    const REF_U64: TypeId = TypeId(6);
    const MUT_U64: TypeId = TypeId(7);
    const ARR_U64_16: TypeId = TypeId(8);
    const REF_ARR16: TypeId = TypeId(9);
    const MUT_ARR16: TypeId = TypeId(10);
    const STRUCT_U64: TypeId = TypeId(11);
    const ARR_U64_4: TypeId = TypeId(12);
    const MUT_ARR4: TypeId = TypeId(13);

    fn item(id: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: id,
            },
            instantiation: 0,
        }
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                unsized_prefix: None,
                align: Some(size.clamp(1, 8)),
                sized: true,
                zst: size == 0,
                one_zst: size == 0,
                needs_drop: false,
                has_own_drop: false,
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: size == 0,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn int_desc(id: TypeId, signed: bool, bits: u32, repr: IntRepr) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Integer { signed, bits }, u64::from(bits / 8));
        d.js.int = Some(IntFacts { signed, bits, repr });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Reference { pointee, mutable }, 4);
        d.js.pointer_form = Some(form);
        d
    }

    fn array_desc(id: TypeId, element: TypeId, length: u64) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Array { element, length }, length * 8);
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: element,
            offset: 0,
        }];
        d
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        let f_val = interns.intern_str("val");
        let f_out = interns.intern_str("out");
        let s_name = interns.intern_str("PairBox");
        interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        interns.intern_type(int_desc(USIZE, false, 32, IntRepr::Number));
        interns.intern_type(int_desc(U64, false, 64, IntRepr::BigInt));
        interns.intern_type(int_desc(I64, true, 64, IntRepr::BigInt));
        interns.intern_type(ref_desc(REF_U64, U64, false, PointerForm::Slot));
        interns.intern_type(ref_desc(MUT_U64, U64, true, PointerForm::Slot));
        interns.intern_type(array_desc(ARR_U64_16, U64, 16));
        interns.intern_type(ref_desc(REF_ARR16, ARR_U64_16, false, PointerForm::Thin));
        interns.intern_type(ref_desc(MUT_ARR16, ARR_U64_16, true, PointerForm::Thin));
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_val),
                ty: U64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_out),
                ty: U64,
                offset: 8,
            },
        ];
        let mut st = base_desc(
            STRUCT_U64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 999,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: s_name,
                    fields: fields.clone(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            16,
        );
        st.js.is_indirect = true;
        st.js.needs_clone = true;
        st.js.fields = fields;
        interns.intern_type(st);
        interns.intern_type(array_desc(ARR_U64_4, U64, 4));
        interns.intern_type(ref_desc(MUT_ARR4, ARR_U64_4, true, PointerForm::Thin));
        interns
    }

    fn lower_fn(name: &str, func: &Func, interns: &Interns, profile: Profile) -> String {
        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(profile),
            ..Opts::default()
        };
        let plan = fuse::plan(func, None, &interns.types, interns, &opts);
        let structured =
            structure::structure(func, &plan, &interns.types, false).expect("structure");
        let summary = ItemSummary {
            key: SemanticKey {
                link_name: name.to_owned(),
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
        let body = Body {
            item: func.item,
            kind: BodyKind::Function {
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            },
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        };
        let js_name = JsName::new(name.to_owned());
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: &body,
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items: super::super::host::EMPTY_ITEMS,
            drop_glue: super::super::host::EMPTY_DROP_GLUE,
            vtables: &super::super::unsize::EMPTY_VTABLES,
            spills: &[],
            abi: None,
            final_lowering: false,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            bigints: None,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: None,
            nested_clone: crate::lower::NestedClone::default(),
            fat_str: false,
            track_panic_unwind: false,
        };
        let item = function::lower(&input, func, &plan, structured.region)
            .unwrap_or_else(|d| panic!("lowering `{name}` declined: {d}"));
        jsast::stmt_to_string(&item.decl)
    }

    fn helper_preamble(names: &[&str]) -> String {
        let refs: BTreeSet<JsName> = names.iter().map(|n| JsName::new((*n).to_owned())).collect();
        needed_helper_items(&refs, &BTreeSet::new())
            .into_iter()
            .map(|item| item.js)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn run_node(label: &str, script: &str) {
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(script)
            .output()
            .expect("node must run");
        assert!(
            out.status.success(),
            "{label} Node verification failed:\nstdout: {}\nstderr: {}\nscript:\n{script}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    fn u64_const(b: &mut FuncBuilder, bb: RBlockId, v: u64) -> ValueId {
        b.op(
            bb,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(v),
                bytes: 8,
            }),
            U64,
            NO_ORIGIN,
        )
    }

    fn usize_const(b: &mut FuncBuilder, bb: RBlockId, v: u32) -> ValueId {
        b.op(
            bb,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(v),
                bytes: 4,
            }),
            USIZE,
            NO_ORIGIN,
        )
    }

    fn direct_call(
        b: &mut FuncBuilder,
        bb: RBlockId,
        callee_item: ItemId,
        link_name: rcgjs_object::jir::interns::StrId,
        args: Vec<ValueId>,
        ret: TypeId,
    ) -> ValueId {
        b.op(
            bb,
            OpKind::Call {
                callee: Callee::Direct {
                    item: callee_item,
                    link_name,
                },
                function: None,
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            ret,
            NO_ORIGIN,
        )
    }

    #[test]
    fn bigint_native_passthrough_elides_unpack_and_repack_end_to_end() {
        let mut interns = test_interns();
        let sink_sym = interns.intern_str("sink_u64");
        let get_sym = interns.intern_str("get_u64");

        // Function 1: BigInt-native end-to-end across load, call, block param join, store & return.
        let mut b = FuncBuilder::new(item(1), sig(vec![BOOL, STRUCT_U64, U64], U64));
        let flag = b.param(BOOL, NO_ORIGIN);
        let st = b.param(STRUCT_U64, NO_ORIGIN);
        let p = b.param(U64, NO_ORIGIN);
        let bb_then = b.block();
        let bb_else = b.block();
        let bb_join = b.block();
        let joined = b.block_param(bb_join, U64, NO_ORIGIN);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![(1, bb_then, Vec::new())],
                default: (bb_else, Vec::new()),
            },
        );
        let loaded = b.op(
            bb_then,
            OpKind::Field {
                base: st,
                variant: None,
                field: 0,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(bb_then, RTerm::Goto(bb_join, vec![loaded]));
        let from_call = direct_call(&mut b, bb_else, item(2), get_sym, vec![p], U64);
        b.terminate(bb_else, RTerm::Goto(bb_join, vec![from_call]));
        let _ = direct_call(&mut b, bb_join, item(3), sink_sym, vec![joined], UNIT);
        b.effect(
            bb_join,
            OpKind::SetField {
                base: st,
                variant: None,
                field: 1,
                v: joined,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_join, RTerm::Return(Some(joined)));
        let func_native = b.finish();
        let js_native = lower_fn("passthrough", &func_native, &interns, Profile::ReleaseSpeed);

        assert!(
            !js_native.contains("asIntN") && !js_native.contains("<< 32n"),
            "BigInt-native passthrough must emit zero unpack/repack:\n{js_native}"
        );

        // Function 2 (negative): arithmetic forces (lo, hi) pair lowering.
        let mut b2 = FuncBuilder::new(item(4), sig(vec![U64], U64));
        let x = b2.param(U64, NO_ORIGIN);
        let one = u64_const(&mut b2, FuncBuilder::ENTRY, 1);
        let sum = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: one,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
        let js_arith = lower_fn("add_one", &b2.finish(), &interns, Profile::ReleaseSpeed);
        assert!(
            js_arith.contains("asIntN"),
            "arithmetic on BigInt param should still unpack to (lo, hi) pair:\n{js_arith}"
        );

        let script = format!(
            r#"let seen = null;
function sink_u64(v) {{ seen = v; }}
function get_u64(v) {{ return v; }}
{js_native}
{js_arith}
const obj = {{ val: 0x123456789abcdef0n, out: 0n }};
const r1 = passthrough(true, obj, 0xffffffffffffffffn);
if (r1 !== 0x123456789abcdef0n || seen !== r1 || obj.out !== r1) throw new Error("branch1");
const r2 = passthrough(false, obj, 0xffffffffffffffffn);
if (r2 !== 0xffffffffffffffffn || seen !== r2 || obj.out !== r2) throw new Error("branch2");
if (add_one(0xffffffffn) !== 0x100000000n) throw new Error("add_one");"#
        );
        run_node("bigint_native_passthrough", &script);
    }

    fn build_divrem_func(
        id: u64,
        ty: TypeId,
        rem_first: bool,
        const_divisor: Option<u64>,
        different_rhs: bool,
        intervening_call: Option<rcgjs_object::jir::interns::StrId>,
    ) -> Func {
        let mut args = vec![ty];
        if const_divisor.is_none() {
            args.push(ty);
        }
        if different_rhs {
            args.push(ty);
        }
        let mut b = FuncBuilder::new(item(id), sig(args, ty));
        let a = b.param(ty, NO_ORIGIN);
        let rhs1 = match const_divisor {
            Some(c) => b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(c),
                    bytes: 8,
                }),
                ty,
                NO_ORIGIN,
            ),
            None => b.param(ty, NO_ORIGIN),
        };
        let rhs2 = if different_rhs {
            b.param(ty, NO_ORIGIN)
        } else {
            rhs1
        };
        let op1 = if rem_first {
            BinaryOp::Rem
        } else {
            BinaryOp::Div
        };
        let op2 = if rem_first {
            BinaryOp::Div
        } else {
            BinaryOp::Rem
        };
        let v1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: op1,
                l: a,
                r: rhs1,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        if let Some(sym) = intervening_call {
            let _ = direct_call(&mut b, FuncBuilder::ENTRY, item(99), sym, Vec::new(), UNIT);
        } else {
            // Intervening non-clobbering assert (models MIR's DivisionByZero/RemainderByZero check).
            let ok = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
                BOOL,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Assert {
                    cond: ok,
                    expected: true,
                    msg: RAssertMessage::DivisionByZero(a),
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
        }
        let v2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: op2,
                l: a,
                r: rhs2,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        let (q, r) = if rem_first { (v2, v1) } else { (v1, v2) };
        let combined = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: q,
                r,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(combined)));
        b.finish()
    }

    #[test]
    fn same_block_div_rem_fusion_emits_single_helper_and_is_bit_exact() {
        let mut interns = test_interns();
        let clobber_sym = interns.intern_str("may_clobber");

        let js_u_dr = lower_fn(
            "u_div_rem",
            &build_divrem_func(10, U64, false, None, false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_u_rd = lower_fn(
            "u_rem_div",
            &build_divrem_func(11, U64, true, None, false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_s_rd = lower_fn(
            "s_rem_div",
            &build_divrem_func(12, I64, true, None, false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_10k_speed = lower_fn(
            "u_10k_speed",
            &build_divrem_func(13, U64, true, Some(10_000), false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_10k_size = lower_fn(
            "u_10k_size",
            &build_divrem_func(14, U64, true, Some(10_000), false, None),
            &interns,
            Profile::ReleaseSize,
        );
        let js_diff = lower_fn(
            "u_diff_rhs",
            &build_divrem_func(15, U64, false, None, true, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_clobber = lower_fn(
            "u_clobber",
            &build_divrem_func(16, U64, false, None, false, Some(clobber_sym)),
            &interns,
            Profile::ReleaseSpeed,
        );

        assert_eq!(js_u_dr.matches(HELPER_UDIVREM).count(), 1, "{js_u_dr}");
        assert!(
            !js_u_dr.contains(&format!("{HELPER_UDIV}("))
                && !js_u_dr.contains(&format!("{HELPER_UREM}(")),
            "{js_u_dr}"
        );
        assert_eq!(js_u_rd.matches(HELPER_UDIVREM).count(), 1, "{js_u_rd}");
        assert!(
            !js_u_rd.contains(&format!("{HELPER_UDIV}("))
                && !js_u_rd.contains(&format!("{HELPER_UREM}(")),
            "{js_u_rd}"
        );
        assert_eq!(js_s_rd.matches(HELPER_SDIVREM).count(), 1, "{js_s_rd}");
        assert!(
            !js_s_rd.contains(&format!("{HELPER_SDIV}("))
                && !js_s_rd.contains(&format!("{HELPER_SREM}(")),
            "{js_s_rd}"
        );
        assert!(
            !js_10k_speed.contains("$__mires_i64_"),
            "ReleaseSpeed const 10000 div+rem should inline fused:\n{js_10k_speed}"
        );
        assert_eq!(
            js_10k_size.matches(HELPER_UDIVREM).count(),
            1,
            "{js_10k_size}"
        );
        assert_eq!(js_diff.matches(HELPER_UDIVREM).count(), 0, "{js_diff}");
        assert!(
            js_diff.contains(&format!("{HELPER_UDIV}("))
                && js_diff.contains(&format!("{HELPER_UREM}(")),
            "{js_diff}"
        );
        assert_eq!(
            js_clobber.matches(HELPER_UDIVREM).count(),
            0,
            "{js_clobber}"
        );
        assert!(
            js_clobber.contains(&format!("{HELPER_UDIV}("))
                && js_clobber.contains(&format!("{HELPER_UREM}(")),
            "{js_clobber}"
        );

        let preamble = helper_preamble(&[HELPER_UDIVREM, HELPER_SDIVREM, HELPER_UDIV, HELPER_UREM]);
        let script = format!(
            r#"const __rt = {{ js_abort(m) {{ throw new Error(m); }} }};
function may_clobber() {{}}
{preamble}
{js_u_dr}
{js_u_rd}
{js_s_rd}
{js_10k_speed}
{js_10k_size}
const uVals = [0n, 1n, 9999n, 10000n, 10001n, 0xffffffffn, 0x100000000n, 0xdeadbeefcafebaben, 0xffffffffffffffffn];
const uDivs = [1n, 2n, 7n, 10000n, 0x100000001n, 0xffffffffffffffffn];
for (const a of uVals) {{
  const exp10k = (a / 10000n) ^ (a % 10000n);
  if (u_10k_speed(a) !== exp10k) throw new Error("10k_speed " + a);
  if (u_10k_size(a) !== exp10k) throw new Error("10k_size " + a);
  for (const b of uDivs) {{
    const exp = (a / b) ^ (a % b);
    if (u_div_rem(a, b) !== exp) throw new Error("u_div_rem " + a + "," + b);
    if (u_rem_div(a, b) !== exp) throw new Error("u_rem_div " + a + "," + b);
  }}
}}
const sVals = [0n, 1n, -1n, 1000000000000n, -1000000000000n, 0x7fffffffffffffffn, -0x8000000000000000n];
const sDivs = [1n, -1n, 7n, -7n, 0x100000001n, -0x100000001n];
for (const a of sVals) {{
  for (const b of sDivs) {{
    if (a === -0x8000000000000000n && b === -1n) continue;
    const exp = BigInt.asIntN(64, (a / b) ^ (a % b));
    if (s_rem_div(a, b) !== exp) throw new Error("s_rem_div " + a + "," + b);
  }}
}}"#
        );
        run_node("same_block_div_rem_fusion", &script);
    }

    #[test]
    fn const_indexed_pair_array_scalarizes_to_int32_slots_with_zero_bigints() {
        let mut interns = test_interns();
        let init_sym = interns.intern_str("make_block16");

        // Function 1: `[u64; 16]` initialized by external `Call`, read & mutated via constant
        // indices inside a counted loop (`w[k] = w[k] + (w[(k+1)&15] ^ w[(k+14)&15])`).
        let mut b = FuncBuilder::new(item(20), sig(vec![USIZE], U64));
        let rounds = b.param(USIZE, NO_ORIGIN);
        let w = direct_call(
            &mut b,
            FuncBuilder::ENTRY,
            item(21),
            init_sym,
            Vec::new(),
            ARR_U64_16,
        );
        let zero_u = usize_const(&mut b, FuncBuilder::ENTRY, 0);
        let bb_loop = b.block();
        let iter = b.block_param(bb_loop, USIZE, NO_ORIGIN);
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(bb_loop, vec![zero_u]));
        let cond = b.op(
            bb_loop,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iter,
                r: rounds,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_loop,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![(1, bb_body, Vec::new())],
                default: (bb_exit, Vec::new()),
            },
        );
        for k in 0..4u64 {
            let p_k = b.op(
                bb_body,
                OpKind::BorrowView {
                    root: Root::Value(w),
                    path: vec![Proj::ConstantIndex {
                        offset: k,
                        min_length: 16,
                        from_end: false,
                    }],
                    mutable: true,
                },
                MUT_U64,
                NO_ORIGIN,
            );
            let p_n = b.op(
                bb_body,
                OpKind::BorrowView {
                    root: Root::Value(w),
                    path: vec![Proj::ConstantIndex {
                        offset: (k + 1) & 15,
                        min_length: 16,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_U64,
                NO_ORIGIN,
            );
            let v_k = b.op(bb_body, OpKind::Deref(p_k), U64, NO_ORIGIN);
            let v_n = b.op(bb_body, OpKind::Deref(p_n), U64, NO_ORIGIN);
            let upd = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: v_k,
                    r: v_n,
                    ty: U64,
                },
                U64,
                NO_ORIGIN,
            );
            b.effect(
                bb_body,
                OpKind::StoreThrough { ptr: p_k, v: upd },
                NO_ORIGIN,
            );
        }
        let one_u = usize_const(&mut b, bb_body, 1);
        let next = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iter,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(bb_loop, vec![next]));
        let p_out = b.op(
            bb_exit,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let out_v = b.op(bb_exit, OpKind::Deref(p_out), U64, NO_ORIGIN);
        b.terminate(bb_exit, RTerm::Return(Some(out_v)));
        let js_call_init = lower_fn(
            "const_from_call",
            &b.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );

        let loop_pos = js_call_init
            .find("for (;;)")
            .or_else(|| js_call_init.find("while"))
            .expect("loop must exist");
        let ret_pos = js_call_init.rfind("return").expect("return must exist");
        let loop_slice = &js_call_init[loop_pos..ret_pos];
        assert!(
            !loop_slice.contains("asIntN") && !loop_slice.contains("BigInt"),
            "scalarized constant-indexed loop body must contain ZERO BigInts:\n{js_call_init}"
        );

        // Function 2: `[u64; 4]` initialized from `Repeat` + overwritten via whole-array
        // `BorrowView` + `Aggregate` (`*s = [s[1] + k, s[2], s[3], s[0]]`) — ZERO BigInts until return!
        let mut b2 = FuncBuilder::new(item(22), sig(vec![], U64));
        let z64 = u64_const(&mut b2, FuncBuilder::ENTRY, 0x1000_0000_0000_0005);
        let arr = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z64, count: 4 },
            ARR_U64_4,
            NO_ORIGIN,
        );
        let whole = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: true,
            },
            MUT_ARR4,
            NO_ORIGIN,
        );
        let mut vals = Vec::new();
        for k in 0..4u64 {
            let ep = b2.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(whole),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: k,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U64,
                NO_ORIGIN,
            );
            vals.push(b2.op(FuncBuilder::ENTRY, OpKind::Deref(ep), U64, NO_ORIGIN));
        }
        let delta = u64_const(&mut b2, FuncBuilder::ENTRY, 0x0000_0000_ffff_ffff);
        let n0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: vals[1],
                r: delta,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let agg = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: ARR_U64_4,
                variant: 0,
                active_field: None,
                fields: vec![n0, vals[2], vals[3], vals[0]],
            },
            ARR_U64_4,
            NO_ORIGIN,
        );
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: whole, v: agg },
            NO_ORIGIN,
        );
        let ep0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(whole),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let r0 = b2.op(FuncBuilder::ENTRY, OpKind::Deref(ep0), U64, NO_ORIGIN);
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r0)));
        let js_rot = lower_fn(
            "const_rotate_agg",
            &b2.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_rot.contains("asIntN") && !js_rot.contains("Int32Array"),
            "Repeat+Aggregate constant-indexed array must use pure scalar slots:\n{js_rot}"
        );

        let script = format!(
            r#"function make_block16() {{
  return Array.from({{ length: 16 }}, (_, i) => (BigInt(i + 1) << 33n) | BigInt(i * 17 + 3));
}}
{js_call_init}
{js_rot}
const blk = make_block16();
for (let r = 0; r < 5; r++) {{
  for (let k = 0; k < 4; k++) blk[k] = BigInt.asUintN(64, blk[k] + blk[(k + 1) & 15]);
}}
if (const_from_call(5) !== blk[0]) throw new Error("const_from_call mismatch");
if (const_rotate_agg() !== 0x1000000100000004n) throw new Error("const_rotate_agg mismatch");"#
        );
        run_node("const_indexed_pair_array", &script);
    }

    #[test]
    fn dynamic_indexed_pair_array_lowers_to_int32array_pairs_with_zero_bigints_in_loop() {
        let mut interns = test_interns();
        let init_sym = interns.intern_str("make_block16");

        let mut b = FuncBuilder::new(item(30), sig(vec![USIZE], U64));
        let count = b.param(USIZE, NO_ORIGIN);
        let w = direct_call(
            &mut b,
            FuncBuilder::ENTRY,
            item(31),
            init_sym,
            Vec::new(),
            ARR_U64_16,
        );
        let zero_u = usize_const(&mut b, FuncBuilder::ENTRY, 0);
        let bb_loop = b.block();
        let i = b.block_param(bb_loop, USIZE, NO_ORIGIN);
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(bb_loop, vec![zero_u]));
        let cond = b.op(
            bb_loop,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: count,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_loop,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![(1, bb_body, Vec::new())],
                default: (bb_exit, Vec::new()),
            },
        );
        let mask15 = usize_const(&mut b, bb_body, 15);
        let one_u = usize_const(&mut b, bb_body, 1);
        let idx = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: i,
                r: mask15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let i_plus_1 = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let idx2 = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: i_plus_1,
                r: mask15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        // Named dynamic pointer used for both read and write (`let p = &mut w[idx]; *p = *p + w[idx2]`)
        let p_dst = b.op(
            bb_body,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::Index(idx)],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let p_src = b.op(
            bb_body,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::Index(idx2)],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let lhs = b.op(bb_body, OpKind::Deref(p_dst), U64, NO_ORIGIN);
        let rhs = b.op(bb_body, OpKind::Deref(p_src), U64, NO_ORIGIN);
        let sum = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: lhs,
                r: rhs,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            bb_body,
            OpKind::StoreThrough { ptr: p_dst, v: sum },
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(bb_loop, vec![i_plus_1]));
        let p_last = b.op(
            bb_exit,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::ConstantIndex {
                    offset: 15,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let out_v = b.op(bb_exit, OpKind::Deref(p_last), U64, NO_ORIGIN);
        b.terminate(bb_exit, RTerm::Return(Some(out_v)));
        let js_dyn = lower_fn("dyn_pair_arr", &b.finish(), &interns, Profile::ReleaseSpeed);

        assert!(
            js_dyn.contains("new Int32Array(16)"),
            "dynamic-indexed [u64; 16] must lower to paired Int32Array(16):\n{js_dyn}"
        );
        let user_loop_start = js_dyn.find("for (;;)").expect("user loop must exist");
        let ret_pos = js_dyn.rfind("return").expect("return must exist");
        let user_loop = &js_dyn[user_loop_start..ret_pos];
        assert!(
            !user_loop.contains("asIntN") && !user_loop.contains("BigInt"),
            "dynamic-indexed loop body must contain ZERO BigInts:\n{js_dyn}"
        );

        let script = format!(
            r#"function make_block16() {{
  return Array.from({{ length: 16 }}, (_, i) => (BigInt(i + 1) << 33n) | BigInt(0x80000001 + i));
}}
{js_dyn}
const blk = make_block16();
for (let i = 0; i < 64; i++) {{
  blk[i & 15] = BigInt.asUintN(64, blk[i & 15] + blk[(i + 1) & 15]);
}}
if (dyn_pair_arr(64) !== blk[15]) throw new Error("dyn_pair_arr mismatch");"#
        );
        run_node("dynamic_indexed_pair_array", &script);
    }

    #[test]
    fn escaping_pair_array_falls_back_cleanly_without_scalarizing() {
        let mut interns = test_interns();
        let esc_sym = interns.intern_str("escape_arr");

        // Case 1: `&mut w` escapes to an external call.
        let mut b = FuncBuilder::new(item(40), sig(vec![], U64));
        let z = u64_const(&mut b, FuncBuilder::ENTRY, 7);
        let w = b.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let w_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: Vec::new(),
                mutable: true,
            },
            MUT_ARR16,
            NO_ORIGIN,
        );
        let _ = direct_call(
            &mut b,
            FuncBuilder::ENTRY,
            item(41),
            esc_sym,
            vec![w_ref],
            UNIT,
        );
        let p0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let out = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let js_esc = lower_fn("escaping_arr", &b.finish(), &interns, Profile::ReleaseSpeed);
        assert!(
            !js_esc.contains("Int32Array") && !js_esc.contains("$0$lo"),
            "escaping array must fall back without scalarizing:\n{js_esc}"
        );

        // Case 2: array returned directly.
        let mut b2 = FuncBuilder::new(item(42), sig(vec![], ARR_U64_16));
        let z2 = u64_const(&mut b2, FuncBuilder::ENTRY, 9);
        let w2 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z2, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let p0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(w2),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let v1 = u64_const(&mut b2, FuncBuilder::ENTRY, 42);
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p0, v: v1 },
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(w2)));
        let js_ret = lower_fn(
            "returned_arr",
            &b2.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_ret.contains("Int32Array") && !js_ret.contains("$0$lo"),
            "returned array must fall back without scalarizing:\n{js_ret}"
        );
    }

    #[test]
    fn cell_backed_pair_array_const_and_dynamic_lower_without_bigints() {
        let interns = test_interns();

        // Case 1: unboxed `Cell([u64; 4])` initialized by `CellStore(ConstTree::Aggregate)` with
        // constant indexing -> pure scalar `(lo, hi)` locals, ZERO `BigInt`s before return!
        let mut b = FuncBuilder::new(item(50), sig(vec![], U64));
        let cell = b.cell(ARR_U64_4, false, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        let init_const = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0x0000_0001_0000_0002,
                    bytes: 8,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0003_0000_0004,
                    bytes: 8,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0005_0000_0006,
                    bytes: 8,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0007_0000_0008,
                    bytes: 8,
                },
            ])),
            ARR_U64_4,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell,
                v: init_const,
            },
            NO_ORIGIN,
        );
        let p0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let p3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::ConstantIndex {
                    offset: 3,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let v0 = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        let v3 = b.op(FuncBuilder::ENTRY, OpKind::Deref(p3), U64, NO_ORIGIN);
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v0,
                r: v3,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p0, v: sum },
            NO_ORIGIN,
        );
        let out = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let js_cell_const = lower_fn(
            "cell_const_arr",
            &b.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_cell_const.contains("asIntN") && !js_cell_const.contains("Int32Array"),
            "const-initialized Cell([u64; 4]) must scalarize with zero BigInt unpack:\n{js_cell_const}"
        );

        // Case 2: unboxed `Cell([u64; 16])` initialized element-by-element (no CellStore) with
        // dynamic index read/write -> paired `Int32Array(16)` initialized at CellAlloc!
        let mut b2 = FuncBuilder::new(item(51), sig(vec![USIZE, U64], U64));
        let idx = b2.param(USIZE, NO_ORIGIN);
        let val = b2.param(U64, NO_ORIGIN);
        let cell2 = b2.cell(ARR_U64_16, false, NO_ORIGIN);
        b2.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell2), NO_ORIGIN);
        let mask15 = usize_const(&mut b2, FuncBuilder::ENTRY, 15);
        let slot = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: idx,
                r: mask15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let ep = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell2),
                path: vec![Proj::Index(slot)],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: ep, v: val },
            NO_ORIGIN,
        );
        let read_back = b2.op(FuncBuilder::ENTRY, OpKind::Deref(ep), U64, NO_ORIGIN);
        let one64 = u64_const(&mut b2, FuncBuilder::ENTRY, 1);
        let plus1 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: read_back,
                r: one64,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(plus1)));
        let js_cell_dyn = lower_fn(
            "cell_dyn_arr",
            &b2.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_cell_dyn.contains("new Int32Array(16)"),
            "dynamic Cell([u64; 16]) without CellStore must allocate Int32Array(16):\n{js_cell_dyn}"
        );

        let script = format!(
            r#"{js_cell_const}
{js_cell_dyn}
if (cell_const_arr() !== 0x000000080000000an) throw new Error("cell_const_arr mismatch");
if (cell_dyn_arr(21, 0xabcdef01ffffffffn) !== 0xabcdef0200000000n) throw new Error("cell_dyn_arr mismatch");"#
        );
        run_node("cell_backed_pair_array", &script);
    }
}
