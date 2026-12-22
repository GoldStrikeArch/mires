//! Integer wrapping, masking, and literal helpers over the active type table.

use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_object::jir::types::{IntRepr, TypeId, TypeTable};

/// Strips redundant `>>> 0` and `| 0` wrappers from an integer `Number` expression that is about
/// to be consumed by a JavaScript 32-bit bitwise operator (`&`, `|`, `^`, `~`, `<<`, `>>`, `>>>`,
/// `Math.imul`). Under ECMAScript `ToInt32` / `ToUint32`, `ToInt32(x >>> 0) === ToInt32(x)` and
/// `ToInt32(x | 0) === ToInt32(x)` for every JavaScript number `x`.
pub fn strip_32bit_wrap(expr: Expr) -> Expr {
    let mut cur = expr;
    loop {
        cur = match cur {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, lhs, rhs)
                if super::super::ast_util::is_zero_num(&rhs) =>
            {
                *lhs
            }
            other => return other,
        };
    }
}

fn const_nonneg_i31(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 2147483647.0 => {
            Some(*n as u32)
        }
        _ => None,
    }
}

/// Simplifies `value >>> 0` when `value` is already provably an unsigned 32-bit integer `[0, 2^32 - 1]`.
pub fn simplify_u32_wrap(value: Expr) -> Expr {
    match &value {
        // `a >>> b` always returns an unsigned 32-bit integer in ECMAScript.
        Expr::Binary(BinOp::UShr, _, _) => value,
        // `a & c` with `0 <= c <= 0x7fffffff` has bit 31 cleared, so signed == unsigned.
        Expr::Binary(BinOp::BitAnd, l, r)
            if const_nonneg_i31(l).is_some() || const_nonneg_i31(r).is_some() =>
        {
            value
        }
        Expr::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= 4294967295.0 => {
            if *n == 0.0 {
                jsast::num(0.0)
            } else {
                value
            }
        }
        _ => jsast::u32_wrap(strip_32bit_wrap(value)),
    }
}

/// Simplifies `value | 0` when `value` is already provably a signed 32-bit integer `[-2^31, 2^31 - 1]`.
pub fn simplify_i32_wrap(value: Expr) -> Expr {
    match &value {
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            _,
            _,
        )
        | Expr::Unary(UnOp::BitNot, _) => value,
        // `a >>> k` with `(k & 31) >= 1` is always an integer in `[0, 0x7fff_ffff]`, so signed
        // `Int32` and unsigned `Uint32` are identical without a redundant `| 0`.
        Expr::Binary(BinOp::UShr, _, r) if const_nonneg_i31(r).is_some_and(|k| (k & 31) >= 1) => {
            value
        }
        Expr::Call(callee, _)
            if matches!(
                callee.as_ref(),
                Expr::Member(obj, prop)
                    if matches!(obj.as_ref(), Expr::Ident(id) if id == "Math")
                        && matches!(prop.as_str(), "imul" | "clz32")
            ) =>
        {
            value
        }
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= -2147483648.0 && *n <= 2147483647.0 =>
        {
            if *n == 0.0 {
                jsast::num(0.0)
            } else {
                value
            }
        }
        _ => jsast::i32_wrap(strip_32bit_wrap(value)),
    }
}

/// Truncates `value` to an integer of the given width and signedness (`value.rs:902-916`).
pub fn mask(repr: IntRepr, signed: bool, bits: u32, value: Expr) -> Expr {
    match repr {
        IntRepr::BigInt => jsast::bigint_mask(signed, bits, value),
        IntRepr::Number => match (signed, bits) {
            (_, 33..) => value,
            (true, 32) => simplify_i32_wrap(value),
            (true, _) => jsast::sign_extend(bits, strip_32bit_wrap(value)),
            (false, 32) => simplify_u32_wrap(value),
            (false, _) => jsast::zero_extend(bits, strip_32bit_wrap(value)),
        },
    }
}

/// Truncates a value of type `ty` if `ty` is an integer, and leaves it alone otherwise.
pub fn mask_ty(table: &TypeTable, ty: TypeId, value: Expr) -> Expr {
    match table.int_info(ty) {
        Some((signed, bits)) => mask(table.int_repr(ty), signed, bits, value),
        None => value,
    }
}

/// Reinterprets the low `bits` bits of a raw bit pattern as an integer of that signedness
/// (`value.rs:923-929`).
pub fn resign(signed: bool, bits: u32, raw: u128) -> i128 {
    let masked = if bits == 0 {
        0
    } else if bits < 128 {
        raw & ((1u128 << bits) - 1)
    } else {
        raw
    };
    if signed && bits < 128 && bits > 0 && (masked >> (bits - 1)) & 1 == 1 {
        (masked as i128).wrapping_sub(1i128 << bits)
    } else {
        masked as i128
    }
}

/// A `BigInt` literal for a raw bit pattern of the given width and signedness.
pub fn wide_int_literal(signed: bool, bits: u32, raw: u128) -> Expr {
    if signed {
        jsast::bigint(resign(true, bits, raw))
    } else {
        jsast::bigint(raw)
    }
}

/// A literal for a raw integer bit pattern of type `ty` (`value.rs:948-955`); `None` when `ty`
/// is not an integer.
pub fn int_literal(table: &TypeTable, ty: TypeId, raw: u128) -> Option<Expr> {
    let (signed, bits) = table.int_info(ty)?;
    Some(match table.int_repr(ty) {
        IntRepr::BigInt => wide_int_literal(signed, bits, raw),
        IntRepr::Number => jsast::num(resign(signed, bits, raw) as f64),
    })
}

/// A literal for an already signed integer at width `bits`, in the representation `repr`.
pub fn signed_literal(repr: IntRepr, value: i128) -> Expr {
    match repr {
        IntRepr::BigInt => jsast::bigint(value),
        IntRepr::Number => jsast::num(value as f64),
    }
}
