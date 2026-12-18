//! Zero-cost representation carriers and algebraic `U32Repr` for unsigned 32-bit (`u32`/`usize`)
//! SSA values in JavaScript lowering.
//!
//! Keeping signed 32-bit (`Word32`) and canonical unsigned 32-bit (`Uint32`) expressions in
//! distinct transparent newtypes ensures unsigned sinks (`<`, `/`, `%`, `*WithOverflow`,
//! `IntToFloat`, `BigInt` widen, host/call/return crossings) cannot silently observe a negative
//! two's-complement value, while wrap-invariant ops stay in pure V8 signed `Int32` (`| 0`).

use mires_jsast::jsast::{self, Expr};

use super::value;

/// Algebraic JavaScript representation of an unsigned 32-bit (`u32`/`usize`) SSA value.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum U32Repr {
    /// Canonical unsigned 32-bit JavaScript `Number` in `[0, 2^32 - 1]`.
    #[default]
    Uint32,
    /// Proven non-negative 31-bit integer in `[0, 2^31 - 1]` (V8 Smi).
    /// Simultaneously valid as both [`Self::Uint32`] and [`Self::Word32`] with zero coercion.
    SmiI31,
    /// Strictly normalized signed 32-bit two's-complement JavaScript `Number` in `[-2^31, 2^31 - 1]`.
    /// Wrap-invariant ops read it directly; unsigned sinks coerce via `>>> 0`.
    Word32,
}

impl U32Repr {
    /// Bit mask for the 2-bit `U32Repr` field packed at bit offset `4` of `LowerEnv::value_flags`.
    pub(super) const FLAG_SHIFT: u32 = 4;
    pub(super) const FLAG_MASK: u16 = 0b11 << Self::FLAG_SHIFT;

    /// Encodes `self` into the 2-bit `value_flags` representation.
    #[inline]
    #[must_use]
    pub const fn to_flag_bits(self) -> u16 {
        let code: u16 = match self {
            Self::Uint32 => 0,
            Self::SmiI31 => 1,
            Self::Word32 => 2,
        };
        code << Self::FLAG_SHIFT
    }

    /// Decodes a `U32Repr` from packed `value_flags`.
    #[inline]
    #[must_use]
    pub const fn from_flag_bits(flags: u16) -> Self {
        match (flags & Self::FLAG_MASK) >> Self::FLAG_SHIFT {
            1 => Self::SmiI31,
            2 => Self::Word32,
            _ => Self::Uint32,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_word32(self) -> bool {
        matches!(self, Self::Word32)
    }

    #[inline]
    #[must_use]
    pub const fn is_smi_i31(self) -> bool {
        matches!(self, Self::SmiI31)
    }

    /// Returns `true` when producing this value may emit signed `| 0` normalization instead of
    /// unsigned `>>> 0`.
    #[inline]
    #[must_use]
    pub const fn uses_i32_wrap(self) -> bool {
        matches!(self, Self::Word32 | Self::SmiI31)
    }
}

/// JavaScript expression holding a strictly normalized signed 32-bit integer (`[-2^31, 2^31 - 1]`).
#[derive(Clone, Debug)]
#[repr(transparent)]
pub struct Word32Expr(Expr);

impl Word32Expr {
    /// Wraps an expression already known to evaluate to a strict signed `Int32`.
    #[inline]
    pub(super) const fn from_raw(expr: Expr) -> Self {
        Self(expr)
    }

    /// Re-signs a constant `u32` bit pattern directly into a signed `Int32` numeric literal
    /// (e.g. `u32::MAX` -> `-1`), avoiding a runtime `| 0`.
    #[inline]
    pub(super) fn from_const_u32(bits: u32) -> Self {
        Self(jsast::num(f64::from(bits as i32)))
    }

    /// Coerces an arbitrary numeric JavaScript expression (e.g. a canonical `Uint32` or constant)
    /// into strict signed `Int32`, eliding `| 0` when already statically `Int32` or constant.
    #[inline]
    pub(super) fn coerce_from_expr(expr: Expr) -> Self {
        if let Expr::Num(n) = expr {
            if n.is_finite() && n.fract() == 0.0 && n >= 0.0 && n <= f64::from(u32::MAX) {
                return Self::from_const_u32(n as u32);
            }
        }
        Self(value::simplify_i32_wrap(expr))
    }

    /// Coerces this signed `Word32` expression to canonical unsigned `[0, 2^32 - 1]` via `>>> 0`.
    #[inline]
    pub(super) fn into_uint32(self) -> Uint32Expr {
        Uint32Expr(value::simplify_u32_wrap(self.0))
    }

    #[inline]
    pub(super) fn into_expr(self) -> Expr {
        self.0
    }
}

/// JavaScript expression holding a canonical unsigned 32-bit integer (`[0, 2^32 - 1]`).
#[derive(Clone, Debug)]
#[repr(transparent)]
pub(super) struct Uint32Expr(Expr);

impl Uint32Expr {
    #[inline]
    pub(super) fn into_expr(self) -> Expr {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jsast::jsast::BinOp;

    #[test]
    fn u32_repr_flag_bits_round_trip() {
        for repr in [U32Repr::Uint32, U32Repr::SmiI31, U32Repr::Word32] {
            let packed = 0x0f0f & !U32Repr::FLAG_MASK | repr.to_flag_bits();
            assert_eq!(U32Repr::from_flag_bits(packed), repr);
        }
    }

    #[test]
    fn word32_expr_resigns_high_bit_consts_and_coerces_to_uint32() {
        let neg_one = Word32Expr::from_const_u32(u32::MAX);
        assert_eq!(neg_one.into_expr(), Expr::Num(-1.0));

        let from_num = Word32Expr::coerce_from_expr(Expr::Num(f64::from(0x8000_0000u32)));
        assert_eq!(from_num.into_expr(), Expr::Num(-2147483648.0));

        let unsigned = Word32Expr::from_raw(jsast::id("x"))
            .into_uint32()
            .into_expr();
        assert_eq!(
            unsigned,
            Expr::Binary(
                BinOp::UShr,
                Box::new(jsast::id("x")),
                Box::new(Expr::Num(0.0))
            )
        );
    }
}
