//! Binary and unary rvalue lowering (integer/float/pointer arithmetic, overflow pairs, i64 pairs).

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::jir::semantic::{BinaryOp, CastKind, UnaryOp};
use mires_object::jir::types::{IntRepr, TypeId};
use mires_runtime::rt_helper::ShimHelper;

use super::super::i64_pair::{FreshPair, I64PairExpr};
use super::super::value::{self, mask, mask_ty, OrderingExprs};
use super::super::{decline, JsCx, Res};
use super::int32_analysis::{overflow_operator, product_32, CarriedPair, PairCarrier};

/// Normalization mode for unsigned 32-bit (`u32`/`usize`) binary operation results.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum U32Norm {
    /// Canonical unsigned 32-bit normalization (`>>> 0`).
    #[default]
    Unsigned,
    /// Consumers only observe the low 32 bits (`| 0` suffices instead of `>>> 0`).
    Int32Only,
    /// Value is proven non-negative in `[0, i32::MAX]`: signed `| 0` is bit-identical to `>>> 0`
    /// and unsigned right shifts (`>>>`) need no outer wrap at all.
    SmiI31,
}

impl U32Norm {
    /// Projects a [`crate::lower::js::word32::U32Repr`] onto its binary-op normalization mode.
    #[must_use]
    pub const fn from_repr(repr: super::super::word32::U32Repr) -> Self {
        match repr {
            super::super::word32::U32Repr::Uint32 => Self::Unsigned,
            super::super::word32::U32Repr::Word32 => Self::Int32Only,
            super::super::word32::U32Repr::SmiI31 => Self::SmiI31,
        }
    }

    /// Returns `true` when signed `| 0` normalization can replace `>>> 0`.
    #[must_use]
    pub const fn uses_i32_wrap(self) -> bool {
        matches!(self, Self::Int32Only | Self::SmiI31)
    }

    /// Returns `true` when an unsigned right shift (`lhs >>> k`) needs no outer wrap.
    #[must_use]
    pub const fn omits_shr_wrap(self) -> bool {
        matches!(self, Self::SmiI31)
    }
}

/// Operands and types for lowering a binary rvalue ([`JsCx::binary`]).
pub struct BinaryArgs {
    pub op: BinaryOp,
    pub ty: TypeId,
    pub rhs_ty: TypeId,
    pub result_ty: TypeId,
    pub lhs: Expr,
    pub rhs: Expr,
    pub lhs_val: Option<ValueId>,
    pub rhs_val: Option<ValueId>,
    pub norm: U32Norm,
}

impl<'a> JsCx<'a> {
    /// `l op r` at operand type `ty` (`rvalue.rs::codegen_rvalue`, `BinaryOp` arm).
    pub fn binary(&mut self, args: BinaryArgs) -> Res<Expr> {
        match args.op {
            BinaryOp::Cmp => self.three_way(args.ty, args.result_ty, args.lhs, args.rhs),
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                self.with_overflow(args.op, args.ty, args.lhs, args.rhs)
            }
            _ => self.binop(args),
        }
    }

    fn ordering_variants(&self, ordering_ty: TypeId) -> Res<OrderingExprs> {
        OrderingExprs::from_type(self.table, self.interns, ordering_ty).ok_or_else(|| {
            decline(
                OpClass::Rvalue,
                "Cmp returned a type that is not `Ordering`",
            )
        })
    }

    /// `BinOp::Cmp` (`rvalue.rs::codegen_three_way`).
    fn three_way(
        &self,
        operand_ty: TypeId,
        ordering_ty: TypeId,
        lhs: Expr,
        rhs: Expr,
    ) -> Res<Expr> {
        let table = self.table;
        if table.int_info(operand_ty).is_none()
            && !value::is_bool(table, operand_ty)
            && !value::is_char(table, operand_ty)
        {
            return Err(decline(OpClass::Rvalue, "Cmp on a non-integer operand"));
        }
        let OrderingExprs {
            less,
            equal,
            greater,
        } = self.ordering_variants(ordering_ty)?;
        Ok(mires_jsast::evaluation::three_way(
            lhs, rhs, less, equal, greater,
        ))
    }

    fn i64_shift_amount(&mut self, rhs: ValueId) -> Res<Expr> {
        let rhs_ty = self.ty_of(rhs)?;
        if self.is_i64_ty(rhs_ty) {
            return Ok(self.pair_of(rhs)?.lo.into_expr());
        }
        let expr = self.expr_of(rhs)?;
        if self.table.int_repr(rhs_ty) == IntRepr::BigInt {
            Ok(jsast::to_number(jsast::bigint_mask(false, 32, expr)))
        } else {
            Ok(expr)
        }
    }

    /// Lowers a 64-bit integer `Binary` op whose result is itself an `i64`/`u64` pair.
    pub(in super::super) fn i64_binary_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        op: BinaryOp,
        ty: TypeId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Res<FreshPair> {
        let Some(signed) = super::super::i64_pair::i64_signedness(self.table, ty) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("64-bit pair `{op:?}` on a non-i64 operand"),
            ));
        };
        let a = self.pair_of(lhs)?;
        Ok(match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => {
                let b = self.pair_of(rhs)?;
                FreshPair::settled(super::super::i64_pair::add_pair(self, stmts, a, b))
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                let b = self.pair_of(rhs)?;
                FreshPair::settled(super::super::i64_pair::sub_pair(self, stmts, a, b))
            }
            BinaryOp::Mul | BinaryOp::MulUnchecked => {
                let b = self.pair_of(rhs)?;
                super::super::i64_pair::mul_pair(self, stmts, a, b)
            }
            BinaryOp::Div => {
                let b = self.pair_of(rhs)?;
                super::super::i64_pair::div_rem_pair(self, stmts, signed, false, a, b)
            }
            BinaryOp::Rem => {
                let b = self.pair_of(rhs)?;
                super::super::i64_pair::div_rem_pair(self, stmts, signed, true, a, b)
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                let b = self.pair_of(rhs)?;
                let js_op = match op {
                    BinaryOp::BitAnd => JsBinOp::BitAnd,
                    BinaryOp::BitOr => JsBinOp::BitOr,
                    _ => JsBinOp::BitXor,
                };
                FreshPair::settled(super::super::i64_pair::bitwise_pair(js_op, a, b))
            }
            BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                let amt = self.i64_shift_amount(rhs)?;
                FreshPair::settled(super::super::i64_pair::shl_pair(self, stmts, a, amt))
            }
            BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                let amt = self.i64_shift_amount(rhs)?;
                FreshPair::settled(super::super::i64_pair::shr_pair(
                    self, stmts, signed, a, amt,
                ))
            }
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    format!("`{op:?}` on an `i64`/`u64` operand"),
                ))
            }
        })
    }

    /// Lowers a `Binary` op with 64-bit integer operands whose result is NOT a 64-bit pair
    /// (comparisons, three-way `Cmp`, or an escaped `*WithOverflow` tuple).
    pub(in super::super) fn i64_binary_expr_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        op: BinaryOp,
        ty: TypeId,
        result_ty: TypeId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Res<Expr> {
        let Some(signed) = super::super::i64_pair::i64_signedness(self.table, ty) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("64-bit `{op:?}` on a non-i64 operand"),
            ));
        };
        let a = self.pair_of(lhs)?;
        let b = self.pair_of(rhs)?;
        match op {
            BinaryOp::Cmp => {
                let ordering = self.ordering_variants(result_ty)?;
                Ok(super::super::i64_pair::three_way_ordering(
                    self, stmts, signed, a, b, ordering,
                ))
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => Ok(super::super::i64_pair::cmp_pair(
                self, stmts, op, signed, a, b,
            )),
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                let fresh =
                    super::super::i64_pair::with_overflow_pair(self, stmts, op, signed, a, b);
                let (pair, ovf) = fresh.settle(self, stmts);
                let pair = pair.materialize(self, stmts);
                Ok(jsast::array(vec![
                    pair.into_bigint(signed).into_expr(),
                    ovf,
                ]))
            }
            _ => Err(decline(
                OpClass::Rvalue,
                format!("`{op:?}` on an `i64`/`u64` operand"),
            )),
        }
    }

    /// Lowers a 64-bit integer `Unary` op (`Not` or `Neg`).
    pub(in super::super) fn i64_unary_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        op: UnaryOp,
        operand: ValueId,
    ) -> Res<I64PairExpr> {
        let a = self.pair_of(operand)?;
        match op {
            UnaryOp::Not => Ok(super::super::i64_pair::bit_not_pair(a)),
            UnaryOp::Neg => Ok(super::super::i64_pair::neg_pair(self, stmts, a)),
            UnaryOp::PtrMetadata => Err(decline(
                OpClass::Rvalue,
                "`PtrMetadata` producing a 64-bit integer",
            )),
        }
    }

    /// `AddWithOverflow` and its siblings as a real pair (`rvalue.rs::codegen_with_overflow`): the
    /// array `[$u = mask($t = l op r), $u !== $t]`.
    ///
    /// An rvalue has no statement position, so the exact result is bound by an assignment to a
    /// hoisted temporary inside the first element (`ptr.rs::reread`'s idiom) and read back by the
    /// second; array elements evaluate left to right, and that is all the sequencing it needs —
    /// no closure. A 32 bit product is not exact in a double, so its wrapped half is
    /// `Math.imul` over the operands, and only the flag compares against the rounded product: a
    /// product outside the type's range rounds to a double outside it too, never to a value
    /// inside.
    fn with_overflow(&mut self, op: BinaryOp, ty: TypeId, lhs: Expr, rhs: Expr) -> Res<Expr> {
        let (Some((signed, bits)), Some(js_op)) = (self.table.int_info(ty), overflow_operator(op))
        else {
            return Err(decline(
                OpClass::Rvalue,
                "overflowing arithmetic on a non-integer",
            ));
        };
        let repr = self.table.int_repr(ty);
        let (wrapped, exact) = if product_32(self.table, op, ty) {
            self.product_32_halves(lhs, rhs)
        } else {
            let exact_name = self.alloc_temp();
            (
                jsast::assign(
                    jsast::AssignTarget::ident(exact_name.clone()),
                    jsast::binary(js_op, lhs, rhs),
                ),
                jsast::id(exact_name),
            )
        };
        let bound_name = self.alloc_temp();
        Ok(jsast::array(vec![
            jsast::assign(
                jsast::AssignTarget::ident(bound_name.clone()),
                mask(repr, signed, bits, wrapped),
            ),
            jsast::binary(JsBinOp::StrictNe, jsast::id(bound_name), exact),
        ]))
    }

    /// A 32 bit product over operands evaluated once each: `Math.imul(l, r)`, the product modulo
    /// 2^32 that the wrapped half masks, and the rounded `l * r` only the flag compares against.
    fn product_32_halves(&mut self, lhs: Expr, rhs: Expr) -> (Expr, Expr) {
        let (lhs, lhs_again) = self.read_twice(lhs);
        let (rhs, rhs_again) = self.read_twice(rhs);
        (
            jsast::imul(lhs, rhs),
            jsast::binary(JsBinOp::Mul, lhs_again, rhs_again),
        )
    }

    /// The value of the overflow op at the root of a carried pair family
    /// ([`carried_overflow_pairs`]): the exact `l op r`, with no wrap and no pair around it, or
    /// the one half of a 32 bit product that is read.
    pub(in super::super) fn carried_pair_value(
        &mut self,
        carrier: PairCarrier,
        op: BinaryOp,
        ty: TypeId,
        lhs: Expr,
        rhs: Expr,
    ) -> Res<Expr> {
        let (Some((signed, bits)), Some(js_op)) = (self.table.int_info(ty), overflow_operator(op))
        else {
            return Err(decline(
                OpClass::Rvalue,
                "overflowing arithmetic on a non-integer",
            ));
        };
        let repr = self.table.int_repr(ty);
        Ok(match carrier {
            PairCarrier::Exact => jsast::binary(js_op, lhs, rhs),
            PairCarrier::Wrapped => mask(repr, signed, bits, jsast::imul(lhs, rhs)),
            PairCarrier::Overflowed => {
                let (wrapped, rounded) = self.product_32_halves(lhs, rhs);
                jsast::binary(
                    JsBinOp::StrictNe,
                    mask(repr, signed, bits, wrapped),
                    rounded,
                )
            }
        })
    }

    /// Field `field` of the carried pair `base` ([`carried_overflow_pairs`]): read off the exact
    /// result `x` — the wrapped `mask(x)` or the flag `mask(x) !== x` — or, for a 32 bit product,
    /// the half the value already is.
    pub(in super::super) fn carried_pair_field(
        &mut self,
        pair: CarriedPair,
        base: ValueId,
        field: u32,
    ) -> Res<Expr> {
        let value = self.expr_of(base)?;
        match (pair.carrier, field) {
            (PairCarrier::Wrapped, 0) | (PairCarrier::Overflowed, 1) => return Ok(value),
            (PairCarrier::Exact, 0 | 1) => {}
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    "a carried overflow pair read through a half it does not carry",
                ))
            }
        }
        let ty = match self.def_of(pair.root).map(|def| &def.kind) {
            Some(OpKind::Binary { ty, .. }) => *ty,
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    "a carried overflow pair that no `Binary` op defines",
                ))
            }
        };
        let Some((signed, bits)) = self.table.int_info(ty) else {
            return Err(decline(
                OpClass::Rvalue,
                "overflowing arithmetic on a non-integer",
            ));
        };
        let repr = self.table.int_repr(ty);
        Ok(match field {
            0 => mask(repr, signed, bits, value),
            _ => {
                let (exact, again) = self.read_twice(value);
                jsast::binary(JsBinOp::StrictNe, mask(repr, signed, bits, exact), again)
            }
        })
    }

    /// `value` read twice, evaluated once: itself when it is a name or a literal, otherwise an
    /// assignment to a hoisted temporary for the first read and the temporary for the second.
    pub(super) fn read_twice(&mut self, value: Expr) -> (Expr, Expr) {
        if matches!(value, Expr::Ident(_) | Expr::Num(_) | Expr::BigInt(_)) {
            return (value.clone(), value);
        }
        let name = self.alloc_temp();
        (
            jsast::assign(jsast::AssignTarget::ident(name.clone()), value),
            jsast::id(name),
        )
    }

    /// Every other binary operator (`rvalue.rs::codegen_binop`).
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive BinaryOp lowering over pointer, bool, float, and integer representations"
    )]
    fn binop(&mut self, args: BinaryArgs) -> Res<Expr> {
        let BinaryArgs {
            op,
            ty,
            rhs_ty,
            lhs,
            rhs,
            lhs_val,
            rhs_val,
            norm,
            ..
        } = args;
        let table = self.table;
        let compare = |js_op: JsBinOp| jsast::binary(js_op, lhs.clone(), rhs.clone());

        if value::is_pointer(table, ty) {
            return self.pointer_binop(op, ty, lhs, rhs, lhs_val, rhs_val);
        }

        match op {
            BinaryOp::Eq | BinaryOp::Ne if !value::compares_by_value(table, ty) => {
                return Err(decline(
                    OpClass::Rvalue,
                    format!("`{op:?}` on an operand that does not compare by value"),
                ));
            }
            BinaryOp::Eq => {
                if let Some(check) = super::super::ptr::simplify_addr_zero_eq(&lhs, &rhs) {
                    return Ok(check);
                }
                if let Some(check) = self.try_simplify_utf8_byte_len_zero_cmp(op, ty, &lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::StrictEq));
            }
            BinaryOp::Ne => {
                if let Some(check) = super::super::ptr::simplify_addr_zero_eq(&lhs, &rhs) {
                    return Ok(jsast::not(check));
                }
                if let Some(check) = self.try_simplify_utf8_byte_len_zero_cmp(op, ty, &lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::StrictNe));
            }
            BinaryOp::Lt => {
                if let Some(check) = self.try_simplify_utf8_byte_len_zero_cmp(op, ty, &lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::Lt));
            }
            BinaryOp::Le => {
                if let Some(check) = self.try_simplify_utf8_byte_len_zero_cmp(op, ty, &lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::Le));
            }
            BinaryOp::Gt => {
                if let Some(check) = self.try_simplify_utf8_byte_len_zero_cmp(op, ty, &lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::Gt));
            }
            BinaryOp::Ge => {
                if let Some(check) = self.try_simplify_utf8_byte_len_zero_cmp(op, ty, &lhs, &rhs) {
                    return Ok(check);
                }
                return Ok(compare(JsBinOp::Ge));
            }
            _ => {}
        }

        if value::is_bool(table, ty) {
            return match op {
                BinaryOp::BitAnd => Ok(mires_jsast::evaluation::eager_boolean(
                    JsBinOp::BitAnd,
                    lhs,
                    rhs,
                )),
                BinaryOp::BitOr => Ok(mires_jsast::evaluation::eager_boolean(
                    JsBinOp::BitOr,
                    lhs,
                    rhs,
                )),
                BinaryOp::BitXor => Ok(jsast::binary(JsBinOp::StrictNe, lhs, rhs)),
                _ => Err(decline(OpClass::Rvalue, format!("`{op:?}` on `bool`"))),
            };
        }

        if let Some(bits) = value::float_bits(table, ty) {
            let round = |value: Expr| {
                if bits == 32 {
                    jsast::fround(value)
                } else {
                    value
                }
            };
            return match op {
                BinaryOp::Add => Ok(round(jsast::binary(JsBinOp::Add, lhs, rhs))),
                BinaryOp::Sub => Ok(round(jsast::binary(JsBinOp::Sub, lhs, rhs))),
                BinaryOp::Mul => Ok(round(jsast::binary(JsBinOp::Mul, lhs, rhs))),
                BinaryOp::Div => Ok(round(jsast::binary(JsBinOp::Div, lhs, rhs))),
                BinaryOp::Rem => Ok(round(jsast::binary(JsBinOp::Rem, lhs, rhs))),
                _ => Err(decline(OpClass::Rvalue, format!("`{op:?}` on a float"))),
            };
        }

        let Some((signed, bits)) = table.int_info(ty) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("`{op:?}` on an operand that is not an integer, float, bool or pointer"),
            ));
        };
        let repr = table.int_repr(ty);
        let mask_signed =
            if norm.uses_i32_wrap() && repr == IntRepr::Number && !signed && bits == 32 {
                true
            } else {
                signed
            };
        let mask = |value: Expr| mask(repr, mask_signed, bits, value);
        let strip32 = |e: Expr| {
            if repr == IntRepr::Number && bits <= 32 {
                value::strip_32bit_wrap(e)
            } else {
                e
            }
        };
        let shift_amount = |rhs: Expr| {
            let amount = match (repr, table.int_repr(rhs_ty)) {
                (IntRepr::BigInt, IntRepr::Number) => {
                    if self.opts.is_optimized() {
                        if let Some(integer) = crate::lower::bigint::integer_literal(&rhs) {
                            return jsast::bigint((integer as u128) & u128::from(bits - 1));
                        }
                    }
                    self.to_bigint(rhs)
                }
                (IntRepr::BigInt, IntRepr::BigInt) => {
                    if self.opts.is_optimized() {
                        if let Expr::BigInt(ref digits) = rhs {
                            if let Ok(integer) = digits.parse::<i128>() {
                                return jsast::bigint((integer as u128) & u128::from(bits - 1));
                            }
                        }
                    }
                    rhs
                }
                (IntRepr::Number, IntRepr::BigInt) => {
                    jsast::to_number(jsast::bigint_mask(false, 32, rhs))
                }
                _ => rhs,
            };
            match repr {
                IntRepr::BigInt => jsast::binary(JsBinOp::BitAnd, amount, jsast::bigint(bits - 1)),
                IntRepr::Number if bits == 32 => value::strip_32bit_wrap(amount),
                IntRepr::Number => jsast::binary(
                    JsBinOp::BitAnd,
                    value::strip_32bit_wrap(amount),
                    jsast::num((bits - 1) as f64),
                ),
            }
        };

        Ok(match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => mask(jsast::binary(JsBinOp::Add, lhs, rhs)),
            BinaryOp::Sub | BinaryOp::SubUnchecked => mask(jsast::binary(JsBinOp::Sub, lhs, rhs)),
            BinaryOp::Mul | BinaryOp::MulUnchecked => {
                let product = if repr == IntRepr::Number && bits == 32 {
                    jsast::imul(strip32(lhs), strip32(rhs))
                } else {
                    jsast::binary(JsBinOp::Mul, lhs, rhs)
                };
                mask(product)
            }
            BinaryOp::Div => {
                if repr == IntRepr::Number && !signed && bits <= 32 {
                    if let Some(c) = self.const_u32_expr(&rhs, bits) {
                        if c == 1 {
                            return Ok(lhs);
                        }
                        if c >= 2 && c.is_power_of_two() {
                            return Ok(jsast::binary(
                                JsBinOp::UShr,
                                strip32(lhs),
                                jsast::num(f64::from(c.trailing_zeros())),
                            ));
                        }
                        if bits == 8 && (3..=255).contains(&c) {
                            // Exact Granlund-Montgomery reciprocal for all x in 0..=255, c in 3..=255:
                            // m = ceil(65536 / c); (x * m) >>> 16 === floor(x / c) in pure Smi.
                            let m = 65_536u32.div_ceil(c);
                            return Ok(jsast::binary(
                                JsBinOp::UShr,
                                jsast::binary(JsBinOp::Mul, lhs, jsast::num(f64::from(m))),
                                jsast::num(16.0),
                            ));
                        }
                    }
                }
                mask(jsast::binary(JsBinOp::Div, lhs, rhs))
            }
            BinaryOp::Rem => {
                if repr == IntRepr::Number && !signed && bits <= 32 {
                    if let Some(c) = self.const_u32_expr(&rhs, bits) {
                        if c == 1 && !super::super::ast_util::expr_has_side_effect(&lhs) {
                            return Ok(jsast::num(0.0));
                        }
                        if c >= 2 && c.is_power_of_two() {
                            if let Some(align_rem) =
                                super::super::ptr::simplify_addr_align_mask(&lhs, c - 1)
                            {
                                return Ok(align_rem);
                            }
                            return Ok(jsast::binary(
                                JsBinOp::BitAnd,
                                strip32(lhs),
                                jsast::num(f64::from(c - 1)),
                            ));
                        }
                        if bits == 8 && (3..=255).contains(&c) && matches!(lhs, Expr::Ident(_)) {
                            let m = 65_536u32.div_ceil(c);
                            let q = jsast::binary(
                                JsBinOp::UShr,
                                jsast::binary(JsBinOp::Mul, lhs.clone(), jsast::num(f64::from(m))),
                                jsast::num(16.0),
                            );
                            return Ok(jsast::binary(
                                JsBinOp::Sub,
                                lhs,
                                jsast::binary(JsBinOp::Mul, q, jsast::num(f64::from(c))),
                            ));
                        }
                    }
                }
                mask(jsast::binary(JsBinOp::Rem, lhs, rhs))
            }
            BinaryOp::BitAnd => {
                if repr == IntRepr::Number && bits <= 32 {
                    if let Some(simplified) =
                        self.try_simplify_addr_bitand(&lhs, &rhs, bits, signed)
                    {
                        return Ok(simplified);
                    }
                }
                let expr = jsast::binary(JsBinOp::BitAnd, strip32(lhs), strip32(rhs));
                if self.opts.is_optimized() && repr == IntRepr::Number && !signed && bits < 32 {
                    expr
                } else {
                    mask(expr)
                }
            }
            BinaryOp::BitOr => {
                let expr = jsast::binary(JsBinOp::BitOr, strip32(lhs), strip32(rhs));
                if self.opts.is_optimized() && repr == IntRepr::Number && !signed && bits < 32 {
                    expr
                } else {
                    mask(expr)
                }
            }
            BinaryOp::BitXor => {
                let expr = jsast::binary(JsBinOp::BitXor, strip32(lhs), strip32(rhs));
                if self.opts.is_optimized() && repr == IntRepr::Number && !signed && bits < 32 {
                    expr
                } else {
                    mask(expr)
                }
            }
            BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                mask(jsast::binary(JsBinOp::Shl, strip32(lhs), shift_amount(rhs)))
            }
            BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                let js_op = if signed || repr == IntRepr::BigInt {
                    JsBinOp::Shr
                } else {
                    JsBinOp::UShr
                };
                let lhs = if repr == IntRepr::Number && bits == 32 {
                    value::strip_32bit_wrap(lhs)
                } else {
                    lhs
                };
                let shifted = jsast::binary(js_op, lhs, shift_amount(rhs));
                // Every unsigned BigInt value is already normalized to `[0, 2^bits)` and the
                // masked shift amount is non-negative, so `lhs >> k` remains in `[0, 2^bits)`
                // without an outer `BigInt.asUintN(bits, ...)`. Likewise, narrow unsigned `u8`/`u16`
                // logical right shifts and 32-bit `lhs >>> shift` proven in `[0, i32::MAX]` need
                // no outer mask.
                if (repr == IntRepr::Number && !signed && bits == 32 && norm.omits_shr_wrap())
                    || (self.opts.is_optimized() && repr == IntRepr::Number && !signed && bits < 32)
                    || (self.opts.is_optimized() && repr == IntRepr::BigInt && !signed)
                {
                    shifted
                } else {
                    mask(shifted)
                }
            }
            _ => {
                return Err(decline(
                    OpClass::Rvalue,
                    format!("`{op:?}` on an integer operand"),
                ))
            }
        })
    }

    /// Binary operators on pointer operands (`Offset`, equality, relational comparisons).
    fn pointer_binop(
        &mut self,
        op: BinaryOp,
        ty: TypeId,
        lhs: Expr,
        rhs: Expr,
        lhs_val: Option<ValueId>,
        rhs_val: Option<ValueId>,
    ) -> Res<Expr> {
        let pointee = value::pointee_of(self.table, ty).unwrap_or(ty);
        if op == BinaryOp::Offset {
            return Ok(self.ptr_add_val(pointee, lhs, lhs_val, rhs));
        }
        let lhs_op = super::super::ptr::PtrOperand::with_val(self, lhs, lhs_val);
        let rhs_op = super::super::ptr::PtrOperand::with_val(self, rhs, rhs_val);
        match op {
            BinaryOp::Eq => Ok(self.ptr_eq_operands(ty, lhs_op, rhs_op)),
            BinaryOp::Ne => Ok(jsast::not(self.ptr_eq_operands(ty, lhs_op, rhs_op))),
            BinaryOp::Lt => Ok(self.ptr_cmp_operands(ty, JsBinOp::Lt, lhs_op, rhs_op)),
            BinaryOp::Le => Ok(self.ptr_cmp_operands(ty, JsBinOp::Le, lhs_op, rhs_op)),
            BinaryOp::Gt => Ok(self.ptr_cmp_operands(ty, JsBinOp::Gt, lhs_op, rhs_op)),
            BinaryOp::Ge => Ok(self.ptr_cmp_operands(ty, JsBinOp::Ge, lhs_op, rhs_op)),
            _ => Err(decline(
                OpClass::Rvalue,
                format!("`{op:?}` on a pointer operand"),
            )),
        }
    }

    /// Simplifies `HostUtf16` unsigned length comparisons against `0` (`__rt.utf8_byte_len(s) == 0`,
    /// `!= 0`, `> 0`, `<= 0`, and symmetric `0 ==`, `0 !=`, `0 <`, `0 >=`) directly to
    /// `s.length === 0` / `s.length !== 0`, eliminating the UTF-8 byte-length scan on `PtrMetadata`
    /// / `StrLen` empty checks. Exact for every JS string because UTF-8 byte length is `0` iff
    /// UTF-16 length is `0`.
    fn try_simplify_utf8_byte_len_zero_cmp(
        &self,
        op: BinaryOp,
        ty: TypeId,
        lhs: &Expr,
        rhs: &Expr,
    ) -> Option<Expr> {
        if !self.is_host_utf16() || self.table.int_repr(ty) != IntRepr::Number {
            return None;
        }
        let Some((false, bits)) = self.table.int_info(ty) else {
            return None;
        };
        let is_zero = |expr: &Expr| -> bool { self.const_u32_expr(expr, bits) == Some(0) };
        let (len_expr, norm_op) = if is_zero(rhs) {
            (lhs, op)
        } else if is_zero(lhs) {
            let swapped = match op {
                BinaryOp::Eq => BinaryOp::Eq,
                BinaryOp::Ne => BinaryOp::Ne,
                BinaryOp::Lt => BinaryOp::Gt,
                BinaryOp::Le => BinaryOp::Ge,
                BinaryOp::Gt => BinaryOp::Lt,
                BinaryOp::Ge => BinaryOp::Le,
                _ => return None,
            };
            (rhs, swapped)
        } else {
            return None;
        };
        let js_cmp = match norm_op {
            BinaryOp::Eq | BinaryOp::Le => JsBinOp::StrictEq,
            BinaryOp::Ne | BinaryOp::Gt => JsBinOp::StrictNe,
            _ => return None,
        };
        let (pre, tail) = super::super::ptr::peel_seq_ref(len_expr);
        let unwrapped = match tail {
            Expr::Binary(JsBinOp::UShr | JsBinOp::BitOr, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) => {
                l.as_ref()
            }
            other => other,
        };
        let Expr::Call(callee, call_args) = unwrapped else {
            return None;
        };
        if super::super::match_shim_member(callee) != Some(ShimHelper::Utf8ByteLen) {
            return None;
        }
        let [jsast::ArgOrElem::Value(str_arg)] = call_args.as_slice() else {
            return None;
        };
        let cmp = jsast::binary(
            js_cmp,
            jsast::member(str_arg.clone(), "length"),
            jsast::num(0),
        );
        Some(if pre.is_empty() {
            cmp
        } else {
            super::super::ptr::sequenced_vec(pre.to_vec(), cmp)
        })
    }

    fn try_simplify_addr_bitand(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        bits: u32,
        signed: bool,
    ) -> Option<Expr> {
        let rhs_const = self.const_u32_expr(rhs, bits);
        if let Some(c) = rhs_const {
            if let Some(align_rem) = super::super::ptr::simplify_addr_align_mask(lhs, c) {
                return Some(align_rem);
            }
        }
        let lhs_const = self.const_u32_expr(lhs, bits);
        if let Some(c) = lhs_const {
            if let Some(align_rem) = super::super::ptr::simplify_addr_align_mask(rhs, c) {
                return Some(align_rem);
            }
        }
        if bits == 32 && rhs_const.is_none() && lhs_const.is_none() {
            if let Some(guarded) =
                super::super::ptr::simplify_addr_dynamic_align_mask(lhs, rhs, signed, &mut || {
                    self.alloc_temp()
                })
            {
                return Some(guarded);
            }
            if let Some(guarded) =
                super::super::ptr::simplify_addr_dynamic_align_mask(rhs, lhs, signed, &mut || {
                    self.alloc_temp()
                })
            {
                return Some(guarded);
            }
        }
        None
    }

    /// Resolves an exact unsigned `<= 32`-bit constant from an already-lowered RHS expression,
    /// checking both inline numeric literals and materialized single-constant JIR `OpKind::Const`
    /// locals in `self.plan.names`.
    fn const_u32_expr(&self, expr: &Expr, bits: u32) -> Option<u32> {
        let unwrapped = match expr {
            Expr::Binary(JsBinOp::UShr | JsBinOp::BitOr, l, r) if matches!(r.as_ref(), Expr::Num(n) if *n == 0.0) => {
                l.as_ref()
            }
            other => other,
        };
        let mask_bits = |v: u128| -> u32 {
            if bits < 32 {
                (v as u32) & ((1u32 << bits) - 1)
            } else {
                v as u32
            }
        };
        match unwrapped {
            Expr::Num(n)
                if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
            {
                Some(mask_bits(*n as u128))
            }
            Expr::Ident(name) => {
                if self.is_formal_param_name(name) {
                    return None;
                }
                let mut found: Option<u32> = None;
                for (&vid, mapped) in &self.plan.names {
                    if mapped != name {
                        continue;
                    }
                    let mut cur = vid;
                    let mut val = None;
                    for _ in 0..4 {
                        let def = self.def_of(cur)?;
                        match &def.kind {
                            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                                bits: raw,
                                ..
                            }) => {
                                val = Some(mask_bits(*raw));
                                break;
                            }
                            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                            _ => return None,
                        }
                    }
                    let c = val?;
                    if let Some(prev) = found {
                        if prev != c {
                            return None;
                        }
                    } else {
                        found = Some(c);
                    }
                }
                found
            }
            _ => None,
        }
    }

    /// `op v` (`rvalue.rs::codegen_unop`).
    pub fn unary(&self, op: UnaryOp, ty: TypeId, value: Expr, int32_only: bool) -> Res<Expr> {
        let table = self.table;
        let apply_mask = |expr: Expr| {
            if int32_only
                && table.int_repr(ty) == IntRepr::Number
                && table.int_info(ty) == Some((false, 32))
            {
                value::simplify_i32_wrap(expr)
            } else {
                mask_ty(table, ty, expr)
            }
        };
        Ok(match op {
            UnaryOp::Not => {
                if value::is_bool(table, ty) {
                    jsast::not(value)
                } else {
                    let inner = if table.int_repr(ty) == IntRepr::Number {
                        value::strip_32bit_wrap(value)
                    } else {
                        value
                    };
                    apply_mask(jsast::bit_not(inner))
                }
            }
            UnaryOp::Neg => {
                if value::float_bits(table, ty).is_some() {
                    jsast::neg(value)
                } else {
                    apply_mask(jsast::neg(value))
                }
            }
            UnaryOp::PtrMetadata => self.ptr_metadata(ty, value)?,
        })
    }

    /// Returns the proven modular-integer TypedArray store width (`8`, `16`, or `32`) for `ptr`,
    /// or `None` when `ptr` is not proven to target an integer TypedArray element.
    #[inline]
    pub(in super::super) fn modular_ta_write_bits(&self, ptr: ValueId) -> Option<u8> {
        let bits = self
            .env
            .local_u32_ta
            .ta_write_bits
            .get(ptr)
            .copied()
            .unwrap_or(0);
        matches!(bits, 8 | 16 | 32).then_some(bits)
    }

    /// Lowers `v` for a store into a proven modular-integer TypedArray of width `store_bits`
    /// (`8`, `16`, or `32`), omitting redundant outer truncation/sign-extension masks that the
    /// TypedArray element setter performs natively under `ToUintN`/`ToIntN`.
    ///
    /// Fails closed on `BigInt`, `FloatToInt`, non-modular widths, and unoptimized mode.
    pub(in super::super) fn expr_for_modular_ta_store(
        &mut self,
        v: ValueId,
        store_bits: u8,
    ) -> Res<Expr> {
        if !self.opts.is_optimized() || !matches!(store_bits, 8 | 16 | 32) {
            return self.expr_of(v);
        }
        let v_ty = self.ty_of(v)?;
        if self.table.int_repr(v_ty) != IntRepr::Number
            || !self
                .table
                .int_info(v_ty)
                .is_some_and(|(_, b)| b == u32::from(store_bits))
        {
            return self.expr_of(v);
        }
        self.expr_for_modular_ta_store_depth(v, store_bits, 0)
    }

    fn expr_for_modular_ta_store_depth(
        &mut self,
        v: ValueId,
        store_bits: u8,
        depth: u8,
    ) -> Res<Expr> {
        let fallback = |cx: &mut Self, val: ValueId| -> Res<Expr> {
            let ty = cx.ty_of(val)?;
            if store_bits == 32
                || (cx.table.int_repr(ty) == IntRepr::Number
                    && cx.table.int_info(ty).is_some_and(|(_, b)| b == 32))
            {
                cx.bit32_of(val)
            } else {
                cx.expr_of(val)
            }
        };
        if self.state.get_expr(v).is_some() || !self.is_inline(v) || depth >= 2 {
            return fallback(self, v);
        }
        let def_kind = self.def_of(v).map(|op| op.kind.clone());
        match def_kind {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => {
                let src_ty = self.ty_of(src)?;
                if self.table.int_repr(src_ty) == IntRepr::Number
                    && self
                        .table
                        .int_info(src_ty)
                        .is_some_and(|(_, b)| b >= u32::from(store_bits) && b <= 32)
                {
                    return self.expr_for_modular_ta_store_depth(src, store_bits, depth + 1);
                }
            }
            Some(OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                to,
            }) => {
                if self.table.int_repr(from) == IntRepr::Number
                    && self.table.int_repr(to) == IntRepr::Number
                {
                    if let (Some((_, from_bits)), Some((_, to_bits))) =
                        (self.table.int_info(from), self.table.int_info(to))
                    {
                        if to_bits == u32::from(store_bits) && from_bits <= 32 {
                            // When `from_bits >= store_bits`, `2^store_bits | 2^from_bits`, so
                            // `src` can be lowered recursively without outer truncation/sign-ext.
                            // When `from_bits < store_bits`, `src`'s own narrow width must stay
                            // canonical (e.g. `(x as u8) as u16` keeps `& 255` on `u8`).
                            if from_bits >= u32::from(store_bits) {
                                return self.expr_for_modular_ta_store_depth(
                                    src,
                                    store_bits,
                                    depth + 1,
                                );
                            }
                            return self.expr_of(src);
                        }
                    }
                }
            }
            Some(OpKind::Binary { op, l, r, ty }) => {
                let js_op = match op {
                    BinaryOp::BitAnd => Some(JsBinOp::BitAnd),
                    BinaryOp::BitOr => Some(JsBinOp::BitOr),
                    BinaryOp::BitXor => Some(JsBinOp::BitXor),
                    BinaryOp::Add | BinaryOp::AddUnchecked => Some(JsBinOp::Add),
                    BinaryOp::Sub | BinaryOp::SubUnchecked => Some(JsBinOp::Sub),
                    _ => None,
                };
                if let Some(js_op) = js_op {
                    if self.table.int_repr(ty) == IntRepr::Number
                        && self
                            .table
                            .int_info(ty)
                            .is_some_and(|(_, b)| b >= u32::from(store_bits) && b <= 32)
                    {
                        let lhs = self.expr_for_modular_ta_store_depth(l, store_bits, depth + 1)?;
                        let rhs = self.expr_for_modular_ta_store_depth(r, store_bits, depth + 1)?;
                        return Ok(jsast::binary(js_op, lhs, rhs));
                    }
                }
            }
            _ => {}
        }
        if store_bits == 32 {
            self.bit32_of(v)
        } else {
            let v_ty = self.ty_of(v)?;
            if self.table.int_info(v_ty).is_some_and(|(_, b)| b == 32) {
                self.bit32_of(v)
            } else {
                self.expr_of(v)
            }
        }
    }
}

/// Rounds to `f32` precision if `ty` is `f32`.
pub(super) fn float_round(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    value: Expr,
) -> Expr {
    match value::float_bits(table, ty) {
        Some(32) => jsast::fround(value),
        _ => value,
    }
}

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
        ItemId, Signature, UnaryOp,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeId,
        TypeKind,
    };

    const O: OriginId = OriginId(0);

    fn build_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::new();
        let t_str = TypeId(1);
        let t_ref_str = TypeId(2);
        let t_u32 = TypeId(3);
        let t_i32 = TypeId(4);
        let t_bool = TypeId(5);

        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        let mut ref_js = JsFacts::plain(t_ref_str);
        ref_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_js,
        });
        let mut u32_js = JsFacts::plain(t_u32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        let mut i32_js = JsFacts::plain(t_i32);
        i32_js.shape = JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: t_i32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: i32_js,
        });
        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_bool),
        });
        (interns, t_ref_str, t_u32, t_i32, t_bool, t_str)
    }

    fn lower_cmp(
        fn_name: &str,
        op: BinaryOp,
        zero_on_lhs: bool,
        rhs_bits: u128,
        signed_cmp: bool,
        str_repr: crate::lower::StrWireRepr,
    ) -> String {
        let (interns, t_ref_str, t_u32, t_i32, t_bool, _) = build_interns();
        let cmp_ty = if signed_cmp { t_i32 } else { t_u32 };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![t_ref_str],
            result: t_bool,
        };
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(item_id, sig.clone());
        let e = FuncBuilder::ENTRY;
        let s = b.param(t_ref_str, O);
        let raw_len = b.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ty: t_ref_str,
            },
            t_u32,
            O,
        );
        let len_v = if signed_cmp {
            b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: raw_len,
                    from: t_u32,
                    to: t_i32,
                },
                t_i32,
                O,
            )
        } else {
            raw_len
        };
        let c = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: rhs_bits,
                width: IntWidth::W32,
            }),
            cmp_ty,
            O,
        );
        let (l, r) = if zero_on_lhs { (c, len_v) } else { (len_v, c) };
        let res = b.op(
            e,
            OpKind::Binary {
                op,
                l,
                r,
                ty: cmp_ty,
            },
            t_bool,
            O,
        );
        b.terminate(e, RTerm::Return(Some(res)));
        let func = b.finish();

        let js_name = JsName::new(fn_name.to_owned());
        let summary = ItemSummary::synthetic_available(JsName::from(fn_name), Some(item_id));
        let dummy_body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let origins = OriginTable::empty(StrId(0));
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = crate::analysis::heap::HeapPlan::default();
        let items = crate::lower::js::host::ItemIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &js_name,
            body: crate::item::BodyRef::Decoded(&dummy_body),
            origins: Some(&origins),
            interns: &interns,
            table: &interns.types,
            summary: &summary,
            opts: &opts,
            str_repr,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("func verifies")
            .into_abi_rewritten_unchanged();
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
        jsast::stmt_to_string(&lowered.decl)
    }

    #[test]
    fn host_utf16_ptr_metadata_zero_cmp_uses_length_and_skips_utf8_byte_len() {
        let host = crate::lower::StrWireRepr::HostUtf16;
        let cases = [
            ("eq0", BinaryOp::Eq, false, "==="),
            ("ne0", BinaryOp::Ne, false, "!=="),
            ("gt0", BinaryOp::Gt, false, "!=="),
            ("le0", BinaryOp::Le, false, "==="),
            ("z_eq", BinaryOp::Eq, true, "==="),
            ("z_ne", BinaryOp::Ne, true, "!=="),
            ("z_lt", BinaryOp::Lt, true, "!=="),
            ("z_ge", BinaryOp::Ge, true, "==="),
        ];
        let mut decls = String::new();
        for (name, op, zero_on_lhs, expected_op) in cases {
            let js = lower_cmp(name, op, zero_on_lhs, 0, false, host);
            assert!(
                !js.contains("utf8_byte_len"),
                "{name} must not call utf8_byte_len:\n{js}"
            );
            assert!(
                js.contains(&format!(".length {expected_op} 0")),
                "{name} must lower to .length {expected_op} 0:\n{js}"
            );
            decls.push_str(&js);
            decls.push('\n');
        }

        // Negative 1: non-zero comparison (`== 1`) MUST still use `__rt.utf8_byte_len`.
        let eq1 = lower_cmp("eq1", BinaryOp::Eq, false, 1, false, host);
        assert!(
            eq1.contains("utf8_byte_len"),
            "non-zero comparison must keep utf8_byte_len:\n{eq1}"
        );

        // Negative 2: signed `i32` comparison MUST NOT apply unsigned zero-comparison rewrite.
        let signed_le = lower_cmp("signed_le", BinaryOp::Le, false, 0, true, host);
        assert!(
            signed_le.contains("utf8_byte_len"),
            "signed i32 <= 0 comparison must keep utf8_byte_len:\n{signed_le}"
        );

        // Execute all 8 rewritten functions in Node on empty, ASCII, and multi-byte UTF-16 strings.
        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
{decls}
for (const [s, isEmpty] of [['', true], ['a', false], ['🚀🦀', false]]) {{
  assert.equal(eq0(s), isEmpty);
  assert.equal(le0(s), isEmpty);
  assert.equal(z_eq(s), isEmpty);
  assert.equal(z_ge(s), isEmpty);
  assert.equal(ne0(s), !isEmpty);
  assert.equal(gt0(s), !isEmpty);
  assert.equal(z_ne(s), !isEmpty);
  assert.equal(z_lt(s), !isEmpty);
}}
"#
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}
