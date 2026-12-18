//! Integer, `i64`/`u64` pair, bit-manipulation, and floating-point intrinsic lowerings.

use crate::jir::decline::OpClass;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::semantic::BinaryOp;
use mires_object::jir::types::{IntRepr, TypeId};
use mires_runtime::rt_helper::ShimHelper;

use super::super::{decline, i128_limbs, i64_pair, shim_call, value, Res};
use super::{Intrinsic, Outcome};

/// Lowers sysroot `__mires_math_*` `extern "C"` calls directly to ES6 `Math.<method>(...)`
/// without going through `__rt.*` shims.
pub(in super::super) fn try_lower_math_runtime_call(name: &str, args: &[Expr]) -> Option<Expr> {
    let (method, arity) = match name {
        "__mires_math_tan" => ("tan", 1),
        "__mires_math_atan" => ("atan", 1),
        "__mires_math_atan2" => ("atan2", 2),
        "__mires_math_asin" => ("asin", 1),
        "__mires_math_acos" => ("acos", 1),
        "__mires_math_sinh" => ("sinh", 1),
        "__mires_math_cosh" => ("cosh", 1),
        "__mires_math_tanh" => ("tanh", 1),
        "__mires_math_asinh" => ("asinh", 1),
        "__mires_math_acosh" => ("acosh", 1),
        "__mires_math_atanh" => ("atanh", 1),
        "__mires_math_cbrt" => ("cbrt", 1),
        "__mires_math_expm1" => ("expm1", 1),
        "__mires_math_log1p" => ("log1p", 1),
        "__mires_math_hypot" => ("hypot", 2),
        _ => return None,
    };
    if args.len() != arity {
        return None;
    }
    Some(jsast::call(
        jsast::member(jsast::id("Math"), method),
        args.to_vec(),
    ))
}

impl Intrinsic<'_, '_> {
    // -----------------------------------------------------------------------------------------
    // Integers
    // -----------------------------------------------------------------------------------------

    pub(super) fn integer(&mut self, name: &str) -> Res<Option<Outcome>> {
        if name == "carrying_mul_add" {
            return self.carrying_mul_add_i64();
        }
        let bit_op = matches!(
            name,
            "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "bswap" | "bitreverse"
        );
        let arithmetic = matches!(
            name,
            "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
                | "unchecked_add"
                | "unchecked_sub"
                | "unchecked_mul"
                | "unchecked_div"
                | "unchecked_rem"
                | "unchecked_shl"
                | "unchecked_shr"
                | "exact_div"
                | "disjoint_bitor"
                | "saturating_add"
                | "saturating_sub"
                | "integer_min"
                | "integer_max"
                | "add_with_overflow"
                | "sub_with_overflow"
                | "mul_with_overflow"
                | "rotate_left"
                | "rotate_right"
        );
        if !bit_op && !arithmetic && name != "three_way_compare" {
            return Ok(None);
        }
        let table = self.cx.table;
        let operand_ty = self.arg_ty(0)?;
        if i64_pair::is_i64(table, operand_ty) {
            return self.integer_i64_pair(name, operand_ty).map(Some);
        }
        if i128_limbs::is_i128(table, operand_ty)
            && i128_limbs::i128_limbs_enabled(self.cx.opts)
            && (self.result.is_some_and(|r| self.cx.is_i128_limbs_value(r))
                || self.args.iter().any(|&a| self.cx.is_i128_limbs_value(a)))
        {
            if let Some(outcome) = self.integer_i128_limbs(name, operand_ty)? {
                return Ok(Some(outcome));
            }
        }
        if name == "three_way_compare" {
            return self.three_way_compare(operand_ty).map(Some);
        }
        // `disjoint_bitor` is defined on `bool` too, and there it is the ordinary `||`.
        if name == "disjoint_bitor" && value::is_bool(table, operand_ty) {
            return Ok(Some(Outcome::Value(jsast::binary(
                BinOp::Or,
                self.arg(0)?,
                self.arg(1)?,
            ))));
        }
        let Some((signed, bits)) = table.int_info(operand_ty) else {
            return Ok(Some(self.unsupported(format!(
                "`{name}` on a non-integer is not supported by mires"
            ))));
        };
        let int = Int {
            repr: table.int_repr(operand_ty),
            signed,
            bits,
        };
        Ok(Some(if bit_op {
            self.bit_op(name, int)?
        } else {
            self.arithmetic(name, int)?
        }))
    }

    fn pair_arg(&mut self, index: usize) -> Res<(Expr, Expr)> {
        let arg = *self.args.get(index).ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                format!("intrinsic expected argument {index}"),
            )
        })?;
        self.cx.pair_of(arg)
    }

    fn shift_amount_i64_pair(&mut self, index: usize) -> Res<Expr> {
        let arg = *self.args.get(index).ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                format!("intrinsic expected argument {index}"),
            )
        })?;
        let ty = self.cx.ty_of(arg)?;
        if let Some(k) = self.cx.const_scalar_i32(arg) {
            return Ok(jsast::num(f64::from(k)));
        }
        if self.cx.is_i64_ty(ty) {
            return Ok(self.cx.pair_of(arg)?.0);
        }
        if self.cx.is_i128_limbs_value(arg) {
            return self.cx.i128_shift_amount_expr(&mut self.prelude, arg);
        }
        let expr = self.arg(index)?;
        if self.cx.table.int_repr(ty) == IntRepr::BigInt {
            Ok(jsast::to_number(jsast::bigint_mask(false, 32, expr)))
        } else {
            Ok(expr)
        }
    }

    fn integer_i64_pair(&mut self, name: &str, operand_ty: TypeId) -> Res<Outcome> {
        let signed = i64_pair::i64_signedness(self.cx.table, operand_ty).unwrap_or(false);
        let a = self.pair_arg(0)?;
        Ok(match name {
            "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" => Outcome::Value(
                i64_pair::bit_count_intrinsic(self.cx, &mut self.prelude, name, a),
            ),
            "bswap" | "bitreverse" => Outcome::Pair(i64_pair::bit_permute_pair(
                self.cx,
                &mut self.prelude,
                name,
                a,
            )),
            "three_way_compare" => {
                let table = self.cx.table;
                let interns = self.cx.interns;
                let ordering_ty = self.ret_ty()?;
                let variants = value::enum_variants(table, ordering_ty);
                let variant = |wanted: &str| -> Option<Expr> {
                    let index = variants
                        .iter()
                        .position(|variant| value::variant_name(interns, variant) == wanted)?;
                    value::enum_value(table, interns, ordering_ty, index as u32, Vec::new())
                };
                let (Some(less), Some(equal), Some(greater)) =
                    (variant("Less"), variant("Equal"), variant("Greater"))
                else {
                    return Ok(self.unsupported(
                        "`three_way_compare` did not return an `Ordering`".to_owned(),
                    ));
                };
                let b = self.pair_arg(1)?;
                Outcome::Value(i64_pair::three_way_ordering(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    a,
                    b,
                    [less, equal, greater],
                ))
            }
            "wrapping_add" | "unchecked_add" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::add_pair(self.cx, &mut self.prelude, a, b))
            }
            "wrapping_sub" | "unchecked_sub" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::sub_pair(self.cx, &mut self.prelude, a, b))
            }
            "wrapping_mul" | "unchecked_mul" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::mul_pair_values(
                    self.cx,
                    &mut self.prelude,
                    self.args[0],
                    self.args[1],
                    a,
                    b,
                ))
            }
            "unchecked_div" | "exact_div" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::div_rem_pair(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    false,
                    a,
                    b,
                ))
            }
            "unchecked_rem" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::div_rem_pair(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    true,
                    a,
                    b,
                ))
            }
            "disjoint_bitor" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::bitwise_pair(BinOp::BitOr, a, b))
            }
            "unchecked_shl" => {
                let amt = self.shift_amount_i64_pair(1)?;
                Outcome::Pair(i64_pair::shl_pair(self.cx, &mut self.prelude, a, amt))
            }
            "unchecked_shr" => {
                let amt = self.shift_amount_i64_pair(1)?;
                Outcome::Pair(i64_pair::shr_pair(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    a,
                    amt,
                ))
            }
            "rotate_left" | "rotate_right" => {
                let amt = self.shift_amount_i64_pair(1)?;
                Outcome::Pair(i64_pair::rotate_pair(
                    self.cx,
                    &mut self.prelude,
                    name == "rotate_left",
                    a,
                    amt,
                ))
            }
            "saturating_add" | "saturating_sub" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::saturating_pair(
                    self.cx,
                    &mut self.prelude,
                    name == "saturating_add",
                    signed,
                    a,
                    b,
                ))
            }
            "integer_min" | "integer_max" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(i64_pair::min_max_pair(
                    self.cx,
                    &mut self.prelude,
                    name == "integer_max",
                    signed,
                    a,
                    b,
                ))
            }
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                let b = self.pair_arg(1)?;
                let bin_op = match name {
                    "add_with_overflow" => BinaryOp::AddWithOverflow,
                    "sub_with_overflow" => BinaryOp::SubWithOverflow,
                    _ => BinaryOp::MulWithOverflow,
                };
                let (lo, hi, ovf) =
                    i64_pair::with_overflow_pair(self.cx, &mut self.prelude, bin_op, signed, a, b);
                let lo = i64_pair::materialize(self.cx, &mut self.prelude, lo);
                let hi = i64_pair::materialize(self.cx, &mut self.prelude, hi);
                Outcome::Value(jsast::array(vec![
                    i64_pair::pack_bigint(signed, lo, hi),
                    ovf,
                ]))
            }
            _ => self.unsupported(format!("`{name}` is not supported by mires")),
        })
    }

    fn limbs_arg(&mut self, index: usize) -> Res<[Expr; 4]> {
        let arg = *self.args.get(index).ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                format!("intrinsic expected argument {index}"),
            )
        })?;
        self.cx.limbs_of_stmts(&mut self.prelude, arg)
    }

    /// Lowers `core::intrinsics::carrying_mul_add<T, U>(a, b, addend, carry) -> (U, T)` for
    /// `u64`/`i64` in pure `Int32` 4-limb arithmetic, avoiding 128-bit `BigInt` intermediates.
    fn carrying_mul_add_i64(&mut self) -> Res<Option<Outcome>> {
        if self.args.len() != 4 || !i128_limbs::i128_limbs_enabled(self.cx.opts) {
            return Ok(None);
        }
        let operand_ty = self.arg_ty(0)?;
        let Some(signed) = i64_pair::i64_signedness(self.cx.table, operand_ty) else {
            return Ok(None);
        };
        let Some(ret_ty) = self.result_ty else {
            return Ok(None);
        };
        // Fail closed if the return tuple uses a non-default flattened representation.
        if self.cx.pod_flat_layout(ret_ty).is_some()
            || !matches!(
                value::kind(self.cx.table, self.cx.table.peeled(ret_ty)),
                Some(mires_object::jir::types::TypeKind::Tuple(elems)) if elems.len() == 2
            )
        {
            return Ok(None);
        }
        let widen = |cx: &mut super::super::JsCx<'_>,
                     stmts: &mut Vec<mires_jsast::jsast::Stmt>,
                     pair: (Expr, Expr)| {
            let typed = i64_pair::I64PairExpr::from_pair(pair);
            if signed {
                i128_limbs::I128LimbsExpr::from_i64_pair_sext(cx, stmts, typed).into_array()
            } else {
                i128_limbs::I128LimbsExpr::from_i64_pair_zext(typed).into_array()
            }
        };
        let a_pair = self.pair_arg(0)?;
        let b_pair = self.pair_arg(1)?;
        let add_pair = self.pair_arg(2)?;
        let carry_pair = self.pair_arg(3)?;
        let a = widen(self.cx, &mut self.prelude, a_pair);
        let b = widen(self.cx, &mut self.prelude, b_pair);
        let addend = widen(self.cx, &mut self.prelude, add_pair);
        let carry = widen(self.cx, &mut self.prelude, carry_pair);
        let prod = i128_limbs::mul_limbs(self.cx, &mut self.prelude, a, b);
        let sum1 = i128_limbs::add_limbs(self.cx, &mut self.prelude, prod, addend);
        let [r0, r1, r2, r3] = i128_limbs::add_limbs(self.cx, &mut self.prelude, sum1, carry);
        // `carrying_mul_add<T, U>` always returns `(low: unsigned U, high: T)`.
        Ok(Some(Outcome::Value(jsast::array(vec![
            i64_pair::pack_bigint(false, r0, r1),
            i64_pair::pack_bigint(signed, r2, r3),
        ]))))
    }

    fn integer_i128_limbs(&mut self, name: &str, operand_ty: TypeId) -> Res<Option<Outcome>> {
        let signed = i128_limbs::i128_signedness(self.cx.table, operand_ty).unwrap_or(false);
        let outcome = match name {
            "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" => {
                let a = self.limbs_arg(0)?;
                Outcome::Value(i128_limbs::bit_count_intrinsic_limbs(
                    self.cx,
                    &mut self.prelude,
                    name,
                    a,
                ))
            }
            "bswap" | "bitreverse" => {
                let a = self.limbs_arg(0)?;
                Outcome::Limbs(i128_limbs::bit_permute_limbs(
                    self.cx,
                    &mut self.prelude,
                    name,
                    a,
                ))
            }
            "three_way_compare" => {
                let ordering_ty = self.ret_ty()?;
                let Some(outcomes) = self.cx.ordering_variant_exprs(ordering_ty) else {
                    return Ok(None);
                };
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Value(i128_limbs::three_way_ordering_limbs(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    a,
                    b,
                    outcomes,
                ))
            }
            "wrapping_add" | "unchecked_add" => {
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Limbs(i128_limbs::add_limbs(self.cx, &mut self.prelude, a, b))
            }
            "wrapping_sub" | "unchecked_sub" => {
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Limbs(i128_limbs::sub_limbs(self.cx, &mut self.prelude, a, b))
            }
            "wrapping_mul" | "unchecked_mul" => {
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Limbs(i128_limbs::mul_limbs_values(
                    self.cx,
                    &mut self.prelude,
                    self.args[0],
                    self.args[1],
                    a,
                    b,
                ))
            }
            "disjoint_bitor" => {
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Limbs(i128_limbs::bitwise_limbs(BinOp::BitOr, a, b))
            }
            "unchecked_shl" => {
                let a = self.limbs_arg(0)?;
                let shift = self
                    .cx
                    .i128_shift_amount_expr(&mut self.prelude, self.args[1])?;
                Outcome::Limbs(i128_limbs::shl_limbs(self.cx, &mut self.prelude, a, shift))
            }
            "unchecked_shr" => {
                let a = self.limbs_arg(0)?;
                let shift = self
                    .cx
                    .i128_shift_amount_expr(&mut self.prelude, self.args[1])?;
                Outcome::Limbs(i128_limbs::shr_limbs(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    a,
                    shift,
                ))
            }
            "rotate_left" | "rotate_right" => {
                let a = self.limbs_arg(0)?;
                let shift = self
                    .cx
                    .i128_shift_amount_expr(&mut self.prelude, self.args[1])?;
                Outcome::Limbs(i128_limbs::rotate_limbs(
                    self.cx,
                    &mut self.prelude,
                    name == "rotate_left",
                    a,
                    shift,
                ))
            }
            "saturating_add" | "saturating_sub" => {
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Limbs(i128_limbs::saturating_limbs(
                    self.cx,
                    &mut self.prelude,
                    name == "saturating_add",
                    signed,
                    a,
                    b,
                ))
            }
            "integer_min" | "integer_max" => {
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                Outcome::Limbs(i128_limbs::min_max_limbs(
                    self.cx,
                    &mut self.prelude,
                    name == "integer_max",
                    signed,
                    a,
                    b,
                ))
            }
            "add_with_overflow" | "sub_with_overflow" => {
                if self
                    .result_ty
                    .is_some_and(|ty| self.cx.pod_flat_layout(ty).is_some())
                {
                    return Ok(None);
                }
                let a = self.limbs_arg(0)?;
                let b = self.limbs_arg(1)?;
                let bin_op = if name == "add_with_overflow" {
                    BinaryOp::AddWithOverflow
                } else {
                    BinaryOp::SubWithOverflow
                };
                let (res, ovf) = i128_limbs::with_overflow_limbs(
                    self.cx,
                    &mut self.prelude,
                    bin_op,
                    signed,
                    a,
                    b,
                );
                let res = i128_limbs::materialize_limbs(self.cx, &mut self.prelude, res);
                Outcome::Value(jsast::array(vec![
                    i128_limbs::pack_bigint(signed, res),
                    ovf,
                ]))
            }
            _ => return Ok(None),
        };
        Ok(Some(outcome))
    }

    fn arithmetic(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let lhs = self.arg(0)?;
        let rhs = self.arg(1)?;
        let i32_wrap = (self.int32_only || self.smi_i31)
            && int.repr == IntRepr::Number
            && !int.signed
            && int.bits == 32;
        let truncate = |value: Expr| {
            if i32_wrap {
                value::simplify_i32_wrap(value)
            } else {
                value::mask(int.repr, int.signed, int.bits, value)
            }
        };
        let strip32 = |e: Expr| {
            if int.repr == IntRepr::Number && int.bits == 32 {
                value::strip_32bit_wrap(e)
            } else {
                e
            }
        };
        Ok(match name {
            "wrapping_add" | "unchecked_add" => {
                Outcome::Value(truncate(jsast::binary(BinOp::Add, lhs, rhs)))
            }
            "wrapping_sub" | "unchecked_sub" => {
                Outcome::Value(truncate(jsast::binary(BinOp::Sub, lhs, rhs)))
            }
            "wrapping_mul" | "unchecked_mul" => {
                Outcome::Value(truncate(int.multiply(strip32(lhs), strip32(rhs))))
            }
            "unchecked_div" | "exact_div" => {
                Outcome::Value(truncate(jsast::binary(BinOp::Div, lhs, rhs)))
            }
            "unchecked_rem" => Outcome::Value(truncate(jsast::binary(BinOp::Rem, lhs, rhs))),
            "disjoint_bitor" => Outcome::Value(truncate(jsast::binary(
                BinOp::BitOr,
                strip32(lhs),
                strip32(rhs),
            ))),
            "unchecked_shl" => {
                let amount = self.shift_amount(int, rhs)?;
                Outcome::Value(truncate(jsast::binary(
                    BinOp::Shl,
                    strip32(lhs),
                    strip32(amount),
                )))
            }
            "unchecked_shr" => {
                let amount = self.shift_amount(int, rhs)?;
                let shifted = int.shift_right(strip32(lhs), strip32(amount));
                if int.repr == IntRepr::Number && !int.signed && int.bits == 32 && self.smi_i31 {
                    Outcome::Value(shifted)
                } else {
                    Outcome::Value(truncate(shifted))
                }
            }
            "saturating_add" | "saturating_sub" => {
                self.saturating(name == "saturating_add", int)?
            }
            "integer_min" | "integer_max" => {
                let lhs = if matches!(lhs, Expr::Ident(_) | Expr::Num(_) | Expr::BigInt(_)) {
                    lhs
                } else {
                    self.temp(lhs)
                };
                let rhs = if matches!(rhs, Expr::Ident(_) | Expr::Num(_) | Expr::BigInt(_)) {
                    rhs
                } else {
                    self.temp(rhs)
                };
                let lt = jsast::binary(BinOp::Lt, lhs.clone(), rhs.clone());
                Outcome::Value(if name == "integer_min" {
                    jsast::cond(lt, lhs, rhs)
                } else {
                    jsast::cond(lt, rhs, lhs)
                })
            }
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                self.with_overflow(name, int)?
            }
            "rotate_left" | "rotate_right" => self.rotate(name == "rotate_left", int)?,
            _ => self.unsupported(format!("`{name}` is not supported by mires")),
        })
    }

    /// `saturating_add` / `saturating_sub`: the exact result, clamped to the type's range.
    fn saturating(&mut self, add: bool, int: Int) -> Res<Outcome> {
        let op = if add { BinOp::Add } else { BinOp::Sub };
        let (a0, a1) = (self.arg(0)?, self.arg(1)?);
        let sum = self.temp(jsast::binary(op, a0, a1));
        let (min, max) = int.range();
        Ok(Outcome::Value(jsast::cond(
            jsast::binary(BinOp::Gt, sum.clone(), max.clone()),
            max,
            jsast::cond(jsast::binary(BinOp::Lt, sum.clone(), min.clone()), min, sum),
        )))
    }

    /// `add_with_overflow` and its siblings: the wrapped result paired with whether it wrapped.
    ///
    /// A 32 bit product is not exact in a double, so its wrapped half is `Math.imul` over the
    /// (captured) operands; the flag still compares against the rounded product, which lands
    /// outside the type's range exactly when the true product does.
    fn with_overflow(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let lhs = self.arg(0)?;
        let rhs = self.arg(1)?;
        let product = name == "mul_with_overflow";
        let op = match name {
            "add_with_overflow" => BinOp::Add,
            "sub_with_overflow" => BinOp::Sub,
            _ => BinOp::Mul,
        };
        let exact = self.temp(jsast::binary(op, lhs.clone(), rhs.clone()));
        let wrapping = if product && int.repr == IntRepr::Number && int.bits == 32 {
            int.multiply(lhs, rhs)
        } else {
            exact.clone()
        };
        let wrapped = self.temp(value::mask(int.repr, int.signed, int.bits, wrapping));
        Ok(Outcome::Value(jsast::array(vec![
            wrapped.clone(),
            jsast::binary(BinOp::StrictNe, wrapped, exact),
        ])))
    }

    /// `rotate_left` / `rotate_right`, as the pair of shifts JavaScript spells directly.
    ///
    /// A constant amount of a BigInt rotate is reduced here when the declaration hoists its BigInt
    /// constants: `amount & (bits - 1)` is then a number literal, which needs no temporary and
    /// widens to a BigInt constant (`JsCx::to_bigint`) rather than a `BigInt(..)` call per use.
    fn rotate(&mut self, left: bool, int: Int) -> Res<Outcome> {
        let int32_only = (self.int32_only || self.smi_i31)
            && int.repr == IntRepr::Number
            && !int.signed
            && int.bits == 32;
        if int.repr == IntRepr::Number && int.bits == 32 {
            let raw = value::strip_32bit_wrap(self.arg(0)?);
            let value = if matches!(raw, Expr::Ident(_) | Expr::Num(_)) {
                raw
            } else {
                self.temp(raw)
            };
            let expr = if let Some(shift) = self.constant_u32(1) {
                let k = shift & 31;
                if k == 0 {
                    value
                } else {
                    let (up, down) = if left { (k, 32 - k) } else { (32 - k, k) };
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Shl, value.clone(), jsast::num(up)),
                        jsast::binary(BinOp::UShr, value, jsast::num(down)),
                    )
                }
            } else {
                let shift_arg = value::strip_32bit_wrap(self.arg(1)?);
                let amount = self.temp(jsast::binary(BinOp::BitAnd, shift_arg, jsast::num(31.0)));
                let (up, down) = if left {
                    (
                        amount.clone(),
                        jsast::binary(BinOp::Sub, jsast::num(32.0), amount),
                    )
                } else {
                    (
                        jsast::binary(BinOp::Sub, jsast::num(32.0), amount.clone()),
                        amount,
                    )
                };
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Shl, value.clone(), up),
                    jsast::binary(BinOp::UShr, value, down),
                )
            };
            return Ok(Outcome::Value(if int32_only {
                value::simplify_i32_wrap(expr)
            } else {
                value::mask(int.repr, int.signed, int.bits, expr)
            }));
        }
        let arg0 = self.arg(0)?;
        let value = self.temp(int.zero_extend(arg0));
        let constant = match int.repr {
            IntRepr::BigInt if self.cx.hoists_bigints() => self.constant_u32(1),
            _ => None,
        };
        let amount = match constant {
            Some(shift) => jsast::num(shift & (int.bits - 1)),
            None => {
                let arg1 = self.arg(1)?;
                self.temp(jsast::binary(
                    BinOp::BitAnd,
                    arg1,
                    jsast::num((int.bits - 1) as f64),
                ))
            }
        };
        let amount = match int.repr {
            IntRepr::BigInt => self.cx.to_bigint(amount),
            IntRepr::Number => amount,
        };
        let width = int.literal(i128::from(int.bits));
        let (up, down) = if left {
            (amount.clone(), jsast::binary(BinOp::Sub, width, amount))
        } else {
            (jsast::binary(BinOp::Sub, width, amount.clone()), amount)
        };
        Ok(Outcome::Value(value::mask(
            int.repr,
            int.signed,
            int.bits,
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Shl, value.clone(), up),
                int.unsigned().shift_right(value, down),
            ),
        )))
    }

    /// `three_way_compare`, whose result is a `core::cmp::Ordering`.
    fn three_way_compare(&mut self, operand_ty: TypeId) -> Res<Outcome> {
        let table = self.cx.table;
        let interns = self.cx.interns;
        let ordering_ty = self.ret_ty()?;
        let variants = value::enum_variants(table, ordering_ty);
        let variant = |wanted: &str| -> Option<Expr> {
            let index = variants
                .iter()
                .position(|variant| value::variant_name(interns, variant) == wanted)?;
            value::enum_value(table, interns, ordering_ty, index as u32, Vec::new())
        };
        let (Some(less), Some(equal), Some(greater)) =
            (variant("Less"), variant("Equal"), variant("Greater"))
        else {
            return Ok(
                self.unsupported("`three_way_compare` did not return an `Ordering`".to_owned())
            );
        };
        if table.int_info(operand_ty).is_none()
            && !value::is_bool(table, operand_ty)
            && !value::is_char(table, operand_ty)
        {
            return Ok(self.unsupported(
                "`three_way_compare` on this type is not supported by mires".to_owned(),
            ));
        }
        Ok(Outcome::Value(jsast::cond(
            jsast::binary(BinOp::Lt, self.arg(0)?, self.arg(1)?),
            less,
            jsast::cond(
                jsast::binary(BinOp::StrictEq, self.arg(0)?, self.arg(1)?),
                equal,
                greater,
            ),
        )))
    }

    fn bit_op(&mut self, name: &str, int: Int) -> Res<Outcome> {
        match int.repr {
            IntRepr::Number => self.bit_op_number(name, int),
            IntRepr::BigInt => self.bit_op_bigint(name, int),
        }
    }

    /// `ctpop`, `ctlz`, `cttz`, `bswap` and `bitreverse` on a number, as the 32 bit folklore.
    fn bit_op_number(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let value = if int.bits == 32 {
            value::strip_32bit_wrap(self.arg(0)?)
        } else {
            int.zero_extend(self.arg(0)?)
        };
        let i32_wrap = (self.int32_only || self.smi_i31) && !int.signed && int.bits == 32;
        let truncate = |value: Expr| {
            if i32_wrap {
                value::simplify_i32_wrap(value)
            } else {
                value::mask(int.repr, int.signed, int.bits, value)
            }
        };
        let and = |lhs: Expr, rhs: u32| jsast::binary(BinOp::BitAnd, lhs, jsast::num(rhs as f64));
        let ushr = |lhs: Expr, rhs: u32| jsast::binary(BinOp::UShr, lhs, jsast::num(rhs as f64));
        let shl = |lhs: Expr, rhs: u32| jsast::binary(BinOp::Shl, lhs, jsast::num(rhs as f64));
        let or = |lhs: Expr, rhs: Expr| jsast::binary(BinOp::BitOr, lhs, rhs);
        let math = |method: &str, arg: Expr| {
            jsast::call(jsast::member(jsast::id("Math"), method), vec![arg])
        };
        Ok(match name {
            "ctlz" | "ctlz_nonzero" => {
                let leading = math("clz32", value);
                Outcome::Value(if int.bits == 32 {
                    leading
                } else {
                    jsast::binary(BinOp::Sub, leading, jsast::num((32 - int.bits) as f64))
                })
            }
            "cttz" | "cttz_nonzero" => {
                let value = self.temp(value);
                let lowest = jsast::binary(BinOp::BitAnd, value.clone(), jsast::neg(value.clone()));
                Outcome::Value(jsast::cond(
                    jsast::binary(BinOp::StrictEq, value, jsast::num(0)),
                    jsast::num(int.bits as f64),
                    jsast::binary(BinOp::Sub, jsast::num(31), math("clz32", lowest)),
                ))
            }
            "ctpop" => {
                let slot = self.temp_var(value);
                let read = || jsast::id(slot.clone());
                let set =
                    |expr: Expr| jsast::assign_stmt(jsast::AssignTarget::ident(slot.clone()), expr);
                self.prelude.extend([
                    set(jsast::binary(
                        BinOp::Sub,
                        read(),
                        and(ushr(read(), 1), 0x5555_5555),
                    )),
                    set(jsast::binary(
                        BinOp::Add,
                        and(read(), 0x3333_3333),
                        and(ushr(read(), 2), 0x3333_3333),
                    )),
                    set(and(
                        jsast::binary(BinOp::Add, read(), ushr(read(), 4)),
                        0x0f0f_0f0f,
                    )),
                ]);
                Outcome::Value(ushr(
                    jsast::imul(read(), jsast::num(f64::from(0x0101_0101u32))),
                    24,
                ))
            }
            "bswap" => match int.bits {
                8 => Outcome::Value(self.arg(0)?),
                16 => {
                    let value = self.temp(value);
                    Outcome::Value(truncate(or(ushr(value.clone(), 8), shl(value, 8))))
                }
                _ => {
                    let value = self.temp(value);
                    Outcome::Value(truncate(or(
                        or(
                            ushr(value.clone(), 24),
                            and(ushr(value.clone(), 8), 0x0000_ff00),
                        ),
                        or(and(shl(value.clone(), 8), 0x00ff_0000), shl(value, 24)),
                    )))
                }
            },
            "bitreverse" => {
                let slot = self.temp_var(value);
                let read = || jsast::id(slot.clone());
                let set =
                    |expr: Expr| jsast::assign_stmt(jsast::AssignTarget::ident(slot.clone()), expr);
                let swap = |width: u32, pattern: u32| {
                    or(
                        and(ushr(read(), width), pattern),
                        shl(and(read(), pattern), width),
                    )
                };
                self.prelude.extend([
                    set(swap(1, 0x5555_5555)),
                    set(swap(2, 0x3333_3333)),
                    set(swap(4, 0x0f0f_0f0f)),
                    set(swap(8, 0x00ff_00ff)),
                    set(or(ushr(read(), 16), shl(read(), 16))),
                ]);
                Outcome::Value(truncate(if int.bits == 32 {
                    read()
                } else {
                    ushr(read(), 32 - int.bits)
                }))
            }
            _ => self.unsupported(format!("`{name}` is not supported by mires")),
        })
    }

    /// The same operations on a `BigInt`, as small loops.
    fn bit_op_bigint(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let zero = jsast::bigint(0u32);
        let one = jsast::bigint(1u32);
        let arg0 = self.arg(0)?;
        let value = self.temp_var(int.zero_extend(arg0));
        let value_id = || jsast::id(value.clone());
        let shift_down = |by: u32| {
            jsast::assign_stmt(
                jsast::AssignTarget::ident(value.clone()),
                jsast::binary(BinOp::Shr, value_id(), jsast::bigint(by)),
            )
        };
        let step = |counter: &str, by: f64| {
            jsast::assign_stmt(
                jsast::AssignTarget::ident(counter),
                jsast::binary(BinOp::Add, jsast::id(counter), jsast::num(by)),
            )
        };
        Ok(match name {
            "ctpop" => {
                let count = self.temp_var(jsast::num(0));
                self.prelude.push(jsast::while_(
                    jsast::binary(BinOp::StrictNe, value_id(), zero),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(count.clone()),
                            jsast::binary(
                                BinOp::Add,
                                jsast::id(count.clone()),
                                jsast::to_number(jsast::binary(BinOp::BitAnd, value_id(), one)),
                            ),
                        ),
                        shift_down(1),
                    ],
                ));
                Outcome::Value(jsast::id(count))
            }
            "ctlz" | "ctlz_nonzero" => {
                let count = self.temp_var(jsast::num(int.bits as f64));
                self.prelude.push(jsast::while_(
                    jsast::binary(BinOp::StrictNe, value_id(), zero),
                    vec![step(&count, -1.0), shift_down(1)],
                ));
                Outcome::Value(jsast::id(count))
            }
            "cttz" | "cttz_nonzero" => {
                let count = self.temp_var(jsast::num(0));
                self.prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, value_id(), zero.clone()),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(count.clone()),
                        jsast::num(int.bits as f64),
                    )],
                    vec![jsast::while_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::binary(BinOp::BitAnd, value_id(), one),
                            zero,
                        ),
                        vec![step(&count, 1.0), shift_down(1)],
                    )],
                ));
                Outcome::Value(jsast::id(count))
            }
            "bswap" | "bitreverse" => {
                let (width, chunk, chunks) = if name == "bswap" {
                    (8u32, jsast::bigint(255u32), int.bits / 8)
                } else {
                    (1u32, one, int.bits)
                };
                let out = self.temp_var(zero);
                let index = self.temp_var(jsast::num(0));
                self.prelude.push(jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        jsast::id(index.clone()),
                        jsast::num(chunks as f64),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(out.clone()),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(
                                    BinOp::Shl,
                                    jsast::id(out.clone()),
                                    jsast::bigint(width),
                                ),
                                jsast::binary(BinOp::BitAnd, value_id(), chunk),
                            ),
                        ),
                        shift_down(width),
                        step(&index, 1.0),
                    ],
                ));
                Outcome::Value(value::mask(int.repr, int.signed, int.bits, jsast::id(out)))
            }
            _ => self.unsupported(format!("`{name}` is not supported by mires")),
        })
    }

    /// A shift amount, converted into the representation the shifted type uses.
    fn shift_amount(&self, int: Int, amount: Expr) -> Res<Expr> {
        let rhs_repr = self.cx.table.int_repr(self.arg_ty(1)?);
        Ok(match (int.repr, rhs_repr) {
            (IntRepr::BigInt, IntRepr::Number) => self.cx.to_bigint(amount),
            (IntRepr::Number, IntRepr::BigInt) => {
                jsast::to_number(jsast::bigint_mask(false, 32, amount))
            }
            _ => amount,
        })
    }

    // -----------------------------------------------------------------------------------------
    // Floats
    // -----------------------------------------------------------------------------------------

    pub(super) fn float(&mut self, name: &str) -> Res<Option<Outcome>> {
        if name == "float_to_int_unchecked" {
            return self.float_to_int().map(Some);
        }
        let is_f32 = name.ends_with("f32");
        let base = name
            .strip_suffix("f32")
            .or_else(|| name.strip_suffix("f64"))
            .unwrap_or(name);
        let math = |this: &mut Self, method: &str, arity: usize| -> Res<Expr> {
            let args = (0..arity).map(|i| this.arg(i)).collect::<Res<Vec<_>>>()?;
            Ok(jsast::call(jsast::member(jsast::id("Math"), method), args))
        };
        let binary = |this: &mut Self, op: BinOp| -> Res<Expr> {
            Ok(jsast::binary(op, this.arg(0)?, this.arg(1)?))
        };
        let value = match base {
            "sqrt" => math(self, "sqrt", 1)?,
            "sin" => math(self, "sin", 1)?,
            "cos" => math(self, "cos", 1)?,
            "exp" => math(self, "exp", 1)?,
            "log" => math(self, "log", 1)?,
            "log2" => math(self, "log2", 1)?,
            "log10" => math(self, "log10", 1)?,
            "floor" => math(self, "floor", 1)?,
            "ceil" => math(self, "ceil", 1)?,
            "trunc" => math(self, "trunc", 1)?,
            "fabs" => math(self, "abs", 1)?,
            "powi" => self.powi(is_f32)?,
            "pow" => self.powf()?,
            "exp2" => jsast::call(
                jsast::member(jsast::id("Math"), "pow"),
                vec![jsast::num(2), self.arg(0)?],
            ),
            "minimum" => math(self, "min", 2)?,
            "maximum" => math(self, "max", 2)?,
            "minimum_number_nsz_" | "maximum_number_nsz_" => {
                let (x, y) = (self.arg(0)?, self.arg(1)?);
                let take_y = if base.starts_with("minimum") {
                    jsast::binary(BinOp::Le, y.clone(), x.clone())
                } else {
                    jsast::binary(BinOp::Ge, y.clone(), x.clone())
                };
                let x_is_nan = jsast::binary(BinOp::StrictNe, x.clone(), x.clone());
                jsast::cond(jsast::binary(BinOp::Or, x_is_nan, take_y), y, x)
            }
            // Rust rounds a tie away from zero; `Math.round` rounds it toward positive infinity.
            "round" => {
                let arg0 = self.arg(0)?;
                let x = self.temp(arg0);
                let round = |value: Expr| {
                    jsast::call(jsast::member(jsast::id("Math"), "round"), vec![value])
                };
                jsast::cond(
                    jsast::binary(BinOp::Lt, x.clone(), jsast::num(0)),
                    jsast::neg(round(jsast::neg(x.clone()))),
                    round(x),
                )
            }
            "round_ties_even_" => return self.round_ties_even().map(Some),
            "copysign" => self.copysign(is_f32)?,
            "fma" | "fmuladd" => {
                let (a, b, c) = (self.arg(0)?, self.arg(1)?, self.arg(2)?);
                let helper = if is_f32 {
                    ShimHelper::Fmaf32
                } else {
                    ShimHelper::Fmaf64
                };
                shim_call(helper, vec![a, b, c])
            }
            "fadd_fast" | "fadd_algebraic" => binary(self, BinOp::Add)?,
            "fsub_fast" | "fsub_algebraic" => binary(self, BinOp::Sub)?,
            "fmul_fast" | "fmul_algebraic" => binary(self, BinOp::Mul)?,
            "fdiv_fast" | "fdiv_algebraic" => binary(self, BinOp::Div)?,
            "frem_fast" | "frem_algebraic" => binary(self, BinOp::Rem)?,
            _ => return Ok(None),
        };
        let exact = matches!(
            base,
            "floor"
                | "ceil"
                | "trunc"
                | "round"
                | "fabs"
                | "powi"
                | "copysign"
                | "fma"
                | "fmuladd"
                | "minimum"
                | "maximum"
                | "minimum_number_nsz_"
                | "maximum_number_nsz_"
        );
        Ok(Some(Outcome::Value(if exact {
            value
        } else {
            self.round_to_f32(value)?
        })))
    }

    /// IEEE-754 `powf` (`powf32`/`powf64`): overrides JS `Math.pow` on the three special cases
    /// where ECMAScript diverges from Rust/IEEE-754 (`x.powf(±0.0) == 1.0`, `1.0.powf(y) == 1.0`,
    /// `(-1.0).powf(±Inf) == 1.0`).
    fn powf(&mut self) -> Res<Expr> {
        let (a0, a1) = (self.arg(0)?, self.arg(1)?);
        let x = self.temp(a0);
        let y = self.temp(a1);
        let y_is_zero = jsast::binary(BinOp::StrictEq, y.clone(), jsast::num(0));
        let x_is_one = jsast::binary(BinOp::StrictEq, x.clone(), jsast::num(1));
        let y_is_inf = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, y.clone(), jsast::num(f64::INFINITY)),
            jsast::binary(BinOp::StrictEq, y.clone(), jsast::num(f64::NEG_INFINITY)),
        );
        let neg_one_inf = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictEq, x.clone(), jsast::num(-1)),
            y_is_inf,
        );
        let returns_one = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Or, y_is_zero, x_is_one),
            neg_one_inf,
        );
        Ok(jsast::cond(
            returns_one,
            jsast::num(1),
            jsast::method_call(jsast::id("Math"), "pow", vec![x, y]),
        ))
    }

    /// IEEE-754 `copysign` (`copysignf32`/`copysignf64`): fast-path sign check for non-NaN
    /// operands (including `-0.0`) with a `DataView` bit-level fallback when either operand is
    /// `NaN` so `-NaN` sign bits are copied accurately.
    fn copysign(&mut self, is_f32: bool) -> Res<Expr> {
        let (a0, a1) = (self.arg(0)?, self.arg(1)?);
        let x = self.temp(a0);
        let y = self.temp(a1);
        let both_non_nan = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictEq, x.clone(), x.clone()),
            jsast::binary(BinOp::StrictEq, y.clone(), y.clone()),
        );
        let y_neg_zero = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictEq, y.clone(), jsast::num(0)),
            jsast::binary(
                BinOp::Lt,
                jsast::binary(BinOp::Div, jsast::num(1), y.clone()),
                jsast::num(0),
            ),
        );
        let y_is_neg = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Lt, y.clone(), jsast::num(0)),
            y_neg_zero,
        );
        let mag = jsast::method_call(jsast::id("Math"), "abs", vec![x.clone()]);
        let fast = jsast::cond(y_is_neg, jsast::neg(mag.clone()), mag);
        let (bytes, set_method, get_method) = if is_f32 {
            (4.0, "setFloat32", "getFloat32")
        } else {
            (8.0, "setFloat64", "getFloat64")
        };
        let dv = jsast::id("$dv");
        let sign = jsast::id("$s");
        let slow_body = vec![
            jsast::const_(
                "$dv",
                jsast::new(
                    jsast::id("DataView"),
                    vec![jsast::new(
                        jsast::id("ArrayBuffer"),
                        vec![jsast::num(bytes)],
                    )],
                ),
            ),
            jsast::expr_stmt(jsast::method_call(
                dv.clone(),
                set_method,
                vec![jsast::num(0), y, jsast::boolean(false)],
            )),
            jsast::const_(
                "$s",
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::method_call(
                        dv.clone(),
                        "getUint32",
                        vec![jsast::num(0), jsast::boolean(false)],
                    ),
                    jsast::num(0x8000_0000u32),
                ),
            ),
            jsast::expr_stmt(jsast::method_call(
                dv.clone(),
                set_method,
                vec![jsast::num(0), x, jsast::boolean(false)],
            )),
            jsast::expr_stmt(jsast::method_call(
                dv.clone(),
                "setUint32",
                vec![
                    jsast::num(0),
                    jsast::u32_wrap(jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(
                            BinOp::BitAnd,
                            jsast::method_call(
                                dv.clone(),
                                "getUint32",
                                vec![jsast::num(0), jsast::boolean(false)],
                            ),
                            jsast::num(0x7fff_ffffu32),
                        ),
                        sign,
                    )),
                    jsast::boolean(false),
                ],
            )),
            jsast::ret(jsast::method_call(
                dv,
                get_method,
                vec![jsast::num(0), jsast::boolean(false)],
            )),
        ];
        let slow = jsast::call(jsast::arrow_block(Vec::new(), slow_body), Vec::new());
        Ok(jsast::cond(both_non_nan, fast, slow))
    }

    /// Exact integer-exponentiation (`powif32` / `powif64`) matching LLVM's `__powisf2` /
    /// `__powidf2` repeated-squaring algorithm, avoiding engine-divergent `Math.pow` rounding and
    /// signed `i32::MIN` negation overflow.
    fn powi(&mut self, is_f32: bool) -> Res<Expr> {
        let base = self.arg(0)?;
        let exp = self.arg(1)?;
        let pa = jsast::id("$pa");
        let pb = jsast::id("$pb");
        let pn = jsast::id("$pn");
        let pr = jsast::id("$pr");
        let maybe_fround = |e: Expr| {
            if is_f32 {
                jsast::call(jsast::member(jsast::id("Math"), "fround"), vec![e])
            } else {
                e
            }
        };
        let mut body = Vec::with_capacity(6);
        if is_f32 {
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("$pa"),
                maybe_fround(pa.clone()),
            ));
        }
        body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("$pb"),
            jsast::binary(BinOp::BitOr, pb.clone(), jsast::num(0)),
        ));
        body.push(jsast::const_(
            "$pn",
            jsast::binary(BinOp::Lt, pb.clone(), jsast::num(0)),
        ));
        body.push(jsast::let_("$pr", jsast::num(1)));
        body.push(Stmt::LoopForever(vec![
            jsast::if_(
                jsast::binary(BinOp::BitAnd, pb.clone(), jsast::num(1)),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("$pr"),
                    maybe_fround(jsast::binary(BinOp::Mul, pr.clone(), pa.clone())),
                )],
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("$pb"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Div, pb.clone(), jsast::num(2)),
                    jsast::num(0),
                ),
            ),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, pb, jsast::num(0)),
                vec![Stmt::Break(None)],
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("$pa"),
                maybe_fround(jsast::binary(BinOp::Mul, pa.clone(), pa)),
            ),
        ]));
        body.push(jsast::ret(jsast::cond(
            pn,
            maybe_fround(jsast::binary(BinOp::Div, jsast::num(1), pr.clone())),
            pr,
        )));
        Ok(jsast::call(
            jsast::arrow_block(vec!["$pa".to_owned(), "$pb".to_owned()], body),
            vec![base, exp],
        ))
    }

    /// `float_to_int_unchecked`: the truncation toward zero, at the destination's width.
    fn float_to_int(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let to_ty = self.ret_ty()?;
        let Some((signed, bits)) = table.int_info(to_ty) else {
            return Ok(self.unsupported(
                "`float_to_int_unchecked` to a non-integer is not supported by mires".to_owned(),
            ));
        };
        let truncated = jsast::call(
            jsast::member(jsast::id("Math"), "trunc"),
            vec![self.arg(0)?],
        );
        if let Some(signed) = i64_pair::i64_signedness(table, to_ty) {
            return Ok(Outcome::Pair(i64_pair::float_to_i64_pair(
                self.cx,
                &mut self.prelude,
                signed,
                truncated,
            )));
        }
        let repr = table.int_repr(to_ty);
        let value = match repr {
            IntRepr::BigInt => jsast::to_bigint(truncated),
            IntRepr::Number => truncated,
        };
        Ok(Outcome::Value(value::mask(repr, signed, bits, value)))
    }

    /// `round_ties_even`, the rounding a hardware `rint` does in the default mode.
    ///
    /// Adds and subtracts `2^52` on the magnitude so IEEE-754 binary64 round-to-nearest-even
    /// performs the exact tie break in one rounding while preserving `-0.0` on `[-0.5, 0.0)`.
    fn round_ties_even(&mut self) -> Res<Outcome> {
        const TWO_52: f64 = 4_503_599_627_370_496.0;
        let arg0 = self.arg(0)?;
        let x = self.temp(arg0);
        let pos_in_range = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Gt, x.clone(), jsast::num(0)),
            jsast::binary(BinOp::Lt, x.clone(), jsast::num(TWO_52)),
        );
        let pos_rounded = jsast::binary(
            BinOp::Sub,
            jsast::binary(BinOp::Add, x.clone(), jsast::num(TWO_52)),
            jsast::num(TWO_52),
        );
        let neg_in_range = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Lt, x.clone(), jsast::num(0)),
            jsast::binary(BinOp::Gt, x.clone(), jsast::num(-TWO_52)),
        );
        let neg_rounded = jsast::neg(jsast::binary(
            BinOp::Sub,
            jsast::binary(BinOp::Add, jsast::neg(x.clone()), jsast::num(TWO_52)),
            jsast::num(TWO_52),
        ));
        let value = jsast::cond(
            pos_in_range,
            pos_rounded,
            jsast::cond(neg_in_range, neg_rounded, x),
        );
        Ok(Outcome::Value(self.round_to_f32(value)?))
    }

    /// Rounds to `f32` precision when that is what the result holds.
    fn round_to_f32(&self, value: Expr) -> Res<Expr> {
        let Some(result) = self.result_ty else {
            return Ok(value);
        };
        Ok(match value::float_bits(self.cx.table, result) {
            Some(32) => jsast::fround(value),
            _ => value,
        })
    }
}

/// An integer type, reduced to what the arms above need to know about it.
#[derive(Clone, Copy)]
struct Int {
    repr: IntRepr,
    signed: bool,
    bits: u32,
}

impl Int {
    /// The same width, read as unsigned.
    fn unsigned(self) -> Int {
        Int {
            signed: false,
            ..self
        }
    }

    /// A literal in this representation.
    fn literal(self, value: i128) -> Expr {
        match self.repr {
            IntRepr::BigInt => jsast::bigint(value),
            IntRepr::Number => jsast::num(value as f64),
        }
    }

    /// The value's bit pattern, as a non-negative number.
    fn zero_extend(self, value: Expr) -> Expr {
        if !self.signed {
            return value;
        }
        value::mask(self.repr, false, self.bits, value)
    }

    /// `lhs * rhs`, exactly. A 32 bit product needs `Math.imul`.
    fn multiply(self, lhs: Expr, rhs: Expr) -> Expr {
        if self.repr == IntRepr::Number && self.bits == 32 {
            jsast::imul(lhs, rhs)
        } else {
            jsast::binary(BinOp::Mul, lhs, rhs)
        }
    }

    /// A right shift with this type's signedness.
    fn shift_right(self, value: Expr, amount: Expr) -> Expr {
        let op = if self.signed || self.repr == IntRepr::BigInt {
            BinOp::Shr
        } else {
            BinOp::UShr
        };
        jsast::binary(op, value, amount)
    }

    /// The smallest and largest values of the type.
    fn range(self) -> (Expr, Expr) {
        match (self.repr, self.signed, self.bits) {
            (IntRepr::BigInt, false, 128) => (jsast::bigint(0u32), jsast::bigint(u128::MAX)),
            (IntRepr::BigInt, true, 128) => (jsast::bigint(i128::MIN), jsast::bigint(i128::MAX)),
            (repr, signed, bits) => {
                let (min, max) = if signed {
                    let magnitude = 1i128 << (bits - 1);
                    (-magnitude, magnitude - 1)
                } else {
                    (0, ((1u128 << bits) - 1) as i128)
                };
                match repr {
                    IntRepr::BigInt => (jsast::bigint(min), jsast::bigint(max)),
                    IntRepr::Number => (jsast::num(min as f64), jsast::num(max as f64)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{AnyStage, Func, FuncBuilder, OpKind, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, AdtMeta, EnumTagLayout, FloatWidth, IntFacts, IntWidth, JsFacts, LayoutFacts,
        TypeDescriptor, TypeKind, VariantDescriptor, WireEnumRepr,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{
        lower_func, LowerInput, LoweringPhase, NestedClone, StrWireRepr, EMPTY_CALL_RETARGETS,
    };
    use crate::opts::{OptimizerConfig, Opts, Profile};

    const O: OriginId = OriginId(0);
    const U8: TypeId = TypeId(1);
    const I8: TypeId = TypeId(2);
    const U16: TypeId = TypeId(3);
    const U32: TypeId = TypeId(4);
    const I32: TypeId = TypeId(5);
    const U64: TypeId = TypeId(6);
    const I64: TypeId = TypeId(7);
    const U128: TypeId = TypeId(8);
    const I128: TypeId = TypeId(9);
    const BOOL: TypeId = TypeId(10);
    const CHAR: TypeId = TypeId(11);
    const F32: TypeId = TypeId(12);
    const F64: TypeId = TypeId(13);
    const ORDERING: TypeId = TypeId(14);
    const OVF_U32: TypeId = TypeId(15);
    const OVF_U64: TypeId = TypeId(16);
    const OVF_U128: TypeId = TypeId(17);
    const TUP_U64_U64: TypeId = TypeId(18);
    const TUP_U64_I64: TypeId = TypeId(19);
    const UNIT: TypeId = TypeId(20);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn math_interns() -> Interns {
        let mut interns = Interns::new();
        let s_less = interns.intern_str("Less");
        let s_equal = interns.intern_str("Equal");
        let s_greater = interns.intern_str("Greater");

        for (id, signed, width, size) in [
            (U8, false, IntWidth::W8, 1u64),
            (I8, true, IntWidth::W8, 1),
            (U16, false, IntWidth::W16, 2),
            (U32, false, IntWidth::W32, 4),
            (I32, true, IntWidth::W32, 4),
            (U64, false, IntWidth::W64, 8),
            (I64, true, IntWidth::W64, 8),
            (U128, false, IntWidth::W128, 16),
            (I128, true, IntWidth::W128, 16),
        ] {
            let mut js = base_js(id);
            js.int = Some(IntFacts { signed, width });
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.min(8)).unwrap()),
                js,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: CHAR,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: base_js(CHAR),
        });
        interns.intern_type(TypeDescriptor {
            id: F32,
            name: None,
            kind: TypeKind::Float(FloatWidth::F32),
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: base_js(F32),
        });
        interns.intern_type(TypeDescriptor {
            id: F64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: base_js(F64),
        });
        let mut ord_js = base_js(ORDERING);
        ord_js.enum_repr = Some(WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: true,
        });
        interns.intern_type(TypeDescriptor {
            id: ORDERING,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_less,
                            fields: Vec::new(),
                            logical_discr: -1,
                        },
                        VariantDescriptor {
                            name: s_equal,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_greater,
                            fields: Vec::new(),
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: ord_js,
        });
        for (id, elems, size) in [
            (OVF_U32, vec![U32, BOOL], 8u64),
            (OVF_U64, vec![U64, BOOL], 16),
            (OVF_U128, vec![U128, BOOL], 24),
            (TUP_U64_U64, vec![U64, U64], 16),
            (TUP_U64_I64, vec![U64, I64], 16),
            (UNIT, Vec::new(), 0),
        ] {
            let mut js = base_js(id);
            js.is_indirect = !elems.is_empty();
            js.needs_clone = !elems.is_empty();
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Tuple(elems),
                layout: if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, NonZeroU64::new(8).unwrap())
                },
                js,
            });
        }
        interns
    }

    fn lower_single_intrinsic(
        interns: &mut Interns,
        name: &str,
        arg_tys: Vec<TypeId>,
        ret_ty: TypeId,
        const_arg1: Option<(u128, u8)>,
        optimized: bool,
    ) -> (String, usize) {
        let sym = interns.intern_str(name);
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: arg_tys.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: arg_tys.clone(),
                result: ret_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let mut args: Vec<_> = arg_tys.iter().map(|&ty| b.param(ty, O)).collect();
        if let Some((bits, bytes)) = const_arg1 {
            let c = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits, bytes }),
                arg_tys[1],
                O,
            );
            args[1] = c;
        }
        let res = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym,
                types: Vec::new(),
                fallback: None,
                args,
                track_caller: CallerLocation::NotTracked,
            },
            ret_ty,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(res)));
        let func: Func = b.finish();
        let verified = func
            .clone()
            .into_verified_carriers::<AnyStage>(
                &interns.types,
                crate::opt::observed_carriers(&func),
            )
            .expect("valid intrinsic func");
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig,
        });
        let js_name = JsName::new("intr_test".to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = if optimized {
            Opts {
                optimizer: OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            }
        } else {
            Opts::default()
        };
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: LoweringPhase::BuildOnly,
            call_retargets: EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::default(),
            heap: None,
            nested_clone: NestedClone::default(),
            str_repr: StrWireRepr::Bytes,
            track_panic_unwind: false,
        };
        let lowered = lower_func(&input, &verified).expect("lower math intrinsic");
        (jsast::stmt_to_string(&lowered.decl), lowered.zombies.len())
    }

    #[test]
    fn try_lower_math_runtime_call_maps_all_sysroot_helpers_and_rejects_bad_arity() {
        let a = jsast::id("a");
        let b = jsast::id("b");
        for (sym, method) in [
            ("__mires_math_tan", "tan"),
            ("__mires_math_atan", "atan"),
            ("__mires_math_asin", "asin"),
            ("__mires_math_acos", "acos"),
            ("__mires_math_sinh", "sinh"),
            ("__mires_math_cosh", "cosh"),
            ("__mires_math_tanh", "tanh"),
            ("__mires_math_asinh", "asinh"),
            ("__mires_math_acosh", "acosh"),
            ("__mires_math_atanh", "atanh"),
            ("__mires_math_cbrt", "cbrt"),
            ("__mires_math_expm1", "expm1"),
            ("__mires_math_log1p", "log1p"),
        ] {
            let expr = try_lower_math_runtime_call(sym, std::slice::from_ref(&a)).expect(sym);
            assert_eq!(jsast::expr_to_string(&expr), format!("Math.{method}(a)"));
            assert!(try_lower_math_runtime_call(sym, &[a.clone(), b.clone()]).is_none());
        }
        for (sym, method) in [
            ("__mires_math_atan2", "atan2"),
            ("__mires_math_hypot", "hypot"),
        ] {
            let expr = try_lower_math_runtime_call(sym, &[a.clone(), b.clone()]).expect(sym);
            assert_eq!(jsast::expr_to_string(&expr), format!("Math.{method}(a, b)"));
            assert!(try_lower_math_runtime_call(sym, std::slice::from_ref(&a)).is_none());
        }
        assert!(try_lower_math_runtime_call("__mires_math_unknown", &[a]).is_none());
    }

    #[test]
    fn number_and_bigint_integer_intrinsics_lower_all_operations_and_zombies() {
        let mut interns = math_interns();

        // 32-bit, 16-bit, 8-bit Number paths (unoptimized so BigInt path runs on u128/i128).
        for op in [
            "wrapping_add",
            "wrapping_sub",
            "wrapping_mul",
            "unchecked_add",
            "unchecked_sub",
            "unchecked_mul",
            "unchecked_div",
            "unchecked_rem",
            "exact_div",
            "disjoint_bitor",
            "unchecked_shl",
            "unchecked_shr",
            "saturating_add",
            "saturating_sub",
            "integer_min",
            "integer_max",
            "rotate_left",
            "rotate_right",
        ] {
            for ty in [U32, I32, U16, I8, U128, I128] {
                let (js, z) =
                    lower_single_intrinsic(&mut interns, op, vec![ty, ty], ty, None, false);
                assert_eq!(z, 0, "{op} on {ty:?} produced zombie:\n{js}");
            }
        }
        // Mixed shift-amount representations (`BigInt` shifted by `Number`, `Number` by `BigInt`).
        for (lhs, rhs) in [(U128, U32), (U32, U128)] {
            let (_, z) = lower_single_intrinsic(
                &mut interns,
                "unchecked_shl",
                vec![lhs, rhs],
                lhs,
                None,
                false,
            );
            assert_eq!(z, 0);
        }
        // Constant 0 and non-zero rotate shifts on 32-bit and BigInt.
        for (ty, bits) in [(U32, 0u128), (U32, 7), (U128, 13)] {
            for op in ["rotate_left", "rotate_right"] {
                let (_, z) = lower_single_intrinsic(
                    &mut interns,
                    op,
                    vec![ty, U32],
                    ty,
                    Some((bits, 4)),
                    false,
                );
                assert_eq!(z, 0);
            }
        }
        // Overflow tuples on Number & BigInt.
        for op in [
            "add_with_overflow",
            "sub_with_overflow",
            "mul_with_overflow",
        ] {
            for (ty, ovf) in [(U32, OVF_U32), (U128, OVF_U128)] {
                let (_, z) =
                    lower_single_intrinsic(&mut interns, op, vec![ty, ty], ovf, None, false);
                assert_eq!(z, 0);
            }
        }
        // Bit ops on 8/16/32-bit Number & 128-bit BigInt.
        for op in [
            "ctpop",
            "ctlz",
            "ctlz_nonzero",
            "cttz",
            "cttz_nonzero",
            "bswap",
            "bitreverse",
        ] {
            for ty in [U8, U16, U32, I32, U128, I128] {
                let ret = if matches!(op, "bswap" | "bitreverse") {
                    ty
                } else {
                    U32
                };
                let (_, z) = lower_single_intrinsic(&mut interns, op, vec![ty], ret, None, false);
                assert_eq!(z, 0, "{op} on {ty:?}");
            }
        }
        // `disjoint_bitor` on bool, `three_way_compare` on int/bool/char, plus unsupported zombies.
        let (b_or, z) = lower_single_intrinsic(
            &mut interns,
            "disjoint_bitor",
            vec![BOOL, BOOL],
            BOOL,
            None,
            false,
        );
        assert_eq!(z, 0);
        assert!(b_or.contains("||"), "{b_or}");

        for ty in [U32, BOOL, CHAR] {
            let (_, z) = lower_single_intrinsic(
                &mut interns,
                "three_way_compare",
                vec![ty, ty],
                ORDERING,
                None,
                false,
            );
            assert_eq!(z, 0);
        }
        // Non-integer operand & bad `three_way_compare` return/operand produce zombies.
        let (js_non_int, z_non_int) = lower_single_intrinsic(
            &mut interns,
            "wrapping_add",
            vec![F64, F64],
            F64,
            None,
            false,
        );
        assert!(
            z_non_int >= 1 && js_non_int.contains("non-integer"),
            "{js_non_int}"
        );
        let (js_bad_ord, z_bad_ord) = lower_single_intrinsic(
            &mut interns,
            "three_way_compare",
            vec![U32, U32],
            U32,
            None,
            false,
        );
        assert!(
            z_bad_ord >= 1 && js_bad_ord.contains("Ordering"),
            "{js_bad_ord}"
        );
        let (js_cmp_f64, z_cmp_f64) = lower_single_intrinsic(
            &mut interns,
            "three_way_compare",
            vec![F64, F64],
            ORDERING,
            None,
            false,
        );
        assert!(
            z_cmp_f64 >= 1 && js_cmp_f64.contains("not supported"),
            "{js_cmp_f64}"
        );
    }

    #[test]
    fn i64_pair_i128_limbs_and_carrying_mul_add_lower_cleanly() {
        let mut interns = math_interns();

        // 1. i64_pair integer intrinsics (unsigned & signed).
        for op in [
            "wrapping_add",
            "wrapping_sub",
            "wrapping_mul",
            "unchecked_div",
            "exact_div",
            "unchecked_rem",
            "disjoint_bitor",
            "unchecked_shl",
            "unchecked_shr",
            "rotate_left",
            "rotate_right",
            "saturating_add",
            "saturating_sub",
            "integer_min",
            "integer_max",
        ] {
            for ty in [U64, I64] {
                let (_, z) = lower_single_intrinsic(&mut interns, op, vec![ty, ty], ty, None, true);
                assert_eq!(z, 0, "i64_pair {op} on {ty:?}");
            }
        }
        // Shift amount variants for i64_pair: const, u32, u64, u128.
        for (rhs, c) in [
            (U32, Some((5u128, 4u8))),
            (U32, None),
            (U64, None),
            (U128, None),
        ] {
            let (_, z) =
                lower_single_intrinsic(&mut interns, "unchecked_shl", vec![U64, rhs], U64, c, true);
            assert_eq!(z, 0);
        }
        for op in ["ctpop", "ctlz", "cttz", "bswap", "bitreverse"] {
            let ret = if matches!(op, "bswap" | "bitreverse") {
                U64
            } else {
                U32
            };
            let (_, z) = lower_single_intrinsic(&mut interns, op, vec![U64], ret, None, true);
            assert_eq!(z, 0);
        }
        for op in [
            "add_with_overflow",
            "sub_with_overflow",
            "mul_with_overflow",
        ] {
            let (_, z) =
                lower_single_intrinsic(&mut interns, op, vec![U64, U64], OVF_U64, None, true);
            assert_eq!(z, 0);
        }
        let (_, z_ord) = lower_single_intrinsic(
            &mut interns,
            "three_way_compare",
            vec![I64, I64],
            ORDERING,
            None,
            true,
        );
        assert_eq!(z_ord, 0);
        let (js_bad_ord, z_bad_ord) = lower_single_intrinsic(
            &mut interns,
            "three_way_compare",
            vec![I64, I64],
            U32,
            None,
            true,
        );
        assert!(
            z_bad_ord >= 1 && js_bad_ord.contains("Ordering"),
            "{js_bad_ord}"
        );

        // 2. `carrying_mul_add` for u64 & i64 (4-limb arithmetic), plus fail-closed non-tuple.
        let (_, z_u64) = lower_single_intrinsic(
            &mut interns,
            "carrying_mul_add",
            vec![U64, U64, U64, U64],
            TUP_U64_U64,
            None,
            true,
        );
        assert_eq!(z_u64, 0);
        let (_, z_i64) = lower_single_intrinsic(
            &mut interns,
            "carrying_mul_add",
            vec![I64, I64, I64, I64],
            TUP_U64_I64,
            None,
            true,
        );
        assert_eq!(z_i64, 0);
        let (js_bad_cma, z_bad_cma) = lower_single_intrinsic(
            &mut interns,
            "carrying_mul_add",
            vec![U64, U64, U64, U64],
            U64,
            None,
            true,
        );
        assert!(
            z_bad_cma >= 1 && js_bad_cma.contains("__rt.js_abort"),
            "{js_bad_cma}"
        );

        // 3. `i128_limbs` path under optimized ReleaseSpeed.
        for op in [
            "wrapping_add",
            "wrapping_sub",
            "wrapping_mul",
            "disjoint_bitor",
            "unchecked_shl",
            "unchecked_shr",
            "rotate_left",
            "rotate_right",
            "saturating_add",
            "saturating_sub",
            "integer_min",
            "integer_max",
        ] {
            for ty in [U128, I128] {
                let (_, z) = lower_single_intrinsic(&mut interns, op, vec![ty, ty], ty, None, true);
                assert_eq!(z, 0, "i128_limbs {op} on {ty:?}");
            }
        }
        for op in ["ctpop", "ctlz", "cttz", "bswap", "bitreverse"] {
            let ret = if matches!(op, "bswap" | "bitreverse") {
                U128
            } else {
                U32
            };
            let (_, z) = lower_single_intrinsic(&mut interns, op, vec![U128], ret, None, true);
            assert_eq!(z, 0);
        }
        for op in ["add_with_overflow", "sub_with_overflow"] {
            let (_, z) =
                lower_single_intrinsic(&mut interns, op, vec![U128, U128], OVF_U128, None, true);
            assert_eq!(z, 0);
        }
        let (_, z_128_cmp) = lower_single_intrinsic(
            &mut interns,
            "three_way_compare",
            vec![I128, I128],
            ORDERING,
            None,
            true,
        );
        assert_eq!(z_128_cmp, 0);
    }

    #[test]
    fn float_intrinsics_lower_f32_f64_transcendentals_copysign_pow_and_float_to_int() {
        let mut interns = math_interns();

        for (sfx, ty) in [("f32", F32), ("f64", F64)] {
            for base in [
                "sqrt",
                "sin",
                "cos",
                "exp",
                "log",
                "log2",
                "log10",
                "floor",
                "ceil",
                "trunc",
                "fabs",
                "exp2",
                "round",
                "round_ties_even_",
            ] {
                let name = format!("{base}{sfx}");
                let (js, z) =
                    lower_single_intrinsic(&mut interns, &name, vec![ty], ty, None, false);
                assert_eq!(z, 0, "{name}:\n{js}");
            }
            for base in [
                "pow",
                "minimum",
                "maximum",
                "minimum_number_nsz_",
                "maximum_number_nsz_",
                "copysign",
            ] {
                let name = format!("{base}{sfx}");
                let (js, z) =
                    lower_single_intrinsic(&mut interns, &name, vec![ty, ty], ty, None, false);
                assert_eq!(z, 0, "{name}:\n{js}");
            }
            let powi = format!("powi{sfx}");
            let (js_powi, z_powi) =
                lower_single_intrinsic(&mut interns, &powi, vec![ty, I32], ty, None, false);
            assert_eq!(z_powi, 0);
            assert_eq!(js_powi.contains("Math.fround"), ty == F32, "{js_powi}");

            for base in ["fma", "fmuladd"] {
                let name = format!("{base}{sfx}");
                let (_, z) =
                    lower_single_intrinsic(&mut interns, &name, vec![ty, ty, ty], ty, None, false);
                assert_eq!(z, 0, "{name}");
            }
        }

        for op in [
            "fadd_fast",
            "fsub_fast",
            "fmul_fast",
            "fdiv_fast",
            "frem_fast",
            "fadd_algebraic",
            "fsub_algebraic",
            "fmul_algebraic",
            "fdiv_algebraic",
            "frem_algebraic",
        ] {
            let (_, z) = lower_single_intrinsic(&mut interns, op, vec![F32, F32], F32, None, false);
            assert_eq!(z, 0, "{op}");
        }

        // `float_to_int_unchecked`: Number (`i32`), `i64_pair` (`u64`), BigInt (`i128`), and bad target.
        for (dst, opt) in [(I32, false), (U64, true), (I128, false)] {
            let (_, z) = lower_single_intrinsic(
                &mut interns,
                "float_to_int_unchecked",
                vec![F64],
                dst,
                None,
                opt,
            );
            assert_eq!(z, 0, "float_to_int_unchecked -> {dst:?}");
        }
        let (js_bad, z_bad) = lower_single_intrinsic(
            &mut interns,
            "float_to_int_unchecked",
            vec![F64],
            F64,
            None,
            false,
        );
        assert!(z_bad >= 1 && js_bad.contains("non-integer"), "{js_bad}");
    }
}
