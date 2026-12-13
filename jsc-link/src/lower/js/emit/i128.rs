//! 128-bit 4-limb integer (`i128` / `u128`) op lowering, casts, comparisons, carried overflow
//! tuples, and inline-lane complexity materialization.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, ConstTree, UnaryOp};
use rcgjs_object::jir::types::{AdtKind, FieldKey, IntRepr, TypeId, TypeKind};

use super::super::i128_limbs::{self, I128LimbsExpr};
use super::super::i64_pair::{self, I64PairExpr, Int32Expr};
use super::super::{decline, value, JsCx, Res};

impl<'a> JsCx<'a> {
    /// Intercepts 128-bit 4-limb binary ops, carried overflow tuples, comparisons, casts (including
    /// zero-cost `64 <-> 128` and `128 -> <=32` casts), and `transmute` intrinsics.
    ///
    /// Must run BEFORE `try_i64_op_stmts` so `u64_pair <-> u128_limbs` casts transfer directly
    /// without packing/unpacking through `BigInt`.
    pub(super) fn try_i128_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if !self.has_i128_limbs {
            return Ok(None);
        }
        let Some(result) = op.result else {
            return Ok(None);
        };
        match &op.kind {
            OpKind::Binary { op: bin, l, r, ty } if self.is_i128_ty(*ty) => {
                self.try_i128_binary_op_stmts(result, *bin, *ty, *l, *r)
            }
            OpKind::Cast { kind, v, from, to } => {
                self.try_i128_cast_op_stmts(op, result, *kind, *v, *from, *to)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let arg = args[0];
                let from_ty = self.ty_of(arg)?;
                let result_ty = self.ty_of(result)?;
                if self.is_i128_limbs_value(result) {
                    let mut stmts = Vec::new();
                    let limbs =
                        self.transmute_to_i128_limbs(&mut stmts, from_ty, result_ty, arg)?;
                    return self.bind_i128_limbs_result(result, stmts, limbs).map(Some);
                }
                if self.is_i128_limbs_value(arg) {
                    let mut stmts = Vec::new();
                    let expr =
                        self.transmute_from_i128_limbs(&mut stmts, from_ty, result_ty, arg)?;
                    return self
                        .bind_scalar_result(result, stmts, expr, false)
                        .map(Some);
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn try_i128_binary_op_stmts(
        &mut self,
        result: ValueId,
        bin: BinaryOp,
        ty: TypeId,
        l: ValueId,
        r: ValueId,
    ) -> Res<Option<Vec<Stmt>>> {
        let signed = i128_limbs::i128_signedness(self.table, ty).unwrap_or(false);
        if self
            .env
            .i128_analysis
            .carried_overflow_ops
            .contains(&result)
            && matches!(bin, BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow)
        {
            let mut stmts = Vec::new();
            let a = self.limbs_of_stmts(&mut stmts, l)?;
            let b = self.limbs_of_stmts(&mut stmts, r)?;
            let (limbs, ovf) = i128_limbs::with_overflow_limbs(self, &mut stmts, bin, signed, a, b);
            self.state.bind_i128_overflow(result, limbs, ovf);
            return Ok(Some(stmts));
        }

        if matches!(
            bin,
            BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Cmp
        ) && (self.is_i128_limbs_value(l) || self.is_i128_limbs_value(r))
        {
            let mut stmts = Vec::new();
            let a = self.limbs_of_stmts(&mut stmts, l)?;
            let b = self.limbs_of_stmts(&mut stmts, r)?;
            let expr = if bin == BinaryOp::Cmp {
                let result_ty = self.ty_of(result)?;
                let Some(outcomes) = self.ordering_variant_exprs(result_ty) else {
                    return Ok(None);
                };
                i128_limbs::three_way_ordering_limbs(self, &mut stmts, signed, a, b, outcomes)
            } else {
                i128_limbs::cmp_limbs(self, &mut stmts, bin, signed, a, b)
            };
            return self
                .bind_scalar_result(result, stmts, expr, false)
                .map(Some);
        }

        if !self.is_i128_limbs_value(result) {
            return Ok(None);
        }
        let mut stmts = Vec::new();
        let limbs = match bin {
            BinaryOp::Add | BinaryOp::AddUnchecked => {
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                let b = self.limbs_of_stmts(&mut stmts, r)?;
                i128_limbs::add_limbs(self, &mut stmts, a, b)
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                let b = self.limbs_of_stmts(&mut stmts, r)?;
                i128_limbs::sub_limbs(self, &mut stmts, a, b)
            }
            BinaryOp::Mul | BinaryOp::MulUnchecked => {
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                let b = self.limbs_of_stmts(&mut stmts, r)?;
                i128_limbs::mul_limbs_values(self, &mut stmts, l, r, a, b)
            }
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                let b = self.limbs_of_stmts(&mut stmts, r)?;
                let js_op = match bin {
                    BinaryOp::BitAnd => JsBinOp::BitAnd,
                    BinaryOp::BitOr => JsBinOp::BitOr,
                    _ => JsBinOp::BitXor,
                };
                i128_limbs::bitwise_limbs(js_op, a, b)
            }
            BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                let shift = self.i128_shift_amount_expr(&mut stmts, r)?;
                i128_limbs::shl_limbs(self, &mut stmts, a, shift)
            }
            BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                let shift = self.i128_shift_amount_expr(&mut stmts, r)?;
                i128_limbs::shr_limbs(self, &mut stmts, signed, a, shift)
            }
            BinaryOp::Div | BinaryOp::Rem if !signed => {
                let Some(c) = self
                    .const_scalar_u128_of(r)
                    .filter(|&c| c > 0 && c.is_power_of_two())
                else {
                    return Ok(None);
                };
                let a = self.limbs_of_stmts(&mut stmts, l)?;
                if bin == BinaryOp::Div {
                    i128_limbs::shr_limbs(
                        self,
                        &mut stmts,
                        false,
                        a,
                        jsast::num(f64::from(c.trailing_zeros())),
                    )
                } else {
                    i128_limbs::bitwise_limbs(JsBinOp::BitAnd, a, i128_limbs::literal_limbs(c - 1))
                }
            }
            _ => return Ok(None),
        };
        self.bind_i128_limbs_result(result, stmts, limbs).map(Some)
    }

    fn try_i128_cast_op_stmts(
        &mut self,
        op: &Op,
        result: ValueId,
        kind: CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    ) -> Res<Option<Vec<Stmt>>> {
        if self.is_i128_limbs_value(result) {
            let mut stmts = Vec::new();
            let limbs = match kind {
                CastKind::IntToInt => self.cast_to_i128_limbs(&mut stmts, from, v)?,
                CastKind::Subtype if self.is_i128_ty(from) => self.limbs_of_stmts(&mut stmts, v)?,
                CastKind::Transmute => self.transmute_to_i128_limbs(&mut stmts, from, to, v)?,
                _ => {
                    let expr = self.op_expr(op, result)?;
                    i128_limbs::unpack_bigint_stmts(self, &mut stmts, expr)
                }
            };
            return self.bind_i128_limbs_result(result, stmts, limbs).map(Some);
        }

        if self.is_i128_limbs_value(v) {
            match kind {
                CastKind::IntToInt => {
                    if self.is_i64_pair_value(result) {
                        let mut stmts = Vec::new();
                        let limbs = self.limbs_of_stmts(&mut stmts, v)?;
                        let pair = I128LimbsExpr::from_array(limbs)
                            .into_i64_pair(&mut stmts)
                            .into_pair();
                        return self.bind_i64_pair_result(result, stmts, pair).map(Some);
                    }
                    if let Some((to_signed, bits)) = self.table.int_info(to) {
                        if bits <= 32 {
                            let mut stmts = Vec::new();
                            let limbs = self.limbs_of_stmts(&mut stmts, v)?;
                            let [l0, l1, l2, l3] = I128LimbsExpr::from_array(limbs).0;
                            for dead in [l1, l2, l3] {
                                let e = dead.into_expr();
                                if !jsast::is_droppable(&e) {
                                    stmts.push(Stmt::ExprStmt(e));
                                }
                            }
                            let keep_signed_i32 = to_signed
                                || self.is_int32_only(result)
                                || self.is_smi_i31_u32(result)
                                || self.is_strict_i32_u32(result);
                            let expr = match (bits, keep_signed_i32) {
                                (32, true) => l0.into_expr(),
                                (32, false) => l0.into_u32_expr(),
                                (16, false) => jsast::binary(
                                    JsBinOp::BitAnd,
                                    l0.into_expr(),
                                    jsast::num(65535.0),
                                ),
                                (16, true) => jsast::binary(
                                    JsBinOp::Shr,
                                    jsast::binary(JsBinOp::Shl, l0.into_expr(), jsast::num(16.0)),
                                    jsast::num(16.0),
                                ),
                                (8, false) => jsast::binary(
                                    JsBinOp::BitAnd,
                                    l0.into_expr(),
                                    jsast::num(255.0),
                                ),
                                (8, true) => jsast::binary(
                                    JsBinOp::Shr,
                                    jsast::binary(JsBinOp::Shl, l0.into_expr(), jsast::num(24.0)),
                                    jsast::num(24.0),
                                ),
                                _ => value::mask(IntRepr::Number, to_signed, bits, l0.into_expr()),
                            };
                            return self
                                .bind_scalar_result(result, stmts, expr, false)
                                .map(Some);
                        }
                    }
                }
                CastKind::Transmute => {
                    let mut stmts = Vec::new();
                    let expr = self.transmute_from_i128_limbs(&mut stmts, from, to, v)?;
                    return self
                        .bind_scalar_result(result, stmts, expr, false)
                        .map(Some);
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn cast_to_i128_limbs(
        &mut self,
        stmts: &mut Vec<Stmt>,
        from: TypeId,
        v: ValueId,
    ) -> Res<[Expr; 4]> {
        if self.is_i128_ty(from) {
            return self.limbs_of_stmts(stmts, v);
        }
        if let Some(from_signed) = i64_pair::i64_signedness(self.table, from) {
            let pair = if self.is_i64_pair_value(v) {
                self.pair_of(v)?
            } else {
                let expr = self.expr_of(v)?;
                let atom = i64_pair::materialize(self, stmts, expr);
                i64_pair::unpack_bigint_exprs(atom)
            };
            let typed = I64PairExpr::from_pair(pair);
            let limbs = if from_signed {
                I128LimbsExpr::from_i64_pair_sext(self, stmts, typed)
            } else {
                I128LimbsExpr::from_i64_pair_zext(typed)
            };
            return Ok(limbs.into_array());
        }
        if value::is_bool(self.table, from) {
            let expr = self.expr_of(v)?;
            return Ok(I128LimbsExpr::from_i32_zext(Int32Expr::from_bool(expr)).into_array());
        }
        if value::is_char(self.table, from) {
            let expr = self.expr_of(v)?;
            return Ok(I128LimbsExpr::from_i32_zext(Int32Expr::wrap(expr)).into_array());
        }
        if let Some((from_signed, bits)) = self.table.int_info(from) {
            if bits <= 32 {
                let expr = self.expr_of(v)?;
                let lo = Int32Expr::wrap(expr);
                let limbs = if from_signed {
                    I128LimbsExpr::from_i32_sext(self, stmts, lo)
                } else {
                    I128LimbsExpr::from_i32_zext(lo)
                };
                return Ok(limbs.into_array());
            }
        }
        let expr = self.expr_of(v)?;
        Ok(i128_limbs::unpack_bigint_stmts(self, stmts, expr))
    }

    pub(super) fn emit_i128_value_op_stmts(
        &mut self,
        op: &Op,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let limbs = match &op.kind {
            OpKind::Const(tree) => {
                match i128_limbs::const_u128_from_tree(self.table, tree, result_ty) {
                    Some(raw) => i128_limbs::literal_limbs(raw),
                    None if matches!(tree, ConstTree::Unit)
                        && self.table.crosses_transparent_union(result_ty) =>
                    {
                        i128_limbs::literal_limbs(0)
                    }
                    None => {
                        let op_expr = self.op_expr(op, result)?;
                        i128_limbs::unpack_bigint_stmts(self, &mut stmts, op_expr)
                    }
                }
            }
            OpKind::Copy(v) | OpKind::Move(v) => self.limbs_of_stmts(&mut stmts, *v)?,
            OpKind::Unary {
                op: UnaryOp::Neg,
                v,
                ..
            } => {
                let a = self.limbs_of_stmts(&mut stmts, *v)?;
                i128_limbs::neg_limbs(self, &mut stmts, a)
            }
            OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ..
            } => {
                let a = self.limbs_of_stmts(&mut stmts, *v)?;
                i128_limbs::bit_not_limbs(a)
            }
            OpKind::Aggregate {
                ty,
                active_field,
                fields,
                ..
            } if self.table.get(*ty).and_then(|d| d.js.transparent).is_some() => {
                let descriptor = self.table.get(*ty).expect("checked transparent");
                let inner = descriptor.js.transparent.expect("checked transparent");
                let is_union = matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
                );
                if is_union && active_field.is_some_and(|active| active != inner.field) {
                    i128_limbs::literal_limbs(0)
                } else {
                    let idx = if is_union { 0 } else { inner.field as usize };
                    match fields.get(idx) {
                        Some(&field) => self.limbs_of_stmts(&mut stmts, field)?,
                        None => i128_limbs::literal_limbs(0),
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if !self.env.i128_analysis.carried_overflow_ops.contains(base)
                && self.is_i128_limbs_value(*base)
                && self
                    .ty_of(*base)
                    .ok()
                    .and_then(|base_ty| self.table.field(base_ty, *variant, *field))
                    .is_some_and(|d| matches!(d.key, FieldKey::Transparent)) =>
            {
                self.limbs_of_stmts(&mut stmts, *base)?
            }
            _ => {
                let op_expr = self.op_expr(op, result)?;
                i128_limbs::unpack_bigint_stmts(self, &mut stmts, op_expr)
            }
        };
        self.bind_i128_limbs_result(result, stmts, limbs)
    }

    pub(in super::super) fn bind_i128_limbs_result(
        &mut self,
        result: ValueId,
        mut stmts: Vec<Stmt>,
        limbs: [Expr; 4],
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            let [l0, l1, l2, l3] = limbs;
            let limbs = [
                materialize_inline_i128_lane(self, &mut stmts, l0),
                materialize_inline_i128_lane(self, &mut stmts, l1),
                materialize_inline_i128_lane(self, &mut stmts, l2),
                materialize_inline_i128_lane(self, &mut stmts, l3),
            ];
            self.bind_limbs(result, limbs);
            return Ok(stmts);
        }
        let Some(name) = self.name_of(result) else {
            for lane in limbs {
                if !i64_pair::is_trivial(&lane) {
                    stmts.push(jsast::expr_stmt(lane));
                }
            }
            return Ok(stmts);
        };
        let dst = i128_limbs::limb_names(name);
        i128_limbs::emit_assign_limbs(
            self,
            &mut stmts,
            [&dst[0], &dst[1], &dst[2], &dst[3]],
            limbs,
        );
        Ok(stmts)
    }

    /// Lowers a shift/rotate count for a 128-bit operation into a JS number expression without
    /// packing `i64_pair` or `i128_limbs` counts into `BigInt`.
    pub(in super::super) fn i128_shift_amount_expr(
        &mut self,
        stmts: &mut Vec<Stmt>,
        shift: ValueId,
    ) -> Res<Expr> {
        if let Some(k) = self.const_scalar_i32(shift) {
            return Ok(jsast::num(f64::from(k)));
        }
        if self.is_i64_pair_value(shift) {
            return Ok(self.pair_of(shift)?.0);
        }
        if self.is_i128_limbs_value(shift) {
            let [l0, l1, l2, l3] = self.limbs_of_stmts(stmts, shift)?;
            for dead in [l1, l2, l3] {
                if !jsast::is_droppable(&dead) {
                    stmts.push(Stmt::ExprStmt(dead));
                }
            }
            return Ok(l0);
        }
        let ty = self.ty_of(shift)?;
        let expr = self.expr_of(shift)?;
        if self.table.int_repr(ty) == IntRepr::BigInt {
            Ok(jsast::to_number(jsast::bigint_mask(false, 32, expr)))
        } else {
            Ok(expr)
        }
    }

    fn const_scalar_u128_of(&self, mut v: ValueId) -> Option<u128> {
        for _ in 0..8 {
            if self.env.i128_analysis.setfield_bases.contains(&v) {
                return None;
            }
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => return Some(*bits),
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return None,
            }
        }
        None
    }

    pub(in super::super) fn ordering_variant_exprs(
        &self,
        ordering_ty: TypeId,
    ) -> Option<[Expr; 3]> {
        let variants = value::enum_variants(self.table, ordering_ty);
        let variant = |wanted: &str| -> Option<Expr> {
            let index = variants
                .iter()
                .position(|variant| value::variant_name(self.interns, variant) == wanted)?;
            value::enum_value(
                self.table,
                self.interns,
                ordering_ty,
                index as u32,
                Vec::new(),
            )
        };
        Some([variant("Less")?, variant("Equal")?, variant("Greater")?])
    }

    /// Declines cleanly if a 128-bit limb expression was requested for a value that has no
    /// cached limbs or local name.
    pub(in super::super) fn decline_missing_i128_limbs(
        &self,
        v: ValueId,
    ) -> crate::jir::decline::Decline {
        decline(
            OpClass::Operand,
            format!(
                "128-bit limb value {} has neither a name nor cached limbs",
                v.0
            ),
        )
    }
}

struct InlineI128LaneComplexity {
    nodes: usize,
    temps: usize,
    has_bigint: bool,
}

impl jsast::TryVisit for InlineI128LaneComplexity {
    type Break = ();

    fn visit_expr(&mut self, e: &Expr) -> std::ops::ControlFlow<()> {
        self.nodes += 1;
        match e {
            Expr::BigInt(_) => {
                self.has_bigint = true;
                return std::ops::ControlFlow::Break(());
            }
            Expr::Ident(name) if name == "BigInt" => {
                self.has_bigint = true;
                return std::ops::ControlFlow::Break(());
            }
            Expr::Ident(name) if name.starts_with("$t") => {
                self.temps += 1;
            }
            _ => {}
        }
        jsast::try_walk_expr(self, e)
    }
}

fn should_materialize_inline_i128_lane(expr: &Expr) -> bool {
    if i64_pair::is_trivial(expr) {
        return false;
    }
    let mut visitor = InlineI128LaneComplexity {
        nodes: 0,
        temps: 0,
        has_bigint: false,
    };
    let _ = jsast::TryVisit::visit_expr(&mut visitor, expr);
    !visitor.has_bigint && (visitor.nodes >= 16 || visitor.temps >= 4)
}

fn materialize_inline_i128_lane(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    if cx.opts.is_optimized() && should_materialize_inline_i128_lane(&expr) {
        let (bind, ident) = cx.temp(expr);
        stmts.push(bind);
        ident
    } else {
        expr
    }
}
