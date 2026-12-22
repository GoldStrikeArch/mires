//! Virtual `SentinelResult` and `NicheProduct` flat-ABI op, call, construction,
//! assignment, and return lowering.

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{Op, OpKind, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};

use super::super::call::Lowered;
use super::super::value;
use super::super::{decline, JsCx, Res};
use super::spill_name_of;

fn err_ty_may_hold_object(
    table: &mires_object::jir::types::TypeTable,
    ty: mires_object::jir::semantic::TypeId,
) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return true;
    };
    !(matches!(
        desc.kind,
        mires_object::jir::types::TypeKind::Bool
            | mires_object::jir::types::TypeKind::Char
            | mires_object::jir::types::TypeKind::Integer { .. }
            | mires_object::jir::types::TypeKind::Float(..)
    ) || table.is_primitive_enum(peeled))
}

/// Matches an `Err` arm whose sole observable action is forwarding `ev` straight to
/// `return ($r1 = ev, $se);` (optionally through pure local `ident = cur` copies and `Stmt::Loc`
/// markers), returning the preserved `Stmt::Loc` markers when `$r1` can pass through untouched.
fn match_pure_sentinel_passthrough(
    stmts: &[Stmt],
    ev: &str,
    spill1: &str,
    se_str: &str,
    globals: &std::collections::BTreeSet<String>,
) -> Option<Vec<Stmt>> {
    let mut locs = Vec::new();
    let mut cur: &str = ev;
    let mut seen_return = false;
    for stmt in stmts {
        match stmt {
            Stmt::Loc(loc) => locs.push(Stmt::Loc(loc.clone())),
            _ if seen_return => return None,
            Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(lhs), rhs))
                if matches!(rhs.as_ref(), Expr::Ident(r) if r == cur)
                    && lhs != spill1
                    && !globals.contains(lhs) =>
            {
                cur = lhs.as_str();
            }
            Stmt::Return(Some(Expr::Seq(items))) if items.len() == 2 => {
                let first_ok = matches!(
                    &items[0],
                    Expr::Assign(jsast::AssignTarget::Ident(lhs), rhs)
                        if lhs == spill1 && matches!(rhs.as_ref(), Expr::Ident(r) if r == cur)
                );
                let second_ok = matches!(&items[1], Expr::Ident(s) if s == se_str);
                if first_ok && second_ok {
                    seen_return = true;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    seen_return.then_some(locs)
}

impl<'a> JsCx<'a> {
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches virtual SentinelResult, NicheProduct, ByValueOptRef, VirtualNichePayload, TaggedExpr, and overflow-pair op lowering"
    )]
    pub(super) fn try_sentinel_or_virtual_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if let Some(call_shape) = self.flat_virtual_call_shape(op) {
            return match call_shape {
                super::super::FlatVirtualCallShape::Sentinel(shape) => {
                    self.sentinel_call_stmts(op, shape).map(Some)
                }
                super::super::FlatVirtualCallShape::NicheProduct(shape) => {
                    self.niche_product_call_stmts(op, shape).map(Some)
                }
                super::super::FlatVirtualCallShape::ByValueOptRef(shape) => {
                    self.by_value_opt_ref_call_stmts(op, shape).map(Some)
                }
            };
        }
        if let OpKind::Drop {
            root: Root::Value(v),
            path,
            glue: mires_object::jir::semantic::DropGlue::None,
        } = &op.kind
        {
            if path.is_empty() {
                self.ensure_virtual_carriers();
                if matches!(
                    self.state.special_value(*v),
                    Some(
                        super::super::SpecialValueRepr::VirtualSentinel(_)
                            | super::super::SpecialValueRepr::VirtualNicheProduct(_)
                            | super::super::SpecialValueRepr::VirtualByValueOptRef(_)
                    )
                ) {
                    return Ok(Some(Vec::new()));
                }
            }
            return Ok(None);
        }
        let Some(result) = op.result else {
            return Ok(None);
        };
        self.ensure_virtual_carriers();
        if !self.state.has_special_values() {
            return Ok(None);
        }
        match self.state.special_value(result) {
            Some(super::super::SpecialValueRepr::VirtualSentinel(vs)) => match &vs.rep {
                super::super::VirtualSentinelRep::InlineAlias(_)
                | super::super::VirtualSentinelRep::InlineConstruct => return Ok(Some(Vec::new())),
                super::super::VirtualSentinelRep::Slot {
                    lane_vars, err_var, ..
                } => match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) => {
                        let lane_vars = lane_vars.clone();
                        let err_var = err_var.clone();
                        let shares_err = vs.shape.shares_err_slot();
                        return self
                            .emit_assign_virtual_sentinel(
                                &lane_vars,
                                err_var.as_deref(),
                                shares_err,
                                *src,
                            )
                            .map(Some);
                    }
                    OpKind::Aggregate { .. }
                    | OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { .. }) => {
                        let lane_vars = lane_vars.clone();
                        let err_var = err_var.clone();
                        let shape = vs.shape.clone();
                        return self
                            .emit_construct_virtual_sentinel(
                                &lane_vars,
                                err_var.as_deref(),
                                &shape,
                                op,
                            )
                            .map(Some);
                    }
                    _ => {}
                },
            },
            Some(super::super::SpecialValueRepr::VirtualNicheProduct(vnp)) => match &vnp.rep {
                super::super::VirtualNicheProductRep::InlineAlias(_)
                | super::super::VirtualNicheProductRep::InlineConstruct => {
                    return Ok(Some(Vec::new()));
                }
                super::super::VirtualNicheProductRep::Slot { lane_vars } => match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) => {
                        let lane_vars = lane_vars.clone();
                        return self
                            .emit_assign_virtual_niche_product(&lane_vars, *src)
                            .map(Some);
                    }
                    OpKind::Aggregate { .. }
                    | OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { .. }) => {
                        let lane_vars = lane_vars.clone();
                        let shape = vnp.shape.clone();
                        return self
                            .emit_construct_virtual_niche_product(&lane_vars, &shape, op)
                            .map(Some);
                    }
                    _ => {}
                },
            },
            Some(super::super::SpecialValueRepr::VirtualByValueOptRef(vb)) => match &vb.rep {
                super::super::VirtualByValueOptRefRep::InlineAlias(_)
                | super::super::VirtualByValueOptRefRep::InlineConstruct => {
                    return Ok(Some(Vec::new()));
                }
                super::super::VirtualByValueOptRefRep::Slot { val_var } => match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) => {
                        let val_var = val_var.clone();
                        return self
                            .emit_assign_virtual_by_value_opt_ref(&val_var, *src)
                            .map(Some);
                    }
                    OpKind::Aggregate { .. }
                    | OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { .. }) => {
                        let val_var = val_var.clone();
                        let shape = vb.shape;
                        return self
                            .emit_construct_virtual_by_value_opt_ref(&val_var, shape, op)
                            .map(Some);
                    }
                    _ => {}
                },
            },
            Some(super::super::SpecialValueRepr::VirtualNichePayload) => {
                if let OpKind::Field { base, .. } = &op.kind {
                    let resolved_np = self.resolve_virtual_niche_product(*base);
                    let source = if let Some(vnp) = self.virtual_niche_product(resolved_np) {
                        if let super::super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep {
                            Some((lane_vars, vnp.shape.payload))
                        } else {
                            None
                        }
                    } else {
                        let resolved_s = self.resolve_virtual_sentinel(*base);
                        self.virtual_sentinel(resolved_s).and_then(|vs| {
                            if let (
                                crate::plan::abi_flat::SentinelOkPayload::Multi { payload, .. },
                                super::super::VirtualSentinelRep::Slot { lane_vars, .. },
                            ) = (vs.shape.ok_payload, vs.rep)
                            {
                                Some((lane_vars, payload))
                            } else {
                                None
                            }
                        })
                    };
                    if let Some((lane_vars, payload)) = source {
                        let primary = self
                            .name_of(result)
                            .ok_or_else(|| {
                                decline(
                                    OpClass::Place,
                                    "virtual niche payload unwrap has no local name",
                                )
                            })?
                            .to_owned();
                        let mut dst_lanes = Vec::with_capacity(lane_vars.len());
                        dst_lanes.push(primary);
                        for _ in 1..lane_vars.len() {
                            dst_lanes.push(self.alloc_temp());
                        }
                        let mut stmts = Vec::with_capacity(lane_vars.len());
                        for (dst, src) in dst_lanes.iter().zip(lane_vars.iter()) {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(dst.clone()),
                                jsast::id(src.clone()),
                            ));
                        }
                        let lane_exprs = dst_lanes.into_iter().map(jsast::id).collect();
                        let Some(virt_expr) = value::niche_payload_value(
                            self.table,
                            self.interns,
                            &payload,
                            lane_exprs,
                        ) else {
                            return Err(decline(
                                OpClass::Place,
                                "virtual niche payload rebuild failed",
                            ));
                        };
                        self.bind_tagged_expr(result, virt_expr);
                        return Ok(Some(stmts));
                    }
                }
            }
            _ => {}
        }
        // A tagged result is a virtual canonical object backed by captured scalar locals. Its
        // admission proof permits only field/discriminant reads and Move/Copy aliases leading to
        // those reads or another prepared direct call, so cloning the description would add an
        // `Object.assign` with no observable copy semantics. Propagate the virtual description
        // instead; a true escape was refused by the ABI planner and never reaches this path.
        if let (Some(result), OpKind::Move(source) | OpKind::Copy(source)) = (op.result, &op.kind) {
            match self.state.special_value(*source) {
                Some(super::super::SpecialValueRepr::TaggedExpr(value)) => {
                    let value = value.clone();
                    self.bind_tagged_expr(result, value);
                    return Ok(Some(Vec::new()));
                }
                Some(super::super::SpecialValueRepr::I64Overflow { pair, ovf }) => {
                    let (pair, ovf) = (pair.clone(), ovf.clone());
                    self.state.bind_i64_overflow(result, pair, ovf);
                    return Ok(Some(Vec::new()));
                }
                Some(super::super::SpecialValueRepr::I128Overflow(boxed)) => {
                    let (limbs, ovf) = (boxed.0.clone(), boxed.1.clone());
                    self.state.bind_i128_overflow(result, limbs, ovf);
                    return Ok(Some(Vec::new()));
                }
                _ => {}
            }
        }
        if let (
            Some(result),
            OpKind::Field {
                base,
                variant: None,
                field,
            },
        ) = (op.result, &op.kind)
        {
            if let Some((pair, ovf)) = self
                .state
                .i64_overflow(*base)
                .map(|(pair, ovf)| (pair.clone(), ovf.clone()))
            {
                return match field {
                    0 => self
                        .bind_i64_pair_result(result, Vec::new(), pair)
                        .map(Some),
                    1 => self
                        .bind_scalar_result(result, Vec::new(), ovf, false)
                        .map(Some),
                    _ => Err(decline(
                        OpClass::Place,
                        format!("field {field} of an i64 overflow pair"),
                    )),
                };
            }
            if let Some((limbs, ovf)) = self
                .state
                .i128_overflow(*base)
                .map(|(limbs, ovf)| (limbs.clone(), ovf.clone()))
            {
                return match field {
                    0 => self
                        .bind_i128_limbs_result(result, Vec::new(), limbs)
                        .map(Some),
                    1 => self
                        .bind_scalar_result(result, Vec::new(), ovf, false)
                        .map(Some),
                    _ => Err(decline(
                        OpClass::Place,
                        format!("field {field} of an i128 overflow pair"),
                    )),
                };
            }
        }
        Ok(None)
    }

    /// Lowers a direct call to a `SentinelResult` callee: captures into a virtual `(lanes..., err)`
    /// slot on the fast unboxed path (or defers `$r1` capture to the switch `Err` branch),
    /// materializes canonical `{ TAG, ... }` at escaping call sites, or clears object-holding
    /// spill registers when the result is discarded.
    #[expect(
        clippy::too_many_lines,
        reason = "handles virtual (deferred, single, shared-2-lane, multi-lane), escaping, and discarded SentinelResult call sites"
    )]
    fn sentinel_call_stmts(
        &mut self,
        op: &Op,
        shape: &crate::plan::abi_flat::SentinelResultShape,
    ) -> Res<Vec<Stmt>> {
        use crate::plan::abi_flat::SentinelOkPayload;

        let (mut out, call_expr) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            _ => {
                return Err(decline(
                    OpClass::Call,
                    "sentinel result call did not produce a JS call expression",
                ));
            }
        };
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Call,
                "sentinel result call missing sentinel error binding",
            ));
        };
        if let Some(result) = op.result {
            if let Some(vs) = self.virtual_sentinel(result) {
                let super::super::VirtualSentinelRep::Slot {
                    lane_vars,
                    err_var,
                    deferred_err,
                } = &vs.rep
                else {
                    return Err(decline(
                        OpClass::Call,
                        "virtual sentinel call result has no backing slot",
                    ));
                };
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane_vars[0].clone()),
                    call_expr,
                ));
                if *deferred_err {
                    return Ok(out);
                }
                match &shape.ok_payload {
                    SentinelOkPayload::Zst | SentinelOkPayload::Single { .. } => {
                        if shape.err_field.is_some() {
                            let spill_name = spill_name_of(self.spills(), 1);
                            let mut err_stmts = Vec::with_capacity(2);
                            if let Some(ev) = err_var {
                                err_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(ev.clone()),
                                    jsast::id(spill_name.clone()),
                                ));
                            }
                            err_stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(spill_name),
                                jsast::undefined(),
                            ));
                            out.push(jsast::if_(
                                jsast::binary(BinOp::StrictEq, jsast::id(lane_vars[0].clone()), se),
                                err_stmts,
                            ));
                        }
                    }
                    SentinelOkPayload::Multi { payload, .. } => {
                        let k = payload.fields();
                        let ok_may_hold =
                            value::niche_payload_lane_may_hold_object(self.table, payload);
                        let err_may_hold = shape
                            .err_field
                            .is_some_and(|(_, ty)| err_ty_may_hold_object(self.table, ty));
                        if shape.shares_err_slot() {
                            let spill1 = spill_name_of(self.spills(), 1);
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(lane_vars[1].clone()),
                                jsast::id(spill1.clone()),
                            ));
                            if ok_may_hold.get(1).copied().unwrap_or(false) || err_may_hold {
                                out.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(spill1),
                                    jsast::undefined(),
                                ));
                            }
                        } else if shape.err_field.is_some() {
                            let spill1 = spill_name_of(self.spills(), 1);
                            let mut err_stmts = Vec::with_capacity(2);
                            if let Some(ev) = err_var {
                                err_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(ev.clone()),
                                    jsast::id(spill1.clone()),
                                ));
                            }
                            err_stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(spill1),
                                jsast::undefined(),
                            ));
                            let mut ok_stmts = Vec::with_capacity((k as usize - 1) * 2);
                            for idx in 1..k {
                                let sp = spill_name_of(self.spills(), idx);
                                ok_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(lane_vars[idx as usize].clone()),
                                    jsast::id(sp.clone()),
                                ));
                                if ok_may_hold.get(idx as usize).copied().unwrap_or(false) {
                                    ok_stmts.push(jsast::assign_stmt(
                                        jsast::AssignTarget::ident(sp),
                                        jsast::undefined(),
                                    ));
                                }
                            }
                            out.push(jsast::if_else(
                                jsast::binary(BinOp::StrictEq, jsast::id(lane_vars[0].clone()), se),
                                err_stmts,
                                ok_stmts,
                            ));
                        } else {
                            let mut ok_stmts = Vec::with_capacity((k as usize - 1) * 2);
                            for idx in 1..k {
                                let sp = spill_name_of(self.spills(), idx);
                                ok_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(lane_vars[idx as usize].clone()),
                                    jsast::id(sp.clone()),
                                ));
                                if ok_may_hold.get(idx as usize).copied().unwrap_or(false) {
                                    ok_stmts.push(jsast::assign_stmt(
                                        jsast::AssignTarget::ident(sp),
                                        jsast::undefined(),
                                    ));
                                }
                            }
                            if !ok_stmts.is_empty() {
                                out.push(jsast::if_(
                                    jsast::binary(
                                        BinOp::StrictNe,
                                        jsast::id(lane_vars[0].clone()),
                                        se,
                                    ),
                                    ok_stmts,
                                ));
                            }
                        }
                    }
                }
                return Ok(out);
            }
            let dst = if self.is_inline(result) {
                let tmp_out = self.alloc_temp();
                self.cache_expr(result, jsast::id(tmp_out.clone()));
                Some(tmp_out)
            } else {
                self.name_of(result).map(str::to_owned)
            };
            if let Some(dst) = dst {
                match &shape.ok_payload {
                    SentinelOkPayload::Zst | SentinelOkPayload::Single { .. } => {
                        let is_err_box = matches!(
                            self.table.enum_repr(self.table.peeled(shape.ty)),
                            Some(mires_object::jir::types::EnumRepr::Specialized(
                                mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
                            ))
                        );
                        if is_err_box {
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(dst.clone()),
                                call_expr,
                            ));
                            let spill_name =
                                shape.err_field.map(|_| spill_name_of(self.spills(), 1));
                            let err_obj = self.build_canonical_sentinel_variant(
                                shape,
                                shape.err_variant,
                                spill_name.as_deref().map(jsast::id),
                            )?;
                            let mut then_stmts = vec![jsast::assign_stmt(
                                jsast::AssignTarget::ident(dst.clone()),
                                err_obj,
                            )];
                            if let Some(spill_name) = spill_name {
                                then_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(spill_name),
                                    jsast::undefined(),
                                ));
                            }
                            out.push(jsast::if_(
                                jsast::binary(BinOp::StrictEq, jsast::id(dst), se),
                                then_stmts,
                            ));
                            return Ok(out);
                        }
                        let (bind, raw_id) = self.temp(call_expr);
                        out.push(bind);
                        let ok_obj = self.build_canonical_sentinel_variant(
                            shape,
                            shape.ok_variant,
                            shape.ok_payload.field().map(|_| raw_id.clone()),
                        )?;
                        let spill_name = shape.err_field.map(|_| spill_name_of(self.spills(), 1));
                        let err_obj = self.build_canonical_sentinel_variant(
                            shape,
                            shape.err_variant,
                            spill_name.as_deref().map(jsast::id),
                        )?;
                        let mut then_stmts = vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(dst.clone()),
                            err_obj,
                        )];
                        if let Some(spill_name) = spill_name {
                            then_stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(spill_name),
                                jsast::undefined(),
                            ));
                        }
                        let else_stmts =
                            vec![jsast::assign_stmt(jsast::AssignTarget::ident(dst), ok_obj)];
                        out.push(jsast::if_else(
                            jsast::binary(BinOp::StrictEq, raw_id, se),
                            then_stmts,
                            else_stmts,
                        ));
                        return Ok(out);
                    }
                    SentinelOkPayload::Multi { payload, .. } => {
                        let k = payload.fields();
                        let ok_may_hold =
                            value::niche_payload_lane_may_hold_object(self.table, payload);
                        let (bind, raw_id) = self.temp(call_expr);
                        out.push(bind);
                        let spill1 = shape.err_field.map(|_| spill_name_of(self.spills(), 1));
                        let err_obj = self.build_canonical_sentinel_variant(
                            shape,
                            shape.err_variant,
                            spill1.as_deref().map(jsast::id),
                        )?;
                        let mut then_stmts = vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(dst.clone()),
                            err_obj,
                        )];
                        if let Some(sp) = spill1 {
                            then_stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(sp),
                                jsast::undefined(),
                            ));
                        }
                        let mut else_stmts = Vec::with_capacity((k as usize) * 2);
                        let mut lanes = Vec::with_capacity(k as usize);
                        lanes.push(raw_id.clone());
                        for idx in 1..k {
                            let sp = spill_name_of(self.spills(), idx);
                            let (bind_lane, lane_id) = self.temp(jsast::id(sp.clone()));
                            else_stmts.push(bind_lane);
                            if ok_may_hold.get(idx as usize).copied().unwrap_or(false) {
                                else_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(sp),
                                    jsast::undefined(),
                                ));
                            }
                            lanes.push(lane_id);
                        }
                        let Some(ok_payload_expr) = value::niche_payload_canonical_value(
                            self.table,
                            self.interns,
                            payload,
                            lanes,
                            self.opts.is_optimized(),
                        ) else {
                            return Err(decline(
                                OpClass::Call,
                                "sentinel multi-lane canonical ok payload materialization failed",
                            ));
                        };
                        let ok_obj = self.build_canonical_sentinel_variant(
                            shape,
                            shape.ok_variant,
                            Some(ok_payload_expr),
                        )?;
                        else_stmts
                            .push(jsast::assign_stmt(jsast::AssignTarget::ident(dst), ok_obj));
                        out.push(jsast::if_else(
                            jsast::binary(BinOp::StrictEq, raw_id, se),
                            then_stmts,
                            else_stmts,
                        ));
                        return Ok(out);
                    }
                }
            }
        }
        // Discarded result: clear any object-holding spill registers so GC does not retain values.
        match &shape.ok_payload {
            SentinelOkPayload::Zst | SentinelOkPayload::Single { .. } => {
                if shape.err_field.is_some() {
                    let spill_name = spill_name_of(self.spills(), 1);
                    out.push(jsast::if_(
                        jsast::binary(BinOp::StrictEq, call_expr, se),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(spill_name),
                            jsast::undefined(),
                        )],
                    ));
                } else {
                    out.push(jsast::expr_stmt(call_expr));
                }
            }
            SentinelOkPayload::Multi { payload, .. } => {
                let k = payload.fields();
                let ok_may_hold = value::niche_payload_lane_may_hold_object(self.table, payload);
                let err_may_hold = shape
                    .err_field
                    .is_some_and(|(_, ty)| err_ty_may_hold_object(self.table, ty));
                if shape.err_field.is_some() {
                    out.push(jsast::expr_stmt(call_expr));
                    for idx in 1..k {
                        let needs_clear = ok_may_hold.get(idx as usize).copied().unwrap_or(false)
                            || (idx == 1 && err_may_hold);
                        if needs_clear {
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(spill_name_of(self.spills(), idx)),
                                jsast::undefined(),
                            ));
                        }
                    }
                } else {
                    let clear_stmts: Vec<Stmt> = (1..k)
                        .filter(|idx| ok_may_hold.get(*idx as usize).copied().unwrap_or(false))
                        .map(|idx| {
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident(spill_name_of(self.spills(), idx)),
                                jsast::undefined(),
                            )
                        })
                        .collect();
                    if clear_stmts.is_empty() {
                        out.push(jsast::expr_stmt(call_expr));
                    } else {
                        out.push(jsast::if_(
                            jsast::binary(BinOp::StrictNe, call_expr, se),
                            clear_stmts,
                        ));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Rebuilds the canonical `{ TAG, ... }` enum object for one variant of `SentinelResultShape`
    /// at an escaping call site.
    fn build_canonical_sentinel_variant(
        &self,
        shape: &crate::plan::abi_flat::SentinelResultShape,
        variant: u32,
        payload: Option<Expr>,
    ) -> Res<Expr> {
        let variants = value::enum_variants(self.table, shape.ty);
        let Some(vdesc) = variants.get(variant as usize) else {
            return Err(decline(
                OpClass::Call,
                "sentinel result variant out of range",
            ));
        };
        let active_field = if variant == shape.ok_variant {
            shape.ok_payload.field()
        } else {
            shape.err_field.map(|(f, _)| f)
        };
        let mut entries = Vec::with_capacity(vdesc.fields.len());
        let mut payload = payload;
        for (fi, field) in vdesc.fields.iter().enumerate() {
            if matches!(field.key, mires_object::jir::types::FieldKey::Transparent) {
                continue;
            }
            let key = match self.field_key(field.key, OpClass::Call)? {
                super::super::ResolvedFieldKey::Name(name) => name.to_owned(),
                super::super::ResolvedFieldKey::Index(i) => i.to_string(),
                super::super::ResolvedFieldKey::Transparent => unreachable!(),
            };
            let expr = if active_field == Some(fi as u32) {
                payload.take().unwrap_or_else(jsast::undefined)
            } else {
                jsast::undefined()
            };
            entries.push((key, expr));
        }
        let expr = value::enum_value(self.table, self.interns, shape.ty, variant, entries)
            .ok_or_else(|| {
                decline(
                    OpClass::Call,
                    "sentinel result canonical materialization failed",
                )
            })?;
        Ok(if self.opts.is_optimized() {
            value::pad_uniform_int_tag_expr(
                self.table,
                self.interns,
                self.table.peeled(shape.ty),
                expr,
            )
        } else {
            expr
        })
    }

    /// Extracts `(is_ok, payload_expr)` from a virtual `Aggregate` or `Const(Variant)` op.
    fn extract_sentinel_construct(
        &mut self,
        shape: &crate::plan::abi_flat::SentinelResultShape,
        op: &Op,
    ) -> Res<(bool, Option<Expr>)> {
        match &op.kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if *variant == shape.ok_variant {
                    let expr = match shape.ok_payload.field() {
                        Some(fi) => Some(self.expr_of(fields[fi as usize])?),
                        None => None,
                    };
                    Ok((true, expr))
                } else if *variant == shape.err_variant {
                    let expr = match shape.err_field {
                        Some((fi, _)) => Some(self.expr_of(fields[fi as usize])?),
                        None => None,
                    };
                    Ok((false, expr))
                } else {
                    Err(decline(
                        OpClass::Rvalue,
                        "sentinel result aggregate variant out of range",
                    ))
                }
            }
            OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { variant, fields }) => {
                if variant.as_u32() == shape.ok_variant {
                    let expr = match shape.ok_payload.field() {
                        Some(fi) => {
                            let Some(fdesc) = self.table.field(
                                shape.ty,
                                Some(mires_object::jir::types::VariantIdx(shape.ok_variant)),
                                mires_object::jir::types::FieldIdx(fi),
                            ) else {
                                return Err(decline(
                                    OpClass::Constant,
                                    "sentinel result constant ok field descriptor missing",
                                ));
                            };
                            Some(self.const_expr(&fields[fi as usize], fdesc.ty)?)
                        }
                        None => None,
                    };
                    Ok((true, expr))
                } else if variant.as_u32() == shape.err_variant {
                    let expr = match shape.err_field {
                        Some((fi, fty)) => Some(self.const_expr(&fields[fi as usize], fty)?),
                        None => None,
                    };
                    Ok((false, expr))
                } else {
                    Err(decline(
                        OpClass::Constant,
                        "sentinel result constant variant out of range",
                    ))
                }
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "expected Aggregate or Const(Variant) for virtual sentinel construct",
            )),
        }
    }

    /// Writes a constructed `Ok(v)` / `Err(e)` directly into virtual sentinel slot `(dst_lanes, dst_err)`.
    fn emit_construct_virtual_sentinel(
        &mut self,
        dst_lanes: &[String],
        dst_err: Option<&str>,
        shape: &crate::plan::abi_flat::SentinelResultShape,
        op: &Op,
    ) -> Res<Vec<Stmt>> {
        use crate::plan::abi_flat::SentinelOkPayload;

        let (is_ok, payload) = self.extract_sentinel_construct(shape, op)?;
        if is_ok {
            match &shape.ok_payload {
                SentinelOkPayload::Zst | SentinelOkPayload::Single { .. } => {
                    Ok(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_lanes[0].clone()),
                        payload.unwrap_or_else(jsast::undefined),
                    )])
                }
                SentinelOkPayload::Multi {
                    payload: niche_payload,
                    ..
                } => {
                    let Some(payload_expr) = payload else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual sentinel multi-lane Ok construct missing payload",
                        ));
                    };
                    let Some(keys) =
                        value::niche_payload_keys(self.table, self.interns, niche_payload)
                    else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual sentinel multi-lane construct has an unprintable payload shape",
                        ));
                    };
                    let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
                    let (setup, payload_expr) = self.reread(payload_expr, &reads);
                    let Some(mut lanes) = value::niche_payload_lanes(
                        self.table,
                        self.interns,
                        niche_payload,
                        payload_expr,
                    ) else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual sentinel multi-lane construct lanes do not agree with its type",
                        ));
                    };
                    if lanes.len() != dst_lanes.len() {
                        return Err(decline(
                            OpClass::Rvalue,
                            "virtual sentinel multi-lane count mismatch",
                        ));
                    }
                    let mut stmts =
                        Vec::with_capacity(usize::from(setup.is_some()) + lanes.len() * 2);
                    if let Some(setup) = setup {
                        stmts.push(jsast::expr_stmt(setup));
                    }
                    for j in 1..lanes.len() {
                        if dst_lanes[..j]
                            .iter()
                            .any(|d| super::super::ast_util::expr_mentions_ident(&lanes[j], d))
                        {
                            let tmp = self.alloc_temp();
                            let expr = std::mem::replace(&mut lanes[j], jsast::id(tmp.clone()));
                            stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(tmp), expr));
                        }
                    }
                    for (dst, lane) in dst_lanes.iter().zip(lanes) {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(dst.clone()),
                            lane,
                        ));
                    }
                    Ok(stmts)
                }
            }
        } else {
            let Some(se) = self.sentinel_err_expr() else {
                return Err(decline(
                    OpClass::Rvalue,
                    "virtual sentinel construct missing sentinel error binding",
                ));
            };
            let mut stmts = Vec::with_capacity(2);
            // Write `dst_err` before setting `dst_lanes[0] = $se` so `err_expr` can safely read
            // `dst_lanes[0]` without clobbering.
            if let (Some(de), Some(err_expr)) = (dst_err, payload) {
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(de), err_expr));
            }
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(dst_lanes[0].clone()),
                se,
            ));
            Ok(stmts)
        }
    }

    /// Copies a virtual sentinel value `src` into `(dst_lanes, dst_err)`.
    pub(super) fn emit_assign_virtual_sentinel(
        &mut self,
        dst_lanes: &[String],
        dst_err: Option<&str>,
        shares_err_slot: bool,
        src: ValueId,
    ) -> Res<Vec<Stmt>> {
        let resolved = self.resolve_virtual_sentinel(src);
        let Some(vs) = self.virtual_sentinel(resolved) else {
            return Err(decline(
                OpClass::Terminator,
                "virtual sentinel assignment source is not virtual",
            ));
        };
        match vs.rep {
            super::super::VirtualSentinelRep::InlineConstruct => {
                let Some(def) = self.def_of(resolved) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "inline virtual sentinel construct has no defining op",
                    ));
                };
                self.emit_construct_virtual_sentinel(dst_lanes, dst_err, &vs.shape, def)
            }
            super::super::VirtualSentinelRep::Slot {
                lane_vars, err_var, ..
            } => {
                let mut stmts = Vec::with_capacity(dst_lanes.len() + 1);
                for (dst, src_var) in dst_lanes.iter().zip(lane_vars.iter()) {
                    if dst != src_var {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(dst.clone()),
                            jsast::id(src_var.clone()),
                        ));
                    }
                }
                if !shares_err_slot {
                    if let (Some(de), Some(se)) = (dst_err, err_var.as_deref()) {
                        if de != se {
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(de),
                                jsast::id(se),
                            ));
                        }
                    }
                }
                Ok(stmts)
            }
            super::super::VirtualSentinelRep::InlineAlias(_) => unreachable!("resolved above"),
        }
    }

    /// Parks the pending return payload for a callee returning `SentinelResultShape`.
    pub(super) fn prepare_sentinel_return(
        &mut self,
        v: ValueId,
        shape: crate::plan::abi_flat::SentinelResultShape,
    ) -> Res<super::super::PendingSentinelReturn> {
        use crate::plan::abi_flat::SentinelOkPayload;

        if let Some(vs) = self.virtual_sentinel(v) {
            if vs.shape == shape {
                let resolved = self.resolve_virtual_sentinel(v);
                let vs = self.virtual_sentinel(resolved).expect("checked");
                return match vs.rep {
                    super::super::VirtualSentinelRep::InlineConstruct => {
                        let Some(def) = self.def_of(resolved) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "inline sentinel return construct has no defining op",
                            ));
                        };
                        let (is_ok, payload) = self.extract_sentinel_construct(&shape, def)?;
                        if is_ok {
                            match shape.ok_payload {
                                SentinelOkPayload::Zst | SentinelOkPayload::Single { .. } => {
                                    Ok(super::super::PendingSentinelReturn::OkSingle(
                                        payload.unwrap_or_else(jsast::undefined),
                                    ))
                                }
                                SentinelOkPayload::Multi {
                                    payload: niche_payload,
                                    ..
                                } => {
                                    let Some(expr) = payload else {
                                        return Err(decline(
                                            OpClass::Terminator,
                                            "multi-lane sentinel Ok return missing payload",
                                        ));
                                    };
                                    Ok(super::super::PendingSentinelReturn::OkMulti {
                                        expr,
                                        payload: niche_payload,
                                    })
                                }
                            }
                        } else {
                            Ok(super::super::PendingSentinelReturn::Err(payload))
                        }
                    }
                    super::super::VirtualSentinelRep::Slot {
                        lane_vars, err_var, ..
                    } => Ok(super::super::PendingSentinelReturn::Virtual {
                        lanes: lane_vars.into_iter().map(jsast::id).collect(),
                        err: err_var.map(jsast::id),
                        shares_err_slot: shape.shares_err_slot(),
                    }),
                    super::super::VirtualSentinelRep::InlineAlias(_) => {
                        unreachable!("resolved above")
                    }
                };
            }
        }
        Ok(super::super::PendingSentinelReturn::Canonical {
            value: self.expr_of(v)?,
            shape,
        })
    }

    fn guard_not_sentinel(&mut self, expr: Expr, se: &Expr, detail: &str) -> Expr {
        if !dynamic_witness::enabled() || matches!(expr, Expr::Undefined) {
            return expr;
        }
        let (val_expr, bind_opt) = if matches!(expr, Expr::Ident(_)) {
            (expr, None)
        } else {
            let tmp = self.alloc_temp();
            let assign = jsast::assign(jsast::AssignTarget::ident(tmp.clone()), expr);
            (jsast::id(tmp), Some(assign))
        };
        let check = dynamic_witness::js_shadow_abort_expr(
            WitnessPass::AbiFlat,
            detail,
            jsast::binary(BinOp::StrictNe, val_expr.clone(), se.clone()),
        );
        let mut seq = Vec::with_capacity(3);
        if let Some(bind) = bind_opt {
            seq.push(bind);
        }
        seq.push(check);
        seq.push(val_expr);
        jsast::seq(seq)
    }

    /// Emits `return` for a callee returning `SentinelResultShape`.
    pub(super) fn emit_sentinel_return(
        &mut self,
        pending: super::super::PendingSentinelReturn,
    ) -> Res<Stmt> {
        use crate::plan::abi_flat::SentinelOkPayload;

        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Terminator,
                "sentinel result return missing sentinel error binding",
            ));
        };
        match pending {
            super::super::PendingSentinelReturn::OkSingle(expr) => {
                if matches!(expr, Expr::Undefined) {
                    Ok(jsast::ret_void())
                } else {
                    let checked = self.guard_not_sentinel(
                        expr,
                        &se,
                        "sentinel Ok payload collided with error sentinel",
                    );
                    Ok(jsast::ret(checked))
                }
            }
            super::super::PendingSentinelReturn::OkMulti { expr, payload } => {
                let Some(keys) = value::niche_payload_keys(self.table, self.interns, &payload)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "multi-lane sentinel Ok return has an unprintable payload shape",
                    ));
                };
                let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
                let (setup, expr) = self.reread(expr, &reads);
                let Some(mut lanes) =
                    value::niche_payload_lanes(self.table, self.interns, &payload, expr)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "multi-lane sentinel Ok return lanes do not agree with its type",
                    ));
                };
                if !lanes.is_empty()
                    && matches!(
                        payload,
                        crate::plan::abi_flat::NichePayloadShape::Product(_)
                    )
                {
                    let lane0 = std::mem::replace(&mut lanes[0], Expr::Undefined);
                    lanes[0] = self.guard_not_sentinel(
                        lane0,
                        &se,
                        "multi-lane sentinel Ok lane0 collided with error sentinel",
                    );
                }
                Ok(jsast::ret(self.emit_flat_lane_return_seq(setup, lanes)))
            }
            super::super::PendingSentinelReturn::Err(Some(err_expr)) => {
                let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                Ok(jsast::ret(jsast::seq(vec![
                    jsast::assign(spill, err_expr),
                    se,
                ])))
            }
            super::super::PendingSentinelReturn::Err(None) => Ok(jsast::ret(se)),
            super::super::PendingSentinelReturn::Virtual {
                lanes,
                err,
                shares_err_slot,
            } => {
                if shares_err_slot {
                    Ok(jsast::ret(self.emit_flat_lane_return_seq(None, lanes)))
                } else if lanes.len() == 1 {
                    let val = lanes.into_iter().next().expect("len == 1");
                    match err {
                        None => Ok(jsast::ret(val)),
                        Some(err_expr) => {
                            let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                            Ok(jsast::ret(jsast::cond(
                                jsast::binary(BinOp::StrictEq, val.clone(), se.clone()),
                                jsast::seq(vec![jsast::assign(spill, err_expr), se]),
                                val,
                            )))
                        }
                    }
                } else {
                    let l0 = lanes[0].clone();
                    let ok_seq = self.emit_flat_lane_return_seq(None, lanes);
                    let err_seq = match err {
                        Some(err_expr) => {
                            let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                            jsast::seq(vec![jsast::assign(spill, err_expr), se.clone()])
                        }
                        None => se.clone(),
                    };
                    Ok(jsast::ret(jsast::cond(
                        jsast::binary(BinOp::StrictEq, l0, se),
                        err_seq,
                        ok_seq,
                    )))
                }
            }
            super::super::PendingSentinelReturn::Canonical { value, shape } => {
                let peeled = self.table.peeled(shape.ty);
                let Some(repr) = self.table.enum_repr(peeled) else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical sentinel return at non-enum type",
                    ));
                };
                let (is_err_ctor, err_tag) = if repr.err_box_variants().is_some() {
                    let Some(ctor) = value::err_box_ctor_expr(self.table) else {
                        return Err(decline(
                            OpClass::Terminator,
                            "canonical sentinel return ErrBox constructor missing",
                        ));
                    };
                    (Some(ctor), None)
                } else {
                    let Some(err_tag) =
                        value::variant_tag(self.table, self.interns, shape.ty, shape.err_variant)
                    else {
                        return Err(decline(
                            OpClass::Terminator,
                            "canonical sentinel return err variant tag missing",
                        ));
                    };
                    (None, Some(err_tag))
                };
                let ok_key = shape
                    .ok_payload
                    .field()
                    .and_then(|f| {
                        self.table.field(
                            shape.ty,
                            Some(mires_object::jir::types::VariantIdx(shape.ok_variant)),
                            mires_object::jir::types::FieldIdx(f),
                        )
                    })
                    .map(|fd| fd.key);
                let err_key = shape
                    .err_field
                    .and_then(|(f, _)| {
                        self.table.field(
                            shape.ty,
                            Some(mires_object::jir::types::VariantIdx(shape.err_variant)),
                            mires_object::jir::types::FieldIdx(f),
                        )
                    })
                    .map(|fd| fd.key);
                let mut read_names = if is_err_ctor.is_some() {
                    Vec::new()
                } else {
                    vec![value::TAG.to_owned()]
                };
                for key in ok_key.into_iter().chain(err_key) {
                    if let mires_object::jir::types::FieldKey::Name(id) = key {
                        if let Some(s) = self.interns.str(id) {
                            read_names.push(s.to_owned());
                        }
                    }
                }
                let reads: Vec<&str> = read_names.iter().map(String::as_str).collect();
                let (setup, v) = self.reread(value, &reads);
                let is_err = match (is_err_ctor, err_tag) {
                    (Some(ctor), _) => jsast::binary(BinOp::Instanceof, v.clone(), ctor),
                    (None, Some(err_tag)) => {
                        jsast::binary(BinOp::StrictEq, value::tag_expr(repr, v.clone()), err_tag)
                    }
                    (None, None) => unreachable!(),
                };
                let err_branch = match err_key {
                    Some(key) => {
                        let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                        jsast::seq(vec![
                            jsast::assign(spill, value::field_expr(self.interns, v.clone(), key)),
                            se.clone(),
                        ])
                    }
                    None => se.clone(),
                };
                let ok_branch = match (&shape.ok_payload, ok_key) {
                    (SentinelOkPayload::Zst, _) | (_, None) => jsast::undefined(),
                    (SentinelOkPayload::Single { .. }, Some(key)) => {
                        let raw_ok = value::field_expr(self.interns, v, key);
                        self.guard_not_sentinel(
                            raw_ok,
                            &se,
                            "canonical sentinel Ok payload collided with error sentinel",
                        )
                    }
                    (SentinelOkPayload::Multi { payload, .. }, Some(key)) => {
                        let raw_ok = value::field_expr(self.interns, v, key);
                        let Some(ok_keys) =
                            value::niche_payload_keys(self.table, self.interns, payload)
                        else {
                            return Err(decline(
                                OpClass::Terminator,
                                "canonical multi-lane sentinel return has an unprintable payload",
                            ));
                        };
                        let ok_reads: Vec<&str> = ok_keys.iter().map(String::as_str).collect();
                        let (ok_setup, ok_val) = self.reread(raw_ok, &ok_reads);
                        let Some(mut lanes) =
                            value::niche_payload_lanes(self.table, self.interns, payload, ok_val)
                        else {
                            return Err(decline(
                                OpClass::Terminator,
                                "canonical multi-lane sentinel return lanes mismatch",
                            ));
                        };
                        if !lanes.is_empty()
                            && matches!(
                                payload,
                                crate::plan::abi_flat::NichePayloadShape::Product(_)
                            )
                        {
                            let lane0 = std::mem::replace(&mut lanes[0], Expr::Undefined);
                            lanes[0] = self.guard_not_sentinel(
                                lane0,
                                &se,
                                "canonical multi-lane sentinel Ok lane0 collided with error sentinel",
                            );
                        }
                        self.emit_flat_lane_return_seq(ok_setup, lanes)
                    }
                };
                let body = jsast::cond(is_err, err_branch, ok_branch);
                Ok(jsast::ret(match setup {
                    Some(setup) => jsast::seq(vec![setup, body]),
                    None => body,
                }))
            }
        }
    }

    /// Injects deferred `$r1` capture/clear at the top of a `Switch` `Err` arm for a
    /// `DeferredErrCapture` sentinel call, or collapses a pure `?` pass-through arm (`return ($r1 =
    /// err, $se)`) directly into `return $se;` since `$r1` already holds the error.
    pub(super) fn apply_deferred_sentinel_err_arm(
        &mut self,
        v: ValueId,
        err_body: &mut Vec<Stmt>,
    ) -> Res<()> {
        let Some(vs) = self.virtual_sentinel(v) else {
            return Ok(());
        };
        let super::super::VirtualSentinelRep::Slot {
            err_var,
            deferred_err: true,
            ..
        } = vs.rep
        else {
            return Ok(());
        };
        let spill1 = spill_name_of(self.spills(), 1);
        let outer_has_sentinel_err = self
            .target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|r| r.sentinel())
            .is_some_and(|s| s.err_field.is_some());
        let se_name = self
            .phase
            .abi()
            .and_then(crate::lower::ActiveAbi::sentinel_err_name)
            .map(mires_object::item::JsName::as_str)
            .map(str::to_owned);

        if outer_has_sentinel_err {
            if let (Some(ev), Some(se_str)) = (err_var.as_deref(), se_name.as_deref()) {
                if let Some(locs) = match_pure_sentinel_passthrough(
                    err_body,
                    ev,
                    &spill1,
                    se_str,
                    &self.plan.globals,
                ) {
                    err_body.clear();
                    err_body.extend(locs);
                    err_body.push(jsast::ret(jsast::id(se_str)));
                    return Ok(());
                }
            }
        }

        let mut prefix = Vec::with_capacity(2);
        if let Some(ev) = err_var {
            prefix.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(ev),
                jsast::id(spill1.clone()),
            ));
        }
        prefix.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(spill1),
            jsast::undefined(),
        ));
        err_body.splice(0..0, prefix);
        Ok(())
    }

    /// Emits a direct `return` statement when `edge` transfers a virtual sentinel (`InlineConstruct`
    /// or any incoming edge of an eliminated trivial `Return(phi)` sentinel block) straight to a
    /// trivial `Return(phi)` block, bypassing the `phi` slot and merge ternary.
    pub(super) fn try_emit_trivial_sentinel_return_edge(
        &mut self,
        edge: crate::lower::plan::EdgeKey,
    ) -> Res<Option<Stmt>> {
        use crate::lower::plan::CopyOperand;
        use mires_jir_ssa::repr::{RBlockId, RTerm};

        let Some(target_shape) = self
            .target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|r| r.sentinel())
            .cloned()
        else {
            return Ok(None);
        };
        let Some(from_blk) = self.func.blocks.get(edge.from) else {
            return Ok(None);
        };
        let Some(&(to_blk, _)) = from_blk.term.edges().get(edge.edge as usize) else {
            return Ok(None);
        };
        if to_blk == RBlockId(0) {
            return Ok(None);
        }
        let Some(tb) = self.func.blocks.get(to_blk) else {
            return Ok(None);
        };
        if !tb.plain_ops.is_empty() || tb.params.len() != 1 {
            return Ok(None);
        }
        let phi = tb.params[0];
        if !matches!(tb.term, RTerm::Return(Some(v)) if v == phi) {
            return Ok(None);
        }
        let Some(copies) = self.plan.copies.get(&edge) else {
            return Ok(None);
        };
        let [copy] = copies.as_slice() else {
            return Ok(None);
        };
        let (CopyOperand::Value(dst), CopyOperand::Value(src_v)) = (copy.dst, copy.src) else {
            return Ok(None);
        };
        if dst != phi {
            return Ok(None);
        }
        if !self
            .virtual_sentinel(phi)
            .is_some_and(|vs| vs.shape == target_shape)
        {
            return Ok(None);
        }
        let resolved_src = self.resolve_virtual_sentinel(src_v);
        let Some(src_vs) = self.virtual_sentinel(resolved_src) else {
            return Ok(None);
        };
        if src_vs.shape != target_shape {
            return Ok(None);
        }
        let should_direct = matches!(
            src_vs.rep,
            super::super::VirtualSentinelRep::InlineConstruct
        ) || self
            .state
            .eliminated_sentinel_return_blocks
            .contains(&to_blk);
        if !should_direct {
            return Ok(None);
        }
        let pending = self.prepare_sentinel_return(src_v, target_shape)?;
        Ok(Some(self.emit_sentinel_return(pending)?))
    }

    /// Lowers a direct call to a `NicheProduct` callee: captures lanes into a virtual slot on the
    /// unboxed path, materializes canonical `none_expr` / rebuilt payload at escaping call sites,
    /// or clears object-holding spill registers on `Some` when the result is discarded.
    fn niche_product_call_stmts(
        &mut self,
        op: &Op,
        shape: &crate::plan::abi_flat::NicheProductResultShape,
    ) -> Res<Vec<Stmt>> {
        let (mut out, call_expr) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            _ => {
                return Err(decline(
                    OpClass::Call,
                    "niche product call did not produce a JS call expression",
                ));
            }
        };
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Call,
                "niche product call missing sentinel error binding",
            ));
        };
        let fields = shape.fields();
        let may_hold_obj = value::niche_payload_lane_may_hold_object(self.table, &shape.payload);
        if let Some(result) = op.result {
            if let Some(vnp) = self.virtual_niche_product(result) {
                let super::super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep else {
                    return Err(decline(
                        OpClass::Call,
                        "virtual niche product call result has no backing slot",
                    ));
                };
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane_vars[0].clone()),
                    call_expr,
                ));
                let mut some_stmts = Vec::with_capacity((fields as usize - 1) * 2);
                for index in 1..fields {
                    let spill_name = spill_name_of(self.spills(), index);
                    some_stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(lane_vars[index as usize].clone()),
                        jsast::id(spill_name.clone()),
                    ));
                    if may_hold_obj.get(index as usize).copied().unwrap_or(false) {
                        some_stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(spill_name),
                            jsast::undefined(),
                        ));
                    }
                }
                if !some_stmts.is_empty() {
                    out.push(jsast::if_(
                        jsast::binary(BinOp::StrictNe, jsast::id(lane_vars[0].clone()), se),
                        some_stmts,
                    ));
                }
                return Ok(out);
            }
            let dst = if self.is_inline(result) {
                let tmp_out = self.alloc_temp();
                self.cache_expr(result, jsast::id(tmp_out.clone()));
                Some(tmp_out)
            } else {
                self.name_of(result).map(str::to_owned)
            };
            if let Some(dst) = dst {
                let peeled = self.table.peeled(shape.ty);
                let Some(repr) = self.table.enum_repr(peeled) else {
                    return Err(decline(
                        OpClass::Call,
                        "niche product canonical materialization at non-enum type",
                    ));
                };
                let Some(none_expr) = value::niche_none_expr(self.table, repr) else {
                    return Err(decline(
                        OpClass::Call,
                        "niche product canonical materialization missing none expression",
                    ));
                };
                let (bind, raw_id) = self.temp(call_expr);
                out.push(bind);
                let then_stmts = vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst.clone()),
                    none_expr,
                )];
                let mut else_stmts = Vec::with_capacity((fields as usize) * 2);
                let mut lanes = Vec::with_capacity(fields as usize);
                lanes.push(raw_id.clone());
                for index in 1..fields {
                    let spill_name = spill_name_of(self.spills(), index);
                    let (bind_lane, lane_id) = self.temp(jsast::id(spill_name.clone()));
                    else_stmts.push(bind_lane);
                    if may_hold_obj.get(index as usize).copied().unwrap_or(false) {
                        else_stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(spill_name),
                            jsast::undefined(),
                        ));
                    }
                    lanes.push(lane_id);
                }
                let Some(some_obj) = value::niche_payload_canonical_value(
                    self.table,
                    self.interns,
                    &shape.payload,
                    lanes,
                    self.opts.is_optimized(),
                ) else {
                    return Err(decline(
                        OpClass::Call,
                        "niche product canonical payload materialization failed",
                    ));
                };
                else_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst),
                    some_obj,
                ));
                out.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, raw_id, se),
                    then_stmts,
                    else_stmts,
                ));
                return Ok(out);
            }
        }
        // Discarded result: clear any object-holding spill registers on `Some`.
        let clear_stmts: Vec<Stmt> = (1..fields)
            .filter(|index| may_hold_obj.get(*index as usize).copied().unwrap_or(false))
            .map(|index| {
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(spill_name_of(self.spills(), index)),
                    jsast::undefined(),
                )
            })
            .collect();
        if clear_stmts.is_empty() {
            out.push(jsast::expr_stmt(call_expr));
        } else {
            out.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, call_expr, se),
                clear_stmts,
            ));
        }
        Ok(out)
    }

    /// Extracts `(is_some, payload_expr)` from a virtual `Aggregate` or `Const(Variant)` op for a
    /// `NicheProductResultShape`.
    fn extract_niche_product_construct(
        &mut self,
        shape: &crate::plan::abi_flat::NicheProductResultShape,
        op: &Op,
    ) -> Res<(bool, Option<Expr>)> {
        match &op.kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if *variant == shape.none_variant {
                    Ok((false, None))
                } else if *variant == shape.some_variant {
                    let Some(&payload_v) = fields.get(shape.some_field as usize) else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "niche product aggregate payload field out of range",
                        ));
                    };
                    Ok((true, Some(self.expr_of(payload_v)?)))
                } else {
                    Err(decline(
                        OpClass::Rvalue,
                        "niche product aggregate variant out of range",
                    ))
                }
            }
            OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { variant, fields }) => {
                if variant.as_u32() == shape.none_variant {
                    Ok((false, None))
                } else if variant.as_u32() == shape.some_variant {
                    let Some(payload_tree) = fields.get(shape.some_field as usize) else {
                        return Err(decline(
                            OpClass::Constant,
                            "niche product constant payload field out of range",
                        ));
                    };
                    let Some(field_desc) = self.table.field(
                        shape.ty,
                        Some(mires_object::jir::types::VariantIdx(shape.some_variant)),
                        mires_object::jir::types::FieldIdx(shape.some_field),
                    ) else {
                        return Err(decline(
                            OpClass::Constant,
                            "niche product constant payload descriptor missing",
                        ));
                    };
                    Ok((true, Some(self.const_expr(payload_tree, field_desc.ty)?)))
                } else {
                    Err(decline(
                        OpClass::Constant,
                        "niche product constant variant out of range",
                    ))
                }
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "expected Aggregate or Const(Variant) for virtual niche product construct",
            )),
        }
    }

    /// Writes a constructed `None` / `Some(payload)` directly into virtual `NicheProduct` slot
    /// `dst_lanes`.
    fn emit_construct_virtual_niche_product(
        &mut self,
        dst_lanes: &[String],
        shape: &crate::plan::abi_flat::NicheProductResultShape,
        op: &Op,
    ) -> Res<Vec<Stmt>> {
        let (is_some, payload) = self.extract_niche_product_construct(shape, op)?;
        if !is_some {
            let Some(se) = self.sentinel_err_expr() else {
                return Err(decline(
                    OpClass::Rvalue,
                    "virtual niche product construct missing sentinel error binding",
                ));
            };
            return Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(dst_lanes[0].clone()),
                se,
            )]);
        }
        let Some(payload_expr) = payload else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product Some construct missing payload",
            ));
        };
        let Some(keys) = value::niche_payload_keys(self.table, self.interns, &shape.payload) else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product construct has an unprintable payload shape",
            ));
        };
        let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
        let (setup, payload_expr) = self.reread(payload_expr, &reads);
        let Some(mut lanes) =
            value::niche_payload_lanes(self.table, self.interns, &shape.payload, payload_expr)
        else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product construct lanes do not agree with its type",
            ));
        };
        if lanes.len() != dst_lanes.len() {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product lane count mismatch",
            ));
        }
        let mut stmts = Vec::with_capacity(usize::from(setup.is_some()) + lanes.len() * 2);
        if let Some(setup) = setup {
            stmts.push(jsast::expr_stmt(setup));
        }
        for j in 1..lanes.len() {
            if dst_lanes[..j]
                .iter()
                .any(|d| super::super::ast_util::expr_mentions_ident(&lanes[j], d))
            {
                let tmp = self.alloc_temp();
                let expr = std::mem::replace(&mut lanes[j], jsast::id(tmp.clone()));
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(tmp), expr));
            }
        }
        for (dst, lane) in dst_lanes.iter().zip(lanes) {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(dst.clone()),
                lane,
            ));
        }
        Ok(stmts)
    }

    /// Copies a virtual `NicheProduct` value `src` into `dst_lanes`.
    pub(super) fn emit_assign_virtual_niche_product(
        &mut self,
        dst_lanes: &[String],
        src: ValueId,
    ) -> Res<Vec<Stmt>> {
        let resolved = self.resolve_virtual_niche_product(src);
        let Some(vnp) = self.virtual_niche_product(resolved) else {
            return Err(decline(
                OpClass::Terminator,
                "virtual niche product assignment source is not virtual",
            ));
        };
        match vnp.rep {
            super::super::VirtualNicheProductRep::InlineConstruct => {
                let Some(def) = self.def_of(resolved) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "inline virtual niche product construct has no defining op",
                    ));
                };
                self.emit_construct_virtual_niche_product(dst_lanes, &vnp.shape, def)
            }
            super::super::VirtualNicheProductRep::Slot { lane_vars } => {
                let mut stmts = Vec::with_capacity(dst_lanes.len());
                for (dst, src_var) in dst_lanes.iter().zip(lane_vars.iter()) {
                    if dst != src_var {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(dst.clone()),
                            jsast::id(src_var.clone()),
                        ));
                    }
                }
                Ok(stmts)
            }
            super::super::VirtualNicheProductRep::InlineAlias(_) => unreachable!("resolved above"),
        }
    }

    /// Parks the pending return payload for a callee returning `NicheProductResultShape`.
    pub(super) fn prepare_niche_product_return(
        &mut self,
        v: ValueId,
        shape: crate::plan::abi_flat::NicheProductResultShape,
    ) -> Res<super::super::PendingNicheProductReturn> {
        if let Some(vnp) = self.virtual_niche_product(v) {
            if vnp.shape == shape {
                let resolved = self.resolve_virtual_niche_product(v);
                let vnp = self.virtual_niche_product(resolved).expect("checked");
                return match vnp.rep {
                    super::super::VirtualNicheProductRep::InlineConstruct => {
                        let Some(def) = self.def_of(resolved) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "inline niche product return construct has no defining op",
                            ));
                        };
                        let (is_some, payload) =
                            self.extract_niche_product_construct(&shape, def)?;
                        if is_some {
                            let Some(expr) = payload else {
                                return Err(decline(
                                    OpClass::Terminator,
                                    "niche product Some return missing payload",
                                ));
                            };
                            Ok(super::super::PendingNicheProductReturn::Some { expr, shape })
                        } else {
                            Ok(super::super::PendingNicheProductReturn::None)
                        }
                    }
                    super::super::VirtualNicheProductRep::Slot { lane_vars } => {
                        Ok(super::super::PendingNicheProductReturn::Virtual {
                            lanes: lane_vars.into_iter().map(jsast::id).collect(),
                        })
                    }
                    super::super::VirtualNicheProductRep::InlineAlias(_) => {
                        unreachable!("resolved above")
                    }
                };
            }
        }
        Ok(super::super::PendingNicheProductReturn::Canonical {
            value: self.expr_of(v)?,
            shape,
        })
    }

    /// Emits `return` for a callee returning `NicheProductResultShape`.
    pub(super) fn emit_niche_product_return(
        &mut self,
        pending: super::super::PendingNicheProductReturn,
    ) -> Res<Stmt> {
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Terminator,
                "niche product return missing sentinel error binding",
            ));
        };
        let guard_niche_lane0 = |cx: &mut Self, mut lanes: Vec<Expr>, detail: &str| -> Vec<Expr> {
            if !dynamic_witness::enabled() || lanes.is_empty() {
                return lanes;
            }
            let lane0 = std::mem::replace(&mut lanes[0], Expr::Undefined);
            let (val_expr, bind_opt) = if matches!(lane0, Expr::Ident(_)) {
                (lane0, None)
            } else {
                let tmp = cx.alloc_temp();
                let assign = jsast::assign(jsast::AssignTarget::ident(tmp.clone()), lane0);
                (jsast::id(tmp), Some(assign))
            };
            let check = dynamic_witness::js_shadow_abort_expr(
                WitnessPass::AbiFlat,
                detail,
                jsast::binary(BinOp::StrictNe, val_expr.clone(), se.clone()),
            );
            let mut seq = Vec::with_capacity(3);
            if let Some(bind) = bind_opt {
                seq.push(bind);
            }
            seq.push(check);
            seq.push(val_expr);
            lanes[0] = jsast::seq(seq);
            lanes
        };
        match pending {
            super::super::PendingNicheProductReturn::None => Ok(jsast::ret(se)),
            super::super::PendingNicheProductReturn::Some { expr, shape } => {
                let Some(keys) =
                    value::niche_payload_keys(self.table, self.interns, &shape.payload)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "niche product return has an unprintable payload shape",
                    ));
                };
                let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
                let (setup, expr) = self.reread(expr, &reads);
                let Some(lanes) =
                    value::niche_payload_lanes(self.table, self.interns, &shape.payload, expr)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "niche product return lanes do not agree with its type",
                    ));
                };
                let lanes = guard_niche_lane0(
                    self,
                    lanes,
                    "niche product Some lane0 collided with sentinel",
                );
                Ok(jsast::ret(self.emit_flat_lane_return_seq(setup, lanes)))
            }
            super::super::PendingNicheProductReturn::Virtual { lanes } => {
                let l0 = lanes[0].clone();
                let lanes = guard_niche_lane0(
                    self,
                    lanes,
                    "canonical niche product Some lane0 collided with sentinel",
                );
                let some_seq = self.emit_flat_lane_return_seq(None, lanes);
                Ok(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, l0, se.clone()),
                    se,
                    some_seq,
                )))
            }
            super::super::PendingNicheProductReturn::Canonical { value, shape } => {
                let peeled = self.table.peeled(shape.ty);
                let Some(repr) = self.table.enum_repr(peeled) else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical niche product return at non-enum type",
                    ));
                };
                let Some(none_expr) = value::niche_none_expr(self.table, repr) else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical niche product return missing none expression",
                    ));
                };
                let (setup, v) = self.reread(value, &[]);
                let Some(lanes) =
                    value::niche_payload_lanes(self.table, self.interns, &shape.payload, v.clone())
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical niche product return lanes do not agree with its type",
                    ));
                };
                let lanes = guard_niche_lane0(
                    self,
                    lanes,
                    "canonical niche product Some lane0 collided with sentinel",
                );
                let some_seq = self.emit_flat_lane_return_seq(None, lanes);
                let body = jsast::cond(jsast::binary(BinOp::StrictEq, v, none_expr), se, some_seq);
                Ok(jsast::ret(match setup {
                    Some(setup) => jsast::seq(vec![setup, body]),
                    None => body,
                }))
            }
        }
    }

    /// Dereferences a `PointerForm::Slot` `&T` value `ref_v` for a `ByValueOptRef` callee return
    /// or virtual construct, folding inline `BorrowView`s and wrapping `smi_u32` reads.
    fn deref_by_value_ref_val(
        &mut self,
        ref_v: ValueId,
        _pointee: mires_object::jir::semantic::TypeId,
    ) -> Res<Expr> {
        if self.unboxed_map_key_cell(ref_v).is_some() || self.is_by_value_opt_ref_unwrap(ref_v) {
            return self.expr_of(ref_v);
        }
        let walk = self.pointee_place(ref_v)?;
        let expr = self.read_place(&walk.place);
        if walk.is_smi_u32() || self.is_smi_u32_ptr(ref_v) {
            Ok(jsast::u32_wrap(expr))
        } else {
            Ok(expr)
        }
    }

    /// Dereferences a canonical non-null `PointerForm::Slot` JS expression for a `ByValueOptRef`
    /// fallback return.
    fn deref_canonical_slot_expr(
        &mut self,
        slot_expr: Expr,
        pointee: mires_object::jir::semantic::TypeId,
    ) -> Expr {
        let peeled = self.table.peeled(pointee);
        if let Some((signed, 8)) = self.table.int_info(peeled) {
            self.emit_read_byte(slot_expr, signed)
        } else {
            self.slot_element_read_scalar(slot_expr)
        }
    }

    /// Asserts `val !== null` under `MIRES_WITNESS_CHECK=1` for a `ByValueOptRef` `Some` payload.
    fn guard_by_value_opt_ref_non_null(&mut self, val: Expr, detail: &str) -> Expr {
        if !dynamic_witness::enabled() {
            return val;
        }
        let (val_expr, bind_opt) = if matches!(val, Expr::Ident(_)) {
            (val, None)
        } else {
            let tmp = self.alloc_temp();
            let assign = jsast::assign(jsast::AssignTarget::ident(tmp.clone()), val);
            (jsast::id(tmp), Some(assign))
        };
        let check = dynamic_witness::js_shadow_abort_expr(
            WitnessPass::AbiFlat,
            detail,
            jsast::binary(BinOp::StrictNe, val_expr.clone(), jsast::null()),
        );
        let mut seq = Vec::with_capacity(3);
        if let Some(bind) = bind_opt {
            seq.push(bind);
        }
        seq.push(check);
        seq.push(val_expr);
        jsast::seq(seq)
    }

    /// Lowers a direct call to a `ByValueOptRef` callee (`null` or dereferenced `*p`).
    fn by_value_opt_ref_call_stmts(
        &mut self,
        op: &Op,
        _shape: crate::plan::abi_flat::ByValueOptRefResultShape,
    ) -> Res<Vec<Stmt>> {
        let (mut out, call_expr) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            _ => {
                return Err(decline(
                    OpClass::Call,
                    "by-value opt ref call did not produce a JS call expression",
                ));
            }
        };
        if let Some(result) = op.result {
            if let Some(vb) = self.virtual_by_value_opt_ref(result) {
                let super::super::VirtualByValueOptRefRep::Slot { val_var } = vb.rep else {
                    return Err(decline(
                        OpClass::Call,
                        "virtual by-value opt ref call result has no backing slot",
                    ));
                };
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(val_var),
                    call_expr,
                ));
                return Ok(out);
            }
            if !self.is_inline(result) && self.name_of(result).is_none() {
                out.push(jsast::expr_stmt(call_expr));
                return Ok(out);
            }
            return Err(decline(
                OpClass::Call,
                "by-value opt ref call result escaped virtual carrier",
            ));
        }
        out.push(jsast::expr_stmt(call_expr));
        Ok(out)
    }

    /// Extracts `(is_some, dereferenced_val_expr)` from a virtual `Aggregate` or `Const(Variant)`
    /// op for a `ByValueOptRefResultShape`.
    fn extract_by_value_opt_ref_construct(
        &mut self,
        shape: crate::plan::abi_flat::ByValueOptRefResultShape,
        op: &Op,
    ) -> Res<Option<Expr>> {
        match &op.kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if *variant == shape.none_variant {
                    Ok(None)
                } else if *variant == shape.some_variant {
                    let Some(&ref_v) = fields.get(shape.some_field as usize) else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "by-value opt ref aggregate payload field out of range",
                        ));
                    };
                    let val = self.deref_by_value_ref_val(ref_v, shape.pointee)?;
                    Ok(Some(val))
                } else {
                    Err(decline(
                        OpClass::Rvalue,
                        "by-value opt ref aggregate variant out of range",
                    ))
                }
            }
            OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { variant, fields }) => {
                if variant.as_u32() == shape.none_variant {
                    Ok(None)
                } else if variant.as_u32() == shape.some_variant {
                    let Some(ref_tree) = fields.get(shape.some_field as usize) else {
                        return Err(decline(
                            OpClass::Constant,
                            "by-value opt ref constant payload field out of range",
                        ));
                    };
                    let val = match ref_tree {
                        mires_object::jir::semantic::ConstTree::Reference(inner) => {
                            self.const_expr(inner, shape.pointee)?
                        }
                        other => {
                            let ref_expr = self.const_expr(other, shape.ref_ty)?;
                            self.deref_canonical_slot_expr(ref_expr, shape.pointee)
                        }
                    };
                    Ok(Some(val))
                } else {
                    Err(decline(
                        OpClass::Constant,
                        "by-value opt ref constant variant out of range",
                    ))
                }
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "expected Aggregate or Const(Variant) for virtual by-value opt ref construct",
            )),
        }
    }

    fn emit_construct_virtual_by_value_opt_ref(
        &mut self,
        dst_var: &str,
        shape: crate::plan::abi_flat::ByValueOptRefResultShape,
        op: &Op,
    ) -> Res<Vec<Stmt>> {
        let rhs = match self.extract_by_value_opt_ref_construct(shape, op)? {
            None => jsast::null(),
            Some(val) => self
                .guard_by_value_opt_ref_non_null(val, "by-value opt ref construct produced null"),
        };
        Ok(vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(dst_var.to_owned()),
            rhs,
        )])
    }

    pub(super) fn emit_assign_virtual_by_value_opt_ref(
        &mut self,
        dst_var: &str,
        src: ValueId,
    ) -> Res<Vec<Stmt>> {
        let resolved = self.resolve_virtual_by_value_opt_ref(src);
        let Some(vb) = self.virtual_by_value_opt_ref(resolved) else {
            return Err(decline(
                OpClass::Terminator,
                "virtual by-value opt ref assignment source is not virtual",
            ));
        };
        match vb.rep {
            super::super::VirtualByValueOptRefRep::InlineConstruct => {
                let Some(def) = self.def_of(resolved) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "inline virtual by-value opt ref construct has no defining op",
                    ));
                };
                self.emit_construct_virtual_by_value_opt_ref(dst_var, vb.shape, def)
            }
            super::super::VirtualByValueOptRefRep::Slot { val_var } => {
                if dst_var == val_var {
                    Ok(Vec::new())
                } else {
                    Ok(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_var.to_owned()),
                        jsast::id(val_var),
                    )])
                }
            }
            super::super::VirtualByValueOptRefRep::InlineAlias(_) => {
                unreachable!("resolved above")
            }
        }
    }

    pub(super) fn prepare_by_value_opt_ref_return(
        &mut self,
        v: ValueId,
        shape: crate::plan::abi_flat::ByValueOptRefResultShape,
    ) -> Res<super::super::PendingByValueOptRefReturn> {
        if let Some(vb) = self.virtual_by_value_opt_ref(v) {
            if vb.shape == shape {
                let resolved = self.resolve_virtual_by_value_opt_ref(v);
                let vb = self.virtual_by_value_opt_ref(resolved).expect("checked");
                return match vb.rep {
                    super::super::VirtualByValueOptRefRep::InlineConstruct => {
                        let Some(def) = self.def_of(resolved) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "inline by-value opt ref return construct has no defining op",
                            ));
                        };
                        match self.extract_by_value_opt_ref_construct(shape, def)? {
                            None => Ok(super::super::PendingByValueOptRefReturn::None),
                            Some(val) => Ok(super::super::PendingByValueOptRefReturn::Some(val)),
                        }
                    }
                    super::super::VirtualByValueOptRefRep::Slot { val_var } => Ok(
                        super::super::PendingByValueOptRefReturn::Virtual(jsast::id(val_var)),
                    ),
                    super::super::VirtualByValueOptRefRep::InlineAlias(_) => {
                        unreachable!("resolved above")
                    }
                };
            }
        }
        Ok(super::super::PendingByValueOptRefReturn::Canonical {
            value: self.expr_of(v)?,
            shape,
        })
    }

    pub(super) fn emit_by_value_opt_ref_return(
        &mut self,
        pending: super::super::PendingByValueOptRefReturn,
    ) -> Res<Stmt> {
        match pending {
            super::super::PendingByValueOptRefReturn::None => Ok(jsast::ret(jsast::null())),
            super::super::PendingByValueOptRefReturn::Some(val) => {
                let val = self.guard_by_value_opt_ref_non_null(
                    val,
                    "by-value opt ref Some return produced null",
                );
                Ok(jsast::ret(val))
            }
            super::super::PendingByValueOptRefReturn::Virtual(val) => Ok(jsast::ret(val)),
            super::super::PendingByValueOptRefReturn::Canonical { value, shape } => {
                let (setup, v) = self.reread(value, &[]);
                let derefed = self.deref_canonical_slot_expr(v.clone(), shape.pointee);
                let derefed = self.guard_by_value_opt_ref_non_null(
                    derefed,
                    "canonical by-value opt ref Some return produced null",
                );
                let body = jsast::cond(
                    jsast::binary(BinOp::StrictEq, v, jsast::null()),
                    jsast::null(),
                    derefed,
                );
                Ok(jsast::ret(match setup {
                    Some(setup) => jsast::seq(vec![setup, body]),
                    None => body,
                }))
            }
        }
    }
}
