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

struct ProjectedTaggedConstruct {
    setups: Vec<Expr>,
    tag: Expr,
    writes: Vec<(u32, Expr)>,
}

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
    ) || table.is_primitive_enum(peeled)
        || matches!(
            table.enum_repr(peeled),
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
            ))
        ))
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
                super::super::FlatVirtualCallShape::Tagged(shape) => {
                    self.tagged_call_stmts(op, shape).map(Some)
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
                            | super::super::SpecialValueRepr::VirtualTagged(_)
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
            Some(super::super::SpecialValueRepr::VirtualTagged(vt)) => match &vt.rep {
                super::super::VirtualTaggedRep::InlineAlias(_)
                | super::super::VirtualTaggedRep::InlineConstruct => {
                    return Ok(Some(Vec::new()));
                }
                super::super::VirtualTaggedRep::Slot { lane_vars } => match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) => {
                        let lane_vars = lane_vars.clone();
                        return self.emit_assign_virtual_tagged(&lane_vars, *src).map(Some);
                    }
                    OpKind::Aggregate { .. }
                    | OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { .. }) => {
                        let lane_vars = lane_vars.clone();
                        let shape = vt.shape.clone();
                        return self
                            .emit_construct_virtual_tagged(&lane_vars, &shape, op)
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
                    0 => {
                        if self.is_i64_pair_value(result) {
                            self.bind_i64_pair_result(result, Vec::new(), pair)
                                .map(Some)
                        } else {
                            let signed = self
                                .ty_of(result)
                                .ok()
                                .and_then(|ty| {
                                    super::super::i64_pair::i64_signedness(self.table, ty)
                                })
                                .unwrap_or(false);
                            self.bind_scalar_result(
                                result,
                                Vec::new(),
                                pair.into_bigint(signed).into_expr(),
                                false,
                            )
                            .map(Some)
                        }
                    }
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
                    0 => {
                        if self.is_i128_limbs_value(result) {
                            self.bind_i128_limbs_result(result, Vec::new(), limbs)
                                .map(Some)
                        } else {
                            let signed = self
                                .ty_of(result)
                                .ok()
                                .and_then(|ty| {
                                    super::super::i128_limbs::i128_signedness(self.table, ty)
                                })
                                .unwrap_or(false);
                            self.bind_scalar_result(
                                result,
                                Vec::new(),
                                limbs.into_bigint(signed).into_expr(),
                                false,
                            )
                            .map(Some)
                        }
                    }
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

    /// Groups physical payload slot indices (`0..shape.payload_lanes`) by their sorted active
    /// variant set, optionally restricting to slots that may hold GC-managed JS heap objects.
    fn grouped_tagged_payload_slots(
        shape: &crate::plan::abi_flat::TaggedShape,
        gc_only: bool,
    ) -> std::collections::BTreeMap<Vec<u32>, Vec<u32>> {
        let mut groups: std::collections::BTreeMap<Vec<u32>, Vec<u32>> =
            std::collections::BTreeMap::new();
        for slot_idx in 0..shape.payload_lanes {
            if gc_only && !shape.slot_may_hold_object(slot_idx) {
                continue;
            }
            let active = shape.active_variants_for_slot(slot_idx);
            if !active.is_empty() {
                groups.entry(active).or_default().push(slot_idx);
            }
        }
        groups
    }

    /// Lowers a direct call to a small 2..=4-variant `TaggedShape` callee: captures `TAG` and
    /// active payload slots into a virtual carrier on the unboxed path (clearing GC-holding spill
    /// globals to `undefined` only on active variants), materializes the exact per-variant
    /// canonical enum object at escaping call sites, or clears GC-holding spill globals when the
    /// result is discarded.
    fn tagged_call_stmts(
        &mut self,
        op: &Op,
        shape: &crate::plan::abi_flat::TaggedShape,
    ) -> Res<Vec<Stmt>> {
        let (mut out, call_expr) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            _ => {
                return Err(decline(
                    OpClass::Call,
                    "virtual tagged call did not produce a JS call expression",
                ));
            }
        };
        let total_variants = value::enum_variants(self.table, shape.ty).len();
        if let Some(result) = op.result {
            if let Some(vt) = self.virtual_tagged(result) {
                let super::super::VirtualTaggedRep::Slot { lane_vars } = vt.rep else {
                    return Err(decline(
                        OpClass::Call,
                        "virtual tagged call result has no backing slot",
                    ));
                };
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane_vars[0].clone()),
                    call_expr,
                ));
                let tag_id = jsast::id(lane_vars[0].clone());
                let groups = Self::grouped_tagged_payload_slots(shape, false);
                for (active, slots) in groups {
                    let mut body = Vec::with_capacity(slots.len() * 2);
                    for slot_idx in slots {
                        let spill_name = spill_name_of(self.spills(), slot_idx + 1);
                        body.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(lane_vars[1 + slot_idx as usize].clone()),
                            jsast::id(spill_name.clone()),
                        ));
                        if shape.slot_may_hold_object(slot_idx) {
                            body.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(spill_name),
                                jsast::undefined(),
                            ));
                        }
                    }
                    if active.len() == total_variants {
                        out.extend(body);
                    } else {
                        let Some(cond) = value::tagged_variants_present_cond(
                            self.table,
                            self.interns,
                            shape.ty,
                            &tag_id,
                            &active,
                        ) else {
                            return Err(decline(
                                OpClass::Call,
                                "virtual tagged call active-variant guard failed",
                            ));
                        };
                        out.push(jsast::if_(cond, body));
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
                let (bind_tag, raw_tag) = self.temp(call_expr);
                out.push(bind_tag);
                let mut variant_bodies: Vec<Vec<Stmt>> = Vec::with_capacity(total_variants);
                for variant in 0..total_variants as u32 {
                    let mut case_stmts = Vec::new();
                    let mut payloads = Vec::with_capacity(shape.payload_lanes as usize);
                    for slot_idx in 0..shape.payload_lanes {
                        if shape.active_variants_for_slot(slot_idx).contains(&variant) {
                            let spill_name = spill_name_of(self.spills(), slot_idx + 1);
                            let (bind_slot, slot_id) = self.temp(jsast::id(spill_name.clone()));
                            case_stmts.push(bind_slot);
                            if shape.slot_may_hold_object(slot_idx) {
                                case_stmts.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(spill_name),
                                    jsast::undefined(),
                                ));
                            }
                            payloads.push(slot_id);
                        } else {
                            payloads.push(jsast::undefined());
                        }
                    }
                    let Some(obj) = value::tagged_variant_canonical_value(
                        self.table,
                        self.interns,
                        shape,
                        variant,
                        &payloads,
                        self.opts.is_optimized(),
                    ) else {
                        return Err(decline(
                            OpClass::Call,
                            "virtual tagged canonical escaping materialization failed",
                        ));
                    };
                    case_stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst.clone()),
                        obj,
                    ));
                    variant_bodies.push(case_stmts);
                }
                if total_variants == 2 {
                    let Some(tag0) = value::variant_tag(self.table, self.interns, shape.ty, 0)
                    else {
                        return Err(decline(
                            OpClass::Call,
                            "virtual tagged canonical escaping variant 0 tag missing",
                        ));
                    };
                    let mut iter = variant_bodies.into_iter();
                    let then_stmts = iter.next().expect("2 variants");
                    let else_stmts = iter.next().expect("2 variants");
                    out.push(jsast::if_else(
                        jsast::binary(BinOp::StrictEq, raw_tag, tag0),
                        then_stmts,
                        else_stmts,
                    ));
                } else {
                    let mut cases = Vec::with_capacity(total_variants);
                    let last = total_variants - 1;
                    for (variant, mut body) in variant_bodies.into_iter().enumerate() {
                        body.push(Stmt::Break(None));
                        if variant == last {
                            cases.push(jsast::default_case(body));
                        } else {
                            let Some(tag_v) = value::variant_tag(
                                self.table,
                                self.interns,
                                shape.ty,
                                variant as u32,
                            ) else {
                                return Err(decline(
                                    OpClass::Call,
                                    "virtual tagged canonical escaping variant tag missing",
                                ));
                            };
                            cases.push(jsast::case(tag_v, body));
                        }
                    }
                    out.push(jsast::switch(raw_tag, cases));
                }
                return Ok(out);
            }
        }
        // Discarded result: clear any GC-holding spill registers on their active variants.
        let groups = Self::grouped_tagged_payload_slots(shape, true);
        if groups.is_empty() {
            out.push(jsast::expr_stmt(call_expr));
        } else if groups.len() == 1
            && groups
                .keys()
                .next()
                .is_some_and(|active| active.len() == total_variants)
        {
            out.push(jsast::expr_stmt(call_expr));
            for slot_idx in groups.into_values().next().expect("len == 1") {
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(spill_name_of(self.spills(), slot_idx + 1)),
                    jsast::undefined(),
                ));
            }
        } else {
            let (bind_tag, raw_tag) = self.temp(call_expr);
            out.push(bind_tag);
            for (active, slots) in groups {
                let clear_stmts: Vec<Stmt> = slots
                    .into_iter()
                    .map(|slot_idx| {
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(spill_name_of(self.spills(), slot_idx + 1)),
                            jsast::undefined(),
                        )
                    })
                    .collect();
                if active.len() == total_variants {
                    out.extend(clear_stmts);
                } else {
                    let Some(cond) = value::tagged_variants_present_cond(
                        self.table,
                        self.interns,
                        shape.ty,
                        &raw_tag,
                        &active,
                    ) else {
                        return Err(decline(
                            OpClass::Call,
                            "virtual tagged discarded-call GC guard failed",
                        ));
                    };
                    out.push(jsast::if_(cond, clear_stmts));
                }
            }
        }
        Ok(out)
    }

    /// Extracts `(variant, field_exprs)` from a virtual `Aggregate` or `Const(Variant)` op for a
    /// small `TaggedShape`.
    fn extract_tagged_construct(
        &mut self,
        shape: &crate::plan::abi_flat::TaggedShape,
        op: &Op,
    ) -> Res<(u32, Vec<Expr>)> {
        let variants = value::enum_variants(self.table, shape.ty);
        match &op.kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                let Some(vdesc) = variants.get(*variant as usize) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "virtual tagged aggregate variant out of range",
                    ));
                };
                if fields.len() < vdesc.fields.len() {
                    return Err(decline(
                        OpClass::Rvalue,
                        "virtual tagged aggregate field count mismatch",
                    ));
                }
                let mut field_exprs = Vec::with_capacity(vdesc.fields.len());
                for (fi, fdesc) in vdesc.fields.iter().enumerate() {
                    if self.table.is_zst(fdesc.ty) {
                        field_exprs.push(jsast::undefined());
                    } else {
                        field_exprs.push(self.expr_of(fields[fi])?);
                    }
                }
                Ok((*variant, field_exprs))
            }
            OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { variant, fields }) => {
                let vi = variant.as_u32();
                let Some(vdesc) = variants.get(vi as usize) else {
                    return Err(decline(
                        OpClass::Constant,
                        "virtual tagged constant variant out of range",
                    ));
                };
                if fields.len() < vdesc.fields.len() {
                    return Err(decline(
                        OpClass::Constant,
                        "virtual tagged constant field count mismatch",
                    ));
                }
                let mut field_exprs = Vec::with_capacity(vdesc.fields.len());
                for (fi, fdesc) in vdesc.fields.iter().enumerate() {
                    if self.table.is_zst(fdesc.ty) {
                        field_exprs.push(jsast::undefined());
                    } else {
                        field_exprs.push(self.const_expr(&fields[fi], fdesc.ty)?);
                    }
                }
                Ok((vi, field_exprs))
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "expected Aggregate or Const(Variant) for virtual tagged construct",
            )),
        }
    }

    /// Safely projects `(variant, field_exprs)` into `(setups, tag, slot_writes)` while binding
    /// any non-duplicable multi-lane field expression once before projecting its components.
    fn project_tagged_construct_writes(
        &mut self,
        shape: &crate::plan::abi_flat::TaggedShape,
        variant: u32,
        mut field_exprs: Vec<Expr>,
    ) -> Res<ProjectedTaggedConstruct> {
        let variants = value::enum_variants(self.table, shape.ty);
        let Some(vdesc) = variants.get(variant as usize) else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual tagged construct variant out of range",
            ));
        };
        let mut setups = Vec::new();
        for (fi, fdesc) in vdesc.fields.iter().enumerate() {
            if self.table.is_zst(fdesc.ty)
                || matches!(fdesc.key, mires_object::jir::types::FieldKey::Transparent)
            {
                continue;
            }
            let Some(lane) = shape.lane_for_field(self.table, variant, fi as u32) else {
                return Err(decline(
                    OpClass::Rvalue,
                    "virtual tagged construct lane lookup failed",
                ));
            };
            if lane.node.fields() > 1 {
                let keys = value::niche_payload_keys(
                    self.table,
                    self.interns,
                    &crate::plan::abi_flat::NichePayloadShape::Product(lane.node.clone()),
                )
                .unwrap_or_default();
                let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
                let expr = std::mem::replace(&mut field_exprs[fi], jsast::undefined());
                let (setup, safe) = self.reread(expr, &reads);
                if let Some(setup) = setup {
                    setups.push(setup);
                }
                field_exprs[fi] = safe;
            }
        }
        let Some((tag, writes)) = value::tagged_construct_slot_writes(
            self.table,
            self.interns,
            shape,
            variant,
            &field_exprs,
        ) else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual tagged construct projection failed",
            ));
        };
        Ok(ProjectedTaggedConstruct {
            setups,
            tag,
            writes,
        })
    }

    /// Writes a constructed variant directly into virtual `TaggedShape` slot `dst_lanes`.
    fn emit_construct_virtual_tagged(
        &mut self,
        dst_lanes: &[String],
        shape: &crate::plan::abi_flat::TaggedShape,
        op: &Op,
    ) -> Res<Vec<Stmt>> {
        let (variant, field_exprs) = self.extract_tagged_construct(shape, op)?;
        let ProjectedTaggedConstruct {
            setups,
            tag,
            writes,
        } = self.project_tagged_construct_writes(shape, variant, field_exprs)?;
        let mut assignments: Vec<(String, Expr)> = Vec::with_capacity(1 + writes.len());
        assignments.push((dst_lanes[0].clone(), tag));
        for (slot_idx, expr) in writes {
            let Some(dst) = dst_lanes.get(1 + slot_idx as usize) else {
                return Err(decline(
                    OpClass::Rvalue,
                    "virtual tagged construct slot index out of range",
                ));
            };
            assignments.push((dst.clone(), expr));
        }
        let mut stmts = Vec::with_capacity(setups.len() + assignments.len() * 2);
        for setup in setups {
            stmts.push(jsast::expr_stmt(setup));
        }
        for j in 1..assignments.len() {
            if assignments[..j]
                .iter()
                .any(|(d, _)| super::super::ast_util::expr_mentions_ident(&assignments[j].1, d))
            {
                let tmp = self.alloc_temp();
                let expr = std::mem::replace(&mut assignments[j].1, jsast::id(tmp.clone()));
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(tmp), expr));
            }
        }
        for (dst, expr) in assignments {
            stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst), expr));
        }
        Ok(stmts)
    }

    /// Copies a virtual `TaggedShape` value `src` into `dst_lanes`.
    pub(super) fn emit_assign_virtual_tagged(
        &mut self,
        dst_lanes: &[String],
        src: ValueId,
    ) -> Res<Vec<Stmt>> {
        let resolved = self.resolve_virtual_tagged(src);
        let Some(vt) = self.virtual_tagged(resolved) else {
            return Err(decline(
                OpClass::Terminator,
                "virtual tagged assignment source is not virtual",
            ));
        };
        match vt.rep {
            super::super::VirtualTaggedRep::InlineConstruct => {
                let Some(def) = self.def_of(resolved) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "inline virtual tagged construct has no defining op",
                    ));
                };
                self.emit_construct_virtual_tagged(dst_lanes, &vt.shape, def)
            }
            super::super::VirtualTaggedRep::Slot { lane_vars } => {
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
            super::super::VirtualTaggedRep::InlineAlias(_) => unreachable!("resolved above"),
        }
    }

    /// Parks the pending return payload for a callee returning a small virtualized `TaggedShape`.
    pub(super) fn prepare_tagged_return(
        &mut self,
        v: ValueId,
        shape: crate::plan::abi_flat::TaggedShape,
    ) -> Res<super::super::PendingTaggedReturn> {
        if let Some(vt) = self.virtual_tagged(v) {
            if vt.shape == shape {
                let resolved = self.resolve_virtual_tagged(v);
                let vt = self.virtual_tagged(resolved).expect("checked");
                return match vt.rep {
                    super::super::VirtualTaggedRep::InlineConstruct => {
                        let Some(def) = self.def_of(resolved) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "inline virtual tagged return construct has no defining op",
                            ));
                        };
                        let (variant, field_exprs) = self.extract_tagged_construct(&shape, def)?;
                        Ok(super::super::PendingTaggedReturn::Construct {
                            variant,
                            field_exprs,
                            shape,
                        })
                    }
                    super::super::VirtualTaggedRep::Slot { lane_vars } => {
                        Ok(super::super::PendingTaggedReturn::Virtual {
                            lanes: lane_vars.into_iter().map(jsast::id).collect(),
                            shape,
                        })
                    }
                    super::super::VirtualTaggedRep::InlineAlias(_) => {
                        unreachable!("resolved above")
                    }
                };
            }
        }
        Ok(super::super::PendingTaggedReturn::Canonical {
            value: self.expr_of(v)?,
            shape,
        })
    }

    /// Emits `return` for a callee returning a small virtualized `TaggedShape`, writing only
    /// active payload spill slots so unit variants do zero spill writes and inactive GC slots are
    /// never leaked into module-scope spill globals.
    pub(super) fn emit_tagged_return(
        &mut self,
        pending: super::super::PendingTaggedReturn,
    ) -> Res<Stmt> {
        match pending {
            super::super::PendingTaggedReturn::Construct {
                variant,
                field_exprs,
                shape,
            } => {
                let ProjectedTaggedConstruct {
                    setups,
                    mut tag,
                    mut writes,
                } = self.project_tagged_construct_writes(&shape, variant, field_exprs)?;
                if writes.is_empty() {
                    if setups.is_empty() {
                        return Ok(jsast::ret(tag));
                    }
                    let mut seq = setups;
                    seq.push(tag);
                    return Ok(jsast::ret(jsast::seq(seq)));
                }
                let spill_names: Vec<String> = writes
                    .iter()
                    .map(|(slot_idx, _)| spill_name_of(self.spills(), *slot_idx + 1))
                    .collect();
                let mut pre_assigns = Vec::new();
                for j in 1..writes.len() {
                    if spill_names[..j]
                        .iter()
                        .any(|s| super::super::ast_util::expr_mentions_ident(&writes[j].1, s))
                    {
                        let tmp = self.alloc_temp();
                        let expr = std::mem::replace(&mut writes[j].1, jsast::id(tmp.clone()));
                        pre_assigns.push(jsast::assign(jsast::AssignTarget::ident(tmp), expr));
                    }
                }
                if spill_names
                    .iter()
                    .any(|s| super::super::ast_util::expr_mentions_ident(&tag, s))
                {
                    let tmp = self.alloc_temp();
                    let expr = std::mem::replace(&mut tag, jsast::id(tmp.clone()));
                    pre_assigns.push(jsast::assign(jsast::AssignTarget::ident(tmp), expr));
                }
                let mut sequence =
                    Vec::with_capacity(setups.len() + pre_assigns.len() + writes.len() + 1);
                sequence.extend(setups);
                sequence.extend(pre_assigns);
                for (name, (_, payload)) in spill_names.into_iter().zip(writes) {
                    sequence.push(jsast::assign(jsast::AssignTarget::ident(name), payload));
                }
                sequence.push(tag);
                Ok(jsast::ret(jsast::seq(sequence)))
            }
            super::super::PendingTaggedReturn::Virtual { lanes, shape } => {
                let total_variants = value::enum_variants(self.table, shape.ty).len();
                let groups = Self::grouped_tagged_payload_slots(&shape, false);
                if groups.is_empty() {
                    return Ok(jsast::ret(lanes[0].clone()));
                }
                if groups.len() == 1 {
                    let (active, slots) = groups.into_iter().next().expect("len == 1");
                    if active.len() == total_variants {
                        return Ok(jsast::ret(self.emit_flat_lane_return_seq(None, lanes)));
                    }
                    let Some(cond) = value::tagged_variants_present_cond(
                        self.table,
                        self.interns,
                        shape.ty,
                        &lanes[0],
                        &active,
                    ) else {
                        return Err(decline(
                            OpClass::Terminator,
                            "virtual tagged return active-variant guard failed",
                        ));
                    };
                    let mut active_seq = Vec::with_capacity(slots.len() + 1);
                    for slot_idx in slots {
                        active_seq.push(jsast::assign(
                            jsast::AssignTarget::ident(spill_name_of(self.spills(), slot_idx + 1)),
                            lanes[1 + slot_idx as usize].clone(),
                        ));
                    }
                    active_seq.push(lanes[0].clone());
                    return Ok(jsast::ret(jsast::cond(
                        cond,
                        jsast::seq(active_seq),
                        lanes[0].clone(),
                    )));
                }
                let mut seq = Vec::with_capacity(groups.len() + 1);
                for (active, slots) in groups {
                    let mut assigns: Vec<Expr> = slots
                        .into_iter()
                        .map(|slot_idx| {
                            jsast::assign(
                                jsast::AssignTarget::ident(spill_name_of(
                                    self.spills(),
                                    slot_idx + 1,
                                )),
                                lanes[1 + slot_idx as usize].clone(),
                            )
                        })
                        .collect();
                    if active.len() == total_variants {
                        seq.extend(assigns);
                    } else {
                        let Some(cond) = value::tagged_variants_present_cond(
                            self.table,
                            self.interns,
                            shape.ty,
                            &lanes[0],
                            &active,
                        ) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual tagged multi-group return guard failed",
                            ));
                        };
                        let rhs = if assigns.len() == 1 {
                            assigns.pop().expect("len == 1")
                        } else {
                            jsast::seq(assigns)
                        };
                        seq.push(jsast::binary(BinOp::And, cond, rhs));
                    }
                }
                seq.push(lanes[0].clone());
                Ok(jsast::ret(jsast::seq(seq)))
            }
            super::super::PendingTaggedReturn::Canonical { value, shape } => {
                let Some(keys) = value::tagged_product_keys(self.table, self.interns, &shape)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical tagged return has an unprintable product shape",
                    ));
                };
                let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
                let (setup, value) = self.reread(value, &reads);
                let Some(mut lanes) =
                    value::tagged_product_lanes(self.table, self.interns, &shape, value)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical tagged return lanes do not agree with its type",
                    ));
                };
                let total_variants = value::enum_variants(self.table, shape.ty).len();
                let has_partial_gc = (0..shape.payload_lanes).any(|s| {
                    shape.slot_may_hold_object(s)
                        && shape.active_variants_for_slot(s).len() < total_variants
                });
                if !has_partial_gc {
                    return Ok(jsast::ret(self.emit_flat_lane_return_seq(setup, lanes)));
                }
                let groups = Self::grouped_tagged_payload_slots(&shape, false);
                let mut seq = Vec::new();
                if let Some(setup) = setup {
                    seq.push(setup);
                }
                let tag_expr = std::mem::replace(&mut lanes[0], jsast::undefined());
                let tag_id = if matches!(tag_expr, Expr::Ident(_)) {
                    tag_expr
                } else {
                    let tmp = self.alloc_temp();
                    seq.push(jsast::assign(
                        jsast::AssignTarget::ident(tmp.clone()),
                        tag_expr,
                    ));
                    jsast::id(tmp)
                };
                let mut written_spills: Vec<String> = Vec::new();
                for (active, slots) in groups {
                    let mut group_spills = Vec::with_capacity(slots.len());
                    let mut group_exprs = Vec::with_capacity(slots.len());
                    for slot_idx in slots {
                        let spill_name = spill_name_of(self.spills(), slot_idx + 1);
                        let mut payload = std::mem::replace(
                            &mut lanes[1 + slot_idx as usize],
                            jsast::undefined(),
                        );
                        if written_spills
                            .iter()
                            .chain(group_spills.iter())
                            .any(|s| super::super::ast_util::expr_mentions_ident(&payload, s))
                        {
                            let tmp = self.alloc_temp();
                            let expr = std::mem::replace(&mut payload, jsast::id(tmp.clone()));
                            seq.push(jsast::assign(jsast::AssignTarget::ident(tmp), expr));
                        }
                        group_spills.push(spill_name);
                        group_exprs.push(payload);
                    }
                    let mut assigns: Vec<Expr> = group_spills
                        .iter()
                        .cloned()
                        .zip(group_exprs)
                        .map(|(name, payload)| {
                            jsast::assign(jsast::AssignTarget::ident(name), payload)
                        })
                        .collect();
                    written_spills.extend(group_spills);
                    if active.len() == total_variants {
                        seq.extend(assigns);
                    } else {
                        let Some(cond) = value::tagged_variants_present_cond(
                            self.table,
                            self.interns,
                            shape.ty,
                            &tag_id,
                            &active,
                        ) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "canonical tagged return active-variant guard failed",
                            ));
                        };
                        let rhs = if assigns.len() == 1 {
                            assigns.pop().expect("len == 1")
                        } else {
                            jsast::seq(assigns)
                        };
                        seq.push(jsast::binary(BinOp::And, cond, rhs));
                    }
                }
                seq.push(tag_id);
                Ok(jsast::ret(jsast::seq(seq)))
            }
        }
    }

    /// Extends `VirtualTagged` carrier admission beyond `ensure_virtual_carriers` to cover
    /// immutable field borrows (`if let Enum::Variant(ref x) = res` — both direct field borrows
    /// and whole-enum immutable borrows projecting `[Deref, Downcast(v), Field(f)]`) whose uses
    /// are strictly `Deref` or read-only `rc_direct` `rc_cell_ops` calls, as well as direct
    /// `rc_direct` `OpKind::Drop` on `[Downcast(v), Field(f)]`.
    #[expect(
        clippy::too_many_lines,
        reason = "extended VirtualTagged fixed-point carrier analysis with immutable field borrow and direct RcDrop auditing"
    )]
    pub(super) fn extend_virtual_tagged_carriers(
        &mut self,
    ) -> super::direct_rc::VirtualTaggedBorrowInfo {
        use std::collections::{BTreeMap, BTreeSet};

        use mires_jir_ssa::repr::{Carrier, Proj, RBlockId, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{ConstTree, DropGlue, StandardOperation};

        use super::direct_rc::{
            is_readonly_or_drop_rc_op, VirtualTaggedBorrowInfo, VirtualTaggedFieldDrop,
            VirtualTaggedFieldRoot,
        };

        self.ensure_virtual_carriers();
        let Some(abi) = self.env.abi_plan() else {
            return VirtualTaggedBorrowInfo::default();
        };

        let tagged_target = self
            .env
            .target_abi()
            .and_then(|sig| sig.result.as_ref())
            .and_then(|r| r.tagged())
            .filter(|shape| shape.is_small_virtual_enum(self.env.table))
            .cloned();
        let mut tagged_calls = BTreeMap::new();
        let mut tagged_relevant = BTreeMap::new();
        if let Some(ref shape) = tagged_target {
            tagged_relevant.insert(shape.ty, shape.clone());
        }
        if self.env.has_any_call() {
            for block in &self.env.func.blocks {
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    if semantic.is_host() {
                        continue;
                    }
                    let Some(shape) = abi
                        .call_signature(*item)
                        .and_then(|sig| sig.result.as_ref())
                        .and_then(|r| r.tagged())
                        .filter(|shape| shape.is_small_virtual_enum(self.env.table))
                    else {
                        continue;
                    };
                    tagged_relevant.insert(shape.ty, shape.clone());
                    if let Some(res) = op.result {
                        tagged_calls.insert(res, shape.clone());
                    }
                }
            }
        }
        if tagged_relevant.is_empty() {
            return VirtualTaggedBorrowInfo::default();
        }

        #[derive(Clone, Copy, Eq, PartialEq)]
        enum VtCandKind {
            Existing,
            Call,
            Phi,
            Construct,
            Alias(ValueId),
        }

        let variant_valid =
            |shape: &crate::plan::abi_flat::TaggedShape, variant: u32, field_count: usize| {
                value::enum_variants(self.env.table, shape.ty)
                    .get(variant as usize)
                    .is_some_and(|vdesc| vdesc.fields.len() <= field_count)
            };
        let has_slot_or_inline =
            |v: ValueId| self.env.is_inline(v) || self.env.name_of(v).is_some();

        let mut cands: BTreeMap<ValueId, (crate::plan::abi_flat::TaggedShape, VtCandKind)> =
            BTreeMap::new();
        let mut has_new_cand = false;

        // Seed already-virtualized `VirtualTagged` values as `Existing` so new candidates can
        // join with them without re-allocating or mutating existing slots.
        for (v, _) in self.env.func.values.iter_enumerated() {
            if let Some(super::super::SpecialValueRepr::VirtualTagged(vt)) =
                self.state.special_value(v)
            {
                cands.insert(v, (vt.shape.clone(), VtCandKind::Existing));
            }
        }

        for (res, shape) in tagged_calls {
            if cands.contains_key(&res) || self.state.special_value(res).is_some() {
                continue;
            }
            let Some(def) = self.env.func.values.get(res) else {
                continue;
            };
            if def.ty == shape.ty
                && def.carrier == Carrier::Baseline
                && has_slot_or_inline(res)
                && self.env.byte_view(res).is_none()
            {
                cands.insert(res, (shape, VtCandKind::Call));
                has_new_cand = true;
            }
        }
        for (block_id, block) in self.env.func.blocks.iter_enumerated() {
            if block_id == RBlockId(0) {
                continue;
            }
            for &param in &block.params {
                if cands.contains_key(&param) || self.state.special_value(param).is_some() {
                    continue;
                }
                let Some(def) = self.env.func.values.get(param) else {
                    continue;
                };
                let Some(shape) = tagged_relevant.get(&def.ty) else {
                    continue;
                };
                if def.carrier == Carrier::Baseline
                    && !self.env.plan.physical_slices.contains(&param)
                    && !self.env.plan.physical_slots.contains(&param)
                    && self.env.byte_view(param).is_none()
                    && self.env.name_of(param).is_some()
                {
                    cands.insert(param, (shape.clone(), VtCandKind::Phi));
                    has_new_cand = true;
                }
            }
        }
        for block in &self.env.func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if cands.contains_key(&res)
                    || self.state.special_value(res).is_some()
                    || !has_slot_or_inline(res)
                    || self.env.byte_view(res).is_some()
                {
                    continue;
                }
                let Some(def) = self.env.func.values.get(res) else {
                    continue;
                };
                if def.carrier != Carrier::Baseline {
                    continue;
                }
                let Some(shape) = tagged_relevant.get(&def.ty) else {
                    continue;
                };
                match &op.kind {
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if *ty == shape.ty
                        && variant_valid(shape, *variant, fields.len())
                        && fields.iter().all(|&f| self.env.byte_view(f).is_none()) =>
                    {
                        cands.insert(res, (shape.clone(), VtCandKind::Construct));
                        has_new_cand = true;
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields })
                        if variant_valid(shape, variant.as_u32(), fields.len()) =>
                    {
                        cands.insert(res, (shape.clone(), VtCandKind::Construct));
                        has_new_cand = true;
                    }
                    OpKind::Move(src) => {
                        cands.insert(res, (shape.clone(), VtCandKind::Alias(*src)));
                        has_new_cand = true;
                    }
                    OpKind::Copy(src) if !shape.payload_needs_clone(self.env.table) => {
                        cands.insert(res, (shape.clone(), VtCandKind::Alias(*src)));
                        has_new_cand = true;
                    }
                    _ => {}
                }
            }
        }

        if !has_new_cand {
            return VirtualTaggedBorrowInfo::default();
        }

        // Pre-index op and terminator uses across the function once.
        let mut ops_by_val: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut term_uses: BTreeSet<ValueId> = BTreeSet::new();
        let mut incoming: IndexVec<RBlockId, Vec<&[ValueId]>> =
            IndexVec::from_elem(Vec::new(), self.env.func.blocks.len());
        for (bi, block) in self.env.func.blocks.iter_enumerated() {
            block.term.for_each_use(|v| {
                term_uses.insert(v);
            });
            for (target_block, args) in block.term.edges() {
                if let Some(slot) = incoming.get_mut(target_block) {
                    slot.push(args);
                }
            }
            for (oi, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|v| {
                    let list = ops_by_val.entry(v).or_default();
                    if list.last().copied() != Some((bi, oi)) {
                        list.push((bi, oi));
                    }
                });
            }
        }

        let resolves_to_inline_construct = |mut v: ValueId,
                                            cands: &BTreeMap<
            ValueId,
            (crate::plan::abi_flat::TaggedShape, VtCandKind),
        >| {
            for _ in 0..32 {
                match cands.get(&v) {
                    Some((_, VtCandKind::Construct)) => return self.env.is_inline(v),
                    Some((_, VtCandKind::Alias(src))) if self.env.is_inline(v) => v = *src,
                    _ => return false,
                }
            }
            true
        };

        let parse_field_path = |path: &[Proj],
                                require_leading_deref: bool|
         -> Option<(u32, u32, mires_object::jir::semantic::TypeId)> {
            let tail = if require_leading_deref {
                let Some(Proj::Deref) = path.first() else {
                    return None;
                };
                &path[1..]
            } else {
                path
            };
            match tail {
                [Proj::Downcast { variant }, Proj::Field { field, ty }] => {
                    Some((*variant, *field, *ty))
                }
                [Proj::Field { field, ty }] => Some((0, *field, *ty)),
                _ => None,
            }
        };

        let audit_field_ref_uses = |v_ref: ValueId,
                                    field_ty: mires_object::jir::semantic::TypeId|
         -> Option<BTreeSet<ValueId>> {
            if self.env.plan.physical_slots.contains(&v_ref)
                || self.state.special_value(v_ref).is_some()
                || self.env.byte_view(v_ref).is_some()
            {
                return None;
            }
            let allow_direct_deref = !self.env.table.needs_clone(field_ty);
            let mut aliases = BTreeSet::new();
            let mut queue = Vec::new();
            aliases.insert(v_ref);
            queue.push(v_ref);
            while let Some(a) = queue.pop() {
                if term_uses.contains(&a) {
                    return None;
                }
                let Some(sites) = ops_by_val.get(&a) else {
                    continue;
                };
                for &(bi, oi) in sites {
                    let op = self.env.func.blocks[bi].op(oi)?;
                    match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == a => {
                            let res = op.result?;
                            if self.env.plan.physical_slots.contains(&res)
                                || self.state.special_value(res).is_some()
                                || self.env.byte_view(res).is_some()
                            {
                                return None;
                            }
                            if aliases.insert(res) {
                                queue.push(res);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if *src == a && path.as_slice() == [Proj::Deref] => {
                            let res = op.result?;
                            if self.env.plan.physical_slots.contains(&res)
                                || self.state.special_value(res).is_some()
                                || self.env.byte_view(res).is_some()
                            {
                                return None;
                            }
                            if aliases.insert(res) {
                                queue.push(res);
                            }
                        }
                        OpKind::Deref(ptr) if *ptr == a && allow_direct_deref => {
                            if let Some(res) = op.result {
                                if self.state.special_value(res).is_some()
                                    || self.env.plan.physical_slices.contains(&res)
                                    || self.env.is_i64_pair_value(res)
                                    || self.env.is_i128_limbs_value(res)
                                    || self.env.byte_view(res).is_some()
                                {
                                    return None;
                                }
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == a && path.is_empty() => {}
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            ..
                        } => {
                            let name = self.env.interns.str(*link_name)?;
                            let inop = self.env.plans.repr.rc_cell_ops?.get(name)?;
                            if !inop.rc_direct || !is_readonly_or_drop_rc_op(inop.op, args.len()) {
                                return None;
                            }
                            if let Some(res) = op.result {
                                if self.state.special_value(res).is_some()
                                    || self.env.plan.physical_slices.contains(&res)
                                    || self.env.is_i64_pair_value(res)
                                    || self.env.is_i128_limbs_value(res)
                                    || self.env.byte_view(res).is_some()
                                {
                                    return None;
                                }
                            }
                        }
                        _ => return None,
                    }
                }
            }
            Some(aliases)
        };

        let audit_field_drop =
            |shape: &crate::plan::abi_flat::TaggedShape,
             path: &[Proj],
             require_leading_deref: bool,
             glue: &DropGlue|
             -> Option<(u32, u32, crate::plan::rc_cell::RcCellInlineOp)> {
                let DropGlue::Direct(target) = glue else {
                    return None;
                };
                let (variant, field, field_ty) = parse_field_path(path, require_leading_deref)?;
                if self.env.table.is_zst(field_ty) || !shape.fields.contains(&(variant, field)) {
                    return None;
                }
                let name = self.env.interns.str(target.link_name)?;
                let inop = self.env.plans.repr.rc_cell_ops?.get(name)?;
                (inop.rc_direct && inop.op == StandardOperation::RcDrop)
                    .then(|| (variant, field, inop.clone()))
            };

        struct WholeBorrowAudit {
            whole_aliases: BTreeSet<ValueId>,
            field_borrows: Vec<(ValueId, u32, u32, BTreeSet<ValueId>)>,
            field_drops: Vec<(
                (RBlockId, usize),
                u32,
                u32,
                crate::plan::rc_cell::RcCellInlineOp,
            )>,
        }

        let audit_whole_borrow = |v_whole: ValueId,
                                  shape: &crate::plan::abi_flat::TaggedShape|
         -> Option<WholeBorrowAudit> {
            if self.env.plan.physical_slots.contains(&v_whole)
                || self.state.special_value(v_whole).is_some()
                || self.env.byte_view(v_whole).is_some()
            {
                return None;
            }
            let mut whole_aliases = BTreeSet::new();
            let mut field_borrows = Vec::new();
            let mut field_drops = Vec::new();
            let mut queue = Vec::new();
            whole_aliases.insert(v_whole);
            queue.push(v_whole);
            while let Some(w) = queue.pop() {
                if term_uses.contains(&w) {
                    return None;
                }
                let Some(sites) = ops_by_val.get(&w) else {
                    continue;
                };
                for &(bi, oi) in sites {
                    let op = self.env.func.blocks[bi].op(oi)?;
                    match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == w => {
                            let res = op.result?;
                            if self.env.plan.physical_slots.contains(&res)
                                || self.state.special_value(res).is_some()
                                || self.env.byte_view(res).is_some()
                            {
                                return None;
                            }
                            if whole_aliases.insert(res) {
                                queue.push(res);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if *src == w => {
                            let res = op.result?;
                            if path.as_slice() == [Proj::Deref] {
                                if self.env.plan.physical_slots.contains(&res)
                                    || self.state.special_value(res).is_some()
                                    || self.env.byte_view(res).is_some()
                                {
                                    return None;
                                }
                                if whole_aliases.insert(res) {
                                    queue.push(res);
                                }
                            } else {
                                let (variant, field, field_ty) = parse_field_path(path, true)?;
                                if self.env.table.is_zst(field_ty)
                                    || !shape.fields.contains(&(variant, field))
                                {
                                    return None;
                                }
                                let aliases = audit_field_ref_uses(res, field_ty)?;
                                field_borrows.push((res, variant, field, aliases));
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == w && path.is_empty() => {}
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue,
                        } if *r == w => {
                            let (variant, field, inop) = audit_field_drop(shape, path, true, glue)?;
                            field_drops.push(((bi, oi), variant, field, inop));
                        }
                        _ => return None,
                    }
                }
            }
            Some(WholeBorrowAudit {
                whole_aliases,
                field_borrows,
                field_drops,
            })
        };

        // Fixed-point pruning (preserving `Existing` entries unconditionally).
        loop {
            let mut remove: BTreeSet<ValueId> = BTreeSet::new();

            for (block_id, block) in self.env.func.blocks.iter_enumerated() {
                if block_id == RBlockId(0) {
                    continue;
                }
                let edges = incoming.get(block_id).map(Vec::as_slice);
                for (pos, &param) in block.params.iter().enumerate() {
                    let Some((shape, VtCandKind::Phi)) = cands.get(&param) else {
                        continue;
                    };
                    let Some(edges) = edges.filter(|e| !e.is_empty()) else {
                        remove.insert(param);
                        continue;
                    };
                    let all_ok = edges.iter().all(|args| {
                        args.get(pos)
                            .and_then(|arg| cands.get(arg))
                            .is_some_and(|(s, _)| s == shape)
                    });
                    if !all_ok {
                        remove.insert(param);
                    }
                }
            }

            for (&v, (shape, kind)) in &cands {
                if let VtCandKind::Alias(src) = *kind {
                    if !cands.get(&src).is_some_and(|(s, _)| s == shape) {
                        remove.insert(v);
                    }
                }
            }

            let mut construct_used: BTreeSet<ValueId> = BTreeSet::new();
            for block in &self.env.func.blocks {
                for op in block.all_ops() {
                    op.kind.for_each_use(|u| {
                        let Some((shape, kind)) = cands.get(&u) else {
                            return;
                        };
                        if *kind == VtCandKind::Existing {
                            return;
                        }
                        let ok = match &op.kind {
                            OpKind::Discriminant(base) if *base == u => {
                                !resolves_to_inline_construct(u, &cands)
                            }
                            OpKind::Field {
                                base,
                                variant,
                                field,
                            } if *base == u => {
                                if resolves_to_inline_construct(u, &cands)
                                    || op.result.is_some_and(|r| self.env.byte_view(r).is_some())
                                {
                                    false
                                } else {
                                    let vi = variant.unwrap_or(0);
                                    let res_zst = op
                                        .result
                                        .and_then(|r| self.env.func.ty(r))
                                        .is_some_and(|t| self.env.table.is_zst(t));
                                    res_zst || shape.fields.contains(&(vi, *field))
                                }
                            }
                            OpKind::Move(src) | OpKind::Copy(src) if *src == u => {
                                let ok = op.result.is_some_and(|r| {
                                    cands.get(&r).is_some_and(|(rs, _)| rs == shape)
                                });
                                if ok && *kind == VtCandKind::Construct {
                                    construct_used.insert(u);
                                }
                                ok
                            }
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if *r == u && path.is_empty() => true,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue,
                            } if *r == u && !resolves_to_inline_construct(u, &cands) => {
                                audit_field_drop(shape, path, false, glue).is_some()
                            }
                            OpKind::BorrowView {
                                root: Root::Value(r),
                                path,
                                ..
                            } if *r == u && !resolves_to_inline_construct(u, &cands) => {
                                if let Some(res) = op.result {
                                    if path.is_empty() {
                                        audit_whole_borrow(res, shape).is_some()
                                    } else if let Some((variant, field, field_ty)) =
                                        parse_field_path(path, false)
                                    {
                                        !self.env.table.is_zst(field_ty)
                                            && shape.fields.contains(&(variant, field))
                                            && audit_field_ref_uses(res, field_ty).is_some()
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !ok {
                            remove.insert(u);
                        }
                    });
                }
                match &block.term {
                    RTerm::Return(Some(u)) => {
                        if let Some((shape, kind)) = cands.get(u) {
                            if *kind != VtCandKind::Existing {
                                if tagged_target.as_ref() != Some(shape) {
                                    remove.insert(*u);
                                } else if *kind == VtCandKind::Construct {
                                    construct_used.insert(*u);
                                }
                            }
                        }
                    }
                    RTerm::Switch { scrut, .. } => {
                        if matches!(cands.get(scrut), Some((_, k)) if *k != VtCandKind::Existing) {
                            remove.insert(*scrut);
                        }
                    }
                    RTerm::Throw(Some(u)) => {
                        if matches!(cands.get(u), Some((_, k)) if *k != VtCandKind::Existing) {
                            remove.insert(*u);
                        }
                    }
                    _ => {}
                }
                for (target_block, args) in block.term.edges() {
                    let target_params = self
                        .env
                        .func
                        .blocks
                        .get(target_block)
                        .map(|b| b.params.as_slice());
                    for (pos, arg) in args.iter().enumerate() {
                        let Some((shape, kind)) = cands.get(arg) else {
                            continue;
                        };
                        if *kind == VtCandKind::Existing {
                            continue;
                        }
                        let ok = target_block != RBlockId(0)
                            && target_params
                                .and_then(|ps| ps.get(pos))
                                .and_then(|p| cands.get(p))
                                .is_some_and(|(ps, _)| ps == shape);
                        if !ok {
                            remove.insert(*arg);
                        } else if *kind == VtCandKind::Construct {
                            construct_used.insert(*arg);
                        }
                    }
                }
            }

            for (&v, (_, kind)) in &cands {
                if *kind == VtCandKind::Construct && !construct_used.contains(&v) {
                    remove.insert(v);
                }
            }

            if remove.is_empty() {
                break;
            }
            for v in remove {
                cands.remove(&v);
            }
        }

        let new_entries: Vec<(ValueId, crate::plan::abi_flat::TaggedShape, VtCandKind)> = cands
            .iter()
            .filter(|(_, (_, kind))| *kind != VtCandKind::Existing)
            .map(|(&v, (shape, kind))| (v, shape.clone(), *kind))
            .collect();
        if new_entries.is_empty() {
            return VirtualTaggedBorrowInfo::default();
        }

        // Collect all surviving field borrows / whole borrows / field drops on newly virtualized
        // candidates before mutating `self.state`.
        let mut info = VirtualTaggedBorrowInfo::default();
        let new_set: BTreeSet<ValueId> = new_entries.iter().map(|(v, _, _)| *v).collect();
        let mut pending_roots: Vec<(ValueId, ValueId, u32, u32, BTreeSet<ValueId>)> = Vec::new();
        for (bi, block) in self.env.func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(u),
                        path,
                        ..
                    } if new_set.contains(u) => {
                        let Some((shape, _)) = cands.get(u) else {
                            continue;
                        };
                        let Some(res) = op.result else { continue };
                        if path.is_empty() {
                            if let Some(WholeBorrowAudit {
                                whole_aliases,
                                field_borrows,
                                field_drops,
                            }) = audit_whole_borrow(res, shape)
                            {
                                info.whole_refs.extend(whole_aliases);
                                for (root_v, variant, field, aliases) in field_borrows {
                                    pending_roots.push((root_v, *u, variant, field, aliases));
                                }
                                for (loc, variant, field, inop) in field_drops {
                                    info.field_drops.insert(
                                        loc,
                                        VirtualTaggedFieldDrop {
                                            tagged_val: *u,
                                            variant,
                                            field,
                                            inline: inop,
                                        },
                                    );
                                }
                            }
                        } else if let Some((variant, field, field_ty)) =
                            parse_field_path(path, false)
                        {
                            if let Some(aliases) = audit_field_ref_uses(res, field_ty) {
                                pending_roots.push((res, *u, variant, field, aliases));
                            }
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(u),
                        path,
                        glue,
                    } if new_set.contains(u) && !path.is_empty() => {
                        let Some((shape, _)) = cands.get(u) else {
                            continue;
                        };
                        if let Some((variant, field, inop)) =
                            audit_field_drop(shape, path, false, glue)
                        {
                            info.field_drops.insert(
                                (bi, oi),
                                VirtualTaggedFieldDrop {
                                    tagged_val: *u,
                                    variant,
                                    field,
                                    inline: inop,
                                },
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        // Install newly virtualized `VirtualTagged` slots/aliases into `self.state`.
        for (v, shape, kind) in new_entries {
            let lane_count = 1 + shape.payload_lanes as usize;
            let rep = match kind {
                VtCandKind::Call => {
                    let primary = if self.env.is_inline(v) {
                        self.state.alloc_temp(&self.env.plan.globals)
                    } else {
                        self.env.name_of(v).expect("checked name").to_owned()
                    };
                    let mut lane_vars = Vec::with_capacity(lane_count);
                    lane_vars.push(primary);
                    for _ in 1..lane_count {
                        lane_vars.push(self.state.alloc_temp(&self.env.plan.globals));
                    }
                    super::super::VirtualTaggedRep::Slot { lane_vars }
                }
                VtCandKind::Phi => {
                    let primary = self.env.name_of(v).expect("checked name").to_owned();
                    let mut lane_vars = Vec::with_capacity(lane_count);
                    lane_vars.push(primary);
                    for _ in 1..lane_count {
                        lane_vars.push(self.state.alloc_temp(&self.env.plan.globals));
                    }
                    super::super::VirtualTaggedRep::Slot { lane_vars }
                }
                VtCandKind::Construct if self.env.is_inline(v) => {
                    super::super::VirtualTaggedRep::InlineConstruct
                }
                VtCandKind::Alias(src) if self.env.is_inline(v) => {
                    super::super::VirtualTaggedRep::InlineAlias(src)
                }
                VtCandKind::Construct | VtCandKind::Alias(_) => {
                    let primary = self.env.name_of(v).expect("checked name").to_owned();
                    let mut lane_vars = Vec::with_capacity(lane_count);
                    lane_vars.push(primary);
                    for _ in 1..lane_count {
                        lane_vars.push(self.state.alloc_temp(&self.env.plan.globals));
                    }
                    super::super::VirtualTaggedRep::Slot { lane_vars }
                }
                VtCandKind::Existing => unreachable!("filtered above"),
            };
            self.state.insert_special_value(
                v,
                super::super::SpecialValueRepr::VirtualTagged(super::super::VirtualTagged {
                    shape,
                    rep,
                }),
            );
        }

        // Allocate snapshot temps for surviving virtual tagged field borrows.
        for (root_v, tagged_val, variant, field, aliases) in pending_roots {
            let snap_var = self.state.alloc_temp(&self.env.plan.globals);
            info.root_field_refs.insert(
                root_v,
                VirtualTaggedFieldRoot {
                    tagged_val,
                    variant,
                    field,
                    snap_var,
                },
            );
            for alias in aliases {
                info.field_ref_aliases.insert(alias, root_v);
            }
        }

        info
    }
}

#[cfg(test)]
mod virtual_tagged_tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{
        BlockTarget, CallLikeThrowingOpKind, Func, FuncBuilder, OpKind, RCallee, RTerm, SwitchCase,
    };
    use mires_jsast::jsast::{self, Stmt};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, SpecializedEnumRepr, TypeDescriptor,
        TypeKind, VariantDescriptor, WireEnumRepr,
    };
    use mires_object::jir::DropKind;
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use crate::lower::fuse;
    use crate::lower::js::JsCx;
    use crate::plan::abi_flat::{AbiPlan, FlatResult, FlatSig, TaggedLane, TaggedShape};

    fn render_runnable_func(
        name: &str,
        func: &Func,
        interns: &Interns,
        abi: Option<&AbiPlan>,
        target_abi: Option<&FlatSig>,
    ) -> String {
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan = fuse::plan_raw(func, None, &interns.types, interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let active_abi = abi.map(|p| crate::lower::ActiveAbi::new(p).with_target(target_abi));
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                phase: crate::lower::LoweringPhase::Final {
                    abi: active_abi,
                    bigints: None,
                },
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let structured =
            crate::lower::structure::structure_raw(func, &plan, &interns.types).expect("structure");
        let (mut body, tmps) = super::super::emit(&mut cx, structured.region).expect("emit");
        let params: Vec<String> = func
            .params()
            .iter()
            .map(|v| plan.names.get(v).cloned().unwrap_or_default())
            .collect();
        let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();
        let mut locals: BTreeSet<String> = BTreeSet::new();
        for name in plan.names.values() {
            if !param_set.contains(name.as_str()) {
                locals.insert(name.clone());
            }
        }
        for name in &plan.copy_temps {
            if !param_set.contains(name.as_str()) {
                locals.insert(name.clone());
            }
        }
        if let Some(invoke) = &plan.invoke {
            for name in invoke.declared_locals() {
                if !param_set.contains(name) {
                    locals.insert(name.to_owned());
                }
            }
        }
        for tmp in cx.temps().into_iter().chain(tmps) {
            if !param_set.contains(tmp.as_str()) {
                locals.insert(tmp);
            }
        }
        if !locals.is_empty() {
            let decls: Vec<Stmt> = locals
                .into_iter()
                .map(|ident| Stmt::Let(ident, None))
                .collect();
            let mut full = Vec::with_capacity(decls.len() + body.len());
            full.extend(decls);
            full.extend(body);
            body = full;
        }
        let decl = jsast::function(name.to_owned(), params, body);
        jsast::stmt_to_string(&decl)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end VirtualTagged lowering + Node execution test across recursive Phi/Invoke, unboxed, escaping, and discarded callers"
    )]
    fn virtual_tagged_three_variant_enum_lowers_zero_alloc_phi_recursive_invoke_escaping_and_executes_in_node(
    ) {
        let mut interns = Interns::new();
        let s_unchanged = interns.intern_str("Unchanged");
        let s_removed = interns.intern_str("Removed");
        let s_replaced = interns.intern_str("Replaced");
        let s_f0 = interns.intern_str("_0");
        let s_rc = interns.intern_str("RcNode");
        let s_step = interns.intern_str("hamt_step");

        let t_u32 = TypeId(1);
        let t_rc = TypeId(2);
        let t_upd = TypeId(3);

        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_u32,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: false,
            },
        };
        u32_d.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(u32_d);

        let rc_d = TypeDescriptor {
            id: t_rc,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_rc,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: false,
            },
        };
        interns.types.insert(rc_d);

        let upd_d = TypeDescriptor {
            id: t_upd,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_unchanged,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_removed,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: s_replaced,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_rc,
                                offset: 4,
                            }]),
                            logical_discr: 2,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_upd,
                byte_element: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                is_freeze: false,
            },
        };
        interns.types.insert(upd_d);
        interns
            .types
            .set_specialized_enum_repr(t_upd, SpecializedEnumRepr::IntTag { fieldless: false });

        let shape = TaggedShape {
            ty: t_upd,
            lanes: vec![TaggedLane {
                variant: 2,
                field: 0,
                present_variants: vec![2],
                node: crate::plan::abi_flat::ProductNode::Leaf {
                    ty: t_rc,
                    components: vec![crate::plan::abi_flat::LaneComponent::Value],
                },
                slot_offset: 0,
                may_hold_object: vec![true],
            }],
            payload_lanes: 1,
            fields: vec![(2, 0)],
        };
        assert!(shape.is_small_virtual_enum(&interns.types));

        let step_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 10,
            },
            instantiation: 0,
        };
        let step_sig = FlatSig {
            params: vec![None, None],
            result: Some(FlatResult::tagged_result(t_upd, shape)),
            spill: 1,
            returns_out_field: false,
        };
        // Note: NO sentinel_err_name configured — VirtualTagged must work without `$se`!
        let abi = AbiPlan::for_target_test(
            step_id,
            JsName::new("hamt_step".to_owned()),
            step_sig.clone(),
        );

        // 1. Recursive `hamt_step(mode, node) -> UpdateResult`:
        //    mode 0 -> Unchanged (via Phi)
        //    mode 1 -> Removed (via Phi)
        //    mode 2 -> Replaced(node) (via Phi)
        //    mode >= 3 -> Invoke hamt_step(mode - 3, node):
        //       case 0 (Unchanged) -> direct Return(Unchanged)
        //       case 1 (Removed)   -> pass `sub` through Phi -> Return(Phi)
        //       case 2 (Replaced)  -> extract Field(sub, 2, 0), construct Replaced(n) -> Phi -> Return(Phi)
        let mut sb = FuncBuilder::new(
            step_id,
            Signature {
                arguments: vec![t_u32, t_rc],
                result: t_upd,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let mode = sb.param(t_u32, OriginId(0));
        let node = sb.param(t_rc, OriginId(0));
        let b0 = sb.block();
        let b1 = sb.block();
        let b2 = sb.block();
        let b_rec = sb.block();
        let b_norm = sb.block();
        let b_unwind = sb.block();
        let b_u = sb.block();
        let b_rem = sb.block();
        let b_rep = sb.block();
        let b_ret = sb.block();
        let p_ret = sb.block_param(b_ret, t_upd, OriginId(0));

        sb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: mode,
                scrut_ty: t_u32,
                cases: vec![
                    SwitchCase::bare(0, b0),
                    SwitchCase::bare(1, b1),
                    SwitchCase::bare(2, b2),
                ],
                default: BlockTarget::bare(b_rec),
            },
        );
        let c0 = sb.op(
            b0,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_upd,
            OriginId(0),
        );
        sb.terminate(b0, RTerm::Goto(BlockTarget::new(b_ret, vec![c0])));
        let c1 = sb.op(
            b1,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 1,
                active_field: None,
                fields: Vec::new(),
            },
            t_upd,
            OriginId(0),
        );
        sb.terminate(b1, RTerm::Goto(BlockTarget::new(b_ret, vec![c1])));
        let c2 = sb.op(
            b2,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 2,
                active_field: None,
                fields: vec![node],
            },
            t_upd,
            OriginId(0),
        );
        sb.terminate(b2, RTerm::Goto(BlockTarget::new(b_ret, vec![c2])));

        let three = sb.op(
            b_rec,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let next_mode = sb.op(
            b_rec,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: mode,
                r: three,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        let sub = sb.invoke_op(
            b_rec,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![next_mode, node],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_upd,
            OriginId(0),
            BlockTarget::bare(b_norm),
            BlockTarget::bare(b_unwind),
        );
        sb.terminate(b_unwind, RTerm::Throw(None));
        let discr = sb.op(b_norm, OpKind::Discriminant(sub), t_u32, OriginId(0));
        sb.terminate(
            b_norm,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_u), SwitchCase::bare(1, b_rem)],
                default: BlockTarget::bare(b_rep),
            },
        );
        let dir_u = sb.op(
            b_u,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_upd,
            OriginId(0),
        );
        sb.terminate(b_u, RTerm::Return(Some(dir_u)));
        sb.terminate(b_rem, RTerm::Goto(BlockTarget::new(b_ret, vec![sub])));
        let extracted = sb.op(
            b_rep,
            OpKind::Field {
                base: sub,
                variant: Some(2),
                field: 0,
            },
            t_rc,
            OriginId(0),
        );
        let rebuilt = sb.op(
            b_rep,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 2,
                active_field: None,
                fields: vec![extracted],
            },
            t_upd,
            OriginId(0),
        );
        sb.terminate(b_rep, RTerm::Goto(BlockTarget::new(b_ret, vec![rebuilt])));
        sb.terminate(b_ret, RTerm::Return(Some(p_ret)));
        let step_func = sb.finish();

        // 2. Unboxed caller `unboxed_driver(mode, node) -> u32`: returns 10 / 20 / 30 (and reads payload).
        let mut db = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 11,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32, t_rc],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let dm = db.param(t_u32, OriginId(0));
        let dn = db.param(t_rc, OriginId(0));
        let dres = db.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![dm, dn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_upd,
            OriginId(0),
        );
        let dd = db.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(dres),
            t_u32,
            OriginId(0),
        );
        let db0 = db.block();
        let db1 = db.block();
        let db2 = db.block();
        db.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: dd,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, db0), SwitchCase::bare(1, db1)],
                default: BlockTarget::bare(db2),
            },
        );
        let k10 = db.op(
            db0,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        db.terminate(db0, RTerm::Return(Some(k10)));
        let k20 = db.op(
            db1,
            OpKind::Const(ConstTree::Scalar {
                bits: 20,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        db.terminate(db1, RTerm::Return(Some(k20)));
        let dpay = db.op(
            db2,
            OpKind::Field {
                base: dres,
                variant: Some(2),
                field: 0,
            },
            t_rc,
            OriginId(0),
        );
        let dval = db.op(
            db2,
            OpKind::Field {
                base: dpay,
                variant: None,
                field: 0,
            },
            t_u32,
            OriginId(0),
        );
        db.terminate(db2, RTerm::Return(Some(dval)));
        let driver_func = db.finish();

        // 3. Escaping canonical wrapper `escaping_wrapper(mode, node) -> UpdateResult`.
        let mut wb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 12,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32, t_rc],
                result: t_upd,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let wm = wb.param(t_u32, OriginId(0));
        let wn = wb.param(t_rc, OriginId(0));
        let wres = wb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![wm, wn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_upd,
            OriginId(0),
        );
        wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wres)));
        let wrapper_func = wb.finish();

        // 4. Discarded-result caller `discard_caller(mode, node) -> u32`.
        let mut xb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 13,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32, t_rc],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let xm = xb.param(t_u32, OriginId(0));
        let xn = xb.param(t_rc, OriginId(0));
        xb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![xm, xn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
        );
        let ok99 = xb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        xb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok99)));
        let discard_func = xb.finish();

        let step_js = render_runnable_func(
            "hamt_step",
            &step_func,
            &interns,
            Some(&abi),
            Some(&step_sig),
        );
        let driver_js =
            render_runnable_func("unboxed_driver", &driver_func, &interns, Some(&abi), None);
        let wrapper_js = render_runnable_func(
            "escaping_wrapper",
            &wrapper_func,
            &interns,
            Some(&abi),
            None,
        );
        let discard_js =
            render_runnable_func("discard_caller", &discard_func, &interns, Some(&abi), None);

        assert!(
            !step_js.contains("TAG"),
            "recursive VirtualTagged callee must emit ZERO {{ TAG }} allocations:\n{step_js}"
        );
        assert!(
            step_js.contains("try {"),
            "recursive Invoke must remain guarded:\n{step_js}"
        );
        assert!(
            step_js.contains("$r1 = void 0") || step_js.contains("$r1 = undefined"),
            "recursive VirtualTagged callee must clear $r1 for GC after capturing payload:\n{step_js}"
        );
        assert!(
            !driver_js.contains("TAG"),
            "unboxed VirtualTagged caller must emit ZERO {{ TAG }} allocations:\n{driver_js}"
        );
        assert!(
            driver_js.contains("$r1 = void 0") || driver_js.contains("$r1 = undefined"),
            "unboxed VirtualTagged caller must clear $r1 for GC:\n{driver_js}"
        );
        assert!(
            wrapper_js.contains("TAG: 0")
                && wrapper_js.contains("TAG: 1")
                && wrapper_js.contains("TAG: 2"),
            "escaping caller must materialize canonical objects for all 3 variants:\n{wrapper_js}"
        );
        assert!(
            wrapper_js.contains("$r1 = void 0") || wrapper_js.contains("$r1 = undefined"),
            "escaping caller must clear $r1 for GC:\n{wrapper_js}"
        );
        assert!(
            discard_js.contains("$r1 = void 0") || discard_js.contains("$r1 = undefined"),
            "discarded-result caller must clear $r1 on active payload variant:\n{discard_js}"
        );

        let script = format!(
            r#""use strict";
const __rt = {{ is_abort() {{ return false; }} }};
let $r1 = undefined;
{step_js}
{driver_js}
{wrapper_js}
{discard_js}

const payload = {{ _0: 777 }};

// 1. Prove unit variants (Unchanged=0, Removed=1) perform ZERO writes to $r1!
$r1 = "untouched";
if (hamt_step(0, payload) !== 0) throw new Error("direct mode 0 tag");
if ($r1 !== "untouched") throw new Error("Unchanged must not write $r1: " + $r1);
if (hamt_step(1, payload) !== 1) throw new Error("direct mode 1 tag");
if ($r1 !== "untouched") throw new Error("Removed must not write $r1: " + $r1);
$r1 = undefined;

// 2. Unboxed driver across direct (0,1,2) and recursive (3..8) depths:
const expectedUnboxed = [10, 20, 777, 10, 20, 777, 10, 20, 777];
for (let m = 0; m < expectedUnboxed.length; m++) {{
    const got = unboxed_driver(m, payload);
    if (got !== expectedUnboxed[m]) {{
        throw new Error(`unboxed_driver(${{m}}) = ${{got}}, want ${{expectedUnboxed[m]}}`);
    }}
    if ($r1 !== undefined) {{
        throw new Error(`$r1 leaked after unboxed_driver(${{m}}): ${{JSON.stringify($r1)}}`);
    }}
}}

// 3. Escaping canonical wrapper across direct and recursive depths:
for (let m = 0; m < 9; m++) {{
    const got = escaping_wrapper(m, payload);
    const wantTag = m % 3;
    if (got.TAG !== wantTag) {{
        throw new Error(`escaping_wrapper(${{m}}).TAG = ${{got.TAG}}, want ${{wantTag}}`);
    }}
    if (wantTag === 2) {{
        if (got._0 !== payload) throw new Error(`escaping_wrapper(${{m}})._0 identity mismatch`);
    }} else {{
        if (got._0 !== null) throw new Error(`escaping_wrapper(${{m}})._0 = ${{got._0}}, want null`);
    }}
    if ($r1 !== undefined) {{
        throw new Error(`$r1 leaked after escaping_wrapper(${{m}}): ${{JSON.stringify($r1)}}`);
    }}
}}

// 4. Discarded-result caller clears $r1 on Replaced and leaves $r1 clean on all variants:
for (let m = 0; m < 6; m++) {{
    if (discard_caller(m, payload) !== 99) throw new Error("discard_caller return");
    if ($r1 !== undefined) {{
        throw new Error(`$r1 leaked after discard_caller(${{m}}): ${{JSON.stringify($r1)}}`);
    }}
}}
console.log("VIRTUAL_TAGGED_NODE_OK");
"#
        );

        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must be available to execute VirtualTagged test");
        assert!(
            output.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            script
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("VIRTUAL_TAGGED_NODE_OK"),
            "unexpected stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JS emission + Node runtime test for DirectRcPlan and VirtualTagged field borrows"
    )]
    fn direct_rc_cell_and_virtual_tagged_field_borrow_zero_boxes_in_node() {
        use std::collections::{BTreeMap, HashSet};
        use std::num::NonZeroU64;

        use crate::jir::repr::{BlockTarget, FuncBuilder, Proj, RCallee, RTerm, Root, SwitchCase};
        use crate::jir::semantic::{
            AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, DirectItemRef, DropGlue,
            ItemId, Signature, StandardOperation,
        };
        use crate::jir::types::{
            AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta, TypeDescriptor,
            TypeKind, VariantDescriptor, WireEnumRepr,
        };
        use crate::plan::abi_flat::{AbiPlan, FlatResult, FlatSig, TaggedLane, TaggedShape};
        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcOptionRepr, RcPayloadKind};
        use mires_object::index_vec::IndexVec;

        let mut interns = Interns::default();
        let align4 = NonZeroU64::new(4).unwrap();
        let s_u0 = interns.intern_str("Unchanged");
        let s_u1 = interns.intern_str("Removed");
        let s_u2 = interns.intern_str("Replaced");
        let s_f0 = interns.intern_str("_0");
        let s_n0 = interns.intern_str("Leaf");
        let s_n1 = interns.intern_str("Branch");
        let s_val = interns.intern_str("val");
        let s_rc = interns.intern_str("Rc");
        let s_step = interns.intern_str("ai_step");
        let s_rc_deref = interns.intern_str("rc_deref");
        let s_rc_get_mut = interns.intern_str("rc_get_mut");
        let s_rc_clone = interns.intern_str("rc_clone");
        let s_rc_drop = interns.intern_str("rc_drop");

        let t_u32 = TypeId(1);
        let t_node = TypeId(2);
        let t_ref_node = TypeId(3);
        let t_mut_node = TypeId(4);
        let t_opt_mut_node = TypeId(5);
        let t_rc = TypeId(6);
        let t_ref_rc = TypeId(7);
        let t_mut_rc = TypeId(8);
        let t_upd = TypeId(9);
        let t_ref_upd = TypeId(10);

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        // Intrusive `MapNode` enum (`Leaf { val: u32 }` = 0, `Branch { val: u32 }` = 1).
        interns.types.insert(TypeDescriptor {
            id: t_node,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 200,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_n0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: t_u32,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_n1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: t_u32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_node)
            },
        });
        interns
            .types
            .set_specialized_enum_repr(t_node, SpecializedEnumRepr::IntTag { fieldless: false });

        let mk_ptr =
            |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..JsFacts::plain(id)
                },
            };
        interns
            .types
            .insert(mk_ptr(t_ref_node, t_node, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_ptr(t_mut_node, t_node, true, PointerForm::Thin));
        // `Option<&mut MapNode>` with `NullNiche`.
        interns.types.insert(TypeDescriptor {
            id: t_opt_mut_node,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 205,
                },
                args: vec![t_mut_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_u0,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_u2,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_mut_node,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_opt_mut_node)
            },
        });
        interns.types.set_specialized_enum_repr(
            t_opt_mut_node,
            SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::VariantIdx(0),
                some_variant: mires_object::jir::VariantIdx(1),
            },
        );
        // Committed `rc_direct` `Rc<MapNode, Global>`.
        interns.types.insert(TypeDescriptor {
            id: t_rc,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 206,
                },
                args: vec![t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                ..JsFacts::plain(t_rc)
            },
        });
        interns
            .types
            .insert(mk_ptr(t_ref_rc, t_rc, false, PointerForm::Slot));
        interns
            .types
            .insert(mk_ptr(t_mut_rc, t_rc, true, PointerForm::Slot));
        // 3-variant `UpdateResult`: `Unchanged` (0), `Removed` (1), `Replaced(Rc<MapNode>)` (2).
        interns.types.insert(TypeDescriptor {
            id: t_upd,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 209,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_u0,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_u1,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: s_u2,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_rc,
                                offset: 4,
                            }]),
                            logical_discr: 2,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4).with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_upd)
            },
        });
        interns
            .types
            .set_specialized_enum_repr(t_upd, SpecializedEnumRepr::IntTag { fieldless: false });
        interns
            .types
            .insert(mk_ptr(t_ref_upd, t_upd, false, PointerForm::Thin));

        let shape = TaggedShape {
            ty: t_upd,
            lanes: vec![TaggedLane {
                variant: 2,
                field: 0,
                present_variants: vec![2],
                node: crate::plan::abi_flat::ProductNode::Leaf {
                    ty: t_rc,
                    components: vec![crate::plan::abi_flat::LaneComponent::Value],
                },
                slot_offset: 0,
                may_hold_object: vec![true],
            }],
            payload_lanes: 1,
            fields: vec![(2, 0)],
        };

        let step_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 210,
            },
            instantiation: 0,
        };
        let id_rc_deref = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 211,
            },
            instantiation: 0,
        };
        let id_rc_get_mut = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 212,
            },
            instantiation: 0,
        };
        let id_rc_clone = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 213,
            },
            instantiation: 0,
        };
        let id_rc_drop = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 214,
            },
            instantiation: 0,
        };

        let step_sig = FlatSig {
            params: vec![None, None],
            result: Some(FlatResult::tagged_result(t_upd, shape)),
            spill: 1,
            returns_out_field: false,
        };
        let abi =
            AbiPlan::for_target_test(step_id, JsName::new("ai_step".to_owned()), step_sig.clone());

        let mk_inline = |op: StandardOperation, detail: RcCountedDetail| RcCellInlineOp {
            op,
            payload_indirect: true,
            payload_zst: false,
            rc_payload: Some(RcPayloadKind::Counted {
                indirect: true,
                zst: false,
                intrusive: true,
                detail,
            }),
            rc_direct: true,
            guard_direct: false,
            lock_ok_repr: None,
        };
        let rc_ops = BTreeMap::from([
            (
                JsName::new("rc_deref".to_owned()),
                mk_inline(StandardOperation::RcDeref, RcCountedDetail::Basic),
            ),
            (
                JsName::new("rc_get_mut".to_owned()),
                mk_inline(
                    StandardOperation::RcGetMut,
                    RcCountedDetail::GetMut {
                        option_repr: RcOptionRepr::NullNiche,
                    },
                ),
            ),
            (
                JsName::new("rc_clone".to_owned()),
                mk_inline(StandardOperation::RcClone, RcCountedDetail::Basic),
            ),
            (
                JsName::new("rc_drop".to_owned()),
                mk_inline(
                    StandardOperation::RcDrop,
                    RcCountedDetail::Drop {
                        elem_drop_glue: Some(JsName::new("on_drop_node".to_owned())),
                    },
                ),
            ),
        ]);

        // Build `ai_step(node: Rc<MapNode>, mode: u32) -> UpdateResult` modeling `$ai` AFTER
        // `DirectRef` rewrite:
        // - `c_a`: boxed `CellDef(Rc<MapNode>)` storing `node` in `bb0` (`ParamAlias`!).
        // - `mode == 0`: returns `Replaced(Rc::clone(&c_a))`
        // - `mode == 1`: calls `ai_step(*c_a, 0)` -> `h` (VirtualTagged!), takes BOTH:
        //     * Shape 1 direct `[Downcast(2), Field(0)]` borrow -> `RcClone` + `RcDeref`,
        //     * Shape 2 whole-enum `[]` borrow -> `[Deref, Downcast(2), Field(0)]` borrow -> `RcDeref`,
        //     * direct `OpKind::Drop` on `h` `[Downcast(2), Field(0)]` -> `RcDrop`,
        //   checks `RcGetMut(&mut c_a)` and returns `Replaced(cloned)` if unique else `Unchanged`
        //   (dropping `cloned` through a local boxed cell `c_h` on the shared path!).
        let mut b = FuncBuilder::new(
            step_id,
            Signature {
                arguments: vec![t_rc, t_u32],
                result: t_upd,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p_node = b.param(t_rc, OriginId(0));
        let p_mode = b.param(t_u32, OriginId(0));
        let c_a = b.cell(t_rc, true, OriginId(0));
        let c_h = b.cell(t_rc, true, OriginId(0));
        let bb_base = b.block();
        let bb_rec = b.block();
        let bb_repl = b.block();
        let bb_unique = b.block();
        let bb_shared = b.block();
        let bb_ret = b.block();
        let p_ret = b.block_param(bb_ret, t_upd, OriginId(0));

        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c_a), OriginId(0));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_a,
                v: p_node,
            },
            OriginId(0),
        );
        let a_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_a),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_rc,
            OriginId(0),
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p_mode,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, bb_base)],
                default: BlockTarget::bare(bb_rec),
            },
        );

        // `bb_base`: clone `a_ref` and return `Replaced(c)`.
        let a_shared_0 = b.op(
            bb_base,
            OpKind::BorrowView {
                root: Root::Value(a_ref),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref_rc,
            OriginId(0),
        );
        let cloned_0 = b.op(
            bb_base,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_clone,
                    link_name: s_rc_clone,
                },
                args: vec![a_shared_0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            t_rc,
            OriginId(0),
        );
        let agg_0 = b.op(
            bb_base,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 2,
                active_field: None,
                fields: vec![cloned_0],
            },
            t_upd,
            OriginId(0),
        );
        b.terminate(bb_base, RTerm::Goto(BlockTarget::new(bb_ret, vec![agg_0])));

        // `bb_rec`: call `ai_step(*a_ref, 0)` -> `h`, switch on `Discriminant(h)`.
        let a_val = b.op(bb_rec, OpKind::Deref(a_ref), t_rc, OriginId(0));
        let zero = b.op(
            bb_rec,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let h = b.op(
            bb_rec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![a_val, zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_upd,
            OriginId(0),
        );
        let discr = b.op(bb_rec, OpKind::Discriminant(h), t_u32, OriginId(0));
        b.terminate(
            bb_rec,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(2, bb_repl)],
                default: BlockTarget::new(bb_ret, vec![h]),
            },
        );

        // `bb_repl`: borrow `h.2.0` via BOTH Shape 1 (direct) and Shape 2 (whole-enum), clone it,
        // check `RcGetMut(a_ref)`, and drop `h.2.0` via direct `OpKind::Drop`!
        let f_ref_1 = b.op(
            bb_repl,
            OpKind::BorrowView {
                root: Root::Value(h),
                path: vec![
                    Proj::Downcast { variant: 2 },
                    Proj::Field { field: 0, ty: t_rc },
                ],
                mutable: false,
            },
            t_ref_rc,
            OriginId(0),
        );
        let cloned_1 = b.op(
            bb_repl,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_clone,
                    link_name: s_rc_clone,
                },
                args: vec![f_ref_1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            t_rc,
            OriginId(0),
        );
        let w_ref = b.op(
            bb_repl,
            OpKind::BorrowView {
                root: Root::Value(h),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_upd,
            OriginId(0),
        );
        let f_ref_2 = b.op(
            bb_repl,
            OpKind::BorrowView {
                root: Root::Value(w_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 2 },
                    Proj::Field { field: 0, ty: t_rc },
                ],
                mutable: false,
            },
            t_ref_rc,
            OriginId(0),
        );
        let inner_ref = b.op(
            bb_repl,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_deref,
                    link_name: s_rc_deref,
                },
                args: vec![f_ref_2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            t_ref_node,
            OriginId(0),
        );
        let inner_node = b.op(bb_repl, OpKind::Deref(inner_ref), t_node, OriginId(0));
        let _inner_tag = b.op(
            bb_repl,
            OpKind::Discriminant(inner_node),
            t_u32,
            OriginId(0),
        );
        // Direct field `OpKind::Drop` on `h` (drops the temporary clone returned by recursive call).
        b.effect(
            bb_repl,
            OpKind::Drop {
                root: Root::Value(h),
                path: vec![
                    Proj::Downcast { variant: 2 },
                    Proj::Field { field: 0, ty: t_rc },
                ],
                glue: DropGlue::Direct(DirectItemRef {
                    item: id_rc_drop,
                    link_name: s_rc_drop,
                }),
            },
            OriginId(0),
        );
        // Check `RcGetMut(a_ref)`: `Some` (1) -> `bb_unique`, `None` (0) -> `bb_shared`.
        let gm = b.op(
            bb_repl,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_get_mut,
                    link_name: s_rc_get_mut,
                },
                args: vec![a_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
            },
            t_opt_mut_node,
            OriginId(0),
        );
        let gm_discr = b.op(bb_repl, OpKind::Discriminant(gm), t_u32, OriginId(0));
        b.terminate(
            bb_repl,
            RTerm::Switch {
                scrut: gm_discr,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(1, bb_unique)],
                default: BlockTarget::bare(bb_shared),
            },
        );

        // `bb_unique`: bump `node.val += 10` and return `Replaced(cloned_1)`.
        let mut_node_ref = b.op(
            bb_unique,
            OpKind::Field {
                base: gm,
                variant: Some(1),
                field: 0,
            },
            t_mut_node,
            OriginId(0),
        );
        let cur_node = b.op(bb_unique, OpKind::Deref(mut_node_ref), t_node, OriginId(0));
        let cur_val = b.op(
            bb_unique,
            OpKind::Field {
                base: cur_node,
                variant: Some(0),
                field: 0,
            },
            t_u32,
            OriginId(0),
        );
        let ten = b.op(
            bb_unique,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let next_val = b.op(
            bb_unique,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur_val,
                r: ten,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        b.effect(
            bb_unique,
            OpKind::SetField {
                base: cur_node,
                variant: Some(0),
                field: 0,
                v: next_val,
            },
            OriginId(0),
        );
        let ret_u = b.op(
            bb_unique,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 2,
                active_field: None,
                fields: vec![cloned_1],
            },
            t_upd,
            OriginId(0),
        );
        b.terminate(
            bb_unique,
            RTerm::Goto(BlockTarget::new(bb_ret, vec![ret_u])),
        );

        // `bb_shared`: store `cloned_1` in boxed local `c_h`, drop it via `BorrowView(c_h) -> Call RcDrop`,
        // and return `Unchanged`.
        b.effect(bb_shared, OpKind::CellAlloc(c_h), OriginId(0));
        b.effect(
            bb_shared,
            OpKind::CellStore {
                cell: c_h,
                v: cloned_1,
            },
            OriginId(0),
        );
        let ch_ref = b.op(
            bb_shared,
            OpKind::BorrowView {
                root: Root::Cell(c_h),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_rc,
            OriginId(0),
        );
        b.effect(
            bb_shared,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_drop,
                    link_name: s_rc_drop,
                },
                args: vec![ch_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDrop),
            },
            OriginId(0),
        );
        let ret_s = b.op(
            bb_shared,
            OpKind::Aggregate {
                ty: t_upd,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_upd,
            OriginId(0),
        );
        b.terminate(
            bb_shared,
            RTerm::Goto(BlockTarget::new(bb_ret, vec![ret_s])),
        );

        b.terminate(bb_ret, RTerm::Return(Some(p_ret)));
        let func = b.finish();
        func.verify(&interns.types)
            .expect("ai_step fixture must pass SSA verification");

        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan = fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("ai_step"), Some(step_id));
        let whole_plans = crate::lower::WholeProgramPlans {
            repr: crate::lower::CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                has_rc_cell: true,
                ..crate::lower::CommittedReprBundle::default()
            },
            ..crate::lower::WholeProgramPlans::default()
        };
        let active_abi = crate::lower::ActiveAbi::new(&abi).with_target(Some(&step_sig));
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &whole_plans,
                phase: crate::lower::LoweringPhase::Final {
                    abi: Some(active_abi),
                    bigints: None,
                },
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let structured = crate::lower::structure::structure_raw(&func, &plan, &interns.types)
            .expect("structure");
        let params: Vec<String> = func
            .params()
            .iter()
            .map(|v| plan.names.get(v).cloned().unwrap_or_default())
            .collect();
        let formal_params: HashSet<String> = params.iter().cloned().collect();
        cx.init_boxed_cell_inits(&formal_params);
        let (mut body, tmps) = super::super::emit(&mut cx, structured.region).expect("emit");

        // Verify `prelude_elided` removed `[void 0]` boxes for both `c_a` and `c_h`!
        assert!(
            cx.state.boxed_cell_inits.prelude_elided.contains(&c_a),
            "DirectRef entry Rc cell c_a must have its [void 0] box elided"
        );
        assert!(
            cx.state.boxed_cell_inits.prelude_elided.contains(&c_h),
            "local read-only Rc cell c_h must have its [void 0] box elided"
        );

        let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();
        let mut locals: BTreeSet<String> = BTreeSet::new();
        for n in plan.names.values() {
            if !param_set.contains(n.as_str()) {
                locals.insert(n.clone());
            }
        }
        for n in plan.cell_names.values() {
            if !param_set.contains(n.as_str()) {
                locals.insert(n.clone());
            }
        }
        for n in &plan.copy_temps {
            if !param_set.contains(n.as_str()) {
                locals.insert(n.clone());
            }
        }
        for n in &tmps {
            if !param_set.contains(n.as_str()) {
                locals.insert(n.clone());
            }
        }
        for n in cx.temps() {
            if !param_set.contains(n.as_str()) {
                locals.insert(n);
            }
        }
        let mut decls: Vec<Stmt> = locals.into_iter().map(|n| Stmt::Let(n, None)).collect();
        decls.append(&mut body);
        let js = jsast::stmt_to_string(&jsast::function("ai_step".to_owned(), params, decls));

        assert!(
            !js.contains("TAG:"),
            "VirtualTagged with field borrows and field RcDrop must emit ZERO {{ TAG }} allocations:\n{js}"
        );
        assert!(
            !js.contains("$b"),
            "DirectRcPlan must emit ZERO {{$b, $o}} slot objects:\n{js}"
        );
        assert!(
            !js.contains("= ["),
            "DirectRcPlan must emit ZERO [val] array cell boxes:\n{js}"
        );
        assert!(
            !js.contains("[\"_0\"]"),
            "VirtualTagged field borrow must NOT emit boxed [\"_0\"] indexing:\n{js}"
        );

        // Execute emitted JS in Node verifying both unique and shared paths and exact `$rc` counts!
        let script = format!(
            r#""use strict";
let $r1 = undefined;
let dropped = [];
function on_drop_node(n) {{ dropped.push(n.val); }}
{js}

// Unique path (`$rc === 1`): recursive call bumps `$rc` 1->2, clone bumps 2->3, direct field drop
// decrements 3->2, `RcGetMut` sees `$rc === 2`? Wait: on unique node (`$rc === 1`), after `ai_step(node, 0)`
// clones (+1 -> 2), `cloned_1` clones (+1 -> 3), `Drop(h.2.0)` drops (-1 -> 2), so `$rc === 2` (shared!).
// Now also verify `RcGetMut` unique path directly when starting with `$rc === 0`? No: let's test:
// Case 1: mode 0 on node (`$rc = 1`): returns Replaced(node) with `$rc = 2`.
const n0 = {{ TAG: 0, val: 5, $rc: 1 }};
const t0 = ai_step(n0, 0);
if (t0 !== 2 || $r1 !== n0 || n0.$rc !== 2) {{
    throw new Error("mode 0 failed: tag=" + t0 + " rc=" + n0.$rc);
}}
$r1 = undefined;

// Case 2: mode 1 on shared node (`$rc = 2`):
//   rec(0): rc 2->3; cloned_1: rc 3->4; drop(h.2.0): rc 4->3; RcGetMut sees rc=3 (shared!) ->
//   bb_shared drops cloned_1: rc 3->2 -> returns Unchanged (0), val untouched, $r1 cleared!
const n1 = {{ TAG: 0, val: 42, $rc: 2 }};
const t1 = ai_step(n1, 1);
if (t1 !== 0 || n1.$rc !== 2 || n1.val !== 42 || $r1 !== undefined || dropped.length !== 0) {{
    throw new Error("mode 1 shared failed: tag=" + t1 + " rc=" + n1.$rc + " val=" + n1.val + " r1=" + $r1);
}}

// Case 3: verify drop glue fires when `$rc` reaches 0 (synthetic rc=0 -> +1 -> +1 -> -1 -> rc=1 -> unique path mutates val += 10!):
// Starting at rc=0 models an unrelated returned child while `a` itself has rc=1!
// Let's test `n2.$rc = 0`? No: rc=0 -> rec(+1)=1 -> clone(+1)=2 -> drop(-1)=1 -> RcGetMut sees rc===1 -> UNIQUE PATH!
// val becomes 7+10 = 17, returns Replaced(n2) with $r1 === n2 and n2.$rc === 1!
const n2 = {{ TAG: 0, val: 7, $rc: 0 }};
const t2 = ai_step(n2, 1);
if (t2 !== 2 || $r1 !== n2 || n2.val !== 17 || n2.$rc !== 1) {{
    throw new Error("mode 1 unique failed: tag=" + t2 + " rc=" + n2.$rc + " val=" + n2.val);
}}
$r1 = undefined;
console.log("DIRECT_RC_VT_NODE_OK");
"#
        );

        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must be available to execute DirectRc + VirtualTagged test");
        assert!(
            output.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            script
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("DIRECT_RC_VT_NODE_OK"),
            "unexpected stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
