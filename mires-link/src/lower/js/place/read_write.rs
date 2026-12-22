//! Reading and writing walked [`JsPlace`]s.

use crate::jir::decline::OpClass;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::types::TypeId;
use mires_runtime::rt_helper::ShimHelper;

use super::super::ptr::IndirectDest;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};
use super::{assign_slot_target_stmt, JsPlace, SlotAccess};

impl<'a> JsCx<'a> {
    /// The expression that reads a place.
    pub fn read_place(&mut self, place: &JsPlace) -> Expr {
        match place {
            JsPlace::Local(name) => jsast::id(name.clone()),
            JsPlace::Field { base, name } => jsast::member(base.clone(), name.clone()),
            JsPlace::Elem { base, index } => jsast::index(base.clone(), index.clone()),
            JsPlace::Value(expr) | JsPlace::Deref(expr) => expr.clone(),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectByte { signed },
            } => self.emit_read_byte(pointer.clone(), *signed),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectU16,
            } => self.emit_read_u16_slot(pointer.clone()),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectScalar(pointee),
            } => self.slot_element_read_scalar_typed(*pointee, pointer.clone(), None),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::IndirectAggregate,
            } => self.slot_element_read_scalar(pointer.clone()),
            JsPlace::ByteAt { buf, off, signed } => {
                let mut args = vec![buf.clone(), off.clone()];
                if *signed {
                    args.push(Expr::Bool(true));
                }
                shim_call(ShimHelper::ReadByteAt, args)
            }
            JsPlace::SoaElem {
                buf,
                off,
                elem_ty,
                sub_path,
            } => {
                if let Some((layout, agg)) = self
                    .soa_layout(*elem_ty)
                    .and_then(|l| l.aggregate_at(sub_path).map(|a| (l, a)))
                {
                    self.soa_read_agg(layout, agg, buf.clone(), off.clone())
                } else {
                    jsast::undefined()
                }
            }
            JsPlace::SoaBool { buf, col, off } => super::super::soa::decode_bool(jsast::index(
                jsast::member(buf.clone(), col.clone()),
                off.clone(),
            )),
            JsPlace::Array {
                pointer,
                element,
                length,
                pod_flat,
            } => {
                if let Some(inlined) =
                    self.try_inline_read_array(*element, *length, *pod_flat, pointer)
                {
                    inlined
                } else if let Some(pf_elem) = *pod_flat {
                    if self.opts.is_optimized()
                        && !self.plans.byte_views.raw_byte_derefs()
                        && *length > 0
                    {
                        self.emit_pod_flat_window_read(pointer.clone(), *length, pf_elem)
                    } else {
                        let raw_read = shim_call(
                            ShimHelper::ReadArray,
                            vec![pointer.clone(), jsast::num(*length as f64)],
                        );
                        self.coerce_pod_flat_typed_array(raw_read, pf_elem)
                    }
                } else {
                    shim_call(
                        ShimHelper::ReadArray,
                        vec![pointer.clone(), jsast::num(*length as f64)],
                    )
                }
            }
            JsPlace::FlatSub {
                buf,
                off,
                width,
                ty,
            } => self.read_flat_sub(buf.clone(), off.clone(), *width, *ty),
            JsPlace::FlatI64Elem { buf, index, signed } => {
                self.read_flat_i64_elem(buf.clone(), index.clone(), *signed)
            }
            JsPlace::SplitI64Field {
                base,
                key_lo,
                key_hi,
                signed,
            } => self.read_split_i64_field(base.clone(), key_lo, key_hi, *signed),
            JsPlace::Utf16CodeUnit { str_expr, idx_expr } => {
                jsast::method_call(str_expr.clone(), "charCodeAt", vec![idx_expr.clone()])
            }
            JsPlace::Unit(_) => jsast::undefined(),
        }
    }

    pub(in crate::lower::js) fn read_split_i64_field(
        &mut self,
        base: Expr,
        key_lo: &str,
        key_hi: &str,
        signed: bool,
    ) -> Expr {
        let mut seq = Vec::new();
        let base_ref = self.bind_atom_seq(&mut seq, base);
        let pair = super::super::i64_pair::I64PairExpr::new(
            super::super::i64_pair::Int32Expr::split_field(base_ref.to_expr(), key_lo),
            super::super::i64_pair::Int32Expr::split_field(base_ref.into_expr(), key_hi),
        );
        let packed = pair.into_bigint(signed).into_expr();
        super::super::ptr::sequenced_vec(seq, packed)
    }

    fn read_flat_i64_elem(&mut self, buf: Expr, index: Expr, signed: bool) -> Expr {
        let mut seq = Vec::new();
        let buf_ref = self.bind_atom_seq(&mut seq, buf);
        let const_lane = match &index {
            Expr::Num(n) if n.fract() == 0.0 && *n >= 0.0 && *n <= u32::MAX as f64 => {
                Some(*n * 2.0)
            }
            _ => None,
        };
        let pair = if let Some(base_lane) = const_lane {
            super::super::i64_pair::I64PairExpr::new(
                super::super::i64_pair::Int32Expr::int32_array_elem(
                    buf_ref.to_expr(),
                    jsast::num(base_lane),
                ),
                super::super::i64_pair::Int32Expr::int32_array_elem(
                    buf_ref.into_expr(),
                    jsast::num(base_lane + 1.0),
                ),
            )
        } else {
            let name = self.alloc_temp();
            let lane = jsast::binary(BinOp::Shl, index, jsast::num(1.0));
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                lane,
            ));
            let lane_id = jsast::id(name);
            super::super::i64_pair::I64PairExpr::new(
                super::super::i64_pair::Int32Expr::int32_array_elem(
                    buf_ref.to_expr(),
                    lane_id.clone(),
                ),
                super::super::i64_pair::Int32Expr::int32_array_elem(
                    buf_ref.into_expr(),
                    jsast::binary(BinOp::BitOr, lane_id, jsast::num(1.0)),
                ),
            )
        };
        let packed = pair.into_bigint(signed).into_expr();
        super::super::ptr::sequenced_vec(seq, packed)
    }

    /// The statements that write `value` to a place of type `ty` (`place.rs::write_place`).
    pub fn write_place(&mut self, place: JsPlace, ty: TypeId, value: Expr) -> Res<Vec<Stmt>> {
        match place {
            JsPlace::Local(name) => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(name),
                value,
            )]),
            JsPlace::Field { base, name } => Ok(vec![jsast::assign_prop_stmt(base, name, value)]),
            JsPlace::Elem { base, index }
                if matches!(&index, Expr::Str(k) if k == jsast::PROTO_KEY) =>
            {
                Ok(vec![jsast::expr_stmt(value::define_proto_prop(base, value))])
            }
            JsPlace::Elem { base, index } => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::index(base, index),
                value,
            )]),
            JsPlace::Value(_) => Err(decline(
                OpClass::Place,
                "a write to a place whose expression is not assignable (an inlined value used as storage)",
            )),
            JsPlace::Deref(target) => {
                if self.flat_i64_array_info(ty).is_some() {
                    return Ok(vec![jsast::expr_stmt(jsast::method_call(
                        target,
                        "set",
                        vec![value],
                    ))]);
                }
                self.write_indirect(ty, IndirectDest::InPlace(target), value)
            }
            JsPlace::Slot {
                access: SlotAccess::DirectU16,
                ..
            } => Err(decline(
                OpClass::Place,
                "write through read-only DirectU16 slot under Utf16StrPlan",
            )),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectByte { .. },
            } => {
                if let Some(stmts) = self.try_emit_world2_byte_store(&pointer, &value) {
                    return Ok(stmts);
                }
                Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::WriteByte,
                    vec![pointer, value],
                ))])
            }
            JsPlace::Slot { pointer, access } => {
                let indirect = matches!(access, SlotAccess::IndirectAggregate);
                if !indirect {
                    if self.opts.is_optimized() {
                        if let Some(stmts) =
                            self.try_inline_unscale_scalar_write(ty, &pointer, &value)
                        {
                            return Ok(stmts);
                        }
                    } else if let Some(stmts) =
                        self.try_emit_world2_scalar_write(ty, &pointer, &value)
                    {
                        return Ok(stmts);
                    }
                }
                let (prefix, target) = super::super::ptr::slot_element_target_parts(self, pointer);
                let mut stmts: Vec<Stmt> = prefix.into_iter().map(jsast::expr_stmt).collect();
                if indirect {
                    stmts.extend(self.write_indirect(
                        ty,
                        IndirectDest::from_slot_target(target),
                        value,
                    )?);
                    Ok(stmts)
                } else {
                    stmts.push(assign_slot_target_stmt(target, value));
                    Ok(stmts)
                }
            }
            JsPlace::ByteAt { buf, off, .. } => Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::WriteByteAt,
                vec![buf, off, value],
            ))]),
            JsPlace::SoaElem {
                buf,
                off,
                elem_ty,
                sub_path,
            } => {
                let Some((layout, agg)) = self
                    .soa_layout(elem_ty)
                    .and_then(|l| l.aggregate_at(&sub_path).map(|a| (l, a)))
                else {
                    return Err(decline(OpClass::Place, "SoA layout missing on write"));
                };
                let maybe_uninit = self.table.crosses_transparent_union(ty);
                self.soa_write_agg_maybe_uninit(layout, agg, buf, off, value, maybe_uninit)
            }
            JsPlace::SoaBool { buf, col, off } => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(buf, col), off),
                super::super::soa::encode_bool(value),
            )]),
            JsPlace::Array {
                pointer,
                length,
                pod_flat,
                ..
            } => {
                if self.opts.is_optimized() && !self.plans.byte_views.raw_byte_derefs() && length > 0 {
                    if let Some(pf_elem) = pod_flat.or_else(|| {
                        self.pod_flat_layout(ty)
                            .filter(|l| l.len == length)
                            .map(|l| l.elem)
                    }) {
                        return Ok(self.emit_pod_flat_deref_write(pointer, value, length, pf_elem));
                    }
                }
                let mut args = vec![pointer, value];
                if let Some((element, _)) = self.flat_array_shape(ty) {
                    if self.table.is_indirect(element) {
                        args.push(Expr::Bool(true));
                        if self.can_direct_plain_store(element) {
                            args.push(Expr::Bool(true));
                        }
                    }
                }
                Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::WriteArray,
                    args,
                ))])
            }
            JsPlace::FlatSub {
                buf, off, width, ..
            } => Ok(self.write_flat_sub_stmts(buf, off, width, value)),
            JsPlace::FlatI64Elem { buf, index, .. } => {
                let mut stmts = Vec::new();
                let pair = super::super::i64_pair::BigIntExpr::from_bigint(value)
                    .materialize_and_unpack(self, &mut stmts);
                let const_idx = match &index {
                    Expr::Num(n)
                        if n.fract() == 0.0 && *n >= 0.0 && *n <= (usize::MAX / 2) as f64 =>
                    {
                        Some(*n as usize)
                    }
                    _ => None,
                };
                let dyn_idx = if const_idx.is_some() {
                    None
                } else {
                    Some(index)
                };
                super::super::i64_pair::emit_assign_interleaved_pair(
                    self, &mut stmts, buf, const_idx, dyn_idx, pair,
                );
                Ok(stmts)
            }
            JsPlace::SplitI64Field {
                base,
                key_lo,
                key_hi,
                ..
            } => {
                let mut stmts = Vec::new();
                let pair = super::super::i64_pair::BigIntExpr::from_bigint(value)
                    .materialize_and_unpack(self, &mut stmts);
                self.emit_assign_split_i64_field_pair(&mut stmts, base, key_lo, key_hi, pair);
                Ok(stmts)
            }
            JsPlace::Utf16CodeUnit { .. } => Err(decline(
                OpClass::Place,
                "write to immutable Utf16Str &[u16] code unit",
            )),
            // Nothing to store. A value with effects of its own is still evaluated.
            JsPlace::Unit(_) => Ok(match value {
                Expr::Undefined => Vec::new(),
                value => vec![jsast::expr_stmt(value)],
            }),
        }
    }
}
