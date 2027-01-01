//! Reading and writing walked [`JsPlace`]s.

use crate::jir::decline::OpClass;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::types::TypeId;
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::TypedArrayKindExt;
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
                access: SlotAccess::IndirectAggregate(pointee),
            } => {
                if super::is_w2_pod_aggregate(self.table, *pointee) {
                    let ptr_world = self.ptr_summary_of_val_or_expr(None, pointer).world;
                    if ptr_world.is_world2_linear() || ptr_world.needs_w2_guard() {
                        if let Some(expr) = self.try_emit_world2_pod_read_val(
                            *pointee,
                            pointer,
                            None,
                            ptr_world.is_world2_linear(),
                        ) {
                            return expr;
                        }
                    }
                }
                self.slot_element_read_scalar(pointer.clone())
            }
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
            JsPlace::ByteLayoutSub { buf, off, ty } => {
                self.read_byte_layout_sub(buf.clone(), off.clone(), *ty)
            }
            JsPlace::ByteLayoutSlot { pointer, size } => {
                self.read_byte_layout_slot_whole(pointer.clone(), *size)
            }
            JsPlace::FlatI64Elem { buf, index, signed } => {
                self.read_flat_i64_elem(buf.clone(), index.clone(), *signed)
            }
            JsPlace::SplitI64Field {
                base,
                key_lo,
                key_hi,
                signed,
            } => self.read_split_i64_field(base.clone(), key_lo, key_hi, *signed),
            JsPlace::FlatFieldsSub { base, prefix, ty } => {
                self.read_flat_fields_sub(base.clone(), prefix, *ty, self.flat_fields_plan())
            }
            JsPlace::FlatArrayDynElem {
                base,
                keys,
                idx,
                elem_ty,
            } => self.read_flat_array_dyn_elem(base.clone(), keys, idx.clone(), *elem_ty),
            JsPlace::Utf16CodeUnit { str_expr, idx_expr } => {
                jsast::method_call(str_expr.clone(), "charCodeAt", vec![idx_expr.clone()])
            }
            JsPlace::TaggedIntPayload(expr) => expr.clone(),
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

    /// Reconstructs the standalone JS value of a flattened embedded `[T; N]` or child struct
    /// stored inline on `base` under `prefix` (`FlatFieldsPlan`).
    pub(crate) fn read_flat_fields_sub(
        &mut self,
        base: Expr,
        prefix: &str,
        ty: TypeId,
        flat_fields: Option<&crate::plan::flat_fields::FlatFieldsPlan>,
    ) -> Expr {
        use crate::plan::flat_fields::FlatFieldsPlan;
        let table = self.table;
        let peeled = table.peeled(ty);
        let mut seq = Vec::new();
        let b = self.bind_atom_seq(&mut seq, base);
        let expr = match table.get(peeled).map(|d| &d.kind) {
            Some(mires_object::jir::types::TypeKind::Array { element, length }) => {
                let len = *length as usize;
                if let Some(arr_layout) =
                    flat_fields.and_then(|p| p.standalone_array(table, peeled))
                {
                    let entries = arr_layout
                        .keys
                        .iter()
                        .enumerate()
                        .map(|(i, k)| {
                            (
                                k.clone(),
                                jsast::member(
                                    b.to_expr(),
                                    FlatFieldsPlan::sub_index_key(prefix, i),
                                ),
                            )
                        })
                        .collect();
                    jsast::object(entries)
                } else {
                    let elems: Vec<Expr> = (0..len)
                        .map(|i| {
                            jsast::member(b.to_expr(), FlatFieldsPlan::sub_index_key(prefix, i))
                        })
                        .collect();
                    if let Some(ta) = super::super::ast_util::TypedArrayKind::from_native_vec_elem(
                        table,
                        self.interns,
                        *element,
                    ) {
                        super::super::ast_util::TypedArrayKindExt::new_expr(ta, jsast::array(elems))
                    } else {
                        jsast::array(elems)
                    }
                }
            }
            _ => {
                if let Some(leaves) = flat_fields
                    .and_then(|p| p.leaf_spec_for_type(table, self.interns, peeled))
                    .or_else(|| {
                        FlatFieldsPlan::default().leaf_spec_for_type(table, self.interns, peeled)
                    })
                {
                    let entries = leaves
                        .into_iter()
                        .map(|(suffix, _)| {
                            let full = FlatFieldsPlan::sub_field_key(prefix, &suffix);
                            (suffix, jsast::member(b.to_expr(), full))
                        })
                        .collect();
                    jsast::object(entries)
                } else {
                    jsast::undefined()
                }
            }
        };
        super::super::ptr::sequenced_vec(seq, expr)
    }

    /// Writes a whole value `value` of type `ty` into the flattened leaf properties of `base`
    /// under `prefix` (`FlatFieldsPlan`).
    pub(crate) fn write_flat_fields_sub_stmts(
        &mut self,
        base: Expr,
        prefix: &str,
        ty: TypeId,
        value: Expr,
        flat_fields: Option<&crate::plan::flat_fields::FlatFieldsPlan>,
    ) -> Res<Vec<Stmt>> {
        use crate::plan::flat_fields::FlatFieldsPlan;
        let table = self.table;
        let peeled = table.peeled(ty);
        let mut stmts = Vec::new();
        match table.get(peeled).map(|d| &d.kind) {
            Some(mires_object::jir::types::TypeKind::Array { length, .. }) => {
                let len = *length as usize;
                if let Some(arr_layout) =
                    flat_fields.and_then(|p| p.standalone_array(table, peeled))
                {
                    let dst_keys: Vec<(String, String)> = arr_layout
                        .keys
                        .iter()
                        .enumerate()
                        .map(|(i, k)| (FlatFieldsPlan::sub_index_key(prefix, i), k.clone()))
                        .collect();
                    if let Some(unpacked) = try_unpack_flat_sub_object_write(&value, &dst_keys) {
                        let b = self.bind_flat_sub_base(&mut stmts, base, unpacked.any_effect);
                        let mut evaluated = Vec::with_capacity(unpacked.pairs.len());
                        for (dst_key, val_expr) in unpacked.pairs {
                            let held =
                                self.bind_flat_sub_leaf(&mut stmts, val_expr, unpacked.any_effect);
                            evaluated.push((dst_key, held));
                        }
                        for (dst_key, held) in evaluated {
                            stmts.push(jsast::assign_prop_stmt(b.clone(), dst_key, held));
                        }
                        return Ok(stmts);
                    }
                    let b = self.bind_atom(&mut stmts, base);
                    let v = self.bind_atom(&mut stmts, value);
                    for (dst_key, src_key) in dst_keys {
                        stmts.push(jsast::assign_prop_stmt(
                            b.to_expr(),
                            dst_key,
                            jsast::member(v.to_expr(), src_key),
                        ));
                    }
                } else {
                    if let Some(exprs) = try_unpack_flat_sub_array_write(&value, len) {
                        let any_effect = exprs
                            .iter()
                            .any(super::super::ast_util::expr_has_side_effect);
                        let b = self.bind_flat_sub_base(&mut stmts, base, any_effect);
                        let mut evaluated = Vec::with_capacity(len);
                        for expr in exprs {
                            evaluated.push(self.bind_flat_sub_leaf(&mut stmts, expr, any_effect));
                        }
                        for (i, held) in evaluated.into_iter().enumerate() {
                            stmts.push(jsast::assign_prop_stmt(
                                b.clone(),
                                FlatFieldsPlan::sub_index_key(prefix, i),
                                held,
                            ));
                        }
                        return Ok(stmts);
                    }
                    let b = self.bind_atom(&mut stmts, base);
                    let v = self.bind_atom(&mut stmts, value);
                    for i in 0..len {
                        stmts.push(jsast::assign_prop_stmt(
                            b.to_expr(),
                            FlatFieldsPlan::sub_index_key(prefix, i),
                            jsast::index(v.to_expr(), jsast::num(i as f64)),
                        ));
                    }
                }
                Ok(stmts)
            }
            _ => {
                let Some(leaves) = flat_fields
                    .and_then(|p| p.leaf_spec_for_type(table, self.interns, peeled))
                    .or_else(|| {
                        FlatFieldsPlan::default().leaf_spec_for_type(table, self.interns, peeled)
                    })
                else {
                    return Err(decline(
                        OpClass::Place,
                        "FlatFieldsSub write missing struct leaf layout",
                    ));
                };
                let dst_keys: Vec<(String, String)> = leaves
                    .into_iter()
                    .map(|(suffix, _)| (FlatFieldsPlan::sub_field_key(prefix, &suffix), suffix))
                    .collect();
                if let Some(unpacked) = try_unpack_flat_sub_object_write(&value, &dst_keys) {
                    let b = self.bind_flat_sub_base(&mut stmts, base, unpacked.any_effect);
                    let mut evaluated = Vec::with_capacity(unpacked.pairs.len());
                    for (dst_key, val_expr) in unpacked.pairs {
                        let held =
                            self.bind_flat_sub_leaf(&mut stmts, val_expr, unpacked.any_effect);
                        evaluated.push((dst_key, held));
                    }
                    for (dst_key, held) in evaluated {
                        stmts.push(jsast::assign_prop_stmt(b.clone(), dst_key, held));
                    }
                    return Ok(stmts);
                }
                let b = self.bind_atom(&mut stmts, base);
                let v = self.bind_atom(&mut stmts, value);
                for (full, suffix) in dst_keys {
                    stmts.push(jsast::assign_prop_stmt(
                        b.to_expr(),
                        full,
                        jsast::member(v.to_expr(), suffix),
                    ));
                }
                Ok(stmts)
            }
        }
    }

    fn bind_flat_sub_base(&mut self, stmts: &mut Vec<Stmt>, base: Expr, any_effect: bool) -> Expr {
        if any_effect && matches!(&base, Expr::Ident(_)) {
            let (s, id) = self.temp(base);
            stmts.push(s);
            id
        } else {
            self.bind_atom(stmts, base).into_expr()
        }
    }

    fn bind_flat_sub_leaf(&mut self, stmts: &mut Vec<Stmt>, expr: Expr, any_effect: bool) -> Expr {
        if matches!(
            &expr,
            Expr::Num(_) | Expr::Bool(_) | Expr::Null | Expr::Undefined | Expr::Str(_)
        ) || (!any_effect && matches!(&expr, Expr::Ident(_)))
        {
            expr
        } else if any_effect && matches!(&expr, Expr::Ident(_)) {
            let (s, id) = self.temp(expr);
            stmts.push(s);
            id
        } else {
            self.bind_atom(stmts, expr).into_expr()
        }
    }

    /// Reads a dynamically indexed element (`2 <= keys.len() <= 4`) out of a committed
    /// `FlatFieldsPlan` array via a compact nested ternary (`idx === 0 ? b.k0 : ...`).
    fn read_flat_array_dyn_elem(
        &mut self,
        base: Expr,
        keys: &[String],
        idx: Expr,
        elem_ty: TypeId,
    ) -> Expr {
        if self.table.is_zst(elem_ty) || keys.is_empty() {
            let mut seq = Vec::new();
            if !jsast::is_droppable(&base) {
                seq.push(base);
            }
            if !jsast::is_droppable(&idx) {
                seq.push(idx);
            }
            return super::super::ptr::sequenced_vec(seq, jsast::undefined());
        }
        if keys.len() == 1 {
            let mut seq = Vec::new();
            let b = self.bind_atom_seq(&mut seq, base).into_expr();
            if !jsast::is_droppable(&idx) {
                seq.push(idx);
            }
            return super::super::ptr::sequenced_vec(seq, jsast::member(b, keys[0].clone()));
        }
        if let Expr::Num(n) = &idx {
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && (*n as usize) < keys.len() {
                return jsast::member(base, keys[*n as usize].clone());
            }
        }
        let mut seq = Vec::new();
        let idx_has_effect = super::super::ast_util::expr_has_side_effect(&idx);
        let b = if idx_has_effect && matches!(&base, Expr::Ident(_)) {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                base,
            ));
            jsast::id(name)
        } else {
            self.bind_atom_seq(&mut seq, base).into_expr()
        };
        let i = if keys.len() > 2 {
            self.bind_atom_seq(&mut seq, idx).into_expr()
        } else {
            idx
        };
        let mut acc = jsast::member(b.clone(), keys[keys.len() - 1].clone());
        for k in (0..keys.len() - 1).rev() {
            let cond = jsast::binary(BinOp::StrictEq, i.clone(), jsast::num(k as f64));
            acc = jsast::cond(cond, jsast::member(b.clone(), keys[k].clone()), acc);
        }
        super::super::ptr::sequenced_vec(seq, acc)
    }

    /// Writes a dynamically indexed element (`2 <= keys.len() <= 4`) of a committed
    /// `FlatFieldsPlan` array via an `if`/`else if` chain, preserving `base`, `idx`, `value`
    /// evaluation order.
    fn write_flat_array_dyn_elem_stmts(
        &mut self,
        base: Expr,
        keys: &[String],
        idx: Expr,
        elem_ty: TypeId,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        if self.table.is_zst(elem_ty) || keys.is_empty() {
            if !jsast::is_droppable(&base) {
                stmts.push(jsast::expr_stmt(base));
            }
            if !jsast::is_droppable(&idx) {
                stmts.push(jsast::expr_stmt(idx));
            }
            if !jsast::is_droppable(&value) {
                stmts.push(jsast::expr_stmt(value));
            }
            return Ok(stmts);
        }
        let idx_effect = super::super::ast_util::expr_has_side_effect(&idx);
        let val_effect = super::super::ast_util::expr_has_side_effect(&value);
        let b = if (idx_effect || val_effect) && matches!(&base, Expr::Ident(_)) {
            let (s, id) = self.temp(base);
            stmts.push(s);
            id
        } else {
            self.bind_atom(&mut stmts, base).into_expr()
        };
        if let Expr::Num(n) = &idx {
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && (*n as usize) < keys.len() {
                stmts.push(jsast::assign_prop_stmt(b, keys[*n as usize].clone(), value));
                return Ok(stmts);
            }
        }
        let i = if val_effect && matches!(&idx, Expr::Ident(_)) {
            let (s, id) = self.temp(idx);
            stmts.push(s);
            id
        } else {
            self.bind_atom(&mut stmts, idx).into_expr()
        };
        let v = self.bind_atom(&mut stmts, value).into_expr();
        if keys.len() == 1 {
            stmts.push(jsast::assign_prop_stmt(b, keys[0].clone(), v));
            return Ok(stmts);
        }
        let mut branch = vec![jsast::assign_prop_stmt(
            b.clone(),
            keys[keys.len() - 1].clone(),
            v.clone(),
        )];
        for k in (0..keys.len() - 1).rev() {
            let cond = jsast::binary(BinOp::StrictEq, i.clone(), jsast::num(k as f64));
            let then_stmts = vec![jsast::assign_prop_stmt(
                b.clone(),
                keys[k].clone(),
                v.clone(),
            )];
            branch = vec![jsast::if_else(cond, then_stmts, branch)];
        }
        stmts.extend(branch);
        Ok(stmts)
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
            JsPlace::Field { base, name } if name == jsast::PROTO_KEY => {
                Ok(vec![jsast::expr_stmt(value::define_proto_prop(base, value))])
            }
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
                if let SlotAccess::IndirectAggregate(pointee) = access {
                    if super::is_w2_pod_aggregate(self.table, pointee) {
                        let ptr_world = self.ptr_summary_of_val_or_expr(None, &pointer).world;
                        if ptr_world.is_world2_linear() || ptr_world.needs_w2_guard() {
                            if let Some(stmts) = self.try_emit_world2_pod_write_val(
                                pointee,
                                &pointer,
                                None,
                                &value,
                                ptr_world.is_world2_linear(),
                            ) {
                                return Ok(stmts);
                            }
                        }
                    }
                }
                let indirect = matches!(access, SlotAccess::IndirectAggregate(_));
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
            JsPlace::ByteLayoutSub { buf, off, ty } => {
                self.write_byte_layout_sub_stmts(buf, off, ty, value)
            }
            JsPlace::ByteLayoutSlot { pointer, .. } => {
                Ok(self.write_byte_layout_slot_whole_stmts(pointer, value))
            }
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
            JsPlace::FlatFieldsSub { base, prefix, ty } => {
                self.write_flat_fields_sub_stmts(base, &prefix, ty, value, self.flat_fields_plan())
            }
            JsPlace::FlatArrayDynElem {
                base,
                keys,
                idx,
                elem_ty,
            } => self.write_flat_array_dyn_elem_stmts(base, &keys, idx, elem_ty, value),
            JsPlace::Utf16CodeUnit { .. } => Err(decline(
                OpClass::Place,
                "write to immutable Utf16Str &[u16] code unit",
            )),
            JsPlace::TaggedIntPayload(_) => Err(decline(
                OpClass::Place,
                "direct write to packed TaggedInt enum payload",
            )),
            // Nothing to store. A value with effects of its own is still evaluated.
            JsPlace::Unit(_) => Ok(match value {
                Expr::Undefined => Vec::new(),
                value => vec![jsast::expr_stmt(value)],
            }),
        }
    }
}

fn try_unpack_flat_sub_array_write(value: &Expr, expected_len: usize) -> Option<Vec<Expr>> {
    match value {
        Expr::Array(items)
            if items.len() == expected_len && !items.iter().any(jsast::ArgOrElem::is_spread) =>
        {
            Some(
                items
                    .iter()
                    .map(|item| item.as_value().expect("checked non-spread").clone())
                    .collect(),
            )
        }
        Expr::New(callee, args)
            if matches!(
                callee.as_ref(),
                Expr::Ident(ctor)
                    if super::super::ast_util::TypedArrayKind::from_ctor_name(ctor).is_some()
            ) && matches!(
                args.as_slice(),
                [jsast::ArgOrElem::Value(Expr::Num(n))]
                    if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && (*n as usize) == expected_len
            ) =>
        {
            Some(vec![jsast::num(0.0); expected_len])
        }
        Expr::Call(callee, args) => {
            let Expr::Member(recv, method) = callee.as_ref() else {
                return None;
            };
            if method == "of"
                && args.len() == expected_len
                && !args.iter().any(jsast::ArgOrElem::is_spread)
                && matches!(
                    recv.as_ref(),
                    Expr::Ident(ctor)
                        if super::super::ast_util::TypedArrayKind::from_ctor_name(ctor).is_some()
                )
            {
                return Some(
                    args.iter()
                        .map(|arg| arg.as_value().expect("checked non-spread").clone())
                        .collect(),
                );
            }
            if method == "fill" {
                if let [jsast::ArgOrElem::Value(fill_val)] = args.as_slice() {
                    if super::super::ast_util::is_pure_atom(fill_val)
                        && matches!(
                            recv.as_ref(),
                            Expr::New(ctor, new_args)
                                if matches!(
                                    ctor.as_ref(),
                                    Expr::Ident(c)
                                        if super::super::ast_util::TypedArrayKind::from_ctor_name(c)
                                            .is_some()
                                ) && matches!(
                                    new_args.as_slice(),
                                    [jsast::ArgOrElem::Value(Expr::Num(n))]
                                        if n.is_finite()
                                            && *n >= 0.0
                                            && n.fract() == 0.0
                                            && (*n as usize) == expected_len
                                )
                        )
                    {
                        return Some(vec![fill_val.clone(); expected_len]);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

struct UnpackedFlatSubObject {
    pairs: Vec<(String, Expr)>,
    any_effect: bool,
}

fn try_unpack_flat_sub_object_write(
    value: &Expr,
    dst_keys: &[(String, String)],
) -> Option<UnpackedFlatSubObject> {
    let Expr::Object(entries) = value else {
        return None;
    };
    if entries.len() != dst_keys.len() {
        return None;
    }
    let mut matched = Vec::with_capacity(entries.len());
    let mut seen = std::collections::BTreeSet::new();
    for (prop_key, val_expr) in entries {
        let prop_name = prop_key.as_plain()?.as_str();
        if !seen.insert(prop_name) {
            return None;
        }
        let (dst_key, _) = dst_keys.iter().find(|(_, src)| src == prop_name)?;
        matched.push((dst_key.clone(), val_expr.clone()));
    }
    let any_effect = matched
        .iter()
        .any(|(_, e)| super::super::ast_util::expr_has_side_effect(e));
    Some(UnpackedFlatSubObject {
        pairs: matched,
        any_effect,
    })
}
