//! Raw pointer dereference writes and World-2 scalar writes.

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::types::{FloatWidth, IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::value::{self, is_slot_pointee};
use super::super::super::{shim_call, JsCx, Res};
use super::super::{unwrap_rt_box, IndirectDest, RawPtrExpr, SlotExpr};

impl<'a> JsCx<'a> {
    /// The statements that store `value` through `pointer`, a **raw** pointer to `pointee`
    /// (`ptr.rs::deref_write`).
    pub fn deref_write(&mut self, pointee: TypeId, pointer: Expr, value: Expr) -> Res<Vec<Stmt>> {
        self.deref_write_val(pointee, pointer, None, value)
    }

    /// `ValueId`-preserving variant of [`Self::deref_write`] so expression fusion never loses
    /// `World2Linear` provenance.
    pub(in super::super::super) fn deref_write_val(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        self.deref_write_raw(pointee, RawPtrExpr::from_expr(pointer), ptr_val, value)
    }

    /// Emits a direct World-2 linear byte store (`__rt._w2_u8[p & 0x7fffffff] = v`) for
    /// `place.rs::write_place` (`SlotAccess::DirectByte`) when `pointer` is `World2Linear`.
    pub(in super::super::super) fn try_emit_world2_byte_store(
        &mut self,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        if !self
            .ptr_summary_of_val_or_expr(None, pointer)
            .world
            .is_world2_linear()
        {
            return None;
        }
        let byte_off = jsast::binary(BinOp::BitAnd, pointer.clone(), jsast::num(0x7fff_ffff_u32));
        Some(vec![jsast::assign_stmt(
            jsast::AssignTarget::index(
                jsast::member(jsast::id("__rt"), ShimHelper::W2U8.name()),
                byte_off,
            ),
            value.clone(),
        )])
    }

    /// Emits a direct (or W2-guarded) World-2 linear scalar store for `place.rs::write_place`
    /// (`SlotAccess::DirectScalar`) regardless of `js-opt` mode.
    pub(in super::super::super) fn try_emit_world2_scalar_write(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        let ptr_world = self.ptr_summary_of_val_or_expr(None, pointer).world;
        let is_w2_pod = super::super::super::place::is_w2_pod_aggregate(self.table, pointee);
        if !(ptr_world.is_world2_linear() || ptr_world.needs_w2_guard() || is_w2_pod) {
            return None;
        }
        let unconditional_w2 =
            ptr_world.is_world2_linear() || (is_w2_pod && !ptr_world.needs_w2_guard());
        self.try_emit_world2_scalar_write_val(pointee, pointer, None, value, unconditional_w2)
    }

    fn deref_write_raw(
        &mut self,
        pointee: TypeId,
        pointer: RawPtrExpr,
        ptr_val: Option<ValueId>,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if let Some(layout) = self.soa_layout(pointee) {
            let maybe_uninit = table.crosses_transparent_union(pointee);
            return self.soa_deref_write_maybe_uninit(
                layout,
                pointer.into_expr(),
                value,
                maybe_uninit,
            );
        }
        if !is_slot_pointee(table, pointee) {
            let ptr_expr = pointer.into_expr();
            let mut stmts = self.raw_slot_field_init_guards_expr(&ptr_expr);
            stmts.extend(self.write_indirect(pointee, IndirectDest::InPlace(ptr_expr), value)?);
            return Ok(stmts);
        }
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, pointer.as_expr());
        if super::super::super::place::is_w2_pod_aggregate(table, pointee) {
            if ptr_summary.world.is_world2_linear() {
                if let Some(stmts) = self.try_emit_world2_pod_write_val(
                    pointee,
                    pointer.as_expr(),
                    ptr_val,
                    &value,
                    true,
                ) {
                    return Ok(stmts);
                }
            }
            if ptr_summary.world.needs_w2_guard() {
                let mut stmts = Vec::new();
                let p = self
                    .bind_atom(&mut stmts, pointer.as_expr().clone())
                    .into_expr();
                let v = self.bind_atom(&mut stmts, value.clone()).into_expr();
                if let Some(w2_body) = self.emit_world2_pod_write_body(pointee, &p, ptr_val, &v) {
                    let w1_body = if let Some((element, _)) = self.flat_array_shape(pointee) {
                        let indirect = table.is_indirect(element);
                        let direct_plain = indirect && self.can_direct_plain_store(element);
                        vec![jsast::expr_stmt(
                            RawPtrExpr::from_expr(p.clone())
                                .into_window_unchecked()
                                .write_array(v, indirect, direct_plain),
                        )]
                    } else {
                        let (mut w1_stmts, target) =
                            SlotExpr::from_expr(p.clone()).element_target(self);
                        if let jsast::AssignTarget::Member { object: parent, .. } = &target {
                            w1_stmts.extend(self.raw_slot_parent_init_guards(parent.as_ref()));
                        }
                        w1_stmts.extend(self.write_indirect(
                            pointee,
                            IndirectDest::from_slot_target(target),
                            v,
                        )?);
                        w1_stmts
                    };
                    stmts.push(jsast::if_else(Self::world2_ptr_guard(&p), w2_body, w1_body));
                    return Ok(stmts);
                }
            }
        }
        if self.byte_layout_union_size(pointee).is_some() {
            return Ok(self.write_byte_layout_slot_whole_stmts(pointer.into_expr(), value));
        }
        if let Some((element, _)) = self.flat_array_shape(pointee) {
            if self.opts.is_optimized() && !ptr_summary.byte_view.raw_byte_derefs() {
                if let Some(layout) = self.pod_flat_layout(pointee) {
                    if layout.len > 0 {
                        return Ok(self.emit_pod_flat_deref_write(
                            pointer.into_expr(),
                            value,
                            layout.len,
                            layout.elem,
                        ));
                    }
                }
            }
            let indirect = table.is_indirect(element);
            let direct_plain = indirect && self.can_direct_plain_store(element);
            return Ok(vec![jsast::expr_stmt(
                pointer
                    .into_window_unchecked()
                    .write_array(value, indirect, direct_plain),
            )]);
        }
        if ptr_summary.world.is_world2_linear() && !table.is_indirect(pointee) {
            if let Some(stmts) = self.try_emit_world2_scalar_write_val(
                pointee,
                pointer.as_expr(),
                ptr_val,
                &value,
                true,
            ) {
                return Ok(stmts);
            }
        }
        if !table.is_indirect(pointee) && self.opts.is_optimized() {
            if let Some(stmts) = self.try_inline_unscale_scalar_write_with_w2(
                pointee,
                pointer.as_expr(),
                ptr_val,
                &value,
                ptr_summary.world.needs_w2_guard(),
            ) {
                return Ok(stmts);
            }
        }
        if ptr_summary.world.needs_w2_guard() && !table.is_indirect(pointee) {
            if let Some(stmts) = self.try_emit_world2_scalar_write_val(
                pointee,
                pointer.as_expr(),
                ptr_val,
                &value,
                false,
            ) {
                return Ok(stmts);
            }
        }
        if ptr_summary.byte_view.raw_byte_derefs()
            && matches!(
                value::kind(table, table.peeled(pointee)),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
        {
            return Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::WriteByte,
                vec![pointer.into_expr(), value],
            ))]);
        }
        let slot = pointer.into_slot_unchecked();
        if table.is_indirect(pointee) {
            match unwrap_rt_box(slot.into_expr()) {
                Ok((mut prefix, inner)) => {
                    let (inner_prefix, inner_tail) = super::super::peel_seq(inner);
                    prefix.extend(inner_prefix);
                    let mut stmts: Vec<Stmt> = prefix.into_iter().map(jsast::expr_stmt).collect();
                    match inner_tail {
                        Expr::Index(base, key) => {
                            stmts.extend(self.write_indirect(
                                pointee,
                                IndirectDest::Slot {
                                    base: *base,
                                    key: super::super::SlotKey::Index(*key),
                                },
                                value,
                            )?);
                        }
                        Expr::Member(base, name) => {
                            stmts.extend(self.raw_slot_parent_init_guards(base.as_ref()));
                            stmts.extend(self.write_indirect(
                                pointee,
                                IndirectDest::Slot {
                                    base: *base,
                                    key: super::super::SlotKey::Field(name),
                                },
                                value,
                            )?);
                        }
                        Expr::Call(callee, mut args)
                            if super::super::match_shim_member(&callee)
                                == Some(ShimHelper::TrackElem)
                                && args.len() >= 2 =>
                        {
                            let key = args.remove(1).into_value();
                            let base = args.remove(0).into_value();
                            if let (Some(base), Some(key)) = (base, key) {
                                stmts.extend(self.write_indirect(
                                    pointee,
                                    IndirectDest::Slot {
                                        base,
                                        key: super::super::SlotKey::Index(key),
                                    },
                                    value,
                                )?);
                            } else {
                                stmts.extend(self.overwrite_indirect(
                                    pointee,
                                    Expr::Call(callee, args),
                                    value,
                                )?);
                            }
                        }
                        other => {
                            stmts.extend(self.overwrite_indirect(pointee, other, value)?);
                        }
                    }
                    return Ok(stmts);
                }
                Err(raw_slot) => {
                    let (mut stmts, target) = SlotExpr::from_expr(raw_slot).element_target(self);
                    if let jsast::AssignTarget::Member { object: parent, .. } = &target {
                        stmts.extend(self.raw_slot_parent_init_guards(parent.as_ref()));
                    }
                    stmts.extend(self.write_indirect(
                        pointee,
                        IndirectDest::from_slot_target(target),
                        value,
                    )?);
                    return Ok(stmts);
                }
            }
        }
        let (mut stmts, target) = slot.element_target(self);
        if let jsast::AssignTarget::Member { object: parent, .. } = &target {
            stmts.extend(self.raw_slot_parent_init_guards(parent.as_ref()));
        }
        stmts.push(super::super::super::place::assign_slot_target_stmt(
            target, value,
        ));
        Ok(stmts)
    }

    /// Emits an inline World-2 aligned TypedArray store via direct module-level `_w2_*` views
    /// (with unaligned `_w2_dv` fallback).
    /// When `unconditional_w2` is `true` (`PtrWorldKind::World2Linear`), emits the `_w2_*` store
    /// directly with zero world-tag guard; otherwise guards with `typeof p === "number" && (p | 0) < 0`
    /// and falls back to World-1.
    pub(in super::super::super) fn try_emit_world2_scalar_write_val(
        &mut self,
        pointee: TypeId,
        raw_ptr: &Expr,
        ptr_val: Option<ValueId>,
        val: &Expr,
        unconditional_w2: bool,
    ) -> Option<Vec<Stmt>> {
        let unconditional_w2 = unconditional_w2
            || self
                .ptr_summary_of_val_or_expr(ptr_val, raw_ptr)
                .world
                .is_world2_linear();
        if super::super::super::place::is_w2_pod_aggregate(self.table, pointee) {
            return self.try_emit_world2_pod_write_val(
                pointee,
                raw_ptr,
                ptr_val,
                val,
                unconditional_w2,
            );
        }
        let peeled = self.table.peeled(pointee);
        let kind = value::kind(self.table, peeled)?.clone();
        let is_thin_ptr = self.is_thin_raw_ptr_kind(&kind);
        match &kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            } => {}
            _ if is_thin_ptr => {}
            _ => return None,
        }
        let check_uaf = self.w2_deref_needs_uaf_check(pointee, ptr_val, raw_ptr);
        let mut stmts = Vec::new();
        let p = self.bind_atom(&mut stmts, raw_ptr.clone()).into_expr();
        let v = self.bind_atom(&mut stmts, val.clone()).into_expr();
        let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
        let byte_off = || jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32));
        let idx_shift = |shift: u32| {
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Shl, p.clone(), jsast::num(1)),
                jsast::num(shift),
            )
        };
        let aligned_or_dv_store = |align_mask: u32, view: ShimHelper, shift: u32, dv_set: &str| {
            let fast = jsast::assign_stmt(
                jsast::AssignTarget::index(w2_view(view), idx_shift(shift)),
                v.clone(),
            );
            let slow = jsast::expr_stmt(jsast::method_call(
                w2_view(ShimHelper::W2Dv),
                dv_set,
                vec![byte_off(), v.clone(), Expr::Bool(true)],
            ));
            vec![jsast::if_else(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(align_mask)),
                    jsast::num(0),
                ),
                vec![fast],
                vec![slow],
            )]
        };
        let mut w2_body = Vec::new();
        if check_uaf {
            w2_body.push(jsast::expr_stmt(shim_call(
                ShimHelper::W2CheckLive,
                vec![p.clone()],
            )));
        }
        let store_stmts = match kind {
            TypeKind::Bool => vec![jsast::assign_stmt(
                jsast::AssignTarget::index(w2_view(ShimHelper::W2U8), byte_off()),
                jsast::cond(v.clone(), jsast::num(1), jsast::num(0)),
            )],
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            } => vec![jsast::assign_stmt(
                jsast::AssignTarget::index(w2_view(ShimHelper::W2U8), byte_off()),
                v.clone(),
            )],
            TypeKind::Integer {
                width: IntWidth::W16,
                ..
            } => aligned_or_dv_store(1, ShimHelper::W2U16, 2, "setUint16"),
            TypeKind::Integer {
                width: IntWidth::W32,
                ..
            }
            | TypeKind::Char => aligned_or_dv_store(3, ShimHelper::W2U32, 3, "setUint32"),
            TypeKind::Float(FloatWidth::F32) => {
                aligned_or_dv_store(3, ShimHelper::W2F32, 3, "setFloat32")
            }
            TypeKind::Float(FloatWidth::F64) => {
                aligned_or_dv_store(7, ShimHelper::W2F64, 4, "setFloat64")
            }
            TypeKind::Integer {
                width: IntWidth::W64,
                ..
            } => {
                let mut pair_stmts = Vec::new();
                let pair = super::super::super::i64_pair::BigIntExpr::from_bigint(v.clone())
                    .materialize_and_unpack(self, &mut pair_stmts)
                    .materialize(self, &mut pair_stmts);
                let lo = pair.lo.into_expr();
                let hi = pair.hi.into_expr();
                let (bind_idx, idx) = self.temp(idx_shift(3));
                let fast = vec![
                    bind_idx,
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(w2_view(ShimHelper::W2I32), idx.clone()),
                        lo.clone(),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            w2_view(ShimHelper::W2I32),
                            jsast::binary(BinOp::Add, idx, jsast::num(1)),
                        ),
                        hi.clone(),
                    ),
                ];
                let (bind_off, off) = self.temp(byte_off());
                let slow = vec![
                    bind_off,
                    jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setInt32",
                        vec![off.clone(), lo, Expr::Bool(true)],
                    )),
                    jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setInt32",
                        vec![
                            jsast::binary(BinOp::Add, off, jsast::num(4)),
                            hi,
                            Expr::Bool(true),
                        ],
                    )),
                ];
                pair_stmts.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(3)),
                        jsast::num(0),
                    ),
                    fast,
                    slow,
                ));
                pair_stmts
            }
            _ if is_thin_ptr => aligned_or_dv_store(3, ShimHelper::W2U32, 3, "setUint32"),
            _ => return None,
        };
        w2_body.extend(store_stmts);
        if unconditional_w2 {
            stmts.extend(w2_body);
            return Some(stmts);
        }
        let world1_body = if self.ptr_byte_view_of_expr(raw_ptr).raw_byte_derefs()
            && matches!(
                kind,
                TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }
            ) {
            vec![jsast::expr_stmt(shim_call(
                ShimHelper::WriteByte,
                vec![p.clone(), v.clone()],
            ))]
        } else {
            let (mut w1_stmts, target) = SlotExpr::from_expr(p.clone()).element_target(self);
            if let jsast::AssignTarget::Member { object: parent, .. } = &target {
                w1_stmts.extend(self.raw_slot_parent_init_guards(parent.as_ref()));
            }
            w1_stmts.push(super::super::super::place::assign_slot_target_stmt(
                target,
                v.clone(),
            ));
            w1_stmts
        };
        stmts.push(jsast::if_else(
            Self::world2_ptr_guard(&p),
            w2_body,
            world1_body,
        ));
        Some(stmts)
    }

    /// Emits an inline World-2 `DataView` / `_w2_u8` pack statement list for a pure-data W2-POD
    /// aggregate (`#[repr(C)]`/`#[repr(packed)]` struct, tuple, or fixed-size array).
    pub(in super::super::super) fn try_emit_world2_pod_write_val(
        &mut self,
        pointee: TypeId,
        raw_ptr: &Expr,
        ptr_val: Option<ValueId>,
        val: &Expr,
        unconditional_w2: bool,
    ) -> Option<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let p = self.bind_atom(&mut stmts, raw_ptr.clone()).into_expr();
        let v = self.bind_atom(&mut stmts, val.clone()).into_expr();
        let w2_body = self.emit_world2_pod_write_body(pointee, &p, ptr_val, &v)?;
        if unconditional_w2 {
            stmts.extend(w2_body);
            return Some(stmts);
        }
        let (mut w1_body, target) = SlotExpr::from_expr(p.clone()).element_target(self);
        if let jsast::AssignTarget::Member { object: parent, .. } = &target {
            w1_body.extend(self.raw_slot_parent_init_guards(parent.as_ref()));
        }
        let indirect_stmts = self
            .write_indirect(pointee, IndirectDest::from_slot_target(target), v)
            .ok()?;
        w1_body.extend(indirect_stmts);
        stmts.push(jsast::if_else(Self::world2_ptr_guard(&p), w2_body, w1_body));
        Some(stmts)
    }

    fn emit_world2_pod_write_body(
        &mut self,
        pointee: TypeId,
        p: &Expr,
        ptr_val: Option<ValueId>,
        v: &Expr,
    ) -> Option<Vec<Stmt>> {
        let node = super::super::super::pod_codec::classify_pod_with_pod_flat(
            self.table,
            self.interns,
            pointee,
            super::super::super::pod_codec::ThinPtrPolicy::Forbid,
            self.plans.pod_flat,
        )?;
        let check_uaf = self.w2_deref_needs_uaf_check(pointee, ptr_val, p);
        let mut w2_body = Vec::new();
        if check_uaf {
            w2_body.push(jsast::expr_stmt(shim_call(
                ShimHelper::W2CheckLive,
                vec![p.clone()],
            )));
        }
        let mut pack_stmts = Vec::new();
        let (bind_off, base_off) = self.temp(jsast::binary(
            BinOp::BitAnd,
            p.clone(),
            jsast::num(0x7fff_ffff_u32),
        ));
        pack_stmts.push(bind_off);
        self.emit_w2_pod_pack_node(&mut pack_stmts, &base_off, 0, &node, v.clone())?;
        w2_body.push(jsast::if_(
            jsast::binary(BinOp::StrictNe, v.clone(), jsast::undefined()),
            pack_stmts,
        ));
        Some(w2_body)
    }

    fn emit_w2_pod_pack_node(
        &mut self,
        stmts: &mut Vec<Stmt>,
        base_off: &Expr,
        delta: u64,
        node: &super::super::super::pod_codec::PodNode,
        val: Expr,
    ) -> Option<()> {
        use super::super::super::pod_codec::{PodFieldAccess, PodNode, PodScalar};
        let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
        let at = if delta == 0 {
            base_off.clone()
        } else {
            jsast::binary(BinOp::Add, base_off.clone(), jsast::num(delta as f64))
        };
        match node {
            PodNode::Zst => Some(()),
            PodNode::FlatBytes { .. } => {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    w2_view(ShimHelper::W2U8),
                    "set",
                    vec![val, at],
                )));
                Some(())
            }
            PodNode::Scalar(scalar) => match *scalar {
                PodScalar::Bool => {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(w2_view(ShimHelper::W2U8), at),
                        jsast::cond(val, jsast::num(1), jsast::num(0)),
                    ));
                    Some(())
                }
                PodScalar::Int { bits: 8, .. } => {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(w2_view(ShimHelper::W2U8), at),
                        val,
                    ));
                    Some(())
                }
                PodScalar::Int { bits: 16, .. } => {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setUint16",
                        vec![at, val, Expr::Bool(true)],
                    )));
                    Some(())
                }
                PodScalar::Int { bits: 32, .. } | PodScalar::Char => {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setUint32",
                        vec![at, val, Expr::Bool(true)],
                    )));
                    Some(())
                }
                PodScalar::Float { bits: 32 } => {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setFloat32",
                        vec![at, val, Expr::Bool(true)],
                    )));
                    Some(())
                }
                PodScalar::Float { bits: 64 } => {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setFloat64",
                        vec![at, val, Expr::Bool(true)],
                    )));
                    Some(())
                }
                PodScalar::Int { bits: 64, .. } => {
                    let pair = super::super::super::i64_pair::BigIntExpr::from_bigint(val)
                        .materialize_and_unpack(self, stmts)
                        .materialize(self, stmts);
                    let hi_at = jsast::binary(
                        BinOp::Add,
                        base_off.clone(),
                        jsast::num(delta.checked_add(4)? as f64),
                    );
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setInt32",
                        vec![at, pair.lo.into_expr(), Expr::Bool(true)],
                    )));
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        w2_view(ShimHelper::W2Dv),
                        "setInt32",
                        vec![hi_at, pair.hi.into_expr(), Expr::Bool(true)],
                    )));
                    Some(())
                }
                PodScalar::Int { .. }
                | PodScalar::Float { .. }
                | PodScalar::NumberEnum { .. }
                | PodScalar::ThinPtr { .. } => None,
            },
            PodNode::Struct { fields, .. } => {
                if fields.is_empty() {
                    return Some(());
                }
                let obj = if fields.len() == 1 {
                    val
                } else {
                    self.bind_atom(stmts, val).into_expr()
                };
                for field in fields {
                    let PodFieldAccess::Name(ref name) = field.access else {
                        return None;
                    };
                    let fval = super::super::prop_access(obj.clone(), name);
                    self.emit_w2_pod_pack_node(
                        stmts,
                        base_off,
                        delta.checked_add(field.offset)?,
                        &field.node,
                        fval,
                    )?;
                }
                Some(())
            }
            PodNode::Tuple { fields, .. } => {
                if fields.is_empty() {
                    return Some(());
                }
                let tup = if fields.len() == 1 {
                    val
                } else {
                    self.bind_atom(stmts, val).into_expr()
                };
                for field in fields {
                    let PodFieldAccess::Index(idx) = field.access else {
                        return None;
                    };
                    let fval = jsast::index(tup.clone(), jsast::num(f64::from(idx)));
                    self.emit_w2_pod_pack_node(
                        stmts,
                        base_off,
                        delta.checked_add(field.offset)?,
                        &field.node,
                        fval,
                    )?;
                }
                Some(())
            }
            PodNode::Array {
                elem,
                elem_size,
                length,
            } => {
                if *length == 0 {
                    return Some(());
                }
                let arr = if *length == 1 {
                    val
                } else {
                    self.bind_atom(stmts, val).into_expr()
                };
                if *length <= 4 {
                    for i in 0..*length {
                        let fval = jsast::index(arr.clone(), jsast::num(i as f64));
                        let elem_delta = delta.checked_add(i.checked_mul(*elem_size)?)?;
                        self.emit_w2_pod_pack_node(stmts, base_off, elem_delta, elem, fval)?;
                    }
                    return Some(());
                }
                let idx_name = self.alloc_temp();
                let elem_off_name = self.alloc_temp();
                let idx_id = jsast::id(idx_name.clone());
                let elem_off_id = jsast::id(elem_off_name.clone());
                let step = if *elem_size == 1 {
                    idx_id.clone()
                } else {
                    jsast::call(
                        jsast::member(jsast::id("Math"), "imul"),
                        vec![idx_id.clone(), jsast::num(*elem_size as f64)],
                    )
                };
                let mut loop_body = vec![jsast::const_(
                    elem_off_name,
                    jsast::binary(BinOp::Add, at, step),
                )];
                self.emit_w2_pod_pack_node(
                    &mut loop_body,
                    &elem_off_id,
                    0,
                    elem,
                    jsast::index(arr, idx_id.clone()),
                )?;
                loop_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(idx_name.clone()),
                    jsast::binary(BinOp::Add, idx_id.clone(), jsast::num(1)),
                ));
                stmts.push(jsast::let_(idx_name, jsast::num(0)));
                stmts.push(jsast::while_(
                    jsast::binary(BinOp::Lt, idx_id, jsast::num(*length as f64)),
                    loop_body,
                ));
                Some(())
            }
            PodNode::FieldlessEnum { .. } | PodNode::NicheEnum { .. } => None,
        }
    }
}
