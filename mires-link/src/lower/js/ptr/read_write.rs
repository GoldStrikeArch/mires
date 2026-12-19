//! Pointer dereference read/write, slot-struct/array inline overwrite fast paths, and
//! little-endian bitwise byte load/store lowering.

use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, PtrProp};
use mires_object::jir::semantic::CastKind;
use mires_object::jir::types::{
    AdtKind, EnumRepr, FloatWidth, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::is_one_num;
use super::super::value::{self, is_slot_pointee, size_of};
use super::super::{match_shim_member, shim_call, JsCx, Res};
use super::{
    is_non_object_literal, parse_slot_literal, peel_seq, peel_seq_ref, peel_seq_stmts, prop_access,
    sequenced_vec, slot_element_read, unwrap_offset_cond, unwrap_rt_box, RawPtrExpr, SlotExpr,
    SlotLiteralKind,
};

impl<'a> JsCx<'a> {
    /// The value behind `pointer`, a **raw** pointer to `pointee` (`ptr.rs::deref_read`).
    pub fn deref_read(&mut self, pointee: TypeId, pointer: Expr) -> Expr {
        self.deref_read_val(pointee, pointer, None)
    }

    /// `ValueId`-preserving variant of [`Self::deref_read`] so expression fusion never loses
    /// `World2Linear` provenance.
    pub(in super::super) fn deref_read_val(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
    ) -> Expr {
        self.deref_read_raw(pointee, RawPtrExpr::from_expr(pointer), ptr_val)
    }

    /// Resolves the most precise `ComponentSummary` available from an optional `ValueId` or
    /// lowered pointer expression.
    #[inline]
    pub(in super::super) fn ptr_summary_of_val_or_expr(
        &self,
        ptr_val: Option<ValueId>,
        expr: &Expr,
    ) -> crate::analysis::ptr_world::ComponentSummary {
        if let Some(v) = ptr_val {
            return self.ptr_summary_of_val(Some(v));
        }
        let mut cur = expr;
        for _ in 0..8 {
            match cur {
                Expr::Seq(items) => {
                    let Some(last) = items.last() else { break };
                    cur = last;
                }
                Expr::Call(callee, _)
                    if matches!(
                        match_shim_member(callee),
                        Some(
                            ShimHelper::W2Alloc | ShimHelper::W2AllocZeroed | ShimHelper::W2Realloc
                        )
                    ) =>
                {
                    return crate::analysis::ptr_world::ComponentSummary {
                        world: crate::analysis::ptr_world::PtrWorldKind::World2Linear,
                        byte_view: crate::analysis::ptr_world::ComponentByteView::RawByteDerefs,
                        may_be_raw_alloc: true,
                        has_int_to_ptr: false,
                        touches_raw_bytes: true,
                        scalar_only_raw_alloc: false,
                    };
                }
                Expr::Binary(BinOp::UShr, lhs, rhs) if matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0) => {
                    if let Expr::Binary(BinOp::Add | BinOp::BitAnd, base, _) = lhs.as_ref() {
                        cur = base;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        self.ptr_summary_of_expr(cur)
    }

    /// Returns `true` when `val` (following `Copy`/`Move`/`Subtype`/`black_box` hops) comes from a
    /// byte (`size == 1`) -> wide (`size > 1`) raw pointer retype cast, where World-2 emits a
    /// live-bitmap UAF check (zero cost inside inner pointer-offset loops).
    pub(in super::super) fn w2_ptr_comes_from_byte_retype_cast(&self, mut val: ValueId) -> bool {
        for _ in 0..8 {
            let Some(def) = self.def_of(val) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => val = *src,
                OpKind::Intrinsic { name, args, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("black_box" | "likely" | "unlikely" | "rustc_peek")
                    ) =>
                {
                    let Some(&src) = args.first() else {
                        return false;
                    };
                    val = src;
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute,
                    from,
                    to,
                    ..
                } => {
                    let from_sz =
                        value::pointee_of(self.table, *from).and_then(|t| size_of(self.table, t));
                    let to_sz =
                        value::pointee_of(self.table, *to).and_then(|t| size_of(self.table, t));
                    return from_sz == Some(1) && to_sz.is_some_and(|s| s > 1);
                }
                _ => return false,
            }
        }
        false
    }

    /// Checks whether a World-2 dereference at `pointee` needs a live-bitmap UAF check because the
    /// pointer originated from a byte->wide retype cast (including when `cast.rs` inlined the cast
    /// away as a no-op, leaving the underlying `*mut u8` identifier at the deref site).
    pub(in super::super) fn w2_deref_needs_uaf_check(
        &self,
        pointee: TypeId,
        ptr_val: Option<ValueId>,
        raw_ptr: &Expr,
    ) -> bool {
        let resolved_val = ptr_val.or_else(|| match raw_ptr {
            Expr::Ident(name) => self.unique_ssa_ident_value(name),
            _ => None,
        });
        resolved_val.is_some_and(|v| {
            self.w2_ptr_comes_from_byte_retype_cast(v)
                || (size_of(self.table, pointee).is_some_and(|sz| sz > 1)
                    && self
                        .ty_of(v)
                        .ok()
                        .and_then(|t| value::pointee_of(self.table, t))
                        .and_then(|pt| size_of(self.table, pt))
                        == Some(1))
        })
    }

    /// Copy-reading fast path for `read_via_copy` / `volatile_load` on `PodFlat` pointees:
    /// - Proven window slots emit a single `buf.slice(off, off + N)` without a redundant outer
    ///   `clone_value`.
    /// - Runtime-polymorphic `*const PodFlat` pointers emit a guarded TypedArray window
    ///   `p.$b.slice(p.$o, p.$o + N)` fast path with `__rt.read_array` + clone fallback.
    /// - Owned struct/tuple field slots (`{ $b, $o, $f: 1 }`) return `None` so callers keep the
    ///   direct `obj.field.slice()` path without a runtime window check.
    pub(in super::super) fn deref_read_copy_pod_flat(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
    ) -> Option<Expr> {
        let table = self.table;
        if !self.opts.is_optimized()
            || self.ptr_byte_view_of_expr(&pointer).raw_byte_derefs()
            || !is_slot_pointee(table, pointee)
        {
            return None;
        }
        let layout = self.pod_flat_layout(pointee)?;
        let length = layout.len;
        if length == 0 {
            return None;
        }
        let pf_elem = layout.elem;
        if match_owned_field_array_expr(&pointer).is_some() {
            return None;
        }
        if let Expr::Ident(name) = &pointer {
            if self
                .flat_array_shape(pointee)
                .is_some_and(|(elem, _)| self.is_proven_window_slot_ident(name, elem))
            {
                return Some(self.emit_pod_flat_slice(
                    Vec::new(),
                    ptr::slot_buf(pointer.clone()),
                    ptr::slot_off(pointer),
                    length,
                    pf_elem,
                ));
            }
        }
        if let Some((prefix, buf, off)) = match_window_slot_parts(&pointer) {
            return Some(self.emit_pod_flat_slice(
                prefix.to_vec(),
                buf.clone(),
                off.clone(),
                length,
                pf_elem,
            ));
        }
        let mut seq = Vec::new();
        let p = if matches!(pointer, Expr::Ident(_)) {
            pointer
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                pointer,
            ));
            jsast::id(name)
        };
        let buf = ptr::slot_buf(p.clone());
        let off = ptr::slot_off(p.clone());
        let end = add_const_offset(&off, length);
        let guard = pod_flat_window_ta_guard(&p, &buf, &off, &end, pf_elem.ta_ctor(), None);
        let fast = jsast::method_call(buf, "slice", vec![off, end]);
        let raw_read = RawPtrExpr::from_expr(p)
            .into_window_unchecked()
            .read_array(length);
        let coerced = self.coerce_pod_flat_typed_array(raw_read, pf_elem);
        let slow = if self.table.needs_clone(pointee) {
            self.clone_value(pointee, coerced)
        } else {
            coerced
        };
        Some(sequenced_vec(seq, jsast::cond(guard, fast, slow)))
    }

    /// Emits a guarded TypedArray window slice fast path (`p.$b.slice(p.$o, p.$o + N)`) for
    /// runtime-polymorphic `PodFlat` pointer derefs, materializing non-identifier `pointer` once
    /// and falling back to a fresh detached `new <TypedArray>(__rt.read_array(p, N))`.
    pub(in super::super) fn emit_pod_flat_window_read(
        &mut self,
        pointer: Expr,
        length: u64,
        pf_elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Expr {
        let mut seq = Vec::new();
        let p = if matches!(pointer, Expr::Ident(_)) {
            pointer
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                pointer,
            ));
            jsast::id(name)
        };
        let buf = ptr::slot_buf(p.clone());
        let off = ptr::slot_off(p.clone());
        let end = add_const_offset(&off, length);
        let guard = pod_flat_window_ta_guard(&p, &buf, &off, &end, pf_elem.ta_ctor(), None);
        let fast = jsast::method_call(buf, "slice", vec![off, end]);
        let raw_read = RawPtrExpr::from_expr(p)
            .into_window_unchecked()
            .read_array(length);
        // `new <TypedArray>(__rt.read_array(p, N))` guarantees both exact signedness and a fresh
        // detached copy even when `p` is a plain slot (`p.$w === undefined`, where `read_array`
        // returns the aliased backing array).
        let slow = jsast::new(jsast::id(pf_elem.ta_ctor()), vec![raw_read]);
        sequenced_vec(seq, jsast::cond(guard, fast, slow))
    }

    fn deref_read_raw(
        &mut self,
        pointee: TypeId,
        pointer: RawPtrExpr,
        ptr_val: Option<ValueId>,
    ) -> Expr {
        let table = self.table;
        if table.is_zst(pointee) {
            return jsast::undefined();
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_deref_read(layout, pointer.into_expr());
        }
        if let Some((element, length)) = self.flat_array_shape(pointee) {
            if is_slot_pointee(table, pointee) {
                let pod_flat = self.pod_flat_layout(pointee).map(|l| l.elem);
                if let Some(inlined) =
                    self.try_inline_read_array(element, length, pod_flat, pointer.as_expr())
                {
                    return inlined;
                }
                if let Some(elem) = pod_flat {
                    if self.opts.is_optimized()
                        && !self
                            .ptr_byte_view_of_expr(pointer.as_expr())
                            .raw_byte_derefs()
                        && length > 0
                    {
                        return self.emit_pod_flat_window_read(pointer.into_expr(), length, elem);
                    }
                    let read = pointer.into_window_unchecked().read_array(length);
                    return self.coerce_pod_flat_typed_array(read, elem);
                }
                return pointer.into_window_unchecked().read_array(length);
            }
        }
        if is_slot_pointee(table, pointee) {
            let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, pointer.as_expr());
            if ptr_summary.world.is_world2_linear() || ptr_summary.world.needs_w2_guard() {
                if let Some(inlined) = self.try_emit_world2_scalar_read_val(
                    pointee,
                    pointer.as_expr(),
                    ptr_val,
                    ptr_summary.world.is_world2_linear(),
                ) {
                    return inlined;
                }
            }
            if self.opts.is_optimized() {
                if let Some(inlined) =
                    self.try_inline_unscale_scalar_read(pointee, pointer.as_expr())
                {
                    return inlined;
                }
            }
            if ptr_summary.byte_view.raw_byte_derefs() {
                if let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, table.peeled(pointee))
                {
                    return self.emit_read_byte_val(pointer.into_expr(), ptr_val, *signed);
                }
            }
            if self.utf16_str_enabled() && crate::analysis::utf16_str::is_u16_ty(table, pointee) {
                return self.emit_read_u16_slot(pointer.into_expr());
            }
            pointer.into_slot_unchecked().read(self)
        } else {
            pointer.into_expr()
        }
    }

    /// Emits a byte read through `pointer`, unwrapping zero-offset guards (`i === 0 ? p : { $b, $o, ... }`)
    /// and synthetic slot object literals directly to `__rt.read_byte_at(buf, off[, true])` (or
    /// `scale === undefined ? __rt.read_byte_at(buf, off[, true]) : __rt.read_byte(...)` when an
    /// explicit `$s` field is present) to eliminate per-byte throwaway slot allocations.
    pub(in super::super) fn emit_read_byte(&mut self, pointer: Expr, signed: bool) -> Expr {
        self.emit_read_byte_val(pointer, None, signed)
    }

    pub(in super::super) fn emit_read_byte_val(
        &mut self,
        pointer: Expr,
        ptr_val: Option<ValueId>,
        signed: bool,
    ) -> Expr {
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, &pointer);
        if ptr_summary.world.is_world2_linear() {
            let view = if signed {
                ShimHelper::W2I8
            } else {
                ShimHelper::W2U8
            };
            let byte_off = jsast::binary(BinOp::BitAnd, pointer, jsast::num(0x7fff_ffff_u32));
            return jsast::index(jsast::member(jsast::id("__rt"), view.name()), byte_off);
        }
        if ptr_summary.world.is_world1_managed() && !ptr_summary.byte_view.raw_byte_derefs() {
            return SlotExpr::from_expr(pointer).read(self);
        }
        let read_byte_at = |buf: Expr, off: Expr| {
            let mut args = vec![buf, off];
            if signed {
                args.push(Expr::Bool(true));
            }
            shim_call(ShimHelper::ReadByteAt, args)
        };
        let read_byte_slot = |slot: Expr| {
            let mut args = vec![slot];
            if signed {
                args.push(Expr::Bool(true));
            }
            shim_call(ShimHelper::ReadByte, args)
        };
        let unwrapped = unwrap_offset_cond(pointer);
        let (prefix, tail) = peel_seq(unwrapped);
        if let Expr::Object(entries) = &tail {
            let mut buf: Option<&Expr> = None;
            let mut off: Option<&Expr> = None;
            let mut scale: Option<&Expr> = None;
            let mut valid = true;
            for (k, v) in entries {
                match k.as_str() {
                    ptr::BUF if buf.is_none() => buf = Some(v),
                    ptr::OFF if off.is_none() => off = Some(v),
                    ptr::SCALE if scale.is_none() => scale = Some(v),
                    ptr::BUF | ptr::OFF | ptr::SCALE => {
                        valid = false;
                        break;
                    }
                    _ => {
                        if !jsast::is_droppable(v) {
                            valid = false;
                            break;
                        }
                    }
                }
            }
            if valid {
                if let (Some(buf), Some(off)) = (buf, off) {
                    match scale {
                        None | Some(Expr::Undefined) => {
                            return sequenced_vec(prefix, read_byte_at(buf.clone(), off.clone()));
                        }
                        Some(s)
                            if ptr_summary.byte_view.elide_scale_scalar()
                                && jsast::is_droppable(s) =>
                        {
                            return sequenced_vec(prefix, read_byte_at(buf.clone(), off.clone()));
                        }
                        Some(s)
                            if super::super::ast_util::is_side_effect_free_expr(buf)
                                && super::super::ast_util::is_side_effect_free_expr(off)
                                && super::super::ast_util::is_side_effect_free_expr(s) =>
                        {
                            let mut seq = prefix;
                            let scale_ref = if matches!(s, Expr::Ident(_))
                                || matches!(s, Expr::Member(obj, _) if matches!(obj.as_ref(), Expr::Ident(_)))
                            {
                                s.clone()
                            } else {
                                let name = self.alloc_temp();
                                seq.push(jsast::assign(
                                    jsast::AssignTarget::ident(name.clone()),
                                    s.clone(),
                                ));
                                jsast::id(name)
                            };
                            let fallback_slot = jsast::object_of(vec![
                                (ptr::BUF, buf.clone()),
                                (ptr::OFF, off.clone()),
                                (ptr::SCALE, scale_ref.clone()),
                            ]);
                            let cond = jsast::cond(
                                jsast::binary(BinOp::StrictEq, scale_ref, jsast::undefined()),
                                read_byte_at(buf.clone(), off.clone()),
                                read_byte_slot(fallback_slot),
                            );
                            return sequenced_vec(seq, cond);
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        read_byte_slot(sequenced_vec(prefix, tail))
    }

    /// The statements that store `value` through `pointer`, a **raw** pointer to `pointee`
    /// (`ptr.rs::deref_write`).
    pub fn deref_write(&mut self, pointee: TypeId, pointer: Expr, value: Expr) -> Res<Vec<Stmt>> {
        self.deref_write_val(pointee, pointer, None, value)
    }

    /// `ValueId`-preserving variant of [`Self::deref_write`] so expression fusion never loses
    /// `World2Linear` provenance.
    pub(in super::super) fn deref_write_val(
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
    pub(in super::super) fn try_emit_world2_byte_store(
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
    pub(in super::super) fn try_emit_world2_scalar_write(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        let ptr_world = self.ptr_summary_of_val_or_expr(None, pointer).world;
        if !(ptr_world.is_world2_linear() || ptr_world.needs_w2_guard()) {
            return None;
        }
        self.try_emit_world2_scalar_write_val(
            pointee,
            pointer,
            None,
            value,
            ptr_world.is_world2_linear(),
        )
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
            let mut stmts = super::super::emit::places::raw_slot_field_init_guards_expr(&ptr_expr);
            stmts.extend(self.write_indirect(pointee, ptr_expr, value)?);
            return Ok(stmts);
        }
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, pointer.as_expr());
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
        if (ptr_summary.world.is_world2_linear() || ptr_summary.world.needs_w2_guard())
            && !table.is_indirect(pointee)
        {
            if let Some(stmts) = self.try_emit_world2_scalar_write_val(
                pointee,
                pointer.as_expr(),
                ptr_val,
                &value,
                ptr_summary.world.is_world2_linear(),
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
                Ok((prefix, inner)) => {
                    let mut stmts: Vec<Stmt> = prefix.into_iter().map(jsast::expr_stmt).collect();
                    stmts.extend(self.overwrite_indirect(pointee, inner, value)?);
                    return Ok(stmts);
                }
                Err(raw_slot) => {
                    let (mut stmts, element) =
                        peel_seq_stmts(SlotExpr::from_expr(raw_slot).element(self));
                    stmts.extend(super::super::emit::places::raw_slot_field_init_guards_expr(
                        &element,
                    ));
                    stmts.extend(self.write_indirect(pointee, element, value)?);
                    return Ok(stmts);
                }
            }
        }
        if !table.is_indirect(pointee) && self.opts.is_optimized() {
            if let Some(stmts) =
                self.try_inline_unscale_scalar_write(pointee, slot.as_expr(), &value)
            {
                return Ok(stmts);
            }
        }
        let (mut stmts, target) = slot.element_target(self);
        if let jsast::AssignTarget::Member(parent, _) = &target {
            stmts.extend(super::super::emit::places::raw_slot_parent_init_guards(
                parent.as_ref(),
            ));
        }
        stmts.push(jsast::assign_stmt(target, value));
        Ok(stmts)
    }

    /// Guard `typeof p === "number" && (p | 0) < 0` identifying a World-2 linear-heap address
    /// in `[0x80000000, 0xFFFFFFFF]`.
    pub(in super::super) fn world2_ptr_guard(p: &Expr) -> Expr {
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, p.clone()),
                jsast::string("number"),
            ),
            jsast::binary(
                BinOp::Lt,
                jsast::binary(BinOp::BitOr, p.clone(), jsast::num(0)),
                jsast::num(0),
            ),
        )
    }

    fn is_thin_raw_ptr_kind(&self, kind: &TypeKind) -> bool {
        matches!(
            kind,
            TypeKind::RawPointer { pointee, .. }
                if !matches!(
                    value::kind(self.table, self.table.peeled(*pointee)),
                    Some(TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. })
                ) && self.table.unsized_tail(self.table.peeled(*pointee)).is_none()
        )
    }

    /// Emits an inline World-2 aligned TypedArray load via direct module-level `_w2_*` views
    /// (with unaligned `_w2_dv` fallback).
    /// When `unconditional_w2` is `true` (`PtrWorldKind::World2Linear`), emits the `_w2_*` load
    /// directly with zero world-tag guard; otherwise guards with `typeof p === "number" && (p | 0) < 0`
    /// and falls back to World-1.
    pub(in super::super) fn try_emit_world2_scalar_read_val(
        &mut self,
        pointee: TypeId,
        raw_ptr: &Expr,
        ptr_val: Option<ValueId>,
        unconditional_w2: bool,
    ) -> Option<Expr> {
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
        let mut seq = Vec::new();
        let p = if matches!(raw_ptr, Expr::Ident(_)) {
            raw_ptr.clone()
        } else {
            let (bind_p, id_p) = self.temp(raw_ptr.clone());
            if let Stmt::ExprStmt(e) = bind_p {
                seq.push(e);
            }
            id_p
        };
        let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
        let byte_off = || jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32));
        let idx_shift = |shift: u32| {
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Shl, p.clone(), jsast::num(1)),
                jsast::num(shift),
            )
        };
        let aligned_or_dv = |align_mask: u32, view: ShimHelper, shift: u32, dv_get: &str| {
            let fast = jsast::index(w2_view(view), idx_shift(shift));
            let slow = jsast::method_call(
                w2_view(ShimHelper::W2Dv),
                dv_get,
                vec![byte_off(), Expr::Bool(true)],
            );
            jsast::cond(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(align_mask)),
                    jsast::num(0),
                ),
                fast,
                slow,
            )
        };
        let raw_w2_load = match kind {
            TypeKind::Bool => jsast::binary(
                BinOp::StrictNe,
                jsast::index(w2_view(ShimHelper::W2U8), byte_off()),
                jsast::num(0),
            ),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            } => jsast::index(w2_view(ShimHelper::W2U8), byte_off()),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            } => jsast::index(w2_view(ShimHelper::W2I8), byte_off()),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            } => aligned_or_dv(1, ShimHelper::W2U16, 2, "getUint16"),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            } => aligned_or_dv(1, ShimHelper::W2I16, 2, "getInt16"),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
            | TypeKind::Char => aligned_or_dv(3, ShimHelper::W2U32, 3, "getUint32"),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            } => aligned_or_dv(3, ShimHelper::W2I32, 3, "getInt32"),
            TypeKind::Float(FloatWidth::F32) => {
                aligned_or_dv(3, ShimHelper::W2F32, 3, "getFloat32")
            }
            TypeKind::Float(FloatWidth::F64) => {
                aligned_or_dv(7, ShimHelper::W2F64, 4, "getFloat64")
            }
            TypeKind::Integer {
                signed,
                width: IntWidth::W64,
            } => {
                let idx_var = self.alloc_temp();
                let idx_id = jsast::id(idx_var.clone());
                let lo_fast = jsast::index(w2_view(ShimHelper::W2I32), idx_id.clone());
                let hi_fast = jsast::index(
                    w2_view(ShimHelper::W2I32),
                    jsast::binary(BinOp::Add, idx_id, jsast::num(1)),
                );
                let fast = sequenced_vec(
                    vec![jsast::assign(
                        jsast::AssignTarget::ident(idx_var),
                        idx_shift(3),
                    )],
                    super::super::i64_pair::pack_bigint(signed, lo_fast, hi_fast),
                );
                let slow = shim_call(
                    if signed {
                        ShimHelper::W2LoadI64
                    } else {
                        ShimHelper::W2LoadU64
                    },
                    vec![p.clone()],
                );
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(3)),
                        jsast::num(0),
                    ),
                    fast,
                    slow,
                )
            }
            _ if is_thin_ptr => aligned_or_dv(3, ShimHelper::W2U32, 3, "getUint32"),
            _ => return None,
        };
        let w2_load = if check_uaf {
            sequenced_vec(
                vec![shim_call(ShimHelper::W2CheckLive, vec![p.clone()])],
                raw_w2_load,
            )
        } else {
            raw_w2_load
        };
        if unconditional_w2 {
            return Some(sequenced_vec(seq, w2_load));
        }
        let world1_fallback = if self.ptr_byte_view_of_expr(raw_ptr).raw_byte_derefs() {
            if let TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            } = kind
            {
                self.emit_read_byte_val(p.clone(), ptr_val, signed)
            } else {
                SlotExpr::from_expr(p.clone()).read(self)
            }
        } else {
            SlotExpr::from_expr(p.clone()).read(self)
        };
        Some(sequenced_vec(
            seq,
            jsast::cond(Self::world2_ptr_guard(&p), w2_load, world1_fallback),
        ))
    }

    /// Emits an inline World-2 aligned TypedArray store via direct module-level `_w2_*` views
    /// (with unaligned `_w2_dv` fallback).
    /// When `unconditional_w2` is `true` (`PtrWorldKind::World2Linear`), emits the `_w2_*` store
    /// directly with zero world-tag guard; otherwise guards with `typeof p === "number" && (p | 0) < 0`
    /// and falls back to World-1.
    fn try_emit_world2_scalar_write_val(
        &mut self,
        pointee: TypeId,
        raw_ptr: &Expr,
        ptr_val: Option<ValueId>,
        val: &Expr,
        unconditional_w2: bool,
    ) -> Option<Vec<Stmt>> {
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
        let p = if matches!(raw_ptr, Expr::Ident(_)) {
            raw_ptr.clone()
        } else {
            let (bind_p, id_p) = self.temp(raw_ptr.clone());
            stmts.push(bind_p);
            id_p
        };
        let v = if matches!(val, Expr::Ident(_) | Expr::Num(_) | Expr::Bool(_)) {
            val.clone()
        } else {
            let (bind_v, id_v) = self.temp(val.clone());
            stmts.push(bind_v);
            id_v
        };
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
            } => vec![jsast::expr_stmt(shim_call(
                ShimHelper::W2StoreI64,
                vec![p.clone(), v.clone()],
            ))],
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
            if let jsast::AssignTarget::Member(parent, _) = &target {
                w1_stmts.extend(super::super::emit::places::raw_slot_parent_init_guards(
                    parent.as_ref(),
                ));
            }
            w1_stmts.push(jsast::assign_stmt(target, v.clone()));
            w1_stmts
        };
        stmts.push(jsast::if_else(
            Self::world2_ptr_guard(&p),
            w2_body,
            world1_body,
        ));
        Some(stmts)
    }

    #[inline]
    fn flat_array_needs_box_tracking(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        self.flat_array_shape(pointee).is_some_and(|(elem, _)| {
            heap.ty_needs_box_tracking(self.table, pointee)
                || heap.ty_needs_box_tracking(self.table, elem)
        })
    }

    /// Whether storing an element of type `pointee` into a slot container (`buf[off]`) can use
    /// a direct `buf[off] = value` assignment (or pass `plain = true` to `write_array` /
    /// `copy` / `copy_nonoverlapping`) instead of `__rt._put` / `__rt._put_tracked`.
    pub(in super::super) fn can_direct_plain_store(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        self.opts.is_optimized()
            && !heap.needs_box_tracking(self.table, pointee)
            && !heap.needs_in_place_overwrite(self.table, pointee)
            && !self.flat_array_needs_box_tracking(pointee)
            && !self.interns.contains_str("__proto__")
    }

    /// Overwrites an indirect object value in place without rebinding any parent property/slot.
    pub(in super::super) fn overwrite_indirect(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by mires".to_owned(),
            ))]);
        }
        if self.opts.is_optimized()
            || self.flat_i64_array_info(pointee).is_some()
            || self.soa_array_layout(pointee).is_some()
        {
            match self.try_inline_overwrite(pointee, target, value) {
                Ok(stmts) => Ok(stmts),
                Err((target, value)) => Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::Overwrite,
                    vec![target, value],
                ))]),
            }
        } else {
            Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::Overwrite,
                vec![target, value],
            ))])
        }
    }

    /// The statements that store `value` into `target`, the pointee's own JS value
    /// (`ptr.rs::write_indirect`).
    pub fn write_indirect(&mut self, pointee: TypeId, target: Expr, value: Expr) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by mires".to_owned(),
            ))]);
        }
        let heap = self.heap();
        let direct_plain_store = self.can_direct_plain_store(pointee);
        let track_boxes = heap.needs_box_tracking(self.table, pointee)
            || self.flat_array_needs_box_tracking(pointee);
        let put_helper = if heap.is_unregistered_typed_heap() && !heap.non_rc_raw_alloc_reachable {
            ShimHelper::PutTracked
        } else {
            ShimHelper::Put
        };
        let call = match target {
            Expr::Index(base, key) => {
                if direct_plain_store {
                    return Ok(vec![jsast::assign_stmt(
                        jsast::AssignTarget::Index(base, key),
                        value,
                    )]);
                }
                if self.opts.is_optimized()
                    && !self.ptr_byte_view_of_expr(&base).raw_byte_derefs()
                    && !self.interns.contains_str("__proto__")
                {
                    match self.try_inline_slot_struct_put(
                        pointee,
                        *base,
                        *key,
                        value,
                        track_boxes,
                        put_helper,
                    ) {
                        Ok(stmts) => return Ok(stmts),
                        Err(orig) => {
                            let (base, key, value) = *orig;
                            let mut args = vec![base, key, value];
                            if put_helper == ShimHelper::Put && !track_boxes {
                                args.push(Expr::Bool(false));
                            }
                            return Ok(vec![jsast::expr_stmt(shim_call(put_helper, args))]);
                        }
                    }
                }
                let mut args = vec![*base, *key, value];
                if self.opts.is_optimized()
                    && !self.interns.contains_str("__proto__")
                    && put_helper == ShimHelper::Put
                    && !track_boxes
                {
                    args.push(Expr::Bool(false));
                }
                shim_call(put_helper, args)
            }
            Expr::Member(base, name) => {
                shim_call(put_helper, vec![*base, jsast::string(name), value])
            }
            target => {
                if self.opts.is_optimized()
                    || self.flat_i64_array_info(pointee).is_some()
                    || self.soa_array_layout(pointee).is_some()
                {
                    match self.try_inline_overwrite(pointee, target, value) {
                        Ok(stmts) => return Ok(stmts),
                        Err((target, value)) => {
                            shim_call(ShimHelper::Overwrite, vec![target, value])
                        }
                    }
                } else {
                    shim_call(ShimHelper::Overwrite, vec![target, value])
                }
            }
        };
        Ok(vec![jsast::expr_stmt(call)])
    }

    /// Lowers `__rt._put(base, key, { f0: v0, ... })` for fixed-shape plain structs when
    /// `raw_byte_derefs` and `"__proto__"` are statically absent: overwrites an existing live
    /// object in place via direct field assignments (avoiding `__rt.overwrite`'s `for..in` loops
    /// and outer literal allocation), and on empty slots writes directly when `!track_boxes` or
    /// delegates to `_put` / `_put_tracked` when `_boxes` registration is required.
    fn try_inline_slot_struct_put(
        &mut self,
        pointee: TypeId,
        base: Expr,
        key: Expr,
        value: Expr,
        track_boxes: bool,
        put_helper: ShimHelper,
    ) -> Result<Vec<Stmt>, Box<(Expr, Expr, Expr)>> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        if table.crosses_transparent_union(pointee) || self.pod_flat_layout(peeled).is_some() {
            return Err(Box::new((base, key, value)));
        }
        let Some(desc) = table.get(peeled) else {
            return Err(Box::new((base, key, value)));
        };
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return Err(Box::new((base, key, value)));
        };
        if desc.candidate().is_special_repr() {
            return Err(Box::new((base, key, value)));
        }
        if fields.is_empty() || fields.len() > 12 {
            return Err(Box::new((base, key, value)));
        }
        let mut keys = Vec::with_capacity(fields.len());
        for (fi, field) in fields.iter().enumerate() {
            let Some(k) = value::key_name(self.interns, field.key) else {
                return Err(Box::new((base, key, value)));
            };
            if self.is_split_i64_field(peeled, fi as u32) {
                let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&k);
                keys.push(k_lo);
                keys.push(k_hi);
            } else {
                if k == "__proto__" {
                    return Err(Box::new((base, key, value)));
                }
                keys.push(k);
            }
        }
        if keys.len() > 12 {
            return Err(Box::new((base, key, value)));
        }
        let Expr::Object(ref entries) = value else {
            return Err(Box::new((base, key, value)));
        };
        if !object_matches_exact_keys(entries, &keys) {
            return Err(Box::new((base, key, value)));
        }
        let Expr::Object(entries) = value else {
            unreachable!()
        };
        let mut stmts = Vec::new();
        let b = self.bind_temp_if_needed(base, &mut stmts);
        let k = self.bind_temp_if_needed(key, &mut stmts);
        let mut evaluated = Vec::with_capacity(entries.len());
        for (fk, fv) in entries {
            let held = if matches!(
                fv,
                Expr::Ident(_)
                    | Expr::Num(_)
                    | Expr::Bool(_)
                    | Expr::Str(_)
                    | Expr::Null
                    | Expr::Undefined
            ) {
                fv
            } else {
                let (bind, id) = self.temp(fv);
                stmts.push(bind);
                id
            };
            evaluated.push((fk, held));
        }
        let (bind_old, old) = self.temp(jsast::index(b.clone(), k.clone()));
        stmts.push(bind_old);
        let is_obj = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, old.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, old.clone()),
                jsast::string("object"),
            ),
        );
        let mut then_stmts = Vec::with_capacity(evaluated.len());
        let mut obj_entries = Vec::with_capacity(evaluated.len());
        for (fk, fv) in evaluated {
            then_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(old.clone(), fk.clone()),
                fv.clone(),
            ));
            obj_entries.push((fk, fv));
        }
        let fresh_obj = jsast::object(obj_entries);
        let else_stmts = if !track_boxes {
            vec![jsast::assign_stmt(
                jsast::AssignTarget::index(b, k),
                fresh_obj,
            )]
        } else {
            vec![jsast::expr_stmt(shim_call(
                put_helper,
                vec![b, k, fresh_obj],
            ))]
        };
        stmts.push(jsast::if_else(is_obj, then_stmts, else_stmts));
        Ok(stmts)
    }

    /// Lowers `*target = value` on a bare indirect reference (`&mut T`) to direct field/element
    /// assignments without calling `__rt.overwrite` (avoiding `for..in`, `delete`, V8 dictionary
    /// mode transitions, and temporary object literal allocations).
    pub(super) fn try_inline_overwrite(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        let Some(desc) = table.get(peeled) else {
            return Err((target, value));
        };
        if self.flat_i64_array_info(peeled).is_some() {
            return Ok(vec![jsast::expr_stmt(jsast::method_call(
                target,
                "set",
                vec![value],
            ))]);
        }
        if let Some((layout, length)) = self.soa_array_layout(peeled) {
            return Ok(self.soa_overwrite_cols_stmts(layout, length, target, value));
        }
        if let Some((element, length)) = self.flat_array_shape(peeled) {
            let max_len = if self.pod_flat_layout(peeled).is_some() {
                65_536
            } else {
                64
            };
            if (1..=max_len).contains(&length) && !self.table.needs_clone(element) {
                return self.try_inline_overwrite_scalar_array(
                    element,
                    length as usize,
                    target,
                    value,
                );
            }
            return Err((target, value));
        }
        let mut stmts = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let flat_keys: Option<Vec<String>> = if self.heap().native_string_enabled
                    && desc.candidate() == RepresentationCandidate::String
                {
                    Some(vec!["s".to_owned(), "cap".to_owned()])
                } else if self.heap().is_native_vec_ty(self.table, peeled)
                    && crate::analysis::heap::is_direct_global_vec_ty(self.table, peeled)
                {
                    Some(vec!["buf".to_owned(), "len".to_owned()])
                } else {
                    None
                };
                if let Some(keys) = flat_keys {
                    self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
                    return Ok(stmts);
                }
                let candidate_safe = !matches!(
                    desc.boundary_kind(),
                    mires_object::jir::types::BoundaryKind::StdHashMap
                        | mires_object::jir::types::BoundaryKind::StdHashSet
                        if self.nested_clone.map || !self.all_baseline_carriers()
                ) && match desc.candidate() {
                    RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum => {
                        true
                    }
                    RepresentationCandidate::Vec
                    | RepresentationCandidate::String
                    | RepresentationCandidate::Box => self.all_baseline_carriers(),
                    RepresentationCandidate::BTreeMap => {
                        !self.nested_clone.map && self.all_baseline_carriers()
                    }
                    RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
                    | RepresentationCandidate::RefCell
                    | RepresentationCandidate::RefCellRef
                    | RepresentationCandidate::RefCellRefMut
                    | RepresentationCandidate::Mutex
                    | RepresentationCandidate::MutexGuard
                    | RepresentationCandidate::RwLock
                    | RepresentationCandidate::RwLockReadGuard
                    | RepresentationCandidate::RwLockWriteGuard => {
                        !self.nested_clone.rc_cell && self.all_baseline_carriers()
                    }
                };
                if !candidate_safe || fields.is_empty() || fields.len() > 12 {
                    return Err((target, value));
                }
                let mut keys = Vec::with_capacity(fields.len());
                for (fi, field) in fields.iter().enumerate() {
                    let Some(k) = value::key_name(self.interns, field.key) else {
                        return Err((target, value));
                    };
                    if self.is_split_i64_field(peeled, fi as u32) {
                        let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&k);
                        keys.push(k_lo);
                        keys.push(k_hi);
                    } else {
                        if k == "__proto__" {
                            return Err((target, value));
                        }
                        keys.push(k);
                    }
                }
                if keys.len() > 12 {
                    return Err((target, value));
                }
                self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
                Ok(stmts)
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
            {
                let (keys, is_uniform_int_tag) = if let Some(payload_keys) =
                    value::uniform_int_tag_keys(table, self.interns, peeled)
                {
                    let mut keys = Vec::with_capacity(1 + payload_keys.len());
                    keys.push(value::TAG.to_owned());
                    keys.extend(payload_keys);
                    (keys, true)
                } else {
                    if matches!(
                        table.enum_repr(peeled),
                        Some(EnumRepr::IntTag { fieldless: false })
                    ) && desc.tag_key().is_none()
                        && variants.len() >= 2
                    {
                        return Err((target, value));
                    }
                    let mut keys: Vec<String> = vec![value::TAG.to_owned()];
                    for variant in variants {
                        for field in &variant.fields {
                            let Some(k) = value::key_name(self.interns, field.key) else {
                                return Err((target, value));
                            };
                            if k == "__proto__" {
                                return Err((target, value));
                            }
                            if !keys.contains(&k) {
                                keys.push(k);
                            }
                        }
                    }
                    if keys.len() <= 1 || keys.len() > 1 + value::UNIFORM_INT_TAG_MAX_KEYS {
                        return Err((target, value));
                    }
                    (keys, false)
                };
                if let Expr::Object(ref entries) = value {
                    let mut unique = std::collections::HashSet::with_capacity(entries.len());
                    let all_known = entries.iter().all(|(k, v)| {
                        (keys.contains(k) || (is_uniform_int_tag && matches!(v, Expr::Undefined)))
                            && unique.insert(k.as_str())
                    });
                    if all_known {
                        let Expr::Object(entries) = value else {
                            unreachable!()
                        };
                        let t = self.bind_temp_if_needed(target, &mut stmts);
                        let any_effect = entries
                            .iter()
                            .any(|(_, v)| super::super::ast_util::expr_has_side_effect(v));
                        let mut by_key = std::collections::HashMap::with_capacity(entries.len());
                        for (k, v) in entries {
                            if !keys.contains(&k) {
                                continue;
                            }
                            let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                            by_key.insert(k, val);
                        }
                        for k in keys {
                            let rhs = by_key.remove(&k).unwrap_or_else(|| {
                                if is_uniform_int_tag {
                                    value::uniform_int_tag_pad_expr(table, self.interns, peeled, &k)
                                } else {
                                    jsast::undefined()
                                }
                            });
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::member(t.clone(), k),
                                rhs,
                            ));
                        }
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for k in keys {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(t.clone(), k.clone()),
                        jsast::member(v.clone(), k),
                    ));
                }
                Ok(stmts)
            }
            TypeKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 8 => {
                let len = elems.len();
                if let Expr::Array(ref items) = value {
                    if items.len() == len && !items.iter().any(jsast::ArgOrElem::is_spread) {
                        let Expr::Array(items) = value else {
                            unreachable!()
                        };
                        let items = items
                            .into_iter()
                            .map(|item| item.into_value().expect("checked non-spread"))
                            .collect();
                        self.inline_overwrite_array_literal(target, items, &mut stmts);
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for i in 0..len {
                    let idx = jsast::num(i as f64);
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    ));
                }
                Ok(stmts)
            }
            _ => Err((target, value)),
        }
    }

    fn emit_overwrite_struct_keys(
        &mut self,
        target: Expr,
        value: Expr,
        keys: Vec<String>,
        stmts: &mut Vec<Stmt>,
    ) {
        if let Expr::Object(ref entries) = value {
            if object_matches_exact_keys(entries, &keys) {
                let Expr::Object(entries) = value else {
                    unreachable!()
                };
                let t = self.bind_temp_if_needed(target, stmts);
                let any_effect = entries
                    .iter()
                    .any(|(_, v)| super::super::ast_util::expr_has_side_effect(v));
                let mut evaluated = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    let val = self.bind_overwrite_field(v, any_effect, stmts);
                    evaluated.push((k, val));
                }
                for (k, v) in evaluated {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(t.clone(), k),
                        v,
                    ));
                }
                return;
            }
        }
        let t = self.bind_temp_if_needed(target, stmts);
        let v = self.bind_temp_if_needed(value, stmts);
        for k in keys {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(t.clone(), k.clone()),
                jsast::member(v.clone(), k),
            ));
        }
    }

    fn try_inline_overwrite_scalar_array(
        &mut self,
        element: TypeId,
        len: usize,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let mut stmts = Vec::new();
        if len <= 16 {
            if let Expr::Array(ref items) = value {
                if items.len() == len && !items.iter().any(jsast::ArgOrElem::is_spread) {
                    let Expr::Array(items) = value else {
                        unreachable!()
                    };
                    let items = items
                        .into_iter()
                        .map(|item| item.into_value().expect("checked non-spread"))
                        .collect();
                    self.inline_overwrite_array_literal(target, items, &mut stmts);
                    return Ok(stmts);
                }
            }
        }
        let Some((ta_ctor, _)) = super::super::rvalue::typed_array_ctor(self.table, element) else {
            return Err((target, value));
        };
        // Strip redundant `.slice()` from `*dst = *src` on `&mut [T; N]` / `&[T; N]`:
        // `TypedArray.prototype.set` is memmove-safe and non-overlapping in safe Rust.
        let target_bv = self.ptr_byte_view_of_expr(&target);
        let (stripped_slice, value) = if !target_bv.raw_byte_derefs() {
            match value {
                Expr::Call(callee, args) if args.is_empty() => match *callee {
                    Expr::Member(inner, ref method)
                        if method == "slice" && matches!(inner.as_ref(), Expr::Ident(_)) =>
                    {
                        (true, *inner)
                    }
                    other => (false, Expr::Call(Box::new(other), args)),
                },
                other => (false, other),
            }
        } else {
            (false, value)
        };
        if !stripped_slice && !target_bv.elide_scale_scalar() {
            return Err((target, value));
        }
        // Overwriting with a freshly allocated zero-initialized numeric `TypedArray` (`new TA(N)`):
        // fill `target` in place (`t.fill(0, 0, N)` / zero loop) instead of allocating a temporary
        // `new TA(N)` on every overwrite just to copy zeros and discard it.
        let is_zero_new_ta = matches!(
            &value,
            Expr::New(callee, args)
                if matches!(callee.as_ref(), Expr::Ident(ctor) if ctor == ta_ctor)
                    && matches!(
                        ta_ctor,
                        "Uint8Array"
                            | "Int8Array"
                            | "Uint16Array"
                            | "Int16Array"
                            | "Uint32Array"
                            | "Int32Array"
                            | "Float32Array"
                            | "Float64Array"
                    )
                    && matches!(
                        args.as_slice(),
                        [jsast::ArgOrElem::Value(Expr::Num(n))]
                            if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && (*n as usize) == len
                    )
        );
        if is_zero_new_ta {
            let t = self.bind_temp_if_needed(target, &mut stmts);
            let is_ta = jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![t.clone()],
            );
            let fast = vec![jsast::expr_stmt(jsast::method_call(
                t.clone(),
                "fill",
                vec![jsast::num(0), jsast::num(0), jsast::num(len as f64)],
            ))];
            let slow = if len <= 4 {
                (0..len)
                    .map(|i| {
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(t.clone(), jsast::num(i as f64)),
                            jsast::num(0),
                        )
                    })
                    .collect()
            } else {
                let (init_i, idx_name) = self.temp_var(jsast::num(0));
                let idx = jsast::id(idx_name.clone());
                vec![
                    init_i,
                    jsast::while_(
                        jsast::binary(BinOp::Lt, idx.clone(), jsast::num(len as f64)),
                        vec![
                            jsast::assign_stmt(jsast::AssignTarget::index(t, idx), jsast::num(0)),
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::ident(idx_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ]
            };
            stmts.push(jsast::if_else(is_ta, fast, slow));
            return Ok(stmts);
        }
        let t = self.bind_temp_if_needed(target, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        let is_ta = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![t.clone()],
        );
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            t.clone(),
            "set",
            vec![v.clone()],
        ))];
        let slow = if len <= 4 {
            (0..len)
                .map(|i| {
                    let idx = jsast::num(i as f64);
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    )
                })
                .collect()
        } else {
            let (init_i, idx_name) = self.temp_var(jsast::num(0));
            let idx = jsast::id(idx_name.clone());
            vec![
                init_i,
                jsast::while_(
                    jsast::binary(BinOp::Lt, idx.clone(), jsast::num(len as f64)),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(t, idx.clone()),
                            jsast::index(v, idx),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(idx_name),
                            jsast::num(1),
                        )),
                    ],
                ),
            ]
        };
        stmts.push(jsast::if_else(is_ta, fast, slow));
        Ok(stmts)
    }

    /// Evaluates `target` then all `items` left-to-right into atoms and writes `t[0..len]`
    /// directly without allocating a temporary JS array literal.
    fn inline_overwrite_array_literal(
        &mut self,
        target: Expr,
        items: Vec<Expr>,
        stmts: &mut Vec<Stmt>,
    ) {
        let t = self.bind_temp_if_needed(target, stmts);
        let any_effect = items
            .iter()
            .any(super::super::ast_util::expr_has_side_effect);
        let mut evaluated = Vec::with_capacity(items.len());
        for item in items {
            let val = self.bind_overwrite_field(item, any_effect, stmts);
            evaluated.push(val);
        }
        for (i, val) in evaluated.into_iter().enumerate() {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(t.clone(), jsast::num(i as f64)),
                val,
            ));
        }
    }

    /// Binds an overwrite field/element value into a temporary unless all sibling fields are
    /// side-effect-free and `expr` only performs pure local scalar ops (cannot alias `target`).
    fn bind_overwrite_field(
        &mut self,
        expr: Expr,
        any_effect: bool,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        if !any_effect && is_pure_local_scalar_expr(&expr) {
            expr
        } else {
            self.bind_atom(expr, stmts)
        }
    }

    fn emit_pod_flat_slice(
        &mut self,
        mut seq: Vec<Expr>,
        buf: Expr,
        off: Expr,
        length: u64,
        pf_elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Expr {
        let buf_expr = if matches!(&buf, Expr::Ident(_))
            && !super::super::ast_util::expr_has_side_effect(&off)
        {
            buf
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(jsast::AssignTarget::ident(name.clone()), buf));
            jsast::id(name)
        };
        let off_expr = if matches!(&off, Expr::Ident(_) | Expr::Num(_)) {
            off
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(jsast::AssignTarget::ident(name.clone()), off));
            jsast::id(name)
        };
        let end = add_const_offset(&off_expr, length);
        if dynamic_witness::enabled() {
            let cond = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ne, buf_expr.clone(), Expr::Null),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, off_expr.clone(), jsast::num(0.0)),
                    jsast::binary(
                        BinOp::Le,
                        end.clone(),
                        jsast::member(buf_expr.clone(), "length"),
                    ),
                ),
            );
            seq.push(dynamic_witness::js_shadow_abort_expr(
                WitnessPass::PodFlat,
                "PodFlat window slice bounds violated",
                cond,
            ));
        }
        let sliced = jsast::method_call(buf_expr.clone(), "slice", vec![off_expr, end]);
        let is_ta = is_typed_array_of(&buf_expr, pf_elem.ta_ctor());
        let wrapped = jsast::new(jsast::id(pf_elem.ta_ctor()), vec![sliced.clone()]);
        sequenced_vec(seq, jsast::cond(is_ta, sliced, wrapped))
    }

    pub(in super::super) fn emit_pod_flat_deref_write(
        &mut self,
        pointer: Expr,
        value: Expr,
        length: u64,
        pf_elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        let p = self.bind_temp_if_needed(pointer, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        let buf = ptr::slot_buf(p.clone());
        let off = ptr::slot_off(p.clone());
        let end = add_const_offset(&off, length);
        let guard = pod_flat_window_ta_guard(&p, &buf, &off, &end, pf_elem.ta_ctor(), Some(&v));
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            buf,
            "set",
            vec![v.clone(), off],
        ))];
        let slow = vec![jsast::expr_stmt(
            RawPtrExpr::from_expr(p)
                .into_window_unchecked()
                .write_array(v, false, false),
        )];
        stmts.push(jsast::if_else(guard, fast, slow));
        stmts
    }

    /// Inlines `__rt.read_array(pointer, N)` without a runtime helper call:
    /// - For owned struct/tuple/enum `[E; N]` field slots (`{ $b: obj, $o: key, $f: 1 }`), `$w` is
    ///   always `undefined` and `obj[key]` is already the owned array (`shim.js::read_array`
    ///   unconditionally returns `obj[key]`): expand small scalar arrays (`1 <= N <= 16`) to
    ///   `[arr[0], ..., arr[N-1]]` so `mires_jsast::sroa` strips downstream `.slice()` copies and
    ///   scalarizes element reads, and return `obj[key]` directly for larger/indirect arrays.
    /// - For small scalar window slots (`1 <= N <= 8`, covering `u16`/`u32`/`u64`/`f64::from_{le,be}_bytes`)
    ///   when neither lazy byte views (`_bv`) nor raw-alloc split blocks (`_split_of`) can be
    ///   active, return `[B[O], B[O + 1], ...]` directly for zero-allocation SROA scalarization.
    pub(in super::super) fn try_inline_read_array(
        &mut self,
        element: TypeId,
        length: u64,
        pod_flat: Option<crate::plan::pod_flat::PodFlatElem>,
        pointer: &Expr,
    ) -> Option<Expr> {
        if !self.opts.is_optimized() || self.table.is_zst(element) {
            return None;
        }
        if let Some((prefix, arr)) = match_owned_field_array_expr(pointer) {
            if pod_flat.is_some() {
                return Some(sequenced_vec(prefix.to_vec(), arr));
            }
            if (1..=16).contains(&length) && !self.table.is_indirect(element) {
                if length == 1 {
                    let lit = jsast::array(vec![jsast::index(arr, jsast::num(0.0))]);
                    return Some(sequenced_vec(prefix.to_vec(), lit));
                }
                if length <= 4 && is_cheap_pure_slot_expr(&arr) {
                    let items = (0..length)
                        .map(|i| jsast::index(arr.clone(), jsast::num(i as f64)))
                        .collect();
                    return Some(sequenced_vec(prefix.to_vec(), jsast::array(items)));
                }
                let mut seq = prefix.to_vec();
                let name = self.alloc_temp();
                seq.push(jsast::assign(jsast::AssignTarget::ident(name.clone()), arr));
                let arr_id = jsast::id(name);
                let items = (0..length)
                    .map(|i| jsast::index(arr_id.clone(), jsast::num(i as f64)))
                    .collect();
                seq.push(jsast::array(items));
                return Some(jsast::seq(seq));
            }
            return Some(sequenced_vec(prefix.to_vec(), arr));
        }
        let ptr_summary = self.ptr_summary_of_expr(pointer);
        let needs_raw_array_guard = ptr_summary.byte_view.raw_byte_derefs()
            || (self.heap().isolated_raw_alloc_needs_byte_slice_ref()
                && ptr_summary.may_be_raw_alloc);
        if let Some(pf_elem) = pod_flat {
            if needs_raw_array_guard || length == 0 {
                return None;
            }
            if let Expr::Ident(name) = pointer {
                if self.is_proven_window_slot_ident(name, element) {
                    return Some(self.emit_pod_flat_slice(
                        Vec::new(),
                        ptr::slot_buf(pointer.clone()),
                        ptr::slot_off(pointer.clone()),
                        length,
                        pf_elem,
                    ));
                }
            }
            let (prefix, buf, off) = match_window_slot_parts(pointer)?;
            return Some(self.emit_pod_flat_slice(
                prefix.to_vec(),
                buf.clone(),
                off.clone(),
                length,
                pf_elem,
            ));
        }
        if needs_raw_array_guard || !(1..=8).contains(&length) || self.table.is_indirect(element) {
            return None;
        }
        if let Expr::Ident(name) = pointer {
            if self.is_proven_window_slot_ident(name, element) {
                let buf = ptr::slot_buf(pointer.clone());
                let off = ptr::slot_off(pointer.clone());
                let items = (0..length)
                    .map(|i| jsast::index(buf.clone(), add_const_offset(&off, i)))
                    .collect();
                return Some(jsast::array(items));
            }
        }
        let (prefix, buf, off) = match_window_slot_parts(pointer)?;
        if length == 1 {
            let arr = jsast::array(vec![jsast::index(buf.clone(), off.clone())]);
            return Some(if prefix.is_empty() {
                arr
            } else {
                let mut seq = prefix.to_vec();
                seq.push(arr);
                jsast::seq(seq)
            });
        }
        if is_cheap_pure_slot_expr(buf) && is_cheap_pure_slot_expr(off) {
            let items = (0..length)
                .map(|i| jsast::index(buf.clone(), add_const_offset(off, i)))
                .collect();
            let arr = jsast::array(items);
            return Some(if prefix.is_empty() {
                arr
            } else {
                let mut seq = prefix.to_vec();
                seq.push(arr);
                jsast::seq(seq)
            });
        }
        let mut seq = prefix.to_vec();
        let buf_expr = if matches!(buf, Expr::Ident(_))
            && !super::super::ast_util::expr_has_side_effect(off)
        {
            buf.clone()
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                buf.clone(),
            ));
            jsast::id(name)
        };
        let off_expr = if matches!(off, Expr::Ident(_) | Expr::Num(_)) {
            off.clone()
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                off.clone(),
            ));
            jsast::id(name)
        };
        let items = (0..length)
            .map(|i| jsast::index(buf_expr.clone(), add_const_offset(&off_expr, i)))
            .collect();
        seq.push(jsast::array(items));
        Some(if seq.len() == 1 {
            seq.pop().expect("non-empty sequence")
        } else {
            jsast::seq(seq)
        })
    }

    /// Whether `ident` is a unique SSA local whose defining op is a `PtrToPtr` cast from
    /// `*const/mut E` (or `*const/mut [E]`) to `*const/mut [E; N]` (`N >= 2`), which
    /// `cast_pointer_to_array` always lowers to `{ $b, $o, $w: N }`.
    fn is_proven_window_slot_ident(&self, ident: &str, expected_elem: TypeId) -> bool {
        let mut found: Option<mires_jir_ssa::repr::ValueId> = None;
        for (&val, name) in &self.plan.names {
            if name == ident {
                if found.is_some() {
                    return false;
                }
                found = Some(val);
            }
        }
        let Some(val) = found else {
            return false;
        };
        if self.plan.cell_names.values().any(|n| n == ident)
            || self.plan.copy_temps.iter().any(|n| n == ident)
        {
            return false;
        }
        let Some((blk, idx)) = self.defs.get(val).and_then(|d| *d) else {
            return false;
        };
        let Some(op) = self
            .func
            .blocks
            .get(mires_jir_ssa::repr::RBlockId(blk))
            .and_then(|b| b.op(idx as usize))
        else {
            return false;
        };
        let mires_jir_ssa::repr::OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::PtrToPtr,
            v,
            from,
            to,
        } = &op.kind
        else {
            return false;
        };
        if self.byte_view(*v).is_some() {
            return false;
        }
        let table = self.table;
        let (Some(from_pointee), Some(to_pointee)) = (table.pointee(*from), table.pointee(*to))
        else {
            return false;
        };
        if value::is_str(table, from_pointee) || value::is_str(table, to_pointee) {
            return false;
        }
        let from_peeled = table.peeled(from_pointee);
        let to_peeled = table.peeled(to_pointee);
        if from_peeled == to_peeled
            || table.is_zst(from_peeled)
            || table.is_zst(to_peeled)
            || table.unsized_tail(from_peeled).is_some()
            || table.unsized_tail(to_peeled).is_some()
        {
            return false;
        }
        let src_elem = match value::kind(table, from_peeled) {
            Some(TypeKind::Slice(el)) => {
                let el_peeled = table.peeled(*el);
                if value::is_str(table, *el)
                    || table.is_zst(el_peeled)
                    || table.unsized_tail(el_peeled).is_some()
                {
                    return false;
                }
                el_peeled
            }
            _ => from_peeled,
        };
        let Some((element, length)) = self.flat_array_shape(to_peeled) else {
            return false;
        };
        length >= 2
            && table.peeled(element) == src_elem
            && src_elem == table.peeled(expected_elem)
            && size_of(table, src_elem).is_some()
            && size_of(table, to_peeled).is_some()
    }

    /// Typed scalar deref read entry point for `place.rs::read_place` (`SlotAccess::DirectScalar`):
    /// dispatches `World2Linear` and `needs_w2_guard` pointers directly to `_w2_*` views with exact
    /// `pointee: TypeId` even when `pointer` is a fused non-identifier expression.
    pub(in super::super) fn slot_element_read_scalar_typed(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
    ) -> Expr {
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, &pointer);
        if ptr_summary.world.is_world2_linear() || ptr_summary.world.needs_w2_guard() {
            if let Some(inlined) = self.try_emit_world2_scalar_read_val(
                pointee,
                &pointer,
                ptr_val,
                ptr_summary.world.is_world2_linear(),
            ) {
                return inlined;
            }
        }
        self.slot_element_read_scalar(pointer)
    }

    /// Entry point for single-access scalar deref reads (`place.rs::read_place` / `deref_read`):
    /// lowers `World2Linear` identifier pointers directly to `_w2_*` views and inline
    /// `__rt.unscale_scalar(src, size, mk, "u16"|"i16"|"u32"|"i32"|"u64"|"i64"[, tfp])`
    /// reads to guarded bitwise LE loads on flat byte buffers before falling back to
    /// [`slot_element_unwrapped`].
    pub(in super::super) fn slot_element_read_scalar(&mut self, pointer: Expr) -> Expr {
        if let Expr::Ident(ref name) = pointer {
            if let Some(val) = self.unique_ssa_ident_value(name) {
                let ptr_summary = self.ptr_summary_of_val(Some(val));
                if ptr_summary.world.is_world2_linear() || ptr_summary.world.needs_w2_guard() {
                    if let Some(pointee) = self
                        .ty_of(val)
                        .ok()
                        .and_then(|t| value::pointee_of(self.table, t))
                    {
                        if let Some(inlined) = self.try_emit_world2_scalar_read_val(
                            pointee,
                            &pointer,
                            Some(val),
                            ptr_summary.world.is_world2_linear(),
                        ) {
                            return inlined;
                        }
                    }
                }
            }
        }
        if self.opts.is_optimized() {
            if let Some(inlined) = self.try_inline_unscale_scalar_read_from_ast(&pointer) {
                return inlined;
            }
        }
        slot_element_read(self, pointer)
    }

    /// Reads one `u16` code unit from a read-only `*const u16` / `&u16` slot under `Utf16StrPlan`,
    /// where `p.$b` may be either a bare JS `string` (from `&[u16]` / `slice::Iter<u16>`) or a
    /// JS Array / `Uint16Array` (from a stack local cell or fixed `[u16; N]`).
    pub(in super::super) fn emit_read_u16_slot(&mut self, pointer: Expr) -> Expr {
        let (p_setup, p) = self.reread(pointer, &[ptr::BUF, ptr::OFF]);
        let (b_setup, b) = self.reread(ptr::slot_buf(p.clone()), &[]);
        let off = ptr::slot_off(p);
        let is_str = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, b.clone()),
            jsast::string("string"),
        );
        let read = jsast::cond(
            is_str,
            jsast::method_call(b.clone(), "charCodeAt", vec![off.clone()]),
            jsast::index(b, off),
        );
        let mut seq = Vec::new();
        if let Some(s) = p_setup {
            seq.push(s);
        }
        if let Some(s) = b_setup {
            seq.push(s);
        }
        sequenced_vec(seq, read)
    }

    /// Rewrites a syntactic `__rt.unscale_scalar(src, size, mk, kind[, tfp])` read using the
    /// scalar kind tag in `args[3]` (`"u16"`, `"i16"`, `"u32"`, `"i32"`, `"u64"`, `"i64"`).
    pub(super) fn try_inline_unscale_scalar_read_from_ast(
        &mut self,
        pointer: &Expr,
    ) -> Option<Expr> {
        let Expr::Call(callee, args) = pointer else {
            return None;
        };
        if match_shim_member(callee) != Some(ShimHelper::UnscaleScalar)
            || !(4..=5).contains(&args.len())
        {
            return None;
        }
        let Some(Expr::Str(kind)) = args[3].as_value() else {
            return None;
        };
        let (signed, bits) = match kind.as_str() {
            "u16" => (false, 16u32),
            "i16" => (true, 16u32),
            "u32" => (false, 32u32),
            "i32" => (true, 32u32),
            "u64" => (false, 64u32),
            "i64" => (true, 64u32),
            _ => return None,
        };
        let width = u64::from(bits / 8);
        if args[1].as_value() != Some(&jsast::num(width as f64)) {
            return None;
        }
        self.emit_inline_unscale_scalar_read(args, signed, bits, width)
    }

    /// Rewrites a single-access deref read of `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// on `u16|i16|u32|i32|u64|i64` to an inline bitwise LE load on flat byte buffers, falling
    /// back to `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
    fn try_inline_unscale_scalar_read(&mut self, pointee: TypeId, pointer: &Expr) -> Option<Expr> {
        let (signed, bits) = scalar_int_le_spec(self.table, pointee)?;
        let width = u64::from(bits / 8);
        let Expr::Call(callee, args) = pointer else {
            return None;
        };
        if match_shim_member(callee) != Some(ShimHelper::UnscaleScalar)
            || !(4..=5).contains(&args.len())
        {
            return None;
        }
        if args[1].as_value() != Some(&jsast::num(width as f64)) {
            return None;
        }
        self.emit_inline_unscale_scalar_read(args, signed, bits, width)
    }

    fn emit_inline_unscale_scalar_read(
        &mut self,
        args: &[jsast::ArgOrElem],
        signed: bool,
        bits: u32,
        width: u64,
    ) -> Option<Expr> {
        let mut fb_args = args
            .iter()
            .map(|arg| arg.as_value().cloned())
            .collect::<Option<Vec<Expr>>>()?;
        let src_expr = fb_args[0].clone();
        let mut seq = Vec::new();
        let p = if matches!(src_expr, Expr::Ident(_)) {
            src_expr
        } else {
            let (bind_p, id_p) = self.temp(src_expr);
            if let Stmt::ExprStmt(e) = bind_p {
                seq.push(e);
            }
            id_p
        };
        fb_args[0] = p.clone();
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard = flat_byte_buf_guard(self, &p, &buf_var, &off_var, width, true);
        let fast = match bits {
            16 | 32 => le_byte_load_32(&buf_id, &off_id, 0, bits, signed, true, false),
            64 => {
                let (lo, hi) = le_byte_load_64_pair(&buf_id, &off_id, true);
                super::super::i64_pair::pack_bigint(signed, lo, hi)
            }
            _ => return None,
        };
        let slow = SlotExpr::from_expr(shim_call(ShimHelper::UnscaleScalar, fb_args)).read(self);
        Some(sequenced_vec(seq, jsast::cond(guard, fast, slow)))
    }

    /// Rewrites a single-access deref write through `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// on `u16|i16|u32|i32|u64|i64` to inline bitwise LE byte stores on flat byte buffers, falling
    /// back to `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
    pub(in super::super) fn try_inline_unscale_scalar_write(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        let ptr_world = self.ptr_world_of_expr(pointer);
        if ptr_world.is_world2_linear() || ptr_world.needs_w2_guard() {
            if let Some(stmts) = self.try_emit_world2_scalar_write_val(
                pointee,
                pointer,
                None,
                value,
                ptr_world.is_world2_linear(),
            ) {
                return Some(stmts);
            }
        }
        let (_signed, bits) = scalar_int_le_spec(self.table, pointee)?;
        let width = u64::from(bits / 8);
        let Expr::Call(callee, args) = pointer else {
            return None;
        };
        if match_shim_member(callee) != Some(ShimHelper::UnscaleScalar)
            || !(4..=5).contains(&args.len())
        {
            return None;
        }
        if args[1].as_value() != Some(&jsast::num(width as f64)) {
            return None;
        }
        let mut fb_args = args
            .iter()
            .map(|arg| arg.as_value().cloned())
            .collect::<Option<Vec<Expr>>>()?;
        let mut stmts = Vec::new();
        let src_expr = fb_args[0].clone();
        let p = if matches!(src_expr, Expr::Ident(_)) {
            src_expr
        } else {
            let (bp, id_p) = self.temp(src_expr);
            stmts.push(bp);
            id_p
        };
        let v = if matches!(value, Expr::Ident(_) | Expr::Num(_)) {
            value.clone()
        } else {
            let (bv, id_v) = self.temp(value.clone());
            stmts.push(bv);
            id_v
        };
        fb_args[0] = p.clone();
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        // `try_inline_unscale_scalar_write` operates on lowered AST without the source pointer's
        // `u8` vs `i8` JIR type, so only fast-path `Uint8Array` (unsigned 0..255); `intrinsics.rs`
        // handles both `Uint8Array`, `Int8Array`, and plain JS `Array` with exact `from_signed`.
        let guard = flat_u8_ta_guard(self, &p, &buf_var, &off_var, width);
        let fast = if bits == 64 {
            let (lo_e, hi_e) = super::super::i64_pair::unpack_bigint_exprs(v.clone());
            let (bl, lo_id) = self.temp(lo_e);
            let (bh, hi_id) = self.temp(hi_e);
            let mut body = vec![bl, bh];
            body.extend(le_byte_store_stmts(
                &buf_id,
                &off_id,
                &lo_id,
                Some(&hi_id),
                8,
                false,
            ));
            body
        } else {
            le_byte_store_stmts(&buf_id, &off_id, &v, None, width, false)
        };
        let (mut slow, target) =
            SlotExpr::from_expr(shim_call(ShimHelper::UnscaleScalar, fb_args)).element_target(self);
        slow.push(jsast::assign_stmt(target, v));
        stmts.push(jsast::if_else(guard, fast, slow));
        Some(stmts)
    }
}

/// Extracts `(prefix, array_expr)` from an owned struct/tuple/enum `[E; N]` field slot
/// `{ $b: obj, $o: "prop"|num, $f: 1 }`.
fn match_owned_field_array_expr(expr: &Expr) -> Option<(&[Expr], Expr)> {
    let (prefix, tail) = peel_seq_ref(expr);
    let slot = parse_slot_literal(tail)?;
    let SlotLiteralKind::OwnedField { flag } = slot.kind else {
        return None;
    };
    if !is_one_num(flag) || is_non_object_literal(slot.buf) {
        return None;
    }
    let arr = match slot.off {
        Expr::Str(name) => prop_access(slot.buf.clone(), name),
        Expr::Num(_) => jsast::index(slot.buf.clone(), slot.off.clone()),
        _ => return None,
    };
    Some((prefix, arr))
}

/// True iff `entries` has the exact set of unique keys listed in `keys`.
fn object_matches_exact_keys(entries: &[(String, Expr)], keys: &[String]) -> bool {
    if entries.len() != keys.len() {
        return false;
    }
    let mut unique = std::collections::HashSet::with_capacity(entries.len());
    entries
        .iter()
        .all(|(k, _)| keys.contains(k) && unique.insert(k.as_str()))
}

/// Extracts `(prefix_stmts, buf, off)` from a window slot literal `{ $b, $o, $w: N }`
/// (or a comma sequence ending in one) with a statically non-`undefined` numeric `$w`.
fn match_window_slot_parts(expr: &Expr) -> Option<(&[Expr], &Expr, &Expr)> {
    let (prefix, tail) = peel_seq_ref(expr);
    let slot = parse_slot_literal(tail)?;
    let SlotLiteralKind::Window { width } = slot.kind else {
        return None;
    };
    matches!(width, Expr::Num(_)).then_some((prefix, slot.buf, slot.off))
}

/// Whether `expr` is a cheap, side-effect-free slot buffer/offset expression (`x`, `1`, `c.$b`,
/// `c.$o + 1`) safe to re-read up to 4 times without introducing a comma-sequence temp.
fn is_cheap_pure_slot_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) => true,
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(_)),
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_cheap_pure_slot_expr(l) && is_cheap_pure_slot_expr(r)
        }
        _ => false,
    }
}

/// Whether `expr` only reads local/scalar bindings and performs pure scalar ops (no property
/// loads, array indexing, calls, or mutations), so writing fields on `target` cannot change it.
fn is_pure_local_scalar_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::BigInt(_) => true,
        Expr::Unary(jsast::UnOp::Not | jsast::UnOp::BitNot | jsast::UnOp::Neg, inner) => {
            is_pure_local_scalar_expr(inner)
        }
        Expr::Binary(
            BinOp::BitOr
            | BinOp::UShr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge,
            lhs,
            rhs,
        ) => is_pure_local_scalar_expr(lhs) && is_pure_local_scalar_expr(rhs),
        _ => false,
    }
}

/// Simplifies `off + i` for a constant element stride `i`, folding `k + i` and `(base + k) + i`.
fn add_const_offset(off: &Expr, i: u64) -> Expr {
    const SAFE_OFFSET_LIMIT: f64 = 4_503_599_627_370_495.0;
    if i == 0 {
        return off.clone();
    }
    if let Expr::Num(base) = off {
        if base.is_finite() && base.fract() == 0.0 && base.abs() <= SAFE_OFFSET_LIMIT {
            return jsast::num(base + i as f64);
        }
    }
    if let Expr::Binary(BinOp::Add, base, rhs) = off {
        if let Expr::Num(k) = rhs.as_ref() {
            if k.is_finite() && k.fract() == 0.0 && k.abs() <= SAFE_OFFSET_LIMIT {
                return jsast::binary(BinOp::Add, (**base).clone(), jsast::num(k + i as f64));
            }
        }
    }
    jsast::binary(BinOp::Add, off.clone(), jsast::num(i as f64))
}

/// Returns `(signed, bits)` when `ty` (peeled) is a 16-, 32-, or 64-bit integer scalar eligible
/// for little-endian bitwise load/store lowering.
pub(in super::super) fn scalar_int_le_spec(table: &TypeTable, ty: TypeId) -> Option<(bool, u32)> {
    let peeled = table.peeled(ty);
    if table.is_indirect(peeled) {
        return None;
    }
    match value::kind(table, peeled) {
        Some(TypeKind::Integer {
            signed,
            width: width @ (IntWidth::W16 | IntWidth::W32 | IntWidth::W64),
        }) => Some((*signed, width.bits())),
        _ => None,
    }
}

/// `off + k`, constant-folding numeric literals and eliding `+ 0`.
pub(in super::super) fn offset_plus(off: &Expr, k: u64) -> Expr {
    if k == 0 {
        return off.clone();
    }
    if let Expr::Num(n) = off {
        return jsast::num(*n + k as f64);
    }
    jsast::binary(BinOp::Add, off.clone(), jsast::num(k as f64))
}

/// Inline little-endian bitwise load of a 16-bit or 32-bit integer from `buf[off + base_k ..]`.
pub(in super::super) fn le_byte_load_32(
    buf: &Expr,
    off: &Expr,
    base_k: u64,
    bits: u32,
    signed: bool,
    mask_bytes: bool,
    int32_only: bool,
) -> Expr {
    let byte_at = |k: u64, mask: bool| {
        let idx = jsast::index(buf.clone(), offset_plus(off, base_k + k));
        if mask {
            jsast::binary(BinOp::BitAnd, idx, jsast::num(255))
        } else {
            idx
        }
    };
    match bits {
        16 => {
            let b0 = byte_at(0, mask_bytes);
            let b1 = byte_at(1, mask_bytes && !signed);
            let raw = jsast::binary(
                BinOp::BitOr,
                b0,
                jsast::binary(BinOp::Shl, b1, jsast::num(8)),
            );
            if signed {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                    jsast::num(16),
                )
            } else {
                raw
            }
        }
        32 => {
            let b0 = byte_at(0, mask_bytes);
            let b1 = byte_at(1, mask_bytes);
            let b2 = byte_at(2, mask_bytes);
            let b3 = byte_at(3, false);
            let lo16 = jsast::binary(
                BinOp::BitOr,
                b0,
                jsast::binary(BinOp::Shl, b1, jsast::num(8)),
            );
            let lo24 = jsast::binary(
                BinOp::BitOr,
                lo16,
                jsast::binary(BinOp::Shl, b2, jsast::num(16)),
            );
            let raw = jsast::binary(
                BinOp::BitOr,
                lo24,
                jsast::binary(BinOp::Shl, b3, jsast::num(24)),
            );
            if signed || int32_only {
                raw
            } else {
                jsast::u32_wrap(raw)
            }
        }
        _ => unreachable!("le_byte_load_32 only accepts 16 or 32 bits, got {bits}"),
    }
}

/// Inline little-endian bitwise load of a 64-bit integer as signed-`Int32` `(lo, hi)` pair.
pub(in super::super) fn le_byte_load_64_pair(
    buf: &Expr,
    off: &Expr,
    mask_bytes: bool,
) -> (Expr, Expr) {
    (
        le_byte_load_32(buf, off, 0, 32, true, mask_bytes, true),
        le_byte_load_32(buf, off, 4, 32, true, mask_bytes, true),
    )
}

/// Inline little-endian bitwise store of `copy_count` (`1..=8`) low bytes from `(lo, hi)` into
/// `buf[off .. off + copy_count]`.
pub(in super::super) fn le_byte_store_stmts(
    buf: &Expr,
    off: &Expr,
    lo: &Expr,
    hi: Option<&Expr>,
    copy_count: u64,
    dst_signed_byte: bool,
) -> Vec<Stmt> {
    let mut stmts = Vec::with_capacity(copy_count as usize);
    for k in 0..copy_count {
        let word = if k < 4 {
            lo
        } else {
            hi.expect("hi lane required for copy_count > 4")
        };
        let shift = (k % 4) * 8;
        let val = if dst_signed_byte {
            if shift == 24 {
                jsast::binary(BinOp::Shr, word.clone(), jsast::num(24))
            } else {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, word.clone(), jsast::num((24 - shift) as f64)),
                    jsast::num(24),
                )
            }
        } else if shift == 0 {
            jsast::binary(BinOp::BitAnd, word.clone(), jsast::num(255))
        } else if shift == 24 {
            jsast::binary(BinOp::UShr, word.clone(), jsast::num(24))
        } else {
            jsast::binary(
                BinOp::BitAnd,
                jsast::binary(BinOp::UShr, word.clone(), jsast::num(shift as f64)),
                jsast::num(255),
            )
        };
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(buf.clone(), offset_plus(off, k)),
            val,
        ));
    }
    stmts
}

/// `ArrayBuffer.isView(buf) && buf.constructor === <ctor>` (immune to Proxies, null, primitives,
/// and forged plain objects with a `.constructor` property).
pub(super) fn is_typed_array_of(buf: &Expr, ctor: &str) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![buf.clone()],
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(buf.clone(), "constructor"),
            jsast::id(ctor),
        ),
    )
}

fn pod_flat_window_ta_guard(
    p: &Expr,
    buf: &Expr,
    off: &Expr,
    end: &Expr,
    ta_ctor: &str,
    write_val: Option<&Expr>,
) -> Expr {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let mut guard = and(
        jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, p.clone()),
            jsast::string("object"),
        ),
    );
    guard = and(
        guard,
        jsast::binary(
            BinOp::StrictNe,
            ptr::slot_window(p.clone()),
            jsast::undefined(),
        ),
    );
    if write_val.is_some() {
        guard = and(
            guard,
            jsast::binary(BinOp::StrictNe, ptr::slot_window(p.clone()), jsast::num(0)),
        );
    }
    guard = and(guard, is_typed_array_of(buf, ta_ctor));
    guard = and(
        guard,
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, off.clone()),
            jsast::string("number"),
        ),
    );
    guard = and(guard, jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)));
    guard = and(
        guard,
        jsast::binary(BinOp::Le, end.clone(), jsast::member(buf.clone(), "length")),
    );
    if let Some(v) = write_val {
        guard = and(
            guard,
            jsast::binary(BinOp::StrictNe, v.clone(), jsast::undefined()),
        );
    }
    guard
}

/// Short-circuiting runtime guard proving `ptr_id` names a flat, non-Proxy, non-freed,
/// non-retyped, non-fresh byte buffer (`Uint8Array`, `Int8Array` when `allow_i8`, or plain JS
/// `Array`) with `width` in-bounds bytes starting at `off_id`. Binds `buf_id = ptr_id.$b` and
/// `off_id = ptr_id.$o` inside the `&&` chain so the fast path reuses them with zero extra reads.
pub(in super::super) fn flat_byte_buf_guard(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
    allow_i8: bool,
) -> Expr {
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let is_obj = and(
        jsast::binary(BinOp::StrictNe, ptr_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr_id.clone()),
            jsast::string("object"),
        ),
    );
    let no_tags = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_scale(ptr_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
        ),
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::PrefixView),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
        ),
    );
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    let is_u8_ta = is_typed_array_of(&buf_id, "Uint8Array");
    let is_plain_arr = and(
        jsast::call(
            jsast::member(jsast::id("Array"), "isArray"),
            vec![buf_id.clone()],
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf_id.clone(), rt_prop("_view_sym")),
            jsast::undefined(),
        ),
    );
    let buf_kind = if allow_i8 {
        let is_byte_ta = and(
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![buf_id.clone()],
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf_id.clone(), "constructor"),
                    jsast::id("Uint8Array"),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf_id.clone(), "constructor"),
                    jsast::id("Int8Array"),
                ),
            ),
        );
        jsast::binary(BinOp::Or, is_byte_ta, is_plain_arr)
    } else {
        jsast::binary(BinOp::Or, is_u8_ta, is_plain_arr)
    };
    let bind_and_check_buf = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(buf_var),
            ptr::slot_buf(ptr_id.clone()),
        ),
        buf_kind,
    ]);
    let off_bounds = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off_id.clone()),
                jsast::string("number"),
            ),
            jsast::binary(BinOp::Ge, off_id.clone(), jsast::num(0)),
        ),
        jsast::binary(
            BinOp::Le,
            offset_plus(&off_id, width),
            jsast::member(buf_id.clone(), "length"),
        ),
    );
    let bind_and_check_off = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(off_var),
            ptr::slot_off(ptr_id.clone()),
        ),
        off_bounds,
    ]);
    let mut guard = and(
        and(and(is_obj, no_tags), bind_and_check_buf),
        bind_and_check_off,
    );
    if cx.ptr_may_be_raw_alloc_of_expr(ptr_id) {
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_var = cx.alloc_temp();
        let blk_id = jsast::id(blk_var.clone());
        let blk_ok = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf_id]),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, blk_id.clone(), jsast::undefined()),
                and(
                    and(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk_id.clone(), "es"),
                            jsast::num(1),
                        ),
                        jsast::unary(UnOp::Not, jsast::member(blk_id.clone(), "fresh")),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(blk_id, "regions"),
                        jsast::undefined(),
                    ),
                ),
            ),
        ]);
        guard = and(and(guard, not_freed_or_retyped), blk_ok);
    }
    guard
}

/// Narrower variant of [`flat_byte_buf_guard`] accepting `Uint8Array` (unsigned 0..255) and, when
/// raw allocations may reach `ptr_id`, non-fresh unsigned 1-byte raw heap `Array`s (`es === 1 &&
/// !fresh && sk !== "i8" && regions === undefined`) so raw byte-slab scalar writes inline directly
/// without allocating `_scalar_view` Proxies.
fn flat_u8_ta_guard(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
) -> Expr {
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    let may_raw_alloc = cx.ptr_may_be_raw_alloc_of_expr(ptr_id);
    let is_obj = and(
        jsast::binary(BinOp::StrictNe, ptr_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr_id.clone()),
            jsast::string("object"),
        ),
    );
    let no_tags = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_scale(ptr_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
        ),
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::PrefixView),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
        ),
    );
    let is_u8_ta = is_typed_array_of(&buf_id, "Uint8Array");
    let buf_kind = if may_raw_alloc {
        let is_plain_arr = and(
            jsast::call(
                jsast::member(jsast::id("Array"), "isArray"),
                vec![buf_id.clone()],
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::index(buf_id.clone(), rt_prop("_view_sym")),
                jsast::undefined(),
            ),
        );
        jsast::binary(BinOp::Or, is_u8_ta.clone(), is_plain_arr)
    } else {
        is_u8_ta.clone()
    };
    let bind_and_check_buf = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(buf_var),
            ptr::slot_buf(ptr_id.clone()),
        ),
        buf_kind,
    ]);
    let off_bounds = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off_id.clone()),
                jsast::string("number"),
            ),
            jsast::binary(BinOp::Ge, off_id.clone(), jsast::num(0)),
        ),
        jsast::binary(
            BinOp::Le,
            offset_plus(&off_id, width),
            jsast::member(buf_id.clone(), "length"),
        ),
    );
    let bind_and_check_off = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(off_var),
            ptr::slot_off(ptr_id.clone()),
        ),
        off_bounds,
    ]);
    let mut guard = and(
        and(and(is_obj, no_tags), bind_and_check_buf),
        bind_and_check_off,
    );
    if may_raw_alloc {
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_var = cx.alloc_temp();
        let blk_id = jsast::id(blk_var.clone());
        let blk_ok = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf_id]),
            ),
            jsast::cond(
                jsast::binary(BinOp::StrictEq, blk_id.clone(), jsast::undefined()),
                is_u8_ta,
                and(
                    and(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk_id.clone(), "es"),
                            jsast::num(1),
                        ),
                        jsast::unary(UnOp::Not, jsast::member(blk_id.clone(), "fresh")),
                    ),
                    and(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(blk_id.clone(), "sk"),
                            jsast::string("i8"),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(blk_id, "regions"),
                            jsast::undefined(),
                        ),
                    ),
                ),
            ),
        ]);
        guard = and(and(guard, not_freed_or_retyped), blk_ok);
    }
    guard
}
