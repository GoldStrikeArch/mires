//! Pointer dereference read/write, slot-struct/array inline overwrite fast paths, and
//! little-endian bitwise byte load/store lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, PtrProp, BUF, OFF};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, FloatWidth, IntWidth, RepresentationCandidate, TypeId, TypeKind,
    TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{expr_mentions_ident, is_one_num, is_zero_num};
use super::super::value::{self, is_slot_pointee, size_of};
use super::super::{match_shim_member, shim_call, JsCx, Res};
use super::cast::type_fp;
use super::use_index::PtrUseSite;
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
            if ptr_summary.world.is_world2_linear() {
                if let Some(inlined) =
                    self.try_emit_world2_scalar_read_val(pointee, pointer.as_expr(), ptr_val, true)
                {
                    return inlined;
                }
            }
            if self.opts.is_optimized() {
                if let Some(inlined) = self.try_inline_unscale_scalar_read_with_w2(
                    pointee,
                    pointer.as_expr(),
                    ptr_val,
                    ptr_summary.world.needs_w2_guard(),
                ) {
                    return inlined;
                }
            }
            if ptr_summary.world.needs_w2_guard() {
                if let Some(inlined) =
                    self.try_emit_world2_scalar_read_val(pointee, pointer.as_expr(), ptr_val, false)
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
                let pair = super::super::i64_pair::I64PairExpr::new(
                    super::super::i64_pair::Int32Expr::int32_array_elem(
                        w2_view(ShimHelper::W2I32),
                        idx_id.clone(),
                    ),
                    super::super::i64_pair::Int32Expr::int32_array_elem(
                        w2_view(ShimHelper::W2I32),
                        jsast::binary(BinOp::Add, idx_id, jsast::num(1)),
                    ),
                );
                let fast = sequenced_vec(
                    vec![jsast::assign(
                        jsast::AssignTarget::ident(idx_var),
                        idx_shift(3),
                    )],
                    pair.into_bigint(signed).into_expr(),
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
    /// dispatches `World2Linear` directly to `_w2_*`, inlines `unscale_scalar` (including deferred
    /// casts under `MixedStraddling` with inline World-2 guards) BEFORE generic `needs_w2_guard`
    /// fallback so deferred byte slots are never read raw.
    pub(in super::super) fn slot_element_read_scalar_typed(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
    ) -> Expr {
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, &pointer);
        if ptr_summary.world.is_world2_linear() {
            if let Some(inlined) =
                self.try_emit_world2_scalar_read_val(pointee, &pointer, ptr_val, true)
            {
                return inlined;
            }
        }
        if self.opts.is_optimized() {
            if let Some(inlined) = self.try_inline_unscale_scalar_read_with_w2(
                pointee,
                &pointer,
                ptr_val,
                ptr_summary.world.needs_w2_guard(),
            ) {
                return inlined;
            }
        }
        if ptr_summary.world.needs_w2_guard() {
            if let Some(inlined) =
                self.try_emit_world2_scalar_read_val(pointee, &pointer, ptr_val, false)
            {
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
        let ident_info = if let Expr::Ident(ref name) = pointer {
            self.unique_ssa_ident_value(name).and_then(|val| {
                let ptr_summary = self.ptr_summary_of_val(Some(val));
                let pointee = self
                    .ty_of(val)
                    .ok()
                    .and_then(|t| value::pointee_of(self.table, t))?;
                Some((val, pointee, ptr_summary))
            })
        } else {
            None
        };
        if let Some((val, pointee, ptr_summary)) = ident_info {
            if ptr_summary.world.is_world2_linear() {
                if let Some(inlined) =
                    self.try_emit_world2_scalar_read_val(pointee, &pointer, Some(val), true)
                {
                    return inlined;
                }
            }
            if self.opts.is_optimized() {
                if let Some(inlined) = self.try_inline_unscale_scalar_read_with_w2(
                    pointee,
                    &pointer,
                    Some(val),
                    ptr_summary.world.needs_w2_guard(),
                ) {
                    return inlined;
                }
            }
            if ptr_summary.world.needs_w2_guard() {
                if let Some(inlined) =
                    self.try_emit_world2_scalar_read_val(pointee, &pointer, Some(val), false)
                {
                    return inlined;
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
        if self.opts.is_optimized() {
            if let Some(inlined) = self.try_inline_unscale_scalar_read_from_ast(&pointer) {
                return inlined;
            }
        }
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

    /// True iff `self.func` contains at least one `*const/mut u8|i8 -> *const/mut Int` cast
    /// matching `(from_peeled, to_peeled)` and EVERY such cast stays inside World-1, uses only
    /// non-wrapping `PtrOffset` chains (`BinaryOp::Offset` / `Intrinsic("offset")`), closed PHIs,
    /// same-origin `ptr_offset_from`, and non-escaping local struct field slots, and flows
    /// exclusively through at least one non-inline SSA local into terminal scalar reads/writes.
    ///
    /// When true, `cast_byte_ptr_to_aggregate` emits the zero-shim deferred carrier
    /// `{ $b: byte_ptr, $o: 0 }`: `offset.rs::ptr_add` accumulates element deltas in `$o` while
    /// preserving `byte_ptr` in `$b`, `read_write.rs` fuses the terminal read/write into inline
    /// bitwise LE byte loads/stores (with lazy `__rt.unscale_scalar` fallback), and `jsast::sroa`
    /// scalarizes `{ $b, $o }` with zero object allocation.
    pub(super) fn all_deferred_unscale_scalar_casts(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        self.compute_deferred_unscale_scalar_set(from_peeled, to_peeled)
            .is_some()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single unified forward closure over Cast/Offset/BorrowView/PHI/local-struct-field slots guaranteeing producer/consumer agreement"
    )]
    fn compute_deferred_unscale_scalar_set(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> Option<DeferredUnscaleScalarSet> {
        if !self.opts.is_optimized()
            || scalar_int_le_spec(self.table, to_peeled).is_none()
            || !matches!(
                value::kind(self.table, from_peeled),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
            || self.all_unscale_scalar_casts_are_intrinsic_access(from_peeled, to_peeled)
        {
            return None;
        }

        let candidates: Vec<(ValueId, ValueId)> = {
            let table = self.table;
            let mut out = Vec::new();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        from,
                        to,
                    } = &op.kind
                    else {
                        continue;
                    };
                    let Some(fp) = value::pointee_of(table, table.peeled(*from)) else {
                        continue;
                    };
                    let Some(tp) = value::pointee_of(table, table.peeled(*to)) else {
                        continue;
                    };
                    if table.peeled(fp) != from_peeled || table.peeled(tp) != to_peeled {
                        continue;
                    }
                    if table.crosses_transparent_union(fp) {
                        return None;
                    }
                    let res = op.result?;
                    out.push((res, *v));
                }
            }
            out
        };
        if candidates.is_empty() {
            return None;
        }

        // Pre-check `is_direct_ref_copy_cast` while `self.state.ptr_use_index` is not borrowed.
        for &(cand, _) in &candidates {
            if self.is_direct_ref_copy_cast(cand) {
                return None;
            }
        }

        let env = &self.env;
        let table = env.table;
        let func = env.func;
        let interns = env.interns;
        let mut may_raw_alloc = false;
        let mut elide_scale = true;
        let mut needs_w2_guard = false;
        for &(_, src) in &candidates {
            let summary = env.ptr_summary_of_val(Some(src));
            may_raw_alloc |= summary.may_be_raw_alloc;
            elide_scale &= summary.byte_view.elide_scale_scalar();
            needs_w2_guard |= summary.world.needs_w2_guard();
        }
        let _ = self.state.ptr_use_index(func, table, interns);
        let direct_ref_copy_set = self.state.direct_ref_copy_casts.as_ref();
        let idx = self
            .state
            .ptr_use_index
            .as_ref()
            .expect("invariant: ptr_use_index populated above");

        // Worklist state:
        // - `Ptr`: SSA value holding a deferred `{ $b: byte_ptr, $o: elem_delta }` pointer.
        // - `Agg`: non-escaping local struct value holding a deferred pointer at nested `path`.
        // - `AggRef`: reference (`&` / `&mut`) to a non-escaping local struct with field `suffix`.
        // - `FieldRef`: reference (`&` / `&mut`) directly to the tracked pointer field slot.
        #[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
        enum WorkItem {
            Ptr {
                val: ValueId,
                seen_non_inline: bool,
                has_offset: bool,
                src_val: ValueId,
            },
            Agg {
                val: ValueId,
                path: Vec<u32>,
                src_val: ValueId,
            },
            AggRef {
                val: ValueId,
                suffix: Vec<u32>,
                src_val: ValueId,
            },
            FieldRef {
                val: ValueId,
                src_val: ValueId,
            },
        }

        let mut seen: BTreeSet<WorkItem> = BTreeSet::new();
        let mut queue: Vec<WorkItem> = candidates
            .into_iter()
            .map(|(res, src)| WorkItem::Ptr {
                val: res,
                seen_non_inline: false,
                has_offset: false,
                src_val: src,
            })
            .collect();
        let mut deferred_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut offset_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut origin_srcs: BTreeMap<ValueId, BTreeSet<ValueId>> = BTreeMap::new();
        let mut container_origin_srcs: BTreeMap<(ValueId, Vec<u32>), BTreeSet<ValueId>> =
            BTreeMap::new();
        let mut phi_params: BTreeSet<ValueId> = BTreeSet::new();
        let mut required_deferred_values: Vec<ValueId> = Vec::new();
        let mut required_field_ref_ptrs: Vec<ValueId> = Vec::new();
        let mut required_agg_values: Vec<(ValueId, Vec<u32>)> = Vec::new();
        let mut required_agg_ref_ptrs: Vec<(ValueId, Vec<u32>)> = Vec::new();
        let mut container_write_edges: Vec<(ValueId, Vec<u32>, ValueId, Vec<u32>)> = Vec::new();
        let mut offset_from_sites: Vec<(ValueId, ValueId)> = Vec::new();
        let mut saw_terminal_access = false;

        while let Some(item) = queue.pop() {
            if !seen.insert(item.clone()) {
                continue;
            }
            match item {
                WorkItem::Ptr {
                    val: cur,
                    seen_non_inline,
                    has_offset,
                    src_val,
                } => {
                    let has_non_inline = seen_non_inline || !env.is_inline(cur);
                    deferred_vals.insert(cur);
                    if has_offset {
                        offset_vals.insert(cur);
                    }
                    origin_srcs.entry(cur).or_default().insert(src_val);
                    let cur_world = env.ptr_world_of_val(Some(cur));
                    if env.byte_view(cur).is_some()
                        || cur_world.is_world2_linear()
                        || env.is_split_i64_ptr(cur)
                        || direct_ref_copy_set.is_some_and(|set| set.contains(&cur))
                    {
                        return None;
                    }
                    needs_w2_guard |= cur_world.needs_w2_guard();
                    if !env.is_inline(cur) {
                        let cur_name = env.plan.names.get(&cur)?;
                        if env.plan.names.values().filter(|n| *n == cur_name).count() != 1 {
                            return None;
                        }
                    }
                    let cur_ty = env.ty_of(cur).ok()?;
                    let cur_peeled = table.peeled(cur_ty);
                    for site in idx.uses_of(func, cur) {
                        match site {
                            PtrUseSite::EdgeArg(phi_param) => {
                                let phi_ty = env.ty_of(phi_param).ok()?;
                                let phi_pt = value::pointee_of(table, table.peeled(phi_ty))?;
                                if table.peeled(phi_pt) != to_peeled || env.is_inline(phi_param) {
                                    return None;
                                }
                                phi_params.insert(phi_param);
                                queue.push(WorkItem::Ptr {
                                    val: phi_param,
                                    seen_non_inline: true,
                                    has_offset: true,
                                    src_val,
                                });
                            }
                            PtrUseSite::Escape => return None,
                            PtrUseSite::Op(op) => match &op.kind {
                                OpKind::Copy(_) | OpKind::Move(_) => {
                                    let r = op.result?;
                                    queue.push(WorkItem::Ptr {
                                        val: r,
                                        seen_non_inline: has_non_inline,
                                        has_offset,
                                        src_val,
                                    });
                                }
                                OpKind::Aggregate {
                                    variant: 0,
                                    active_field: None,
                                    fields,
                                    ..
                                } => {
                                    let r = op.result?;
                                    let r_ty = env.ty_of(r).ok()?;
                                    if fields.len() == 1 && table.peeled(r_ty) == cur_peeled {
                                        queue.push(WorkItem::Ptr {
                                            val: r,
                                            seen_non_inline: has_non_inline,
                                            has_offset,
                                            src_val,
                                        });
                                    } else {
                                        let mut matched = false;
                                        for (f_idx, &fv) in fields.iter().enumerate() {
                                            if fv == cur {
                                                matched = true;
                                                queue.push(WorkItem::Agg {
                                                    val: r,
                                                    path: vec![f_idx as u32],
                                                    src_val,
                                                });
                                            }
                                        }
                                        if !matched {
                                            return None;
                                        }
                                    }
                                }
                                OpKind::Field { base, field: 0, .. } if *base == cur => {
                                    let r = op.result?;
                                    let r_ty = env.ty_of(r).ok()?;
                                    if table.peeled(r_ty) != cur_peeled {
                                        return None;
                                    }
                                    queue.push(WorkItem::Ptr {
                                        val: r,
                                        seen_non_inline: has_non_inline,
                                        has_offset,
                                        src_val,
                                    });
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(rv),
                                    path,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Value(rv),
                                    path,
                                    ..
                                } if *rv == cur && path.as_slice() == [Proj::Deref] => {
                                    let r = op.result?;
                                    let r_ty = env.ty_of(r).ok()?;
                                    let r_pt = value::pointee_of(table, table.peeled(r_ty))?;
                                    if table.peeled(r_pt) != to_peeled {
                                        return None;
                                    }
                                    queue.push(WorkItem::Ptr {
                                        val: r,
                                        seen_non_inline: has_non_inline,
                                        has_offset,
                                        src_val,
                                    });
                                }
                                OpKind::Cast {
                                    kind: CastKind::Subtype,
                                    v,
                                    ..
                                } if *v == cur => {
                                    let r = op.result?;
                                    queue.push(WorkItem::Ptr {
                                        val: r,
                                        seen_non_inline: has_non_inline,
                                        has_offset,
                                        src_val,
                                    });
                                }
                                OpKind::Cast {
                                    kind:
                                        CastKind::PtrToPtr
                                        | CastKind::PointerCoercion
                                        | CastKind::Transmute,
                                    v,
                                    from,
                                    to,
                                } if *v == cur => {
                                    let r = op.result?;
                                    let fp = value::pointee_of(table, table.peeled(*from))?;
                                    let tp = value::pointee_of(table, table.peeled(*to))?;
                                    if table.peeled(fp) != to_peeled
                                        || table.peeled(tp) != to_peeled
                                    {
                                        return None;
                                    }
                                    queue.push(WorkItem::Ptr {
                                        val: r,
                                        seen_non_inline: has_non_inline,
                                        has_offset,
                                        src_val,
                                    });
                                }
                                OpKind::Binary {
                                    op: BinaryOp::Offset,
                                    l,
                                    r,
                                    ..
                                } if *l == cur && *r != cur => {
                                    let res = op.result?;
                                    let res_ty = env.ty_of(res).ok()?;
                                    let res_pt = value::pointee_of(table, table.peeled(res_ty))?;
                                    if table.peeled(res_pt) != to_peeled {
                                        return None;
                                    }
                                    queue.push(WorkItem::Ptr {
                                        val: res,
                                        seen_non_inline: has_non_inline,
                                        has_offset: true,
                                        src_val,
                                    });
                                }
                                OpKind::Intrinsic { name, args, .. }
                                    if interns.str(*name) == Some("offset")
                                        && args.first() == Some(&cur)
                                        && args.get(1) != Some(&cur) =>
                                {
                                    let res = op.result?;
                                    let res_ty = env.ty_of(res).ok()?;
                                    let res_pt = value::pointee_of(table, table.peeled(res_ty))?;
                                    if table.peeled(res_pt) != to_peeled {
                                        return None;
                                    }
                                    queue.push(WorkItem::Ptr {
                                        val: res,
                                        seen_non_inline: has_non_inline,
                                        has_offset: true,
                                        src_val,
                                    });
                                }
                                OpKind::Intrinsic { name, args, .. }
                                    if matches!(
                                        interns.str(*name),
                                        Some("ptr_offset_from" | "ptr_offset_from_unsigned")
                                    ) && args.len() == 2
                                        && (args[0] == cur || args[1] == cur) =>
                                {
                                    offset_from_sites.push((args[0], args[1]));
                                }
                                OpKind::Deref(p) if *p == cur => {
                                    if !has_non_inline {
                                        return None;
                                    }
                                    saw_terminal_access = true;
                                }
                                OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                                    if !has_non_inline {
                                        return None;
                                    }
                                    saw_terminal_access = true;
                                }
                                OpKind::StoreThrough { ptr, v } if *v == cur && *ptr != cur => {
                                    // Storing a deferred pointer into a tracked local struct field
                                    // slot is validated after closure; any other store fails closed.
                                    required_field_ref_ptrs.push(*ptr);
                                }
                                OpKind::Intrinsic {
                                    name, types, args, ..
                                } if matches!(
                                    interns.str(*name),
                                    Some(
                                        "read_via_copy"
                                            | "volatile_load"
                                            | "unaligned_volatile_load"
                                            | "write_via_move"
                                            | "volatile_store"
                                            | "unaligned_volatile_store"
                                            | "nontemporal_store"
                                    )
                                ) && types
                                    .first()
                                    .is_some_and(|t| table.peeled(*t) == to_peeled)
                                    && args.first() == Some(&cur)
                                    && args.get(1) != Some(&cur) =>
                                {
                                    if !has_non_inline {
                                        return None;
                                    }
                                    saw_terminal_access = true;
                                }
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                } => {}
                                _ => return None,
                            },
                        }
                    }
                }
                WorkItem::Agg {
                    val: agg,
                    path,
                    src_val,
                } => {
                    container_origin_srcs
                        .entry((agg, path.clone()))
                        .or_default()
                        .insert(src_val);
                    for site in idx.uses_of(func, agg) {
                        let PtrUseSite::Op(op) = site else {
                            return None;
                        };
                        match &op.kind {
                            OpKind::Copy(_) | OpKind::Move(_) => {
                                let r = op.result?;
                                queue.push(WorkItem::Agg {
                                    val: r,
                                    path: path.clone(),
                                    src_val,
                                });
                            }
                            OpKind::Aggregate {
                                variant: 0,
                                active_field: None,
                                fields,
                                ..
                            } => {
                                let r = op.result?;
                                let mut matched = false;
                                for (f_idx, &fv) in fields.iter().enumerate() {
                                    if fv == agg {
                                        matched = true;
                                        let mut next_path = Vec::with_capacity(path.len() + 1);
                                        next_path.push(f_idx as u32);
                                        next_path.extend_from_slice(&path);
                                        queue.push(WorkItem::Agg {
                                            val: r,
                                            path: next_path,
                                            src_val,
                                        });
                                    }
                                }
                                if !matched {
                                    return None;
                                }
                            }
                            OpKind::Field {
                                base,
                                variant: None,
                                field,
                            } if *base == agg => {
                                if *field != path[0] {
                                    continue;
                                }
                                let r = op.result?;
                                if path.len() == 1 {
                                    queue.push(WorkItem::Ptr {
                                        val: r,
                                        seen_non_inline: false,
                                        has_offset: true,
                                        src_val,
                                    });
                                } else {
                                    queue.push(WorkItem::Agg {
                                        val: r,
                                        path: path[1..].to_vec(),
                                        src_val,
                                    });
                                }
                            }
                            OpKind::SetField {
                                base,
                                variant: None,
                                field,
                                v,
                            } if *base == agg && *v != agg => {
                                if *field != path[0] {
                                    continue;
                                }
                                if path.len() == 1 {
                                    required_deferred_values.push(*v);
                                    container_write_edges.push((agg, path.clone(), *v, Vec::new()));
                                } else {
                                    let sub_path = path[1..].to_vec();
                                    required_agg_values.push((*v, sub_path.clone()));
                                    container_write_edges.push((agg, path.clone(), *v, sub_path));
                                }
                            }
                            OpKind::StoreThrough { ptr, v } if *v == agg && *ptr != agg => {
                                required_agg_ref_ptrs.push((*ptr, path.clone()));
                            }
                            OpKind::BorrowView {
                                root: Root::Value(rv),
                                path: bv_path,
                                ..
                            } if *rv == agg => {
                                let mut p_fields = Vec::with_capacity(bv_path.len());
                                for proj in bv_path {
                                    let Proj::Field { field, .. } = *proj else {
                                        return None;
                                    };
                                    p_fields.push(field);
                                }
                                let common = p_fields.len().min(path.len());
                                if p_fields[..common] != path[..common] {
                                    continue;
                                }
                                let r = op.result?;
                                if p_fields.len() < path.len() {
                                    queue.push(WorkItem::AggRef {
                                        val: r,
                                        suffix: path[p_fields.len()..].to_vec(),
                                        src_val,
                                    });
                                } else if p_fields.len() == path.len() {
                                    queue.push(WorkItem::FieldRef { val: r, src_val });
                                } else {
                                    return None;
                                }
                            }
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            _ => return None,
                        }
                    }
                }
                WorkItem::AggRef {
                    val: aref,
                    suffix,
                    src_val,
                } => {
                    container_origin_srcs
                        .entry((aref, suffix.clone()))
                        .or_default()
                        .insert(src_val);
                    for site in idx.uses_of(func, aref) {
                        let PtrUseSite::Op(op) = site else {
                            return None;
                        };
                        match &op.kind {
                            OpKind::Copy(_) | OpKind::Move(_) => {
                                let r = op.result?;
                                queue.push(WorkItem::AggRef {
                                    val: r,
                                    suffix: suffix.clone(),
                                    src_val,
                                });
                            }
                            OpKind::Deref(p) if *p == aref => {
                                let r = op.result?;
                                queue.push(WorkItem::Agg {
                                    val: r,
                                    path: suffix.clone(),
                                    src_val,
                                });
                            }
                            OpKind::StoreThrough { ptr, v } if *ptr == aref && *v != aref => {
                                required_agg_values.push((*v, suffix.clone()));
                                container_write_edges.push((
                                    aref,
                                    suffix.clone(),
                                    *v,
                                    suffix.clone(),
                                ));
                            }
                            OpKind::BorrowView {
                                root: Root::Value(rv),
                                path: bv_path,
                                ..
                            } if *rv == aref => {
                                let Some((Proj::Deref, rest)) = bv_path.split_first() else {
                                    return None;
                                };
                                let mut p_fields = Vec::with_capacity(rest.len());
                                for proj in rest {
                                    let Proj::Field { field, .. } = *proj else {
                                        return None;
                                    };
                                    p_fields.push(field);
                                }
                                let common = p_fields.len().min(suffix.len());
                                if p_fields[..common] != suffix[..common] {
                                    continue;
                                }
                                let r = op.result?;
                                if p_fields.len() < suffix.len() {
                                    queue.push(WorkItem::AggRef {
                                        val: r,
                                        suffix: suffix[p_fields.len()..].to_vec(),
                                        src_val,
                                    });
                                } else if p_fields.len() == suffix.len() {
                                    queue.push(WorkItem::FieldRef { val: r, src_val });
                                } else {
                                    return None;
                                }
                            }
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            _ => return None,
                        }
                    }
                }
                WorkItem::FieldRef { val: fref, src_val } => {
                    container_origin_srcs
                        .entry((fref, Vec::new()))
                        .or_default()
                        .insert(src_val);
                    for site in idx.uses_of(func, fref) {
                        let PtrUseSite::Op(op) = site else {
                            return None;
                        };
                        match &op.kind {
                            OpKind::Copy(_) | OpKind::Move(_) => {
                                let r = op.result?;
                                queue.push(WorkItem::FieldRef { val: r, src_val });
                            }
                            OpKind::Deref(p) if *p == fref => {
                                let r = op.result?;
                                queue.push(WorkItem::Ptr {
                                    val: r,
                                    seen_non_inline: false,
                                    has_offset: true,
                                    src_val,
                                });
                            }
                            OpKind::StoreThrough { ptr, v } if *ptr == fref && *v != fref => {
                                required_deferred_values.push(*v);
                                container_write_edges.push((fref, Vec::new(), *v, Vec::new()));
                            }
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            _ => return None,
                        }
                    }
                }
            }
        }
        if !saw_terminal_access {
            return None;
        }
        let tracked_field_refs: BTreeSet<ValueId> = seen
            .iter()
            .filter_map(|item| match *item {
                WorkItem::FieldRef { val, .. } => Some(val),
                _ => None,
            })
            .collect();
        let tracked_aggs: BTreeSet<(ValueId, Vec<u32>)> = seen
            .iter()
            .filter_map(|item| match item {
                WorkItem::Agg { val, path, .. } => Some((*val, path.clone())),
                _ => None,
            })
            .collect();
        let tracked_agg_refs: BTreeSet<(ValueId, Vec<u32>)> = seen
            .iter()
            .filter_map(|item| match item {
                WorkItem::AggRef { val, suffix, .. } => Some((*val, suffix.clone())),
                _ => None,
            })
            .collect();
        if required_deferred_values
            .iter()
            .any(|v| !deferred_vals.contains(v))
            || required_field_ref_ptrs
                .iter()
                .any(|p| !tracked_field_refs.contains(p))
            || required_agg_values
                .iter()
                .any(|k| !tracked_aggs.contains(k))
            || required_agg_ref_ptrs
                .iter()
                .any(|k| !tracked_agg_refs.contains(k))
        {
            return None;
        }
        if !verify_deferred_unscale_closure(
            func,
            table,
            interns,
            &deferred_vals,
            &origin_srcs,
            &container_origin_srcs,
            &phi_params,
            &offset_from_sites,
            &container_write_edges,
        ) {
            return None;
        }
        Some(DeferredUnscaleScalarSet {
            vals: deferred_vals,
            offset_vals,
            may_raw_alloc,
            elide_scale,
            needs_w2_guard,
        })
    }

    fn deferred_unscale_scalar_info(
        &mut self,
        start: ValueId,
    ) -> Option<DeferredUnscaleScalarInfo> {
        if !self.opts.is_optimized() {
            return None;
        }
        let table = self.table;
        let start_ty = self.ty_of(start).ok()?;
        let tp = value::pointee_of(table, table.peeled(start_ty))?;
        let tp_peeled = table.peeled(tp);
        let (signed, bits) = scalar_int_le_spec(table, tp_peeled)?;

        let mut byte_sources: Vec<TypeId> = Vec::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    from,
                    to,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                let Some(fp) = value::pointee_of(table, table.peeled(*from)) else {
                    continue;
                };
                let Some(ct) = value::pointee_of(table, table.peeled(*to)) else {
                    continue;
                };
                let fp_peeled = table.peeled(fp);
                if table.peeled(ct) == tp_peeled
                    && matches!(
                        value::kind(table, fp_peeled),
                        Some(TypeKind::Integer {
                            width: IntWidth::W8,
                            ..
                        })
                    )
                    && !byte_sources.contains(&fp_peeled)
                {
                    byte_sources.push(fp_peeled);
                }
            }
        }
        for fp_peeled in byte_sources {
            if let Some(set) = self.compute_deferred_unscale_scalar_set(fp_peeled, tp_peeled) {
                if set.vals.contains(&start) {
                    return Some(DeferredUnscaleScalarInfo {
                        to_pointee: tp,
                        to_peeled: tp_peeled,
                        signed,
                        bits,
                        width: u64::from(bits / 8),
                        has_offset: set.offset_vals.contains(&start),
                        may_raw_alloc: set.may_raw_alloc,
                        elide_scale: set.elide_scale,
                        needs_w2_guard: set.needs_w2_guard,
                    });
                }
            }
        }
        None
    }

    /// Peels zero or more `ptr_add` / `ptr_wrapping_add` offset layers surrounding either a
    /// syntactic `__rt.unscale_scalar(src, size, mk, kind[, tfp])` call or an identifier naming an
    /// elided non-inline byte-to-scalar `Cast`.
    fn extract_unscale_scalar_access(
        &mut self,
        expected_pointee: Option<TypeId>,
        pointer: &Expr,
    ) -> Option<UnscaleScalarAccess> {
        let expected_spec = match expected_pointee {
            Some(ty) => Some(scalar_int_le_spec(self.table, ty)?),
            None => None,
        };
        let expected_width = expected_spec.map(|(_, bits)| u64::from(bits / 8));

        let mut cur = pointer;
        let mut steps: Vec<PeeledOffsetStep> = Vec::new();
        let mut pre_src: Vec<Expr> = Vec::new();
        const MAX_OFFSET_PEEL: usize = 16;

        for _ in 0..MAX_OFFSET_PEEL {
            if let Some(peeled) = peel_unscale_offset_step(cur, expected_width) {
                pre_src.extend(peeled.before_base);
                steps.push(PeeledOffsetStep {
                    after_base: peeled.after_base,
                    deltas: peeled.deltas,
                    wrapping_width: peeled.wrapping_width,
                });
                cur = peeled.base;
                continue;
            }
            if let Expr::Seq(items) = cur {
                if items.len() >= 2 {
                    pre_src.extend(items[..items.len() - 1].iter().cloned());
                    cur = items.last()?;
                    continue;
                }
            }
            break;
        }

        let (
            src_expr,
            src_val,
            force_may_raw_alloc,
            force_w2_guard,
            tail_args,
            signed,
            bits,
            width,
        ) = match cur {
            Expr::Call(callee, args)
                if match_shim_member(callee) == Some(ShimHelper::UnscaleScalar)
                    && (4..=5).contains(&args.len()) =>
            {
                let Expr::Str(kind) = args[3].as_value()? else {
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
                if let Some((exp_signed, exp_bits)) = expected_spec {
                    if bits != exp_bits || signed != exp_signed {
                        // Allow signedness mismatch only if caller explicitly passed `expected_pointee`
                        // and bits match (preserving existing `try_inline_unscale_scalar_read` behavior).
                        if bits != exp_bits {
                            return None;
                        }
                    }
                }
                let (signed, bits) = expected_spec.unwrap_or((signed, bits));
                let width = u64::from(bits / 8);
                if args[1].as_value() != Some(&jsast::num(width as f64)) {
                    return None;
                }
                let mut all_args = args
                    .iter()
                    .map(|arg| arg.as_value().cloned())
                    .collect::<Option<Vec<Expr>>>()?;
                let src_expr = all_args.remove(0);
                let src_val = match &src_expr {
                    Expr::Ident(name) => self.unique_ssa_ident_value(name),
                    _ => None,
                };
                (
                    src_expr, src_val, None, false, all_args, signed, bits, width,
                )
            }
            Expr::Ident(name) => {
                let ptr_val = self.unique_ssa_ident_value(name)?;
                let info = self.deferred_unscale_scalar_info(ptr_val)?;
                if let Some((_, exp_bits)) = expected_spec {
                    if info.bits != exp_bits {
                        return None;
                    }
                }
                let (signed, bits) = expected_spec.unwrap_or((info.signed, info.bits));
                let slot_id = jsast::id(name.clone());
                let src_expr = ptr::slot_buf(slot_id.clone());
                if info.has_offset {
                    steps.push(PeeledOffsetStep {
                        after_base: Vec::new(),
                        deltas: vec![ptr::slot_off(slot_id)],
                        wrapping_width: None,
                    });
                }
                let kind_expr = self.scalar_view_kind(info.to_pointee)?;
                let mk = self.zero_factory(info.to_pointee);
                let mut tail_args = vec![jsast::num(info.width as f64), mk, kind_expr];
                if !info.elide_scale {
                    tail_args.push(jsast::num(f64::from(type_fp(self.table, info.to_peeled))));
                }
                (
                    src_expr,
                    None,
                    Some(info.may_raw_alloc),
                    info.needs_w2_guard,
                    tail_args,
                    signed,
                    bits,
                    info.width,
                )
            }
            _ => return None,
        };

        if steps
            .iter()
            .any(|s| s.wrapping_width.is_some_and(|w| w != width))
        {
            return None;
        }
        steps.reverse();
        Some(UnscaleScalarAccess {
            pre_src,
            src_expr,
            src_val,
            force_may_raw_alloc,
            force_w2_guard,
            tail_args,
            signed,
            bits,
            width,
            steps,
        })
    }

    /// Rewrites a syntactic `__rt.unscale_scalar(src, size, mk, kind[, tfp])` read (optionally
    /// wrapped in `PtrOffset` chains, or referencing an elided non-inline byte-to-scalar cast)
    /// using the scalar kind tag in `args[3]` (`"u16"`, `"i16"`, `"u32"`, `"i32"`, `"u64"`, `"i64"`).
    pub(super) fn try_inline_unscale_scalar_read_from_ast(
        &mut self,
        pointer: &Expr,
    ) -> Option<Expr> {
        let access = self.extract_unscale_scalar_access(None, pointer)?;
        if access.force_w2_guard {
            return None;
        }
        self.emit_inline_unscale_scalar_read_access_with_w2(access, None, None, false)
    }

    /// Rewrites a single-access deref read of `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// (optionally wrapped in `PtrOffset` chains, or referencing an elided non-inline cast)
    /// on `u16|i16|u32|i32|u64|i64` to an inline bitwise LE load on flat byte buffers, falling
    /// back to World-2 inline loads (when `needs_w2_guard`) or `__rt.unscale_scalar`.
    fn try_inline_unscale_scalar_read_with_w2(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        ptr_val: Option<ValueId>,
        needs_w2_guard: bool,
    ) -> Option<Expr> {
        let access = self.extract_unscale_scalar_access(Some(pointee), pointer)?;
        let eff_w2 = needs_w2_guard || access.force_w2_guard;
        self.emit_inline_unscale_scalar_read_access_with_w2(access, Some(pointee), ptr_val, eff_w2)
    }

    /// Materializes `access` left-to-right (prefixes -> `p` -> offset setups -> materialized
    /// element deltas), returning `(p, byte_delta, slow_steps, may_raw_alloc)`.
    fn materialize_unscale_scalar_access(
        &mut self,
        access: UnscaleScalarAccess,
        prelude: &mut Vec<Expr>,
    ) -> (Expr, Option<Expr>, Vec<(Expr, bool)>, bool) {
        prelude.extend(access.pre_src);
        let may_raw_alloc = access.force_may_raw_alloc.unwrap_or_else(|| {
            self.ptr_summary_of_val_or_expr(access.src_val, &access.src_expr)
                .may_be_raw_alloc
        });
        let src_written_later = matches!(
            &access.src_expr,
            Expr::Ident(name)
                if access.steps.iter().any(|s| {
                    s.after_base.iter().any(|e| expr_mentions_ident(e, name))
                        || s.deltas.iter().any(|d| expr_mentions_ident(d, name))
                })
        );
        let p = if matches!(access.src_expr, Expr::Ident(_)) && !src_written_later {
            access.src_expr
        } else {
            let name = self.alloc_temp();
            prelude.push(jsast::assign(
                AssignTarget::ident(name.clone()),
                access.src_expr,
            ));
            jsast::id(name)
        };

        // Flatten step-by-step in exact inner-to-outer execution order, coalescing consecutive
        // non-wrapping steps while keeping each wrapping step separate for exact slow fallback.
        let mut slow_steps: Vec<(Expr, bool)> = Vec::new();
        let mut pending_nonwrap: Option<Expr> = None;

        let flush_nonwrap = |cx: &mut JsCx<'_>,
                             pending: &mut Option<Expr>,
                             prelude: &mut Vec<Expr>,
                             out: &mut Vec<(Expr, bool)>| {
            let Some(delta) = pending.take() else {
                return;
            };
            if is_zero_num(&delta) {
                return;
            }
            let atom = if matches!(delta, Expr::Ident(_) | Expr::Num(_)) {
                delta
            } else {
                let name = cx.alloc_temp();
                prelude.push(jsast::assign(AssignTarget::ident(name.clone()), delta));
                jsast::id(name)
            };
            out.push((atom, false));
        };

        for step in access.steps {
            let is_wrapping = step.wrapping_width.is_some();
            if !step.after_base.is_empty() {
                if let Some(prev) = pending_nonwrap.as_mut() {
                    if !matches!(prev, Expr::Ident(_) | Expr::Num(_)) {
                        let name = self.alloc_temp();
                        let val = std::mem::replace(prev, jsast::id(name.clone()));
                        prelude.push(jsast::assign(AssignTarget::ident(name), val));
                    }
                }
                prelude.extend(step.after_base);
            }
            if is_wrapping {
                flush_nonwrap(self, &mut pending_nonwrap, prelude, &mut slow_steps);
                for delta in step.deltas {
                    let atom = if matches!(delta, Expr::Ident(_) | Expr::Num(_)) {
                        delta
                    } else {
                        let name = self.alloc_temp();
                        prelude.push(jsast::assign(AssignTarget::ident(name.clone()), delta));
                        jsast::id(name)
                    };
                    slow_steps.push((atom, true));
                }
            } else {
                for delta in step.deltas {
                    pending_nonwrap = Some(match pending_nonwrap {
                        None => delta,
                        Some(prev) => add_elem_deltas(prev, delta),
                    });
                }
            }
        }
        flush_nonwrap(self, &mut pending_nonwrap, prelude, &mut slow_steps);

        let mut total_delta: Option<Expr> = None;
        for (d, _) in &slow_steps {
            total_delta = Some(match total_delta {
                None => d.clone(),
                Some(prev) => add_elem_deltas(prev, d.clone()),
            });
        }
        let byte_delta = match total_delta {
            None => None,
            Some(ref e) if is_zero_num(e) => None,
            Some(ref e)
                if const_int_f64(e)
                    .is_some_and(|n| (n * access.width as f64).abs() <= SAFE_OFFSET_LIMIT) =>
            {
                let n = const_int_f64(e).expect("checked Some");
                Some(jsast::num(n * access.width as f64))
            }
            Some(other) => {
                let d_atom = if matches!(other, Expr::Ident(_) | Expr::Num(_)) {
                    other
                } else {
                    let name = self.alloc_temp();
                    prelude.push(jsast::assign(AssignTarget::ident(name.clone()), other));
                    jsast::id(name)
                };
                // Multiply in JS f64 (never `<<`), so huge/negative offsets cannot wrap mod 2^32
                // and forge an in-bounds byte offset.
                Some(jsast::binary(
                    BinOp::Mul,
                    d_atom,
                    jsast::num(access.width as f64),
                ))
            }
        };

        (p, byte_delta, slow_steps, may_raw_alloc)
    }

    fn apply_slow_unscale_steps(
        &mut self,
        unscaled: Expr,
        slow_steps: Vec<(Expr, bool)>,
        width: u64,
    ) -> Expr {
        let mut cur = unscaled;
        for (delta, is_wrapping) in slow_steps {
            if is_wrapping {
                cur = shim_call(
                    ShimHelper::Offset,
                    vec![cur, delta, jsast::num(width as f64)],
                );
            } else if is_zero_num(&delta) {
                continue;
            } else {
                let mut seq = Vec::new();
                let u = if matches!(cur, Expr::Ident(_)) {
                    cur
                } else {
                    let name = self.alloc_temp();
                    seq.push(jsast::assign(AssignTarget::ident(name.clone()), cur));
                    jsast::id(name)
                };
                let shifted = ptr::slot(
                    ptr::slot_buf(u.clone()),
                    jsast::binary(BinOp::Add, ptr::slot_off(u.clone()), delta.clone()),
                );
                let step_expr = if const_int_f64(&delta).is_some_and(|n| n != 0.0) {
                    shifted
                } else {
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, delta, jsast::num(0)),
                        u,
                        shifted,
                    )
                };
                cur = sequenced_vec(seq, step_expr);
            }
        }
        cur
    }

    fn emit_inline_unscale_scalar_read_access_with_w2(
        &mut self,
        access: UnscaleScalarAccess,
        pointee: Option<TypeId>,
        ptr_val: Option<ValueId>,
        needs_w2_guard: bool,
    ) -> Option<Expr> {
        let signed = access.signed;
        let bits = access.bits;
        let width = access.width;
        let mut fb_args = Vec::with_capacity(1 + access.tail_args.len());
        let tail_args = access.tail_args.clone();
        let mut seq = Vec::new();
        let (p, byte_delta, slow_steps, may_raw_alloc) =
            self.materialize_unscale_scalar_access(access, &mut seq);
        let w2_load_opt = if needs_w2_guard {
            let pt = pointee?;
            let w2_ptr = match &byte_delta {
                Some(bd) => jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, p.clone(), bd.clone()),
                    jsast::num(0),
                ),
                None => p.clone(),
            };
            Some(self.try_emit_world2_scalar_read_val(pt, &w2_ptr, ptr_val, true)?)
        } else {
            None
        };
        fb_args.push(p.clone());
        fb_args.extend(tail_args);
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard = flat_byte_buf_guard_at(
            self,
            &p,
            &buf_var,
            &off_var,
            width,
            true,
            byte_delta.as_ref(),
            may_raw_alloc,
        );
        let fast = match bits {
            16 | 32 => le_byte_load_32(&buf_id, &off_id, 0, bits, signed, true, false),
            64 => le_byte_load_64_pair(&buf_id, &off_id, true)
                .into_bigint(signed)
                .into_expr(),
            _ => return None,
        };
        let slow_slot = self.apply_slow_unscale_steps(
            shim_call(ShimHelper::UnscaleScalar, fb_args),
            slow_steps,
            width,
        );
        let w1_slow = SlotExpr::from_expr(slow_slot).read(self);
        let slow = match w2_load_opt {
            Some(w2_load) => jsast::cond(Self::world2_ptr_guard(&p), w2_load, w1_slow),
            None => w1_slow,
        };
        Some(sequenced_vec(seq, jsast::cond(guard, fast, slow)))
    }

    /// Rewrites a single-access deref write through `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// (optionally wrapped in `PtrOffset` chains, or referencing an elided non-inline cast)
    /// on `u16|i16|u32|i32|u64|i64` to inline bitwise LE byte stores on flat byte buffers, falling
    /// back to World-2 inline stores or `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
    pub(in super::super) fn try_inline_unscale_scalar_write(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        let ptr_world = self.ptr_world_of_expr(pointer);
        if ptr_world.is_world2_linear() {
            return self.try_emit_world2_scalar_write_val(pointee, pointer, None, value, true);
        }
        if let Some(stmts) = self.try_inline_unscale_scalar_write_with_w2(
            pointee,
            pointer,
            None,
            value,
            ptr_world.needs_w2_guard(),
        ) {
            return Some(stmts);
        }
        if ptr_world.needs_w2_guard() {
            return self.try_emit_world2_scalar_write_val(pointee, pointer, None, value, false);
        }
        None
    }

    fn try_inline_unscale_scalar_write_with_w2(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        ptr_val: Option<ValueId>,
        value: &Expr,
        needs_w2_guard: bool,
    ) -> Option<Vec<Stmt>> {
        let access = self.extract_unscale_scalar_access(Some(pointee), pointer)?;
        let eff_w2 = needs_w2_guard || access.force_w2_guard;
        let bits = access.bits;
        let width = access.width;
        let tail_args = access.tail_args.clone();
        let mut prelude = Vec::new();
        let (p, byte_delta, slow_steps, may_raw_alloc) =
            self.materialize_unscale_scalar_access(access, &mut prelude);
        let mut stmts: Vec<Stmt> = prelude.into_iter().map(jsast::expr_stmt).collect();
        let v = if matches!(value, Expr::Ident(_) | Expr::Num(_)) {
            value.clone()
        } else {
            let (bv, id_v) = self.temp(value.clone());
            stmts.push(bv);
            id_v
        };
        let w2_store_opt = if eff_w2 {
            let w2_ptr = match &byte_delta {
                Some(bd) => jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, p.clone(), bd.clone()),
                    jsast::num(0),
                ),
                None => p.clone(),
            };
            Some(self.try_emit_world2_scalar_write_val(pointee, &w2_ptr, ptr_val, &v, true)?)
        } else {
            None
        };
        let mut fb_args = Vec::with_capacity(1 + tail_args.len());
        fb_args.push(p.clone());
        fb_args.extend(tail_args);
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        // Only fast-path `Uint8Array` (unsigned 0..255) and non-`i8` raw heap `Array`s; `Int8Array`
        // falls back cleanly to `__rt.unscale_scalar`.
        let guard = flat_u8_ta_guard_at(
            self,
            &p,
            &buf_var,
            &off_var,
            width,
            byte_delta.as_ref(),
            may_raw_alloc,
        );
        let fast = if bits == 64 {
            let (lo_e, hi_e) = super::super::i64_pair::BigIntExpr::from_bigint(v.clone())
                .unpack_to_pair()
                .into_pair();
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
        let slow_slot = self.apply_slow_unscale_steps(
            shim_call(ShimHelper::UnscaleScalar, fb_args),
            slow_steps,
            width,
        );
        let (mut w1_slow, target) = SlotExpr::from_expr(slow_slot).element_target(self);
        w1_slow.push(jsast::assign_stmt(target, v));
        let slow = match w2_store_opt {
            Some(w2_body) => vec![jsast::if_else(Self::world2_ptr_guard(&p), w2_body, w1_slow)],
            None => w1_slow,
        };
        stmts.push(jsast::if_else(guard, fast, slow));
        Some(stmts)
    }
}

struct DeferredUnscaleScalarSet {
    vals: BTreeSet<ValueId>,
    offset_vals: BTreeSet<ValueId>,
    may_raw_alloc: bool,
    elide_scale: bool,
    needs_w2_guard: bool,
}

struct DeferredUnscaleScalarInfo {
    to_pointee: TypeId,
    to_peeled: TypeId,
    signed: bool,
    bits: u32,
    width: u64,
    has_offset: bool,
    may_raw_alloc: bool,
    elide_scale: bool,
    needs_w2_guard: bool,
}

struct PeeledOffsetStep {
    after_base: Vec<Expr>,
    deltas: Vec<Expr>,
    wrapping_width: Option<u64>,
}

struct UnscaleScalarAccess {
    pre_src: Vec<Expr>,
    src_expr: Expr,
    src_val: Option<ValueId>,
    force_may_raw_alloc: Option<bool>,
    force_w2_guard: bool,
    tail_args: Vec<Expr>,
    signed: bool,
    bits: u32,
    width: u64,
    steps: Vec<PeeledOffsetStep>,
}

/// Validates closed-PHI and same-origin `ptr_offset_from` invariants for deferred unscale casts.
#[expect(
    clippy::too_many_arguments,
    reason = "internal closure validator threading already-collected deferred-unscale sets"
)]
fn verify_deferred_unscale_closure(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    deferred_vals: &BTreeSet<ValueId>,
    origin_srcs: &BTreeMap<ValueId, BTreeSet<ValueId>>,
    container_origin_srcs: &BTreeMap<(ValueId, Vec<u32>), BTreeSet<ValueId>>,
    phi_params: &BTreeSet<ValueId>,
    offset_from_sites: &[(ValueId, ValueId)],
    container_write_edges: &[(ValueId, Vec<u32>, ValueId, Vec<u32>)],
) -> bool {
    if !phi_params.is_empty() {
        let incoming = collect_block_param_incoming(func, phi_params);
        for &phi in phi_params {
            let Some(args) = incoming.get(&phi) else {
                return false;
            };
            if args.is_empty() || args.iter().any(|inc| !deferred_vals.contains(inc)) {
                return false;
            }
        }
    }
    if !offset_from_sites.is_empty() {
        // When any `ptr_offset_from` consumes deferred pointers, every write back into a local
        // struct container field must preserve the destination slot's byte-pointer origin so reads
        // out of the container cannot silently carry an untracked `$b` origin.
        for (dst_val, dst_path, written_val, written_path) in container_write_edges {
            let Some(dst_srcs) = container_origin_srcs.get(&(*dst_val, dst_path.clone())) else {
                return false;
            };
            let written_srcs = if written_path.is_empty() {
                origin_srcs.get(written_val)
            } else {
                container_origin_srcs.get(&(*written_val, written_path.clone()))
            };
            let Some(written_srcs) = written_srcs else {
                return false;
            };
            if dst_srcs.is_empty() || written_srcs.is_empty() {
                return false;
            }
            for &sw in written_srcs {
                for &sd in dst_srcs {
                    if !same_js_byte_ptr_origin(func, table, interns, sw, sd) {
                        return false;
                    }
                }
            }
        }
    }
    for &(lhs, rhs) in offset_from_sites {
        if !deferred_vals.contains(&lhs) || !deferred_vals.contains(&rhs) {
            return false;
        }
        let (Some(lhs_srcs), Some(rhs_srcs)) = (origin_srcs.get(&lhs), origin_srcs.get(&rhs))
        else {
            return false;
        };
        if lhs_srcs.is_empty() || rhs_srcs.is_empty() {
            return false;
        }
        for &sa in lhs_srcs {
            for &sb in rhs_srcs {
                if !same_js_byte_ptr_origin(func, table, interns, sa, sb) {
                    return false;
                }
            }
        }
    }
    true
}

/// Collects every incoming edge argument supplying each block parameter in `wanted`.
fn collect_block_param_incoming(
    func: &Func,
    wanted: &BTreeSet<ValueId>,
) -> BTreeMap<ValueId, Vec<ValueId>> {
    let mut out: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut record = |target: &mires_jir_ssa::repr::BlockTarget| {
        let params = &func.blocks[target.block].params;
        for (&param, &arg) in params.iter().zip(target.args.iter()) {
            if wanted.contains(&param) {
                out.entry(param).or_default().push(arg);
            }
        }
    };
    for block in &func.blocks {
        match &block.term {
            RTerm::Goto(target) => record(target),
            RTerm::Switch { cases, default, .. } => {
                for case in cases {
                    record(&case.target);
                }
                record(default);
            }
            RTerm::Invoke { normal, unwind, .. } => {
                record(normal);
                record(unwind);
            }
            RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
        }
    }
    out
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BytePtrPathStep {
    Deref,
    Field { variant: Option<u32>, field: u32 },
}

fn find_def_op(func: &Func, v: ValueId) -> Option<&mires_jir_ssa::repr::Op> {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return Some(op);
            }
        }
    }
    None
}

fn peel_identity_byte_ptr(func: &Func, table: &TypeTable, mut v: ValueId) -> ValueId {
    let mut seen = BTreeSet::new();
    while seen.insert(v) {
        let Some(op) = find_def_op(func, v) else {
            break;
        };
        let cur_ty = func.values[v].ty;
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Aggregate { fields, .. } if fields.len() == 1 => {
                if table.peeled(cur_ty) == table.peeled(func.values[fields[0]].ty) {
                    v = fields[0];
                } else {
                    break;
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                let transparent = table
                    .field(base_ty, *variant, *field)
                    .is_some_and(|fd| fd.key == FieldKey::Transparent);
                if transparent {
                    v = *base;
                } else {
                    break;
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => v = *inner,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v: inner,
                from,
                to,
            } => {
                let fp = table.peeled(*from);
                let tp = table.peeled(*to);
                let same_raw = value::is_raw(table, fp)
                    && value::is_raw(table, tp)
                    && value::pointee_of(table, fp)
                        .zip(value::pointee_of(table, tp))
                        .is_some_and(|(a, b)| table.peeled(a) == table.peeled(b));
                if fp == tp || same_raw {
                    v = *inner;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    v
}

/// Resolves `val` to a canonical `(entry_shared_ref_param, steps)` path whose leaf value is
/// provably immutable throughout `func` (shared `&T` parameter, no `UnsafeCell` or union along
/// the path, and no mutating op directly rooted at the parameter).
fn canonical_immutable_shared_field_path(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    val: ValueId,
) -> Option<(ValueId, Vec<BytePtrPathStep>)> {
    let mut rev_steps = Vec::new();
    let mut cur = peel_identity_byte_ptr(func, table, val);
    let mut seen = BTreeSet::new();
    while seen.insert(cur) {
        let Some(op) = find_def_op(func, cur) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => {
                cur = peel_identity_byte_ptr(func, table, *inner);
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                let transparent = table
                    .field(base_ty, *variant, *field)
                    .is_some_and(|fd| fd.key == FieldKey::Transparent);
                if !transparent {
                    rev_steps.push(BytePtrPathStep::Field {
                        variant: *variant,
                        field: *field,
                    });
                }
                cur = peel_identity_byte_ptr(func, table, *base);
            }
            OpKind::Deref(ptr) => {
                let ptr_root = peel_identity_byte_ptr(func, table, *ptr);
                if let Some(view_op) = find_def_op(func, ptr_root) {
                    if let OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Value(rv),
                        path,
                        mutable: false,
                    } = &view_op.kind
                    {
                        let mut view_steps = Vec::new();
                        let mut walk_ty = func.values[*rv].ty;
                        let mut active_variant: Option<u32> = None;
                        for proj in path {
                            match *proj {
                                Proj::Deref => {
                                    walk_ty = value::pointee_of(table, table.peeled(walk_ty))?;
                                    active_variant = None;
                                    view_steps.push(BytePtrPathStep::Deref);
                                }
                                Proj::Downcast { variant: v_idx } => {
                                    active_variant = Some(v_idx);
                                }
                                Proj::Field { field: f_idx, .. } => {
                                    let fd = table.field(walk_ty, active_variant, f_idx)?;
                                    if fd.key != FieldKey::Transparent {
                                        view_steps.push(BytePtrPathStep::Field {
                                            variant: active_variant,
                                            field: f_idx,
                                        });
                                    }
                                    walk_ty = fd.ty;
                                    active_variant = None;
                                }
                                Proj::Index(_)
                                | Proj::ConstantIndex { .. }
                                | Proj::Subslice { .. } => {
                                    return None;
                                }
                            }
                        }
                        for step in view_steps.into_iter().rev() {
                            rev_steps.push(step);
                        }
                        cur = peel_identity_byte_ptr(func, table, *rv);
                        continue;
                    }
                }
                rev_steps.push(BytePtrPathStep::Deref);
                cur = ptr_root;
            }
            _ => return None,
        }
    }
    if rev_steps.is_empty() || !func.blocks[RBlockId(0)].params.contains(&cur) {
        return None;
    }
    rev_steps.reverse();
    let steps = rev_steps;
    if !matches!(steps.first(), Some(BytePtrPathStep::Deref)) {
        return None;
    }
    // Verify forward along `steps`: every deref is through a shared immutable `&T` reference and
    // no type along the path is an `UnsafeCell` or union.
    let mut ty = func.values[cur].ty;
    let ty_is_clean = |t: TypeId| -> bool {
        if table.crosses_transparent_union(t) {
            return false;
        }
        for cand in [t, table.peeled(t)] {
            if let Some(desc) = table.get(cand) {
                if crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
                    || matches!(
                        desc.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }
                    )
                {
                    return false;
                }
            }
        }
        true
    };
    if !ty_is_clean(ty) {
        return None;
    }
    for step in &steps {
        match *step {
            BytePtrPathStep::Deref => {
                let Some(TypeKind::Reference {
                    mutable: false,
                    pointee,
                }) = value::kind(table, table.peeled(ty))
                else {
                    return None;
                };
                ty = *pointee;
            }
            BytePtrPathStep::Field { variant, field } => {
                // Skip through transparent newtype wrappers when locating the recorded field.
                let mut field_ty = None;
                let mut probe = ty;
                for _ in 0..8 {
                    if !ty_is_clean(probe) {
                        return None;
                    }
                    if let Some(fd) = table.field(probe, variant, field) {
                        if fd.key != FieldKey::Transparent {
                            field_ty = Some(fd.ty);
                            break;
                        }
                    }
                    let peeled = table.peeled(probe);
                    if peeled == probe {
                        break;
                    }
                    probe = peeled;
                }
                ty = field_ty?;
            }
        }
        if !ty_is_clean(ty) {
            return None;
        }
    }
    // Belt-and-suspenders: ensure no direct mutating op in `func` targets `cur` or a deref of it.
    let mut root_aliases = BTreeSet::from([cur]);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Copy(u) | OpKind::Move(u) | OpKind::Deref(u)
                    if root_aliases.contains(u) =>
                {
                    if let Some(r) = op.result {
                        root_aliases.insert(r);
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                    if root_aliases.contains(base) =>
                {
                    return None;
                }
                OpKind::StoreThrough { ptr, .. } if root_aliases.contains(ptr) => return None,
                OpKind::BorrowView {
                    root: Root::Value(rv),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(rv),
                    mutable: true,
                    ..
                } if root_aliases.contains(rv) => return None,
                _ => {}
            }
        }
    }
    Some((cur, steps))
}

/// True iff byte-pointer SSA values `a` and `b` are provably identical JS values (`===`) at
/// runtime (same SSA origin after identity peels, or identical non-`UnsafeCell` field loads from
/// the same shared `&T` entry parameter).
fn same_js_byte_ptr_origin(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    a: ValueId,
    b: ValueId,
) -> bool {
    if peel_identity_byte_ptr(func, table, a) == peel_identity_byte_ptr(func, table, b) {
        return true;
    }
    match (
        canonical_immutable_shared_field_path(func, table, interns, a),
        canonical_immutable_shared_field_path(func, table, interns, b),
    ) {
        (Some(pa), Some(pb)) => pa == pb,
        _ => false,
    }
}

struct PeeledStepRef<'a> {
    before_base: Vec<Expr>,
    base: &'a Expr,
    after_base: Vec<Expr>,
    deltas: Vec<Expr>,
    wrapping_width: Option<u64>,
}

const SAFE_OFFSET_LIMIT: f64 = 4_503_599_627_370_495.0;

fn const_int_f64(expr: &Expr) -> Option<f64> {
    let n = match expr {
        Expr::Num(n) => *n,
        Expr::Unary(UnOp::Neg, inner) => match inner.as_ref() {
            Expr::Num(n) => -*n,
            _ => return None,
        },
        _ => return None,
    };
    (n.is_finite() && n.fract() == 0.0).then_some(n)
}

fn add_elem_deltas(a: Expr, b: Expr) -> Expr {
    if is_zero_num(&b) {
        return a;
    }
    if is_zero_num(&a) {
        return b;
    }
    if let (Some(x), Some(y)) = (const_int_f64(&a), const_int_f64(&b)) {
        if (x + y).abs() <= SAFE_OFFSET_LIMIT {
            return jsast::num(x + y);
        }
    }
    jsast::binary(BinOp::Add, a, b)
}

fn peel_member_off_adds(expr: &Expr, base_obj: &Expr) -> Option<Vec<Expr>> {
    let mut deltas = Vec::new();
    let mut cur = expr;
    for _ in 0..16 {
        match cur {
            Expr::Binary(BinOp::Add, lhs, rhs) => {
                deltas.push((**rhs).clone());
                cur = lhs;
            }
            Expr::Binary(BinOp::Sub, lhs, rhs) => {
                deltas.push(jsast::unary(UnOp::Neg, (**rhs).clone()));
                cur = lhs;
            }
            Expr::Member(obj, prop) if prop == OFF && obj.as_ref() == base_obj => {
                if deltas.is_empty() {
                    return None;
                }
                deltas.reverse();
                return Some(deltas);
            }
            _ => return None,
        }
    }
    None
}

fn match_ident_binding_in_prefix<'a>(
    prefix: &'a [Expr],
    ident: &str,
    deltas: &[Expr],
) -> Option<(Vec<Expr>, &'a Expr, Vec<Expr>)> {
    let bind_idx = prefix.iter().rposition(|e| {
        matches!(
            e,
            Expr::Assign(AssignTarget::Ident(lhs), _) if lhs == ident
        )
    })?;
    let Expr::Assign(_, rhs) = &prefix[bind_idx] else {
        return None;
    };
    if prefix[..bind_idx]
        .iter()
        .any(|e| expr_mentions_ident(e, ident))
        || prefix[bind_idx + 1..]
            .iter()
            .any(|e| expr_mentions_ident(e, ident))
        || deltas.iter().any(|d| expr_mentions_ident(d, ident))
    {
        return None;
    }
    Some((
        prefix[..bind_idx].to_vec(),
        rhs.as_ref(),
        prefix[bind_idx + 1..].to_vec(),
    ))
}

fn match_world2_ptr_guard(expr: &Expr) -> Option<&Expr> {
    let Expr::Binary(BinOp::And, lhs, rhs) = expr else {
        return None;
    };
    let Expr::Binary(BinOp::StrictEq, ty_e, str_e) = lhs.as_ref() else {
        return None;
    };
    let Expr::Unary(UnOp::TypeOf, p1) = ty_e.as_ref() else {
        return None;
    };
    if !matches!(str_e.as_ref(), Expr::Str(s) if s == "number") {
        return None;
    }
    let Expr::Binary(BinOp::Lt, or_e, zero_e) = rhs.as_ref() else {
        return None;
    };
    if !is_zero_num(zero_e) {
        return None;
    }
    let Expr::Binary(BinOp::BitOr, p2, zero2) = or_e.as_ref() else {
        return None;
    };
    if !is_zero_num(zero2) || p1.as_ref() != p2.as_ref() {
        return None;
    }
    Some(p1.as_ref())
}

fn match_world2_offset_expr(
    expr: &Expr,
    base: &Expr,
    delta: &Expr,
    expected_width: Option<u64>,
) -> bool {
    let Expr::Binary(BinOp::UShr, add_e, zero_e) = expr else {
        return false;
    };
    if !is_zero_num(zero_e) {
        return false;
    }
    let Expr::Binary(BinOp::Add, p_in, scaled_e) = add_e.as_ref() else {
        return false;
    };
    if p_in.as_ref() != base {
        return false;
    }
    let width_ok = |w: f64| {
        let wi = w as u64;
        matches!(wi, 2 | 4 | 8) && w == wi as f64 && expected_width.is_none_or(|ew| ew == wi)
    };
    match scaled_e.as_ref() {
        Expr::Call(callee, args) if args.len() == 2 => {
            if !matches!(
                callee.as_ref(),
                Expr::Member(obj, prop) if matches!(obj.as_ref(), Expr::Ident(m) if m == "Math") && prop == "imul"
            ) {
                return false;
            }
            let (Some(a0), Some(a1)) = (args[0].as_value(), args[1].as_value()) else {
                return false;
            };
            a0 == delta && matches!(a1, Expr::Num(w) if width_ok(*w))
        }
        Expr::Num(scaled) => {
            let Some(d) = const_int_f64(delta) else {
                return false;
            };
            if d == 0.0 {
                *scaled == 0.0
            } else if let Some(ew) = expected_width {
                *scaled == d * (ew as f64)
            } else {
                [2.0, 4.0, 8.0].iter().any(|w| *scaled == d * w)
            }
        }
        _ => false,
    }
}

fn peel_unscale_offset_step<'a>(
    expr: &'a Expr,
    expected_width: Option<u64>,
) -> Option<PeeledStepRef<'a>> {
    // 1. Wrapping offset: `__rt.offset(base, delta, width)` (size 2, 4, or 8).
    if let Expr::Call(callee, args) = expr {
        if match_shim_member(callee) == Some(ShimHelper::Offset) && args.len() == 3 {
            let base = args[0].as_value()?;
            let delta = args[1].as_value()?;
            let Expr::Num(w) = args[2].as_value()? else {
                return None;
            };
            let width = match *w as u64 {
                2 if *w == 2.0 => 2,
                4 if *w == 4.0 => 4,
                8 if *w == 8.0 => 8,
                _ => return None,
            };
            if expected_width.is_some_and(|ew| ew != width) {
                return None;
            }
            return Some(PeeledStepRef {
                before_base: Vec::new(),
                base,
                after_base: Vec::new(),
                deltas: vec![delta.clone()],
                wrapping_width: Some(width),
            });
        }
    }

    let (prefix, tail) = peel_seq_ref(expr);

    // 1.5. World-2 guarded offset from `ptr_add_raw`:
    //      `(prefix..., typeof p === "number" && (p | 0) < 0 ? ((p + delta) >>> 0) : w1_offset)`.
    if let Expr::Cond(cond, then_e, else_e) = tail {
        if let Some(w2_base) = match_world2_ptr_guard(cond) {
            if let Some(inner) = peel_unscale_offset_step(else_e, expected_width) {
                if inner.before_base.is_empty()
                    && inner.after_base.is_empty()
                    && inner.wrapping_width.is_none()
                    && inner.base == w2_base
                    && inner.deltas.len() == 1
                    && match_world2_offset_expr(then_e, w2_base, &inner.deltas[0], expected_width)
                {
                    if let Expr::Ident(base_var) = w2_base {
                        if let Some((before_base, base_rhs, after_base)) =
                            match_ident_binding_in_prefix(prefix, base_var, &inner.deltas)
                        {
                            return Some(PeeledStepRef {
                                before_base,
                                base: base_rhs,
                                after_base,
                                deltas: inner.deltas,
                                wrapping_width: None,
                            });
                        }
                    }
                    return Some(PeeledStepRef {
                        before_base: Vec::new(),
                        base: w2_base,
                        after_base: prefix.to_vec(),
                        deltas: inner.deltas,
                        wrapping_width: None,
                    });
                }
            }
        }
    }

    // 2. Zero-guarded offset: `(prefix..., c === 0 ? base : { $b: base.$b, $o: base.$o + c })`.
    if let Expr::Cond(cond, then_e, else_e) = tail {
        if let Expr::Binary(BinOp::StrictEq, lhs, rhs) = cond.as_ref() {
            let c_cmp = if is_zero_num(rhs) {
                lhs.as_ref()
            } else if is_zero_num(lhs) {
                rhs.as_ref()
            } else {
                return None;
            };
            let slot = parse_slot_literal(else_e)?;
            if !matches!(slot.kind, SlotLiteralKind::Plain) || !slot.extras_droppable {
                return None;
            }
            let Expr::Member(buf_obj, buf_prop) = slot.buf else {
                return None;
            };
            if buf_prop != BUF || buf_obj.as_ref() != then_e.as_ref() {
                return None;
            }
            let Expr::Binary(BinOp::Add, off_lhs, off_rhs) = slot.off else {
                return None;
            };
            let Expr::Member(off_obj, off_prop) = off_lhs.as_ref() else {
                return None;
            };
            if off_prop != OFF || off_obj.as_ref() != then_e.as_ref() || off_rhs.as_ref() != c_cmp {
                return None;
            }
            let deltas = vec![c_cmp.clone()];
            if let Expr::Ident(base_var) = then_e.as_ref() {
                if let Some((before_base, base_rhs, after_base)) =
                    match_ident_binding_in_prefix(prefix, base_var, &deltas)
                {
                    return Some(PeeledStepRef {
                        before_base,
                        base: base_rhs,
                        after_base,
                        deltas,
                        wrapping_width: None,
                    });
                }
            }
            return Some(PeeledStepRef {
                before_base: Vec::new(),
                base: then_e.as_ref(),
                after_base: prefix.to_vec(),
                deltas,
                wrapping_width: None,
            });
        }
    }

    // 3. Unconditional offset slot literal: `(prefix..., { $b: base.$b, $o: base.$o + c1 [+ c2 ...] })`.
    if let Some(slot) = parse_slot_literal(tail) {
        if matches!(slot.kind, SlotLiteralKind::Plain) && slot.extras_droppable {
            if let Expr::Member(buf_obj, buf_prop) = slot.buf {
                if buf_prop == BUF {
                    if let Some(deltas) = peel_member_off_adds(slot.off, buf_obj.as_ref()) {
                        if let Expr::Ident(base_var) = buf_obj.as_ref() {
                            if let Some((before_base, base_rhs, after_base)) =
                                match_ident_binding_in_prefix(prefix, base_var, &deltas)
                            {
                                return Some(PeeledStepRef {
                                    before_base,
                                    base: base_rhs,
                                    after_base,
                                    deltas,
                                    wrapping_width: None,
                                });
                            }
                        }
                        return Some(PeeledStepRef {
                            before_base: Vec::new(),
                            base: buf_obj.as_ref(),
                            after_base: prefix.to_vec(),
                            deltas,
                            wrapping_width: None,
                        });
                    }
                }
            }
        }
    }

    None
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
            let raw = le_byte_load_i32(buf, off, base_k, mask_bytes);
            if signed || int32_only {
                raw.into_expr()
            } else {
                raw.into_u32_expr()
            }
        }
        _ => unreachable!("le_byte_load_32 only accepts 16 or 32 bits, got {bits}"),
    }
}

fn le_byte_load_i32(
    buf: &Expr,
    off: &Expr,
    base_k: u64,
    mask_bytes: bool,
) -> super::super::i64_pair::Int32Expr {
    let byte_at = |k: u64, mask: bool| {
        let idx = jsast::index(buf.clone(), offset_plus(off, base_k + k));
        if mask {
            jsast::binary(BinOp::BitAnd, idx, jsast::num(255))
        } else {
            idx
        }
    };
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
    super::super::i64_pair::Int32Expr::bit_or(lo24, jsast::binary(BinOp::Shl, b3, jsast::num(24)))
}

/// Inline little-endian bitwise load of a 64-bit integer as signed-`Int32` `(lo, hi)` pair.
pub(in super::super) fn le_byte_load_64_pair(
    buf: &Expr,
    off: &Expr,
    mask_bytes: bool,
) -> super::super::i64_pair::I64PairExpr {
    super::super::i64_pair::I64PairExpr::new(
        le_byte_load_i32(buf, off, 0, mask_bytes),
        le_byte_load_i32(buf, off, 4, mask_bytes),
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
    let may_raw_alloc = cx.ptr_may_be_raw_alloc_of_expr(ptr_id);
    flat_byte_buf_guard_at(
        cx,
        ptr_id,
        buf_var,
        off_var,
        width,
        allow_i8,
        None,
        may_raw_alloc,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared flat byte-buffer guard with optional signed byte delta and raw-alloc flag"
)]
fn flat_byte_buf_guard_at(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
    allow_i8: bool,
    byte_delta: Option<&Expr>,
    may_raw_alloc: bool,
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
    let off_bounds = flat_off_bounds_check(off_var, &off_id, &buf_id, width, byte_delta);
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

fn flat_off_bounds_check(
    off_var: &str,
    off_id: &Expr,
    buf_id: &Expr,
    width: u64,
    byte_delta: Option<&Expr>,
) -> Expr {
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let base_nonneg = and(
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, off_id.clone()),
            jsast::string("number"),
        ),
        jsast::binary(BinOp::Ge, off_id.clone(), jsast::num(0)),
    );
    let checked_base = match byte_delta {
        Some(delta) if !is_zero_num(delta) => and(
            base_nonneg,
            jsast::binary(
                BinOp::Ge,
                jsast::assign(
                    AssignTarget::ident(off_var),
                    jsast::binary(BinOp::Add, off_id.clone(), delta.clone()),
                ),
                jsast::num(0),
            ),
        ),
        _ => base_nonneg,
    };
    and(
        checked_base,
        jsast::binary(
            BinOp::Le,
            offset_plus(off_id, width),
            jsast::member(buf_id.clone(), "length"),
        ),
    )
}

/// Narrower variant of [`flat_byte_buf_guard_at`] accepting `Uint8Array` (unsigned 0..255) and,
/// when raw allocations may reach `ptr_id`, non-fresh unsigned 1-byte raw heap `Array`s
/// (`es === 1 && !fresh && sk !== "i8" && regions === undefined`) so raw byte-slab scalar writes
/// inline directly without allocating `_scalar_view` Proxies.
fn flat_u8_ta_guard_at(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
    byte_delta: Option<&Expr>,
    may_raw_alloc: bool,
) -> Expr {
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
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
    let off_bounds = flat_off_bounds_check(off_var, &off_id, &buf_id, width, byte_delta);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::plan::Plan;
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::{OptimizerConfig, Opts, Profile};
    use mires_jir_ssa::repr::{Carrier, Func, Op, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor};

    fn mk_desc(
        id: u128,
        kind: TypeKind,
        size: u64,
        pointer_form: Option<PointerForm>,
    ) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                int,
                is_indirect: false,
                needs_clone: false,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR and Node.js test covering inline and named cast offset chains, all scalar widths, and slow fallbacks"
    )]
    fn unscale_scalar_ptroffset_chains_fuse_inline_and_named_casts_in_node() {
        let mut interns = Interns::new();
        let sym_read = interns.intern_str("read_via_copy");
        let sym_write = interns.intern_str("write_via_move");
        let sym_arith_off = interns.intern_str("arith_offset");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_u16 = TypeId(3);
        let t_i16 = TypeId(4);
        let t_u32 = TypeId(5);
        let t_i32 = TypeId(6);
        let t_u64 = TypeId(7);
        let t_i64 = TypeId(8);
        let t_ptr_u8 = TypeId(9);
        let t_ptr_u32 = TypeId(12);
        let t_ptr_u64 = TypeId(14);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, None));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            None,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            2,
            None,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            },
            2,
            None,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            None,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            None,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            None,
        ));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W64,
            },
            8,
            None,
        ));
        for (id, pointee) in [
            (9, t_u8),
            (10, t_u16),
            (11, t_i16),
            (12, t_u32),
            (13, t_i32),
            (14, t_u64),
            (15, t_i64),
        ] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                4,
                Some(PointerForm::Slot),
            ));
        }

        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let lower_fn = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let abi = |parameters: u16| AbiSignature {
            parameters,
            ..AbiSignature::default()
        };
        let const_neg1 = || {
            OpKind::Const(ConstTree::Scalar {
                bits: u32::MAX as u128,
                bytes: 4,
            })
        };

        // 1. Inline hashbrown pattern: `ctrl.cast::<u32>().offset(-idx).offset(-1).read_via_copy()`
        //    and `write_via_move(..., val)`.
        let f_bucket_read = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_i32],
                result: t_u32,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),  // 0: ctrl
                vdef(t_i32),     // 1: neg_idx
                vdef(t_ptr_u32), // 2: cast
                vdef(t_ptr_u32), // 3: off1 = cast.offset(neg_idx)
                vdef(t_i32),     // 4: -1
                vdef(t_ptr_u32), // 5: off2 = off1.offset(-1)
                vdef(t_u32),     // 6: read
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(2),
                            r: ValueId(1),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(4), const_neg1()),
                    mk_op(
                        Some(5),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(4),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::Intrinsic {
                            name: sym_read,
                            types: vec![t_u32],
                            fallback: None,
                            args: vec![ValueId(5)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(6))),
            }]),
        };

        let f_bucket_write = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_i32, t_u32],
                result: t_unit,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),  // 0: ctrl
                vdef(t_i32),     // 1: neg_idx
                vdef(t_u32),     // 2: val
                vdef(t_ptr_u32), // 3: cast
                vdef(t_ptr_u32), // 4: off1
                vdef(t_i32),     // 5: -1
                vdef(t_ptr_u32), // 6: off2
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), const_neg1()),
                    mk_op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_write,
                            types: vec![t_u32],
                            fallback: None,
                            args: vec![ValueId(6), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        // 2. Named (non-inline, multi-use) `let p = ctrl.cast::<u32>()`:
        //    reads `p.offset(d1).offset(-1)` AND writes `p.offset(d2).offset(-1)`!
        //    `p` must be elided (no eager unscale_scalar at def), both ops inline LE fast paths.
        let f_named_cast_rw = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 3,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_i32, t_i32],
                result: t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),  // 0: ctrl
                vdef(t_i32),     // 1: d1
                vdef(t_i32),     // 2: d2
                vdef(t_ptr_u32), // 3: p (multi-use -> non-inline!)
                vdef(t_ptr_u32), // 4: p.offset(d1)
                vdef(t_i32),     // 5: -1
                vdef(t_ptr_u32), // 6: p.offset(d1).offset(-1)
                vdef(t_u32),     // 7: read val
                vdef(t_ptr_u32), // 8: p.offset(d2)
                vdef(t_i32),     // 9: -1
                vdef(t_ptr_u32), // 10: p.offset(d2).offset(-1)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), const_neg1()),
                    mk_op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(7), OpKind::Deref(ValueId(6))),
                    mk_op(
                        Some(8),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(2),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(9), const_neg1()),
                    mk_op(
                        Some(10),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(8),
                            r: ValueId(9),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(10),
                            v: ValueId(7),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(7))),
            }]),
        };

        // 3. Wrapping `arith_offset` + positive offset on `u64` (`ctrl.cast::<u64>().wrapping_offset(idx)`).
        let f_wrap_u64 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 4,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_i32],
                result: t_u64,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),  // 0: ctrl
                vdef(t_i32),     // 1: delta
                vdef(t_ptr_u64), // 2: cast
                vdef(t_ptr_u64), // 3: arith_offset
                vdef(t_u64),     // 4: Deref
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u64,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Intrinsic {
                            name: sym_arith_off,
                            types: vec![t_u64],
                            fallback: None,
                            args: vec![ValueId(2), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(Some(4), OpKind::Deref(ValueId(3))),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };

        // 4. Fail-closed: non-inline intermediate offset `let b = p.offset(d)` used for BOTH
        //    read and write -> `p` MUST NOT be elided to `undefined` (would crash on `p.$b`).
        let f_named_offset_rw = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 5,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_i32, t_u32],
                result: t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),  // 0: ctrl
                vdef(t_i32),     // 1: delta
                vdef(t_u32),     // 2: new_val
                vdef(t_ptr_u32), // 3: p
                vdef(t_ptr_u32), // 4: b = p.offset(delta) (2 uses -> non-inline!)
                vdef(t_u32),     // 5: old = *b
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), OpKind::Deref(ValueId(4))),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(4),
                            v: ValueId(2),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };

        // 5. Signed `i16`, unsigned `u16`, signed `i32`, signed `i64` offset reads/writes via AST API.
        let summary = ItemSummary::synthetic_available(JsName::from("offset_ast_test"), None);
        let plan = Plan::default();
        let mut cx = JsCx::new(
            &f_bucket_read,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        cx.env.byte_views = ByteViewPlan::ProxyFreeElideScalar;
        let mk_unscale = |width: f64, kind: &str| {
            shim_call(
                ShimHelper::UnscaleScalar,
                vec![
                    jsast::id("p"),
                    jsast::num(width),
                    jsast::arrow(vec![], jsast::num(0)),
                    jsast::string(kind),
                ],
            )
        };
        let off_ptr = |cx: &mut JsCx<'_>, pointee: TypeId, width: f64, kind: &str, d: Expr| {
            let base = mk_unscale(width, kind);
            cx.ptr_add(pointee, base, d)
        };
        let p_i16 = off_ptr(&mut cx, t_i16, 2.0, "i16", jsast::id("d"));
        let r_i16 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_i16));
        let p_u16 = off_ptr(&mut cx, t_u16, 2.0, "u16", jsast::id("d"));
        let r_u16 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_u16));
        let p_i32 = off_ptr(&mut cx, t_i32, 4.0, "i32", jsast::id("d"));
        let r_i32 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_i32));
        let p_i64 = off_ptr(&mut cx, t_i64, 8.0, "i64", jsast::id("d"));
        let r_i64 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_i64));
        let p_wrap_u64 = cx.ptr_wrapping_add(t_u64, mk_unscale(8.0, "u64"), jsast::id("d"));
        let r_wrap_u64 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_wrap_u64));
        assert!(
            r_wrap_u64.contains("<< 24") && r_wrap_u64.contains("__rt.offset("),
            "inline wrapping u64 load must inline LE load with __rt.offset fallback:\n{r_wrap_u64}"
        );
        let pw_i16 = off_ptr(&mut cx, t_i16, 2.0, "i16", jsast::id("d"));
        let w_i16 = jsast::stmt_to_string(&Stmt::Block(
            cx.try_inline_unscale_scalar_write(t_i16, &pw_i16, &jsast::id("val"))
                .expect("i16 offset write"),
        ));
        let pw_i64 = off_ptr(&mut cx, t_i64, 8.0, "i64", jsast::id("d"));
        let w_i64 = jsast::stmt_to_string(&Stmt::Block(
            cx.try_inline_unscale_scalar_write(t_i64, &pw_i64, &jsast::id("val"))
                .expect("i64 offset write"),
        ));
        let cx_temps = cx.temps().join(", ");

        let js_bucket_read = lower_fn("bucket_read", &f_bucket_read);
        let js_bucket_write = lower_fn("bucket_write", &f_bucket_write);
        let js_named_cast_rw = lower_fn("named_cast_rw", &f_named_cast_rw);
        let js_wrap_u64 = lower_fn("wrap_u64", &f_wrap_u64);
        let js_named_offset_rw = lower_fn("named_offset_rw", &f_named_offset_rw);

        assert!(
            js_bucket_read.contains("<< 24") && js_bucket_read.contains("Uint8Array"),
            "bucket_read must inline LE u32 load:\n{js_bucket_read}"
        );
        assert!(
            js_bucket_write.contains(">>> 24") && js_bucket_write.contains("Uint8Array"),
            "bucket_write must inline LE u32 store:\n{js_bucket_write}"
        );
        assert!(
            js_named_cast_rw.contains("<< 24") && js_named_cast_rw.contains(">>> 24"),
            "named_cast_rw must inline both read and write through non-inline cast:\n{js_named_cast_rw}"
        );
        assert!(
            js_named_offset_rw.contains("<< 24") && js_named_offset_rw.contains(">>> 24"),
            "named_offset_rw must inline both read and write through non-inline offset:\n{js_named_offset_rw}"
        );
        assert!(
            js_wrap_u64.contains("__rt.offset("),
            "non-inline arith_offset must preserve __rt.offset semantics:\n{js_wrap_u64}"
        );

        let script = format!(
            "{shim}\n\
             let unscaleCalls = 0;\n\
             const origUnscale = __rt.unscale_scalar;\n\
             __rt.unscale_scalar = (...args) => {{ unscaleCalls++; return origUnscale(...args); }};\n\
             let {cx_temps};\n\
             {js_bucket_read}\n\
             {js_bucket_write}\n\
             {js_named_cast_rw}\n\
             {js_wrap_u64}\n\
             {js_named_offset_rw}\n\
             const readI16 = (p, d) => {r_i16};\n\
             const readU16 = (p, d) => {r_u16};\n\
             const readI32 = (p, d) => {r_i32};\n\
             const readI64 = (p, d) => {r_i64};\n\
             const readWrapU64 = (p, d) => {r_wrap_u64};\n\
             const writeI16 = (p, d, val) => {w_i16};\n\
             const writeI64 = (p, d, val) => {w_i64};\n\
             // Hashbrown-shaped buffer: 4 u32 buckets followed by ctrl bytes at offset 16.\n\
             const buf = new Uint8Array(24);\n\
             const ctrl = {{ $b: buf, $o: 16 }};\n\
             unscaleCalls = 0;\n\
             bucket_write(ctrl, 0, 0x11223344);\n\
             bucket_write(ctrl, -1, 0x55667788);\n\
             bucket_write(ctrl, -2, 0x99aabbcc);\n\
             bucket_write(ctrl, -3, 0xddeeff00);\n\
             if (bucket_read(ctrl, 0) !== 0x11223344) throw new Error('bucket 0');\n\
             if (bucket_read(ctrl, -1) !== 0x55667788) throw new Error('bucket 1');\n\
             if (bucket_read(ctrl, -2) !== 0x99aabbcc) throw new Error('bucket 2');\n\
             if (bucket_read(ctrl, -3) !== 0xddeeff00) throw new Error('bucket 3');\n\
             // Named multi-use cast copies bucket 2 -> bucket 0 with ZERO unscale_scalar calls!\n\
             const copied = named_cast_rw(ctrl, -2, 0);\n\
             if (copied !== 0x99aabbcc) throw new Error('named_cast_rw ret');\n\
             if (bucket_read(ctrl, 0) !== 0x99aabbcc) throw new Error('named_cast_rw write');\n\
             // Named intermediate offset also executes with ZERO unscale_scalar calls on hot path!\n\
             const oldVal = named_offset_rw({{ $b: buf, $o: 16 }}, -1, 0x12345678);\n\
             if (oldVal !== 0x99aabbcc || bucket_read(ctrl, 0) !== 0x12345678) throw new Error('named_offset_rw');\n\
             // Wrapping u64 read at positive and negative offsets.\n\
             const u64buf = new Uint8Array(24);\n\
             writeI64({{ $b: u64buf, $o: 8 }}, 1, -0x0123456789abcdefn);\n\
             if (readI64({{ $b: u64buf, $o: 16 }}, 0) !== -0x0123456789abcdefn) throw new Error('i64');\n\
             if (readWrapU64({{ $b: u64buf, $o: 8 }}, 1) !== BigInt.asUintN(64, -0x0123456789abcdefn)) throw new Error('readWrapU64');\n\
             writeI16({{ $b: u64buf, $o: 6 }}, -2, -2);\n\
             if (readI16({{ $b: u64buf, $o: 6 }}, -2) !== -2) throw new Error('i16 neg');\n\
             if (readU16({{ $b: u64buf, $o: 6 }}, -2) !== 0xfffe) throw new Error('u16 neg');\n\
             if (readI32({{ $b: buf, $o: 16 }}, -1) !== (0x12345678 | 0)) throw new Error('i32 neg');\n\
             if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls on hot path, got ' + unscaleCalls);\n\
             // Fail-closed non-inline arith_offset still works cleanly.\n\
             if (wrap_u64({{ $b: u64buf, $o: 8 }}, 1) !== BigInt.asUintN(64, -0x0123456789abcdefn)) throw new Error('wrap_u64');\n\
             unscaleCalls = 0;\n\
             // Scaled Uint32Array via `scale_scalar` shares an ArrayBuffer Uint8Array view ->\n\
             // hits the fast LE path with ZERO unscale_scalar calls!\n\
             const u32src = new Uint32Array([0xaaaa1111, 0xbbbb2222, 0xcccc3333]);\n\
             const scaledEnd = __rt.scale_scalar({{ $b: u32src, $o: 3 }}, 4, 'u32');\n\
             if (bucket_read(scaledEnd, 0) !== 0xcccc3333) throw new Error('scaled fast 0');\n\
             if (bucket_read(scaledEnd, -2) !== 0xaaaa1111) throw new Error('scaled fast -2');\n\
             bucket_write(scaledEnd, -1, 0xdeadbeef);\n\
             if (u32src[1] !== 0xdeadbeef) throw new Error('scaled fast write');\n\
             if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar on scale_scalar TA, got ' + unscaleCalls);\n\
             // Scaled non-Uint8Array (`$s: 4` slot) MUST fall back cleanly to __rt.unscale_scalar.\n\
             const u32arr = [0x1111aaaa, 0x2222bbbb, 0x3333cccc];\n\
             const scaledArrEnd = __rt.scale({{ $b: u32arr, $o: 3 }}, 4);\n\
             if (bucket_read(scaledArrEnd, 0) !== 0x3333cccc) throw new Error('scaled fallback 0');\n\
             if (bucket_read(scaledArrEnd, -2) !== 0x1111aaaa) throw new Error('scaled fallback -2');\n\
             bucket_write(scaledArrEnd, -1, 0xfeedface);\n\
             if (u32arr[1] !== 0xfeedface) throw new Error('scaled write fallback');\n\
             if (unscaleCalls < 3) throw new Error('expected fallback calls, got ' + unscaleCalls);\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR and Node.js test verifying deferred unscale_scalar closure across local struct containers, BorrowView([Deref]), closed PHIs, same-origin ptr_offset_from, and adversarial fail-closed shapes"
    )]
    fn deferred_unscale_scalar_local_struct_phi_offset_from_and_fail_closed_in_node() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::types::{AdtMeta, FieldDescriptor};

        let mut interns = Interns::new();
        let sym_offset_from = interns.intern_str("ptr_offset_from");
        let sym_ptr = interns.intern_str("ptr");
        let sym_count = interns.intern_str("count");
        let sym_cur = interns.intern_str("cur");
        let sym_range = interns.intern_str("range");
        let sym_rem = interns.intern_str("rem");
        let sym_ctrl = interns.intern_str("ctrl");
        let sym_cursor = interns.intern_str("Cursor");
        let sym_range_ty = interns.intern_str("Range");
        let sym_iter_ty = interns.intern_str("Iter");
        let sym_table_ty = interns.intern_str("Table");

        let t_u8 = TypeId(2);
        let t_u32 = TypeId(5);
        let t_i32 = TypeId(6);
        let t_ptr_u8 = TypeId(9);
        let t_ptr_u32 = TypeId(12);
        let t_ptr_const_u32 = TypeId(16);
        let t_ref_u32 = TypeId(17);
        let t_ref_mut_u32 = TypeId(18);
        let t_cursor = TypeId(19);
        let t_range = TypeId(20);
        let t_iter = TypeId(21);
        let t_table = TypeId(22);
        let t_ref_table = TypeId(23);
        let t_ref_mut_table = TypeId(24);
        let t_ref_mut_range = TypeId(25);
        let t_ref_mut_cursor = TypeId(26);

        let mk_struct = |id: u128,
                         hash: u64,
                         name: mires_object::jir::interns::StrId,
                         fields: Vec<(mires_object::jir::interns::StrId, TypeId, u64)>,
                         size: u64| {
            let tid = TypeId(id);
            let field_descs: Vec<FieldDescriptor> = fields
                .into_iter()
                .map(|(fname, ty, offset)| FieldDescriptor {
                    key: FieldKey::Name(fname),
                    ty,
                    offset,
                })
                .collect();
            TypeDescriptor {
                id: tid,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 42,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name,
                        fields: field_descs.clone(),
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(
                    size,
                    std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                ),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: false,
                    peeled: tid,
                    transparent: None,
                    crosses_transparent_union: false,
                    enum_repr: None,
                    unsized_tail: None,
                    byte_element: false,
                    pointer_form: None,
                    fields: field_descs,
                },
            }
        };

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, None));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            None,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            None,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            None,
        ));
        interns.types.insert(mk_desc(
            9,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            4,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: true,
            },
            4,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            16,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            4,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            17,
            TypeKind::Reference {
                pointee: t_u32,
                mutable: false,
            },
            4,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            18,
            TypeKind::Reference {
                pointee: t_u32,
                mutable: true,
            },
            4,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_struct(
            19,
            101,
            sym_cursor,
            vec![(sym_ptr, t_ptr_u32, 0)],
            4,
        ));
        interns.types.insert(mk_struct(
            20,
            102,
            sym_range_ty,
            vec![(sym_count, t_u32, 0), (sym_cur, t_cursor, 4)],
            8,
        ));
        interns.types.insert(mk_struct(
            21,
            103,
            sym_iter_ty,
            vec![(sym_range, t_range, 0), (sym_rem, t_u32, 8)],
            12,
        ));
        interns.types.insert(mk_struct(
            22,
            104,
            sym_table_ty,
            vec![(sym_ctrl, t_ptr_u8, 0)],
            4,
        ));
        interns.types.insert(mk_desc(
            23,
            TypeKind::Reference {
                pointee: t_table,
                mutable: false,
            },
            4,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            24,
            TypeKind::Reference {
                pointee: t_table,
                mutable: true,
            },
            4,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            25,
            TypeKind::Reference {
                pointee: t_range,
                mutable: true,
            },
            4,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            26,
            TypeKind::Reference {
                pointee: t_cursor,
                mutable: true,
            },
            4,
            Some(PointerForm::Thin),
        ));

        let opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let lower_fn = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let abi = |parameters: u16| AbiSignature {
            parameters,
            ..AbiSignature::default()
        };
        let const_i32 = |n: i32| {
            OpKind::Const(ConstTree::Scalar {
                bits: (n as u32) as u128,
                bytes: 4,
            })
        };
        let const_u32 = |n: u32| {
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(n),
                bytes: 4,
            })
        };

        // 1. Positive closure test: local nested struct container (`Iter { range: Range { cur: Cursor { ptr } } }`)
        //    updated via `BorrowView([Deref, Field(1)])` + `StoreThrough`, `ptr_offset_from` against
        //    a second load of the same immutable `&Table.ctrl`, `BorrowView([Deref])` read, and
        //    destination write through a closed block-param PHI.
        let f_clone_iter = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ref_mut_table, t_ref_table, t_i32],
                result: t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_mut_table),  // 0: a (&mut Table)
                vdef(t_ref_table),      // 1: b (&Table)
                vdef(t_i32),            // 2: step (e.g. -1)
                vdef(t_table),          // 3: *b
                vdef(t_ptr_u8),         // 4: b.ctrl (load 1)
                vdef(t_ptr_u32),        // 5: cast 1
                vdef(t_cursor),         // 6: Cursor { ptr: v5 }
                vdef(t_u32),            // 7: 0u32
                vdef(t_range),          // 8: Range { count: 0, cur: v6 }
                vdef(t_iter),           // 9: Iter { range: v8, rem: 0 }
                vdef(t_ref_mut_range),  // 10: &mut iter.range
                vdef(t_range),          // 11: *v10
                vdef(t_cursor),         // 12: v11.cur
                vdef(t_ptr_u32),        // 13: v12.ptr
                vdef(t_i32),            // 14: -1
                vdef(t_ptr_u32),        // 15: v13.offset(-1)
                vdef(t_cursor),         // 16: Cursor { ptr: v15 }
                vdef(t_ref_mut_cursor), // 17: &mut (*v10).cur
                vdef(t_range),          // 18: *v10 (after update)
                vdef(t_cursor),         // 19: v18.cur
                vdef(t_ptr_u32),        // 20: v19.ptr
                vdef(t_ptr_u32),        // 21: elem = v20.offset(step) (multi-use -> non-inline)
                vdef(t_table),          // 22: *b (load 2)
                vdef(t_ptr_u8),         // 23: b.ctrl (load 2)
                vdef(t_ptr_const_u32),  // 24: cast 2 (*const u32)
                vdef(t_ptr_const_u32),  // 25: elem as *const u32
                vdef(t_i32),            // 26: dist = ptr_offset_from(v24, v25)
                vdef(t_i32),            // 27: -1
                vdef(t_ptr_u32),        // 28: elem.offset(-1)
                vdef(t_ref_u32),        // 29: BorrowView(v28, [Deref], false)
                vdef(t_u32),            // 30: val = *v29
                vdef(t_table),          // 31: *a
                vdef(t_ptr_u8),         // 32: a.ctrl
                vdef(t_ptr_u32),        // 33: cast 3
                vdef(t_i32),            // 34: 0i32
                vdef(t_i32),            // 35: -dist
                vdef(t_ptr_u32),        // 36: v33.offset(-dist)
                vdef(t_i32),            // 37: -1
                vdef(t_ptr_u32),        // 38: v36.offset(-1)
                vdef(t_ptr_u32),        // 39: BB1 phi dst_p
                vdef(t_ref_mut_u32),    // 40: BorrowView(v39, [Deref], true)
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![
                        mk_op(Some(3), OpKind::Deref(ValueId(1))),
                        mk_op(
                            Some(4),
                            OpKind::Field {
                                base: ValueId(3),
                                variant: None,
                                field: 0,
                            },
                        ),
                        mk_op(
                            Some(5),
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: ValueId(4),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                        mk_op(
                            Some(6),
                            OpKind::Aggregate {
                                ty: t_cursor,
                                variant: 0,
                                active_field: None,
                                fields: vec![ValueId(5)],
                            },
                        ),
                        mk_op(Some(7), const_u32(0)),
                        mk_op(
                            Some(8),
                            OpKind::Aggregate {
                                ty: t_range,
                                variant: 0,
                                active_field: None,
                                fields: vec![ValueId(7), ValueId(6)],
                            },
                        ),
                        mk_op(
                            Some(9),
                            OpKind::Aggregate {
                                ty: t_iter,
                                variant: 0,
                                active_field: None,
                                fields: vec![ValueId(8), ValueId(7)],
                            },
                        ),
                        mk_op(
                            Some(10),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(9)),
                                path: vec![Proj::Field {
                                    field: 0,
                                    ty: t_range,
                                }],
                                mutable: true,
                            },
                        ),
                        mk_op(Some(11), OpKind::Deref(ValueId(10))),
                        mk_op(
                            Some(12),
                            OpKind::Field {
                                base: ValueId(11),
                                variant: None,
                                field: 1,
                            },
                        ),
                        mk_op(
                            Some(13),
                            OpKind::Field {
                                base: ValueId(12),
                                variant: None,
                                field: 0,
                            },
                        ),
                        mk_op(Some(14), const_i32(-1)),
                        mk_op(
                            Some(15),
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l: ValueId(13),
                                r: ValueId(14),
                                ty: t_ptr_u32,
                            },
                        ),
                        mk_op(
                            Some(16),
                            OpKind::Aggregate {
                                ty: t_cursor,
                                variant: 0,
                                active_field: None,
                                fields: vec![ValueId(15)],
                            },
                        ),
                        mk_op(
                            Some(17),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(10)),
                                path: vec![
                                    Proj::Deref,
                                    Proj::Field {
                                        field: 1,
                                        ty: t_cursor,
                                    },
                                ],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::StoreThrough {
                                ptr: ValueId(17),
                                v: ValueId(16),
                            },
                        ),
                        mk_op(Some(18), OpKind::Deref(ValueId(10))),
                        mk_op(
                            Some(19),
                            OpKind::Field {
                                base: ValueId(18),
                                variant: None,
                                field: 1,
                            },
                        ),
                        mk_op(
                            Some(20),
                            OpKind::Field {
                                base: ValueId(19),
                                variant: None,
                                field: 0,
                            },
                        ),
                        mk_op(
                            Some(21),
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l: ValueId(20),
                                r: ValueId(2),
                                ty: t_ptr_u32,
                            },
                        ),
                        mk_op(Some(22), OpKind::Deref(ValueId(1))),
                        mk_op(
                            Some(23),
                            OpKind::Field {
                                base: ValueId(22),
                                variant: None,
                                field: 0,
                            },
                        ),
                        mk_op(
                            Some(24),
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: ValueId(23),
                                from: t_ptr_u8,
                                to: t_ptr_const_u32,
                            },
                        ),
                        mk_op(
                            Some(25),
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: ValueId(21),
                                from: t_ptr_u32,
                                to: t_ptr_const_u32,
                            },
                        ),
                        mk_op(
                            Some(26),
                            OpKind::Intrinsic {
                                name: sym_offset_from,
                                types: vec![t_u32],
                                fallback: None,
                                args: vec![ValueId(24), ValueId(25)],
                                track_caller: CallerLocation::None,
                            },
                        ),
                        mk_op(Some(27), const_i32(-1)),
                        mk_op(
                            Some(28),
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l: ValueId(21),
                                r: ValueId(27),
                                ty: t_ptr_u32,
                            },
                        ),
                        mk_op(
                            Some(29),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(28)),
                                path: vec![Proj::Deref],
                                mutable: false,
                            },
                        ),
                        mk_op(Some(30), OpKind::Deref(ValueId(29))),
                        mk_op(Some(31), OpKind::Deref(ValueId(0))),
                        mk_op(
                            Some(32),
                            OpKind::Field {
                                base: ValueId(31),
                                variant: None,
                                field: 0,
                            },
                        ),
                        mk_op(
                            Some(33),
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: ValueId(32),
                                from: t_ptr_u8,
                                to: t_ptr_u32,
                            },
                        ),
                        mk_op(Some(34), const_i32(0)),
                        mk_op(
                            Some(35),
                            OpKind::Binary {
                                op: BinaryOp::Sub,
                                l: ValueId(34),
                                r: ValueId(26),
                                ty: t_i32,
                            },
                        ),
                        mk_op(
                            Some(36),
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l: ValueId(33),
                                r: ValueId(35),
                                ty: t_ptr_u32,
                            },
                        ),
                        mk_op(Some(37), const_i32(-1)),
                        mk_op(
                            Some(38),
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l: ValueId(36),
                                r: ValueId(37),
                                ty: t_ptr_u32,
                            },
                        ),
                    ],
                    term: RTerm::Goto(BlockTarget {
                        block: RBlockId(1),
                        args: vec![ValueId(38)],
                    }),
                },
                RBlock {
                    params: vec![ValueId(39)],
                    plain_ops: vec![
                        mk_op(
                            Some(40),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(39)),
                                path: vec![Proj::Deref],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::StoreThrough {
                                ptr: ValueId(40),
                                v: ValueId(30),
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(ValueId(30))),
                },
            ]),
        };

        // 2. Fail-closed (a): open PHI mixing a deferred cast with a regular `*mut u32` parameter.
        let f_open_phi = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u32, t_ptr_u8, t_ptr_u32],
                result: t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_u32),     // 0: flag
                vdef(t_ptr_u8),  // 1: byte_ptr
                vdef(t_ptr_u32), // 2: raw_u32_ptr
                vdef(t_ptr_u32), // 3: cast
                vdef(t_ptr_u32), // 4: phi
                vdef(t_u32),     // 5: *phi
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    )],
                    term: RTerm::Switch {
                        scrut: ValueId(0),
                        scrut_ty: t_u32,
                        cases: vec![SwitchCase {
                            value: 0,
                            target: BlockTarget {
                                block: RBlockId(1),
                                args: vec![ValueId(2)],
                            },
                        }],
                        default: BlockTarget {
                            block: RBlockId(1),
                            args: vec![ValueId(3)],
                        },
                    },
                },
                RBlock {
                    params: vec![ValueId(4)],
                    plain_ops: vec![mk_op(Some(5), OpKind::Deref(ValueId(4)))],
                    term: RTerm::Return(Some(ValueId(5))),
                },
            ]),
        };

        // 3. Fail-closed (b): `ptr_offset_from` between casts of two DIFFERENT byte pointers
        //    (e.g. `b.ctrl` vs `c.ctrl` pointing into the same underlying buffer at different offsets).
        let f_diff_origin_offset_from = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 3,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ref_table, t_ref_table],
                result: t_i32,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_table),     // 0: b
                vdef(t_ref_table),     // 1: c
                vdef(t_table),         // 2: *b
                vdef(t_ptr_u8),        // 3: b.ctrl
                vdef(t_ptr_const_u32), // 4: cast b (multi-use -> non-inline)
                vdef(t_table),         // 5: *c
                vdef(t_ptr_u8),        // 6: c.ctrl
                vdef(t_ptr_const_u32), // 7: cast c
                vdef(t_u32),           // 8: *v4 (terminal access so only origin check rejects)
                vdef(t_i32),           // 9: ptr_offset_from(v4, v7)
                vdef(t_i32),           // 10: v8 as i32
                vdef(t_i32),           // 11: v9 + v10
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(Some(2), OpKind::Deref(ValueId(0))),
                    mk_op(
                        Some(3),
                        OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(3),
                            from: t_ptr_u8,
                            to: t_ptr_const_u32,
                        },
                    ),
                    mk_op(Some(5), OpKind::Deref(ValueId(1))),
                    mk_op(
                        Some(6),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(6),
                            from: t_ptr_u8,
                            to: t_ptr_const_u32,
                        },
                    ),
                    mk_op(Some(8), OpKind::Deref(ValueId(4))),
                    mk_op(
                        Some(9),
                        OpKind::Intrinsic {
                            name: sym_offset_from,
                            types: vec![t_u32],
                            fallback: None,
                            args: vec![ValueId(4), ValueId(7)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(10),
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: ValueId(8),
                            from: t_u32,
                            to: t_i32,
                        },
                    ),
                    mk_op(
                        Some(11),
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: ValueId(9),
                            r: ValueId(10),
                            ty: t_i32,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(11))),
            }]),
        };

        // 4. Fail-closed (c): storing a non-deferred `*mut u32` parameter into the tracked local
        //    `Cursor` struct field via `StoreThrough`.
        let f_polluted_container_store = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 4,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_ptr_u32],
                result: t_u32,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),         // 0: byte_ptr
                vdef(t_ptr_u32),        // 1: raw_u32_ptr
                vdef(t_ptr_u32),        // 2: cast
                vdef(t_cursor),         // 3: Cursor { ptr: v2 }
                vdef(t_u32),            // 4: 0u32
                vdef(t_range),          // 5: Range { count: 0, cur: v3 }
                vdef(t_ref_mut_cursor), // 6: &mut v5.cur
                vdef(t_cursor),         // 7: Cursor { ptr: v1 } (non-deferred!)
                vdef(t_cursor),         // 8: v5.cur
                vdef(t_ptr_u32),        // 9: v8.ptr (multi-use -> non-inline)
                vdef(t_ptr_u32),        // 10: v9.offset(0)
                vdef(t_u32),            // 11: *v9
                vdef(t_u32),            // 12: *v10
                vdef(t_u32),            // 13: v11 + v12
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Aggregate {
                            ty: t_cursor,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(2)],
                        },
                    ),
                    mk_op(Some(4), const_u32(0)),
                    mk_op(
                        Some(5),
                        OpKind::Aggregate {
                            ty: t_range,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(4), ValueId(3)],
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: vec![Proj::Field {
                                field: 1,
                                ty: t_cursor,
                            }],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Aggregate {
                            ty: t_cursor,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1)],
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(6),
                            v: ValueId(7),
                        },
                    ),
                    mk_op(
                        Some(8),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: None,
                            field: 1,
                        },
                    ),
                    mk_op(
                        Some(9),
                        OpKind::Field {
                            base: ValueId(8),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(10),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(9),
                            r: ValueId(4),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(11), OpKind::Deref(ValueId(9))),
                    mk_op(Some(12), OpKind::Deref(ValueId(10))),
                    mk_op(
                        Some(13),
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: ValueId(11),
                            r: ValueId(12),
                            ty: t_u32,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(13))),
            }]),
        };

        let js_clone_iter = lower_fn("clone_iter", &f_clone_iter);
        let js_open_phi = lower_fn("open_phi", &f_open_phi);
        let js_diff_origin = lower_fn("diff_origin", &f_diff_origin_offset_from);
        let js_polluted = lower_fn("polluted_store", &f_polluted_container_store);

        assert!(
            js_clone_iter.contains("<< 24") && js_clone_iter.contains(">>> 24"),
            "clone_iter must inline both LE read and LE write:\n{js_clone_iter}"
        );
        assert!(
            !js_open_phi.contains("<< 24"),
            "open_phi mixing non-deferred param must NOT defer unscale_scalar:\n{js_open_phi}"
        );
        assert!(
            !js_diff_origin.contains("<< 24"),
            "diff_origin ptr_offset_from on distinct byte pointers must NOT defer:\n{js_diff_origin}"
        );
        assert!(
            !js_polluted.contains("<< 24"),
            "polluted_store overwriting tracked local struct field with non-deferred ptr must NOT defer:\n{js_polluted}"
        );

        let script = format!(
            "{shim}\n\
             let unscaleCalls = 0;\n\
             const origUnscale = __rt.unscale_scalar;\n\
             __rt.unscale_scalar = (...args) => {{ unscaleCalls++; return origUnscale(...args); }};\n\
             {js_clone_iter}\n\
             {js_open_phi}\n\
             {js_diff_origin}\n\
             {js_polluted}\n\
             // Build two 16-byte Uint8Array tables (4 u32 buckets before ctrl at byte offset 16).\n\
             const srcBuf = new Uint8Array(24);\n\
             const dstBuf = new Uint8Array(24);\n\
             const dv = new DataView(srcBuf.buffer);\n\
             dv.setUint32(0, 0x11223344, true); // bucket -4\n\
             dv.setUint32(4, 0x55667788, true); // bucket -3\n\
             dv.setUint32(8, 0x99aabbcc, true); // bucket -2\n\
             dv.setUint32(12, 0xddeeff00, true); // bucket -1\n\
             const a = {{ ctrl: {{ $b: dstBuf, $o: 16 }} }};\n\
             const b = {{ ctrl: {{ $b: srcBuf, $o: 16 }} }};\n\
             // step = -1 -> cur becomes -1, elem = -2, dist = 0 - (-2) = 2, reads elem-1 = -3 (byte 4 = 0x55667788), writes dst[-2-1=-3] (byte 4)!\n\
             unscaleCalls = 0;\n\
             const got = clone_iter(a, b, -1);\n\
             if (got !== 0x55667788) throw new Error('clone_iter ret: ' + got.toString(16));\n\
             const dstDv = new DataView(dstBuf.buffer);\n\
             if (dstDv.getUint32(4, true) !== 0x55667788) throw new Error('clone_iter dst: ' + dstDv.getUint32(4, true).toString(16));\n\
             if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls in clone_iter, got ' + unscaleCalls);\n\
             // Fallback on scaled JS Array ($s: 4) must also execute with exact values.\n\
             const srcArr = [0x11110000, 0x22220000, 0x33330000, 0x44440000];\n\
             const dstArr = [0, 0, 0, 0];\n\
             const aScaled = {{ ctrl: __rt.scale({{ $b: dstArr, $o: 4 }}, 4) }};\n\
             const bScaled = {{ ctrl: __rt.scale({{ $b: srcArr, $o: 4 }}, 4) }};\n\
             const gotScaled = clone_iter(aScaled, bScaled, -1);\n\
             if (gotScaled !== 0x22220000 || dstArr[1] !== 0x22220000) throw new Error('clone_iter scaled fallback');\n\
             // Fail-closed functions must remain 100% sound on both branches.\n\
             const rawU32 = {{ $b: new Uint32Array([0xabcdef01]), $o: 0 }};\n\
             if (open_phi(0, {{ $b: srcBuf, $o: 0 }}, rawU32) !== 0xabcdef01) throw new Error('open_phi raw');\n\
             if (open_phi(1, {{ $b: srcBuf, $o: 0 }}, rawU32) !== 0x11223344) throw new Error('open_phi cast');\n\
             const t0 = {{ ctrl: {{ $b: srcBuf, $o: 12 }} }};\n\
             const t1 = {{ ctrl: {{ $b: srcBuf, $o: 4 }} }};\n\
             // *t0.ctrl = 0xddeeff00 (as i32 = -571539712), offset_from(12, 4) = 2\n\
             const diffRes = diff_origin(t0, t1);\n\
             if (diffRes !== ((0xddeeff00 | 0) + 2 | 0)) throw new Error('diff_origin: ' + diffRes);\n\
             if (polluted_store({{ $b: srcBuf, $o: 0 }}, rawU32) !== ((0xabcdef01 + 0xabcdef01) >>> 0)) throw new Error('polluted_store');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds MixedStraddling JIR fixture and executes World-1, World-2, and scaled fallback paths in Node"
    )]
    fn mixed_straddling_unscale_scalar_read_write_and_deferred_execute_in_node() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::{HeapPlan, World2Mode};
        use crate::lower::js::{host, unsize};
        use crate::lower::{LowerInput, NestedClone};
        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef, ValueId};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, Body, BodySemantic, CastKind, DefinitionId, FnBody, ItemId,
            Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::jir::OriginId;
        use mires_object::opts::{Opts, Profile};
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_isize = TypeId(3);
        let t_ptr_u8 = TypeId(4);
        let t_ptr_u32 = TypeId(5);
        let mk_ty = |id: TypeId, kind: TypeKind, size: u64, align: u64, pf: Option<PointerForm>| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(align).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: pf,
                    byte_element: id == t_u8,
                    fields: Vec::new(),
                },
            }
        };
        interns.intern_type(mk_ty(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            1,
            None,
        ));
        interns.intern_type(mk_ty(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
            None,
        ));
        interns.intern_type(mk_ty(
            t_isize,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            4,
            None,
        ));
        interns.intern_type(mk_ty(
            t_ptr_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            4,
            4,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk_ty(
            t_ptr_u32,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: true,
            },
            4,
            4,
            Some(PointerForm::Slot),
        ));

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_ptr_u8, t_isize, t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ptr_u8),  // 0: ctrl
                vdef(t_isize),   // 1: idx (negative bucket offset)
                vdef(t_u32),     // 2: new_val
                vdef(t_ptr_u32), // 3: ctrl as *mut u32 (deferred cast, used twice -> non-inline)
                vdef(t_ptr_u32), // 4: p32.offset(idx)
                vdef(t_u32),     // 5: *v4
                vdef(t_ptr_u32), // 6: p32.offset(idx)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ptr_u8,
                            to: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), OpKind::Deref(ValueId(4))),
                    mk_op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: t_ptr_u32,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(6),
                            v: ValueId(2),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };

        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let heap = HeapPlan {
            world2_mode: World2Mode::Active { all_raw: true },
            ..HeapPlan::default()
        };
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("swap_bucket_w2"), None);
        let js_name = JsName::new("swap_bucket_w2".to_owned());
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: crate::lower::LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::RawByteDerefs,
            heap: Some(&heap),
            nested_clone: NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::Bytes,
            track_panic_unwind: false,
        };
        let verified = func
            .clone()
            .into_verified_carriers::<crate::jir::repr::AnyStage>(
                input.table,
                crate::opt::observed_carriers(&func),
            )
            .expect("valid test func");
        let js_src = jsast::stmt_to_string(
            &crate::lower::lower_func(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            js_src.contains("<< 24") && js_src.contains(">>> 24"),
            "MixedStraddling deferred unscale_scalar must inline LE read & write:\n{js_src}"
        );
        assert!(
            js_src.contains("typeof") && js_src.contains("\"number\""),
            "MixedStraddling must emit World-2 number guard on slow path:\n{js_src}"
        );

        let script = format!(
            "{shim}\n\
             let unscaleCalls = 0;\n\
             const origUnscale = __rt.unscale_scalar;\n\
             __rt.unscale_scalar = (...args) => {{ unscaleCalls++; return origUnscale(...args); }};\n\
             // Provide minimal World-2 backing memory for number-pointer dispatch test.\n\
             const w2Mem = new ArrayBuffer(256);\n\
             __rt._w2_u32 = new Uint32Array(w2Mem);\n\
             __rt._w2_i32 = new Int32Array(w2Mem);\n\
             __rt._w2_u8 = new Uint8Array(w2Mem);\n\
             __rt._w2_dv = new DataView(w2Mem);\n\
             {js_src}\n\
             // 1. World-1 Uint8Array with negative bucket offsets (-1, -2): 0 unscale_scalar calls.\n\
             const buf = new Uint8Array(24);\n\
             const dv = new DataView(buf.buffer);\n\
             dv.setUint32(8, 0x11223344, true);  // bucket -2 from ctrl=16\n\
             dv.setUint32(12, 0x55667788, true); // bucket -1 from ctrl=16\n\
             const ctrl = {{ $b: buf, $o: 16 }};\n\
             unscaleCalls = 0;\n\
             const old1 = swap_bucket_w2(ctrl, -1, 0xaabbccdd);\n\
             const old2 = swap_bucket_w2(ctrl, -2, 0xdeadbeef);\n\
             if (old1 !== 0x55667788 || dv.getUint32(12, true) !== 0xaabbccdd) throw new Error('W1 -1 mismatch');\n\
             if (old2 !== 0x11223344 || dv.getUint32(8, true) !== 0xdeadbeef) throw new Error('W1 -2 mismatch');\n\
             if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls on W1 Uint8Array, got ' + unscaleCalls);\n\
             // 2. World-2 linear memory pointer (bit 31 set: 0x8000_0040) with negative offset (-1): dispatches to _w2_u32.\n\
             __rt._w2_u32[15] = 0x13579bdf; // byte offset 60 = 64 - 4\n\
             unscaleCalls = 0;\n\
             const oldW2 = swap_bucket_w2(0x80000040, -1, 0x2468ace0);\n\
             if (oldW2 !== 0x13579bdf || __rt._w2_u32[15] !== 0x2468ace0) throw new Error('W2 -1 mismatch: ' + oldW2.toString(16));\n\
             if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls on W2 number ptr, got ' + unscaleCalls);\n\
             // 3. Exotic scaled JS array falls back cleanly to __rt.unscale_scalar.\n\
             const arr = [0x10, 0x20, 0x30, 0x40];\n\
             const scaledCtrl = __rt.scale({{ $b: arr, $o: 4 }}, 4);\n\
             const oldScaled = swap_bucket_w2(scaledCtrl, -1, 0x99);\n\
             if (oldScaled !== 0x40 || arr[3] !== 0x99) throw new Error('scaled fallback mismatch');\n\
             if (unscaleCalls === 0) throw new Error('expected scaled fallback to invoke unscale_scalar');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout),
        );
    }
}
