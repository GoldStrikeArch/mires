//! Raw pointer dereference reads, World-2 scalar reads, byte/u16 slot reads, and flat/PodFlat
//! array window reads.

use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, StandardOperation};
use mires_object::jir::types::{FloatWidth, IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::is_one_num;
use super::super::super::value::{self, is_slot_pointee, size_of};
use super::super::super::{match_shim_member, shim_call, JsCx};
use super::super::{
    is_non_object_literal, parse_slot_literal, peel_seq, peel_seq_ref, prop_access, sequenced,
    sequenced_vec, slot_element_read, unwrap_offset_cond, unwrap_rt_box, RawPtrExpr, SlotExpr,
    SlotLiteralKind,
};
use super::le_bytes::{is_typed_array_of, pod_flat_window_ta_guard};
use super::unscale::SAFE_OFFSET_LIMIT;

impl<'a> JsCx<'a> {
    /// The value behind `pointer`, a **raw** pointer to `pointee` (`ptr.rs::deref_read`).
    pub fn deref_read(&mut self, pointee: TypeId, pointer: Expr) -> Expr {
        self.deref_read_val(pointee, pointer, None)
    }

    /// `ValueId`-preserving variant of [`Self::deref_read`] so expression fusion never loses
    /// `World2Linear` provenance.
    pub(in super::super::super) fn deref_read_val(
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
    pub(in super::super::super) fn ptr_summary_of_val_or_expr(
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
                    if let Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::BitAnd, base, _) =
                        lhs.as_ref()
                    {
                        cur = base;
                    } else {
                        cur = lhs;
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
    pub(in super::super::super) fn w2_ptr_comes_from_byte_retype_cast(
        &self,
        mut val: ValueId,
    ) -> bool {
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
    pub(in super::super::super) fn w2_deref_needs_uaf_check(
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
    pub(in super::super::super) fn deref_read_copy_pod_flat(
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
        let p = self.bind_atom_seq(&mut seq, pointer);
        let buf = ptr::slot_buf(p.to_expr());
        let off = ptr::slot_off(p.to_expr());
        let end = add_const_offset(&off, length);
        let guard =
            pod_flat_window_ta_guard(p.as_expr(), &buf, &off, &end, pf_elem.ta_ctor(), None);
        let fast = jsast::method_call(buf, "slice", vec![off, end]);
        let raw_read = RawPtrExpr::from_expr(p.into_expr())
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
    pub(in super::super::super) fn emit_pod_flat_window_read(
        &mut self,
        pointer: Expr,
        length: u64,
        pf_elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Expr {
        let mut seq = Vec::new();
        let p = self.bind_atom_seq(&mut seq, pointer).into_expr();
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
        if is_slot_pointee(table, pointee)
            && super::super::super::place::is_w2_pod_aggregate(table, pointee)
        {
            let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, pointer.as_expr());
            if ptr_summary.world.is_world2_linear() {
                if let Some(inlined) =
                    self.try_emit_world2_pod_read_val(pointee, pointer.as_expr(), ptr_val, true)
                {
                    return inlined;
                }
            }
            if ptr_summary.world.needs_w2_guard() {
                let mut outer_seq = Vec::new();
                let p = if matches!(pointer.as_expr(), Expr::Ident(_)) {
                    pointer.as_expr().clone()
                } else {
                    let (bind_p, id_p) = self.temp(pointer.as_expr().clone());
                    if let Stmt::ExprStmt(e) = bind_p {
                        outer_seq.push(e);
                    }
                    id_p
                };
                if let Some(w2_expr) = self.emit_world2_pod_read_expr(pointee, &p, ptr_val) {
                    let w1_expr = if let Some((_, length)) = self.flat_array_shape(pointee) {
                        let raw = RawPtrExpr::from_expr(p.clone())
                            .into_window_unchecked()
                            .read_array(length);
                        if let Some(layout) = self.pod_flat_layout(pointee) {
                            self.coerce_pod_flat_typed_array(raw, layout.elem)
                        } else {
                            raw
                        }
                    } else {
                        SlotExpr::from_expr(p.clone()).read(self)
                    };
                    return sequenced_vec(
                        outer_seq,
                        jsast::cond(Self::world2_ptr_guard(&p), w2_expr, w1_expr),
                    );
                }
            }
        }
        if let Some(size) = self.byte_layout_union_size(pointee) {
            if is_slot_pointee(table, pointee) {
                return self.read_byte_layout_slot_whole(pointer.into_expr(), size);
            }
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
                return self.emit_read_u16_slot_val(pointer.into_expr(), ptr_val);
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
    pub(in super::super::super) fn emit_read_byte(&mut self, pointer: Expr, signed: bool) -> Expr {
        self.emit_read_byte_val(pointer, None, signed)
    }

    pub(in super::super::super) fn emit_read_byte_val(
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
                            if super::super::super::ast_util::is_side_effect_free_expr(buf)
                                && super::super::super::ast_util::is_side_effect_free_expr(off)
                                && super::super::super::ast_util::is_side_effect_free_expr(s) =>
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

    /// Guard `typeof p === "number" && (p | 0) < 0` identifying a World-2 linear-heap address
    /// in `[0x80000000, 0xFFFFFFFF]`.
    pub(in super::super::super) fn world2_ptr_guard(p: &Expr) -> Expr {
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

    pub(super) fn is_thin_raw_ptr_kind(&self, kind: &TypeKind) -> bool {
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
    pub(in super::super::super) fn try_emit_world2_scalar_read_val(
        &mut self,
        pointee: TypeId,
        raw_ptr: &Expr,
        ptr_val: Option<ValueId>,
        unconditional_w2: bool,
    ) -> Option<Expr> {
        if super::super::super::place::is_w2_pod_aggregate(self.table, pointee) {
            return self.try_emit_world2_pod_read_val(pointee, raw_ptr, ptr_val, unconditional_w2);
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
                let lo_var = self.alloc_temp();
                let hi_var = self.alloc_temp();
                let idx_var = self.alloc_temp();
                let idx_id = jsast::id(idx_var.clone());
                let off_var = self.alloc_temp();
                let off_id = jsast::id(off_var.clone());
                let aligned_load = jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident(idx_var), idx_shift(3)),
                    jsast::assign(
                        jsast::AssignTarget::ident(lo_var.clone()),
                        jsast::index(w2_view(ShimHelper::W2I32), idx_id.clone()),
                    ),
                    jsast::assign(
                        jsast::AssignTarget::ident(hi_var.clone()),
                        jsast::index(
                            w2_view(ShimHelper::W2I32),
                            jsast::binary(BinOp::Add, idx_id, jsast::num(1)),
                        ),
                    ),
                ]);
                let unaligned_load = jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident(off_var), byte_off()),
                    jsast::assign(
                        jsast::AssignTarget::ident(lo_var.clone()),
                        jsast::method_call(
                            w2_view(ShimHelper::W2Dv),
                            "getInt32",
                            vec![off_id.clone(), Expr::Bool(true)],
                        ),
                    ),
                    jsast::assign(
                        jsast::AssignTarget::ident(hi_var.clone()),
                        jsast::method_call(
                            w2_view(ShimHelper::W2Dv),
                            "getInt32",
                            vec![
                                jsast::binary(BinOp::Add, off_id, jsast::num(4)),
                                Expr::Bool(true),
                            ],
                        ),
                    ),
                ]);
                let load_pair = jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(3)),
                        jsast::num(0),
                    ),
                    aligned_load,
                    unaligned_load,
                );
                let pair = super::super::super::i64_pair::I64PairExpr::from_names(lo_var, hi_var);
                sequenced_vec(vec![load_pair], pair.into_bigint(signed).into_expr())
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
        let world1_fallback = if self
            .ptr_summary_of_val_or_expr(ptr_val, raw_ptr)
            .byte_view
            .raw_byte_derefs()
        {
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

    /// Emits an inline World-2 `DataView` / `_w2_u8` unpack expression for a pure-data W2-POD
    /// aggregate (`#[repr(C)]`/`#[repr(packed)]` struct, tuple, or fixed-size array).
    pub(in super::super::super) fn try_emit_world2_pod_read_val(
        &mut self,
        pointee: TypeId,
        raw_ptr: &Expr,
        ptr_val: Option<ValueId>,
        unconditional_w2: bool,
    ) -> Option<Expr> {
        let mut outer_seq = Vec::new();
        let p = if matches!(raw_ptr, Expr::Ident(_)) {
            raw_ptr.clone()
        } else {
            let (bind_p, id_p) = self.temp(raw_ptr.clone());
            if let Stmt::ExprStmt(e) = bind_p {
                outer_seq.push(e);
            }
            id_p
        };
        let w2_expr = self.emit_world2_pod_read_expr(pointee, &p, ptr_val)?;
        if unconditional_w2 {
            return Some(sequenced_vec(outer_seq, w2_expr));
        }
        let w1_fallback = SlotExpr::from_expr(p.clone()).read(self);
        Some(sequenced_vec(
            outer_seq,
            jsast::cond(Self::world2_ptr_guard(&p), w2_expr, w1_fallback),
        ))
    }

    fn emit_world2_pod_read_expr(
        &mut self,
        pointee: TypeId,
        p: &Expr,
        ptr_val: Option<ValueId>,
    ) -> Option<Expr> {
        let node = super::super::super::pod_codec::classify_pod_with_pod_flat(
            self.table,
            self.interns,
            pointee,
            super::super::super::pod_codec::ThinPtrPolicy::Forbid,
            self.plans.pod_flat,
        )?;
        let check_uaf = self.w2_deref_needs_uaf_check(pointee, ptr_val, p);
        let mut w2_seq = Vec::new();
        if check_uaf {
            w2_seq.push(shim_call(ShimHelper::W2CheckLive, vec![p.clone()]));
        }
        let off_name = self.alloc_temp();
        w2_seq.push(jsast::assign(
            jsast::AssignTarget::ident(off_name.clone()),
            jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32)),
        ));
        let base_off = jsast::id(off_name);
        let unpacked = self.emit_w2_pod_unpack_node(&mut w2_seq, &base_off, 0, &node)?;
        Some(sequenced_vec(w2_seq, unpacked))
    }

    fn emit_w2_pod_unpack_node(
        &mut self,
        seq: &mut Vec<Expr>,
        base_off: &Expr,
        delta: u64,
        node: &super::super::super::pod_codec::PodNode,
    ) -> Option<Expr> {
        use super::super::super::pod_codec::{PodFieldAccess, PodNode, PodScalar};
        let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
        let at = add_const_offset(base_off, delta);
        match node {
            PodNode::Zst => Some(jsast::undefined()),
            PodNode::FlatBytes { signed, length } => {
                let (view, ctor) = if *signed {
                    (ShimHelper::W2I8, "Int8Array")
                } else {
                    (ShimHelper::W2U8, "Uint8Array")
                };
                let end = add_const_offset(base_off, delta.checked_add(*length)?);
                let sub = jsast::method_call(w2_view(view), "subarray", vec![at, end]);
                Some(jsast::new(jsast::id(ctor), vec![sub]))
            }
            PodNode::Scalar(scalar) => match *scalar {
                PodScalar::Bool => Some(jsast::binary(
                    BinOp::StrictNe,
                    jsast::index(w2_view(ShimHelper::W2U8), at),
                    jsast::num(0),
                )),
                PodScalar::Int {
                    signed: false,
                    bits: 8,
                } => Some(jsast::index(w2_view(ShimHelper::W2U8), at)),
                PodScalar::Int {
                    signed: true,
                    bits: 8,
                } => Some(jsast::index(w2_view(ShimHelper::W2I8), at)),
                PodScalar::Int {
                    signed: false,
                    bits: 16,
                } => Some(jsast::method_call(
                    w2_view(ShimHelper::W2Dv),
                    "getUint16",
                    vec![at, Expr::Bool(true)],
                )),
                PodScalar::Int {
                    signed: true,
                    bits: 16,
                } => Some(jsast::method_call(
                    w2_view(ShimHelper::W2Dv),
                    "getInt16",
                    vec![at, Expr::Bool(true)],
                )),
                PodScalar::Int {
                    signed: false,
                    bits: 32,
                }
                | PodScalar::Char => Some(jsast::method_call(
                    w2_view(ShimHelper::W2Dv),
                    "getUint32",
                    vec![at, Expr::Bool(true)],
                )),
                PodScalar::Int {
                    signed: true,
                    bits: 32,
                } => Some(jsast::method_call(
                    w2_view(ShimHelper::W2Dv),
                    "getInt32",
                    vec![at, Expr::Bool(true)],
                )),
                PodScalar::Float { bits: 32 } => Some(jsast::method_call(
                    w2_view(ShimHelper::W2Dv),
                    "getFloat32",
                    vec![at, Expr::Bool(true)],
                )),
                PodScalar::Float { bits: 64 } => Some(jsast::method_call(
                    w2_view(ShimHelper::W2Dv),
                    "getFloat64",
                    vec![at, Expr::Bool(true)],
                )),
                PodScalar::Int { signed, bits: 64 } => {
                    let lo_var = self.alloc_temp();
                    let hi_var = self.alloc_temp();
                    let hi_at = add_const_offset(base_off, delta.checked_add(4)?);
                    seq.push(jsast::assign(
                        jsast::AssignTarget::ident(lo_var.clone()),
                        jsast::method_call(
                            w2_view(ShimHelper::W2Dv),
                            "getInt32",
                            vec![at, Expr::Bool(true)],
                        ),
                    ));
                    seq.push(jsast::assign(
                        jsast::AssignTarget::ident(hi_var.clone()),
                        jsast::method_call(
                            w2_view(ShimHelper::W2Dv),
                            "getInt32",
                            vec![hi_at, Expr::Bool(true)],
                        ),
                    ));
                    let pair =
                        super::super::super::i64_pair::I64PairExpr::from_names(lo_var, hi_var);
                    Some(pair.into_bigint(signed).into_expr())
                }
                PodScalar::Int { .. }
                | PodScalar::Float { .. }
                | PodScalar::NumberEnum { .. }
                | PodScalar::ThinPtr { .. } => None,
            },
            PodNode::Struct { zst_keys, fields } => {
                let mut entries = Vec::with_capacity(fields.len() + zst_keys.len());
                for field in fields {
                    let PodFieldAccess::Name(ref name) = field.access else {
                        return None;
                    };
                    let val = self.emit_w2_pod_unpack_node(
                        seq,
                        base_off,
                        delta.checked_add(field.offset)?,
                        &field.node,
                    )?;
                    entries.push((name.clone(), val));
                }
                for z in zst_keys {
                    entries.push((z.clone(), jsast::undefined()));
                }
                Some(jsast::object(entries))
            }
            PodNode::Tuple { arity, fields } => {
                let mut elems = vec![jsast::undefined(); *arity];
                for field in fields {
                    let PodFieldAccess::Index(idx) = field.access else {
                        return None;
                    };
                    let val = self.emit_w2_pod_unpack_node(
                        seq,
                        base_off,
                        delta.checked_add(field.offset)?,
                        &field.node,
                    )?;
                    if (idx as usize) >= elems.len() {
                        return None;
                    }
                    elems[idx as usize] = val;
                }
                Some(jsast::array(elems))
            }
            PodNode::Array {
                elem,
                elem_size,
                length,
            } => {
                if *length <= 8 {
                    let mut elems = Vec::with_capacity(*length as usize);
                    for i in 0..*length {
                        let elem_delta = delta.checked_add(i.checked_mul(*elem_size)?)?;
                        elems.push(self.emit_w2_pod_unpack_node(seq, base_off, elem_delta, elem)?);
                    }
                    return Some(jsast::array(elems));
                }
                let arr_name = self.alloc_temp();
                let idx_name = self.alloc_temp();
                let elem_off_name = self.alloc_temp();
                let param_name = self.alloc_temp();
                let arr_id = jsast::id(arr_name.clone());
                let idx_id = jsast::id(idx_name.clone());
                let elem_off_id = jsast::id(elem_off_name.clone());
                let param_id = jsast::id(param_name.clone());
                let step = if *elem_size == 1 {
                    idx_id.clone()
                } else {
                    jsast::call(
                        jsast::member(jsast::id("Math"), "imul"),
                        vec![idx_id.clone(), jsast::num(*elem_size as f64)],
                    )
                };
                let mut elem_seq = Vec::new();
                let elem_val =
                    self.emit_w2_pod_unpack_node(&mut elem_seq, &elem_off_id, 0, elem)?;
                let mut loop_body = vec![jsast::const_(
                    elem_off_name,
                    jsast::binary(BinOp::Add, param_id, step),
                )];
                loop_body.extend(elem_seq.into_iter().map(jsast::expr_stmt));
                loop_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(arr_id.clone(), idx_id.clone()),
                    elem_val,
                ));
                loop_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(idx_name.clone()),
                    jsast::binary(BinOp::Add, idx_id.clone(), jsast::num(1)),
                ));
                let iife_body = vec![
                    jsast::const_(
                        arr_name,
                        jsast::new(jsast::id("Array"), vec![jsast::num(*length as f64)]),
                    ),
                    jsast::let_(idx_name, jsast::num(0)),
                    jsast::while_(
                        jsast::binary(BinOp::Lt, idx_id, jsast::num(*length as f64)),
                        loop_body,
                    ),
                    jsast::ret(arr_id),
                ];
                Some(jsast::call(
                    jsast::arrow_block(vec![param_name], iife_body),
                    vec![at],
                ))
            }
            PodNode::FieldlessEnum { .. } | PodNode::NicheEnum { .. } => None,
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
            && !super::super::super::ast_util::expr_has_side_effect(&off)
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

    /// Inlines `__rt.read_array(pointer, N)` without a runtime helper call:
    /// - For owned struct/tuple/enum `[E; N]` field slots (`{ $b: obj, $o: key, $f: 1 }`), `$w` is
    ///   always `undefined` and `obj[key]` is already the owned array (`shim.js::read_array`
    ///   unconditionally returns `obj[key]`): expand small scalar arrays (`1 <= N <= 16`) to
    ///   `[arr[0], ..., arr[N-1]]` so `mires_jsast::sroa` strips downstream `.slice()` copies and
    ///   scalarizes element reads, and return `obj[key]` directly for larger/indirect arrays.
    /// - For small scalar window slots (`1 <= N <= 8`, covering `u16`/`u32`/`u64`/`f64::from_{le,be}_bytes`)
    ///   when neither lazy byte views (`_bv`) nor raw-alloc split blocks (`_split_of`) can be
    ///   active, return `[B[O], B[O + 1], ...]` directly for zero-allocation SROA scalarization.
    pub(in super::super::super) fn try_inline_read_array(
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
            && !super::super::super::ast_util::expr_has_side_effect(off)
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
        let mut found: Option<ValueId> = None;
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
            .get(RBlockId(blk))
            .and_then(|b| b.op(idx as usize))
        else {
            return false;
        };
        let OpKind::Cast {
            kind: CastKind::PtrToPtr,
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
    pub(in super::super::super) fn slot_element_read_scalar_typed(
        &mut self,
        pointee: TypeId,
        pointer: Expr,
        ptr_val: Option<ValueId>,
    ) -> Expr {
        let ptr_summary = self.ptr_summary_of_val_or_expr(ptr_val, &pointer);
        if ptr_summary.world.is_world2_linear()
            || (super::super::super::place::is_w2_pod_aggregate(self.table, pointee)
                && !ptr_summary.world.needs_w2_guard())
        {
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
    /// [`slot_element_read`].
    pub(in super::super::super) fn slot_element_read_scalar(&mut self, pointer: Expr) -> Expr {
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
    /// JS Array / `Uint16Array` (from a stack local cell, fixed `[u16; N]`, or `typed_array_u16`
    /// `Vec<u16>`).
    pub(in super::super::super) fn emit_read_u16_slot(&mut self, pointer: Expr) -> Expr {
        self.emit_read_u16_slot_val(pointer, None)
    }

    /// `ValueId`-preserving variant of [`Self::emit_read_u16_slot`] that fuses
    /// `Deref(PtrOffset(as_ptr(&[u16]), d))` directly into `s.charCodeAt(d)` (and proven
    /// `TypedArray` slots directly into `b[d]`), eliminating throwaway `{ $b, $o }` slot objects
    /// and runtime `typeof b === "string"` checks whenever the backing carrier is statically known.
    pub(in super::super::super) fn emit_read_u16_slot_val(
        &mut self,
        pointer: Expr,
        ptr_val: Option<ValueId>,
    ) -> Expr {
        if self.opts.is_optimized() {
            if let Some(inlined) = self.try_inline_unscale_scalar_read_from_ast(&pointer) {
                return inlined;
            }
        }
        let resolved_ptr_val = ptr_val.or_else(|| match &pointer {
            Expr::Ident(name) => self.unique_ssa_ident_value(name),
            _ => None,
        });
        let pointer = match unwrap_rt_box(unwrap_offset_cond(pointer)) {
            Ok((prefix, inner)) => return sequenced_vec(prefix, inner),
            Err(unwrapped) => unwrapped,
        };
        let (mut prefix, tail) = peel_seq(pointer);
        if let Some(slot) = parse_slot_literal(&tail) {
            if matches!(slot.kind, SlotLiteralKind::Plain) {
                let mut buf = slot.buf.clone();
                let mut off = slot.off.clone();
                let mut backing = U16SlotBacking::Unknown;
                if let Some((direct_buf, direct_off)) =
                    self.try_fold_zero_based_u16_slice_slot(&buf, &off)
                {
                    buf = direct_buf;
                    off = direct_off;
                    backing = U16SlotBacking::Utf16Str;
                } else {
                    off = strip_zero_add_lhs(off);
                }
                if backing == U16SlotBacking::Unknown {
                    backing = resolved_ptr_val
                        .map(|v| self.classify_u16_slot_backing(v))
                        .unwrap_or(U16SlotBacking::Unknown);
                }
                if backing == U16SlotBacking::Unknown {
                    backing = self.classify_u16_slot_buf_expr(&buf);
                }
                return match backing {
                    U16SlotBacking::Utf16Str => {
                        sequenced_vec(prefix, jsast::method_call(buf, "charCodeAt", vec![off]))
                    }
                    U16SlotBacking::TypedArray => sequenced_vec(prefix, jsast::index(buf, off)),
                    U16SlotBacking::Unknown => {
                        let (b_setup, b) = self.reread(buf, &[]);
                        if let Some(s) = b_setup {
                            prefix.push(s);
                        }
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
                        sequenced_vec(prefix, read)
                    }
                };
            }
        }
        if prefix.is_empty() {
            if let Expr::Ident(ref p_name) = tail {
                if let Some(s_name) = self.zero_based_u16_slice_ident_of_ptr_ident(p_name) {
                    return jsast::method_call(
                        jsast::id(s_name),
                        "charCodeAt",
                        vec![jsast::num(0)],
                    );
                }
            }
        }
        let rebuilt = sequenced_vec(prefix, tail);
        let backing = resolved_ptr_val
            .map(|v| self.classify_u16_slot_backing(v))
            .unwrap_or(U16SlotBacking::Unknown);
        let (p_setup, p) = self.reread(rebuilt, &[ptr::BUF, ptr::OFF]);
        match backing {
            U16SlotBacking::Utf16Str => sequenced(
                p_setup,
                jsast::method_call(
                    ptr::slot_buf(p.clone()),
                    "charCodeAt",
                    vec![ptr::slot_off(p)],
                ),
            ),
            U16SlotBacking::TypedArray => sequenced(
                p_setup,
                jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p)),
            ),
            U16SlotBacking::Unknown => {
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
        }
    }

    /// If `p_name` is a unique SSA pointer ident defined directly as a zero-offset `as_ptr(&[u16])`
    /// (`Cast(*const [u16] / &[u16] -> *const u16)`) of a single-assignment `&[u16]` ident `s_name`,
    /// returns `Some(s_name)`.
    fn zero_based_u16_slice_ident_of_ptr_ident(&self, p_name: &str) -> Option<String> {
        let mut cur = self.unique_ssa_ident_value(p_name)?;
        for _ in 0..8 {
            let def = self.def_of(cur)?;
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => cur = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } => {
                    if is_ro_u16_slice_ptr_ty(self.table, *from)
                        && value::pointee_of(self.table, *to)
                            .is_some_and(|pt| crate::analysis::utf16_str::is_u16_ty(self.table, pt))
                    {
                        // Trace `src` through `Copy`/`Move`/`RawView([Deref])` to a unique
                        // non-phi SSA `&[u16]` ident that is assigned at most once.
                        let mut s = *src;
                        for _ in 0..8 {
                            if !self.is_inline(s) {
                                if let Some(s_name) = self.name_of(s) {
                                    if self.unique_ssa_ident_value(s_name) == Some(s)
                                        && !self
                                            .func
                                            .blocks
                                            .iter()
                                            .skip(1)
                                            .any(|b| b.params.contains(&s))
                                    {
                                        return Some(s_name.to_owned());
                                    }
                                }
                            }
                            let Some(sdef) = self.def_of(s) else {
                                break;
                            };
                            match &sdef.kind {
                                OpKind::Copy(next) | OpKind::Move(next) => s = *next,
                                OpKind::RawView {
                                    root: Root::Value(next),
                                    path,
                                    ..
                                }
                                | OpKind::BorrowView {
                                    root: Root::Value(next),
                                    path,
                                    ..
                                } if path.is_empty()
                                    || matches!(path.as_slice(), [Proj::Deref]) =>
                                {
                                    s = *next;
                                }
                                _ => break,
                            }
                        }
                        return None;
                    }
                    if value::pointee_of(self.table, *from)
                        .is_some_and(|pt| crate::analysis::utf16_str::is_u16_ty(self.table, pt))
                    {
                        cur = *src;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    /// Collapses `{ $b: p.$b, $o: p.$o + d }` (or `{ $b: p.$b, $o: p.$o }`) when `p` is a proven
    /// zero-offset `as_ptr(&[u16])` of a single-assignment JS string ident `s`, yielding `(s, d)`.
    fn try_fold_zero_based_u16_slice_slot(&self, buf: &Expr, off: &Expr) -> Option<(Expr, Expr)> {
        let Expr::Member(buf_obj, buf_prop) = buf else {
            return None;
        };
        if buf_prop != ptr::BUF {
            return None;
        }
        let Expr::Ident(p_name) = buf_obj.as_ref() else {
            return None;
        };
        let s_name = self.zero_based_u16_slice_ident_of_ptr_ident(p_name)?;
        match off {
            Expr::Member(off_obj, off_prop)
                if off_prop == ptr::OFF && off_obj.as_ref() == buf_obj.as_ref() =>
            {
                Some((jsast::id(s_name), jsast::num(0)))
            }
            Expr::Binary(BinOp::Add, lhs, rhs) => {
                if let Expr::Member(off_obj, off_prop) = lhs.as_ref() {
                    if off_prop == ptr::OFF && off_obj.as_ref() == buf_obj.as_ref() {
                        return Some((jsast::id(s_name), (**rhs).clone()));
                    }
                }
                if let Expr::Member(off_obj, off_prop) = rhs.as_ref() {
                    if off_prop == ptr::OFF && off_obj.as_ref() == buf_obj.as_ref() {
                        return Some((jsast::id(s_name), (**lhs).clone()));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Classifies the runtime `$b` backing carrier of a `*const u16` / `&u16` / `&[u16]` SSA value
    /// via an iterative worklist over SSA defs, borrows, fields, offsets, casts, and block params.
    #[expect(
        clippy::too_many_lines,
        reason = "iterative SSA worklist covering all Utf16Str slice/vec/borrow/field/cast/call sources"
    )]
    fn classify_u16_slot_backing(&self, start: ValueId) -> U16SlotBacking {
        let mut visited = std::collections::BTreeSet::new();
        let mut worklist = vec![start];
        let mut merged: Option<U16SlotBacking> = None;

        let mut merge = |kind: U16SlotBacking| -> bool {
            if let Some(prev) = merged {
                prev == kind
            } else {
                merged = Some(kind);
                true
            }
        };

        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            if self.utf16_str_enabled() {
                if let Ok(vty) = self.ty_of(v) {
                    if is_ro_u16_slice_ptr_ty(self.table, vty)
                        || crate::analysis::utf16_str::is_utf16_str_slice_carrier(self.table, vty)
                    {
                        if !merge(U16SlotBacking::Utf16Str) {
                            return U16SlotBacking::Unknown;
                        }
                        continue;
                    }
                    let vec_ty = value::pointee_of(self.table, vty).unwrap_or(vty);
                    if crate::analysis::utf16_str::is_u16_vec_ty(self.table, vec_ty) {
                        let kind = if self.utf16_chains.typed_array_u16_values.contains(&v) {
                            U16SlotBacking::TypedArray
                        } else {
                            U16SlotBacking::Utf16Str
                        };
                        if !merge(kind) {
                            return U16SlotBacking::Unknown;
                        }
                        continue;
                    }
                }
            }
            let Some(def) = self.def_of(v) else {
                if self.func.blocks[RBlockId(0)].params.contains(&v) {
                    return U16SlotBacking::Unknown;
                }
                let Some((owner_bb, param_idx)) =
                    self.func.blocks.iter().enumerate().find_map(|(bi, b)| {
                        b.params
                            .iter()
                            .position(|&p| p == v)
                            .map(|idx| (RBlockId(bi as u32), idx))
                    })
                else {
                    return U16SlotBacking::Unknown;
                };
                let mut saw_in = false;
                for blk in &self.func.blocks {
                    blk.term.for_each_target(|t| {
                        if t.block == owner_bb {
                            if let Some(&arg) = t.args.get(param_idx) {
                                saw_in = true;
                                worklist.push(arg);
                            }
                        }
                    });
                }
                if !saw_in {
                    return U16SlotBacking::Unknown;
                }
                continue;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => worklist.push(*src),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => worklist.push(*l),
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && matches!(self.interns.str(*name), Some("offset" | "arith_offset")) =>
                {
                    worklist.push(args[0]);
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } => {
                    if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) {
                        worklist.push(*src);
                    } else if self.utf16_str_enabled()
                        && matches!(
                            path.as_slice(),
                            [Proj::Index(_) | Proj::ConstantIndex { .. }]
                                | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                        )
                    {
                        let Ok(src_ty) = self.ty_of(*src) else {
                            return U16SlotBacking::Unknown;
                        };
                        if is_ro_u16_slice_ptr_ty(self.table, src_ty)
                            || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                                self.table, src_ty,
                            )
                        {
                            if !merge(U16SlotBacking::Utf16Str) {
                                return U16SlotBacking::Unknown;
                            }
                        } else if value::pointee_of(self.table, src_ty)
                            .unwrap_or(src_ty)
                            .pipe(|vt| crate::analysis::utf16_str::is_u16_vec_ty(self.table, vt))
                        {
                            let kind = if self.utf16_chains.typed_array_u16_values.contains(src) {
                                U16SlotBacking::TypedArray
                            } else {
                                U16SlotBacking::Utf16Str
                            };
                            if !merge(kind) {
                                return U16SlotBacking::Unknown;
                            }
                        } else {
                            return U16SlotBacking::Unknown;
                        }
                    } else if self.utf16_str_enabled()
                        && matches!(
                            path.as_slice(),
                            [
                                Proj::Deref,
                                Proj::Field { .. },
                                Proj::Deref,
                                Proj::Index(_) | Proj::ConstantIndex { .. }
                            ] | [
                                Proj::Field { .. },
                                Proj::Deref,
                                Proj::Index(_) | Proj::ConstantIndex { .. }
                            ]
                        )
                    {
                        let Ok(src_ty) = self.ty_of(*src) else {
                            return U16SlotBacking::Unknown;
                        };
                        let (struct_ty, fi) = match path.as_slice() {
                            [Proj::Deref, Proj::Field { field, .. }, ..] => {
                                let Some(pt) = value::pointee_of(self.table, src_ty) else {
                                    return U16SlotBacking::Unknown;
                                };
                                (pt, *field)
                            }
                            [Proj::Field { field, .. }, ..] => (src_ty, *field),
                            _ => return U16SlotBacking::Unknown,
                        };
                        if struct_field_ty(self.table, struct_ty, fi).is_some_and(|fty| {
                            is_ro_u16_slice_ptr_ty(self.table, fty)
                                || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                                    self.table, fty,
                                )
                        }) {
                            if !merge(U16SlotBacking::Utf16Str) {
                                return U16SlotBacking::Unknown;
                            }
                        } else {
                            return U16SlotBacking::Unknown;
                        }
                    } else {
                        return U16SlotBacking::Unknown;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } if self.utf16_str_enabled() => {
                    let cell_ty = self.func.cells[*cell].ty;
                    if matches!(
                        path.as_slice(),
                        [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                    ) && (is_ro_u16_slice_ptr_ty(self.table, cell_ty)
                        || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                            self.table, cell_ty,
                        ))
                    {
                        if !merge(U16SlotBacking::Utf16Str) {
                            return U16SlotBacking::Unknown;
                        }
                    } else if let [Proj::Field { field: fi, .. }, Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }] =
                        path.as_slice()
                    {
                        if struct_field_ty(self.table, cell_ty, *fi).is_some_and(|fty| {
                            is_ro_u16_slice_ptr_ty(self.table, fty)
                                || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                                    self.table, fty,
                                )
                        }) {
                            if !merge(U16SlotBacking::Utf16Str) {
                                return U16SlotBacking::Unknown;
                            }
                        } else {
                            return U16SlotBacking::Unknown;
                        }
                    } else if path.is_empty()
                        && crate::analysis::utf16_str::is_u16_vec_ty(self.table, cell_ty)
                    {
                        let kind = if self.utf16_chains.typed_array_u16_cells.contains(cell) {
                            U16SlotBacking::TypedArray
                        } else {
                            U16SlotBacking::Utf16Str
                        };
                        if !merge(kind) {
                            return U16SlotBacking::Unknown;
                        }
                    } else {
                        return U16SlotBacking::Unknown;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } => {
                    if (is_ro_u16_slice_ptr_ty(self.table, *from)
                        || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                            self.table, *from,
                        ))
                        && value::pointee_of(self.table, *to)
                            .is_some_and(|pt| crate::analysis::utf16_str::is_u16_ty(self.table, pt))
                    {
                        if !merge(U16SlotBacking::Utf16Str) {
                            return U16SlotBacking::Unknown;
                        }
                    } else if value::pointee_of(self.table, *from)
                        .is_some_and(|pt| crate::analysis::utf16_str::is_u16_ty(self.table, pt))
                        && value::pointee_of(self.table, *to)
                            .is_some_and(|pt| crate::analysis::utf16_str::is_u16_ty(self.table, pt))
                    {
                        worklist.push(*src);
                    } else {
                        return U16SlotBacking::Unknown;
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr,
                        ),
                    args,
                    ..
                } if args.len() == 1
                    && self
                        .ty_of(args[0])
                        .ok()
                        .and_then(|t| value::pointee_of(self.table, t))
                        .is_some_and(|pt| {
                            crate::analysis::utf16_str::is_u16_vec_ty(self.table, pt)
                        }) =>
                {
                    let kind = if self.utf16_chains.typed_array_u16_values.contains(&args[0]) {
                        U16SlotBacking::TypedArray
                    } else {
                        U16SlotBacking::Utf16Str
                    };
                    if !merge(kind) {
                        return U16SlotBacking::Unknown;
                    }
                }
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) && crate::analysis::utf16_str::is_u16_ty(self.table, nv.meta.elem_ty) =>
                {
                    let kind = match nv.meta.storage {
                        mires_jir_ssa::repr::NativeVecStorage::TypedArray(
                            mires_jir_ssa::repr::TypedArrayKind::U16,
                        ) => U16SlotBacking::TypedArray,
                        mires_jir_ssa::repr::NativeVecStorage::Utf16Str => U16SlotBacking::Utf16Str,
                        _ => return U16SlotBacking::Unknown,
                    };
                    if !merge(kind) {
                        return U16SlotBacking::Unknown;
                    }
                }
                _ => return U16SlotBacking::Unknown,
            }
        }
        merged.unwrap_or(U16SlotBacking::Unknown)
    }

    /// Resolves a unique cell name in `self.plan.cell_names` back to its `CellId`.
    fn unique_cell_ident_id(&self, name: &str) -> Option<mires_jir_ssa::repr::CellId> {
        let mut found = None;
        for (&cid, cname) in &self.plan.cell_names {
            if cname == name {
                if found.is_some() {
                    return None;
                }
                found = Some(cid);
            }
        }
        found
    }

    /// AST-level fallback for classifying an unwrapped slot's `$b` expression when no SSA
    /// `ValueId` was threaded through.
    fn classify_u16_slot_buf_expr(&self, buf: &Expr) -> U16SlotBacking {
        match buf {
            Expr::Str(_) => U16SlotBacking::Utf16Str,
            Expr::Ident(name) => {
                if let Some(v) = self.unique_ssa_ident_value(name) {
                    if let Ok(ty) = self.ty_of(v) {
                        if is_ro_u16_slice_ptr_ty(self.table, ty)
                            || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                                self.table, ty,
                            )
                        {
                            return U16SlotBacking::Utf16Str;
                        }
                    }
                }
                if let Some(cid) = self.unique_cell_ident_id(name) {
                    let ty = self.func.cells[cid].ty;
                    if is_ro_u16_slice_ptr_ty(self.table, ty)
                        || crate::analysis::utf16_str::is_utf16_str_slice_carrier(self.table, ty)
                    {
                        return U16SlotBacking::Utf16Str;
                    }
                }
                U16SlotBacking::Unknown
            }
            Expr::Member(obj, prop) if prop == ptr::BUF => {
                let Expr::Ident(p_name) = obj.as_ref() else {
                    return U16SlotBacking::Unknown;
                };
                self.unique_ssa_ident_value(p_name)
                    .map_or(U16SlotBacking::Unknown, |v| {
                        self.classify_u16_slot_backing(v)
                    })
            }
            Expr::Member(obj, prop) if prop == "buf" => {
                let Expr::Ident(v_name) = obj.as_ref() else {
                    return U16SlotBacking::Unknown;
                };
                if let Some(v) = self.unique_ssa_ident_value(v_name) {
                    if let Ok(ty) = self.ty_of(v) {
                        let vec_ty = value::pointee_of(self.table, ty).unwrap_or(ty);
                        if crate::analysis::utf16_str::is_u16_vec_ty(self.table, vec_ty) {
                            return if self.utf16_chains.typed_array_u16_values.contains(&v) {
                                U16SlotBacking::TypedArray
                            } else {
                                U16SlotBacking::Utf16Str
                            };
                        }
                    }
                }
                if let Some(cid) = self.unique_cell_ident_id(v_name) {
                    let ty = self.func.cells[cid].ty;
                    if crate::analysis::utf16_str::is_u16_vec_ty(self.table, ty) {
                        return if self.utf16_chains.typed_array_u16_cells.contains(&cid) {
                            U16SlotBacking::TypedArray
                        } else {
                            U16SlotBacking::Utf16Str
                        };
                    }
                }
                U16SlotBacking::Unknown
            }
            Expr::Member(obj, prop) if self.utf16_str_enabled() => {
                let Expr::Ident(s_name) = obj.as_ref() else {
                    return U16SlotBacking::Unknown;
                };
                let base_ty = self
                    .unique_ssa_ident_value(s_name)
                    .and_then(|v| self.ty_of(v).ok())
                    .or_else(|| {
                        self.unique_cell_ident_id(s_name)
                            .map(|cid| self.func.cells[cid].ty)
                    });
                let Some(raw_ty) = base_ty else {
                    return U16SlotBacking::Unknown;
                };
                let struct_ty = value::pointee_of(self.table, raw_ty).unwrap_or(raw_ty);
                if struct_field_ty_by_name(self.table, self.interns, struct_ty, prop).is_some_and(
                    |fty| {
                        is_ro_u16_slice_ptr_ty(self.table, fty)
                            || crate::analysis::utf16_str::is_utf16_str_slice_carrier(
                                self.table, fty,
                            )
                    },
                ) {
                    U16SlotBacking::Utf16Str
                } else {
                    U16SlotBacking::Unknown
                }
            }
            _ => U16SlotBacking::Unknown,
        }
    }
}

trait PipeExt: Sized {
    fn pipe<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}
impl<T> PipeExt for T {}

fn struct_field_ty(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    field: u32,
) -> Option<TypeId> {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
            ..
        }) => fields
            .get(mires_object::jir::types::FieldIdx(field))
            .map(|f| f.ty),
        Some(TypeKind::Tuple(elems)) => elems.get(field as usize).copied(),
        _ => None,
    }
}

fn struct_field_ty_by_name(
    table: &mires_object::jir::types::TypeTable,
    interns: &mires_object::jir::interns::Interns,
    ty: TypeId,
    prop: &str,
) -> Option<TypeId> {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
            ..
        }) => fields.iter().find_map(|f| {
            (value::key_name(interns, f.key).as_deref() == Some(prop)).then_some(f.ty)
        }),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum U16SlotBacking {
    Utf16Str,
    TypedArray,
    Unknown,
}

fn is_ro_u16_slice_ptr_ty(table: &mires_object::jir::types::TypeTable, ty: TypeId) -> bool {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(
            TypeKind::Reference {
                mutable: false,
                pointee,
            }
            | TypeKind::RawPointer {
                mutable: false,
                pointee,
            },
        ) => crate::analysis::utf16_str::is_u16_slice_ty(table, *pointee),
        _ => false,
    }
}

fn strip_zero_add_lhs(off: Expr) -> Expr {
    match off {
        Expr::Binary(BinOp::Add, lhs, rhs) if matches!(lhs.as_ref(), Expr::Num(n) if *n == 0.0) => {
            *rhs
        }
        Expr::Binary(BinOp::Add, lhs, rhs) if matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0) => {
            *lhs
        }
        Expr::Binary(op @ (BinOp::BitOr | BinOp::UShr), lhs, rhs) if matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0) => {
            Expr::Binary(op, Box::new(strip_zero_add_lhs(*lhs)), rhs)
        }
        other => other,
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

/// Simplifies `off + i` for a constant element stride `i`, folding `k + i` and `(base + k) + i`.
pub(super) fn add_const_offset(off: &Expr, i: u64) -> Expr {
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

#[cfg(test)]
mod u16_slot_fusion_tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::plan::{Plan, NO_ORIGIN};
    use crate::lower::WholeProgramPlans;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};
    use mires_object::opts::Opts;

    #[test]
    fn deref_ptr_offset_as_ptr_u16_slice_fuses_to_direct_char_code_at() {
        let mut interns = Interns::default();
        let sized =
            |sz: u64, al: u64| LayoutFacts::sized(sz, std::num::NonZeroU64::new(al).unwrap());
        let t_u16 = TypeId(1);
        let t_isize = TypeId(2);
        let t_slice_u16 = TypeId(3);
        let t_ref_slice_u16 = TypeId(4);
        let t_const_ptr_u16 = TypeId(5);
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_isize,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_isize),
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice_u16,
            name: None,
            kind: TypeKind::Slice(t_u16),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(2).unwrap()),
            js: JsFacts::plain(t_slice_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_slice_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u16,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_slice_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_const_ptr_u16,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_const_ptr_u16),
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_slice_u16, t_isize, t_const_ptr_u16],
                result: t_u16,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let s = b.param(t_ref_slice_u16, NO_ORIGIN);
        let d = b.param(t_isize, NO_ORIGIN);
        let raw_p = b.param(t_const_ptr_u16, NO_ORIGIN);
        let base_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s,
                from: t_ref_slice_u16,
                to: t_const_ptr_u16,
            },
            t_const_ptr_u16,
            NO_ORIGIN,
        );
        let off_ptr = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_ptr,
                r: d,
                ty: t_const_ptr_u16,
            },
            t_const_ptr_u16,
            NO_ORIGIN,
        );
        let read_v = b.op(e, OpKind::Deref(off_ptr), t_u16, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(read_v)));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.names.insert(s, "s".to_owned());
        plan.names.insert(d, "d".to_owned());
        plan.names.insert(raw_p, "raw_p".to_owned());
        plan.names.insert(base_ptr, "p".to_owned());
        plan.names.insert(off_ptr, "q".to_owned());
        plan.names.insert(read_v, "r".to_owned());

        let mut heap = HeapPlan::default().with_native_vec(true);
        heap.set_utf16_str_enabled(true);
        let items = crate::lower::js::host::ItemIndex::new();
        let glue = crate::lower::js::host::DropGlueIndex::new();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &glue,
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let opts = Opts::default().with_optimized();
        let summary = ItemSummary::synthetic_available(crate::item::JsName::from("f"), None);
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // 1. Inlined `ptr_add(p, d)` zero-guard over `p = as_ptr(s)` folds directly to `s.charCodeAt(d)`.
        let guarded = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(0)),
            jsast::id("p"),
            ptr::slot(
                ptr::slot_buf(jsast::id("p")),
                jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("p")), jsast::id("d")),
            ),
        );
        let fused = jsast::expr_to_string(&cx.emit_read_u16_slot_val(guarded, Some(off_ptr)));
        assert_eq!(fused, "s.charCodeAt(d)");

        // 2. Non-inlined `q = off_ptr` still eliminates `typeof` check via SSA backing analysis.
        let non_inlined =
            jsast::expr_to_string(&cx.emit_read_u16_slot_val(jsast::id("q"), Some(off_ptr)));
        assert_eq!(non_inlined, "q.$b.charCodeAt(q.$o)");

        // 3. Unknown param pointer preserves safe `typeof` runtime dispatch.
        let unknown =
            jsast::expr_to_string(&cx.emit_read_u16_slot_val(jsast::id("raw_p"), Some(raw_p)));
        assert!(
            unknown.contains("typeof") && unknown.contains("charCodeAt"),
            "unknown *const u16 param must retain typeof check: {unknown}"
        );

        // 4. `0 + d` inside slot literal over `&[u16]` slice param (even without `ptr_val`)
        // classifies `s` as `Utf16Str` and strips `0 + d` -> direct `s.charCodeAt(d)`.
        let slice_slot = ptr::slot(
            jsast::id("s"),
            jsast::binary(BinOp::Add, jsast::num(0), jsast::id("d")),
        );
        let direct_slice = jsast::expr_to_string(&cx.emit_read_u16_slot_val(slice_slot, None));
        assert_eq!(
            direct_slice, "s.charCodeAt(d)",
            "slot literal over &[u16] param must emit direct charCodeAt without typeof"
        );

        // 5. `p.$b` member expression classifies via `p`'s SSA backing (`Utf16Str`), eliminating
        // polymorphic `typeof` even when `ptr_val` is not threaded.
        let member_slot = ptr::slot(
            ptr::slot_buf(jsast::id("p")),
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Add, jsast::num(0), jsast::id("d")),
                jsast::num(0),
            ),
        );
        let direct_member = jsast::expr_to_string(&cx.emit_read_u16_slot_val(member_slot, None));
        assert_eq!(
            direct_member, "p.$b.charCodeAt(d | 0)",
            "p.$b over &[u16] ptr must emit direct charCodeAt and strip 0 + d"
        );
    }

    #[test]
    fn borrow_view_index_and_iter_slice_field_eliminate_typeof_check() {
        let mut interns = Interns::default();
        let sym_iter = interns.intern_str("Iter");
        let sym_slice = interns.intern_str("slice");
        let sized =
            |sz: u64, al: u64| LayoutFacts::sized(sz, std::num::NonZeroU64::new(al).unwrap());
        let t_u16 = TypeId(1);
        let t_usize = TypeId(2);
        let t_slice_u16 = TypeId(3);
        let t_ref_slice_u16 = TypeId(4);
        let t_ref_u16 = TypeId(5);
        let t_iter = TypeId(6);
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_usize),
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice_u16,
            name: None,
            kind: TypeKind::Slice(t_u16),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(2).unwrap()),
            js: JsFacts::plain(t_slice_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_slice_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u16,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_slice_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_ref_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_iter,
            name: Some(sym_iter),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: vec![t_u16],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: sym_iter,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        mires_object::jir::types::FieldDescriptor {
                            key: mires_object::jir::types::FieldKey::Name(sym_slice),
                            ty: t_ref_slice_u16,
                            offset: 0,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: sized(16, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_iter)
            },
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_slice_u16, t_usize, t_iter],
                result: t_u16,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let s = b.param(t_ref_slice_u16, NO_ORIGIN);
        let i = b.param(t_usize, NO_ORIGIN);
        let it = b.param(t_iter, NO_ORIGIN);
        let elem_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(i)],
                mutable: false,
            },
            t_ref_u16,
            NO_ORIGIN,
        );
        let read_v = b.op(e, OpKind::Deref(elem_ref), t_u16, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(read_v)));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.names.insert(s, "s".to_owned());
        plan.names.insert(i, "i".to_owned());
        plan.names.insert(it, "it".to_owned());
        plan.names.insert(elem_ref, "er".to_owned());
        plan.names.insert(read_v, "r".to_owned());

        let mut heap = HeapPlan::default().with_native_vec(true);
        heap.set_utf16_str_enabled(true);
        let items = crate::lower::js::host::ItemIndex::new();
        let glue = crate::lower::js::host::DropGlueIndex::new();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &glue,
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let opts = Opts::default().with_optimized();
        let summary = ItemSummary::synthetic_available(crate::item::JsName::from("g"), None);
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        let via_borrow =
            jsast::expr_to_string(&cx.emit_read_u16_slot_val(jsast::id("er"), Some(elem_ref)));
        assert_eq!(
            via_borrow, "er.$b.charCodeAt(er.$o)",
            "BorrowView([Deref, Index]) on &[u16] must emit direct charCodeAt"
        );

        let iter_slot = ptr::slot(jsast::member(jsast::id("it"), "slice"), jsast::id("i"));
        let via_iter_field = jsast::expr_to_string(&cx.emit_read_u16_slot_val(iter_slot, None));
        assert_eq!(
            via_iter_field, "it.slice.charCodeAt(i)",
            "struct field it.slice: &[u16] must emit direct charCodeAt without typeof"
        );
    }
}
