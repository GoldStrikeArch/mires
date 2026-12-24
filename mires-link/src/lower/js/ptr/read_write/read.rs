//! Raw pointer dereference reads, World-2 scalar reads, byte/u16 slot reads, and flat/PodFlat
//! array window reads.

use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{OpKind, RBlockId, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::semantic::CastKind;
use mires_object::jir::types::{FloatWidth, IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::ast_util::is_one_num;
use super::super::super::value::{self, is_slot_pointee, size_of};
use super::super::super::{match_shim_member, shim_call, JsCx};
use super::super::{
    is_non_object_literal, parse_slot_literal, peel_seq, peel_seq_ref, prop_access, sequenced_vec,
    slot_element_read, unwrap_offset_cond, RawPtrExpr, SlotExpr, SlotLiteralKind,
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
    /// JS Array / `Uint16Array` (from a stack local cell or fixed `[u16; N]`).
    pub(in super::super::super) fn emit_read_u16_slot(&mut self, pointer: Expr) -> Expr {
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
