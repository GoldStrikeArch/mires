//! Core JS pointer cast lowering: slice/array/scalar pointer casts, nested array reshape,
//! byte-pointer unscaling, and identity-free `raw_array_to_ref` emission.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, OFF, PTR};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::super::super::{pod_codec, rvalue, shim_call, JsCx, Res};
use super::super::cast_aggregate::{
    has_distinct_indirect_field_shape, is_distinct_homogeneous_bytes_pair,
    is_distinct_homogeneous_elems_pair, AggregateCastPair, InitAggPtrCast,
};
use super::super::offset::{extract_window_ptr_add, extract_window_slot};
use super::super::read_write::is_typed_array_of;
use super::super::{
    offset_plus, sequenced, sequenced_vec, unwrap_offset_cond, unwrap_rt_box, FatSliceExpr,
    RawPtrExpr, ScaledSlotExpr, SlotExpr, WindowSlotExpr,
};
use super::repr::{
    direct_reprs_differ, equal_size_tagged_enum_payload_key, has_zero_len_array_of,
    is_struct_vs_array_pair, peel_nested_arrays, same_array_repr, type_fp, DirectRepr,
};
use super::same_width::SameWidthDirectCast;
use super::{CastMaterialization, PointerCast, CAST_DEPTH};

impl<'a> JsCx<'a> {
    /// Returns `true` when a `*mut/*const MaybeUninit<T> -> *mut/*const T` cast (`result`) can
    /// soundly elide `__rt.pod_init_slot` (`$_W`) without leaving any read or partial field write
    /// observing `undefined`:
    /// - Case 1 (immediate whole-slot overwrite): within the current basic block after the cast,
    ///   before any other use of `result` and before any intervening side-effecting op, `result`
    ///   is overwritten wholesale by `write_via_move` / `StoreThrough` / `copy_nonoverlapping`
    ///   (with constant count `>= 1` and matching pointee `T`), which handles an `undefined` slot.
    /// - Case 2 (already initialized local cell): `src` is a whole-cell `RawView`/`BorrowView`
    ///   over a local `Root::Cell(c)` that was already whole-slot initialized earlier in the same
    ///   basic block (e.g. the second cast `tmp.as_ptr()` in `core::ptr::swap`), with no
    ///   intervening `CellAlloc(c)` or potentially uninitialized store to `c`.
    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed forward overwrite and backward already-initialized cell verifier for pod_init_slot cast elision"
    )]
    pub(in super::super::super) fn can_elide_pod_init_slot_cast(
        &self,
        result: ValueId,
        src: ValueId,
        from_ty: TypeId,
        to_ty: TypeId,
        from_pointee: TypeId,
        to_pointee: TypeId,
    ) -> bool {
        use mires_jir_ssa::repr::{OpKind, Root};
        use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue};
        use mires_object::jir::types::PointerForm;

        if !self.opts.is_optimized() {
            return false;
        }
        let table = self.table;
        let from = table.peeled(from_pointee);
        let to = table.peeled(to_pointee);
        if from != to
            || !table.crosses_transparent_union(from_pointee)
            || table.crosses_transparent_union(to_pointee)
            || self.pod_flat_layout(to).is_some()
            || self.type_contains_flat_fields(to)
            || !is_slot_pointee(table, to)
            || table.pointer_form(to_ty) != Some(PointerForm::Slot)
            || table.is_indirect(from_pointee)
        {
            return false;
        }
        if !value::is_raw(table, from_ty)
            && !matches!(
                value::kind(table, table.peeled(from_ty)),
                Some(TypeKind::Reference { .. })
            )
        {
            return false;
        }
        let sum = self.ptr_summary_of_val(Some(result));
        if sum.world.is_world2_linear()
            || sum.world.needs_w2_guard()
            || sum.byte_view.raw_byte_derefs()
        {
            return false;
        }
        let Some((block_id, cast_idx)) =
            self.func.blocks.iter_enumerated().find_map(|(bid, blk)| {
                blk.plain_ops
                    .iter()
                    .position(|op| op.result == Some(result))
                    .map(|idx| (bid, idx))
            })
        else {
            return false;
        };
        let block = &self.func.blocks[block_id];

        let peel_ptr = |mut v: ValueId| -> ValueId {
            for _ in 0..8 {
                let Some(def) = self.def_of(v) else {
                    break;
                };
                match def.kind {
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = inner,
                    _ => break,
                }
            }
            v
        };
        let const_usize = |mut v: ValueId| -> Option<u64> {
            for _ in 0..8 {
                let def = self.def_of(v)?;
                match def.kind {
                    OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                        return u64::try_from(bits).ok()
                    }
                    OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
                    _ => return None,
                }
            }
            None
        };
        let whole_slot_overwrite_dst = |op: &mires_jir_ssa::repr::Op| -> Option<(ValueId, bool)> {
            match &op.kind {
                OpKind::StoreThrough { ptr: dst, v } => {
                    let v_ty = self.func.values[*v].ty;
                    (table.peeled(v_ty) == to && !table.crosses_transparent_union(v_ty))
                        .then_some((*dst, false))
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => match self.interns.str(*name)? {
                    "write_via_move"
                    | "volatile_store"
                    | "unaligned_volatile_store"
                    | "nontemporal_store"
                        if args.len() == 2 =>
                    {
                        let pointee = types
                            .first()
                            .copied()
                            .or_else(|| value::pointee_of(table, self.func.values[args[0]].ty))?;
                        (table.peeled(pointee) == to && !table.crosses_transparent_union(pointee))
                            .then_some((args[0], false))
                    }
                    "copy_nonoverlapping" if args.len() == 3 => {
                        let src_pt = value::pointee_of(table, self.func.values[args[0]].ty)?;
                        let dst_pt = value::pointee_of(table, self.func.values[args[1]].ty)?;
                        (const_usize(args[2]).is_some_and(|c| c >= 1)
                            && table.peeled(src_pt) == to
                            && !table.crosses_transparent_union(src_pt)
                            && table.peeled(dst_pt) == to
                            && !table.crosses_transparent_union(dst_pt))
                        .then_some((args[1], true))
                    }
                    _ => None,
                },
                _ => None,
            }
        };

        // Case 1: forward scan in the current block for an immediate whole-slot overwrite of
        // `result` before any other use of `result` or any intervening side-effecting op.
        let op_uses_result = |op: &mires_jir_ssa::repr::Op| {
            let mut found = false;
            op.kind.for_each_use(|u| {
                if u == result {
                    found = true;
                }
            });
            found
        };
        let is_pure_intervening = |kind: &OpKind| {
            matches!(
                kind,
                OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::Cast { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Binary {
                        op: BinaryOp::Add
                            | BinaryOp::Sub
                            | BinaryOp::Mul
                            | BinaryOp::BitAnd
                            | BinaryOp::BitOr
                            | BinaryOp::BitXor
                            | BinaryOp::Shl
                            | BinaryOp::Shr
                            | BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp
                            | BinaryOp::AddWithOverflow
                            | BinaryOp::SubWithOverflow
                            | BinaryOp::MulWithOverflow
                            | BinaryOp::AddUnchecked
                            | BinaryOp::SubUnchecked
                            | BinaryOp::MulUnchecked
                            | BinaryOp::ShlUnchecked
                            | BinaryOp::ShrUnchecked,
                        ..
                    }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
            )
        };
        let matches_result = |mut v: ValueId| -> bool {
            for _ in 0..8 {
                if v == result {
                    return true;
                }
                let Some(def) = self.def_of(v) else {
                    break;
                };
                match def.kind {
                    OpKind::Copy(inner)
                    | OpKind::Move(inner)
                    | OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = inner,
                    _ => break,
                }
            }
            v == result
        };
        for op in &block.plain_ops[cast_idx + 1..] {
            if let Some((dst, is_copy)) = whole_slot_overwrite_dst(op) {
                if matches_result(dst) {
                    // Make sure the source operand does not itself read `result`.
                    let src_uses_result = match &op.kind {
                        OpKind::StoreThrough { v, .. } => *v == result,
                        OpKind::Intrinsic { args, .. } if is_copy => {
                            args[0] == result || args[2] == result
                        }
                        OpKind::Intrinsic { args, .. } => args[1] == result,
                        _ => true,
                    };
                    if !src_uses_result {
                        return true;
                    }
                }
            }
            if op_uses_result(op) {
                // Allow pure pointer copies/casts of `result`? Keep strict: stop on any use.
                break;
            }
            if !is_pure_intervening(&op.kind) {
                break;
            }
        }

        // Case 2: backward scan for an already-initialized local `Cell<MaybeUninit<T>>` (e.g.
        // `tmp.as_ptr()` after `copy_nonoverlapping(x, tmp.as_mut_ptr(), 1)` in `core::ptr::swap`).
        let root_cell = match self.def_of(peel_ptr(src)).map(|d| &d.kind) {
            Some(OpKind::RawView {
                root: Root::Cell(c),
                path,
                ..
            })
            | Some(OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }) if path.is_empty() => Some(*c),
            _ => None,
        };
        if let Some(cell) = root_cell {
            let ptr_targets_cell = |p: ValueId| -> bool {
                matches!(
                    self.def_of(peel_ptr(p)).map(|d| &d.kind),
                    Some(
                        OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } | OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        }
                    ) if *c == cell && path.is_empty()
                )
            };
            for op in block.plain_ops[..cast_idx].iter().rev() {
                if let Some((dst, _)) = whole_slot_overwrite_dst(op) {
                    if ptr_targets_cell(dst) {
                        return true;
                    }
                }
                match &op.kind {
                    OpKind::CellAlloc(c) if *c == cell => break,
                    OpKind::CellStore { cell: c, .. } if *c == cell => break,
                    OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop {
                        glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                        ..
                    } => break,
                    _ => {}
                }
            }
        }
        false
    }

    /// `value as *const to_pointee` (`ptr.rs::cast_pointer`).
    pub fn cast_pointer(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        if let Some(converted) = self.cast_str(from_pointee, to_pointee, value.clone()) {
            return converted;
        }
        self.cast_pointer_at(
            from_pointee,
            to_pointee,
            value,
            0,
            CastMaterialization::AllowDeferred,
        )
    }

    /// Like [`Self::cast_pointer`], but always materializes a real runtime pointer/view instead
    /// of emitting a deferred or elided carrier audited only for direct `OpKind::Cast` ops.
    pub(in super::super) fn cast_pointer_materialized(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        if let Some(converted) = self.cast_str(from_pointee, to_pointee, value.clone()) {
            return converted;
        }
        self.cast_pointer_at(
            from_pointee,
            to_pointee,
            value,
            0,
            CastMaterialization::Materialized,
        )
    }

    pub(super) fn cast_pointer_at(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        depth: u32,
        materialization: CastMaterialization,
    ) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Ok(self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                self.type_display(from_pointee),
                self.type_display(to_pointee),
            )));
        }
        let from = table.peeled(from_pointee);
        let to = table.peeled(to_pointee);
        if from == to {
            if table.crosses_transparent_union(from_pointee)
                && !table.crosses_transparent_union(to_pointee)
                && self.pod_flat_layout(to).is_none()
            {
                if self.type_contains_flat_fields(to) {
                    if let Some(init_val) = self.flat_fields_init_slot_value(to, 0) {
                        return Ok(self.emit_flat_fields_init_slot_guarded(
                            value,
                            init_val,
                            materialization,
                        ));
                    }
                    return Ok(value);
                }
                if let Some((pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
                    self.classify_pod_byte_dag(to)
                {
                    return Ok(if materialization == CastMaterialization::Callback {
                        shim_call(ShimHelper::PodInitSlot, vec![value, dag])
                    } else {
                        self.emit_pod_init_slot_value_guarded(value, dag)
                    });
                }
                if let Some((_, _, dag)) = self.classify_pod_elem_dag_auto(to) {
                    return Ok(if materialization == CastMaterialization::Callback {
                        shim_call(ShimHelper::PodInitSlot, vec![value, dag])
                    } else {
                        self.emit_pod_init_slot_value_guarded(value, dag)
                    });
                }
            }
            return Ok(value);
        }
        if self.utf16_str_enabled() {
            if crate::analysis::utf16_str::is_u16_slice_ty(table, from) {
                if crate::analysis::utf16_str::is_u16_ty(table, to) {
                    return Ok(ptr::slot(value, jsast::num(0)));
                }
                if let Some(length) =
                    crate::analysis::utf16_str::is_u16_array_ty(table, to).filter(|&n| n > 0)
                {
                    return Ok(self.cast_utf16_slice_to_array_ptr(value, length, materialization));
                }
            } else if crate::analysis::utf16_str::is_u16_ty(table, from) {
                if let Some(length) =
                    crate::analysis::utf16_str::is_u16_array_ty(table, to).filter(|&n| n > 0)
                {
                    return Ok(self.cast_utf16_elem_to_array_ptr(value, length, materialization));
                }
            }
        }
        if table.is_zst(to) {
            // A slice of zero-sized elements holds them nowhere: its `buf` is the data pointer it
            // was built from, which is the one address every element has (`place.rs`,
            // `JsPlace::Unit`). `as_ptr`, `cast::<()>` and `addr_eq` all answer it.
            if let Some(TypeKind::Slice(element)) = value::kind(table, from) {
                if table.is_zst(*element) {
                    return Ok(ptr::slot_buf(value));
                }
            }
            // Casting a raw pointer to `*const ()` / `*mut ()` is not a dereference: a raw pointer
            // to an indirect aggregate or array may be null (`0`), dangling (`4`/`8`, e.g. empty
            // `Vec::as_mut_ptr()` passed into `NonNull::new_unchecked::precondition_check` under
            // `-Cdebug-assertions=on`), or point to uninitialized/one-past-the-end storage. Keep
            // the zero-cost `unwrap_rt_box` fast path for `&x as *const T as *const ()`, and route
            // general raw pointers through `__rt.erase_indirect` / `__rt.erase_array`.
            let reference = if self.soa_layout(from).is_none()
                && table.unsized_tail(from).is_none()
                && is_slot_pointee(table, from)
                && table.is_indirect(from)
            {
                match unwrap_rt_box(unwrap_offset_cond(value)) {
                    Ok((prefix, inner)) => sequenced_vec(prefix, inner),
                    Err(raw) => {
                        if let Some((element, length)) = self.flat_array_shape(from) {
                            let mut args = vec![
                                raw,
                                jsast::num(length as f64),
                                jsast::num(size_of(table, element).unwrap_or(0) as f64),
                            ];
                            if let Some(total) = size_of(table, from).filter(|&s| s > 1) {
                                args.push(jsast::num(total as f64));
                            }
                            shim_call(ShimHelper::EraseArray, args)
                        } else {
                            let mut args = vec![raw];
                            if let Some(size) = size_of(table, from).filter(|&s| s > 1) {
                                args.push(jsast::num(size as f64));
                            }
                            shim_call(ShimHelper::EraseIndirect, args)
                        }
                    }
                }
            } else if materialization == CastMaterialization::Callback {
                self.raw_to_ref_guarded_callback(from, value)
            } else {
                self.raw_to_ref(from, value)
            };
            let reference = if table.unsized_tail(from).is_some()
                || matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. }))
            {
                jsast::member(reference, PTR)
            } else {
                reference
            };
            let (erase_ty, erase_pointee, is_slice_src) = match value::kind(table, from) {
                Some(TypeKind::Slice(element)) => (table.peeled(*element), *element, true),
                _ => (from, from_pointee, false),
            };
            if !is_slice_src && table.is_indirect(erase_ty) {
                if let Some(chain) = self.offset0_strict_prefix_chain(erase_ty) {
                    let chain = self.hoist_ptr_const("$np", chain);
                    return Ok(shim_call(ShimHelper::NotePrefix, vec![reference, chain]));
                }
            }
            return Ok(match size_of(table, erase_ty) {
                Some(size) if size > 1 && (is_slice_src || !table.is_indirect(erase_ty)) => {
                    let mut arguments = vec![reference, jsast::num(size as f64)];
                    if !table.is_indirect(erase_ty) {
                        if let Some(kind) = self.scalar_view_kind(erase_pointee) {
                            arguments.push(kind);
                        }
                    }
                    shim_call(ShimHelper::Erase, arguments)
                }
                _ => reference,
            });
        }
        if table.is_zst(from) {
            // Erasure can carry a scaled byte view or element size (`es`) through `*const ()`.
            // Restore its units just as a sized `aggregate_raw_ptr` does, rather than treating it as a reference.
            return Ok(match size_of(table, to) {
                Some(size) => {
                    let signed_byte = matches!(
                        value::kind(table, to),
                        Some(TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W8,
                        })
                    );
                    RawPtrExpr::from_expr(value)
                        .thin(size, signed_byte)
                        .into_expr()
                }
                None => self.ref_to_raw(to, value),
            });
        }
        self.cast_pointer_sized(PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
            materialization,
        })
    }

    /// Materializes a read-only `*const [u16] -> *const [u16; N]` cast (`as_chunks`) from a bare
    /// JS UTF-16 `string` into a `Uint16Array` window slot `{ $b, $o: 0, $w: N }`.
    fn cast_utf16_slice_to_array_ptr(
        &mut self,
        value: Expr,
        length: u64,
        materialization: CastMaterialization,
    ) -> Expr {
        let mk_buf = |s: Expr| {
            jsast::member(
                shim_call(
                    ShimHelper::HstrToU16Vec,
                    vec![
                        s.clone(),
                        jsast::num(0),
                        jsast::member(s, "length"),
                        jsast::num(0),
                    ],
                ),
                "buf",
            )
        };
        if materialization == CastMaterialization::Callback {
            let s = jsast::id("$s");
            return jsast::call(
                jsast::arrow(
                    vec!["$s".to_owned()],
                    ptr::window_slot(mk_buf(s), jsast::num(0), length),
                ),
                vec![value],
            );
        }
        let (setup, s) = self.reread(value, &[]);
        sequenced(setup, ptr::window_slot(mk_buf(s), jsast::num(0), length))
    }

    /// Lowers a read-only `*const u16 -> *const [u16; N]` cast under `Utf16StrPlan`, where `p.$b`
    /// may be either a bare JS UTF-16 `string` (from `&[u16]::as_ptr` + optional `offset`) or a
    /// `Uint16Array`/Array buffer.
    fn cast_utf16_elem_to_array_ptr(
        &mut self,
        value: Expr,
        length: u64,
        materialization: CastMaterialization,
    ) -> Expr {
        let build_from_slot = |p: Expr, b: Expr| -> Expr {
            let is_str = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, b.clone()),
                jsast::string("string"),
            );
            let ta_buf = jsast::member(
                shim_call(
                    ShimHelper::HstrToU16Vec,
                    vec![
                        b.clone(),
                        jsast::num(0),
                        jsast::member(b.clone(), "length"),
                        jsast::num(0),
                    ],
                ),
                "buf",
            );
            if length == 1 {
                jsast::cond(
                    is_str,
                    ptr::window_slot(ta_buf, ptr::slot_off(p.clone()), 1),
                    SlotExpr::from_expr(p).into_pod_window(None).into_expr(),
                )
            } else {
                let resolved_buf = jsast::cond(is_str, ta_buf, b);
                ptr::window_slot(resolved_buf, ptr::slot_off(p), length)
            }
        };
        if materialization == CastMaterialization::Callback {
            let p = jsast::id("$p");
            let b = jsast::id("$b");
            let body = build_from_slot(p.clone(), b);
            return jsast::call(
                jsast::arrow_block(
                    vec!["$p".to_owned()],
                    vec![jsast::const_("$b", ptr::slot_buf(p)), jsast::ret(body)],
                ),
                vec![value],
            );
        }
        let (p_setup, p) = self.reread(value, &[BUF, OFF]);
        let (b_setup, b) = self.reread(ptr::slot_buf(p.clone()), &[]);
        let mut seq = Vec::new();
        if let Some(s) = p_setup {
            seq.push(s);
        }
        if let Some(s) = b_setup {
            seq.push(s);
        }
        sequenced_vec(seq, build_from_slot(p, b))
    }

    pub(super) fn cast_slice_to_slice(
        &mut self,
        from_element: TypeId,
        to_element: TypeId,
        value: Expr,
        depth: u32,
        materialization: CastMaterialization,
    ) -> Res<Expr> {
        let table = self.table;
        let from_el = table.peeled(from_element);
        let to_el = table.peeled(to_element);
        if let (Some(from_size), Some(to_size)) = (size_of(table, from_el), size_of(table, to_el)) {
            if from_size == to_size {
                if let Some(converted) = self.cast_equal_size_slice(from_el, to_el, &value) {
                    return Ok(converted);
                }
                if !table.is_indirect(from_el) && !table.is_indirect(to_el) {
                    if let Some(converted) =
                        self.cast_same_width_direct_ptr_at(SameWidthDirectCast {
                            to_pointee: to_element,
                            from: from_el,
                            to: to_el,
                            size: from_size,
                            value: &value,
                            depth,
                        })
                    {
                        return converted;
                    }
                    // Same-width numeric float <-> integer slices (`*const [f32] <-> *const [u32]`)
                    // fall through to the fat-slice rebuild path below (`scale_scalar` +
                    // `unscale_scalar`) so TypedArray slices stay zero-copy while preserving `$l`.
                    let is_float_int_pair = matches!(
                        (DirectRepr::of(table, from_el), DirectRepr::of(table, to_el)),
                        (DirectRepr::Float(_), DirectRepr::Int { .. })
                            | (DirectRepr::Int { .. }, DirectRepr::Float(_))
                    );
                    if !is_float_int_pair
                        && !direct_reprs_differ(
                            table,
                            self.interns,
                            self.plans.pod_flat,
                            from_el,
                            to_el,
                        )
                    {
                        return Ok(value);
                    }
                } else if same_array_repr(table, self.plans.pod_flat, from_el, to_el, 0)
                    || (table.is_indirect(from_el) == table.is_indirect(to_el)
                        && !is_struct_vs_array_pair(table, self.plans.pod_flat, from_el, to_el)
                        && equal_size_tagged_enum_payload_key(table, from_el, to_el).is_none()
                        && !is_distinct_homogeneous_bytes_pair(
                            table,
                            self.interns,
                            self.plans.pod_flat,
                            from_el,
                            to_el,
                        )
                        && !is_distinct_homogeneous_elems_pair(
                            table,
                            self.interns,
                            self.plans.pod_flat,
                            from_el,
                            to_el,
                        )
                        && !has_distinct_indirect_field_shape(
                            table,
                            self.interns,
                            self.plans.pod_flat,
                            from_el,
                            to_el,
                        ))
                {
                    return Ok(value);
                }
            }
        }
        // Different-sized or representation-changing raw slice pointer cast (`*const [u8] as
        // *const [u16]`, `*const [PairU32] as *const [PairI32]`, etc.): Rust preserves the slice
        // length metadata `$l` unchanged while converting the thin data pointer.
        let (setup, slice_expr, callback_arg) = if materialization == CastMaterialization::Callback
        {
            (None, jsast::id("$s"), Some(value))
        } else {
            let (setup, slice_expr) = self.reread(value, &[BUF, OFF, ptr::LEN]);
            (setup, slice_expr, None)
        };
        let slice = FatSliceExpr::from_expr(slice_expr);
        let thin = if table.is_zst(from_el) {
            slice.buf()
        } else {
            SlotExpr::new(slice.buf(), slice.off()).into_expr()
        };
        let inner_mat = if materialization == CastMaterialization::Callback {
            CastMaterialization::Callback
        } else {
            CastMaterialization::Materialized
        };
        let converted = match self.cast_scalar_reinterp_ptr(from_element, to_element, thin) {
            Ok(reinterp) => reinterp,
            Err(thin) => {
                self.cast_pointer_at(from_element, to_element, thin, depth + 1, inner_mat)?
            }
        };
        let len_expr = slice.len();
        let rebuilt = if table.is_zst(to_el) {
            FatSliceExpr::new(converted, jsast::num(0), len_expr).into_expr()
        } else {
            let c_id = jsast::id("$c");
            let l_id = jsast::id("$l");
            let is_obj = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, c_id.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, c_id.clone()),
                    jsast::string("object"),
                ),
            );
            let with_len = jsast::method_call(
                jsast::id("Object"),
                "assign",
                vec![
                    jsast::object(Vec::new()),
                    c_id.clone(),
                    jsast::object_of(vec![(ptr::LEN, l_id.clone())]),
                ],
            );
            jsast::call(
                jsast::arrow(
                    vec!["$c".to_owned(), "$l".to_owned()],
                    jsast::cond(is_obj, with_len, ptr::fat_slice(c_id, jsast::num(0), l_id)),
                ),
                vec![converted, len_expr],
            )
        };
        if let Some(arg) = callback_arg {
            Ok(jsast::call(
                jsast::arrow(vec!["$s".to_owned()], rebuilt),
                vec![arg],
            ))
        } else {
            Ok(sequenced(setup, rebuilt))
        }
    }

    fn cast_pointer_sized(&mut self, cast: PointerCast) -> Res<Expr> {
        let table = self.table;
        let from_pointee = cast.from_pointee;
        let to_pointee = cast.to_pointee;
        let from = cast.from;
        let to = cast.to;
        let depth = cast.depth;
        let materialization = cast.materialization;
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`",
                this.type_display(from_pointee),
                this.type_display(to_pointee),
            )))
        };
        if table.unsized_tail(to).is_some() {
            return self.reshape_to_tail(from, to, cast.value);
        }
        if table.unsized_tail(from).is_some() {
            return Ok(jsast::member(cast.value, PTR));
        }
        match (value::kind(table, from), value::kind(table, to)) {
            (Some(TypeKind::Slice(from_element)), Some(TypeKind::Slice(to_element))) => {
                return self.cast_slice_to_slice(
                    *from_element,
                    *to_element,
                    cast.value,
                    depth,
                    materialization,
                );
            }
            (Some(TypeKind::Slice(element)), _) => {
                if self.cast_expr_is_world2_linear(&cast.value)
                    && crate::analysis::ptr_world::is_byte_scalar_ty(table, *element)
                {
                    let extracted = self.extract_world2_byte_slice_addr(cast.value);
                    let to_size = size_of(table, to).unwrap_or(0);
                    let to_is_w2_arr =
                        crate::analysis::ptr_world::w2_byte_array_shape(table, to).is_some();
                    if table.peeled(*element) == to
                        || to_is_w2_arr
                        || (!table.is_indirect(to)
                            && (to_size == 1 || self.scalar_view_kind(to_pointee).is_some()))
                    {
                        return Ok(extracted);
                    }
                    return self.cast_pointer_at(
                        *element,
                        to,
                        extracted,
                        depth + 1,
                        materialization.nested(),
                    );
                }
                return self.cast_pointer_at(
                    *element,
                    to,
                    cast.value,
                    depth + 1,
                    materialization.nested(),
                );
            }
            (Some(TypeKind::Dynamic { .. }), _) => {
                return Ok(shim_call(
                    ShimHelper::Unref,
                    vec![jsast::member(cast.value, PTR)],
                ));
            }
            (_, Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })) => return unsupported(self),
            (Some(TypeKind::Foreign(_)), _) | (_, Some(TypeKind::Foreign(_))) => {
                // `extern type` pointers are thin opaque pointers with no layout in Rust; casting
                // to/from another thin pointer preserves the raw pointer representation as-is.
                return Ok(cast.value);
            }
            _ => {}
        }
        let (Some(from_size), Some(to_size)) = (size_of(table, from), size_of(table, to)) else {
            return unsupported(self);
        };
        if same_array_repr(table, self.plans.pod_flat, from, to, 0) {
            return Ok(cast.value);
        }
        let from_is_w2_arr = crate::analysis::ptr_world::w2_byte_array_shape(table, from).is_some();
        let to_is_w2_arr = crate::analysis::ptr_world::w2_byte_array_shape(table, to).is_some();
        let from_w2_ok = from_is_w2_arr
            || (!table.is_indirect(from)
                && (from_size == 1 || self.scalar_view_kind(from_pointee).is_some()));
        let to_w2_ok = to_is_w2_arr
            || (!table.is_indirect(to)
                && (to_size == 1 || self.scalar_view_kind(to_pointee).is_some()));
        if self.cast_expr_is_world2_linear(&cast.value) && from_w2_ok && to_w2_ok {
            return Ok(cast.value);
        }
        if let Some(reshaped) =
            self.try_cast_nested_array_reshape(from, to, from_size, to_size, &cast.value)
        {
            return Ok(reshaped);
        }
        let is_vec_alloc_hook = matches!(
            self.plans
                .items
                .get(&self.func.item)
                .and_then(|e| e.standard),
            Some(
                mires_object::jir::semantic::StandardOperation::TypedAlloc
                    | mires_object::jir::semantic::StandardOperation::TypedRealloc
                    | mires_object::jir::semantic::StandardOperation::TypedDealloc
            )
        );
        if let Some(windowed) = self.cast_pointer_to_array(&cast, from_size, is_vec_alloc_hook)? {
            return Ok(windowed);
        }
        if let Some((element, length)) = self.flat_array_shape(from) {
            if let Some(expr) =
                self.cast_array_pointer(&cast, element, length, is_vec_alloc_hook)?
            {
                return Ok(expr);
            }
        }
        // Pointer-to-reference cast where the inner referents have distinct JS representations
        // (e.g. `generic_array::transmute::<&GenericArray<u8, N>, &[u8; N]>` casting
        // `*const (&GenericArray<u8, N>) -> *const (&[u8; N])`).
        if from_size == to_size && from_size == 4 {
            if let Some(view) = self.cast_ref_to_pod_byte_array(from, to, &cast.value) {
                return Ok(view);
            }
        }
        if from_size == to_size && !table.is_indirect(from) && !table.is_indirect(to) {
            if let Some(converted) = self.cast_same_width_direct_ptr_at(SameWidthDirectCast {
                to_pointee,
                from,
                to,
                size: from_size,
                value: &cast.value,
                depth,
            }) {
                return converted;
            }
        }
        if from_size == 4 && to_size == 4 && (table.is_indirect(from) || table.is_indirect(to)) {
            if let Some(converted) = self.cast_tagged_ptr_option_view(from, to, &cast.value, depth)
            {
                return converted;
            }
        }
        if from_size == to_size
            && table.is_indirect(from) == table.is_indirect(to)
            && (table.is_indirect(from)
                || !direct_reprs_differ(table, self.interns, self.plans.pod_flat, from, to))
            && !is_struct_vs_array_pair(table, self.plans.pod_flat, from, to)
            && equal_size_tagged_enum_payload_key(table, from, to).is_none()
            && !is_distinct_homogeneous_bytes_pair(
                table,
                self.interns,
                self.plans.pod_flat,
                from,
                to,
            )
            && !is_distinct_homogeneous_elems_pair(
                table,
                self.interns,
                self.plans.pod_flat,
                from,
                to,
            )
            && !has_distinct_indirect_field_shape(
                table,
                self.interns,
                self.plans.pod_flat,
                from,
                to,
            )
        {
            return Ok(cast.value);
        }
        if let Some(expr) = self.cast_pointer_aggregate_or_uninit(&cast, from_size, to_size)? {
            return Ok(expr);
        }
        unsupported(self)
    }

    /// Handles the aggregate, equal-size tagged-enum payload, and `MaybeUninit`/zero-length
    /// scratch-buffer branches of [`Self::cast_pointer_sized`].
    fn cast_pointer_aggregate_or_uninit(
        &mut self,
        cast: &PointerCast,
        from_size: u64,
        to_size: u64,
    ) -> Res<Option<Expr>> {
        let PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            ref value,
            depth,
            materialization,
        } = *cast;
        let pair = AggregateCastPair {
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            to_size,
        };
        let table = self.table;
        // Equal-size tagged-enum -> offset-0 payload pointer cast (e.g. `Option<String>::as_slice`
        // under `-O`, where rustc folds `(self as *const Option<String>).byte_add(0).cast::<String>()`
        // into a direct `*const Option<String> -> *const String` cast).
        if from_size == to_size {
            if let Some(key) = equal_size_tagged_enum_payload_key(table, from, to) {
                return Ok(Some(shim_call(
                    ShimHelper::PodEnumPayload,
                    vec![value.clone(), self.field_key_expr(key)?],
                )));
            }
        }
        // Uninitialized stack scratch buffer cast (e.g. `core::slice::rotate`'s
        // `MaybeUninit::<([usize; 32], [T; 0])>::uninit().as_mut_ptr() as *mut T`): when the
        // aggregate carries a `[T; 0]` alignment marker, check for uninitialized storage BEFORE
        // projecting offset-0 fields (otherwise `T = usize` would dereference `undefined[0]`) and
        // BEFORE byte-scaling (`T = u8`). Initialized values fall through to the exact normal cast.
        if table.is_indirect(from) && has_zero_len_array_of(table, from, to) {
            let p_id = jsast::id("$p");
            let fallback = self
                .cast_initialized_aggregate_ptr(InitAggPtrCast {
                    pair,
                    value: p_id,
                    depth,
                    allow_temp: false,
                    materialization: CastMaterialization::Materialized,
                })?
                .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                .unwrap_or_else(jsast::null);
            return Ok(Some(shim_call(
                ShimHelper::UninitCast,
                vec![
                    value.clone(),
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    fallback,
                ],
            )));
        }
        if let Some(expr) = self.cast_initialized_aggregate_ptr(InitAggPtrCast {
            pair,
            value: value.clone(),
            depth,
            allow_temp: materialization != CastMaterialization::Callback,
            materialization,
        })? {
            // For `MaybeUninit<Agg> -> *mut T` with no offset-0 prefix or equal-size POD view
            // (where `cast_initialized_aggregate_ptr` only matched byte-scaling), still allow
            // uninitialized scratch allocation while keeping initialized values on `scale`.
            if table.is_indirect(from)
                && table.crosses_transparent_union(from_pointee)
                && to_size == 1
                && !table.is_indirect(to)
                && !(materialization == CastMaterialization::AllowDeferred
                    && self.opts.is_optimized()
                    && self.all_scale_casts_flow_only_to_dealloc(from, to))
                && !matches!(
                    self.classify_pod_byte_dag(from),
                    Some((pod_codec::PodByteKind::HomogeneousBytes, _, _))
                )
                && !(!self.ptr_byte_view_of_expr(value).elide_scale_scalar()
                    && matches!(
                        self.classify_pod_byte_dag(from),
                        Some((pod_codec::PodByteKind::PodScalars, _, _))
                    ))
                && self.reproject_to_field(from, to, value, depth).is_none()
                && self.zero_offset_field(from, to).is_none()
            {
                let fallback = self
                    .cast_initialized_aggregate_ptr(InitAggPtrCast {
                        pair,
                        value: jsast::id("$p"),
                        depth,
                        allow_temp: false,
                        materialization: CastMaterialization::Materialized,
                    })?
                    .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                    .unwrap_or_else(jsast::null);
                return Ok(Some(shim_call(
                    ShimHelper::UninitCast,
                    vec![
                        value.clone(),
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        fallback,
                    ],
                )));
            }
            return Ok(Some(expr));
        }
        if table.is_indirect(from) && table.crosses_transparent_union(from_pointee) {
            return Ok(Some(shim_call(
                ShimHelper::UninitCast,
                vec![
                    value.clone(),
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    jsast::null(),
                ],
            )));
        }
        Ok(None)
    }

    /// Handles casts starting from a fixed-size `[T; N]` array pointer, checking container-of /
    /// field-back projections before unwindowing down to `T`.
    fn cast_array_pointer(
        &mut self,
        cast: &PointerCast,
        element: TypeId,
        length: u64,
        is_vec_alloc_hook: bool,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let rev_fields = self.nonzero_offset_fields(cast.to, Some(cast.from));
        if !rev_fields.is_empty() {
            if !(is_vec_alloc_hook && !table.crosses_transparent_union(cast.from_pointee)) {
                let mut leaf = table.peeled(element);
                while let Some((inner, _)) = self.flat_array_shape(leaf) {
                    leaf = table.peeled(inner);
                }
                if size_of(table, leaf) == Some(1) && !table.is_indirect(leaf) {
                    let unwindowed = WindowSlotExpr::from_expr(jsast::id("$p"))
                        .unwindow(length)
                        .into_expr();
                    if let Ok(fallback) = self.cast_pointer_at(
                        element,
                        cast.to,
                        unwindowed,
                        cast.depth + 1,
                        CastMaterialization::Callback,
                    ) {
                        let fallback_fn = self
                            .hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
                        let pairs =
                            self.hoist_ptr_const("$fp", self.field_offset_pairs_expr(&rev_fields)?);
                        return Ok(Some(shim_call(
                            ShimHelper::UnprojectFieldOr,
                            vec![cast.value.clone(), pairs, fallback_fn],
                        )));
                    }
                }
            }
            return Ok(Some(shim_call(
                ShimHelper::UnprojectField,
                vec![
                    cast.value.clone(),
                    self.field_offset_pairs_expr(&rev_fields)?,
                ],
            )));
        }
        if !(is_vec_alloc_hook && !table.crosses_transparent_union(cast.from_pointee)) {
            let unwindowed = self
                .lower_unwindow_cx(WindowSlotExpr::from_expr(cast.value.clone()), length)
                .into_expr();
            return self
                .cast_pointer_at(
                    element,
                    cast.to,
                    unwindowed,
                    cast.depth + 1,
                    cast.materialization.nested(),
                )
                .map(Some);
        }
        Ok(None)
    }

    /// Lowers a raw array pointer (`*const/mut [E; N]`) to a JS array reference (`&[E; N]` /
    /// `&mut [E; N]`). When `opts.is_optimized()`, `!byte_views.raw_byte_derefs`, `E` is a
    /// TypedArray-eligible scalar, and the array reference SSA value(s) at this site (falling back
    /// to all `&[E; N]` references in `self.func`) are provably identity-free, emits a zero-Proxy
    /// `buf.subarray(off, off + N)` fast path with `__rt.array_ref` fallback.
    pub(in crate::lower::js) fn raw_array_to_ref(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
    ) -> Expr {
        self.raw_array_to_ref_for(pointee, element, length, raw, None)
    }

    pub(in crate::lower::js) fn raw_array_to_ref_for(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
        seed_vals: Option<&[ValueId]>,
    ) -> Expr {
        let elem_size = size_of(self.table, element).filter(|&s| s > 0);
        let fallback_args = |p: Expr| -> Expr {
            let mut args = vec![p, jsast::num(length as f64)];
            if let Some(es) = elem_size {
                args.push(jsast::num(es as f64));
            }
            shim_call(ShimHelper::ArrayRef, args)
        };
        let raw_summary = {
            let mut s = self.ptr_summary_of_expr(&raw);
            if let Some(seeds) = seed_vals {
                for &v in seeds {
                    s = s.join(self.ptr_summary_of_val(Some(v)));
                }
            }
            s
        };
        if !self.opts.is_optimized()
            || length == 0
            || raw_summary.byte_view.raw_byte_derefs()
            || (self.heap().isolated_raw_alloc_needs_byte_slice_ref()
                && raw_summary.may_be_raw_alloc)
        {
            return fallback_args(raw);
        }
        let Some((ctor, _)) = rvalue::typed_array_ctor(self.table, element) else {
            return fallback_args(raw);
        };
        let identity_free = if let Some(seeds) = seed_vals {
            !seeds.is_empty() && self.array_ref_values_identity_free(seeds)
        } else if let Some(inferred) = self.infer_raw_array_ref_seeds(pointee, &raw) {
            self.array_ref_values_identity_free(&inferred)
        } else {
            self.all_array_refs_identity_free(pointee)
        };
        if !identity_free {
            return fallback_args(raw);
        }
        let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
        if let Some((mut seq, buf_raw, off_raw)) = extract_window_slot(&raw, length) {
            let buf = if matches!(buf_raw, Expr::Ident(_)) {
                buf_raw
            } else {
                let (b_stmt, b_id) = self.temp(buf_raw);
                if let Stmt::ExprStmt(e) = b_stmt {
                    seq.push(e);
                }
                b_id
            };
            let off = if matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
                off_raw
            } else {
                let (o_stmt, o_id) = self.temp(off_raw);
                if let Stmt::ExprStmt(e) = o_stmt {
                    seq.push(e);
                }
                o_id
            };
            let off_is_nonneg_num = matches!(off, Expr::Num(n) if n.is_finite() && n >= 0.0);
            let len_check = jsast::binary(
                BinOp::Le,
                offset_plus(&off, length),
                jsast::member(buf.clone(), "length"),
            );
            let cond = if off_is_nonneg_num {
                and(is_typed_array_of(&buf, ctor), len_check)
            } else {
                and(
                    and(
                        is_typed_array_of(&buf, ctor),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, off.clone()),
                            jsast::string("number"),
                        ),
                    ),
                    and(
                        jsast::binary(BinOp::Ge, off.clone(), jsast::num(0)),
                        len_check,
                    ),
                )
            };
            let sub = jsast::method_call(
                buf.clone(),
                "subarray",
                vec![off.clone(), offset_plus(&off, length)],
            );
            let fb = fallback_args(ptr::window_slot(buf, off, length));
            return sequenced_vec(seq, jsast::cond(cond, sub, fb));
        }
        if let Some(wpa) = extract_window_ptr_add(&raw) {
            let seq = wpa.prefix;
            let p = wpa.base;
            let c = wpa.count;
            let off_calc = jsast::binary(
                BinOp::Add,
                ptr::slot_off(p.clone()),
                jsast::binary(BinOp::Mul, c, ptr::slot_window(p.clone())),
            );
            let (off_assign_stmt, off_id) = self.temp(off_calc);
            let off_assign = match off_assign_stmt {
                Stmt::ExprStmt(e) => e,
                _ => unreachable!("invariant: JsCx::temp always returns Stmt::ExprStmt"),
            };
            let cond = and(
                and(
                    and(
                        jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, p.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        ptr::slot_window(p.clone()),
                        jsast::undefined(),
                    ),
                ),
                and(
                    and(
                        is_typed_array_of(&ptr::slot_buf(p.clone()), ctor),
                        and(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                                jsast::string("number"),
                            ),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::unary(UnOp::TypeOf, ptr::slot_window(p.clone())),
                                jsast::string("number"),
                            ),
                        ),
                    ),
                    and(
                        jsast::binary(BinOp::Ge, off_assign, jsast::num(0)),
                        jsast::binary(
                            BinOp::Le,
                            offset_plus(&off_id, length),
                            jsast::member(ptr::slot_buf(p.clone()), "length"),
                        ),
                    ),
                ),
            );
            let sub = jsast::method_call(
                ptr::slot_buf(p),
                "subarray",
                vec![off_id.clone(), offset_plus(&off_id, length)],
            );
            let fb = fallback_args(wpa.fallback_slot);
            return sequenced_vec(seq, jsast::cond(cond, sub, fb));
        }
        let (p_setup, p) = self.reread(raw, &[BUF, OFF, ptr::WINDOW]);
        let cond = and(
            and(
                and(
                    jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(p.clone()),
                    jsast::undefined(),
                ),
            ),
            and(
                and(
                    is_typed_array_of(&ptr::slot_buf(p.clone()), ctor),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                        jsast::string("number"),
                    ),
                ),
                and(
                    jsast::binary(BinOp::Ge, ptr::slot_off(p.clone()), jsast::num(0)),
                    jsast::binary(
                        BinOp::Le,
                        offset_plus(&ptr::slot_off(p.clone()), length),
                        jsast::member(ptr::slot_buf(p.clone()), "length"),
                    ),
                ),
            ),
        );
        let sub = jsast::method_call(
            ptr::slot_buf(p.clone()),
            "subarray",
            vec![
                ptr::slot_off(p.clone()),
                offset_plus(&ptr::slot_off(p.clone()), length),
            ],
        );
        let fb = fallback_args(p);
        sequenced(p_setup, jsast::cond(cond, sub, fb))
    }

    /// Whether the current cast originates in `core/src/slice/mod.rs` (`align_to` /
    /// `align_to_mut`), which validates alignment and whole-element bounds before casting.
    pub(in super::super) fn is_slice_align_to_origin(&self) -> bool {
        self.current_fact()
            .and_then(|fact| self.interns.str(fact.file))
            .is_some_and(|file| file.ends_with("core/src/slice/mod.rs"))
    }

    /// Windows a thin pointer into a `*const/mut [E; N]` slot when `from` matches `E` or is a
    /// Equal-size distinct-shape nested array reshape (e.g. `nalgebra::ArrayStorage::reshape_generic`
    /// casting `[[f64; 2]; 3] -> [[f64; 3]; 2]`): unwindows to the shared leaf element and re-wraps
    /// via `__rt.pod_unelem_view`.
    fn try_cast_nested_array_reshape(
        &self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
    ) -> Option<Expr> {
        if from_size != to_size || from_size == 0 {
            return None;
        }
        let table = self.table;
        let (from_leaf, from_dims) = peel_nested_arrays(table, from)?;
        let (to_leaf, to_dims) = peel_nested_arrays(table, to)?;
        let from_total = from_dims
            .iter()
            .try_fold(1u64, |acc, &n| acc.checked_mul(n))?;
        let to_total = to_dims
            .iter()
            .try_fold(1u64, |acc, &n| acc.checked_mul(n))?;
        if from_leaf != to_leaf || from_dims == to_dims || from_total == 0 || from_total != to_total
        {
            return None;
        }
        // Outer-1 wrapping `[T; N] -> [[T; N]; 1]` (e.g. `slice::from_ref(&[u8; N])`) is a
        // trivial 1-element window handled by `cast_pointer_to_array` (`PodWindowSlot`), avoiding
        // a `PodUnelemView` Proxy (`JSON.stringify` + `Object.defineProperty`).
        if to_dims.first() == Some(&1) && to_dims[1..] == from_dims[..] {
            if let Some((element, _)) = self.flat_array_shape(to) {
                if same_array_repr(table, self.plans.pod_flat, table.peeled(element), from, 0) {
                    return None;
                }
            }
        }
        let (count, dag) =
            pod_codec::classify_nested_array_elem_dag(table, self.interns, to, to_leaf)?;
        let mut flat = value.clone();
        for len in from_dims {
            flat = WindowSlotExpr::from_expr(flat).unwindow(len).into_expr();
        }
        Some(shim_call(
            ShimHelper::PodUnelemView,
            vec![flat, jsast::num(count as f64), dag],
        ))
    }

    /// 1-byte pointer re-keyed to `E` (`ptr.rs::cast_pointer_to_array`).
    fn cast_pointer_to_array(
        &mut self,
        cast: &PointerCast,
        from_size: u64,
        is_vec_alloc_hook: bool,
    ) -> Res<Option<Expr>> {
        let PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            ref value,
            depth,
            materialization,
        } = *cast;
        let table = self.table;
        let Some((to_element, width)) = self.flat_array_shape(to) else {
            return Ok(None);
        };
        let element = table.peeled(to_element);
        let element_size = size_of(table, element);
        let same_elem = same_array_repr(table, self.plans.pod_flat, element, from, 0);
        let keyed: Option<SlotExpr> = if same_elem {
            Some(SlotExpr::from_expr(value.clone()))
        } else if Some(from_size) == element_size
            && !table.is_indirect(from)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(converted) = self.cast_same_width_direct_ptr_at(SameWidthDirectCast {
                to_pointee: to_element,
                from,
                to: element,
                size: from_size,
                value,
                depth,
            }) {
                Some(SlotExpr::from_expr(converted?))
            } else if from_size == 1 {
                Some(SlotExpr::from_expr(value.clone()))
            } else {
                None
            }
        } else if Some(from_size) == element_size
            && from_size > 0
            && (table.is_indirect(from) || table.is_indirect(element))
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            let z_len = self.state.zombies.len();
            let casted = self.cast_pointer_at(
                from_pointee,
                to_element,
                value.clone(),
                depth + 1,
                materialization.nested(),
            )?;
            if self.state.zombies.len() > z_len {
                self.state.zombies.truncate(z_len);
                None
            } else {
                Some(SlotExpr::from_expr(casted))
            }
        } else if from_size == 1
            && !table.is_indirect(from)
            && element_size.is_some()
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            let scaled = ScaledSlotExpr::from_expr(value.clone());
            let target_size = element_size.unwrap_or(1);
            let mk = self.zero_factory(element);
            if table.crosses_transparent_union(from_pointee) {
                let clone_arg = self.non_scalar_clone_arg(to_element);
                Some(scaled.unscale_uninit(target_size, mk, clone_arg))
            } else if let Some(kind) = self.scalar_view_kind(element) {
                Some(scaled.unscale_scalar(target_size, mk, kind, None))
            } else {
                let clone_arg = self.non_scalar_clone_arg(to_element);
                Some(scaled.unscale(target_size, mk, clone_arg, None))
            }
        } else if !self.ptr_byte_view_of_expr(value).elide_scale_scalar()
            && element_size == Some(1)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            }) = value::kind(table, element)
            {
                self.scalar_view_kind(from_pointee).map(|kind| {
                    SlotExpr::from_expr(
                        SlotExpr::from_expr(value.clone())
                            .scale_scalar(from_size, kind, *signed)
                            .into_expr(),
                    )
                })
            } else {
                None
            }
        } else {
            None
        };
        let Some(keyed) = keyed else {
            return Ok(None);
        };
        if width == 1 && same_elem {
            return Ok(Some(keyed.into_pod_window(None).into_expr()));
        }
        if !same_elem {
            return Ok(Some(keyed.into_pod_window(Some(width)).into_expr()));
        }
        Ok(Some(keyed.into_window(self, width).into_expr()))
    }

    /// Equal-size slice pointer conversion when element JS representations differ (e.g.
    /// `*const [GenericArray<u8, U64>] -> *const [[u8; 64]]` in `sha1::compress` or
    /// `*const [GenericArray<i32, U4>] -> *const [[i32; 4]]`).
    fn cast_equal_size_slice(&self, from_el: TypeId, to_el: TypeId, value: &Expr) -> Option<Expr> {
        let table = self.table;
        if from_el == to_el || same_array_repr(table, self.plans.pod_flat, from_el, to_el, 0) {
            return None;
        }
        if self.pod_flat_layout(from_el).is_some() {
            return None;
        }
        if let Some((element, length)) = self.flat_array_shape(to_el) {
            let elem_ty = table.peeled(element);
            if !self.ptr_byte_view_of_expr(value).elide_scale_scalar() {
                if let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, elem_ty)
                {
                    if let Some((pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                        self.classify_pod_byte_dag(from_el)
                    {
                        let mut args = vec![value.clone(), jsast::num(size as f64), dag];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Some(shim_call(ShimHelper::PodByteArraySlice, args));
                    }
                }
            }
            if let Some((count, dag)) = self.classify_pod_elem_dag(from_el, elem_ty, false) {
                if count == length {
                    return Some(shim_call(
                        ShimHelper::PodElemArraySlice,
                        vec![value.clone(), jsast::num(count as f64), dag],
                    ));
                }
            }
        }
        None
    }

    /// Equal-size pointer-to-reference conversion when the pointed-to references name a
    /// homogeneous-byte or homogeneous-element aggregate vs an equal-size array (e.g.
    /// `generic_array::transmute::<&GenericArray<u8, U16>, &[u8; 16]>` or
    /// `generic_array::transmute::<&GenericArray<i32, U4>, &[i32; 4]>`).
    fn cast_ref_to_pod_byte_array(&self, from: TypeId, to: TypeId, value: &Expr) -> Option<Expr> {
        let table = self.table;
        let from_inner = table.peeled(value::pointee_of(table, from)?);
        let to_inner = table.peeled(value::pointee_of(table, to)?);
        if from_inner == to_inner
            || size_of(table, from_inner) != size_of(table, to_inner)
            || same_array_repr(table, self.plans.pod_flat, from_inner, to_inner, 0)
        {
            return None;
        }
        let is_byte_array =
            |ty: TypeId| -> Option<bool> { self.flat_byte_shape(ty).map(|(signed, _)| signed) };
        if let Some(signed) = is_byte_array(to_inner) {
            if self.pod_flat_layout(from_inner).is_none() {
                if let Some((pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                    self.classify_pod_byte_dag(from_inner)
                {
                    let mut args = vec![jsast::id("$v"), jsast::num(size as f64), dag];
                    if signed {
                        args.push(Expr::Bool(true));
                    }
                    let read = jsast::arrow(
                        vec!["$v".to_owned()],
                        shim_call(ShimHelper::PodByteArrayRef, args),
                    );
                    return Some(shim_call(
                        ShimHelper::PodView,
                        vec![value.clone(), read, jsast::null()],
                    ));
                }
            }
        }
        if is_byte_array(from_inner).is_some() && self.pod_flat_layout(to_inner).is_none() {
            if let Some((pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                self.classify_pod_byte_dag(to_inner)
            {
                let read = jsast::arrow(
                    vec!["$v".to_owned()],
                    shim_call(
                        ShimHelper::PodUnbyteRef,
                        vec![jsast::id("$v"), jsast::num(size as f64), dag],
                    ),
                );
                return Some(shim_call(
                    ShimHelper::PodView,
                    vec![value.clone(), read, jsast::null()],
                ));
            }
        }
        if self.pod_flat_layout(from_inner).is_none() {
            if let Some((element, length)) = self.flat_array_shape(to_inner) {
                let elem_ty = table.peeled(element);
                if let Some((count, dag)) = self.classify_pod_elem_dag(from_inner, elem_ty, false) {
                    if count == length {
                        let read = jsast::arrow(
                            vec!["$v".to_owned()],
                            shim_call(
                                ShimHelper::PodElemArrayRef,
                                vec![jsast::id("$v"), jsast::num(count as f64), dag],
                            ),
                        );
                        return Some(shim_call(
                            ShimHelper::PodView,
                            vec![value.clone(), read, jsast::null()],
                        ));
                    }
                }
            }
        }
        if self.pod_flat_layout(to_inner).is_none() {
            if let Some((element, length)) = self.flat_array_shape(from_inner) {
                let elem_ty = table.peeled(element);
                if let Some((count, dag)) = self.classify_pod_elem_dag(to_inner, elem_ty, false) {
                    if count == length {
                        let read = jsast::arrow(
                            vec!["$v".to_owned()],
                            shim_call(
                                ShimHelper::PodUnelemRef,
                                vec![jsast::id("$v"), jsast::num(count as f64), dag],
                            ),
                        );
                        return Some(shim_call(
                            ShimHelper::PodView,
                            vec![value.clone(), read, jsast::null()],
                        ));
                    }
                }
            }
        }
        None
    }

    /// Lowers a 1-byte pointer cast (`*const/mut u8|i8 -> *const/mut To`) to `pod_unbyte_view`,
    /// `unscale_pod_scalar`, `unscale_uninit`, `unscale_scalar`, or `unscale`.
    pub(in crate::lower::js) fn unscale_byte_ptr_to(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: Expr,
    ) -> Expr {
        self.unscale_byte_ptr_to_inner(
            from_pointee,
            to_pointee,
            to,
            to_size,
            ScaledSlotExpr::from_expr(value),
            false,
        )
        .into_expr()
    }

    pub(in super::super) fn unscale_byte_ptr_to_inner(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: ScaledSlotExpr,
        skip_zero_factory: bool,
    ) -> SlotExpr {
        let table = self.table;
        let elide_scale_scalar = self
            .ptr_byte_view_of_expr(value.as_expr())
            .elide_scale_scalar();
        let fp = (!elide_scale_scalar).then(|| type_fp(table, to));
        if !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_none()
            && self.pod_flat_layout(to).is_none()
        {
            if let Some((kind, size, dag)) = self.classify_pod_byte_dag(to) {
                if kind == pod_codec::PodByteKind::HomogeneousBytes
                    || (kind == pod_codec::PodByteKind::PodScalars
                        && !skip_zero_factory
                        && !elide_scale_scalar)
                {
                    return SlotExpr::from_expr(shim_call(
                        ShimHelper::PodUnbyteView,
                        vec![value.into_expr(), jsast::num(size as f64), dag],
                    ));
                }
            }
            if let Some((leaf_ty, count, dag)) = self.classify_pod_elem_dag_auto(to) {
                if count == 1 && value::size_of(table, leaf_ty) == Some(to_size) {
                    if let Some(kind) = self.scalar_view_kind(leaf_ty) {
                        return value.unscale_pod_scalar(to_size, 1, kind, dag, fp);
                    }
                }
            }
        }
        let mk = if skip_zero_factory {
            jsast::null()
        } else {
            self.zero_factory(to_pointee)
        };
        if table.crosses_transparent_union(from_pointee) {
            let clone_arg = self.non_scalar_clone_arg(to_pointee);
            value.unscale_uninit(to_size, mk, clone_arg)
        } else if let Some(kind) = self.scalar_view_kind(to_pointee) {
            value.unscale_scalar(to_size, mk, kind, fp)
        } else {
            let clone_arg = self.non_scalar_clone_arg(to_pointee);
            value.unscale(to_size, mk, clone_arg, fp)
        }
    }

    /// Returns `true` when `root` or any by-value child struct/array/tuple/enum of `root`
    /// is committed by `FlatFieldsPlan` (so `*mut MaybeUninit<T> -> *mut T` must initialize
    /// empty slots using `uninit_value(to)` instead of an unflattened `pod_init_slot` DAG).
    fn type_contains_flat_fields(&self, root: TypeId) -> bool {
        let Some(ff) = self.flat_fields_plan() else {
            return false;
        };
        let table = self.table;
        let mut stack = vec![root];
        let mut seen = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            let p = table.peeled(cur);
            if !seen.insert(p) {
                continue;
            }
            if ff.get(table, p).is_some() {
                return true;
            }
            match table.get(p).map(|d| &d.kind) {
                Some(TypeKind::Adt { kind, .. }) => match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                },
                Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
                Some(TypeKind::Array { element, .. }) => stack.push(*element),
                _ => {}
            }
        }
        false
    }

    /// Synthesizes a fresh JS container matching the lowered layout of `ty` (including nested
    /// `FlatFields` structs/arrays) for `*mut MaybeUninit<T> -> *mut T` slot initialization,
    /// returning `None` for enums/unions/opaque types where empty slots stay `undefined`.
    fn flat_fields_init_slot_value(&self, ty: TypeId, depth: u32) -> Option<Expr> {
        if depth >= 16 {
            return None;
        }
        let table = self.table;
        let peeled = table.peeled(ty);
        let direct = self.uninit_value(peeled);
        if direct != jsast::undefined() {
            return Some(direct);
        }
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => {
                let mut entries = Vec::with_capacity(fields.len());
                for f in fields {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    let key = value::field_key_name(self.interns, f.key)?;
                    let val = self
                        .flat_fields_init_slot_value(f.ty, depth + 1)
                        .unwrap_or_else(jsast::undefined);
                    entries.push((key, val));
                }
                Some(jsast::object(entries))
            }
            Some(TypeKind::Tuple(elems)) => {
                let mut items = Vec::with_capacity(elems.len());
                for &el in elems {
                    let val = if table.is_zst(el) {
                        jsast::undefined()
                    } else {
                        self.flat_fields_init_slot_value(el, depth + 1)
                            .unwrap_or_else(jsast::undefined)
                    };
                    items.push(val);
                }
                Some(jsast::array(items))
            }
            _ => None,
        }
    }

    fn emit_flat_fields_init_slot_guarded(
        &mut self,
        value: Expr,
        init_val: Expr,
        materialization: CastMaterialization,
    ) -> Expr {
        let build_guard = |p: Expr, init_val: Expr| -> Expr {
            let is_obj = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p.clone()),
                    jsast::string("object"),
                ),
            );
            let has_buf = jsast::binary(
                BinOp::StrictNe,
                ptr::slot_buf(p.clone()),
                jsast::undefined(),
            );
            let off = ptr::slot_off(p.clone());
            let slot_val = jsast::index(ptr::slot_buf(p.clone()), off.clone());
            let is_str_off = jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off.clone()),
                jsast::string("string"),
            );
            let has_own = jsast::method_call(
                jsast::member(
                    jsast::member(jsast::id("Object"), "prototype"),
                    "hasOwnProperty",
                ),
                "call",
                vec![ptr::slot_buf(p.clone()), off.clone()],
            );
            let undef_check = jsast::cond(
                is_str_off,
                jsast::binary(
                    BinOp::Or,
                    jsast::not(has_own),
                    jsast::binary(BinOp::StrictEq, slot_val.clone(), jsast::undefined()),
                ),
                jsast::binary(BinOp::StrictEq, slot_val, jsast::undefined()),
            );
            let cond = jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, is_obj, has_buf),
                undef_check,
            );
            let set = jsast::assign(AssignTarget::index(ptr::slot_buf(p.clone()), off), init_val);
            jsast::seq(vec![jsast::binary(BinOp::And, cond, set), p])
        };
        if materialization == CastMaterialization::Callback {
            let param = "$p".to_owned();
            let body = build_guard(jsast::id(param.clone()), init_val);
            return jsast::call(jsast::arrow(vec![param], body), vec![value]);
        }
        let (setup, p) = if super::super::duplicable(&value, &[]) {
            (None, value)
        } else {
            self.reread(value, &[])
        };
        sequenced(setup, build_guard(p, init_val))
    }

    /// Determines whether `expr` evaluates to a `World2Linear` pointer, peeling inlined World-2
    /// arithmetic (`(p + off) >>> 0`), conditionals (`off === 0 ? p : ...`), sequences, slice
    /// wrappers, and struct field accesses (`self.ctrl`) whose [`PtrNode::AdtField`] solved to
    /// `World2Linear`.
    fn cast_expr_is_world2_linear(&self, expr: &Expr) -> bool {
        self.cast_expr_is_world2_linear_at(expr, 0)
    }

    fn cast_expr_is_world2_linear_at(&self, expr: &Expr, depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        if self
            .ptr_summary_of_val_or_expr(None, expr)
            .world
            .is_world2_linear()
        {
            return true;
        }
        match expr {
            Expr::Seq(items) => items
                .last()
                .is_some_and(|last| self.cast_expr_is_world2_linear_at(last, depth + 1)),
            Expr::Assign(_, rhs) => self.cast_expr_is_world2_linear_at(rhs, depth + 1),
            Expr::Cond(_, then_e, else_e) => {
                let t = self.cast_expr_is_world2_linear_at(then_e, depth + 1);
                let f = self.cast_expr_is_world2_linear_at(else_e, depth + 1);
                (t && f)
                    || (t && matches!(else_e.as_ref(), Expr::Num(_)))
                    || (f && matches!(then_e.as_ref(), Expr::Num(_)))
            }
            Expr::Binary(BinOp::UShr, lhs, rhs) if matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0) => {
                match lhs.as_ref() {
                    Expr::Binary(BinOp::Add | BinOp::BitAnd | BinOp::BitOr, base, _) => {
                        self.cast_expr_is_world2_linear_at(base, depth + 1)
                    }
                    other => self.cast_expr_is_world2_linear_at(other, depth + 1),
                }
            }
            Expr::Call(callee, args) => match super::super::super::match_shim_member(callee) {
                Some(
                    ShimHelper::W2Alloc
                    | ShimHelper::W2AllocZeroed
                    | ShimHelper::W2Realloc
                    | ShimHelper::W2Static,
                ) => true,
                Some(
                    ShimHelper::SliceFromParts
                    | ShimHelper::Sfp
                    | ShimHelper::W2Slice
                    | ShimHelper::ByteSliceRef
                    | ShimHelper::UnwindowSlice
                    | ShimHelper::ByteSign
                    | ShimHelper::PodFieldByte
                    | ShimHelper::PodInitRef
                    | ShimHelper::PodInitSlot,
                ) => args
                    .first()
                    .is_some_and(|arg0| self.cast_expr_is_world2_linear_at(arg0.expr(), depth + 1)),
                _ => false,
            },
            Expr::Object(entries) => entries.iter().any(|(k, v)| {
                k == BUF
                    && matches!(
                        super::super::super::match_shim_member(v),
                        Some(ShimHelper::W2U8 | ShimHelper::W2I8)
                    )
            }),
            Expr::Member(obj, prop) => self.member_expr_is_world2_linear(obj, prop, depth + 1),
            _ => false,
        }
    }

    fn member_expr_is_world2_linear(&self, obj: &Expr, prop: &str, depth: u8) -> bool {
        let Some(plan) = self.plans.ptr_world() else {
            return false;
        };
        let Some(obj_ty) = self.resolve_expr_type_for_w2(obj, depth) else {
            return false;
        };
        let mut peeled = self.table.peeled(obj_ty);
        if let Some(pt) = value::pointee_of(self.table, peeled) {
            peeled = self.table.peeled(pt);
        }
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) = self.table.get(peeled).map(|d| &d.kind)
        else {
            return false;
        };
        for (idx, f) in fields.iter().enumerate() {
            let matches = match f.key {
                mires_object::jir::types::FieldKey::Name(id) => self.interns.str(id) == Some(prop),
                mires_object::jir::types::FieldKey::Index(i) => {
                    prop.strip_prefix('_').and_then(|s| s.parse::<u32>().ok()) == Some(i)
                }
                mires_object::jir::types::FieldKey::Transparent => false,
            };
            if matches {
                return crate::analysis::ptr_world::field_node_for_type(
                    self.table, peeled, None, idx as u32,
                )
                .and_then(|node| plan.node_summary(&node))
                .is_some_and(|s| s.world.is_world2_linear());
            }
        }
        false
    }

    fn resolve_expr_type_for_w2(&self, expr: &Expr, depth: u8) -> Option<TypeId> {
        if depth > 8 {
            return None;
        }
        match expr {
            Expr::Ident(name) => {
                for (vid, def) in self.func.values.iter_enumerated() {
                    if self.name_of(vid) == Some(name.as_str()) {
                        return Some(def.ty);
                    }
                }
                None
            }
            Expr::Member(obj, prop) => {
                let obj_ty = self.resolve_expr_type_for_w2(obj, depth + 1)?;
                let mut peeled = self.table.peeled(obj_ty);
                if let Some(pt) = value::pointee_of(self.table, peeled) {
                    peeled = self.table.peeled(pt);
                }
                let TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } = &self.table.get(peeled)?.kind
                else {
                    return None;
                };
                for f in fields {
                    let matches = match f.key {
                        mires_object::jir::types::FieldKey::Name(id) => {
                            self.interns.str(id) == Some(prop.as_str())
                        }
                        mires_object::jir::types::FieldKey::Index(i) => {
                            prop.strip_prefix('_').and_then(|s| s.parse::<u32>().ok()) == Some(i)
                        }
                        mires_object::jir::types::FieldKey::Transparent => false,
                    };
                    if matches {
                        return Some(f.ty);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Extracts the numeric World-2 linear address from a World-2 byte slice (`*mut [u8]` /
    /// `*const [u8]` / `NonNull<[u8]>`, represented as `{ $b: _w2_u8|_w2_i8, $o: off, $l: len }`),
    /// preserving numeric passthrough, post-`grow()` invariance (`(s.$o | -2147483648) >>> 0`),
    /// numeric-buf slices, and zero-size dangling slices (`__rt.addr(s, 1) >>> 0`).
    fn extract_world2_byte_slice_addr(&mut self, slice: Expr) -> Expr {
        let (setup, s) = if super::super::duplicable(&slice, &[]) {
            (None, slice)
        } else {
            self.reread(slice, &[])
        };
        let is_num = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, s.clone()),
            jsast::string("number"),
        );
        let is_view = jsast::method_call(
            jsast::id("ArrayBuffer"),
            "isView",
            vec![ptr::slot_buf(s.clone())],
        );
        let w2_addr = jsast::u32_wrap(jsast::binary(
            BinOp::BitOr,
            ptr::slot_off(s.clone()),
            jsast::num(-2_147_483_648.0),
        ));
        let buf_is_num = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr::slot_buf(s.clone())),
            jsast::string("number"),
        );
        let num_buf_addr = jsast::u32_wrap(jsast::binary(
            BinOp::Add,
            ptr::slot_buf(s.clone()),
            ptr::slot_off(s.clone()),
        ));
        let fallback = jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![s.clone(), jsast::num(1)]));
        let extracted = jsast::cond(
            is_num,
            s,
            jsast::cond(
                is_view,
                w2_addr,
                jsast::cond(buf_is_num, num_buf_addr, fallback),
            ),
        );
        sequenced(setup, extracted)
    }

    /// The optional clone argument handed to `__rt.scale` / `__rt.unscale` / `__rt.unscale_uninit`
    /// for non-scalar element types (`ptr.rs::non_scalar_clone_arg`).
    pub(in super::super) fn non_scalar_clone_arg(&mut self, pointee: TypeId) -> Option<Expr> {
        if self.table.needs_clone(pointee) {
            let arrow = jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                self.clone_value(pointee, jsast::id(CLONE_PARAM)),
            );
            Some(self.hoist_ptr_const("$cl", arrow))
        } else if self.table.is_indirect(pointee) {
            Some(Expr::Bool(true))
        } else {
            None
        }
    }
}
