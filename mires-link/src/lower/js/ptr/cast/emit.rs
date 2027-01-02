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
            // A slice of zero-sized elements carries its data pointer (including any byte scale
            // or offset for ZST struct fields and dangling buffers) inside the slice record itself,
            // and `ptr_eq`/`addr`/`ptr_align_mask` ignore `$l`. Returning `value` preserves `$o`
            // and `$s` instead of stripping to bare `$b`.
            if let Some(TypeKind::Slice(element)) = value::kind(table, from) {
                if table.is_zst(*element) {
                    return Ok(value);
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
                && (table.is_indirect(from) || self.byte_layout_union_size(from).is_some())
            {
                match unwrap_rt_box(unwrap_offset_cond(value)) {
                    Ok((prefix, inner)) => sequenced_vec(prefix, inner),
                    Err(raw) => {
                        if let Some(size) = self.byte_layout_union_size(from) {
                            let mut args = vec![raw, jsast::num(size as f64), jsast::num(1.0)];
                            if size > 1 {
                                args.push(jsast::num(size as f64));
                            }
                            shim_call(ShimHelper::EraseArray, args)
                        } else if let Some((element, length)) = self.flat_array_shape(from) {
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
                Some(size)
                    if size > 1
                        && (is_slice_src
                            || (!table.is_indirect(erase_ty)
                                && self.byte_layout_union_size(erase_ty).is_none())) =>
                {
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
                    if self.flat_array_shape(to).is_some_and(|(_, len)| len == 1) {
                        RawPtrExpr::from_expr(value).thin_arr1(size).into_expr()
                    } else {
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
            shim_call(
                ShimHelper::SliceFromParts,
                vec![converted, len_expr, jsast::num(0)],
            )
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

    /// Unwraps a `_w2.bufSym`-tagged byte slice `{ $b: _w2_u8, $o, $l }` back to its `grow()`-
    /// invariant World-2 numeric address `(off | -2147483648) >>> 0` while leaving World-1 slices
    /// untouched (`MixedStraddling { needs_w2_guard: true }`).
    fn unwrap_mixed_world2_byte_slice_addr(&mut self, value: Expr) -> Expr {
        let (setup, slice_expr) = self.reread(value, &[BUF, OFF]);
        let w2 = jsast::member(jsast::id("__rt"), ShimHelper::W2State.name());
        let s_buf = ptr::slot_buf(slice_expr.clone());
        let is_w2_slice = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, slice_expr.clone(), Expr::Null),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, slice_expr.clone()),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, w2.clone(), Expr::Null),
                    jsast::member(w2.clone(), "active"),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ne, s_buf.clone(), Expr::Null),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(s_buf, jsast::member(w2, "bufSym")),
                        jsast::num(1),
                    ),
                ),
            ),
        );
        let w2_addr = jsast::binary(
            BinOp::UShr,
            jsast::binary(
                BinOp::BitOr,
                ptr::slot_off(slice_expr.clone()),
                jsast::num(-2_147_483_648.0),
            ),
            jsast::num(0),
        );
        sequenced(setup, jsast::cond(is_w2_slice, w2_addr, slice_expr))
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
                    let to_is_w2_pod = super::super::super::place::is_w2_pod_aggregate(table, to);
                    if table.peeled(*element) == to
                        || to_is_w2_arr
                        || to_is_w2_pod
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
                if self.ptr_world_of_expr(&cast.value).needs_w2_guard()
                    && crate::analysis::ptr_world::is_byte_scalar_ty(table, *element)
                {
                    let unwrapped = self.unwrap_mixed_world2_byte_slice_addr(cast.value);
                    return self.cast_pointer_at(
                        *element,
                        to,
                        unwrapped,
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
                if self.can_elide_dyn_unref_to_box(
                    from,
                    to,
                    to_pointee,
                    &cast.value,
                    materialization,
                ) {
                    return Ok(shim_call(
                        ShimHelper::Box,
                        vec![jsast::member(cast.value, PTR)],
                    ));
                }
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
        let from_is_w2_pod = super::super::super::place::is_w2_pod_aggregate(table, from);
        let to_is_w2_pod = super::super::super::place::is_w2_pod_aggregate(table, to);
        let from_w2_ok = from_is_w2_arr
            || from_is_w2_pod
            || (!table.is_indirect(from)
                && (from_size == 1 || self.scalar_view_kind(from_pointee).is_some()));
        let to_w2_ok = to_is_w2_arr
            || to_is_w2_pod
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
        if let Some(windowed) =
            self.cast_pointer_to_byte_layout_union(&cast, from_size, is_vec_alloc_hook)?
        {
            return Ok(windowed);
        }
        if let Some(windowed) = self.cast_pointer_to_array(&cast, from_size, is_vec_alloc_hook)? {
            return Ok(windowed);
        }
        if let Some(size) = self.byte_layout_union_size(from) {
            if let Some(expr) =
                self.cast_byte_layout_union_pointer(&cast, size, to_size, is_vec_alloc_hook)?
            {
                return Ok(expr);
            }
        }
        if let Some((element, length)) = self.flat_array_shape(from) {
            if let Some(expr) = self.cast_array_pointer(
                &cast,
                element,
                length,
                from_size,
                to_size,
                is_vec_alloc_hook,
            )? {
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

    /// Handles casts from a Tier-1 `BYTE_LAYOUT` union pointer (`*const/mut Union`), checking
    /// reverse field projections (`container_of`) before unwindowing into the union's backing
    /// byte buffer and casting onward to `to` without requiring `u8` to exist in `TypeTable`.
    fn cast_byte_layout_union_pointer(
        &mut self,
        cast: &PointerCast,
        size: u64,
        to_size: u64,
        is_vec_alloc_hook: bool,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let rev_fields = self.nonzero_offset_fields(cast.to, Some(cast.from));
        if let Some(chain) = self.zero_offset_field_chain(cast.to, cast.from) {
            let key_expr = self.zero_offset_chain_expr(&chain)?;
            let unproject = |val: Expr| {
                shim_call(
                    ShimHelper::Unproject,
                    vec![
                        val,
                        key_expr.clone(),
                        jsast::num(size as f64),
                        jsast::num(to_size as f64),
                    ],
                )
            };
            if !rev_fields.is_empty() {
                let fallback_fn = self.hoist_ptr_const(
                    "$uf",
                    jsast::arrow(vec!["$p".to_owned()], unproject(jsast::id("$p"))),
                );
                let pairs = self.hoist_ptr_const("$fp", self.field_offset_pairs_expr(&rev_fields)?);
                return Ok(Some(shim_call(
                    ShimHelper::UnprojectFieldOr,
                    vec![cast.value.clone(), pairs, fallback_fn],
                )));
            }
            return Ok(Some(unproject(cast.value.clone())));
        }
        if !rev_fields.is_empty() {
            return Ok(Some(shim_call(
                ShimHelper::UnprojectField,
                vec![
                    cast.value.clone(),
                    self.field_offset_pairs_expr(&rev_fields)?,
                ],
            )));
        }
        if is_vec_alloc_hook {
            return Ok(None);
        }
        if same_array_repr(table, self.plans.pod_flat, cast.from, cast.to, 0) {
            return Ok(Some(cast.value.clone()));
        }
        let byte_slot = self
            .lower_unwindow_cx(WindowSlotExpr::from_expr(cast.value.clone()), size)
            .into_expr();
        if to_size == 1 && !table.is_indirect(cast.to) {
            if let Some(signed) =
                super::super::super::byte_layout_union::one_byte_int_signedness(table, cast.to)
            {
                return Ok(Some(if signed {
                    shim_call(ShimHelper::ByteSign, vec![byte_slot, Expr::Bool(true)])
                } else {
                    byte_slot
                }));
            }
            if let Some((tag, sz)) =
                super::super::super::byte_layout_union::scalar_view_tag_for_union_leaf(
                    table, cast.to,
                )
            {
                return Ok(Some(shim_call(
                    ShimHelper::ScalarView,
                    vec![byte_slot, jsast::num(sz as f64), jsast::string(tag)],
                )));
            }
            return Ok(Some(byte_slot));
        }
        if let Some(to_union_size) = self.byte_layout_union_size(cast.to) {
            return Ok(Some(shim_call(
                ShimHelper::PodWindowSlot,
                vec![byte_slot, jsast::num(to_union_size as f64)],
            )));
        }
        if let Some((tag, sz)) =
            super::super::super::byte_layout_union::scalar_view_tag_for_union_leaf(table, cast.to)
        {
            return Ok(Some(shim_call(
                ShimHelper::ScalarView,
                vec![byte_slot, jsast::num(sz as f64), jsast::string(tag)],
            )));
        }
        if let Some((to_elem, to_len)) = self.flat_array_shape(cast.to) {
            if let Some(signed) =
                super::super::super::byte_layout_union::one_byte_int_signedness(table, to_elem)
            {
                let slot = if signed {
                    shim_call(ShimHelper::ByteSign, vec![byte_slot, Expr::Bool(true)])
                } else {
                    byte_slot
                };
                return Ok(Some(shim_call(
                    ShimHelper::PodWindowSlot,
                    vec![slot, jsast::num(to_len as f64)],
                )));
            }
        }
        if let Some((es, dag)) =
            pod_codec::classify_union_pod_dag(table, self.interns, cast.to, self.plans.pod_flat)
        {
            let dag = self.hoist_ptr_const("$udag", dag);
            return Ok(Some(shim_call(
                ShimHelper::PodUnbyteView,
                vec![byte_slot, jsast::num(es as f64), dag, Expr::Bool(true)],
            )));
        }
        if let Some(u8_ty) = crate::plan::pod_flat::PodFlatPlan::find_byte_type_id(
            table,
            crate::plan::pod_flat::PodFlatElem::U8,
        ) {
            return self
                .cast_pointer_at(
                    u8_ty,
                    cast.to,
                    byte_slot,
                    cast.depth + 1,
                    cast.materialization.nested(),
                )
                .map(Some);
        }
        Ok(None)
    }

    /// Windows a byte (or same-size scalar/POD) pointer into a `*const/mut ByteLayoutUnion(size)`.
    fn cast_pointer_to_byte_layout_union(
        &mut self,
        cast: &PointerCast,
        from_size: u64,
        is_vec_alloc_hook: bool,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let Some(size) = self.byte_layout_union_size(cast.to) else {
            return Ok(None);
        };
        if self.byte_layout_union_size(cast.from).is_some() {
            return Ok(None);
        }
        if is_vec_alloc_hook {
            return Ok(None);
        }
        if same_array_repr(table, self.plans.pod_flat, cast.from, cast.to, 0) {
            return Ok(Some(cast.value.clone()));
        }
        if from_size == 1 && !table.is_indirect(cast.from) {
            let byte_slot = if super::super::super::byte_layout_union::one_byte_int_signedness(
                table, cast.from,
            ) == Some(true)
            {
                shim_call(
                    ShimHelper::ByteSign,
                    vec![cast.value.clone(), Expr::Bool(false)],
                )
            } else {
                cast.value.clone()
            };
            return Ok(Some(shim_call(
                ShimHelper::PodWindowSlot,
                vec![byte_slot, jsast::num(size as f64)],
            )));
        }
        if from_size == size && !table.is_indirect(cast.from) {
            if let Some(kind) = self.scalar_view_kind(cast.from_pointee) {
                let scaled = shim_call(
                    ShimHelper::ScaleScalar,
                    vec![
                        cast.value.clone(),
                        jsast::num(from_size as f64),
                        kind,
                        Expr::Bool(false),
                    ],
                );
                return Ok(Some(shim_call(
                    ShimHelper::PodWindowSlot,
                    vec![scaled, jsast::num(size as f64)],
                )));
            }
        }
        if from_size == size && table.is_indirect(cast.from) {
            if let Some((_, dag_size, dag)) = self.classify_pod_byte_dag(cast.from) {
                let bv = shim_call(
                    ShimHelper::PodByteView,
                    vec![
                        cast.value.clone(),
                        jsast::num(dag_size as f64),
                        dag,
                        Expr::Bool(false),
                    ],
                );
                return Ok(Some(shim_call(
                    ShimHelper::PodWindowSlot,
                    vec![bv, jsast::num(size as f64)],
                )));
            }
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
        from_size: u64,
        to_size: u64,
        is_vec_alloc_hook: bool,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let rev_fields = self.nonzero_offset_fields(cast.to, Some(cast.from));
        let can_unwindow_one_byte_leaf =
            !(is_vec_alloc_hook && !table.crosses_transparent_union(cast.from_pointee)) && {
                let mut leaf = table.peeled(element);
                while let Some((inner, _)) = self.flat_array_shape(leaf) {
                    leaf = table.peeled(inner);
                }
                size_of(table, leaf) == Some(1) && !table.is_indirect(leaf)
            };
        if let Some(chain) = self.zero_offset_field_chain(cast.to, cast.from) {
            let key_expr = self.zero_offset_chain_expr(&chain)?;
            let one_byte_fallback = if can_unwindow_one_byte_leaf {
                let z_len = self.state.zombies.len();
                let unwindowed = WindowSlotExpr::from_expr(jsast::id("$p"))
                    .unwindow(length)
                    .into_expr();
                match self.cast_pointer_at(
                    element,
                    cast.to,
                    unwindowed,
                    cast.depth + 1,
                    CastMaterialization::Callback,
                ) {
                    Ok(fallback) if self.state.zombies.len() == z_len => Some(
                        self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback)),
                    ),
                    _ => {
                        self.state.zombies.truncate(z_len);
                        None
                    }
                }
            } else {
                None
            };
            let zero_off_cast = |val: Expr| {
                if let Some(fallback_fn) = &one_byte_fallback {
                    shim_call(
                        ShimHelper::PodUnprojectOr,
                        vec![val, key_expr.clone(), fallback_fn.clone()],
                    )
                } else {
                    shim_call(
                        ShimHelper::Unproject,
                        vec![
                            val,
                            key_expr.clone(),
                            jsast::num(from_size as f64),
                            jsast::num(to_size as f64),
                        ],
                    )
                }
            };
            if !rev_fields.is_empty() {
                let fallback_fn = self.hoist_ptr_const(
                    "$uf",
                    jsast::arrow(vec!["$p".to_owned()], zero_off_cast(jsast::id("$p"))),
                );
                let pairs = self.hoist_ptr_const("$fp", self.field_offset_pairs_expr(&rev_fields)?);
                return Ok(Some(shim_call(
                    ShimHelper::UnprojectFieldOr,
                    vec![cast.value.clone(), pairs, fallback_fn],
                )));
            }
            return Ok(Some(zero_off_cast(cast.value.clone())));
        }
        if !rev_fields.is_empty() {
            if can_unwindow_one_byte_leaf {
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
                    let fallback_fn =
                        self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
                    let pairs =
                        self.hoist_ptr_const("$fp", self.field_offset_pairs_expr(&rev_fields)?);
                    return Ok(Some(shim_call(
                        ShimHelper::UnprojectFieldOr,
                        vec![cast.value.clone(), pairs, fallback_fn],
                    )));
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
    /// `&mut [E; N]`). When `opts.is_optimized()`, `!byte_views.raw_byte_derefs`, and the array
    /// reference SSA value(s) at this site (falling back to all `&[E; N]` references in
    /// `self.func`) are provably identity-free, emits a zero-Proxy fast path with `__rt.array_ref`
    /// fallback: `buf.subarray(off, off + N)` for TypedArray-eligible scalars and direct plain JS
    /// `Array` reuse (eliding `__rt.unref` / `__rt.box` / `__rt.unwindow` / `__rt.array_ref`) for
    /// non-TypedArray elements.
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
        if !self.state.loop_hoist.array_refs.is_empty() {
            if let Expr::Ident(name) = &raw {
                let key = (name.clone(), self.table.peeled(pointee), length);
                if let Some(hoisted) = self.state.loop_hoist.array_refs.get(&key) {
                    return jsast::id(hoisted.clone());
                }
            }
        }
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
        let identity_free = if let Some(seeds) = seed_vals {
            !seeds.is_empty()
                && (self.array_ref_values_identity_free(seeds)
                    || self.local_array_ref_values_are_identity_free(seeds))
        } else if let Some(inferred) = self
            .infer_raw_array_ref_seeds(pointee, &raw)
            .or_else(|| self.infer_wrapped_raw_array_ref_seeds(pointee, &raw))
        {
            self.array_ref_values_identity_free(&inferred)
                || self.local_array_ref_values_are_identity_free(&inferred)
        } else {
            self.all_array_refs_identity_free(pointee)
                || self.all_local_array_refs_are_identity_free(pointee)
        };
        if !identity_free {
            return fallback_args(raw);
        }
        let Some((ctor, _)) = rvalue::typed_array_ctor(self.table, element) else {
            return self.raw_plain_array_to_ref(pointee, element, length, raw, &fallback_args);
        };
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

    /// Infers the raw-array-ref SSA seed(s) for expression-fused wrapper shapes around a single
    /// slice/pointer local (`__rt.pod_window_slot(T[, w])`, `__rt.unwindow(T[, w])`,
    /// `__rt.unref(T)`, `__rt.box(T)`, or `{ $b: w.$b, $o: w.$o, $w: N }`), isolating clean local
    /// array references from unrelated escaping `&[E; N]` references of the same type elsewhere
    /// in the function.
    fn infer_wrapped_raw_array_ref_seeds(
        &mut self,
        arr_ty: TypeId,
        raw: &Expr,
    ) -> Option<Vec<ValueId>> {
        use mires_jir_ssa::repr::{OpKind, Root};
        use mires_object::jir::semantic::CastKind;

        let (_, tail) = super::super::peel_seq(raw.clone());
        let src_ident = match &tail {
            Expr::Call(callee, args)
                if matches!(
                    super::super::super::match_shim_member(callee),
                    Some(
                        ShimHelper::PodWindowSlot
                            | ShimHelper::Unwindow
                            | ShimHelper::Unref
                            | ShimHelper::Box
                    )
                ) =>
            {
                match args.first().and_then(|a| a.as_value()) {
                    Some(Expr::Ident(name)) => Some(name.as_str()),
                    _ => None,
                }
            }
            Expr::Object(entries) => {
                let mut buf_base: Option<&str> = None;
                let mut off_base: Option<&str> = None;
                let mut has_w = false;
                for (k, v) in entries {
                    if k == ptr::BUF {
                        if let Expr::Member(obj, p) = v {
                            if p == ptr::BUF {
                                if let Expr::Ident(id) = obj.as_ref() {
                                    buf_base = Some(id.as_str());
                                }
                            }
                        }
                    } else if k == ptr::OFF {
                        if let Expr::Member(obj, p) = v {
                            if p == ptr::OFF {
                                if let Expr::Ident(id) = obj.as_ref() {
                                    off_base = Some(id.as_str());
                                }
                            }
                        }
                    } else if k == ptr::WINDOW {
                        has_w = true;
                    }
                }
                match (buf_base, off_base, has_w) {
                    (Some(b), Some(o), true) if b == o => Some(b),
                    _ => None,
                }
            }
            _ => None,
        }?;

        let src_val = self.unique_ssa_ident_value(src_ident)?;
        let target_arr = self.table.peeled(arr_ty);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        let seeds = idx.raw_array_refs.get(&target_arr)?;
        let peels_to = |mut cur: ValueId| -> bool {
            for _ in 0..8 {
                if cur == src_val {
                    return true;
                }
                let Some(op) = env.def_of(cur) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
                    OpKind::Cast {
                        kind:
                            CastKind::PointerCoercion
                            | CastKind::PtrToPtr
                            | CastKind::Transmute
                            | CastKind::Subtype,
                        v,
                        ..
                    } => cur = *v,
                    OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    }
                    | OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    } => cur = *v,
                    _ => break,
                }
            }
            cur == src_val
        };
        let matched: Vec<ValueId> = seeds
            .iter()
            .copied()
            .filter(|&seed| {
                env.def_of(seed).is_some_and(|op| match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    } => peels_to(*v),
                    OpKind::Cast { v, .. } => peels_to(*v),
                    OpKind::Intrinsic { args, .. } => args.first().copied().is_some_and(peels_to),
                    _ => false,
                })
            })
            .collect();
        (!matched.is_empty()).then_some(matched)
    }

    /// Returns `true` when casting `*const/*mut dyn Trait -> *const/*mut T` (for a Sized,
    /// non-ZST, indirect `T`) is provably dereference-only in a managed World-1 program without
    /// raw allocations, raw byte derefs, int-to-ptr, box/field-slot tracking on `T`, or local
    /// `DynFromRaw` construction.
    ///
    /// Soundness: every path that could ever store a `{ $b, $o }` slot instead of the bare
    /// indirect JS object inside `fat.$p` for concrete type `T` (e.g. scaled `*const T -> *const u8`
    /// or negative-offset field pointers fed to `ptr::from_raw_parts::<dyn Trait>`, raw-pointer
    /// `Box::into_raw`, or `transmute` to/from raw slots) marks `T` in `needs_box_tracking` /
    /// `ty_needs_field_box_tracking` (or activates `raw_alloc_reachable` / `has_int_to_ptr` /
    /// `raw_byte_derefs`). When all of those are absent, `fat.$p` is guaranteed to be the bare
    /// indirect JS object, so `__rt.unref(fat.$p)` reduces to `__rt.box(fat.$p)` — enabling
    /// downstream `slot_element_read` / `read_indirect_borrow_place` / `fn_opt` / `post_opt` to
    /// collapse the downcast straight to bare `fat.$p` with zero allocation.
    ///
    /// Fails closed (`false`) for direct/scalar `T` (which live in `{ $b, $o }` slots),
    /// box-tracked `T`, non-dereferenced casts (null checks, pointer comparisons, `Box::from_raw`,
    /// round-trip casts), `MaybeUninit<T>`, `Callback` materialization, local `DynFromRaw`
    /// sources, or any raw-alloc/raw-byte/int-to-ptr environment.
    fn can_elide_dyn_unref_to_box(
        &mut self,
        from: TypeId,
        to: TypeId,
        to_pointee: TypeId,
        src_expr: &Expr,
        materialization: CastMaterialization,
    ) -> bool {
        use super::super::use_index::PtrUseSite;
        use mires_jir_ssa::repr::{OpKind, Proj, Root};
        use mires_object::jir::semantic::{CastKind, DropGlue};

        if !self.opts.is_optimized()
            || materialization == CastMaterialization::Callback
            || self.plans.byte_views.raw_byte_derefs()
            || self.heap().raw_alloc_reachable()
            || self.has_int_to_ptr()
        {
            return false;
        }
        let table = self.table;
        if !table.is_indirect(to)
            || table.is_zst(to)
            || !is_slot_pointee(table, to)
            || table.unsized_tail(to).is_some()
            || table.crosses_transparent_union(to_pointee)
            || self.heap().needs_box_tracking(table, to_pointee)
            || self.heap().ty_needs_field_box_tracking(table, to_pointee)
        {
            return false;
        }
        let src_val_hint = match super::super::peel_seq_ref(src_expr).1 {
            Expr::Ident(name) => self.unique_ssa_ident_value(name),
            _ => None,
        };
        let summary = self.ptr_summary_of_val_or_expr(src_val_hint, src_expr);
        if summary.world != crate::analysis::ptr_world::PtrWorldKind::World1Managed
            || summary.has_int_to_ptr
            || summary.may_be_raw_alloc
            || summary.byte_view.raw_byte_derefs()
        {
            return false;
        }

        let env = &self.env;
        let func = env.func;
        let interns = env.interns;
        let idx = self.state.ptr_use_index(func, env.table, interns);

        let peels_to = |mut cur: ValueId, target: ValueId| -> bool {
            for _ in 0..8 {
                if cur == target {
                    return true;
                }
                let Some(op) = env.def_of(cur) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(u)
                    | OpKind::Move(u)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } => cur = *u,
                    OpKind::RawView {
                        root: Root::Value(u),
                        path,
                        ..
                    }
                    | OpKind::BorrowView {
                        root: Root::Value(u),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => cur = *u,
                    _ => break,
                }
            }
            cur == target
        };

        let src_may_be_dyn_from_raw = |mut cur: ValueId| -> bool {
            for _ in 0..8 {
                let Some(op) = env.def_of(cur) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(u)
                    | OpKind::Move(u)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } => cur = *u,
                    OpKind::RawView {
                        root: Root::Value(u),
                        path,
                        ..
                    }
                    | OpKind::BorrowView {
                        root: Root::Value(u),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => cur = *u,
                    OpKind::SliceView { .. } | OpKind::Aggregate { .. } => return true,
                    OpKind::Intrinsic { name, .. }
                        if matches!(
                            interns.str(*name),
                            Some("aggregate_raw_ptr" | "transmute" | "transmute_unchecked")
                        ) =>
                    {
                        return true;
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PointerWithExposedProvenance,
                        ..
                    } => return true,
                    _ => return false,
                }
            }
            false
        };

        let mut all_ptr_to_ptr: Vec<(ValueId, ValueId)> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v,
                    from: op_from,
                    to: op_to,
                } = op.kind
                {
                    let Some(res) = op.result else {
                        continue;
                    };
                    let from_match = value::pointee_of(table, table.peeled(op_from))
                        .map(|p| table.peeled(p))
                        == Some(from);
                    let to_match = value::pointee_of(table, table.peeled(op_to))
                        .map(|p| table.peeled(p))
                        == Some(to);
                    if from_match && to_match {
                        all_ptr_to_ptr.push((v, res));
                    }
                }
            }
        }
        if all_ptr_to_ptr.is_empty() {
            return false;
        }
        let matched: Vec<(ValueId, ValueId)> = if let Some(hint) = src_val_hint {
            let narrowed: Vec<(ValueId, ValueId)> = all_ptr_to_ptr
                .iter()
                .copied()
                .filter(|&(v, _)| peels_to(v, hint))
                .collect();
            if narrowed.is_empty() {
                all_ptr_to_ptr
            } else {
                narrowed
            }
        } else {
            all_ptr_to_ptr
        };
        if matched.is_empty() {
            return false;
        }

        const MAX_STEPS: usize = 64;
        for (src_v, res_v) in matched {
            if src_may_be_dyn_from_raw(src_v) {
                return false;
            }
            let mut seen = BTreeSet::new();
            let mut queue = vec![res_v];
            let mut steps = 0usize;
            let mut saw_deref = false;
            while let Some(cur) = queue.pop() {
                if !seen.insert(cur) {
                    continue;
                }
                steps += 1;
                if steps > MAX_STEPS {
                    return false;
                }
                for site in idx.uses_of(func, cur) {
                    match site {
                        PtrUseSite::Op(op) => match &op.kind {
                            OpKind::Copy(s)
                            | OpKind::Move(s)
                            | OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: s,
                                ..
                            } if *s == cur => {
                                let Some(r) = op.result else { return false };
                                queue.push(r);
                            }
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => {}
                            OpKind::BorrowView {
                                root: Root::Value(u),
                                path,
                                ..
                            } if *u == cur
                                && path.first() == Some(&Proj::Deref)
                                && !path
                                    .iter()
                                    .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                            {
                                saw_deref = true;
                            }
                            OpKind::Deref(p) if *p == cur => {
                                saw_deref = true;
                            }
                            _ => return false,
                        },
                        PtrUseSite::EdgeArg(_) | PtrUseSite::Escape => return false,
                    }
                }
            }
            if !saw_deref {
                return false;
            }
        }
        true
    }

    /// Fallback for `raw_array_to_ref_for` when neither `seed_vals` nor `raw` pinpoints a single
    /// seed: checks all raw-array-ref seeds of `pointee` in `self.func` with the local read-only
    /// identity-freedom verifier.
    fn all_local_array_refs_are_identity_free(&mut self, arr_ty: TypeId) -> bool {
        let target_arr = self.table.peeled(arr_ty);
        let seeds: Vec<ValueId> = {
            let env = &self.env;
            let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
            let Some(seeds) = idx.raw_array_refs.get(&target_arr) else {
                return false;
            };
            seeds.clone()
        };
        self.local_array_ref_values_are_identity_free(&seeds)
    }

    /// Fast, strictly fail-closed single-function identity-freedom verifier for immutable
    /// `&[E; N]` array references whose elements are only read locally or passed to proven
    /// read-only, address-free, non-returning callees (`StdOpArgAddrMode::NoAddrNoRet`, e.g.
    /// `StrEq`, `BstrEq`, `NativeStrAsStr`, `RcPtrEq`, `PartialEq::eq` on `&[Dep]` / `&Dep`).
    ///
    /// Tracks double-indirection borrows (`&&[E; N]` / `&&E`) distinctly so dereferencing `&&E`
    /// continues auditing the resulting `&E` rather than losing track. Rejects any mutable array
    /// reference, address-observing or escaping `Call`/`Invoke`, `Return`, `StoreThrough`,
    /// `SetField`, `CellStore`, `Aggregate`, `RawView`, mutable `BorrowView`, pointer comparison,
    /// raw-pointer `Cast`, or worklist overflow.
    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed 4-state immutable array/element identity-freedom verifier with audited read-only call checking"
    )]
    fn local_array_ref_values_are_identity_free(&mut self, seeds: &[ValueId]) -> bool {
        use super::super::use_index::PtrUseSite;
        use crate::analysis::heap::addr_free::{
            is_ever_intercepted_std_op, StdOpArgAddrMode, DEEP_PARAM0_SLOT,
        };
        use mires_jir_ssa::repr::{OpKind, Proj, RCallee, Root};
        use mires_object::jir::semantic::{
            CallSemantic, CastKind, DropGlue, StandardOperation, UnaryOp,
        };

        #[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
        enum LocalRefKind {
            Array,
            Elem,
            RefToArray,
            RefToElem,
        }

        const fn is_readonly_identity_free_std_op(op: StandardOperation, arg_idx: usize) -> bool {
            use StandardOperation as S;
            match op {
                S::NativeStrAsStr
                | S::NativeStrLen
                | S::NativeStrCapacity
                | S::NativeStrToAsciiLowercase
                | S::NativeStrToAsciiUppercase
                | S::NativeStrRepeat
                | S::StringAsStr
                | S::StringLen
                | S::StringCapacity
                | S::F64FromStr
                | S::F32FromStr
                | S::F64SpecToString
                | S::IntToString
                | S::BoolToString
                | S::CharToString
                | S::NativeVecAsSlice
                | S::NativeVecCapacity
                | S::VecAsSlice
                | S::VecLen
                | S::VecCapacity
                | S::VecIsEmpty
                | S::VecIter
                | S::BTreeMapLen
                | S::BTreeMapIsEmpty
                | S::BTreeMapIter
                | S::RcDeref
                | S::NativeRcDeref
                | S::RcClone
                | S::NativeRcClone
                | S::NativeRcStrongCount
                | S::NativeRcWeakCount
                | S::NativeRcDowngrade
                | S::NativeRcIsUnique
                | S::NativeWeakClone
                | S::NativeWeakUpgrade
                | S::NativeWeakStrongCount
                | S::NativeWeakWeakCount => arg_idx == 0,
                S::StrEq
                | S::StrCmp
                | S::StrPartialCmp
                | S::StrEqIgnoreAsciiCase
                | S::StrLen
                | S::StrIsCharBoundary
                | S::StrStartsWith
                | S::StrEndsWith
                | S::StrFind
                | S::StrRFind
                | S::StrContains
                | S::StrIsAscii
                | S::StrByteAt
                | S::StrToLowercase
                | S::StrToUppercase
                | S::StrEncodeUtf16
                | S::StrChars
                | S::CharsNext
                | S::CharsNextBack
                | S::CharsCount
                | S::CharsAsStr
                | S::CharsSizeHint
                | S::EncodeUtf16Next
                | S::EncodeUtf16SizeHint
                | S::EncodeUtf16Count
                | S::BstrEq
                | S::BstrCmp
                | S::BstrStartsWith
                | S::BstrEndsWith
                | S::BstrContains
                | S::BstrFindChar
                | S::BstrRfindChar
                | S::BstrFindStr
                | S::BstrRfindStr
                | S::SliceContainsU8
                | S::SliceStartsWithU8
                | S::SliceEndsWithU8
                | S::SliceStartsWithU16
                | S::SliceEndsWithU16
                | S::SliceEqU16
                | S::SliceCmpU16
                | S::SliceIsAscii
                | S::RcPtrEq
                | S::RcSameAlloc
                | S::NativeWeakPtrEq
                | S::TypeIdPartialEq
                | S::TypeIdPartialNe => arg_idx <= 1,
                _ => false,
            }
        }

        const fn is_readonly_identity_free_native_rc(
            action: &mires_jir_ssa::repr::NativeRcAction,
            v: ValueId,
        ) -> bool {
            use mires_jir_ssa::repr::NativeRcAction as A;
            match *action {
                A::Deref { recv }
                | A::Clone { recv }
                | A::StrongCount { recv }
                | A::WeakCount { recv }
                | A::Downgrade { recv }
                | A::IsUnique { recv }
                | A::WeakClone { recv }
                | A::WeakUpgrade { recv }
                | A::WeakStrongCount { recv }
                | A::WeakWeakCount { recv } => recv.0 == v.0,
                A::PtrEq { lhs, rhs, .. } | A::WeakPtrEq { lhs, rhs } => {
                    lhs.0 == v.0 || rhs.0 == v.0
                }
                A::New { .. }
                | A::FromVec { .. }
                | A::FromSliceCopy { .. }
                | A::FromStr { .. }
                | A::FromString { .. }
                | A::NewCyclicAlloc
                | A::NewCyclicInit { .. }
                | A::WeakNew
                | A::Drop { .. }
                | A::DetachWeak { .. }
                | A::TryTake { .. }
                | A::DowncastUnchecked { .. }
                | A::WeakDrop { .. }
                | A::GetMutUnchecked { .. }
                | A::AsPtr { .. }
                | A::IntoRaw { .. }
                | A::FromRaw { .. }
                | A::IncStrong { .. }
                | A::DecStrong { .. }
                | A::WeakAsPtr { .. }
                | A::WeakIntoRaw { .. }
                | A::WeakFromRaw { .. } => false,
            }
        }

        const fn is_readonly_identity_free_native_vec(
            action: &mires_jir_ssa::repr::NativeVecAction,
            v: ValueId,
        ) -> bool {
            use mires_jir_ssa::repr::NativeVecAction as A;
            match *action {
                A::AsSlice { vec } | A::Capacity { vec } | A::Len { vec } | A::IsEmpty { vec } => {
                    vec.0 == v.0
                }
                A::New
                | A::WithCapacity { .. }
                | A::FromElemZeroed { .. }
                | A::FromArray { .. }
                | A::FromRawParts { .. }
                | A::Clone { .. }
                | A::FromElem { .. }
                | A::SliceToVec { .. }
                | A::SplitOff { .. }
                | A::AsPtr { .. }
                | A::AsMutPtr { .. }
                | A::AsMutSlice { .. }
                | A::TryReserve { .. }
                | A::TryReserveExact { .. }
                | A::ShrinkTo { .. }
                | A::TryShrinkTo { .. }
                | A::ShrinkToFit { .. }
                | A::Pop { .. }
                | A::IntoBoxedSlice { .. }
                | A::Reserve { .. }
                | A::ReserveExact { .. }
                | A::GrowOne { .. }
                | A::Push { .. }
                | A::PushMut { .. }
                | A::Remove { .. }
                | A::SwapRemove { .. }
                | A::Append { .. }
                | A::ExtendFromSlice { .. }
                | A::Clear { .. }
                | A::Truncate { .. }
                | A::Insert { .. }
                | A::Resize { .. } => false,
            }
        }

        const fn is_readonly_identity_free_soa_vec(
            action: &mires_jir_ssa::repr::SoaVecAction,
            v: ValueId,
        ) -> bool {
            use mires_jir_ssa::repr::SoaVecAction as A;
            match *action {
                A::AsSlice { vec } | A::Capacity { vec } => vec.0 == v.0,
                A::New
                | A::WithCapacity { .. }
                | A::FromElemZeroed { .. }
                | A::FromArray { .. }
                | A::AsPtr { .. }
                | A::AsMutPtr { .. }
                | A::AsMutSlice { .. }
                | A::Reserve { .. }
                | A::ReserveExact { .. }
                | A::TryReserve { .. }
                | A::TryReserveExact { .. }
                | A::ShrinkTo { .. }
                | A::TryShrinkTo { .. }
                | A::GrowOne { .. }
                | A::Push { .. }
                | A::PushMut { .. }
                | A::Pop { .. }
                | A::IntoBoxedSlice { .. }
                | A::Clear { .. }
                | A::Truncate { .. }
                | A::SwapRemove { .. }
                | A::Resize { .. }
                | A::SliceReverse { .. }
                | A::SliceRevSwap { .. }
                | A::SliceGetUnchecked { .. }
                | A::TypedSwapNonoverlapping { .. }
                | A::PtrCopy { .. } => false,
            }
        }

        const MAX_WORKLIST_STEPS: usize = 256;

        if seeds.is_empty() {
            return false;
        }
        let env = &self.env;
        let func = env.func;
        let table = env.table;
        let interns = env.interns;
        let heap = env.heap();
        let abi_plan = env.abi_plan();
        let call_retargets = env.call_retargets;
        for &seed in seeds {
            let Some(TypeKind::Reference { mutable: false, .. }) =
                value::kind(table, table.peeled(func.values[seed].ty))
            else {
                return false;
            };
        }

        let direct_arg_is_no_addr_no_ret = |callee: &RCallee, arg_idx: usize| -> bool {
            let RCallee::Direct { item, link_name } = callee else {
                return false;
            };
            let pre_idx = match abi_plan.and_then(|abi| abi.call_signature(*item)) {
                Some(sig) => match sig.pre_abi_param_index(arg_idx) {
                    Some(idx) => idx,
                    None => return false,
                },
                None => arg_idx,
            };
            if pre_idx >= DEEP_PARAM0_SLOT {
                return false;
            }
            let primary = match call_retargets.get(item) {
                Some(r) => r.as_str(),
                None => match interns.str(*link_name) {
                    Some(s) => s,
                    None => return false,
                },
            };
            let mode = heap.addr_free_ref_params().lookup(primary, pre_idx);
            if matches!(mode, StdOpArgAddrMode::NoAddrNoRet) {
                return true;
            }
            if let Some(source) = abi_plan.and_then(|abi| abi.clones().get(primary)) {
                return matches!(
                    heap.addr_free_ref_params().lookup(source.as_str(), pre_idx),
                    StdOpArgAddrMode::NoAddrNoRet
                );
            }
            false
        };

        let call_is_readonly_identity_free =
            |callee: &RCallee, semantic: &CallSemantic, args: &[ValueId], v: ValueId| -> bool {
                let mut matched = false;
                for (arg_idx, &arg) in args.iter().enumerate() {
                    if arg != v {
                        continue;
                    }
                    matched = true;
                    let arg_ok = match semantic {
                        CallSemantic::Standard(std_op) => {
                            is_readonly_identity_free_std_op(*std_op, arg_idx)
                                || (!is_ever_intercepted_std_op(*std_op)
                                    && direct_arg_is_no_addr_no_ret(callee, arg_idx))
                        }
                        CallSemantic::Ordinary => direct_arg_is_no_addr_no_ret(callee, arg_idx),
                        _ => false,
                    };
                    if !arg_ok {
                        return false;
                    }
                }
                matched
            };

        let idx = self.state.ptr_use_index(func, table, interns);
        let mut seen: BTreeSet<(ValueId, LocalRefKind)> = BTreeSet::new();
        let mut queue: Vec<(ValueId, LocalRefKind)> = seeds
            .iter()
            .copied()
            .map(|s| (s, LocalRefKind::Array))
            .collect();
        let mut steps = 0usize;

        while let Some((v, kind)) = queue.pop() {
            if !seen.insert((v, kind)) {
                continue;
            }
            steps += 1;
            if steps > MAX_WORKLIST_STEPS {
                return false;
            }
            for site in idx.uses_of(func, v) {
                match site {
                    PtrUseSite::Escape => return false,
                    PtrUseSite::EdgeArg(param) => queue.push((param, kind)),
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                            let Some(r) = op.result else { return false };
                            queue.push((r, kind));
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == v => {
                            let Some(r) = op.result else { return false };
                            queue.push((r, kind));
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => match kind {
                            LocalRefKind::Array => match &op.kind {
                                OpKind::Cast {
                                    kind: CastKind::PointerCoercion,
                                    v: s,
                                    to,
                                    ..
                                } if *s == v
                                    && matches!(
                                        value::kind(table, table.peeled(*to)),
                                        Some(TypeKind::Reference { mutable: false, .. })
                                    ) =>
                                {
                                    let Some(r) = op.result else { return false };
                                    queue.push((r, LocalRefKind::Array));
                                }
                                OpKind::SliceView { ptr, len }
                                    if *ptr == v
                                        && *len != v
                                        && op.result.is_some_and(|r| {
                                            matches!(
                                                value::kind(table, table.peeled(func.values[r].ty)),
                                                Some(TypeKind::Reference { mutable: false, .. })
                                            )
                                        }) =>
                                {
                                    let Some(r) = op.result else { return false };
                                    queue.push((r, LocalRefKind::Array));
                                }
                                OpKind::Unary {
                                    op: UnaryOp::PtrMetadata,
                                    ..
                                } => {}
                                OpKind::Intrinsic { name, .. }
                                    if matches!(
                                        interns.str(*name),
                                        Some("ptr_metadata" | "size_of_val" | "align_of_val")
                                    ) => {}
                                OpKind::Intrinsic { name, args, .. }
                                    if interns.str(*name) == Some("slice_get_unchecked")
                                        && args.len() == 2
                                        && args[0] == v
                                        && args[1] != v =>
                                {
                                    let Some(res) = op.result else { return false };
                                    queue.push((res, LocalRefKind::Elem));
                                }
                                OpKind::SoaVec(soa)
                                    if matches!(
                                        soa.action,
                                        mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked {
                                            slice,
                                            index,
                                        } if slice == v && index != v
                                    ) =>
                                {
                                    let Some(res) = op.result else { return false };
                                    queue.push((res, LocalRefKind::Elem));
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(r),
                                    path,
                                    mutable: false,
                                } if *r == v
                                    && !path
                                        .iter()
                                        .any(|p| matches!(p, Proj::Index(iv) if *iv == v)) =>
                                {
                                    let Some(res) = op.result else { return false };
                                    if path.is_empty() {
                                        queue.push((res, LocalRefKind::RefToArray));
                                    } else if matches!(
                                        path.as_slice(),
                                        [Proj::Deref] | [Proj::Deref, Proj::Subslice { .. }]
                                    ) {
                                        queue.push((res, LocalRefKind::Array));
                                    } else if matches!(path.first(), Some(Proj::Deref))
                                        && matches!(
                                            path.get(1),
                                            Some(Proj::Index(_) | Proj::ConstantIndex { .. })
                                        )
                                        && path[2..].iter().all(|p| {
                                            matches!(
                                                p,
                                                Proj::Field { .. }
                                                    | Proj::Downcast { .. }
                                                    | Proj::Index(_)
                                                    | Proj::ConstantIndex { .. }
                                            )
                                        })
                                    {
                                        queue.push((res, LocalRefKind::Elem));
                                    } else {
                                        return false;
                                    }
                                }
                                OpKind::Call {
                                    callee,
                                    args,
                                    semantic,
                                    ..
                                } if call_is_readonly_identity_free(callee, semantic, args, v) => {}
                                OpKind::NativeRc(rc)
                                    if is_readonly_identity_free_native_rc(&rc.action, v) => {}
                                OpKind::NativeVec(nv)
                                    if is_readonly_identity_free_native_vec(&nv.action, v) => {}
                                OpKind::SoaVec(soa)
                                    if is_readonly_identity_free_soa_vec(&soa.action, v) => {}
                                _ => return false,
                            },
                            LocalRefKind::Elem => match &op.kind {
                                OpKind::Cast {
                                    kind: CastKind::PointerCoercion,
                                    v: s,
                                    to,
                                    ..
                                } if *s == v
                                    && matches!(
                                        value::kind(table, table.peeled(*to)),
                                        Some(TypeKind::Reference { mutable: false, .. })
                                    ) =>
                                {
                                    let Some(r) = op.result else { return false };
                                    queue.push((r, LocalRefKind::Elem));
                                }
                                OpKind::SliceView { ptr, len }
                                    if *ptr == v
                                        && *len != v
                                        && op.result.is_some_and(|r| {
                                            matches!(
                                                value::kind(table, table.peeled(func.values[r].ty)),
                                                Some(TypeKind::Reference { mutable: false, .. })
                                            )
                                        }) =>
                                {
                                    let Some(r) = op.result else { return false };
                                    queue.push((r, LocalRefKind::Elem));
                                }
                                OpKind::Unary {
                                    op: UnaryOp::PtrMetadata,
                                    ..
                                } => {}
                                OpKind::Intrinsic { name, .. }
                                    if matches!(
                                        interns.str(*name),
                                        Some("ptr_metadata" | "size_of_val" | "align_of_val")
                                    ) => {}
                                OpKind::Intrinsic { name, args, .. }
                                    if interns.str(*name) == Some("slice_get_unchecked")
                                        && args.len() == 2
                                        && args[0] == v
                                        && args[1] != v =>
                                {
                                    let Some(res) = op.result else { return false };
                                    queue.push((res, LocalRefKind::Elem));
                                }
                                OpKind::SoaVec(soa)
                                    if matches!(
                                        soa.action,
                                        mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked {
                                            slice,
                                            index,
                                        } if slice == v && index != v
                                    ) =>
                                {
                                    let Some(res) = op.result else { return false };
                                    queue.push((res, LocalRefKind::Elem));
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(r),
                                    path,
                                    mutable: false,
                                } if *r == v
                                    && !path
                                        .iter()
                                        .any(|p| matches!(p, Proj::Index(iv) if *iv == v)) =>
                                {
                                    let Some(res) = op.result else { return false };
                                    if path.is_empty() {
                                        queue.push((res, LocalRefKind::RefToElem));
                                    } else if path.first() == Some(&Proj::Deref)
                                        && path[1..].iter().all(|p| {
                                            matches!(
                                                p,
                                                Proj::Field { .. }
                                                    | Proj::Downcast { .. }
                                                    | Proj::Index(_)
                                                    | Proj::ConstantIndex { .. }
                                                    | Proj::Subslice { .. }
                                            )
                                        })
                                    {
                                        queue.push((res, LocalRefKind::Elem));
                                    } else {
                                        return false;
                                    }
                                }
                                OpKind::Deref(p) if *p == v => {}
                                OpKind::Discriminant(base) if *base == v => {}
                                OpKind::Intrinsic { name, args, .. }
                                    if interns.str(*name) == Some("discriminant_value")
                                        && args.as_slice() == [v] => {}
                                OpKind::Call {
                                    callee,
                                    args,
                                    semantic,
                                    ..
                                } if call_is_readonly_identity_free(callee, semantic, args, v) => {}
                                OpKind::NativeRc(rc)
                                    if is_readonly_identity_free_native_rc(&rc.action, v) => {}
                                OpKind::NativeVec(nv)
                                    if is_readonly_identity_free_native_vec(&nv.action, v) => {}
                                OpKind::SoaVec(soa)
                                    if is_readonly_identity_free_soa_vec(&soa.action, v) => {}
                                _ => return false,
                            },
                            LocalRefKind::RefToArray => match &op.kind {
                                OpKind::Deref(p) if *p == v => {
                                    let Some(res) = op.result else { return false };
                                    queue.push((res, LocalRefKind::Array));
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(r),
                                    path,
                                    mutable: false,
                                } if *r == v
                                    && !path
                                        .iter()
                                        .any(|p| matches!(p, Proj::Index(iv) if *iv == v)) =>
                                {
                                    let Some(res) = op.result else { return false };
                                    if path.as_slice() == [Proj::Deref] {
                                        queue.push((res, LocalRefKind::RefToArray));
                                    } else if matches!(
                                        path.as_slice(),
                                        [Proj::Deref, Proj::Deref]
                                            | [Proj::Deref, Proj::Deref, Proj::Subslice { .. }]
                                    ) {
                                        queue.push((res, LocalRefKind::Array));
                                    } else if path.len() >= 3
                                        && path[0] == Proj::Deref
                                        && path[1] == Proj::Deref
                                        && matches!(
                                            path[2],
                                            Proj::Index(_) | Proj::ConstantIndex { .. }
                                        )
                                        && path[3..].iter().all(|p| {
                                            matches!(
                                                p,
                                                Proj::Field { .. }
                                                    | Proj::Downcast { .. }
                                                    | Proj::Index(_)
                                                    | Proj::ConstantIndex { .. }
                                            )
                                        })
                                    {
                                        queue.push((res, LocalRefKind::Elem));
                                    } else {
                                        return false;
                                    }
                                }
                                _ => return false,
                            },
                            LocalRefKind::RefToElem => match &op.kind {
                                OpKind::Deref(p) if *p == v => {
                                    let Some(res) = op.result else { return false };
                                    queue.push((res, LocalRefKind::Elem));
                                }
                                OpKind::BorrowView {
                                    root: Root::Value(r),
                                    path,
                                    mutable: false,
                                } if *r == v
                                    && !path
                                        .iter()
                                        .any(|p| matches!(p, Proj::Index(iv) if *iv == v)) =>
                                {
                                    let Some(res) = op.result else { return false };
                                    if path.as_slice() == [Proj::Deref] {
                                        queue.push((res, LocalRefKind::RefToElem));
                                    } else if path.len() >= 2
                                        && path[0] == Proj::Deref
                                        && path[1] == Proj::Deref
                                        && path[2..].iter().all(|p| {
                                            matches!(
                                                p,
                                                Proj::Field { .. }
                                                    | Proj::Downcast { .. }
                                                    | Proj::Index(_)
                                                    | Proj::ConstantIndex { .. }
                                                    | Proj::Subslice { .. }
                                            )
                                        })
                                    {
                                        queue.push((res, LocalRefKind::Elem));
                                    } else {
                                        return false;
                                    }
                                }
                                _ => return false,
                            },
                        },
                    },
                }
            }
        }
        true
    }

    /// Identity-free, non-byte-view fast path for plain JS `Array` `[E; N]` references (where `E`
    /// has no TypedArray representation, e.g. structs/enums/references). Reuses an existing plain
    /// `Array` of exact length `N` directly — eliding `__rt.unref`, `__rt.box`, `__rt.unwindow`,
    /// and `__rt.array_ref` — while failing closed to `fallback_args` on scaled pointers,
    /// non-zero offsets, mismatched lengths, or nested-array/TypedArray/`undefined` element 0
    /// (where `array_ref`'s `held = p.$b[p.$o]` path returns `p.$b[0]` rather than `p.$b`).
    #[expect(
        clippy::too_many_lines,
        reason = "handles 5 exact plain-Array pointer shapes matching runtime/shim/04_views_arrays.js::array_ref and 05_pod_views.js::unwindow"
    )]
    fn raw_plain_array_to_ref(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
        fallback_args: &dyn Fn(Expr) -> Expr,
    ) -> Expr {
        if self.table.is_zst(element)
            || length > u64::from(u32::MAX)
            || self.pod_flat_layout(pointee).is_some()
            || self.flat_i64_array_info(pointee).is_some()
        {
            return fallback_args(raw);
        }
        let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
        let or = |a: Expr, b: Expr| jsast::binary(BinOp::Or, a, b);
        let is_obj = |e: &Expr| {
            and(
                jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, e.clone()),
                    jsast::string("object"),
                ),
            )
        };
        let is_js_array =
            |e: &Expr| jsast::method_call(jsast::id("Array"), "isArray", vec![e.clone()]);
        let is_js_array_len = |e: &Expr| {
            and(
                is_js_array(e),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(e.clone(), "length"),
                    jsast::num(length as f64),
                ),
            )
        };
        // Evaluates `arr[0]` once inside a short-circuit `&&` guard and verifies it is neither
        // `undefined` nor an `Array`/`TypedArray` (so `array_ref`'s `held = p.$b[0]` branch does
        // not hijack the array itself).
        // 1. `__rt.unref(q)` (e.g. `Any::downcast_ref::<[T; N]>`): a bare JS Array of length `N`
        //    is boxed by `unref` and unwrapped straight back to `q` by `array_ref`, and an
        //    unscaled zero-offset slot/slice/window over an `N`-element Array passes through `unref`
        //    unchanged to `array_ref`.
        let (prefix, tail) = super::super::peel_seq(raw);
        let raw = match tail {
            Expr::Call(callee, mut args)
                if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                    && super::super::super::match_shim_member(&callee)
                        == Some(ShimHelper::Unref) =>
            {
                let mut seq = prefix;
                let arg = args
                    .pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1 value arg");
                let q = if matches!(arg, Expr::Ident(_)) {
                    arg
                } else {
                    let (q_stmt, q_id) = self.temp(arg);
                    if let Stmt::ExprStmt(e) = q_stmt {
                        seq.push(e);
                    }
                    q_id
                };
                let cond_bare = is_js_array_len(&q);
                let q_buf = ptr::slot_buf(q.clone());
                let flat_elem0 = self.is_flat_array_elem0(q_buf.clone());
                let flat_or_win = or(
                    jsast::binary(
                        BinOp::StrictNe,
                        ptr::slot_window(q.clone()),
                        jsast::undefined(),
                    ),
                    flat_elem0,
                );
                let cond_slot = and(
                    and(
                        and(
                            is_obj(&q),
                            jsast::binary(
                                BinOp::StrictEq,
                                ptr::slot_scale(q.clone()),
                                jsast::undefined(),
                            ),
                        ),
                        and(
                            jsast::binary(
                                BinOp::StrictNe,
                                ptr::prop(q.clone(), ptr::PtrProp::FieldOwned),
                                jsast::num(1),
                            ),
                            jsast::binary(BinOp::StrictEq, ptr::slot_off(q.clone()), jsast::num(0)),
                        ),
                    ),
                    and(is_js_array_len(&q_buf), flat_or_win),
                );
                let fb = fallback_args(shim_call(ShimHelper::Unref, vec![q.clone()]));
                return sequenced_vec(
                    seq,
                    jsast::cond(cond_bare, q, jsast::cond(cond_slot, q_buf, fb)),
                );
            }
            // 2. `__rt.box(q)`: `array_ref(__rt.box(q), N, es)` returns `q` directly whenever `q`
            //    is an `N`-element Array.
            Expr::Call(callee, mut args)
                if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                    && super::super::super::match_shim_member(&callee) == Some(ShimHelper::Box) =>
            {
                let mut seq = prefix;
                let arg = args
                    .pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1 value arg");
                let q = if matches!(arg, Expr::Ident(_)) {
                    arg
                } else {
                    let (q_stmt, q_id) = self.temp(arg);
                    if let Stmt::ExprStmt(e) = q_stmt {
                        seq.push(e);
                    }
                    q_id
                };
                let cond = is_js_array_len(&q);
                let fb = fallback_args(shim_call(ShimHelper::Box, vec![q.clone()]));
                return sequenced_vec(seq, jsast::cond(cond, q, fb));
            }
            // 3. `__rt.unwindow(q[, w])`: a bare `N`-element Array (with non-array/defined elem 0)
            //    or a zero-offset unscaled window slot `{ $b, $o: 0, $w }` over one resolves
            //    directly to `q` / `q.$b`. Non-windowed slots are deliberately left to the
            //    fallback because `unwindow` unwraps `buf[0]` for length-1 buffers.
            Expr::Call(callee, mut args)
                if matches!(
                    args.as_slice(),
                    [jsast::ArgOrElem::Value(_)]
                        | [jsast::ArgOrElem::Value(_), jsast::ArgOrElem::Value(_)]
                ) && super::super::super::match_shim_member(&callee)
                    == Some(ShimHelper::Unwindow) =>
            {
                let mut seq = prefix;
                let width_arg = if args.len() == 2 {
                    let raw_w = args
                        .pop()
                        .and_then(jsast::ArgOrElem::into_value)
                        .expect("2nd value arg");
                    if matches!(raw_w, Expr::Ident(_) | Expr::Num(_)) {
                        Some(raw_w)
                    } else {
                        let (w_stmt, w_id) = self.temp(raw_w);
                        if let Stmt::ExprStmt(e) = w_stmt {
                            seq.push(e);
                        }
                        Some(w_id)
                    }
                } else {
                    None
                };
                let raw_q = args
                    .pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1st value arg");
                let q = if matches!(raw_q, Expr::Ident(_)) {
                    raw_q
                } else {
                    let (q_stmt, q_id) = self.temp(raw_q);
                    if let Stmt::ExprStmt(e) = q_stmt {
                        seq.push(e);
                    }
                    q_id
                };
                let flat_q = self.is_flat_array_elem0(q.clone());
                let cond_bare = and(is_js_array_len(&q), flat_q);
                let q_buf = ptr::slot_buf(q.clone());
                let flat_q_buf = self.is_flat_array_elem0(q_buf.clone());
                let cond_win = and(
                    and(
                        and(
                            is_obj(&q),
                            jsast::binary(
                                BinOp::StrictNe,
                                ptr::slot_window(q.clone()),
                                jsast::undefined(),
                            ),
                        ),
                        and(
                            jsast::binary(
                                BinOp::StrictEq,
                                ptr::slot_scale(q.clone()),
                                jsast::undefined(),
                            ),
                            jsast::binary(BinOp::StrictEq, ptr::slot_off(q.clone()), jsast::num(0)),
                        ),
                    ),
                    and(is_js_array_len(&q_buf), flat_q_buf),
                );
                let mut unwin_args = vec![q.clone()];
                if let Some(w) = width_arg {
                    unwin_args.push(w);
                }
                let fb = fallback_args(shim_call(ShimHelper::Unwindow, unwin_args));
                return sequenced_vec(
                    seq,
                    jsast::cond(cond_bare, q, jsast::cond(cond_win, q_buf, fb)),
                );
            }
            // 3b. `__rt.pod_window_slot(q[, w])` (e.g. `*const T -> *const [T; 1]` on a slice/slot
            //     `O = { $b: [dep0], $o: 0, $l: 1 }`): `pod_window_slot` yields `{ $b: q.$b, $o: 0,
            //     $w: a }` (with `a >= 1`), and `array_ref` skips the `held` branch because `$w !==
            //     undefined` and returns `q.$b` directly whenever `q` is an unscaled, non-field-
            //     backtracked, non-field-owned, zero-offset object whose `$b` is an `N`-element
            //     JS `Array` (and `q.$w === undefined` when `w` is omitted so the nested-window
            //     `[array_ref(q, q.$w)]` branch of `pod_window_slot` cannot trigger).
            Expr::Call(callee, mut args)
                if matches!(
                    args.as_slice(),
                    [jsast::ArgOrElem::Value(_)]
                        | [jsast::ArgOrElem::Value(_), jsast::ArgOrElem::Value(_)]
                ) && super::super::super::match_shim_member(&callee)
                    == Some(ShimHelper::PodWindowSlot) =>
            {
                let mut seq = prefix;
                let width_arg = if args.len() == 2 {
                    let raw_w = args
                        .pop()
                        .and_then(jsast::ArgOrElem::into_value)
                        .expect("2nd value arg");
                    if matches!(raw_w, Expr::Ident(_) | Expr::Num(_)) {
                        Some(raw_w)
                    } else {
                        let (w_stmt, w_id) = self.temp(raw_w);
                        if let Stmt::ExprStmt(e) = w_stmt {
                            seq.push(e);
                        }
                        Some(w_id)
                    }
                } else {
                    None
                };
                let width_safe = width_arg
                    .as_ref()
                    .is_none_or(|w| matches!(w, Expr::Num(n) if n.is_finite() && *n >= 1.0));
                let raw_q = args
                    .pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1st value arg");
                let q = if matches!(raw_q, Expr::Ident(_)) {
                    raw_q
                } else {
                    let (q_stmt, q_id) = self.temp(raw_q);
                    if let Stmt::ExprStmt(e) = q_stmt {
                        seq.push(e);
                    }
                    q_id
                };
                let mut win_args = vec![q.clone()];
                if let Some(w) = width_arg.clone() {
                    win_args.push(w);
                }
                let fb = fallback_args(shim_call(ShimHelper::PodWindowSlot, win_args));
                if !width_safe {
                    return sequenced_vec(seq, fb);
                }
                let q_buf = ptr::slot_buf(q.clone());
                let base_guards = and(
                    and(
                        and(
                            is_obj(&q),
                            jsast::binary(
                                BinOp::StrictEq,
                                ptr::prop(q.clone(), ptr::PtrProp::FieldParent),
                                jsast::undefined(),
                            ),
                        ),
                        and(
                            jsast::binary(
                                BinOp::StrictEq,
                                ptr::slot_scale(q.clone()),
                                jsast::undefined(),
                            ),
                            jsast::binary(
                                BinOp::StrictNe,
                                ptr::prop(q.clone(), ptr::PtrProp::FieldOwned),
                                jsast::num(1),
                            ),
                        ),
                    ),
                    jsast::binary(BinOp::StrictEq, ptr::slot_off(q.clone()), jsast::num(0)),
                );
                let shape_guards = if width_arg.is_none() {
                    and(
                        base_guards,
                        jsast::binary(BinOp::StrictEq, ptr::slot_window(q), jsast::undefined()),
                    )
                } else {
                    base_guards
                };
                let cond = and(shape_guards, is_js_array_len(&q_buf));
                return sequenced_vec(seq, jsast::cond(cond, q_buf, fb));
            }
            other => sequenced_vec(prefix, other),
        };

        // 4. Literal window slot `{ $b: buf, $o: off, $w: length }`: `array_ref` skips `held`
        //    and returns `buf` directly whenever `off === 0 && Array.isArray(buf) && buf.length === N`.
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
            let cond = if matches!(off, Expr::Num(n) if n == 0.0) {
                is_js_array_len(&buf)
            } else {
                and(
                    jsast::binary(BinOp::StrictEq, off.clone(), jsast::num(0)),
                    is_js_array_len(&buf),
                )
            };
            let fb = fallback_args(ptr::window_slot(buf.clone(), off, length));
            return sequenced_vec(seq, jsast::cond(cond, buf, fb));
        }

        // 5. General pointer / fat slice / field slot `p`:
        //    - Full-buffer slice / window / thin array pointer (`p.$o === 0`, `p.$s === void 0`,
        //      `Array.isArray(p.$b) && p.$b.length === N`, windowed or flat elem 0) -> `p.$b`;
        //    - Plain slot holding an `N`-element Array (`p.$w === void 0`, `p.$s === void 0`,
        //      `h = p.$b[p.$o]`, `Array.isArray(h) && h.length === N`) -> `h`;
        //    - Else fall back to `__rt.array_ref(p, N, es)`.
        let (p_setup, p) = self.reread(raw, &[BUF, OFF, ptr::WINDOW, ptr::SCALE]);
        let p_buf = ptr::slot_buf(p.clone());
        let flat_p_buf = self.is_flat_array_elem0(p_buf.clone());
        let flat_or_win = or(
            jsast::binary(
                BinOp::StrictNe,
                ptr::slot_window(p.clone()),
                jsast::undefined(),
            ),
            flat_p_buf,
        );
        let cond_buf = and(
            and(
                and(
                    is_obj(&p),
                    jsast::binary(
                        BinOp::StrictEq,
                        ptr::slot_scale(p.clone()),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(BinOp::StrictEq, ptr::slot_off(p.clone()), jsast::num(0)),
            ),
            and(is_js_array_len(&p_buf), flat_or_win),
        );
        let (h_stmt, h_id) = self.temp(jsast::index(p_buf.clone(), ptr::slot_off(p.clone())));
        let h_assign = match h_stmt {
            Stmt::ExprStmt(e) => e,
            _ => unreachable!("invariant: JsCx::temp always returns Stmt::ExprStmt"),
        };
        let cond_held = and(
            and(
                and(
                    is_obj(&p),
                    jsast::binary(
                        BinOp::StrictEq,
                        ptr::slot_window(p.clone()),
                        jsast::undefined(),
                    ),
                ),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        ptr::slot_scale(p.clone()),
                        jsast::undefined(),
                    ),
                    is_obj(&p_buf),
                ),
            ),
            and(
                jsast::method_call(jsast::id("Array"), "isArray", vec![h_assign]),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(h_id.clone(), "length"),
                    jsast::num(length as f64),
                ),
            ),
        );
        let fb = fallback_args(p);
        sequenced(
            p_setup,
            jsast::cond(cond_buf, p_buf, jsast::cond(cond_held, h_id, fb)),
        )
    }

    /// Evaluates `arr[0]` once inside a short-circuit `&&` guard and verifies it is neither
    /// `undefined` nor an `Array`/`TypedArray` (so `array_ref`'s `held = p.$b[0]` branch cannot
    /// hijack the array itself).
    fn is_flat_array_elem0(&mut self, arr: Expr) -> Expr {
        let (e0_stmt, e0_id) = self.temp(jsast::index(arr, jsast::num(0)));
        let e0_assign = match e0_stmt {
            Stmt::ExprStmt(e) => e,
            _ => unreachable!("invariant: JsCx::temp always returns Stmt::ExprStmt"),
        };
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, e0_assign, jsast::undefined()),
                jsast::unary(
                    UnOp::Not,
                    jsast::method_call(jsast::id("Array"), "isArray", vec![e0_id.clone()]),
                ),
            ),
            jsast::unary(
                UnOp::Not,
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![e0_id]),
            ),
        )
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
        let keyed: Option<SlotExpr> =
            if same_elem && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee)) {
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
                // Nested POD arrays (e.g. `[[u8; 3]; 3]`, `[[u32; 2]; 2]` in `CloneToUninit`) are
                // flattened across all dimensions on the forward `*mut [[T; N]; M] -> *mut u8` cast,
                // so defer to `cast_pointer_aggregate_or_uninit` -> `PodUnbyteView` instead of
                // emitting a single-layer `unscale(row_size)` over `_flatten_view`.
                if matches!(value::kind(table, element), Some(TypeKind::Array { .. }))
                    && self.classify_pod_byte_dag(to).is_some()
                {
                    return Ok(None);
                }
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
        let needs_w2_guard = self.ptr_world_of_expr(value.as_expr()).needs_w2_guard();
        let elide_scale_scalar = self
            .ptr_byte_view_of_expr(value.as_expr())
            .elide_scale_scalar();
        let fp = (!elide_scale_scalar).then(|| type_fp(table, to));
        if !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_none()
            && self.pod_flat_layout(to).is_none()
            && self.byte_layout_union_size(to).is_none()
        {
            if let Some((kind, size, dag)) = self.classify_pod_byte_dag(to) {
                let is_nested_pod_array = matches!(
                    value::kind(table, to),
                    Some(TypeKind::Array { element, .. })
                        if matches!(
                            value::kind(table, table.peeled(*element)),
                            Some(TypeKind::Array { .. })
                        )
                );
                if kind == pod_codec::PodByteKind::HomogeneousBytes
                    || (kind == pod_codec::PodByteKind::PodScalars
                        && ((!skip_zero_factory && (!elide_scale_scalar || is_nested_pod_array))
                            || needs_w2_guard))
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
        let is_scalar_target = !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_some();
        let mk = if skip_zero_factory {
            jsast::null()
        } else if is_scalar_target {
            self.zero_factory(to_pointee)
        } else {
            self.zero_or_uninit_factory(to_pointee)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::plan::Plan;
    use mires_jir_ssa::repr::{
        Func, Op, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, CastKind, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts,
        LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeKind,
        VariantDescriptor,
    };
    use mires_object::jir::CallerLocation;
    use mires_object::opts::Opts;
    use std::num::NonZeroU64;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained fixture verifying all identity-free plain-array fast-path shapes and fail-closed negatives"
    )]
    fn raw_array_to_ref_elides_array_ref_for_identity_free_plain_arrays_and_fails_closed() {
        let mut interns = Interns::default();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_dep = TypeId(3);
        let t_arr1 = TypeId(4);
        let t_raw_arr1 = TypeId(5);
        let t_ref_arr1 = TypeId(6);
        let s_dep = interns.intern_str("Dep");
        let s_tag = interns.intern_str("tag");

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_dep,
            name: Some(s_dep),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_dep,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_tag),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_dep)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_arr1,
            name: None,
            kind: TypeKind::Array {
                element: t_dep,
                length: 1,
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_arr1)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_raw_arr1,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_arr1,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_raw_arr1),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_arr1,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_arr1,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_ref_arr1),
        });

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 1,
        };
        let vdef = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let func_local = Func {
            item,
            sig: Signature {
                arguments: vec![t_raw_arr1],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_raw_arr1), vdef(t_ref_arr1)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![mk_op(
                    Some(1),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                )],
                term: RTerm::Return(None),
            }]),
        };

        let table = interns.types.clone();
        let plan = Plan::default();
        let opts = Opts::default().with_optimized();
        let summary = ItemSummary::synthetic_available(JsName::from("test_plain_arr"), None);
        let clean_bv_plans = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::DirectInline,
            ..crate::lower::WholeProgramPlans::default()
        };
        let clean_cfg = crate::lower::js::TestLowerConfig {
            plans: &clean_bv_plans,
            ..crate::lower::js::TestLowerConfig::default()
        };

        let mut cx = JsCx::for_test(
            &func_local,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            clean_cfg,
        );

        // 1. `__rt.unref(q)` fast path (e.g. `Any::downcast_ref::<[Dep; 1]>`)
        let unref_expr = cx.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::Unref, vec![jsast::id("q")]),
        );
        let unref_js = jsast::expr_to_string(&unref_expr);
        assert!(
            unref_js.starts_with("Array.isArray(q) && q.length === 1 ? q :")
                && unref_js.contains("__rt.array_ref(__rt.unref(q), 1, 12)"),
            "identity-free unref([Dep; 1]) must fast-path bare array and fall back to array_ref(unref): {unref_js}"
        );

        // 2. `__rt.unwindow(q, 1)` fast path
        let unwin_expr = cx.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::Unwindow, vec![jsast::id("q"), jsast::num(1)]),
        );
        let unwin_js = jsast::expr_to_string(&unwin_expr);
        assert!(
            unwin_js.contains("Array.isArray(q) && q.length === 1")
                && unwin_js.contains("q.$w !== undefined")
                && unwin_js.contains("__rt.array_ref(__rt.unwindow(q, 1), 1, 12)"),
            "identity-free unwindow([Dep; 1]) must fast-path bare array & window slot and preserve fallback: {unwin_js}"
        );

        // 3. Literal window slot `{ $b: buf, $o: 0, $w: 1 }`
        let win_expr = cx.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            ptr::window_slot(jsast::id("buf"), jsast::num(0), 1),
        );
        let win_js = jsast::expr_to_string(&win_expr);
        assert!(
            win_js.starts_with("Array.isArray(buf) && buf.length === 1 ? buf :"),
            "zero-offset window slot over plain [Dep; 1] must elide array_ref and omit 0 === 0: {win_js}"
        );

        // 3b. `__rt.pod_window_slot(q)` (1-arg) and `__rt.pod_window_slot(q, 1)` (2-arg)
        let pws1_expr = cx.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("q")]),
        );
        let pws1_js = jsast::expr_to_string(&pws1_expr);
        assert!(
            pws1_js.contains("q.$fp === undefined")
                && pws1_js.contains("q.$s === undefined")
                && pws1_js.contains("q.$f !== 1")
                && pws1_js.contains("q.$o === 0")
                && pws1_js.contains("q.$w === undefined")
                && pws1_js.contains("Array.isArray(q.$b) && q.$b.length === 1")
                && pws1_js.contains("? q.$b :")
                && pws1_js.contains("__rt.array_ref(__rt.pod_window_slot(q), 1, 12)"),
            "identity-free 1-arg pod_window_slot([Dep; 1]) must fast-path q.$b and preserve fallback: {pws1_js}"
        );
        let pws2_expr = cx.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(
                ShimHelper::PodWindowSlot,
                vec![jsast::id("q"), jsast::num(1)],
            ),
        );
        let pws2_js = jsast::expr_to_string(&pws2_expr);
        assert!(
            pws2_js.contains("Array.isArray(q.$b) && q.$b.length === 1")
                && !pws2_js.contains("q.$w === undefined")
                && pws2_js.contains("__rt.array_ref(__rt.pod_window_slot(q, 1), 1, 12)"),
            "identity-free 2-arg pod_window_slot(q, 1) must fast-path q.$b and preserve fallback: {pws2_js}"
        );
        let pws_dyn_expr = cx.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(
                ShimHelper::PodWindowSlot,
                vec![jsast::id("q"), jsast::id("w")],
            ),
        );
        assert_eq!(
            jsast::expr_to_string(&pws_dyn_expr),
            "__rt.array_ref(__rt.pod_window_slot(q, w), 1, 12)",
            "SOUNDNESS: dynamic width pod_window_slot MUST fail closed to __rt.array_ref"
        );

        // 4. General flat slice / slot `q` (`{ $b, $o, $l }` or `{ $b: obj, $o: "deps" }`)
        let slice_expr = cx.raw_array_to_ref(t_arr1, t_dep, 1, jsast::id("q"));
        let slice_js = jsast::expr_to_string(&slice_expr);
        assert!(
            slice_js.contains("q.$s === undefined")
                && slice_js.contains("q.$o === 0")
                && slice_js.contains("Array.isArray(q.$b) && q.$b.length === 1")
                && slice_js.contains("? q.$b :")
                && slice_js.contains("__rt.array_ref(q, 1, 12)"),
            "identity-free flat slice/slot [Dep; 1] must fast-path q.$b and held q.$b[q.$o] with $s guard: {slice_js}"
        );

        // 5. Fail closed when `&[Dep; 1]` escapes to `Return` (`!identity_free`)
        let mut func_esc = func_local.clone();
        func_esc.sig.result = t_ref_arr1;
        func_esc.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));
        let mut cx_esc = JsCx::for_test(
            &func_esc, &plan, &table, &interns, &opts, &summary, clean_cfg,
        );
        let esc_expr = cx_esc.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::Unref, vec![jsast::id("q")]),
        );
        assert_eq!(
            jsast::expr_to_string(&esc_expr),
            "__rt.array_ref(__rt.unref(q), 1, 12)",
            "escaping &[Dep; 1] MUST fail closed to __rt.array_ref"
        );

        let esc_pws_expr = cx_esc.raw_array_to_ref(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("q")]),
        );
        assert_eq!(
            jsast::expr_to_string(&esc_pws_expr),
            "__rt.array_ref(__rt.pod_window_slot(q), 1, 12)",
            "SOUNDNESS: escaping &[Dep; 1] pod_window_slot MUST fail closed to __rt.array_ref"
        );

        // 6. Fail closed when `raw_byte_derefs` is active
        let bv_active_plans = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_bv = JsCx::for_test(
            &func_local,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &bv_active_plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let bv_expr = cx_bv.raw_array_to_ref(t_arr1, t_dep, 1, jsast::id("q"));
        assert_eq!(
            jsast::expr_to_string(&bv_expr),
            "__rt.array_ref(q, 1, 12)",
            "raw_byte_derefs active MUST fail closed to __rt.array_ref"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies local non-escaping read-only plain-Array fast path on non-scalar enum elements (use_memo shape) and fail-closed negatives"
    )]
    fn raw_array_to_ref_local_readonly_elides_for_non_scalar_elem_and_fails_closed() {
        let mut interns = Interns::default();
        let t_unit = TypeId(1);
        let t_i32 = TypeId(2);
        let t_usize = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_dep = TypeId(6);
        let t_ref_dep = TypeId(7);
        let t_mut_dep = TypeId(8);
        let t_arr1 = TypeId(9);
        let t_slice_dep = TypeId(10);
        let t_ref_slice_dep = TypeId(11);
        let t_raw_arr1 = TypeId(12);
        let t_ref_arr1 = TypeId(13);
        let t_mut_arr1 = TypeId(14);
        let t_raw_dep = TypeId(15);

        let s_dep = interns.intern_str("Dep");
        let s_int = interns.intern_str("Int");
        let s_txt = interns.intern_str("Txt");
        let s_sink = interns.intern_str("opaque_sink");
        let s_sgu = interns.intern_str("slice_get_unchecked");

        let mk_plain = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts::plain(id),
        };
        interns.intern_type(mk_plain(t_unit, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(mk_plain(
            t_i32,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.intern_type(mk_plain(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.intern_type(mk_plain(
            t_ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            8,
        ));
        // `Dep = Int(i32) | Txt(&str)`: non-scalar indirect enum containing `&str` (so
        // `is_pure_value_ty` is `false` — exercises our local read-only verifier!).
        interns.intern_type(TypeDescriptor {
            id: t_dep,
            name: Some(s_dep),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_int,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_i32,
                                offset: 4,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_txt,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_ref_str,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_dep)
            },
        });
        interns.intern_type(mk_plain(
            t_ref_dep,
            TypeKind::Reference {
                mutable: false,
                pointee: t_dep,
            },
            4,
        ));
        interns.intern_type(mk_plain(
            t_mut_dep,
            TypeKind::Reference {
                mutable: true,
                pointee: t_dep,
            },
            4,
        ));
        interns.intern_type(TypeDescriptor {
            id: t_arr1,
            name: None,
            kind: TypeKind::Array {
                element: t_dep,
                length: 1,
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_arr1)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice_dep,
            name: None,
            kind: TypeKind::Slice(t_dep),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_slice_dep)
            },
        });
        interns.intern_type(mk_plain(
            t_ref_slice_dep,
            TypeKind::Reference {
                mutable: false,
                pointee: t_slice_dep,
            },
            8,
        ));
        interns.intern_type(mk_plain(
            t_raw_arr1,
            TypeKind::RawPointer {
                mutable: false,
                pointee: t_arr1,
            },
            4,
        ));
        interns.intern_type(mk_plain(
            t_ref_arr1,
            TypeKind::Reference {
                mutable: false,
                pointee: t_arr1,
            },
            4,
        ));
        interns.intern_type(mk_plain(
            t_mut_arr1,
            TypeKind::Reference {
                mutable: true,
                pointee: t_arr1,
            },
            4,
        ));
        interns.intern_type(mk_plain(
            t_raw_dep,
            TypeKind::RawPointer {
                mutable: false,
                pointee: t_dep,
            },
            4,
        ));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 1,
        };
        let sink_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 1,
        };
        let vdef = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let table = interns.types.clone();
        let plan = Plan::default();
        let opts = Opts::default().with_optimized();
        let summary = ItemSummary::synthetic_available(JsName::from("test_local_dep"), None);
        let clean_plans = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::DirectInline,
            ..crate::lower::WholeProgramPlans::default()
        };
        let clean_cfg = crate::lower::js::TestLowerConfig {
            plans: &clean_plans,
            ..crate::lower::js::TestLowerConfig::default()
        };

        // 1. Positive: `v0: &[Dep]` -> `v1: *const [Dep; 1]` -> `v2: &[Dep; 1]` read locally via
        //    `BorrowView([Deref, Index(idx)], mut: false)` + `Deref` -> `Field` (`&str`) passed
        //    to a `Call` on the *loaded element value* (which `window.rs` rejects, while our local
        //    read-only verifier proves `v2` itself never exposes array identity!).
        let func_local_dep = Func {
            item,
            sig: Signature {
                arguments: vec![t_ref_slice_dep, t_usize],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(t_ref_slice_dep), // v0: T
                vdef(t_usize),         // v1: idx
                vdef(t_raw_arr1),      // v2: *const [Dep; 1]
                vdef(t_ref_arr1),      // v3: &[Dep; 1] (seed!)
                vdef(t_ref_dep),       // v4: &Dep (ElemRef)
                vdef(t_dep),           // v5: Dep (loaded value)
                vdef(t_ref_str),       // v6: &str (inside Dep::Txt)
                vdef(t_unit),          // v7: ()
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_slice_dep,
                            to: t_raw_arr1,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: false,
                        },
                    ),
                    mk_op(Some(5), OpKind::Deref(ValueId(4))),
                    mk_op(
                        Some(6),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: sink_item,
                                link_name: s_sink,
                            },
                            args: vec![ValueId(6)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };
        let mut cx = JsCx::for_test(
            &func_local_dep,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            clean_cfg,
        );
        // Confirm `window.rs`'s existing check returns false on `v3`, proving our new local check
        // is what fires here!
        assert!(
            !cx.array_ref_values_identity_free(&[ValueId(3)]),
            "baseline array_ref_values_identity_free must reject Deref(Dep)->Field(&str)->Call"
        );
        let pws_expr = cx.raw_array_to_ref_for(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("T")]),
            Some(&[ValueId(3)]),
        );
        let pws_js = jsast::expr_to_string(&pws_expr);
        assert!(
            pws_js.contains("Array.isArray(T.$b) && T.$b.length === 1")
                && pws_js.contains("? T.$b :"),
            "local read-only &[Dep; 1] must fast-path T.$b for pod_window_slot:\n{pws_js}"
        );

        // 2. Positive: `Cast(&[Dep; 1] -> &[Dep])` + `slice_get_unchecked` + `Deref`
        let func_sgu = Func {
            item,
            sig: Signature {
                arguments: vec![t_ref_slice_dep, t_usize],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(t_ref_slice_dep), // v0
                vdef(t_usize),         // v1
                vdef(t_raw_arr1),      // v2
                vdef(t_ref_arr1),      // v3
                vdef(t_ref_slice_dep), // v4: coerced &[Dep]
                vdef(t_ref_dep),       // v5: slice_get_unchecked
                vdef(t_dep),           // v6: Deref
                vdef(t_unit),          // v7
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_slice_dep,
                            to: t_raw_arr1,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: t_ref_arr1,
                            to: t_ref_slice_dep,
                        },
                    ),
                    mk_op(
                        Some(5),
                        OpKind::Intrinsic {
                            name: s_sgu,
                            types: vec![t_dep],
                            fallback: None,
                            args: vec![ValueId(4), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(Some(6), OpKind::Deref(ValueId(5))),
                ],
                term: RTerm::Return(None),
            }]),
        };
        let mut cx_sgu = JsCx::for_test(
            &func_sgu, &plan, &table, &interns, &opts, &summary, clean_cfg,
        );
        let sgu_expr = cx_sgu.raw_array_to_ref_for(
            t_arr1,
            t_dep,
            1,
            ptr::window_slot(
                ptr::slot_buf(jsast::id("w")),
                ptr::slot_off(jsast::id("w")),
                1,
            ),
            Some(&[ValueId(3)]),
        );
        let sgu_js = jsast::expr_to_string(&sgu_expr);
        assert!(
            sgu_js.contains("= w.$b")
                && sgu_js.contains("= w.$o")
                && sgu_js.contains("Array.isArray($t0) && $t0.length === 1")
                && sgu_js.contains("? $t0 :"),
            "slice_get_unchecked read-only &[Dep; 1] must fast-path w.$b via single-eval temps:\n{sgu_js}"
        );

        // 3. Negative: escaping `&Dep` element ref passed directly to `Call(sink, [&q[c]])`
        //    MUST fail closed!
        let mut func_elem_esc = func_local_dep.clone();
        func_elem_esc.blocks[RBlockId(0)].plain_ops[5] = mk_op(
            Some(7),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: sink_item,
                    link_name: s_sink,
                },
                args: vec![ValueId(4)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        );
        let mut cx_elem_esc = JsCx::for_test(
            &func_elem_esc,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            clean_cfg,
        );
        let elem_esc_expr = cx_elem_esc.raw_array_to_ref_for(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("T")]),
            Some(&[ValueId(3)]),
        );
        assert_eq!(
            jsast::expr_to_string(&elem_esc_expr),
            "__rt.array_ref(__rt.pod_window_slot(T), 1, 12)",
            "escaping &Dep element reference passed to Call MUST fail closed"
        );

        // 4. Negative: mutable `BorrowView(q, [Deref, Index(idx)], mutable: true)` MUST fail closed!
        let mut func_mut_elem = func_local_dep.clone();
        func_mut_elem.values[ValueId(4)] = vdef(t_mut_dep);
        func_mut_elem.blocks[RBlockId(0)].plain_ops[2] = mk_op(
            Some(4),
            OpKind::BorrowView {
                root: Root::Value(ValueId(3)),
                path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                mutable: true,
            },
        );
        let mut cx_mut_elem = JsCx::for_test(
            &func_mut_elem,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            clean_cfg,
        );
        let mut_elem_expr = cx_mut_elem.raw_array_to_ref_for(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("T")]),
            Some(&[ValueId(3)]),
        );
        assert_eq!(
            jsast::expr_to_string(&mut_elem_expr),
            "__rt.array_ref(__rt.pod_window_slot(T), 1, 12)",
            "mutable element BorrowView MUST fail closed"
        );

        // 5. Negative: `RawView(q, [Deref])` MUST fail closed!
        let mut func_raw = func_local_dep.clone();
        func_raw.values[ValueId(4)] = vdef(t_raw_dep);
        func_raw.blocks[RBlockId(0)].plain_ops[2] = mk_op(
            Some(4),
            OpKind::RawView {
                root: Root::Value(ValueId(3)),
                path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                mutable: false,
            },
        );
        let mut cx_raw = JsCx::for_test(
            &func_raw, &plan, &table, &interns, &opts, &summary, clean_cfg,
        );
        let raw_expr = cx_raw.raw_array_to_ref_for(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("T")]),
            Some(&[ValueId(3)]),
        );
        assert_eq!(
            jsast::expr_to_string(&raw_expr),
            "__rt.array_ref(__rt.pod_window_slot(T), 1, 12)",
            "RawView on &[Dep; 1] MUST fail closed"
        );

        // 6. Negative: mutable `&mut [Dep; 1]` seed MUST fail closed in local verifier!
        let mut func_mut_seed = func_local_dep;
        func_mut_seed.values[ValueId(3)] = vdef(t_mut_arr1);
        func_mut_seed.blocks[RBlockId(0)].plain_ops[1] = mk_op(
            Some(3),
            OpKind::BorrowView {
                root: Root::Value(ValueId(2)),
                path: vec![Proj::Deref],
                mutable: true,
            },
        );
        let mut cx_mut_seed = JsCx::for_test(
            &func_mut_seed,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            clean_cfg,
        );
        let mut_seed_expr = cx_mut_seed.raw_array_to_ref_for(
            t_arr1,
            t_dep,
            1,
            shim_call(ShimHelper::PodWindowSlot, vec![jsast::id("T")]),
            Some(&[ValueId(3)]),
        );
        assert_eq!(
            jsast::expr_to_string(&mut_seed_expr),
            "__rt.array_ref(__rt.pod_window_slot(T), 1, 12)",
            "mutable &[Dep; 1] seed with Call on element must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers dyn Any -> *const T Unref-to-Box elision, full-function collapse to e.$p, and fail-closed negatives"
    )]
    fn dyn_to_indirect_cast_elides_unref_to_box_and_fails_closed() {
        use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
        use mires_object::jir::types::{JsShape, PointerForm};

        let mut interns = Interns::new();
        let s_struct = interns.intern_str("Props");
        let s_f0 = interns.intern_str("a");
        let s_f1 = interns.intern_str("b");
        let s_dyn = interns.intern_str("dyn core::any::Any");
        let s_agg_raw = interns.intern_str("aggregate_raw_ptr");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_raw_u32 = TypeId(3);
        let t_ref_u32 = TypeId(4);
        let t_props = TypeId(5);
        let t_raw_props = TypeId(6);
        let t_ref_props = TypeId(7);
        let t_dyn_any = TypeId(8);
        let t_raw_dyn_any = TypeId(9);
        let t_ref_dyn_any = TypeId(10);
        let t_raw_unit = TypeId(11);

        let def_props = DefinitionId {
            crate_id: 2,
            local_hash: 50,
        };
        let def_any = DefinitionId {
            crate_id: 1,
            local_hash: 1,
        };
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        for (id, kind, form) in [
            (
                t_raw_u32,
                TypeKind::RawPointer {
                    pointee: t_u32,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                t_ref_u32,
                TypeKind::Reference {
                    pointee: t_u32,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                t_raw_props,
                TypeKind::RawPointer {
                    pointee: t_props,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                t_ref_props,
                TypeKind::Reference {
                    pointee: t_props,
                    mutable: false,
                },
                PointerForm::Thin,
            ),
            (
                t_raw_dyn_any,
                TypeKind::RawPointer {
                    pointee: t_dyn_any,
                    mutable: false,
                },
                PointerForm::FatDyn,
            ),
            (
                t_ref_dyn_any,
                TypeKind::Reference {
                    pointee: t_dyn_any,
                    mutable: false,
                },
                PointerForm::FatDyn,
            ),
            (
                t_raw_unit,
                TypeKind::RawPointer {
                    pointee: t_unit,
                    mutable: false,
                },
                PointerForm::Thin,
            ),
        ] {
            let mut d = TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(
                    if matches!(form, PointerForm::FatDyn) {
                        8
                    } else {
                        4
                    },
                    nz4,
                ),
                js: JsFacts::plain(id),
            };
            d.js.shape = JsShape::Pointer(form);
            interns.types.insert(d);
        }
        interns.types.insert(TypeDescriptor {
            id: t_props,
            name: Some(s_struct),
            kind: TypeKind::Adt {
                def: def_props,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_struct,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_props)
            },
        });
        let mut dyn_desc = TypeDescriptor {
            id: t_dyn_any,
            name: Some(s_dyn),
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    def_any,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(t_dyn_any),
        };
        dyn_desc.js.is_indirect = true;
        interns.types.insert(dyn_desc);

        let vdef = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 900,
            },
            instantiation: 0,
        };
        let table = interns.types.clone();
        let opts = Opts::default()
            .with_optimized()
            .with_profile(Some(mires_object::opts::Profile::ReleaseSpeed));
        let clean_heap = crate::analysis::heap::HeapPlan::test_unregistered().with_no_boxes();

        // Positive: `e: &dyn Any -> *const Props -> &Props` (deref-only, unboxed `Props`)
        // collapses completely to bare `e.$p` (ZERO `__rt.unref`, ZERO `__rt.box`, ZERO `_track_elem`)!
        let f_downcast_props = Func {
            item,
            sig: Signature {
                arguments: vec![t_ref_dyn_any],
                result: t_ref_props,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![
                vdef(t_ref_dyn_any),
                vdef(t_raw_props),
                vdef(t_ref_props),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_dyn_any,
                            to: t_raw_props,
                        },
                    ),
                    mk_op(
                        Some(2),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(1)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };

        let lower_full = |name: &str,
                          func: &Func,
                          heap: &crate::analysis::heap::HeapPlan,
                          bv: crate::analysis::byte_views::ByteViewPlan,
                          has_i2p: bool|
         -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let plans = crate::lower::WholeProgramPlans {
                heap,
                byte_views: bv,
                has_int_to_ptr: has_i2p,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &table,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(&table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_pos = lower_full(
            "downcast_ref_props",
            &f_downcast_props,
            &clean_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            false,
        );
        assert!(
            js_pos.contains(".$p")
                && !js_pos.contains("__rt.unref")
                && !js_pos.contains("__rt.box")
                && !js_pos.contains("__rt._track_elem"),
            "deref-only dyn Any -> &IndirectStruct must collapse straight to .$p:\n{js_pos}"
        );

        // Negative 1: direct/scalar `T = u32` MUST keep `__rt.unref` (lives in a `{ $b, $o }` slot!).
        let f_downcast_u32 = Func {
            item,
            sig: Signature {
                arguments: vec![t_ref_dyn_any],
                result: t_ref_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![vdef(t_ref_dyn_any), vdef(t_raw_u32), vdef(t_ref_u32)]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_dyn_any,
                            to: t_raw_u32,
                        },
                    ),
                    mk_op(
                        Some(2),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(1)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        let js_u32 = lower_full(
            "downcast_ref_u32",
            &f_downcast_u32,
            &clean_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            false,
        );
        assert!(
            js_u32.contains("__rt.unref("),
            "direct/scalar dyn Any -> &u32 MUST fail closed to __rt.unref:\n{js_u32}"
        );

        // Negative 2: returning raw `*const Props` (not dereferenced!) MUST keep `__rt.unref`.
        let f_raw_escape = Func {
            item,
            sig: Signature {
                arguments: vec![t_ref_dyn_any],
                result: t_raw_props,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![vdef(t_ref_dyn_any), vdef(t_raw_props)]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ref_dyn_any,
                        to: t_raw_props,
                    },
                )],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let js_escape = lower_full(
            "cast_raw_props_escape",
            &f_raw_escape,
            &clean_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            false,
        );
        assert!(
            js_escape.contains("__rt.unref("),
            "escaping *const dyn Any -> *const Props MUST fail closed to __rt.unref:\n{js_escape}"
        );

        // Negative 3: `DynFromRaw` (`aggregate_raw_ptr`) source MUST keep `__rt.unref`.
        let f_dyn_from_raw = Func {
            item,
            sig: Signature {
                arguments: vec![t_raw_unit, t_u32],
                result: t_ref_props,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            values: IndexVec::from(vec![
                vdef(t_raw_unit),
                vdef(t_u32),
                vdef(t_raw_dyn_any),
                vdef(t_raw_props),
                vdef(t_ref_props),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Intrinsic {
                            name: s_agg_raw,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_raw_dyn_any,
                            to: t_raw_props,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let js_dfr = lower_full(
            "dyn_from_raw_downcast",
            &f_dyn_from_raw,
            &clean_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            false,
        );
        assert!(
            js_dfr.contains("__rt.unref("),
            "DynFromRaw source MUST fail closed to __rt.unref:\n{js_dfr}"
        );

        // Negative 4: `raw_alloc_reachable`, `RawByteDerefs`, `has_int_to_ptr`, and boxed `Props`
        // MUST all fail closed to `__rt.unref`!
        let raw_alloc_heap = crate::analysis::heap::HeapPlan::test_unregistered()
            .with_no_boxes()
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let boxed_props_heap = crate::analysis::heap::HeapPlan::test_unregistered()
            .with_no_boxes()
            .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(BTreeSet::from([
                def_props,
            ])));
        let js_raw_alloc = lower_full(
            "downcast_raw_alloc",
            &f_downcast_props,
            &raw_alloc_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            false,
        );
        let js_raw_bytes = lower_full(
            "downcast_raw_bytes",
            &f_downcast_props,
            &clean_heap,
            crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            false,
        );
        let js_i2p = lower_full(
            "downcast_i2p",
            &f_downcast_props,
            &clean_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            true,
        );
        let js_boxed = lower_full(
            "downcast_boxed_props",
            &f_downcast_props,
            &boxed_props_heap,
            crate::analysis::byte_views::ByteViewPlan::DirectInline,
            false,
        );
        for (label, js) in [
            ("raw_alloc", js_raw_alloc),
            ("raw_bytes", js_raw_bytes),
            ("has_int_to_ptr", js_i2p),
            ("boxed_props", js_boxed),
        ] {
            assert!(
                js.contains("__rt.unref("),
                "{label} MUST fail closed to __rt.unref:\n{js}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies local_array_ref_values_are_identity_free unlocks StrEq / PartialEq::eq (NoAddrNoRet) / &&Dep and fails closed on escaping/mutating/double-ref escapes"
    )]
    fn local_array_ref_unlocks_readonly_eq_calls_and_guards_double_refs() {
        use mires_object::jir::semantic::StandardOperation;

        let mut interns = Interns::new();
        let s_dep = interns.intern_str("Dep");
        let s_str_eq = interns.intern_str("core_str_eq");
        let s_dep_eq = interns.intern_str("dep_partial_eq");
        let s_arr_eq = interns.intern_str("arr_partial_eq");
        let s_may_ret = interns.intern_str("dep_may_ret");
        let s_unknown = interns.intern_str("dep_unknown");
        let s_swap = interns.intern_str("slice_swap");

        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_usize = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_dep = TypeId(6);
        let t_ref_dep = TypeId(7);
        let t_ref_ref_dep = TypeId(8);
        let t_arr2 = TypeId(9);
        let t_raw_arr2 = TypeId(10);
        let t_ref_arr2 = TypeId(11);
        let t_slice_dep = TypeId(12);
        let t_ref_slice_dep = TypeId(13);

        let nz4 = NonZeroU64::new(4).unwrap();
        let nz1 = NonZeroU64::new(1).unwrap();
        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_usize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_ref_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_dep,
            name: Some(s_dep),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_dep,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_dep)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_arr2,
            name: None,
            kind: TypeKind::Array {
                element: t_dep,
                length: 2,
            },
            layout: LayoutFacts::sized(24, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_arr2)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_dep,
            name: None,
            kind: TypeKind::Slice(t_dep),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_slice_dep)
            },
        });
        for (id, kind, size) in [
            (
                t_ref_dep,
                TypeKind::Reference {
                    pointee: t_dep,
                    mutable: false,
                },
                4,
            ),
            (
                t_ref_ref_dep,
                TypeKind::Reference {
                    pointee: t_ref_dep,
                    mutable: false,
                },
                4,
            ),
            (
                t_raw_arr2,
                TypeKind::RawPointer {
                    pointee: t_arr2,
                    mutable: false,
                },
                4,
            ),
            (
                t_ref_arr2,
                TypeKind::Reference {
                    pointee: t_arr2,
                    mutable: false,
                },
                4,
            ),
            (
                t_ref_slice_dep,
                TypeKind::Reference {
                    pointee: t_slice_dep,
                    mutable: false,
                },
                8,
            ),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, nz4),
                js: JsFacts::plain(id),
            });
        }

        let vdef = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };

        let mut addr_free = crate::analysis::heap::AddrFreeRefParams::empty();
        addr_free
            .no_addr_no_ret
            .insert(JsName::from("dep_partial_eq"), 0b11u64);
        addr_free
            .no_addr_no_ret
            .insert(JsName::from("arr_partial_eq"), 0b11u64);
        addr_free
            .no_addr_may_ret
            .insert(JsName::from("dep_may_ret"), 0b1u64);
        let heap = crate::analysis::heap::HeapPlan::default().with_addr_free_ref_params(addr_free);
        let table = interns.types.clone();
        let plan = Plan::default();
        let opts = Opts::default().with_optimized();
        let summary = ItemSummary::synthetic_available(JsName::from("use_memo_cmp"), None);
        let plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            byte_views: crate::analysis::byte_views::ByteViewPlan::DirectInline,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cfg = crate::lower::js::TestLowerConfig {
            plans: &plans,
            ..crate::lower::js::TestLowerConfig::default()
        };
        let win_w = ptr::window_slot(
            ptr::slot_buf(jsast::id("w")),
            ptr::slot_off(jsast::id("w")),
            2,
        );

        let eval_window = |func: &Func| -> String {
            let mut cx = JsCx::for_test(func, &plan, &table, &interns, &opts, &summary, cfg);
            let expr =
                cx.raw_array_to_ref_for(t_arr2, t_dep, 2, win_w.clone(), Some(&[ValueId(3)]));
            jsast::expr_to_string(&expr)
        };

        // Positive 1: `ElemRef` (`&Dep`) passed to `NoAddrNoRet` `<Dep as PartialEq>::eq`!
        let f_dep_eq = Func {
            item: mk_item(1),
            sig: Signature {
                arguments: vec![t_ref_slice_dep, t_ref_dep],
                result: t_bool,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(t_ref_slice_dep), // v0: w
                vdef(t_ref_dep),       // v1: other
                vdef(t_raw_arr2),      // v2: *const [Dep; 2]
                vdef(t_ref_arr2),      // v3: &[Dep; 2] seed
                vdef(t_ref_dep),       // v4: &Dep (ElemRef)
                vdef(t_bool),          // v5: eq result
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_slice_dep,
                            to: t_raw_arr2,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 0,
                                    min_length: 2,
                                    from_end: false,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(5),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_item(10),
                                link_name: s_dep_eq,
                            },
                            args: vec![ValueId(4), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };
        let js_dep_eq = eval_window(&f_dep_eq);
        assert!(
            js_dep_eq.contains("Array.isArray(") && js_dep_eq.contains(".length === 2"),
            "NoAddrNoRet PartialEq::eq(&Dep) must unlock fast plain-array path:\n{js_dep_eq}"
        );

        // Positive 2: `ArrayRef` (`&[Dep; 2]`) passed directly to `NoAddrNoRet` `<[Dep; 2] as PartialEq>::eq`!
        let f_arr_eq = Func {
            item: mk_item(2),
            sig: Signature {
                arguments: vec![t_ref_slice_dep, t_ref_arr2],
                result: t_bool,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(t_ref_slice_dep),
                vdef(t_ref_arr2),
                vdef(t_raw_arr2),
                vdef(t_ref_arr2),
                vdef(t_bool),
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_slice_dep,
                            to: t_raw_arr2,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_item(11),
                                link_name: s_arr_eq,
                            },
                            args: vec![ValueId(3), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let js_arr_eq = eval_window(&f_arr_eq);
        assert!(
            js_arr_eq.contains("Array.isArray(") && js_arr_eq.contains(".length === 2"),
            "NoAddrNoRet PartialEq::eq(&[Dep; 2]) must unlock fast plain-array path:\n{js_arr_eq}"
        );

        // Positive 3: `ElemRef` passed to audited read-only `StandardOperation::StrEq`!
        let mut f_str_eq = f_dep_eq.clone();
        f_str_eq.blocks[RBlockId(0)].plain_ops[3] = mk_op(
            Some(5),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(12),
                    link_name: s_str_eq,
                },
                args: vec![ValueId(4), ValueId(1)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrEq),
            },
        );
        let js_str_eq = eval_window(&f_str_eq);
        assert!(
            js_str_eq.contains("Array.isArray(") && js_str_eq.contains(".length === 2"),
            "read-only StandardOperation::StrEq must unlock fast plain-array path:\n{js_str_eq}"
        );

        // Negative 1: `NoAddrMayRet` or unknown callee MUST fail closed!
        for (label, sym) in [("may_ret", s_may_ret), ("unknown", s_unknown)] {
            let mut f_neg = f_dep_eq.clone();
            f_neg.blocks[RBlockId(0)].plain_ops[3] = mk_op(
                Some(5),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(13),
                        link_name: sym,
                    },
                    args: vec![ValueId(4), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            );
            let js_neg = eval_window(&f_neg);
            assert!(
                !js_neg.contains("Array.isArray(") && js_neg.starts_with("__rt.array_ref("),
                "{label} callee MUST fail closed to __rt.array_ref:\n{js_neg}"
            );
        }

        // Negative 2: mutating `StandardOperation::SliceSwap` MUST fail closed!
        let mut f_mut_std = f_dep_eq;
        f_mut_std.blocks[RBlockId(0)].plain_ops[3] = mk_op(
            Some(5),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(14),
                    link_name: s_swap,
                },
                args: vec![ValueId(4), ValueId(1)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::SliceSwap),
            },
        );
        let js_mut_std = eval_window(&f_mut_std);
        assert!(
            !js_mut_std.contains("Array.isArray(") && js_mut_std.starts_with("__rt.array_ref("),
            "mutating StandardOperation MUST fail closed to __rt.array_ref:\n{js_mut_std}"
        );

        // Negative 3: double-ref `&&Dep` (`BorrowView(elem_ref, [])`) -> `Deref` (gives `&Dep`!)
        // -> escaped to unknown callee MUST fail closed (must NOT stop tracking at first Deref)!
        let f_double_ref_escape = Func {
            item: mk_item(3),
            sig: Signature {
                arguments: vec![t_ref_slice_dep, t_ref_dep],
                result: t_bool,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(t_ref_slice_dep), // v0
                vdef(t_ref_dep),       // v1
                vdef(t_raw_arr2),      // v2
                vdef(t_ref_arr2),      // v3: seed
                vdef(t_ref_dep),       // v4: &Dep (ElemRef)
                vdef(t_ref_ref_dep),   // v5: &&Dep (RefToElemRef)
                vdef(t_ref_dep),       // v6: &Dep (after Deref of &&Dep!)
                vdef(t_bool),          // v7
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: t_ref_slice_dep,
                            to: t_raw_arr2,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 0,
                                    min_length: 2,
                                    from_end: false,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(5),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(4)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    ),
                    mk_op(Some(6), OpKind::Deref(ValueId(5))),
                    mk_op(
                        Some(7),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_item(15),
                                link_name: s_unknown,
                            },
                            args: vec![ValueId(6), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(7))),
            }]),
        };
        let js_dbl_escape = eval_window(&f_double_ref_escape);
        assert!(
            !js_dbl_escape.contains("Array.isArray(")
                && js_dbl_escape.starts_with("__rt.array_ref("),
            "SOUNDNESS: deref of &&Dep flowing into unknown callee MUST fail closed:\n{js_dbl_escape}"
        );
    }
}
