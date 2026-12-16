//! Aggregate, POD-element, offset-0 prefix, field-projection, and unsized-tail pointer casts.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{CellId, OpKind, Root};
use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_jsast::ptr::{self, PtrProp, BUF, OFF};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, IntWidth, TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{is_one_num, is_zero_num};
use super::super::value::{self, size_of};
use super::super::{decline, shim_call, JsCx, Res};
#[cfg(test)]
pub(crate) use super::cast::compute_erased_cast_facts;
pub(crate) use super::cast::ErasedCastFacts;
use super::cast::{type_fp, CAST_DEPTH};
pub(in super::super) use super::use_index::FieldRawViewMode;
use super::use_index::Offset0CastMode;
use super::{
    is_non_object_literal, parse_slot_literal, peel_seq, prop_access, scalar_int_le_spec,
    sequenced, sequenced_vec, unwrap_rt_box, ScaledSlotExpr, SlotExpr, SlotLiteralKind,
    WindowSlotExpr,
};

impl<'a> JsCx<'a> {
    /// Compile-time fast path for `count == 1` single-field struct chains (`UnsafeCell<usize>`,
    /// `AtomicUsize`, `AtomicPtr`, `Cell<usize>`): emits inline field-chain dereferencing with
    /// `$pr` provenance preservation and lazy fallback to `__rt.pod_elem_view` for uninitialized
    /// slots (`MaybeUninit`) or numeric/non-string pointers.
    fn fold_single_field_pod_elem_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        dag: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let interns = self.interns;
        fold_single_field_pod_elem_view_with(table, interns, from, to, value, dag, &mut || {
            self.alloc_temp()
        })
    }

    /// Homogeneous-element aggregate <-> element pointer (`GenericArray<i32, U4> <-> *const i32`)
    /// and equal-or-shrinking aggregate -> aggregate over the same homogeneous leaf type
    /// (`from_size >= to_size`, keeping size-growing struct puns like `Pair -> Triple` a zombie).
    fn cast_pod_elem_aggregate_ptr(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        if self.pod_flat_layout(from).is_some() || self.pod_flat_layout(to).is_some() {
            return None;
        }
        if !(to_size == 1 && !table.is_indirect(to)) {
            if let Some((count, dag)) = self.classify_pod_elem_dag(from, to, true) {
                if count == 1 && allow_temp {
                    if let Some(folded) =
                        self.fold_single_field_pod_elem_view(from, to, value, &dag)
                    {
                        return Some(folded);
                    }
                }
                return Some(shim_call(
                    ShimHelper::PodElemView,
                    vec![value.clone(), jsast::num(count as f64), dag],
                ));
            }
        }
        if !(from_size == 1 && !table.is_indirect(from)) {
            if let Some((count, dag)) = self.classify_pod_elem_dag(to, from, true) {
                let view_call = |p: Expr| {
                    shim_call(
                        ShimHelper::PodUnelemView,
                        vec![p, jsast::num(count as f64), dag],
                    )
                };
                if let Some(key) = self.zero_offset_field(to, from) {
                    return Some(shim_call(
                        ShimHelper::PodUnprojectOr,
                        vec![
                            value.clone(),
                            self.field_key_expr(key),
                            jsast::arrow(vec!["$p".to_owned()], view_call(jsast::id("$p"))),
                        ],
                    ));
                }
                return Some(view_call(value.clone()));
            }
        }
        if from != to
            && from_size == to_size
            && self.zero_offset_field(from, to).is_none()
            && self.zero_offset_field(to, from).is_none()
        {
            if let Some((from_cnt, from_dag, to_cnt, to_dag)) =
                super::super::pod_codec::classify_common_pod_elem_dags(
                    table,
                    self.interns,
                    from,
                    to,
                )
            {
                let elems = shim_call(
                    ShimHelper::PodElemView,
                    vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                );
                return Some(shim_call(
                    ShimHelper::PodUnelemView,
                    vec![elems, jsast::num(to_cnt as f64), to_dag],
                ));
            }
        }
        if from != to && from_size >= to_size {
            if let Some((leaf_ty, from_cnt, from_dag)) = self.classify_pod_elem_dag_auto(from) {
                if let Some((to_cnt, to_dag)) = self.classify_pod_elem_dag(to, leaf_ty, true) {
                    let elems = shim_call(
                        ShimHelper::PodElemView,
                        vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                    );
                    return Some(shim_call(
                        ShimHelper::PodUnelemView,
                        vec![elems, jsast::num(to_cnt as f64), to_dag],
                    ));
                }
            }
        }
        None
    }

    /// Equal-size heterogeneous byte-viewable POD struct/tuple cast (e.g.
    /// `*const Repr(*const (), [u8; 3], LastByte) -> *const HeapBuffer { ptr, len }`): routes
    /// through `pod_byte_view` + `pod_unbyte_view` for full bidirectional field-mutating aliasing.
    fn cast_equal_size_pod_byte_struct_ptr(
        &self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
    ) -> Option<Expr> {
        if from == to
            || from_size != to_size
            || from_size == 0
            || self.byte_views.elide_scale_scalar()
            || self.pod_flat_layout(from).is_some()
            || self.pod_flat_layout(to).is_some()
        {
            return None;
        }
        let (_, from_sz, from_dag) = self.classify_pod_byte_dag(from)?;
        let (_, to_sz, to_dag) = self.classify_pod_byte_dag(to)?;
        if from_sz != from_size || to_sz != to_size {
            return None;
        }
        let bytes = shim_call(
            ShimHelper::PodByteView,
            vec![value.clone(), jsast::num(from_sz as f64), from_dag],
        );
        Some(shim_call(
            ShimHelper::PodUnbyteView,
            vec![bytes, jsast::num(to_sz as f64), to_dag],
        ))
    }

    /// Lowers a proven non-arithmetic, non-escaping offset-0 `*Struct -> *Field0` cast directly
    /// to a plain field slot `{ $b: ..., $o: last_key }`, avoiding `pod_elem_view` Proxy
    /// allocations on hot paths while preserving uninitialized-slot write fallbacks.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards cast metadata alongside resolved offset-0 field chain and access mode"
    )]
    fn emit_non_arithmetic_offset0_cast(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        keys: &[FieldKey],
        mode: Offset0CastMode,
        value: Expr,
    ) -> Expr {
        let access_field =
            |interns: &mires_object::jir::Interns, base: Expr, key: FieldKey| -> Expr {
                match key {
                    FieldKey::Name(name) => prop_access(base, interns.str(name).unwrap_or("")),
                    FieldKey::Index(idx) => jsast::index(base, jsast::num(idx as f64)),
                    FieldKey::Transparent => base,
                }
            };
        let is_obj_expr = |e: &Expr| {
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, e.clone()),
                    jsast::string("object"),
                ),
            )
        };
        let last_key = *keys.last().expect("non-empty offset-0 chain");
        let last_key_expr = self.field_key_expr(last_key);

        let value = match unwrap_rt_box(value) {
            Ok((prefix, inner)) => {
                let mut base = inner;
                for &key in &keys[..keys.len() - 1] {
                    base = access_field(self.interns, base, key);
                }
                return sequenced_vec(prefix, ptr::slot(base, last_key_expr));
            }
            Err(orig) => orig,
        };

        let build_chain = |this: &mut Self, mut cond: Expr, first_read: Expr| -> (Expr, Expr) {
            let t0_name = this.alloc_temp();
            let t0 = jsast::id(t0_name.clone());
            let step0 = jsast::seq(vec![
                jsast::assign(jsast::AssignTarget::ident(t0_name), first_read),
                is_obj_expr(&t0),
            ]);
            cond = jsast::binary(BinOp::And, cond, step0);
            let mut cur = t0;
            for &key in &keys[..keys.len() - 1] {
                let next_name = this.alloc_temp();
                let next_id = jsast::id(next_name.clone());
                let read = access_field(this.interns, cur, key);
                let step = jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident(next_name), read),
                    is_obj_expr(&next_id),
                ]);
                cond = jsast::binary(BinOp::And, cond, step);
                cur = next_id;
            }
            (cond, ptr::slot(cur, last_key_expr.clone()))
        };

        let make_fallback = |this: &mut Self, slot: Expr| -> Expr {
            if mode == Offset0CastMode::ReadWrite {
                if let Some(fb) =
                    this.cast_pod_elem_aggregate_ptr(from, to, from_size, to_size, &slot, false)
                {
                    return fb;
                }
            }
            slot
        };

        let (mut prefix, tail) = peel_seq(value);
        if let Some(slot) = parse_slot_literal(&tail) {
            let valid_kind = match slot.kind {
                SlotLiteralKind::Plain => Some(false),
                SlotLiteralKind::OwnedField { flag } if is_one_num(flag) => Some(true),
                _ => None,
            };
            if let Some(has_f) = valid_kind {
                if !is_non_object_literal(slot.buf) {
                    let base = slot.buf.clone();
                    let off = slot.off.clone();
                    let base_ref = if matches!(&base, Expr::Ident(_))
                        && !super::super::ast_util::expr_has_side_effect(&off)
                    {
                        base
                    } else {
                        let tb = self.alloc_temp();
                        prefix.push(jsast::assign(jsast::AssignTarget::ident(tb.clone()), base));
                        jsast::id(tb)
                    };
                    let off_ref = if matches!(&off, Expr::Ident(_) | Expr::Num(_) | Expr::Str(_)) {
                        off
                    } else {
                        let to_var = self.alloc_temp();
                        prefix.push(jsast::assign(
                            jsast::AssignTarget::ident(to_var.clone()),
                            off,
                        ));
                        jsast::id(to_var)
                    };
                    let first_read = match &off_ref {
                        Expr::Str(field) => prop_access(base_ref.clone(), field),
                        _ => jsast::index(base_ref.clone(), off_ref.clone()),
                    };
                    let rebuilt_slot = if has_f {
                        ptr::owned_field_slot(base_ref.clone(), off_ref)
                    } else {
                        ptr::slot(base_ref.clone(), off_ref)
                    };
                    let (cond, fast) = build_chain(self, is_obj_expr(&base_ref), first_read);
                    let fb = make_fallback(self, rebuilt_slot);
                    return sequenced_vec(prefix, jsast::cond(cond, fast, fb));
                }
            }
        }

        let (setup, p) = self.reread(sequenced_vec(prefix, tail), &[]);
        let base_guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    is_obj_expr(&p),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p.clone(), ptr::SCALE),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(p.clone(), ptr::WINDOW),
                    jsast::undefined(),
                ),
            ),
            is_obj_expr(&ptr::slot_buf(p.clone())),
        );
        let first_read = jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p.clone()));
        let (cond, fast) = build_chain(self, base_guard, first_read);
        let fb = make_fallback(self, p);
        sequenced(setup, jsast::cond(cond, fast, fb))
    }

    /// The initialized sized-pointer cast rows after array windowing and 1-byte identity checks:
    /// sole-field reprojection, single- and multi-level offset-0 layout-prefix casts, equal-size
    /// POD pointer views (`*const Identifier -> *const NonZero<u64>`), and byte scale/unscale.
    fn cast_pod_struct_to_array_ptr(
        &self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
    ) -> Option<Expr> {
        if from_size == 0 || self.pod_flat_layout(from).is_some() {
            return None;
        }
        let table = self.table;
        let (element, length) = self.flat_array_shape(to)?;
        let elem_ty = table.peeled(element);
        if let Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) = value::kind(table, elem_ty)
        {
            if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                self.classify_pod_byte_dag(from)
            {
                if from_size == to_size || !self.byte_views.elide_scale_scalar() {
                    let mut arguments = vec![value.clone(), jsast::num(size as f64), dag];
                    if *signed {
                        arguments.push(Expr::Bool(true));
                    }
                    if from_size == to_size {
                        return Some(shim_call(ShimHelper::PodByteArrayView, arguments));
                    }
                    let byte_view =
                        SlotExpr::from_expr(shim_call(ShimHelper::PodByteView, arguments));
                    return Some(byte_view.into_pod_window(Some(length)).into_expr());
                }
            }
        }
        if from_size == to_size {
            if let Some((count, dag)) = self.classify_pod_elem_dag(from, elem_ty, false) {
                if count == length {
                    return Some(shim_call(
                        ShimHelper::PodElemArrayView,
                        vec![value.clone(), jsast::num(count as f64), dag],
                    ));
                }
            }
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus precomputed pointee sizes"
    )]
    pub(super) fn cast_initialized_aggregate_ptr(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: Expr,
        depth: u32,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        // Null/sentinel-niche enum (e.g. `Option<String>`, `Option<Vec<T>>`) stores its `Some`
        // payload directly in the same slot, so casting between `*const Option<T>` and `*const T`
        // at offset 0 is an identity pointer cast (`Option::as_slice`).
        if from_size == to_size
            && (is_niche_payload_pair(table, from, to) || is_niche_payload_pair(table, to, from))
        {
            return Some(value);
        }
        if is_erased_tail_struct_pair(table, self.interns, self.pod_flat, from, to) {
            return Some(value);
        }
        // Homogeneous-byte aggregate -> homogeneous-byte aggregate of distinct layout (e.g.
        // `inout::InOutBuf::into_chunks` casting `*mut GenericArray<u8, U64>` ->
        // `*mut GenericArray<GenericArray<u8, U64>, U1>` or `ParBlocks`): route through
        // `pod_byte_view` + `pod_unbyte_view`, which O(1)-unwraps existing byte-backed views
        // and keeps full bidirectional byte aliasing.
        if from != to
            && !self.byte_views.elide_scale_scalar()
            && self.pod_flat_layout(from).is_none()
            && self.pod_flat_layout(to).is_none()
        {
            if let (
                Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, from_sz, from_dag)),
                Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, to_sz, to_dag)),
            ) = (
                self.classify_pod_byte_dag(from),
                self.classify_pod_byte_dag(to),
            ) {
                let bytes = shim_call(
                    ShimHelper::PodByteView,
                    vec![value, jsast::num(from_sz as f64), from_dag],
                );
                return Some(shim_call(
                    ShimHelper::PodUnbyteView,
                    vec![bytes, jsast::num(to_sz as f64), to_dag],
                ));
            }
        }
        // Homogeneous-byte aggregate -> byte pointer (`GenericArray<u8, N> -> *const/mut u8`,
        // `#[repr(C)] struct Bytes { a: u8, b: u8 } -> *const/mut u8`) must precede
        // `reproject_to_field` / `zero_offset_field` so 1-byte and multi-byte homogeneous structs
        // expose a contiguous numeric-offset byte view rather than a single string-keyed field.
        if to_size == 1
            && !table.is_indirect(to)
            && !self.byte_views.elide_scale_scalar()
            && self.pod_flat_layout(from).is_none()
        {
            if let Some(TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            }) = value::kind(table, to)
            {
                if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                    self.classify_pod_byte_dag(from)
                {
                    let mut arguments = vec![value, jsast::num(size as f64), dag];
                    if *signed {
                        arguments.push(Expr::Bool(true));
                    }
                    return Some(shim_call(ShimHelper::PodByteView, arguments));
                }
            }
        }
        if self.opts.is_optimized()
            && allow_temp
            && !table.crosses_transparent_union(from_pointee)
            && self.pod_flat_layout(from).is_none()
            && self.pod_flat_layout(to).is_none()
            && (to_size > 1 || table.is_indirect(to))
        {
            if let Some(keys) = self.offset0_struct_field_chain(from, to) {
                let mode = self.offset0_cast_mode(from, to);
                if mode != Offset0CastMode::None {
                    return Some(self.emit_non_arithmetic_offset0_cast(
                        from, to, from_size, to_size, &keys, mode, value,
                    ));
                }
            }
        }
        if let Some(elem_cast) =
            self.cast_pod_elem_aggregate_ptr(from, to, from_size, to_size, &value, allow_temp)
        {
            return Some(elem_cast);
        }
        if let Some(reprojected) = self.reproject_to_field(from, to, &value, depth) {
            return Some(reprojected);
        }
        if to_size > 1 || table.is_indirect(to) {
            if let Some(key) = self.zero_offset_field(from, to) {
                return Some(shim_call(
                    ShimHelper::Prefix,
                    vec![
                        value,
                        self.field_key_expr(key),
                        jsast::num(from_size as f64),
                    ],
                ));
            }
        }
        if let Some(key) = self.zero_offset_field(to, from) {
            return Some(self.cast_zero_offset_field_ptr(
                from_pointee,
                to_pointee,
                from,
                to,
                from_size,
                to_size,
                key,
                value,
            ));
        }
        // Multi-level offset-0 layout-prefix cast (structs/tuples and nested arrays) for non-byte
        // or indirect targets, keeping `*mut StructWithByteArray -> *mut u8` on `__rt.scale` so
        // allocator/dealloc provenance on heap blocks stays intact.
        if to_size > 1 || table.is_indirect(to) {
            if let Some(projected) = self.cast_offset0_prefix(from, to, &value, depth) {
                return Some(projected);
            }
        }
        if let Some(array_cast) =
            self.cast_pod_struct_to_array_ptr(from, to, from_size, to_size, &value)
        {
            return Some(array_cast);
        }
        if let Some(pod_byte_cast) =
            self.cast_equal_size_pod_byte_struct_ptr(from, to, from_size, to_size, &value)
        {
            return Some(pod_byte_cast);
        }
        // Equal-size POD pointer view when JS indirection shapes differ (e.g. `*const Identifier`
        // -> `*const NonZero<u64>` or `*const Pair` -> `*const u32`).
        if from_size == to_size && from_size > 0 {
            if let Some(read_arrow) =
                super::super::pod_codec::pod_transmute_arrow(self, from, to, true)
            {
                let write_arrow =
                    super::super::pod_codec::pod_transmute_arrow(self, to, from, true)
                        .unwrap_or_else(jsast::null);
                return Some(shim_call(
                    ShimHelper::PodView,
                    vec![value, read_arrow, write_arrow],
                ));
            }
        }
        if to_size == 1 && !table.is_indirect(to) {
            if self.opts.is_optimized() && self.all_scale_casts_flow_only_to_dealloc(from, to) {
                return Some(value);
            }
            if let Some(TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            }) = value::kind(table, to)
            {
                if self.scalar_view_kind(from_pointee).is_some()
                    && self.is_local_scalar_byte_copy_cast_input(&value)
                {
                    return Some(jsast::undefined());
                }
                if !self.byte_views.elide_scale_scalar() {
                    if let Some(kind) = self.scalar_view_kind(from_pointee) {
                        return Some(
                            SlotExpr::from_expr(value)
                                .scale_scalar(from_size, kind, *signed)
                                .into_expr(),
                        );
                    }
                    if self.pod_flat_layout(from).is_none() {
                        if let Some((
                            super::super::pod_codec::PodByteKind::MixedBytePtr
                            | super::super::pod_codec::PodByteKind::PodScalars,
                            size,
                            dag,
                        )) = self.classify_pod_byte_dag(from)
                        {
                            let mut arguments = vec![value, jsast::num(size as f64), dag];
                            if *signed {
                                arguments.push(Expr::Bool(true));
                            }
                            return Some(shim_call(ShimHelper::PodByteView, arguments));
                        }
                    }
                }
            }
            let clone_arg = self.non_scalar_clone_arg(from_pointee);
            let field_map = if !self.byte_views.elide_scale_scalar() {
                self.aggregate_field_layout(from)
                    .map(|fm| self.hoist_ptr_const("$fm", fm))
            } else {
                None
            };
            return Some(
                SlotExpr::from_expr(value)
                    .scale(from_size, clone_arg, field_map)
                    .into_expr(),
            );
        }
        if from_size == 1 && !table.is_indirect(from) {
            return Some(self.cast_byte_ptr_to_aggregate(
                from_pointee,
                from,
                to_pointee,
                to,
                to_size,
                ScaledSlotExpr::from_expr(value),
            ));
        }
        // C-style `#[repr(C)]` flattened struct-prefix narrowing cast: both types are `#[repr(C)]`
        // structs, `to_size <= from_size`, and every non-ZST field of `to` matches a field of
        // `from` at the exact same byte offset, property key, and compatible value representation.
        if to_size <= from_size && is_repr_c_layout_prefix_struct(table, from, to) {
            return Some(value);
        }
        // Container-of / `Arc::from_raw` / `Rc::from_raw` / `Weak::from_raw`: casting a pointer
        // backed off by `byte_sub(offset_of!(To, field))` from `*const Field` to `*mut To`.
        let rev_fields = self.nonzero_offset_fields(to, Some(from));
        if !rev_fields.is_empty() {
            let pairs = self.field_offset_pairs_expr(&rev_fields);
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return Some(shim_call(ShimHelper::UnprojectField, vec![value, pairs]));
        }
        // Distinct-size multi-byte POD re-striding inside `core::slice::align_to` / `align_to_mut`
        // (e.g. `*const U64 -> *const U64U64U32`). Scoped to `core/src/slice/mod.rs` origins so
        // arbitrary user size-changing struct pointer puns (`Pair -> Triple` in `zombie_reachable`)
        // remain compile-time zombies and all byte-view / `as_chunks` guards stay unchanged.
        if from_size > 1
            && to_size > 1
            && from_size != to_size
            && self.is_slice_align_to_origin()
            && self.flat_array_shape(from).is_none()
            && self.flat_array_shape(to).is_none()
        {
            if let (Some((pack_from, unpack_from)), Some((pack_to, unpack_to))) = (
                super::super::pod_codec::pod_pack_unpack_arrows(self, from),
                super::super::pod_codec::pod_pack_unpack_arrows(self, to),
            ) {
                return Some(shim_call(
                    ShimHelper::PodStrideView,
                    vec![
                        value,
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        pack_from,
                        unpack_to,
                        pack_to,
                        unpack_from,
                    ],
                ));
            }
        }
        // Dangling-sentinel / container -> non-zero-offset field cast (the dual of `rev_fields`,
        // e.g. `Weak::as_ptr` casting a dangling `*mut RcInner<T>` / `*mut ArcInner<T>` sentinel
        // to `*const T` after `is_dangling(ptr)`). Passes null/numeric/dangling sentinels through
        // unchanged and fails closed (`__rt.abort_error`) on any live object pointer.
        if !self.nonzero_offset_fields(from, Some(to)).is_empty() {
            let empty_pairs = self.hoist_ptr_const("$fp", jsast::array(Vec::new()));
            return Some(shim_call(
                ShimHelper::UnprojectField,
                vec![value, empty_pairs],
            ));
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards raw and peeled pointee types, sizes, key, and value from cast_initialized_aggregate_ptr"
    )]
    fn cast_zero_offset_field_ptr(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        key: FieldKey,
        value: Expr,
    ) -> Expr {
        let rev_fields = self.nonzero_offset_fields(to, Some(from));
        let build_zero_off_cast = |cx: &mut Self, val: Expr| {
            if from_size == 1 && !cx.table.is_indirect(from) && to_size > 1 {
                let fallback =
                    cx.unscale_byte_ptr_to(from_pointee, to_pointee, to, to_size, jsast::id("$p"));
                shim_call(
                    ShimHelper::PodUnprojectOr,
                    vec![
                        val,
                        cx.field_key_expr(key),
                        jsast::arrow(vec!["$p".to_owned()], fallback),
                    ],
                )
            } else {
                shim_call(
                    ShimHelper::Unproject,
                    vec![
                        val,
                        cx.field_key_expr(key),
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                    ],
                )
            }
        };
        if !rev_fields.is_empty() {
            let inner = build_zero_off_cast(self, jsast::id("$p"));
            let fallback_fn =
                self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], inner));
            let pairs = self.field_offset_pairs_expr(&rev_fields);
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return shim_call(
                ShimHelper::UnprojectFieldOr,
                vec![value, pairs, fallback_fn],
            );
        }
        build_zero_off_cast(self, value)
    }

    /// Whether `value` is the pointer input to a verified `LocalScalarByteCopy` cast (every
    /// `BorrowView`/`RawView` of that local scalar cell flows solely into verified
    /// `copy_nonoverlapping` sites lowered inline by `intrinsics.rs`), so this cast can emit
    /// droppable `undefined` instead of `__rt.scale_scalar`/`__rt.scale`.
    fn is_local_scalar_byte_copy_cast_input(&self, value: &Expr) -> bool {
        let candidate_cell: Option<CellId> = if let Some(slot) =
            parse_slot_literal(value).filter(|slot| matches!(slot.kind, SlotLiteralKind::Plain))
        {
            match (slot.buf, slot.off) {
                (Expr::Ident(cell_name), o) if is_zero_num(o) => self
                    .plan
                    .cell_names
                    .iter()
                    .find_map(|(&cell, name)| (name == cell_name).then_some(cell)),
                _ => None,
            }
        } else if let Expr::Ident(var_name) = value {
            let val_id = self
                .plan
                .names
                .iter()
                .find_map(|(&v, name)| (name == var_name).then_some(v));
            val_id.and_then(|start| {
                let mut cur = start;
                let mut seen = std::collections::BTreeSet::new();
                while seen.insert(cur) {
                    let op = self.def_of(cur)?;
                    match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        } if path.is_empty() => return Some(*cell),
                        _ => return None,
                    }
                }
                None
            })
        } else {
            None
        };
        let Some(cell) = candidate_cell else {
            return false;
        };
        crate::analysis::byte_views::find_local_scalar_byte_copies(self.func, self.interns)
            .iter()
            .any(|copy| copy.cell == cell)
    }

    fn cast_byte_ptr_to_aggregate(
        &mut self,
        from_pointee: TypeId,
        from: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: ScaledSlotExpr,
    ) -> Expr {
        let table = self.table;
        if self.opts.is_optimized()
            && !table.crosses_transparent_union(from_pointee)
            && scalar_int_le_spec(table, to).is_some()
            && matches!(
                value::kind(table, from),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
            && self.all_unscale_scalar_casts_are_intrinsic_access(from, to)
        {
            return jsast::undefined();
        }
        let fresh_non_zeroed_whole_store = self.opts.is_optimized()
            && !table.crosses_transparent_union(from_pointee)
            && self.all_unscale_casts_fresh_non_zeroed_whole_store(from, to);
        let unscaled = self.unscale_byte_ptr_to_inner(
            from_pointee,
            to_pointee,
            to,
            to_size,
            value.clone(),
            fresh_non_zeroed_whole_store,
        );
        if fresh_non_zeroed_whole_store
            || (self.opts.is_optimized() && self.is_definitely_number_expr(value.as_expr()))
        {
            return unscaled.into_expr();
        }
        // Pass `None` so `-O`-folded `(ptr as *const u8).sub(offset) as *mut Container`
        // (where the intermediate `*const Field` cast was folded away) still recovers the
        // enclosing container when `_extract_field_back` matches a live field-offset pointer.
        let rev_fields = self.nonzero_offset_fields(to, None);
        if !rev_fields.is_empty() {
            let fallback =
                self.unscale_byte_ptr_to(from_pointee, to_pointee, to, to_size, jsast::id("$p"));
            let fallback_fn =
                self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
            let pairs = self.field_offset_pairs_expr(&rev_fields);
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return shim_call(
                ShimHelper::UnprojectFieldOr,
                vec![value.into_expr(), pairs, fallback_fn],
            );
        }
        unscaled.into_expr()
    }

    /// Compact `[offset, key, field_size, tag?, field_ty_fp?]` field-layout metadata for tagged
    /// enums, structs, and tuples so `(p as *const Agg).byte_add(offset_of!(...)).cast::<Field>()`
    /// (e.g. `Option::as_slice` / `Option::as_mut_slice`) resolves to an aliasing field slot
    /// instead of failing with a byte-view width mismatch.
    fn aggregate_field_layout(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let peeled = table.peeled(ty);
        if self.pod_flat_layout(peeled).is_some() {
            return None;
        }
        let desc = table.get(peeled)?;
        if desc.candidate().is_special_repr() {
            return None;
        }
        let parent_size = size_of(table, peeled).unwrap_or(0);
        // Link-time `NullNiche`/`SentinelNiche` enums (e.g. `Option<i32>`, `Option<u8>`,
        // `Option<String>` under `release-speed`) store their single non-ZST payload directly in
        // `buf[elemIdx]` without a wrapper object; record `key = null` so `_resolve_fm` returns
        // `{ $b: buf, $o: elemIdx }` directly.
        if let Some((_, some_variant, _)) =
            table.enum_repr(peeled).and_then(EnumRepr::niche_variants)
        {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(variant) = variants.get(some_variant as usize) {
                    let non_zst: Vec<_> = variant
                        .fields
                        .iter()
                        .filter(|f| !table.is_zst(f.ty))
                        .collect();
                    if let [field] = non_zst.as_slice() {
                        if let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) {
                            let mut row = vec![
                                jsast::num(field.offset as f64),
                                jsast::null(),
                                jsast::num(fsize as f64),
                            ];
                            if fsize == parent_size {
                                row.push(jsast::null());
                                row.push(jsast::num(type_fp(table, field.ty) as f64));
                            }
                            return Some(jsast::array(vec![jsast::array(row)]));
                        }
                    }
                }
            }
        }
        if !table.is_indirect(peeled) {
            return None;
        }
        let mut entries: Vec<Expr> = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
            {
                for (vi, variant) in variants.iter().enumerate() {
                    let Some(tag_lit) = value::variant_tag(table, self.interns, peeled, vi as u32)
                    else {
                        continue;
                    };
                    for field in &variant.fields {
                        if table.is_zst(field.ty) {
                            continue;
                        }
                        let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                            continue;
                        };
                        let key_expr = self.field_key_expr(field.key);
                        let mut row = vec![
                            jsast::num(field.offset as f64),
                            key_expr,
                            jsast::num(fsize as f64),
                            tag_lit.clone(),
                        ];
                        if fsize == parent_size {
                            row.push(jsast::num(type_fp(table, field.ty) as f64));
                        }
                        entries.push(jsast::array(row));
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key),
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            TypeKind::Tuple(_) => {
                for field in &desc.js.fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key),
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            _ => return None,
        }
        (!entries.is_empty() && entries.len() <= 32).then(|| jsast::array(entries))
    }

    /// Recursively descends through offset-0 non-ZST struct/tuple fields and arrays from `from`
    /// until reaching `to`, preserving `__rt.prefix` / `project_field` / `__rt.unwindow` aliasing.
    fn cast_offset0_prefix(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let to = table.peeled(to);
        let mut current = table.peeled(from);
        let mut pointer = value.clone();
        let mut steps = 0u32;
        for _ in depth..CAST_DEPTH {
            if let Some((element, length)) = self.flat_array_shape(current) {
                let elem = table.peeled(element);
                if table.is_zst(elem) {
                    return None;
                }
                pointer = self
                    .lower_unwindow_cx(WindowSlotExpr::from_expr(pointer), length)
                    .into_expr();
                current = elem;
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let cur_size = size_of(table, current)?;
            if let Some((sole_ty, sole_key)) = self.sole_field(current) {
                pointer = self.project_field(pointer, sole_key);
                current = table.peeled(sole_ty);
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let desc = table.get(current)?;
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields,
                TypeKind::Tuple(_) => &desc.js.fields,
                _ => return None,
            };
            let first = fields
                .iter()
                .find(|f| f.offset == 0 && !table.is_zst(f.ty))?;
            pointer = shim_call(
                ShimHelper::Prefix,
                vec![
                    pointer,
                    self.field_key_expr(first.key),
                    jsast::num(cur_size as f64),
                ],
            );
            current = table.peeled(first.ty);
            steps += 1;
            if current == to {
                return Some(pointer);
            }
        }
        let _ = steps;
        None
    }

    /// Offset-0 strict-prefix field chain `[outer_size, key0, size0, ...]` for an indirect
    /// struct/tuple erased to `*const/mut ()`, so `thin` can recover a smaller offset-0 field
    /// (e.g. `Bytes::from_owner` casting `*mut Owned<T>` -> `*mut ()` -> `*mut AtomicUsize`)
    /// without altering the erased object's identity for full-struct recovery.
    pub(super) fn offset0_strict_prefix_chain(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let outer = table.peeled(ty);
        let outer_size = size_of(table, outer)?;
        let mut current = outer;
        let mut items = vec![jsast::num(outer_size as f64)];
        let mut prefix_types = Vec::new();
        for _ in 0..CAST_DEPTH {
            if self.pod_flat_layout(current).is_some() {
                break;
            }
            let desc = table.get(current)?;
            if desc.candidate().is_special_repr() {
                break;
            }
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields,
                TypeKind::Tuple(_) => &desc.js.fields,
                _ => break,
            };
            let first = fields.iter().find(|f| {
                f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent)
            })?;
            let fty = table.peeled(first.ty);
            let fsize = size_of(table, fty)?;
            if fsize == 0 || fsize >= outer_size {
                break;
            }
            prefix_types.push(fty);
            items.push(self.field_key_expr(first.key));
            items.push(jsast::num(fsize as f64));
            if !table.is_indirect(fty) {
                break;
            }
            current = fty;
        }
        if items.len() <= 1 {
            return None;
        }
        if let Some(targets) = self.erased_cast_targets() {
            let needed = prefix_types.iter().any(|&fty| {
                targets.contains(&fty)
                    || table.is_zst(fty)
                    || matches!(
                        value::kind(table, fty),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Opaque,
                                ..
                            } | TypeKind::Foreign(_)
                        )
                    )
            });
            if !needed {
                return None;
            }
        }
        Some(jsast::array(items))
    }

    /// The reshape of a heap block into a header plus an unsized tail (`ptr.rs::reshape_to_tail`).
    #[expect(
        clippy::too_many_lines,
        reason = "reshaping heap blocks into unsized tails handles byte-str, typed-heap, and split-region cases together"
    )]
    pub(super) fn reshape_to_tail(&mut self, from: TypeId, to: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let leaf_unsized_tail = |ty: TypeId| -> Option<TypeId> {
            let mut cur = table.peeled(ty);
            let mut found = None;
            for _ in 0..16 {
                if let Some(t) = table.unsized_tail(cur) {
                    found = Some(t.ty);
                    cur = table.peeled(t.ty);
                } else {
                    break;
                }
            }
            found
        };
        let Some(tail_ty) = leaf_unsized_tail(to) else {
            return Err(decline(OpClass::Cast, "reshape to a struct without a tail"));
        };
        let from_leaf = leaf_unsized_tail(from);
        let tail_kind = value::kind(table, tail_ty);
        if matches!(tail_kind, Some(TypeKind::Dynamic { .. })) {
            if matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. }))
                || from_leaf.is_some_and(|ft| {
                    matches!(value::kind(table, ft), Some(TypeKind::Dynamic { .. }))
                })
            {
                return Ok(value);
            }
            return Ok(self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 vtable metadata of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        let element_size = match tail_kind {
            Some(TypeKind::Slice(element)) => match size_of(table, *element) {
                Some(size) => size,
                None => {
                    return Ok(self.zombie(format!(
                        "the elements of `{}` have no size here",
                        self.type_display(tail_ty),
                    )));
                }
            },
            Some(TypeKind::Str) => 1,
            _ => {
                return Ok(self.zombie(format!(
                    "a struct with a `{}` tail is not supported by mires; only a slice, \
                     `str`, or `dyn` tail is supported",
                    self.type_display(tail_ty),
                )));
            }
        };
        // Casting between two unsized-tail structs whose leaf tails both carry length metadata
        // (`RcInner<[u8]> -> RcInner<str>`, `RefCell<[isize]> -> RcInner<RefCell<[isize]>>`,
        // `Pair<bool, [u8]> -> Pair<bool, str>`) preserves `{ $p, $m: len }`.
        if let Some(ft) = from_leaf {
            if matches!(
                value::kind(table, ft),
                Some(TypeKind::Slice(_) | TypeKind::Str)
            ) {
                return Ok(value);
            }
        }
        if !matches!(
            value::kind(table, from),
            Some(TypeKind::Slice(_) | TypeKind::Str)
        ) {
            return Ok(self.zombie(format!(
                "mires cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 length of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        // Fresh unwritten heap allocations (e.g. `Rc::allocate_for_slice`) and already-reshaped
        // `RcInner` blocks (`Rc::from_raw`) go through `__rt.retype_rc`. Source pointers cast only
        // for `PtrMetadata` (such as `ptr as *const RcInner<T>` inside `Rc::allocate_for_ptr_in`,
        // where `ptr` may be a string literal, stack slice, or already-written `Vec` buffer) keep
        // their metadata in `{ $p, $m }` without attempting an invalid reshape.
        let p_id = jsast::id("$p");
        let raw_id = jsast::id("$raw");
        let b_id = jsast::id("$b");
        let blk_id = jsast::id("$blk");
        let a_id = jsast::id("$a");
        let rt_id = jsast::id("__rt");
        let str_len_expr = jsast::member(p_id.clone(), "length");
        let header_size = table.get(to).and_then(|d| d.layout.size()).unwrap_or(0);
        // A ZST slice `*mut [()]` carries the underlying allocation pointer in `$p.$b`
        // (`{ $b: data, $o: 0, $l: len }`), so unwrap one nested `{ $b, $o }` slot layer before
        // checking `_heap_block` and passing the pointer to `__rt.retype_rc`.
        let unwrap_raw = jsast::cond(
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    p_id.clone(),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        ptr::slot_buf(p_id.clone()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(jsast::UnOp::TypeOf, ptr::slot_buf(p_id.clone())),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        ptr::slot_buf(ptr::slot_buf(p_id.clone())),
                        jsast::undefined(),
                    ),
                ),
            ),
            ptr::slot_buf(p_id.clone()),
            p_id.clone(),
        );
        let unwrap_buf = jsast::cond(
            jsast::binary(
                BinOp::And,
                ptr::slot_buf(raw_id.clone()),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(rt_id.clone(), "_bv"),
                    jsast::null(),
                ),
            ),
            jsast::method_call(
                jsast::member(rt_id, "_bv"),
                "unwrap_buf",
                vec![ptr::slot_buf(raw_id.clone())],
            ),
            ptr::slot_buf(raw_id.clone()),
        );
        let extract_buf = jsast::cond(
            jsast::binary(
                BinOp::And,
                raw_id.clone(),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, raw_id.clone()),
                    jsast::string("object"),
                ),
            ),
            unwrap_buf,
            jsast::null(),
        );
        let lookup_blk = jsast::cond(
            jsast::binary(BinOp::Ne, b_id.clone(), jsast::null()),
            shim_call(ShimHelper::HeapBlock, vec![b_id.clone()]),
            jsast::undefined(),
        );
        let active_expr = jsast::cond(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(blk_id.clone(), "typed"),
                jsast::undefined(),
            ),
            jsast::member(blk_id.clone(), "typed"),
            b_id,
        );
        let is_unwritten = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    ptr::slot_off(raw_id.clone()),
                    jsast::num(0),
                ),
                jsast::binary(
                    BinOp::Ge,
                    jsast::member(blk_id.clone(), "bytes"),
                    jsast::num(header_size as f64),
                ),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::And,
                        jsast::member(blk_id.clone(), "zeroed"),
                        jsast::member(blk_id.clone(), "fresh"),
                    ),
                    jsast::member(blk_id.clone(), "zfill"),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::method_call(jsast::id("Array"), "isArray", vec![a_id.clone()]),
                    jsast::method_call(
                        a_id,
                        "every",
                        vec![jsast::arrow(
                            vec!["$e".to_owned()],
                            jsast::binary(BinOp::StrictEq, jsast::id("$e"), jsast::undefined()),
                        )],
                    ),
                ),
            ),
        );
        let can_reshape = jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(blk_id.clone(), "hdr"),
                jsast::undefined(),
            ),
            is_unwritten,
        );
        let unscale_raw = {
            let is_scaled_aligned = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    raw_id.clone(),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, raw_id.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(raw_id.clone(), ptr::SCALE),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(jsast::UnOp::TypeOf, ptr::slot_off(raw_id.clone())),
                            jsast::string("number"),
                        ),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::binary(
                                BinOp::Rem,
                                ptr::slot_off(raw_id.clone()),
                                jsast::member(raw_id.clone(), ptr::SCALE),
                            ),
                            jsast::num(0),
                        ),
                    ),
                ),
            );
            jsast::cond(
                is_scaled_aligned,
                ptr::slot(
                    ptr::slot_buf(raw_id.clone()),
                    jsast::binary(
                        BinOp::Div,
                        ptr::slot_off(raw_id.clone()),
                        jsast::member(raw_id.clone(), ptr::SCALE),
                    ),
                ),
                raw_id.clone(),
            )
        };
        let stmts = vec![
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                    jsast::string("string"),
                ),
                vec![jsast::ret(ptr::fat_dyn(p_id.clone(), str_len_expr))],
            ),
            jsast::const_("$raw", unwrap_raw),
            jsast::const_("$b", extract_buf),
            jsast::const_("$blk", lookup_blk),
            jsast::if_(
                jsast::binary(BinOp::StrictNe, blk_id, jsast::undefined()),
                vec![
                    jsast::const_("$a", active_expr),
                    jsast::if_(
                        can_reshape,
                        vec![jsast::ret(shim_call(
                            ShimHelper::RetypeRc,
                            vec![
                                raw_id,
                                self.header_factory(to),
                                jsast::num(element_size as f64),
                                ptr::slot_len(p_id.clone()),
                            ],
                        ))],
                    ),
                ],
            ),
            jsast::ret(ptr::fat_dyn(unscale_raw, ptr::slot_len(p_id))),
        ];
        Ok(jsast::call(
            jsast::arrow_block(vec!["$p".to_owned()], stmts),
            vec![value],
        ))
    }

    /// The reprojection row of the cast matrix (`ptr.rs::reproject_to_field`).
    pub(super) fn reproject_to_field(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let mut chain = Vec::new();
        let mut current = from;
        for _ in depth..CAST_DEPTH {
            let (field_ty, key) = self.sole_field(current)?;
            chain.push(key);
            current = table.peeled(field_ty);
            if current != to {
                continue;
            }
            let mut pointer = value.clone();
            for key in chain {
                pointer = self.project_field(pointer, key);
            }
            return Some(pointer);
        }
        None
    }

    /// The non-zero-sized zero-offset field of a larger `aggregate` whose peeled type is `target`.
    /// A same-size one-field newtype is not a prefix: its standalone allocation has no containing
    /// pointer for `unproject` to recover.
    pub(super) fn zero_offset_field(&self, aggregate: TypeId, target: TypeId) -> Option<FieldKey> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = table.peeled(target);
        if self.pod_flat_layout(aggregate).is_some() {
            return None;
        }
        let descriptor = table.get(aggregate)?;
        if descriptor.layout.size()? <= table.get(target)?.layout.size()? {
            return None;
        }
        match descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
            | TypeKind::Tuple(_) => descriptor
                .js
                .fields
                .iter()
                .find(|field| {
                    field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == target
                })
                .map(|field| field.key),
            _ => None,
        }
    }

    /// All non-zero-sized fields of `aggregate` at non-zero byte offsets (`field.offset > 0`)
    /// matching `target` (when `Some`), used for container-of / `Arc::from_raw` / `Rc::from_raw`.
    pub(super) fn nonzero_offset_fields(
        &self,
        aggregate: TypeId,
        target: Option<TypeId>,
    ) -> Vec<(FieldKey, u64)> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = target.map(|t| table.peeled(t));
        if self.pod_flat_layout(aggregate).is_some() {
            return Vec::new();
        }
        let Some(descriptor) = table.get(aggregate) else {
            return Vec::new();
        };
        if let Some(target_ty) = target {
            if descriptor
                .layout
                .size()
                .zip(table.get(target_ty).and_then(|d| d.layout.size()))
                .is_none_or(|(agg_sz, tgt_sz)| agg_sz <= tgt_sz)
            {
                return Vec::new();
            }
        }
        let fields: &[mires_object::jir::types::FieldDescriptor] = match &descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields.as_slice(),
            TypeKind::Tuple(_) => descriptor.js.fields.as_slice(),
            _ => return Vec::new(),
        };
        fields
            .iter()
            .filter(|field| {
                field.offset > 0
                    && !table.is_zst(field.ty)
                    && !matches!(field.key, FieldKey::Transparent)
                    && target.is_none_or(|tgt| table.peeled(field.ty) == tgt)
            })
            .map(|field| (field.key, field.offset))
            .collect()
    }

    pub(super) fn field_offset_pairs_expr(&self, pairs: &[(FieldKey, u64)]) -> Expr {
        let mut items = Vec::with_capacity(pairs.len() * 2);
        for &(key, offset) in pairs {
            items.push(self.field_key_expr(key));
            items.push(jsast::num(offset as f64));
        }
        jsast::array(items)
    }

    pub(super) fn project_field(&self, pointer: Expr, key: FieldKey) -> Expr {
        match key {
            FieldKey::Name(name) => ptr::slot(
                ptr::slot_element(pointer),
                jsast::string(self.interns.str(name).unwrap_or("")),
            ),
            FieldKey::Index(index) => {
                ptr::slot(ptr::slot_element(pointer), jsast::num(index as f64))
            }
            FieldKey::Transparent => pointer,
        }
    }

    pub(super) fn field_key_expr(&self, key: FieldKey) -> Expr {
        match key {
            FieldKey::Name(name) => jsast::string(self.interns.str(name).unwrap_or("")),
            FieldKey::Index(index) => jsast::num(index as f64),
            FieldKey::Transparent => jsast::undefined(),
        }
    }

    /// Like [`Self::sole_field`], also returning the total field count (arity) of the wrapper
    /// aggregate so indexed containers (tuples, 1-element arrays, closures) preserve their exact
    /// length and slot position when rebuilt.
    pub fn sole_field_with_arity(&self, ty: TypeId) -> Option<(TypeId, FieldKey, usize)> {
        let table = self.table;
        let peeled = table.peeled(ty);
        if self.pod_flat_layout(peeled).is_some() {
            return None;
        }
        let descriptor = table.get(peeled)?;
        let (fields, arity): (&[mires_object::jir::types::FieldDescriptor], usize) =
            match &descriptor.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => (fields.as_slice(), fields.len()),
                TypeKind::Tuple(elems) => (
                    &descriptor.js.fields,
                    elems.len().max(descriptor.js.fields.len()),
                ),
                TypeKind::Closure { upvars, .. } => (
                    &descriptor.js.fields,
                    upvars.len().max(descriptor.js.fields.len()),
                ),
                TypeKind::Array { element, length: 1 }
                    if !table.is_zst(*element) && !table.is_indirect(table.peeled(*element)) =>
                {
                    return Some((*element, FieldKey::Index(0), 1));
                }
                _ => return None,
            };
        let mut live = fields.iter().filter(|field| !table.is_zst(field.ty));
        let field = live.next()?;
        if live.next().is_some() {
            return None;
        }
        Some((field.ty, field.key, arity))
    }

    /// The one non-zero-sized field of an aggregate with exactly one, with its key
    /// (`intrinsics.rs::sole_field`).
    pub fn sole_field(&self, ty: TypeId) -> Option<(TypeId, FieldKey)> {
        self.sole_field_with_arity(ty).map(|(ty, key, _)| (ty, key))
    }
}

/// Whether `enum_ty` is a `NullNiche` / `SentinelNiche` enum whose `some_variant` holds a single
/// non-ZST payload field whose peeled type equals `payload_ty` at offset 0.
fn is_niche_payload_pair(table: &TypeTable, enum_ty: TypeId, payload_ty: TypeId) -> bool {
    let peeled_enum = table.peeled(enum_ty);
    let Some(repr) = table.enum_repr(peeled_enum) else {
        return false;
    };
    let Some((_, some_variant, some_field)) = repr.niche_variants() else {
        return false;
    };
    let Some(variant) = table.variants(peeled_enum).get(some_variant as usize) else {
        return false;
    };
    let Some(field) = variant.fields.get(some_field as usize) else {
        return false;
    };
    field.offset == 0 && table.peeled(field.ty) == table.peeled(payload_ty)
}

/// Type-erased trailing-payload generic struct pair (`S<()>` <-> `S<T>`, such as
/// `anyhow::error::ErrorImpl<()>` <-> `anyhow::error::ErrorImpl<E>`): both indirect structs share
/// the same short name, field count >= 2, identical prefix `(key, offset, peeled ty)`, and the
/// same trailing field key where one side is a ZST placeholder and the other holds the concrete
/// payload. In JS's property-keyed object model both views alias the same object directly.
fn is_erased_tail_struct_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if from == to
        || !table.is_indirect(from)
        || !table.is_indirect(to)
        || pod_flat.is_some_and(|p| p.contains(table, from) || p.contains(table, to))
    {
        return false;
    }
    let (Some(fd), Some(td)) = (table.get(from), table.get(to)) else {
        return false;
    };
    if fd.candidate().is_special_repr() || td.candidate().is_special_repr() {
        return false;
    }
    let (
        TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    name: from_name,
                    fields: from_fields,
                },
            ..
        },
        TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    name: to_name,
                    fields: to_fields,
                },
            ..
        },
    ) = (&fd.kind, &td.kind)
    else {
        return false;
    };
    if from_fields.len() != to_fields.len()
        || from_fields.len() < 2
        || interns.str(*from_name) != interns.str(*to_name)
    {
        return false;
    }
    let (Some((from_last, from_prefix)), Some((to_last, to_prefix))) =
        (from_fields.split_last(), to_fields.split_last())
    else {
        return false;
    };
    if from_last.key != to_last.key || table.is_zst(from_last.ty) == table.is_zst(to_last.ty) {
        return false;
    }
    from_prefix.iter().zip(to_prefix.iter()).all(|(a, b)| {
        a.key == b.key && a.offset == b.offset && table.peeled(a.ty) == table.peeled(b.ty)
    })
}

/// Walks a chain of 1-field `#[repr(Rust/C)]` structs (e.g. `UnsafeCell<usize>`,
/// `AtomicUsize`, `AtomicPtr<T>`, `Cell<usize>`) from `from` down to `to` where every step
/// has a single non-ZST named field at offset 0 of matching byte size.
pub(super) fn single_field_struct_chain_for(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> Option<Vec<String>> {
    let to = table.peeled(to);
    let target_size = size_of(table, to)?;
    if target_size == 0 {
        return None;
    }
    let mut current = table.peeled(from);
    if current == to {
        return None;
    }
    let mut keys = Vec::new();
    for _ in 0..4 {
        let desc = table.get(current)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || !table.is_indirect(current)
            || desc.candidate().is_special_repr()
            || desc.layout.size() != Some(target_size)
        {
            return None;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let mut live = fields.iter().filter(|f| !table.is_zst(f.ty));
        let field = live.next()?;
        if live.next().is_some() || field.offset != 0 {
            return None;
        }
        let FieldKey::Name(name_id) = field.key else {
            return None;
        };
        let key = interns.str(name_id)?;
        if key == "__proto__" {
            return None;
        }
        keys.push(key.to_owned());
        current = table.peeled(field.ty);
        if current == to {
            return Some(keys);
        }
    }
    None
}

pub(super) fn fold_single_field_pod_elem_view_with(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    from: TypeId,
    to: TypeId,
    value: &Expr,
    dag: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Expr> {
    let keys = single_field_struct_chain_for(table, interns, from, to)?;
    let is_obj_expr = |e: &Expr| {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, e.clone()),
                jsast::string("object"),
            ),
        )
    };
    let build_chain_cond_and_result = |alloc_t: &mut dyn FnMut() -> String,
                                       mut cond: Expr,
                                       first_read: Expr,
                                       initial_pr: Expr|
     -> (Expr, Expr) {
        let t0_name = alloc_t();
        let t0 = jsast::id(t0_name.clone());
        let step0 = jsast::seq(vec![
            jsast::assign(jsast::AssignTarget::ident(t0_name), first_read),
            is_obj_expr(&t0),
        ]);
        cond = jsast::binary(BinOp::And, cond, step0);
        let mut cur = t0;
        let mut prev_pr = initial_pr;
        for key in &keys[..keys.len() - 1] {
            prev_pr = jsast::object_of(vec![
                (BUF, cur.clone()),
                (OFF, jsast::string(key.as_str())),
                (PtrProp::Provenance.as_str(), prev_pr),
            ]);
            let next_name = alloc_t();
            let next_id = jsast::id(next_name.clone());
            let read = prop_access(cur, key);
            let step = jsast::seq(vec![
                jsast::assign(jsast::AssignTarget::ident(next_name), read),
                is_obj_expr(&next_id),
            ]);
            cond = jsast::binary(BinOp::And, cond, step);
            cur = next_id;
        }
        let last_key = keys.last().expect("non-empty chain");
        let result = jsast::object_of(vec![
            (BUF, cur),
            (OFF, jsast::string(last_key.as_str())),
            (PtrProp::Provenance.as_str(), prev_pr),
        ]);
        (cond, result)
    };

    // Shape A: syntactic field slot `{ $b: base, $o: "field"[, $f: 1] }`.
    let (mut prefix, tail) = peel_seq(value.clone());
    if let Some(slot) = parse_slot_literal(&tail) {
        let has_f = match slot.kind {
            SlotLiteralKind::Plain => Some(false),
            SlotLiteralKind::OwnedField { flag } if is_one_num(flag) => Some(true),
            _ => None,
        };
        if let (Some(has_f), Expr::Str(field)) = (has_f, slot.off) {
            if !is_non_object_literal(slot.buf) {
                let base = slot.buf.clone();
                let field = field.clone();
                let base_ref = if matches!(&base, Expr::Ident(_)) {
                    base
                } else {
                    let tb_name = alloc_temp();
                    prefix.push(jsast::assign(
                        jsast::AssignTarget::ident(tb_name.clone()),
                        base,
                    ));
                    jsast::id(tb_name)
                };
                let slot = if has_f {
                    ptr::owned_field_slot(base_ref.clone(), jsast::string(field.as_str()))
                } else {
                    ptr::slot(base_ref.clone(), jsast::string(field.as_str()))
                };
                let first_read = prop_access(base_ref.clone(), &field);
                let (cond, fast) = build_chain_cond_and_result(
                    alloc_temp,
                    is_obj_expr(&base_ref),
                    first_read,
                    slot.clone(),
                );
                let fallback = shim_call(
                    ShimHelper::PodElemView,
                    vec![slot, jsast::num(1.0), dag.clone()],
                );
                return Some(sequenced_vec(prefix, jsast::cond(cond, fast, fallback)));
            }
        }
    }

    // Shape C: local/parameter pointer `p` — check `typeof p.$o === "string"` (skipping
    // numeric-offset array/view paths cleanly without touching any private WeakMap tables).
    if prefix.is_empty() && matches!(&tail, Expr::Ident(_)) {
        let p = tail;
        let base_guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        is_obj_expr(&p),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(p.clone(), ptr::SCALE),
                            jsast::undefined(),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p.clone(), ptr::WINDOW),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                    jsast::string("string"),
                ),
            ),
            is_obj_expr(&ptr::slot_buf(p.clone())),
        );
        let first_read = jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p.clone()));
        let (cond, fast) =
            build_chain_cond_and_result(alloc_temp, base_guard, first_read, p.clone());
        let fallback = shim_call(
            ShimHelper::PodElemView,
            vec![p, jsast::num(1.0), dag.clone()],
        );
        return Some(jsast::cond(cond, fast, fallback));
    }

    None
}

/// Whether `from` and `to` are two distinct equal-size indirect structs/tuples whose JS object or
/// tuple field shapes differ (e.g. `Repr(*const (), [u8; 3], LastByte)` vs
/// `HeapBuffer { ptr, len }`), so an identity pointer cast would read/write wrong keys.
pub(crate) fn has_distinct_indirect_field_shape(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    has_distinct_indirect_field_shape_at(table, interns, pod_flat, from, to, 0)
}

fn has_distinct_indirect_field_shape_at(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
    depth: usize,
) -> bool {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if from == to || depth > 8 {
        return false;
    }
    if !table.is_indirect(from) || !table.is_indirect(to) {
        return false;
    }
    if pod_flat.is_some_and(|pf| pf.contains(table, from) || pf.contains(table, to)) {
        return false;
    }
    let (Some(fd), Some(td)) = (table.get(from), table.get(to)) else {
        return false;
    };
    if fd.candidate().is_special_repr() || td.candidate().is_special_repr() {
        return false;
    }
    struct FieldShape {
        offset: u64,
        key: String,
        ty: TypeId,
        size: u64,
    }
    let collect =
        |desc: &mires_object::jir::types::TypeDescriptor| -> Option<(bool, Vec<FieldShape>)> {
            let (is_tuple, fields) = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => (false, fields.as_slice()),
                TypeKind::Tuple(_) => (true, desc.js.fields.as_slice()),
                _ => return None,
            };
            let mut live = Vec::new();
            for f in fields {
                if table.is_zst(f.ty) {
                    continue;
                }
                let key = value::key_name(interns, f.key)?;
                let size = size_of(table, f.ty)?;
                live.push(FieldShape {
                    offset: f.offset,
                    key,
                    ty: table.peeled(f.ty),
                    size,
                });
            }
            live.sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.key.cmp(&b.key)));
            Some((is_tuple, live))
        };
    let (Some((f_tuple, f_live)), Some((t_tuple, t_live))) = (collect(fd), collect(td)) else {
        return false;
    };
    if f_tuple != t_tuple || f_live.len() != t_live.len() {
        return true;
    }
    for (a, b) in f_live.iter().zip(t_live.iter()) {
        if a.offset != b.offset
            || a.key != b.key
            || a.size != b.size
            || table.is_indirect(a.ty) != table.is_indirect(b.ty)
        {
            return true;
        }
        if has_distinct_indirect_field_shape_at(table, interns, pod_flat, a.ty, b.ty, depth + 1) {
            return true;
        }
    }
    false
}

/// Whether `from` and `to` are two distinct homogeneous-element aggregates over the same leaf type
/// whose JS field shapes differ even though their Rust byte sizes match.
pub(super) fn is_distinct_homogeneous_elems_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    if from == to || pod_flat.is_some_and(|pf| pf.contains(table, from) || pf.contains(table, to)) {
        return false;
    }
    if super::super::pod_codec::classify_common_pod_elem_dags(table, interns, from, to).is_some() {
        return true;
    }
    let Some((leaf_ty, _, _)) = super::super::pod_codec::classify_pod_elem_dag_auto_with_pod_flat(
        table, interns, from, pod_flat,
    ) else {
        return false;
    };
    super::super::pod_codec::classify_pod_elem_dag_with_pod_flat(
        table, interns, to, leaf_ty, true, pod_flat,
    )
    .is_some()
}

/// Whether `from` and `to` are two distinct homogeneous-byte aggregates (e.g.
/// `GenericArray<u8, U64>` vs `GenericArray<GenericArray<u8, U64>, U1>`) whose JS field shapes
/// differ even though their Rust byte sizes match.
pub(super) fn is_distinct_homogeneous_bytes_pair(
    table: &TypeTable,
    interns: &mires_object::jir::Interns,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    from != to
        && !pod_flat.is_some_and(|pf| pf.contains(table, from) || pf.contains(table, to))
        && matches!(
            super::super::pod_codec::classify_pod_byte_dag_with_pod_flat(
                table, interns, from, pod_flat
            ),
            Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
        && matches!(
            super::super::pod_codec::classify_pod_byte_dag_with_pod_flat(
                table, interns, to, pod_flat
            ),
            Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
}

/// Whether `from` and `to` are both `#[repr(C)]` structs where every non-ZST field of `to`
/// matches a field of `from` at the exact same byte offset, identical JS property key, and
/// compatible value representation (C-style flattened struct-prefix inheritance).
fn is_repr_c_layout_prefix_struct(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    use mires_object::jir::types::NominalAbi;

    let (Some(from_desc), Some(to_desc)) = (table.get(from), table.get(to)) else {
        return false;
    };
    if from_desc.abi() != NominalAbi::C || to_desc.abi() != NominalAbi::C {
        return false;
    }
    let (
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: from_f, .. },
            ..
        },
        TypeKind::Adt {
            kind: AdtKind::Struct { fields: to_f, .. },
            ..
        },
    ) = (&from_desc.kind, &to_desc.kind)
    else {
        return false;
    };
    let mut matched = 0usize;
    for tf in to_f {
        if table.is_zst(tf.ty) {
            continue;
        }
        let tf_peeled = table.peeled(tf.ty);
        let found = from_f.iter().any(|ff| {
            if table.is_zst(ff.ty) || ff.offset != tf.offset || ff.key != tf.key {
                return false;
            }
            let ff_peeled = table.peeled(ff.ty);
            if ff_peeled == tf_peeled {
                return true;
            }
            match (
                table.get(ff_peeled).map(|d| &d.kind),
                table.get(tf_peeled).map(|d| &d.kind),
            ) {
                (Some(TypeKind::RawPointer { .. }), Some(TypeKind::RawPointer { .. })) => true,
                (
                    Some(TypeKind::Integer {
                        signed: s1,
                        width: w1,
                    }),
                    Some(TypeKind::Integer {
                        signed: s2,
                        width: w2,
                    }),
                ) => s1 == s2 && w1 == w2,
                _ => false,
            }
        });
        if !found {
            return false;
        }
        matched += 1;
    }
    matched > 0
}
