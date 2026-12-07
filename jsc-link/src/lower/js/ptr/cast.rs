//! Core pointer cast matrix: ZST erasure, slice/array/scalar pointer casts, byte-pointer
//! unscaling, and identity-free `raw_array_to_ref` lowering.

use std::collections::BTreeSet;

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{Func, OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, OFF, PTR};
use rcgjs_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable,
};

use super::super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::super::{shim_call, JsCx, Res};
use super::cast_aggregate::{
    is_distinct_homogeneous_bytes_pair, is_distinct_homogeneous_elems_pair,
};
use super::offset::extract_window_slot;
use super::read_write::is_typed_array_of;
use super::{
    offset_plus, sequenced, sequenced_vec, unwrap_offset_cond, unwrap_rt_box, FatSliceExpr,
    RawPtrExpr, ScaledSlotExpr, SlotExpr, WindowSlotExpr,
};

/// The depth at which a cast stops peeling and reports (`ptr.rs::CAST_DEPTH`).
pub(super) const CAST_DEPTH: u32 = 16;

/// Collects peeled non-ZST target pointee types of all ZST-to-non-ZST pointer casts across
/// `funcs` (`*const/mut () -> *const/mut T` via `Cast`, single-arg `Intrinsic` transmute,
/// `aggregate_raw_ptr`, or `RawPointer` `Aggregate`).
///
/// Passed into `LowerEnv::erased_cast_targets` so `__rt.note_prefix` is emitted only when at least
/// one strict offset-0 prefix field type of the erased aggregate is recovered somewhere in the
/// program.
pub(crate) fn compute_erased_cast_targets<'a>(
    table: &TypeTable,
    funcs: impl Iterator<Item = &'a Func>,
) -> BTreeSet<TypeId> {
    let mut targets = BTreeSet::new();
    let mut record = |from_ty: TypeId, to_ty: TypeId| {
        let (Some(from_pt), Some(to_pt)) = (
            value::pointee_of(table, from_ty),
            value::pointee_of(table, to_ty),
        ) else {
            return;
        };
        if !table.is_zst(from_pt) || table.is_zst(to_pt) {
            return;
        }
        let peeled_to = table.peeled(to_pt);
        targets.insert(peeled_to);
        if let Some(TypeKind::Slice(elem)) = value::kind(table, peeled_to) {
            let peeled_elem = table.peeled(*elem);
            if !table.is_zst(peeled_elem) {
                targets.insert(peeled_elem);
            }
        }
    };
    for func in funcs {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Cast { from, to, .. } => record(*from, *to),
                    OpKind::Intrinsic { args, .. } => {
                        if let (Some(&first_arg), Some(res)) = (args.first(), op.result) {
                            if let (Some(from_ty), Some(to_ty)) = (func.ty(first_arg), func.ty(res))
                            {
                                record(from_ty, to_ty);
                            }
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. }
                        if matches!(
                            value::kind(table, table.peeled(*ty)),
                            Some(TypeKind::RawPointer { .. })
                        ) =>
                    {
                        if let Some(&first) = fields.first() {
                            if let Some(from_ty) = func.ty(first) {
                                record(from_ty, *ty);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    targets
}

/// Arguments to [`JsCx::cast_pointer_sized`].
struct PointerCast {
    from_pointee: TypeId,
    to_pointee: TypeId,
    from: TypeId,
    to: TypeId,
    value: Expr,
    depth: u32,
}

impl<'a> JsCx<'a> {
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
        self.cast_pointer_at(from_pointee, to_pointee, value, 0)
    }

    fn cast_pointer_at(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`",
                self.type_display(from_pointee),
                self.type_display(to_pointee),
            )));
        }
        let from = table.peeled(from_pointee);
        let to = table.peeled(to_pointee);
        if from == to {
            if table.crosses_transparent_union(from_pointee)
                && !table.crosses_transparent_union(to_pointee)
            {
                if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
                    super::super::pod_codec::classify_pod_byte_dag(table, self.interns, to)
                {
                    return Ok(shim_call(ShimHelper::PodInitSlot, vec![value, dag]));
                }
                if let Some((_, _, dag)) =
                    super::super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, to)
                {
                    return Ok(shim_call(ShimHelper::PodInitSlot, vec![value, dag]));
                }
            }
            return Ok(value);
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
                        if let Some(TypeKind::Array { element, length }) = value::kind(table, from)
                        {
                            let mut args = vec![
                                raw,
                                jsast::num(*length as f64),
                                jsast::num(size_of(table, *element).unwrap_or(0) as f64),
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
        })
    }

    fn cast_slice_to_slice(
        &mut self,
        from_element: TypeId,
        to_element: TypeId,
        value: Expr,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        let from_el = table.peeled(from_element);
        let to_el = table.peeled(to_element);
        if size_of(table, from_el) == size_of(table, to_el) {
            if let Some(converted) = self.cast_equal_size_slice(from_el, to_el, &value) {
                return Ok(converted);
            }
            return match (value::kind(table, from_el), value::kind(table, to_el)) {
                (
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    }),
                ) => Ok(shim_call(
                    ShimHelper::ByteSign,
                    vec![value, Expr::Bool(true)],
                )),
                (
                    Some(TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W8,
                    }),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    }),
                ) => Ok(shim_call(
                    ShimHelper::ByteSign,
                    vec![value, Expr::Bool(false)],
                )),
                _ => Ok(value),
            };
        }
        // Different-sized raw slice pointer cast (`*const [u8] as *const [u16]`,
        // `*const [u16] as *const [u8]`, `*const [u32] as *const [u16]`, etc.):
        // Rust preserves the slice length metadata `$l` unchanged while converting the
        // thin data pointer.
        let (setup, slice_expr) = self.reread(value, &[BUF, OFF, ptr::LEN]);
        let slice = FatSliceExpr::from_expr(slice_expr);
        let thin = if table.is_zst(from_el) {
            slice.buf()
        } else {
            SlotExpr::new(slice.buf(), slice.off()).into_expr()
        };
        let converted = match self.cast_scalar_reinterp_ptr(from_element, to_element, thin) {
            Ok(reinterp) => reinterp,
            Err(thin) => self.cast_pointer_at(from_element, to_element, thin, depth + 1)?,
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
        Ok(sequenced(setup, rebuilt))
    }

    fn cast_pointer_sized(&mut self, cast: PointerCast) -> Res<Expr> {
        let PointerCast {
            from_pointee,
            to_pointee,
            from,
            to,
            value,
            depth,
        } = cast;
        let table = self.table;
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`",
                this.type_display(from_pointee),
                this.type_display(to_pointee),
            )))
        };
        if table.unsized_tail(to).is_some() {
            return self.reshape_to_tail(from, to, value);
        }
        if table.unsized_tail(from).is_some() {
            return Ok(jsast::member(value, PTR));
        }
        match (value::kind(table, from), value::kind(table, to)) {
            (Some(TypeKind::Slice(from_element)), Some(TypeKind::Slice(to_element))) => {
                return self.cast_slice_to_slice(*from_element, *to_element, value, depth);
            }
            (Some(TypeKind::Slice(element)), _) => {
                return self.cast_pointer_at(*element, to, value, depth + 1);
            }
            (Some(TypeKind::Dynamic { .. }), _) => {
                return Ok(shim_call(
                    ShimHelper::Unref,
                    vec![jsast::member(value, PTR)],
                ));
            }
            (_, Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })) => return unsupported(self),
            (Some(TypeKind::Foreign(_)), _) | (_, Some(TypeKind::Foreign(_))) => {
                // `extern type` pointers are thin opaque pointers with no layout in Rust; casting
                // to/from another thin pointer preserves the raw pointer representation as-is.
                return Ok(value);
            }
            _ => {}
        }
        let (Some(from_size), Some(to_size)) = (size_of(table, from), size_of(table, to)) else {
            return unsupported(self);
        };
        if same_array_repr(table, from, to, 0) {
            return Ok(value);
        }
        if let Some(reshaped) =
            self.try_cast_nested_array_reshape(from, to, from_size, to_size, &value)
        {
            return Ok(reshaped);
        }
        let is_vec_alloc_hook = matches!(
            self.items.get(&self.func.item).and_then(|e| e.standard),
            Some(
                rcgjs_object::jir::semantic::StandardOperation::TypedAlloc
                    | rcgjs_object::jir::semantic::StandardOperation::TypedRealloc
                    | rcgjs_object::jir::semantic::StandardOperation::TypedDealloc
            )
        );
        if let Some(windowed) = self.cast_pointer_to_array(
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            &value,
            is_vec_alloc_hook,
        ) {
            return Ok(windowed);
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(table, from) {
            if let Some(expr) = self.cast_array_pointer(
                &PointerCast {
                    from_pointee,
                    to_pointee,
                    from,
                    to,
                    value: value.clone(),
                    depth,
                },
                *element,
                *length,
                is_vec_alloc_hook,
            )? {
                return Ok(expr);
            }
        }
        if from_size == 1 && to_size == 1 && !table.is_indirect(from) && !table.is_indirect(to) {
            if let Some(zero) = self.non_byte_zero_factory(to_pointee) {
                return Ok(shim_call(
                    ShimHelper::Retype,
                    vec![value, jsast::num(1), zero],
                ));
            }
            match (byte_signedness(table, from), byte_signedness(table, to)) {
                (Some(false), Some(true)) => {
                    return Ok(shim_call(
                        ShimHelper::ByteSign,
                        vec![value, Expr::Bool(true)],
                    ));
                }
                (Some(true), Some(false)) => {
                    return Ok(shim_call(
                        ShimHelper::ByteSign,
                        vec![value, Expr::Bool(false)],
                    ));
                }
                _ => {}
            }
        }
        // Pointer-to-reference cast where the inner referents have distinct JS representations
        // (e.g. `generic_array::transmute::<&GenericArray<u8, N>, &[u8; N]>` casting
        // `*const (&GenericArray<u8, N>) -> *const (&[u8; N])`).
        if from_size == to_size && from_size == 4 {
            if let Some(view) = self.cast_ref_to_pod_byte_array(from, to, &value) {
                return Ok(view);
            }
        }
        if from_size == to_size
            && table.is_indirect(from) == table.is_indirect(to)
            && !is_struct_vs_array_pair(table, from, to)
            && equal_size_tagged_enum_payload_key(table, from, to).is_none()
            && !is_distinct_homogeneous_bytes_pair(table, self.interns, from, to)
            && !is_distinct_homogeneous_elems_pair(table, self.interns, from, to)
        {
            return Ok(value);
        }
        // Equal-size tagged-enum -> offset-0 payload pointer cast (e.g. `Option<String>::as_slice`
        // under `-O`, where rustc folds `(self as *const Option<String>).byte_add(0).cast::<String>()`
        // into a direct `*const Option<String> -> *const String` cast).
        if from_size == to_size {
            if let Some(key) = equal_size_tagged_enum_payload_key(table, from, to) {
                return Ok(shim_call(
                    ShimHelper::PodEnumPayload,
                    vec![value, self.field_key_expr(key)],
                ));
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
                .cast_initialized_aggregate_ptr(
                    from_pointee,
                    to_pointee,
                    from,
                    to,
                    from_size,
                    to_size,
                    p_id,
                    depth,
                    false,
                )
                .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                .unwrap_or_else(jsast::null);
            return Ok(shim_call(
                ShimHelper::UninitCast,
                vec![
                    value,
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    fallback,
                ],
            ));
        }
        if let Some(expr) = self.cast_initialized_aggregate_ptr(
            from_pointee,
            to_pointee,
            from,
            to,
            from_size,
            to_size,
            value.clone(),
            depth,
            true,
        ) {
            // For `MaybeUninit<Agg> -> *mut T` with no offset-0 prefix or equal-size POD view
            // (where `cast_initialized_aggregate_ptr` only matched byte-scaling), still allow
            // uninitialized scratch allocation while keeping initialized values on `scale`.
            if table.is_indirect(from)
                && table.crosses_transparent_union(from_pointee)
                && to_size == 1
                && !table.is_indirect(to)
                && !matches!(
                    super::super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                    Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
                )
                && !(!self.byte_views.elide_scale_scalar()
                    && matches!(
                        super::super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                        Some((super::super::pod_codec::PodByteKind::PodScalars, _, _))
                    ))
                && self.reproject_to_field(from, to, &value, depth).is_none()
                && self.zero_offset_field(from, to).is_none()
            {
                let fallback = self
                    .cast_initialized_aggregate_ptr(
                        from_pointee,
                        to_pointee,
                        from,
                        to,
                        from_size,
                        to_size,
                        jsast::id("$p"),
                        depth,
                        false,
                    )
                    .map(|body| jsast::arrow(vec!["$p".to_owned()], body))
                    .unwrap_or_else(jsast::null);
                return Ok(shim_call(
                    ShimHelper::UninitCast,
                    vec![
                        value,
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        fallback,
                    ],
                ));
            }
            return Ok(expr);
        }
        if table.is_indirect(from) && table.crosses_transparent_union(from_pointee) {
            return Ok(shim_call(
                ShimHelper::UninitCast,
                vec![
                    value,
                    jsast::num(from_size as f64),
                    jsast::num(to_size as f64),
                    jsast::null(),
                ],
            ));
        }
        unsupported(self)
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
                while let Some(TypeKind::Array { element: inner, .. }) = value::kind(table, leaf) {
                    leaf = table.peeled(*inner);
                }
                if size_of(table, leaf) == Some(1) && !table.is_indirect(leaf) {
                    let unwindowed = WindowSlotExpr::from_expr(jsast::id("$p"))
                        .unwindow(length)
                        .into_expr();
                    if let Ok(fallback) =
                        self.cast_pointer_at(element, cast.to, unwindowed, cast.depth + 1)
                    {
                        let fallback_fn = self
                            .hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
                        let pairs =
                            self.hoist_ptr_const("$fp", self.field_offset_pairs_expr(&rev_fields));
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
                    self.field_offset_pairs_expr(&rev_fields),
                ],
            )));
        }
        if !(is_vec_alloc_hook && !table.crosses_transparent_union(cast.from_pointee)) {
            let unwindowed = WindowSlotExpr::from_expr(cast.value.clone())
                .unwindow(length)
                .into_expr();
            return self
                .cast_pointer_at(element, cast.to, unwindowed, cast.depth + 1)
                .map(Some);
        }
        Ok(None)
    }

    /// Lowers a raw array pointer (`*const/mut [E; N]`) to a JS array reference (`&[E; N]` /
    /// `&mut [E; N]`). When `opts.is_optimized()`, `!byte_views.raw_byte_derefs`, `E` is a
    /// TypedArray-eligible scalar, and the array reference SSA value(s) at this site (falling back
    /// to all `&[E; N]` references in `self.func`) are provably identity-free, emits a zero-Proxy
    /// `buf.subarray(off, off + N)` fast path with `__rt.array_ref` fallback.
    pub(in super::super) fn raw_array_to_ref(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
    ) -> Expr {
        self.raw_array_to_ref_for(pointee, element, length, raw, None)
    }

    pub(in super::super) fn raw_array_to_ref_for(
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
        if !self.opts.is_optimized() || length == 0 || self.byte_views.raw_byte_derefs() {
            return fallback_args(raw);
        }
        let Some((ctor, _)) = super::super::rvalue::typed_array_ctor(self.table, element) else {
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
            let cond = and(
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
                    jsast::binary(
                        BinOp::Le,
                        offset_plus(&off, length),
                        jsast::member(buf.clone(), "length"),
                    ),
                ),
            );
            let sub = jsast::method_call(
                buf.clone(),
                "subarray",
                vec![off.clone(), offset_plus(&off, length)],
            );
            let fb = fallback_args(ptr::window_slot(buf, off, length));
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
    pub(super) fn is_slice_align_to_origin(&self) -> bool {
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
            if let Some(TypeKind::Array { element, .. }) = value::kind(table, to) {
                if same_array_repr(table, table.peeled(*element), from, 0) {
                    return None;
                }
            }
        }
        let (count, dag) = super::super::pod_codec::classify_nested_array_elem_dag(
            table,
            self.interns,
            to,
            to_leaf,
        )?;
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
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus precomputed pointee size and hook flag"
    )]
    fn cast_pointer_to_array(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        value: &Expr,
        is_vec_alloc_hook: bool,
    ) -> Option<Expr> {
        let table = self.table;
        let TypeKind::Array { element, length } = value::kind(table, to)? else {
            return None;
        };
        let to_element = *element;
        let element = table.peeled(to_element);
        let width = *length;
        let element_size = size_of(table, element);
        let same_elem = same_array_repr(table, element, from, 0);
        let keyed: SlotExpr = if same_elem {
            Some(SlotExpr::from_expr(value.clone()))
        } else if from_size == 1
            && !table.is_indirect(from)
            && element_size == Some(1)
            && !table.is_indirect(element)
            && !(is_vec_alloc_hook && !table.crosses_transparent_union(to_pointee))
        {
            if let Some(zero) = self.non_byte_zero_factory(to_element) {
                Some(SlotExpr::from_expr(shim_call(
                    ShimHelper::Retype,
                    vec![value.clone(), jsast::num(1), zero],
                )))
            } else {
                match (
                    byte_signedness(table, from),
                    byte_signedness(table, element),
                ) {
                    (Some(false), Some(true)) => Some(SlotExpr::from_expr(shim_call(
                        ShimHelper::ByteSign,
                        vec![value.clone(), Expr::Bool(true)],
                    ))),
                    (Some(true), Some(false)) => Some(SlotExpr::from_expr(shim_call(
                        ShimHelper::ByteSign,
                        vec![value.clone(), Expr::Bool(false)],
                    ))),
                    _ => Some(SlotExpr::from_expr(value.clone())),
                }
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
        } else if !self.byte_views.elide_scale_scalar()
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
        }?;
        if width == 1 && same_elem {
            return Some(keyed.into_pod_window(None).into_expr());
        }
        if !same_elem {
            return Some(keyed.into_pod_window(Some(width)).into_expr());
        }
        Some(keyed.into_window(self, width).into_expr())
    }

    /// Equal-size slice pointer conversion when element JS representations differ (e.g.
    /// `*const [GenericArray<u8, U64>] -> *const [[u8; 64]]` in `sha1::compress` or
    /// `*const [GenericArray<i32, U4>] -> *const [[i32; 4]]`).
    fn cast_equal_size_slice(&self, from_el: TypeId, to_el: TypeId, value: &Expr) -> Option<Expr> {
        if from_el == to_el {
            return None;
        }
        let table = self.table;
        if let Some(TypeKind::Array { element, length }) = value::kind(table, to_el) {
            let elem_ty = table.peeled(*element);
            if !self.byte_views.elide_scale_scalar() {
                if let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, elem_ty)
                {
                    if let Some((
                        super::super::pod_codec::PodByteKind::HomogeneousBytes,
                        size,
                        dag,
                    )) =
                        super::super::pod_codec::classify_pod_byte_dag(table, self.interns, from_el)
                    {
                        let mut args = vec![value.clone(), jsast::num(size as f64), dag];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Some(shim_call(ShimHelper::PodByteArraySlice, args));
                    }
                }
            }
            if let Some((count, dag)) = super::super::pod_codec::classify_pod_elem_dag(
                table,
                self.interns,
                from_el,
                elem_ty,
                false,
            ) {
                if count == *length {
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
        if from_inner == to_inner || size_of(table, from_inner) != size_of(table, to_inner) {
            return None;
        }
        let is_byte_array = |ty: TypeId| -> Option<bool> {
            let TypeKind::Array { element, .. } = value::kind(table, ty)? else {
                return None;
            };
            let TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            } = value::kind(table, table.peeled(*element))?
            else {
                return None;
            };
            Some(*signed)
        };
        if let Some(signed) = is_byte_array(to_inner) {
            if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::super::pod_codec::classify_pod_byte_dag(table, self.interns, from_inner)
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
        if is_byte_array(from_inner).is_some() {
            if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::super::pod_codec::classify_pod_byte_dag(table, self.interns, to_inner)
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
        if let Some(TypeKind::Array { element, length }) = value::kind(table, to_inner) {
            let elem_ty = table.peeled(*element);
            if let Some((count, dag)) = super::super::pod_codec::classify_pod_elem_dag(
                table,
                self.interns,
                from_inner,
                elem_ty,
                false,
            ) {
                if count == *length {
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
        if let Some(TypeKind::Array { element, length }) = value::kind(table, from_inner) {
            let elem_ty = table.peeled(*element);
            if let Some((count, dag)) = super::super::pod_codec::classify_pod_elem_dag(
                table,
                self.interns,
                to_inner,
                elem_ty,
                false,
            ) {
                if count == *length {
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
        None
    }

    /// Lowers a 1-byte pointer cast (`*const/mut u8|i8 -> *const/mut To`) to `pod_unbyte_view`,
    /// `unscale_pod_scalar`, `unscale_uninit`, `unscale_scalar`, or `unscale`.
    pub(in super::super) fn unscale_byte_ptr_to(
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

    pub(super) fn unscale_byte_ptr_to_inner(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: ScaledSlotExpr,
        skip_zero_factory: bool,
    ) -> SlotExpr {
        let table = self.table;
        let fp = (!self.byte_views.elide_scale_scalar()).then(|| type_fp(table, to));
        if !table.crosses_transparent_union(from_pointee)
            && self.scalar_view_kind(to_pointee).is_none()
        {
            if let Some((kind, size, dag)) =
                super::super::pod_codec::classify_pod_byte_dag(table, self.interns, to)
            {
                if kind == super::super::pod_codec::PodByteKind::HomogeneousBytes
                    || (kind == super::super::pod_codec::PodByteKind::PodScalars
                        && !skip_zero_factory
                        && !self.byte_views.elide_scale_scalar())
                {
                    return SlotExpr::from_expr(shim_call(
                        ShimHelper::PodUnbyteView,
                        vec![value.into_expr(), jsast::num(size as f64), dag],
                    ));
                }
            }
            if let Some((leaf_ty, count, dag)) =
                super::super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, to)
            {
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

    /// The optional clone argument handed to `__rt.scale` / `__rt.unscale` / `__rt.unscale_uninit`
    /// for non-scalar element types (`ptr.rs::non_scalar_clone_arg`).
    pub(super) fn non_scalar_clone_arg(&mut self, pointee: TypeId) -> Option<Expr> {
        if self.table.needs_clone(pointee) {
            let arrow = jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    jsast::id(CLONE_PARAM),
                    self.nested_clone,
                ),
            );
            Some(self.hoist_ptr_const("$cl", arrow))
        } else if self.table.is_indirect(pointee) {
            Some(Expr::Bool(true))
        } else {
            None
        }
    }

    /// A zero factory for a type whose zero is not the byte zero
    /// (`alloc_support.rs::non_byte_zero_factory`).
    fn non_byte_zero_factory(&self, ty: TypeId) -> Option<Expr> {
        let value = value::zero_value_for_heap(
            self.table,
            self.interns,
            ty,
            self.heap().native_string_enabled,
            self.heap().native_vec_enabled,
        )?;
        (jsast::expr_to_string(&value) != "0").then(|| jsast::arrow(Vec::new(), value))
    }

    /// The exact scalar representation an aliasing byte-storage view may decode.
    ///
    /// A missing kind keeps aggregates, pointers, enums, and other semantic values on the precise
    /// refusal path in `__rt.unscale`; their size alone does not describe a JavaScript value.
    pub(super) fn scalar_view_kind(&self, ty: TypeId) -> Option<Expr> {
        let kind =
            match value::kind(self.table, self.table.peeled(ty)) {
                Some(TypeKind::Integer { signed, width }) if *width > IntWidth::W8 => Some(
                    format!("{}{}", if *signed { 'i' } else { 'u' }, width.bits()),
                ),
                Some(TypeKind::Float(FloatWidth::F32)) => Some("f32".to_owned()),
                Some(TypeKind::Float(FloatWidth::F64)) => Some("f64".to_owned()),
                Some(TypeKind::Char) => Some("u32".to_owned()),
                _ => None,
            };
        kind.map(jsast::string)
    }
}

/// Whether one side is an ADT (JS object) and the other is an Array/Tuple (JS array), so equal
/// byte size and `is_indirect` do NOT imply an identical JS container representation.
fn is_struct_vs_array_pair(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let is_obj = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                ..
            })
        )
    };
    let is_arr = |ty: TypeId| {
        matches!(
            value::kind(table, ty),
            Some(TypeKind::Array { .. } | TypeKind::Tuple(_))
        )
    };
    (is_obj(a) && is_arr(b)) || (is_arr(a) && is_obj(b))
}

/// Whether `agg` is a struct or tuple carrying a zero-length alignment-marker array `[target; 0]`
/// (such as `core::slice::rotate`'s `([usize; 32], [T; 0])`).
fn has_zero_len_array_of(table: &TypeTable, agg: TypeId, target: TypeId) -> bool {
    let target = table.peeled(target);
    let Some(desc) = table.get(table.peeled(agg)) else {
        return false;
    };
    let fields = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.as_slice(),
        TypeKind::Tuple(_) => desc.js.fields.as_slice(),
        _ => return false,
    };
    fields.iter().any(|f| {
        matches!(
            value::kind(table, table.peeled(f.ty)),
            Some(TypeKind::Array { element, length: 0 }) if table.peeled(*element) == target
        )
    })
}

/// Signedness of a 1-byte direct integer or `#[repr(u8|i8)]` fieldless numeric enum
/// (`u8`, `i8`, `tinystr::AsciiByte`, `utf_types::Ascii`).
fn byte_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    let peeled = table.peeled(ty);
    match value::kind(table, peeled) {
        Some(TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        }) => Some(*signed),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        }) if !table.is_indirect(peeled) => match table.enum_repr(peeled) {
            Some(EnumRepr::Number {
                signed,
                width: IntWidth::W8,
            }) => Some(signed),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `a` and `b` have identical JS array representation after peeling transparent wrappers
/// (e.g. `[[MaybeUninit<f64>; 3]; 3]` vs `[[f64; 3]; 3]` in `nalgebra::DefaultAllocator::assume_init`).
fn same_array_repr(table: &TypeTable, a: TypeId, b: TypeId, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let a = table.peeled(a);
    let b = table.peeled(b);
    if a == b {
        return true;
    }
    match (value::kind(table, a), value::kind(table, b)) {
        (
            Some(TypeKind::Array {
                element: ea,
                length: la,
            }),
            Some(TypeKind::Array {
                element: eb,
                length: lb,
            }),
        ) if la == lb => same_array_repr(table, *ea, *eb, depth + 1),
        _ => false,
    }
}

/// Peels nested `TypeKind::Array` layers (outermost-first), returning `(leaf_peeled, dims)` when
/// `ty` is at least one array layer deep.
fn peel_nested_arrays(table: &TypeTable, ty: TypeId) -> Option<(TypeId, Vec<u64>)> {
    let mut cur = table.peeled(ty);
    let mut dims = Vec::new();
    while let Some(TypeKind::Array { element, length }) = value::kind(table, cur) {
        dims.push(*length);
        cur = table.peeled(*element);
        if dims.len() > 8 {
            return None;
        }
    }
    (!dims.is_empty()).then_some((cur, dims))
}

/// Stable 32-bit fingerprint of `table.peeled(ty)` used to match equal-size tagged-enum payload
/// fields (`Option<String>` vs `String`) during `unscale` / `pod_field_unwrap`.
pub(super) fn type_fp(table: &TypeTable, ty: TypeId) -> u32 {
    (table.peeled(ty).0 & 0xFFFF_FFFF) as u32
}

/// If `from` is a tagged enum (`Tag` / `IntTag`) that has an offset-0 variant field whose peeled
/// type equals `to` (e.g. `Option<String>` -> `String`), returns that field's JS property key.
fn equal_size_tagged_enum_payload_key(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<FieldKey> {
    let from = table.peeled(from);
    let to = table.peeled(to);
    if !matches!(
        table.enum_repr(from),
        Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
    ) {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &table.get(from)?.kind
    else {
        return None;
    };
    for variant in variants {
        for field in &variant.fields {
            if field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == to {
                return Some(field.key);
            }
        }
    }
    None
}
