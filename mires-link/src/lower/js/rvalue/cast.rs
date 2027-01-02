//! Cast, transmute, unsized coercion, and fat-pointer construction lowering.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::evaluation::OperandEvaluation;
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{CallSemantic, CastKind, StandardOperation, UnaryOp};
use mires_object::jir::types::{
    AdtKind, EnumRepr, FloatWidth, IntRepr, IntWidth, SpecializedEnumRepr, TypeId, TypeKind,
    TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::i64_pair::{BigIntExpr, FreshPair};
use super::super::value::{self, mask, mask_ty};
use super::super::{decline, shim_call, JsCx, Res};
use super::binary::{float_round, U32Norm};

impl<'a> JsCx<'a> {
    /// `v as to` (`rvalue.rs::codegen_cast`).
    pub fn cast(
        &mut self,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
    ) -> Res<Expr> {
        self.cast_with_norm(kind, from_ty, to_ty, value, U32Norm::Unsigned)
    }

    pub fn cast_with_norm(
        &mut self,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        norm: U32Norm,
    ) -> Res<Expr> {
        self.cast_with_norm_val(kind, from_ty, to_ty, value, None, norm)
    }

    pub(in super::super) fn cast_with_norm_val(
        &mut self,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        src_val: Option<ValueId>,
        norm: U32Norm,
    ) -> Res<Expr> {
        let table = self.table;
        match kind {
            CastKind::IntToInt => self.int_to_int_with_val(from_ty, to_ty, value, src_val, norm),
            CastKind::FloatToInt => self.float_to_int(to_ty, value),
            CastKind::IntToFloat => {
                if table.int_repr(from_ty) == IntRepr::BigInt
                    && value::float_bits(table, to_ty) == Some(32)
                {
                    return Ok(shim_call(ShimHelper::I2f32Big, vec![value]));
                }
                let value = match table.int_repr(from_ty) {
                    IntRepr::BigInt => jsast::to_number(value),
                    IntRepr::Number => value,
                };
                Ok(float_round(table, to_ty, value))
            }
            CastKind::FloatToFloat => Ok(float_round(table, to_ty, value)),
            CastKind::PtrToPtr | CastKind::FnPtrToPtr => {
                let (Some(from_pointee), Some(to_pointee)) = (
                    value::pointee_of(table, from_ty),
                    value::pointee_of(table, to_ty),
                ) else {
                    return Ok(value);
                };
                let value = if !value::is_raw(table, from_ty) && value::is_raw(table, to_ty) {
                    self.ref_to_raw(from_pointee, value)
                } else {
                    value
                };
                // A `str` arm asks whether the target is mutable (`as_bytes_mut`), which only the
                // pointer types say.
                if let Some(converted) = self.cast_str_ptr(from_ty, to_ty, value.clone()) {
                    return converted;
                }
                // Two trait-object pointers with the same principal trait (differing only in
                // auto traits or lifetimes) share the exact `{ ptr, meta }` representation.
                if let (
                    Some(TypeKind::Dynamic { principal: a, .. }),
                    Some(TypeKind::Dynamic { principal: b, .. }),
                ) = (
                    value::kind(table, table.peeled(from_pointee)),
                    value::kind(table, table.peeled(to_pointee)),
                ) {
                    if a == b || b.is_none() {
                        return Ok(value);
                    }
                }
                if let Some(converted) =
                    self.try_cast_byte_struct_pointees(from_pointee, to_pointee, &value)
                {
                    return Ok(converted);
                }
                match self.cast_scalar_reinterp_ptr(from_pointee, to_pointee, value) {
                    Ok(converted) => Ok(converted),
                    Err(value) => self.cast_pointer(from_pointee, to_pointee, value),
                }
            }
            CastKind::PointerExposeProvenance => {
                if !self.has_int_to_ptr()
                    && table.int_repr(to_ty) == IntRepr::Number
                    && !matches!(norm, U32Norm::Int32Only)
                    && src_val.is_some_and(|v| self.ptr_to_int().fn_ptr_eq_srcs.contains(&v))
                {
                    return Ok(value);
                }
                let address = match value::pointee_of(table, from_ty) {
                    Some(pointee) => {
                        let op = super::super::ptr::PtrOperand::with_val(self, value, src_val);
                        self.ptr_addr_operand(pointee, op)
                    }
                    None if matches!(value::kind(table, from_ty), Some(TypeKind::FnPtr { .. })) => {
                        shim_call(ShimHelper::Addr, vec![value, jsast::num(1.0)])
                    }
                    None => value,
                };
                let address = if table.int_repr(to_ty) == IntRepr::BigInt {
                    jsast::to_bigint(address)
                } else {
                    address
                };
                Ok(mask_ty(table, to_ty, address))
            }
            CastKind::PointerWithExposedProvenance | CastKind::Subtype => {
                match self.cast_str_ptr(from_ty, to_ty, value.clone()) {
                    Some(converted) => converted,
                    None => Ok(value),
                }
            }
            CastKind::PointerCoercion => {
                if let Some(v_id) = src_val {
                    if let Some((from_pointee, principal)) =
                        self.find_elided_box_new_dyn_unsize(v_id)
                    {
                        let meta = jsast::id(self.vtable_name(from_pointee, principal)?);
                        return Ok(ptr::fat_dyn(value, meta));
                    }
                }
                self.pointer_coercion(from_ty, to_ty, value)
            }
            CastKind::DynUpcast { slot } => self.dyn_upcast(from_ty, to_ty, value, slot),
            CastKind::Transmute => {
                if !self.has_int_to_ptr()
                    && table.int_repr(to_ty) == IntRepr::Number
                    && !matches!(norm, U32Norm::Int32Only)
                    && src_val.is_some_and(|v| self.ptr_to_int().fn_ptr_eq_srcs.contains(&v))
                {
                    return Ok(value);
                }
                if let Some(converted) =
                    self.try_transmute_flat_i64_array(from_ty, to_ty, &value)?
                {
                    return Ok(converted);
                }
                if let Some(converted) = self.try_transmute_byte_struct_ptr(from_ty, to_ty, &value)
                {
                    return Ok(converted);
                }
                if let Some(splat) =
                    self.try_fold_byte_splat_expr(from_ty, to_ty, &value, norm.uses_i32_wrap())
                {
                    return Ok(splat);
                }
                self.transmute(from_ty, to_ty, value)
            }
        }
    }

    /// Handles cross-representation transmutes involving a committed `FlatI64Array`
    /// (`Int32Array(2 * N)`) or `FlatFieldsPlan` `StandaloneArray` (`{ _0, _1, ... }`),
    /// converting `[MaybeUninit<T>; N]` into the target representation and failing closed on any
    /// other cross-representation transmute.
    pub(in super::super) fn try_transmute_flat_i64_array(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: &Expr,
    ) -> Res<Option<Expr>> {
        let from_flat = self.flat_i64_array_info(from_ty);
        let to_flat = self.flat_i64_array_info(to_ty);
        match (from_flat, to_flat) {
            (None, None) => self.try_transmute_flat_fields_array(from_ty, to_ty, value),
            (Some(f), Some(t)) if f.len == t.len => Ok(Some(value.clone())),
            (None, Some(to_info))
                if crate::plan::flat_i64_array::is_maybe_uninit_array_of(
                    self.table, from_ty, to_info,
                ) =>
            {
                Ok(Some(pack_bigint_array_expr_to_interleaved(
                    value.clone(),
                    to_info.len,
                )))
            }
            _ => Err(decline(
                OpClass::Cast,
                "cross-representation transmute involving FlatI64Array requires explicit conversion",
            )),
        }
    }

    /// Handles cross-representation transmutes involving a committed `FlatFieldsPlan`
    /// `StandaloneArray` (`{ _0, _1, ... }`), converting `[MaybeUninit<T>; N]` (JS array /
    /// `TypedArray`) into `{ _0: ..., _1: ... }` and failing closed on any other
    /// cross-representation transmute.
    pub(in super::super) fn try_transmute_flat_fields_array(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: &Expr,
    ) -> Res<Option<Expr>> {
        let Some(ff) = self.flat_fields_plan() else {
            return Ok(None);
        };
        if ff.is_empty() {
            return Ok(None);
        }
        let from_arr = ff.standalone_array(self.table, from_ty);
        let to_arr = ff.standalone_array(self.table, to_ty);
        match (from_arr, to_arr) {
            (None, None) => Ok(None),
            (Some(f), Some(t)) if f.len == t.len && f.elem_ty == t.elem_ty => {
                Ok(Some(value.clone()))
            }
            (None, Some(to_layout))
                if crate::plan::flat_fields::is_maybe_uninit_array_of(
                    self.table, from_ty, to_layout,
                ) =>
            {
                Ok(Some(pack_array_expr_to_flat_fields_obj(
                    value.clone(),
                    &to_layout.keys,
                )))
            }
            _ => Err(decline(
                OpClass::Cast,
                "cross-representation transmute involving FlatFields StandaloneArray requires explicit conversion",
            )),
        }
    }

    /// Intercepts thin pointer transmutes (`*mut ByteStruct <-> NonNull<u8>` / `*mut u8`) before
    /// `unsize.rs::try_transmute` delegates to `cast_pointer` (`reproject_to_field` / `pod_view`).
    pub(in super::super) fn try_transmute_byte_struct_ptr(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let from_ptr = table.peeled(from_ty);
        let to_ptr = table.peeled(to_ty);
        if !value::is_raw(table, to_ptr) {
            return None;
        }
        let from_pointee = value::pointee_of(table, from_ptr)?;
        let to_pointee = value::pointee_of(table, to_ptr)?;
        if !table.get(from_pointee).is_some_and(|d| d.layout.is_sized())
            || !table.get(to_pointee).is_some_and(|d| d.layout.is_sized())
        {
            return None;
        }
        let raw_value = if !value::is_raw(table, from_ptr) {
            self.ref_to_raw(from_pointee, value.clone())
        } else {
            value.clone()
        };
        self.try_cast_byte_struct_pointees(from_pointee, to_pointee, &raw_value)
    }

    /// Casts raw pointers between byte integers (`u8`/`i8`) and 1-byte indirect structs (e.g.
    /// `Dummy { _data: u8 }`, `Foo(u8)`, `N(u8)`, `D(bool)`):
    ///
    /// - `*mut ByteStruct` / `*mut [ByteStruct]` -> `*mut u8`: emits `__rt.pod_view` instead of
    ///   `reproject_to_field`'s `{ $b: ptr.$b[ptr.$o], $o: field }`, keeping heap provenance intact
    ///   for `dealloc`, `realloc`, uninit buffers, and slice indexing past element 0.
    /// - `*mut u8` / `*mut [u8]` -> `*mut ByteStruct`: emits `__rt.unscale_1_ind` so fresh heap
    ///   allocations retain a live JS Array of `ByteStruct` objects (allowing in-place `&mut T`
    ///   mutations such as `Clone::clone_from` and `Drop::drop`), while existing byte buffers fall
    ///   back to `__rt.pod_view`.
    fn try_cast_byte_struct_pointees(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let to = table.peeled(to_pointee);
        let from_peeled = table.peeled(from_pointee);
        let elem_from = match value::kind(table, from_peeled) {
            Some(TypeKind::Slice(element)) => table.peeled(*element),
            _ => from_peeled,
        };
        if elem_from == to {
            return None;
        }
        let is_byte_int = |ty: TypeId| {
            matches!(
                value::kind(table, ty),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
        };
        let is_one_byte_indirect = |ty: TypeId| {
            table.is_indirect(ty)
                && value::size_of(table, ty) == Some(1)
                && !matches!(value::kind(table, ty), Some(TypeKind::Array { .. }))
                && self.pod_flat_layout(ty).is_none()
        };
        if is_byte_int(to) && is_one_byte_indirect(elem_from) {
            if from_peeled == elem_from
                && self.prefers_non_arithmetic_byte_struct_cast(from_pointee, to_pointee)
            {
                return None;
            }
            let read_arrow =
                super::super::pod_codec::pod_transmute_arrow(self, elem_from, to, true)?;
            let write_arrow =
                super::super::pod_codec::pod_transmute_arrow(self, to, elem_from, true)
                    .unwrap_or_else(jsast::null);
            if from_peeled == elem_from
                && self.opts.is_optimized()
                && self.opts.profile() != Some(mires_object::opts::Profile::ReleaseSize)
                && !table.crosses_transparent_union(from_pointee)
            {
                if let Some(folded) = self.fold_single_field_pod_view(
                    elem_from,
                    to,
                    value,
                    read_arrow.clone(),
                    write_arrow.clone(),
                ) {
                    return Some(folded);
                }
            }
            return Some(shim_call(
                ShimHelper::PodView,
                vec![value.clone(), read_arrow, write_arrow],
            ));
        }
        if is_byte_int(elem_from) && is_one_byte_indirect(to) {
            if !table.crosses_transparent_union(from_pointee) {
                if let Some((_, 1, dag)) = self.classify_pod_byte_dag(to) {
                    return Some(shim_call(
                        ShimHelper::PodUnbyteView,
                        vec![value.clone(), jsast::num(1.0), dag],
                    ));
                }
            }
            let read_arrow =
                super::super::pod_codec::pod_transmute_arrow(self, elem_from, to, true)?;
            let write_arrow =
                super::super::pod_codec::pod_transmute_arrow(self, to, elem_from, true)
                    .unwrap_or_else(jsast::null);
            let zero_factory = self.zero_factory(to);
            return Some(shim_call(
                ShimHelper::Unscale1Ind,
                vec![value.clone(), zero_factory, read_arrow, write_arrow],
            ));
        }
        None
    }

    /// Reinterprets a raw pointer between two different-width multi-byte scalar or thin-pointer
    /// element types (for example `*const *const ()` / `*const [*const ()]` -> `*const u64` in
    /// `core::any::TypeId::hash`) by composing `__rt.scale_scalar` and `__rt.unscale_scalar`.
    ///
    /// Returns `Err(value)` unchanged when the cast is not a cross-width multi-byte scalar
    /// reinterpretation so the normal pointer cast matrix handles it.
    pub(in super::super) fn cast_scalar_reinterp_ptr(
        &self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Result<Expr, Expr> {
        let table = self.table;
        if value::is_host_boundary(table, to_pointee) {
            return Err(value);
        }
        let to = table.peeled(to_pointee);
        if table.is_zst(to) || table.is_indirect(to) {
            return Err(value);
        }
        let Some(to_size) = value::size_of(table, to).filter(|&s| s > 1) else {
            return Err(value);
        };
        let Some(to_kind) = reinterp_scalar_kind(table, to) else {
            return Err(value);
        };
        let mut from_raw = from_pointee;
        let mut from = table.peeled(from_pointee);
        let mut unwrap_arrays = 0u32;
        for _ in 0..16 {
            if value::is_host_boundary(table, from_raw) {
                return Err(value);
            }
            match value::kind(table, from) {
                Some(TypeKind::Slice(element)) => {
                    from_raw = *element;
                    from = table.peeled(*element);
                }
                Some(TypeKind::Array { element, .. }) => {
                    from_raw = *element;
                    from = table.peeled(*element);
                    unwrap_arrays += 1;
                }
                _ => break,
            }
        }
        if from == to || table.is_zst(from) || table.is_indirect(from) {
            return Err(value);
        }
        let Some(from_size) = value::size_of(table, from).filter(|&s| s > 1) else {
            return Err(value);
        };
        let Some(from_kind) = reinterp_scalar_kind(table, from) else {
            return Err(value);
        };
        // Same-width reinterpretation only needs byte-view conversion when pure numeric
        // scalar representations diverge across float <-> integer bits (`&[f32]` <-> `&[u32]`,
        // `&[f64]` <-> `&[u64]`). Thin pointers, references, `fn` pointers, and same-domain
        // signedness casts fall through to `cast_pointer` (`pod_view` / `byte_sign`).
        let is_ptr_or_fn = |ty: TypeId| {
            matches!(
                value::kind(table, ty),
                Some(
                    TypeKind::RawPointer { .. }
                        | TypeKind::Reference { .. }
                        | TypeKind::FnPtr { .. }
                )
            )
        };
        if from_size == to_size
            && (from_kind.starts_with('f') == to_kind.starts_with('f')
                || is_ptr_or_fn(from)
                || is_ptr_or_fn(to))
        {
            return Err(value);
        }
        let raw_byte_derefs = self.plans.byte_views.raw_byte_derefs();
        let mut ptr_expr = value;
        for _ in 0..unwrap_arrays {
            ptr_expr = if matches!(&ptr_expr, Expr::Array(_)) && !raw_byte_derefs {
                ptr::slot(ptr_expr, jsast::num(0))
            } else {
                match super::super::ptr::unwrap_rt_box(super::super::ptr::unwrap_offset_cond(
                    ptr_expr,
                )) {
                    Ok((prefix, inner)) if matches!(&inner, Expr::Array(_)) || !raw_byte_derefs => {
                        super::super::ptr::sequenced_vec(prefix, ptr::slot(inner, jsast::num(0)))
                    }
                    Ok((prefix, inner)) => shim_call(
                        ShimHelper::Unwindow,
                        vec![super::super::ptr::sequenced_vec(
                            prefix,
                            shim_call(ShimHelper::Box, vec![inner]),
                        )],
                    ),
                    Err(other) => match unwrap_plain_slot_literal(other) {
                        Ok((prefix, inner))
                            if matches!(&inner, Expr::Array(_)) || !raw_byte_derefs =>
                        {
                            super::super::ptr::sequenced_vec(
                                prefix,
                                ptr::slot(inner, jsast::num(0)),
                            )
                        }
                        Ok((prefix, inner)) => shim_call(
                            ShimHelper::Unwindow,
                            vec![super::super::ptr::sequenced_vec(
                                prefix,
                                ptr::slot(jsast::array(vec![inner]), jsast::num(0)),
                            )],
                        ),
                        Err(other) => shim_call(ShimHelper::Unwindow, vec![other]),
                    },
                }
            };
        }
        let scaled = shim_call(
            ShimHelper::ScaleScalar,
            vec![
                ptr_expr,
                jsast::num(from_size as f64),
                jsast::string(from_kind),
            ],
        );
        Ok(shim_call(
            ShimHelper::UnscaleScalar,
            vec![
                scaled,
                jsast::num(to_size as f64),
                self.zero_factory(to),
                jsast::string(to_kind),
            ],
        ))
    }

    /// The pointer coercions, told apart by their two types (`rvalue.rs:601-668`).
    fn pointer_coercion(&mut self, from_ty: TypeId, to_ty: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let from_kind = value::kind(table, from_ty);
        let to_kind = value::kind(table, to_ty);
        match (from_kind, to_kind) {
            // `ReifyFnPointer`: the function item itself, by name. The *operand* cannot say which
            // one — a `FnDef` is zero-sized, so its value is `undefined` — and neither can `def`,
            // which may be a trait method the impl resolves. The type table carries the resolved
            // instance for this cast.
            (
                Some(TypeKind::FnDef {
                    instance: Some(instance),
                    ..
                }),
                Some(TypeKind::FnPtr { .. }),
            ) => Ok(jsast::id(
                self.interns
                    .str(instance.link_name)
                    .unwrap_or("")
                    .to_owned(),
            )),
            (Some(TypeKind::FnDef { .. }), Some(TypeKind::FnPtr { .. })) => Err(decline(
                OpClass::Cast,
                "a `fn` pointer to a function item that does not resolve to one instance",
            )),
            // `ClosureFnPointer`: the `FnOnce::call_once` shim of the closure, which takes the
            // environment as its first parameter. Only a non-capturing closure coerces, so that
            // environment is zero-sized and `undefined` is the whole of it — but it still occupies
            // a parameter slot, so the coercion wraps the shim to pass that `undefined` back in.
            (
                Some(TypeKind::Closure {
                    fn_pointer_shim: Some(shim),
                    ..
                }),
                Some(TypeKind::FnPtr { sig }),
            ) => {
                let target = jsast::id(
                    self.interned_str(
                        shim.link_name,
                        OpClass::Cast,
                        "closure fn-pointer shim link name",
                    )?
                    .to_owned(),
                );
                let arity = self
                    .interns
                    .sig(*sig)
                    .map(|descriptor| descriptor.inputs.len())
                    .unwrap_or_default();
                let params: Vec<String> = (0..arity).map(|index| format!("$a{index}")).collect();
                let mut arguments = vec![jsast::undefined()];
                arguments.extend(params.iter().cloned().map(jsast::id));
                Ok(jsast::arrow(params, jsast::call(target, arguments)))
            }
            (Some(TypeKind::Closure { .. }), Some(TypeKind::FnPtr { .. })) => Err(decline(
                OpClass::Cast,
                "a closure coerced to a `fn` pointer whose `call_once` shim the type table does \
                 not record",
            )),
            (
                Some(TypeKind::RawPointer {
                    pointee: from_pointee,
                    ..
                }),
                Some(TypeKind::RawPointer {
                    pointee: to_pointee,
                    ..
                }),
            ) if from_pointee == to_pointee => {
                if let Some(converted) = self.cast_str_ptr(from_ty, to_ty, value.clone()) {
                    return converted;
                }
                Ok(value)
            }
            (
                Some(TypeKind::RawPointer {
                    pointee: from_pointee,
                    ..
                }),
                Some(TypeKind::RawPointer {
                    pointee: to_pointee,
                    ..
                }),
            ) if matches!(
                (value::kind(table, *from_pointee), value::kind(table, *to_pointee)),
                (Some(TypeKind::Array { element, .. }), Some(_)) if table.peeled(*element) == table.peeled(*to_pointee)
            ) =>
            {
                // `ArrayToPointer`.
                Ok(ptr::slot(ptr::slot_element(value), jsast::num(0)))
            }
            _ => self.coerce_unsized(value, from_ty, to_ty),
        }
    }

    /// `Unsize` (`unsize.rs::coerce_unsized`), without the rows that need a vtable name.
    fn coerce_unsized(&mut self, value: Expr, from_ty: TypeId, to_ty: TypeId) -> Res<Expr> {
        self.coerce_unsized_with(value, from_ty, to_ty, false)
    }

    fn coerce_unsized_with(
        &mut self,
        value: Expr,
        from_ty: TypeId,
        to_ty: TypeId,
        from_unboxed_box: bool,
    ) -> Res<Expr> {
        let table = self.table;
        if let Some(res) = self.try_coerce_rcfree_unsized(value.clone(), from_ty, to_ty) {
            return res;
        }
        if self.plans.heap.native_rc_enabled()
            && (self.plans.heap.is_native_rc_ty(table, from_ty)
                || self.plans.heap.is_native_weak_ty(table, from_ty))
        {
            if let Some(res) = self.try_coerce_native_rc_unsized(value.clone(), from_ty, to_ty) {
                return res;
            }
        }
        let from_kind = value::kind(table, from_ty);
        let to_kind = value::kind(table, to_ty);
        match (from_kind, to_kind) {
            (
                Some(TypeKind::Reference {
                    pointee: source,
                    mutable: false,
                }),
                Some(TypeKind::Reference {
                    pointee: target,
                    mutable: false,
                }),
            ) if self.utf16_str_enabled()
                && crate::analysis::utf16_str::is_u16_slice_ty(table, *target)
                && crate::analysis::utf16_str::is_u16_array_ty(table, *source).is_some() =>
            {
                let len = crate::analysis::utf16_str::is_u16_array_ty(table, *source)
                    .expect("checked above");
                self.lower_utf16_array_ref_to_str(value, len)
            }
            (
                Some(
                    TypeKind::Reference {
                        pointee: source, ..
                    }
                    | TypeKind::RawPointer {
                        pointee: source, ..
                    },
                ),
                Some(
                    TypeKind::Reference {
                        pointee: target, ..
                    }
                    | TypeKind::RawPointer {
                        pointee: target, ..
                    },
                ),
            ) => {
                let raw = value::is_raw(table, from_ty);
                let (source, target) = (*source, *target);
                if table.unsized_tail(target).is_some() {
                    return self.fatten_tail(value, source, target);
                }
                let (source_tail, target_tail) = self.lockstep_tails(source, target)?;
                self.fatten_with(value, source_tail, target_tail, raw, from_unboxed_box)
            }
            (Some(TypeKind::Adt { .. }), Some(TypeKind::Adt { .. })) => {
                let unboxed_box = from_unboxed_box || self.heap().is_unboxed_box_ty(table, from_ty);
                let (Some(from_field), Some(to_field)) = (
                    table.transparent_field(from_ty),
                    table.transparent_field(to_ty),
                ) else {
                    return self.coerce_unsized_struct(value, from_ty, to_ty);
                };
                self.coerce_unsized_with(value, from_field.ty, to_field.ty, unboxed_box)
            }
            _ => Err(decline(
                OpClass::Unsize,
                "an unsizing coercion between types that are neither pointers nor structs",
            )),
        }
    }

    /// Lowers `&[u16; N] -> &[u16]` unsizing coercion to a bare JS UTF-16 `string` when
    /// `Utf16StrPlan` is active.
    fn lower_utf16_array_ref_to_str(&mut self, value: Expr, len: u64) -> Res<Expr> {
        if len == 0 {
            let pre = (!jsast::is_droppable(&value)).then_some(value);
            return Ok(super::super::ptr::sequenced(pre, jsast::string("")));
        }
        if let Expr::Array(elems) = value {
            if elems.len() as u64 == len
                && elems.len() <= 32
                && elems
                    .iter()
                    .all(|e| matches!(e, jsast::ArgOrElem::Value(_)))
            {
                let args: Vec<Expr> = elems
                    .into_iter()
                    .map(|e| match e {
                        jsast::ArgOrElem::Value(v) => v,
                        jsast::ArgOrElem::Spread(_) => unreachable!("checked above"),
                    })
                    .collect();
                return Ok(jsast::method_call(
                    jsast::id("String"),
                    "fromCharCode",
                    args,
                ));
            }
            return Ok(shim_call(
                ShimHelper::U16Key,
                vec![Expr::Array(elems), jsast::num(0), jsast::num(len as f64)],
            ));
        }
        if len == 1 {
            return Ok(jsast::method_call(
                jsast::id("String"),
                "fromCharCode",
                vec![jsast::index(value, jsast::num(0))],
            ));
        }
        if len <= 8 {
            let (setup, arr) = self.reread(value, &[]);
            let args = (0..len)
                .map(|i| jsast::index(arr.clone(), jsast::num(i as f64)))
                .collect();
            return Ok(super::super::ptr::sequenced(
                setup,
                jsast::method_call(jsast::id("String"), "fromCharCode", args),
            ));
        }
        Ok(shim_call(
            ShimHelper::U16Key,
            vec![value, jsast::num(0), jsast::num(len as f64)],
        ))
    }

    /// The struct row of `coerce_unsized`: `Adt<..>` to the same `Adt<..>` with one field
    /// coerced.
    fn coerce_unsized_struct(&mut self, value: Expr, from_ty: TypeId, to_ty: TypeId) -> Res<Expr> {
        let table = self.table;
        let (Some(from), Some(to)) = (
            table.get(table.peeled(from_ty)),
            table.get(table.peeled(to_ty)),
        ) else {
            return Err(decline(OpClass::Unsize, "unsize of unknown types"));
        };
        let (
            TypeKind::Adt {
                def: def_a,
                kind: AdtKind::Struct {
                    fields: fields_a, ..
                },
                ..
            },
            TypeKind::Adt {
                def: def_b,
                kind: AdtKind::Struct {
                    fields: fields_b, ..
                },
                ..
            },
        ) = (&from.kind, &to.kind)
        else {
            return Err(decline(OpClass::Unsize, "unsize between non-structs"));
        };
        if def_a != def_b {
            return Err(decline(
                OpClass::Unsize,
                "unsize between two different structs",
            ));
        }
        let (setup, mut operands) =
            OperandEvaluation::Materialize.capture(vec![value], |value| self.temp(value));
        let value = operands.pop().expect("one unsizing operand");
        let mut entries = Vec::with_capacity(fields_a.len());
        let mut coerced = false;
        for (field_a, field_b) in fields_a.iter().zip(fields_b) {
            let key = value::key_name(self.interns, field_a.key).unwrap_or_default();
            let read = jsast::member(value.clone(), key.clone());
            if field_a.ty == field_b.ty || table.is_zst(field_a.ty) {
                entries.push((key, read));
                continue;
            }
            if coerced {
                return Err(decline(
                    OpClass::Unsize,
                    "a struct with more than one field to unsize",
                ));
            }
            coerced = true;
            entries.push((key, self.coerce_unsized(read, field_a.ty, field_b.ty)?));
        }
        if coerced {
            Ok(Lowered::Value(setup, jsast::object(entries))
                .into_expr()
                .expect("operand captures are assignments"))
        } else {
            Err(decline(
                OpClass::Unsize,
                "cannot unsize a struct: no field of it changes type",
            ))
        }
    }

    /// `struct_lockstep_tails_for_codegen` over the table: walk both types down their last
    /// field until they differ.
    fn lockstep_tails(&self, source: TypeId, target: TypeId) -> Res<(TypeId, TypeId)> {
        let table = self.table;
        let (mut source, mut target) = (source, target);
        for _ in 0..16 {
            let step_pair = |a_id: TypeId, b_id: TypeId| -> Option<(TypeId, TypeId)> {
                let (a, b) = (table.get(a_id)?, table.get(b_id)?);
                match (&a.kind, &b.kind) {
                    (
                        TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        },
                        TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        },
                    ) if def_a == def_b => {
                        let fa = fa.last()?;
                        let fb = fb.last()?;
                        Some((fa.ty, fb.ty))
                    }
                    (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) if ta.len() == tb.len() => {
                        Some((*ta.last()?, *tb.last()?))
                    }
                    _ => None,
                }
            };
            // Step unpeeled first so `repr(transparent)` wrappers over ZST sized tails (e.g.
            // `ManuallyDrop<[Zst; 2]> -> ManuallyDrop<[Zst]>`, where the sized side has no
            // non-ZST field and therefore `js.transparent == None`) descend in lockstep.
            if let Some((next_source, next_target)) = step_pair(source, target) {
                source = next_source;
                target = next_target;
                continue;
            }
            let (peeled_source, peeled_target) = (table.peeled(source), table.peeled(target));
            if let Some((next_source, next_target)) = step_pair(peeled_source, peeled_target) {
                source = next_source;
                target = next_target;
                continue;
            }
            break;
        }
        Ok((source, target))
    }

    /// `unsize.rs::fatten_tail`.
    fn fatten_tail(&mut self, value: Expr, source: TypeId, target: TypeId) -> Res<Expr> {
        let table = self.table;
        let (source_tail, target_tail) = self.lockstep_tails(source, target)?;
        let meta = match (
            value::kind(table, source_tail),
            value::kind(table, target_tail),
        ) {
            (Some(TypeKind::Array { length, .. }), Some(TypeKind::Slice(_))) => {
                jsast::num(*length as f64)
            }
            (_, Some(TypeKind::Dynamic { principal, .. })) => {
                jsast::id(self.vtable_name(source_tail, *principal)?)
            }
            _ => {
                return Err(decline(
                    OpClass::Unsize,
                    "a struct tail unsizing that is not array to slice",
                ))
            }
        };

        Ok(ptr::fat_dyn(value, meta))
    }

    /// `unsize.rs::fatten`, without the `dyn` rows that need a vtable name.
    #[cfg(test)]
    pub(in crate::lower::js) fn fatten(
        &mut self,
        value: Expr,
        source: TypeId,
        target: TypeId,
        raw: bool,
    ) -> Res<Expr> {
        self.fatten_with(value, source, target, raw, false)
    }

    fn fatten_with(
        &mut self,
        value: Expr,
        source: TypeId,
        target: TypeId,
        raw: bool,
        from_unboxed_box: bool,
    ) -> Res<Expr> {
        let table = self.table;
        let raw_byte_derefs = self.plans.byte_views.raw_byte_derefs();
        match (value::kind(table, source), value::kind(table, target)) {
            (Some(TypeKind::Array { element, length }), Some(TypeKind::Slice(_))) => {
                let len = *length;
                if table.is_zst(*element) {
                    if len == 0 && !raw && matches!(&value, Expr::Array(items) if items.is_empty())
                    {
                        return Ok(self.empty_slice_expr(value, *element));
                    }
                    return Ok(shim_call(
                        ShimHelper::SliceFromParts,
                        vec![value, jsast::num(len as f64), jsast::num(0)],
                    ));
                }
                if len == 0 {
                    if !raw {
                        if let Some(layout) = self.soa_layout(*element) {
                            let pre = (!jsast::is_droppable(&value)).then_some(value);
                            return Ok(super::super::ptr::sequenced(
                                pre,
                                super::super::soa::empty_slice_expr(layout),
                            ));
                        }
                        if matches!(&value, Expr::Array(items) if items.is_empty()) {
                            return Ok(self.empty_slice_expr(value, *element));
                        }
                    } else if matches!(&value, Expr::Array(items) if items.is_empty())
                        && !raw_byte_derefs
                    {
                        return Ok(ptr::fat_slice(value, jsast::num(0), jsast::num(0)));
                    }
                    if matches!(value, Expr::Undefined) {
                        return Ok(shim_call(
                            ShimHelper::SliceFromParts,
                            vec![jsast::undefined(), jsast::num(0)],
                        ));
                    }
                    if let Expr::Num(n) = value {
                        if n > 0.0 && n < 4096.0 {
                            return Ok(shim_call(
                                ShimHelper::SliceFromParts,
                                vec![value, jsast::num(0)],
                            ));
                        }
                    }
                    return Ok(shim_call(
                        ShimHelper::UnwindowSlice,
                        vec![value, jsast::num(0)],
                    ));
                }
                if !raw {
                    return Ok(ptr::fat_slice(value, jsast::num(0), jsast::num(len as f64)));
                }
                // Unboxed `Box<[T; N]>` (`len > 0`) or fresh array/zero-offset slot literals
                // already hold a plain JS Array at `$o === 0`; skip `__rt.unwindow_slice`.
                if (from_unboxed_box && len > 0 && !raw_byte_derefs)
                    || (matches!(&value, Expr::Array(_)) && !raw_byte_derefs)
                {
                    return Ok(ptr::fat_slice(value, jsast::num(0), jsast::num(len as f64)));
                }
                let value = match super::super::ptr::unwrap_rt_box(
                    super::super::ptr::unwrap_offset_cond(value),
                ) {
                    Ok((prefix, inner)) if matches!(&inner, Expr::Array(_)) || !raw_byte_derefs => {
                        return Ok(super::super::ptr::sequenced_vec(
                            prefix,
                            ptr::fat_slice(inner, jsast::num(0), jsast::num(len as f64)),
                        ));
                    }
                    Ok((prefix, inner)) => super::super::ptr::sequenced_vec(
                        prefix,
                        shim_call(ShimHelper::Box, vec![inner]),
                    ),
                    Err(other) => match unwrap_plain_slot_literal(other) {
                        Ok((prefix, inner))
                            if matches!(&inner, Expr::Array(_)) || !raw_byte_derefs =>
                        {
                            return Ok(super::super::ptr::sequenced_vec(
                                prefix,
                                ptr::fat_slice(inner, jsast::num(0), jsast::num(len as f64)),
                            ));
                        }
                        Ok((prefix, inner)) => super::super::ptr::sequenced_vec(
                            prefix,
                            ptr::slot(jsast::array(vec![inner]), jsast::num(0)),
                        ),
                        Err(other) => other,
                    },
                };
                Ok(shim_call(
                    ShimHelper::UnwindowSlice,
                    vec![value, jsast::num(len as f64)],
                ))
            }
            (
                Some(TypeKind::Dynamic { principal: a, .. }),
                Some(TypeKind::Dynamic { principal: b, .. }),
            ) => {
                if a == b || b.is_none() {
                    return Ok(value);
                }
                // Which supertrait slot to read is `tcx.supertrait_vtable_slot`'s answer, and no
                // part of JIR-S records it.
                Err(decline(
                    OpClass::Unsize,
                    "a `dyn` upcast, which needs the supertrait vtable slot",
                ))
            }
            // `&T -> &dyn Trait`: the concrete value is the pointer, the vtable is the metadata.
            // The data half is the *reference*, even when the pointer being coerced is a raw one:
            // a vtable's entries take their receiver the way every other function does.
            (_, Some(TypeKind::Dynamic { principal, .. })) => {
                let meta = jsast::id(self.vtable_name(source, *principal)?);
                let value = if raw {
                    self.raw_to_ref_for_dyn_unsize(source, value, from_unboxed_box)
                } else {
                    value
                };
                Ok(ptr::fat_dyn(value, meta))
            }
            _ => Err(decline(
                OpClass::Unsize,
                "an unsizing coercion with no known row",
            )),
        }
    }

    /// Lowers the data half of a raw-pointer `T -> dyn Trait` unsizing coercion (`Box<T> ->
    /// Box<dyn Trait>`), collapsing ephemeral `__rt.array_ref(__rt.box(arr), n, es)` and untracked
    /// `{ $b: [arr], $o: 0 }` flat-array wrappers directly to `arr`.
    fn raw_to_ref_for_dyn_unsize(
        &mut self,
        source: TypeId,
        value: Expr,
        from_unboxed_box: bool,
    ) -> Expr {
        let raw_byte_derefs = self.plans.byte_views.raw_byte_derefs();
        if self.flat_array_shape(source).is_some() {
            if from_unboxed_box && !raw_byte_derefs {
                return value;
            }
            let value = match super::super::ptr::unwrap_rt_box(
                super::super::ptr::unwrap_offset_cond(value),
            ) {
                Ok((prefix, inner))
                    if !self.heap().ty_needs_box_tracking(self.table, source)
                        && (matches!(&inner, Expr::Array(_)) || !raw_byte_derefs) =>
                {
                    return super::super::ptr::sequenced_vec(prefix, inner);
                }
                Ok((prefix, inner)) => super::super::ptr::sequenced_vec(
                    prefix,
                    shim_call(ShimHelper::Box, vec![inner]),
                ),
                Err(other) => {
                    if !self.heap().ty_needs_box_tracking(self.table, source) {
                        match unwrap_plain_slot_literal(other) {
                            Ok((prefix, inner))
                                if matches!(&inner, Expr::Array(_)) || !raw_byte_derefs =>
                            {
                                return super::super::ptr::sequenced_vec(prefix, inner);
                            }
                            Ok((prefix, inner)) => super::super::ptr::sequenced_vec(
                                prefix,
                                ptr::slot(jsast::array(vec![inner]), jsast::num(0)),
                            ),
                            Err(other) => other,
                        }
                    } else {
                        other
                    }
                }
            };
            return self.raw_to_ref(source, value);
        }
        self.raw_to_ref(source, value)
    }

    /// Lowers a literal empty-array slice unsizing (`&[] -> &[T]`) without per-call empty buffer
    /// allocations.
    fn empty_slice_expr(&mut self, value: Expr, element: TypeId) -> Expr {
        let can_hoist = self.opts.is_optimized()
            && !self.plans.items.is_empty()
            && self
                .table
                .get(self.table.peeled(element))
                .and_then(|d| d.layout.align())
                .unwrap_or(1)
                <= 16;
        match value {
            Expr::Array(ref items) if items.is_empty() => {
                if can_hoist {
                    self.hoisted_empty_slice()
                } else {
                    ptr::fat_slice(value, jsast::num(0), jsast::num(0))
                }
            }
            Expr::Array(_) | Expr::Object(_) => ptr::fat_slice(value, jsast::num(0), jsast::num(0)),
            other => shim_call(ShimHelper::UnwindowSlice, vec![other, jsast::num(0)]),
        }
    }

    fn hoisted_empty_slice(&mut self) -> Expr {
        const NAME: &str = "$es_esl";
        self.state
            .hoisted_consts
            .entry(mires_object::item::JsName::new(NAME.to_owned()))
            .or_insert_with(|| {
                ptr::fat_slice(jsast::array(Vec::new()), jsast::num(0), jsast::num(0))
            });
        jsast::id(NAME)
    }

    /// Returns `true` iff `src_val` (at unsigned 32-bit `from_ty`, lowered as `value`) is
    /// guaranteed to already hold a canonical unsigned 32-bit JS number in `[0, u32::MAX]` (not
    /// a `Word32` signed `i32`, not an `smi_u32_field`, and not a potentially `Double`-typed
    /// generic object field), so `u32 as usize` can elide the redundant inner `>>> 0`.
    fn is_known_canonical_u32(
        &self,
        src_val: Option<ValueId>,
        from_ty: TypeId,
        value: &Expr,
    ) -> bool {
        // Object field reads (`o.x`) may hold signed `smi_u32_fields` or V8 `Double` fields that
        // benefit from `>>> 0` narrowing before indexing.
        if matches!(value, Expr::Member(..)) {
            return false;
        }
        let Some(v) = src_val else {
            return false;
        };
        if self.is_word32_u32(v) {
            return false;
        }
        if self.is_smi_i31_u32(v) {
            return true;
        }
        let mut cur = v;
        let mut saw_non_zero_u32 = is_nonzero_u32_ty(self.table, from_ty);
        for _ in 0..8 {
            if self.is_word32_u32(cur) {
                return false;
            }
            if self.is_smi_i31_u32(cur) {
                return true;
            }
            if let Ok(cty) = self.ty_of(cur) {
                if is_nonzero_u32_ty(self.table, cty) {
                    saw_non_zero_u32 = true;
                }
            }
            let Some(def) = self.def_of(cur) else {
                // Function parameter of `NonZeroU32` (not `Word32`, not object field): canonical
                // unsigned `1..=u32::MAX`.
                return saw_non_zero_u32 && self.func.params().contains(&cur);
            };
            match &def.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => cur = *inner,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                } => return true,
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecLen
                            | StandardOperation::StringLen
                            | StandardOperation::NativeStrLen
                            | StandardOperation::StrLen,
                        ),
                    ..
                } => return true,
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::Len { .. }
                            | mires_jir_ssa::repr::NativeVecAction::Capacity { .. }
                    ) =>
                {
                    return true;
                }
                OpKind::SoaVec(soa)
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                    ) =>
                {
                    return true;
                }
                OpKind::Field {
                    base,
                    variant: Some(_),
                    ..
                } => {
                    let base_zero_niche = self.ty_of(*base).ok().is_some_and(|bty| {
                        matches!(
                            self.table.enum_repr(self.table.peeled(bty)),
                            Some(EnumRepr::Specialized(
                                SpecializedEnumRepr::ZeroNicheU32 { .. }
                            ))
                        )
                    });
                    if base_zero_niche && !self.is_word32_u32(*base) {
                        return true;
                    }
                    return false;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => {
                    // Transparent single-field wrapper peel (e.g. `NonZeroU32::get()` /
                    // `NodeId(NonZeroU32)`): keep chasing only when the wrapper is transparent.
                    let is_transparent = self.ty_of(*base).ok().is_some_and(|bty| {
                        self.table.peeled(bty) != bty || is_nonzero_u32_ty(self.table, bty)
                    });
                    if is_transparent {
                        cur = *base;
                    } else {
                        return false;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    from,
                    ..
                } => {
                    return matches!(
                        self.table.int_info(*from),
                        Some((false, bits)) if bits < 32
                    );
                }
                _ => return false,
            }
        }
        false
    }

    #[cfg(test)]
    pub(super) fn int_to_int(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        norm: U32Norm,
    ) -> Res<Expr> {
        self.int_to_int_with_val(from_ty, to_ty, value, None, norm)
    }

    fn int_to_int_with_val(
        &self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
        src_val: Option<ValueId>,
        norm: U32Norm,
    ) -> Res<Expr> {
        let table = self.table;
        let int32_wrap = norm.uses_i32_wrap();
        if value::is_char(table, to_ty) {
            return Ok(value);
        }
        let Some((signed, bits)) = table.int_info(to_ty) else {
            return Err(decline(OpClass::Cast, "IntToInt into a non-integer"));
        };
        let to_repr = table.int_repr(to_ty);
        if value::is_bool(table, from_ty) {
            return Ok(match to_repr {
                IntRepr::BigInt => jsast::cond(value, jsast::bigint(1), jsast::bigint(0)),
                IntRepr::Number => match value {
                    Expr::Bool(b) => jsast::num(if b { 1 } else { 0 }),
                    // Emit branchless `cond | 0` (V8 TurboFan lowers comparisons to `cset` and
                    // boolean locals to inline Oddball `ToInt32`, avoiding both ternary branches
                    // and `ToNumber` builtin calls while guaranteeing a signed `Int32` Smi `0`/`1`).
                    other => jsast::i32_wrap(other),
                },
            });
        }
        Ok(match (table.int_repr(from_ty), to_repr) {
            (IntRepr::Number, IntRepr::Number) => {
                if let Some((from_signed, from_bits)) = table.int_info(from_ty) {
                    // Narrower unsigned types (`u8`, `u16`) and all signed `<= 32`-bit types are
                    // already V8 Smi / Int32 values, so lossless casts need no mask. Keep `>>> 0`
                    // on non-`int32_wrap` 32-bit unsigned-to-unsigned casts (`u32 as usize`) for
                    // generic object fields / signed `Word32` carriers, but elide it when the
                    // source is already a canonical unsigned 32-bit value (`NonZeroU32`,
                    // `ZeroNicheU32`, `SmiI31`, slice/Vec/String length).
                    let lossless = (!from_signed
                        && !signed
                        && (from_bits < bits
                            || (from_bits == 32 && int32_wrap)
                            || (from_bits == 32
                                && bits == 32
                                && self.is_known_canonical_u32(src_val, from_ty, &value))))
                        || (from_signed && signed && from_bits <= bits)
                        || (!from_signed && signed && from_bits < bits)
                        || (int32_wrap && from_signed && !signed && from_bits <= 32 && bits == 32);
                    if lossless {
                        return Ok(value);
                    }
                }
                if int32_wrap && !signed && bits == 32 {
                    value::simplify_i32_wrap(value)
                } else {
                    mask_ty(table, to_ty, value)
                }
            }
            (IntRepr::Number, IntRepr::BigInt) => {
                if let Some((from_signed, from_bits)) = table.int_info(from_ty) {
                    if !from_signed && from_bits <= 32 {
                        return Ok(jsast::to_bigint(value::simplify_u32_wrap(value)));
                    }
                    if from_signed && signed && from_bits <= 32 {
                        return Ok(jsast::to_bigint(value::simplify_i32_wrap(value)));
                    }
                }
                jsast::bigint_mask(signed, bits, jsast::to_bigint(value))
            }
            (IntRepr::BigInt, IntRepr::BigInt) => {
                if let Some((from_signed, from_bits)) = table.int_info(from_ty) {
                    let lossless = (from_signed == signed && from_bits <= bits)
                        || (!from_signed && signed && from_bits < bits);
                    if lossless {
                        return Ok(value);
                    }
                }
                jsast::bigint_mask(signed, bits, value)
            }
            (IntRepr::BigInt, IntRepr::Number) => {
                let mask_signed = signed || (int32_wrap && bits == 32);
                jsast::to_number(jsast::bigint_mask(mask_signed, bits, value))
            }
        })
    }

    /// A float to integer cast (`rvalue.rs::codegen_float_to_int`).
    fn float_to_int(&mut self, to_ty: TypeId, value: Expr) -> Res<Expr> {
        let Some((signed, bits)) = self.table.int_info(to_ty) else {
            return Err(decline(OpClass::Cast, "FloatToInt into a non-integer"));
        };
        Ok(match self.table.int_repr(to_ty) {
            IntRepr::BigInt => shim_call(
                ShimHelper::F2iBig,
                vec![value, jsast::num(bits), jsast::boolean(signed)],
            ),
            IntRepr::Number => {
                let (min, max) = if signed {
                    (
                        -(2f64.powi(bits as i32 - 1)),
                        2f64.powi(bits as i32 - 1) - 1.0,
                    )
                } else {
                    (0.0, 2f64.powi(bits as i32) - 1.0)
                };
                if self.opts.is_optimized() {
                    let mut setup = Vec::new();
                    let x = self.bind_atom(&mut setup, value);
                    let inline = if signed {
                        jsast::cond(
                            jsast::binary(JsBinOp::Le, x.to_expr(), jsast::num(min)),
                            jsast::num(min),
                            jsast::cond(
                                jsast::binary(JsBinOp::Ge, x.to_expr(), jsast::num(max)),
                                jsast::num(max),
                                jsast::i32_wrap(x.into_expr()),
                            ),
                        )
                    } else {
                        let trunc = if bits == 32 {
                            jsast::u32_wrap(x.to_expr())
                        } else {
                            jsast::i32_wrap(x.to_expr())
                        };
                        jsast::cond(
                            jsast::binary(JsBinOp::Ge, x.to_expr(), jsast::num(max)),
                            jsast::num(max),
                            jsast::cond(
                                jsast::binary(JsBinOp::Gt, x.into_expr(), jsast::num(0.0)),
                                trunc,
                                jsast::num(0.0),
                            ),
                        )
                    };
                    Lowered::Value(setup, inline)
                        .into_expr()
                        .expect("operand captures are assignments")
                } else {
                    shim_call(
                        ShimHelper::F2i,
                        vec![value, jsast::num(min), jsast::num(max)],
                    )
                }
            }
        })
    }

    /// Lowers a `Cast` whose destination is a 64-bit integer `(lo, hi)` pair.
    pub(in super::super) fn i64_cast_pair_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
    ) -> Res<FreshPair> {
        let table = self.table;
        let to_signed = super::super::i64_pair::i64_signedness(table, to_ty).unwrap_or(false);
        match kind {
            CastKind::IntToInt => {
                if self.is_i64_pair_value(operand) {
                    return Ok(FreshPair::settled(self.pair_of(operand)?));
                }
                if self.is_i64_ty(from_ty) {
                    let src = self.expr_of(operand)?;
                    return Ok(FreshPair::settled(
                        BigIntExpr::from_bigint(src).materialize_and_unpack(self, stmts),
                    ));
                }
                let is_bool = value::is_bool(table, from_ty);
                let (from_signed, from_bits) = table.int_info(from_ty).unwrap_or((false, 32));
                let src = if !is_bool
                    && !from_signed
                    && from_bits == 32
                    && table.int_repr(from_ty) == IntRepr::Number
                {
                    self.bit32_of(operand)?
                } else {
                    self.expr_of(operand)?
                };
                Ok(FreshPair::settled(
                    super::super::i64_pair::cast_to_i64_pair(
                        self,
                        stmts,
                        from_signed,
                        is_bool,
                        from_bits == 128,
                        src,
                    ),
                ))
            }
            CastKind::FloatToInt => {
                let src = self.expr_of(operand)?;
                Ok(super::super::i64_pair::float_to_i64_pair(
                    self, stmts, to_signed, src,
                ))
            }
            CastKind::Transmute => {
                if self.is_bigint_native(operand) {
                    let src = self.expr_of(operand)?;
                    return Ok(FreshPair::settled(
                        BigIntExpr::from_bigint(src).materialize_and_unpack(self, stmts),
                    ));
                }
                if let Some(pair) =
                    self.try_fold_byte_splat_to_i64_pair(stmts, from_ty, to_ty, operand)?
                {
                    return Ok(FreshPair::settled(pair));
                }
                self.transmute_to_i64_pair(stmts, from_ty, to_ty, operand)
            }
            CastKind::PointerExposeProvenance => {
                let operand_expr = self.expr_of(operand)?;
                let expr = self.cast(kind, from_ty, to_ty, operand_expr)?;
                Ok(FreshPair::settled(
                    BigIntExpr::from_bigint(expr).materialize_and_unpack(self, stmts),
                ))
            }
            CastKind::Subtype => {
                if self.is_i64_pair_value(operand) {
                    Ok(FreshPair::settled(self.pair_of(operand)?))
                } else {
                    let src = self.expr_of(operand)?;
                    Ok(FreshPair::settled(
                        BigIntExpr::from_bigint(src).materialize_and_unpack(self, stmts),
                    ))
                }
            }
            _ => Err(decline(
                OpClass::Cast,
                format!("unsupported cast `{kind:?}` into `i64`/`u64`"),
            )),
        }
    }

    /// Lowers a `Cast` whose source is a 64-bit integer `(lo, hi)` pair and whose destination is
    /// NOT a 64-bit integer `(lo, hi)` pair.
    pub(in super::super) fn i64_cast_expr_stmts(
        &mut self,
        stmts: &mut Vec<Stmt>,
        kind: CastKind,
        from_ty: TypeId,
        to_ty: TypeId,
        operand: ValueId,
        result: ValueId,
    ) -> Res<Expr> {
        let table = self.table;
        let from_signed = super::super::i64_pair::i64_signedness(table, from_ty).unwrap_or(false);
        match kind {
            CastKind::IntToInt => {
                let pair = self.pair_of(operand)?;
                if value::is_char(table, to_ty) {
                    return Ok(pair.lo.into_expr());
                }
                let Some((signed, bits)) = table.int_info(to_ty) else {
                    return Err(decline(OpClass::Cast, "IntToInt into a non-integer"));
                };
                if table.int_repr(to_ty) == IntRepr::Number {
                    let lo = pair.lo.into_expr();
                    if !signed && bits == 32 && self.uses_i32_wrap(result) {
                        Ok(lo)
                    } else {
                        Ok(mask(IntRepr::Number, signed, bits, lo))
                    }
                } else if bits == 64 {
                    Ok(pair.into_bigint(signed).into_expr())
                } else if !from_signed || signed {
                    Ok(pair.into_bigint(from_signed).into_expr())
                } else {
                    Ok(jsast::bigint_mask(
                        signed,
                        bits,
                        pair.into_bigint(from_signed).into_expr(),
                    ))
                }
            }
            CastKind::IntToFloat => {
                let pair = self.pair_of(operand)?;
                let float_bits = value::float_bits(table, to_ty).unwrap_or(64);
                Ok(super::super::i64_pair::i64_pair_to_float(
                    from_signed,
                    float_bits,
                    pair,
                ))
            }
            CastKind::Transmute => {
                if let Some(to_signed) = super::super::i64_pair::i64_signedness(table, to_ty) {
                    let pair = self.pair_of(operand)?;
                    return Ok(pair.into_bigint(to_signed).into_expr());
                }
                self.transmute_from_i64_pair(stmts, from_ty, to_ty, operand)
            }
            CastKind::PointerWithExposedProvenance | CastKind::Subtype => {
                let operand_expr = self.expr_of(operand)?;
                self.cast(kind, from_ty, to_ty, operand_expr)
            }
            _ => Err(decline(
                OpClass::Cast,
                format!("unsupported cast `{kind:?}` from `i64`/`u64`"),
            )),
        }
    }
}

/// Returns `true` iff `ty` is a `NonZero<u32>` / `ty::Pat(u32)` or transparent wrapper chain
/// passing through a `TypeKind::Pattern` around unsigned 32-bit `u32`.
fn is_nonzero_u32_ty(table: &TypeTable, mut ty: TypeId) -> bool {
    let mut saw_pattern = false;
    for _ in 0..8 {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Pattern(inner) => {
                saw_pattern = true;
                ty = *inner;
            }
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            } => return saw_pattern,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let mut live = fields.iter().filter(|f| !table.is_zst(f.ty));
                let (Some(sole), None) = (live.next(), live.next()) else {
                    return false;
                };
                if sole.ty == ty {
                    return false;
                }
                ty = sole.ty;
            }
            _ => return false,
        }
    }
    false
}

/// Scalar view tag for cross-width multi-byte pointer reinterpretation via
/// `__rt.scale_scalar` / `__rt.unscale_scalar`. Thin pointers on the 32-bit target are
/// 4-byte unsigned words (`"u32"`), which enables `core::any::TypeId::hash`'s
/// `self.data.as_ptr().cast::<u64>().offset(1)` read.
fn reinterp_scalar_kind(table: &TypeTable, ty: TypeId) -> Option<&'static str> {
    match value::kind(table, ty)? {
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        } => Some("u16"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W16,
        } => Some("i16"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        } => Some("u32"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        } => Some("i32"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        } => Some("u64"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        } => Some("i64"),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W128,
        } => Some("u128"),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W128,
        } => Some("i128"),
        TypeKind::Float(FloatWidth::F32) => Some("f32"),
        TypeKind::Float(FloatWidth::F64) => Some("f64"),
        TypeKind::Char => Some("u32"),
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some("u32")
        }
        TypeKind::FnPtr { .. } => Some("u32"),
        _ => None,
    }
}

fn pack_bigint_array_expr_to_interleaved(src: Expr, len: usize) -> Expr {
    let a_id = jsast::id("$a");
    let o_id = jsast::id("$o");
    let i_id = jsast::id("$i");
    let e_id = jsast::id("$e");
    let (lo_expr, hi_expr) = BigIntExpr::from_bigint(e_id).unpack_to_pair().into_pair();
    let off = jsast::binary(JsBinOp::Shl, i_id.clone(), jsast::num(1.0));
    let body = vec![
        jsast::let_(
            "$o",
            jsast::new(jsast::id("Int32Array"), vec![jsast::num((len * 2) as f64)]),
        ),
        jsast::let_("$i", jsast::num(0.0)),
        jsast::while_(
            jsast::binary(JsBinOp::Lt, i_id.clone(), jsast::num(len as f64)),
            vec![
                jsast::let_(
                    "$e",
                    jsast::binary(
                        JsBinOp::Or,
                        jsast::index(a_id, i_id.clone()),
                        jsast::bigint(0u32),
                    ),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::index(o_id.clone(), off.clone()),
                    lo_expr,
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::index(
                        o_id.clone(),
                        jsast::binary(JsBinOp::BitOr, off, jsast::num(1.0)),
                    ),
                    hi_expr,
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("$i"),
                    jsast::i32_wrap(jsast::binary(JsBinOp::Add, i_id, jsast::num(1.0))),
                ),
            ],
        ),
        Stmt::Return(Some(o_id)),
    ];
    jsast::call(jsast::arrow_block(vec!["$a".to_owned()], body), vec![src])
}

fn pack_array_expr_to_flat_fields_obj(src: Expr, keys: &[String]) -> Expr {
    match src {
        Expr::Ident(_) => jsast::object(
            keys.iter()
                .enumerate()
                .map(|(i, k)| (k.clone(), jsast::index(src.clone(), jsast::num(i as f64))))
                .collect(),
        ),
        Expr::Array(elems)
            if elems.len() == keys.len()
                && elems
                    .iter()
                    .all(|e| matches!(e, jsast::ArgOrElem::Value(_))) =>
        {
            jsast::object(
                keys.iter()
                    .zip(elems)
                    .map(|(k, e)| match e {
                        jsast::ArgOrElem::Value(expr) => (k.clone(), expr),
                        jsast::ArgOrElem::Spread(_) => unreachable!("checked all Value above"),
                    })
                    .collect(),
            )
        }
        other => {
            let a_id = jsast::id("$a");
            let obj = jsast::object(
                keys.iter()
                    .enumerate()
                    .map(|(i, k)| (k.clone(), jsast::index(a_id.clone(), jsast::num(i as f64))))
                    .collect(),
            );
            jsast::call(jsast::arrow(vec!["$a".to_owned()], obj), vec![other])
        }
    }
}

/// If `expr` (optionally after a `Seq` setup) is a fresh plain zero-offset single-element slot
/// literal `{ $b: [inner], $o: 0 }`, returns `Ok((prefix, inner))`.
fn unwrap_plain_slot_literal(expr: Expr) -> Result<(Vec<Expr>, Expr), Expr> {
    let (prefix, tail) = super::super::ptr::peel_seq(expr);
    let matches_slot = if let Expr::Object(entries) = &tail {
        if entries.len() == 2 {
            let mut has_single_buf = false;
            let mut has_zero_off = false;
            for (k, v) in entries {
                if k.as_str() == ptr::PtrProp::Buf.as_str() {
                    if let Expr::Array(elems) = v {
                        if matches!(elems.as_slice(), [jsast::ArgOrElem::Value(_)]) {
                            has_single_buf = true;
                        }
                    }
                } else if k.as_str() == ptr::PtrProp::Off.as_str()
                    && matches!(v, Expr::Num(n) if *n == 0.0 && !n.is_sign_negative())
                {
                    has_zero_off = true;
                }
            }
            has_single_buf && has_zero_off
        } else {
            false
        }
    } else {
        false
    };
    if matches_slot {
        if let Expr::Object(entries) = tail {
            for (k, v) in entries {
                if k.as_str() == ptr::PtrProp::Buf.as_str() {
                    if let Expr::Array(mut elems) = v {
                        if let Some(jsast::ArgOrElem::Value(inner)) = elems.pop() {
                            return Ok((prefix, inner));
                        }
                    }
                }
            }
        }
        unreachable!("verified single-element $b array slot");
    }
    Err(super::super::ptr::sequenced_vec(prefix, tail))
}

#[cfg(test)]
mod bool_to_int_tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use mires_jsast::jsast::{self, BinOp, Expr};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::opts::Opts;

    use super::super::super::JsCx;
    use super::U32Norm;
    use crate::lower::plan::Plan;

    fn int_desc(id: TypeId, signed: bool, width: IntWidth, bytes: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, NonZeroU64::new(bytes).expect("non-zero")),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: bytes == 1,
                shape: mires_object::jir::types::JsShape::Int(IntFacts { signed, width }),
                is_freeze: false,
            },
        }
    }

    #[test]
    fn bool_to_number_emits_branchless_i32_wrap_and_keeps_bigint_ternary() {
        let t_bool = TypeId(1);
        let t_u8 = TypeId(2);
        let t_i32 = TypeId(3);
        let t_u32 = TypeId(4);
        let t_u64 = TypeId(5);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_bool,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });
        interns.intern_type(int_desc(t_u8, false, IntWidth::W8, 1));
        interns.intern_type(int_desc(t_i32, true, IntWidth::W32, 4));
        interns.intern_type(int_desc(t_u32, false, IntWidth::W32, 4));
        interns.intern_type(int_desc(t_u64, false, IntWidth::W64, 8));

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: t_u8,
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = Opts::default();
        let cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        for (target, norm) in [
            (t_u8, U32Norm::Unsigned),
            (t_i32, U32Norm::Int32Only),
            (t_u32, U32Norm::Unsigned),
            (t_u32, U32Norm::Int32Only),
            (t_u32, U32Norm::SmiI31),
        ] {
            let ident_cast = cx
                .int_to_int(t_bool, target, jsast::id("flag"), norm)
                .expect("bool -> number cast");
            assert_eq!(jsast::expr_to_string(&ident_cast), "flag | 0");

            let cmp = jsast::binary(BinOp::Lt, jsast::id("a"), jsast::id("b"));
            let cmp_cast = cx
                .int_to_int(t_bool, target, cmp, norm)
                .expect("cmp bool -> number cast");
            assert_eq!(jsast::expr_to_string(&cmp_cast), "a < b | 0");

            let true_cast = cx
                .int_to_int(t_bool, target, Expr::Bool(true), norm)
                .expect("true -> number cast");
            assert_eq!(jsast::expr_to_string(&true_cast), "1");

            let false_cast = cx
                .int_to_int(t_bool, target, Expr::Bool(false), norm)
                .expect("false -> number cast");
            assert_eq!(jsast::expr_to_string(&false_cast), "0");
        }

        // BigInt targets stay ES2018-safe ternary (`cond ? 1n : 0n`).
        let big_cast = cx
            .int_to_int(t_bool, t_u64, jsast::id("flag"), U32Norm::Unsigned)
            .expect("bool -> u64 cast");
        assert_eq!(jsast::expr_to_string(&big_cast), "flag ? 1n : 0n");
    }

    #[test]
    fn transmute_maybe_uninit_array_to_flat_fields_standalone_array() {
        use std::collections::BTreeMap;

        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, FloatWidth, JsShape, NominalAbi,
            PinnedBoundary, TransparentField,
        };

        use crate::lower::WholeProgramPlans;
        use crate::plan::flat_fields::{
            FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeafKind,
        };

        let t_unit = TypeId(1);
        let t_f64 = TypeId(2);
        let t_mu_f64 = TypeId(3);
        let t_arr_mu = TypeId(4);
        let t_arr_f64 = TypeId(5);
        let t_u8 = TypeId(6);
        let t_arr_u8 = TypeId(7);

        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_f64),
        });
        let mut mu_fields = IndexVec::new();
        mu_fields.push(FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("uninit")),
            ty: t_unit,
            offset: 0,
        });
        mu_fields.push(FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("value")),
            ty: t_f64,
            offset: 0,
        });
        let mu_name = interns.intern_str("MaybeUninit");
        interns.intern_type(TypeDescriptor {
            id: t_mu_f64,
            name: Some(mu_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![t_f64],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: mu_name,
                    fields: mu_fields,
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: true,
                transparent: Some(TransparentField {
                    field: FieldIdx(1),
                    ty: t_f64,
                }),
                peeled: t_f64,
                byte_element: false,
                shape: JsShape::Plain,
                is_freeze: false,
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_arr_mu,
            name: None,
            kind: TypeKind::Array {
                element: t_mu_f64,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_arr_mu)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_arr_f64,
            name: None,
            kind: TypeKind::Array {
                element: t_f64,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_arr_f64)
            },
        });
        interns.intern_type(int_desc(t_u8, false, IntWidth::W8, 1));
        interns.intern_type(TypeDescriptor {
            id: t_arr_u8,
            name: None,
            kind: TypeKind::Array {
                element: t_u8,
                length: 16,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_arr_u8)
            },
        });

        let mut entries = BTreeMap::new();
        entries.insert(
            t_arr_f64,
            FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
                elem_ty: t_f64,
                len: 2,
                elem_kind: FlatLeafKind::DirectScalar,
                keys: vec!["_0".to_owned(), "_1".to_owned()],
            }),
        );
        let ff_plan = FlatFieldsPlan::from_entries(entries);
        let items = BTreeMap::new();
        let drop_glue = crate::lower::js::host::DropGlueIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let call_retargets = crate::lower::CallRetargets::default();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            flat_fields: Some(&ff_plan),
            ..WholeProgramPlans::default()
        };

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 0,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: t_arr_f64,
        };
        let mut b = FuncBuilder::new(item_id, sig.clone());
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let plan = Plan::default();
        let name = JsName::from("f");
        let summary = ItemSummary::synthetic_available(name.clone(), Some(item_id));
        let body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
            });
        let opts = Opts::default().with_optimized();
        let input = crate::lower::LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: &call_retargets,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let cx = JsCx::for_raw_test(
            &func,
            &plan,
            &input,
            crate::lower::LoweringPhase::Final {
                abi: None,
                bigints: None,
            },
        );

        let ident_out = cx
            .try_transmute_flat_i64_array(t_arr_mu, t_arr_f64, &jsast::id("raw"))
            .expect("ok")
            .expect("converted");
        assert_eq!(
            jsast::expr_to_string(&ident_out),
            "{ _0: raw[0], _1: raw[1] }"
        );

        let arr_out = cx
            .try_transmute_flat_i64_array(
                t_arr_mu,
                t_arr_f64,
                &jsast::array(vec![jsast::id("x"), jsast::id("y")]),
            )
            .expect("ok")
            .expect("converted");
        assert_eq!(jsast::expr_to_string(&arr_out), "{ _0: x, _1: y }");

        let call_out = cx
            .try_transmute_flat_i64_array(
                t_arr_mu,
                t_arr_f64,
                &jsast::call(jsast::id("mk"), vec![]),
            )
            .expect("ok")
            .expect("converted");
        let call_js = jsast::expr_to_string(&call_out);
        assert!(
            call_js.contains("_0: $a[0]")
                && call_js.contains("_1: $a[1]")
                && call_js.contains("mk()"),
            "general expr must single-evaluate via IIFE:\n{call_js}"
        );

        let same_out = cx
            .try_transmute_flat_i64_array(t_arr_f64, t_arr_f64, &jsast::id("p"))
            .expect("ok")
            .expect("passthrough");
        assert_eq!(jsast::expr_to_string(&same_out), "p");

        assert!(
            cx.try_transmute_flat_i64_array(t_arr_u8, t_arr_f64, &jsast::id("bytes"))
                .is_err(),
            "mismatched [u8; 16] -> StandaloneArray transmute must decline fail-closed"
        );
    }

    fn build_nz_test_interns() -> (mires_object::jir::interns::Interns, TypeId, TypeId, TypeId) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, IntFacts,
            IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            SpecializedEnumRepr, StructMeta, TypeDescriptor, TypeKind, VariantDescriptor,
            VariantIdx,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_pat_u32 = TypeId(2);
        let t_nz_u32 = TypeId(3);
        let t_opt_nz = TypeId(4);
        let s_inner = interns.intern_str("0");
        let s_nz = interns.intern_str("NonZero");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let l4 = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
        let mk = |id, kind, peeled| {
            let mut js = JsFacts::plain(peeled);
            if peeled == t_u32 {
                js.shape = JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                });
            }
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: l4,
                js,
            }
        };
        interns.types.insert(mk(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            t_u32,
        ));
        interns
            .types
            .insert(mk(t_pat_u32, TypeKind::Pattern(t_u32), t_u32));
        interns.types.insert(mk(
            t_nz_u32,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nz,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: t_pat_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            t_u32,
        ));
        interns.types.insert(mk(
            t_opt_nz,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: vec![t_nz_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_nz_u32,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            t_opt_nz,
        ));
        interns.types.set_specialized_enum_repr(
            t_opt_nz,
            SpecializedEnumRepr::ZeroNicheU32 {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        );
        (interns, t_u32, t_nz_u32, t_opt_nz)
    }

    #[test]
    fn elides_redundant_u32_wrap_for_nonzero_u32_and_zero_niche_while_preserving_member_fields() {
        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, Body, CastKind, DefinitionId, ItemId, Signature,
        };
        use std::collections::BTreeMap;

        let (interns, t_u32, t_nz_u32, t_opt_nz) = build_nz_test_interns();
        let o = OriginId(0);

        let mut func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig: Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: Default::default(),
                },
                arguments: vec![t_nz_u32, t_opt_nz, t_u32],
                result: t_u32,
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::new(),
        };
        let push_v = |f: &mut Func, ty: TypeId| {
            f.values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: o,
            })
        };
        let p_nz = push_v(&mut func, t_nz_u32);
        let p_opt = push_v(&mut func, t_opt_nz);
        let p_raw = push_v(&mut func, t_u32);
        let v_nz_inner = push_v(&mut func, t_u32);
        let v_opt_some = push_v(&mut func, t_nz_u32);
        func.blocks.push(RBlock {
            params: vec![p_nz, p_opt, p_raw],
            plain_ops: vec![
                Op {
                    result: Some(v_nz_inner),
                    origin: o,
                    kind: OpKind::Field {
                        base: p_nz,
                        variant: None,
                        field: 0,
                    },
                },
                Op {
                    result: Some(v_opt_some),
                    origin: o,
                    kind: OpKind::Field {
                        base: p_opt,
                        variant: Some(1),
                        field: 0,
                    },
                },
            ],
            term: RTerm::Return(Some(p_raw)),
        });

        let plan = crate::lower::plan::Plan::default();
        let name = mires_object::item::JsName::new("test_nz".to_owned());
        let summary = ItemSummary::synthetic_available(name.clone(), Some(func.item));
        let body = Body::Function(mires_object::jir::semantic::FnBody {
            item: func.item,
            signature: func.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
        });
        let plans = crate::lower::WholeProgramPlans::default();
        let call_retargets = BTreeMap::new();
        let opts = Opts::default().with_optimized();
        let input = crate::lower::LowerInput {
            name: &name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: &call_retargets,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let mut cx = JsCx::for_raw_test(
            &func,
            &plan,
            &input,
            crate::lower::LoweringPhase::Final {
                abi: None,
                bigints: None,
            },
        );

        // 1. `NonZeroU32::get() as usize` elides redundant `>>> 0`.
        let nz_cast = cx
            .cast_with_norm_val(
                CastKind::IntToInt,
                t_u32,
                t_u32,
                jsast::id("id"),
                Some(v_nz_inner),
                U32Norm::Unsigned,
            )
            .unwrap();
        assert_eq!(jsast::expr_to_string(&nz_cast), "id");

        // 2. `Option<NonZeroU32>` (`ZeroNicheU32`) unwrap `as usize` elides redundant `>>> 0`.
        let opt_cast = cx
            .cast_with_norm_val(
                CastKind::IntToInt,
                t_nz_u32,
                t_u32,
                jsast::id("u"),
                Some(v_opt_some),
                U32Norm::Unsigned,
            )
            .unwrap();
        assert_eq!(jsast::expr_to_string(&opt_cast), "u");

        // 3. Generic object member field read MUST keep `>>> 0` (V8 narrowing + smi_u32 safety).
        let member_cast = cx
            .cast_with_norm_val(
                CastKind::IntToInt,
                t_u32,
                t_u32,
                jsast::member(jsast::id("node"), "next_z"),
                Some(v_nz_inner),
                U32Norm::Unsigned,
            )
            .unwrap();
        assert_eq!(jsast::expr_to_string(&member_cast), "node.next_z >>> 0");
    }

    #[test]
    fn fatten_flat_array_elides_array_ref_and_unwindow_slice_and_fails_closed() {
        use std::collections::{BTreeMap, BTreeSet};

        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
            PointerForm, RepresentationCandidate, StructMeta, TransparentField,
        };

        let mut interns = Interns::default();
        let t_u32 = TypeId(1);
        let t_arr1 = TypeId(2);
        let t_slice = TypeId(3);
        let t_dyn = TypeId(4);
        let t_raw_arr1 = TypeId(5);
        let t_raw_slice = TypeId(6);
        let t_box_arr1 = TypeId(7);
        let t_box_slice = TypeId(8);

        interns
            .types
            .insert(int_desc(t_u32, false, IntWidth::W32, 4));
        interns.types.insert(TypeDescriptor {
            id: t_arr1,
            name: None,
            kind: TypeKind::Array {
                element: t_u32,
                length: 1,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                is_freeze: true,
                ..JsFacts::plain(t_arr1)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice,
            name: None,
            kind: TypeKind::Slice(t_u32),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_slice),
        });
        let principal = DefinitionId {
            crate_id: 1,
            local_hash: 77,
        };
        interns.types.insert(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_dyn),
        });
        let mk_raw = |id: TypeId, pointee: TypeId, form: PointerForm| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(form),
                ..JsFacts::plain(id)
            },
        };
        interns
            .types
            .insert(mk_raw(t_raw_arr1, t_arr1, PointerForm::Thin));
        interns
            .types
            .insert(mk_raw(t_raw_slice, t_slice, PointerForm::FatSlice));

        let box_def = DefinitionId {
            crate_id: 1,
            local_hash: 88,
        };
        let box_name = interns.intern_str("Box");
        let ptr_key = interns.intern_str("ptr");
        let mk_box =
            |id: TypeId, pointee: TypeId, inner_raw: TypeId, form: PointerForm| TypeDescriptor {
                id,
                name: Some(box_name),
                kind: TypeKind::Adt {
                    def: box_def,
                    args: vec![pointee],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: box_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(ptr_key),
                            ty: inner_raw,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: mires_object::jir::types::StructCandidate::Box(
                                HeapAllocator::Global,
                            ),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    transparent: Some(TransparentField {
                        field: mires_object::jir::types::FieldIdx(0),
                        ty: inner_raw,
                    }),
                    shape: mires_object::jir::types::JsShape::Pointer(form),
                    ..JsFacts::plain(id)
                },
            };
        interns
            .types
            .insert(mk_box(t_box_arr1, t_arr1, t_raw_arr1, PointerForm::Thin));
        interns.types.insert(mk_box(
            t_box_slice,
            t_slice,
            t_raw_slice,
            PointerForm::FatSlice,
        ));
        assert_eq!(
            interns.types.get(t_box_arr1).map(|d| d.candidate()),
            Some(RepresentationCandidate::Box)
        );

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_u32,
                abi: AbiSignature::default(),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let plan = Plan::default();
        let name = JsName::new("test_fatten_array".to_owned());
        let summary = ItemSummary::synthetic_available(name.clone(), None);
        let body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: func.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
        let mut vtables = super::super::super::unsize::VtableIndex::new();
        vtables.insert(
            (
                t_arr1,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    principal,
                )),
            ),
            "vt_arr1".to_owned(),
        );

        let run_case = |byte_views: crate::analysis::byte_views::ByteViewPlan,
                        heap: &crate::analysis::heap::HeapPlan| {
            let plans = crate::lower::WholeProgramPlans {
                vtables: &vtables,
                byte_views,
                heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let call_retargets = BTreeMap::new();
            let opts = Opts::default().with_optimized();
            let input = crate::lower::LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let mut cx = JsCx::for_raw_test(
                &func,
                &plan,
                &input,
                crate::lower::LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
            );
            let rt_box_r = super::shim_call(super::ShimHelper::Box, vec![jsast::id("R")]);
            let dyn_expr = cx.fatten(rt_box_r.clone(), t_arr1, t_dyn, true).unwrap();
            let slice_from_box = cx.fatten(rt_box_r, t_arr1, t_slice, true).unwrap();
            let slice_from_unboxed = cx
                .coerce_unsized(jsast::id("R"), t_box_arr1, t_box_slice)
                .unwrap();
            let plain_slot = super::ptr::slot(jsast::array(vec![jsast::id("R")]), jsast::num(0));
            let dyn_from_slot = cx.fatten(plain_slot, t_arr1, t_dyn, true).unwrap();
            (
                jsast::expr_to_string(&dyn_expr),
                jsast::expr_to_string(&slice_from_box),
                jsast::expr_to_string(&slice_from_unboxed),
                jsast::expr_to_string(&dyn_from_slot),
            )
        };

        // Positive: clean `ElideScaleScalar` + unboxed `Box<[u32; 1]>` elides `__rt.array_ref`,
        // `__rt.box`, and `__rt.unwindow_slice`.
        let heap_unboxed = crate::analysis::heap::HeapPlan::default()
            .with_no_boxes()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
            .with_unboxed_box_types(BTreeSet::from([t_box_arr1]));
        let (dyn_fast, slice_fast, unboxed_fast, slot_fast) = run_case(
            crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            &heap_unboxed,
        );
        assert_eq!(dyn_fast, "{ $p: R, $m: vt_arr1 }");
        assert_eq!(slice_fast, "{ $b: R, $o: 0, $l: 1 }");
        assert_eq!(unboxed_fast, "{ $b: R, $o: 0, $l: 1 }");
        assert_eq!(slot_fast, "{ $p: R, $m: vt_arr1 }");

        // Negative (fail closed): `RawByteDerefs` + tracked box keeps `__rt.array_ref` and
        // `__rt.unwindow_slice` for non-literal `R`.
        let heap_tracked = crate::analysis::heap::HeapPlan::default();
        let (dyn_raw, slice_raw, unboxed_raw, slot_raw) = run_case(
            crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            &heap_tracked,
        );
        assert!(
            dyn_raw.contains("__rt.array_ref(__rt.box(R)"),
            "RawByteDerefs must fail closed and keep __rt.array_ref: {dyn_raw}"
        );
        assert!(
            slice_raw.contains("__rt.unwindow_slice("),
            "RawByteDerefs must fail closed and keep __rt.unwindow_slice: {slice_raw}"
        );
        assert!(
            unboxed_raw.contains("__rt.unwindow_slice("),
            "non-unboxed Box<[u32; 1]> must fail closed and keep __rt.unwindow_slice: {unboxed_raw}"
        );
        assert!(
            slot_raw.contains("__rt.array_ref("),
            "tracked plain slot under RawByteDerefs must keep __rt.array_ref: {slot_raw}"
        );
    }
}
