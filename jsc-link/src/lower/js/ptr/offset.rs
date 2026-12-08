//! Pointer arithmetic, comparison, address/copy lowering, ref/raw conversions, fat-slice
//! builders, and `unwindow` folding.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{OpKind, Proj, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, BUF, LEN, META, OFF, PTR};
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::semantic::{CallSemantic, CastKind, StandardOperation};
use rcgjs_object::jir::types::{IntWidth, TypeId, TypeKind};

use super::super::ast_util::is_zero_num;
use super::super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::super::{decline, match_shim_member, shim_call, JsCx, Res};
use super::cast::{type_fp, CAST_DEPTH};
use super::{
    is_non_object_literal, parse_slot_literal, peel_seq, peel_seq_ref, prop_access,
    ptr_addr_stride, sequenced, sequenced_vec, unwrap_offset_cond, unwrap_rt_box, FatSliceExpr,
    RawPtrExpr, RefExpr, ScaledSlotExpr, SlotExpr, SlotLiteralKind, WindowSlotExpr,
};

impl<'a> JsCx<'a> {
    /// `pointer.add(count)` (`ptr.rs::add`).
    pub fn ptr_add(&mut self, pointee: TypeId, pointer: Expr, count: Expr) -> Expr {
        self.ptr_add_raw(pointee, RawPtrExpr::from_expr(pointer), count)
            .into_expr()
    }

    fn ptr_add_raw(&mut self, pointee: TypeId, pointer: RawPtrExpr, count: Expr) -> RawPtrExpr {
        if count == jsast::num(0) {
            return pointer;
        }
        let size = size_of(self.table, pointee);
        if size == Some(0) {
            return pointer;
        }
        let count_nonzero_const = matches!(count, Expr::Num(n) if n != 0.0);
        let is_array = self.flat_array_shape(pointee).is_some();
        let keep_scale = size == Some(1) && !self.byte_views.elide_scale_scalar();
        let reads: &[&str] = if is_array {
            &[BUF, OFF, ptr::WINDOW]
        } else if keep_scale {
            &[BUF, OFF, ptr::SCALE]
        } else {
            &[BUF, OFF]
        };
        let (p_setup, pointer) = self.reread(pointer.into_expr(), reads);
        let (c_setup, count) = if count_nonzero_const {
            (None, count)
        } else {
            self.reread(count, &[])
        };
        let slot: RawPtrExpr = if is_array {
            let plain = SlotExpr::from_expr(pointer.clone()).offset_elements(count.clone());
            let win = WindowSlotExpr::from_expr(pointer.clone()).offset_windows(count.clone());
            RawPtrExpr::from_expr(jsast::cond(
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(pointer.clone()),
                    jsast::undefined(),
                ),
                win.into_expr(),
                plain.into_expr(),
            ))
        } else if keep_scale {
            ScaledSlotExpr::from_expr(pointer.clone())
                .offset_bytes(count.clone())
                .into_raw()
        } else {
            SlotExpr::from_expr(pointer.clone())
                .offset_elements(count.clone())
                .into_raw()
        };
        let result = if count_nonzero_const {
            slot.into_expr()
        } else {
            jsast::cond(
                jsast::binary(BinOp::StrictEq, count, jsast::num(0)),
                pointer,
                slot.into_expr(),
            )
        };
        let mut seq = Vec::new();
        if let Some(s) = p_setup {
            seq.push(s);
        }
        if let Some(s) = c_setup {
            seq.push(s);
        }
        RawPtrExpr::from_expr(sequenced_vec(seq, result))
    }

    /// `pointer.wrapping_add(count)` (`ptr.rs::wrapping_add`).
    pub fn ptr_wrapping_add(&mut self, pointee: TypeId, pointer: Expr, count: Expr) -> Expr {
        self.ptr_wrapping_add_raw(pointee, RawPtrExpr::from_expr(pointer), count)
            .into_expr()
    }

    fn ptr_wrapping_add_raw(
        &mut self,
        pointee: TypeId,
        pointer: RawPtrExpr,
        count: Expr,
    ) -> RawPtrExpr {
        if count == jsast::num(0) {
            return pointer;
        }
        let size = size_of(self.table, pointee).unwrap_or(1);
        if self.opts.is_optimized() && self.is_proven_zero_ptr_expr(pointer.as_expr()) && size > 0 {
            if size == 1 {
                return RawPtrExpr::from_expr(if self.is_definitely_number_expr(&count) {
                    count
                } else {
                    jsast::binary(BinOp::Mul, count, jsast::num(1))
                });
            }
            return RawPtrExpr::from_expr(jsast::binary(
                BinOp::Mul,
                count,
                jsast::num(size as f64),
            ));
        }
        if size > 0 && self.flat_array_shape(pointee).is_some() {
            let (p_setup, p) = self.reread(pointer.into_expr(), &[BUF, OFF, ptr::WINDOW]);
            let (c_setup, c) = self.reread(count, &[]);
            let is_win = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, p.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, p.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictNe,
                    ptr::slot_window(p.clone()),
                    jsast::undefined(),
                ),
            );
            let win_slot = WindowSlotExpr::from_expr(p.clone()).offset_windows(c.clone());
            let fallback = RawPtrExpr::from_expr(p).offset_wrapping(c, size);
            let mut seq = Vec::new();
            if let Some(s) = p_setup {
                seq.push(s);
            }
            if let Some(s) = c_setup {
                seq.push(s);
            }
            let res = jsast::cond(is_win, win_slot.into_expr(), fallback.into_expr());
            return RawPtrExpr::from_expr(sequenced_vec(seq, res));
        }
        pointer.offset_wrapping(count, size)
    }

    /// `a.offset_from(b)` (`ptr.rs::offset_from`).
    pub fn ptr_offset_from(&self, pointee: TypeId, lhs: Expr, rhs: Expr) -> Expr {
        if size_of(self.table, pointee) == Some(0) {
            return jsast::binary(BinOp::Sub, lhs, rhs);
        }
        RawPtrExpr::from_expr(lhs).offset_from(RawPtrExpr::from_expr(rhs))
    }

    /// `lhs == rhs` on two pointers (`ptr.rs::eq`).
    pub fn ptr_eq(&self, pointer_ty: TypeId, lhs: Expr, rhs: Expr) -> Expr {
        match value::pointee_of(self.table, pointer_ty) {
            Some(pointee)
                if matches!(value::kind(self.table, pointee), Some(TypeKind::Slice(_)))
                    || self.is_fat_str_ptr(pointer_ty) =>
            {
                FatSliceExpr::from_expr(lhs).eq(FatSliceExpr::from_expr(rhs))
            }
            Some(pointee)
                if matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Dynamic { .. })
                ) || self.table.unsized_tail(pointee).is_some() =>
            {
                RawPtrExpr::from_expr(lhs).fat_eq(RawPtrExpr::from_expr(rhs))
            }
            _ => RawPtrExpr::from_expr(lhs).eq(RawPtrExpr::from_expr(rhs)),
        }
    }

    /// `lhs < rhs` and its siblings on two pointers (`ptr.rs::cmp`).
    pub fn ptr_cmp(&self, pointer_ty: TypeId, op: BinOp, lhs: Expr, rhs: Expr) -> Expr {
        match value::pointee_of(self.table, pointer_ty) {
            Some(pointee)
                if matches!(value::kind(self.table, pointee), Some(TypeKind::Slice(_)))
                    || self.is_fat_str_ptr(pointer_ty) =>
            {
                let elem_size = match value::kind(self.table, pointee) {
                    Some(TypeKind::Slice(elem)) => size_of(self.table, *elem).unwrap_or(1),
                    _ => 1,
                };
                FatSliceExpr::from_expr(lhs).cmp(op, FatSliceExpr::from_expr(rhs), elem_size)
            }
            Some(pointee)
                if matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Dynamic { .. })
                ) || self.table.unsized_tail(pointee).is_some() =>
            {
                RawPtrExpr::from_expr(lhs).fat_cmp(op, RawPtrExpr::from_expr(rhs))
            }
            Some(pointee) => RawPtrExpr::from_expr(lhs).cmp(
                op,
                RawPtrExpr::from_expr(rhs),
                size_of(self.table, pointee).unwrap_or(1),
            ),
            None => RawPtrExpr::from_expr(lhs).cmp(op, RawPtrExpr::from_expr(rhs), 1),
        }
    }

    /// The address of `pointer` (`ptr.rs::addr`).
    pub fn ptr_addr(&self, pointee: TypeId, pointer: Expr) -> Expr {
        let stride = ptr_addr_stride(self.table, pointee);
        RawPtrExpr::from_expr(pointer).addr(stride)
    }

    /// Whether a single-element `copy`/`copy_nonoverlapping` for `pointee` can lower directly to
    /// an inline slot load/store (zero shim calls, zero slot-record allocations).
    pub(in super::super) fn can_inline_copy_one(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        heap.is_unregistered_typed_heap()
            && !heap.non_rc_raw_alloc_reachable
            && !self.byte_views.raw_byte_derefs()
            && self.byte_views.elide_scale_scalar()
            && !heap.needs_box_tracking(self.table, pointee)
            && !self.interns.contains_str("__proto__")
            && self.soa_layout(pointee).is_none()
            && is_slot_pointee(self.table, pointee)
            && self.flat_array_shape(pointee).is_none()
    }

    /// Lowers a single-element `copy`/`copy_nonoverlapping` whose `src` is a bare indirect
    /// reference (eliding `__rt.box`) directly into a clone + `deref_write` into `dst`.
    pub fn ptr_copy_one_from_ref(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src_ref: Expr,
    ) -> Res<Vec<Stmt>> {
        if self.table.is_zst(pointee) {
            return Ok(Vec::new());
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return Ok(self.soa_ptr_copy(layout, dst, src_ref, jsast::num(1), true));
        }
        let mut stmts = Vec::new();
        let src_val = if self.table.needs_clone(pointee) {
            let (bind, tmp) = self.temp(src_ref);
            stmts.push(bind);
            self.clone_value(pointee, tmp)
        } else {
            src_ref
        };
        let dst_expr = if matches!(dst, Expr::Ident(_))
            || matches!(unwrap_offset_cond(dst.clone()), Expr::Object(_))
        {
            dst
        } else {
            let (bind, id) = self.temp(dst);
            stmts.push(bind);
            id
        };
        stmts.extend(self.deref_write(pointee, dst_expr, src_val)?);
        Ok(stmts)
    }

    /// `ptr::copy`/`copy_nonoverlapping` as a statement (`ptr.rs::copy`).
    pub fn ptr_copy(
        &mut self,
        pointee: TypeId,
        dst: Expr,
        src: Expr,
        count: Expr,
        overlapping: bool,
        count_is_one: bool,
    ) -> Vec<Stmt> {
        if self.table.is_zst(pointee) {
            return Vec::new();
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_ptr_copy(layout, dst, src, count, count_is_one);
        }
        if (count_is_one || count == jsast::num(1)) && self.can_inline_copy_one(pointee) {
            let src_elem = SlotExpr::from_expr(src).read(self);
            let (mut dst_stmts, dst_target) = SlotExpr::from_expr(dst).element_target(self);
            if self.table.needs_clone(pointee) {
                let (bind, val) = self.temp(src_elem);
                let cloned = self.clone_value(pointee, val);
                let mut out = Vec::with_capacity(dst_stmts.len() + 2);
                out.push(bind);
                out.extend(dst_stmts);
                out.push(jsast::assign_stmt(dst_target, cloned));
                return out;
            }
            dst_stmts.push(jsast::assign_stmt(dst_target, src_elem));
            return dst_stmts;
        }
        let helper = if overlapping {
            ShimHelper::Copy
        } else {
            ShimHelper::CopyNonoverlapping
        };
        let mut args = vec![dst, src, count];
        if self.table.needs_clone(pointee) {
            args.push(jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                self.clone_value(pointee, jsast::id(CLONE_PARAM)),
            ));
            if self.can_direct_plain_store(pointee) {
                args.push(Expr::Bool(true));
            }
        }
        vec![jsast::expr_stmt(shim_call(helper, args))]
    }

    /// `&value as *const T` (`ptr.rs::ref_to_raw`).
    pub fn ref_to_raw(&self, pointee: TypeId, reference: Expr) -> Expr {
        self.ref_to_raw_typed(pointee, RefExpr::from_expr(reference))
            .into_expr()
    }

    fn ref_to_raw_typed(&self, pointee: TypeId, reference: RefExpr) -> RawPtrExpr {
        if self.soa_layout(pointee).is_some() {
            return RawPtrExpr::from_expr(reference.into_expr());
        }
        if self.table.unsized_tail(pointee).is_some() {
            return RawPtrExpr::from_expr(shim_call(
                ShimHelper::TailRaw,
                vec![reference.into_expr()],
            ));
        }
        if !is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return RawPtrExpr::from_expr(reference.into_expr());
        }
        reference.into_raw_indirect().into_raw()
    }

    /// `&*raw` (`ptr.rs::raw_to_ref`).
    pub fn raw_to_ref(&mut self, pointee: TypeId, raw: Expr) -> Expr {
        self.raw_to_ref_typed(pointee, RawPtrExpr::from_expr(raw))
            .into_expr()
    }

    fn raw_to_ref_typed(&mut self, pointee: TypeId, raw: RawPtrExpr) -> RefExpr {
        if self.soa_layout(pointee).is_some() {
            return RefExpr::from_expr(raw.into_expr());
        }
        if self.table.unsized_tail(pointee).is_some() {
            let heap = self.heap();
            if heap.is_unregistered_typed_heap()
                && !heap.raw_alloc_reachable
                && !heap.needs_box_tracking(self.table, pointee)
            {
                let rp_id = jsast::id("$rp");
                let s_id = jsast::id("$s");
                let is_obj = jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, s_id.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, s_id.clone()),
                        jsast::string("object"),
                    ),
                );
                let record = jsast::cond(
                    is_obj,
                    jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                    s_id,
                );
                return RefExpr::from_expr(jsast::call(
                    jsast::arrow_block(
                        vec!["$rp".to_owned()],
                        vec![
                            jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                            jsast::ret(jsast::object_of(vec![
                                (PTR, record),
                                (META, jsast::member(rp_id, META)),
                            ])),
                        ],
                    ),
                    vec![raw.into_expr()],
                ));
            }
            return RefExpr::from_expr(shim_call(ShimHelper::TailRef, vec![raw.into_expr()]));
        }
        if self.needs_byte_slice_ref() {
            if let Some(TypeKind::Slice(element)) =
                value::kind(self.table, self.table.peeled(pointee))
            {
                if let Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    signed,
                }) = value::kind(self.table, self.table.peeled(*element))
                {
                    return RefExpr::from_expr(
                        raw.into_fat_slice_unchecked()
                            .byte_slice_ref(*signed)
                            .into_expr(),
                    );
                }
            }
        }
        if !is_slot_pointee(self.table, pointee) || !self.table.is_indirect(pointee) {
            return RefExpr::from_expr(raw.into_expr());
        }
        if let Some((element, length)) = self.flat_array_shape(pointee) {
            return RefExpr::from_expr(self.raw_array_to_ref(
                pointee,
                element,
                length,
                raw.into_expr(),
            ));
        }
        // Homogeneous-byte indirect aggregates (e.g. `generic_array::GenericArray<u8, N>`) may
        // be dereferenced through `&mut *MaybeUninit<Self>::uninit().as_mut_ptr()` before their
        // bytes are written (`ArrayBuilder::iter_position`). Lazily materialize the aggregate
        // skeleton in the slot when reading `undefined` so downstream `box`/`pod_byte_view`
        // aliases the slot in place.
        if let Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
            self.classify_pod_byte_dag(pointee)
        {
            match unwrap_rt_box(unwrap_offset_cond(raw.into_expr())) {
                Ok((prefix, inner)) => return RefExpr::from_expr(sequenced_vec(prefix, inner)),
                Err(raw) => {
                    return RefExpr::from_expr(shim_call(ShimHelper::PodInitRef, vec![raw, dag]));
                }
            }
        }
        if let Some((_, _, dag)) = self.classify_pod_elem_dag_auto(pointee) {
            match unwrap_rt_box(unwrap_offset_cond(raw.into_expr())) {
                Ok((prefix, inner)) => return RefExpr::from_expr(sequenced_vec(prefix, inner)),
                Err(raw) => {
                    return RefExpr::from_expr(shim_call(ShimHelper::PodInitRef, vec![raw, dag]));
                }
            }
        }
        RefExpr::from_expr(raw.into_slot_unchecked().read(self))
    }

    /// The zero element factory `__rt.unscale`/`retype` take (`alloc_support.rs::zero_factory`).
    pub(in super::super) fn zero_factory(&self, ty: TypeId) -> Expr {
        match self.zero_value_for_heap(
            ty,
            self.heap().native_string_enabled,
            self.heap().native_vec_enabled,
        ) {
            Some(value) => jsast::arrow(Vec::new(), value),
            None => jsast::null(),
        }
    }

    /// The header factory `__rt.retype_rc` takes (`alloc_support.rs::header_factory`).
    pub(super) fn header_factory(&self, ty: TypeId) -> Expr {
        let table = self.table;
        let Some(tail) = table.unsized_tail(ty) else {
            return jsast::null();
        };
        let peeled = table.peeled(ty);
        let Some(fields) = table.adt_fields(peeled) else {
            return jsast::null();
        };
        let mut entries = Vec::new();
        for (index, field) in fields.iter().enumerate() {
            if index as u32 == tail.field || table.is_zst(field.ty) {
                continue;
            }
            let (Some(zero), Some(key)) = (
                self.zero_value_for_heap(
                    field.ty,
                    self.heap().native_string_enabled,
                    self.heap().native_vec_enabled,
                ),
                value::key_name(self.interns, field.key),
            ) else {
                return jsast::null();
            };
            entries.push((key, zero));
        }
        jsast::arrow(Vec::new(), jsast::object(entries))
    }

    /// A fat pointer built from its two halves (`ptr.rs::build_fat`).
    ///
    /// `AggregateKind::RawPtr` accepts any thin pointer as its data operand, so rustc's MIR
    /// optimizer routinely folds away intermediate `PtrToPtr` casts such as
    /// `*mut MaybeUninit<[T; N]> -> *mut MaybeUninit<T>` before building `*mut [MaybeUninit<T>]`.
    /// When `data_ty` is known, convert `data` from its actual pointee to the target data pointer's
    /// pointee through [`Self::cast_pointer`] before wrapping it in a slice, `str`, or thin result.
    pub fn build_fat(
        &mut self,
        pointee: TypeId,
        mutable: bool,
        data_ty: Option<TypeId>,
        data: Expr,
        meta: Expr,
    ) -> Res<Expr> {
        self.build_fat_for_value(None, None, pointee, mutable, data_ty, data, meta)
    }

    /// Per-SSA-value entry point for [`Self::build_fat`], enabling per-value chunk-slice windowing
    /// and SSA provenance checks on `data_val` when called from `OpKind::SliceView`.
    #[expect(
        clippy::too_many_arguments,
        reason = "extends build_fat with optional SSA result/data ValueIds without altering public signature"
    )]
    fn try_build_windowed_chunk_slice(
        &mut self,
        result_val: Option<ValueId>,
        data_val: Option<ValueId>,
        pointee: TypeId,
        element: TypeId,
        arr_elem: TypeId,
        length: u64,
        data: &Expr,
        meta: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        if !(self.opts.is_optimized()
            && length > 0
            && !self.byte_views.raw_byte_derefs()
            && !table.is_indirect(arr_elem)
            && !table.is_zst(arr_elem)
            && self.flat_array_shape(arr_elem).is_none())
        {
            return None;
        }
        let stays_windowed = match result_val {
            Some(seed) => self.chunk_slice_stays_windowed(seed, element),
            None => self.all_chunk_slices_stay_windowed(pointee, element),
        };
        if !stays_windowed {
            return None;
        }
        if let Some((prefix, buf, off)) = extract_window_slot(data, length) {
            let obj = jsast::object_of(vec![
                (BUF, buf),
                (OFF, off),
                (LEN, meta.clone()),
                (ptr::WINDOW, jsast::num(length as f64)),
            ]);
            return Some(sequenced_vec(prefix, obj));
        }
        if data_val
            .is_some_and(|dv| self.is_proven_windowed_chunk_ptr(dv, element, arr_elem, length))
        {
            let (setup, slot) = self.reread(data.clone(), &[BUF, OFF]);
            let obj = jsast::object_of(vec![
                (BUF, ptr::slot_buf(slot.clone())),
                (OFF, ptr::slot_off(slot)),
                (LEN, meta.clone()),
                (ptr::WINDOW, jsast::num(length as f64)),
            ]);
            return Some(sequenced(setup, obj));
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "extends build_fat with optional SSA result/data ValueIds without altering public signature"
    )]
    pub(in super::super) fn build_fat_for_value(
        &mut self,
        result_val: Option<ValueId>,
        data_val: Option<ValueId>,
        pointee: TypeId,
        mutable: bool,
        data_ty: Option<TypeId>,
        data: Expr,
        meta: Expr,
    ) -> Res<Expr> {
        let table = self.table;
        let data_is_mut_str = data_ty.is_some_and(|dt| self.is_fat_str_ptr(dt));
        let (from_pointee, data) = if data_is_mut_str {
            let u8_ty = table
                .descriptors()
                .iter()
                .find(|d| {
                    matches!(
                        d.kind,
                        TypeKind::Integer {
                            signed: false,
                            width: IntWidth::W8,
                        }
                    )
                })
                .map(|d| d.id);
            (
                u8_ty,
                FatSliceExpr::from_expr(data)
                    .into_data_slot(self)
                    .into_expr(),
            )
        } else {
            (data_ty.and_then(|ty| value::pointee_of(table, ty)), data)
        };
        let raw_data = |data: Expr| -> Expr {
            if let (Some(dt), Some(fp)) = (data_ty, from_pointee) {
                if matches!(value::kind(table, dt), Some(TypeKind::Reference { .. }))
                    && self.flat_array_shape(fp).is_none()
                    && !matches!(
                        value::kind(table, fp),
                        Some(TypeKind::Slice(_) | TypeKind::Str)
                    )
                {
                    return self.ref_to_raw(fp, data);
                }
            }
            data
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Dynamic { .. }) => Ok(ptr::fat_dyn(data, meta)),
            Some(TypeKind::Slice(element)) => {
                // Zero-sized elements are stored nowhere, so the record keeps the data pointer
                // itself as its `buf`: what `as_ptr` and every element pointer answer, exactly as
                // a `SliceView` over a thin pointer spells it. Nothing is normalized or asked.
                if table.is_zst(*element) {
                    Ok(ptr::fat_slice(data, jsast::num(0), meta))
                } else if let Some((arr_elem, length)) = self.flat_array_shape(*element) {
                    let data = match from_pointee {
                        Some(fp)
                            if table.peeled(fp) != table.peeled(*element)
                                && self.flat_array_shape(fp).is_some() =>
                        {
                            self.cast_pointer(fp, *element, data)?
                        }
                        _ => data,
                    };
                    if let Some(windowed) = self.try_build_windowed_chunk_slice(
                        result_val, data_val, pointee, *element, arr_elem, length, &data, &meta,
                    ) {
                        return Ok(windowed);
                    }
                    Ok(shim_call(
                        ShimHelper::ChunkSlice,
                        vec![data, meta, jsast::num(length as f64)],
                    ))
                } else {
                    let byte_tag = match value::kind(table, *element) {
                        Some(TypeKind::Integer {
                            signed: false,
                            width: IntWidth::W8,
                        }) => Some(1.0),
                        Some(TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W8,
                        }) => Some(-1.0),
                        _ => None,
                    };
                    let data = match from_pointee {
                        Some(fp) => self.cast_slice_data(fp, *element, raw_data(data))?,
                        None if data_is_mut_str => {
                            let size = size_of(table, *element).unwrap_or(1);
                            let signed_byte = matches!(
                                value::kind(table, table.peeled(*element)),
                                Some(TypeKind::Integer {
                                    signed: true,
                                    width: IntWidth::W8,
                                })
                            );
                            RawPtrExpr::from_expr(data)
                                .thin(size, signed_byte)
                                .into_expr()
                        }
                        None => data,
                    };
                    let (data_prefix, data) = if self.opts.is_optimized()
                        && (byte_tag.is_none() || self.byte_views.proxy_free())
                    {
                        match self.try_inline_non_byte_slice_from_parts(&data, &meta) {
                            NonByteSliceInline::Direct(inlined) => return Ok(inlined),
                            NonByteSliceInline::Unwrapped(prefix, inner) => (prefix, inner),
                            NonByteSliceInline::Fallback => (Vec::new(), data),
                        }
                    } else {
                        (Vec::new(), data)
                    };
                    let use_sfp = self.heap().has_typed_heap() && self.byte_views.proxy_free();
                    if use_sfp {
                        Ok(sequenced_vec(
                            data_prefix,
                            FatSliceExpr::from_parts(RawPtrExpr::from_expr(data), meta, None, true)
                                .into_expr(),
                        ))
                    } else {
                        let (setup, meta_ref) = if byte_tag.is_some()
                            && self.byte_views.raw_byte_derefs()
                            && from_pointee.is_none_or(|fp| size_of(table, fp) == Some(1))
                        {
                            self.reread(meta, &[])
                        } else {
                            (None, meta)
                        };
                        let data = if byte_tag.is_some()
                            && self.byte_views.raw_byte_derefs()
                            && from_pointee.is_none_or(|fp| size_of(table, fp) == Some(1))
                        {
                            shim_call(ShimHelper::PodFieldByte, vec![data, meta_ref.clone()])
                        } else {
                            data
                        };
                        let slice = FatSliceExpr::from_parts(
                            RawPtrExpr::from_expr(data),
                            meta_ref,
                            byte_tag,
                            false,
                        );
                        let mut prefix = data_prefix;
                        if let Some(s) = setup {
                            prefix.push(s);
                        }
                        Ok(sequenced_vec(prefix, slice.into_expr()))
                    }
                }
            }
            Some(TypeKind::Str) => {
                let data = match from_pointee {
                    Some(fp) => self.cast_to_byte_ptr(fp, raw_data(data), 0)?,
                    None => data,
                };
                if mutable {
                    let use_sfp = self.heap().has_typed_heap() && self.byte_views.proxy_free();
                    Ok(FatSliceExpr::from_parts(
                        RawPtrExpr::from_expr(data),
                        meta,
                        Some(1.0),
                        use_sfp,
                    )
                    .into_expr())
                } else {
                    let (setup, data) = self.reread(data, &[BUF, OFF]);
                    let decoded = shim_call(
                        ShimHelper::BytesStr,
                        vec![ptr::slot_buf(data.clone()), ptr::slot_off(data), meta],
                    );
                    Ok(sequenced(setup, decoded))
                }
            }
            _ if table.get(pointee).is_some_and(|d| d.layout.is_sized()) => match from_pointee {
                Some(fp) => self.cast_pointer(fp, pointee, raw_data(data)),
                None => {
                    let size = size_of(table, pointee).unwrap_or(0);
                    let signed_byte = matches!(
                        value::kind(table, table.peeled(pointee)),
                        Some(TypeKind::Integer {
                            signed: true,
                            width: IntWidth::W8,
                        })
                    );
                    Ok(RawPtrExpr::from_expr(data)
                        .thin(size, signed_byte)
                        .into_expr())
                }
            },
            _ => {
                let tail_kind = table
                    .unsized_tail(pointee)
                    .and_then(|tail| value::kind(table, tail.ty).cloned());
                match tail_kind {
                    Some(TypeKind::Slice(element)) => match size_of(table, element) {
                        Some(element_size) => Ok(shim_call(
                            ShimHelper::RetypeRc,
                            vec![
                                data,
                                self.header_factory(pointee),
                                jsast::num(element_size as f64),
                                meta,
                            ],
                        )),
                        None => Err(decline(
                            OpClass::Rvalue,
                            "a fat pointer to a struct whose slice tail element has no size cannot be rebuilt from a thin data pointer",
                        )),
                    },
                    Some(TypeKind::Str) => Ok(shim_call(
                        ShimHelper::RetypeRc,
                        vec![
                            data,
                            self.header_factory(pointee),
                            jsast::num(1.0),
                            meta,
                        ],
                    )),
                    Some(TypeKind::Dynamic { .. }) => Ok(ptr::fat_dyn(data, meta)),
                    _ => Err(decline(
                        OpClass::Rvalue,
                        "a fat pointer to a struct without a slice, `str`, or `dyn` tail cannot be rebuilt from a thin data pointer",
                    )),
                }
            }
        }
    }

    /// Converts the thin data operand of a `Slice(element)` fat-pointer build from `from_pointee`
    /// to `element`.
    ///
    /// A 1-byte source pointer (`*mut u8` from `Global::allocate` / `Rc::allocate_for_slice` or a
    /// folded byte offset) uses `__rt.thin` rather than `__rt.unscale*` so a fresh heap block is
    /// not prematurely retyped or zero-filled before a subsequent `__rt.retype_rc` reshapes it,
    /// while scaled byte views (`p.sc !== undefined`) are still unscaled to element units.
    fn cast_slice_data(&mut self, from_pointee: TypeId, element: TypeId, data: Expr) -> Res<Expr> {
        let table = self.table;
        let mut from = table.peeled(from_pointee);
        let mut depth = 0;
        while let Some(TypeKind::Slice(inner)) = value::kind(table, from) {
            from = table.peeled(*inner);
            depth += 1;
            if depth >= CAST_DEPTH {
                break;
            }
        }
        let to = table.peeled(element);
        if from == to {
            return Ok(data);
        }
        if size_of(table, from) == Some(1) && !table.is_indirect(from) {
            if let Some(size) = size_of(table, to) {
                if size > 1 {
                    let data = if !self.byte_views.elide_scale_scalar() {
                        shim_call(
                            ShimHelper::PodFieldUnwrap,
                            vec![
                                data,
                                jsast::num(size as f64),
                                jsast::num(type_fp(table, to) as f64),
                            ],
                        )
                    } else {
                        data
                    };
                    return Ok(RawPtrExpr::from_expr(data).thin(size, false).into_expr());
                }
            }
        }
        self.cast_pointer(from_pointee, element, data)
    }

    /// Lowers `__rt.unwindow(value, length)` directly to `{ $b: x.f, $o: 0 }` when `value` is a
    /// statically-known field slot `{ $b: x, $o: "f" }` or owned field slot `{ $b: x, $o: k, $f: 1 }`
    /// for a fixed-size `[T; N]` field (never a slice of arrays), or `{ $b: buf, $o: off }` for a
    /// window slot `{ $b: buf, $o: off, $w: N }`.
    pub(super) fn lower_unwindow(value: WindowSlotExpr, length: u64) -> SlotExpr {
        let (prefix, tail) = peel_seq(value.into_expr());
        if let Some(slot) = parse_slot_literal(&tail) {
            match slot.kind {
                // 1. Window slot `{ $b: buf, $o: off, $w: N }` -> `{ $b: buf, $o: off }`.
                SlotLiteralKind::Window {
                    width: Expr::Num(_),
                } => {
                    return SlotExpr::from_expr(sequenced_vec(
                        prefix,
                        SlotExpr::new(slot.buf.clone(), slot.off.clone()).into_expr(),
                    ));
                }
                // 2. Owned field slot `{ $b: x, $o: k, $f: 1 }` (struct/tuple/enum owned `[T; N]`
                //    field, never a slice of arrays) -> `{ $b: x.f, $o: 0 }` / `{ $b: x[k], $o: 0 }`.
                SlotLiteralKind::OwnedField { .. } if !is_non_object_literal(slot.buf) => {
                    if let Expr::Str(name) = slot.off {
                        let arr = prop_access(slot.buf.clone(), name);
                        return SlotExpr::from_expr(sequenced_vec(
                            prefix,
                            SlotExpr::new(arr, jsast::num(0.0)).into_expr(),
                        ));
                    }
                    if matches!(slot.off, Expr::Num(_)) {
                        let arr = jsast::index(slot.buf.clone(), slot.off.clone());
                        return SlotExpr::from_expr(sequenced_vec(
                            prefix,
                            SlotExpr::new(arr, jsast::num(0.0)).into_expr(),
                        ));
                    }
                }
                // 3. String-keyed field slot `{ $b: x, $o: "f" }` (from `&x.f as *const [T; N]` or
                //    `project_field`) -> `{ $b: x.f, $o: 0 }`.
                SlotLiteralKind::Plain if !is_non_object_literal(slot.buf) => {
                    if let Expr::Str(name) = slot.off {
                        let arr = prop_access(slot.buf.clone(), name);
                        return SlotExpr::from_expr(sequenced_vec(
                            prefix,
                            SlotExpr::new(arr, jsast::num(0.0)).into_expr(),
                        ));
                    }
                }
                _ => {}
            }
        }
        let orig = sequenced_vec(prefix, tail);
        let args = if length > 0 {
            vec![orig, jsast::num(length as f64)]
        } else {
            vec![orig]
        };
        SlotExpr::from_expr(shim_call(ShimHelper::Unwindow, args))
    }

    /// Context-aware [`Self::lower_unwindow`] that additionally folds bare standalone arrays /
    /// `PodFlat` buffers and `__rt.box(inner)` on provably non-`_element_view` / non-`_boxes`
    /// standalone buffers directly to `{ $b: inner, $o: 0 }`.
    pub(in super::super) fn lower_unwindow_cx(
        &self,
        value: WindowSlotExpr,
        length: u64,
    ) -> SlotExpr {
        let (prefix, tail) = peel_seq(value.into_expr());
        let is_standalone_flat_buf = |expr: &Expr| -> bool {
            match expr {
                Expr::Array(_) | Expr::New(..) => true,
                Expr::Ident(name) if !self.heap().any_boxed => {
                    let mut found = None;
                    for (&cell, cname) in &self.plan.cell_names {
                        if cname == name {
                            if found.is_some() || self.func.cells[cell].boxed {
                                return false;
                            }
                            found = Some(self.func.cells[cell].ty);
                        }
                    }
                    found.is_some_and(|ty| self.flat_array_shape(ty).is_some())
                }
                Expr::Member(obj, prop) if !self.heap().any_boxed => {
                    self.is_proven_array_struct_field_expr(obj, prop, 0)
                }
                _ => false,
            }
        };
        if is_standalone_flat_buf(&tail) {
            return SlotExpr::from_expr(sequenced_vec(
                prefix,
                SlotExpr::new(tail, jsast::num(0.0)).into_expr(),
            ));
        }
        let orig = sequenced_vec(prefix, tail);
        match unwrap_rt_box(orig) {
            Ok((box_prefix, inner)) if is_standalone_flat_buf(&inner) => {
                SlotExpr::from_expr(sequenced_vec(
                    box_prefix,
                    SlotExpr::new(inner, jsast::num(0.0)).into_expr(),
                ))
            }
            Ok((box_prefix, inner)) => {
                let rebuilt = sequenced_vec(box_prefix, shim_call(ShimHelper::Box, vec![inner]));
                Self::lower_unwindow(WindowSlotExpr::from_expr(rebuilt), length)
            }
            Err(orig) => Self::lower_unwindow(WindowSlotExpr::from_expr(orig), length),
        }
    }

    fn is_proven_zero_ptr_value(&self, mut val: mires_jir_ssa::repr::ValueId) -> bool {
        use mires_jir_ssa::repr::{OpKind, RBlockId};
        use rcgjs_object::jir::semantic::{CastKind, ConstTree};
        for _ in 0..8 {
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
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
                OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
                OpKind::Cast {
                    kind:
                        CastKind::PointerWithExposedProvenance
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v,
                    ..
                } => val = *v,
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } if fields.len() == 1 => val = fields[0],
                _ => return false,
            }
        }
        false
    }

    fn is_proven_zero_ptr_expr(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Num(n) => *n == 0.0,
            Expr::Ident(name) => self
                .unique_ssa_ident_value(name)
                .is_some_and(|v| self.is_proven_zero_ptr_value(v)),
            _ => false,
        }
    }

    fn is_definitely_number_value(&self, mut val: mires_jir_ssa::repr::ValueId) -> bool {
        use mires_jir_ssa::repr::{OpKind, RBlockId};
        use rcgjs_object::jir::semantic::{CastKind, ConstTree};
        for _ in 0..8 {
            let peeled = self.table.peeled(self.func.values[val].ty);
            if self
                .table
                .int_info(peeled)
                .is_some_and(|(_, bits)| bits <= 32)
                || matches!(
                    value::kind(self.table, peeled),
                    Some(TypeKind::Float { .. })
                )
            {
                return true;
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
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, bytes }) if *bytes <= 4 && *bits < 4096 => {
                    return true;
                }
                OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype,
                    v,
                    ..
                } => val = *v,
                _ => return false,
            }
        }
        false
    }

    pub(super) fn is_definitely_number_expr(&self, expr: &Expr) -> bool {
        if is_definitely_number_expr(expr) {
            return true;
        }
        match expr {
            Expr::Ident(name) => self
                .unique_ssa_ident_value(name)
                .is_some_and(|v| self.is_definitely_number_value(v)),
            Expr::Binary(BinOp::Add, l, r) => {
                self.is_definitely_number_expr(l) && self.is_definitely_number_expr(r)
            }
            _ => false,
        }
    }

    /// True iff `expr` is statically guaranteed to evaluate to a genuine JS buffer object
    /// (`Array`/`TypedArray` — never a numeric dangling/minted address, `null`/`undefined`, or an
    /// `_unscale_refuse_of` view).
    fn is_proven_object_buf(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Array(_) | Expr::New(..) => true,
            Expr::Member(obj, prop) if prop == "buf" => !is_non_object_literal(obj),
            Expr::Ident(name) => self
                .unique_ssa_ident_value(name)
                .is_some_and(|v| self.flat_array_shape(self.func.values[v].ty).is_some()),
            Expr::Member(obj, prop) if prop == BUF => {
                let Expr::Ident(name) = obj.as_ref() else {
                    return false;
                };
                self.unique_ssa_ident_value(name)
                    .is_some_and(|v| self.is_proven_object_slice_val(v))
            }
            Expr::Member(obj, prop) => self.is_proven_array_struct_field_expr(obj, prop, 0),
            _ => false,
        }
    }

    /// Resolves the peeled Rust struct/ADT type of a bare JS object expression (`obj` or `&obj`)
    /// up to `depth`, returning `None` if `obj` may be a slot, union, or non-object.
    fn resolve_bare_struct_ty(&self, expr: &Expr, depth: u8) -> Option<TypeId> {
        if depth > 4 {
            return None;
        }
        let table = self.table;
        match expr {
            Expr::Ident(name) => {
                let raw_ty = if let Some(v) = self.unique_ssa_ident_value(name) {
                    self.func.values[v].ty
                } else {
                    let mut found = None;
                    for (&cell, cname) in &self.plan.cell_names {
                        if cname == name {
                            if found.is_some() || self.func.cells[cell].boxed {
                                return None;
                            }
                            found = Some(self.func.cells[cell].ty);
                        }
                    }
                    found?
                };
                if table.crosses_transparent_union(raw_ty) {
                    return None;
                }
                let peeled = table.peeled(raw_ty);
                match value::kind(table, peeled)? {
                    TypeKind::Reference { pointee, .. } => {
                        if table.crosses_transparent_union(*pointee) {
                            return None;
                        }
                        let pt = table.peeled(*pointee);
                        (table.is_indirect(pt) && self.pod_flat_layout(pt).is_none()).then_some(pt)
                    }
                    TypeKind::Adt {
                        kind: rcgjs_object::jir::types::AdtKind::Struct { .. },
                        ..
                    } if table.is_indirect(peeled) && self.pod_flat_layout(peeled).is_none() => {
                        Some(peeled)
                    }
                    _ => None,
                }
            }
            Expr::Member(parent, prop) => {
                let parent_ty = self.resolve_bare_struct_ty(parent, depth + 1)?;
                let fields = table.struct_fields(parent_ty)?;
                let field = fields.iter().find(|f| {
                    value::key_name(self.interns, f.key).as_deref() == Some(prop.as_str())
                })?;
                if table.crosses_transparent_union(field.ty) {
                    return None;
                }
                let fty = table.peeled(field.ty);
                (table.is_indirect(fty) && self.pod_flat_layout(fty).is_none()).then_some(fty)
            }
            _ => None,
        }
    }

    /// True iff `obj.prop` accesses a non-union `TypeKind::Array` or `PodFlat` field of a bare
    /// indirect struct (guaranteed to hold a genuine JS `Array`/`TypedArray` buffer).
    fn is_proven_array_struct_field_expr(&self, obj: &Expr, prop: &str, depth: u8) -> bool {
        let Some(struct_ty) = self.resolve_bare_struct_ty(obj, depth) else {
            return false;
        };
        let Some(fields) = self.table.struct_fields(struct_ty) else {
            return false;
        };
        let Some(field) = fields
            .iter()
            .find(|f| value::key_name(self.interns, f.key).as_deref() == Some(prop))
        else {
            return false;
        };
        if self.table.crosses_transparent_union(field.ty) {
            return false;
        }
        self.flat_array_shape(field.ty).is_some()
    }

    /// True iff `v` traces through pure slice/pointer forwarding ops to a guaranteed object buffer
    /// (a Rust array value, `PodFlat` value, `NativeVec::as_slice`, or constant slice).
    fn is_proven_object_slice_val(&self, mut v: ValueId) -> bool {
        let table = self.table;
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Const(_) => {
                    return matches!(
                        value::kind(table, table.peeled(self.func.values[v].ty)),
                        Some(TypeKind::Reference { .. })
                    ) || self.flat_array_shape(self.func.values[v].ty).is_some();
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => {
                    if self.flat_array_shape(self.func.values[*src].ty).is_some() {
                        return true;
                    }
                    v = *src;
                }
                OpKind::SliceView { ptr, .. } => {
                    let ptr_ty = self.func.values[*ptr].ty;
                    if value::pointee_of(table, ptr_ty)
                        .is_some_and(|pt| self.flat_array_shape(pt).is_some())
                    {
                        return true;
                    }
                    v = *ptr;
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecAsSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::NativeVecAsPtr
                            | StandardOperation::NativeVecAsMutPtr,
                        ),
                    ..
                } => return true,
                _ => return false,
            }
        }
        false
    }

    /// Inlines non-byte `__rt.{sfp,slice_from_parts}(data, meta)` when `data` is already a pure
    /// inline `{ $b, $o }` or `{ $b, $o, $l }` literal over a proven object buffer with a numeric
    /// offset, and unwraps redundant nested 2-arg `slice_from_parts` / `sfp` calls.
    fn try_inline_non_byte_slice_from_parts(&self, data: &Expr, meta: &Expr) -> NonByteSliceInline {
        let mut prefix = Vec::new();
        let mut cur = data;
        let mut unwrapped_nested = false;
        for _ in 0..4 {
            let (step_prefix, tail) = peel_seq_ref(cur);
            prefix.extend(step_prefix.iter().cloned());
            if let Expr::Call(callee, args) = tail {
                if matches!(
                    match_shim_member(callee),
                    Some(ShimHelper::Sfp | ShimHelper::SliceFromParts)
                ) {
                    if let [jsast::ArgOrElem::Value(inner_p), jsast::ArgOrElem::Value(inner_len)] =
                        args.as_slice()
                    {
                        let meta_pos = matches!(meta, Expr::Num(n) if *n > 0.0 && n.is_finite());
                        let safe = jsast::is_droppable(inner_len)
                            && (inner_len == meta
                                || (is_zero_num(inner_len) && !matches!(inner_p, Expr::Undefined))
                                || meta_pos);
                        if safe {
                            cur = inner_p;
                            unwrapped_nested = true;
                            continue;
                        }
                    }
                }
            }
            if let Some(slot) = parse_slot_literal(tail) {
                let kind_ok = matches!(
                    slot.kind,
                    SlotLiteralKind::Plain | SlotLiteralKind::Slice { .. }
                ) && slot.extras_droppable;
                if kind_ok
                    && self.is_definitely_number_expr(slot.off)
                    && self.is_proven_object_buf(slot.buf)
                {
                    let lit = ptr::fat_slice(slot.buf.clone(), slot.off.clone(), meta.clone());
                    return NonByteSliceInline::Direct(sequenced_vec(prefix, lit));
                }
            }
            return if unwrapped_nested {
                NonByteSliceInline::Unwrapped(prefix, tail.clone())
            } else {
                NonByteSliceInline::Fallback
            };
        }
        NonByteSliceInline::Fallback
    }
}

fn is_definitely_number_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) => true,
        Expr::Unary(UnOp::Neg | UnOp::BitNot, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Seq(items) => items.last().is_some_and(is_definitely_number_expr),
        _ => false,
    }
}

/// Outcome of [`JsCx::try_inline_non_byte_slice_from_parts`].
enum NonByteSliceInline {
    Direct(Expr),
    Unwrapped(Vec<Expr>, Expr),
    Fallback,
}

/// Extracts `(prefix, buf, off)` from a syntactic window slot `{ $b: buf, $o: off, $w: expected_width }`
/// or windowed chunk slice `{ $b: buf, $o: off, $l: droppable, $w: expected_width }`.
pub(super) fn extract_window_slot(
    expr: &Expr,
    expected_width: u64,
) -> Option<(Vec<Expr>, Expr, Expr)> {
    let (prefix, tail) = peel_seq_ref(expr);
    let expected = jsast::num(expected_width as f64);
    let slot = parse_slot_literal(tail)?;
    match slot.kind {
        SlotLiteralKind::Window { width } if *width == expected => {
            Some((prefix.to_vec(), slot.buf.clone(), slot.off.clone()))
        }
        SlotLiteralKind::Extended if slot.extras_droppable => {
            let Expr::Object(entries) = tail else {
                return None;
            };
            let mut has_expected_w = false;
            for (k, v) in entries {
                match k.as_str() {
                    BUF | OFF | LEN => {}
                    other if other == ptr::WINDOW => {
                        if *v != expected {
                            return None;
                        }
                        has_expected_w = true;
                    }
                    _ => return None,
                }
            }
            has_expected_w.then(|| (prefix.to_vec(), slot.buf.clone(), slot.off.clone()))
        }
        _ => None,
    }
}
