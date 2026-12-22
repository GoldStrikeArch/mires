//! Reference borrows (`&place` / `&mut place`), raw views (`&raw`), slot construction, and
//! pointer metadata extraction.

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, BUF, META, OFF};
use mires_object::jir::semantic::{CastKind, DropGlue};
use mires_object::jir::types::{AdtKind, FieldIdx, FieldKey, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ptr::cast_aggregate::FieldRawViewMode;
use super::super::value::{self, is_slot_pointee};
use super::super::{decline, shim_call, JsCx, Res};
use super::{
    attach_field_addr_meta, reborrowed, FieldPlaceMeta, JsPlace, PlaceMeta, SlotAccess, StrPlace,
};

impl<'a> JsCx<'a> {
    /// `&place` / `&mut place` (`place.rs::codegen_ref`).
    pub fn borrow_view(&mut self, root: &Root, path: &[Proj], mutable: bool) -> Res<Expr> {
        self.borrow_view_for(None, root, path, mutable)
    }

    /// Like [`Self::borrow_view`], carrying the defining SSA [`ValueId`] when available so
    /// address-observation analysis inspects only this borrow's uses rather than unioning all
    /// identical-path borrows in the function.
    pub(in crate::lower::js) fn borrow_view_for(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Res<Expr> {
        if !mutable {
            if let Root::Cell(cell) = root {
                if path.is_empty() && self.is_unboxed_map_key_cell(*cell) {
                    return self.cell_expr(*cell);
                }
            } else if let Root::Value(v) = root {
                if path == [Proj::Deref] && self.unboxed_map_key_cell(*v).is_some() {
                    return self.expr_of(*v);
                }
            }
        }
        let track_addr = match result {
            Some(r) => !path.is_empty() && self.view_may_observe_addr(&[r]),
            None => self.borrow_view_may_observe_addr(root, path, mutable),
        };
        let walk = self.walk_place_with(root, path, track_addr)?;
        if value::is_str(self.table, walk.ty) {
            return Ok(match (walk.meta, mutable) {
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: true,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    if self.needs_byte_slice_ref() {
                        shim_call(ShimHelper::ByteSliceRef, vec![value])
                    } else {
                        value
                    }
                }
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: false,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    let live = shim_call(ShimHelper::DetachStrMemo, vec![value]);
                    if self.needs_byte_slice_ref() {
                        shim_call(ShimHelper::ByteSliceRef, vec![live])
                    } else {
                        live
                    }
                }
                (PlaceMeta::Str(StrPlace::Fat { identity, .. }), false) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    if self.is_fat_str() {
                        if self.needs_byte_slice_ref() {
                            shim_call(ShimHelper::ByteSliceRef, vec![value])
                        } else {
                            value
                        }
                    } else {
                        self.bytes_to_str(value)
                    }
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), false) => identity,
                (PlaceMeta::Str(StrPlace::Thin { identity }), true) => {
                    self.str_to_bytes_mut(identity)
                }
                (PlaceMeta::FatIdentity(identity), false) => identity,
                (PlaceMeta::FatIdentity(identity), true) => self.str_to_bytes_mut(identity),
                (_, false) => self.read_place(&walk.place),
                (_, true) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes_mut(value)
                }
            });
        }
        if let PlaceMeta::FatIdentity(identity) = walk.meta {
            if self.needs_byte_slice_ref() {
                if let Some(TypeKind::Slice(element)) = value::kind(self.table, walk.ty) {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(self.table, *element)
                    {
                        let mut args = vec![identity];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Ok(shim_call(ShimHelper::ByteSliceRef, args));
                    }
                }
            }
            return Ok(identity);
        }
        if let JsPlace::Array {
            pointer,
            length: width,
            ..
        } = &walk.place
        {
            if self.table.is_indirect(walk.ty) {
                if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                    let seeds = self.matching_borrow_array_ref_seeds(walk.ty, root, path, mutable);
                    return Ok(self.raw_array_to_ref_for(
                        walk.ty,
                        element,
                        *width,
                        pointer.clone(),
                        seeds.as_deref(),
                    ));
                }
                return Ok(shim_call(
                    ShimHelper::ArrayRef,
                    vec![pointer.clone(), jsast::num(*width as f64)],
                ));
            }
            return Ok(pointer.clone());
        }
        if let JsPlace::FlatSub {
            buf, off, width, ..
        } = walk.place
        {
            let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
            let window =
                super::super::ptr::sequenced_vec(pre, ptr::window_slot(buf_tail, off, width));
            if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                let seeds = self.matching_borrow_array_ref_seeds(walk.ty, root, path, mutable);
                return Ok(self.raw_array_to_ref_for(
                    walk.ty,
                    element,
                    width,
                    window,
                    seeds.as_deref(),
                ));
            }
            return Ok(shim_call(
                ShimHelper::ArrayRef,
                vec![window, jsast::num(width as f64), jsast::num(1.0)],
            ));
        }
        if let JsPlace::Unit(address) = walk.place {
            return Ok(address);
        }
        if let JsPlace::SoaElem {
            buf, off, sub_path, ..
        } = walk.place
        {
            if sub_path.is_empty() {
                return Ok(ptr::slot(buf, off));
            }
            return Err(decline(
                OpClass::Place,
                "escaping borrow of SoA nested sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::SoaBool { .. }) {
            return Err(decline(OpClass::Place, "escaping borrow of SoA bool field"));
        }
        if matches!(walk.place, JsPlace::FlatI64Elem { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of FlatI64Array element",
            ));
        }
        if matches!(walk.place, JsPlace::SplitI64Field { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of split i64 struct field",
            ));
        }
        if self.table.is_indirect(walk.ty) {
            let elide_pod_init = self.opts.is_optimized()
                && super::super::ptr::is_deeply_freeze_and_uninit_free(
                    self.table,
                    self.interns,
                    walk.ty,
                )
                && !self.path_crosses_union(root, path)
                && ((!mutable && !track_addr)
                    || self.is_initialized_container_slot_origin(root, path));
            if track_addr && !self.is_byte_slice_ref_ty(walk.ty) {
                return Ok(self.track_indirect_addr_place(
                    walk.place,
                    walk.ty,
                    walk.meta,
                    elide_pod_init,
                ));
            }
            let value = self.read_indirect_borrow_place(&walk.place, walk.ty, elide_pod_init);
            if self.needs_byte_slice_ref() {
                if let Some(TypeKind::Slice(element)) =
                    value::kind(self.table, self.table.peeled(walk.ty))
                {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(self.table, self.table.peeled(*element))
                    {
                        let mut args = vec![value];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Ok(shim_call(ShimHelper::ByteSliceRef, args));
                    }
                }
            }
            return Ok(value);
        }
        let slot = self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)?;
        if track_addr {
            if let PlaceMeta::Field(f) = &walk.meta {
                if f.needs_addr_meta() {
                    return Ok(attach_field_addr_meta(slot, f));
                }
            }
        }
        Ok(slot)
    }

    fn is_byte_slice_ref_ty(&self, ty: TypeId) -> bool {
        self.needs_byte_slice_ref()
            && matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Slice(element))
                    if matches!(
                        value::kind(self.table, self.table.peeled(*element)),
                        Some(TypeKind::Integer {
                            width: mires_object::jir::types::IntWidth::W8,
                            ..
                        })
                    )
            )
    }

    fn path_crosses_union(&self, root: &Root, path: &[Proj]) -> bool {
        let Some(mut cur_ty) = self.func.root_ty(*root) else {
            return true;
        };
        for step in path {
            if self.table.crosses_transparent_union(cur_ty)
                || matches!(
                    value::kind(self.table, self.table.peeled(cur_ty)),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    })
                )
            {
                return true;
            }
            match step {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, self.table.peeled(cur_ty)) else {
                        return true;
                    };
                    cur_ty = pt;
                }
                Proj::Field { ty, .. } => {
                    cur_ty = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Ok(elem) = self.element_ty(self.table.peeled(cur_ty)) else {
                        return true;
                    };
                    cur_ty = elem;
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        self.table.crosses_transparent_union(cur_ty)
            || matches!(
                value::kind(self.table, self.table.peeled(cur_ty)),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    }

    /// True iff `root` + `path` provably originates from an already-initialized container
    /// (`Static`, `Box::new`, `Const`, initialized `[T; N]`, `Vec::from_elem`/`from_array`, or a
    /// slice of a `packed_arr_vec_types` `Vec<T>` where `set_len`/`as_mut_ptr` are disqualified
    /// program-wide), so even mutable or address-tracked borrows of deeply-`Freeze`,
    /// `MaybeUninit`-free elements never encounter an `undefined` slot.
    fn is_initialized_container_slot_origin(&self, root: &Root, path: &[Proj]) -> bool {
        use mires_object::jir::semantic::{BinaryOp, CallSemantic, StandardOperation as SO};

        if self.path_crosses_union(root, path) {
            return false;
        }
        let mut cur_root = *root;
        let mut seen = BTreeSet::new();
        for _ in 0..16 {
            match cur_root {
                Root::Cell(_) => return false,
                Root::Value(v) => {
                    if !seen.insert(v) {
                        return false;
                    }
                    let Some(def) = self.def_of(v) else {
                        return false;
                    };
                    match &def.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        }
                        | OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: src,
                            ..
                        }
                        | OpKind::SliceView { ptr: src, .. }
                        | OpKind::Field { base: src, .. } => {
                            cur_root = Root::Value(*src);
                        }
                        OpKind::BorrowView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        } => {
                            if self.path_crosses_union(inner_root, inner_path) {
                                return false;
                            }
                            cur_root = *inner_root;
                        }
                        OpKind::Const(_) | OpKind::Repeat { .. } => {
                            return true;
                        }
                        OpKind::Aggregate { ty, fields, .. } => {
                            if matches!(
                                value::kind(self.table, self.table.peeled(*ty)),
                                Some(TypeKind::Array { .. })
                            ) {
                                return true;
                            }
                            let mut non_zst = fields.iter().copied().filter(|&f| {
                                self.func.ty(f).is_some_and(|t| !self.table.is_zst(t))
                            });
                            let Some(sole) = non_zst.next() else {
                                return false;
                            };
                            if non_zst.next().is_some() {
                                return false;
                            }
                            cur_root = Root::Value(sole);
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            args,
                            ..
                        } => match std_op {
                            SO::BoxNew
                            | SO::NativeVecFromElemZeroed
                            | SO::NativeVecFromArray
                            | SO::VecFromElem
                            | SO::VecFromBoxArray
                            | SO::SliceToVec => return true,
                            SO::NativeVecAsSlice
                            | SO::NativeVecAsMutSlice
                            | SO::VecAsSlice
                            | SO::VecAsMutSlice => {
                                let Some(&vec_arg) = args.first() else {
                                    return false;
                                };
                                let Some(arg_ty) = self.func.ty(vec_arg) else {
                                    return false;
                                };
                                let vec_ty =
                                    value::pointee_of(self.table, self.table.peeled(arg_ty))
                                        .unwrap_or(arg_ty);
                                return self
                                    .heap()
                                    .packed_arr_vec_types()
                                    .contains(&self.table.peeled(vec_ty));
                            }
                            _ => return false,
                        },
                        _ => return false,
                    }
                }
            }
        }
        false
    }

    fn read_indirect_borrow_place(
        &mut self,
        place: &JsPlace,
        ty: TypeId,
        elide_pod_init: bool,
    ) -> Expr {
        if !elide_pod_init {
            if let JsPlace::Slot {
                pointer,
                access: SlotAccess::IndirectAggregate,
            } = place
            {
                if let Some(dag) = self.pod_init_dag(ty) {
                    return match super::super::ptr::unwrap_rt_box(
                        super::super::ptr::unwrap_offset_cond(pointer.clone()),
                    ) {
                        Ok((prefix, inner)) => super::super::ptr::sequenced_vec(prefix, inner),
                        Err(raw) => self.emit_pod_init_ref_guarded(raw, dag),
                    };
                }
            }
        }
        self.read_place(place)
    }

    fn track_indirect_addr_place(
        &mut self,
        place: JsPlace,
        ty: TypeId,
        meta: PlaceMeta,
        elide_pod_init: bool,
    ) -> Expr {
        if self.flat_i64_array_info(ty).is_some() {
            return self.read_place(&place);
        }
        match meta {
            PlaceMeta::Field(f) => {
                if !self.heap().ty_needs_field_box_tracking(self.table, ty) {
                    return self.read_indirect_borrow_place(&place, ty, elide_pod_init);
                }
                let (base, key) = match place {
                    JsPlace::Field { base, name } => (base, jsast::string(name)),
                    JsPlace::Elem { base, index } => (base, index),
                    other => return self.read_indirect_borrow_place(&other, ty, elide_pod_init),
                };
                let mut args = vec![
                    base,
                    key,
                    jsast::num(f.field_offset as f64),
                    jsast::num(f.parent_size as f64),
                ];
                if let Some((ps, _, _)) = f
                    .parent_slot
                    .filter(|(e, _, _)| matches!(e, Expr::Ident(_)))
                {
                    args.push(ps);
                }
                shim_call(ShimHelper::TrackField, args)
            }
            PlaceMeta::Plain => {
                if !self.heap().ty_needs_field_box_tracking(self.table, ty) {
                    return self.read_indirect_borrow_place(&place, ty, elide_pod_init);
                }
                match place {
                    JsPlace::Elem { base, index } => {
                        let elem_size = value::size_of(self.table, ty).unwrap_or(1);
                        shim_call(
                            ShimHelper::TrackElem,
                            vec![base, index, jsast::num(elem_size as f64)],
                        )
                    }
                    JsPlace::Slot {
                        pointer,
                        access: SlotAccess::IndirectAggregate,
                    } => {
                        let elem_size = value::size_of(self.table, ty).unwrap_or(1);
                        let (setup, slot) = self.reread(pointer, &[BUF, OFF]);
                        let mut seq = Vec::new();
                        if let Some(s) = setup {
                            seq.push(s);
                        }
                        if !elide_pod_init {
                            if let Some(dag) = self.pod_init_dag(ty) {
                                let init_call =
                                    shim_call(ShimHelper::PodInitSlot, vec![slot.clone(), dag]);
                                if self.opts.is_optimized()
                                    && self.opts.profile()
                                        != Some(mires_object::opts::Profile::ReleaseSize)
                                {
                                    let needs_init = jsast::binary(
                                        BinOp::Or,
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::unary(
                                                jsast::UnOp::TypeOf,
                                                ptr::slot_off(slot.clone()),
                                            ),
                                            jsast::string("string"),
                                        ),
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::index(
                                                ptr::slot_buf(slot.clone()),
                                                ptr::slot_off(slot.clone()),
                                            ),
                                            jsast::undefined(),
                                        ),
                                    );
                                    seq.push(jsast::binary(BinOp::And, needs_init, init_call));
                                } else {
                                    seq.push(init_call);
                                }
                            }
                        }
                        super::super::ptr::sequenced_vec(
                            seq,
                            shim_call(
                                ShimHelper::TrackElem,
                                vec![
                                    ptr::slot_buf(slot.clone()),
                                    ptr::slot_off(slot),
                                    jsast::num(elem_size as f64),
                                ],
                            ),
                        )
                    }
                    other => self.read_indirect_borrow_place(&other, ty, elide_pod_init),
                }
            }
            _ => self.read_indirect_borrow_place(&place, ty, elide_pod_init),
        }
    }

    /// Detects `&raw const agg.field` / `&agg.field as *const Leaf` where `agg` is a zero-padding
    /// homogeneous POD aggregate over `Leaf` (`count >= 2`, e.g. `&points[idx].x as *const f32` in
    /// `lyon_path::interpolated_attributes`) and lowers it to `__rt.pod_elem_view(agg_slot, count,
    /// dag[, elem_off])` so downstream `slice::from_raw_parts` and pointer arithmetic can walk across
    /// sibling fields and adjacent elements in the enclosing buffer.
    fn try_pod_elem_field_raw_view(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
    ) -> Res<Option<Expr>> {
        // Unfold single-use inlined `BorrowView`/`RawView` chains (e.g. `RawView([Deref])` over
        // `BorrowView([Deref, Index(idx), Field(0)])`), bounded to 8 hops.
        let mut cur_root = *root;
        let mut cur_path: Vec<Proj> = path.to_vec();
        for _ in 0..8 {
            if let (Root::Value(v), Some(Proj::Deref)) = (cur_root, cur_path.first()) {
                if self.is_inline(v) {
                    if let Some(Op {
                        kind:
                            OpKind::BorrowView {
                                root: inner_root,
                                path: inner_path,
                                ..
                            }
                            | OpKind::RawView {
                                root: inner_root,
                                path: inner_path,
                                ..
                            },
                        ..
                    }) = self.def_of(v)
                    {
                        cur_root = *inner_root;
                        let mut combined = inner_path.clone();
                        combined.extend_from_slice(&cur_path[1..]);
                        cur_path = combined;
                        continue;
                    }
                }
            }
            break;
        }
        if cur_path.is_empty() {
            return Ok(None);
        }
        // Bail before emitting any AST if the place lands inside an SoA container.
        if let Root::Value(v) = cur_root {
            if self.state.has_soa_elem_or_sub(v) || self.is_inline_soa_view(v) {
                return Ok(None);
            }
        }
        // Symbolically walk types along `cur_path` to find the trailing pure-`Proj::Field` suffix.
        let Some(mut ty) = self.func.root_ty(cur_root) else {
            return Ok(None);
        };
        // `step_tys[i]` is the type *before* applying `cur_path[i]`; `step_tys[len]` is the leaf type.
        let mut step_tys: Vec<TypeId> = Vec::with_capacity(cur_path.len() + 1);
        let mut field_offsets: Vec<Option<u64>> = Vec::with_capacity(cur_path.len());
        let mut variant: Option<u32> = None;
        for proj in &cur_path {
            step_tys.push(ty);
            match proj {
                Proj::Downcast { variant: v } => {
                    variant = Some(*v);
                    field_offsets.push(None);
                }
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, ty) else {
                        return Ok(None);
                    };
                    if self.soa_layout(pt).is_some() {
                        return Ok(None);
                    }
                    ty = pt;
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let peeled = self.table.peeled(ty);
                    let elem = match self.table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            *element
                        }
                        _ => return Ok(None),
                    };
                    if self.soa_layout(elem).is_some() {
                        return Ok(None);
                    }
                    ty = elem;
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Subslice { .. } => {
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if variant.is_some() {
                        field_offsets.push(None);
                    } else {
                        let off = self
                            .table
                            .field(ty, None, FieldIdx(*field))
                            .map(|d| d.offset);
                        field_offsets.push(off);
                    }
                    if self.soa_layout(*field_ty).is_some() {
                        return Ok(None);
                    }
                    ty = *field_ty;
                    variant = None;
                }
            }
        }
        let leaf_ty = ty;
        if self.table.is_zst(leaf_ty) || !is_slot_pointee(self.table, leaf_ty) {
            return Ok(None);
        }
        let Some(elem_size) = value::size_of(self.table, leaf_ty).filter(|&s| s > 0) else {
            return Ok(None);
        };
        // Find the start of the contiguous trailing pure-`Proj::Field` suffix.
        let mut suffix_start = cur_path.len();
        while suffix_start > 0
            && matches!(cur_path[suffix_start - 1], Proj::Field { .. })
            && field_offsets[suffix_start - 1].is_some()
        {
            suffix_start -= 1;
        }
        if suffix_start == cur_path.len() {
            return Ok(None);
        }
        // Choose the outermost boundary `k` in `suffix_start..cur_path.len()` whose aggregate type
        // is a zero-padding homogeneous POD aggregate of `>= 2` elements of `leaf_ty`.
        let mut matched: Option<(usize, TypeId, u64, Expr, u64)> = None;
        for k in suffix_start..cur_path.len() {
            let agg_ty = step_tys[k];
            if !self.table.is_indirect(agg_ty)
                || self.soa_layout(agg_ty).is_some()
                || self.pod_flat_layout(agg_ty).is_some()
            {
                continue;
            }
            let suffix_byte_offset: u64 = field_offsets[k..].iter().flatten().sum();
            if !suffix_byte_offset.is_multiple_of(elem_size) {
                continue;
            }
            // Preserve `field_ptr` (`Arc::as_ptr` / `Rc::as_ptr` / `container_of`) when projecting
            // a non-zero-offset field out of a `Slot` pointer deref (e.g. `ArcInner<usize>::data`).
            if suffix_byte_offset > 0
                && k > 0
                && matches!(cur_path[k - 1], Proj::Deref)
                && value::is_slot(self.table, step_tys[k - 1])
            {
                continue;
            }
            if let Some((count, dag)) = self.classify_pod_elem_dag(agg_ty, leaf_ty, true) {
                if count >= 2 {
                    matched = Some((k, agg_ty, count, dag, suffix_byte_offset / elem_size));
                    break;
                }
            }
        }
        let Some((k, agg_ty, count, dag, elem_off)) = matched else {
            return Ok(None);
        };
        if self.opts.is_optimized()
            && result.is_some_and(|r| {
                matches!(
                    self.field_raw_view_mode(r),
                    FieldRawViewMode::SingleElementOnly { .. }
                )
            })
        {
            return Ok(None);
        }
        let track_addr = result.is_some_and(|r| self.view_may_observe_addr(&[r]));
        let walk_prefix = self.walk_place_with(&cur_root, &cur_path[..k], track_addr)?;
        if matches!(
            walk_prefix.place,
            JsPlace::SoaElem { .. }
                | JsPlace::SoaBool { .. }
                | JsPlace::Unit(_)
                | JsPlace::ByteAt { .. }
                | JsPlace::FlatSub { .. }
        ) {
            return Ok(None);
        }
        let parent_slot = match walk_prefix.meta {
            PlaceMeta::FatIdentity(identity)
            | PlaceMeta::Str(
                StrPlace::Thin { identity }
                | StrPlace::Fat {
                    identity: Some(identity),
                    ..
                },
            ) => self.ref_to_raw(agg_ty, identity),
            PlaceMeta::ObjectValue => {
                let obj = self.read_place(&walk_prefix.place);
                self.ref_to_raw(agg_ty, obj)
            }
            PlaceMeta::Field(
                f @ FieldPlaceMeta {
                    owned_slot: true, ..
                },
            ) if self.table.is_indirect(agg_ty) => {
                let slot = match walk_prefix.place {
                    JsPlace::Field { base, name } => {
                        ptr::owned_field_slot(base, jsast::string(name))
                    }
                    JsPlace::Elem { base, index } => ptr::owned_field_slot(base, index),
                    place => self.slot_of(place, agg_ty)?,
                };
                if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                }
            }
            PlaceMeta::Field(f) => {
                let slot = self.slot_of(walk_prefix.place, agg_ty)?;
                if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                }
            }
            _ => self.slot_of(walk_prefix.place, agg_ty)?,
        };
        let mut args = vec![parent_slot, jsast::num(count as f64), dag];
        if elem_off > 0 {
            args.push(jsast::num(elem_off as f64));
        }
        Ok(Some(shim_call(ShimHelper::PodElemView, args)))
    }

    /// `&raw const place` / `&raw mut place` (`place.rs::codegen_raw_ptr`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "conservative raw_view entrypoint preserved for unit tests and direct callers"
        )
    )]
    pub fn raw_view(&mut self, root: &Root, path: &[Proj], mutable: bool) -> Res<Expr> {
        self.raw_view_for(None, root, path, mutable)
    }

    /// Like [`Self::raw_view`], carrying the defining SSA [`ValueId`] when available so local
    /// single-element use analysis can skip `pod_elem_view` and safe same-block `field_ptr` calls.
    pub(in crate::lower::js) fn raw_view_for(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Res<Expr> {
        if let Some(view) = self.try_pod_elem_field_raw_view(result, root, path)? {
            return Ok(view);
        }
        let track_addr = result.is_some_and(|r| self.view_may_observe_addr(&[r]));
        let walk = self.walk_place_with(root, path, track_addr)?;
        if value::is_str(self.table, walk.ty) {
            return Ok(match (walk.meta, mutable) {
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: false,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    shim_call(ShimHelper::DetachStrMemo, vec![value])
                }
                (PlaceMeta::Str(StrPlace::Fat { identity, .. }), _) => {
                    identity.unwrap_or_else(|| self.read_place(&walk.place))
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), true) => {
                    self.str_to_bytes_mut(identity)
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), false) => self.str_to_bytes(identity),
                (PlaceMeta::FatIdentity(identity), true) => self.str_to_bytes_mut(identity),
                (PlaceMeta::FatIdentity(identity), false) => self.str_to_bytes(identity),
                (_, true) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes_mut(value)
                }
                (_, false) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes(value)
                }
            });
        }
        if let PlaceMeta::FatIdentity(identity) = walk.meta {
            return Ok(self.ref_to_raw(walk.ty, identity));
        }
        if let JsPlace::Unit(address) = walk.place {
            return Ok(address);
        }
        if let JsPlace::SoaElem {
            buf, off, sub_path, ..
        } = walk.place
        {
            if sub_path.is_empty() {
                return Ok(ptr::slot(buf, off));
            }
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to SoA nested sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::SoaBool { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to SoA bool field",
            ));
        }
        if let JsPlace::FlatSub {
            buf, off, width, ..
        } = walk.place
        {
            let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
            return Ok(super::super::ptr::sequenced_vec(
                pre,
                ptr::window_slot(buf_tail, off, width),
            ));
        }
        if let JsPlace::Array {
            pointer, length: 0, ..
        } = walk.place
        {
            let mut args = vec![pointer, jsast::num(0)];
            if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                if let Some(elem_size) = self
                    .table
                    .get(element)
                    .and_then(|d| d.layout.size())
                    .filter(|&s| s > 0)
                {
                    args.push(jsast::num(elem_size as f64));
                }
            }
            return Ok(shim_call(ShimHelper::ArrayRef, args));
        }
        if !is_slot_pointee(self.table, walk.ty) {
            return Ok(self.read_place(&walk.place));
        }
        match walk.meta {
            // An aggregate held as a value: its box, whatever expression the value was read with.
            PlaceMeta::ObjectValue => {
                return Ok(shim_call(
                    ShimHelper::Box,
                    vec![self.read_place(&walk.place)],
                ));
            }
            PlaceMeta::Field(FieldPlaceMeta {
                parent_slot: Some((parent_slot, key, offset)),
                ..
            }) => {
                let elide_field_ptr = self.opts.is_optimized()
                    && !self.table.is_indirect(walk.ty)
                    && (value::size_of(self.table, walk.ty) != Some(1)
                        || !self.plans.byte_views.raw_byte_derefs()
                        || result.is_some_and(|r| self.raw_view_only_atomic_uses(r)))
                    && result.is_some_and(|r| {
                        self.field_raw_view_mode(r)
                            == FieldRawViewMode::SingleElementOnly {
                                elide_field_ptr: true,
                            }
                    });
                if !elide_field_ptr {
                    let key_expr = match self.field_key(key, OpClass::Place)? {
                        super::super::ResolvedFieldKey::Name(name) => jsast::string(name),
                        super::super::ResolvedFieldKey::Index(index) => {
                            jsast::num(f64::from(index))
                        }
                        super::super::ResolvedFieldKey::Transparent => jsast::undefined(),
                    };
                    let indirect = self.table.is_indirect(walk.ty);
                    let mode = if indirect {
                        1.0
                    } else if value::size_of(self.table, walk.ty) == Some(1) {
                        2.0
                    } else {
                        0.0
                    };
                    return Ok(shim_call(
                        ShimHelper::FieldPtr,
                        vec![
                            parent_slot,
                            key_expr,
                            jsast::num(mode),
                            jsast::num(offset as f64),
                        ],
                    ));
                }
            }
            PlaceMeta::Field(
                f @ FieldPlaceMeta {
                    owned_slot: true, ..
                },
            ) if self.table.is_indirect(walk.ty) => {
                if !track_addr
                    && result.is_some_and(|r| {
                        self.raw_view_is_proven_init_offset0_cast(r, root, path, walk.ty)
                    })
                {
                    return Ok(shim_call(
                        ShimHelper::Box,
                        vec![self.read_place(&walk.place)],
                    ));
                }
                let slot = match walk.place {
                    JsPlace::Field { base, name } => {
                        ptr::owned_field_slot(base, jsast::string(name))
                    }
                    JsPlace::Elem { base, index } => ptr::owned_field_slot(base, index),
                    place => self.slot_of(place, walk.ty)?,
                };
                return Ok(if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                });
            }
            PlaceMeta::Field(f) => {
                let slot =
                    self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)?;
                return Ok(if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                });
            }
            _ => {}
        }
        self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)
    }

    /// Like [`Self::slot_of`], additionally boxing a direct SSA `Root::Value` (e.g. a 1-field
    /// transparent closure or struct rebuilt by `abi_flat` after `box_cells`) into a 1-element
    /// slot `{ $b: [value], $o: 0 }` when aliasing/writeback/address soundness is proven.
    /// `Root::Cell` always fails closed via [`Self::slot_of`].
    fn slot_of_view(
        &self,
        place: JsPlace,
        ty: TypeId,
        result: Option<ValueId>,
        root: &Root,
        mutable: bool,
        track_addr: bool,
    ) -> Res<Expr> {
        match place {
            JsPlace::Local(name) if !self.table.is_indirect(ty) => {
                if let Root::Value(root_v) = *root {
                    if self.can_box_direct_value_view(root_v, result, ty, mutable, track_addr) {
                        return Ok(ptr::slot(
                            jsast::array(vec![jsast::id(name)]),
                            jsast::num(0),
                        ));
                    }
                }
                self.slot_of(JsPlace::Local(name), ty)
            }
            JsPlace::Value(value) if !self.table.is_indirect(ty) => {
                if let Root::Value(root_v) = *root {
                    if self.can_box_direct_value_view(root_v, result, ty, mutable, track_addr) {
                        return Ok(ptr::slot(jsast::array(vec![value]), jsast::num(0)));
                    }
                }
                self.slot_of(JsPlace::Value(value), ty)
            }
            other => self.slot_of(other, ty),
        }
    }

    fn can_box_direct_value_view(
        &self,
        root_v: ValueId,
        result: Option<ValueId>,
        walk_ty: TypeId,
        mutable: bool,
        track_addr: bool,
    ) -> bool {
        // Rule 1: `root_v` is defined in the same block as `res` and has no other uses anywhere
        // (aside from no-op drops), so no alias can observe writes, identity, or interior mutability.
        if let Some(res) = result {
            let root_block = value_def_block(self.func, self.def_loc(root_v), root_v);
            let res_block = self.def_loc(res).map(|(b, _)| RBlockId(b));
            if root_block.is_some()
                && root_block == res_block
                && value_sole_view_use(self.func, root_v, res)
            {
                return true;
            }
        }
        if mutable || track_addr {
            return false;
        }
        // Rule 2: shared, address-unobserved borrow of a provably-`Freeze` direct value.
        if self
            .func
            .ty(root_v)
            .is_some_and(|rt| ty_is_provably_freeze(self.table, rt))
            && ty_is_provably_freeze(self.table, walk_ty)
        {
            return true;
        }
        // Rule 3: shared, address-unobserved view whose transitive uses are strictly local reads.
        result.is_some_and(|res| self.view_uses_are_local_readonly(res))
    }

    fn view_uses_are_local_readonly(&self, res: ValueId) -> bool {
        let mut queue = vec![res];
        let mut seen = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &self.func.blocks {
                let mut used_in_term = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        used_in_term = true;
                    }
                });
                if used_in_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {}
                        OpKind::Field { base, .. } | OpKind::Discriminant(base) if *base == cur => {
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == cur
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == cur && path.is_empty() => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    /// True iff every transitive leaf use of `result` in the current function is an `atomic_*`
    /// intrinsic on the pointed-to scalar (so a 1-byte `AtomicU8`/`AtomicI8` field slot
    /// `{ $b: obj, $o: "field" }` works directly via `read_byte`/`write_byte` without `_field_view`).
    fn raw_view_only_atomic_uses(&self, result: ValueId) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(res_ty) = func.ty(result) else {
            return false;
        };
        let Some(seed_pt_raw) = value::pointee_of(table, table.peeled(res_ty)) else {
            return false;
        };
        if table.crosses_transparent_union(seed_pt_raw) {
            return false;
        }
        let seed_pt = table.peeled(seed_pt_raw);
        let mut queue = vec![result];
        let mut seen = BTreeSet::new();
        let mut saw_atomic = false;

        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &func.blocks {
                let mut used_in_term = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        used_in_term = true;
                    }
                });
                if used_in_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v,
                            to,
                            ..
                        } if *v == cur => {
                            let peeled_to = table.peeled(*to);
                            if !matches!(
                                value::kind(table, peeled_to),
                                Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                            ) {
                                return false;
                            }
                            let Some(to_pt) = value::pointee_of(table, peeled_to) else {
                                return false;
                            };
                            if table.crosses_transparent_union(to_pt)
                                || table.peeled(to_pt) != seed_pt
                            {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            ty,
                            variant: 0,
                            active_field: None,
                            fields,
                        } if matches!(
                            table.get(*ty).map(|d| &d.kind),
                            Some(
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            )
                        ) && fields
                            .iter()
                            .filter(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))
                            .count()
                            == 1 =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else { return false };
                            if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                                queue.push(r);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur && path.as_slice() == [Proj::Deref] => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::RawView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(mut cur_ty) = func
                                .ty(cur)
                                .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
                            else {
                                return false;
                            };
                            for step in &path[1..] {
                                let Proj::Field { field, ty } = *step else {
                                    return false;
                                };
                                let Some(desc) = table.field(cur_ty, None, FieldIdx(field)) else {
                                    return false;
                                };
                                if !matches!(desc.key, FieldKey::Transparent) {
                                    return false;
                                }
                                cur_ty = ty;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur)
                                && !args[1..].contains(&cur)
                                && self
                                    .interns
                                    .str(*name)
                                    .is_some_and(|n| n.starts_with("atomic_")) =>
                        {
                            saw_atomic = true;
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    }
                }
            }
        }
        saw_atomic
    }

    /// The slot naming a place: the place walk, run backwards (`place.rs::slot_of`).
    fn slot_of(&self, place: JsPlace, ty: TypeId) -> Res<Expr> {
        match place {
            JsPlace::Elem { base, index } if reborrowed(&base, &index).is_some() => {
                Ok(reborrowed(&base, &index)
                    .cloned()
                    .unwrap_or_else(jsast::undefined))
            }
            JsPlace::Elem { base, index } => Ok(ptr::slot(base, index)),
            JsPlace::Field { base, name } => Ok(ptr::slot(base, jsast::string(name))),
            JsPlace::Slot { pointer, .. } | JsPlace::Array { pointer, .. } => Ok(pointer),
            JsPlace::FlatSub {
                buf, off, width, ..
            } => {
                let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
                Ok(super::super::ptr::sequenced_vec(
                    pre,
                    ptr::window_slot(buf_tail, off, width),
                ))
            }
            JsPlace::ByteAt { buf, off, .. } => Ok(ptr::slot(buf, off)),
            JsPlace::SoaElem {
                buf, off, sub_path, ..
            } => {
                if sub_path.is_empty() {
                    Ok(ptr::slot(buf, off))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "escaping slot pointer to SoA nested sub-aggregate",
                    ))
                }
            }
            JsPlace::SoaBool { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to SoA bool field",
            )),
            JsPlace::FlatI64Elem { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to FlatI64Array element",
            )),
            JsPlace::SplitI64Field { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to split i64 struct field",
            )),
            JsPlace::Utf16CodeUnit { str_expr, idx_expr } => Ok(ptr::slot(
                jsast::array(vec![jsast::method_call(
                    str_expr,
                    "charCodeAt",
                    vec![idx_expr],
                )]),
                jsast::num(0),
            )),
            // No storage, so no slot either: the pointer is the address the run shares.
            JsPlace::Unit(address) => Ok(address),
            JsPlace::Deref(value) if self.table.is_zst(ty) => Ok(value),
            JsPlace::Local(name) => {
                if self.table.is_indirect(ty) {
                    Ok(self.ref_to_raw(ty, jsast::id(name)))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "the address of a direct value that is not in a cell (the place has no container to be the buf of)",
                    ))
                }
            }
            JsPlace::Deref(value) | JsPlace::Value(value) => {
                if self.table.is_indirect(ty) {
                    Ok(self.ref_to_raw(ty, value))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "the address of a direct value that is not in a cell (the place has no container to be the buf of)",
                    ))
                }
            }
        }
    }

    pub fn ptr_metadata(&self, pointer_ty: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, pointer_ty) else {
            return Err(decline(OpClass::Rvalue, "PtrMetadata of a non-pointer"));
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Slice(_)) => {
                if self.is_utf16_str_slice_ty(pointee) {
                    Ok(jsast::member(value, "length"))
                } else {
                    Ok(self.slice_len(value))
                }
            }
            Some(TypeKind::Dynamic { .. }) => Ok(jsast::member(value, META)),
            Some(TypeKind::Str) => Ok(if self.is_fat_str_ptr(pointer_ty) {
                self.slice_len(value)
            } else {
                self.str_len(value)
            }),
            _ if table.get(pointee).is_some_and(|d| d.layout.is_sized()) => Ok(jsast::undefined()),
            _ if table.unsized_tail(pointee).is_some() => Ok(jsast::member(value, META)),
            _ => Err(decline(
                OpClass::Rvalue,
                "PtrMetadata of a pointee whose metadata has no JavaScript form",
            )),
        }
    }
}

fn value_def_block(func: &Func, def_loc: Option<(u32, u32)>, v: ValueId) -> Option<RBlockId> {
    if let Some((b, _)) = def_loc {
        return Some(RBlockId(b));
    }
    func.blocks
        .iter_enumerated()
        .find(|(_, block)| block.params.contains(&v))
        .map(|(bi, _)| bi)
}

fn value_sole_view_use(func: &Func, root_v: ValueId, view_res: ValueId) -> bool {
    let mut view_uses = 0usize;
    for block in &func.blocks {
        let mut used_in_term = false;
        block.term.for_each_use(|u| {
            if u == root_v {
                used_in_term = true;
            }
        });
        if used_in_term {
            return false;
        }
        for op in block.all_ops() {
            let mut used = false;
            op.kind.for_each_use(|u| {
                if u == root_v {
                    used = true;
                }
            });
            if !used {
                continue;
            }
            if op.result == Some(view_res) {
                let is_direct_view = match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } => {
                        *r == root_v
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == root_v))
                    }
                    _ => false,
                };
                if !is_direct_view {
                    return false;
                }
                view_uses += 1;
            } else if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == root_v && path.is_empty()
            ) {
                continue;
            } else {
                return false;
            }
        }
    }
    view_uses == 1
}

fn ty_is_provably_freeze(table: &TypeTable, ty: TypeId) -> bool {
    let mut stack = vec![ty];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        match value::kind(table, cur) {
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::FnDef { .. },
            ) => {}
            Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
            Some(TypeKind::Array { element, .. }) => stack.push(*element),
            Some(TypeKind::Closure { upvars, .. }) => stack.extend(upvars.iter().copied()),
            Some(TypeKind::Pattern(base)) => stack.push(*base),
            _ => return false,
        }
    }
    true
}
