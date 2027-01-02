//! Root-place lowering and projection walking (`Deref`, `Field`, `Downcast`).

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness;
use mires_jir_ssa::repr::{Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, BUF, META, OFF, PTR};
use mires_object::jir::semantic::CastKind;
use mires_object::jir::types::{
    AdtKind, EnumRepr, FieldIdx, FieldKey, SpecializedEnumRepr, TypeId, TypeKind, VariantIdx,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::value::{self, field_expr, is_slot};
use super::super::{decline, shim_call, JsCx, Res};
use super::slice::StepPos;
use super::tail::{TailCarry, TailProj};
use super::{
    field_descriptors, field_key_expr, flat_offset_const, is_object, reborrowed, DerefCarry,
    FieldPlaceMeta, JsPlace, PlaceMeta, SlotAccess, StrPlace, UnionFieldAccess, Walk, WalkPurpose,
    WalkState,
};

struct FieldStep {
    field: u32,
    field_ty: TypeId,
    carried: DerefCarry,
    prev_meta: PlaceMeta,
    has_more: bool,
    has_non_transparent_more: bool,
}

/// Returns `true` when any projection remaining after a `Proj::Field` step is NOT a transparent
/// non-ZST wrapper peel (e.g. `ManuallyDrop<T>.0`).
fn path_has_non_transparent_more(
    table: &mires_object::jir::types::TypeTable,
    start_ty: TypeId,
    rest: &[Proj],
) -> bool {
    let mut cur_ty = start_ty;
    for step in rest {
        match step {
            Proj::Field { field, ty } => {
                let is_trans = table
                    .field(cur_ty, None, FieldIdx(*field))
                    .is_some_and(|d| matches!(d.key, FieldKey::Transparent) && !table.is_zst(*ty));
                if !is_trans {
                    return true;
                }
                cur_ty = *ty;
            }
            _ => return true,
        }
    }
    false
}

impl<'a> JsCx<'a> {
    /// The place a root names, before any projection: an SSA value's storage or a cell.
    pub fn root_place(&mut self, root: &Root, path_is_empty: bool) -> Res<(JsPlace, TypeId)> {
        match root {
            Root::Value(v) => {
                let ty = self.ty_of(*v)?;
                if self.is_soa_boxed_value(*v) {
                    let name = self.name_of(*v).ok_or_else(|| {
                        decline(
                            OpClass::Place,
                            format!("SoA-boxed value {} has no name", v.0),
                        )
                    })?;
                    return Ok((
                        JsPlace::SoaElem {
                            buf: jsast::id(name),
                            off: jsast::num(0),
                            elem_ty: ty,
                            sub_path: Vec::new(),
                        },
                        ty,
                    ));
                }
                if path_is_empty && self.soa_layout(ty).is_some() {
                    return Err(decline(
                        OpClass::Place,
                        format!("unboxed SoA value {} reached empty-path root_place", v.0),
                    ));
                }
                let expr = self.expr_of(*v)?;
                let place = match expr {
                    Expr::Ident(name) => JsPlace::Local(name),
                    other => JsPlace::Value(other),
                };
                Ok((place, ty))
            }
            Root::Cell(cell) => {
                let ty = self.cell_ty(*cell)?;
                if self.is_soa_boxed_cell(*cell) {
                    let name = self.cell_name(*cell)?.to_owned();
                    return Ok((
                        JsPlace::SoaElem {
                            buf: jsast::id(name),
                            off: jsast::num(0),
                            elem_ty: ty,
                            sub_path: Vec::new(),
                        },
                        ty,
                    ));
                }
                let name = self.cell_name(*cell)?.to_owned();
                let place = if self.cell_boxed(*cell) {
                    JsPlace::Elem {
                        base: jsast::id(name),
                        index: jsast::num(0),
                    }
                } else {
                    JsPlace::Local(name)
                };
                Ok((place, ty))
            }
        }
    }

    /// Whether `v` is an inlined `BorrowView`/`RawView` whose place walk lands inside an SoA
    /// element (`JsPlace::SoaElem`). Used to unfold chained `&mut vec[i].sub` -> `&mut s.field`
    /// views in `walk_place` without materializing a forbidden sub-aggregate reference.
    pub(in super::super) fn is_inline_soa_view(&self, mut v: ValueId) -> bool {
        if self
            .plans
            .soa
            .is_none_or(crate::plan::soa_vec::SoaPlan::is_empty)
        {
            return false;
        }
        for _ in 0..8 {
            if !self.is_inline(v) {
                return false;
            }
            let Some(Op {
                kind: OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
                ..
            }) = self.def_of(v)
            else {
                return false;
            };
            if let Root::Value(inner_v) = root {
                if self.state.has_soa_elem_or_sub(*inner_v) {
                    return true;
                }
            }
            if let Some(mut cur_ty) = self.func.root_ty(*root) {
                for step in path {
                    let peeled = self.table.peeled(cur_ty);
                    match step {
                        Proj::Deref => {
                            if let Some(pointee) = value::pointee_of(self.table, cur_ty) {
                                if self.soa_layout(pointee).is_some() {
                                    return true;
                                }
                                cur_ty = pointee;
                            } else {
                                break;
                            }
                        }
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            if let Some(
                                TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. },
                            ) = self.table.get(peeled).map(|d| &d.kind)
                            {
                                if self.soa_layout(*elem).is_some() {
                                    return true;
                                }
                                cur_ty = *elem;
                            } else {
                                break;
                            }
                        }
                        Proj::Field { ty, .. } => {
                            if self.soa_layout(*ty).is_some() {
                                return true;
                            }
                            cur_ty = *ty;
                        }
                        Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                    }
                }
            }
            match (root, path.first()) {
                (Root::Value(inner_v), Some(Proj::Deref)) => v = *inner_v,
                _ => return false,
            }
        }
        false
    }

    /// The place walk (`place.rs::walk_place`).
    pub fn walk_place(&mut self, root: &Root, path: &[Proj]) -> Res<Walk> {
        self.walk_place_with(root, path, false)
    }

    /// Walks a place for a pure value read (`OpKind::Deref`), allowing multi-field union steps to
    /// emit dynamic field punning without mutating the union object via `__rt.union_field`.
    pub(crate) fn walk_place_for_read(&mut self, root: &Root, path: &[Proj]) -> Res<Walk> {
        let flat_fields = self.flat_fields_plan();
        self.walk_place_inner(root, path, false, WalkPurpose::ReadValue, flat_fields)
    }

    /// Walks a place using an explicit [`crate::plan::flat_fields::FlatFieldsPlan`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by unit tests and coordinator FlatFields integration"
        )
    )]
    pub(crate) fn walk_place_with_flat_fields(
        &mut self,
        root: &Root,
        path: &[Proj],
        flat_fields: Option<&crate::plan::flat_fields::FlatFieldsPlan>,
    ) -> Res<Walk> {
        self.walk_place_inner(root, path, false, WalkPurpose::Place, flat_fields)
    }

    pub(super) fn walk_place_with(
        &mut self,
        root: &Root,
        path: &[Proj],
        track_addr: bool,
    ) -> Res<Walk> {
        let flat_fields = self.flat_fields_plan();
        self.walk_place_inner(root, path, track_addr, WalkPurpose::Place, flat_fields)
    }

    fn walk_place_inner(
        &mut self,
        root: &Root,
        path: &[Proj],
        track_addr: bool,
        purpose: WalkPurpose,
        flat_fields: Option<&crate::plan::flat_fields::FlatFieldsPlan>,
    ) -> Res<Walk> {
        if let Some(walk) = self.try_walk_byte_view_place(root, path)? {
            return Ok(walk);
        }
        let (current, ty, meta, start_step) = match (root, path.first()) {
            (Root::Value(v), Some(Proj::Deref)) if self.state.has_soa_elem_or_sub(*v) => {
                let pointee = value::pointee_of(self.table, self.ty_of(*v)?)
                    .ok_or_else(|| decline(OpClass::Place, "SoA view without pointee"))?;
                let place = match self.state.soa_binding(*v).cloned() {
                    Some(super::super::SoaBinding::SubField(r)) => JsPlace::SoaElem {
                        buf: r.buf,
                        off: r.off,
                        elem_ty: r.elem_ty,
                        sub_path: r.sub_path,
                    },
                    Some(super::super::SoaBinding::Elem(r)) => JsPlace::SoaElem {
                        buf: r.buf,
                        off: r.off,
                        elem_ty: pointee,
                        sub_path: Vec::new(),
                    },
                    _ => unreachable!("checked has_soa_elem_or_sub"),
                };
                (place, pointee, PlaceMeta::Plain, 1usize)
            }
            (Root::Value(v), Some(Proj::Deref)) if self.is_inline_soa_view(*v) => {
                let Some(Op {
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
                }) = self.def_of(*v)
                else {
                    unreachable!("checked by is_inline_soa_view")
                };
                let inner = self.walk_place(inner_root, inner_path)?;
                let meta = if inner.meta.is_object_value() {
                    PlaceMeta::ObjectValue
                } else {
                    PlaceMeta::Plain
                };
                (inner.place, inner.ty, meta, 1usize)
            }
            (Root::Value(v), Some(Proj::Deref))
                if flat_fields.is_some()
                    && self
                        .inline_flat_fields_sub_view_target(*v, flat_fields)
                        .is_some() =>
            {
                let (inner_root, inner_path) = self
                    .inline_flat_fields_sub_view_target(*v, flat_fields)
                    .expect("checked above");
                let inner = self.walk_place_inner(
                    inner_root,
                    inner_path,
                    track_addr,
                    purpose,
                    flat_fields,
                )?;
                (inner.place, inner.ty, PlaceMeta::Plain, 1usize)
            }
            (Root::Value(v), Some(Proj::Deref))
                if flat_fields.is_some()
                    && self
                        .resolve_flat_fields_sub_ref_with(*v, flat_fields)
                        .is_some() =>
            {
                let (prefix, sub_ty) = self
                    .resolve_flat_fields_sub_ref_with(*v, flat_fields)
                    .expect("checked above");
                let base = self.expr_of(*v)?;
                (
                    JsPlace::FlatFieldsSub {
                        base,
                        prefix,
                        ty: sub_ty,
                    },
                    sub_ty,
                    PlaceMeta::Plain,
                    1usize,
                )
            }
            (Root::Value(v), Some(_))
                if !self.plans.byte_views.raw_byte_derefs()
                    && self.is_inline(*v)
                    && self.is_pod_flat_alias_field(*v) =>
            {
                if let Some((root_base, total_off, width, sub_ty)) =
                    self.peel_inline_pod_flat_sub_value(*v)
                {
                    let buf = self.expr_of(root_base)?;
                    (
                        JsPlace::FlatSub {
                            buf,
                            off: jsast::num(total_off as f64),
                            width,
                            ty: sub_ty,
                        },
                        sub_ty,
                        PlaceMeta::Plain,
                        0usize,
                    )
                } else {
                    let (current, ty) = self.root_place(root, path.is_empty())?;
                    let meta = if matches!(root, Root::Value(_)) && is_object(self.table, ty) {
                        PlaceMeta::ObjectValue
                    } else {
                        PlaceMeta::Plain
                    };
                    (current, ty, meta, 0usize)
                }
            }
            _ => {
                let (current, ty) = self.root_place(root, path.is_empty())?;
                // An SSA value has no storage of its own: an aggregate one is held as the object.
                let meta = if matches!(root, Root::Value(_)) && is_object(self.table, ty) {
                    PlaceMeta::ObjectValue
                } else {
                    PlaceMeta::Plain
                };
                (current, ty, meta, 0usize)
            }
        };
        let mut state = WalkState {
            current,
            ty,
            variant: None,
            carry: DerefCarry::None,
            meta,
            unboxed_string: false,
            track_addr,
            purpose,
            flat_fields,
        };

        for (step, proj) in path.iter().enumerate().skip(start_step) {
            let prev_meta = std::mem::take(&mut state.meta);
            let carried = std::mem::replace(&mut state.carry, DerefCarry::None);
            state.unboxed_string = false;
            let has_more = step + 1 < path.len();
            let pos = StepPos {
                root,
                step,
                has_more,
            };

            match proj {
                Proj::Deref => self.step_deref(root, step, &mut state)?,
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    let has_non_transparent_more =
                        path_has_non_transparent_more(self.table, *field_ty, &path[step + 1..]);
                    self.step_field(
                        FieldStep {
                            field: *field,
                            field_ty: *field_ty,
                            carried,
                            prev_meta,
                            has_more,
                            has_non_transparent_more,
                        },
                        &mut state,
                    )?;
                }
                Proj::Index(index) => self.step_index(pos, *index, carried, &mut state)?,
                Proj::ConstantIndex {
                    offset: idx_offset,
                    from_end,
                    ..
                } => self.step_constant_index(pos, *idx_offset, *from_end, carried, &mut state)?,
                Proj::Subslice { from, to, from_end } => {
                    self.step_subslice(pos, *from, *to, *from_end, &mut state)?;
                }
                Proj::Downcast { variant: index } => {
                    Self::step_downcast(*index, carried, prev_meta, &mut state);
                }
            }
        }
        Ok(Walk {
            place: state.current,
            ty: state.ty,
            meta: state.meta,
            unboxed_string: state.unboxed_string,
        })
    }

    /// Each JS code unit of a byte view is one byte, even inside a multibyte character.
    fn try_walk_byte_view_place(&mut self, root: &Root, path: &[Proj]) -> Res<Option<Walk>> {
        let (
            Root::Value(view),
            [Proj::Deref, step @ (Proj::Index(_) | Proj::ConstantIndex { .. })],
        ) = (root, path)
        else {
            return Ok(None);
        };
        let Some(bv) = self.byte_view(*view) else {
            return Ok(None);
        };
        let table = self.table;
        let (base, off, index) = match bv {
            super::super::ByteView::FullSlice { .. } => {
                let string = self.expr_of(*view)?;
                let index = match step {
                    Proj::Index(index) => self.expr_of(*index)?,
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => jsast::num(*offset as f64),
                    Proj::ConstantIndex { offset, .. } => jsast::binary(
                        BinOp::Sub,
                        jsast::member(string.clone(), "length"),
                        jsast::num(*offset as f64),
                    ),
                    _ => unreachable!("matched above"),
                };
                (string, None, index)
            }
            super::super::ByteView::VarSlice { .. } => {
                let base = self.byte_view_base_expr(bv, *view)?;
                let off = self.byte_view_off_expr(*view)?;
                let index = match step {
                    Proj::Index(index) => self.expr_of(*index)?,
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => jsast::num(*offset as f64),
                    Proj::ConstantIndex { offset, .. } => {
                        let len = self.byte_view_len_expr(*view)?;
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, len, jsast::num(*offset as f64)),
                            jsast::num(0),
                        )
                    }
                    _ => unreachable!("matched above"),
                };
                (base, Some(off), index)
            }
            super::super::ByteView::ThinPtr { .. } => {
                let Some(arr_len) = super::super::byte_view_analysis::is_immutable_byte_array_ptr(
                    table,
                    self.ty_of(*view)?,
                ) else {
                    return Ok(None);
                };
                let base = self.byte_view_base_expr(bv, *view)?;
                let off = self.byte_view_off_expr(*view)?;
                let index = match step {
                    Proj::Index(index) => self.expr_of(*index)?,
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => jsast::num(*offset as f64),
                    Proj::ConstantIndex { offset, .. } => {
                        jsast::num(arr_len.saturating_sub(*offset) as f64)
                    }
                    _ => unreachable!("matched above"),
                };
                (base, Some(off), index)
            }
        };
        let total = match off {
            None => index,
            Some(Expr::Num(0.0)) => index,
            Some(off) if matches!(index, Expr::Num(n) if n == 0.0) => off,
            Some(off) => jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Add, off, index),
                jsast::num(0),
            ),
        };
        let pointee = value::pointee_of(table, self.ty_of(*view)?)
            .ok_or_else(|| decline(OpClass::Place, "a byte view that is not a pointer"))?;
        let element = self.element_ty(pointee)?;
        Ok(Some(Walk {
            place: JsPlace::Value(jsast::method_call(base, "charCodeAt", vec![total])),
            ty: element,
            meta: PlaceMeta::Plain,
            unboxed_string: false,
        }))
    }

    fn step_deref(&mut self, root: &Root, step: usize, state: &mut WalkState<'_>) -> Res<()> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, state.ty) else {
            return Err(decline(
                OpClass::Place,
                format!(
                    "deref of non-pointer {:?} at projection {step} from {root:?}",
                    state.ty
                ),
            ));
        };
        // Nothing inside a place with no storage has storage either, and a pointer read out of no
        // storage is `undefined`.
        if matches!(state.current, JsPlace::Unit(_)) {
            state.current = JsPlace::Unit(jsast::undefined());
            state.ty = pointee;
            state.variant = None;
            return Ok(());
        }
        if self.soa_layout(pointee).is_some() {
            let cached = (step == 0)
                .then(|| match root {
                    Root::Value(v) => self
                        .state
                        .soa_ref(*v)
                        .map(|r| super::super::ptr::SlotParts::new(r.buf.clone(), r.off.clone())),
                    Root::Cell(_) => None,
                })
                .flatten();
            let super::super::ptr::SlotParts { buf, off } = match cached {
                Some(slot) => slot,
                None => {
                    let value = self.read_place(&state.current);
                    self.soa_unpack_slot_expr_for_place(value)
                }
            };
            state.current = JsPlace::SoaElem {
                buf,
                off,
                elem_ty: pointee,
                sub_path: Vec::new(),
            };
            state.meta = PlaceMeta::Plain;
            state.ty = pointee;
            state.variant = None;
            return Ok(());
        }
        let value = self.read_place(&state.current);
        let shape = table.peeled(pointee);
        let ptr_is_w2_linear = (step == 0
            && matches!(root, Root::Value(v) if self.ptr_world_of_val(Some(*v)).is_world2_linear()))
            || self
                .ptr_summary_of_val_or_expr(None, &value)
                .world
                .is_world2_linear();
        state.current = match value::kind(table, shape) {
            Some(TypeKind::Dynamic { .. }) => {
                state.meta = PlaceMeta::FatIdentity(value.clone());
                JsPlace::Deref(jsast::member(value, PTR))
            }
            Some(TypeKind::Slice(element)) => {
                if self.plans.byte_views.raw_byte_derefs() && value::is_raw(table, state.ty) {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(table, *element)
                    {
                        state.carry = DerefCarry::RawByteSlice { signed: *signed };
                    }
                }
                state.meta = PlaceMeta::FatIdentity(value.clone());
                JsPlace::Deref(value)
            }
            Some(TypeKind::Str) => {
                state.meta = PlaceMeta::Str(if value::is_mutable_ptr(table, state.ty) {
                    StrPlace::Fat {
                        mutable: true,
                        identity: Some(value.clone()),
                    }
                } else if self.is_fat_str_ptr(state.ty) {
                    StrPlace::Fat {
                        mutable: false,
                        identity: Some(value.clone()),
                    }
                } else {
                    StrPlace::Thin {
                        identity: value.clone(),
                    }
                });
                JsPlace::Deref(value)
            }
            _ if table.unsized_tail(shape).is_some() => {
                let is_raw_tail = value::is_raw(table, state.ty);
                let (raw, value) = if is_raw_tail {
                    (Some(value.clone()), self.raw_to_ref(pointee, value))
                } else {
                    (None, value)
                };
                state.meta = PlaceMeta::FatIdentity(value.clone());
                state.carry = DerefCarry::UnsizedTail {
                    meta: jsast::member(value.clone(), META),
                    raw,
                };
                JsPlace::Deref(jsast::member(value, PTR))
            }
            _ if is_slot(table, state.ty) && self.flat_i64_array_info(shape).is_some() => {
                return Err(decline(
                    OpClass::Place,
                    "slot pointer dereference of committed FlatI64Array",
                ));
            }
            _ if is_slot(table, state.ty)
                && !self.is_unboxed_box_deref(root, step, state.ty)
                && ptr_is_w2_linear
                && super::is_w2_pod_aggregate(table, pointee)
                && crate::analysis::ptr_world::w2_byte_array_shape(table, pointee).is_none() =>
            {
                JsPlace::Slot {
                    pointer: value,
                    access: SlotAccess::DirectScalar(pointee),
                }
            }
            _ if is_slot(table, state.ty)
                && !self.is_unboxed_box_deref(root, step, state.ty)
                && self.byte_layout_union_size(shape).is_some() =>
            {
                let size = self.byte_layout_union_size(shape).expect("checked");
                JsPlace::ByteLayoutSlot {
                    pointer: value,
                    size,
                }
            }
            _ if is_slot(table, state.ty)
                && self.flat_array_shape(shape).is_some()
                && !state
                    .flat_fields
                    .is_some_and(|p| p.standalone_array(table, shape).is_some()) =>
            {
                let (element, length) = self.flat_array_shape(shape).expect("checked");
                let pod_flat = self.pod_flat_layout(shape).map(|l| l.elem);
                JsPlace::Array {
                    pointer: value,
                    element,
                    length,
                    pod_flat,
                }
            }
            // Dereferencing a pointer to a zero-sized pointee (e.g. `*const ()`,
            // `&mut MaybeUninit<()>`, `Box<MaybeUninit<()>>`) has no storage; its address is
            // the pointer value itself, reading it is `undefined`, and writing it is a no-op.
            _ if table.is_zst(pointee) => JsPlace::Unit(value),
            _ if is_slot(table, state.ty) && !self.is_unboxed_box_deref(root, step, state.ty) => {
                let indirect = table.is_indirect(pointee)
                    || (table.crosses_transparent_union(pointee)
                        && table.is_indirect(table.peeled(pointee)));
                let access = if self.plans.byte_views.raw_byte_derefs() {
                    match value::kind(table, shape) {
                        Some(TypeKind::Integer {
                            width: mires_object::jir::types::IntWidth::W8,
                            signed,
                        }) => SlotAccess::DirectByte { signed: *signed },
                        _ if indirect => SlotAccess::IndirectAggregate(pointee),
                        _ if self.utf16_str_enabled()
                            && crate::analysis::utf16_str::is_u16_ty(table, pointee)
                            && !self.ptr_world_of_expr(&value).is_world2_linear()
                            && !self.ptr_world_of_expr(&value).needs_w2_guard() =>
                        {
                            SlotAccess::DirectU16
                        }
                        _ => SlotAccess::DirectScalar(pointee),
                    }
                } else if indirect {
                    SlotAccess::IndirectAggregate(pointee)
                } else if self.utf16_str_enabled()
                    && crate::analysis::utf16_str::is_u16_ty(table, pointee)
                {
                    SlotAccess::DirectU16
                } else {
                    SlotAccess::DirectScalar(pointee)
                };
                if step == 0
                    && matches!(access, SlotAccess::DirectScalar(_))
                    && !self.plans.byte_views.raw_byte_derefs()
                {
                    if let Root::Value(v) = root {
                        if let Some((buf, off)) = parse_plain_slot_literal(&value) {
                            let val_world = self.ptr_world_of_val(Some(*v));
                            let expr_world = self.ptr_world_of_expr(&value);
                            if jsast::is_droppable(&off)
                                && !val_world.is_world2_linear()
                                && !val_world.needs_w2_guard()
                                && !expr_world.is_world2_linear()
                                && !expr_world.needs_w2_guard()
                            {
                                if let Some(key_name) = self.resolve_const_field_slot_key(*v) {
                                    state.current = JsPlace::Field {
                                        base: buf,
                                        name: key_name,
                                    };
                                    state.ty = pointee;
                                    state.variant = None;
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
                JsPlace::Slot {
                    pointer: value,
                    access,
                }
            }
            // A reference to an aggregate: the pointee is the reference value.
            _ => {
                state.meta = if is_object(table, pointee) {
                    PlaceMeta::ObjectValue
                } else {
                    PlaceMeta::Plain
                };
                JsPlace::Deref(value)
            }
        };
        state.ty = pointee;
        state.variant = None;
        Ok(())
    }

    /// If every SSA definition reaching `seed` originates from a `BorrowView` ending on the exact
    /// same plain-identifier, non-`"__proto__"` named struct/enum field (including through `Copy`,
    /// `Move`, `Subtype`, same-pointee slot casts, local tuple/struct/closure `Aggregate` + `Field`,
    /// slot reborrows `&*p`, and loop/branch `BlockParam` phis), returns that constant JS property
    /// name so split physical-slot accesses `l[q]` lower directly to `l.x`.
    fn resolve_const_field_slot_key(&mut self, seed: ValueId) -> Option<String> {
        let table = self.table;
        let func = self.func;
        let mut queue = vec![seed];
        let mut seen = BTreeSet::new();
        let mut agreed_key: Option<String> = None;

        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if seen.len() > 64 {
                return None;
            }
            let cur_ty = func.ty(cur)?;
            if !is_slot(table, cur_ty) {
                return None;
            }
            if let Some((block_id, param_pos)) =
                func.blocks.iter_enumerated().find_map(|(bi, blk)| {
                    blk.params
                        .iter()
                        .position(|&p| p == cur)
                        .map(|pos| (bi, pos))
                })
            {
                if block_id == RBlockId(0) {
                    return None;
                }
                let mut found_edge = false;
                for blk in &func.blocks {
                    let mut push_edge = |target: &mires_jir_ssa::repr::BlockTarget| -> Option<()> {
                        if target.block == block_id {
                            found_edge = true;
                            queue.push(*target.args.get(param_pos)?);
                        }
                        Some(())
                    };
                    match &blk.term {
                        RTerm::Goto(t) => push_edge(t)?,
                        RTerm::Switch { cases, default, .. } => {
                            push_edge(default)?;
                            for c in cases {
                                push_edge(&c.target)?;
                            }
                        }
                        RTerm::Invoke { normal, unwind, .. } => {
                            push_edge(normal)?;
                            push_edge(unwind)?;
                        }
                        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
                    }
                }
                if !found_edge {
                    return None;
                }
                continue;
            }
            let def = self.def_of(cur)?;
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => queue.push(*src),
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => queue.push(*src),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr,
                    v: src,
                    from,
                    to,
                } if is_slot(table, *from)
                    && is_slot(table, *to)
                    && value::pointee_of(table, table.peeled(*from))
                        .zip(value::pointee_of(table, table.peeled(*to)))
                        .is_some_and(|(fp, tp)| table.peeled(fp) == table.peeled(tp)) =>
                {
                    queue.push(*src);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let base_def = self.def_of(*base)?;
                    let OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    } = &base_def.kind
                    else {
                        return None;
                    };
                    if !matches!(
                        table.get(*ty).map(|d| &d.kind),
                        Some(
                            TypeKind::Tuple(_)
                                | TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                }
                                | TypeKind::Closure { .. }
                                | TypeKind::CoroutineClosure { .. }
                        )
                    ) {
                        return None;
                    }
                    queue.push(*fields.get(*field as usize)?);
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref]
                    && func.ty(*src).is_some_and(|t| is_slot(table, t)) =>
                {
                    queue.push(*src);
                }
                OpKind::BorrowView { root, path, .. } if !path.is_empty() => {
                    let key = self.const_named_field_key_of_borrow(*root, path)?;
                    match &agreed_key {
                        None => agreed_key = Some(key),
                        Some(prev) if prev == &key => {}
                        Some(_) => return None,
                    }
                }
                _ => return None,
            }
        }
        agreed_key
    }

    fn const_named_field_key_of_borrow(&mut self, root: Root, path: &[Proj]) -> Option<String> {
        let table = self.table;
        let mut cur_ty = self.func.root_ty(root)?;
        if let Root::Value(v) = root {
            if self.state.has_soa_elem_or_sub(v)
                || self.is_inline_soa_view(v)
                || self.resolve_flat_fields_sub_ref(v).is_some()
                || self.is_pod_flat_alias_field(v)
            {
                return None;
            }
        } else if let Root::Cell(c) = root {
            if self.is_soa_boxed_cell(c) {
                return None;
            }
        }
        if self.soa_layout(cur_ty).is_some()
            || self.pod_flat_layout(cur_ty).is_some()
            || self.flat_i64_array_info(cur_ty).is_some()
        {
            return None;
        }
        let mut variant: Option<u32> = None;
        let mut last_key: Option<String> = None;
        let flat_fields = self.flat_fields_plan();
        for proj in path {
            match proj {
                Proj::Deref => {
                    cur_ty = value::pointee_of(table, cur_ty)?;
                    if self.soa_layout(cur_ty).is_some()
                        || self.pod_flat_layout(cur_ty).is_some()
                        || self.flat_i64_array_info(cur_ty).is_some()
                    {
                        return None;
                    }
                    variant = None;
                    last_key = None;
                }
                Proj::Downcast { variant: v } => {
                    variant = Some(*v);
                }
                Proj::Field { field, ty } => {
                    let fd = table.field(cur_ty, variant.map(VariantIdx), FieldIdx(*field))?;
                    if matches!(fd.key, FieldKey::Transparent) && !table.is_zst(*ty) {
                        cur_ty = *ty;
                        variant = None;
                        continue;
                    }
                    if table.is_zst(*ty)
                        || !table.get(*ty).is_some_and(|d| d.layout.is_sized())
                        || self.soa_layout(*ty).is_some()
                        || self.pod_flat_layout(cur_ty).is_some()
                        || self.pod_flat_layout(*ty).is_some()
                    {
                        return None;
                    }
                    let parent_peeled = table.peeled(cur_ty);
                    if matches!(
                        value::kind(table, parent_peeled),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    ) {
                        return None;
                    }
                    if variant.is_some()
                        && matches!(
                            table.enum_repr(parent_peeled),
                            Some(EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(_)))
                        )
                    {
                        return None;
                    }
                    if variant.is_none()
                        && (self.is_smi_u32_field(cur_ty, *field)
                            || self.is_split_i64_field(cur_ty, *field)
                            || self.is_bare_arr_vec(parent_peeled)
                            || flat_fields
                                .and_then(|p| p.struct_layout(table, cur_ty))
                                .and_then(|l| l.field(*field))
                                .is_some())
                    {
                        return None;
                    }
                    let FieldKey::Name(name_id) = fd.key else {
                        return None;
                    };
                    let name = self.interns.str(name_id)?;
                    if !jsast::is_plain_ident(name) || name == jsast::PROTO_KEY {
                        return None;
                    }
                    last_key = Some(name.to_owned());
                    cur_ty = *ty;
                    variant = None;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let peeled = table.peeled(cur_ty);
                    if self.soa_array_layout(cur_ty).is_some()
                        || self.soa_slice_layout(cur_ty).is_some()
                        || self.flat_i64_array_info(cur_ty).is_some()
                        || self.is_utf16_str_slice_ty(cur_ty)
                        || flat_fields
                            .and_then(|p| p.standalone_array(table, cur_ty))
                            .is_some()
                    {
                        return None;
                    }
                    cur_ty = self.element_ty(peeled).ok()?;
                    variant = None;
                    last_key = None;
                }
                Proj::Subslice { .. } => return None,
            }
        }
        if table.is_zst(cur_ty)
            || table.is_indirect(cur_ty)
            || table.crosses_transparent_union(cur_ty)
            || self.flat_array_shape(table.peeled(cur_ty)).is_some()
        {
            return None;
        }
        last_key
    }

    /// Returns `true` iff the pointer being dereferenced at `step` is an unboxed `Box<T, Global>`
    /// (carrying bare indirect `T` directly) — either via `state.ty` itself or via a transparent
    /// `Field(0)` / `ElaborateBoxDerefs` raw-pointer chain (`Field(box, 0) -> Cast(Transmute) ->
    /// *const/*mut T` or `Deref(BorrowView([..., Field(0)])) -> Cast(Transmute)`) from an unboxed
    /// `Box<T, Global>`.
    fn is_unboxed_box_deref(&self, root: &Root, step: usize, state_ty: TypeId) -> bool {
        use mires_object::jir::semantic::CastKind;

        let heap = self.heap();
        if heap.unboxed_box_types().is_empty() {
            return false;
        }
        if heap.is_unboxed_box_ty(self.table, state_ty) {
            return true;
        }
        if step != 0 {
            return false;
        }
        let Root::Value(mut cur) = *root else {
            return false;
        };
        let state_pt = value::pointee_of(self.table, state_ty).map(|p| self.table.peeled(p));
        for _ in 0..8 {
            if self.ty_of(cur).is_ok_and(|ty| {
                heap.is_unboxed_box_ty(self.table, ty)
                    && value::pointee_of(self.table, ty).map(|p| self.table.peeled(p)) == state_pt
            }) {
                return true;
            }
            let Some(def) = self.def_of(cur) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => cur = *src,
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                    v: src,
                    from,
                    to,
                } if value::is_raw(self.table, *from)
                    && value::is_raw(self.table, *to)
                    && value::pointee_of(self.table, *from).map(|p| self.table.peeled(p))
                        == state_pt
                    && value::pointee_of(self.table, *to).map(|p| self.table.peeled(p))
                        == state_pt =>
                {
                    cur = *src;
                }
                OpKind::Field {
                    base: src,
                    variant: None,
                    field: 0,
                } if self.ty_of(*src).is_ok_and(|src_ty| {
                    self.table
                        .field(src_ty, None, FieldIdx(0))
                        .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent))
                }) =>
                {
                    cur = *src;
                }
                OpKind::Deref(ref_v) => {
                    let mut r = *ref_v;
                    for _ in 0..4 {
                        let Some(r_def) = self.def_of(r) else {
                            return false;
                        };
                        match &r_def.kind {
                            OpKind::Copy(s)
                            | OpKind::Move(s)
                            | OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: s,
                                ..
                            } => r = *s,
                            OpKind::BorrowView {
                                root: bv_root,
                                path: bv_path,
                                ..
                            } => {
                                return self.borrow_view_is_unboxed_box_field0(
                                    *bv_root, bv_path, state_pt,
                                );
                            }
                            _ => return false,
                        }
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    fn borrow_view_is_unboxed_box_field0(
        &self,
        root: Root,
        path: &[Proj],
        expected_pt: Option<TypeId>,
    ) -> bool {
        if !matches!(path.last(), Some(Proj::Field { field: 0, .. })) {
            return false;
        }
        let Some(mut cur_ty) = self.func.root_ty(root) else {
            return false;
        };
        for (idx, proj) in path.iter().enumerate() {
            let is_last = idx + 1 == path.len();
            match proj {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, cur_ty) else {
                        return false;
                    };
                    cur_ty = pt;
                }
                Proj::Field { field, ty } => {
                    if is_last {
                        return *field == 0
                            && self.heap().is_unboxed_box_ty(self.table, cur_ty)
                            && value::pointee_of(self.table, cur_ty).map(|p| self.table.peeled(p))
                                == expected_pt
                            && self
                                .table
                                .field(cur_ty, None, FieldIdx(0))
                                .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent));
                    }
                    cur_ty = *ty;
                }
                Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                        self.table.get(self.table.peeled(cur_ty)).map(|d| &d.kind)
                    else {
                        return false;
                    };
                    cur_ty = *element;
                }
            }
        }
        false
    }

    fn step_field(&mut self, step: FieldStep, state: &mut WalkState<'_>) -> Res<()> {
        let FieldStep {
            field,
            field_ty,
            carried,
            prev_meta,
            has_more,
            has_non_transparent_more,
        } = step;
        let table = self.table;
        let (key, field_offset) =
            match table.field(state.ty, state.variant.map(VariantIdx), FieldIdx(field)) {
                Some(descriptor) => (descriptor.key, descriptor.offset),
                None => {
                    return Err(decline(
                        OpClass::Place,
                        format!("field {field} of a type with no such field"),
                    ))
                }
            };
        // `TypeTable::field` short-circuits transparent wrappers to `FieldKey::Transparent` with
        // `offset: 0`, which is exact for the lone non-ZST field but loses the real byte offset of
        // a trailing ZST field (e.g. `struct S { head: u32, tail: () }` where `tail` is at +4).
        let field_offset = if matches!(key, FieldKey::Transparent) && table.is_zst(field_ty) {
            field_descriptors(table, state.ty, state.variant)
                .and_then(|fs| fs.get(field as usize))
                .map(|f| f.offset)
                .unwrap_or(field_offset)
        } else {
            field_offset
        };
        let is_smi = state.variant.is_none() && self.is_smi_u32_field(state.ty, field);
        let was_transparent_object =
            matches!(key, FieldKey::Transparent) && prev_meta.is_object_value();
        if matches!(state.current, JsPlace::ByteLayoutSub { .. }) {
            self.step_inside_byte_layout_sub(key, field_ty, field_offset, carried, state);
            return Ok(());
        }
        if matches!(
            state.current,
            JsPlace::SoaElem { .. }
                | JsPlace::FlatFieldsSub { .. }
                | JsPlace::FlatArrayDynElem { .. }
        ) {
            if matches!(key, FieldKey::Transparent) && !table.is_zst(field_ty) {
                if !matches!(state.current, JsPlace::SoaElem { .. }) {
                    state.carry = carried;
                }
                state.meta = PlaceMeta::Plain;
                state.ty = field_ty;
                state.variant = None;
                return Ok(());
            }
            return match state.current {
                JsPlace::SoaElem { .. } => {
                    self.step_soa_field(field, field_ty, field_offset, is_smi, state)
                }
                JsPlace::FlatFieldsSub { .. } => {
                    self.step_flat_fields_sub_field(field, field_ty, state)
                }
                JsPlace::FlatArrayDynElem { .. } => Err(decline(
                    OpClass::Place,
                    "non-transparent field projection on dynamically indexed FlatFields array element",
                )),
                _ => unreachable!("matched above"),
            };
        }
        if self.try_step_w2_pod_field(key, field_ty, field_offset, state) {
            return Ok(());
        }
        if matches!(state.current, JsPlace::Unit(_)) {
            // Still no storage, and still the same address.
            state.meta = if is_smi {
                PlaceMeta::SmiU32Field
            } else {
                PlaceMeta::Plain
            };
        } else if matches!(key, FieldKey::Transparent) && !table.is_zst(field_ty) {
            state.carry = carried;
            state.meta = match prev_meta {
                PlaceMeta::Field(mut f) => {
                    f.smi_u32 = is_smi;
                    PlaceMeta::Field(f)
                }
                PlaceMeta::Plain | PlaceMeta::SmiU32Field if is_smi => PlaceMeta::SmiU32Field,
                PlaceMeta::SmiU32Field => PlaceMeta::Plain,
                other => other,
            };
        } else if !table.get(field_ty).is_some_and(|d| d.layout.is_sized()) {
            let (tail, raw_tail) = match carried {
                DerefCarry::UnsizedTail { meta, raw } => (Some(meta), raw),
                _ => (None, None),
            };
            let base = self.read_place(&state.current);
            let (place, tail_carry, tail_meta) = self.tail_place(
                TailProj {
                    owner_ty: state.ty,
                    record: base,
                    key,
                    tail_ty: field_ty,
                    field_offset,
                },
                TailCarry {
                    meta: tail,
                    raw: raw_tail,
                    has_more,
                    track_addr: state.track_addr,
                },
            )?;
            state.current = place;
            state.carry = tail_carry;
            state.meta = tail_meta;
        } else if table.is_zst(field_ty) {
            self.step_zst_field(key, field_ty, field_offset, was_transparent_object, state);
            return Ok(());
        } else if let Some(v_idx) = state.variant {
            if let Some(EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti))) =
                table.enum_repr(table.peeled(state.ty))
            {
                let vi = mires_object::jir::types::VariantIdx(v_idx);
                if ti.variant(vi).and_then(|tv| tv.field_idx()) == Some(FieldIdx(field)) {
                    let base = self.read_place(&state.current);
                    state.current =
                        JsPlace::TaggedIntPayload(value::tagged_int_decode_payload(ti, vi, base));
                    state.meta = PlaceMeta::Plain;
                    state.ty = field_ty;
                    state.variant = None;
                    return Ok(());
                }
            }
            self.step_regular_field(
                field,
                key,
                field_ty,
                field_offset,
                is_smi,
                has_more,
                has_non_transparent_more,
                state,
            )?;
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && self.byte_layout_union_size(state.ty).is_some()
        {
            self.step_enter_byte_layout_union(field_ty, field_offset, state);
            return Ok(());
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && self.pod_flat_layout(state.ty).is_some()
        {
            self.step_pod_flat_field(field, field_ty, state)?;
            return Ok(());
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && state
                .flat_fields
                .and_then(|p| p.struct_layout(table, state.ty))
                .and_then(|l| l.field(field))
                .is_some_and(|f| {
                    matches!(
                        f,
                        crate::plan::flat_fields::FlatStructField::FlatArray { .. }
                            | crate::plan::flat_fields::FlatStructField::FlatStruct { .. }
                    )
                })
        {
            let prefix = match state
                .flat_fields
                .and_then(|p| p.struct_layout(table, state.ty))
                .and_then(|l| l.field(field))
            {
                Some(
                    crate::plan::flat_fields::FlatStructField::FlatArray { prefix, .. }
                    | crate::plan::flat_fields::FlatStructField::FlatStruct { prefix, .. },
                ) => prefix.clone(),
                _ => unreachable!("checked above"),
            };
            let base = self.read_place(&state.current);
            state.current = JsPlace::FlatFieldsSub {
                base,
                prefix,
                ty: field_ty,
            };
            state.meta = PlaceMeta::Plain;
            state.ty = field_ty;
            state.variant = None;
            return Ok(());
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && state
                .flat_fields
                .and_then(|p| p.struct_layout(table, state.ty))
                .and_then(|l| l.field(field))
                .is_some_and(|f| {
                    matches!(
                        f,
                        crate::plan::flat_fields::FlatStructField::UnboxedString { .. }
                    )
                })
        {
            let prop = match state
                .flat_fields
                .and_then(|p| p.struct_layout(table, state.ty))
                .and_then(|l| l.field(field))
            {
                Some(crate::plan::flat_fields::FlatStructField::UnboxedString { key, .. }) => {
                    key.clone()
                }
                _ => unreachable!("checked above"),
            };
            let base = self.read_place(&state.current);
            state.current = JsPlace::Field { base, name: prop };
            state.meta = PlaceMeta::Plain;
            state.unboxed_string = true;
            state.ty = field_ty;
            state.variant = None;
            return Ok(());
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && self.is_split_i64_field(state.ty, field)
        {
            if let Some((key_lo, key_hi, signed)) = self.split_i64_field_keys_for(state.ty, field) {
                let base = self.read_place(&state.current);
                state.current = JsPlace::SplitI64Field {
                    base,
                    key_lo,
                    key_hi,
                    signed,
                };
                state.meta = PlaceMeta::Plain;
                state.ty = field_ty;
                state.variant = None;
                return Ok(());
            }
            return Err(decline(
                OpClass::Place,
                "split i64 field missing property key metadata",
            ));
        } else {
            self.step_regular_field(
                field,
                key,
                field_ty,
                field_offset,
                is_smi,
                has_more,
                has_non_transparent_more,
                state,
            )?;
        }
        state.ty = field_ty;
        state.variant = None;
        Ok(())
    }

    fn try_step_w2_pod_field(
        &mut self,
        key: FieldKey,
        field_ty: TypeId,
        field_offset: u64,
        state: &mut WalkState<'_>,
    ) -> bool {
        let table = self.table;
        let (next_ptr, guarded_mixed) = match &state.current {
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectScalar(slot_ty),
            } => {
                if !super::is_w2_pod_aggregate(table, *slot_ty) {
                    return false;
                }
                (
                    super::w2_add_byte_offset(pointer.clone(), field_offset),
                    false,
                )
            }
            JsPlace::Slot {
                pointer,
                access: SlotAccess::IndirectAggregate(slot_ty),
            } => {
                if table.is_zst(field_ty)
                    || !super::is_w2_pod_aggregate(table, *slot_ty)
                    || !self
                        .ptr_summary_of_val_or_expr(None, pointer)
                        .world
                        .needs_w2_guard()
                {
                    return false;
                }
                let Ok(key_expr) = field_key_expr(self.interns, key) else {
                    return false;
                };
                if matches!(&key_expr, Expr::Str(s) if s == jsast::PROTO_KEY) {
                    return false;
                }
                let (setup, p_expr) = if matches!(pointer, Expr::Ident(_)) {
                    (None, pointer.clone())
                } else {
                    let tmp = self.alloc_temp();
                    (
                        Some(jsast::assign(
                            jsast::AssignTarget::ident(tmp.clone()),
                            pointer.clone(),
                        )),
                        jsast::id(tmp),
                    )
                };
                let w2_next = super::w2_add_byte_offset(p_expr.clone(), field_offset);
                let w1_next = ptr::slot(
                    jsast::index(ptr::slot_buf(p_expr.clone()), ptr::slot_off(p_expr.clone())),
                    key_expr,
                );
                let guarded = jsast::cond(Self::world2_ptr_guard(&p_expr), w2_next, w1_next);
                let next = match setup {
                    Some(init) => super::super::ptr::sequenced_vec(vec![init], guarded),
                    None => guarded,
                };
                (next, true)
            }
            _ => return false,
        };
        state.current = if table.is_zst(field_ty) {
            JsPlace::Unit(next_ptr)
        } else if let Some(TypeKind::Integer {
            width: mires_object::jir::types::IntWidth::W8,
            signed,
        }) = value::kind(table, table.peeled(field_ty))
        {
            JsPlace::Slot {
                pointer: next_ptr,
                access: SlotAccess::DirectByte { signed: *signed },
            }
        } else if guarded_mixed && table.is_indirect(field_ty) {
            JsPlace::Slot {
                pointer: next_ptr,
                access: SlotAccess::IndirectAggregate(field_ty),
            }
        } else {
            JsPlace::Slot {
                pointer: next_ptr,
                access: SlotAccess::DirectScalar(field_ty),
            }
        };
        state.meta = PlaceMeta::Plain;
        state.ty = field_ty;
        state.variant = None;
        true
    }

    fn step_zst_field(
        &mut self,
        key: FieldKey,
        field_ty: TypeId,
        field_offset: u64,
        was_transparent_object: bool,
        state: &mut WalkState<'_>,
    ) {
        let table = self.table;
        // A zero-sized field inside a non-ZST container (such as `ArcInner<Zst>::data` at
        // byte offset 8, or `slab::Entry::<()>::Occupied(())` inside `Vec<Entry<()>>`) has
        // no storage of its own. When whole-program heap analysis proves this ZST type's
        // address may be observed (e.g. `Arc::from_raw`, `ptr::byte_sub`, `Slab::key_of`),
        // preserve the enclosing container's byte-offset address (boxing bare indirect
        // containers via `__rt.box`). Otherwise, skip `__rt.box` so hot zero-sized fields
        // like `&self.alloc` (`Global`) and `HashSet`'s `()` pay zero WeakMap/slot overhead.
        let preserve_zst_addr = self.heap().zst_field_needs_addr(table, field_ty);
        if let JsPlace::FlatSub { buf, off, .. } | JsPlace::ByteLayoutSub { buf, off, .. } =
            &state.current
        {
            let addr = if preserve_zst_addr {
                let (pre, buf_tail) = super::super::ptr::peel_seq(buf.clone());
                super::super::ptr::sequenced_vec(
                    pre,
                    ptr::slot(buf_tail, flat_offset_const(off.clone(), field_offset)),
                )
            } else {
                jsast::undefined()
            };
            state.current = JsPlace::Unit(addr);
            state.meta = PlaceMeta::Plain;
            state.ty = field_ty;
            state.variant = None;
            return;
        }
        let parent_ty = table.peeled(state.ty);
        let parent_size = table
            .get(parent_ty)
            .and_then(|d| d.layout.size())
            .unwrap_or(0);
        let parent_slot = if parent_size > 0 {
            match &state.current {
                JsPlace::Slot { pointer, .. } if preserve_zst_addr => Some(pointer.clone()),
                JsPlace::Array { pointer, .. } | JsPlace::ByteLayoutSlot { pointer, .. }
                    if preserve_zst_addr =>
                {
                    Some(pointer.clone())
                }
                JsPlace::SoaElem { buf, off, .. } if preserve_zst_addr => {
                    Some(ptr::slot(buf.clone(), off.clone()))
                }
                JsPlace::Deref(value) if preserve_zst_addr && table.is_indirect(parent_ty) => {
                    Some(shim_call(ShimHelper::Box, vec![value.clone()]))
                }
                JsPlace::Local(_)
                | JsPlace::Field { .. }
                | JsPlace::Elem { .. }
                | JsPlace::Value(_)
                    if preserve_zst_addr
                        && was_transparent_object
                        && table.is_indirect(parent_ty) =>
                {
                    Some(shim_call(
                        ShimHelper::Box,
                        vec![self.read_place(&state.current)],
                    ))
                }
                JsPlace::Elem { base, index } if preserve_zst_addr => Some(
                    reborrowed(base, index)
                        .cloned()
                        .unwrap_or_else(|| ptr::slot(base.clone(), index.clone())),
                ),
                JsPlace::Field { base, name } if preserve_zst_addr => {
                    Some(ptr::slot(base.clone(), jsast::string(name.clone())))
                }
                JsPlace::Local(name) if preserve_zst_addr && table.is_indirect(parent_ty) => {
                    Some(shim_call(ShimHelper::Box, vec![jsast::id(name.clone())]))
                }
                JsPlace::Value(value) if preserve_zst_addr && table.is_indirect(parent_ty) => {
                    Some(shim_call(ShimHelper::Box, vec![value.clone()]))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(slot) = parent_slot {
            let addr = self.zst_field_addr(slot, parent_size, field_offset);
            state.current = JsPlace::Unit(addr);
            state.meta = PlaceMeta::Plain;
        } else if !preserve_zst_addr
            || matches!(
                table.enum_repr(parent_ty),
                Some(EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { fieldless: true }
                        | SpecializedEnumRepr::NullNiche { .. }
                        | SpecializedEnumRepr::SentinelNiche { .. }
                        | SpecializedEnumRepr::ZeroNicheU32 { .. }
                        | SpecializedEnumRepr::ErrBox { .. }
                        | SpecializedEnumRepr::TypeofUnion(_)
                        | SpecializedEnumRepr::TaggedInt(_)
                ))
            )
        {
            state.current = JsPlace::Unit(jsast::undefined());
            state.meta = PlaceMeta::Plain;
        } else {
            let base = self.read_place(&state.current);
            state.current = JsPlace::from_expr(field_expr(self.interns, base, key));
            state.meta = PlaceMeta::Field(FieldPlaceMeta {
                smi_u32: false,
                owned_slot: true,
                parent_slot: None,
                track_parent_slot: None,
                field_offset,
                parent_size,
                needs_zero_offset_addr_meta: false,
                union_field: None,
            });
        }
        state.ty = field_ty;
        state.variant = None;
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal step helper threading field index, metadata, and tail-step flags"
    )]
    fn step_regular_field(
        &mut self,
        field: u32,
        key: FieldKey,
        field_ty: TypeId,
        field_offset: u64,
        is_smi: bool,
        has_more: bool,
        has_non_transparent_more: bool,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        let table = self.table;
        let parent_peeled = table.peeled(state.ty);
        let parent_size = table
            .get(parent_peeled)
            .and_then(|d| d.layout.size())
            .unwrap_or(0);
        let is_tuple_idx = matches!(key, FieldKey::Index(_));
        let slot_parent = match &state.current {
            JsPlace::Slot { pointer, .. } => Some(pointer.clone()),
            _ => None,
        };
        let parent_slot = match &state.current {
            JsPlace::Slot { pointer, .. } if field_offset > 0 => {
                Some((pointer.clone(), key, field_offset))
            }
            _ => None,
        };
        let is_multi_field_union = state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && matches!(
                value::kind(table, parent_peeled),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { fields, .. },
                    ..
                }) if fields.len() > 1
            );
        let base = if state.track_addr
            && !has_more
            && field_offset == 0
            && parent_size > 0
            && !is_multi_field_union
            && matches!(
                state.current,
                JsPlace::Slot {
                    access: SlotAccess::IndirectAggregate(_),
                    ..
                }
            )
            && self
                .heap()
                .ty_needs_field_box_tracking(table, parent_peeled)
        {
            if let Some(ps) = slot_parent.as_ref().filter(|e| matches!(e, Expr::Ident(_))) {
                shim_call(
                    ShimHelper::TrackElem,
                    vec![
                        ptr::slot_buf(ps.clone()),
                        ptr::slot_off(ps.clone()),
                        jsast::num(parent_size as f64),
                    ],
                )
            } else {
                self.read_place(&state.current)
            }
        } else {
            self.read_place(&state.current)
        };
        if state.purpose == WalkPurpose::ReadValue
            && is_multi_field_union
            && !table.is_zst(field_ty)
        {
            if let Some(punned) = self.emit_dynamic_union_field_pun(
                base.clone(),
                parent_peeled,
                field,
                key,
                field_ty,
            )? {
                state.current = JsPlace::Value(punned);
                state.meta = PlaceMeta::Plain;
                return Ok(());
            }
        }
        let is_union_agg_step = state.purpose == WalkPurpose::Place
            && has_non_transparent_more
            && table.is_indirect(field_ty)
            && matches!(
                value::kind(table, parent_peeled),
                Some(TypeKind::Adt {
                    kind: mires_object::jir::types::AdtKind::Union { .. },
                    ..
                })
            );
        state.current = if is_union_agg_step {
            let is_arr = self.flat_array_shape(field_ty).is_some();
            let key_expr = match self.field_key(key, OpClass::Place)? {
                super::super::ResolvedFieldKey::Name(name) => jsast::string(name),
                super::super::ResolvedFieldKey::Index(i) => jsast::string(format!("_{i}")),
                super::super::ResolvedFieldKey::Transparent => jsast::string(String::new()),
            };
            JsPlace::Value(shim_call(
                ShimHelper::UnionField,
                vec![base, key_expr, Expr::Bool(is_arr)],
            ))
        } else if state.track_addr
            && has_more
            && table.is_indirect(field_ty)
            && self.flat_i64_array_info(field_ty).is_none()
            && self.heap().ty_needs_field_box_tracking(table, field_ty)
        {
            let key_expr = field_key_expr(self.interns, key)?;
            let mut args = vec![
                base,
                key_expr,
                jsast::num(field_offset as f64),
                jsast::num(parent_size as f64),
            ];
            if let Some(ps) = slot_parent
                .as_ref()
                .filter(|e| matches!(e, Expr::Ident(_)))
                .cloned()
            {
                args.push(ps);
            }
            JsPlace::Value(shim_call(ShimHelper::TrackField, args))
        } else if state.variant.is_none()
            && self.is_bare_arr_vec(parent_peeled)
            && matches!(key, FieldKey::Name(id) if self.interns.str(id) == Some("len"))
        {
            JsPlace::from_expr(jsast::member(base, "length"))
        } else {
            JsPlace::from_expr(field_expr(self.interns, base, key))
        };
        let owned_slot = !is_union_agg_step;
        let union_field = (is_multi_field_union
            && !is_union_agg_step
            && !has_non_transparent_more
            && !table.is_zst(field_ty))
        .then_some(UnionFieldAccess {
            union_ty: parent_peeled,
            field_idx: field,
        });
        let parent_needs_bo0 = field_offset == 0
            && owned_slot
            && field_descriptors(table, parent_peeled, state.variant)
                .is_some_and(|fs| fs.len() == 1 || fs.iter().any(|f| f.offset > 0));
        state.meta = if owned_slot || is_smi || parent_slot.is_some() || union_field.is_some() {
            PlaceMeta::Field(FieldPlaceMeta {
                smi_u32: is_smi,
                owned_slot,
                parent_slot,
                track_parent_slot: slot_parent,
                field_offset,
                parent_size,
                needs_zero_offset_addr_meta: is_tuple_idx || parent_needs_bo0,
                union_field,
            })
        } else {
            PlaceMeta::Plain
        };
        Ok(())
    }

    fn step_inside_byte_layout_sub(
        &self,
        key: FieldKey,
        field_ty: TypeId,
        field_offset: u64,
        carried: DerefCarry,
        state: &mut WalkState<'_>,
    ) {
        let JsPlace::ByteLayoutSub { buf, off, .. } =
            std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()))
        else {
            unreachable!("step_inside_byte_layout_sub called on non-ByteLayoutSub");
        };
        let next_off = if matches!(key, FieldKey::Transparent) && !self.table.is_zst(field_ty) {
            state.carry = carried;
            off
        } else {
            super::super::byte_layout_union::add_byte_offset(off, field_offset)
        };
        state.current = self.collapse_byte_layout_sub(buf, next_off, field_ty);
        state.meta = PlaceMeta::Plain;
        state.ty = field_ty;
        state.variant = None;
    }

    fn step_enter_byte_layout_union(
        &mut self,
        field_ty: TypeId,
        field_offset: u64,
        state: &mut WalkState<'_>,
    ) {
        let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
        let (buf, off) = match current {
            JsPlace::ByteLayoutSlot { pointer, size } => {
                self.unwrap_byte_layout_slot(pointer, size)
            }
            other => (self.read_place(&other), jsast::num(0.0)),
        };
        let next_off = super::super::byte_layout_union::add_byte_offset(off, field_offset);
        state.current = self.collapse_byte_layout_sub(buf, next_off, field_ty);
        state.meta = PlaceMeta::Plain;
        state.ty = field_ty;
        state.variant = None;
    }

    /// Collapses a byte-offset sub-place inside a Tier-1 `BYTE_LAYOUT` union's `Uint8Array` to
    /// `Unit` (ZST), `Elem` (unsigned `u8`), `FlatSub` (indirect `[u8; N]` / `PodFlat(U8)`), or
    /// `ByteLayoutSub` (any other POD scalar or composite).
    pub(super) fn collapse_byte_layout_sub(&self, buf: Expr, off: Expr, ty: TypeId) -> JsPlace {
        let table = self.table;
        if table.is_zst(ty) {
            let addr = if self.heap().zst_field_needs_addr(table, ty) {
                let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
                super::super::ptr::sequenced_vec(pre, ptr::slot(buf_tail, off))
            } else {
                jsast::undefined()
            };
            return JsPlace::Unit(addr);
        }
        let peeled = table.peeled(ty);
        let scalar = super::super::byte_layout_union::peel_pod_scalar(table, peeled);
        if matches!(
            table.get(scalar).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            })
        ) {
            return JsPlace::elem(buf, off);
        }
        if table.is_indirect(ty) {
            if let Some(layout) = self.pod_flat_layout(peeled) {
                if layout.elem == crate::plan::pod_flat::PodFlatElem::U8 {
                    return JsPlace::FlatSub {
                        buf,
                        off,
                        width: layout.len,
                        ty,
                    };
                }
            }
            if let Some(TypeKind::Array { element, length }) = table.get(peeled).map(|d| &d.kind) {
                let elem_scalar = super::super::byte_layout_union::peel_pod_scalar(table, *element);
                if matches!(
                    table.get(elem_scalar).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: mires_object::jir::types::IntWidth::W8,
                    })
                ) {
                    return JsPlace::FlatSub {
                        buf,
                        off,
                        width: *length,
                        ty,
                    };
                }
            }
        }
        JsPlace::ByteLayoutSub { buf, off, ty }
    }

    fn step_soa_field(
        &mut self,
        field: u32,
        field_ty: TypeId,
        field_offset: u64,
        is_smi: bool,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        let JsPlace::SoaElem {
            buf,
            off,
            elem_ty,
            sub_path,
        } = &state.current
        else {
            unreachable!("step_soa_field called on non-SoaElem place");
        };
        let (buf, off, elem_ty, sub_path) = (buf.clone(), off.clone(), *elem_ty, sub_path.clone());
        let table = self.table;
        let mut col_is_smi_u32 = false;
        if table.is_zst(field_ty) {
            let preserve_zst_addr = self.heap().zst_field_needs_addr(table, field_ty);
            let parent_size = table
                .get(table.peeled(elem_ty))
                .and_then(|d| d.layout.size())
                .unwrap_or(0);
            let mut total_offset = field_offset;
            let mut cur_t = table.peeled(elem_ty);
            for &fi in &sub_path {
                if let Some(fd) = table.field(cur_t, None, FieldIdx(fi)) {
                    total_offset = total_offset.saturating_add(fd.offset);
                    cur_t = table.peeled(fd.ty);
                }
            }
            let addr = if preserve_zst_addr && parent_size > 0 {
                self.zst_field_addr(ptr::slot(buf, off), parent_size, total_offset)
            } else {
                jsast::undefined()
            };
            state.current = JsPlace::Unit(addr);
        } else if let Some(layout) = self.soa_layout(elem_ty) {
            let Some(child) = layout.aggregate_at(&sub_path).and_then(|a| a.child(field)) else {
                return Err(decline(
                    OpClass::Place,
                    format!("SoA field {field} missing from layout"),
                ));
            };
            match child.kind {
                crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                    let col = &layout.fields[col_idx];
                    col_is_smi_u32 = col.scalar == crate::plan::soa_vec::SoaScalar::SmiU32;
                    if col.scalar.is_bool() {
                        let buf = self.resolve_hoisted_soa_buf(buf);
                        state.current = JsPlace::SoaBool {
                            buf,
                            col: col.col_name.clone(),
                            off,
                        };
                    } else {
                        state.current = JsPlace::elem(self.soa_col_expr(buf, &col.col_name), off);
                    }
                }
                crate::plan::soa_vec::SoaChildKind::Nested(_) => {
                    let mut next_path = sub_path;
                    next_path.push(field);
                    state.current = JsPlace::SoaElem {
                        buf,
                        off,
                        elem_ty,
                        sub_path: next_path,
                    };
                }
            }
        } else {
            return Err(decline(
                OpClass::Place,
                format!("SoA layout missing for field {field}"),
            ));
        }
        state.ty = field_ty;
        state.variant = None;
        state.meta = if is_smi || col_is_smi_u32 {
            PlaceMeta::SmiU32Field
        } else {
            PlaceMeta::Plain
        };
        Ok(())
    }

    /// Returns `true` iff `v` (`&String`) originates from a shared `BorrowView` ending on a
    /// committed [`crate::plan::flat_fields::FlatStructField::UnboxedString`] field (through
    /// `Copy`/`Move`/`Subtype` renames and immutable `[Proj::Deref]` reborrows), meaning its
    /// lowered JS expression is already the bare JS string rather than a `{ s: ... }` wrapper.
    pub(in super::super) fn is_unboxed_string_borrow(&self, mut v: ValueId) -> bool {
        let Some(ff) = self.flat_fields_plan() else {
            return false;
        };
        if ff.is_empty() {
            return false;
        }
        let mut seen = std::collections::BTreeSet::new();
        while seen.insert(v) {
            let Some(vdef) = self.func.values.get(v) else {
                return false;
            };
            if vdef.carrier != mires_jir_ssa::repr::Carrier::Baseline
                || self.table.pointer_form(vdef.ty)
                    != Some(mires_object::jir::types::PointerForm::Thin)
            {
                return false;
            }
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if path.as_slice() == [Proj::Deref] => {
                    v = *src;
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: false,
                } => {
                    return crate::plan::flat_fields::is_unboxed_string_borrow_place(
                        self.func, self.table, ff, root, path,
                    );
                }
                _ => return false,
            }
        }
        false
    }

    /// If `v` is a thin local reference (`&Sub` / `&mut Sub`) produced by a `BorrowView` ending on
    /// a `FlatFieldsSub` (or a `Copy`/`Move`/`Subtype` alias of one), returns `(prefix, sub_ty)` so
    /// dereferencing `v` lands directly on `JsPlace::FlatFieldsSub { base: expr_of(v), prefix, ty }`
    /// with zero temporary sub-object allocation.
    pub(in super::super) fn resolve_flat_fields_sub_ref(
        &self,
        v: ValueId,
    ) -> Option<(String, TypeId)> {
        self.resolve_flat_fields_sub_ref_with(v, self.flat_fields_plan())
    }

    pub(super) fn resolve_flat_fields_sub_ref_with(
        &self,
        v: ValueId,
        flat_fields: Option<&crate::plan::flat_fields::FlatFieldsPlan>,
    ) -> Option<(String, TypeId)> {
        let ff = flat_fields?;
        if ff.is_empty() {
            return None;
        }
        self.resolve_flat_fields_sub_ref_depth(v, ff, 0)
    }

    fn resolve_flat_fields_sub_ref_depth(
        &self,
        mut v: ValueId,
        ff: &crate::plan::flat_fields::FlatFieldsPlan,
        depth: usize,
    ) -> Option<(String, TypeId)> {
        if depth >= 16 {
            return None;
        }
        for _ in 0..16 {
            let v_ty = self.ty_of(v).ok()?;
            if self.table.pointer_form(v_ty) != Some(mires_object::jir::types::PointerForm::Thin) {
                return None;
            }
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    v = *src;
                }
                OpKind::BorrowView { root, path, .. } => {
                    // Only treat `v` as a zero-allocation prefixed parent alias when
                    // `borrow_view_for` lowered `v` to `base` (local-only sub-borrow), NOT when
                    // `v` was materialized as a standalone snapshot (`read_flat_fields_sub`).
                    if !self.plan.physical_slots.contains(&v)
                        && crate::plan::flat_fields::is_local_flat_fields_sub_borrow(
                            self.func, self.table, v,
                        )
                    {
                        return self.walk_flat_fields_sub_prefix(root, path, ff, depth + 1);
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn inline_flat_fields_sub_view_target(
        &self,
        mut v: ValueId,
        flat_fields: Option<&crate::plan::flat_fields::FlatFieldsPlan>,
    ) -> Option<(&'a Root, &'a [Proj])> {
        let ff = flat_fields?;
        if ff.is_empty() {
            return None;
        }
        for _ in 0..8 {
            if !self.is_inline(v) {
                return None;
            }
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView { root, path, .. } => {
                    if !self.plan.physical_slots.contains(&v)
                        && crate::plan::flat_fields::is_local_flat_fields_sub_borrow(
                            self.func, self.table, v,
                        )
                    {
                        return self
                            .walk_flat_fields_sub_prefix(root, path, ff, 0)
                            .map(|_| (root, path.as_slice()));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn walk_flat_fields_sub_prefix(
        &self,
        root: &Root,
        path: &[Proj],
        ff: &crate::plan::flat_fields::FlatFieldsPlan,
        depth: usize,
    ) -> Option<(String, TypeId)> {
        let table = self.table;
        let (mut sub, mut cur_ty, start_step) = match (root, path.first()) {
            (Root::Value(inner), Some(Proj::Deref)) => {
                if let Some((prefix, sub_ty)) =
                    self.resolve_flat_fields_sub_ref_depth(*inner, ff, depth)
                {
                    (Some((prefix, sub_ty)), sub_ty, 1usize)
                } else {
                    (None, self.func.root_ty(*root)?, 0usize)
                }
            }
            _ => (None, self.func.root_ty(*root)?, 0usize),
        };
        let mut downcast = false;
        for proj in &path[start_step..] {
            match proj {
                Proj::Deref => {
                    sub = None;
                    downcast = false;
                    cur_ty = value::pointee_of(table, cur_ty)?;
                }
                Proj::Downcast { .. } => {
                    downcast = true;
                }
                Proj::Field { field, ty } => {
                    let is_transparent = !downcast
                        && table
                            .field(cur_ty, None, FieldIdx(*field))
                            .is_some_and(|f| f.key == FieldKey::Transparent);
                    if is_transparent {
                        if let Some((_, ref mut sub_ty)) = sub {
                            *sub_ty = *ty;
                        }
                        cur_ty = *ty;
                        downcast = false;
                        continue;
                    }
                    if let Some((prefix, sub_ty)) = sub.take() {
                        match crate::plan::flat_fields::resolve_flat_sub_field_key(
                            table,
                            self.interns,
                            Some(ff),
                            sub_ty,
                            *field,
                        )? {
                            crate::plan::flat_fields::FlatSubFieldStep::NestedSub(sub_prefix) => {
                                let full = crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(
                                    &prefix,
                                    &sub_prefix,
                                );
                                sub = Some((full, *ty));
                            }
                            crate::plan::flat_fields::FlatSubFieldStep::Leaf(_)
                            | crate::plan::flat_fields::FlatSubFieldStep::Zst => {
                                sub = None;
                            }
                        }
                    } else if !downcast {
                        if let Some(
                            crate::plan::flat_fields::FlatStructField::FlatArray { prefix, .. }
                            | crate::plan::flat_fields::FlatStructField::FlatStruct {
                                prefix, ..
                            },
                        ) = ff
                            .struct_layout(table, cur_ty)
                            .and_then(|l| l.field(*field))
                        {
                            sub = Some((prefix.clone(), *ty));
                        }
                    }
                    cur_ty = *ty;
                    downcast = false;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    sub = None;
                    downcast = false;
                    let peeled = table.peeled(cur_ty);
                    cur_ty = match table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            *element
                        }
                        _ => return None,
                    };
                }
                Proj::Subslice { .. } => return None,
            }
        }
        sub
    }

    fn step_flat_fields_sub_field(
        &mut self,
        field: u32,
        field_ty: TypeId,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        let JsPlace::FlatFieldsSub { base, prefix, ty } =
            std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()))
        else {
            unreachable!("step_flat_fields_sub_field called on non-FlatFieldsSub place");
        };
        let Some(step) = crate::plan::flat_fields::resolve_flat_sub_field_key(
            self.table,
            self.interns,
            state.flat_fields,
            ty,
            field,
        ) else {
            return Err(decline(
                OpClass::Place,
                "FlatFieldsSub field missing property key metadata",
            ));
        };
        let is_leaf = matches!(step, crate::plan::flat_fields::FlatSubFieldStep::Leaf(_));
        state.current = match step {
            crate::plan::flat_fields::FlatSubFieldStep::Zst => JsPlace::Unit(jsast::undefined()),
            crate::plan::flat_fields::FlatSubFieldStep::Leaf(key) => JsPlace::Field {
                base,
                name: crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(&prefix, &key),
            },
            crate::plan::flat_fields::FlatSubFieldStep::NestedSub(sub_prefix) => {
                JsPlace::FlatFieldsSub {
                    base,
                    prefix: crate::plan::flat_fields::FlatFieldsPlan::sub_field_key(
                        &prefix,
                        &sub_prefix,
                    ),
                    ty: field_ty,
                }
            }
        };
        state.meta = if is_leaf && self.is_smi_u32_field(ty, field) {
            PlaceMeta::SmiU32Field
        } else {
            PlaceMeta::Plain
        };
        state.ty = field_ty;
        state.variant = None;
        Ok(())
    }

    fn step_pod_flat_field(
        &mut self,
        field: u32,
        field_ty: TypeId,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        let Some(layout) = self.pod_flat_layout(state.ty) else {
            return Err(decline(
                OpClass::Place,
                format!("PodFlat layout missing for field {field}"),
            ));
        };
        let Some(field_kind) = layout.fields.get(field as usize).cloned() else {
            return Err(decline(
                OpClass::Place,
                format!("PodFlat field {field} out of bounds"),
            ));
        };
        let parent_len = layout.len;
        let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
        let (buf, base_off, exact_len) = match current {
            JsPlace::FlatSub { buf, off, .. } => (buf, off, None),
            JsPlace::Array {
                pointer, length, ..
            } => {
                let hoisted = if let Expr::Ident(name) = &pointer {
                    self.unique_ssa_ident_value(name).and_then(|v| {
                        self.state
                            .loop_hoist
                            .unwindowed_ptrs
                            .get(&(v, length))
                            .cloned()
                    })
                } else {
                    None
                };
                if let Some(binding) = hoisted {
                    (binding.buf, binding.off, None)
                } else {
                    let unwindowed = self
                        .lower_unwindow_cx(
                            super::super::ptr::WindowSlotExpr::from_expr(pointer),
                            length,
                        )
                        .into_expr();
                    let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
                    (
                        super::super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                        ptr::slot_off(slot),
                        None,
                    )
                }
            }
            JsPlace::Slot { pointer, .. } => {
                let unwindowed = self
                    .lower_unwindow_cx(
                        super::super::ptr::WindowSlotExpr::from_expr(pointer),
                        parent_len,
                    )
                    .into_expr();
                let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
                (
                    super::super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                    ptr::slot_off(slot),
                    None,
                )
            }
            JsPlace::Deref(expr) | JsPlace::Value(expr) => (expr, jsast::num(0), Some(parent_len)),
            JsPlace::Local(name) => (jsast::id(name), jsast::num(0), Some(parent_len)),
            JsPlace::Field { base, name } => {
                (jsast::member(base, name), jsast::num(0), Some(parent_len))
            }
            JsPlace::Elem { base, index } => {
                (jsast::index(base, index), jsast::num(0), Some(parent_len))
            }
            other => (self.read_place(&other), jsast::num(0), None),
        };
        match field_kind {
            crate::plan::pod_flat::PodFlatFieldKind::Zst => {
                state.current = JsPlace::Unit(jsast::undefined());
            }
            crate::plan::pod_flat::PodFlatFieldKind::ByteLeaf { offset: byte_off } => {
                let total_off = flat_offset_const(base_off, byte_off);
                if dynamic_witness::enabled() {
                    let super::super::ptr::SlotParts {
                        buf: checked_buf,
                        off: checked_off,
                    } = self.pod_flat_guard_buf_expr(
                        buf,
                        exact_len,
                        total_off,
                        1,
                        "PodFlat place ByteLeaf length/bounds violated",
                    );
                    state.current = JsPlace::elem(checked_buf, checked_off);
                } else {
                    state.current = JsPlace::elem(buf, total_off);
                }
            }
            crate::plan::pod_flat::PodFlatFieldKind::SubBytes {
                offset: byte_off,
                len,
                ty: sub_ty,
            } => {
                let total_off = flat_offset_const(base_off, byte_off);
                let super::super::ptr::SlotParts {
                    buf,
                    off: total_off,
                } = if dynamic_witness::enabled() {
                    self.pod_flat_guard_buf_expr(
                        buf,
                        exact_len,
                        total_off,
                        len,
                        "PodFlat place SubBytes length/bounds violated",
                    )
                } else {
                    super::super::ptr::SlotParts::new(buf, total_off)
                };
                state.current = JsPlace::FlatSub {
                    buf,
                    off: total_off,
                    width: len,
                    ty: sub_ty,
                };
            }
        }
        state.ty = field_ty;
        state.variant = None;
        state.meta = PlaceMeta::Plain;
        Ok(())
    }

    /// Byte-offset address of a zero-sized field inside a `parent_size`-byte container slot.
    fn zst_field_addr(&mut self, pointer: Expr, parent_size: u64, field_offset: u64) -> Expr {
        let scaled = shim_call(
            ShimHelper::Scale,
            vec![pointer, jsast::num(parent_size as f64)],
        );
        if field_offset == 0 {
            return scaled;
        }
        let (setup, slot) = self.reread(scaled, &[BUF, OFF, ptr::SCALE]);
        let num_branch = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Add, slot.clone(), jsast::num(field_offset as f64)),
            jsast::num(0),
        );
        let slot_branch = jsast::object(vec![
            (BUF.to_owned(), ptr::slot_buf(slot.clone())),
            (
                OFF.to_owned(),
                jsast::binary(
                    BinOp::Add,
                    ptr::slot_off(slot.clone()),
                    jsast::num(field_offset as f64),
                ),
            ),
            (
                ptr::SCALE.to_owned(),
                jsast::member(slot.clone(), ptr::SCALE),
            ),
        ]);
        let shifted = jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::type_of(slot),
                jsast::string("number"),
            ),
            num_branch,
            slot_branch,
        );
        super::super::ptr::sequenced(setup, shifted)
    }

    fn step_downcast(
        variant: u32,
        carried: DerefCarry,
        prev_meta: PlaceMeta,
        state: &mut WalkState<'_>,
    ) {
        state.variant = Some(variant);
        state.carry = carried;
        state.meta = match prev_meta {
            PlaceMeta::ObjectValue => PlaceMeta::ObjectValue,
            PlaceMeta::Field(mut f) => {
                f.smi_u32 = false;
                PlaceMeta::Field(f)
            }
            PlaceMeta::Plain
            | PlaceMeta::FatIdentity(_)
            | PlaceMeta::Str(_)
            | PlaceMeta::SmiU32Field => PlaceMeta::Plain,
        };
    }
}

/// Extracts `(buf, off)` from a plain two-field slot object literal `{ $b: buf, $o: off }`
/// (such as a `plan.physical_slots` binding `{ $b: x$buf, $o: x$off }`), failing closed on any
/// metadata-bearing slot (`$bo`, `$ps`, `$s`, `$w`, `$es`, `$f`) or opaque identifier.
fn parse_plain_slot_literal(expr: &Expr) -> Option<(Expr, Expr)> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    if entries.len() != 2 {
        return None;
    }
    if entries[0].0.as_str() == BUF && entries[1].0.as_str() == OFF {
        Some((entries[0].1.clone(), entries[1].1.clone()))
    } else {
        None
    }
}
