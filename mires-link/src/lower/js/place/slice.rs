//! Indexing, constant-indexing, and subslice projection steps.

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness;
use mires_jir_ssa::repr::{Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, BUF, OFF};
use mires_object::jir::types::{TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ptr::WindowSlotExpr;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};
use super::{
    element_is_unit, flat_offset_const, flat_offset_expr, offset, DerefCarry, JsPlace, WalkState,
};

/// Position of an index projection within a place walk.
#[derive(Clone, Copy)]
pub(super) struct StepPos<'a> {
    pub(super) root: &'a Root,
    pub(super) step: usize,
    pub(super) has_more: bool,
}

impl<'a> JsCx<'a> {
    pub(super) fn step_index(
        &mut self,
        pos: StepPos<'_>,
        index: ValueId,
        carried: DerefCarry,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        let StepPos {
            root,
            step,
            has_more,
        } = pos;
        let track_addr = state.track_addr;
        let element = self.element_ty(state.ty)?;
        if let Some(address) = self.unit_element(&state.current, state.ty, element) {
            // The index is not spelled, so `fuse` never makes it an inline value
            // ([`reaches_unit`]): it was evaluated where it was defined.
            state.current = JsPlace::Unit(address);
        } else {
            let index = self.expr_of(index)?;
            let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
            state.current = match current {
                JsPlace::FlatFieldsSub { base, prefix, ty } => {
                    let Some(TypeKind::Array {
                        element: arr_elem,
                        length,
                    }) = self.table.get(self.table.peeled(ty)).map(|d| &d.kind)
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "dynamic index on non-array FlatFieldsSub",
                        ));
                    };
                    let len = *length as usize;
                    if !(crate::plan::flat_fields::MIN_FLAT_ARRAY_LEN
                        ..=crate::plan::flat_fields::MAX_FLAT_ARRAY_LEN)
                        .contains(&len)
                    {
                        return Err(decline(
                            OpClass::Place,
                            "dynamic index of committed FlatFields embedded array outside supported length",
                        ));
                    }
                    let keys = (0..len)
                        .map(|i| {
                            crate::plan::flat_fields::FlatFieldsPlan::sub_index_key(&prefix, i)
                        })
                        .collect();
                    JsPlace::FlatArrayDynElem {
                        base,
                        keys,
                        idx: index,
                        elem_ty: *arr_elem,
                    }
                }
                JsPlace::FlatArrayDynElem { .. } => {
                    return Err(decline(
                        OpClass::Place,
                        "nested dynamic index on FlatArrayDynElem",
                    ));
                }
                JsPlace::Array {
                    pointer, length, ..
                } => self.unwindow_element_place(pointer, length, index),
                JsPlace::ByteLayoutSub { buf, off, .. } => {
                    let elem_size = value::size_of(self.table, element).ok_or_else(|| {
                        decline(OpClass::Place, "ByteLayoutSub index of unsized element")
                    })?;
                    let next_off = super::super::byte_layout_union::add_scaled_byte_offset(
                        off, index, elem_size,
                    );
                    self.collapse_byte_layout_sub(buf, next_off, element)
                }
                JsPlace::FlatSub {
                    buf, off, width, ..
                } => {
                    if dynamic_witness::enabled() {
                        let super::super::ptr::SlotParts {
                            buf: checked_buf,
                            off: checked_off,
                        } = self.pod_flat_guard_index_expr(
                            buf,
                            off,
                            index,
                            width,
                            "PodFlat FlatSub dynamic index out of bounds",
                        );
                        JsPlace::elem(checked_buf, checked_off)
                    } else {
                        JsPlace::elem(buf, flat_offset_expr(off, index))
                    }
                }
                other => {
                    let base = self.read_place(&other);
                    if let DerefCarry::RawByteSlice { signed } = carried {
                        let (setup, slot) = self.reread(base, &[BUF, OFF]);
                        JsPlace::ByteAt {
                            buf: super::super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                            off: offset(ptr::slot_off(slot), index),
                            signed,
                        }
                    } else if self.soa_slice_layout(state.ty).is_some() {
                        let super::super::ptr::SlotParts { buf, off: base_off } =
                            self.soa_unpack_slot_expr_for_place(base);
                        let total_off = if self.is_zero_slice_off(root, step, &base_off) {
                            index
                        } else {
                            offset(base_off, index)
                        };
                        JsPlace::SoaElem {
                            buf,
                            off: total_off,
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if self.soa_array_layout(state.ty).is_some() {
                        JsPlace::SoaElem {
                            buf: base,
                            off: index,
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if let Some(arr_layout) = state
                        .flat_fields
                        .and_then(|p| p.standalone_array(self.table, state.ty))
                    {
                        if !(crate::plan::flat_fields::MIN_FLAT_ARRAY_LEN
                            ..=crate::plan::flat_fields::MAX_FLAT_ARRAY_LEN)
                            .contains(&arr_layout.len)
                            || arr_layout.keys.len() != arr_layout.len
                        {
                            return Err(decline(
                                OpClass::Place,
                                "dynamic index of committed FlatFields standalone array outside supported length",
                            ));
                        }
                        JsPlace::FlatArrayDynElem {
                            base,
                            keys: arr_layout.keys.clone(),
                            idx: index,
                            elem_ty: arr_layout.elem_ty,
                        }
                    } else if let Some(info) = self.flat_i64_array_info(state.ty) {
                        JsPlace::FlatI64Elem {
                            buf: base,
                            index,
                            signed: info.signed,
                        }
                    } else if self.is_utf16_str_slice_ty(state.ty) {
                        JsPlace::Utf16CodeUnit {
                            str_expr: base,
                            idx_expr: index,
                        }
                    } else {
                        self.element_place(state.ty, base, index)
                    }
                }
            };
            if track_addr
                && has_more
                && self.table.is_indirect(element)
                && self.heap().ty_needs_field_box_tracking(self.table, element)
            {
                let next = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
                state.current = match next {
                    JsPlace::Elem { base, index } => {
                        let elem_size = value::size_of(self.table, element).unwrap_or(1);
                        JsPlace::Value(shim_call(
                            ShimHelper::TrackElem,
                            vec![base, index, jsast::num(elem_size as f64)],
                        ))
                    }
                    other => other,
                };
            }
        }
        state.ty = element;
        state.variant = None;
        Ok(())
    }

    pub(super) fn step_constant_index(
        &mut self,
        pos: StepPos<'_>,
        idx_offset: u64,
        from_end: bool,
        carried: DerefCarry,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        let StepPos {
            root,
            step,
            has_more,
        } = pos;
        let track_addr = state.track_addr;
        let element = self.element_ty(state.ty)?;
        if let Some(address) = self.unit_element(&state.current, state.ty, element) {
            state.current = JsPlace::Unit(address);
        } else {
            let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
            state.current = match current {
                JsPlace::FlatFieldsSub { base, prefix, ty } => {
                    let Some(TypeKind::Array { length, .. }) =
                        self.table.get(self.table.peeled(ty)).map(|d| &d.kind)
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "ConstantIndex on non-array FlatFieldsSub",
                        ));
                    };
                    let idx = if from_end {
                        length.saturating_sub(idx_offset)
                    } else {
                        idx_offset
                    };
                    if idx >= *length {
                        return Err(decline(
                            OpClass::Place,
                            "ConstantIndex out of bounds on FlatFieldsSub array",
                        ));
                    }
                    JsPlace::Field {
                        base,
                        name: crate::plan::flat_fields::FlatFieldsPlan::sub_index_key(
                            &prefix,
                            idx as usize,
                        ),
                    }
                }
                JsPlace::FlatArrayDynElem { .. } => {
                    return Err(decline(
                        OpClass::Place,
                        "ConstantIndex on dynamically indexed FlatFields array element",
                    ));
                }
                JsPlace::Array {
                    pointer, length, ..
                } => {
                    let index = if from_end {
                        length.saturating_sub(idx_offset)
                    } else {
                        idx_offset
                    };
                    self.unwindow_element_place(pointer, length, jsast::num(index as f64))
                }
                JsPlace::ByteLayoutSub { buf, off, ty } => {
                    let Some(TypeKind::Array { length, .. }) =
                        self.table.get(self.table.peeled(ty)).map(|d| &d.kind)
                    else {
                        return Err(decline(
                            OpClass::Place,
                            "ConstantIndex on non-array ByteLayoutSub",
                        ));
                    };
                    let idx = if from_end {
                        length.saturating_sub(idx_offset)
                    } else {
                        idx_offset
                    };
                    let elem_size = value::size_of(self.table, element).ok_or_else(|| {
                        decline(
                            OpClass::Place,
                            "ByteLayoutSub ConstantIndex of unsized element",
                        )
                    })?;
                    let byte_delta = idx.checked_mul(elem_size).ok_or_else(|| {
                        decline(
                            OpClass::Place,
                            "ByteLayoutSub ConstantIndex byte offset overflow",
                        )
                    })?;
                    let next_off =
                        super::super::byte_layout_union::add_byte_offset(off, byte_delta);
                    self.collapse_byte_layout_sub(buf, next_off, element)
                }
                JsPlace::FlatSub {
                    buf, off, width, ..
                } => {
                    let index = if from_end {
                        width.saturating_sub(idx_offset)
                    } else {
                        idx_offset
                    };
                    JsPlace::elem(buf, flat_offset_const(off, index))
                }
                other => {
                    let base = self.read_place(&other);
                    if let Some(arr_layout) = state
                        .flat_fields
                        .and_then(|p| p.standalone_array(self.table, state.ty))
                    {
                        let idx = if from_end {
                            (arr_layout.len as u64).saturating_sub(idx_offset)
                        } else {
                            idx_offset
                        };
                        let Some(key) = arr_layout.keys.get(idx as usize) else {
                            return Err(decline(
                                OpClass::Place,
                                "ConstantIndex out of bounds on FlatFields standalone array",
                            ));
                        };
                        JsPlace::Field {
                            base,
                            name: key.clone(),
                        }
                    } else if let Some(info) = self.flat_i64_array_info(state.ty) {
                        let idx = if from_end {
                            (info.len as u64).saturating_sub(idx_offset)
                        } else {
                            idx_offset
                        };
                        JsPlace::FlatI64Elem {
                            buf: base,
                            index: jsast::num(idx as f64),
                            signed: info.signed,
                        }
                    } else if let Some((_, length)) = self.soa_array_layout(state.ty) {
                        let idx = if from_end {
                            length.saturating_sub(idx_offset)
                        } else {
                            idx_offset
                        };
                        JsPlace::SoaElem {
                            buf: base,
                            off: jsast::num(idx as f64),
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if self.soa_slice_layout(state.ty).is_some() {
                        let (buf, base_off, index) = if from_end {
                            let (setup, slot) = self.reread(base, &[BUF, OFF, ptr::LEN]);
                            let buf =
                                super::super::ptr::sequenced(setup, ptr::slot_buf(slot.clone()));
                            let base_off = ptr::slot_off(slot.clone());
                            let index = jsast::binary(
                                BinOp::Sub,
                                ptr::slot_len(slot),
                                jsast::num(idx_offset as f64),
                            );
                            (buf, base_off, index)
                        } else {
                            let super::super::ptr::SlotParts { buf, off: base_off } =
                                self.soa_unpack_slot_expr_for_place(base);
                            (buf, base_off, jsast::num(idx_offset as f64))
                        };
                        let total_off = if self.is_zero_slice_off(root, step, &base_off) {
                            index
                        } else {
                            offset(base_off, index)
                        };
                        JsPlace::SoaElem {
                            buf,
                            off: total_off,
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if self.is_utf16_str_slice_ty(state.ty) {
                        if from_end {
                            let (setup, s) = self.reread(base, &[]);
                            let idx = jsast::binary(
                                BinOp::Sub,
                                jsast::member(s.clone(), "length"),
                                jsast::num(idx_offset as f64),
                            );
                            JsPlace::Utf16CodeUnit {
                                str_expr: super::super::ptr::sequenced(setup, s),
                                idx_expr: idx,
                            }
                        } else {
                            JsPlace::Utf16CodeUnit {
                                str_expr: base,
                                idx_expr: jsast::num(idx_offset as f64),
                            }
                        }
                    } else if from_end
                        && matches!(value::kind(self.table, state.ty), Some(TypeKind::Slice(_)))
                    {
                        let (setup, slot) = self.reread(base, &[BUF, OFF, ptr::LEN]);
                        let index = self.constant_index(state.ty, slot.clone(), idx_offset, true);
                        let buf = super::super::ptr::sequenced(setup, ptr::slot_buf(slot.clone()));
                        let off = offset(ptr::slot_off(slot), index);
                        if let DerefCarry::RawByteSlice { signed } = carried {
                            JsPlace::ByteAt { buf, off, signed }
                        } else {
                            JsPlace::elem(buf, off)
                        }
                    } else {
                        let index =
                            self.constant_index(state.ty, base.clone(), idx_offset, from_end);
                        if let DerefCarry::RawByteSlice { signed } = carried {
                            let (setup, slot) = self.reread(base, &[BUF, OFF]);
                            JsPlace::ByteAt {
                                buf: super::super::ptr::sequenced(
                                    setup,
                                    ptr::slot_buf(slot.clone()),
                                ),
                                off: offset(ptr::slot_off(slot), index),
                                signed,
                            }
                        } else {
                            self.element_place(state.ty, base, index)
                        }
                    }
                }
            };
            if track_addr
                && has_more
                && self.table.is_indirect(element)
                && self.heap().ty_needs_field_box_tracking(self.table, element)
            {
                let next = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
                state.current = match next {
                    JsPlace::Elem { base, index } => {
                        let elem_size = value::size_of(self.table, element).unwrap_or(1);
                        JsPlace::Value(shim_call(
                            ShimHelper::TrackElem,
                            vec![base, index, jsast::num(elem_size as f64)],
                        ))
                    }
                    other => other,
                };
            }
        }
        state.ty = element;
        state.variant = None;
        Ok(())
    }

    pub(super) fn step_subslice(
        &mut self,
        from: u64,
        to: u64,
        from_end: bool,
        state: &mut WalkState<'_>,
    ) -> Res<()> {
        // A run of a zero-sized array is a zero-sized array at the same address. A run of a slice
        // stays a fat slice whatever its element is, because its `len` is the element count.
        if matches!(state.current, JsPlace::Unit(_)) || self.table.is_zst(state.ty) {
            if !matches!(state.current, JsPlace::Unit(_)) {
                state.current = JsPlace::Unit(self.read_place(&state.current));
            }
            state.variant = None;
            return Ok(());
        }
        if matches!(
            state.current,
            JsPlace::FlatFieldsSub { .. } | JsPlace::FlatArrayDynElem { .. }
        ) || state
            .flat_fields
            .and_then(|p| p.standalone_array(self.table, state.ty))
            .is_some()
        {
            return Err(decline(
                OpClass::Place,
                "subslice of committed FlatFields array",
            ));
        }
        if self.flat_i64_array_info(state.ty).is_some() {
            return Err(decline(
                OpClass::Place,
                "subslice of committed FlatI64Array",
            ));
        }
        if let Some((layout, length)) = self.soa_array_layout(state.ty) {
            let base = self.read_place(&state.current);
            let end = if from_end {
                length.saturating_sub(to)
            } else {
                to
            };
            let sub = if from == 0 && end == length {
                base
            } else {
                let mut seq = Vec::new();
                let b = self.bind_atom_seq(&mut seq, base);
                let entries = layout
                    .fields
                    .iter()
                    .map(|f| {
                        (
                            f.col_name.clone(),
                            jsast::method_call(
                                jsast::member(b.to_expr(), f.col_name.clone()),
                                "subarray",
                                vec![jsast::num(from as f64), jsast::num(end as f64)],
                            ),
                        )
                    })
                    .collect();
                super::super::ptr::sequenced_vec(seq, jsast::object(entries))
            };
            state.current = JsPlace::Value(sub);
            state.variant = None;
            return Ok(());
        }
        let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
        if let JsPlace::ByteLayoutSub { buf, off, ty } = current {
            state.current = self.step_byte_layout_sub_subslice(buf, off, ty, from, to, from_end)?;
            state.variant = None;
            return Ok(());
        }
        if let JsPlace::FlatSub {
            buf,
            off,
            width,
            ty,
        } = current
        {
            let end = if from_end {
                width.saturating_sub(to)
            } else {
                to
            };
            let sub_len = end.saturating_sub(from);
            state.current = JsPlace::FlatSub {
                buf,
                off: flat_offset_const(off, from),
                width: sub_len,
                ty,
            };
            state.variant = None;
            return Ok(());
        }
        let array_source = match current {
            JsPlace::Array {
                pointer,
                element,
                length,
                ..
            } => Ok((pointer, element, length)),
            other => match value::kind(self.table, state.ty) {
                Some(TypeKind::Array { element, length }) => {
                    Ok((self.read_place(&other), *element, *length))
                }
                _ => Err(other),
            },
        };
        match array_source {
            Ok((source, element, length)) => {
                let end = if from_end {
                    length.saturating_sub(to)
                } else {
                    to
                };
                let sub_len = end.saturating_sub(from);
                let width = if self.opts.is_optimized() { length } else { 0 };
                let unwindowed = self
                    .lower_unwindow_cx(WindowSlotExpr::from_expr(source), width)
                    .into_expr();
                let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
                let window = ptr::window_slot(
                    ptr::slot_buf(slot.clone()),
                    offset(ptr::slot_off(slot), jsast::num(from as f64)),
                    sub_len,
                );
                state.current = JsPlace::Array {
                    pointer: super::super::ptr::sequenced(setup, window),
                    element,
                    length: sub_len,
                    pod_flat: None,
                };
                state.variant = None;
            }
            Err(other) => {
                let base = self.read_place(&other);
                let (value, subslice_ty) = self.subslice(state.ty, base, from, to, from_end)?;
                state.current = JsPlace::Deref(value);
                state.ty = subslice_ty;
                state.variant = None;
            }
        }
        Ok(())
    }

    fn step_byte_layout_sub_subslice(
        &mut self,
        buf: Expr,
        off: Expr,
        ty: TypeId,
        from: u64,
        to: u64,
        from_end: bool,
    ) -> Res<JsPlace> {
        let Some(TypeKind::Array { element, length }) =
            self.table.get(self.table.peeled(ty)).map(|d| &d.kind)
        else {
            return Err(decline(
                OpClass::Place,
                "Subslice on non-array ByteLayoutSub",
            ));
        };
        let end = if from_end {
            length.saturating_sub(to)
        } else {
            to
        };
        let sub_len = end.saturating_sub(from);
        if from == 0 && sub_len == *length {
            return Ok(JsPlace::ByteLayoutSub { buf, off, ty });
        }
        let elem_size = value::size_of(self.table, *element)
            .ok_or_else(|| decline(OpClass::Place, "ByteLayoutSub subslice of unsized element"))?;
        let byte_delta = from.checked_mul(elem_size).ok_or_else(|| {
            decline(
                OpClass::Place,
                "ByteLayoutSub subslice byte offset overflow",
            )
        })?;
        let next_off = super::super::byte_layout_union::add_byte_offset(off, byte_delta);
        let (pre, buf_tail) = super::super::ptr::peel_seq(buf);
        let wrap_view_window = |cx: &mut Self, mut seq: Vec<Expr>, view_slot: Expr| -> JsPlace {
            let (setup, slot) = cx.reread(view_slot, &[BUF, OFF]);
            if let Some(s) = setup {
                seq.push(s);
            }
            JsPlace::Array {
                pointer: super::super::ptr::sequenced_vec(
                    seq,
                    ptr::window_slot(ptr::slot_buf(slot.clone()), ptr::slot_off(slot), sub_len),
                ),
                element: *element,
                length: sub_len,
                pod_flat: None,
            }
        };
        if let Some(signed) =
            super::super::byte_layout_union::one_byte_int_signedness(self.table, *element)
        {
            if !signed {
                return Ok(JsPlace::FlatSub {
                    buf: super::super::ptr::sequenced_vec(pre, buf_tail),
                    off: next_off,
                    width: sub_len,
                    ty,
                });
            }
            let s_slot = shim_call(
                ShimHelper::ByteSign,
                vec![ptr::slot(buf_tail, next_off), Expr::Bool(true)],
            );
            return Ok(wrap_view_window(self, pre, s_slot));
        }
        if let Some((tag, es)) =
            super::super::byte_layout_union::scalar_view_tag_for_union_leaf(self.table, *element)
        {
            let sv = shim_call(
                ShimHelper::ScalarView,
                vec![
                    ptr::slot(buf_tail, next_off),
                    jsast::num(es as f64),
                    jsast::string(tag),
                ],
            );
            return Ok(wrap_view_window(self, pre, sv));
        }
        if let Some((es, dag)) = super::super::pod_codec::classify_union_pod_dag(
            self.table,
            self.interns,
            *element,
            self.plans.pod_flat,
        ) {
            let dag = self.hoist_ptr_const("$udag", dag);
            let pv = shim_call(
                ShimHelper::PodUnbyteView,
                vec![
                    ptr::slot(buf_tail, next_off),
                    jsast::num(es as f64),
                    dag,
                    Expr::Bool(true),
                ],
            );
            return Ok(wrap_view_window(self, pre, pv));
        }
        Err(decline(
            OpClass::Place,
            "unsupported Subslice on ByteLayoutSub array",
        ))
    }

    /// The address of an element of `base` (of type `base_ty`) when the element has no storage
    /// ([`element_is_unit`]), and `None` when it has. Every element of such a run is at one
    /// address: the one the base already had, the data pointer of a slice (its `buf`, which is
    /// what `as_ptr` answers), or the reference form of a zero-sized array. None of the three
    /// reads an element.
    fn unit_element(&mut self, base: &JsPlace, base_ty: TypeId, element: TypeId) -> Option<Expr> {
        if let JsPlace::Unit(address) = base {
            return Some(address.clone());
        }
        if !element_is_unit(self.table, base_ty, element) {
            return None;
        }
        let base = self.read_place(base);
        Some(base)
    }

    /// One element of a slot-pointed `[E; N]` (plain slot or window slot), normalized once
    /// through `lower_unwindow_cx` into a hoisted temporary so `buf` and `off` come from the same
    /// record without double evaluation.
    fn unwindow_element_place(&mut self, pointer: Expr, length: u64, index: Expr) -> JsPlace {
        let width = if self.opts.is_optimized() { length } else { 0 };
        let unwindowed = self
            .lower_unwindow_cx(WindowSlotExpr::from_expr(pointer), width)
            .into_expr();
        let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
        JsPlace::elem(
            super::super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
            offset(ptr::slot_off(slot), index),
        )
    }

    /// One element place of an array or a slice: `base[i]` or `base.buf[base.off + i]`.
    fn element_place(&mut self, base_ty: TypeId, base: Expr, index: Expr) -> JsPlace {
        match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(_)) => {
                let (setup, base) = self.reread(base, &[BUF, OFF]);
                JsPlace::elem(
                    super::super::ptr::sequenced(setup, ptr::slot_buf(base.clone())),
                    offset(ptr::slot_off(base), index),
                )
            }
            _ => JsPlace::elem(base, index),
        }
    }

    /// One element of an array or a slice: `base[i]` or `base.buf[base.off + i]`.
    #[cfg(test)]
    pub fn element_expr(&mut self, base_ty: TypeId, base: Expr, index: Expr) -> Expr {
        let place = self.element_place(base_ty, base, index);
        self.read_place(&place)
    }

    /// The index a `ConstantIndex` projection reads.
    fn constant_index(&self, base_ty: TypeId, base: Expr, offset: u64, from_end: bool) -> Expr {
        if !from_end {
            return jsast::num(offset as f64);
        }
        let length = match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(_)) => ptr::slot_len(base),
            _ => jsast::member(base, "length"),
        };
        jsast::binary(BinOp::Sub, length, jsast::num(offset as f64))
    }

    /// A `Subslice` projection (`place.rs::subslice`).
    fn subslice(
        &mut self,
        base_ty: TypeId,
        base: Expr,
        from: u64,
        to: u64,
        from_end: bool,
    ) -> Res<(Expr, TypeId)> {
        if self.is_utf16_str_slice_ty(base_ty) {
            let value = if !from_end {
                jsast::method_call(
                    base,
                    "slice",
                    vec![jsast::num(from as f64), jsast::num(to as f64)],
                )
            } else if to == 0 {
                if from == 0 {
                    base
                } else {
                    jsast::method_call(base, "slice", vec![jsast::num(from as f64)])
                }
            } else {
                let (setup, s) = self.reread(base, &[]);
                let end = jsast::binary(
                    BinOp::Sub,
                    jsast::member(s.clone(), "length"),
                    jsast::num(to as f64),
                );
                super::super::ptr::sequenced(
                    setup,
                    jsast::method_call(s, "slice", vec![jsast::num(from as f64), end]),
                )
            };
            return Ok((value, base_ty));
        }
        match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(element)) => {
                let len = ptr::slot_len(base.clone());
                let len = if from_end {
                    let trimmed = from + to;
                    if trimmed == 0 {
                        len
                    } else {
                        jsast::binary(BinOp::Sub, len, jsast::num(trimmed as f64))
                    }
                } else {
                    jsast::num(to.saturating_sub(from) as f64)
                };
                let value = if self.table.is_zst(*element) {
                    shim_call(ShimHelper::SliceFromParts, vec![base, len, jsast::num(0)])
                } else {
                    let off = offset(ptr::slot_off(base.clone()), jsast::num(from as f64));
                    ptr::fat_slice(ptr::slot_buf(base), off, len)
                };
                Ok((value, base_ty))
            }
            Some(TypeKind::Array { length, .. }) => {
                let size = *length;
                let end = if from_end {
                    size.saturating_sub(to)
                } else {
                    to
                };
                let value = jsast::method_call(
                    base,
                    "slice",
                    vec![jsast::num(from as f64), jsast::num(end as f64)],
                );
                // The subslice of a fixed size array is another fixed size array; its type is not
                // in the table unless the body mentions it, and nothing after a `Subslice` asks
                // for it but a further projection, which reads the same element type.
                Ok((value, base_ty))
            }
            _ => Err(decline(OpClass::Place, "subslice of a non-array place")),
        }
    }

    /// The element type of an array or slice.
    pub fn element_ty(&self, ty: TypeId) -> Res<TypeId> {
        match value::kind(self.table, ty) {
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => Ok(*element),
            _ => Err(decline(OpClass::Place, "index of a non-array place")),
        }
    }

    fn is_zero_slice_off(&self, root: &Root, step: usize, base_off: &Expr) -> bool {
        if super::super::ast_util::is_zero_num(base_off) {
            return true;
        }
        if step != 1 {
            return false;
        }
        let Root::Value(slice_v) = root else {
            return false;
        };
        if !self.plan.physical_slices.contains(slice_v) {
            return false;
        }
        let Some(def) = self.def_of(*slice_v) else {
            return false;
        };
        let is_vec_as_slice = matches!(
            &def.kind,
            mires_jir_ssa::repr::OpKind::Call {
                semantic: mires_object::jir::semantic::CallSemantic::Standard(
                    mires_object::jir::semantic::StandardOperation::VecAsSlice
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsSlice
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsMutSlice,
                ),
                ..
            }
        ) || matches!(
            &def.kind,
            mires_jir_ssa::repr::OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                )
        ) || matches!(
            &def.kind,
            mires_jir_ssa::repr::OpKind::SoaVec(soa)
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                )
        );
        if !is_vec_as_slice {
            return false;
        }
        let Some(slice_name) = self.plan.names.get(slice_v) else {
            return false;
        };
        // Ensure no other SSA value was coalesced onto `slice_name` and no edge copy overwrites it.
        if self
            .plan
            .names
            .iter()
            .any(|(v, n)| v != slice_v && n == slice_name)
        {
            return false;
        }
        for copies in self.plan.copies.values() {
            for copy in copies {
                if let crate::lower::plan::CopyOperand::Value(dst) = copy.dst {
                    if dst == *slice_v || self.plan.names.get(&dst).is_some_and(|n| n == slice_name)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}
