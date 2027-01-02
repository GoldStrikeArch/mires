//! Inline `core::slice::<impl [T]>::reverse`, `core::slice::reverse::revswap`,
//! `core::ptr::swap_nonoverlapping`, primitive `core::slice::cmp` (`Ord::cmp` / `SliceOrd::compare`),
//! `ByteView` `core::slice::<impl [u8]>::copy_from_slice`, and direct `core::cell::Cell::swap`.

use mires_jir_ssa::repr::{Carrier, Op, RCallee, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{CallSemantic, ItemId, StandardOperation};
use mires_object::jir::types::{
    AdtKind, HeapAllocator, IntRepr, IteratorIdentity, PinnedBoundary, StructBoundaryKind,
    StructCandidate, TypeId, TypeKind,
};
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, value, ByteView, JsCx, Res};
use super::Lowered;

impl JsCx<'_> {
    /// Returns a fat-slice expression reusing preheader-hoisted `(buf, off, len)` lanes when
    /// available for `slice_v`, falling back to `self.expr_of(slice_v)` otherwise.
    fn slice_expr_with_hoisted_lanes(&mut self, slice_v: ValueId) -> Res<Expr> {
        if let Some(binding) = self.state.loop_hoist.slice_lanes.get(&slice_v).cloned() {
            if let (Some(buf), Some(off)) = (binding.buf, binding.off) {
                let len = match binding.len {
                    Some(l) => l,
                    None => ptr::slot_len(self.expr_of(slice_v)?),
                };
                return Ok(ptr::fat_slice(buf, off, len));
            }
        }
        self.expr_of(slice_v)
    }

    /// Lowers authenticated `core::slice::<impl [T]>::reverse`, `core::slice::reverse::revswap`,
    /// `core::ptr::swap_nonoverlapping`, and primitive `core::slice::cmp` using backend
    /// [`StandardOperation`] / [`crate::analysis::ascii::FuncAsciiFacts`] identities when element
    /// moves cannot observe `_boxes` tracking or raw byte views.
    pub(super) fn lower_slice_reverse(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) -> Res<Option<Lowered>> {
        let RCallee::Direct { item, .. } = callee else {
            return Ok(None);
        };
        let entry = self.plans.items.get(item);
        if entry.is_some_and(|e| !e.is_core) {
            return Ok(None);
        }
        let std_op = match semantic {
            CallSemantic::Standard(std_op) => Some(*std_op),
            _ => entry.and_then(|e| e.standard),
        };
        if std_op == Some(StandardOperation::SliceCmp) {
            return self.lower_slice_cmp_inline(op, *item, args);
        }
        if std_op == Some(StandardOperation::SliceCopyFromSlice) && self.bstr_enabled() {
            return self.lower_slice_copy_from_slice_bstr(op, args);
        }
        if std_op == Some(StandardOperation::CellSwap) {
            return self.lower_cell_swap_inline(op, args);
        }
        if std_op == Some(StandardOperation::SliceSwap) {
            return self.lower_slice_swap_inline(op, args);
        }
        if entry.is_some_and(|e| {
            e.is_core && crate::lower::js::emit::names_lang_fn(&e.name, "mires_slice_fill")
        }) {
            return self.lower_slice_fill_inline(op, args);
        }
        let is_reverse = std_op == Some(StandardOperation::SliceReverse)
            || self
                .ascii()
                .is_some_and(|ascii| ascii.is_slice_reverse(*item));
        let is_revswap = std_op == Some(StandardOperation::SliceRevSwap)
            || self
                .ascii()
                .is_some_and(|ascii| ascii.is_slice_revswap(*item));
        let is_swap_nonoverlapping = std_op == Some(StandardOperation::PtrSwapNonOverlapping);
        if !is_reverse && !is_revswap && !is_swap_nonoverlapping {
            return Ok(None);
        }
        if op
            .result
            .is_some_and(|r| self.ty_of(r).ok().is_none_or(|t| !self.table.is_zst(t)))
        {
            return Ok(None);
        }
        if is_swap_nonoverlapping {
            return self.lower_ptr_swap_nonoverlapping_inline(args);
        }
        if let Some(lowered) = self.lower_soa_slice_reverse(is_reverse, args)? {
            return Ok(Some(lowered));
        }

        if is_reverse {
            self.lower_slice_reverse_inline(args)
        } else {
            self.lower_slice_revswap_inline(args)
        }
    }

    fn slice_reverse_elem_is_zst(&self, elem_ty: TypeId) -> Option<bool> {
        let table = self.table;
        let desc = table.get(elem_ty)?;
        if !desc.layout.is_sized() {
            return None;
        }
        if desc.layout.is_zst() {
            return Some(true);
        }
        let peeled = table.peeled(elem_ty);
        if !self.plans.byte_views.proxy_free()
            || !value::is_slot_pointee(table, peeled)
            || table.crosses_transparent_union(elem_ty)
            || matches!(value::kind(table, peeled), Some(TypeKind::Array { .. }))
            || self.soa_layout(elem_ty).is_some()
            || self.pod_flat_layout(peeled).is_some()
            || self.flat_array_shape(elem_ty).is_some()
        {
            return None;
        }
        // Tracked indirect elements (`_boxes` live) cannot swap raw JS array slots directly
        // across disjoint ranges because `__rt.sync_boxes` only tracks single-slice permutations;
        // fail closed to element-wise `core::ptr::swap_nonoverlapping`.
        if table.is_indirect(peeled)
            && (!self.can_inline_copy_one(elem_ty)
                || self.heap().ty_needs_box_tracking(table, elem_ty))
        {
            return None;
        }
        Some(false)
    }

    /// Lowers authenticated `core::slice::<impl [T]>::swap(&mut self, a: usize, b: usize)`
    /// directly to bounds-checked element swapping without allocating a `MaybeUninit<T>` stack
    /// temporary or running `__rt.pod_init_slot` / `copy_nonoverlapping`.
    fn lower_slice_swap_inline(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [slice_v, a_v, b_v] = args else {
            return Ok(None);
        };
        if op
            .result
            .is_some_and(|r| self.ty_of(r).ok().is_none_or(|t| !self.table.is_zst(t)))
        {
            return Ok(None);
        }
        if self.func.values[*slice_v].carrier != Carrier::Baseline
            || self.func.values[*a_v].carrier != Carrier::Baseline
            || self.func.values[*b_v].carrier != Carrier::Baseline
        {
            return Ok(None);
        }
        let table = self.table;
        let slice_ty = table.peeled(self.ty_of(*slice_v)?);
        let Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) = value::kind(table, slice_ty)
        else {
            return Ok(None);
        };
        let Some(TypeKind::Slice(elem_ty)) = value::kind(table, table.peeled(*pointee)) else {
            return Ok(None);
        };
        let a_ty = table.peeled(self.ty_of(*a_v)?);
        let b_ty = table.peeled(self.ty_of(*b_v)?);
        if table.int_repr(a_ty) != IntRepr::Number
            || table.int_repr(b_ty) != IntRepr::Number
            || !matches!(table.int_info(a_ty), Some((false, bits)) if bits <= 32)
            || !matches!(table.int_info(b_ty), Some((false, bits)) if bits <= 32)
        {
            return Ok(None);
        }
        let slice_summary = self.ptr_summary_of_val(Some(*slice_v));
        if slice_summary.byte_view.raw_byte_derefs()
            || slice_summary.world.is_world2_linear()
            || slice_summary.world.needs_w2_guard()
        {
            return Ok(None);
        }
        let Some(is_zst) = self.slice_reverse_elem_is_zst(*elem_ty) else {
            return Ok(None);
        };

        // Evaluate arguments in exact Rust order: `self`, `a`, `b`.
        let slice_expr = self.slice_expr_with_hoisted_lanes(*slice_v)?;
        let a_expr = self.expr_of(*a_v)?;
        let b_expr = self.expr_of(*b_v)?;
        let mut setup = Vec::new();
        let (buf_raw, off_raw, len_raw) = self.unpack_slice_triple(slice_expr, &mut setup);
        let buf = if is_zst {
            if !jsast::is_droppable(&buf_raw) {
                setup.push(jsast::expr_stmt(buf_raw));
            }
            Expr::Null
        } else {
            self.bind_atom(&mut setup, buf_raw).into_expr()
        };
        let off_is_zero = matches!(off_raw, Expr::Num(v) if v == 0.0);
        let off = if is_zst {
            if !jsast::is_droppable(&off_raw) {
                setup.push(jsast::expr_stmt(off_raw));
            }
            jsast::num(0)
        } else if off_is_zero {
            off_raw
        } else {
            self.bind_atom(&mut setup, off_raw).into_expr()
        };
        let len = self.bind_atom(&mut setup, len_raw).into_expr();
        let a = self.bind_atom(&mut setup, a_expr).into_expr();
        let b = self.bind_atom(&mut setup, b_expr).into_expr();

        let panic_helper = if self.plans.track_panic_unwind {
            ShimHelper::JsPanicError
        } else {
            ShimHelper::JsAbort
        };
        let oob_check = |idx_expr: &Expr| -> Stmt {
            let msg = jsast::binary(
                jsast::BinOp::Add,
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::string("index out of bounds: the len is "),
                        len.clone(),
                    ),
                    jsast::string(" but the index is "),
                ),
                idx_expr.clone(),
            );
            jsast::if_(
                jsast::binary(jsast::BinOp::Ge, idx_expr.clone(), len.clone()),
                vec![jsast::expr_stmt(shim_call(panic_helper, vec![msg]))],
            )
        };
        setup.push(oob_check(&a));
        setup.push(oob_check(&b));
        if is_zst {
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut swap_body = Vec::new();
        let (ia, ib) = if off_is_zero {
            (a.clone(), b.clone())
        } else {
            let (ba, ia) = self.temp(jsast::binary(jsast::BinOp::Add, off.clone(), a.clone()));
            let (bb, ib) = self.temp(jsast::binary(jsast::BinOp::Add, off, b.clone()));
            swap_body.push(ba);
            swap_body.push(bb);
            (ia, ib)
        };
        let (bt, tmp) = self.temp(jsast::index(buf.clone(), ia.clone()));
        swap_body.push(bt);
        swap_body.push(jsast::assign_stmt(
            jsast::AssignTarget::index(buf.clone(), ia),
            jsast::index(buf.clone(), ib.clone()),
        ));
        swap_body.push(jsast::assign_stmt(jsast::AssignTarget::index(buf, ib), tmp));
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::StrictNe, a, b),
            swap_body,
        ));
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers authenticated `core::slice::specialize::mires_slice_fill::<T>(&mut [T], T)` for
    /// primitive scalar `Copy` slices (`u8..=u32`, `i8..=i32`, `usize`, `isize`, `f32`, `f64`,
    /// `bool`, `char`) directly to native `buf.fill(val, off, off + len)`, guarded by `len > 0`
    /// and a `typeof buf.fill === "function"` element-loop fallback for `_field_view` single-slot
    /// mutable slices (`slice::from_mut(&mut s.field)`).
    fn lower_slice_fill_inline(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        use mires_object::jir::types::{FloatWidth, IntWidth};

        let [slice_v, val_v] = args else {
            return Ok(None);
        };
        if op
            .result
            .is_some_and(|r| self.ty_of(r).ok().is_none_or(|t| !self.table.is_zst(t)))
        {
            return Ok(None);
        }
        if self.func.values[*slice_v].carrier != Carrier::Baseline
            || self.func.values[*val_v].carrier != Carrier::Baseline
            || self.byte_view(*slice_v).is_some()
        {
            return Ok(None);
        }
        let table = self.table;
        let slice_ty = table.peeled(self.ty_of(*slice_v)?);
        let Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) = value::kind(table, slice_ty)
        else {
            return Ok(None);
        };
        let Some(TypeKind::Slice(elem_ty)) = value::kind(table, table.peeled(*pointee)) else {
            return Ok(None);
        };
        let elem_ty = *elem_ty;
        // Require unpeeled primitive scalar type matching `val_ty` directly (never peel newtypes).
        if elem_ty != self.ty_of(*val_v)? {
            return Ok(None);
        }
        let Some(desc) = table.get(elem_ty) else {
            return Ok(None);
        };
        let is_u32 = matches!(
            desc.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
        );
        let is_i32 = matches!(
            desc.kind,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            }
        );
        let is_plain_fill_scalar = desc.layout.is_sized()
            && !desc.layout.is_zst()
            && !desc.js.is_indirect
            && matches!(
                desc.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
                    | TypeKind::Integer {
                        width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                        ..
                    }
            )
            && (!matches!(desc.kind, TypeKind::Integer { .. })
                || desc.js.int().is_some_and(|i| i.repr() == IntRepr::Number));
        if !is_plain_fill_scalar
            || !self.plans.byte_views.proxy_free()
            || !value::is_slot_pointee(table, elem_ty)
            || table.crosses_transparent_union(elem_ty)
            || self.soa_layout(elem_ty).is_some()
            || self.pod_flat_layout(elem_ty).is_some()
            || self.flat_array_shape(elem_ty).is_some()
        {
            return Ok(None);
        }
        let slice_summary = self.ptr_summary_of_val(Some(*slice_v));
        if slice_summary.byte_view.raw_byte_derefs()
            || !slice_summary.byte_view.elide_scale_scalar()
            || slice_summary.world.is_world2_linear()
            || slice_summary.world.needs_w2_guard()
        {
            return Ok(None);
        }

        // Evaluate arguments in exact Rust order: `slice`, then `value`.
        let slice_expr = self.slice_expr_with_hoisted_lanes(*slice_v)?;
        let raw_val_expr = self.expr_of(*val_v)?;
        let val_expr = if is_u32 {
            value::simplify_u32_wrap(raw_val_expr)
        } else if is_i32 {
            value::simplify_i32_wrap(raw_val_expr)
        } else {
            raw_val_expr
        };
        let mut setup = Vec::new();
        let (buf_raw, off_raw, len_raw) = self.unpack_slice_triple(slice_expr, &mut setup);
        let buf = self.bind_atom(&mut setup, buf_raw).into_expr();
        let off_is_zero = matches!(off_raw, Expr::Num(v) if v == 0.0);
        let off = if off_is_zero {
            off_raw
        } else {
            self.bind_atom(&mut setup, off_raw).into_expr()
        };
        let len = self.bind_atom(&mut setup, len_raw).into_expr();
        let val = self.bind_atom(&mut setup, val_expr).into_expr();

        if matches!(len, Expr::Num(v) if v == 0.0) {
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut fill_block = Vec::new();
        let (start, end) = if off_is_zero {
            (jsast::num(0), len.clone())
        } else {
            let (bend, end_id) =
                self.temp(jsast::binary(jsast::BinOp::Add, off.clone(), len.clone()));
            fill_block.push(bend);
            (off, end_id)
        };
        let native_fill = vec![jsast::expr_stmt(jsast::call(
            jsast::member(buf.clone(), "fill"),
            vec![val.clone(), start.clone(), end.clone()],
        ))];
        let (bi, i_name) = self.temp_var(start);
        let i = jsast::id(i_name.clone());
        let fallback_loop = vec![
            bi,
            jsast::while_(
                jsast::binary(jsast::BinOp::Lt, i.clone(), end),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::index(buf.clone(), i), val),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )),
                ],
            ),
        ];
        fill_block.push(jsast::if_else(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::type_of(jsast::member(buf, "fill")),
                jsast::string("function"),
            ),
            native_fill,
            fallback_loop,
        ));

        if matches!(len, Expr::Num(v) if v > 0.0) {
            setup.extend(fill_block);
        } else {
            setup.push(jsast::if_(
                jsast::binary(jsast::BinOp::Gt, len, jsast::num(0)),
                fill_block,
            ));
        }
        Ok(Some(Lowered::Done(setup)))
    }

    fn lower_slice_reverse_inline(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [slice_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let slice_ty = table.peeled(self.ty_of(*slice_v)?);
        let Some(TypeKind::Reference {
            pointee,
            mutable: true,
        }) = value::kind(table, slice_ty)
        else {
            return Ok(None);
        };
        let Some(TypeKind::Slice(elem_ty)) = value::kind(table, *pointee) else {
            return Ok(None);
        };
        let Some(is_zst) = self.slice_reverse_elem_is_zst(*elem_ty) else {
            return Ok(None);
        };
        let slice_expr = self.slice_expr_with_hoisted_lanes(*slice_v)?;
        if is_zst {
            let mut setup = Vec::new();
            if !jsast::is_droppable(&slice_expr) {
                setup.push(jsast::expr_stmt(slice_expr));
            }
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut setup = Vec::new();
        let (buf_raw, off_raw, len_raw) = self.unpack_slice_triple(slice_expr, &mut setup);
        let b = if matches!(buf_raw, Expr::Ident(_)) {
            buf_raw
        } else {
            let (bb, id) = self.temp(buf_raw);
            setup.push(bb);
            id
        };
        let off_is_zero = matches!(off_raw, Expr::Num(v) if v == 0.0);
        let (bl, l_name) = self.temp_var(off_raw);
        let l = jsast::id(l_name.clone());
        setup.push(bl);
        let r_init = if off_is_zero {
            jsast::binary(jsast::BinOp::Sub, len_raw, jsast::num(1))
        } else {
            jsast::binary(
                jsast::BinOp::Sub,
                jsast::binary(jsast::BinOp::Add, l.clone(), len_raw),
                jsast::num(1),
            )
        };
        let (br, r_name) = self.temp_var(r_init);
        let r = jsast::id(r_name.clone());
        setup.push(br);
        let tmp_name = self.alloc_temp();
        let tmp = jsast::id(tmp_name.clone());
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, l.clone(), r.clone()),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp_name),
                    jsast::index(b.clone(), l.clone()),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::index(b.clone(), l),
                    jsast::index(b.clone(), r.clone()),
                ),
                jsast::assign_stmt(jsast::AssignTarget::index(b, r), tmp),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(l_name),
                    jsast::num(1),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Sub,
                    jsast::AssignTarget::ident(r_name),
                    jsast::num(1),
                )),
            ],
        ));
        Ok(Some(Lowered::Done(setup)))
    }

    /// `core::slice::reverse::revswap::<T>(a: *mut T | &mut [T], b: *mut T | &mut [T], n: usize)`
    fn lower_slice_revswap_inline(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [a_v, b_v, n_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let revswap_elem = |v: ValueId| -> Res<Option<TypeId>> {
            let ty = table.peeled(self.ty_of(v)?);
            Ok(match value::kind(table, ty) {
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                }) => Some(*pointee),
                Some(TypeKind::Reference {
                    pointee,
                    mutable: true,
                }) => match value::kind(table, table.peeled(*pointee)) {
                    Some(TypeKind::Slice(elem)) => Some(*elem),
                    _ => None,
                },
                _ => None,
            })
        };
        let (Some(elem_a), Some(elem_b)) = (revswap_elem(*a_v)?, revswap_elem(*b_v)?) else {
            return Ok(None);
        };
        if table.peeled(elem_a) != table.peeled(elem_b) {
            return Ok(None);
        }
        let Some(is_zst) = self.slice_reverse_elem_is_zst(elem_a) else {
            return Ok(None);
        };
        let a_expr = self.expr_of(*a_v)?;
        let b_expr = self.expr_of(*b_v)?;
        let n_expr = self.expr_of(*n_v)?;
        if is_zst {
            let mut setup = Vec::new();
            for expr in [a_expr, b_expr, n_expr] {
                if !jsast::is_droppable(&expr) {
                    setup.push(jsast::expr_stmt(expr));
                }
            }
            return Ok(Some(Lowered::Done(setup)));
        }

        let mut setup = Vec::new();
        let super::super::ptr::SlotParts { buf: ab, off: ao } =
            self.unpack_revswap_slot(a_expr, &mut setup);
        let super::super::ptr::SlotParts { buf: bb, off: bo } =
            self.unpack_revswap_slot(b_expr, &mut setup);
        let n = if matches!(n_expr, Expr::Ident(_) | Expr::Num(_)) {
            n_expr
        } else {
            let (bn, id) = self.temp(n_expr);
            setup.push(bn);
            id
        };
        let (bl, l_name) = self.temp_var(ao);
        let l = jsast::id(l_name.clone());
        setup.push(bl);
        let (bend, end) = self.temp(jsast::binary(jsast::BinOp::Add, l.clone(), n.clone()));
        setup.push(bend);
        let (br, r_name) = self.temp_var(jsast::binary(
            jsast::BinOp::Sub,
            jsast::binary(jsast::BinOp::Add, bo, n),
            jsast::num(1),
        ));
        let r = jsast::id(r_name.clone());
        setup.push(br);
        let tmp_name = self.alloc_temp();
        let tmp = jsast::id(tmp_name.clone());
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, l.clone(), end),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp_name),
                    jsast::index(ab.clone(), l.clone()),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::index(ab, l),
                    jsast::index(bb.clone(), r.clone()),
                ),
                jsast::assign_stmt(jsast::AssignTarget::index(bb, r), tmp),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(l_name),
                    jsast::num(1),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Sub,
                    jsast::AssignTarget::ident(r_name),
                    jsast::num(1),
                )),
            ],
        ));
        Ok(Some(Lowered::Done(setup)))
    }

    /// `core::ptr::swap_nonoverlapping::<T>(x: *mut T, y: *mut T, count: usize)`
    fn lower_ptr_swap_nonoverlapping_inline(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [x_v, y_v, n_v] = args else {
            return Ok(None);
        };
        if self.func.values[*x_v].carrier != Carrier::Baseline
            || self.func.values[*y_v].carrier != Carrier::Baseline
            || self.interns.contains_str("__proto__")
        {
            return Ok(None);
        }
        let table = self.table;
        let (
            Some(TypeKind::RawPointer {
                pointee: elem_x,
                mutable: true,
            }),
            Some(TypeKind::RawPointer {
                pointee: elem_y,
                mutable: true,
            }),
        ) = (
            value::kind(table, table.peeled(self.ty_of(*x_v)?)),
            value::kind(table, table.peeled(self.ty_of(*y_v)?)),
        )
        else {
            return Ok(None);
        };
        if table.peeled(*elem_x) != table.peeled(*elem_y)
            || table.crosses_transparent_union(*elem_x)
            || table.crosses_transparent_union(*elem_y)
        {
            return Ok(None);
        }
        let Some(is_zst) = self.slice_reverse_elem_is_zst(*elem_x) else {
            return Ok(None);
        };
        if is_zst {
            let x_expr = self.expr_of(*x_v)?;
            let y_expr = self.expr_of(*y_v)?;
            let n_expr = self.expr_of(*n_v)?;
            let mut setup = Vec::new();
            for expr in [x_expr, y_expr, n_expr] {
                if !jsast::is_droppable(&expr) {
                    setup.push(jsast::expr_stmt(expr));
                }
            }
            return Ok(Some(Lowered::Done(setup)));
        }
        let x_summary = self.ptr_summary_of_val(Some(*x_v));
        let y_summary = self.ptr_summary_of_val(Some(*y_v));
        if x_summary.byte_view.raw_byte_derefs()
            || y_summary.byte_view.raw_byte_derefs()
            || !x_summary.byte_view.elide_scale_scalar()
            || !y_summary.byte_view.elide_scale_scalar()
            || x_summary.world.is_world2_linear()
            || y_summary.world.is_world2_linear()
            || x_summary.world.needs_w2_guard()
            || y_summary.world.needs_w2_guard()
        {
            return Ok(None);
        }
        let x_expr = self.expr_of(*x_v)?;
        let y_expr = self.expr_of(*y_v)?;
        let n_expr = self.expr_of(*n_v)?;

        let mut setup = Vec::new();
        let x_id = if matches!(x_expr, Expr::Ident(_)) {
            x_expr
        } else {
            let (bx, id) = self.temp(x_expr);
            setup.push(bx);
            id
        };
        let y_id = if matches!(y_expr, Expr::Ident(_)) {
            y_expr
        } else {
            let (by, id) = self.temp(y_expr);
            setup.push(by);
            id
        };
        let n = if matches!(n_expr, Expr::Ident(_) | Expr::Num(_)) {
            n_expr
        } else {
            let (bn, id) = self.temp(n_expr);
            setup.push(bn);
            id
        };
        let mut loop_body = Vec::new();
        let super::super::ptr::SlotParts { buf: xb, off: xo } =
            self.unpack_revswap_slot(x_id, &mut loop_body);
        let super::super::ptr::SlotParts { buf: yb, off: yo } =
            self.unpack_revswap_slot(y_id, &mut loop_body);
        let (bl, l_name) = self.temp_var(xo);
        let l = jsast::id(l_name.clone());
        loop_body.push(bl);
        let (bend, end) = self.temp(jsast::binary(jsast::BinOp::Add, l.clone(), n.clone()));
        loop_body.push(bend);
        let (br, r_name) = self.temp_var(yo);
        let r = jsast::id(r_name.clone());
        loop_body.push(br);
        let tmp_name = self.alloc_temp();
        let tmp = jsast::id(tmp_name.clone());
        loop_body.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, l.clone(), end),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp_name),
                    jsast::index(xb.clone(), l.clone()),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::index(xb, l),
                    jsast::index(yb.clone(), r.clone()),
                ),
                jsast::assign_stmt(jsast::AssignTarget::index(yb, r), tmp),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(l_name),
                    jsast::num(1),
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(r_name),
                    jsast::num(1),
                )),
            ],
        ));
        if matches!(n, Expr::Num(v) if v > 0.0) {
            setup.extend(loop_body);
        } else if !matches!(n, Expr::Num(v) if v == 0.0) {
            setup.push(jsast::if_else(
                jsast::binary(jsast::BinOp::StrictNe, n, jsast::num(0)),
                loop_body,
                Vec::new(),
            ));
        }
        Ok(Some(Lowered::Done(setup)))
    }

    /// Direct lexicographical Smi comparison loop for authenticated
    /// `core::slice::cmp::<impl Ord for [T]>::cmp` and `<T as SliceOrd>::compare` on unpeeled
    /// `<= 32`-bit `IntRepr::Number` integer and `char` slices (eliminating `SliceOrd::compare`'s
    /// `chaining_impl` closure call `$a8(void 0, e, f)` and 3-way ternary on equal elements).
    fn lower_slice_cmp_inline(
        &mut self,
        op: &Op,
        item: ItemId,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.abi_plan().is_some_and(|abi| {
            abi.call_signature(item)
                .is_some_and(|sig| sig.result.is_some())
        }) {
            return Ok(None);
        }
        let [a_v, b_v] = args else {
            return Ok(None);
        };
        let Some(res) = op.result else {
            return Ok(None);
        };
        if self.byte_view(*a_v).is_some() || self.byte_view(*b_v).is_some() {
            return Ok(None);
        }
        let table = self.table;
        let slice_elem = |v: ValueId| -> Res<Option<TypeId>> {
            let ty = table.peeled(self.ty_of(v)?);
            let Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) = value::kind(table, ty)
            else {
                return Ok(None);
            };
            Ok(match value::kind(table, table.peeled(*pointee)) {
                Some(TypeKind::Slice(elem)) => Some(*elem),
                _ => None,
            })
        };
        let (Some(elem_a), Some(elem_b)) = (slice_elem(*a_v)?, slice_elem(*b_v)?) else {
            return Ok(None);
        };
        // Never peel `elem_a`: a transparent newtype over a primitive integer may define custom `Ord`.
        if elem_a != elem_b {
            return Ok(None);
        }
        let Some(desc) = table.get(elem_a) else {
            return Ok(None);
        };
        let is_plain_num_scalar = desc.layout.is_sized()
            && !desc.layout.is_zst()
            && !desc.js.is_indirect
            && matches!(
                desc.kind,
                TypeKind::Char
                    | TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8
                            | mires_object::jir::types::IntWidth::W16
                            | mires_object::jir::types::IntWidth::W32,
                        ..
                    }
            )
            && (!matches!(desc.kind, TypeKind::Integer { .. })
                || desc.js.int().is_some_and(|i| i.repr() == IntRepr::Number));
        if !is_plain_num_scalar
            || !self.plans.byte_views.proxy_free()
            || !value::is_slot_pointee(table, elem_a)
        {
            return Ok(None);
        }
        let ordering_ty = self.ty_of(res)?;
        let variants = table.variants(table.peeled(ordering_ty));
        if variants.len() != 3 || variants.iter().any(|v| !v.fields.is_empty()) {
            return Ok(None);
        }
        let variant_expr = |target: &str| -> Option<Expr> {
            let idx = variants
                .iter()
                .position(|v| value::variant_name(self.interns, v) == target)?;
            value::enum_value(table, self.interns, ordering_ty, idx as u32, Vec::new())
        };
        let (Some(less), Some(equal), Some(greater)) = (
            variant_expr("Less"),
            variant_expr("Equal"),
            variant_expr("Greater"),
        ) else {
            return Ok(None);
        };

        let a_expr = self.slice_expr_with_hoisted_lanes(*a_v)?;
        let b_expr = self.slice_expr_with_hoisted_lanes(*b_v)?;
        let mut setup = Vec::new();
        let (ab_raw, ao_raw, al_raw) = self.unpack_slice_triple(a_expr, &mut setup);
        let ab = self.bind_atom(&mut setup, ab_raw).into_expr();
        let ao = self.bind_atom(&mut setup, ao_raw).into_expr();
        let al = self.bind_atom(&mut setup, al_raw).into_expr();
        let (bb_raw, bo_raw, bl_raw) = self.unpack_slice_triple(b_expr, &mut setup);
        let bb = self.bind_atom(&mut setup, bb_raw).into_expr();
        let bo = self.bind_atom(&mut setup, bo_raw).into_expr();
        let bl = self.bind_atom(&mut setup, bl_raw).into_expr();

        let (bn, n) = self.temp(jsast::cond(
            jsast::binary(jsast::BinOp::Lt, al.clone(), bl.clone()),
            al.clone(),
            bl.clone(),
        ));
        setup.push(bn);
        let (bi, i_name) = self.temp_var(jsast::num(0));
        let i = jsast::id(i_name.clone());
        setup.push(bi);
        let r_name = self.alloc_temp();
        let r = jsast::id(r_name.clone());
        let x_name = self.alloc_temp();
        let x = jsast::id(x_name.clone());
        let y_name = self.alloc_temp();
        let y = jsast::id(y_name.clone());
        let a_idx = if matches!(ao, Expr::Num(v) if v == 0.0) {
            i.clone()
        } else {
            jsast::binary(jsast::BinOp::Add, ao, i.clone())
        };
        let b_idx = if matches!(bo, Expr::Num(v) if v == 0.0) {
            i.clone()
        } else {
            jsast::binary(jsast::BinOp::Add, bo, i.clone())
        };
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, i.clone(), n.clone()),
            vec![
                jsast::assign_stmt(jsast::AssignTarget::ident(x_name), jsast::index(ab, a_idx)),
                jsast::assign_stmt(jsast::AssignTarget::ident(y_name), jsast::index(bb, b_idx)),
                jsast::if_(
                    jsast::binary(jsast::BinOp::StrictNe, x.clone(), y.clone()),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(r_name.clone()),
                            jsast::cond(
                                jsast::binary(jsast::BinOp::Lt, x, y),
                                less.clone(),
                                greater.clone(),
                            ),
                        ),
                        Stmt::Break(None),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )),
            ],
        ));
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::StrictEq, i, n),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(r_name),
                jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, al.clone(), bl.clone()),
                    less,
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, al, bl),
                        equal,
                        greater,
                    ),
                ),
            )],
        ));
        Ok(Some(Lowered::Value(setup, r)))
    }

    /// Lowers `dst.copy_from_slice(src)` (`&mut [u8]`, `&[u8]`) directly to a length check plus
    /// `__rt.bstr_copy_to(base, off, dst, len)` when `src` is a read-only `ByteView`, avoiding
    /// `Uint8Array` materialization of the source byte string.
    fn lower_slice_copy_from_slice_bstr(
        &mut self,
        op: &Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [dst_v, src_v] = args else {
            return Ok(None);
        };
        if op
            .result
            .is_some_and(|r| self.ty_of(r).ok().is_none_or(|t| !self.table.is_zst(t)))
        {
            return Ok(None);
        }
        let Some(bv) = self.byte_view(*src_v) else {
            return Ok(None);
        };
        if self.byte_view(*dst_v).is_some() || !bv.is_slice() {
            return Ok(None);
        }
        let table = self.table;
        let is_mut_u8_slice = matches!(
            value::kind(table, table.peeled(self.ty_of(*dst_v)?)),
            Some(TypeKind::Reference {
                pointee,
                mutable: true,
            }) if matches!(value::kind(table, *pointee), Some(TypeKind::Slice(el)) if value::is_u8(table, *el))
        );
        let is_immut_u8_slice = matches!(
            value::kind(table, table.peeled(self.ty_of(*src_v)?)),
            Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) if matches!(value::kind(table, *pointee), Some(TypeKind::Slice(el)) if value::is_u8(table, *el))
        );
        if !is_mut_u8_slice || !is_immut_u8_slice {
            return Ok(None);
        }

        let mut setup = Vec::new();
        let dst_expr = self.expr_of(*dst_v)?;
        let dst = self.bind_atom(&mut setup, dst_expr).into_expr();
        let (base, off, sl_raw) = match bv {
            ByteView::FullSlice { .. } => {
                let s = self.hold_str_val(*src_v, &mut setup)?;
                let len = jsast::member(s.clone(), "length");
                (s, jsast::num(0), len)
            }
            ByteView::VarSlice { .. } => {
                self.extract_byte_view_var_slice(bv, *src_v, &mut setup)?
            }
            ByteView::ThinPtr { .. } => return Ok(None),
        };
        let sl = self.bind_atom(&mut setup, sl_raw).into_expr();
        let dl = ptr::slot_len(dst.clone());
        let panic_helper = if self.plans.track_panic_unwind {
            ShimHelper::JsPanicError
        } else {
            ShimHelper::JsAbort
        };
        let msg = jsast::binary(
            jsast::BinOp::Add,
            jsast::binary(
                jsast::BinOp::Add,
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::string("source slice length ("),
                        sl.clone(),
                    ),
                    jsast::string(") does not match destination slice length ("),
                ),
                dl.clone(),
            ),
            jsast::string(")"),
        );
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::StrictNe, dl, sl.clone()),
            vec![jsast::expr_stmt(shim_call(panic_helper, vec![msg]))],
        ));
        setup.push(jsast::expr_stmt(shim_call(
            ShimHelper::BstrCopyTo,
            vec![base, off, dst, sl],
        )));
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers `core::cell::Cell::<T>::swap(&self, other: &Cell<T>)` directly to an aliasing-safe
    /// in-place slot or object-field swap without calling `core::ptr::swap` / `__rt.addr`.
    fn lower_cell_swap_inline(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [a_v, b_v] = args else {
            return Ok(None);
        };
        if op
            .result
            .is_some_and(|r| self.ty_of(r).ok().is_none_or(|t| !self.table.is_zst(t)))
        {
            return Ok(None);
        }
        if self.func.values[*a_v].carrier != Carrier::Baseline
            || self.func.values[*b_v].carrier != Carrier::Baseline
        {
            return Ok(None);
        }
        let table = self.table;
        let (
            Some(TypeKind::Reference {
                pointee: cell_a,
                mutable: false,
            }),
            Some(TypeKind::Reference {
                pointee: cell_b,
                mutable: false,
            }),
        ) = (
            value::kind(table, table.peeled(self.ty_of(*a_v)?)),
            value::kind(table, table.peeled(self.ty_of(*b_v)?)),
        )
        else {
            return Ok(None);
        };
        let peeled = table.peeled(*cell_a);
        if peeled != table.peeled(*cell_b) {
            return Ok(None);
        }
        let Some(desc) = table.get(peeled) else {
            return Ok(None);
        };
        if !desc.layout.is_sized() {
            return Ok(None);
        }
        if desc.layout.is_zst() {
            let a_expr = self.expr_of(*a_v)?;
            let b_expr = self.expr_of(*b_v)?;
            let mut setup = Vec::new();
            for expr in [a_expr, b_expr] {
                if !jsast::is_droppable(&expr) {
                    setup.push(jsast::expr_stmt(expr));
                }
            }
            return Ok(Some(Lowered::Done(setup)));
        }
        let a_summary = self.ptr_summary_of_val(Some(*a_v));
        let b_summary = self.ptr_summary_of_val(Some(*b_v));
        if a_summary.byte_view.raw_byte_derefs()
            || b_summary.byte_view.raw_byte_derefs()
            || a_summary.world.is_world2_linear()
            || b_summary.world.is_world2_linear()
            || a_summary.world.needs_w2_guard()
            || b_summary.world.needs_w2_guard()
            || !value::is_slot_pointee(table, peeled)
            || table.crosses_transparent_union(*cell_a)
            || table.crosses_transparent_union(*cell_b)
            || self.pod_flat_layout(peeled).is_some()
            || self.flat_i64_array_info(peeled).is_some()
            || self
                .flat_fields_plan()
                .and_then(|p| p.get(table, peeled))
                .is_some()
            || (self.utf16_str_enabled() && crate::analysis::utf16_str::is_u16_ty(table, peeled))
        {
            return Ok(None);
        }
        let indirect = table.is_indirect(peeled);
        if table.is_indirect(*cell_a) != indirect || table.is_indirect(*cell_b) != indirect {
            return Ok(None);
        }
        if !indirect {
            let a_expr = self.expr_of(*a_v)?;
            let b_expr = self.expr_of(*b_v)?;
            let mut setup = Vec::new();
            let super::super::ptr::SlotParts { buf: ab, off: ao } =
                self.unpack_revswap_slot(a_expr, &mut setup);
            let super::super::ptr::SlotParts { buf: bb, off: bo } =
                self.unpack_revswap_slot(b_expr, &mut setup);
            if matches!(&ao, Expr::Str(k) if k == "__proto__")
                || matches!(&bo, Expr::Str(k) if k == "__proto__")
            {
                return Ok(None);
            }
            let ao = self.bind_atom(&mut setup, ao).into_expr();
            let bo = self.bind_atom(&mut setup, bo).into_expr();
            let (bt, t) = self.temp(jsast::index(ab.clone(), ao.clone()));
            setup.push(bt);
            setup.push(jsast::assign_stmt(
                jsast::AssignTarget::index(ab, ao),
                jsast::index(bb.clone(), bo.clone()),
            ));
            setup.push(jsast::assign_stmt(jsast::AssignTarget::index(bb, bo), t));
            return Ok(Some(Lowered::Done(setup)));
        }

        // Indirect `T` (`PointerForm::Thin`): swap fields in-place to preserve both JS object
        // identities. Fail closed if `_boxes` tracking or special object layouts apply.
        let Some(swap_keys) = self.indirect_cell_swap_keys(peeled, desc) else {
            return Ok(None);
        };
        let a_expr = self.expr_of(*a_v)?;
        let b_expr = self.expr_of(*b_v)?;
        let mut setup = Vec::new();
        let a = self.bind_atom(&mut setup, a_expr).into_expr();
        let b = self.bind_atom(&mut setup, b_expr).into_expr();
        for key in swap_keys {
            let key_expr = if let Ok(idx) = key.parse::<u32>() {
                jsast::num(f64::from(idx))
            } else {
                jsast::string(key)
            };
            let (bt, t) = self.temp(jsast::index(a.clone(), key_expr.clone()));
            setup.push(bt);
            setup.push(jsast::assign_stmt(
                jsast::AssignTarget::index(a.clone(), key_expr.clone()),
                jsast::index(b.clone(), key_expr.clone()),
            ));
            setup.push(jsast::assign_stmt(
                jsast::AssignTarget::index(b.clone(), key_expr),
                t,
            ));
        }
        Ok(Some(Lowered::Done(setup)))
    }

    fn indirect_cell_swap_keys(
        &self,
        peeled: TypeId,
        desc: &mires_object::jir::types::TypeDescriptor,
    ) -> Option<Vec<String>> {
        let table = self.table;
        if self.heap().needs_box_tracking(table, peeled)
            || self.heap().ty_needs_field_box_tracking(table, peeled)
            || self.heap().is_unboxed_box_ty(table, peeled)
            || self.struct_has_split_i64_fields(peeled)
        {
            return None;
        }
        let swap_keys: Vec<String> = match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } if self.heap().native_string_enabled()
                && (meta.candidate == StructCandidate::String
                    || meta.boundary_kind == StructBoundaryKind::String) =>
            {
                if self.heap().string_capacity_observed() {
                    vec!["s".to_owned(), "cap".to_owned()]
                } else {
                    vec!["s".to_owned()]
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { meta, .. },
                ..
            } if (meta.candidate == StructCandidate::Vec(HeapAllocator::Global)
                || meta.boundary_kind == StructBoundaryKind::Vec(HeapAllocator::Global))
                && self.vec_tier(peeled).is_wrapped_native() =>
            {
                vec!["buf".to_owned(), "len".to_owned()]
            }
            TypeKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 4 => {
                let mut keys = Vec::new();
                for (idx, elem_ty) in elems.iter().enumerate() {
                    if table.is_zst(*elem_ty) {
                        continue;
                    }
                    if table.is_indirect(*elem_ty) || self.is_smi_u32_field(peeled, idx as u32) {
                        return None;
                    }
                    keys.push(idx.to_string());
                }
                keys
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, meta, .. },
                boundary: PinnedBoundary::None,
                ..
            } if desc.js.transparent.is_none()
                && meta.candidate == StructCandidate::None
                && meta.boundary_kind == StructBoundaryKind::None
                && meta.iterator == IteratorIdentity::None =>
            {
                let mut keys = Vec::new();
                for (idx, field) in fields.iter().enumerate() {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    if keys.len() >= 4
                        || table.is_indirect(field.ty)
                        || self.is_smi_u32_field(peeled, idx as u32)
                    {
                        return None;
                    }
                    let name = value::key_name(self.interns, field.key)?;
                    if name == "__proto__" {
                        return None;
                    }
                    keys.push(name);
                }
                keys
            }
            _ => return None,
        };
        (!swap_keys.is_empty()).then_some(swap_keys)
    }

    fn unpack_slice_triple(
        &mut self,
        slice_expr: Expr,
        setup: &mut Vec<Stmt>,
    ) -> (Expr, Expr, Expr) {
        match slice_expr {
            Expr::Object(ref entries) if entries.len() == 3 => {
                let find = |k: &str| {
                    entries
                        .iter()
                        .find(|(ek, _)| ek == k)
                        .map(|(_, ev)| ev.clone())
                };
                if let (Some(b), Some(o), Some(l)) =
                    (find(ptr::BUF), find(ptr::OFF), find(ptr::LEN))
                {
                    (b, o, l)
                } else {
                    let (bs, s) = self.temp(slice_expr);
                    setup.push(bs);
                    (
                        ptr::slot_buf(s.clone()),
                        ptr::slot_off(s.clone()),
                        ptr::slot_len(s),
                    )
                }
            }
            Expr::Ident(_) => (
                ptr::slot_buf(slice_expr.clone()),
                ptr::slot_off(slice_expr.clone()),
                ptr::slot_len(slice_expr),
            ),
            other => {
                let (bs, s) = self.temp(other);
                setup.push(bs);
                (
                    ptr::slot_buf(s.clone()),
                    ptr::slot_off(s.clone()),
                    ptr::slot_len(s),
                )
            }
        }
    }

    fn unpack_revswap_slot(
        &mut self,
        slot: Expr,
        setup: &mut Vec<Stmt>,
    ) -> super::super::ptr::SlotParts {
        let mut extra_len = None;
        let (buf_raw, off_raw) = match slot {
            Expr::Object(ref entries) if entries.len() == 2 || entries.len() == 3 => {
                let find = |k: &str| {
                    entries
                        .iter()
                        .find(|(ek, _)| ek == k)
                        .map(|(_, ev)| ev.clone())
                };
                if let (Some(b), Some(o)) = (find(ptr::BUF), find(ptr::OFF)) {
                    if entries.len() == 2 {
                        (b, o)
                    } else if let Some(l) =
                        find(ptr::LEN).or_else(|| find(ptr::PtrProp::ByteOff.as_str()))
                    {
                        extra_len = Some(l);
                        (b, o)
                    } else {
                        let (bs, s) = self.temp(slot);
                        setup.push(bs);
                        (ptr::slot_buf(s.clone()), ptr::slot_off(s))
                    }
                } else {
                    let (bs, s) = self.temp(slot);
                    setup.push(bs);
                    (ptr::slot_buf(s.clone()), ptr::slot_off(s))
                }
            }
            Expr::Ident(_) => (ptr::slot_buf(slot.clone()), ptr::slot_off(slot)),
            other => {
                let (bs, s) = self.temp(other);
                setup.push(bs);
                (ptr::slot_buf(s.clone()), ptr::slot_off(s))
            }
        };
        let b = if matches!(buf_raw, Expr::Ident(_)) {
            buf_raw
        } else {
            let (bb, id) = self.temp(buf_raw);
            setup.push(bb);
            id
        };
        let off = if let Some(l) = extra_len {
            let o = self.bind_atom(setup, off_raw).into_expr();
            if !jsast::is_droppable(&l) {
                setup.push(jsast::expr_stmt(l));
            }
            o
        } else {
            off_raw
        };
        super::super::ptr::SlotParts::new(b, off)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::LowerInput;
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{
        EnumMeta, FieldIdx, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        PointerForm, StructMeta, TypeDescriptor, TypeId,
    };

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            TypeKind::RawPointer { .. } => JsShape::Pointer(PointerForm::Slot),
            _ => JsShape::Plain,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. });
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: mires_object::jir::types::IntWidth::W8,
                ..
            }
        );
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect,
                byte_element,
                shape,
                ..JsFacts::plain(tid)
            },
        }
    }

    #[test]
    fn ptr_swap_nonoverlapping_inlines_for_authenticated_core_and_fails_closed_otherwise() {
        let mut interns = Interns::new();
        let swap_link = "core$ptr$swap_nonoverlapping$h0123456789abcdef";
        let swap_sym = interns.intern_str(swap_link);

        let t_unit = TypeId(1);
        let t_i32 = TypeId(2);
        let t_usize = TypeId(3);
        let t_u8 = TypeId(4);
        let t_arr4 = TypeId(5);
        let t_ptr_i32 = TypeId(6);
        let t_ptr_unit = TypeId(7);
        let t_ptr_arr4 = TypeId(8);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Array {
                element: t_u8,
                length: 4,
            },
            4,
        ));
        for (id, pointee) in [(6, t_i32), (7, t_unit), (8, t_arr4)] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                4,
            ));
        }

        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 55,
            },
            instantiation: 1,
        };
        let lower_case = |name: &str,
                          ptr_ty: TypeId,
                          is_core: bool,
                          semantic: CallSemantic,
                          bv: ByteViewPlan|
         -> String {
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![ptr_ty, ptr_ty, t_usize],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![
                    ValueDef {
                        ty: ptr_ty,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                    ValueDef {
                        ty: ptr_ty,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                    ValueDef {
                        ty: t_usize,
                        carrier: Carrier::Baseline,
                        origin: OriginId(0),
                    },
                ]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: callee_item,
                                link_name: swap_sym,
                            },
                            args: vec![ValueId(0), ValueId(1), ValueId(2)],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic,
                        },
                    }],
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: swap_link.to_owned(),
                    params: Some(3),
                    result: Some(t_unit),
                    arguments: vec![ptr_ty, ptr_ty, t_usize],
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let _plans_1 = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: bv,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &_plans_1,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let clean_bv = ByteViewPlan::ProxyFreeElideScalar;
        let swap_sem = CallSemantic::Standard(StandardOperation::PtrSwapNonOverlapping);
        // 1. Authenticated `core::ptr::swap_nonoverlapping::<i32>` lowers inline with `!== 0` guard.
        let js_i32 = lower_case("swap_i32", t_ptr_i32, true, swap_sem.clone(), clean_bv);
        assert!(
            js_i32.contains("while (") && js_i32.contains("!== 0") && !js_i32.contains(swap_link),
            "must inline typed swap loop: {js_i32}"
        );
        // 2. ZST `swap_nonoverlapping::<()>` is elided completely.
        let js_zst = lower_case("swap_zst", t_ptr_unit, true, swap_sem.clone(), clean_bv);
        assert!(
            !js_zst.contains("while (") && !js_zst.contains(swap_link),
            "ZST swap must be elided: {js_zst}"
        );
        // 3. Fail-closed: non-core callee or untagged Ordinary call MUST NOT inline.
        let js_non_core = lower_case("swap_user", t_ptr_i32, false, swap_sem.clone(), clean_bv);
        assert!(js_non_core.contains(swap_link), "{js_non_core}");
        let js_untagged = lower_case(
            "swap_untagged",
            t_ptr_i32,
            true,
            CallSemantic::Ordinary,
            clean_bv,
        );
        assert!(js_untagged.contains(swap_link), "{js_untagged}");
        // 4. Fail-closed: `raw_byte_derefs = true` or `!elide_scale_scalar` MUST NOT inline.
        let js_raw_bv = lower_case(
            "swap_raw_bv",
            t_ptr_i32,
            true,
            swap_sem.clone(),
            ByteViewPlan::RawByteDerefs,
        );
        assert!(js_raw_bv.contains(swap_link), "{js_raw_bv}");
        let js_no_elide = lower_case(
            "swap_no_elide",
            t_ptr_i32,
            true,
            swap_sem.clone(),
            ByteViewPlan::DirectInline,
        );
        assert!(js_no_elide.contains(swap_link), "{js_no_elide}");
        // 5. Fail-closed: array pointee `[u8; 4]` (window slot risk) MUST NOT inline.
        let js_arr = lower_case("swap_arr", t_ptr_arr4, true, swap_sem, clean_bv);
        assert!(js_arr.contains(swap_link), "{js_arr}");

        // Execute the inline i32 swap in Node (both n=3 and n=0 dangling).
        let script = format!(
            "{js_i32}\n\
             const a = new Int32Array([1, 2, 3, 4, 5]);\n\
             const b = new Int32Array([10, 20, 30, 40, 50]);\n\
             swap_i32({{ $b: a, $o: 1 }}, {{ $b: b, $o: 2 }}, 3);\n\
             if (a[0] !== 1 || a[1] !== 30 || a[2] !== 40 || a[3] !== 50 || a[4] !== 5) throw new Error('a: ' + a);\n\
             if (b[0] !== 10 || b[1] !== 20 || b[2] !== 2 || b[3] !== 3 || b[4] !== 4) throw new Error('b: ' + b);\n\
             swap_i32(4, 4, 0);\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture verifying mut-slice revswap and primitive slice::cmp"
    )]
    fn mut_slice_revswap_and_primitive_slice_cmp_inline_and_fail_closed() {
        use mires_object::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor};

        let mut interns = Interns::new();
        let revswap_link = "core$slice$impl_0_reverse$revswap$h0123456789abcdef";
        let revswap_sym = interns.intern_str(revswap_link);
        let cmp_link = "core$slice$cmp$impl_0_cmp$h0123456789abcdef";
        let cmp_sym = interns.intern_str(cmp_link);
        let less_sym = interns.intern_str("Less");
        let eq_sym = interns.intern_str("Equal");
        let greater_sym = interns.intern_str("Greater");
        let wrap_sym = interns.intern_str("RevU16");

        let t_unit = TypeId(1);
        let t_u16 = TypeId(2);
        let t_i32 = TypeId(3);
        let t_usize = TypeId(4);
        let t_rev_u16 = TypeId(5);
        let t_slice_u16 = TypeId(6);
        let t_slice_i32 = TypeId(7);
        let t_slice_rev = TypeId(8);
        let t_ref_u16 = TypeId(9);
        let t_ref_i32 = TypeId(10);
        let t_ref_rev = TypeId(11);
        let t_mut_u16 = TypeId(12);
        let t_ord = TypeId(13);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W16,
            },
            2,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        // Transparent newtype over `u16`: `peeled == t_u16`, unpeeled `TypeKind::Adt`.
        let mut rev_desc = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 77,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: wrap_sym,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u16,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            2,
        );
        rev_desc.js.peeled = t_u16;
        rev_desc.js.transparent = Some(crate::jir::types::TransparentField {
            field: FieldIdx(0),
            ty: t_u16,
        });
        interns.types.insert(rev_desc);

        for (id, elem) in [(6, t_u16), (7, t_i32), (8, t_rev_u16)] {
            let mut sd = mk_desc(id, TypeKind::Slice(elem), 0);
            sd.layout = LayoutFacts::unknown(false);
            interns.types.insert(sd);
        }
        for (id, pointee, mutable) in [
            (9, t_slice_u16, false),
            (10, t_slice_i32, false),
            (11, t_slice_rev, false),
            (12, t_slice_u16, true),
        ] {
            let mut rd = mk_desc(id, TypeKind::Reference { pointee, mutable }, 8);
            rd.js.shape = JsShape::Pointer(PointerForm::FatSlice);
            interns.types.insert(rd);
        }
        let mut ord_desc = mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: less_sym,
                            fields: IndexVec::new(),
                            logical_discr: -1,
                        },
                        VariantDescriptor {
                            name: eq_sym,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: greater_sym,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            1,
        );
        ord_desc.js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: mires_object::jir::types::IntWidth::W8,
            signed: true,
        });
        interns.types.insert(ord_desc);

        let clean_bv = ByteViewPlan::ProxyFreeElideScalar;
        let lower_fn = |name: &str,
                        callee_item: ItemId,
                        callee_name: &str,
                        is_core: bool,
                        func: &Func,
                        bv: ByteViewPlan|
         -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: callee_name.to_owned(),
                    params: Some(func.sig.arguments.len()),
                    result: Some(func.sig.result),
                    arguments: func.sig.arguments.clone(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let _plans_2 = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: bv,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &_plans_2,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // 1. `&mut [u16]` revswap (nightly signature) lowers inline and executes accurately.
        let revswap_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 60,
            },
            instantiation: 1,
        };
        let revswap_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_mut_u16, t_mut_u16, t_usize],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_mut_u16,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_mut_u16,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_usize,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: revswap_item,
                            link_name: revswap_sym,
                        },
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::SliceRevSwap),
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };
        let js_revswap = lower_fn(
            "revswap_u16",
            revswap_item,
            revswap_link,
            true,
            &revswap_func,
            clean_bv,
        );
        assert!(
            js_revswap.contains("while (") && !js_revswap.contains(revswap_link),
            "expected &mut [u16] revswap to lower inline:\n{js_revswap}"
        );

        // 2. Primitive `&[u16]` and `&[i32]` `slice::cmp` lower inline; non-core, newtype, and
        //    `raw_byte_derefs` fail closed.
        let cmp_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 61,
            },
            instantiation: 1,
        };
        let mk_cmp_func = |slice_ty: TypeId| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 3,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![slice_ty, slice_ty],
                result: t_ord,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: slice_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: slice_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_ord,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: cmp_item,
                            link_name: cmp_sym,
                        },
                        args: vec![ValueId(0), ValueId(1)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::SliceCmp),
                    },
                }],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };

        let js_cmp_u16 = lower_fn(
            "cmp_u16",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_u16),
            clean_bv,
        );
        assert!(
            js_cmp_u16.contains("while (") && !js_cmp_u16.contains(cmp_link),
            "expected &[u16] slice::cmp to lower inline:\n{js_cmp_u16}"
        );
        let js_cmp_i32 = lower_fn(
            "cmp_i32",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_i32),
            clean_bv,
        );
        assert!(
            js_cmp_i32.contains("while (") && !js_cmp_i32.contains(cmp_link),
            "expected &[i32] slice::cmp to lower inline:\n{js_cmp_i32}"
        );
        let js_cmp_non_core = lower_fn(
            "cmp_user",
            cmp_item,
            cmp_link,
            false,
            &mk_cmp_func(t_ref_u16),
            clean_bv,
        );
        assert!(js_cmp_non_core.contains(cmp_link), "{js_cmp_non_core}");
        let js_cmp_newtype = lower_fn(
            "cmp_newtype",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_rev),
            clean_bv,
        );
        assert!(
            js_cmp_newtype.contains(cmp_link),
            "transparent newtype over u16 must fail closed:\n{js_cmp_newtype}"
        );
        let js_cmp_raw_bv = lower_fn(
            "cmp_raw_bv",
            cmp_item,
            cmp_link,
            true,
            &mk_cmp_func(t_ref_u16),
            ByteViewPlan::RawByteDerefs,
        );
        assert!(js_cmp_raw_bv.contains(cmp_link), "{js_cmp_raw_bv}");

        let script = format!(
            "{js_revswap}\n{js_cmp_u16}\n{js_cmp_i32}\n\
             const arr = new Uint16Array([1, 2, 3, 4, 5]);\n\
             revswap_u16({{ $b: arr, $o: 0, $l: 2 }}, {{ $b: arr, $o: 3, $l: 2 }}, 2);\n\
             if (arr[0] !== 5 || arr[1] !== 4 || arr[2] !== 3 || arr[3] !== 2 || arr[4] !== 1) throw new Error('rev: ' + arr);\n\
             const mk = (b, o, l) => ({{ $b: b, $o: o, $l: l }});\n\
             const u1 = new Uint16Array([10, 20, 30]);\n\
             const u2 = new Uint16Array([10, 20, 30, 40]);\n\
             const u3 = new Uint16Array([10, 25]);\n\
             if (cmp_u16(mk(u1, 0, 0), mk(u2, 0, 0)) !== 0) throw new Error('empty');\n\
             if (cmp_u16(mk(u1, 0, 3), mk(u2, 0, 3)) !== 0) throw new Error('eq');\n\
             if (cmp_u16(mk(u1, 0, 3), mk(u2, 0, 4)) !== -1) throw new Error('prefix<');\n\
             if (cmp_u16(mk(u2, 0, 4), mk(u1, 0, 3)) !== 1) throw new Error('prefix>');\n\
             if (cmp_u16(mk(u1, 0, 3), mk(u3, 0, 2)) !== -1) throw new Error('elem<');\n\
             if (cmp_u16(mk(u3, 0, 2), mk(u1, 0, 3)) !== 1) throw new Error('elem>');\n\
             if (cmp_u16(mk(u2, 1, 2), mk(u1, 1, 2)) !== 0) throw new Error('off-eq');\n\
             const i1 = new Int32Array([-5, 0]);\n\
             const i2 = new Int32Array([1, 0]);\n\
             if (cmp_i32(mk(i1, 0, 2), mk(i2, 0, 2)) !== -1) throw new Error('i32<');\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Node-executed regression test covering ByteView SliceCopyFromSlice and CellSwap inline lowering"
    )]
    fn slice_copy_from_slice_bstr_and_cell_swap_lower_inline_and_execute_in_node() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::CastKind;
        use mires_object::jir::types::{FloatWidth, TransparentField};

        let mut interns = Interns::new();
        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_f64 = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_slice_u8 = TypeId(6);
        let t_ref_slice_u8 = TypeId(7);
        let t_mut_slice_u8 = TypeId(8);
        let t_cell_f64 = TypeId(9);
        let t_ref_cell_f64 = TypeId(10);
        let t_cell_unit = TypeId(11);
        let t_ref_cell_unit = TypeId(12);
        let nz8 = std::num::NonZeroU64::new(8).unwrap();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let s_cell = interns.intern_str("Cell");
        let copy_link = "core$slice$copy_from_slice";
        let copy_sym = interns.intern_str(copy_link);
        let swap_link = "core$cell$swap";
        let swap_sym = interns.intern_str(swap_link);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        interns
            .types
            .insert(mk_desc(3, TypeKind::Float(FloatWidth::F64), 8));
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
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
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(t_slice_u8),
        });
        for (tid, mutable) in [(t_ref_slice_u8, false), (t_mut_slice_u8, true)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_u8,
                    mutable,
                },
                layout: LayoutFacts::sized(8, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::FatSlice),
                    ..JsFacts::plain(tid)
                },
            });
        }
        let mut cell_f64_fields = IndexVec::new();
        cell_f64_fields.push(mires_object::jir::types::FieldDescriptor {
            key: mires_object::jir::types::FieldKey::Index(0),
            ty: t_f64,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_cell_f64,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: vec![t_f64],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: cell_f64_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                peeled: t_f64,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_f64,
                }),
                ..JsFacts::plain(t_cell_f64)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_cell_f64,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_cell_f64,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_cell_f64)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_cell_unit,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: vec![t_unit],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: JsFacts {
                peeled: t_unit,
                ..JsFacts::plain(t_cell_unit)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_cell_unit,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_cell_unit,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ref_cell_unit),
        });

        let copy_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 70,
            },
            instantiation: 1,
        };
        let swap_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 71,
            },
            instantiation: 1,
        };
        let lower_one =
            |name: &str, item: ItemId, link: &str, func: &Func, bv: ByteViewPlan| -> String {
                let mut items = host::ItemIndex::new();
                items.insert(
                    item,
                    host::ItemEntry {
                        name: link.to_owned(),
                        params: Some(2),
                        result: Some(t_unit),
                        arguments: func.sig.arguments.clone(),
                        caller_location: false,
                        caller_location_def: None,
                        is_core: true,
                        is_zst_closure_receiver: false,
                        standard: None,
                    },
                );
                let opts = crate::opts::Opts::default()
                    .with_optimizer(crate::opts::OptimizerConfig::on())
                    .with_profile(Some(Profile::ReleaseSpeed));
                let mut plans = crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS;
                plans.items = &items;
                plans.byte_views = bv;
                let verified = func
                    .clone()
                    .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                    .expect("test func must verify")
                    .into_abi_rewritten_unchanged();
                let js_name = JsName::new(name.to_owned());
                let summary = ItemSummary::synthetic_available(js_name.clone(), None);
                let dummy = Body::Function(FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
                let input = LowerInput {
                    name: &js_name,
                    body: crate::item::BodyRef::Decoded(&dummy),
                    origins: None,
                    interns: &interns,
                    table: &interns.types,
                    summary: &summary,
                    opts: &opts,
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                    origin_object: None,
                    plans: &plans,
                    ascii: None,
                };
                jsast::stmt_to_string(
                    &crate::lower::lower_func_probe(&input, &verified)
                        .expect("must lower")
                        .decl,
                )
            };

        // 1. `copy_from_slice` on a `ByteView` `&[u8]` lowers to length guard + `__rt.bstr_copy_to`.
        let mut bc = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 10,
                },
                instantiation: 1,
            },
            Signature {
                arguments: vec![t_mut_slice_u8, t_ref_str],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let dst = bc.param(t_mut_slice_u8, OriginId(0));
        let s = bc.param(t_ref_str, OriginId(0));
        let bytes = bc.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from: t_ref_str,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        bc.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: copy_item,
                    link_name: copy_sym,
                },
                args: vec![dst, bytes],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::SliceCopyFromSlice),
            },
            OriginId(0),
        );
        bc.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_copy = lower_one(
            "copy_bstr",
            copy_item,
            copy_link,
            &bc.finish(),
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            js_copy.contains("__rt.bstr_copy_to(")
                && !js_copy.contains("__rt.bstr_bytes(")
                && !js_copy.contains(copy_link),
            "ByteView copy_from_slice must emit __rt.bstr_copy_to without bstr_bytes:\n{js_copy}"
        );

        // 2. `Cell::<f64>::swap` and `Cell::<()>::swap` lower inline; `RawByteDerefs` fails closed.
        let mk_swap_fn = |ref_cell_ty: TypeId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 11,
                    },
                    instantiation: 1,
                },
                Signature {
                    arguments: vec![ref_cell_ty, ref_cell_ty],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let a = b.param(ref_cell_ty, OriginId(0));
            let c = b.param(ref_cell_ty, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: swap_item,
                        link_name: swap_sym,
                    },
                    args: vec![a, c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::CellSwap),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let swap_f64_fn = mk_swap_fn(t_ref_cell_f64);
        let js_swap_f64 = lower_one(
            "swap_f64",
            swap_item,
            swap_link,
            &swap_f64_fn,
            ByteViewPlan::DirectInline,
        );
        assert!(
            !js_swap_f64.contains(swap_link) && !js_swap_f64.contains("__rt.addr"),
            "Cell<f64>::swap must lower directly without fallback or __rt.addr:\n{js_swap_f64}"
        );
        let js_swap_zst = lower_one(
            "swap_zst",
            swap_item,
            swap_link,
            &mk_swap_fn(t_ref_cell_unit),
            ByteViewPlan::DirectInline,
        );
        assert!(
            !js_swap_zst.contains(swap_link),
            "Cell<()>::swap must lower to a no-op:\n{js_swap_zst}"
        );
        let js_swap_raw_bv = lower_one(
            "swap_raw_bv",
            swap_item,
            swap_link,
            &swap_f64_fn,
            ByteViewPlan::RawByteDerefs,
        );
        assert!(
            js_swap_raw_bv.contains(swap_link),
            "Cell<f64>::swap under RawByteDerefs must fail closed:\n{js_swap_raw_bv}"
        );

        let script = format!(
            "const __rt = {{\n\
               bstr_copy_to(s, so, dst, n) {{ for (let i = 0; i < n; i++) dst.$b[dst.$o + i] = s.charCodeAt(so + i); }},\n\
               js_abort(m) {{ throw new Error('ABORT:' + m); }},\n\
             }};\n\
             {js_copy}\n{js_swap_f64}\n{js_swap_zst}\n\
             const out = new Uint8Array(6);\n\
             copy_bstr({{ $b: out, $o: 1, $l: 4 }}, 'Rust');\n\
             if (out[0] !== 0 || out[1] !== 82 || out[2] !== 117 || out[3] !== 115 || out[4] !== 116 || out[5] !== 0) throw new Error('copy:' + out);\n\
             let threw = false;\n\
             try {{ copy_bstr({{ $b: out, $o: 0, $l: 3 }}, 'Rust'); }} catch (e) {{ threw = String(e).includes('source slice length (4) does not match destination slice length (3)'); }}\n\
             if (!threw) throw new Error('len-mismatch');\n\
             const obj = {{ a: 1.5, b: -2.25 }};\n\
             swap_f64({{ $b: obj, $o: 'a' }}, {{ $b: obj, $o: 'b' }});\n\
             if (obj.a !== -2.25 || obj.b !== 1.5) throw new Error('swap:' + JSON.stringify(obj));\n\
             swap_f64({{ $b: obj, $o: 'a' }}, {{ $b: obj, $o: 'a' }});\n\
             if (obj.a !== -2.25) throw new Error('self-swap');\n\
             swap_zst(undefined, undefined);\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn ptr_swap_nonoverlapping_handles_untracked_and_tracked_indirect_structs() {
        use std::collections::BTreeSet;

        use crate::analysis::heap::{HeapPlan, TrackedSet, TypedHeapMode};
        use mires_object::jir::types::{FieldDescriptor, FieldKey};

        let mut interns = Interns::new();
        let swap_link = "core$ptr$swap_nonoverlapping$h0123456789abcdef";
        let swap_sym = interns.intern_str(swap_link);
        let str_name = interns.intern_str("String");
        let f_s = interns.intern_str("s");
        let f_cap = interns.intern_str("cap");

        let (t_unit, t_usize, t_str_struct, t_ptr_str) =
            (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
        let str_def = DefinitionId {
            crate_id: 2,
            local_hash: 99,
        };

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        let mut str_desc = mk_desc(
            3,
            TypeKind::Adt {
                def: str_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: str_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_s),
                            ty: t_usize,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_cap),
                            ty: t_usize,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
        );
        str_desc.layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).expect("align 4"));
        str_desc.js.is_indirect = true;
        str_desc.js.needs_clone = true;
        interns.types.insert(str_desc);
        interns.types.insert(mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: t_str_struct,
                mutable: true,
            },
            4,
        ));

        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 56,
            },
            instantiation: 1,
        };
        let lower_case = |name: &str, case_interns: &Interns, heap: &HeapPlan| -> String {
            let mk_v = |ty| ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 2,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![t_ptr_str, t_ptr_str, t_usize],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![mk_v(t_ptr_str), mk_v(t_ptr_str), mk_v(t_usize)]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: callee_item,
                                link_name: swap_sym,
                            },
                            args: vec![ValueId(0), ValueId(1), ValueId(2)],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(
                                StandardOperation::PtrSwapNonOverlapping,
                            ),
                        },
                    }],
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: swap_link.to_owned(),
                    params: Some(3),
                    result: Some(t_unit),
                    arguments: vec![t_ptr_str, t_ptr_str, t_usize],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: Some(StandardOperation::PtrSwapNonOverlapping),
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: case_interns,
                table: &case_interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let unregistered = HeapPlan::test_unregistered();
        let js_untracked = lower_case("swap_str_untracked", &interns, &unregistered);
        assert!(
            js_untracked.contains("while (")
                && js_untracked.contains("!== 0")
                && !js_untracked.contains(swap_link),
            "untracked indirect String swap must inline element-wise loop: {js_untracked}"
        );
        let tracked = HeapPlan::test_unregistered()
            .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([str_def])));
        let js_tracked = lower_case("swap_str_tracked", &interns, &tracked);
        assert!(
            js_tracked.contains(swap_link) && !js_tracked.contains("while ("),
            "tracked indirect String swap must fail closed to patched swap_nonoverlapping: {js_tracked}"
        );
        let blk_reg = HeapPlan::default().with_typed_heap_mode(TypedHeapMode::BlkRegistered);
        let js_blk = lower_case("swap_str_blk", &interns, &blk_reg);
        assert!(
            js_blk.contains(swap_link) && !js_blk.contains("while ("),
            "BlkRegistered indirect String swap must fail closed to patched swap_nonoverlapping: {js_blk}"
        );
        let mut proto_interns = interns.clone();
        proto_interns.intern_str("__proto__");
        let js_proto = lower_case("swap_str_proto", &proto_interns, &unregistered);
        assert!(
            js_proto.contains(swap_link) && !js_proto.contains("while ("),
            "polluted __proto__ interns must fail closed: {js_proto}"
        );

        let script = format!(
            "{js_untracked}\n\
             const a = [{{ s: 'a0', cap: 2 }}, {{ s: 'a1', cap: 2 }}, {{ s: 'a2', cap: 2 }}];\n\
             const b = [{{ s: 'b0', cap: 2 }}, {{ s: 'b1', cap: 2 }}, {{ s: 'b2', cap: 2 }}];\n\
             swap_str_untracked({{ $b: a, $o: 1 }}, {{ $b: b, $o: 0 }}, 2);\n\
             if (a.map(x => x.s).join(',') !== 'a0,b0,b1') throw new Error('a: ' + a.map(x => x.s));\n\
             if (b.map(x => x.s).join(',') !== 'a1,a2,b2') throw new Error('b: ' + b.map(x => x.s));\n\
             const ring = [{{ s: 'r0', cap: 2 }}, {{ s: 'r1', cap: 2 }}, {{ s: 'r2', cap: 2 }}, {{ s: 'r3', cap: 2 }}, {{ s: 'r4', cap: 2 }}];\n\
             swap_str_untracked({{ $b: ring, $o: 0 }}, {{ $b: ring, $o: 3 }}, 2);\n\
             if (ring.map(x => x.s).join(',') !== 'r3,r4,r2,r0,r1') throw new Error('ring: ' + ring.map(x => x.s));\n\
             swap_str_untracked(4, 4, 0);\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn slice_swap_inlines_bounds_checked_swap_and_fails_closed_on_tracked_boxes() {
        use crate::analysis::heap::{HeapPlan, TrackedSet};
        use mires_object::jir::types::{FieldDescriptor, FieldKey};
        use std::collections::BTreeSet;

        let mut interns = Interns::new();
        let swap_link = "core$slice$swap$h0123456789abcdef";
        let swap_sym = interns.intern_str(swap_link);
        let circle_name = interns.intern_str("Circle");
        let f_x = interns.intern_str("x");
        let f_r = interns.intern_str("r");

        let (t_unit, t_usize, t_f64, t_circle) = (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
        let (t_slice_circle, t_mut_slice_circle) = (TypeId(5), TypeId(6));
        let (t_slice_unit, t_mut_slice_unit) = (TypeId(7), TypeId(8));
        let circle_def = DefinitionId {
            crate_id: 2,
            local_hash: 101,
        };

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            8,
        ));
        let mut circle_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: circle_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: circle_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_x),
                            ty: t_f64,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_r),
                            ty: t_f64,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            16,
        );
        circle_desc.layout = LayoutFacts::sized(16, std::num::NonZeroU64::new(8).expect("align 8"));
        circle_desc.js.is_indirect = true;
        circle_desc.js.needs_clone = true;
        interns.types.insert(circle_desc);
        interns
            .types
            .insert(mk_desc(5, TypeKind::Slice(t_circle), 0));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Reference {
                pointee: t_slice_circle,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_desc(7, TypeKind::Slice(t_unit), 0));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Reference {
                pointee: t_slice_unit,
                mutable: true,
            },
            8,
        ));

        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 60,
            },
            instantiation: 1,
        };
        let lower_case = |name: &str, slice_ref_ty: TypeId, heap: &HeapPlan| -> String {
            let mk_v = |ty| ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 3,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![slice_ref_ty, t_usize, t_usize],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![mk_v(slice_ref_ty), mk_v(t_usize), mk_v(t_usize)]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: callee_item,
                                link_name: swap_sym,
                            },
                            args: vec![ValueId(0), ValueId(1), ValueId(2)],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::SliceSwap),
                        },
                    }],
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: swap_link.to_owned(),
                    params: Some(3),
                    result: Some(t_unit),
                    arguments: vec![slice_ref_ty, t_usize, t_usize],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: true,
                    is_zst_closure_receiver: false,
                    standard: Some(StandardOperation::SliceSwap),
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let clean = HeapPlan::test_unregistered();
        let js_circle = lower_case("swap_circle", t_mut_slice_circle, &clean);
        assert!(
            !js_circle.contains(swap_link)
                && js_circle.contains("index out of bounds")
                && js_circle.contains("!=="),
            "untracked indirect SliceSwap must inline bounds-checked swap:\n{js_circle}"
        );

        let js_zst = lower_case("swap_zst", t_mut_slice_unit, &clean);
        assert!(
            !js_zst.contains(swap_link)
                && js_zst.contains("index out of bounds")
                && !js_zst.contains("!=="),
            "ZST SliceSwap must bounds-check without element swap:\n{js_zst}"
        );

        let tracked = HeapPlan::test_unregistered()
            .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([circle_def])));
        let js_tracked = lower_case("swap_circle_tracked", t_mut_slice_circle, &tracked);
        assert!(
            js_tracked.contains(swap_link),
            "SOUNDNESS: box-tracked indirect SliceSwap must fail closed:\n{js_tracked}"
        );

        let script = format!(
            "const __rt = {{ js_abort(m) {{ throw new Error(m); }} }};\n\
             {js_circle}\n\
             {js_zst}\n\
             const arr = [{{ x: 0, r: 1 }}, {{ x: 1, r: 2 }}, {{ x: 2, r: 3 }}];\n\
             swap_circle({{ $b: arr, $o: 0, $l: 3 }}, 0, 2);\n\
             if (arr.map(c => c.x).join(',') !== '2,1,0') throw new Error('swap failed');\n\
             swap_circle({{ $b: arr, $o: 1, $l: 2 }}, 0, 1);\n\
             if (arr.map(c => c.x).join(',') !== '2,0,1') throw new Error('subslice swap failed');\n\
             swap_circle({{ $b: arr, $o: 0, $l: 3 }}, 1, 1);\n\
             let threw = false;\n\
             try {{ swap_circle({{ $b: arr, $o: 0, $l: 3 }}, 0, 3); }} catch (e) {{ threw = String(e).includes('index out of bounds'); }}\n\
             if (!threw) throw new Error('OOB circle swap did not throw');\n\
             let zstThrew = false;\n\
             try {{ swap_zst({{ $b: null, $o: 0, $l: 2 }}, 2, 0); }} catch (e) {{ zstThrew = String(e).includes('index out of bounds'); }}\n\
             if (!zstThrew) throw new Error('OOB ZST swap did not throw');\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises native slice::fill positive, wrapper, float, and fail-closed lowering cases together"
    )]
    fn slice_fill_inlines_native_fill_with_field_view_fallback_and_fails_closed() {
        use crate::analysis::heap::HeapPlan;
        use mires_object::jir::types::{FieldDescriptor, FieldKey, FloatWidth, IntWidth};

        let mut interns = Interns::new();
        let fill_link = "core$slice$specialize$mires_slice_fill$h0123456789abcdef";
        let fill_sym = interns.intern_str(fill_link);
        let wrap_name = interns.intern_str("WrapU32");

        let (t_unit, t_u32, t_f64, t_wrap) = (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
        let (t_slice_u32, t_mut_slice_u32) = (TypeId(5), TypeId(6));
        let (t_slice_f64, t_mut_slice_f64) = (TypeId(7), TypeId(8));
        let (t_slice_wrap, t_mut_slice_wrap) = (TypeId(9), TypeId(10));

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns
            .types
            .insert(mk_desc(3, TypeKind::Float(FloatWidth::F64), 8));
        let mut wrap_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 202,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: wrap_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
        );
        wrap_desc.js.peeled = t_u32;
        wrap_desc.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: FieldIdx(0),
            ty: t_u32,
        });
        interns.types.insert(wrap_desc);
        interns.types.insert(mk_desc(5, TypeKind::Slice(t_u32), 0));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Reference {
                pointee: t_slice_u32,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_desc(7, TypeKind::Slice(t_f64), 0));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Reference {
                pointee: t_slice_f64,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_desc(9, TypeKind::Slice(t_wrap), 0));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Reference {
                pointee: t_slice_wrap,
                mutable: true,
            },
            8,
        ));

        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 61,
            },
            instantiation: 1,
        };
        let lower_case = |name: &str,
                          slice_ref_ty: TypeId,
                          val_ty: TypeId,
                          is_core: bool,
                          byte_views: ByteViewPlan|
         -> String {
            let mk_v = |ty| ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 4,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![slice_ref_ty, val_ty],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![mk_v(slice_ref_ty), mk_v(val_ty)]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: callee_item,
                                link_name: fill_sym,
                            },
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    }],
                    term: RTerm::Return(None),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let mut items = host::ItemIndex::new();
            items.insert(
                callee_item,
                host::ItemEntry {
                    name: fill_link.to_owned(),
                    params: Some(2),
                    result: Some(t_unit),
                    arguments: vec![slice_ref_ty, val_ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let js_name = JsName::new(name.to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed));
            let vtables = unsize::VtableIndex::new();
            let heap = HeapPlan::test_unregistered();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let js_u32 = lower_case(
            "fill_u32",
            t_mut_slice_u32,
            t_u32,
            true,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_u32.contains(fill_link)
                && js_u32.contains(".fill(")
                && js_u32.contains("typeof")
                && js_u32.contains(">>> 0"),
            "primitive u32 mires_slice_fill must inline native .fill with u32 wrap and fallback:\n{js_u32}"
        );
        let js_f64 = lower_case(
            "fill_f64",
            t_mut_slice_f64,
            t_f64,
            true,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            !js_f64.contains(fill_link) && js_f64.contains(".fill("),
            "primitive f64 mires_slice_fill must inline native .fill:\n{js_f64}"
        );
        let js_non_core = lower_case(
            "fill_non_core",
            t_mut_slice_u32,
            t_u32,
            false,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            js_non_core.contains(fill_link),
            "non-core callee must fail closed:\n{js_non_core}"
        );
        let js_newtype = lower_case(
            "fill_newtype",
            t_mut_slice_wrap,
            t_wrap,
            true,
            ByteViewPlan::ProxyFreeElideScalar,
        );
        assert!(
            js_newtype.contains(fill_link),
            "transparent newtype slice must fail closed:\n{js_newtype}"
        );
        let js_proxy = lower_case(
            "fill_proxy",
            t_mut_slice_u32,
            t_u32,
            true,
            ByteViewPlan::DirectInline,
        );
        assert!(
            js_proxy.contains(fill_link),
            "non-proxy-free byte view plan must fail closed:\n{js_proxy}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {js_u32}\n{js_f64}\n\
             const ta = new Uint32Array([1, 2, 3, 4, 5]);\n\
             fill_u32({{ $b: ta, $o: 1, $l: 3 }}, -1);\n\
             assert.deepEqual(Array.from(ta), [1, 4294967295, 4294967295, 4294967295, 5]);\n\
             const arr = [10, 20, 30, 40];\n\
             fill_u32({{ $b: arr, $o: 2, $l: 2 }}, -1);\n\
             assert.deepEqual(arr, [10, 20, 4294967295, 4294967295]);\n\
             fill_u32({{ $b: null, $o: 0, $l: 0 }}, 7);\n\
             const holder = {{ f: 1.5 }};\n\
             const fv = Object.create(null);\n\
             Object.defineProperty(fv, 0, {{ get() {{ return holder.f; }}, set(v) {{ holder.f = v; }} }});\n\
             fill_f64({{ $b: fv, $o: 0, $l: 1 }}, 9.25);\n\
             assert.equal(holder.f, 9.25);\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
