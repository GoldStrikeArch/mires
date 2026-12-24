use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Op, OpKind, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_object::jir::semantic::{BinaryOp, TypeId};
use mires_object::jir::types::{AdtKind, IntWidth, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};

impl<'a> JsCx<'a> {
    pub(super) fn is_byte_view_intrinsic(&self, op: &Op) -> bool {
        if self.byte_string_views.is_empty() || !self.bstr_enabled() {
            return false;
        }
        let OpKind::Intrinsic { name, args, .. } = &op.kind else {
            return false;
        };
        let Some(result) = op.result else {
            return false;
        };
        let Some(name_s) = self.interns.str(*name) else {
            return false;
        };
        match name_s {
            "ptr_metadata" | "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                args.first().is_some_and(|v| self.byte_view(*v).is_some())
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned" => {
                args.len() == 2
                    && self
                        .byte_view(args[0])
                        .is_some_and(super::super::ByteView::is_thin_ptr)
                    && self
                        .byte_view(args[1])
                        .is_some_and(super::super::ByteView::is_thin_ptr)
            }
            "compare_bytes" => {
                args.len() == 3
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some())
            }
            "raw_eq" => {
                args.len() == 2
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some())
            }
            "transmute" | "transmute_unchecked" => {
                self.byte_view(result).is_some()
                    || (args.len() == 1
                        && self.byte_view(args[0]).is_some()
                        && self.ty_of(result).ok().is_some_and(|ty| {
                            super::super::byte_view_analysis::is_immutable_str_ref_pub(
                                self.table, ty,
                            )
                        }))
            }
            "offset" | "arith_offset" | "slice_get_unchecked" => self.byte_view(result).is_some(),
            _ => false,
        }
    }

    fn member_or_field(expr: Expr, field: &str) -> Expr {
        if let Expr::Object(entries) = &expr {
            if let Some((_, value)) = entries.iter().find(|(k, _)| k == field) {
                return value.clone();
            }
        }
        jsast::member(expr, field)
    }

    fn is_unsigned_u32_val(&self, v: ValueId) -> bool {
        self.ty_of(v).ok().is_some_and(|ty| {
            matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                })
            )
        })
    }

    fn is_already_u32_expr(e: &Expr) -> bool {
        match e {
            Expr::Num(n) => n.is_finite() && *n >= 0.0 && *n <= 4294967295.0 && n.fract() == 0.0,
            Expr::Binary(BinOp::UShr, _, _) => true,
            _ => false,
        }
    }

    fn unsigned_add(a: Expr, b: Expr) -> Expr {
        if matches!(a, Expr::Num(n) if n == 0.0) {
            if Self::is_already_u32_expr(&b) {
                return b;
            }
            return jsast::binary(BinOp::UShr, b, jsast::num(0));
        }
        if matches!(b, Expr::Num(n) if n == 0.0) && Self::is_already_u32_expr(&a) {
            return a;
        }
        jsast::binary(BinOp::UShr, jsast::binary(BinOp::Add, a, b), jsast::num(0))
    }

    fn unsigned_add_val(&mut self, a: Expr, b_val: ValueId) -> Res<Expr> {
        let b = self.expr_of(b_val)?;
        if matches!(a, Expr::Num(n) if n == 0.0)
            && (self.is_unsigned_u32_val(b_val) || Self::is_already_u32_expr(&b))
        {
            return Ok(b);
        }
        Ok(Self::unsigned_add(a, b))
    }

    fn unsigned_sub(a: Expr, b: Expr) -> Expr {
        jsast::binary(BinOp::UShr, jsast::binary(BinOp::Sub, a, b), jsast::num(0))
    }

    fn byte_view_base_value_expr(&mut self, base: super::super::ByteViewBase) -> Res<Expr> {
        let expr = self.expr_of(base.value)?;
        if base.is_string_obj {
            return Ok(jsast::member(expr, "text"));
        }
        if self
            .byte_view(base.value)
            .is_some_and(|base_bv| matches!(base_bv, super::super::ByteView::VarSlice { .. }))
        {
            return Ok(Self::member_or_field(expr, mires_jsast::ptr::BUF));
        }
        Ok(expr)
    }

    pub(in crate::lower::js) fn byte_view_base_expr(
        &mut self,
        bv: super::super::ByteView,
        v: ValueId,
    ) -> Res<Expr> {
        match bv {
            super::super::ByteView::FullSlice { base: Some(base) }
            | super::super::ByteView::VarSlice { base: Some(base) } => {
                self.byte_view_base_value_expr(base)
            }
            super::super::ByteView::FullSlice { base: None } => self.expr_of(v),
            super::super::ByteView::VarSlice { base: None } => Ok(Self::member_or_field(
                self.expr_of(v)?,
                mires_jsast::ptr::BUF,
            )),
            super::super::ByteView::ThinPtr { source } => match source {
                super::super::ThinPtrSource::Base(base)
                | super::super::ThinPtrSource::BaseAndSlice { base, .. } => {
                    self.byte_view_base_value_expr(base)
                }
                super::super::ThinPtrSource::BorrowSlice(slice_id) => {
                    if let Some(sbv) = self.byte_view(slice_id) {
                        self.byte_view_base_expr(sbv, slice_id)
                    } else {
                        self.expr_of(slice_id)
                    }
                }
            },
        }
    }

    pub(in crate::lower::js) fn byte_view_off_expr(&mut self, v: ValueId) -> Res<Expr> {
        let Some(bv) = self.byte_view(v) else {
            return Ok(jsast::num(0));
        };
        match bv {
            super::super::ByteView::FullSlice { .. } => Ok(jsast::num(0)),
            super::super::ByteView::VarSlice { .. } => Ok(Self::member_or_field(
                self.expr_of(v)?,
                mires_jsast::ptr::OFF,
            )),
            super::super::ByteView::ThinPtr { .. } => {
                if self.plan.physical_slots.contains(&v) {
                    Ok(Self::member_or_field(
                        self.expr_of(v)?,
                        mires_jsast::ptr::OFF,
                    ))
                } else {
                    self.expr_of(v)
                }
            }
        }
    }

    pub(in crate::lower::js) fn byte_view_len_expr(&mut self, v: ValueId) -> Res<Expr> {
        let Some(bv) = self.byte_view(v) else {
            return Ok(jsast::member(self.expr_of(v)?, "length"));
        };
        match bv {
            super::super::ByteView::FullSlice { .. } => {
                if self.plan.physical_slices.contains(&v) {
                    Ok(Self::member_or_field(
                        self.expr_of(v)?,
                        mires_jsast::ptr::LEN,
                    ))
                } else {
                    Ok(jsast::member(self.expr_of(v)?, "length"))
                }
            }
            super::super::ByteView::VarSlice { .. } => Ok(Self::member_or_field(
                self.expr_of(v)?,
                mires_jsast::ptr::LEN,
            )),
            super::super::ByteView::ThinPtr { .. } => Ok(jsast::num(0)),
        }
    }

    pub(in crate::lower::js) fn byte_view_to_str_expr(&mut self, src: ValueId) -> Res<Expr> {
        let Some(bv) = self.byte_view(src) else {
            return self.expr_of(src);
        };
        match bv {
            super::super::ByteView::FullSlice { .. } => self.expr_of(src),
            super::super::ByteView::VarSlice { .. } => {
                let base = self.byte_view_base_expr(bv, src)?;
                let off = self.byte_view_off_expr(src)?;
                let len = self.byte_view_len_expr(src)?;
                let statically_short =
                    matches!(&len, Expr::Num(n) if n.is_finite() && *n >= 0.0 && *n <= 64.0);
                let end = if matches!(off, Expr::Num(n) if n == 0.0) {
                    len
                } else {
                    Self::unsigned_add(off.clone(), len)
                };
                if self.opts.is_optimized() && self.bstr_enabled() && !statically_short {
                    Ok(shim_call(ShimHelper::BstrSlice, vec![base, off, end]))
                } else {
                    Ok(jsast::method_call(base, "slice", vec![off, end]))
                }
            }
            super::super::ByteView::ThinPtr { .. } => Err(decline(
                OpClass::Place,
                "a thin pointer lacks the length required to form &str".to_owned(),
            )),
        }
    }

    fn lazy_bstr_cache_temp(&mut self, base: ValueId) -> String {
        if let Some((val_tmp, _)) = self.state.lazy_bstr_temps.get(&base) {
            return val_tmp.clone();
        }
        let val_tmp = self.alloc_temp();
        self.state
            .lazy_bstr_temps
            .insert(base, (val_tmp.clone(), None));
        val_tmp
    }

    fn lazy_bstr_keyed_temps(&mut self, base: ValueId) -> (String, String) {
        if let Some((val_tmp, Some(key_tmp))) = self.state.lazy_bstr_temps.get(&base) {
            return (key_tmp.clone(), val_tmp.clone());
        }
        let val_tmp = if let Some((existing, _)) = self.state.lazy_bstr_temps.get(&base) {
            existing.clone()
        } else {
            self.alloc_temp()
        };
        let key_tmp = self.alloc_temp();
        self.state
            .lazy_bstr_temps
            .insert(base, (val_tmp.clone(), Some(key_tmp.clone())));
        (key_tmp, val_tmp)
    }

    fn lazy_bstr_root_mat_expr(&mut self, mat: super::super::LazyByteViewMat) -> Res<Expr> {
        let base_str = self.byte_view_base_value_expr(mat.base)?;
        match mat.strategy {
            super::super::LazyMatStrategy::Direct => Ok(self.str_to_bytes(base_str)),
            super::super::LazyMatStrategy::CachedOnce => {
                let t = self.lazy_bstr_cache_temp(mat.base.value);
                let call = self.str_to_bytes(base_str);
                Ok(jsast::binary(
                    BinOp::Or,
                    jsast::id(t.clone()),
                    jsast::assign(jsast::AssignTarget::ident(t), call),
                ))
            }
            super::super::LazyMatStrategy::CachedByKey => {
                let (tk, tv) = self.lazy_bstr_keyed_temps(mat.base.value);
                let (pre, s_atom) = if matches!(base_str, Expr::Ident(_) | Expr::Str(_)) {
                    (None, base_str)
                } else {
                    let ts = self.alloc_temp();
                    (
                        Some(jsast::assign(
                            jsast::AssignTarget::ident(ts.clone()),
                            base_str,
                        )),
                        jsast::id(ts),
                    )
                };
                let call = self.str_to_bytes(s_atom.clone());
                let update = jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident(tk.clone()), s_atom.clone()),
                    jsast::assign(jsast::AssignTarget::ident(tv.clone()), call),
                ]);
                let cond = jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id(tk), s_atom),
                    jsast::id(tv),
                    update,
                );
                Ok(match pre {
                    Some(assign) => jsast::seq(vec![assign, cond]),
                    None => cond,
                })
            }
        }
    }

    fn lazy_bstr_root_mat_into_id(
        &mut self,
        mat: super::super::LazyByteViewMat,
    ) -> Res<(Expr, Expr)> {
        let base_str = self.byte_view_base_value_expr(mat.base)?;
        match mat.strategy {
            super::super::LazyMatStrategy::Direct => {
                let t = self.alloc_temp();
                let setup = jsast::assign(
                    jsast::AssignTarget::ident(t.clone()),
                    self.str_to_bytes(base_str),
                );
                Ok((setup, jsast::id(t)))
            }
            super::super::LazyMatStrategy::CachedOnce => {
                let t = self.lazy_bstr_cache_temp(mat.base.value);
                let call = self.str_to_bytes(base_str);
                let setup = jsast::binary(
                    BinOp::Or,
                    jsast::id(t.clone()),
                    jsast::assign(jsast::AssignTarget::ident(t.clone()), call),
                );
                Ok((setup, jsast::id(t)))
            }
            super::super::LazyMatStrategy::CachedByKey => {
                let (tk, tv) = self.lazy_bstr_keyed_temps(mat.base.value);
                let (pre, s_atom) = if matches!(base_str, Expr::Ident(_) | Expr::Str(_)) {
                    (None, base_str)
                } else {
                    let ts = self.alloc_temp();
                    (
                        Some(jsast::assign(
                            jsast::AssignTarget::ident(ts.clone()),
                            base_str,
                        )),
                        jsast::id(ts),
                    )
                };
                let call = self.str_to_bytes(s_atom.clone());
                let update = jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident(tk.clone()), s_atom.clone()),
                    jsast::assign(jsast::AssignTarget::ident(tv.clone()), call),
                ]);
                let cond = jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id(tk), s_atom),
                    jsast::id(tv.clone()),
                    update,
                );
                let setup = match pre {
                    Some(assign) => jsast::seq(vec![assign, cond]),
                    None => cond,
                };
                Ok((setup, jsast::id(tv)))
            }
        }
    }

    /// Materializes a lazily-escaped [`ByteView`] value (`FullSlice`, `VarSlice`, or `ThinPtr`)
    /// into a real `{ $b, $o, $l }` fat slice or `{ $b, $o }` slot at an escaping call site,
    /// preserving the backing `bstr_bytes(s).$o` base offset (which may be non-zero for sliced
    /// long strings cached in `_bsub_*`).
    pub(in crate::lower::js) fn byte_view_materialize_expr(
        &mut self,
        v: ValueId,
        bv: super::super::ByteView,
        mat: super::super::LazyByteViewMat,
    ) -> Res<Expr> {
        use mires_jsast::ptr;
        match bv {
            super::super::ByteView::FullSlice { .. } => self.lazy_bstr_root_mat_expr(mat),
            super::super::ByteView::VarSlice { .. } => {
                let raw = self.expr_of(v)?;
                let (slice_setup, slice_ref) = self.reread(raw, &[ptr::OFF, ptr::LEN]);
                let off = Self::member_or_field(slice_ref.clone(), ptr::OFF);
                let len = Self::member_or_field(slice_ref, ptr::LEN);
                let (mat_setup, m_id) = self.lazy_bstr_root_mat_into_id(mat)?;
                let base_off = ptr::slot_off(m_id.clone());
                let new_off = if matches!(off, Expr::Num(n) if n == 0.0) {
                    base_off
                } else {
                    Self::unsigned_add(base_off, off)
                };
                let fat = ptr::fat_slice(ptr::slot_buf(m_id), new_off, len);
                let mut seq = Vec::with_capacity(3);
                if let Some(setup) = slice_setup {
                    seq.push(setup);
                }
                seq.push(mat_setup);
                seq.push(fat);
                Ok(jsast::seq(seq))
            }
            super::super::ByteView::ThinPtr { .. } => {
                let off = self.byte_view_off_expr(v)?;
                let (mat_setup, m_id) = self.lazy_bstr_root_mat_into_id(mat)?;
                let base_off = ptr::slot_off(m_id.clone());
                let new_off = if matches!(off, Expr::Num(n) if n == 0.0) {
                    base_off
                } else {
                    Self::unsigned_add(base_off, off)
                };
                let slot = ptr::slot(ptr::slot_buf(m_id), new_off);
                Ok(jsast::seq(vec![mat_setup, slot]))
            }
        }
    }

    fn byte_view_deref_expr(&mut self, bv: super::super::ByteView, ptr: ValueId) -> Res<Expr> {
        let base = if let Some(slice_id) = bv.borrow_slice() {
            if self
                .byte_view(slice_id)
                .is_some_and(|s| matches!(s, super::super::ByteView::FullSlice { .. }))
            {
                self.expr_of(slice_id)?
            } else {
                self.byte_view_base_expr(bv, ptr)?
            }
        } else {
            self.byte_view_base_expr(bv, ptr)?
        };
        let off = self.byte_view_off_expr(ptr)?;
        Ok(jsast::method_call(base, "charCodeAt", vec![off]))
    }

    pub(super) fn byte_view_op_expr(&mut self, op: &Op, result: ValueId) -> Res<Option<Expr>> {
        if self.byte_string_views.is_empty() || !self.bstr_enabled() {
            return Ok(None);
        }
        if let Some(expr) = self.byte_view_consumer_expr(op, result)? {
            return Ok(Some(expr));
        }
        let Some(res_bv) = self.byte_view(result) else {
            return Ok(None);
        };
        self.byte_view_producer_expr(op, res_bv, result)
    }

    fn byte_view_consumer_expr(&mut self, op: &Op, result: ValueId) -> Res<Option<Expr>> {
        use mires_jir_ssa::repr::Proj;
        use mires_object::jir::semantic::{BinaryOp, UnaryOp};
        match &op.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if self.byte_view(*v).is_some() => Ok(Some(self.byte_view_len_expr(*v)?)),
            OpKind::Deref(ptr) => {
                let Some(bv) = self.byte_view(*ptr) else {
                    return Ok(None);
                };
                Ok(Some(self.byte_view_deref_expr(bv, *ptr)?))
            }
            OpKind::Binary {
                op:
                    bin @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge),
                l,
                r,
                ..
            } if self
                .byte_view(*l)
                .is_some_and(super::super::ByteView::is_thin_ptr)
                && self
                    .byte_view(*r)
                    .is_some_and(super::super::ByteView::is_thin_ptr) =>
            {
                let js_op = match bin {
                    BinaryOp::Eq => BinOp::StrictEq,
                    BinaryOp::Ne => BinOp::StrictNe,
                    BinaryOp::Lt => BinOp::Lt,
                    BinaryOp::Le => BinOp::Le,
                    BinaryOp::Gt => BinOp::Gt,
                    BinaryOp::Ge => BinOp::Ge,
                    _ => unreachable!(),
                };
                Ok(Some(jsast::binary(
                    js_op,
                    self.byte_view_off_expr(*l)?,
                    self.byte_view_off_expr(*r)?,
                )))
            }
            OpKind::Intrinsic {
                name, types, args, ..
            } => self.byte_view_intrinsic_consumer_expr(result, *name, types, args),
            OpKind::Cast {
                kind:
                    mires_object::jir::semantic::CastKind::Transmute
                    | mires_object::jir::semantic::CastKind::PtrToPtr
                    | mires_object::jir::semantic::CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if self.byte_view(*src).is_some()
                && super::super::byte_view_analysis::is_immutable_str_ref_pub(self.table, *to) =>
            {
                Ok(Some(self.byte_view_to_str_expr(*src)?))
            }
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref]
                && self.byte_view(*src).is_some()
                && self.ty_of(result).ok().is_some_and(|ty| {
                    super::super::byte_view_analysis::is_immutable_str_ref_pub(self.table, ty)
                }) =>
            {
                Ok(Some(self.byte_view_to_str_expr(*src)?))
            }
            _ => Ok(None),
        }
    }

    fn byte_view_intrinsic_consumer_expr(
        &mut self,
        result: ValueId,
        name: mires_object::jir::interns::StrId,
        types: &[TypeId],
        args: &[ValueId],
    ) -> Res<Option<Expr>> {
        let name_s = self.interned_str(name, OpClass::Intrinsic, "byte-view intrinsic name")?;
        match name_s {
            "ptr_metadata" if args.first().is_some_and(|v| self.byte_view(*v).is_some()) => {
                Ok(Some(self.byte_view_len_expr(args[0])?))
            }
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                let Some((&ptr, bv)) = args
                    .first()
                    .and_then(|v| self.byte_view(*v).map(|bv| (v, bv)))
                else {
                    return Ok(None);
                };
                Ok(Some(self.byte_view_deref_expr(bv, ptr)?))
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned"
                if args.len() == 2
                    && self
                        .byte_view(args[0])
                        .is_some_and(super::super::ByteView::is_thin_ptr)
                    && self
                        .byte_view(args[1])
                        .is_some_and(super::super::ByteView::is_thin_ptr) =>
            {
                let diff = jsast::binary(
                    BinOp::Sub,
                    self.byte_view_off_expr(args[0])?,
                    self.byte_view_off_expr(args[1])?,
                );
                let masked = if name_s == "ptr_offset_from" {
                    jsast::binary(BinOp::BitOr, diff, jsast::num(0))
                } else {
                    jsast::binary(BinOp::UShr, diff, jsast::num(0))
                };
                Ok(Some(masked))
            }
            "compare_bytes"
                if args.len() == 3
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some()) =>
            {
                let count = self.expr_of(args[2])?;
                Ok(Some(
                    match (self.byte_view(args[0]), self.byte_view(args[1])) {
                        (Some(bv0), Some(bv1)) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            shim_call(ShimHelper::BstrCmpRange, vec![b0, o0, b1, o1, count])
                        }
                        (Some(bv0), None) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let p1 = self.expr_of(args[1])?;
                            shim_call(ShimHelper::BstrCmpPtr, vec![b0, o0, p1, count])
                        }
                        (None, Some(bv1)) => {
                            let p0 = self.expr_of(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            shim_call(ShimHelper::PtrCmpBstr, vec![p0, b1, o1, count])
                        }
                        (None, None) => unreachable!(),
                    },
                ))
            }
            "raw_eq"
                if args.len() == 2
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some()) =>
            {
                let arr_len = types
                    .first()
                    .and_then(|t| self.flat_array_shape(*t))
                    .map(|(_, length)| length);
                let Some(len) = arr_len else {
                    return Ok(None);
                };
                let n = jsast::num(len as f64);
                Ok(Some(
                    match (self.byte_view(args[0]), self.byte_view(args[1])) {
                        (Some(bv0), Some(bv1)) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            jsast::binary(
                                BinOp::StrictEq,
                                shim_call(ShimHelper::BstrCmpRange, vec![b0, o0, b1, o1, n]),
                                jsast::num(0),
                            )
                        }
                        (Some(bv0), None) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let arr = self.expr_of(args[1])?;
                            shim_call(ShimHelper::BstrEqArr, vec![b0, o0, arr, n])
                        }
                        (None, Some(bv1)) => {
                            let arr = self.expr_of(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            shim_call(ShimHelper::BstrEqArr, vec![b1, o1, arr, n])
                        }
                        (None, None) => unreachable!(),
                    },
                ))
            }
            "transmute" | "transmute_unchecked"
                if args.len() == 1
                    && self.byte_view(args[0]).is_some()
                    && self.ty_of(result).ok().is_some_and(|ty| {
                        super::super::byte_view_analysis::is_immutable_str_ref_pub(self.table, ty)
                    }) =>
            {
                Ok(Some(self.byte_view_to_str_expr(args[0])?))
            }
            _ => Ok(None),
        }
    }

    fn byte_view_const_expr(
        tree: &mires_object::jir::semantic::ConstTree,
        mode: super::super::ByteViewMode,
    ) -> Option<Expr> {
        let s = super::super::byte_view_analysis::const_u8_slice_str(tree)?;
        let len = s.chars().count();
        Some(match mode {
            super::super::ByteViewMode::FullSlice => jsast::string(s),
            super::super::ByteViewMode::VarSlice => {
                mires_jsast::ptr::fat_slice(jsast::string(s), jsast::num(0), jsast::num(len as f64))
            }
            super::super::ByteViewMode::ThinPtr => jsast::num(0),
        })
    }

    fn byte_view_producer_expr(
        &mut self,
        op: &Op,
        res_bv: super::super::ByteView,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        let expr = match &op.kind {
            OpKind::Const(tree) => {
                let Some(expr) = Self::byte_view_const_expr(tree, res_bv.mode()) else {
                    return self.byte_view_adt_or_field_expr(op, res_bv, result);
                };
                expr
            }
            OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::PointerCoercion,
                v: src,
                ..
            } => {
                if let Some(const_expr) = self
                    .byte_view(*src)
                    .is_none()
                    .then(|| self.def_of(*src))
                    .flatten()
                    .and_then(|def| match &def.kind {
                        OpKind::Const(tree) => Self::byte_view_const_expr(tree, res_bv.mode()),
                        _ => None,
                    })
                {
                    return Ok(Some(const_expr));
                }
                self.byte_view_cast_or_alias(*src, res_bv, result)?
            }
            OpKind::Cast { v, .. } | OpKind::Copy(v) | OpKind::Move(v) => {
                self.byte_view_cast_or_alias(*v, res_bv, result)?
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    self.interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) && !args.is_empty() =>
            {
                self.byte_view_cast_or_alias(args[0], res_bv, result)?
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            } => return self.byte_view_index_or_subslice_expr(*v, path, res_bv, result),
            OpKind::SliceView { ptr, len } => {
                self.byte_view_slice_view_expr(*ptr, *len, res_bv, result)?
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => {
                let off = self.byte_view_off_expr(*l)?;
                self.unsigned_add_val(off, *r)?
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    self.interns.str(*name),
                    Some("offset" | "arith_offset" | "slice_get_unchecked")
                ) && args.len() >= 2 =>
            {
                let off = self.byte_view_off_expr(args[0])?;
                self.unsigned_add_val(off, args[1])?
            }
            _ => return self.byte_view_adt_or_field_expr(op, res_bv, result),
        };
        Ok(Some(expr))
    }

    fn byte_view_index_or_subslice_expr(
        &mut self,
        v: ValueId,
        path: &[mires_jir_ssa::repr::Proj],
        res_bv: super::super::ByteView,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        use mires_jir_ssa::repr::Proj;
        let expr = match path {
            [Proj::Deref] => self.byte_view_cast_or_alias(v, res_bv, result)?,
            [Proj::Deref, Proj::Index(idx)] => {
                let base_off = self.byte_view_off_expr(v)?;
                self.unsigned_add_val(base_off, *idx)?
            }
            [Proj::Deref, Proj::ConstantIndex {
                offset, from_end, ..
            }] => {
                let base_off = self.byte_view_off_expr(v)?;
                let idx = if *from_end {
                    if let Some(arr_len) = self.ty_of(v).ok().and_then(|ty| {
                        super::super::byte_view_analysis::is_immutable_byte_array_ptr(
                            self.table, ty,
                        )
                    }) {
                        jsast::num(arr_len.saturating_sub(*offset) as f64)
                    } else {
                        Self::unsigned_sub(self.byte_view_len_expr(v)?, jsast::num(*offset as f64))
                    }
                } else {
                    jsast::num(*offset as f64)
                };
                if matches!(base_off, Expr::Num(n) if n == 0.0) {
                    idx
                } else {
                    Self::unsigned_add(base_off, idx)
                }
            }
            [Proj::Deref, Proj::Subslice { from, to, from_end }] => {
                let base = if let Some(sbv) = self.byte_view(v) {
                    self.byte_view_base_expr(sbv, v)?
                } else {
                    self.byte_view_base_expr(res_bv, result)?
                };
                let base_off = self.byte_view_off_expr(v)?;
                let new_off = if *from == 0 {
                    base_off
                } else if matches!(base_off, Expr::Num(n) if n == 0.0) {
                    jsast::num(*from as f64)
                } else {
                    Self::unsigned_add(base_off, jsast::num(*from as f64))
                };
                let new_len = if *from_end {
                    let base_len = self.byte_view_len_expr(v)?;
                    let trimmed = from.saturating_add(*to);
                    if trimmed == 0 {
                        base_len
                    } else {
                        Self::unsigned_sub(base_len, jsast::num(trimmed as f64))
                    }
                } else {
                    jsast::num(to.saturating_sub(*from) as f64)
                };
                mires_jsast::ptr::fat_slice(base, new_off, new_len)
            }
            _ => return Ok(None),
        };
        Ok(Some(expr))
    }

    fn byte_view_slice_view_expr(
        &mut self,
        ptr: ValueId,
        len: ValueId,
        res_bv: super::super::ByteView,
        result: ValueId,
    ) -> Res<Expr> {
        let base = if let Some(pbv) = self.byte_view(ptr) {
            self.byte_view_base_expr(pbv, ptr)?
        } else {
            self.byte_view_base_expr(res_bv, result)?
        };
        if matches!(res_bv, super::super::ByteView::FullSlice { .. }) {
            Ok(base)
        } else {
            let off = self.byte_view_off_expr(ptr)?;
            let len_expr = self.expr_of(len)?;
            Ok(mires_jsast::ptr::fat_slice(base, off, len_expr))
        }
    }

    fn byte_view_adt_or_field_expr(
        &mut self,
        op: &Op,
        res_bv: super::super::ByteView,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        let expr = match &op.kind {
            OpKind::Const(mires_object::jir::semantic::ConstTree::Variant { variant, .. })
                if self.ty_of(result).ok().is_some_and(|ty| {
                    super::super::byte_view_analysis::direct_null_niche_byte_payload(self.table, ty)
                        .is_some_and(|(none_v, _, _, _, _)| variant.as_u32() == none_v)
                }) =>
            {
                jsast::null()
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
                ..
            } => {
                if let Some((none_v, some_v, fidx, _, _)) =
                    super::super::byte_view_analysis::direct_null_niche_byte_payload(
                        self.table, *ty,
                    )
                {
                    if *variant == none_v {
                        jsast::null()
                    } else if *variant == some_v {
                        let Some(&src) = fields.get(fidx as usize) else {
                            return Ok(None);
                        };
                        self.byte_view_cast_or_alias(src, res_bv, result)?
                    } else {
                        return Ok(None);
                    }
                } else if fields.len() == 2
                    && matches!(
                        self.table.get(*ty).map(|d| &d.kind),
                        Some(TypeKind::RawPointer { .. })
                    )
                {
                    self.byte_view_slice_view_expr(fields[0], fields[1], res_bv, result)?
                } else if let Some((d, inner)) = self
                    .table
                    .get(*ty)
                    .and_then(|d| d.js.transparent.map(|inner| (d, inner)))
                {
                    let is_union = matches!(
                        d.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }
                    );
                    if is_union && active_field.is_some_and(|a| a != inner.field.as_u32()) {
                        return Ok(None);
                    }
                    let idx = if is_union { 0 } else { inner.field.as_usize() };
                    let Some(&src) = fields.get(idx) else {
                        return Ok(None);
                    };
                    self.byte_view_cast_or_alias(src, res_bv, result)?
                } else {
                    return Ok(None);
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if self.ty_of(*base).ok().is_some_and(|bty| {
                super::super::byte_view_analysis::direct_null_niche_byte_payload(self.table, bty)
                    .is_some_and(|(_, some_v, fidx, _, _)| {
                        *variant == Some(some_v) && *field == fidx
                    })
            }) =>
            {
                self.byte_view_cast_or_alias(*base, res_bv, result)?
            }
            OpKind::Field { base, field, .. }
                if self
                    .ty_of(*base)
                    .ok()
                    .and_then(|bty| self.table.get(bty))
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|inner| inner.field.as_u32() == *field) =>
            {
                self.byte_view_cast_or_alias(*base, res_bv, result)?
            }
            _ => return Ok(None),
        };
        Ok(Some(expr))
    }

    fn byte_view_cast_or_alias(
        &mut self,
        src: ValueId,
        res_bv: super::super::ByteView,
        result: ValueId,
    ) -> Res<Expr> {
        match res_bv {
            super::super::ByteView::FullSlice { .. } => self.expr_of(src),
            super::super::ByteView::VarSlice { base } => {
                if self
                    .byte_view(src)
                    .is_some_and(|sbv| matches!(sbv, super::super::ByteView::VarSlice { .. }))
                {
                    self.expr_of(src)
                } else if let Some(sbv) = self.byte_view(src) {
                    let base = self.byte_view_base_expr(sbv, src)?;
                    let len = self.byte_view_len_expr(src)?;
                    Ok(mires_jsast::ptr::fat_slice(base, jsast::num(0), len))
                } else {
                    let base = if base.is_some_and(|b| b.value != result) {
                        self.byte_view_base_expr(res_bv, result)?
                    } else {
                        self.expr_of(src)?
                    };
                    if matches!(base, Expr::Ident(_) | Expr::Str(_)) {
                        let len = jsast::member(base.clone(), "length");
                        Ok(mires_jsast::ptr::fat_slice(base, jsast::num(0), len))
                    } else {
                        let tmp = self.alloc_temp();
                        let assign = jsast::assign(jsast::AssignTarget::ident(tmp.clone()), base);
                        let id = jsast::id(tmp);
                        let slice = mires_jsast::ptr::fat_slice(
                            id.clone(),
                            jsast::num(0),
                            jsast::member(id, "length"),
                        );
                        Ok(jsast::seq(vec![assign, slice]))
                    }
                }
            }
            super::super::ByteView::ThinPtr { .. } => self.byte_view_off_expr(src),
        }
    }
}
