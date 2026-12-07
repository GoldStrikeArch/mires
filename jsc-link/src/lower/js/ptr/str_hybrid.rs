//! Hybrid/fat/native `str` pointer views, length folding, and `str` pointer casts.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jsast::jsast::{self, Expr};
use mires_jsast::ptr::{self, LEN};
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::types::{TypeId, TypeKind};

use super::super::value::{self, size_of};
use super::super::{decline, match_shim_member, shim_call, JsCx, Res};
use super::carriers::StrPtrRepr;
use super::cast::CAST_DEPTH;
use super::{peel_seq, sequenced_vec, FatSliceExpr, RawPtrExpr, SlotExpr, WindowSlotExpr};

impl<'a> JsCx<'a> {
    /// Converts a raw pointer with pointee `from_pointee` into a byte-element pointer for `str`
    /// reconstruction (`build_fat` on `TypeKind::Str`), without needing a standalone `u8`
    /// [`TypeId`] in the type table.
    pub(super) fn cast_to_byte_ptr(
        &mut self,
        from_pointee: TypeId,
        value: Expr,
        depth: u32,
    ) -> Res<Expr> {
        let table = self.table;
        if depth >= CAST_DEPTH {
            return Err(decline(
                OpClass::Cast,
                format!(
                    "a pointer cast from pointee {:032x} to `u8` exceeded cast depth",
                    from_pointee.0
                ),
            ));
        }
        let from = table.peeled(from_pointee);
        if table.byte_element(from) {
            return Ok(value);
        }
        if table.is_zst(from) {
            return Ok(RawPtrExpr::from_expr(value).thin(1, false).into_expr());
        }
        match value::kind(table, from) {
            Some(TypeKind::Str) => {
                if self.is_fat_str() {
                    Ok(FatSliceExpr::from_expr(value)
                        .into_data_slot(self)
                        .into_expr())
                } else {
                    Ok(self.str_to_byte_ptr(value))
                }
            }
            Some(TypeKind::Slice(element)) => self.cast_to_byte_ptr(*element, value, depth + 1),
            Some(TypeKind::Array { element, length }) => {
                let unwindowed = WindowSlotExpr::from_expr(value)
                    .unwindow(*length)
                    .into_expr();
                self.cast_to_byte_ptr(*element, unwindowed, depth + 1)
            }
            _ => {
                if let Some((field_ty, key)) = self.sole_field(from) {
                    let projected = self.project_field(value, key);
                    return self.cast_to_byte_ptr(field_ty, projected, depth + 1);
                }
                if let Some(size) = size_of(table, from) {
                    if size > 1 {
                        return Ok(SlotExpr::from_expr(value)
                            .scale(size, None, None)
                            .into_expr());
                    }
                }
                Ok(value)
            }
        }
    }

    /// `s.as_bytes()` (`ptr.rs::str_to_bytes`).
    ///
    /// When folding `__rt.bytes_str(buf, off, len)` straight back into a byte slice, wrap it in
    /// `__rt.byte_slice_ref(...)` so a fresh 1-byte heap allocation (`Box::<str>::from`) commits
    /// `block.fresh = false` before any downstream `__rt.unscale_scalar` (e.g. `is_ascii::runtime`).
    pub fn str_to_bytes(&self, string: Expr) -> Expr {
        self.str_to_bytes_slice(string).into_expr()
    }

    fn str_to_bytes_slice(&self, string: Expr) -> FatSliceExpr {
        let (pre, tail) = peel_seq(string);
        match bytes_str_args(tail) {
            Ok((buf, off, len)) => {
                let slice = FatSliceExpr::new(buf, off, len);
                let slice = if self.needs_byte_slice_ref() {
                    slice.byte_slice_ref(false)
                } else {
                    slice
                };
                FatSliceExpr::from_expr(sequenced_vec(pre, slice.into_expr()))
            }
            Err(tail) => FatSliceExpr::from_expr(shim_call(
                ShimHelper::StrBytes,
                vec![sequenced_vec(pre, tail)],
            )),
        }
    }

    /// `s.as_ptr()` (`ptr.rs::str_to_byte_ptr`).
    pub fn str_to_byte_ptr(&mut self, string: Expr) -> Expr {
        self.str_to_bytes_slice(string)
            .into_data_slot(self)
            .into_expr()
    }

    /// Fresh unmemoized byte view (`ptr.rs::str_to_bytes_mut`) for casting an immutable `&str` /
    /// `*const str` into a mutable byte or `str` pointer, so any write through the detached copy
    /// cannot surface in the memoized view of an equal string.
    pub fn str_to_bytes_mut(&self, string: Expr) -> Expr {
        self.str_to_bytes_mut_slice(string).into_expr()
    }

    fn str_to_bytes_mut_slice(&self, string: Expr) -> FatSliceExpr {
        FatSliceExpr::from_expr(shim_call(ShimHelper::StrBytesMut, vec![string]))
    }

    /// `str::from_utf8_unchecked(v)` (`ptr.rs::bytes_to_str`).
    pub fn bytes_to_str(&mut self, bytes: Expr) -> Expr {
        FatSliceExpr::from_expr(bytes).into_str(self)
    }

    /// `__rt.str_len(s)` (`ptr.rs::str_len`).
    pub fn str_len(&self, string: Expr) -> Expr {
        let (mut pre, tail) = peel_seq(string);
        match tail {
            Expr::Str(s) => sequenced_vec(
                pre,
                jsast::num(crate::lower::bstr::literal_len_for(&s, self.bstr_enabled()) as f64),
            ),
            other => match bytes_str_args(other) {
                Ok((buf, off, len)) => {
                    if !jsast::is_droppable(&buf) {
                        pre.push(buf);
                    }
                    if !jsast::is_droppable(&off) {
                        pre.push(off);
                    }
                    sequenced_vec(pre, len)
                }
                Err(tail) => shim_call(ShimHelper::StrLen, vec![sequenced_vec(pre, tail)]),
            },
        }
    }

    /// The length of a fat slice (`ptr.rs::slice_len`): `slice.len`, except over a `&str`'s byte
    /// view, where `__rt.str_bytes(s).len` is `__rt.str_len(s)`. `str::len` is
    /// `self.as_bytes().len()`, and a length needs no bytes.
    pub fn slice_len(&self, slice: Expr) -> Expr {
        let (pre, tail) = peel_seq(slice);
        if !self.byte_views.raw_byte_derefs() {
            if let Expr::Call(ref callee, ref args) = tail {
                if matches!(
                    match_shim_member(callee),
                    Some(ShimHelper::Sfp | ShimHelper::SliceFromParts)
                ) {
                    let len = match args.as_slice() {
                        [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(len)]
                            if jsast::is_droppable(ptr) =>
                        {
                            Some(len)
                        }
                        [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(len), jsast::ArgOrElem::Value(extra)]
                            if jsast::is_droppable(ptr) && jsast::is_droppable(extra) =>
                        {
                            Some(len)
                        }
                        _ => None,
                    };
                    if let Some(len) = len {
                        return sequenced_vec(pre, len.clone());
                    }
                }
            }
        }
        match str_bytes_operand(tail) {
            Ok(string) => self.str_len(sequenced_vec(pre, string)),
            Err(Expr::Object(entries)) if jsast::folds_property(&entries, LEN) => {
                sequenced_vec(pre, ptr::slot_len(Expr::Object(entries)))
            }
            Err(tail) => ptr::slot_len(sequenced_vec(pre, tail)),
        }
    }

    /// The `str` arms of the pointer cast matrix over two pointee types (`ptr.rs::cast_str`);
    /// `None` when neither side is a `str`.
    pub fn cast_str(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
    ) -> Option<Res<Expr>> {
        let default_repr = if self.is_fat_str() {
            StrPtrRepr::FatConst
        } else {
            StrPtrRepr::RefConst
        };
        self.cast_str_as(
            from_pointee,
            to_pointee,
            value,
            (default_repr, default_repr),
        )
    }

    /// [`Self::cast_str`], told the representation and mutability of both pointer types:
    /// - `&str` (`RefConst`) is a JavaScript string;
    /// - `&mut str`, `*const str`, `*mut str`, `NonNull<str>`, `Unique<str>`, `Box<str>`
    ///   (`FatConst` / `FatMut`) are live `{ buf, off, len }` UTF-8 byte slices.
    ///
    /// Crossing from an immutable `FatSlice` (`*const str` / `NonNull<str>` / `Box<str>`) to a
    /// mutable target (`*mut str` / `&mut str` / `*mut [u8]` / `&mut [u8]` / `*mut u8`) routes
    /// through `__rt.detach_str_memo`: live heap/stack buffers pass through unchanged, while
    /// memoized views from `__rt.str_bytes`/`__rt.bstr_bytes` detach so writes cannot corrupt the
    /// global memo for unrelated string uses.
    fn cast_str_as(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        value: Expr,
        (from_repr, to_repr): (StrPtrRepr, StrPtrRepr),
    ) -> Option<Res<Expr>> {
        let table = self.table;
        let (from_str, to_str) = (
            value::is_str(table, from_pointee),
            value::is_str(table, to_pointee),
        );
        if !from_str && !to_str {
            return None;
        }
        let detach_if_const_to_mut = |v: FatSliceExpr| {
            if !from_repr.is_mut() && to_repr.is_mut() {
                v.detach_str_memo()
            } else {
                v
            }
        };
        let unsupported = |this: &mut Self| {
            Ok(this.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`: a `str` \
                 is a JavaScript string, whose only byte view is the UTF-8 one `as_bytes` produces",
                this.type_display(from_pointee),
                this.type_display(to_pointee),
            )))
        };
        Some(match (from_str, to_str) {
            (true, true) => Ok(match (from_repr, to_repr) {
                (StrPtrRepr::RefConst, StrPtrRepr::RefConst) => value,
                (StrPtrRepr::FatConst, StrPtrRepr::FatMut) => {
                    FatSliceExpr::from_expr(value).detach_str_memo().into_expr()
                }
                (
                    StrPtrRepr::FatConst | StrPtrRepr::FatMut,
                    StrPtrRepr::FatConst | StrPtrRepr::FatMut,
                ) => value,
                (StrPtrRepr::FatConst | StrPtrRepr::FatMut, StrPtrRepr::RefConst) => {
                    FatSliceExpr::from_expr(value).into_str(self)
                }
                (StrPtrRepr::RefConst, StrPtrRepr::FatMut) => {
                    self.str_to_bytes_mut_slice(value).into_expr()
                }
                (StrPtrRepr::RefConst, StrPtrRepr::FatConst) => {
                    self.str_to_bytes_slice(value).into_expr()
                }
            }),
            (true, false) if from_repr.is_fat() => match value::kind(table, to_pointee) {
                Some(TypeKind::Slice(element)) if value::is_u8(table, *element) => {
                    Ok(detach_if_const_to_mut(FatSliceExpr::from_expr(value)).into_expr())
                }
                _ if value::is_u8(table, to_pointee) || table.is_zst(to_pointee) => {
                    Ok(detach_if_const_to_mut(FatSliceExpr::from_expr(value))
                        .into_data_slot(self)
                        .into_expr())
                }
                _ => unsupported(self),
            },
            (true, false) => match value::kind(table, to_pointee) {
                Some(TypeKind::Slice(element)) if value::is_u8(table, *element) => {
                    Ok(if to_repr.is_mut() {
                        self.str_to_bytes_mut_slice(value).into_expr()
                    } else {
                        self.str_to_bytes_slice(value).into_expr()
                    })
                }
                _ if value::is_u8(table, to_pointee) => Ok(if to_repr.is_mut() {
                    self.str_to_bytes_mut_slice(value)
                        .into_data_slot(self)
                        .into_expr()
                } else {
                    self.str_to_byte_ptr(value)
                }),
                _ => unsupported(self),
            },
            (false, true) => match value::kind(table, from_pointee) {
                Some(TypeKind::Slice(element)) if table.byte_element(*element) => {
                    let slice = FatSliceExpr::from_expr(value);
                    Ok(if to_repr.is_fat() {
                        detach_if_const_to_mut(slice).into_expr()
                    } else {
                        slice.into_str(self)
                    })
                }
                _ => unsupported(self),
            },
            (false, false) => Ok(value),
        })
    }

    /// [`Self::cast_str`] over two **pointer** types (`ptr.rs::cast_str_ptr`), plus lazy
    /// live-address provenance recovery for integer -> sized raw pointer casts.
    pub fn cast_str_ptr(
        &mut self,
        from_ty: TypeId,
        to_ty: TypeId,
        value: Expr,
    ) -> Option<Res<Expr>> {
        if self
            .table
            .int_info(self.table.peeled(from_ty))
            .is_some_and(|(signed, bits)| !signed && bits == 32)
            && value::is_raw(self.table, to_ty)
        {
            if let Some(to_pointee) = value::pointee_of(self.table, to_ty) {
                if let Some(size) = size_of(self.table, self.table.peeled(to_pointee)) {
                    if size > 0 && !matches!(value, Expr::Num(n) if (0.0..4096.0).contains(&n)) {
                        return Some(Ok(shim_call(
                            ShimHelper::ResolveAddr,
                            vec![value, jsast::num(size as f64)],
                        )));
                    }
                }
            }
        }
        let from_pointee = value::pointee_of(self.table, from_ty)?;
        let to_pointee = value::pointee_of(self.table, to_ty)?;
        let from_repr = StrPtrRepr::from_ptr_ty(self.table, from_ty, self.is_fat_str());
        let to_repr = StrPtrRepr::from_ptr_ty(self.table, to_ty, self.is_fat_str());
        self.cast_str_as(from_pointee, to_pointee, value, (from_repr, to_repr))
    }
}

/// If `expr` is `__rt.bytes_str(b, o, l)`, returns `Ok((b, o, l))`.
pub(in super::super) fn bytes_str_args(expr: Expr) -> Result<(Expr, Expr, Expr), Expr> {
    match expr {
        Expr::Call(callee, mut args)
            if matches!(
                args.as_slice(),
                [
                    jsast::ArgOrElem::Value(_),
                    jsast::ArgOrElem::Value(_),
                    jsast::ArgOrElem::Value(_)
                ]
            ) && match_shim_member(&callee) == Some(ShimHelper::BytesStr) =>
        {
            let len = args
                .pop()
                .and_then(jsast::ArgOrElem::into_value)
                .expect("3 value args");
            let off = args
                .pop()
                .and_then(jsast::ArgOrElem::into_value)
                .expect("3 value args");
            let buf = args
                .pop()
                .and_then(jsast::ArgOrElem::into_value)
                .expect("3 value args");
            Ok((buf, off, len))
        }
        other => Err(other),
    }
}

/// The string a `__rt.str_bytes(s)` call encodes, or the expression back when it is anything else
/// (`ptr.rs::str_bytes_operand`). `str_bytes` has no effect a program can observe, so a consumer
/// that needs only what the string itself answers may drop the call.
fn str_bytes_operand(expr: Expr) -> Result<Expr, Expr> {
    match expr {
        Expr::Call(callee, mut args)
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                && match_shim_member(&callee) == Some(ShimHelper::StrBytes) =>
        {
            Ok(args
                .pop()
                .and_then(jsast::ArgOrElem::into_value)
                .expect("one value argument"))
        }
        other => Err(other),
    }
}
