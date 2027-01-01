//! Zero-cost typed JS pointer representation carriers (House Pattern #5).

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr::{self, BUF, LEN, OFF};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::super::value;
use super::super::{match_shim_member, shim_call, JsCx};
use super::{
    peel_seq, sequenced, sequenced_vec, slot_element_read, slot_element_target_parts,
    slot_element_unwrapped,
};

// ---------------------------------------------------------------------------------------------
// Zero-cost typed pointer-representation carriers (LW1 Step 3)
// ---------------------------------------------------------------------------------------------

/// Unscaled `{ $b, $o }` slot expression whose `$o` is measured in element units and which may be
/// dereferenced directly into `$b[$o]`.
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(in super::super) struct SlotExpr(Expr);

/// Unpacked `{ $b: buf, $o: off }` slot expression pair.
///
/// Replaces raw `(Expr, Expr)` tuples when unpacking, unwrapping, or guarding `{ $b, $o }` slot
/// pointers so buffer and offset expressions cannot be accidentally transposed.
#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct SlotParts {
    pub buf: Expr,
    pub off: Expr,
}

impl SlotParts {
    #[inline]
    #[must_use]
    pub(in super::super) fn new(buf: Expr, off: Expr) -> Self {
        Self { buf, off }
    }
}

/// Byte-scaled `{ $b, $o, $s }` slot (or scalar byte-view proxy) whose `$o` is measured in bytes
/// against element size `$s`.
///
/// Intentionally exposes **no** direct dereference (`read` / `element`) method: callers must
/// explicitly unscale into a [`SlotExpr`] via [`Self::unscale`], [`Self::unscale_scalar`],
/// [`Self::unscale_uninit`], or [`Self::unscale_pod_scalar`] (or route through a byte-aware
/// helper) before dereferencing.
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(in super::super) struct ScaledSlotExpr(Expr);

/// Windowed `{ $b, $o, $w }` slot naming `width` contiguous elements starting at `$b[$o]`
/// (`*const/mut [E; N]`).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(in super::super) struct WindowSlotExpr(Expr);

/// Fat slice pointer `{ $b, $o, $l }` (including fat `str` UTF-8 byte slices).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(in super::super) struct FatSliceExpr(Expr);

/// General raw pointer `*const T` / `*mut T` (unscaled slot, scaled byte view, window, fat
/// pointer, or numeric/dangling address).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(in super::super) struct RawPtrExpr(Expr);

/// Safe Rust reference `&T` / `&mut T` (bare JS object for indirect aggregates, slot for direct
/// scalars, JS string or fat slice for `&str`).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(in super::super) struct RefExpr(Expr);

#[expect(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl SlotExpr {
    /// Builds `{ $b: buf, $o: off }`.
    pub(in super::super) fn new(buf: Expr, off: Expr) -> Self {
        Self(ptr::slot(buf, off))
    }

    /// Builds `{ $b: buf, $o: off, $f: 1 }` for an owned indirect aggregate field.
    pub(in super::super) fn owned_field(buf: Expr, off: Expr) -> Self {
        Self(ptr::owned_field_slot(buf, off))
    }

    /// Wraps an expression already known to carry an unscaled slot representation.
    pub(in super::super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(in super::super) fn buf(&self) -> Expr {
        ptr::slot_buf(self.0.clone())
    }

    pub(in super::super) fn off(&self) -> Expr {
        ptr::slot_off(self.0.clone())
    }

    pub(in super::super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(in super::super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(in super::super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Reads the element at this slot (`$b[$o]`), folding ephemeral `__rt.box(x)` directly to `x`.
    pub(in super::super) fn read(self, cx: &mut JsCx<'_>) -> Expr {
        slot_element_read(cx, self.0)
    }

    /// Produces the lvalue `$b[$o]` for this slot, collapsing zero-guards and slot literals.
    pub(in super::super) fn element(self, cx: &mut JsCx<'_>) -> Expr {
        slot_element_unwrapped(cx, self.0)
    }

    /// Produces `(setup_stmts, target)` for writing to `$b[$o]`, collapsing zero-guards and slot
    /// literals while guaranteeing a syntactically legal [`jsast::AssignTarget`].
    pub(in super::super) fn element_target(
        self,
        cx: &mut JsCx<'_>,
    ) -> (Vec<Stmt>, jsast::AssignTarget) {
        let (prefix, target) = slot_element_target_parts(cx, self.0);
        let stmts = prefix.into_iter().map(jsast::expr_stmt).collect();
        (stmts, target)
    }

    /// Steps this plain slot by `count` elements: `{ $b: p.$b, $o: p.$o + count }`.
    pub(in super::super) fn offset_elements(&self, count: Expr) -> Self {
        Self::new(self.buf(), jsast::binary(BinOp::Add, self.off(), count))
    }

    /// Scales this element-unit slot into a byte-unit [`ScaledSlotExpr`] via `__rt.scale`.
    pub(in super::super) fn scale(
        self,
        elem_size: u64,
        clone_arg: Option<Expr>,
        field_map: Option<Expr>,
    ) -> ScaledSlotExpr {
        let mut args = vec![self.0, jsast::num(elem_size as f64)];
        if let Some(fm) = field_map {
            args.push(clone_arg.unwrap_or_else(jsast::undefined));
            args.push(fm);
        } else if let Some(clone) = clone_arg {
            args.push(clone);
        }
        ScaledSlotExpr(shim_call(ShimHelper::Scale, args))
    }

    /// Scales this wide scalar slot into a byte-view [`ScaledSlotExpr`] via `__rt.scale_scalar`.
    pub(in super::super) fn scale_scalar(
        self,
        elem_size: u64,
        kind: Expr,
        signed: bool,
    ) -> ScaledSlotExpr {
        let mut args = vec![self.0, jsast::num(elem_size as f64), kind];
        if signed {
            args.push(Expr::Bool(true));
        }
        ScaledSlotExpr(shim_call(ShimHelper::ScaleScalar, args))
    }

    /// Wraps this slot into a `width`-element [`WindowSlotExpr`] (`{ $b, $o, $w }`).
    pub(in super::super) fn into_window(self, cx: &mut JsCx<'_>, width: u64) -> WindowSlotExpr {
        let (setup, pointer) = cx.reread(self.0, &[BUF, OFF]);
        let window = WindowSlotExpr::new(
            ptr::slot_buf(pointer.clone()),
            ptr::slot_off(pointer),
            width,
        );
        WindowSlotExpr(sequenced(setup, window.into_expr()))
    }

    /// Wraps this slot into a POD window slot via `__rt.pod_window_slot`.
    pub(in super::super) fn into_pod_window(self, width: Option<u64>) -> WindowSlotExpr {
        let mut args = vec![self.0];
        if let Some(w) = width {
            args.push(jsast::num(w as f64));
        }
        WindowSlotExpr(shim_call(ShimHelper::PodWindowSlot, args))
    }
}

impl ScaledSlotExpr {
    /// Wraps an expression already known to carry a scaled byte-view slot.
    pub(in super::super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(in super::super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(in super::super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(in super::super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Steps this scaled byte slot by `count` bytes while preserving `$s`.
    pub(in super::super) fn offset_bytes(&self, count: Expr) -> Self {
        Self(jsast::object_of(vec![
            (BUF, ptr::slot_buf(self.0.clone())),
            (
                OFF,
                jsast::binary(BinOp::Add, ptr::slot_off(self.0.clone()), count),
            ),
            (ptr::SCALE, ptr::slot_scale(self.0.clone())),
        ]))
    }

    /// Unscales this byte pointer into a dereferenceable [`SlotExpr`] via `__rt.unscale`.
    pub(in super::super) fn unscale(
        self,
        target_size: u64,
        mk: Expr,
        clone_arg: Option<Expr>,
        type_fp: Option<u32>,
    ) -> SlotExpr {
        let mut args = vec![self.0, jsast::num(target_size as f64), mk];
        if let Some(fp) = type_fp {
            args.push(clone_arg.unwrap_or_else(jsast::undefined));
            args.push(jsast::num(f64::from(fp)));
        } else if let Some(clone) = clone_arg {
            args.push(clone);
        }
        SlotExpr(shim_call(ShimHelper::Unscale, args))
    }

    /// Unscales this byte pointer into a scalar [`SlotExpr`] via `__rt.unscale_scalar`.
    pub(in super::super) fn unscale_scalar(
        self,
        target_size: u64,
        mk: Expr,
        kind: Expr,
        type_fp: Option<u32>,
    ) -> SlotExpr {
        let mut args = vec![self.0, jsast::num(target_size as f64), mk, kind];
        if let Some(fp) = type_fp {
            args.push(jsast::num(f64::from(fp)));
        }
        SlotExpr(shim_call(ShimHelper::UnscaleScalar, args))
    }

    /// Unscales an uninitialized byte pointer into a [`SlotExpr`] via `__rt.unscale_uninit`.
    pub(in super::super) fn unscale_uninit(
        self,
        target_size: u64,
        mk: Expr,
        clone_arg: Option<Expr>,
    ) -> SlotExpr {
        let mut args = vec![self.0, jsast::num(target_size as f64), mk];
        if let Some(clone) = clone_arg {
            args.push(clone);
        }
        SlotExpr(shim_call(ShimHelper::UnscaleUninit, args))
    }

    /// Unscales a byte pointer into a POD-wrapped scalar [`SlotExpr`] via `__rt.unscale_pod_scalar`.
    pub(in super::super) fn unscale_pod_scalar(
        self,
        target_size: u64,
        count: u64,
        kind: Expr,
        dag: Expr,
        type_fp: Option<u32>,
    ) -> SlotExpr {
        let mut args = vec![
            self.0,
            jsast::num(target_size as f64),
            jsast::num(count as f64),
            kind,
            dag,
        ];
        if let Some(fp) = type_fp {
            args.push(jsast::num(f64::from(fp)));
        }
        SlotExpr(shim_call(ShimHelper::UnscalePodScalar, args))
    }
}

#[expect(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl WindowSlotExpr {
    /// Builds `{ $b: buf, $o: off, $w: width }`.
    pub(in super::super) fn new(buf: Expr, off: Expr, width: u64) -> Self {
        Self(ptr::window_slot(buf, off, width))
    }

    /// Wraps an expression already known to carry an array pointer / window slot.
    pub(in super::super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(in super::super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(in super::super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(in super::super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Steps this window slot by `count` array windows (`$o + count * $w`) while preserving `$w`.
    pub(in super::super) fn offset_windows(&self, count: Expr) -> Self {
        let step = jsast::binary(BinOp::Mul, count, ptr::slot_window(self.0.clone()));
        let off = jsast::binary(BinOp::Add, ptr::slot_off(self.0.clone()), step);
        Self(jsast::object_of(vec![
            (BUF, ptr::slot_buf(self.0.clone())),
            (OFF, off),
            (ptr::WINDOW, ptr::slot_window(self.0.clone())),
        ]))
    }

    /// Unwindows this `[E; length]` array pointer down to an element [`SlotExpr`].
    pub(in super::super) fn unwindow(self, length: u64) -> SlotExpr {
        JsCx::lower_unwindow(self, length)
    }

    /// Emits `__rt.read_array(self, length)`.
    pub(in super::super) fn read_array(self, length: u64) -> Expr {
        shim_call(
            ShimHelper::ReadArray,
            vec![self.0, jsast::num(length as f64)],
        )
    }

    /// Emits `__rt.write_array(self, value[, true[, true]])`.
    pub(in super::super) fn write_array(
        self,
        value: Expr,
        indirect: bool,
        direct_plain: bool,
    ) -> Expr {
        let mut args = vec![self.0, value];
        if indirect {
            args.push(Expr::Bool(true));
            if direct_plain {
                args.push(Expr::Bool(true));
            }
        }
        shim_call(ShimHelper::WriteArray, args)
    }
}

#[expect(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl FatSliceExpr {
    /// Builds `{ $b: buf, $o: off, $l: len }`.
    pub(in super::super) fn new(buf: Expr, off: Expr, len: Expr) -> Self {
        Self(ptr::fat_slice(buf, off, len))
    }

    /// Builds a fat slice via `__rt.sfp` or `__rt.slice_from_parts`.
    pub(in super::super) fn from_parts(
        data: RawPtrExpr,
        len: Expr,
        byte_tag: Option<f64>,
        use_sfp: bool,
    ) -> Self {
        if use_sfp {
            Self(shim_call(ShimHelper::Sfp, vec![data.into_expr(), len]))
        } else {
            let mut args = vec![data.into_expr(), len];
            if let Some(tag) = byte_tag {
                args.push(jsast::num(tag));
            }
            Self(shim_call(ShimHelper::SliceFromParts, args))
        }
    }

    /// Wraps an expression already known to carry a fat slice `{ $b, $o, $l }`.
    pub(in super::super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(in super::super) fn buf(&self) -> Expr {
        ptr::slot_buf(self.0.clone())
    }

    pub(in super::super) fn off(&self) -> Expr {
        ptr::slot_off(self.0.clone())
    }

    pub(in super::super) fn len(&self) -> Expr {
        ptr::slot_len(self.0.clone())
    }

    pub(in super::super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(in super::super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(in super::super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Extracts `{ $b, $o }` from this fat slice without re-evaluating non-duplicable inputs.
    pub(in super::super) fn into_data_slot(self, cx: &mut JsCx<'_>) -> SlotExpr {
        let (pre, tail) = peel_seq(self.0);
        if let Expr::Call(ref callee, ref args) = tail {
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(Expr::Str(_))])
                && match_shim_member(callee) == Some(ShimHelper::BstrBytesConst)
            {
                let slot = SlotExpr::new(ptr::slot_buf(tail), jsast::num(0)).into_expr();
                return SlotExpr(sequenced_vec(pre, slot));
            }
        }
        let (setup, sb) = cx.reread(sequenced_vec(pre, tail), &[BUF, OFF]);
        SlotExpr(sequenced(
            setup,
            SlotExpr::new(ptr::slot_buf(sb.clone()), ptr::slot_off(sb)).into_expr(),
        ))
    }

    /// Converts this UTF-8 byte slice into a ByteStr via `__rt.bstr_of`.
    pub(in super::super) fn into_str(self, cx: &mut JsCx<'_>) -> Expr {
        let (setup, bytes) = cx.reread(self.0, &[BUF, OFF, LEN]);
        let decoded = shim_call(
            ShimHelper::BstrOf,
            vec![
                ptr::slot_buf(bytes.clone()),
                ptr::slot_off(bytes.clone()),
                ptr::slot_len(bytes),
            ],
        );
        sequenced(setup, decoded)
    }

    /// Detaches any memoized `str_bytes`/`bstr_bytes` view before mutable aliasing.
    pub(in super::super) fn detach_str_memo(self) -> Self {
        Self(shim_call(ShimHelper::DetachStrMemo, vec![self.0]))
    }

    /// Marks this byte slice as a live safe reference via `__rt.byte_slice_ref`.
    pub(in super::super) fn byte_slice_ref(self, signed: bool) -> Self {
        let mut args = vec![self.0];
        if signed {
            args.push(Expr::Bool(true));
        }
        Self(shim_call(ShimHelper::ByteSliceRef, args))
    }

    /// Compares two fat slice pointers for equality via `__rt.slice_ptr_eq`.
    pub(in super::super) fn eq(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::SlicePtrEq, vec![self.0, rhs.0])
    }

    /// Compares two fat slice pointers with `op` via `__rt.slice_ptr_cmp`.
    pub(in super::super) fn cmp(self, op: BinOp, rhs: Self, elem_size: u64) -> Expr {
        jsast::binary(
            op,
            shim_call(
                ShimHelper::SlicePtrCmp,
                vec![self.0, rhs.0, jsast::num(elem_size as f64)],
            ),
            jsast::num(0),
        )
    }
}

#[expect(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl RawPtrExpr {
    pub(in super::super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(in super::super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(in super::super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(in super::super) fn into_slot_unchecked(self) -> SlotExpr {
        SlotExpr(self.0)
    }

    pub(in super::super) fn into_scaled_unchecked(self) -> ScaledSlotExpr {
        ScaledSlotExpr(self.0)
    }

    pub(in super::super) fn into_window_unchecked(self) -> WindowSlotExpr {
        WindowSlotExpr(self.0)
    }

    pub(in super::super) fn into_fat_slice_unchecked(self) -> FatSliceExpr {
        FatSliceExpr(self.0)
    }

    pub(in super::super) fn addr(self, stride: u64) -> Expr {
        shim_call(ShimHelper::Addr, vec![self.0, jsast::num(stride as f64)])
    }

    pub(in super::super) fn addr_noexpose(self, stride: u64) -> Expr {
        shim_call(
            ShimHelper::Addr,
            vec![self.0, jsast::num(stride as f64), jsast::num(0.0)],
        )
    }

    pub(in super::super) fn eq(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::PtrEq, vec![self.0, rhs.0])
    }

    /// Inline pointer equality for plain World-1 / proxy-free pointers (such as
    /// `core::task::wake::RawWaker::data` handles: primitives, JS functions, bare objects,
    /// or plain `{ $b, $o[, $bo, $s, $pr] }` slots) without pulling `__rt.ptr_eq` /
    /// `__rt._ptr_eq_slow`.
    pub(in super::super) fn eq_plain_slot_or_ident(self, rhs: Self, cx: &mut JsCx<'_>) -> Expr {
        use mires_jsast::jsast::UnOp;
        use mires_jsast::ptr::PtrProp;

        let reads = &[
            PtrProp::Buf.as_str(),
            PtrProp::Off.as_str(),
            PtrProp::ByteOff.as_str(),
            PtrProp::Scale.as_str(),
            PtrProp::Provenance.as_str(),
        ];
        let (setup_l, a) = cx.reread(self.0, reads);
        let (setup_r, b) = cx.reread(rhs.0, reads);
        let strict_eq = jsast::binary(BinOp::StrictEq, a.clone(), b.clone());
        let is_non_null_obj = |x: &Expr| {
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, x.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, x.clone()),
                    jsast::string("object"),
                ),
            )
        };
        let prop_eq = |p: PtrProp| {
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(a.clone(), p),
                ptr::prop(b.clone(), p),
            )
        };
        let slot_eq = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, is_non_null_obj(&a), is_non_null_obj(&b)),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictNe,
                        ptr::prop(a.clone(), PtrProp::Buf),
                        jsast::undefined(),
                    ),
                    prop_eq(PtrProp::Buf),
                ),
                jsast::binary(
                    BinOp::And,
                    prop_eq(PtrProp::Off),
                    jsast::binary(
                        BinOp::And,
                        prop_eq(PtrProp::ByteOff),
                        jsast::binary(
                            BinOp::And,
                            prop_eq(PtrProp::Scale),
                            prop_eq(PtrProp::Provenance),
                        ),
                    ),
                ),
            ),
        );
        let cmp = jsast::binary(BinOp::Or, strict_eq, slot_eq);
        let mut seq = Vec::new();
        if let Some(sl) = setup_l {
            seq.push(sl);
        }
        if let Some(sr) = setup_r {
            seq.push(sr);
        }
        sequenced_vec(seq, cmp)
    }

    pub(in super::super) fn cmp(self, op: BinOp, rhs: Self, elem_size: u64) -> Expr {
        jsast::binary(
            op,
            shim_call(
                ShimHelper::PtrCmp,
                vec![self.0, rhs.0, jsast::num(elem_size as f64)],
            ),
            jsast::num(0),
        )
    }

    pub(in super::super) fn fat_eq(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::FatPtrEq, vec![self.0, rhs.0])
    }

    pub(in super::super) fn fat_cmp(self, op: BinOp, rhs: Self) -> Expr {
        jsast::binary(
            op,
            shim_call(ShimHelper::FatPtrCmp, vec![self.0, rhs.0, jsast::num(1.0)]),
            jsast::num(0),
        )
    }

    pub(in super::super) fn offset_wrapping(self, count: Expr, size: u64) -> Self {
        Self(shim_call(
            ShimHelper::Offset,
            vec![self.0, count, jsast::num(size as f64)],
        ))
    }

    pub(in super::super) fn offset_from(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::OffsetFrom, vec![self.0, rhs.0])
    }

    /// Re-keys this raw/erased pointer into a `size`-byte [`SlotExpr`] via `__rt.thin`.
    pub(in super::super) fn thin(self, size: u64, signed_byte: bool) -> SlotExpr {
        let mut args = vec![self.0, jsast::num(size as f64)];
        if signed_byte {
            args.push(Expr::Bool(true));
        }
        SlotExpr(shim_call(ShimHelper::Thin, args))
    }

    /// Re-keys an erased pointer into a 1-element array `[T; 1]` slot via `__rt.thin(p, size, 2)`
    /// so `_thin_slow` preserves the `[T; 1]` array container rather than unwrapping to element 0.
    pub(in super::super) fn thin_arr1(self, size: u64) -> SlotExpr {
        SlotExpr(shim_call(
            ShimHelper::Thin,
            vec![self.0, jsast::num(size as f64), jsast::num(2.0)],
        ))
    }
}

#[expect(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl RefExpr {
    pub(in super::super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(in super::super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(in super::super) fn into_expr(self) -> Expr {
        self.0
    }

    /// Boxes a bare JS object reference into a `{ $b, $o }` [`SlotExpr`] via `__rt.box`.
    pub(in super::super) fn box_into_slot(self) -> SlotExpr {
        SlotExpr(shim_call(ShimHelper::Box, vec![self.0]))
    }

    /// Converts an indirect reference into a raw [`SlotExpr`]: direct index/member storage becomes
    /// `{ $b, $o }`, while bare object values box via `__rt.box`.
    pub(in super::super) fn into_raw_indirect(self) -> SlotExpr {
        let (prefix, tail) = super::peel_seq(self.0);
        match tail {
            Expr::Index(base, key) => {
                SlotExpr(super::sequenced_vec(prefix, ptr::slot(*base, *key)))
            }
            Expr::Member(base, name) => SlotExpr(super::sequenced_vec(
                prefix,
                ptr::slot(*base, jsast::string(name)),
            )),
            reference => RefExpr(super::sequenced_vec(prefix, reference)).box_into_slot(),
        }
    }
}

/// Semantic JS pointer representation form derived once from a pointer [`TypeId`] and
/// lowering context.
///
/// Centralizes pointer-shape classification (`FatSlice`, `FatMeta`, `ThinStr`, `Zst`, `SoaElem`,
/// `Window`, `Slot`, `ThinRef`, `Opaque`) so pointer ops (`ptr_eq`, `ptr_cmp`, fast thin-ptr eq,
/// etc.) dispatch on an exhaustive enum rather than repeating ad-hoc `TypeKind` / `is_fat_str_ptr`
/// / `unsized_tail` checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum PtrForm {
    /// Fat slice pointer `{ $b, $o, $l }` (`&[T]`, `*const/mut [T]`, or fat `str` pointer).
    FatSlice { elem_ty: Option<TypeId> },
    /// Fat trait-object or custom-DST pointer `{ $p, $m }`.
    FatMeta { pointee: TypeId },
    /// Immutable thin `&str` represented as a bare JS string.
    ThinStr,
    /// Zero-sized pointee (no storage; pointer carries identity/address directly).
    Zst { pointee: TypeId },
    /// Structure-of-Arrays element pointer `{ $b: SoaCols, $o }`.
    SoaElem { pointee: TypeId },
    /// Fixed-size array / `PodFlat` window pointer (`{ $b, $o, $w }`).
    Window { pointee: TypeId },
    /// Thin slot pointer `{ $b, $o }` (raw pointers and direct scalar refs).
    Slot { pointee: TypeId },
    /// Thin bare JS object reference (`&T` / `&mut T` to an indirect aggregate).
    ThinRef { pointee: TypeId },
    /// Non-pointer or unknown pointee type.
    Opaque,
}

impl PtrForm {
    /// Classifies `pointer_ty` from the active type table and lowering plans.
    pub(in super::super) fn of(cx: &JsCx<'_>, pointer_ty: TypeId) -> Self {
        let table = cx.table;
        let Some(pointee) = value::pointee_of(table, pointer_ty) else {
            return Self::Opaque;
        };
        let shape = table.peeled(pointee);
        match value::kind(table, shape) {
            Some(TypeKind::Slice(elem)) => Self::FatSlice {
                elem_ty: Some(*elem),
            },
            Some(TypeKind::Str) => {
                if cx.is_fat_str_ptr(pointer_ty) || value::is_mutable_ptr(table, pointer_ty) {
                    Self::FatSlice { elem_ty: None }
                } else {
                    Self::ThinStr
                }
            }
            Some(TypeKind::Dynamic { .. }) => Self::FatMeta { pointee },
            _ if table.unsized_tail(shape).is_some() => Self::FatMeta { pointee },
            _ if cx.soa_layout(pointee).is_some() => Self::SoaElem { pointee },
            _ if table.is_zst(pointee) => Self::Zst { pointee },
            _ if value::is_slot(table, pointer_ty) => {
                if cx.flat_array_shape(shape).is_some() {
                    Self::Window { pointee }
                } else {
                    Self::Slot { pointee }
                }
            }
            _ => Self::ThinRef { pointee },
        }
    }

    /// Returns `true` for fat pointer representations (`FatSlice` or `FatMeta`).
    #[inline]
    pub(in super::super) const fn is_fat(self) -> bool {
        matches!(self, Self::FatSlice { .. } | Self::FatMeta { .. })
    }

    /// Returns the pointee [`TypeId`] when this form names a sized or metadata-bearing pointee.
    #[inline]
    pub(in super::super) const fn pointee(self) -> Option<TypeId> {
        match self {
            Self::FatMeta { pointee }
            | Self::Zst { pointee }
            | Self::SoaElem { pointee }
            | Self::Window { pointee }
            | Self::Slot { pointee }
            | Self::ThinRef { pointee } => Some(pointee),
            Self::FatSlice { .. } | Self::ThinStr | Self::Opaque => None,
        }
    }
}

/// Lowered pointer operand pairing its JS [`Expr`] with its pre-resolved
/// [`crate::analysis::ptr_world::ComponentSummary`].
///
/// Passing `PtrOperand` lets pointer ops query `fn_ptr_world` directly by `ValueId` rather than
/// falling back to `ident_ptr_world` string-spelling lookups or linear scans over `plan.names`.
#[derive(Clone, Debug)]
pub(in super::super) struct PtrOperand {
    expr: Expr,
    summary: crate::analysis::ptr_world::ComponentSummary,
}

impl PtrOperand {
    /// Wraps an already-lowered `expr` with an optional originating `val`.
    pub(in super::super) fn with_val(cx: &JsCx<'_>, expr: Expr, val: Option<ValueId>) -> Self {
        let summary = cx.ptr_summary_of_val_or_expr(val, &expr);
        Self { expr, summary }
    }

    /// Wraps a bare expression when no originating SSA `ValueId` is available.
    pub(in super::super) fn from_expr(cx: &JsCx<'_>, expr: Expr) -> Self {
        Self::with_val(cx, expr, None)
    }

    #[inline]
    pub(in super::super) fn into_expr(self) -> Expr {
        self.expr
    }

    #[inline]
    pub(in super::super) const fn world(&self) -> crate::analysis::ptr_world::PtrWorldKind {
        self.summary.world
    }

    #[inline]
    pub(in super::super) const fn is_world2_linear(&self) -> bool {
        self.summary.world.is_world2_linear()
    }

    #[inline]
    pub(in super::super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr::from_expr(self.expr)
    }

    #[inline]
    pub(in super::super) fn into_fat_slice(self) -> FatSliceExpr {
        FatSliceExpr::from_expr(self.expr)
    }
}

/// Key addressing one storage slot inside a container for [`IndirectDest::Slot`].
#[derive(Clone, Debug, PartialEq)]
pub enum SlotKey {
    /// Computed element/array index (`base[key]`).
    Index(Expr),
    /// Named object property (`base.name`).
    Field(String),
}

/// Semantic destination for writing an indirect JavaScript aggregate via [`JsCx::write_indirect`].
///
/// Replaces AST-spelling dispatch (`Expr::Index` / `Expr::Member` / `_`) with an explicit
/// distinction between container/property slots and bare in-place object references so fused
/// expressions (like `*holder.r = val` or `**rr = val`) never get misclassified as slot puts.
#[derive(Clone, Debug, PartialEq)]
pub enum IndirectDest {
    /// A slot inside a container (`base[index]` or `base.name`).
    Slot { base: Expr, key: SlotKey },
    /// A bare indirect JS object reference (`&mut T`, unwrapped `__rt.box`, or identity-preserving
    /// local cell), overwritten in place without rebinding any parent slot or property.
    InPlace(Expr),
}

impl IndirectDest {
    /// Targets a computed buffer slot (`base[key]`).
    #[inline]
    pub fn slot_index(base: Expr, key: Expr) -> Self {
        Self::Slot {
            base,
            key: SlotKey::Index(key),
        }
    }

    /// Targets a named property slot (`base.name`).
    #[inline]
    pub fn slot_field(base: Expr, name: impl Into<String>) -> Self {
        Self::Slot {
            base,
            key: SlotKey::Field(name.into()),
        }
    }

    /// Targets a bare indirect object reference overwritten in place.
    #[inline]
    pub fn in_place(target: Expr) -> Self {
        Self::InPlace(target)
    }

    /// Converts a dereferenced slot [`jsast::AssignTarget`] into its semantic [`IndirectDest`].
    #[inline]
    pub fn from_slot_target(target: jsast::AssignTarget) -> Self {
        match target {
            jsast::AssignTarget::Index(base, key) => Self::slot_index(*base, *key),
            jsast::AssignTarget::Member { object, prop } => {
                Self::slot_field(*object, prop.into_string())
            }
            jsast::AssignTarget::Ident(name) => Self::InPlace(jsast::id(name)),
        }
    }
}

/// Representation and mutability of one side of a `str`-involving pointer cast.
///
/// Mutable pointers (`&mut T`, `*mut T`) are always fat slices for `str`, so an immutable-style
/// non-fat mutable representation is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StrPtrRepr {
    /// Immutable non-raw reference (`&str` as JS string, or `&[u8]` / `&u8`).
    RefConst,
    /// Immutable raw/fat pointer (`*const str` / `NonNull<str>` / `Box<str>`, or `*const [u8]`).
    FatConst,
    /// Mutable reference or raw pointer (`&mut str` / `*mut str`, or `&mut [u8]` / `*mut [u8]`).
    FatMut,
}

impl StrPtrRepr {
    pub(super) fn from_ptr_ty(table: &TypeTable, ty: TypeId, fat_str: bool) -> Self {
        if value::is_mutable_ptr(table, ty) {
            Self::FatMut
        } else if value::is_raw(table, ty) || (fat_str && value::is_const_str_ptr(table, ty)) {
            Self::FatConst
        } else {
            Self::RefConst
        }
    }

    pub(super) const fn is_fat(self) -> bool {
        matches!(self, Self::FatConst | Self::FatMut)
    }

    pub(super) const fn is_mut(self) -> bool {
        matches!(self, Self::FatMut)
    }
}
