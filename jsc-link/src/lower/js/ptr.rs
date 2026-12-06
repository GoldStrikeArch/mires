//! The pointer ABI over the type table: reading and writing through a pointer, offsets,
//! comparisons, addresses, the pointer cast matrix, and the `str` hybrid (v1 `backend/src/ptr.rs`;
//! the record shape itself is `mires_jsast::ptr`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr::{self, PtrProp, BUF, LEN, META, OFF, PTR};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, UnaryOp,
};
use rcgjs_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, FloatWidth, IntRepr, IntWidth, PointerForm,
    RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use super::ast_util::{is_one_num, is_zero_num};
use super::value::{self, is_slot_pointee, size_of, CLONE_PARAM};
use super::{decline, match_shim_member, shim_call, JsCx, LowerEnv, Res};

// ---------------------------------------------------------------------------------------------
// Zero-cost typed pointer-representation carriers (LW1 Step 3)
// ---------------------------------------------------------------------------------------------

/// Unscaled `{ $b, $o }` slot expression whose `$o` is measured in element units and which may be
/// dereferenced directly into `$b[$o]`.
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(super) struct SlotExpr(Expr);

/// Byte-scaled `{ $b, $o, $s }` slot (or scalar byte-view proxy) whose `$o` is measured in bytes
/// against element size `$s`.
///
/// Intentionally exposes **no** direct dereference (`read` / `element`) method: callers must
/// explicitly unscale into a [`SlotExpr`] via [`Self::unscale`], [`Self::unscale_scalar`],
/// [`Self::unscale_uninit`], or [`Self::unscale_pod_scalar`] (or route through a byte-aware
/// helper) before dereferencing.
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(super) struct ScaledSlotExpr(Expr);

/// Windowed `{ $b, $o, $w }` slot naming `width` contiguous elements starting at `$b[$o]`
/// (`*const/mut [E; N]`).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(super) struct WindowSlotExpr(Expr);

/// Fat slice pointer `{ $b, $o, $l }` (including fat `str` UTF-8 byte slices).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(super) struct FatSliceExpr(Expr);

/// General raw pointer `*const T` / `*mut T` (unscaled slot, scaled byte view, window, fat
/// pointer, or numeric/dangling address).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(super) struct RawPtrExpr(Expr);

/// Safe Rust reference `&T` / `&mut T` (bare JS object for indirect aggregates, slot for direct
/// scalars, JS string or fat slice for `&str`).
#[derive(Clone, Debug, PartialEq)]
#[repr(transparent)]
pub(super) struct RefExpr(Expr);

#[allow(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl SlotExpr {
    /// Builds `{ $b: buf, $o: off }`.
    pub(super) fn new(buf: Expr, off: Expr) -> Self {
        Self(ptr::slot(buf, off))
    }

    /// Builds `{ $b: buf, $o: off, $f: 1 }` for an owned indirect aggregate field.
    pub(super) fn owned_field(buf: Expr, off: Expr) -> Self {
        Self(ptr::owned_field_slot(buf, off))
    }

    /// Wraps an expression already known to carry an unscaled slot representation.
    pub(super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(super) fn buf(&self) -> Expr {
        ptr::slot_buf(self.0.clone())
    }

    pub(super) fn off(&self) -> Expr {
        ptr::slot_off(self.0.clone())
    }

    pub(super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Reads the element at this slot (`$b[$o]`), folding ephemeral `__rt.box(x)` directly to `x`.
    pub(super) fn read(self, cx: &mut JsCx<'_>) -> Expr {
        slot_element_read(cx, self.0)
    }

    /// Produces the lvalue `$b[$o]` for this slot, collapsing zero-guards and slot literals.
    pub(super) fn element(self, cx: &mut JsCx<'_>) -> Expr {
        slot_element_unwrapped(cx, self.0)
    }

    /// Produces `(setup_stmts, target)` for writing to `$b[$o]`, collapsing zero-guards and slot
    /// literals while guaranteeing a syntactically legal [`jsast::AssignTarget`].
    pub(super) fn element_target(self, cx: &mut JsCx<'_>) -> (Vec<Stmt>, jsast::AssignTarget) {
        let (prefix, target) = slot_element_target_parts(cx, self.0);
        let stmts = prefix.into_iter().map(jsast::expr_stmt).collect();
        (stmts, target)
    }

    /// Steps this plain slot by `count` elements: `{ $b: p.$b, $o: p.$o + count }`.
    pub(super) fn offset_elements(&self, count: Expr) -> Self {
        Self::new(self.buf(), jsast::binary(BinOp::Add, self.off(), count))
    }

    /// Scales this element-unit slot into a byte-unit [`ScaledSlotExpr`] via `__rt.scale`.
    pub(super) fn scale(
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
    pub(super) fn scale_scalar(self, elem_size: u64, kind: Expr, signed: bool) -> ScaledSlotExpr {
        let mut args = vec![self.0, jsast::num(elem_size as f64), kind];
        if signed {
            args.push(Expr::Bool(true));
        }
        ScaledSlotExpr(shim_call(ShimHelper::ScaleScalar, args))
    }

    /// Wraps this slot into a `width`-element [`WindowSlotExpr`] (`{ $b, $o, $w }`).
    pub(super) fn into_window(self, cx: &mut JsCx<'_>, width: u64) -> WindowSlotExpr {
        let (setup, pointer) = cx.reread(self.0, &[BUF, OFF]);
        let window = WindowSlotExpr::new(
            ptr::slot_buf(pointer.clone()),
            ptr::slot_off(pointer),
            width,
        );
        WindowSlotExpr(sequenced(setup, window.into_expr()))
    }

    /// Wraps this slot into a POD window slot via `__rt.pod_window_slot`.
    pub(super) fn into_pod_window(self, width: Option<u64>) -> WindowSlotExpr {
        let mut args = vec![self.0];
        if let Some(w) = width {
            args.push(jsast::num(w as f64));
        }
        WindowSlotExpr(shim_call(ShimHelper::PodWindowSlot, args))
    }
}

#[allow(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl ScaledSlotExpr {
    /// Wraps an expression already known to carry a scaled byte-view slot.
    pub(super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Steps this scaled byte slot by `count` bytes while preserving `$s`.
    pub(super) fn offset_bytes(&self, count: Expr) -> Self {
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
    pub(super) fn unscale(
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
    pub(super) fn unscale_scalar(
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
    pub(super) fn unscale_uninit(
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
    pub(super) fn unscale_pod_scalar(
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

#[allow(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl WindowSlotExpr {
    /// Builds `{ $b: buf, $o: off, $w: width }`.
    pub(super) fn new(buf: Expr, off: Expr, width: u64) -> Self {
        Self(ptr::window_slot(buf, off, width))
    }

    /// Wraps an expression already known to carry an array pointer / window slot.
    pub(super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Steps this window slot by `count` array windows (`$o + count * $w`) while preserving `$w`.
    pub(super) fn offset_windows(&self, count: Expr) -> Self {
        let step = jsast::binary(BinOp::Mul, count, ptr::slot_window(self.0.clone()));
        let off = jsast::binary(BinOp::Add, ptr::slot_off(self.0.clone()), step);
        Self(jsast::object_of(vec![
            (BUF, ptr::slot_buf(self.0.clone())),
            (OFF, off),
            (ptr::WINDOW, ptr::slot_window(self.0.clone())),
        ]))
    }

    /// Unwindows this `[E; length]` array pointer down to an element [`SlotExpr`].
    pub(super) fn unwindow(self, length: u64) -> SlotExpr {
        JsCx::lower_unwindow(self, length)
    }

    /// Emits `__rt.read_array(self, length)`.
    pub(super) fn read_array(self, length: u64) -> Expr {
        shim_call(
            ShimHelper::ReadArray,
            vec![self.0, jsast::num(length as f64)],
        )
    }

    /// Emits `__rt.write_array(self, value[, true[, true]])`.
    pub(super) fn write_array(self, value: Expr, indirect: bool, direct_plain: bool) -> Expr {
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

#[allow(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl FatSliceExpr {
    /// Builds `{ $b: buf, $o: off, $l: len }`.
    pub(super) fn new(buf: Expr, off: Expr, len: Expr) -> Self {
        Self(ptr::fat_slice(buf, off, len))
    }

    /// Builds a fat slice via `__rt.sfp` or `__rt.slice_from_parts`.
    pub(super) fn from_parts(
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
    pub(super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(super) fn buf(&self) -> Expr {
        ptr::slot_buf(self.0.clone())
    }

    pub(super) fn off(&self) -> Expr {
        ptr::slot_off(self.0.clone())
    }

    pub(super) fn len(&self) -> Expr {
        ptr::slot_len(self.0.clone())
    }

    pub(super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(super) fn into_raw(self) -> RawPtrExpr {
        RawPtrExpr(self.0)
    }

    /// Extracts `{ $b, $o }` from this fat slice without re-evaluating non-duplicable inputs.
    pub(super) fn into_data_slot(self, cx: &mut JsCx<'_>) -> SlotExpr {
        let (setup, sb) = cx.reread(self.0, &[BUF, OFF]);
        SlotExpr(sequenced(
            setup,
            SlotExpr::new(ptr::slot_buf(sb.clone()), ptr::slot_off(sb)).into_expr(),
        ))
    }

    /// Decodes this UTF-8 byte slice into a JS string via `__rt.bytes_str`.
    pub(super) fn into_str(self, cx: &mut JsCx<'_>) -> Expr {
        let (setup, bytes) = cx.reread(self.0, &[BUF, OFF, LEN]);
        let decoded = shim_call(
            ShimHelper::BytesStr,
            vec![
                ptr::slot_buf(bytes.clone()),
                ptr::slot_off(bytes.clone()),
                ptr::slot_len(bytes),
            ],
        );
        sequenced(setup, decoded)
    }

    /// Detaches any memoized `str_bytes`/`bstr_bytes` view before mutable aliasing.
    pub(super) fn detach_str_memo(self) -> Self {
        Self(shim_call(ShimHelper::DetachStrMemo, vec![self.0]))
    }

    /// Marks this byte slice as a live safe reference via `__rt.byte_slice_ref`.
    pub(super) fn byte_slice_ref(self, signed: bool) -> Self {
        let mut args = vec![self.0];
        if signed {
            args.push(Expr::Bool(true));
        }
        Self(shim_call(ShimHelper::ByteSliceRef, args))
    }

    /// Compares two fat slice pointers for equality via `__rt.slice_ptr_eq`.
    pub(super) fn eq(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::SlicePtrEq, vec![self.0, rhs.0])
    }

    /// Compares two fat slice pointers with `op` via `__rt.slice_ptr_cmp`.
    pub(super) fn cmp(self, op: BinOp, rhs: Self, elem_size: u64) -> Expr {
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

#[allow(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl RawPtrExpr {
    pub(super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(super) fn into_expr(self) -> Expr {
        self.0
    }

    pub(super) fn into_slot_unchecked(self) -> SlotExpr {
        SlotExpr(self.0)
    }

    pub(super) fn into_scaled_unchecked(self) -> ScaledSlotExpr {
        ScaledSlotExpr(self.0)
    }

    pub(super) fn into_window_unchecked(self) -> WindowSlotExpr {
        WindowSlotExpr(self.0)
    }

    pub(super) fn into_fat_slice_unchecked(self) -> FatSliceExpr {
        FatSliceExpr(self.0)
    }

    pub(super) fn addr(self, stride: u64) -> Expr {
        shim_call(ShimHelper::Addr, vec![self.0, jsast::num(stride as f64)])
    }

    pub(super) fn eq(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::PtrEq, vec![self.0, rhs.0])
    }

    pub(super) fn cmp(self, op: BinOp, rhs: Self, elem_size: u64) -> Expr {
        jsast::binary(
            op,
            shim_call(
                ShimHelper::PtrCmp,
                vec![self.0, rhs.0, jsast::num(elem_size as f64)],
            ),
            jsast::num(0),
        )
    }

    pub(super) fn fat_eq(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::FatPtrEq, vec![self.0, rhs.0])
    }

    pub(super) fn fat_cmp(self, op: BinOp, rhs: Self) -> Expr {
        jsast::binary(
            op,
            shim_call(ShimHelper::FatPtrCmp, vec![self.0, rhs.0, jsast::num(1.0)]),
            jsast::num(0),
        )
    }

    pub(super) fn offset_wrapping(self, count: Expr, size: u64) -> Self {
        Self(shim_call(
            ShimHelper::Offset,
            vec![self.0, count, jsast::num(size as f64)],
        ))
    }

    pub(super) fn offset_from(self, rhs: Self) -> Expr {
        shim_call(ShimHelper::OffsetFrom, vec![self.0, rhs.0])
    }

    /// Re-keys this raw/erased pointer into a `size`-byte [`SlotExpr`] via `__rt.thin`.
    pub(super) fn thin(self, size: u64, signed_byte: bool) -> SlotExpr {
        let mut args = vec![self.0, jsast::num(size as f64)];
        if signed_byte {
            args.push(Expr::Bool(true));
        }
        SlotExpr(shim_call(ShimHelper::Thin, args))
    }
}

#[allow(
    dead_code,
    reason = "complete zero-cost pointer-carrier API surface shared across ptr.rs lowering paths"
)]
impl RefExpr {
    pub(super) fn from_expr(expr: Expr) -> Self {
        Self(expr)
    }

    pub(super) fn as_expr(&self) -> &Expr {
        &self.0
    }

    pub(super) fn into_expr(self) -> Expr {
        self.0
    }

    /// Boxes a bare JS object reference into a `{ $b, $o }` [`SlotExpr`] via `__rt.box`.
    pub(super) fn box_into_slot(self) -> SlotExpr {
        SlotExpr(shim_call(ShimHelper::Box, vec![self.0]))
    }

    /// Converts an indirect reference into a raw [`SlotExpr`]: direct index/member storage becomes
    /// `{ $b, $o }`, while bare object values box via `__rt.box`.
    pub(super) fn into_raw_indirect(self) -> SlotExpr {
        match self.0 {
            Expr::Index(base, key) => SlotExpr::new(*base, *key),
            Expr::Member(base, name) => SlotExpr::new(*base, jsast::string(name)),
            reference => RefExpr(reference).box_into_slot(),
        }
    }
}

/// The depth at which a cast stops peeling and reports (`ptr.rs::CAST_DEPTH`).
const CAST_DEPTH: u32 = 16;

/// Arguments to [`JsCx::cast_pointer_sized`].
struct PointerCast {
    from_pointee: TypeId,
    to_pointee: TypeId,
    from: TypeId,
    to: TypeId,
    value: Expr,
    depth: u32,
}

/// Representation and mutability of one side of a `str`-involving pointer cast.
///
/// Mutable pointers (`&mut T`, `*mut T`) are always fat slices for `str`, so an immutable-style
/// non-fat mutable representation is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrPtrRepr {
    /// Immutable non-raw reference (`&str` as JS string, or `&[u8]` / `&u8`).
    RefConst,
    /// Immutable raw/fat pointer (`*const str` / `NonNull<str>` / `Box<str>`, or `*const [u8]`).
    FatConst,
    /// Mutable reference or raw pointer (`&mut str` / `*mut str`, or `&mut [u8]` / `*mut [u8]`).
    FatMut,
}

impl StrPtrRepr {
    fn from_ptr_ty(table: &TypeTable, ty: TypeId, fat_str: bool) -> Self {
        if value::is_mutable_ptr(table, ty) {
            Self::FatMut
        } else if value::is_raw(table, ty) || (fat_str && value::is_const_str_ptr(table, ty)) {
            Self::FatConst
        } else {
            Self::RefConst
        }
    }

    const fn is_fat(self) -> bool {
        matches!(self, Self::FatConst | Self::FatMut)
    }

    const fn is_mut(self) -> bool {
        matches!(self, Self::FatMut)
    }
}

// The read/write/offset/copy helpers below are the seams W8's intrinsics (`read_via_copy`,
// `offset`, `arith_offset`, `ptr_offset_from`, `copy_nonoverlapping`) lower through.
#[allow(
    dead_code,
    reason = "raw pointer lowering helpers exposed for unit tests and intrinsic callers"
)]
impl<'a> JsCx<'a> {
    /// The value behind `pointer`, a **raw** pointer to `pointee` (`ptr.rs::deref_read`).
    pub fn deref_read(&mut self, pointee: TypeId, pointer: Expr) -> Expr {
        self.deref_read_raw(pointee, RawPtrExpr::from_expr(pointer))
    }

    fn deref_read_raw(&mut self, pointee: TypeId, pointer: RawPtrExpr) -> Expr {
        let table = self.table;
        if table.is_zst(pointee) {
            return jsast::undefined();
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_deref_read(layout, pointer.into_expr());
        }
        if let Some(TypeKind::Array { element, length }) = value::kind(table, pointee) {
            if is_slot_pointee(table, pointee) {
                if let Some(inlined) =
                    self.try_inline_read_array(*element, *length, pointer.as_expr())
                {
                    return inlined;
                }
                return pointer.into_window_unchecked().read_array(*length);
            }
        }
        if is_slot_pointee(table, pointee) {
            if self.opts.is_optimized() {
                if let Some(inlined) =
                    self.try_inline_unscale_scalar_read(pointee, pointer.as_expr())
                {
                    return inlined;
                }
            }
            if self.byte_views.raw_byte_derefs() {
                if let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, table.peeled(pointee))
                {
                    let mut args = vec![pointer.into_expr()];
                    if *signed {
                        args.push(Expr::Bool(true));
                    }
                    return shim_call(ShimHelper::ReadByte, args);
                }
            }
            pointer.into_slot_unchecked().read(self)
        } else {
            pointer.into_expr()
        }
    }

    /// The statements that store `value` through `pointer`, a **raw** pointer to `pointee`
    /// (`ptr.rs::deref_write`).
    pub fn deref_write(&mut self, pointee: TypeId, pointer: Expr, value: Expr) -> Res<Vec<Stmt>> {
        self.deref_write_raw(pointee, RawPtrExpr::from_expr(pointer), value)
    }

    fn deref_write_raw(
        &mut self,
        pointee: TypeId,
        pointer: RawPtrExpr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if let Some(layout) = self.soa_layout(pointee) {
            return self.soa_deref_write(layout, pointer.into_expr(), value);
        }
        if !is_slot_pointee(table, pointee) {
            return self.write_indirect(pointee, pointer.into_expr(), value);
        }
        if let Some(TypeKind::Array { element, .. }) = value::kind(table, pointee) {
            let indirect = table.is_indirect(*element);
            let direct_plain = indirect && self.can_direct_plain_store(*element);
            return Ok(vec![jsast::expr_stmt(
                pointer
                    .into_window_unchecked()
                    .write_array(value, indirect, direct_plain),
            )]);
        }
        if self.byte_views.raw_byte_derefs()
            && matches!(
                value::kind(table, table.peeled(pointee)),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
        {
            return Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::WriteByte,
                vec![pointer.into_expr(), value],
            ))]);
        }
        let slot = pointer.into_slot_unchecked();
        if table.is_indirect(pointee) {
            match unwrap_rt_box(slot.into_expr()) {
                Ok((prefix, inner)) => {
                    let mut stmts: Vec<Stmt> = prefix.into_iter().map(jsast::expr_stmt).collect();
                    stmts.extend(self.overwrite_indirect(pointee, inner, value)?);
                    return Ok(stmts);
                }
                Err(raw_slot) => {
                    let (mut stmts, element) =
                        peel_seq_stmts(SlotExpr::from_expr(raw_slot).element(self));
                    stmts.extend(self.write_indirect(pointee, element, value)?);
                    return Ok(stmts);
                }
            }
        }
        if !table.is_indirect(pointee) && self.opts.is_optimized() {
            if let Some(stmts) =
                self.try_inline_unscale_scalar_write(pointee, slot.as_expr(), &value)
            {
                return Ok(stmts);
            }
        }
        let (mut stmts, target) = slot.element_target(self);
        stmts.push(jsast::assign_stmt(target, value));
        Ok(stmts)
    }

    /// Whether storing an element of type `pointee` into a slot container (`buf[off]`) can use
    /// a direct `buf[off] = value` assignment (or pass `plain = true` to `write_array` /
    /// `copy` / `copy_nonoverlapping`) instead of `__rt._put` / `__rt._put_tracked`.
    ///
    /// Sound even when `heap.non_rc_raw_alloc_reachable == true` (and `typed_heap_enabled == false`),
    /// because `HeapPlan::analyze_reachable_with_fat_str` still scans all reachable functions for
    /// box/unsize/raw-view sites and merges both `copy_one_boxed` and `tail_adts` into `boxed`.
    /// Guards:
    /// - `self.opts.is_optimized()`: preserves conservative unoptimized/dev codegen.
    /// - `!heap.needs_box_tracking(self.table, pointee)`: `pointee` never participates in
    ///   `_boxes` tracking or `__rt.box` local boxing.
    /// - `!heap.any_boxed || !matches!(value::kind(self.table, pointee), Some(TypeKind::Array { .. }))`:
    ///   `BoxedSet::record` skips `TypeKind::Array`, so `needs_box_tracking` returns `false` for
    ///   arrays even under `DEFAULT_HEAP_PLAN` or when an array was boxed.
    /// - `!self.interns.contains_str("__proto__")`: keeps `Object.defineProperty` protection via
    ///   `_put` when a `"__proto__"` field name exists (`static_proto_field`).
    pub(super) fn can_direct_plain_store(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        self.opts.is_optimized()
            && !heap.needs_box_tracking(self.table, pointee)
            && !heap.needs_in_place_overwrite(self.table, pointee)
            && (!heap.any_boxed
                || !matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Array { .. })
                ))
            && !self.interns.contains_str("__proto__")
    }

    /// Overwrites an indirect object value in place without rebinding any parent property/slot.
    pub(super) fn overwrite_indirect(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by rustc_codegen_js".to_owned(),
            ))]);
        }
        if self.opts.is_optimized() {
            match self.try_inline_overwrite(pointee, target, value) {
                Ok(stmts) => Ok(stmts),
                Err((target, value)) => Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::Overwrite,
                    vec![target, value],
                ))]),
            }
        } else {
            Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::Overwrite,
                vec![target, value],
            ))])
        }
    }

    /// The statements that store `value` into `target`, the pointee's own JS value
    /// (`ptr.rs::write_indirect`).
    pub fn write_indirect(&mut self, pointee: TypeId, target: Expr, value: Expr) -> Res<Vec<Stmt>> {
        let table = self.table;
        if table.is_zst(pointee) {
            return Ok(vec![jsast::expr_stmt(value)]);
        }
        if value::is_str(table, pointee) {
            return Ok(vec![jsast::expr_stmt(self.zombie(
                "mutating a `&mut str` is not supported by rustc_codegen_js".to_owned(),
            ))]);
        }
        let heap = self.heap();
        let direct_plain_store = self.can_direct_plain_store(pointee);
        let track_boxes = heap.needs_box_tracking(self.table, pointee)
            || (heap.any_boxed
                && matches!(
                    value::kind(self.table, pointee),
                    Some(TypeKind::Array { .. })
                ));
        let put_helper = if heap.typed_heap_enabled && !heap.non_rc_raw_alloc_reachable {
            ShimHelper::PutTracked
        } else {
            ShimHelper::Put
        };
        let call = match target {
            Expr::Index(base, key) => {
                if direct_plain_store {
                    return Ok(vec![jsast::assign_stmt(
                        jsast::AssignTarget::Index(base, key),
                        value,
                    )]);
                }
                if self.opts.is_optimized()
                    && !self.byte_views.raw_byte_derefs()
                    && !self.interns.contains_str("__proto__")
                {
                    match self.try_inline_slot_struct_put(
                        pointee,
                        *base,
                        *key,
                        value,
                        track_boxes,
                        put_helper,
                    ) {
                        Ok(stmts) => return Ok(stmts),
                        Err(orig) => {
                            let (base, key, value) = *orig;
                            let mut args = vec![base, key, value];
                            if put_helper == ShimHelper::Put && !track_boxes {
                                args.push(Expr::Bool(false));
                            }
                            return Ok(vec![jsast::expr_stmt(shim_call(put_helper, args))]);
                        }
                    }
                }
                let mut args = vec![*base, *key, value];
                if self.opts.is_optimized()
                    && !self.interns.contains_str("__proto__")
                    && put_helper == ShimHelper::Put
                    && !track_boxes
                {
                    args.push(Expr::Bool(false));
                }
                shim_call(put_helper, args)
            }
            Expr::Member(base, name) => {
                shim_call(put_helper, vec![*base, jsast::string(name), value])
            }
            target => {
                if self.opts.is_optimized() {
                    match self.try_inline_overwrite(pointee, target, value) {
                        Ok(stmts) => return Ok(stmts),
                        Err((target, value)) => {
                            shim_call(ShimHelper::Overwrite, vec![target, value])
                        }
                    }
                } else {
                    shim_call(ShimHelper::Overwrite, vec![target, value])
                }
            }
        };
        Ok(vec![jsast::expr_stmt(call)])
    }

    /// Lowers `__rt._put(base, key, { f0: v0, ... })` for fixed-shape plain structs when
    /// `raw_byte_derefs` and `"__proto__"` are statically absent: overwrites an existing live
    /// object in place via direct field assignments (avoiding `__rt.overwrite`'s `for..in` loops
    /// and outer literal allocation), and on empty slots writes directly when `!track_boxes` or
    /// delegates to `_put` / `_put_tracked` when `_boxes` registration is required.
    fn try_inline_slot_struct_put(
        &mut self,
        pointee: TypeId,
        base: Expr,
        key: Expr,
        value: Expr,
        track_boxes: bool,
        put_helper: ShimHelper,
    ) -> Result<Vec<Stmt>, Box<(Expr, Expr, Expr)>> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        if table.crosses_transparent_union(pointee) {
            return Err(Box::new((base, key, value)));
        }
        let Some(desc) = table.get(peeled) else {
            return Err(Box::new((base, key, value)));
        };
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return Err(Box::new((base, key, value)));
        };
        if desc.candidate().is_special_repr() {
            return Err(Box::new((base, key, value)));
        }
        if fields.is_empty() || fields.len() > 12 {
            return Err(Box::new((base, key, value)));
        }
        let mut keys = Vec::with_capacity(fields.len());
        for field in fields {
            let Some(k) = value::key_name(self.interns, field.key) else {
                return Err(Box::new((base, key, value)));
            };
            if k == "__proto__" {
                return Err(Box::new((base, key, value)));
            }
            keys.push(k);
        }
        let Expr::Object(ref entries) = value else {
            return Err(Box::new((base, key, value)));
        };
        if !object_matches_exact_keys(entries, &keys) {
            return Err(Box::new((base, key, value)));
        }
        let Expr::Object(entries) = value else {
            unreachable!()
        };
        let mut stmts = Vec::new();
        let b = self.bind_temp_if_needed(base, &mut stmts);
        let k = self.bind_temp_if_needed(key, &mut stmts);
        let mut evaluated = Vec::with_capacity(entries.len());
        for (fk, fv) in entries {
            let held = if matches!(
                fv,
                Expr::Ident(_)
                    | Expr::Num(_)
                    | Expr::RawNum(_)
                    | Expr::Bool(_)
                    | Expr::Str(_)
                    | Expr::Null
                    | Expr::Undefined
            ) {
                fv
            } else {
                let (bind, id) = self.temp(fv);
                stmts.push(bind);
                id
            };
            evaluated.push((fk, held));
        }
        let (bind_old, old) = self.temp(jsast::index(b.clone(), k.clone()));
        stmts.push(bind_old);
        let is_obj = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, old.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, old.clone()),
                jsast::string("object"),
            ),
        );
        let mut then_stmts = Vec::with_capacity(evaluated.len());
        let mut obj_entries = Vec::with_capacity(evaluated.len());
        for (fk, fv) in evaluated {
            then_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(old.clone(), fk.clone()),
                fv.clone(),
            ));
            obj_entries.push((fk, fv));
        }
        let fresh_obj = jsast::object(obj_entries);
        let else_stmts = if !track_boxes {
            vec![jsast::assign_stmt(
                jsast::AssignTarget::index(b, k),
                fresh_obj,
            )]
        } else {
            vec![jsast::expr_stmt(shim_call(
                put_helper,
                vec![b, k, fresh_obj],
            ))]
        };
        stmts.push(jsast::if_else(is_obj, then_stmts, else_stmts));
        Ok(stmts)
    }

    /// Lowers `*target = value` on a bare indirect reference (`&mut T`) to direct field/element
    /// assignments without calling `__rt.overwrite` (avoiding `for..in`, `delete`, V8 dictionary
    /// mode transitions, and temporary object literal allocations).
    fn try_inline_overwrite(
        &mut self,
        pointee: TypeId,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let table = self.table;
        let peeled = table.peeled(pointee);
        let Some(desc) = table.get(peeled) else {
            return Err((target, value));
        };
        let mut stmts = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let flat_keys: Option<Vec<String>> = if self.heap().native_string_enabled
                    && desc.candidate() == RepresentationCandidate::String
                {
                    Some(vec!["s".to_owned(), "cap".to_owned()])
                } else if self.heap().native_vec_enabled
                    && crate::analysis::heap::is_direct_global_vec_ty(self.table, peeled)
                {
                    Some(vec!["buf".to_owned(), "len".to_owned()])
                } else {
                    None
                };
                if let Some(keys) = flat_keys {
                    self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
                    return Ok(stmts);
                }
                let candidate_safe = !matches!(
                    desc.boundary_kind(),
                    rcgjs_object::jir::types::BoundaryKind::StdHashMap
                        | rcgjs_object::jir::types::BoundaryKind::StdHashSet
                        if self.nested_clone.map || !self.all_baseline_carriers()
                ) && match desc.candidate() {
                    RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum => {
                        true
                    }
                    RepresentationCandidate::Vec
                    | RepresentationCandidate::String
                    | RepresentationCandidate::Box => self.all_baseline_carriers(),
                    RepresentationCandidate::BTreeMap => {
                        !self.nested_clone.map && self.all_baseline_carriers()
                    }
                };
                if !candidate_safe || fields.is_empty() || fields.len() > 12 {
                    return Err((target, value));
                }
                let mut keys = Vec::with_capacity(fields.len());
                for field in fields {
                    let Some(k) = value::key_name(self.interns, field.key) else {
                        return Err((target, value));
                    };
                    if k == "__proto__" {
                        return Err((target, value));
                    }
                    keys.push(k);
                }
                self.emit_overwrite_struct_keys(target, value, keys, &mut stmts);
                Ok(stmts)
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
            {
                let (keys, is_uniform_int_tag) = if let Some(payload_keys) =
                    value::uniform_int_tag_keys(table, self.interns, peeled)
                {
                    let mut keys = Vec::with_capacity(1 + payload_keys.len());
                    keys.push(value::TAG.to_owned());
                    keys.extend(payload_keys);
                    (keys, true)
                } else {
                    if matches!(
                        table.enum_repr(peeled),
                        Some(EnumRepr::IntTag { fieldless: false })
                    ) && desc.tag_key().is_none()
                        && variants.len() >= 2
                    {
                        return Err((target, value));
                    }
                    let mut keys: Vec<String> = vec![value::TAG.to_owned()];
                    for variant in variants {
                        for field in &variant.fields {
                            let Some(k) = value::key_name(self.interns, field.key) else {
                                return Err((target, value));
                            };
                            if k == "__proto__" {
                                return Err((target, value));
                            }
                            if !keys.contains(&k) {
                                keys.push(k);
                            }
                        }
                    }
                    if keys.len() <= 1 || keys.len() > 1 + value::UNIFORM_INT_TAG_MAX_KEYS {
                        return Err((target, value));
                    }
                    (keys, false)
                };
                if let Expr::Object(ref entries) = value {
                    let mut unique = std::collections::HashSet::with_capacity(entries.len());
                    let all_known = entries.iter().all(|(k, v)| {
                        (keys.contains(k) || (is_uniform_int_tag && matches!(v, Expr::Undefined)))
                            && unique.insert(k.as_str())
                    });
                    if all_known {
                        let Expr::Object(entries) = value else {
                            unreachable!()
                        };
                        let t = self.bind_temp_if_needed(target, &mut stmts);
                        let any_effect = entries
                            .iter()
                            .any(|(_, v)| super::ast_util::expr_has_side_effect(v));
                        let mut by_key = std::collections::HashMap::with_capacity(entries.len());
                        for (k, v) in entries {
                            if !keys.contains(&k) {
                                continue;
                            }
                            let val = self.bind_overwrite_field(v, any_effect, &mut stmts);
                            by_key.insert(k, val);
                        }
                        for k in keys {
                            let rhs = by_key.remove(&k).unwrap_or_else(jsast::undefined);
                            stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::member(t.clone(), k),
                                rhs,
                            ));
                        }
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for k in keys {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(t.clone(), k.clone()),
                        jsast::member(v.clone(), k),
                    ));
                }
                Ok(stmts)
            }
            TypeKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 8 => {
                let len = elems.len();
                if let Expr::Array(ref items) = value {
                    if items.len() == len && !items.iter().any(jsast::ArgOrElem::is_spread) {
                        let Expr::Array(items) = value else {
                            unreachable!()
                        };
                        let items = items
                            .into_iter()
                            .map(|item| item.into_value().expect("checked non-spread"))
                            .collect();
                        self.inline_overwrite_array_literal(target, items, &mut stmts);
                        return Ok(stmts);
                    }
                }
                let t = self.bind_temp_if_needed(target, &mut stmts);
                let v = self.bind_temp_if_needed(value, &mut stmts);
                for i in 0..len {
                    let idx = jsast::num(i as f64);
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    ));
                }
                Ok(stmts)
            }
            TypeKind::Array { element, length }
                if (1..=64).contains(length) && !self.table.needs_clone(*element) =>
            {
                self.try_inline_overwrite_scalar_array(*element, *length as usize, target, value)
            }
            _ => Err((target, value)),
        }
    }

    fn emit_overwrite_struct_keys(
        &mut self,
        target: Expr,
        value: Expr,
        keys: Vec<String>,
        stmts: &mut Vec<Stmt>,
    ) {
        if let Expr::Object(ref entries) = value {
            if object_matches_exact_keys(entries, &keys) {
                let Expr::Object(entries) = value else {
                    unreachable!()
                };
                let t = self.bind_temp_if_needed(target, stmts);
                let any_effect = entries
                    .iter()
                    .any(|(_, v)| super::ast_util::expr_has_side_effect(v));
                let mut evaluated = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    let val = self.bind_overwrite_field(v, any_effect, stmts);
                    evaluated.push((k, val));
                }
                for (k, v) in evaluated {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(t.clone(), k),
                        v,
                    ));
                }
                return;
            }
        }
        let t = self.bind_temp_if_needed(target, stmts);
        let v = self.bind_temp_if_needed(value, stmts);
        for k in keys {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(t.clone(), k.clone()),
                jsast::member(v.clone(), k),
            ));
        }
    }

    fn try_inline_overwrite_scalar_array(
        &mut self,
        element: TypeId,
        len: usize,
        target: Expr,
        value: Expr,
    ) -> Result<Vec<Stmt>, (Expr, Expr)> {
        let mut stmts = Vec::new();
        if len <= 16 {
            if let Expr::Array(ref items) = value {
                if items.len() == len && !items.iter().any(jsast::ArgOrElem::is_spread) {
                    let Expr::Array(items) = value else {
                        unreachable!()
                    };
                    let items = items
                        .into_iter()
                        .map(|item| item.into_value().expect("checked non-spread"))
                        .collect();
                    self.inline_overwrite_array_literal(target, items, &mut stmts);
                    return Ok(stmts);
                }
            }
        }
        if super::rvalue::typed_array_ctor(self.table, element).is_none() {
            return Err((target, value));
        }
        // Strip redundant `.slice()` from `*dst = *src` on `&mut [T; N]` / `&[T; N]`:
        // `TypedArray.prototype.set` is memmove-safe and non-overlapping in safe Rust.
        let (stripped_slice, value) = if !self.byte_views.raw_byte_derefs() {
            match value {
                Expr::Call(callee, args) if args.is_empty() => match *callee {
                    Expr::Member(inner, ref method)
                        if method == "slice" && matches!(inner.as_ref(), Expr::Ident(_)) =>
                    {
                        (true, *inner)
                    }
                    other => (false, Expr::Call(Box::new(other), args)),
                },
                other => (false, other),
            }
        } else {
            (false, value)
        };
        if !stripped_slice && !self.byte_views.elide_scale_scalar() {
            return Err((target, value));
        }
        let t = self.bind_temp_if_needed(target, &mut stmts);
        let v = self.bind_temp_if_needed(value, &mut stmts);
        let is_ta = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![t.clone()],
        );
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            t.clone(),
            "set",
            vec![v.clone()],
        ))];
        let slow = if len <= 4 {
            (0..len)
                .map(|i| {
                    let idx = jsast::num(i as f64);
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(t.clone(), idx.clone()),
                        jsast::index(v.clone(), idx),
                    )
                })
                .collect()
        } else {
            let (init_i, idx_name) = self.temp_var(jsast::num(0));
            let idx = jsast::id(idx_name.clone());
            vec![
                init_i,
                jsast::while_(
                    jsast::binary(BinOp::Lt, idx.clone(), jsast::num(len as f64)),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::index(t, idx.clone()),
                            jsast::index(v, idx),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(idx_name),
                            jsast::num(1),
                        )),
                    ],
                ),
            ]
        };
        stmts.push(jsast::if_else(is_ta, fast, slow));
        Ok(stmts)
    }

    /// Evaluates `target` then all `items` left-to-right into atoms and writes `t[0..len]`
    /// directly without allocating a temporary JS array literal.
    fn inline_overwrite_array_literal(
        &mut self,
        target: Expr,
        items: Vec<Expr>,
        stmts: &mut Vec<Stmt>,
    ) {
        let t = self.bind_temp_if_needed(target, stmts);
        let any_effect = items.iter().any(super::ast_util::expr_has_side_effect);
        let mut evaluated = Vec::with_capacity(items.len());
        for item in items {
            let val = self.bind_overwrite_field(item, any_effect, stmts);
            evaluated.push(val);
        }
        for (i, val) in evaluated.into_iter().enumerate() {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(t.clone(), jsast::num(i as f64)),
                val,
            ));
        }
    }

    /// Binds an overwrite field/element value into a temporary unless all sibling fields are
    /// side-effect-free and `expr` only performs pure local scalar ops (cannot alias `target`).
    fn bind_overwrite_field(
        &mut self,
        expr: Expr,
        any_effect: bool,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        if !any_effect && is_pure_local_scalar_expr(&expr) {
            expr
        } else {
            self.bind_atom(expr, stmts)
        }
    }

    /// Inlines `__rt.read_array(window_slot, N)` for small scalar arrays (`1 <= N <= 8`, covering
    /// `u16`/`u32`/`u64`/`f64::from_{le,be}_bytes`) when neither lazy byte views (`_bv`) nor
    /// raw-alloc split blocks (`_split_of`) can be active. Returning a bare `[B[O], B[O + 1], ...]`
    /// array literal lets `mires_jsast::sroa` strip the downstream `.slice()` clone and fold
    /// `(b => (b[0] | b[1] << 8))(...)` into direct scalar loads with zero allocations and zero
    /// runtime calls.
    fn try_inline_read_array(
        &mut self,
        element: TypeId,
        length: u64,
        pointer: &Expr,
    ) -> Option<Expr> {
        if !self.opts.is_optimized()
            || self.byte_views.raw_byte_derefs()
            || self.heap().non_rc_raw_alloc_reachable
            || !(1..=8).contains(&length)
            || self.table.is_indirect(element)
            || self.table.is_zst(element)
        {
            return None;
        }
        if let Expr::Ident(name) = pointer {
            if self.is_proven_window_slot_ident(name, element) {
                let buf = ptr::slot_buf(pointer.clone());
                let off = ptr::slot_off(pointer.clone());
                let items = (0..length)
                    .map(|i| jsast::index(buf.clone(), add_const_offset(&off, i)))
                    .collect();
                return Some(jsast::array(items));
            }
        }
        let (prefix, buf, off) = match_window_slot_parts(pointer)?;
        if length == 1 {
            let arr = jsast::array(vec![jsast::index(buf.clone(), off.clone())]);
            return Some(if prefix.is_empty() {
                arr
            } else {
                let mut seq = prefix.to_vec();
                seq.push(arr);
                jsast::seq(seq)
            });
        }
        if is_cheap_pure_slot_expr(buf) && is_cheap_pure_slot_expr(off) {
            let items = (0..length)
                .map(|i| jsast::index(buf.clone(), add_const_offset(off, i)))
                .collect();
            let arr = jsast::array(items);
            return Some(if prefix.is_empty() {
                arr
            } else {
                let mut seq = prefix.to_vec();
                seq.push(arr);
                jsast::seq(seq)
            });
        }
        let mut seq = prefix.to_vec();
        let buf_expr =
            if matches!(buf, Expr::Ident(_)) && !super::ast_util::expr_has_side_effect(off) {
                buf.clone()
            } else {
                let name = self.alloc_temp();
                seq.push(jsast::assign(
                    jsast::AssignTarget::ident(name.clone()),
                    buf.clone(),
                ));
                jsast::id(name)
            };
        let off_expr = if matches!(off, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
            off.clone()
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                off.clone(),
            ));
            jsast::id(name)
        };
        let items = (0..length)
            .map(|i| jsast::index(buf_expr.clone(), add_const_offset(&off_expr, i)))
            .collect();
        seq.push(jsast::array(items));
        Some(if seq.len() == 1 {
            seq.pop().expect("non-empty sequence")
        } else {
            jsast::seq(seq)
        })
    }

    /// Whether `ident` is a unique SSA local whose defining op is a `PtrToPtr` cast from
    /// `*const/mut E` (or `*const/mut [E]`) to `*const/mut [E; N]` (`N >= 2`), which
    /// `cast_pointer_to_array` always lowers to `{ $b, $o, $w: N }`.
    fn is_proven_window_slot_ident(&self, ident: &str, expected_elem: TypeId) -> bool {
        let mut found: Option<mires_jir_ssa::repr::ValueId> = None;
        for (&val, name) in &self.plan.names {
            if name == ident {
                if found.is_some() {
                    return false;
                }
                found = Some(val);
            }
        }
        let Some(val) = found else {
            return false;
        };
        if self.plan.cell_names.values().any(|n| n == ident)
            || self.plan.copy_temps.iter().any(|n| n == ident)
        {
            return false;
        }
        let Some((blk, idx)) = self.defs.get(val).and_then(|d| *d) else {
            return false;
        };
        let Some(op) = self
            .func
            .blocks
            .get(mires_jir_ssa::repr::RBlockId(blk))
            .and_then(|b| b.op(idx as usize))
        else {
            return false;
        };
        let mires_jir_ssa::repr::OpKind::Cast {
            kind: rcgjs_object::jir::semantic::CastKind::PtrToPtr,
            v,
            from,
            to,
        } = &op.kind
        else {
            return false;
        };
        if self.byte_view(*v).is_some() {
            return false;
        }
        let table = self.table;
        let (Some(from_pointee), Some(to_pointee)) = (table.pointee(*from), table.pointee(*to))
        else {
            return false;
        };
        if value::is_str(table, from_pointee) || value::is_str(table, to_pointee) {
            return false;
        }
        let from_peeled = table.peeled(from_pointee);
        let to_peeled = table.peeled(to_pointee);
        if from_peeled == to_peeled
            || table.is_zst(from_peeled)
            || table.is_zst(to_peeled)
            || table.unsized_tail(from_peeled).is_some()
            || table.unsized_tail(to_peeled).is_some()
        {
            return false;
        }
        let src_elem = match value::kind(table, from_peeled) {
            Some(TypeKind::Slice(el)) => {
                let el_peeled = table.peeled(*el);
                if value::is_str(table, *el)
                    || table.is_zst(el_peeled)
                    || table.unsized_tail(el_peeled).is_some()
                {
                    return false;
                }
                el_peeled
            }
            _ => from_peeled,
        };
        let Some(TypeKind::Array { element, length }) = value::kind(table, to_peeled) else {
            return false;
        };
        *length >= 2
            && table.peeled(*element) == src_elem
            && src_elem == table.peeled(expected_elem)
            && size_of(table, src_elem).is_some()
            && size_of(table, to_peeled).is_some()
    }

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
        let is_array = matches!(
            value::kind(self.table, self.table.peeled(pointee)),
            Some(TypeKind::Array { .. })
        );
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
        if size > 0
            && matches!(
                value::kind(self.table, self.table.peeled(pointee)),
                Some(TypeKind::Array { .. })
            )
        {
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
    pub(super) fn can_inline_copy_one(&self, pointee: TypeId) -> bool {
        let heap = self.heap();
        heap.typed_heap_enabled
            && !heap.non_rc_raw_alloc_reachable
            && !self.byte_views.raw_byte_derefs()
            && self.byte_views.elide_scale_scalar()
            && !heap.needs_box_tracking(self.table, pointee)
            && !self.interns.contains_str("__proto__")
            && self.soa_layout(pointee).is_none()
            && is_slot_pointee(self.table, pointee)
            && !matches!(
                value::kind(self.table, pointee),
                Some(TypeKind::Array { .. })
            )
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
            value::clone_expr_with(self.table, self.interns, pointee, tmp, self.nested_clone)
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
                let cloned = value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    val,
                    self.nested_clone,
                );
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
                value::clone_expr_with(
                    self.table,
                    self.interns,
                    pointee,
                    jsast::id(CLONE_PARAM),
                    self.nested_clone,
                ),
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
            if heap.typed_heap_enabled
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
        if let Some(TypeKind::Array { element, length }) = value::kind(self.table, pointee) {
            return RefExpr::from_expr(self.raw_array_to_ref(
                pointee,
                *element,
                *length,
                raw.into_expr(),
            ));
        }
        // Homogeneous-byte indirect aggregates (e.g. `generic_array::GenericArray<u8, N>`) may
        // be dereferenced through `&mut *MaybeUninit<Self>::uninit().as_mut_ptr()` before their
        // bytes are written (`ArrayBuilder::iter_position`). Lazily materialize the aggregate
        // skeleton in the slot when reading `undefined` so downstream `box`/`pod_byte_view`
        // aliases the slot in place.
        if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
            super::pod_codec::classify_pod_byte_dag(self.table, self.interns, pointee)
        {
            match unwrap_rt_box(unwrap_offset_cond(raw.into_expr())) {
                Ok((prefix, inner)) => return RefExpr::from_expr(sequenced_vec(prefix, inner)),
                Err(raw) => {
                    return RefExpr::from_expr(shim_call(ShimHelper::PodInitRef, vec![raw, dag]));
                }
            }
        }
        if let Some((_, _, dag)) =
            super::pod_codec::classify_pod_elem_dag_auto(self.table, self.interns, pointee)
        {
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
    pub(super) fn zero_factory(&self, ty: TypeId) -> Expr {
        match value::zero_value_for_heap(
            self.table,
            self.interns,
            ty,
            self.heap().native_string_enabled,
            self.heap().native_vec_enabled,
        ) {
            Some(value) => jsast::arrow(Vec::new(), value),
            None => jsast::null(),
        }
    }

    /// The header factory `__rt.retype_rc` takes (`alloc_support.rs::header_factory`).
    fn header_factory(&self, ty: TypeId) -> Expr {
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
                value::zero_value_for_heap(
                    table,
                    self.interns,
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
                    && !matches!(
                        value::kind(table, fp),
                        Some(TypeKind::Array { .. } | TypeKind::Slice(_) | TypeKind::Str)
                    )
                {
                    return self.ref_to_raw(fp, data);
                }
            }
            data
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Dynamic { .. }) => Ok(ptr::fat_dyn(data, meta)),
            Some(TypeKind::Slice(element)) => match value::kind(table, *element) {
                // Zero-sized elements are stored nowhere, so the record keeps the data pointer
                // itself as its `buf`: what `as_ptr` and every element pointer answer, exactly as
                // a `SliceView` over a thin pointer spells it. Nothing is normalized or asked.
                _ if table.is_zst(*element) => Ok(ptr::fat_slice(data, jsast::num(0), meta)),
                Some(TypeKind::Array {
                    element: arr_elem,
                    length,
                }) => {
                    let data = match from_pointee {
                        Some(fp)
                            if table.peeled(fp) != table.peeled(*element)
                                && matches!(
                                    value::kind(table, fp),
                                    Some(TypeKind::Array { .. })
                                ) =>
                        {
                            self.cast_pointer(fp, *element, data)?
                        }
                        _ => data,
                    };
                    // Proxy-free non-escaping chunk slice: when `data` is already a flat window
                    // slot `{ $b, $o, $w: length }` over non-indirect scalar elements and EVERY
                    // chunk slice of `pointee` in `self.func` is only consumed through `$l` /
                    // `$w`-aware element pointer ops (never direct `Proj::Index` / `Subslice` /
                    // escape), carry `{ $b, $o, $l: meta, $w: length }` directly instead of
                    // constructing a JS `Proxy` via `__rt.chunk_slice`.
                    if self.opts.is_optimized()
                        && *length > 0
                        && !self.byte_views.raw_byte_derefs()
                        && !table.is_indirect(*arr_elem)
                        && !table.is_zst(*arr_elem)
                        && !matches!(
                            value::kind(table, table.peeled(*arr_elem)),
                            Some(TypeKind::Array { .. })
                        )
                    {
                        if let Some((prefix, buf, off)) = extract_window_slot(&data, *length) {
                            if self.all_chunk_slices_stay_windowed(pointee, *element) {
                                let obj = jsast::object_of(vec![
                                    (BUF, buf),
                                    (OFF, off),
                                    (LEN, meta),
                                    (ptr::WINDOW, jsast::num(*length as f64)),
                                ]);
                                return Ok(sequenced_vec(prefix, obj));
                            }
                        }
                    }
                    Ok(shim_call(
                        ShimHelper::ChunkSlice,
                        vec![data, meta, jsast::num(*length as f64)],
                    ))
                }
                _ => {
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
                    let use_sfp = self.heap().typed_heap_enabled && self.byte_views.proxy_free();
                    if use_sfp {
                        Ok(
                            FatSliceExpr::from_parts(RawPtrExpr::from_expr(data), meta, None, true)
                                .into_expr(),
                        )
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
                        Ok(sequenced(setup, slice.into_expr()))
                    }
                }
            },
            Some(TypeKind::Str) => {
                let data = match from_pointee {
                    Some(fp) => self.cast_to_byte_ptr(fp, raw_data(data), 0)?,
                    None => data,
                };
                if mutable {
                    let use_sfp = self.heap().typed_heap_enabled && self.byte_views.proxy_free();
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

    /// Converts a raw pointer with pointee `from_pointee` into a byte-element pointer for `str`
    /// reconstruction (`build_fat` on `TypeKind::Str`), without needing a standalone `u8`
    /// [`TypeId`] in the type table.
    fn cast_to_byte_ptr(&mut self, from_pointee: TypeId, value: Expr, depth: u32) -> Res<Expr> {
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

    /// Human-readable Rust type name for zombie diagnostics, falling back to the stable type hash
    /// when the producer did not record a printed path.
    pub(crate) fn type_display(&self, ty: TypeId) -> String {
        if let Some(name) = self
            .table
            .get(ty)
            .and_then(|descriptor| descriptor.name)
            .and_then(|id| self.interns.str(id))
        {
            return name.to_owned();
        }
        if matches!(value::kind(self.table, ty), Some(TypeKind::Str)) {
            return "str".to_owned();
        }
        format!("{:032x}", ty.0)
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
                if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, dag)) =
                    super::pod_codec::classify_pod_byte_dag(table, self.interns, to)
                {
                    return Ok(shim_call(ShimHelper::PodInitSlot, vec![value, dag]));
                }
                if let Some((_, _, dag)) =
                    super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, to)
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
                    super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                    Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
                )
                && !(!self.byte_views.elide_scale_scalar()
                    && matches!(
                        super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                        Some((super::pod_codec::PodByteKind::PodScalars, _, _))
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

    /// Lowers `__rt.unwindow(value, length)` directly to `{ $b: x.f, $o: 0 }` when `value` is a
    /// statically-known field slot `{ $b: x, $o: "f" }` or owned field slot `{ $b: x, $o: k, $f: 1 }`
    /// for a fixed-size `[T; N]` field (never a slice of arrays), or `{ $b: buf, $o: off }` for a
    /// window slot `{ $b: buf, $o: off, $w: N }`.
    fn lower_unwindow(value: WindowSlotExpr, length: u64) -> SlotExpr {
        let (prefix, tail) = peel_seq(value.into_expr());
        if let Some(slot) = parse_slot_literal(&tail) {
            match slot.kind {
                // 1. Window slot `{ $b: buf, $o: off, $w: N }` -> `{ $b: buf, $o: off }`.
                SlotLiteralKind::Window {
                    width: Expr::Num(_) | Expr::RawNum(_),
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
                    if matches!(slot.off, Expr::Num(_) | Expr::RawNum(_)) {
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

    /// Compile-time fast path for `count == 1` single-field struct chains (`UnsafeCell<usize>`,
    /// `AtomicUsize`, `AtomicPtr`, `Cell<usize>`): emits inline field-chain dereferencing with
    /// `$pr` provenance preservation and lazy fallback to `__rt.pod_elem_view` for uninitialized
    /// slots (`MaybeUninit`) or numeric/non-string pointers.
    fn fold_single_field_pod_elem_view(
        &mut self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        dag: &Expr,
    ) -> Option<Expr> {
        let table = self.table;
        let interns = self.interns;
        fold_single_field_pod_elem_view_with(table, interns, from, to, value, dag, &mut || {
            self.alloc_temp()
        })
    }

    /// Homogeneous-element aggregate <-> element pointer (`GenericArray<i32, U4> <-> *const i32`)
    /// and equal-or-shrinking aggregate -> aggregate over the same homogeneous leaf type
    /// (`from_size >= to_size`, keeping size-growing struct puns like `Pair -> Triple` a zombie).
    fn cast_pod_elem_aggregate_ptr(
        &mut self,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: &Expr,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        if !(to_size == 1 && !table.is_indirect(to)) {
            if let Some((count, dag)) =
                super::pod_codec::classify_pod_elem_dag(table, self.interns, from, to, true)
            {
                if count == 1 && allow_temp {
                    if let Some(folded) =
                        self.fold_single_field_pod_elem_view(from, to, value, &dag)
                    {
                        return Some(folded);
                    }
                }
                return Some(shim_call(
                    ShimHelper::PodElemView,
                    vec![value.clone(), jsast::num(count as f64), dag],
                ));
            }
        }
        if !(from_size == 1 && !table.is_indirect(from)) {
            if let Some((count, dag)) =
                super::pod_codec::classify_pod_elem_dag(table, self.interns, to, from, true)
            {
                let view_call = |p: Expr| {
                    shim_call(
                        ShimHelper::PodUnelemView,
                        vec![p, jsast::num(count as f64), dag],
                    )
                };
                if let Some(key) = self.zero_offset_field(to, from) {
                    return Some(shim_call(
                        ShimHelper::PodUnprojectOr,
                        vec![
                            value.clone(),
                            self.field_key_expr(key),
                            jsast::arrow(vec!["$p".to_owned()], view_call(jsast::id("$p"))),
                        ],
                    ));
                }
                return Some(view_call(value.clone()));
            }
        }
        if from != to
            && from_size == to_size
            && self.zero_offset_field(from, to).is_none()
            && self.zero_offset_field(to, from).is_none()
        {
            if let Some((from_cnt, from_dag, to_cnt, to_dag)) =
                super::pod_codec::classify_common_pod_elem_dags(table, self.interns, from, to)
            {
                let elems = shim_call(
                    ShimHelper::PodElemView,
                    vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                );
                return Some(shim_call(
                    ShimHelper::PodUnelemView,
                    vec![elems, jsast::num(to_cnt as f64), to_dag],
                ));
            }
        }
        if from != to && from_size >= to_size {
            if let Some((leaf_ty, from_cnt, from_dag)) =
                super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, from)
            {
                if let Some((to_cnt, to_dag)) =
                    super::pod_codec::classify_pod_elem_dag(table, self.interns, to, leaf_ty, true)
                {
                    let elems = shim_call(
                        ShimHelper::PodElemView,
                        vec![value.clone(), jsast::num(from_cnt as f64), from_dag],
                    );
                    return Some(shim_call(
                        ShimHelper::PodUnelemView,
                        vec![elems, jsast::num(to_cnt as f64), to_dag],
                    ));
                }
            }
        }
        None
    }

    /// The initialized sized-pointer cast rows after array windowing and 1-byte identity checks:
    /// sole-field reprojection, single- and multi-level offset-0 layout-prefix casts, equal-size
    /// POD pointer views (`*const Identifier -> *const NonZero<u64>`), and byte scale/unscale.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors PointerCast fields plus precomputed pointee sizes"
    )]
    fn cast_initialized_aggregate_ptr(
        &mut self,
        from_pointee: TypeId,
        to_pointee: TypeId,
        from: TypeId,
        to: TypeId,
        from_size: u64,
        to_size: u64,
        value: Expr,
        depth: u32,
        allow_temp: bool,
    ) -> Option<Expr> {
        let table = self.table;
        // Null/sentinel-niche enum (e.g. `Option<String>`, `Option<Vec<T>>`) stores its `Some`
        // payload directly in the same slot, so casting between `*const Option<T>` and `*const T`
        // at offset 0 is an identity pointer cast (`Option::as_slice`).
        if from_size == to_size
            && (is_niche_payload_pair(table, from, to) || is_niche_payload_pair(table, to, from))
        {
            return Some(value);
        }
        // Homogeneous-byte aggregate -> homogeneous-byte aggregate of distinct layout (e.g.
        // `inout::InOutBuf::into_chunks` casting `*mut GenericArray<u8, U64>` ->
        // `*mut GenericArray<GenericArray<u8, U64>, U1>` or `ParBlocks`): route through
        // `pod_byte_view` + `pod_unbyte_view`, which O(1)-unwraps existing byte-backed views
        // and keeps full bidirectional byte aliasing.
        if from != to && !self.byte_views.elide_scale_scalar() {
            if let (
                Some((super::pod_codec::PodByteKind::HomogeneousBytes, from_sz, from_dag)),
                Some((super::pod_codec::PodByteKind::HomogeneousBytes, to_sz, to_dag)),
            ) = (
                super::pod_codec::classify_pod_byte_dag(table, self.interns, from),
                super::pod_codec::classify_pod_byte_dag(table, self.interns, to),
            ) {
                let bytes = shim_call(
                    ShimHelper::PodByteView,
                    vec![value, jsast::num(from_sz as f64), from_dag],
                );
                return Some(shim_call(
                    ShimHelper::PodUnbyteView,
                    vec![bytes, jsast::num(to_sz as f64), to_dag],
                ));
            }
        }
        // Homogeneous-byte aggregate -> byte pointer (`GenericArray<u8, N> -> *const/mut u8`,
        // `#[repr(C)] struct Bytes { a: u8, b: u8 } -> *const/mut u8`) must precede
        // `reproject_to_field` / `zero_offset_field` so 1-byte and multi-byte homogeneous structs
        // expose a contiguous numeric-offset byte view rather than a single string-keyed field.
        if to_size == 1 && !table.is_indirect(to) && !self.byte_views.elide_scale_scalar() {
            if let Some(TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            }) = value::kind(table, to)
            {
                if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                    super::pod_codec::classify_pod_byte_dag(table, self.interns, from)
                {
                    let mut arguments = vec![value, jsast::num(size as f64), dag];
                    if *signed {
                        arguments.push(Expr::Bool(true));
                    }
                    return Some(shim_call(ShimHelper::PodByteView, arguments));
                }
            }
        }
        if let Some(elem_cast) =
            self.cast_pod_elem_aggregate_ptr(from, to, from_size, to_size, &value, allow_temp)
        {
            return Some(elem_cast);
        }
        if let Some(reprojected) = self.reproject_to_field(from, to, &value, depth) {
            return Some(reprojected);
        }
        if to_size > 1 || table.is_indirect(to) {
            if let Some(key) = self.zero_offset_field(from, to) {
                return Some(shim_call(
                    ShimHelper::Prefix,
                    vec![
                        value,
                        self.field_key_expr(key),
                        jsast::num(from_size as f64),
                    ],
                ));
            }
        }
        if let Some(key) = self.zero_offset_field(to, from) {
            if from_size == 1 && !table.is_indirect(from) && to_size > 1 {
                let fallback = self.unscale_byte_ptr_to(
                    from_pointee,
                    to_pointee,
                    to,
                    to_size,
                    jsast::id("$p"),
                );
                return Some(shim_call(
                    ShimHelper::PodUnprojectOr,
                    vec![
                        value,
                        self.field_key_expr(key),
                        jsast::arrow(vec!["$p".to_owned()], fallback),
                    ],
                ));
            }
            return Some(shim_call(
                ShimHelper::Unproject,
                vec![value, self.field_key_expr(key)],
            ));
        }
        // Multi-level offset-0 layout-prefix cast (structs/tuples and nested arrays) for non-byte
        // or indirect targets, keeping `*mut StructWithByteArray -> *mut u8` on `__rt.scale` so
        // allocator/dealloc provenance on heap blocks stays intact.
        if to_size > 1 || table.is_indirect(to) {
            if let Some(projected) = self.cast_offset0_prefix(from, to, &value, depth) {
                return Some(projected);
            }
        }
        // Homogeneous-byte struct -> `[u8/i8; N]` (equal-size uses `pod_byte_array_view`,
        // unequal-size such as `time::Digits` (16B) -> `[MaybeUninit<u8>; 9]` in dev windows
        // `pod_byte_view` to `length`), and equal-size homogeneous-element struct -> `[T; N]`
        // (`generic-array` casting `*const GenericArray<i32, U4> -> *const [i32; 4]`).
        if from_size > 0 {
            if let Some(TypeKind::Array { element, length }) = value::kind(table, to) {
                let elem_ty = table.peeled(*element);
                if let Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) = value::kind(table, elem_ty)
                {
                    if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                        super::pod_codec::classify_pod_byte_dag(table, self.interns, from)
                    {
                        if from_size == to_size || !self.byte_views.elide_scale_scalar() {
                            let mut arguments = vec![value, jsast::num(size as f64), dag];
                            if *signed {
                                arguments.push(Expr::Bool(true));
                            }
                            if from_size == to_size {
                                return Some(shim_call(ShimHelper::PodByteArrayView, arguments));
                            }
                            let byte_view =
                                SlotExpr::from_expr(shim_call(ShimHelper::PodByteView, arguments));
                            return Some(byte_view.into_pod_window(Some(*length)).into_expr());
                        }
                    }
                }
                if from_size == to_size {
                    if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
                        table,
                        self.interns,
                        from,
                        elem_ty,
                        false,
                    ) {
                        if count == *length {
                            return Some(shim_call(
                                ShimHelper::PodElemArrayView,
                                vec![value, jsast::num(count as f64), dag],
                            ));
                        }
                    }
                }
            }
        }
        // Equal-size POD pointer view when JS indirection shapes differ (e.g. `*const Identifier`
        // -> `*const NonZero<u64>` or `*const Pair` -> `*const u32`).
        if from_size == to_size && from_size > 0 {
            if let Some(read_arrow) = super::pod_codec::pod_transmute_arrow(self, from, to, true) {
                let write_arrow = super::pod_codec::pod_transmute_arrow(self, to, from, true)
                    .unwrap_or_else(jsast::null);
                return Some(shim_call(
                    ShimHelper::PodView,
                    vec![value, read_arrow, write_arrow],
                ));
            }
        }
        if to_size == 1 && !table.is_indirect(to) {
            if let Some(TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            }) = value::kind(table, to)
            {
                if self.scalar_view_kind(from_pointee).is_some()
                    && self.is_local_scalar_byte_copy_cast_input(&value)
                {
                    return Some(jsast::undefined());
                }
                if !self.byte_views.elide_scale_scalar() {
                    if let Some(kind) = self.scalar_view_kind(from_pointee) {
                        return Some(
                            SlotExpr::from_expr(value)
                                .scale_scalar(from_size, kind, *signed)
                                .into_expr(),
                        );
                    }
                    if let Some((
                        super::pod_codec::PodByteKind::MixedBytePtr
                        | super::pod_codec::PodByteKind::PodScalars,
                        size,
                        dag,
                    )) = super::pod_codec::classify_pod_byte_dag(table, self.interns, from)
                    {
                        let mut arguments = vec![value, jsast::num(size as f64), dag];
                        if *signed {
                            arguments.push(Expr::Bool(true));
                        }
                        return Some(shim_call(ShimHelper::PodByteView, arguments));
                    }
                }
            }
            if self.opts.is_optimized()
                && !table.crosses_transparent_union(from_pointee)
                && self.all_scale_casts_flow_only_to_dealloc(from, to)
            {
                return Some(value);
            }
            let clone_arg = self.non_scalar_clone_arg(from_pointee);
            let field_map = if !self.byte_views.elide_scale_scalar() {
                self.aggregate_field_layout(from)
                    .map(|fm| self.hoist_ptr_const("$fm", fm))
            } else {
                None
            };
            return Some(
                SlotExpr::from_expr(value)
                    .scale(from_size, clone_arg, field_map)
                    .into_expr(),
            );
        }
        if from_size == 1 && !table.is_indirect(from) {
            return Some(self.cast_byte_ptr_to_aggregate(
                from_pointee,
                from,
                to_pointee,
                to,
                to_size,
                ScaledSlotExpr::from_expr(value),
            ));
        }
        // Container-of / `Arc::from_raw` / `Rc::from_raw` / `Weak::from_raw`: casting a pointer
        // backed off by `byte_sub(offset_of!(To, field))` from `*const Field` to `*mut To`.
        let rev_fields = self.nonzero_offset_fields(to, Some(from));
        if !rev_fields.is_empty() {
            let pairs = self.field_offset_pairs_expr(&rev_fields);
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return Some(shim_call(ShimHelper::UnprojectField, vec![value, pairs]));
        }
        // Distinct-size multi-byte POD re-striding inside `core::slice::align_to` / `align_to_mut`
        // (e.g. `*const U64 -> *const U64U64U32`). Scoped to `core/src/slice/mod.rs` origins so
        // arbitrary user size-changing struct pointer puns (`Pair -> Triple` in `zombie_reachable`)
        // remain compile-time zombies and all byte-view / `as_chunks` guards stay unchanged.
        if from_size > 1
            && to_size > 1
            && from_size != to_size
            && self.is_slice_align_to_origin()
            && !matches!(value::kind(table, from), Some(TypeKind::Array { .. }))
            && !matches!(value::kind(table, to), Some(TypeKind::Array { .. }))
        {
            if let (Some((pack_from, unpack_from)), Some((pack_to, unpack_to))) = (
                super::pod_codec::pod_pack_unpack_arrows(self, from),
                super::pod_codec::pod_pack_unpack_arrows(self, to),
            ) {
                return Some(shim_call(
                    ShimHelper::PodStrideView,
                    vec![
                        value,
                        jsast::num(from_size as f64),
                        jsast::num(to_size as f64),
                        pack_from,
                        unpack_to,
                        pack_to,
                        unpack_from,
                    ],
                ));
            }
        }
        None
    }

    /// Whether `value` is the pointer input to a verified `LocalScalarByteCopy` cast (every
    /// `BorrowView`/`RawView` of that local scalar cell flows solely into verified
    /// `copy_nonoverlapping` sites lowered inline by `intrinsics.rs`), so this cast can emit
    /// droppable `undefined` instead of `__rt.scale_scalar`/`__rt.scale`.
    fn is_local_scalar_byte_copy_cast_input(&self, value: &Expr) -> bool {
        let candidate_cell: Option<CellId> = if let Some(slot) =
            parse_slot_literal(value).filter(|slot| matches!(slot.kind, SlotLiteralKind::Plain))
        {
            match (slot.buf, slot.off) {
                (Expr::Ident(cell_name), o) if is_zero_num(o) => self
                    .plan
                    .cell_names
                    .iter()
                    .find_map(|(&cell, name)| (name == cell_name).then_some(cell)),
                _ => None,
            }
        } else if let Expr::Ident(var_name) = value {
            let val_id = self
                .plan
                .names
                .iter()
                .find_map(|(&v, name)| (name == var_name).then_some(v));
            val_id.and_then(|start| {
                let mut cur = start;
                let mut seen = std::collections::BTreeSet::new();
                while seen.insert(cur) {
                    let op = self.def_of(cur)?;
                    match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) | OpKind::Cast { v, .. } => cur = *v,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        } if path.is_empty() => return Some(*cell),
                        _ => return None,
                    }
                }
                None
            })
        } else {
            None
        };
        let Some(cell) = candidate_cell else {
            return false;
        };
        crate::analysis::byte_views::find_local_scalar_byte_copies(self.func, self.interns)
            .iter()
            .any(|copy| copy.cell == cell)
    }

    /// Hoists a pure constant metadata array (`note_prefix` chain, `unproject_field` pairs, or
    /// `scale` field map) into a shared module-level `const` when linking a full program, avoiding
    /// per-call array allocations and enabling reference-equality fast paths in `note_prefix`.
    fn cast_byte_ptr_to_aggregate(
        &mut self,
        from_pointee: TypeId,
        from: TypeId,
        to_pointee: TypeId,
        to: TypeId,
        to_size: u64,
        value: ScaledSlotExpr,
    ) -> Expr {
        let table = self.table;
        if self.opts.is_optimized()
            && !table.crosses_transparent_union(from_pointee)
            && scalar_int_le_spec(table, to).is_some()
            && matches!(
                value::kind(table, from),
                Some(TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                })
            )
            && self.all_unscale_scalar_casts_are_intrinsic_access(from, to)
        {
            return jsast::undefined();
        }
        let fresh_non_zeroed_whole_store = self.opts.is_optimized()
            && !table.crosses_transparent_union(from_pointee)
            && self.all_unscale_casts_fresh_non_zeroed_whole_store(from, to);
        let unscaled = self.unscale_byte_ptr_to_inner(
            from_pointee,
            to_pointee,
            to,
            to_size,
            value.clone(),
            fresh_non_zeroed_whole_store,
        );
        if fresh_non_zeroed_whole_store
            || (self.opts.is_optimized() && self.is_definitely_number_expr(value.as_expr()))
        {
            return unscaled.into_expr();
        }
        // Pass `None` so `-O`-folded `(ptr as *const u8).sub(offset) as *mut Container`
        // (where the intermediate `*const Field` cast was folded away) still recovers the
        // enclosing container when `_extract_field_back` matches a live field-offset pointer.
        let rev_fields = self.nonzero_offset_fields(to, None);
        if !rev_fields.is_empty() {
            let fallback =
                self.unscale_byte_ptr_to(from_pointee, to_pointee, to, to_size, jsast::id("$p"));
            let fallback_fn =
                self.hoist_ptr_const("$uf", jsast::arrow(vec!["$p".to_owned()], fallback));
            let pairs = self.field_offset_pairs_expr(&rev_fields);
            let pairs = self.hoist_ptr_const("$fp", pairs);
            return shim_call(
                ShimHelper::UnprojectFieldOr,
                vec![value.into_expr(), pairs, fallback_fn],
            );
        }
        unscaled.into_expr()
    }

    fn hoist_ptr_const(&mut self, prefix: &str, expr: Expr) -> Expr {
        if self.items.is_empty() || !self.opts.is_optimized() {
            return expr;
        }
        let key = jsast::expr_to_string(&expr);
        let name = super::constant::hoisted_name(prefix, &key);
        self.state
            .hoisted_consts
            .entry(rcgjs_object::item::JsName::new(name.clone()))
            .or_insert(expr);
        jsast::id(name)
    }

    /// Resolves an `Expr::Ident` to its unique SSA JIR `ValueId` when it is not shared across
    /// multiple SSA values, cell locals, or copy temps.
    fn unique_ssa_ident_value(&self, ident: &str) -> Option<mires_jir_ssa::repr::ValueId> {
        let mut found: Option<mires_jir_ssa::repr::ValueId> = None;
        for (&val, name) in &self.plan.names {
            if name == ident {
                if found.is_some() {
                    return None;
                }
                found = Some(val);
            }
        }
        let val = found?;
        if self.plan.cell_names.values().any(|n| n == ident)
            || self.plan.copy_temps.iter().any(|n| n == ident)
        {
            return None;
        }
        Some(val)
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
            Expr::RawNum(s) => s == "0",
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

    fn is_definitely_number_expr(&self, expr: &Expr) -> bool {
        if is_definitely_number_expr(expr) {
            return true;
        }
        if let Expr::Ident(name) = expr {
            return self
                .unique_ssa_ident_value(name)
                .is_some_and(|v| self.is_definitely_number_value(v));
        }
        false
    }

    /// True iff `self.func` contains at least one `*const/mut T -> *const/mut u8|i8` cast
    /// matching `(from_peeled, to_peeled)` and EVERY such cast flows exclusively into `dealloc` /
    /// `TypedDealloc` / `TypedDeallocRaw` / `__rust_dealloc` (where `__rt.dealloc` unwraps the
    /// backing heap block directly and never observes element scale or field-map metadata).
    fn all_scale_casts_flow_only_to_dealloc(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.scale_casts_dealloc_only.get(&key) {
            return cached;
        }
        let ok = env.compute_scale_casts_flow_only_to_dealloc(idx, from_peeled, to_peeled);
        idx.scale_casts_dealloc_only.insert(key, ok);
        ok
    }

    /// True iff `self.func` contains at least one `*mut u8 -> *mut T` cast matching
    /// `(from_peeled, to_peeled)` and EVERY such cast:
    /// 1. Consumes a proven fresh, non-zeroed allocation (so it can never be a field-offset
    ///    sub-pointer or a zeroed block); and
    /// 2. Is immediately overwritten in the same block by a whole-value `StoreThrough` of `to_peeled`
    ///    before any read, projection, call, or escape of the cast result.
    ///
    /// When true, `unproject_field_or` and the uninitialized dummy shell `mk` in `unscale` are
    /// both provably unnecessary, eliminating double `_put` + `overwrite` on `Box::new`.
    fn all_unscale_casts_fresh_non_zeroed_whole_store(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.unscale_fresh_whole_store.get(&key) {
            return cached;
        }
        let ok =
            env.compute_unscale_casts_fresh_non_zeroed_whole_store(idx, from_peeled, to_peeled);
        idx.unscale_fresh_whole_store.insert(key, ok);
        ok
    }

    /// True iff `self.func` contains at least one `*const/mut u8|i8 -> *const/mut Int` cast
    /// matching `(from_peeled, to_peeled)` and EVERY such cast is consumed solely by a single-access
    /// read/write intrinsic (`read_via_copy`/`write_via_move`/volatile/unaligned siblings) whose
    /// source byte pointer is safe to read at the intrinsic site without duplicating side effects.
    pub(super) fn all_unscale_scalar_casts_are_intrinsic_access(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self
            .state
            .ptr_use_index
            .get_or_insert_with(|| PtrUseIndex::build(env.func, env.table, env.interns));
        if let Some(&cached) = idx.unscale_scalar_intrinsic.get(&key) {
            return cached;
        }
        if !idx.ptr_casts.contains_key(&key) {
            idx.unscale_scalar_intrinsic.insert(key, false);
            return false;
        }
        let direct_ref_copy_eligible = {
            let heap = env.heap();
            heap.typed_heap_enabled
                && !heap.non_rc_raw_alloc_reachable
                && !env.byte_views.raw_byte_derefs()
                && env.byte_views.elide_scale_scalar()
        };
        let direct_ref_copy_set = direct_ref_copy_eligible.then(|| {
            &*self.state.direct_ref_copy_casts.get_or_insert_with(|| {
                crate::analysis::heap::direct_ref_copy_one_casts(env.func, env.table, env.interns)
            })
        });
        let ok = env.compute_unscale_scalar_casts_are_intrinsic_access(
            idx,
            from_peeled,
            to_peeled,
            direct_ref_copy_set,
        );
        idx.unscale_scalar_intrinsic.insert(key, ok);
        ok
    }

    /// Entry point for single-access scalar deref reads (`place.rs::read_place` / `deref_read`):
    /// lowers inline `__rt.unscale_scalar(src, size, mk, "u16"|"i16"|"u32"|"i32"|"u64"|"i64"[, tfp])`
    /// reads to guarded bitwise LE loads on flat byte buffers before falling back to
    /// [`slot_element_unwrapped`].
    #[allow(
        dead_code,
        reason = "cross-track hook ready for place.rs::read_place; also exercised directly by unit tests"
    )]
    pub(super) fn slot_element_read_scalar(&mut self, pointer: Expr) -> Expr {
        if self.opts.is_optimized() {
            if let Some(inlined) = self.try_inline_unscale_scalar_read_from_ast(&pointer) {
                return inlined;
            }
        }
        slot_element_unwrapped(self, pointer)
    }

    /// Rewrites a syntactic `__rt.unscale_scalar(src, size, mk, kind[, tfp])` read using the
    /// scalar kind tag in `args[3]` (`"u16"`, `"i16"`, `"u32"`, `"i32"`, `"u64"`, `"i64"`).
    fn try_inline_unscale_scalar_read_from_ast(&mut self, pointer: &Expr) -> Option<Expr> {
        let Expr::Call(callee, args) = pointer else {
            return None;
        };
        if match_shim_member(callee) != Some(ShimHelper::UnscaleScalar)
            || !(4..=5).contains(&args.len())
        {
            return None;
        }
        let Some(Expr::Str(kind)) = args[3].as_value() else {
            return None;
        };
        let (signed, bits) = match kind.as_str() {
            "u16" => (false, 16u32),
            "i16" => (true, 16u32),
            "u32" => (false, 32u32),
            "i32" => (true, 32u32),
            "u64" => (false, 64u32),
            "i64" => (true, 64u32),
            _ => return None,
        };
        let width = u64::from(bits / 8);
        if args[1].as_value() != Some(&jsast::num(width as f64)) {
            return None;
        }
        self.emit_inline_unscale_scalar_read(args, signed, bits, width)
    }

    /// Rewrites a single-access deref read of `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// on `u16|i16|u32|i32|u64|i64` to an inline bitwise LE load on flat byte buffers, falling
    /// back to `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
    fn try_inline_unscale_scalar_read(&mut self, pointee: TypeId, pointer: &Expr) -> Option<Expr> {
        let (signed, bits) = scalar_int_le_spec(self.table, pointee)?;
        let width = u64::from(bits / 8);
        let Expr::Call(callee, args) = pointer else {
            return None;
        };
        if match_shim_member(callee) != Some(ShimHelper::UnscaleScalar)
            || !(4..=5).contains(&args.len())
        {
            return None;
        }
        if args[1].as_value() != Some(&jsast::num(width as f64)) {
            return None;
        }
        self.emit_inline_unscale_scalar_read(args, signed, bits, width)
    }

    fn emit_inline_unscale_scalar_read(
        &mut self,
        args: &[jsast::ArgOrElem],
        signed: bool,
        bits: u32,
        width: u64,
    ) -> Option<Expr> {
        let mut fb_args = args
            .iter()
            .map(|arg| arg.as_value().cloned())
            .collect::<Option<Vec<Expr>>>()?;
        let src_expr = fb_args[0].clone();
        let mut seq = Vec::new();
        let p = if matches!(src_expr, Expr::Ident(_)) {
            src_expr
        } else {
            let (bind_p, id_p) = self.temp(src_expr);
            if let Stmt::ExprStmt(e) = bind_p {
                seq.push(e);
            }
            id_p
        };
        fb_args[0] = p.clone();
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard = flat_byte_buf_guard(self, &p, &buf_var, &off_var, width, true);
        let fast = match bits {
            16 | 32 => le_byte_load_32(&buf_id, &off_id, 0, bits, signed, true, false),
            64 => {
                let (lo, hi) = le_byte_load_64_pair(&buf_id, &off_id, true);
                super::i64_pair::pack_bigint(signed, lo, hi)
            }
            _ => return None,
        };
        let slow = SlotExpr::from_expr(shim_call(ShimHelper::UnscaleScalar, fb_args)).read(self);
        Some(sequenced_vec(seq, jsast::cond(guard, fast, slow)))
    }

    /// Rewrites a single-access deref write through `__rt.unscale_scalar(src, size, mk, kind[, tfp])`
    /// on `u16|i16|u32|i32|u64|i64` to inline bitwise LE byte stores on flat byte buffers, falling
    /// back to `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
    pub(super) fn try_inline_unscale_scalar_write(
        &mut self,
        pointee: TypeId,
        pointer: &Expr,
        value: &Expr,
    ) -> Option<Vec<Stmt>> {
        let (_signed, bits) = scalar_int_le_spec(self.table, pointee)?;
        let width = u64::from(bits / 8);
        let Expr::Call(callee, args) = pointer else {
            return None;
        };
        if match_shim_member(callee) != Some(ShimHelper::UnscaleScalar)
            || !(4..=5).contains(&args.len())
        {
            return None;
        }
        if args[1].as_value() != Some(&jsast::num(width as f64)) {
            return None;
        }
        let mut fb_args = args
            .iter()
            .map(|arg| arg.as_value().cloned())
            .collect::<Option<Vec<Expr>>>()?;
        let mut stmts = Vec::new();
        let src_expr = fb_args[0].clone();
        let p = if matches!(src_expr, Expr::Ident(_)) {
            src_expr
        } else {
            let (bp, id_p) = self.temp(src_expr);
            stmts.push(bp);
            id_p
        };
        let v = if matches!(value, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
            value.clone()
        } else {
            let (bv, id_v) = self.temp(value.clone());
            stmts.push(bv);
            id_v
        };
        fb_args[0] = p.clone();
        let buf_var = self.alloc_temp();
        let off_var = self.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        // `try_inline_unscale_scalar_write` operates on lowered AST without the source pointer's
        // `u8` vs `i8` JIR type, so only fast-path `Uint8Array` (unsigned 0..255); `intrinsics.rs`
        // handles both `Uint8Array`, `Int8Array`, and plain JS `Array` with exact `from_signed`.
        let guard = flat_u8_ta_guard(self, &p, &buf_var, &off_var, width);
        let fast = if bits == 64 {
            let (lo_e, hi_e) = super::i64_pair::unpack_bigint_exprs(v.clone());
            let (bl, lo_id) = self.temp(lo_e);
            let (bh, hi_id) = self.temp(hi_e);
            let mut body = vec![bl, bh];
            body.extend(le_byte_store_stmts(
                &buf_id,
                &off_id,
                &lo_id,
                Some(&hi_id),
                8,
                false,
            ));
            body
        } else {
            le_byte_store_stmts(&buf_id, &off_id, &v, None, width, false)
        };
        let (mut slow, target) =
            SlotExpr::from_expr(shim_call(ShimHelper::UnscaleScalar, fb_args)).element_target(self);
        slow.push(jsast::assign_stmt(target, v));
        stmts.push(jsast::if_else(guard, fast, slow));
        Some(stmts)
    }

    /// Lowers a raw array pointer (`*const/mut [E; N]`) to a JS array reference (`&[E; N]` /
    /// `&mut [E; N]`). When `opts.is_optimized()`, `!byte_views.raw_byte_derefs`, `E` is a
    /// TypedArray-eligible scalar, and every `&[E; N]` reference in `self.func` is provably
    /// identity-free (never observed by `ptr_eq`, `addr`, `offset_from`, or escaping calls),
    /// emits a zero-Proxy `buf.subarray(off, off + N)` fast path with `__rt.array_ref` fallback.
    pub(super) fn raw_array_to_ref(
        &mut self,
        pointee: TypeId,
        element: TypeId,
        length: u64,
        raw: Expr,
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
        let Some((ctor, _)) = super::rvalue::typed_array_ctor(self.table, element) else {
            return fallback_args(raw);
        };
        if !self.all_array_refs_identity_free(pointee) {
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

    /// Fail-closed intra-function check: returns `true` iff `self.func` constructs at least one
    /// chunk slice of `slice_pointee` (`[[E; N]]`) and EVERY such chunk slice stays strictly
    /// within `$l` / `$w`-aware element-pointer operations (never direct `Proj::Index`,
    /// `Proj::Subslice`, `slice_get_unchecked`, `ptr_offset_from`, or escaping calls/returns).
    fn all_chunk_slices_stay_windowed(&mut self, slice_pointee: TypeId, arr_ty: TypeId) -> bool {
        let target_slice = self.table.peeled(slice_pointee);
        let target_arr = self.table.peeled(arr_ty);
        let key = (target_slice, target_arr);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.chunk_slices_windowed.get(&key) {
            return cached;
        }
        let ok = env.compute_chunk_slices_stay_windowed(idx, target_slice, target_arr);
        idx.chunk_slices_windowed.insert(key, ok);
        ok
    }

    /// Fail-closed intra-function check: returns `true` iff `self.func` produces at least one
    /// `&[E; N]` / `&mut [E; N]` from a raw pointer (`BorrowView([Deref])` or `Transmute`) and
    /// EVERY such reference only reads/writes elements locally without ever escaping to a call,
    /// return, raw pointer cast, address exposure, or pointer comparison (`ptr_eq` / `addr`).
    fn all_array_refs_identity_free(&mut self, arr_ty: TypeId) -> bool {
        let target_arr = self.table.peeled(arr_ty);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.array_refs_identity_free.get(&target_arr) {
            return cached;
        }
        let ok = env.compute_array_refs_identity_free(idx, target_arr);
        idx.array_refs_identity_free.insert(target_arr, ok);
        ok
    }
}

/// Location of a single op within `Func::blocks` (`func.blocks[block].op(op_idx as usize)`).
#[derive(Clone, Copy, Debug)]
struct OpLoc {
    block: RBlockId,
    op_idx: u32,
}

/// Lifetime-free SSA use site recorded in [`PtrUseIndex`].
#[derive(Clone, Copy, Debug)]
enum StoredUseSite {
    Op(OpLoc),
    EdgeArg(ValueId),
    Escape,
}

/// Resolved SSA use site yielded when querying [`PtrUseIndex::uses_of`].
enum PtrUseSite<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Escape,
}

/// Lazily-built O(N) per-function SSA use and pointer-cast seed index cached on [`EmitState`].
///
/// Built once on the first pointer cast/slice analysis in a function, avoiding repeated O(N²)
/// full-function scans across `all_scale_casts_flow_only_to_dealloc`,
/// `all_unscale_casts_fresh_non_zeroed_whole_store`, `all_unscale_scalar_casts_are_intrinsic_access`,
/// `all_chunk_slices_stay_windowed`, and `all_array_refs_identity_free`.
pub(super) struct PtrUseIndex {
    uses: IndexVec<ValueId, Vec<StoredUseSite>>,
    ptr_casts: BTreeMap<(TypeId, TypeId), Vec<OpLoc>>,
    slice_ctors: BTreeMap<TypeId, Vec<ValueId>>,
    raw_array_refs: BTreeMap<TypeId, Vec<ValueId>>,
    scale_casts_dealloc_only: BTreeMap<(TypeId, TypeId), bool>,
    unscale_fresh_whole_store: BTreeMap<(TypeId, TypeId), bool>,
    unscale_scalar_intrinsic: BTreeMap<(TypeId, TypeId), bool>,
    chunk_slices_windowed: BTreeMap<(TypeId, TypeId), bool>,
    array_refs_identity_free: BTreeMap<TypeId, bool>,
}

impl PtrUseIndex {
    pub(super) fn build(func: &Func, table: &TypeTable, interns: &Interns) -> Self {
        let block_params: BTreeMap<RBlockId, &[ValueId]> = func
            .blocks
            .iter_enumerated()
            .map(|(id, b)| (id, b.params.as_slice()))
            .collect();
        let mut uses: IndexVec<ValueId, Vec<StoredUseSite>> =
            IndexVec::from_fn(func.values.len(), |_| Vec::new());
        let mut ptr_casts: BTreeMap<(TypeId, TypeId), Vec<OpLoc>> = BTreeMap::new();
        let mut slice_ctors: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();
        let mut raw_array_refs: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();

        for (blk_idx, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                let loc = OpLoc {
                    block: blk_idx,
                    op_idx: op_idx as u32,
                };
                for used in op.kind.uses() {
                    uses[used].push(StoredUseSite::Op(loc));
                }
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Cast {
                        kind:
                            kind
                            @ (CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute),
                        from,
                        to,
                        ..
                    } => {
                        let peeled_from = table.peeled(*from);
                        let peeled_to = table.peeled(*to);
                        if let (Some(fp), Some(tp)) = (
                            value::pointee_of(table, peeled_from),
                            value::pointee_of(table, peeled_to),
                        ) {
                            ptr_casts
                                .entry((table.peeled(fp), table.peeled(tp)))
                                .or_default()
                                .push(loc);
                        }
                        if *kind == CastKind::Transmute && value::is_raw(table, peeled_from) {
                            let res_ty = table.peeled(func.values[res].ty);
                            if matches!(
                                value::kind(table, res_ty),
                                Some(TypeKind::Reference { .. })
                            ) {
                                if let Some(p) = value::pointee_of(table, res_ty) {
                                    raw_array_refs.entry(table.peeled(p)).or_default().push(res);
                                }
                            }
                        }
                    }
                    OpKind::SliceView { .. } => {
                        if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                            slice_ctors.entry(table.peeled(p)).or_default().push(res);
                        }
                    }
                    OpKind::Intrinsic { name, .. }
                        if interns.str(*name) == Some("aggregate_raw_ptr") =>
                    {
                        if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                            slice_ctors.entry(table.peeled(p)).or_default().push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(_),
                        path,
                        ..
                    } if matches!(path.first(), Some(Proj::Deref)) => {
                        let res_ty = table.peeled(func.values[res].ty);
                        if matches!(value::kind(table, res_ty), Some(TypeKind::Reference { .. })) {
                            if let Some(p) = value::pointee_of(table, res_ty) {
                                raw_array_refs.entry(table.peeled(p)).or_default().push(res);
                            }
                        }
                    }
                    _ => {}
                }
            }
            match &block.term {
                mires_jir_ssa::repr::RTerm::Return(Some(v))
                | mires_jir_ssa::repr::RTerm::Throw(Some(v)) => {
                    uses[*v].push(StoredUseSite::Escape);
                }
                mires_jir_ssa::repr::RTerm::Return(None)
                | mires_jir_ssa::repr::RTerm::Throw(None)
                | mires_jir_ssa::repr::RTerm::Unreachable => {}
                mires_jir_ssa::repr::RTerm::Switch { scrut, .. } => {
                    uses[*scrut].push(StoredUseSite::Escape);
                    record_term_edge_uses(&block.term, &block_params, &mut uses);
                }
                mires_jir_ssa::repr::RTerm::Goto(..)
                | mires_jir_ssa::repr::RTerm::Invoke { .. } => {
                    record_term_edge_uses(&block.term, &block_params, &mut uses);
                }
            }
        }

        Self {
            uses,
            ptr_casts,
            slice_ctors,
            raw_array_refs,
            scale_casts_dealloc_only: BTreeMap::new(),
            unscale_fresh_whole_store: BTreeMap::new(),
            unscale_scalar_intrinsic: BTreeMap::new(),
            chunk_slices_windowed: BTreeMap::new(),
            array_refs_identity_free: BTreeMap::new(),
        }
    }

    fn op<'a>(&self, func: &'a Func, loc: OpLoc) -> &'a Op {
        func.blocks[loc.block]
            .op(loc.op_idx as usize)
            .expect("indexed op loc")
    }

    fn uses_of<'a>(
        &'a self,
        func: &'a Func,
        v: ValueId,
    ) -> impl Iterator<Item = PtrUseSite<'a>> + 'a {
        self.uses[v].iter().map(move |site| match *site {
            StoredUseSite::Op(loc) => PtrUseSite::Op(self.op(func, loc)),
            StoredUseSite::EdgeArg(param) => PtrUseSite::EdgeArg(param),
            StoredUseSite::Escape => PtrUseSite::Escape,
        })
    }
}

fn record_term_edge_uses(
    term: &mires_jir_ssa::repr::RTerm,
    block_params: &BTreeMap<RBlockId, &[ValueId]>,
    uses: &mut IndexVec<ValueId, Vec<StoredUseSite>>,
) {
    for (target, args) in term.edges() {
        let params = block_params.get(&target).copied().unwrap_or(&[]);
        for (idx, arg) in args.iter().enumerate() {
            if let Some(&param) = params.get(idx) {
                uses[*arg].push(StoredUseSite::EdgeArg(param));
            } else {
                uses[*arg].push(StoredUseSite::Escape);
            }
        }
    }
}

impl<'a> LowerEnv<'a> {
    fn is_dealloc_call_target(&self, callee: &RCallee, semantic: &CallSemantic) -> bool {
        if matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw
            )
        ) {
            return true;
        }
        match callee {
            RCallee::Runtime { member, .. } => self.interns.str(*member) == Some("dealloc"),
            RCallee::Direct { item, link_name } => {
                if self.items.get(item).is_some_and(|e| {
                    matches!(
                        e.standard,
                        Some(StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw)
                    )
                }) {
                    return true;
                }
                self.interns
                    .str(*link_name)
                    .is_some_and(|n| n.ends_with("__rust_dealloc"))
            }
            _ => false,
        }
    }

    fn compute_scale_casts_flow_only_to_dealloc(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(locs) = index.ptr_casts.get(&(from_peeled, to_peeled)) else {
            return false;
        };
        let mut seeds = Vec::with_capacity(locs.len());
        for &loc in locs {
            let op = index.op(func, loc);
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { from, to, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            let from_form = table
                .get(table.peeled(*from))
                .and_then(|d| d.js.pointer_form);
            let to_form = table.get(table.peeled(*to)).and_then(|d| d.js.pointer_form);
            if !matches!(from_form, Some(PointerForm::Slot | PointerForm::FatSlice))
                || !matches!(to_form, Some(PointerForm::Slot | PointerForm::FatSlice))
            {
                return false;
            }
            seeds.push(res);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds;
        let mut saw_dealloc = false;
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_of(func, cur) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return false,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Transmute
                                | CastKind::Subtype,
                            from,
                            to,
                            ..
                        } => {
                            let from_form = table
                                .get(table.peeled(*from))
                                .and_then(|d| d.js.pointer_form);
                            let to_form =
                                table.get(table.peeled(*to)).and_then(|d| d.js.pointer_form);
                            if !matches!(from_form, Some(PointerForm::Slot | PointerForm::FatSlice))
                                || !matches!(
                                    to_form,
                                    Some(PointerForm::Slot | PointerForm::FatSlice)
                                )
                            {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Aggregate { fields, .. } => {
                            let non_zst_count = fields
                                .iter()
                                .filter(|&&f| !table.is_zst(func.values[f].ty))
                                .count();
                            if non_zst_count != 1 {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Discriminant(v) if *v == cur => {}
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } if self.is_dealloc_call_target(callee, semantic)
                            && args.first() == Some(&cur)
                            && !args[1..].contains(&cur) =>
                        {
                            saw_dealloc = true;
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    },
                }
            }
        }
        saw_dealloc
    }

    fn const_scalar_zero(&self, mut v: ValueId) -> bool {
        for _ in 0..6 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar {
                    bits: 0, ..
                }) => {
                    return true;
                }
                _ => return false,
            }
        }
        false
    }

    /// True iff `v` traces directly back to a proven fresh, non-zeroed heap allocation (such as
    /// `alloc_impl_runtime(size, align, false)` or `__rust_alloc`) with zero pointer inputs, so
    /// the returned pointer is never a field-offset sub-pointer and never a zeroed block.
    fn is_proven_fresh_non_zeroed_alloc(&self, mut v: ValueId) -> bool {
        let table = self.table;
        for _ in 0..16 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    ..
                }
                | OpKind::Field { base: src, .. }
                | OpKind::SliceView { ptr: src, .. } => v = *src,
                OpKind::Aggregate { fields, .. } => {
                    let mut non_zst = fields
                        .iter()
                        .copied()
                        .filter(|&f| !table.is_zst(self.func.values[f].ty));
                    let Some(only) = non_zst.next() else {
                        return false;
                    };
                    if non_zst.next().is_some() {
                        return false;
                    }
                    v = only;
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if !semantic.is_host() => match callee {
                    RCallee::Runtime { member, .. } => {
                        return self.interns.str(*member) == Some("alloc");
                    }
                    RCallee::Direct { link_name, .. } => {
                        let Some(name) = self.interns.str(*link_name) else {
                            return false;
                        };
                        if name.ends_with("__rust_alloc")
                            && !name.ends_with("__rust_alloc_zeroed")
                            && !name.contains("error_handler")
                        {
                            return true;
                        }
                        if is_alloc_impl_link_name(name) {
                            // Every arg must be scalar/layout/ZST (no pointers) and any `bool`
                            // `zeroed` flag must be constant `false` (0).
                            let mut saw_zeroed_false = false;
                            for &arg in args {
                                let arg_ty = table.peeled(self.func.values[arg].ty);
                                match value::kind(table, arg_ty) {
                                    Some(TypeKind::Bool) => {
                                        if !self.const_scalar_zero(arg) {
                                            return false;
                                        }
                                        saw_zeroed_false = true;
                                    }
                                    Some(TypeKind::Integer { .. }) => {}
                                    _ if table.is_zst(arg_ty) => {}
                                    Some(TypeKind::Adt {
                                        kind: AdtKind::Enum { variants, .. },
                                        ..
                                    }) if variants.iter().all(|v| v.fields.is_empty()) => {}
                                    Some(TypeKind::Adt {
                                        kind: AdtKind::Struct { fields, .. },
                                        ..
                                    }) if fields.iter().all(|f| {
                                        let ft = table.peeled(f.ty);
                                        matches!(
                                            value::kind(table, ft),
                                            Some(TypeKind::Integer { .. })
                                        ) || table.is_zst(ft)
                                    }) => {}
                                    _ => return false,
                                }
                            }
                            return saw_zeroed_false;
                        }
                        return false;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    fn compute_unscale_casts_fresh_non_zeroed_whole_store(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(locs) = index.ptr_casts.get(&(from_peeled, to_peeled)) else {
            return false;
        };
        let mut saw_cast = false;
        for &loc in locs {
            let block = &func.blocks[loc.block];
            let op_idx = loc.op_idx as usize;
            let Some(op) = block.plain_ops.get(op_idx) else {
                continue;
            };
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { v, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            saw_cast = true;
            if !self.is_proven_fresh_non_zeroed_alloc(*v) {
                return false;
            }
            let mut aliases = std::collections::BTreeSet::new();
            aliases.insert(res);
            let mut found_whole_store = false;
            for next_op in &block.plain_ops[op_idx + 1..] {
                match &next_op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Transmute
                            | CastKind::Subtype,
                        v: src,
                        ..
                    } if aliases.contains(src) => {
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::Aggregate { fields, .. }
                        if fields.iter().any(|f| aliases.contains(f)) =>
                    {
                        let non_zst_count = fields
                            .iter()
                            .filter(|&&f| !table.is_zst(func.values[f].ty))
                            .count();
                        if non_zst_count != 1 {
                            return false;
                        }
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::Field { base, .. } if aliases.contains(base) => {
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: true,
                    } if aliases.contains(src)
                        && (path.is_empty() || matches!(path.as_slice(), [Proj::Deref])) =>
                    {
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::StoreThrough { ptr, v: val } if aliases.contains(ptr) => {
                        if table.peeled(func.values[*val].ty) == to_peeled && !aliases.contains(val)
                        {
                            found_whole_store = true;
                            break;
                        }
                        return false;
                    }
                    _ => {
                        // Any other op that observes an alias before the whole store fails closed.
                        if next_op.kind.uses().iter().any(|u| aliases.contains(u)) {
                            return false;
                        }
                    }
                }
            }
            if !found_whole_store {
                return false;
            }
        }
        saw_cast
    }

    fn compute_unscale_scalar_casts_are_intrinsic_access(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
        direct_ref_copy_casts: Option<&std::collections::BTreeSet<ValueId>>,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(locs) = index.ptr_casts.get(&(from_peeled, to_peeled)) else {
            return false;
        };
        let mut seeds = Vec::with_capacity(locs.len());
        for &loc in locs {
            let op = index.op(func, loc);
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { v, from, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            let fp = value::pointee_of(table, table.peeled(*from)).expect("indexed cast pointee");
            if table.crosses_transparent_union(fp)
                || direct_ref_copy_casts.is_some_and(|set| set.contains(&res))
                || (!self.is_inline(res) && self.is_inline(*v))
            {
                return false;
            }
            seeds.push(res);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds;
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_of(func, cur) {
                let PtrUseSite::Op(op) = site else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Aggregate { fields, .. } if fields.len() == 1 => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Field { base, field: 0, .. } if *base == cur => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Intrinsic {
                        name, types, args, ..
                    } if matches!(
                        self.interns.str(*name),
                        Some(
                            "read_via_copy"
                                | "volatile_load"
                                | "unaligned_volatile_load"
                                | "write_via_move"
                                | "volatile_store"
                                | "unaligned_volatile_store"
                                | "nontemporal_store"
                        )
                    ) && types.first().is_some_and(|t| table.peeled(*t) == to_peeled)
                        && args.first() == Some(&cur)
                        && args.get(1) != Some(&cur) => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                }
            }
        }
        true
    }

    fn compute_chunk_slices_stay_windowed(
        &self,
        index: &PtrUseIndex,
        target_slice: TypeId,
        target_arr: TypeId,
    ) -> bool {
        let func = self.func;
        let Some(slice_seeds) = index.slice_ctors.get(&target_slice) else {
            return false;
        };
        let mut wl = ChunkWindowWorklist::new(slice_seeds.clone());
        while wl.has_work() {
            while let Some((fref, kind)) = wl.field_ref_queue.pop() {
                if !wl.field_ref_seen.insert((fref, kind)) {
                    continue;
                }
                for site in index.uses_of(func, fref) {
                    if !step_chunk_field_ref_use(&site, fref, kind, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some((aref, path, kind)) = wl.agg_ref_queue.pop() {
                if !wl.agg_ref_seen.insert((aref, path.clone(), kind)) {
                    continue;
                }
                for site in index.uses_of(func, aref) {
                    if !step_chunk_agg_ref_use(&site, aref, &path, kind, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some((agg_val, path, kind)) = wl.agg_queue.pop() {
                if !wl.agg_seen.insert((agg_val, path.clone(), kind)) {
                    continue;
                }
                for site in index.uses_of(func, agg_val) {
                    if !self.step_chunk_agg_use(&site, agg_val, &path, kind, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some(s) = wl.slice_queue.pop() {
                if !wl.slice_seen.insert(s) {
                    continue;
                }
                for site in index.uses_of(func, s) {
                    if !self.step_chunk_slice_use(&site, s, target_slice, target_arr, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some(p) = wl.elem_queue.pop() {
                if !wl.elem_seen.insert(p) {
                    continue;
                }
                for site in index.uses_of(func, p) {
                    if !self.step_chunk_elem_use(&site, p, target_arr, &mut wl) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn step_chunk_agg_use(
        &self,
        site: &PtrUseSite<'_>,
        agg_val: ValueId,
        path: &[(u32, u32)],
        kind: ChunkTracked,
        wl: &mut ChunkWindowWorklist,
    ) -> bool {
        let Some(&(exp_variant, exp_field)) = path.last() else {
            return false;
        };
        match site {
            PtrUseSite::EdgeArg(param) => {
                wl.agg_queue.push((*param, path.to_vec(), kind));
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let Some(r) = op.result else { return false };
                    wl.agg_queue.push((r, path.to_vec(), kind));
                    true
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: projs,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: projs,
                    ..
                } if *v == agg_val => {
                    let Some(r) = op.result else { return false };
                    step_chunk_agg_projs(projs, path, r, kind, wl)
                }
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    ..
                } if !semantic.is_host()
                    && path.len() < CHUNK_MAX_AGG_DEPTH
                    && self.is_core_slice_iter_zip_new(*item, args, op.result) =>
                {
                    let Some(r) = op.result else { return false };
                    for (idx, &a) in args.iter().enumerate() {
                        if a == agg_val {
                            let mut next = path.to_vec();
                            next.push((0, idx as u32));
                            wl.agg_queue.push((r, next, kind));
                        }
                    }
                    true
                }
                OpKind::Aggregate {
                    variant, fields, ..
                } if path.len() < CHUNK_MAX_AGG_DEPTH => {
                    let Some(r) = op.result else { return false };
                    for (idx, &f) in fields.iter().enumerate() {
                        if f == agg_val {
                            let mut next = path.to_vec();
                            next.push((*variant, idx as u32));
                            wl.agg_queue.push((r, next, kind));
                        }
                    }
                    true
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if *base == agg_val => {
                    if variant.is_none_or(|v| v == exp_variant) && *field == exp_field {
                        let Some(r) = op.result else { return false };
                        if path.len() == 1 {
                            wl.push_tracked(r, kind);
                        } else {
                            let mut rest = path.to_vec();
                            rest.pop();
                            wl.agg_queue.push((r, rest, kind));
                        }
                    }
                    true
                }
                OpKind::Discriminant(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => true,
                _ => false,
            },
        }
    }

    fn step_chunk_slice_use(
        &self,
        site: &PtrUseSite<'_>,
        s: ValueId,
        target_slice: TypeId,
        target_arr: TypeId,
        wl: &mut ChunkWindowWorklist,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        match site {
            PtrUseSite::EdgeArg(param) => {
                wl.slice_queue.push(*param);
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let Some(r) = op.result else { return false };
                    wl.slice_queue.push(r);
                    true
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                } => true,
                OpKind::Intrinsic { name, .. }
                    if self.interns.str(*name) == Some("ptr_metadata") =>
                {
                    true
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    to,
                    ..
                } => {
                    let Some(r) = op.result else { return false };
                    let peeled_to = table.peeled(*to);
                    let Some(tp) = value::pointee_of(table, peeled_to) else {
                        return false;
                    };
                    if table.peeled(tp) == target_slice {
                        wl.slice_queue.push(r);
                        true
                    } else if value::is_raw(table, peeled_to) && table.peeled(tp) == target_arr {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Aggregate {
                    variant, fields, ..
                } => {
                    let Some(r) = op.result else { return false };
                    for (idx, &f) in fields.iter().enumerate() {
                        if f == s {
                            wl.agg_queue.push((
                                r,
                                vec![(*variant, idx as u32)],
                                ChunkTracked::Slice,
                            ));
                        }
                    }
                    true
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
                } if *v == s && matches!(path.as_slice(), [Proj::Deref]) => {
                    let Some(r) = op.result else { return false };
                    if value::pointee_of(table, func.values[r].ty)
                        .is_some_and(|p| table.peeled(p) == target_slice)
                    {
                        wl.slice_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => true,
                _ => false,
            },
        }
    }

    /// Whether a direct call is authenticated `core::iter::adapters::zip::ZipImpl::new(a, b)` on
    /// two index-based `core::slice::iter::Iter`/`IterMut` structs (whose non-pointer fields are
    /// integers/ZSTs, so `ZipImpl::new` only computes `min(end - pos)` and packs `(a, b)` into
    /// fields `0` and `1` of `Zip<A, B>` without dereferencing or comparing `ptr`).
    fn is_core_slice_iter_zip_new(
        &self,
        item: rcgjs_object::jir::semantic::ItemId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> bool {
        if args.len() != 2 {
            return false;
        }
        let Some(res) = result else {
            return false;
        };
        let Some(entry) = self.items.get(&item) else {
            return false;
        };
        if !entry.is_core || !is_core_zip_new_link_name(&entry.name) {
            return false;
        }
        let table = self.table;
        let a_ty = table.peeled(self.func.values[args[0]].ty);
        let b_ty = table.peeled(self.func.values[args[1]].ty);
        let is_index_slice_iter = |ty: TypeId| {
            let Some(desc) = table.get(ty) else {
                return false;
            };
            let name_ok = desc
                .name
                .and_then(|id| self.interns.str(id))
                .is_some_and(|n| {
                    n.starts_with("core::slice::iter::Iter<")
                        || n.starts_with("core::slice::iter::IterMut<")
                });
            if !name_ok {
                return false;
            }
            let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            else {
                return false;
            };
            fields.len() >= 3
                && fields[1..].iter().all(|f| {
                    let ft = table.peeled(f.ty);
                    table.is_zst(ft) || table.int_info(ft).is_some()
                })
        };
        if !is_index_slice_iter(a_ty) || !is_index_slice_iter(b_ty) {
            return false;
        }
        let ret_ty = table.peeled(self.func.values[res].ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) = value::kind(table, ret_ty)
        else {
            return false;
        };
        fields.len() >= 2
            && table.peeled(fields[0].ty) == a_ty
            && table.peeled(fields[1].ty) == b_ty
    }

    fn step_chunk_elem_use(
        &self,
        site: &PtrUseSite<'_>,
        p: ValueId,
        target_arr: TypeId,
        wl: &mut ChunkWindowWorklist,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        match site {
            PtrUseSite::EdgeArg(param) => {
                wl.elem_queue.push(*param);
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let Some(r) = op.result else { return false };
                    wl.elem_queue.push(r);
                    true
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    to,
                    ..
                } => {
                    let Some(r) = op.result else { return false };
                    let peeled_to = table.peeled(*to);
                    let Some(tp) = value::pointee_of(table, peeled_to) else {
                        return false;
                    };
                    if table.peeled(tp) != target_arr {
                        return false;
                    }
                    if value::is_raw(table, peeled_to) {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::Reference { .. })
                        )
                    }
                }
                // Transparent 1-field wrapper (`NonNull<[E; N]>`) or multi-field iterator struct.
                OpKind::Aggregate {
                    ty,
                    variant,
                    fields,
                    ..
                } => {
                    let Some(r) = op.result else { return false };
                    let is_transparent_raw = fields.len() == 1
                        && fields[0] == p
                        && value::is_raw(table, table.peeled(*ty))
                        && value::pointee_of(table, table.peeled(*ty))
                            .is_some_and(|tp| table.peeled(tp) == target_arr);
                    if is_transparent_raw {
                        wl.elem_queue.push(r);
                    } else {
                        for (idx, &f) in fields.iter().enumerate() {
                            if f == p {
                                wl.agg_queue.push((
                                    r,
                                    vec![(*variant, idx as u32)],
                                    ChunkTracked::Elem,
                                ));
                            }
                        }
                    }
                    true
                }
                OpKind::Field { base, field: 0, .. } if *base == p => {
                    let Some(r) = op.result else { return false };
                    let rt = table.peeled(func.values[r].ty);
                    if value::is_raw(table, rt)
                        && value::pointee_of(table, rt)
                            .is_some_and(|tp| table.peeled(tp) == target_arr)
                    {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    r,
                    ty,
                } if *l == p
                    && *r != p
                    && value::pointee_of(table, table.peeled(*ty))
                        .is_some_and(|tp| table.peeled(tp) == target_arr) =>
                {
                    let Some(res) = op.result else { return false };
                    wl.elem_queue.push(res);
                    true
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && args.first() == Some(&p) =>
                {
                    let Some(r) = op.result else { return false };
                    wl.elem_queue.push(r);
                    true
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if *v == p && matches!(path.as_slice(), [Proj::Deref]) => {
                    let Some(r) = op.result else { return false };
                    if value::pointee_of(table, func.values[r].ty)
                        .is_some_and(|tp| table.peeled(tp) == target_arr)
                    {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                } if *v == p && matches!(path.as_slice(), [Proj::Deref]) => true,
                OpKind::Deref(v) if *v == p => true,
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => true,
                OpKind::Intrinsic { name, args, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                    ) && args.first() == Some(&p) =>
                {
                    true
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some(
                            "write_via_move"
                                | "volatile_store"
                                | "unaligned_volatile_store"
                                | "nontemporal_store"
                        )
                    ) && args.first() == Some(&p)
                        && args.get(1) != Some(&p) =>
                {
                    true
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => true,
                _ => false,
            },
        }
    }

    fn compute_array_refs_identity_free(&self, index: &PtrUseIndex, target_arr: TypeId) -> bool {
        let func = self.func;
        let table = self.table;
        let Some(seeds) = index.raw_array_refs.get(&target_arr) else {
            return false;
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds.clone();
        while let Some(v) = queue.pop() {
            if !seen.insert(v) {
                continue;
            }
            for site in index.uses_of(func, v) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return false,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) | OpKind::Aggregate { .. } => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == v => {
                            if let Some(r) = op.result {
                                let r_ty = table.peeled(func.values[r].ty);
                                if !table.is_zst(r_ty)
                                    && !matches!(
                                        value::kind(table, r_ty),
                                        Some(
                                            TypeKind::Integer { .. }
                                                | TypeKind::Float { .. }
                                                | TypeKind::Bool
                                                | TypeKind::Char
                                        )
                                    )
                                {
                                    queue.push(r);
                                }
                            }
                        }
                        OpKind::Discriminant(_) => {}
                        OpKind::Deref(p) if *p == v => {}
                        OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {}
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            ..
                        } => {}
                        OpKind::Intrinsic { name, .. }
                            if self.interns.str(*name) == Some("ptr_metadata") => {}
                        OpKind::BorrowView {
                            root: Root::Value(root_v),
                            path,
                            ..
                        } if *root_v == v
                            && path.iter().all(|pr| {
                                matches!(
                                    pr,
                                    Proj::Deref
                                        | Proj::Index(_)
                                        | Proj::ConstantIndex { .. }
                                        | Proj::Subslice { .. }
                                )
                            }) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            to,
                            ..
                        } if matches!(
                            value::kind(table, table.peeled(*to)),
                            Some(TypeKind::Reference { .. })
                        ) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            semantic,
                            args,
                            ..
                        } if !semantic.is_host() => {
                            let Some(callee_str) = self.interns.str(*link_name) else {
                                return false;
                            };
                            let Some(&mask) = self
                                .heap
                                .and_then(|h| h.identity_free_array_params.get(callee_str))
                            else {
                                return false;
                            };
                            for (arg_idx, arg) in args.iter().enumerate() {
                                if *arg == v && (arg_idx >= 64 || (mask & (1u64 << arg_idx)) == 0) {
                                    return false;
                                }
                            }
                        }
                        _ => return false,
                    },
                }
            }
        }
        true
    }
}

const CHUNK_MAX_AGG_DEPTH: usize = 4;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ChunkTracked {
    Slice,
    Elem,
}

type ChunkAggEntry = (ValueId, Vec<(u32, u32)>, ChunkTracked);

struct ChunkWindowWorklist {
    slice_seen: std::collections::BTreeSet<ValueId>,
    elem_seen: std::collections::BTreeSet<ValueId>,
    slice_queue: Vec<ValueId>,
    elem_queue: Vec<ValueId>,
    agg_queue: Vec<ChunkAggEntry>,
    agg_seen: std::collections::BTreeSet<ChunkAggEntry>,
    agg_ref_queue: Vec<ChunkAggEntry>,
    agg_ref_seen: std::collections::BTreeSet<ChunkAggEntry>,
    field_ref_queue: Vec<(ValueId, ChunkTracked)>,
    field_ref_seen: std::collections::BTreeSet<(ValueId, ChunkTracked)>,
}

impl ChunkWindowWorklist {
    fn new(slice_seeds: Vec<ValueId>) -> Self {
        Self {
            slice_seen: std::collections::BTreeSet::new(),
            elem_seen: std::collections::BTreeSet::new(),
            slice_queue: slice_seeds,
            elem_queue: Vec::new(),
            agg_queue: Vec::new(),
            agg_seen: std::collections::BTreeSet::new(),
            agg_ref_queue: Vec::new(),
            agg_ref_seen: std::collections::BTreeSet::new(),
            field_ref_queue: Vec::new(),
            field_ref_seen: std::collections::BTreeSet::new(),
        }
    }

    fn has_work(&self) -> bool {
        !self.slice_queue.is_empty()
            || !self.elem_queue.is_empty()
            || !self.agg_queue.is_empty()
            || !self.agg_ref_queue.is_empty()
            || !self.field_ref_queue.is_empty()
    }

    fn push_tracked(&mut self, value: ValueId, kind: ChunkTracked) {
        match kind {
            ChunkTracked::Slice => self.slice_queue.push(value),
            ChunkTracked::Elem => self.elem_queue.push(value),
        }
    }
}

fn step_chunk_agg_projs(
    projs: &[Proj],
    path: &[(u32, u32)],
    result: ValueId,
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    let mut rem = path.to_vec();
    let mut cur_variant: Option<u32> = None;
    for proj in projs {
        match proj {
            Proj::Downcast { variant: dv } => {
                cur_variant = Some(*dv);
            }
            Proj::Field { field, .. } => {
                let Some(&(exp_var, exp_field)) = rem.last() else {
                    return false;
                };
                let var_ok = cur_variant.is_none_or(|dv| dv == exp_var);
                cur_variant = None;
                if var_ok && *field == exp_field {
                    rem.pop();
                } else {
                    return true;
                }
            }
            _ => return false,
        }
    }
    if rem.is_empty() {
        wl.field_ref_queue.push((result, kind));
    } else {
        wl.agg_ref_queue.push((result, rem, kind));
    }
    true
}

fn step_chunk_field_ref_use(
    site: &PtrUseSite<'_>,
    fref: ValueId,
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    match site {
        PtrUseSite::EdgeArg(param) => {
            wl.field_ref_queue.push((*param, kind));
            true
        }
        PtrUseSite::Escape => false,
        PtrUseSite::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if *v == fref && matches!(path.as_slice(), [Proj::Deref]) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::Deref(v) if *v == fref => {
                let Some(r) = op.result else { return false };
                wl.push_tracked(r, kind);
                true
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn step_chunk_agg_ref_use(
    site: &PtrUseSite<'_>,
    aref: ValueId,
    path: &[(u32, u32)],
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    match site {
        PtrUseSite::EdgeArg(param) => {
            wl.agg_ref_queue.push((*param, path.to_vec(), kind));
            true
        }
        PtrUseSite::Escape => false,
        PtrUseSite::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.agg_ref_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::Deref(v) if *v == aref => {
                let Some(r) = op.result else { return false };
                wl.agg_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: projs,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: projs,
                ..
            } if *v == aref && matches!(projs.first(), Some(Proj::Deref)) => {
                let Some(r) = op.result else { return false };
                step_chunk_agg_projs(&projs[1..], path, r, kind, wl)
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn is_definitely_number_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::RawNum(_) => true,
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

fn is_alloc_impl_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("alloc$alloc$") else {
        return false;
    };
    let head = match rest.rsplit_once("$h") {
        Some((h, tail)) => {
            let hash = tail.split_once("$n").map_or(tail, |(hex, suffix)| {
                if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    hex
                } else {
                    ""
                }
            });
            if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                h
            } else {
                return false;
            }
        }
        None => rest,
    };
    let Some(mid) = head.strip_prefix("impl_") else {
        return false;
    };
    let Some(digits) = mid
        .strip_suffix("_alloc_impl_runtime")
        .or_else(|| mid.strip_suffix("_alloc_impl"))
    else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn is_core_zip_new_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$iter$adapters$zip$") else {
        return false;
    };
    let head = match rest.rsplit_once("$h") {
        Some((h, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => h,
        _ => rest,
    };
    if head == "Zip$new" {
        return true;
    }
    let Some(mid) = head.strip_prefix("impl_") else {
        return false;
    };
    let Some(digits) = mid.strip_suffix("_new") else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Extracts `(prefix, buf, off)` from a syntactic window slot `{ $b: buf, $o: off, $w: expected_width }`.
fn extract_window_slot(expr: &Expr, expected_width: u64) -> Option<(Vec<Expr>, Expr, Expr)> {
    let (prefix, tail) = peel_seq_ref(expr);
    let slot = parse_slot_literal(tail)?;
    let SlotLiteralKind::Window { width } = slot.kind else {
        return None;
    };
    (*width == jsast::num(expected_width as f64))
        .then(|| (prefix.to_vec(), slot.buf.clone(), slot.off.clone()))
}

impl<'a> JsCx<'a> {
    /// Whether the current cast originates in `core/src/slice/mod.rs` (`align_to` /
    /// `align_to_mut`), which validates alignment and whole-element bounds before casting.
    fn is_slice_align_to_origin(&self) -> bool {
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
        let (count, dag) =
            super::pod_codec::classify_nested_array_elem_dag(table, self.interns, to, to_leaf)?;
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
    #[allow(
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
                    if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                        super::pod_codec::classify_pod_byte_dag(table, self.interns, from_el)
                    {
                        let mut args = vec![value.clone(), jsast::num(size as f64), dag];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Some(shim_call(ShimHelper::PodByteArraySlice, args));
                    }
                }
            }
            if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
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
            if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::pod_codec::classify_pod_byte_dag(table, self.interns, from_inner)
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
            if let Some((super::pod_codec::PodByteKind::HomogeneousBytes, size, dag)) =
                super::pod_codec::classify_pod_byte_dag(table, self.interns, to_inner)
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
            if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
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
            if let Some((count, dag)) = super::pod_codec::classify_pod_elem_dag(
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
    pub(super) fn unscale_byte_ptr_to(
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

    fn unscale_byte_ptr_to_inner(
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
                super::pod_codec::classify_pod_byte_dag(table, self.interns, to)
            {
                if kind == super::pod_codec::PodByteKind::HomogeneousBytes
                    || (kind == super::pod_codec::PodByteKind::PodScalars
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
                super::pod_codec::classify_pod_elem_dag_auto(table, self.interns, to)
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

    /// Compact `[offset, key, field_size, tag?, field_ty_fp?]` field-layout metadata for tagged
    /// enums, structs, and tuples so `(p as *const Agg).byte_add(offset_of!(...)).cast::<Field>()`
    /// (e.g. `Option::as_slice` / `Option::as_mut_slice`) resolves to an aliasing field slot
    /// instead of failing with a byte-view width mismatch.
    fn aggregate_field_layout(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let peeled = table.peeled(ty);
        let desc = table.get(peeled)?;
        if desc.candidate().is_special_repr() {
            return None;
        }
        let parent_size = size_of(table, peeled).unwrap_or(0);
        // Link-time `NullNiche`/`SentinelNiche` enums (e.g. `Option<i32>`, `Option<u8>`,
        // `Option<String>` under `release-speed`) store their single non-ZST payload directly in
        // `buf[elemIdx]` without a wrapper object; record `key = null` so `_resolve_fm` returns
        // `{ $b: buf, $o: elemIdx }` directly.
        if let Some((_, some_variant, _)) =
            table.enum_repr(peeled).and_then(EnumRepr::niche_variants)
        {
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if let Some(variant) = variants.get(some_variant as usize) {
                    let non_zst: Vec<_> = variant
                        .fields
                        .iter()
                        .filter(|f| !table.is_zst(f.ty))
                        .collect();
                    if let [field] = non_zst.as_slice() {
                        if let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) {
                            let mut row = vec![
                                jsast::num(field.offset as f64),
                                jsast::null(),
                                jsast::num(fsize as f64),
                            ];
                            if fsize == parent_size {
                                row.push(jsast::null());
                                row.push(jsast::num(type_fp(table, field.ty) as f64));
                            }
                            return Some(jsast::array(vec![jsast::array(row)]));
                        }
                    }
                }
            }
        }
        if !table.is_indirect(peeled) {
            return None;
        }
        let mut entries: Vec<Expr> = Vec::new();
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if matches!(
                table.enum_repr(peeled),
                Some(EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false })
            ) =>
            {
                for (vi, variant) in variants.iter().enumerate() {
                    let Some(tag_lit) = value::variant_tag(table, self.interns, peeled, vi as u32)
                    else {
                        continue;
                    };
                    for field in &variant.fields {
                        if table.is_zst(field.ty) {
                            continue;
                        }
                        let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                            continue;
                        };
                        let key_expr = self.field_key_expr(field.key);
                        let mut row = vec![
                            jsast::num(field.offset as f64),
                            key_expr,
                            jsast::num(fsize as f64),
                            tag_lit.clone(),
                        ];
                        if fsize == parent_size {
                            row.push(jsast::num(type_fp(table, field.ty) as f64));
                        }
                        entries.push(jsast::array(row));
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key),
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            TypeKind::Tuple(_) => {
                for field in &desc.js.fields {
                    if table.is_zst(field.ty) {
                        continue;
                    }
                    let Some(fsize) = size_of(table, field.ty).filter(|&s| s > 0) else {
                        continue;
                    };
                    entries.push(jsast::array(vec![
                        jsast::num(field.offset as f64),
                        self.field_key_expr(field.key),
                        jsast::num(fsize as f64),
                    ]));
                }
            }
            _ => return None,
        }
        (!entries.is_empty() && entries.len() <= 32).then(|| jsast::array(entries))
    }

    /// Recursively descends through offset-0 non-ZST struct/tuple fields and arrays from `from`
    /// until reaching `to`, preserving `__rt.prefix` / `project_field` / `__rt.unwindow` aliasing.
    fn cast_offset0_prefix(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let to = table.peeled(to);
        let mut current = table.peeled(from);
        let mut pointer = value.clone();
        let mut steps = 0u32;
        for _ in depth..CAST_DEPTH {
            if let Some(TypeKind::Array { element, length }) = value::kind(table, current) {
                let elem = table.peeled(*element);
                if table.is_zst(elem) {
                    return None;
                }
                pointer =
                    Self::lower_unwindow(WindowSlotExpr::from_expr(pointer), *length).into_expr();
                current = elem;
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let cur_size = size_of(table, current)?;
            if let Some((sole_ty, sole_key)) = self.sole_field(current) {
                pointer = self.project_field(pointer, sole_key);
                current = table.peeled(sole_ty);
                steps += 1;
                if current == to {
                    return Some(pointer);
                }
                continue;
            }
            let desc = table.get(current)?;
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields,
                TypeKind::Tuple(_) => &desc.js.fields,
                _ => return None,
            };
            let first = fields
                .iter()
                .find(|f| f.offset == 0 && !table.is_zst(f.ty))?;
            pointer = shim_call(
                ShimHelper::Prefix,
                vec![
                    pointer,
                    self.field_key_expr(first.key),
                    jsast::num(cur_size as f64),
                ],
            );
            current = table.peeled(first.ty);
            steps += 1;
            if current == to {
                return Some(pointer);
            }
        }
        let _ = steps;
        None
    }

    /// Offset-0 strict-prefix field chain `[outer_size, key0, size0, ...]` for an indirect
    /// struct/tuple erased to `*const/mut ()`, so `thin` can recover a smaller offset-0 field
    /// (e.g. `Bytes::from_owner` casting `*mut Owned<T>` -> `*mut ()` -> `*mut AtomicUsize`)
    /// without altering the erased object's identity for full-struct recovery.
    fn offset0_strict_prefix_chain(&self, ty: TypeId) -> Option<Expr> {
        let table = self.table;
        let outer = table.peeled(ty);
        let outer_size = size_of(table, outer)?;
        let mut current = outer;
        let mut items = vec![jsast::num(outer_size as f64)];
        for _ in 0..CAST_DEPTH {
            let desc = table.get(current)?;
            if desc.candidate().is_special_repr() {
                break;
            }
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields,
                TypeKind::Tuple(_) => &desc.js.fields,
                _ => break,
            };
            let first = fields.iter().find(|f| {
                f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent)
            })?;
            let fty = table.peeled(first.ty);
            let fsize = size_of(table, fty)?;
            if fsize == 0 || fsize >= outer_size {
                break;
            }
            items.push(self.field_key_expr(first.key));
            items.push(jsast::num(fsize as f64));
            if !table.is_indirect(fty) {
                break;
            }
            current = fty;
        }
        (items.len() > 1).then(|| jsast::array(items))
    }

    /// The optional clone argument handed to `__rt.scale` / `__rt.unscale` / `__rt.unscale_uninit`
    /// for non-scalar element types (`ptr.rs::non_scalar_clone_arg`).
    fn non_scalar_clone_arg(&mut self, pointee: TypeId) -> Option<Expr> {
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
    fn scalar_view_kind(&self, ty: TypeId) -> Option<Expr> {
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

    /// The reshape of a heap block into a header plus an unsized tail (`ptr.rs::reshape_to_tail`).
    fn reshape_to_tail(&mut self, from: TypeId, to: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let leaf_unsized_tail = |ty: TypeId| -> Option<TypeId> {
            let mut cur = table.peeled(ty);
            let mut found = None;
            for _ in 0..16 {
                if let Some(t) = table.unsized_tail(cur) {
                    found = Some(t.ty);
                    cur = table.peeled(t.ty);
                } else {
                    break;
                }
            }
            found
        };
        let Some(tail_ty) = leaf_unsized_tail(to) else {
            return Err(decline(OpClass::Cast, "reshape to a struct without a tail"));
        };
        let from_leaf = leaf_unsized_tail(from);
        let tail_kind = value::kind(table, tail_ty);
        if matches!(tail_kind, Some(TypeKind::Dynamic { .. })) {
            if matches!(value::kind(table, from), Some(TypeKind::Dynamic { .. }))
                || from_leaf.is_some_and(|ft| {
                    matches!(value::kind(table, ft), Some(TypeKind::Dynamic { .. }))
                })
            {
                return Ok(value);
            }
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 vtable metadata of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        let element_size = match tail_kind {
            Some(TypeKind::Slice(element)) => match size_of(table, *element) {
                Some(size) => size,
                None => {
                    return Ok(self.zombie(format!(
                        "the elements of `{}` have no size here",
                        self.type_display(tail_ty),
                    )));
                }
            },
            Some(TypeKind::Str) => 1,
            _ => {
                return Ok(self.zombie(format!(
                    "a struct with a `{}` tail is not supported by rustc_codegen_js; only a slice, \
                     `str`, or `dyn` tail is supported",
                    self.type_display(tail_ty),
                )));
            }
        };
        // Casting between two unsized-tail structs whose leaf tails both carry length metadata
        // (`RcInner<[u8]> -> RcInner<str>`, `RefCell<[isize]> -> RcInner<RefCell<[isize]>>`,
        // `Pair<bool, [u8]> -> Pair<bool, str>`) preserves `{ $p, $m: len }`.
        if let Some(ft) = from_leaf {
            if matches!(
                value::kind(table, ft),
                Some(TypeKind::Slice(_) | TypeKind::Str)
            ) {
                return Ok(value);
            }
        }
        if !matches!(
            value::kind(table, from),
            Some(TypeKind::Slice(_) | TypeKind::Str)
        ) {
            return Ok(self.zombie(format!(
                "rustc_codegen_js cannot cast a pointer to `{}` into a pointer to `{}`: the \
                 length of the tail is not carried by the source pointer",
                self.type_display(from),
                self.type_display(to),
            )));
        }
        // Fresh unwritten heap allocations (e.g. `Rc::allocate_for_slice`) and already-reshaped
        // `RcInner` blocks (`Rc::from_raw`) go through `__rt.retype_rc`. Source pointers cast only
        // for `PtrMetadata` (such as `ptr as *const RcInner<T>` inside `Rc::allocate_for_ptr_in`,
        // where `ptr` may be a string literal, stack slice, or already-written `Vec` buffer) keep
        // their metadata in `{ $p, $m }` without attempting an invalid reshape.
        let p_id = jsast::id("$p");
        let raw_id = jsast::id("$raw");
        let b_id = jsast::id("$b");
        let blk_id = jsast::id("$blk");
        let a_id = jsast::id("$a");
        let rt_id = jsast::id("__rt");
        let str_len_expr = if self.bstr_enabled() {
            jsast::member(p_id.clone(), "length")
        } else {
            ptr::slot_len(shim_call(ShimHelper::StrBytes, vec![p_id.clone()]))
        };
        let header_size = table.get(to).and_then(|d| d.layout.size()).unwrap_or(0);
        // A ZST slice `*mut [()]` carries the underlying allocation pointer in `$p.$b`
        // (`{ $b: data, $o: 0, $l: len }`), so unwrap one nested `{ $b, $o }` slot layer before
        // checking `_heap_block` and passing the pointer to `__rt.retype_rc`.
        let unwrap_raw = jsast::cond(
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    p_id.clone(),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                        jsast::string("object"),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        ptr::slot_buf(p_id.clone()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(jsast::UnOp::TypeOf, ptr::slot_buf(p_id.clone())),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        ptr::slot_buf(ptr::slot_buf(p_id.clone())),
                        jsast::undefined(),
                    ),
                ),
            ),
            ptr::slot_buf(p_id.clone()),
            p_id.clone(),
        );
        let unwrap_buf = jsast::cond(
            jsast::binary(
                BinOp::And,
                ptr::slot_buf(raw_id.clone()),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(rt_id.clone(), "_bv"),
                    jsast::null(),
                ),
            ),
            jsast::method_call(
                jsast::member(rt_id, "_bv"),
                "unwrap_buf",
                vec![ptr::slot_buf(raw_id.clone())],
            ),
            ptr::slot_buf(raw_id.clone()),
        );
        let extract_buf = jsast::cond(
            jsast::binary(
                BinOp::And,
                raw_id.clone(),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, raw_id.clone()),
                    jsast::string("object"),
                ),
            ),
            unwrap_buf,
            jsast::null(),
        );
        let lookup_blk = jsast::cond(
            jsast::binary(BinOp::Ne, b_id.clone(), jsast::null()),
            shim_call(ShimHelper::HeapBlock, vec![b_id.clone()]),
            jsast::undefined(),
        );
        let active_expr = jsast::cond(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(blk_id.clone(), "typed"),
                jsast::undefined(),
            ),
            jsast::member(blk_id.clone(), "typed"),
            b_id,
        );
        let is_unwritten = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    ptr::slot_off(raw_id.clone()),
                    jsast::num(0),
                ),
                jsast::binary(
                    BinOp::Ge,
                    jsast::member(blk_id.clone(), "bytes"),
                    jsast::num(header_size as f64),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("Array"), "isArray", vec![a_id.clone()]),
                jsast::method_call(
                    a_id,
                    "every",
                    vec![jsast::arrow(
                        vec!["$e".to_owned()],
                        jsast::binary(BinOp::StrictEq, jsast::id("$e"), jsast::undefined()),
                    )],
                ),
            ),
        );
        let can_reshape = jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(blk_id.clone(), "hdr"),
                jsast::undefined(),
            ),
            is_unwritten,
        );
        let stmts = vec![
            jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, p_id.clone()),
                    jsast::string("string"),
                ),
                vec![jsast::ret(ptr::fat_dyn(p_id.clone(), str_len_expr))],
            ),
            jsast::const_("$raw", unwrap_raw),
            jsast::const_("$b", extract_buf),
            jsast::const_("$blk", lookup_blk),
            jsast::if_(
                jsast::binary(BinOp::StrictNe, blk_id, jsast::undefined()),
                vec![
                    jsast::const_("$a", active_expr),
                    jsast::if_(
                        can_reshape,
                        vec![jsast::ret(shim_call(
                            ShimHelper::RetypeRc,
                            vec![
                                raw_id,
                                self.header_factory(to),
                                jsast::num(element_size as f64),
                                ptr::slot_len(p_id.clone()),
                            ],
                        ))],
                    ),
                ],
            ),
            jsast::ret(ptr::fat_dyn(p_id.clone(), ptr::slot_len(p_id))),
        ];
        Ok(jsast::call(
            jsast::arrow_block(vec!["$p".to_owned()], stmts),
            vec![value],
        ))
    }

    /// The reprojection row of the cast matrix (`ptr.rs::reproject_to_field`).
    fn reproject_to_field(
        &self,
        from: TypeId,
        to: TypeId,
        value: &Expr,
        depth: u32,
    ) -> Option<Expr> {
        let table = self.table;
        let mut chain = Vec::new();
        let mut current = from;
        for _ in depth..CAST_DEPTH {
            let (field_ty, key) = self.sole_field(current)?;
            chain.push(key);
            current = table.peeled(field_ty);
            if current != to {
                continue;
            }
            let mut pointer = value.clone();
            for key in chain {
                pointer = self.project_field(pointer, key);
            }
            return Some(pointer);
        }
        None
    }

    /// The non-zero-sized zero-offset field of a larger `aggregate` whose peeled type is `target`.
    /// A same-size one-field newtype is not a prefix: its standalone allocation has no containing
    /// pointer for `unproject` to recover.
    fn zero_offset_field(&self, aggregate: TypeId, target: TypeId) -> Option<FieldKey> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = table.peeled(target);
        let descriptor = table.get(aggregate)?;
        if descriptor.layout.size()? <= table.get(target)?.layout.size()? {
            return None;
        }
        match descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
            | TypeKind::Tuple(_) => descriptor
                .js
                .fields
                .iter()
                .find(|field| {
                    field.offset == 0 && !table.is_zst(field.ty) && table.peeled(field.ty) == target
                })
                .map(|field| field.key),
            _ => None,
        }
    }

    /// All non-zero-sized fields of `aggregate` at non-zero byte offsets (`field.offset > 0`)
    /// matching `target` (when `Some`), used for container-of / `Arc::from_raw` / `Rc::from_raw`.
    fn nonzero_offset_fields(
        &self,
        aggregate: TypeId,
        target: Option<TypeId>,
    ) -> Vec<(FieldKey, u64)> {
        let table = self.table;
        let aggregate = table.peeled(aggregate);
        let target = target.map(|t| table.peeled(t));
        let Some(descriptor) = table.get(aggregate) else {
            return Vec::new();
        };
        if let Some(target_ty) = target {
            if descriptor
                .layout
                .size()
                .zip(table.get(target_ty).and_then(|d| d.layout.size()))
                .is_none_or(|(agg_sz, tgt_sz)| agg_sz <= tgt_sz)
            {
                return Vec::new();
            }
        }
        let fields: &[rcgjs_object::jir::types::FieldDescriptor] = match &descriptor.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields.as_slice(),
            TypeKind::Tuple(_) => descriptor.js.fields.as_slice(),
            _ => return Vec::new(),
        };
        fields
            .iter()
            .filter(|field| {
                field.offset > 0
                    && !table.is_zst(field.ty)
                    && !matches!(field.key, FieldKey::Transparent)
                    && target.is_none_or(|tgt| table.peeled(field.ty) == tgt)
            })
            .map(|field| (field.key, field.offset))
            .collect()
    }

    fn field_offset_pairs_expr(&self, pairs: &[(FieldKey, u64)]) -> Expr {
        let mut items = Vec::with_capacity(pairs.len() * 2);
        for &(key, offset) in pairs {
            items.push(self.field_key_expr(key));
            items.push(jsast::num(offset as f64));
        }
        jsast::array(items)
    }

    fn project_field(&self, pointer: Expr, key: FieldKey) -> Expr {
        match key {
            FieldKey::Name(name) => ptr::slot(
                ptr::slot_element(pointer),
                jsast::string(self.interns.str(name).unwrap_or("")),
            ),
            FieldKey::Index(index) => {
                ptr::slot(ptr::slot_element(pointer), jsast::num(index as f64))
            }
            FieldKey::Transparent => pointer,
        }
    }

    fn field_key_expr(&self, key: FieldKey) -> Expr {
        match key {
            FieldKey::Name(name) => jsast::string(self.interns.str(name).unwrap_or("")),
            FieldKey::Index(index) => jsast::num(index as f64),
            FieldKey::Transparent => jsast::undefined(),
        }
    }

    /// Like [`Self::sole_field`], also returning the total field count (arity) of the wrapper
    /// aggregate so indexed containers (tuples, 1-element arrays, closures) preserve their exact
    /// length and slot position when rebuilt.
    pub fn sole_field_with_arity(&self, ty: TypeId) -> Option<(TypeId, FieldKey, usize)> {
        let table = self.table;
        let descriptor = table.get(table.peeled(ty))?;
        let (fields, arity): (&[rcgjs_object::jir::types::FieldDescriptor], usize) =
            match &descriptor.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => (fields.as_slice(), fields.len()),
                TypeKind::Tuple(elems) => (
                    &descriptor.js.fields,
                    elems.len().max(descriptor.js.fields.len()),
                ),
                TypeKind::Closure { upvars, .. } => (
                    &descriptor.js.fields,
                    upvars.len().max(descriptor.js.fields.len()),
                ),
                TypeKind::Array { element, length: 1 }
                    if !table.is_zst(*element) && !table.is_indirect(table.peeled(*element)) =>
                {
                    return Some((*element, FieldKey::Index(0), 1));
                }
                _ => return None,
            };
        let mut live = fields.iter().filter(|field| !table.is_zst(field.ty));
        let field = live.next()?;
        if live.next().is_some() {
            return None;
        }
        Some((field.ty, field.key, arity))
    }

    /// The one non-zero-sized field of an aggregate with exactly one, with its key
    /// (`intrinsics.rs::sole_field`).
    pub fn sole_field(&self, ty: TypeId) -> Option<(TypeId, FieldKey)> {
        self.sole_field_with_arity(ty).map(|(ty, key, _)| (ty, key))
    }

    /// An expression the caller reads `reads` off once each, and the assignment that makes that
    /// safe (`ptr.rs::reread`).
    pub fn reread(&mut self, value: Expr, reads: &[&str]) -> (Option<Expr>, Expr) {
        if duplicable(&value, reads) {
            return (None, value);
        }
        let name = self.alloc_temp();
        (
            Some(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                value,
            )),
            jsast::id(name),
        )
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

/// Whether `enum_ty` is a `NullNiche` / `SentinelNiche` enum whose `some_variant` holds a single
/// non-ZST payload field whose peeled type equals `payload_ty` at offset 0.
fn is_niche_payload_pair(table: &TypeTable, enum_ty: TypeId, payload_ty: TypeId) -> bool {
    let peeled_enum = table.peeled(enum_ty);
    let Some(repr) = table.enum_repr(peeled_enum) else {
        return false;
    };
    let Some((_, some_variant, some_field)) = repr.niche_variants() else {
        return false;
    };
    let Some(variant) = table.variants(peeled_enum).get(some_variant as usize) else {
        return false;
    };
    let Some(field) = variant.fields.get(some_field as usize) else {
        return false;
    };
    field.offset == 0 && table.peeled(field.ty) == table.peeled(payload_ty)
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

/// `value`, preceded by the assignment `reread` asked for.
pub fn sequenced(setup: Option<Expr>, value: Expr) -> Expr {
    match setup {
        Some(setup) => jsast::seq(vec![setup, value]),
        None => value,
    }
}

/// Collapses a zero-offset guard `c === 0 ? p : { buf: p.buf, off: p.off + c }` emitted by
/// [`JsCx::ptr_add`] when the pointer is immediately dereferenced (a dereferenced pointer cannot
/// be dangling, so both arms evaluate to `p.buf[p.off + c]` with zero slot allocation).
pub(super) fn unwrap_offset_cond(expr: Expr) -> Expr {
    match expr {
        Expr::Cond(cond, _then_expr, else_expr)
            if matches!(
                cond.as_ref(),
                Expr::Binary(BinOp::StrictEq, _, zero) if **zero == jsast::num(0)
            ) && matches!(else_expr.as_ref(), Expr::Object(_)) =>
        {
            *else_expr
        }
        Expr::Seq(mut items) if !items.is_empty() => {
            let last = items.pop().expect("non-empty seq");
            items.push(unwrap_offset_cond(last));
            Expr::Seq(items)
        }
        other => other,
    }
}

/// If `expr` (optionally after a `Seq` setup) is `__rt.box(inner)`, returns `Ok((prefix, inner))`.
fn unwrap_rt_box(expr: Expr) -> Result<(Vec<Expr>, Expr), Expr> {
    let (prefix, tail) = peel_seq(expr);
    match tail {
        Expr::Call(callee, mut args)
            if matches!(args.as_slice(), [jsast::ArgOrElem::Value(_)])
                && match_shim_member(&callee) == Some(ShimHelper::Box) =>
        {
            Ok((
                prefix,
                args.pop()
                    .and_then(jsast::ArgOrElem::into_value)
                    .expect("1 value arg"),
            ))
        }
        other => Err(sequenced_vec(prefix, other)),
    }
}

/// Lowers `pointer.buf[pointer.off]` for a read-only slot dereference or `raw_to_ref`, collapsing
/// ephemeral `__rt.box(x)` calls directly to `x` (since `__rt.box(x)` guarantees
/// `slot.buf[slot.off] === x`) before falling back to [`slot_element_unwrapped`].
pub(super) fn slot_element_read(cx: &mut JsCx<'_>, pointer: Expr) -> Expr {
    match unwrap_rt_box(unwrap_offset_cond(pointer)) {
        Ok((prefix, inner)) => sequenced_vec(prefix, inner),
        Err(pointer) => slot_element_unwrapped(cx, pointer),
    }
}

/// Exact shape of a syntactic `{ $b, $o, ... }` pointer/slot object literal.
#[derive(Clone, Copy, Debug)]
pub(super) enum SlotLiteralKind<'a> {
    /// Exact two-field `{ $b, $o }` slot.
    Plain,
    /// Exact three-field `{ $b, $o, $l }` fat-slice literal.
    Slice { len: &'a Expr },
    /// Exact three-field `{ $b, $o, $w }` window slot.
    Window { width: &'a Expr },
    /// Exact three-field `{ $b, $o, $f }` owned field slot.
    OwnedField { flag: &'a Expr },
    /// Any other `{ $b, $o, ... }` literal carrying additional properties (e.g. `$sc`, `$pr`, `$l+$w`).
    Extended,
}

/// Parsed view of a syntactic `{ $b, $o, ... }` slot object literal.
#[derive(Clone, Copy, Debug)]
pub(super) struct SlotLiteral<'a> {
    pub buf: &'a Expr,
    pub off: &'a Expr,
    pub kind: SlotLiteralKind<'a>,
    /// True iff every entry other than `$b` and `$o` is side-effect-free (`jsast::is_droppable`).
    pub extras_droppable: bool,
}

/// Parsed view of an exact three-field fat-slice literal `{ $b, $o, $l }`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SliceLiteral<'a> {
    pub buf: &'a Expr,
    pub off: &'a Expr,
    pub len: &'a Expr,
}

/// Parses a syntactic `{ $b, $o, ... }` slot object literal from `expr`.
pub(super) fn parse_slot_literal(expr: &Expr) -> Option<SlotLiteral<'_>> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    let mut buf = None;
    let mut off = None;
    let mut third: Option<(&str, &Expr)> = None;
    let mut extra_count = 0usize;
    let mut extras_droppable = true;
    for (k, v) in entries {
        match k.as_str() {
            BUF => {
                if buf.is_some() {
                    return None;
                }
                buf = Some(v);
            }
            OFF => {
                if off.is_some() {
                    return None;
                }
                off = Some(v);
            }
            other => {
                extra_count += 1;
                if extra_count == 1 {
                    third = Some((other, v));
                }
                if !jsast::is_droppable(v) {
                    extras_droppable = false;
                }
            }
        }
    }
    let (buf, off) = (buf?, off?);
    let kind = match (extra_count, third) {
        (0, _) => SlotLiteralKind::Plain,
        (1, Some((LEN, len))) => SlotLiteralKind::Slice { len },
        (1, Some((ptr::WINDOW, width))) => SlotLiteralKind::Window { width },
        (1, Some((ptr::FIELD_OWNED, flag))) => SlotLiteralKind::OwnedField { flag },
        _ => SlotLiteralKind::Extended,
    };
    Some(SlotLiteral {
        buf,
        off,
        kind,
        extras_droppable,
    })
}

/// Parses an exact `{ $b, $o, $l }` fat-slice literal from `expr`.
pub(super) fn parse_slice_literal(expr: &Expr) -> Option<SliceLiteral<'_>> {
    let slot = parse_slot_literal(expr)?;
    let SlotLiteralKind::Slice { len } = slot.kind else {
        return None;
    };
    Some(SliceLiteral {
        buf: slot.buf,
        off: slot.off,
        len,
    })
}

/// True iff `entries` has the exact set of unique keys listed in `keys`.
fn object_matches_exact_keys(entries: &[(String, Expr)], keys: &[String]) -> bool {
    if entries.len() != keys.len() {
        return false;
    }
    let mut unique = std::collections::HashSet::with_capacity(entries.len());
    entries
        .iter()
        .all(|(k, _)| keys.contains(k) && unique.insert(k.as_str()))
}

/// Lowers `pointer.buf[pointer.off]` for a dereferenced slot, collapsing any `ptr_add` zero-guard
/// and folding `{ buf, off }` object literals (including after a `Seq` setup) directly to
/// `buf[off]` without allocating a temporary slot object.
pub(super) fn slot_element_unwrapped(cx: &mut JsCx<'_>, pointer: Expr) -> Expr {
    let (prefix, target) = slot_element_target_parts(cx, pointer);
    sequenced_vec(prefix, target.into_expr())
}

fn slot_element_target_parts(cx: &mut JsCx<'_>, pointer: Expr) -> (Vec<Expr>, jsast::AssignTarget) {
    let pointer = unwrap_offset_cond(pointer);
    let (prefix, tail) = peel_seq(pointer);
    if let Some(slot) = parse_slot_literal(&tail) {
        return (
            Vec::new(),
            jsast::AssignTarget::index(sequenced_vec(prefix, slot.buf.clone()), slot.off.clone()),
        );
    }
    let rebuilt = sequenced_vec(prefix, tail);
    let (setup, slot) = cx.reread(rebuilt, &[BUF, OFF]);
    (setup.into_iter().collect(), ptr::slot_element_target(slot))
}

/// Splits a comma sequence into `(prefix_exprs, tail_expr)`, leaving non-sequences untouched.
pub(super) fn peel_seq(expr: Expr) -> (Vec<Expr>, Expr) {
    match expr {
        Expr::Seq(mut items) if !items.is_empty() => {
            let tail = items.pop().expect("non-empty seq");
            (items, tail)
        }
        other => (Vec::new(), other),
    }
}

/// Borrowed counterpart to [`peel_seq`].
pub(super) fn peel_seq_ref(expr: &Expr) -> (&[Expr], &Expr) {
    match expr {
        Expr::Seq(items) => match items.split_last() {
            Some((tail, prefix)) => (prefix, tail),
            None => (&[], expr),
        },
        other => (&[], other),
    }
}

fn peel_seq_stmts(mut expr: Expr) -> (Vec<Stmt>, Expr) {
    let mut stmts = Vec::new();
    loop {
        match expr {
            Expr::Seq(mut items) => {
                if let Some(tail) = items.pop() {
                    for setup in items {
                        stmts.push(jsast::expr_stmt(setup));
                    }
                    expr = tail;
                } else {
                    expr = Expr::Seq(items);
                    break;
                }
            }
            other => return (stmts, other),
        }
    }
    (stmts, expr)
}

/// Prepends `pre` expressions before `tail` as a comma sequence when `pre` is non-empty.
pub(super) fn sequenced_vec(mut pre: Vec<Expr>, tail: Expr) -> Expr {
    if pre.is_empty() {
        tail
    } else {
        pre.push(tail);
        jsast::seq(pre)
    }
}

/// If `expr` is `__rt.bytes_str(b, o, l)`, returns `Ok((b, o, l))`.
pub(super) fn bytes_str_args(expr: Expr) -> Result<(Expr, Expr, Expr), Expr> {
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

/// Walks a chain of 1-field `#[repr(Rust/C)]` structs (e.g. `UnsafeCell<usize>`,
/// `AtomicUsize`, `AtomicPtr<T>`, `Cell<usize>`) from `from` down to `to` where every step
/// has a single non-ZST named field at offset 0 of matching byte size.
fn single_field_struct_chain_for(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> Option<Vec<String>> {
    let to = table.peeled(to);
    let target_size = size_of(table, to)?;
    if target_size == 0 {
        return None;
    }
    let mut current = table.peeled(from);
    if current == to {
        return None;
    }
    let mut keys = Vec::new();
    for _ in 0..4 {
        let desc = table.get(current)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || !table.is_indirect(current)
            || desc.candidate().is_special_repr()
            || desc.layout.size() != Some(target_size)
        {
            return None;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let mut live = fields.iter().filter(|f| !table.is_zst(f.ty));
        let field = live.next()?;
        if live.next().is_some() || field.offset != 0 {
            return None;
        }
        let FieldKey::Name(name_id) = field.key else {
            return None;
        };
        let key = interns.str(name_id)?;
        if key == "__proto__" {
            return None;
        }
        keys.push(key.to_owned());
        current = table.peeled(field.ty);
        if current == to {
            return Some(keys);
        }
    }
    None
}

fn fold_single_field_pod_elem_view_with(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
    value: &Expr,
    dag: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Expr> {
    let keys = single_field_struct_chain_for(table, interns, from, to)?;
    let is_obj_expr = |e: &Expr| {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, e.clone()),
                jsast::string("object"),
            ),
        )
    };
    let build_chain_cond_and_result = |alloc_t: &mut dyn FnMut() -> String,
                                       mut cond: Expr,
                                       first_read: Expr,
                                       initial_pr: Expr|
     -> (Expr, Expr) {
        let t0_name = alloc_t();
        let t0 = jsast::id(t0_name.clone());
        let step0 = jsast::seq(vec![
            jsast::assign(jsast::AssignTarget::ident(t0_name), first_read),
            is_obj_expr(&t0),
        ]);
        cond = jsast::binary(BinOp::And, cond, step0);
        let mut cur = t0;
        let mut prev_pr = initial_pr;
        for key in &keys[..keys.len() - 1] {
            prev_pr = jsast::object_of(vec![
                (BUF, cur.clone()),
                (OFF, jsast::string(key.as_str())),
                (PtrProp::Provenance.as_str(), prev_pr),
            ]);
            let next_name = alloc_t();
            let next_id = jsast::id(next_name.clone());
            let read = prop_access(cur, key);
            let step = jsast::seq(vec![
                jsast::assign(jsast::AssignTarget::ident(next_name), read),
                is_obj_expr(&next_id),
            ]);
            cond = jsast::binary(BinOp::And, cond, step);
            cur = next_id;
        }
        let last_key = keys.last().expect("non-empty chain");
        let result = jsast::object_of(vec![
            (BUF, cur),
            (OFF, jsast::string(last_key.as_str())),
            (PtrProp::Provenance.as_str(), prev_pr),
        ]);
        (cond, result)
    };

    // Shape A: syntactic field slot `{ $b: base, $o: "field"[, $f: 1] }`.
    let (mut prefix, tail) = peel_seq(value.clone());
    if let Some(slot) = parse_slot_literal(&tail) {
        let has_f = match slot.kind {
            SlotLiteralKind::Plain => Some(false),
            SlotLiteralKind::OwnedField { flag } if is_one_num(flag) => Some(true),
            _ => None,
        };
        if let (Some(has_f), Expr::Str(field)) = (has_f, slot.off) {
            if !is_non_object_literal(slot.buf) {
                let base = slot.buf.clone();
                let field = field.clone();
                let base_ref = if matches!(&base, Expr::Ident(_)) {
                    base
                } else {
                    let tb_name = alloc_temp();
                    prefix.push(jsast::assign(
                        jsast::AssignTarget::ident(tb_name.clone()),
                        base,
                    ));
                    jsast::id(tb_name)
                };
                let slot = if has_f {
                    ptr::owned_field_slot(base_ref.clone(), jsast::string(field.as_str()))
                } else {
                    ptr::slot(base_ref.clone(), jsast::string(field.as_str()))
                };
                let first_read = prop_access(base_ref.clone(), &field);
                let (cond, fast) = build_chain_cond_and_result(
                    alloc_temp,
                    is_obj_expr(&base_ref),
                    first_read,
                    slot.clone(),
                );
                let fallback = shim_call(
                    ShimHelper::PodElemView,
                    vec![slot, jsast::num(1.0), dag.clone()],
                );
                return Some(sequenced_vec(prefix, jsast::cond(cond, fast, fallback)));
            }
        }
    }

    // Shape C: local/parameter pointer `p` — check `typeof p.$o === "string"` (skipping
    // numeric-offset array/view paths cleanly without touching any private WeakMap tables).
    if prefix.is_empty() && matches!(&tail, Expr::Ident(_)) {
        let p = tail;
        let base_guard = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        is_obj_expr(&p),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(p.clone(), ptr::SCALE),
                            jsast::undefined(),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p.clone(), ptr::WINDOW),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, ptr::slot_off(p.clone())),
                    jsast::string("string"),
                ),
            ),
            is_obj_expr(&ptr::slot_buf(p.clone())),
        );
        let first_read = jsast::index(ptr::slot_buf(p.clone()), ptr::slot_off(p.clone()));
        let (cond, fast) =
            build_chain_cond_and_result(alloc_temp, base_guard, first_read, p.clone());
        let fallback = shim_call(
            ShimHelper::PodElemView,
            vec![p, jsast::num(1.0), dag.clone()],
        );
        return Some(jsast::cond(cond, fast, fallback));
    }

    None
}

fn is_non_object_literal(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Null
            | Expr::Undefined
            | Expr::Num(_)
            | Expr::RawNum(_)
            | Expr::Bool(_)
            | Expr::Str(_)
            | Expr::BigInt(_)
    )
}

fn is_valid_js_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn prop_access(obj: Expr, key: &str) -> Expr {
    if is_valid_js_ident(key) {
        jsast::member(obj, key)
    } else {
        jsast::index(obj, jsast::string(key))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AddrWrap {
    Bare,
    U32,
    I32,
}

fn unwrap_addr_ptr_wrapped(expr: &Expr) -> Option<(Expr, Expr, AddrWrap)> {
    let (inner, wrap) = match expr {
        Expr::Binary(BinOp::UShr, lhs, rhs) if is_zero_num(rhs) => (lhs.as_ref(), AddrWrap::U32),
        Expr::Binary(BinOp::BitOr, lhs, rhs) if is_zero_num(rhs) => (lhs.as_ref(), AddrWrap::I32),
        other => (other, AddrWrap::Bare),
    };
    let Expr::Call(callee, args) = inner else {
        return None;
    };
    if let [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(align)] = args.as_slice() {
        if match_shim_member(callee) == Some(ShimHelper::Addr) && jsast::is_droppable(align) {
            return Some((ptr.clone(), align.clone(), wrap));
        }
    }
    None
}

fn exact_u32_lit(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) =>
        {
            Some(*n as u32)
        }
        Expr::RawNum(s) => s.parse::<u32>().ok(),
        _ => None,
    }
}

fn exact_i32_lit(expr: &Expr) -> Option<i32> {
    match expr {
        Expr::Num(n)
            if n.is_finite()
                && n.fract() == 0.0
                && *n >= f64::from(i32::MIN)
                && *n <= f64::from(i32::MAX) =>
        {
            Some(*n as i32)
        }
        Expr::Unary(UnOp::Neg, inner) => {
            if let Expr::Num(n) = inner.as_ref() {
                let neg = -*n;
                if neg.is_finite()
                    && neg.fract() == 0.0
                    && neg >= f64::from(i32::MIN)
                    && neg <= f64::from(i32::MAX)
                {
                    return Some(neg as i32);
                }
            }
            None
        }
        Expr::RawNum(s) => s.parse::<i32>().ok(),
        _ => None,
    }
}

fn unwrap_addr_ptr_for_mask(expr: &Expr, mask: u32) -> Option<(Expr, Expr)> {
    let mut cur = expr;
    loop {
        match cur {
            Expr::Binary(BinOp::UShr | BinOp::BitOr, lhs, rhs) if is_zero_num(rhs) => {
                cur = lhs.as_ref();
            }
            Expr::Binary(BinOp::BitAnd, lhs, rhs) => {
                if let Some(m) = exact_u32_lit(rhs) {
                    if (m & mask) == mask {
                        cur = lhs.as_ref();
                        continue;
                    }
                }
                if let Some(m) = exact_u32_lit(lhs) {
                    if (m & mask) == mask {
                        cur = rhs.as_ref();
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    let Expr::Call(callee, args) = cur else {
        return None;
    };
    if let [jsast::ArgOrElem::Value(ptr), jsast::ArgOrElem::Value(align)] = args.as_slice() {
        if match_shim_member(callee) == Some(ShimHelper::Addr) && jsast::is_droppable(align) {
            return Some((ptr.clone(), align.clone()));
        }
    }
    None
}

/// Matches a strict comparison between `__rt.addr(ptr, align)` (optionally `>>> 0` or `| 0`) and:
/// - `0`: returns `__rt.ptr_is_null(ptr)` (or `__rt.ptr_is_null(ptr, align)` when `align != 1`);
/// - any non-16-aligned constant `C` (`(C & 15) != 0`, including `4294967295` / `usize::MAX` in
///   `Weak::is_dangling`, `-1` for `| 0`, and `1, 2, 4, 8` dangling alignments): guards `__rt.addr`
///   with `typeof ptr === "number"` and `__rt.ptr_align_mask(ptr, align, 15) === (C & 15)` so live
///   aligned pointers never trigger `_addr_mint` or `FinalizationRegistry.register`;
/// - any 16-aligned dangling constant `16 <= C < 4096`: handles bare integers directly and
///   short-circuits non-empty TypedArray offset-0 slots (`ArrayBuffer.isView(p.$b) && p.$b.byteLength > 0`)
///   without touching private `__rt._*` state or minting a synthetic address.
pub fn simplify_addr_zero_eq(lhs: &Expr, rhs: &Expr) -> Option<Expr> {
    let ((ptr, align, wrap), const_expr) = if let Some(info) = unwrap_addr_ptr_wrapped(lhs) {
        (info, rhs)
    } else {
        (unwrap_addr_ptr_wrapped(rhs)?, lhs)
    };

    if is_zero_num(const_expr) {
        let args = if is_one_num(&align) {
            vec![ptr]
        } else {
            vec![ptr, align]
        };
        return Some(shim_call(ShimHelper::PtrIsNull, args));
    }

    // Non-zero constant fast paths evaluate `ptr` in multiple positions, so require a cheap
    // side-effect-free expression.
    if !duplicable(&ptr, &[]) {
        return None;
    }

    let c_u32 = match wrap {
        AddrWrap::U32 | AddrWrap::Bare => exact_u32_lit(const_expr)?,
        AddrWrap::I32 => exact_i32_lit(const_expr)? as u32,
    };
    if c_u32 == 0 {
        return None;
    }

    let num_val = match wrap {
        AddrWrap::Bare => ptr.clone(),
        AddrWrap::U32 => jsast::u32_wrap(ptr.clone()),
        AddrWrap::I32 => jsast::binary(BinOp::BitOr, ptr.clone(), jsast::num(0.0)),
    };
    let num_cmp = jsast::binary(BinOp::StrictEq, num_val, const_expr.clone());

    let addr_call = shim_call(ShimHelper::Addr, vec![ptr.clone(), align.clone()]);
    let addr_val = match wrap {
        AddrWrap::Bare => addr_call,
        AddrWrap::U32 => jsast::u32_wrap(addr_call),
        AddrWrap::I32 => jsast::binary(BinOp::BitOr, addr_call, jsast::num(0.0)),
    };
    let addr_cmp = jsast::binary(BinOp::StrictEq, addr_val, const_expr.clone());

    let is_num = jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, ptr.clone()),
        jsast::string("number"),
    );
    let non_nullish = jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictNe, ptr.clone(), jsast::null()),
        jsast::binary(BinOp::StrictNe, ptr.clone(), jsast::undefined()),
    );

    let low = c_u32 & 15;
    if low != 0 {
        // Every synthetic base minted by `_addr_mint` is a multiple of at least 16, and
        // `_zst_addr` (`2^29`) is also a multiple of 16, so `ptr_align_mask(ptr, align, 15)`
        // filters out all offset-0 / 16-aligned live pointers without minting.
        let mask_match = jsast::binary(
            BinOp::StrictEq,
            shim_call(ShimHelper::PtrAlignMask, vec![ptr, align, jsast::num(15.0)]),
            jsast::num(f64::from(low)),
        );
        let obj_branch = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, non_nullish, mask_match),
            addr_cmp,
        );
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    if c_u32 < 4096 {
        // 16-aligned dangling constant `16 <= C < 4096`: a live non-empty TypedArray slot at
        // offset 0 with no `$pr`/`$f` cannot be `_dangling(C)` (which uses frozen empty `[]`),
        // `_boxed`, or `_field_view_of`, and its synthetic base is always in `[4096, 2^32 - span]`.
        // Uses only standard JS predicates so InlinePrelude/ESM shim pruning is unaffected.
        let is_live_typed_array_slot0 = [
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, ptr.clone()),
                jsast::string("object"),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
            jsast::binary(BinOp::StrictEq, ptr::slot_off(ptr.clone()), jsast::num(0.0)),
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![ptr::slot_buf(ptr.clone())],
            ),
            jsast::binary(
                BinOp::Gt,
                jsast::member(ptr::slot_buf(ptr), "byteLength"),
                jsast::num(0.0),
            ),
        ]
        .into_iter()
        .reduce(|acc, item| jsast::binary(BinOp::And, acc, item))
        .expect("non-empty predicate list");

        let obj_branch = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                non_nullish,
                jsast::not(is_live_typed_array_slot0),
            ),
            addr_cmp,
        );
        return Some(jsast::cond(is_num, num_cmp, obj_branch));
    }

    None
}

/// Matches `__rt.addr(ptr, size)` (optionally wrapped in `>>> 0`, `| 0`, or a wider bitmask)
/// masked by a power-of-two alignment mask `mask` in `{1, 3, 7, 15}` (via `& mask` or unsigned
/// `% (mask + 1)`), returning `__rt.ptr_align_mask(ptr, size, mask)` so callers avoid `_addr_mint`.
///
/// Sound because every synthetic base minted by `_addr_mint` is a multiple of at least 16
/// (`k >= 4`), and `_zst_addr` (`2^29`) is also a multiple of 16.
pub fn simplify_addr_align_mask(addr_expr: &Expr, mask: u32) -> Option<Expr> {
    if !matches!(mask, 1 | 3 | 7 | 15) {
        return None;
    }
    let (ptr, size) = unwrap_addr_ptr_for_mask(addr_expr, mask)?;
    Some(shim_call(
        ShimHelper::PtrAlignMask,
        vec![ptr, size, jsast::num(f64::from(mask))],
    ))
}

/// Canonical byte stride passed as the 2nd argument to `__rt.addr(ptr, stride)` /
/// `__rt.ptr_align_mask` / `__rt.ptr_is_null` / `__rt.addr_diff` for `pointee`.
pub(super) fn ptr_addr_stride(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    size_of(table, elem)
        .filter(|&s| s > 0)
        .or_else(|| value::align_of(table, elem))
        .unwrap_or(1)
        .max(1)
}

/// Source pointer and byte stride of a 32-bit `PtrToInt` SSA op (`PointerExposeProvenance` or
/// thin raw-pointer / non-boxing-ref `Transmute` to a 32-bit `Number` integer).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PtrToIntSource {
    pub ptr: ValueId,
    pub stride: u64,
}

/// How an SSA `PtrToInt` root op is lowered instead of eager `__rt.addr(ptr, stride)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PtrToIntRootPlan {
    /// Emit `__rt.ptr_align_mask(ptr, stride, mask)` in place at the `PtrToInt` site (`mask` in
    /// `{1, 3, 7, 15}`).
    AlignMask {
        source: PtrToIntSource,
        mask: u32,
        /// For inline `Intrinsic` transmutes with a downstream effect before the use site.
        eager_temp: bool,
    },
    /// Skip emitting the `PtrToInt` op (and its pure aliases); every consumer lowers directly from
    /// `source` via `__rt.addr_diff` or `simplify_addr_zero_eq`.
    Deferred(PtrToIntSource),
}

/// Direct `__rt.addr_diff(lhs, rhs[, stride])` lowering for a 32-bit `Sub` / `wrapping_sub` /
/// `unchecked_sub` op whose operands both originate from same-stride `PtrToInt` roots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct AddrDiffLowering {
    pub lhs_ptr: ValueId,
    pub rhs_ptr: ValueId,
    pub stride: u64,
    pub signed: bool,
    pub eager_temp: bool,
}

/// Direct `simplify_addr_zero_eq` lowering for a 32-bit `Eq` / `Ne` comparison of a deferred
/// `PtrToInt` value against `0`, a non-16-aligned constant, or a 16-aligned constant `< 4096`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct AddrZeroEqLowering {
    pub ptr: ValueId,
    pub stride: u64,
    pub cmp_signed: bool,
    pub const_u32: u32,
    pub negated: bool,
    pub eager_temp: bool,
}

/// Precomputed per-function typed SSA `PtrToInt` lowering plan.
#[derive(Default)]
pub(super) struct PtrToIntAnalysis {
    pub roots: BTreeMap<ValueId, PtrToIntRootPlan>,
    pub skipped_aliases: BTreeSet<ValueId>,
    pub addr_diffs: BTreeMap<ValueId, AddrDiffLowering>,
    pub addr_zero_eqs: BTreeMap<ValueId, AddrZeroEqLowering>,
    pub switch_zero_eqs: BTreeMap<ValueId, (PtrToIntSource, bool)>,
    pub align_masked_values: BTreeMap<ValueId, u32>,
}

impl PtrToIntAnalysis {
    /// Whether `value` is a deferred `PtrToInt` root or skipped alias that needs no `let` binding.
    pub(super) fn is_skipped_decl(&self, value: ValueId) -> bool {
        matches!(self.roots.get(&value), Some(PtrToIntRootPlan::Deferred(_)))
            || self.skipped_aliases.contains(&value)
    }
}

fn is_32_num_int(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if table.int_repr(ty) != IntRepr::Number {
        return None;
    }
    match table.int_info(ty) {
        Some((signed, 32)) => Some(signed),
        _ => None,
    }
}

fn ptr_to_int_source(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
    byte_views: &BTreeMap<ValueId, super::ByteView>,
    carried_pairs: &BTreeMap<ValueId, super::rvalue::CarriedPair>,
) -> Option<(ValueId, PtrToIntSource)> {
    let result = op.result?;
    if carried_pairs.contains_key(&result) || byte_views.contains_key(&result) {
        return None;
    }
    let result_ty = func.values[result].ty;
    is_32_num_int(table, result_ty)?;
    match &op.kind {
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v,
            from,
            to,
        } => {
            is_32_num_int(table, *to)?;
            if byte_views.contains_key(v) {
                return None;
            }
            let stride = match value::pointee_of(table, *from) {
                Some(pointee) => ptr_addr_stride(table, pointee),
                None if matches!(value::kind(table, *from), Some(TypeKind::FnPtr { .. })) => 1,
                None => return None,
            };
            Some((result, PtrToIntSource { ptr: *v, stride }))
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            from,
            to,
        } => {
            is_32_num_int(table, *to)?;
            thin_transmute_ptr_source(table, *v, *from, byte_views).map(|src| (result, src))
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1
                && matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) =>
        {
            let v = args[0];
            let from = func.values[v].ty;
            thin_transmute_ptr_source(table, v, from, byte_views).map(|src| (result, src))
        }
        _ => None,
    }
}

fn thin_transmute_ptr_source(
    table: &TypeTable,
    v: ValueId,
    from: TypeId,
    byte_views: &BTreeMap<ValueId, super::ByteView>,
) -> Option<PtrToIntSource> {
    if byte_views.contains_key(&v) {
        return None;
    }
    let peeled_from = table.peeled(from);
    if matches!(
        value::kind(table, peeled_from),
        Some(TypeKind::FnPtr { .. })
    ) {
        return Some(PtrToIntSource { ptr: v, stride: 1 });
    }
    let pointee = value::pointee_of(table, from)?;
    let peeled_pointee = table.peeled(pointee);
    let thin = table
        .get(peeled_pointee)
        .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
    if !thin {
        return None;
    }
    // Only admit references when `unsize::ref_value_to_raw` is a pure identity (never boxes via
    // `__rt.box` or wraps via `__rt.tail_raw`), so deferring cannot change box identity.
    let raw_or_identity_ref = value::is_raw(table, from)
        || (table.unsized_tail(pointee).is_none()
            && (!value::is_slot_pointee(table, pointee) || !table.is_indirect(pointee)));
    if !raw_or_identity_ref {
        return None;
    }
    Some(PtrToIntSource {
        ptr: v,
        stride: ptr_addr_stride(table, pointee),
    })
}

fn is_non_mutating_between(op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|n| {
            matches!(
                n,
                "transmute"
                    | "transmute_unchecked"
                    | "ptr_metadata"
                    | "offset"
                    | "arith_offset"
                    | "aggregate_raw_ptr"
                    | "slice_get_unchecked"
                    | "read_via_copy"
                    | "wrapping_add"
                    | "wrapping_sub"
                    | "wrapping_mul"
                    | "unchecked_add"
                    | "unchecked_sub"
                    | "unchecked_mul"
                    | "unchecked_div"
                    | "exact_div"
                    | "unchecked_rem"
                    | "unchecked_shl"
                    | "unchecked_shr"
                    | "saturating_add"
                    | "saturating_sub"
                    | "disjoint_bitor"
                    | "rotate_left"
                    | "rotate_right"
                    | "ctlz"
                    | "ctlz_nonzero"
                    | "cttz"
                    | "cttz_nonzero"
                    | "ctpop"
                    | "bswap"
                    | "bitreverse"
            )
        }),
        kind => crate::lower::fuse::op_purity(kind) != crate::lower::fuse::Purity::Effect,
    }
}

fn has_intervening_effect(
    func: &Func,
    interns: &Interns,
    block: RBlockId,
    start_idx: usize,
    end_idx: usize,
) -> bool {
    let blk = &func.blocks[block];
    for idx in (start_idx + 1)..end_idx {
        if let Some(op) = blk.op(idx) {
            if !is_non_mutating_between(op, interns) {
                return true;
            }
        }
    }
    false
}

fn const_scalar_u32(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> Option<u32> {
    for _ in 0..8 {
        let (bi, oi) = defs.get(v).copied().flatten()?;
        let op = func.blocks[RBlockId(bi)].op(oi as usize)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let ty = func.values[v].ty;
                if table.int_repr(ty) != IntRepr::Number {
                    return None;
                }
                let (_, width) = table.int_info(ty)?;
                if width > 32 {
                    return None;
                }
                let val = if width < 32 {
                    (*bits as u32) & ((1u32 << width) - 1)
                } else {
                    *bits as u32
                };
                return Some(val);
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

fn round_align_mask(mask: u32) -> u32 {
    if mask <= 1 {
        1
    } else if mask <= 3 {
        3
    } else if mask <= 7 {
        7
    } else {
        15
    }
}

fn is_zero_eq_const_eligible(c_u32: u32) -> bool {
    c_u32 == 0 || (c_u32 & 15) != 0 || (16..4096).contains(&c_u32)
}

fn match_sub_32_op(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op: &Op,
) -> Option<(ValueId, ValueId, ValueId, bool)> {
    let res = op.result?;
    let signed = is_32_num_int(table, func.values[res].ty)?;
    match &op.kind {
        OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        } => {
            is_32_num_int(table, *ty)?;
            Some((res, *l, *r, signed))
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && matches!(interns.str(*name), Some("wrapping_sub" | "unchecked_sub")) =>
        {
            is_32_num_int(table, func.values[args[0]].ty)?;
            is_32_num_int(table, func.values[args[1]].ty)?;
            Some((res, args[0], args[1], signed))
        }
        _ => None,
    }
}

struct PtrToIntCx<'a> {
    func: &'a Func,
    plan: &'a super::Plan,
    table: &'a TypeTable,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: IndexVec<ValueId, Vec<RBlockId>>,
}

impl PtrToIntCx<'_> {
    fn has_effect_after_inline_def(&self, block: RBlockId, def_idx: usize, val: ValueId) -> bool {
        for &(ub, ui) in &self.op_uses[val] {
            if ub != block
                || ui <= def_idx
                || has_intervening_effect(self.func, self.interns, block, def_idx, ui)
            {
                return true;
            }
        }
        let op_count = self.func.blocks[block].plain_ops.len()
            + usize::from(matches!(self.func.blocks[block].term, RTerm::Invoke { .. }));
        for &tb in &self.term_uses[val] {
            if tb != block
                || has_intervening_effect(self.func, self.interns, block, def_idx, op_count)
            {
                return true;
            }
        }
        false
    }

    fn const_u32(&self, v: ValueId) -> Option<u32> {
        const_scalar_u32(self.func, self.table, self.defs, v)
    }

    /// If `op` at `(ub, ui)` is a pure same-block 32-bit `Copy`/`Move`/`IntToInt` alias of `cur`
    /// with no intervening effect since `(root_blk, root_idx)`, returns `Ok(Some(res))`. Returns
    /// `Ok(None)` if `op` is a non-alias op (caller should inspect as leaf), or `Err(())` if an
    /// alias op fails the same-block/no-effect/32-bit check.
    fn try_same_block_32_alias(
        &self,
        op: &Op,
        cur: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        ub: RBlockId,
        ui: usize,
    ) -> Result<Option<ValueId>, ()> {
        let is_alias = match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == cur => true,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                to,
                ..
            } if *src == cur => is_32_num_int(self.table, *to).is_some(),
            _ => return Ok(None),
        };
        if !is_alias
            || ub != root_blk
            || ui <= root_idx
            || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
        {
            return Err(());
        }
        let res = op.result.ok_or(())?;
        is_32_num_int(self.table, self.func.values[res].ty).ok_or(())?;
        Ok(Some(res))
    }

    fn classify_align_mask_only(&self, root_v: ValueId) -> Option<(u32, Vec<ValueId>)> {
        let mut visited: BTreeMap<ValueId, bool> = BTreeMap::from([(root_v, false)]);
        let mut queue: VecDeque<(ValueId, bool)> = VecDeque::from([(root_v, false)]);
        let mut direct_aliases = vec![root_v];
        let mut union_mask = 0u32;
        let mut saw_mask_use = false;

        while let Some((cur, transformed)) = queue.pop_front() {
            if !self.term_uses[cur].is_empty() {
                return None;
            }
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let res = op.result?;
                        if visited.insert(res, transformed).is_none() {
                            if !transformed {
                                direct_aliases.push(res);
                            }
                            queue.push_back((res, transformed));
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } if *src == cur && self.table.int_repr(*to) == IntRepr::Number => {
                        let res = op.result?;
                        let next_t = match self.table.int_info(*to) {
                            Some((_, 32)) => transformed,
                            Some((false, 8 | 16)) => true,
                            _ => return None,
                        };
                        if visited.insert(res, next_t).is_none() {
                            if !next_t {
                                direct_aliases.push(res);
                            }
                            queue.push_back((res, next_t));
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::Neg | UnaryOp::Not,
                        v: src,
                        ty,
                    } if *src == cur && is_32_num_int(self.table, *ty).is_some() => {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Binary {
                        op:
                            BinaryOp::Add
                            | BinaryOp::AddUnchecked
                            | BinaryOp::Sub
                            | BinaryOp::SubUnchecked,
                        ty,
                        ..
                    } if is_32_num_int(self.table, *ty).is_some() => {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 2
                            && matches!(
                                self.interns.str(*name),
                                Some(
                                    "wrapping_add"
                                        | "unchecked_add"
                                        | "wrapping_sub"
                                        | "unchecked_sub"
                                )
                            )
                            && op.result.is_some_and(|r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            }) =>
                    {
                        let res = op.result?;
                        if visited.insert(res, true).is_none() {
                            queue.push_back((res, true));
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l,
                        r,
                        ..
                    } if (*l == cur) ^ (*r == cur) => {
                        let res = op.result?;
                        let res_ty = self.func.values[res].ty;
                        if self.table.int_repr(res_ty) != IntRepr::Number
                            || !self.table.int_info(res_ty).is_some_and(|(_, b)| b <= 32)
                        {
                            return None;
                        }
                        let other = if *l == cur { *r } else { *l };
                        let m = self.const_u32(other)?;
                        if (m & !15) != 0 {
                            return None;
                        }
                        union_mask |= m;
                        saw_mask_use = true;
                    }
                    OpKind::Binary {
                        op: BinaryOp::Rem,
                        l,
                        r,
                        ..
                    } if *l == cur && *r != cur => {
                        let res = op.result?;
                        let res_ty = self.func.values[res].ty;
                        if self.table.int_repr(res_ty) != IntRepr::Number
                            || !self
                                .table
                                .int_info(res_ty)
                                .is_some_and(|(signed, b)| !signed && b <= 32)
                        {
                            return None;
                        }
                        let c = self.const_u32(*r)?;
                        if !matches!(c, 2 | 4 | 8 | 16) {
                            return None;
                        }
                        union_mask |= c - 1;
                        saw_mask_use = true;
                    }
                    _ => return None,
                }
            }
        }

        (saw_mask_use && union_mask > 0).then(|| (round_align_mask(union_mask), direct_aliases))
    }

    fn classify_zero_eq_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
    ) -> Option<ZeroEqPlan> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<ValueId> = Vec::new();
        let mut cmps: Vec<(ValueId, AddrZeroEqLowering)> = Vec::new();
        let mut switches: Vec<(ValueId, bool)> = Vec::new();
        let op_count = self.func.blocks[root_blk].plain_ops.len()
            + usize::from(matches!(
                self.func.blocks[root_blk].term,
                RTerm::Invoke { .. }
            ));

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = self
                    .try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    .ok()?
                {
                    if visited.insert(res) {
                        aliases.push(res);
                        queue.push_back(res);
                    }
                    continue;
                }
                let OpKind::Binary {
                    op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                    l,
                    r,
                    ..
                } = &op.kind
                else {
                    return None;
                };
                if ub != root_blk
                    || ui <= root_idx
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
                    || !((*l == cur) ^ (*r == cur))
                {
                    return None;
                }
                let other = if *l == cur { *r } else { *l };
                let cmp_signed = is_32_num_int(self.table, self.func.values[cur].ty)?;
                let c_u32 = self.const_u32(other)?;
                if !is_zero_eq_const_eligible(c_u32) {
                    return None;
                }
                let cmp_res = op.result?;
                let eager_temp = self.plan.inline.contains(&cmp_res)
                    && self.has_effect_after_inline_def(ub, ui, cmp_res);
                cmps.push((
                    cmp_res,
                    AddrZeroEqLowering {
                        ptr: source.ptr,
                        stride: source.stride,
                        cmp_signed,
                        const_u32: c_u32,
                        negated: *bin == BinaryOp::Ne,
                        eager_temp,
                    },
                ));
            }
            for &tb in &self.term_uses[cur] {
                if tb != root_blk
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, op_count)
                {
                    return None;
                }
                let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &self.func.blocks[tb].term
                else {
                    return None;
                };
                if *scrut != cur
                    || cases.len() != 1
                    || cases[0].target.args.contains(&cur)
                    || default.args.contains(&cur)
                {
                    return None;
                }
                let scrut_signed = is_32_num_int(self.table, *scrut_ty)?;
                let c_u32 =
                    crate::lower::plan::decode(self.table, *scrut_ty, cases[0].value) as u32;
                if !is_zero_eq_const_eligible(c_u32)
                    || (c_u32 != 0 && self.plan.inline.contains(&source.ptr))
                {
                    return None;
                }
                switches.push((cur, scrut_signed));
            }
        }

        let total = cmps.len() + switches.len();
        if total == 0 || (total > 1 && self.plan.inline.contains(&source.ptr)) {
            return None;
        }
        Some(ZeroEqPlan {
            aliases,
            cmps,
            switches,
        })
    }

    fn classify_sub_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
    ) -> Option<SubOnlyPlan> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<ValueId> = Vec::new();
        let mut subs: Vec<(ValueId, RBlockId, usize)> = Vec::new();
        let mut operand_reads = 0usize;

        while let Some(cur) = queue.pop_front() {
            if !self.term_uses[cur].is_empty() {
                return None;
            }
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if let Some(res) = self
                    .try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    .ok()?
                {
                    if visited.insert(res) {
                        aliases.push(res);
                        queue.push_back(res);
                    }
                    continue;
                }
                let (sub_res, l, r, _) = match_sub_32_op(self.func, self.table, self.interns, op)?;
                if ub != root_blk
                    || ui <= root_idx
                    || has_intervening_effect(self.func, self.interns, root_blk, root_idx, ui)
                {
                    return None;
                }
                operand_reads += usize::from(l == cur) + usize::from(r == cur);
                if !subs.iter().any(|&(sr, _, _)| sr == sub_res) {
                    subs.push((sub_res, ub, ui));
                }
            }
        }

        if subs.is_empty() || (operand_reads > 1 && self.plan.inline.contains(&source.ptr)) {
            return None;
        }
        Some(SubOnlyPlan { aliases, subs })
    }
}

struct ZeroEqPlan {
    aliases: Vec<ValueId>,
    cmps: Vec<(ValueId, AddrZeroEqLowering)>,
    switches: Vec<(ValueId, bool)>,
}

struct SubOnlyPlan {
    aliases: Vec<ValueId>,
    subs: Vec<(ValueId, RBlockId, usize)>,
}

/// Analyzes typed SSA `PtrToInt` producers and their consumers to lower:
/// 1. Alignment-mask-only addresses (`& mask <= 15` / unsigned `% 2|4|8|16`) directly via
///    `__rt.ptr_align_mask(ptr, stride, union_mask)`;
/// 2. Null / non-16-aligned / `< 4096` constant equality-only addresses directly via
///    `simplify_addr_zero_eq` (`__rt.ptr_is_null` / guarded `ptr_align_mask`);
/// 3. Same-stride address differences (`Sub` / `wrapping_sub` / `unchecked_sub`) directly via
///    `__rt.addr_diff(p1, p2[, stride])`.
pub(super) fn analyze_ptr_to_int(
    func: &Func,
    plan: &super::Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    byte_views: &BTreeMap<ValueId, super::ByteView>,
    carried_pairs: &BTreeMap<ValueId, super::rvalue::CarriedPair>,
) -> PtrToIntAnalysis {
    let mut candidates: Vec<(ValueId, RBlockId, usize, PtrToIntSource, bool)> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some((res, source)) =
                ptr_to_int_source(func, table, interns, op, byte_views, carried_pairs)
            {
                candidates.push((
                    res,
                    bi,
                    oi,
                    source,
                    matches!(op.kind, OpKind::Intrinsic { .. }),
                ));
            }
        }
    }
    if candidates.is_empty() {
        return PtrToIntAnalysis::default();
    }

    let mut op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut term_uses: IndexVec<ValueId, Vec<RBlockId>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v];
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            let list = &mut term_uses[v];
            if list.last().copied() != Some(bi) {
                list.push(bi);
            }
        });
    }

    let cx = PtrToIntCx {
        func,
        plan,
        table,
        interns,
        defs,
        op_uses,
        term_uses,
    };
    let mut out = PtrToIntAnalysis::default();

    // Pass 1: Alignment-mask-only roots (emitted in place at def(root) -> safe across blocks/calls).
    for &(root_v, root_blk, root_idx, source, is_intrinsic) in &candidates {
        if let Some((mask, direct_aliases)) = cx.classify_align_mask_only(root_v) {
            let eager_temp = is_intrinsic
                && plan.inline.contains(&root_v)
                && cx.has_effect_after_inline_def(root_blk, root_idx, root_v);
            out.roots.insert(
                root_v,
                PtrToIntRootPlan::AlignMask {
                    source,
                    mask,
                    eager_temp,
                },
            );
            for alias in direct_aliases {
                out.align_masked_values.insert(alias, mask);
            }
        }
    }

    // Pass 2: Null / non-16-aligned / `< 4096` constant equality-only roots.
    for &(root_v, root_blk, root_idx, source, _) in &candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(plan_eq) = cx.classify_zero_eq_only(root_v, root_blk, root_idx, source) {
            out.roots.insert(root_v, PtrToIntRootPlan::Deferred(source));
            out.skipped_aliases.extend(plan_eq.aliases);
            out.addr_zero_eqs.extend(plan_eq.cmps);
            for (scrut_v, scrut_signed) in plan_eq.switches {
                out.switch_zero_eqs.insert(scrut_v, (source, scrut_signed));
            }
        }
    }

    // Pass 3: Same-stride `addr_diff` pairs (`Sub` / `SubUnchecked` / `wrapping_sub` / `unchecked_sub`).
    struct SubRootCand {
        source: PtrToIntSource,
        aliases: Vec<ValueId>,
        subs: Vec<(ValueId, RBlockId, usize)>,
    }
    let mut sub_roots: BTreeMap<ValueId, SubRootCand> = BTreeMap::new();
    let mut alias_to_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for &(root_v, root_blk, root_idx, source, _) in &candidates {
        if out.roots.contains_key(&root_v) {
            continue;
        }
        if let Some(SubOnlyPlan { aliases, subs }) =
            cx.classify_sub_only(root_v, root_blk, root_idx, source)
        {
            alias_to_root.insert(root_v, root_v);
            for &a in &aliases {
                alias_to_root.insert(a, root_v);
            }
            sub_roots.insert(
                root_v,
                SubRootCand {
                    source,
                    aliases,
                    subs,
                },
            );
        }
    }

    // Fixpoint prune: every `Sub` fed by a deferred root must pair with a live same-stride root.
    loop {
        let drop_roots: Vec<ValueId> = sub_roots
            .iter()
            .filter_map(|(&root_v, cand)| {
                let all_valid = cand.subs.iter().all(|&(_, sb, si)| {
                    let Some(op) = func.blocks[sb].op(si) else {
                        return false;
                    };
                    let Some((_, l, r, _)) = match_sub_32_op(func, table, interns, op) else {
                        return false;
                    };
                    let (Some(&rl), Some(&rr)) = (alias_to_root.get(&l), alias_to_root.get(&r))
                    else {
                        return false;
                    };
                    let (Some(cl), Some(cr)) = (sub_roots.get(&rl), sub_roots.get(&rr)) else {
                        return false;
                    };
                    cl.source.stride == cr.source.stride && cl.source.stride >= 1
                });
                (!all_valid).then_some(root_v)
            })
            .collect();
        if drop_roots.is_empty() {
            break;
        }
        for root_v in drop_roots {
            if let Some(removed) = sub_roots.remove(&root_v) {
                alias_to_root.remove(&root_v);
                for a in removed.aliases {
                    alias_to_root.remove(&a);
                }
            }
        }
    }

    for (&root_v, cand) in &sub_roots {
        out.roots
            .insert(root_v, PtrToIntRootPlan::Deferred(cand.source));
        out.skipped_aliases.extend(&cand.aliases);
        for &(sub_res, sb, si) in &cand.subs {
            if out.addr_diffs.contains_key(&sub_res) {
                continue;
            }
            let op = func.blocks[sb].op(si).expect("validated sub op");
            let (_, l, r, signed) =
                match_sub_32_op(func, table, interns, op).expect("validated sub op");
            let sl = sub_roots[&alias_to_root[&l]].source;
            let sr = sub_roots[&alias_to_root[&r]].source;
            let eager_temp =
                plan.inline.contains(&sub_res) && cx.has_effect_after_inline_def(sb, si, sub_res);
            out.addr_diffs.insert(
                sub_res,
                AddrDiffLowering {
                    lhs_ptr: sl.ptr,
                    rhs_ptr: sr.ptr,
                    stride: sl.stride,
                    signed,
                    eager_temp,
                },
            );
        }
    }

    out
}

/// Whether `value` is a cheap, side-effect-free pointer expression safe to read multiple times.
pub(super) fn is_duplicable_ptr(value: &Expr) -> bool {
    duplicable(value, &[])
}

/// Whether reading `reads` off `value` several times costs no more than reading it once.
fn duplicable(value: &Expr, reads: &[&str]) -> bool {
    match value {
        Expr::Ident(_) => true,
        Expr::Member(object, _) => duplicable(object, reads),
        Expr::Index(object, index) => {
            duplicable(object, reads)
                && matches!(&**index, Expr::Num(_) | Expr::Str(_) | Expr::Ident(_))
        }
        Expr::Object(entries) => {
            !reads.is_empty()
                && reads
                    .iter()
                    .all(|name| jsast::folds_property(entries, name))
                && (reads.len() == 1 || entries.iter().all(|(_, v)| jsast::is_droppable(v)))
        }
        Expr::Array(items) => {
            !reads.is_empty()
                && items
                    .iter()
                    .all(|item| item.as_value().is_some_and(jsast::is_droppable))
                && reads
                    .iter()
                    .all(|name| name.parse::<usize>().is_ok_and(|idx| idx < items.len()))
        }
        _ => false,
    }
}

/// Extracts `(prefix_stmts, buf, off)` from a window slot literal `{ $b, $o, $w: N }`
/// (or a comma sequence ending in one) with a statically non-`undefined` numeric `$w`.
fn match_window_slot_parts(expr: &Expr) -> Option<(&[Expr], &Expr, &Expr)> {
    let (prefix, tail) = peel_seq_ref(expr);
    let slot = parse_slot_literal(tail)?;
    let SlotLiteralKind::Window { width } = slot.kind else {
        return None;
    };
    matches!(width, Expr::Num(_) | Expr::RawNum(_)).then_some((prefix, slot.buf, slot.off))
}

/// Whether `expr` is a cheap, side-effect-free slot buffer/offset expression (`x`, `1`, `c.$b`,
/// `c.$o + 1`) safe to re-read up to 4 times without introducing a comma-sequence temp.
fn is_cheap_pure_slot_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) => true,
        Expr::Member(obj, _) => matches!(obj.as_ref(), Expr::Ident(_)),
        Expr::Binary(BinOp::Add | BinOp::Sub, l, r) => {
            is_cheap_pure_slot_expr(l) && is_cheap_pure_slot_expr(r)
        }
        _ => false,
    }
}

/// Whether `expr` only reads local/scalar bindings and performs pure scalar ops (no property
/// loads, array indexing, calls, or mutations), so writing fields on `target` cannot change it.
fn is_pure_local_scalar_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::RawNum(_)
        | Expr::Bool(_)
        | Expr::Str(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::BigInt(_) => true,
        Expr::Unary(jsast::UnOp::Not | jsast::UnOp::BitNot | jsast::UnOp::Neg, inner) => {
            is_pure_local_scalar_expr(inner)
        }
        Expr::Binary(
            BinOp::BitOr
            | BinOp::UShr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::StrictEq
            | BinOp::StrictNe
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge,
            lhs,
            rhs,
        ) => is_pure_local_scalar_expr(lhs) && is_pure_local_scalar_expr(rhs),
        _ => false,
    }
}

/// Simplifies `off + i` for a constant element stride `i`, folding `k + i` and `(base + k) + i`.
fn add_const_offset(off: &Expr, i: u64) -> Expr {
    const SAFE_OFFSET_LIMIT: f64 = 4_503_599_627_370_495.0;
    if i == 0 {
        return off.clone();
    }
    if let Expr::Num(base) = off {
        if base.is_finite() && base.fract() == 0.0 && base.abs() <= SAFE_OFFSET_LIMIT {
            return jsast::num(base + i as f64);
        }
    }
    if let Expr::Binary(BinOp::Add, base, rhs) = off {
        if let Expr::Num(k) = rhs.as_ref() {
            if k.is_finite() && k.fract() == 0.0 && k.abs() <= SAFE_OFFSET_LIMIT {
                return jsast::binary(BinOp::Add, (**base).clone(), jsast::num(k + i as f64));
            }
        }
    }
    jsast::binary(BinOp::Add, off.clone(), jsast::num(i as f64))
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

/// Whether `from` and `to` are two distinct homogeneous-element aggregates over the same leaf type
/// whose JS field shapes differ even though their Rust byte sizes match.
fn is_distinct_homogeneous_elems_pair(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> bool {
    if from == to {
        return false;
    }
    if super::pod_codec::classify_common_pod_elem_dags(table, interns, from, to).is_some() {
        return true;
    }
    let Some((leaf_ty, _, _)) = super::pod_codec::classify_pod_elem_dag_auto(table, interns, from)
    else {
        return false;
    };
    super::pod_codec::classify_pod_elem_dag(table, interns, to, leaf_ty, true).is_some()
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

/// Whether `from` and `to` are two distinct homogeneous-byte aggregates (e.g.
/// `GenericArray<u8, U64>` vs `GenericArray<GenericArray<u8, U64>, U1>`) whose JS field shapes
/// differ even though their Rust byte sizes match.
fn is_distinct_homogeneous_bytes_pair(
    table: &TypeTable,
    interns: &rcgjs_object::jir::Interns,
    from: TypeId,
    to: TypeId,
) -> bool {
    from != to
        && matches!(
            super::pod_codec::classify_pod_byte_dag(table, interns, from),
            Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
        && matches!(
            super::pod_codec::classify_pod_byte_dag(table, interns, to),
            Some((super::pod_codec::PodByteKind::HomogeneousBytes, _, _))
        )
}

/// Stable 32-bit fingerprint of `table.peeled(ty)` used to match equal-size tagged-enum payload
/// fields (`Option<String>` vs `String`) during `unscale` / `pod_field_unwrap`.
fn type_fp(table: &TypeTable, ty: TypeId) -> u32 {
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

/// `p.meta`, the metadata half of a fat pointer.
pub fn meta(pointer: Expr) -> Expr {
    jsast::member(pointer, META)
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

/// Returns `(signed, bits)` when `ty` (peeled) is a 16-, 32-, or 64-bit integer scalar eligible
/// for little-endian bitwise load/store lowering.
pub(super) fn scalar_int_le_spec(table: &TypeTable, ty: TypeId) -> Option<(bool, u32)> {
    let peeled = table.peeled(ty);
    if table.is_indirect(peeled) {
        return None;
    }
    match value::kind(table, peeled) {
        Some(TypeKind::Integer {
            signed,
            width: width @ (IntWidth::W16 | IntWidth::W32 | IntWidth::W64),
        }) => Some((*signed, width.bits())),
        _ => None,
    }
}

/// `off + k`, constant-folding numeric literals and eliding `+ 0`.
pub(super) fn offset_plus(off: &Expr, k: u64) -> Expr {
    if k == 0 {
        return off.clone();
    }
    if let Expr::Num(n) = off {
        return jsast::num(*n + k as f64);
    }
    jsast::binary(BinOp::Add, off.clone(), jsast::num(k as f64))
}

/// Inline little-endian bitwise load of a 16-bit or 32-bit integer from `buf[off + base_k ..]`.
pub(super) fn le_byte_load_32(
    buf: &Expr,
    off: &Expr,
    base_k: u64,
    bits: u32,
    signed: bool,
    mask_bytes: bool,
    int32_only: bool,
) -> Expr {
    let byte_at = |k: u64, mask: bool| {
        let idx = jsast::index(buf.clone(), offset_plus(off, base_k + k));
        if mask {
            jsast::binary(BinOp::BitAnd, idx, jsast::num(255))
        } else {
            idx
        }
    };
    match bits {
        16 => {
            let b0 = byte_at(0, mask_bytes);
            let b1 = byte_at(1, mask_bytes && !signed);
            let raw = jsast::binary(
                BinOp::BitOr,
                b0,
                jsast::binary(BinOp::Shl, b1, jsast::num(8)),
            );
            if signed {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                    jsast::num(16),
                )
            } else {
                raw
            }
        }
        32 => {
            let b0 = byte_at(0, mask_bytes);
            let b1 = byte_at(1, mask_bytes);
            let b2 = byte_at(2, mask_bytes);
            let b3 = byte_at(3, false);
            let lo16 = jsast::binary(
                BinOp::BitOr,
                b0,
                jsast::binary(BinOp::Shl, b1, jsast::num(8)),
            );
            let lo24 = jsast::binary(
                BinOp::BitOr,
                lo16,
                jsast::binary(BinOp::Shl, b2, jsast::num(16)),
            );
            let raw = jsast::binary(
                BinOp::BitOr,
                lo24,
                jsast::binary(BinOp::Shl, b3, jsast::num(24)),
            );
            if signed || int32_only {
                raw
            } else {
                jsast::u32_wrap(raw)
            }
        }
        _ => unreachable!("le_byte_load_32 only accepts 16 or 32 bits, got {bits}"),
    }
}

/// Inline little-endian bitwise load of a 64-bit integer as signed-`Int32` `(lo, hi)` pair.
pub(super) fn le_byte_load_64_pair(buf: &Expr, off: &Expr, mask_bytes: bool) -> (Expr, Expr) {
    (
        le_byte_load_32(buf, off, 0, 32, true, mask_bytes, true),
        le_byte_load_32(buf, off, 4, 32, true, mask_bytes, true),
    )
}

/// Inline little-endian bitwise store of `copy_count` (`1..=8`) low bytes from `(lo, hi)` into
/// `buf[off .. off + copy_count]`.
pub(super) fn le_byte_store_stmts(
    buf: &Expr,
    off: &Expr,
    lo: &Expr,
    hi: Option<&Expr>,
    copy_count: u64,
    dst_signed_byte: bool,
) -> Vec<Stmt> {
    let mut stmts = Vec::with_capacity(copy_count as usize);
    for k in 0..copy_count {
        let word = if k < 4 {
            lo
        } else {
            hi.expect("hi lane required for copy_count > 4")
        };
        let shift = (k % 4) * 8;
        let val = if dst_signed_byte {
            if shift == 24 {
                jsast::binary(BinOp::Shr, word.clone(), jsast::num(24))
            } else {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, word.clone(), jsast::num((24 - shift) as f64)),
                    jsast::num(24),
                )
            }
        } else if shift == 0 {
            jsast::binary(BinOp::BitAnd, word.clone(), jsast::num(255))
        } else if shift == 24 {
            jsast::binary(BinOp::UShr, word.clone(), jsast::num(24))
        } else {
            jsast::binary(
                BinOp::BitAnd,
                jsast::binary(BinOp::UShr, word.clone(), jsast::num(shift as f64)),
                jsast::num(255),
            )
        };
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(buf.clone(), offset_plus(off, k)),
            val,
        ));
    }
    stmts
}

/// `ArrayBuffer.isView(buf) && buf.constructor === <ctor>` (immune to Proxies, null, primitives,
/// and forged plain objects with a `.constructor` property).
fn is_typed_array_of(buf: &Expr, ctor: &str) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![buf.clone()],
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(buf.clone(), "constructor"),
            jsast::id(ctor),
        ),
    )
}

/// Short-circuiting runtime guard proving `ptr_id` names a flat, non-Proxy, non-freed,
/// non-retyped, non-fresh byte buffer (`Uint8Array`, `Int8Array` when `allow_i8`, or plain JS
/// `Array`) with `width` in-bounds bytes starting at `off_id`. Binds `buf_id = ptr_id.$b` and
/// `off_id = ptr_id.$o` inside the `&&` chain so the fast path reuses them with zero extra reads.
pub(super) fn flat_byte_buf_guard(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
    allow_i8: bool,
) -> Expr {
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let is_obj = and(
        jsast::binary(BinOp::StrictNe, ptr_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr_id.clone()),
            jsast::string("object"),
        ),
    );
    let no_tags = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_scale(ptr_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
        ),
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::PrefixView),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
        ),
    );
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    let is_u8_ta = is_typed_array_of(&buf_id, "Uint8Array");
    let is_plain_arr = and(
        jsast::call(
            jsast::member(jsast::id("Array"), "isArray"),
            vec![buf_id.clone()],
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::index(buf_id.clone(), rt_prop("_view_sym")),
            jsast::undefined(),
        ),
    );
    let buf_kind = if allow_i8 {
        let is_byte_ta = and(
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![buf_id.clone()],
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf_id.clone(), "constructor"),
                    jsast::id("Uint8Array"),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf_id.clone(), "constructor"),
                    jsast::id("Int8Array"),
                ),
            ),
        );
        jsast::binary(BinOp::Or, is_byte_ta, is_plain_arr)
    } else {
        jsast::binary(BinOp::Or, is_u8_ta, is_plain_arr)
    };
    let bind_and_check_buf = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(buf_var),
            ptr::slot_buf(ptr_id.clone()),
        ),
        buf_kind,
    ]);
    let off_bounds = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off_id.clone()),
                jsast::string("number"),
            ),
            jsast::binary(BinOp::Ge, off_id.clone(), jsast::num(0)),
        ),
        jsast::binary(
            BinOp::Le,
            offset_plus(&off_id, width),
            jsast::member(buf_id.clone(), "length"),
        ),
    );
    let bind_and_check_off = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(off_var),
            ptr::slot_off(ptr_id.clone()),
        ),
        off_bounds,
    ]);
    let mut guard = and(
        and(and(is_obj, no_tags), bind_and_check_buf),
        bind_and_check_off,
    );
    if cx.heap().raw_alloc_reachable {
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_var = cx.alloc_temp();
        let blk_id = jsast::id(blk_var.clone());
        let blk_ok = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf_id]),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, blk_id.clone(), jsast::undefined()),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(blk_id.clone(), "es"),
                        jsast::num(1),
                    ),
                    jsast::unary(UnOp::Not, jsast::member(blk_id, "fresh")),
                ),
            ),
        ]);
        guard = and(and(guard, not_freed_or_retyped), blk_ok);
    }
    guard
}

/// Narrower variant of [`flat_byte_buf_guard`] accepting only `Uint8Array` (unsigned 0..255).
fn flat_u8_ta_guard(
    cx: &mut JsCx<'_>,
    ptr_id: &Expr,
    buf_var: &str,
    off_var: &str,
    width: u64,
) -> Expr {
    let buf_id = jsast::id(buf_var);
    let off_id = jsast::id(off_var);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let rt_prop = |name: &str| jsast::member(jsast::id("__rt"), name);
    let is_obj = and(
        jsast::binary(BinOp::StrictNe, ptr_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, ptr_id.clone()),
            jsast::string("object"),
        ),
    );
    let no_tags = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::slot_scale(ptr_id.clone()),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::FieldOwned),
                jsast::undefined(),
            ),
        ),
        and(
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::PrefixView),
                jsast::undefined(),
            ),
            jsast::binary(
                BinOp::StrictEq,
                ptr::prop(ptr_id.clone(), PtrProp::Provenance),
                jsast::undefined(),
            ),
        ),
    );
    let bind_and_check_buf = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(buf_var),
            ptr::slot_buf(ptr_id.clone()),
        ),
        is_typed_array_of(&buf_id, "Uint8Array"),
    ]);
    let off_bounds = and(
        and(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, off_id.clone()),
                jsast::string("number"),
            ),
            jsast::binary(BinOp::Ge, off_id.clone(), jsast::num(0)),
        ),
        jsast::binary(
            BinOp::Le,
            offset_plus(&off_id, width),
            jsast::member(buf_id.clone(), "length"),
        ),
    );
    let bind_and_check_off = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident(off_var),
            ptr::slot_off(ptr_id.clone()),
        ),
        off_bounds,
    ]);
    let mut guard = and(
        and(and(is_obj, no_tags), bind_and_check_buf),
        bind_and_check_off,
    );
    if cx.heap().raw_alloc_reachable {
        let not_freed_or_retyped = and(
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_freed")),
                Expr::Bool(true),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::index(buf_id.clone(), rt_prop("_retyped")),
                Expr::Bool(true),
            ),
        );
        let blk_var = cx.alloc_temp();
        let blk_id = jsast::id(blk_var.clone());
        let blk_ok = jsast::seq(vec![
            jsast::assign(
                jsast::AssignTarget::ident(blk_var),
                shim_call(ShimHelper::BlkGet, vec![buf_id]),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, blk_id.clone(), jsast::undefined()),
                and(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(blk_id.clone(), "es"),
                        jsast::num(1),
                    ),
                    jsast::unary(UnOp::Not, jsast::member(blk_id, "fresh")),
                ),
            ),
        ]);
        guard = and(and(guard, not_freed_or_retyped), blk_ok);
    }
    guard
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::semantic::DefinitionId;
    use rcgjs_object::jir::types::{
        FieldDescriptor, JsFacts, LayoutFacts, TypeDescriptor, VariantDescriptor,
    };

    fn make_struct_desc(
        id: u128,
        size: u64,
        fields: Vec<FieldDescriptor>,
        name: rcgjs_object::jir::interns::StrId,
    ) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name,
                    fields: fields.clone(),
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.min(4)).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields,
            },
        }
    }

    fn make_usize_desc(id: u128) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn simplify_addr_zero_eq_handles_null_usize_max_dangling_and_executes_in_node() {
        let addr_u32 = |p: Expr, sz: f64| {
            jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![p, jsast::num(sz)]))
        };
        let addr_i32 = |p: Expr, sz: f64| {
            jsast::binary(
                BinOp::BitOr,
                shim_call(ShimHelper::Addr, vec![p, jsast::num(sz)]),
                jsast::num(0.0),
            )
        };

        // 1. C === 0 -> __rt.ptr_is_null(p)
        let eq0 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(0.0))
            .expect("C=0 must simplify");
        assert_eq!(jsast::expr_to_string(&eq0), "__rt.ptr_is_null(p)");

        // 2. C === 4294967295 (usize::MAX in Weak::is_dangling) -> zero-mint guard
        let eq_max =
            simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(4_294_967_295.0))
                .expect("usize::MAX must simplify");
        let eq_max_js = jsast::expr_to_string(&eq_max);
        assert!(eq_max_js.contains("typeof p === \"number\""), "{eq_max_js}");
        assert!(
            eq_max_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
            "{eq_max_js}"
        );

        // 3. Signed `| 0` with `-1` -> zero-mint guard
        let eq_neg1 = simplify_addr_zero_eq(
            &addr_i32(jsast::id("p"), 1.0),
            &jsast::unary(UnOp::Neg, jsast::num(1.0)),
        )
        .expect("i32 -1 must simplify");
        let eq_neg1_js = jsast::expr_to_string(&eq_neg1);
        assert!(eq_neg1_js.contains("(p | 0) === -1"), "{eq_neg1_js}");
        assert!(
            eq_neg1_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
            "{eq_neg1_js}"
        );

        // 4. Dangling alignments C = 4 (non-16-aligned) and C = 16 (16-aligned < 4096)
        let eq4 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 4.0), &jsast::num(4.0))
            .expect("C=4 must simplify");
        let eq4_js = jsast::expr_to_string(&eq4);
        assert!(
            eq4_js.contains("__rt.ptr_align_mask(p, 4, 15) === 4"),
            "{eq4_js}"
        );

        let eq16 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 16.0), &jsast::num(16.0))
            .expect("C=16 must simplify");
        let eq16_js = jsast::expr_to_string(&eq16);
        assert!(eq16_js.contains("ArrayBuffer.isView"), "{eq16_js}");
        assert!(
            !eq16_js.contains("__rt._"),
            "must not reference private __rt._* state: {eq16_js}"
        );

        // 5. Real heap-aligned constants >= 4096 must NOT simplify.
        assert!(
            simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(4096.0)).is_none()
        );
        assert!(
            simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(8192.0)).is_none()
        );

        // 6. Non-duplicable impure pointer must NOT simplify for non-zero constants.
        assert!(simplify_addr_zero_eq(
            &addr_u32(jsast::call(jsast::id("impure"), Vec::new()), 1.0),
            &jsast::num(4_294_967_295.0),
        )
        .is_none());

        // 7. Execute all generated expressions in Node against runtime/shim.js and verify
        //    exact equivalence AND zero `_addr_mint` on live pointers.
        let script = format!(
            "{shim}\n\
             const checkMax = (p) => {eq_max_js};\n\
             const checkNeg1 = (p) => {eq_neg1_js};\n\
             const check4 = (p) => {eq4_js};\n\
             const check16 = (p) => {eq16_js};\n\
             const rcInner = {{ strong: 1, weak: 1 }};\n\
             const liveSlot = {{ $b: [rcInner], $o: 0 }};\n\
             const live16 = {{ $b: new Uint8Array(32), $o: 0 }};\n\
             if (checkMax(liveSlot) !== false) throw new Error('liveSlot max');\n\
             if (checkMax(rcInner) !== false) throw new Error('rcInner max');\n\
             if (checkNeg1(liveSlot) !== false) throw new Error('liveSlot neg1');\n\
             if (check4(liveSlot) !== false) throw new Error('liveSlot 4');\n\
             if (check16(live16) !== false) throw new Error('live16 16');\n\
             if (__rt._addrs.has(liveSlot.$b) || __rt._addrs.has(rcInner) || __rt._addrs.has(live16.$b)) {{\n\
               throw new Error('live pointer must NOT mint');\n\
             }}\n\
             if (checkMax(4294967295) !== true || checkMax(-1) !== true) throw new Error('num max');\n\
             if (checkMax(null) !== false || checkMax(undefined) !== false) throw new Error('nullish max');\n\
             if (checkMax({{ $b: 4294967295, $o: 0 }}) !== true) throw new Error('num-buf max');\n\
             if (checkMax({{ $pr: 4294967295 }}) !== true) throw new Error('pr max');\n\
             if (checkNeg1(-1) !== true || checkNeg1(4294967295) !== true) throw new Error('num neg1');\n\
             if (check4(4) !== true || check4(__rt._dangling(4)) !== true) throw new Error('dangling 4');\n\
             if (check16(16) !== true || check16(__rt._dangling(16)) !== true) throw new Error('dangling 16');\n\
             if (check16(__rt.box(__rt._dangling(16).$b)) !== true) throw new Error('boxed dangling 16');\n\
             const interior = {{ $b: new Uint8Array(32), $o: 15 }};\n\
             if (checkMax(interior) !== false) throw new Error('interior max');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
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
    fn lower_unwindow_folds_field_slots_and_windows_and_preserves_array_slices() {
        // 1. Owned field slot `{ $b: x, $o: "buf", $f: 1 }` -> `{ $b: x.buf, $o: 0 }`
        let owned = JsCx::lower_unwindow(
            WindowSlotExpr::from_expr(ptr::owned_field_slot(jsast::id("x"), jsast::string("buf"))),
            16,
        );
        assert_eq!(
            jsast::expr_to_string(owned.as_expr()),
            "{ $b: x.buf, $o: 0 }"
        );

        // 2. String-keyed field slot `{ $b: x, $o: "buf" }` -> `{ $b: x.buf, $o: 0 }`
        let field = JsCx::lower_unwindow(
            WindowSlotExpr::from_expr(ptr::slot(jsast::id("x"), jsast::string("buf"))),
            16,
        );
        assert_eq!(
            jsast::expr_to_string(field.as_expr()),
            "{ $b: x.buf, $o: 0 }"
        );

        // 3. Owned tuple field slot `{ $b: tup, $o: 0, $f: 1 }` -> `{ $b: tup[0], $o: 0 }`
        let tup_field = JsCx::lower_unwindow(
            WindowSlotExpr::from_expr(ptr::owned_field_slot(jsast::id("tup"), jsast::num(0.0))),
            4,
        );
        assert_eq!(
            jsast::expr_to_string(tup_field.as_expr()),
            "{ $b: tup[0], $o: 0 }"
        );

        // 4. Window slot `{ $b: arr, $o: 2, $w: 4 }` -> `{ $b: arr, $o: 2 }`
        let win =
            JsCx::lower_unwindow(WindowSlotExpr::new(jsast::id("arr"), jsast::num(2.0), 4), 4);
        assert_eq!(jsast::expr_to_string(win.as_expr()), "{ $b: arr, $o: 2 }");

        // 5. Negative: numeric slice-of-arrays slot `{ $b: mat, $o: 0 }` (no `$f: 1`) MUST keep `__rt.unwindow`.
        let mat = JsCx::lower_unwindow(
            WindowSlotExpr::from_expr(ptr::slot(jsast::id("mat"), jsast::num(0.0))),
            4,
        );
        assert_eq!(
            jsast::expr_to_string(mat.as_expr()),
            "__rt.unwindow({ $b: mat, $o: 0 }, 4)"
        );

        // 6. Negative: bare identifier `p` MUST keep `__rt.unwindow`.
        let ident = JsCx::lower_unwindow(WindowSlotExpr::from_expr(jsast::id("p")), 4);
        assert_eq!(
            jsast::expr_to_string(ident.as_expr()),
            "__rt.unwindow(p, 4)"
        );
    }

    #[test]
    fn single_field_pod_elem_view_folding_matches_runtime_shim_in_node() {
        let mut interns = Interns::new();
        let usize_id = TypeId(1);
        let cell_id = TypeId(2);
        let atomic_id = TypeId(3);
        let pair_id = TypeId(4);
        let k_zero = interns.intern_str("_0");
        let k_v = interns.intern_str("v");
        let k_a = interns.intern_str("a");
        let k_b = interns.intern_str("b");
        let n_cell = interns.intern_str("UnsafeCell");
        let n_atomic = interns.intern_str("AtomicUsize");
        let n_pair = interns.intern_str("Pair");

        let table = TypeTable::from(vec![
            make_usize_desc(usize_id.0),
            make_struct_desc(
                cell_id.0,
                4,
                vec![FieldDescriptor {
                    key: FieldKey::Name(k_zero),
                    ty: usize_id,
                    offset: 0,
                }],
                n_cell,
            ),
            make_struct_desc(
                atomic_id.0,
                4,
                vec![FieldDescriptor {
                    key: FieldKey::Name(k_v),
                    ty: cell_id,
                    offset: 0,
                }],
                n_atomic,
            ),
            make_struct_desc(
                pair_id.0,
                8,
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k_a),
                        ty: usize_id,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(k_b),
                        ty: usize_id,
                        offset: 4,
                    },
                ],
                n_pair,
            ),
        ]);

        // Verify `classify_pod_elem_dag` recognizes count == 1 for UnsafeCell & AtomicUsize,
        // and count == 2 for Pair.
        let (c_cell, dag_cell) = super::super::pod_codec::classify_pod_elem_dag(
            &table, &interns, cell_id, usize_id, true,
        )
        .expect("UnsafeCell<usize> DAG");
        assert_eq!(c_cell, 1);
        let (c_atomic, dag_atomic) = super::super::pod_codec::classify_pod_elem_dag(
            &table, &interns, atomic_id, usize_id, true,
        )
        .expect("AtomicUsize DAG");
        assert_eq!(c_atomic, 1);
        let (c_pair, _) = super::super::pod_codec::classify_pod_elem_dag(
            &table, &interns, pair_id, usize_id, true,
        )
        .expect("Pair DAG");
        assert_eq!(c_pair, 2);

        // Verify `single_field_struct_chain_for` and `fold_single_field_pod_elem_view` via
        // direct end-to-end execution of the generated AST expressions in Node.
        let mut next_t = 0usize;
        let mut alloc_t = || {
            let n = format!("$t{next_t}");
            next_t += 1;
            n
        };
        let slot_cell = ptr::owned_field_slot(jsast::id("a"), jsast::string("v"));
        let folded_cell = fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            cell_id,
            usize_id,
            &slot_cell,
            &dag_cell,
            &mut alloc_t,
        )
        .expect("UnsafeCell field slot must fold");
        let slot_atomic = ptr::owned_field_slot(jsast::id("s"), jsast::string("cnt"));
        let folded_atomic = fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            atomic_id,
            usize_id,
            &slot_atomic,
            &dag_atomic,
            &mut alloc_t,
        )
        .expect("AtomicUsize field slot must fold");
        let folded_ident = fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            cell_id,
            usize_id,
            &jsast::id("p"),
            &dag_cell,
            &mut alloc_t,
        )
        .expect("Ident pointer must fold");
        assert!(
            fold_single_field_pod_elem_view_with(
                &table,
                &interns,
                pair_id,
                usize_id,
                &jsast::id("p"),
                &dag_cell,
                &mut alloc_t,
            )
            .is_none(),
            "2-field Pair must NOT fold as single-field chain"
        );

        let cell_js = jsast::expr_to_string(&folded_cell);
        let atomic_js = jsast::expr_to_string(&folded_atomic);
        let ident_js = jsast::expr_to_string(&folded_ident);
        let dag_cell_js = jsast::expr_to_string(&dag_cell);
        let dag_atomic_js = jsast::expr_to_string(&dag_atomic);
        let script = format!(
            "{shim}\n\
             let $t0, $t1, $t2, $t3, $t4;\n\
             const foldCell = (a) => {cell_js};\n\
             const foldAtomic = (s) => {atomic_js};\n\
             const foldIdent = (p) => {ident_js};\n\
             const cellU = {{ _0: 7 }};\n\
             const atomicU = {{ v: cellU }};\n\
             const v1 = foldCell(atomicU);\n\
             if (__rt._pod_elem_view_of !== null) throw new Error('must not allocate Proxy');\n\
             if (v1.$b[v1.$o] !== 7) throw new Error('cell read');\n\
             v1.$b[v1.$o] = 99;\n\
             if (cellU._0 !== 99) throw new Error('cell write');\n\
             const pU = {{ $b: atomicU, $o: 'v', $f: 1 }};\n\
             if (!__rt.ptr_eq(v1, pU) || __rt.addr(v1, 4) !== __rt.addr(pU, 4)) throw new Error('cell provenance');\n\
             const shared = {{ cnt: {{ v: {{ _0: 5 }} }} }};\n\
             const v2 = foldAtomic(shared);\n\
             if (__rt._pod_elem_view_of !== null) throw new Error('2-level must not allocate Proxy');\n\
             v2.$b[v2.$o] = 123;\n\
             if (shared.cnt.v._0 !== 123) throw new Error('2-level write');\n\
             if (!__rt.ptr_eq(v2, {{ $b: shared, $o: 'cnt', $f: 1 }})) throw new Error('2-level ptr_eq');\n\
             if (__rt.pod_unelem_view(v2, 1, {dag_atomic_js}).$b !== shared) throw new Error('2-level unelem');\n\
             const v3 = foldIdent(pU);\n\
             if (v3.$b[v3.$o] !== 99 || __rt.pod_unelem_view(v3, 1, {dag_cell_js}) !== pU) throw new Error('ident fold');\n\
             // Uninitialized field falls back cleanly to pod_elem_view.\n\
             const uninit = {{ v: undefined }};\n\
             const vu = foldCell(uninit);\n\
             vu.$b[vu.$o] = 55;\n\
             if (uninit.v._0 !== 55) throw new Error('uninit fallback');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    fn mk_scalar_type_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let int = match kind {
            TypeKind::Integer { signed, width } => {
                Some(rcgjs_object::jir::types::IntFacts { signed, width })
            }
            _ => None,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. });
        let is_unsized = matches!(kind, TypeKind::Slice(_));
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: rcgjs_object::jir::types::IntWidth::W8,
                ..
            }
        );
        let align = std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap();
        let layout = if is_unsized {
            LayoutFacts::unsized_layout(0, align)
        } else {
            LayoutFacts::sized(size, align)
        };
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout,
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element,
                fields: Vec::new(),
            },
        }
    }

    fn mk_test_summary(name: &str) -> crate::lower::js::ItemSummary {
        crate::lower::js::ItemSummary::synthetic_available(
            rcgjs_object::item::JsName::from(name),
            None,
        )
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained MIR fixture covering windowed chunk slice, array_ref, and fail-closed escapes"
    )]
    fn build_fat_windowed_chunk_slice_and_fail_closed_escapes() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::plan::Plan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::origin::OriginId;
        use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

        let interns = Interns::new();
        let t_u8 = TypeId(1);
        let t_usize = TypeId(2);
        let t_arr16 = TypeId(3);
        let t_slice_arr16 = TypeId(4);
        let t_raw_arr16 = TypeId(5);
        let t_ref_arr16 = TypeId(6);
        let t_ref_slice_arr16 = TypeId(7);
        let t_unit = TypeId(8);

        let mut table = TypeTable::new();
        table.insert(mk_scalar_type_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        table.insert(mk_scalar_type_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        table.insert(mk_scalar_type_desc(
            3,
            TypeKind::Array {
                element: t_u8,
                length: 16,
            },
            16,
        ));
        table.insert(mk_scalar_type_desc(4, TypeKind::Slice(t_arr16), 0));
        table.insert(mk_scalar_type_desc(
            5,
            TypeKind::RawPointer {
                pointee: t_arr16,
                mutable: false,
            },
            4,
        ));
        table.insert(mk_scalar_type_desc(
            6,
            TypeKind::Reference {
                pointee: t_arr16,
                mutable: false,
            },
            4,
        ));
        table.insert(mk_scalar_type_desc(
            7,
            TypeKind::Reference {
                pointee: t_slice_arr16,
                mutable: false,
            },
            8,
        ));
        table.insert(mk_scalar_type_desc(8, TypeKind::Tuple(Vec::new()), 0));

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 42,
            },
            instantiation: 1,
        };
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let summary = mk_test_summary("chunk_test");
        let plan = Plan::default();
        let clean_bv = ByteViewPlan::ProxyFreeElideScalar;

        // 1. Non-escaping chunk slice: SliceView -> PtrMetadata + Cast(*const [u8; 16]) -> Offset -> BorrowView([Deref]).
        let func_ok = Func {
            item,
            sig: Signature {
                arguments: vec![t_raw_arr16, t_usize],
                result: t_usize,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_raw_arr16),
                vdef(t_usize),
                vdef(t_ref_slice_arr16),
                vdef(t_usize),
                vdef(t_raw_arr16),
                vdef(t_raw_arr16),
                vdef(t_ref_arr16),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::SliceView {
                            ptr: ValueId(0),
                            len: ValueId(1),
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v: ValueId(2),
                            ty: t_usize,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: t_ref_slice_arr16,
                            to: t_raw_arr16,
                        },
                    ),
                    mk_op(
                        Some(5),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(4),
                            r: ValueId(1),
                            ty: t_raw_arr16,
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };
        let mut cx_ok = JsCx::new(&func_ok, &plan, &table, &interns, &opts, &summary, None);
        cx_ok.env.byte_views = clean_bv;
        let win_data = ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16);
        let fat_ok = cx_ok
            .build_fat(
                t_slice_arr16,
                false,
                Some(t_raw_arr16),
                win_data.clone(),
                jsast::id("n"),
            )
            .expect("build_fat ok");
        let fat_ok_js = jsast::expr_to_string(&fat_ok);
        assert_eq!(
            fat_ok_js, "{ $b: buf, $o: off, $l: n, $w: 16 }",
            "non-escaping chunk slice must avoid __rt.chunk_slice Proxy: {fat_ok_js}"
        );
        // 1b. Sequence-wrapped window slot `(tmp = x, { $b, $o, $w })` (e.g. from inlined `sfp`)
        //     must also stay windowed rather than falling back to `__rt.chunk_slice`.
        let seq_win_data = Expr::Seq(vec![
            jsast::assign(jsast::AssignTarget::ident("tmp"), jsast::id("x")),
            win_data.clone(),
        ]);
        let fat_seq = cx_ok
            .build_fat(
                t_slice_arr16,
                false,
                Some(t_raw_arr16),
                seq_win_data,
                jsast::id("n"),
            )
            .expect("build_fat seq");
        let fat_seq_js = jsast::expr_to_string(&fat_seq);
        assert!(
            !fat_seq_js.contains("__rt.chunk_slice(") && fat_seq_js.contains("$w: 16"),
            "sequence-wrapped non-escaping chunk slice must stay windowed: {fat_seq_js}"
        );

        // 2. Fail-closed: returning the chunk slice MUST keep `__rt.chunk_slice`.
        let mut func_escape = func_ok.clone();
        func_escape.sig.result = t_ref_slice_arr16;
        func_escape.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(2)));
        let mut cx_esc = JsCx::new(&func_escape, &plan, &table, &interns, &opts, &summary, None);
        cx_esc.env.byte_views = clean_bv;
        let fat_esc = cx_esc
            .build_fat(
                t_slice_arr16,
                false,
                Some(t_raw_arr16),
                win_data.clone(),
                jsast::id("n"),
            )
            .expect("build_fat esc");
        assert!(
            jsast::expr_to_string(&fat_esc).contains("__rt.chunk_slice("),
            "escaping chunk slice MUST fall back to __rt.chunk_slice"
        );

        // 3. Fail-closed: direct `Proj::Index` on chunk slice MUST keep `__rt.chunk_slice`.
        let mut func_idx = func_ok;
        func_idx.blocks[RBlockId(0)].plain_ops[4] = mk_op(
            Some(6),
            OpKind::BorrowView {
                root: Root::Value(ValueId(2)),
                path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                mutable: false,
            },
        );
        let mut cx_idx = JsCx::new(&func_idx, &plan, &table, &interns, &opts, &summary, None);
        cx_idx.env.byte_views = clean_bv;
        let fat_idx = cx_idx
            .build_fat(
                t_slice_arr16,
                false,
                Some(t_raw_arr16),
                win_data,
                jsast::id("n"),
            )
            .expect("build_fat idx");
        assert!(
            jsast::expr_to_string(&fat_idx).contains("__rt.chunk_slice("),
            "direct Proj::Index on chunk slice MUST fall back to __rt.chunk_slice"
        );

        // 4. `raw_array_to_ref` emits `subarray` fast path for identity-free `&[u8; 16]` and
        //    falls back to `__rt.array_ref` when `&[u8; 16]` escapes to `Return`.
        let func_arr_local = Func {
            item,
            sig: Signature {
                arguments: vec![t_raw_arr16],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_raw_arr16), vdef(t_ref_arr16)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![mk_op(
                    Some(1),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                )],
                term: RTerm::Return(None),
            }]),
        };
        let mut cx_arr = JsCx::new(
            &func_arr_local,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            None,
        );
        cx_arr.env.byte_views = clean_bv;
        let ref_fast = cx_arr.raw_array_to_ref(
            t_arr16,
            t_u8,
            16,
            ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
        );
        let ref_fast_js = jsast::expr_to_string(&ref_fast);
        assert!(
            ref_fast_js.contains("buf.subarray(off, off + 16)"),
            "identity-free &[u8; 16] must emit subarray fast path: {ref_fast_js}"
        );

        let mut func_arr_esc = func_arr_local;
        func_arr_esc.sig.result = t_ref_arr16;
        func_arr_esc.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));
        let mut cx_arr_esc = JsCx::new(
            &func_arr_esc,
            &plan,
            &table,
            &interns,
            &opts,
            &summary,
            None,
        );
        cx_arr_esc.env.byte_views = clean_bv;
        let ref_esc = cx_arr_esc.raw_array_to_ref(
            t_arr16,
            t_u8,
            16,
            ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
        );
        assert!(
            jsast::expr_to_string(&ref_esc).starts_with("__rt.array_ref("),
            "escaping &[u8; 16] must keep __rt.array_ref"
        );
    }

    #[test]
    fn inline_unscale_scalar_read_write_and_array_overwrite_execute_in_node() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::plan::Plan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

        let interns = Interns::new();
        let t_u8 = TypeId(1);
        let t_u16 = TypeId(2);
        let t_i16 = TypeId(3);
        let t_u32 = TypeId(4);
        let t_i32 = TypeId(5);
        let t_u64 = TypeId(6);
        let t_i64 = TypeId(7);
        let t_arr16 = TypeId(8);
        let t_unit = TypeId(9);

        let mut table = TypeTable::new();
        table.insert(mk_scalar_type_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        table.insert(mk_scalar_type_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
        ));
        table.insert(mk_scalar_type_desc(
            3,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
        ));
        table.insert(mk_scalar_type_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        table.insert(mk_scalar_type_desc(
            5,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        table.insert(mk_scalar_type_desc(
            6,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W64,
            },
            8,
        ));
        table.insert(mk_scalar_type_desc(
            7,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W64,
            },
            8,
        ));
        table.insert(mk_scalar_type_desc(
            8,
            TypeKind::Array {
                element: t_u8,
                length: 16,
            },
            16,
        ));
        table.insert(mk_scalar_type_desc(9, TypeKind::Tuple(Vec::new()), 0));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            }]),
        };
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let summary = mk_test_summary("unscale_test");
        let plan = Plan::default();
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);
        cx.env.byte_views = ByteViewPlan::ProxyFreeElideScalar;

        let unscale_call = |width: f64, kind: &str| {
            shim_call(
                ShimHelper::UnscaleScalar,
                vec![
                    jsast::id("p"),
                    jsast::num(width),
                    jsast::arrow(vec![], jsast::num(0)),
                    jsast::string(kind),
                ],
            )
        };
        let r_u16 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(2.0, "u16")));
        let r_i16 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(2.0, "i16")));
        let r_u32 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(4.0, "u32")));
        let r_i32 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(4.0, "i32")));
        let r_u64 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(8.0, "u64")));
        let r_i64 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(8.0, "i64")));
        // Fail-closed: non-integer kind `"f32"` or mismatched width must NOT inline.
        assert!(cx
            .try_inline_unscale_scalar_read_from_ast(&unscale_call(4.0, "f32"))
            .is_none());
        assert!(cx
            .try_inline_unscale_scalar_read_from_ast(&unscale_call(2.0, "u32"))
            .is_none());

        let w_u32_stmts = cx
            .try_inline_unscale_scalar_write(t_u32, &unscale_call(4.0, "u32"), &jsast::id("val"))
            .expect("u32 write");
        let w_u64_stmts = cx
            .try_inline_unscale_scalar_write(t_u64, &unscale_call(8.0, "u64"), &jsast::id("val"))
            .expect("u64 write");
        let w_u32 = jsast::stmt_to_string(&Stmt::Block(w_u32_stmts));
        let w_u64 = jsast::stmt_to_string(&Stmt::Block(w_u64_stmts));

        // `overwrite_indirect` on `[u8; 16]` strips `.slice()` and emits `ArrayBuffer.isView` + `.set`.
        let slice_src = jsast::method_call(jsast::id("src"), "slice", vec![]);
        let ov_stmts = cx
            .overwrite_indirect(t_arr16, jsast::id("dst"), slice_src)
            .expect("overwrite [u8; 16]");
        let ov_js = jsast::stmt_to_string(&Stmt::Block(ov_stmts));
        assert!(
            ov_js.contains("dst.set(src)"),
            "must strip .slice(): {ov_js}"
        );
        assert!(!ov_js.contains("__rt.overwrite"), "{ov_js}");

        // Verify unused types still bind cleanly (`t_u16`, `t_i16`, `t_i32`, `t_i64`).
        assert!(cx
            .try_inline_unscale_scalar_write(t_u16, &unscale_call(2.0, "u16"), &jsast::id("val"))
            .is_some());
        assert!(cx
            .try_inline_unscale_scalar_write(t_i16, &unscale_call(2.0, "i16"), &jsast::id("val"))
            .is_some());
        assert!(cx
            .try_inline_unscale_scalar_write(t_i32, &unscale_call(4.0, "i32"), &jsast::id("val"))
            .is_some());
        assert!(cx
            .try_inline_unscale_scalar_write(t_i64, &unscale_call(8.0, "i64"), &jsast::id("val"))
            .is_some());

        let temps = cx.temps().join(", ");
        let script = format!(
            "{shim}\n\
             let {temps};\n\
             const readU16 = (p) => {r_u16};\n\
             const readI16 = (p) => {r_i16};\n\
             const readU32 = (p) => {r_u32};\n\
             const readI32 = (p) => {r_i32};\n\
             const readU64 = (p) => {r_u64};\n\
             const readI64 = (p) => {r_i64};\n\
             const writeU32 = (p, val) => {w_u32};\n\
             const writeU64 = (p, val) => {w_u64};\n\
             const copy16 = (dst, src) => {ov_js};\n\
             const u8 = new Uint8Array([0, 0, 0, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0xfe, 0xff]);\n\
             const p3 = {{ $b: u8, $o: 3 }};\n\
             if (readU16(p3) !== 0x3210) throw new Error('u16');\n\
             if (readI16({{ $b: u8, $o: 11 }}) !== -2) throw new Error('i16');\n\
             if (readU32(p3) !== 0x76543210) throw new Error('u32');\n\
             if (readI32({{ $b: u8, $o: 7 }}) !== -19088744) throw new Error('i32');\n\
             if (readU64(p3) !== 0xfedcba9876543210n) throw new Error('u64');\n\
             if (readI64(p3) !== BigInt.asIntN(64, 0xfedcba9876543210n)) throw new Error('i64');\n\
             // Scaled byte view falls back cleanly to __rt.unscale_scalar.\n\
             const u32src = new Uint32Array([0x11223344, 0x55667788]);\n\
             const scaled = __rt.scale_scalar({{ $b: u32src, $o: 0 }}, 4, 'u32');\n\
             if (readU32(scaled) !== 0x11223344) throw new Error('scaled u32 fallback');\n\
             const plainArr = [0xfe, 0xff, 0xff, 0xff];\n\
             if (readI32({{ $b: plainArr, $o: 0 }}) !== -2) throw new Error('plain arr i32');\n\
             if (readU32({{ $b: plainArr, $o: 0 }}) !== 0xfffffffe) throw new Error('plain arr u32');\n\
             const out = new Uint8Array(12);\n\
             writeU32({{ $b: out, $o: 1 }}, 0xdeadbeef);\n\
             if (readU32({{ $b: out, $o: 1 }}) !== 0xdeadbeef) throw new Error('write u32');\n\
             writeU64({{ $b: out, $o: 2 }}, 0xfedcba9876543210n);\n\
             if (readU64({{ $b: out, $o: 2 }}) !== 0xfedcba9876543210n) throw new Error('write u64');\n\
             const s16 = new Uint8Array(16).map((_, i) => i + 1);\n\
             const d16 = new Uint8Array(16);\n\
             copy16(d16, s16);\n\
             if (d16[0] !== 1 || d16[15] !== 16) throw new Error('copy16 ta');\n\
             const dArr = new Array(16).fill(0);\n\
             copy16(dArr, s16);\n\
             if (dArr[0] !== 1 || dArr[15] !== 16) throw new Error('copy16 arr');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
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
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end JIR fixture plus Node verification script for ptr.rs fast paths"
    )]
    fn v7_track_7a_zero_ptr_wrapping_add_alloc_impl_name_and_slot_struct_put() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::JsCx;
        use crate::lower::plan::Plan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef, ValueId};
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::origin::OriginId;
        use rcgjs_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
        use rcgjs_object::jir::types::FieldKey;

        // 1. Strict authentication of `is_alloc_impl_link_name`.
        assert!(is_alloc_impl_link_name(
            "alloc$alloc$impl_1_alloc_impl$h0123456789abcdef"
        ));
        assert!(is_alloc_impl_link_name(
            "alloc$alloc$impl_2_alloc_impl_runtime$h0123456789abcdef$n1"
        ));
        assert!(!is_alloc_impl_link_name(
            "user$alloc$impl_1_alloc_impl$h0123456789abcdef"
        ));
        assert!(!is_alloc_impl_link_name(
            "alloc$alloc$impl_1_dealloc$h0123456789abcdef"
        ));
        assert!(!is_alloc_impl_link_name(
            "alloc$alloc$impl_abc_alloc_impl$h0123456789abcdef"
        ));

        // 2. Build types: u8, u32, unit, and plain 2-field struct `Pair { a: u32, b: u32 }`.
        let mut interns = Interns::new();
        let pair_name = interns.intern_str("Pair");
        let fa = interns.intern_str("a");
        let fb = interns.intern_str("b");
        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_unit = TypeId(3);
        let t_pair = TypeId(4);
        let t_ptr_u8 = TypeId(5);
        let mut u8_desc = make_usize_desc(1);
        u8_desc.kind = TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        };
        u8_desc.layout = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
        u8_desc.js.int = Some(rcgjs_object::jir::types::IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        });
        u8_desc.js.byte_element = true;
        interns.types.insert(u8_desc);
        let mut u32_desc = make_usize_desc(2);
        u32_desc.js.int = Some(rcgjs_object::jir::types::IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(u32_desc);
        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::zst(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_unit,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(make_struct_desc(
            4,
            8,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(fa),
                    ty: t_u32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(fb),
                    ty: t_u32,
                    offset: 4,
                },
            ],
            pair_name,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_ptr_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_ptr_u8,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        // v0: u32 count param, v1: Const(0) null ptr
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![t_u32],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_u32,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: t_ptr_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                }],
                term: RTerm::Return(None),
            }]),
        };
        let mut plan = Plan::default();
        plan.names.insert(ValueId(0), "cnt".to_owned());
        plan.names.insert(ValueId(1), "nullp".to_owned());
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let summary = mk_test_summary("ptr_7a");
        let mut raw_field_projected_defs = std::collections::BTreeSet::new();
        raw_field_projected_defs.insert(DefinitionId {
            crate_id: 1,
            local_hash: 4,
        });
        let heap = HeapPlan {
            non_rc_raw_alloc_reachable: true,
            all_adts_boxed: false,
            raw_field_projected_defs,
            ..HeapPlan::default()
        };
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        )
        .with_heap(Some(&heap));
        cx.env.byte_views = ByteViewPlan::ProxyFreeElideScalar;

        // 3. `ptr_wrapping_add` folds both literal 0 and proven-zero SSA Ident for u8 (size 1) and u32 (size 4).
        let fold_u8_lit = cx.ptr_wrapping_add(t_u8, jsast::num(0), jsast::id("cnt"));
        assert_eq!(jsast::expr_to_string(&fold_u8_lit), "cnt");
        let fold_u8_ssa = cx.ptr_wrapping_add(t_u8, jsast::id("nullp"), jsast::id("cnt"));
        assert_eq!(jsast::expr_to_string(&fold_u8_ssa), "cnt");
        let fold_u32_ssa = cx.ptr_wrapping_add(t_u32, jsast::id("nullp"), jsast::id("cnt"));
        assert_eq!(jsast::expr_to_string(&fold_u32_ssa), "cnt * 4");
        let non_zero = cx.ptr_wrapping_add(t_u8, jsast::id("live_ptr"), jsast::id("cnt"));
        assert!(jsast::expr_to_string(&non_zero).contains("__rt.offset("));

        // 4. `write_indirect` inlines slot struct store for fixed-shape plain struct without calling `_put`.
        let slot_stmts = cx
            .write_indirect(
                t_pair,
                jsast::index(jsast::id("buf"), jsast::id("off")),
                jsast::object_of(vec![("a", jsast::id("va")), ("b", jsast::id("vb"))]),
            )
            .expect("inline slot struct put");
        let slot_js = jsast::stmt_to_string(&Stmt::Block(slot_stmts));
        assert!(
            !slot_js.contains("__rt._put") && !slot_js.contains("__rt.overwrite"),
            "fixed-shape plain struct slot put should inline:\n{slot_js}"
        );

        // 5. Execute inlined slot store + shim fast paths (`_put`, `resolve_addr`, `slice_from_parts`, `byte_slice_ref`, `_retype`) in Node.
        let temps = cx.temps().join(", ");
        let temps_decl = if temps.is_empty() {
            String::new()
        } else {
            format!("let {temps};\n")
        };
        let script = format!(
            "{shim}\n\
             {temps_decl}\
             const storePair = (buf, off, va, vb) => {slot_js};\n\
             const arr = [undefined];\n\
             storePair(arr, 0, 10, 20);\n\
             const firstRef = arr[0];\n\
             if (firstRef.a !== 10 || firstRef.b !== 20) throw new Error('empty slot store');\n\
             storePair(arr, 0, 30, 40);\n\
             if (arr[0] !== firstRef || firstRef.a !== 30 || firstRef.b !== 40) throw new Error('in-place overwrite failed');\n\
             // _put fast paths: primitive & heap === false.\n\
             const b = [{{ x: 1 }}];\n\
             const orig = b[0];\n\
             __rt._put(b, 0, {{ x: 9 }}, false);\n\
             if (b[0] !== orig || orig.x !== 9) throw new Error('_put heap=false overwrite');\n\
             __rt._put(b, 1, 77);\n\
             if (b[1] !== 77) throw new Error('_put primitive');\n\
             // resolve_addr empty-table fast return.\n\
             if (__rt.resolve_addr(8192, 4) !== 8192) throw new Error('resolve_addr empty');\n\
             // slice_from_parts / byte_slice_ref fast path when _bv === null.\n\
             const raw = new Uint8Array([5, 6, 7]);\n\
             const sp = __rt.slice_from_parts({{ $b: raw, $o: 1 }}, 2);\n\
             if (sp.$b !== raw || sp.$o !== 1 || sp.$l !== 2) throw new Error('sfp');\n\
             const bs = __rt.byte_slice_ref({{ $b: raw, $o: 0, $l: 3 }});\n\
             if (bs.$b !== raw || bs.$l !== 3) throw new Error('bsr');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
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
    fn inline_overwrite_uniform_int_tag_skips_zst_and_allows_12_keys() {
        use crate::lower::plan::Plan;
        use crate::opts::{Opts, Profile};
        use mires_jir_ssa::repr::{Func, RBlock, RTerm};
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_zst = TypeId(2);
        let t_enum12 = TypeId(3);

        let mut table = TypeTable::new();
        table.insert(mk_scalar_type_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        let mut zst_d = mk_scalar_type_desc(2, TypeKind::Tuple(Vec::new()), 0);
        zst_d.layout = LayoutFacts::zst();
        table.insert(zst_d);

        // 2-variant IntTag enum with 12 non-ZST payload keys + 1 ZST field `_z`.
        let v0_name = interns.intern_str("Full");
        let v1_name = interns.intern_str("Empty");
        let mut v0_fields = Vec::new();
        for i in 0..12 {
            let k = interns.intern_str(&format!("k{i}"));
            v0_fields.push(FieldDescriptor {
                key: FieldKey::Name(k),
                ty: t_u32,
                offset: 4 + (i * 4) as u64,
            });
        }
        v0_fields.push(FieldDescriptor {
            key: FieldKey::Name(interns.intern_str("_z")),
            ty: t_zst,
            offset: 52,
        });
        table.insert(TypeDescriptor {
            id: t_enum12,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v0_name,
                            fields: v0_fields,
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v1_name,
                            fields: Vec::new(),
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(56, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_enum12,
                unsized_tail: None,
                enum_repr: Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table.set_specialized_enum_repr(
            t_enum12,
            rcgjs_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 89,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![],
                result: t_zst,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(None),
            }]),
        };
        let opts = Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::LinkOpts::default()
        });
        let summary = mk_test_summary("overwrite_12");
        let plan = Plan::default();
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

        // Literal overwrite with a dead `_z: undefined` entry still inlines cleanly, writes TAG + k0..k11, and skips `_z`.
        let stmts = cx
            .try_inline_overwrite(
                t_enum12,
                jsast::id("dst"),
                jsast::object_of(vec![("TAG", jsast::num(1)), ("_z", jsast::undefined())]),
            )
            .expect("12-key IntTag enum must inline overwrite");
        let rendered = jsast::program_to_string(&stmts);
        assert!(rendered.contains("dst.TAG = 1;"), "{rendered}");
        assert!(rendered.contains("dst.k0 = undefined;"), "{rendered}");
        assert!(rendered.contains("dst.k11 = undefined;"), "{rendered}");
        assert!(
            !rendered.contains("dst._z"),
            "must skip ZST field: {rendered}"
        );
    }

    #[test]
    fn duplicable_rejects_repeated_key_with_effectful_object_property() {
        let effect_obj = jsast::object_of(vec![
            ("a", jsast::call(jsast::id("side_effect"), vec![])),
            ("z", jsast::num(1)),
        ]);
        assert!(
            duplicable(&effect_obj, &["a"]),
            "single read of effectful property with droppable siblings may fold"
        );
        assert!(
            !duplicable(&effect_obj, &["a", "a"]),
            "repeated read of effectful property must not duplicate side_effect()"
        );
        let pure_obj = jsast::object_of(vec![("a", jsast::id("x")), ("z", jsast::num(1))]);
        assert!(
            duplicable(&pure_obj, &["a", "a"]),
            "repeated read of droppable property stays duplicable"
        );
    }

    #[test]
    fn typed_pointer_carriers_are_zero_cost_and_build_canonical_forms() {
        assert_eq!(std::mem::size_of::<SlotExpr>(), std::mem::size_of::<Expr>());
        assert_eq!(
            std::mem::size_of::<ScaledSlotExpr>(),
            std::mem::size_of::<Expr>()
        );
        assert_eq!(
            std::mem::size_of::<WindowSlotExpr>(),
            std::mem::size_of::<Expr>()
        );
        assert_eq!(
            std::mem::size_of::<FatSliceExpr>(),
            std::mem::size_of::<Expr>()
        );
        assert_eq!(
            std::mem::size_of::<RawPtrExpr>(),
            std::mem::size_of::<Expr>()
        );
        assert_eq!(std::mem::size_of::<RefExpr>(), std::mem::size_of::<Expr>());

        let slot = SlotExpr::new(jsast::id("buf"), jsast::num(2));
        assert_eq!(jsast::expr_to_string(slot.as_expr()), "{ $b: buf, $o: 2 }");

        let scaled: ScaledSlotExpr = slot.scale(4, None, None);
        assert_eq!(
            jsast::expr_to_string(scaled.as_expr()),
            "__rt.scale({ $b: buf, $o: 2 }, 4)"
        );
        let unscaled: SlotExpr = scaled.unscale(4, jsast::null(), None, None);
        assert_eq!(
            jsast::expr_to_string(unscaled.as_expr()),
            "__rt.unscale(__rt.scale({ $b: buf, $o: 2 }, 4), 4, null)"
        );

        let win = WindowSlotExpr::new(jsast::id("buf"), jsast::num(0), 8);
        assert_eq!(
            jsast::expr_to_string(win.as_expr()),
            "{ $b: buf, $o: 0, $w: 8 }"
        );
        let unwound: SlotExpr = win.unwindow(8);
        assert_eq!(
            jsast::expr_to_string(unwound.as_expr()),
            "{ $b: buf, $o: 0 }"
        );

        let slice = FatSliceExpr::new(jsast::id("buf"), jsast::num(1), jsast::num(5));
        assert_eq!(
            jsast::expr_to_string(slice.as_expr()),
            "{ $b: buf, $o: 1, $l: 5 }"
        );
        assert_eq!(
            jsast::expr_to_string(&slice.eq(FatSliceExpr::from_expr(jsast::id("other")))),
            "__rt.slice_ptr_eq({ $b: buf, $o: 1, $l: 5 }, other)"
        );

        let raw_ref = RefExpr::from_expr(jsast::id("obj")).into_raw_indirect();
        assert_eq!(jsast::expr_to_string(raw_ref.as_expr()), "__rt.box(obj)");
    }
}
