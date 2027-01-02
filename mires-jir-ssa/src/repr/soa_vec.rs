//! Typed SSA representation of Structure-of-Arrays (SoA) `alloc::vec::Vec<T, Global>`,
//! SoA slice, and SoA pointer operations.
//!
//! [`SoaVecOp`] carries compact, ThinLTO-hashable [`SoaVecMeta`] alongside an exhaustive
//! 29-variant [`SoaVecAction`] covering every SoA `Vec` hook, `Vec` method (`clear`, `truncate`,
//! `swap_remove`, `resize`), SoA slice reverse operation, and SoA pointer/slice intrinsic.
//! Both plain [`super::OpKind::SoaVec`] and unwind-protected [`super::CallLikeThrowingOpKind::SoaVec`]
//! / [`super::ThrowingOpKind::SoaVec`] share this representation under [`super::Carrier::SoaVec`],
//! making cross-tier drift between `SoaPlan`, flat `NativeVec`, and `Baseline` structurally
//! impossible.

use mires_object::jir::semantic::{StandardOperation, TypeId};

use super::ValueId;

/// Compact representation metadata carried on [`SoaVecOp`] (ThinLTO-safe).
///
/// Every committed SoA element type `T` is drop-free (enforced by `SoaPlan`), so `SoaVecMeta`
/// never carries a `drop_is_noop` flag or flat `NativeVecStorage` mode:
///
/// ```compile_fail,E0560
/// use mires_jir_ssa::repr::SoaVecMeta;
/// use mires_object::jir::semantic::TypeId;
///
/// let _ = SoaVecMeta {
///     vec_ty: None,
///     elem_ty: TypeId(1),
///     has_js_ref_cols: false,
///     drop_is_noop: false,
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SoaVecMeta {
    /// Peeled `alloc::vec::Vec<T, Global>` type for `Vec` operations (`Some(ty)` iff
    /// [`SoaVecAction::requires_vec_ty`] is true; `None` for SoA slice and pointer operations).
    pub vec_ty: Option<TypeId>,
    /// Unpeeled SoA element type `T` (used to resolve the finalized `SoaLayout` at emission time).
    pub elem_ty: TypeId,
    /// Whether the committed `SoaLayout` includes any packed JS `Array` (`SoaScalar::JsRef`) columns.
    pub has_js_ref_cols: bool,
}

/// Exhaustive action space for committed Structure-of-Arrays (SoA) `Vec`, slice, and pointer ops.
///
/// Illegal flat-only actions (such as `FromRawParts`, which `SoaPlan` forbids) do not exist here:
///
/// ```compile_fail,E0599
/// use mires_jir_ssa::repr::{SoaVecAction, ValueId};
///
/// let _ = SoaVecAction::FromRawParts {
///     ptr: ValueId(0),
///     len: ValueId(1),
///     cap: ValueId(2),
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SoaVecAction {
    // ── Construction (4) ───────────────────────────────────────────────────────
    /// `Vec::new()` -> empty SoA `{ buf: emptyCols, len: 0 }`.
    New,
    /// `Vec::with_capacity(cap)` -> SoA `{ buf: allocCols(cap), len: 0 }` (may unwind on overflow).
    WithCapacity { cap: ValueId },
    /// `vec![0; len]` (`from_elem_zeroed(len)`) -> zero-initialized SoA `Vec` (may unwind).
    FromElemZeroed { len: ValueId },
    /// `<Vec<T> as From<[T; N]>>::from(array)` -> SoA `Vec` from array (may unwind).
    FromArray { array: ValueId },

    // ── Pure / read-only Vec queries & views (5) ───────────────────────────────
    /// `Vec::capacity(&self) -> usize` (reads `v.buf.<cap_col>.length`).
    Capacity { vec: ValueId },
    /// `Vec::as_ptr(&self) -> *const T` -> `{ $b: v.buf, $o: 0 }`.
    AsPtr { vec: ValueId },
    /// `Vec::as_mut_ptr(&mut self) -> *mut T` -> `{ $b: v.buf, $o: 0 }`.
    AsMutPtr { vec: ValueId },
    /// `Vec::as_slice(&self) -> &[T]` (unifies `NativeVecAsSlice` and `VecAsSlice`).
    AsSlice { vec: ValueId },
    /// `Vec::as_mut_slice(&mut self) -> &mut [T]`.
    AsMutSlice { vec: ValueId },

    // ── Capacity management (7) ────────────────────────────────────────────────
    /// `RawVec::reserve(&mut self, used, additional)` (may unwind on capacity overflow).
    Reserve {
        vec: ValueId,
        used: ValueId,
        additional: ValueId,
    },
    /// `RawVec::reserve_exact(&mut self, used, additional)` (may unwind on capacity overflow).
    ReserveExact {
        vec: ValueId,
        used: ValueId,
        additional: ValueId,
    },
    /// `RawVec::try_reserve(&mut self, used, additional) -> bool` (infallible).
    TryReserve {
        vec: ValueId,
        used: ValueId,
        additional: ValueId,
    },
    /// `RawVec::try_reserve_exact(&mut self, used, additional) -> bool` (infallible).
    TryReserveExact {
        vec: ValueId,
        used: ValueId,
        additional: ValueId,
    },
    /// `RawVec::shrink(&mut self, target)` (infallible).
    ShrinkTo { vec: ValueId, target: ValueId },
    /// `RawVec::try_shrink(&mut self, target) -> bool` (infallible).
    TryShrinkTo { vec: ValueId, target: ValueId },
    /// `RawVec::grow_one(&mut self)` (may unwind on capacity overflow).
    GrowOne { vec: ValueId },

    // ── Push / Pop / Conversion (4) ────────────────────────────────────────────
    /// `Vec::push(&mut self, elem)` (may unwind on capacity overflow).
    Push { vec: ValueId, elem: ValueId },
    /// `Vec::push_mut(&mut self, elem) -> &mut T` (may unwind on capacity overflow).
    PushMut { vec: ValueId, elem: ValueId },
    /// `Vec::pop(&mut self) -> Option<T>` (infallible).
    Pop { vec: ValueId },
    /// `Vec::into_boxed_slice(self) -> Box<[T]>` (by-value `vec`; infallible).
    IntoBoxedSlice { vec: ValueId },

    // ── SoA Vec methods (4) ────────────────────────────────────────────────────
    /// `Vec::clear(&mut self)` (always infallible on drop-free SoA elements).
    Clear { vec: ValueId },
    /// `Vec::truncate(&mut self, len)` (always infallible on drop-free SoA elements).
    Truncate { vec: ValueId, len: ValueId },
    /// `Vec::swap_remove(&mut self, index) -> T` (may unwind on OOB).
    SwapRemove { vec: ValueId, index: ValueId },
    /// `Vec::resize(&mut self, new_len, val)` (may unwind on capacity overflow).
    Resize {
        vec: ValueId,
        new_len: ValueId,
        val: ValueId,
    },

    // ── SoA Slice & pointer operations (5) ─────────────────────────────────────
    /// `core::slice::reverse(&mut [T])` via direct per-column swaps (infallible).
    SliceReverse { slice: ValueId },
    /// `core::slice::reverse::revswap(a: *mut T, b: *mut T, count: usize)` (infallible).
    SliceRevSwap {
        a: ValueId,
        b: ValueId,
        count: ValueId,
    },
    /// `core::intrinsics::slice_get_unchecked(slice, index) -> &T / *const T` (pure pointer math).
    SliceGetUnchecked { slice: ValueId, index: ValueId },
    /// `core::intrinsics::typed_swap_nonoverlapping(a: *mut T, b: *mut T)` (infallible).
    TypedSwapNonoverlapping { a: ValueId, b: ValueId },
    /// `core::intrinsics::{copy, copy_nonoverlapping, volatile_copy_memory,
    /// volatile_copy_nonoverlapping_memory}` on SoA element pointers (infallible).
    PtrCopy {
        src: ValueId,
        dst: ValueId,
        count: ValueId,
        nonoverlapping: bool,
        volatile: bool,
    },
}

impl SoaVecAction {
    /// Whether this action operates on a `Vec<T, Global>` and therefore requires
    /// `SoaVecMeta::vec_ty.is_some()`.
    #[inline]
    #[must_use]
    pub const fn requires_vec_ty(self) -> bool {
        !matches!(
            self,
            Self::SliceReverse { .. }
                | Self::SliceRevSwap { .. }
                | Self::SliceGetUnchecked { .. }
                | Self::TypedSwapNonoverlapping { .. }
                | Self::PtrCopy { .. }
        )
    }

    /// Whether this action produces a result SSA value (`true`) or is effect-only (`false`).
    #[inline]
    #[must_use]
    pub const fn produces_value(self) -> bool {
        match self {
            Self::New
            | Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::Capacity { .. }
            | Self::AsPtr { .. }
            | Self::AsMutPtr { .. }
            | Self::AsSlice { .. }
            | Self::AsMutSlice { .. }
            | Self::TryReserve { .. }
            | Self::TryReserveExact { .. }
            | Self::TryShrinkTo { .. }
            | Self::PushMut { .. }
            | Self::Pop { .. }
            | Self::IntoBoxedSlice { .. }
            | Self::SwapRemove { .. }
            | Self::SliceGetUnchecked { .. } => true,
            Self::Reserve { .. }
            | Self::ReserveExact { .. }
            | Self::ShrinkTo { .. }
            | Self::GrowOne { .. }
            | Self::Push { .. }
            | Self::Clear { .. }
            | Self::Truncate { .. }
            | Self::Resize { .. }
            | Self::SliceReverse { .. }
            | Self::SliceRevSwap { .. }
            | Self::TypedSwapNonoverlapping { .. }
            | Self::PtrCopy { .. } => false,
        }
    }

    /// Canonical [`StandardOperation`] corresponding to call-based SoA actions, or `None` for
    /// intrinsic-based actions (`SliceGetUnchecked`, `TypedSwapNonoverlapping`, `PtrCopy`).
    #[inline]
    #[must_use]
    pub const fn std_op(self) -> Option<StandardOperation> {
        Some(match self {
            Self::New => StandardOperation::NativeVecNew,
            Self::WithCapacity { .. } => StandardOperation::NativeVecWithCapacity,
            Self::FromElemZeroed { .. } => StandardOperation::NativeVecFromElemZeroed,
            Self::FromArray { .. } => StandardOperation::NativeVecFromArray,
            Self::Capacity { .. } => StandardOperation::NativeVecCapacity,
            Self::AsPtr { .. } => StandardOperation::NativeVecAsPtr,
            Self::AsMutPtr { .. } => StandardOperation::NativeVecAsMutPtr,
            Self::AsSlice { .. } => StandardOperation::NativeVecAsSlice,
            Self::AsMutSlice { .. } => StandardOperation::NativeVecAsMutSlice,
            Self::Reserve { .. } => StandardOperation::NativeVecReserve,
            Self::ReserveExact { .. } => StandardOperation::NativeVecReserveExact,
            Self::TryReserve { .. } => StandardOperation::NativeVecTryReserve,
            Self::TryReserveExact { .. } => StandardOperation::NativeVecTryReserveExact,
            Self::ShrinkTo { .. } => StandardOperation::NativeVecShrinkTo,
            Self::TryShrinkTo { .. } => StandardOperation::NativeVecTryShrinkTo,
            Self::GrowOne { .. } => StandardOperation::NativeVecGrowOne,
            Self::Push { .. } => StandardOperation::NativeVecPush,
            Self::PushMut { .. } => StandardOperation::NativeVecPushMut,
            Self::Pop { .. } => StandardOperation::NativeVecPop,
            Self::IntoBoxedSlice { .. } => StandardOperation::NativeVecIntoBoxedSlice,
            Self::Clear { .. } => StandardOperation::VecClear,
            Self::Truncate { .. } => StandardOperation::VecTruncate,
            Self::SwapRemove { .. } => StandardOperation::VecSwapRemove,
            Self::Resize { .. } => StandardOperation::VecResize,
            Self::SliceReverse { .. } => StandardOperation::SliceReverse,
            Self::SliceRevSwap { .. } => StandardOperation::SliceRevSwap,
            Self::SliceGetUnchecked { .. }
            | Self::TypedSwapNonoverlapping { .. }
            | Self::PtrCopy { .. } => return None,
        })
    }

    /// Canonical Rust intrinsic name for intrinsic-based SoA actions, or `None` for call actions.
    #[inline]
    #[must_use]
    pub const fn intrinsic_name(self) -> Option<&'static str> {
        match self {
            Self::SliceGetUnchecked { .. } => Some("slice_get_unchecked"),
            Self::TypedSwapNonoverlapping { .. } => Some("typed_swap_nonoverlapping"),
            Self::PtrCopy {
                nonoverlapping: false,
                volatile: false,
                ..
            } => Some("copy"),
            Self::PtrCopy {
                nonoverlapping: true,
                volatile: false,
                ..
            } => Some("copy_nonoverlapping"),
            Self::PtrCopy {
                nonoverlapping: false,
                volatile: true,
                ..
            } => Some("volatile_copy_memory"),
            Self::PtrCopy {
                nonoverlapping: true,
                volatile: true,
                ..
            } => Some("volatile_copy_nonoverlapping_memory"),
            Self::New
            | Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::Capacity { .. }
            | Self::AsPtr { .. }
            | Self::AsMutPtr { .. }
            | Self::AsSlice { .. }
            | Self::AsMutSlice { .. }
            | Self::Reserve { .. }
            | Self::ReserveExact { .. }
            | Self::TryReserve { .. }
            | Self::TryReserveExact { .. }
            | Self::ShrinkTo { .. }
            | Self::TryShrinkTo { .. }
            | Self::GrowOne { .. }
            | Self::Push { .. }
            | Self::PushMut { .. }
            | Self::Pop { .. }
            | Self::IntoBoxedSlice { .. }
            | Self::Clear { .. }
            | Self::Truncate { .. }
            | Self::SwapRemove { .. }
            | Self::Resize { .. }
            | Self::SliceReverse { .. }
            | Self::SliceRevSwap { .. } => None,
        }
    }

    /// Human-readable operation name for diagnostics and verification errors.
    #[inline]
    #[must_use]
    pub const fn op_name(self) -> &'static str {
        match self {
            Self::New => "SoaVec::New",
            Self::WithCapacity { .. } => "SoaVec::WithCapacity",
            Self::FromElemZeroed { .. } => "SoaVec::FromElemZeroed",
            Self::FromArray { .. } => "SoaVec::FromArray",
            Self::Capacity { .. } => "SoaVec::Capacity",
            Self::AsPtr { .. } => "SoaVec::AsPtr",
            Self::AsMutPtr { .. } => "SoaVec::AsMutPtr",
            Self::AsSlice { .. } => "SoaVec::AsSlice",
            Self::AsMutSlice { .. } => "SoaVec::AsMutSlice",
            Self::Reserve { .. } => "SoaVec::Reserve",
            Self::ReserveExact { .. } => "SoaVec::ReserveExact",
            Self::TryReserve { .. } => "SoaVec::TryReserve",
            Self::TryReserveExact { .. } => "SoaVec::TryReserveExact",
            Self::ShrinkTo { .. } => "SoaVec::ShrinkTo",
            Self::TryShrinkTo { .. } => "SoaVec::TryShrinkTo",
            Self::GrowOne { .. } => "SoaVec::GrowOne",
            Self::Push { .. } => "SoaVec::Push",
            Self::PushMut { .. } => "SoaVec::PushMut",
            Self::Pop { .. } => "SoaVec::Pop",
            Self::IntoBoxedSlice { .. } => "SoaVec::IntoBoxedSlice",
            Self::Clear { .. } => "SoaVec::Clear",
            Self::Truncate { .. } => "SoaVec::Truncate",
            Self::SwapRemove { .. } => "SoaVec::SwapRemove",
            Self::Resize { .. } => "SoaVec::Resize",
            Self::SliceReverse { .. } => "SoaVec::SliceReverse",
            Self::SliceRevSwap { .. } => "SoaVec::SliceRevSwap",
            Self::SliceGetUnchecked { .. } => "SoaVec::SliceGetUnchecked",
            Self::TypedSwapNonoverlapping { .. } => "SoaVec::TypedSwapNonoverlapping",
            Self::PtrCopy { .. } => "SoaVec::PtrCopy",
        }
    }

    /// Primary `Vec` receiver operand (`&Vec`, `&mut Vec`, or by-value `Vec` for `IntoBoxedSlice`),
    /// if this action takes a `Vec` receiver.
    #[inline]
    #[must_use]
    pub const fn vec_recv(self) -> Option<ValueId> {
        match self {
            Self::Capacity { vec }
            | Self::AsPtr { vec }
            | Self::AsMutPtr { vec }
            | Self::AsSlice { vec }
            | Self::AsMutSlice { vec }
            | Self::Reserve { vec, .. }
            | Self::ReserveExact { vec, .. }
            | Self::TryReserve { vec, .. }
            | Self::TryReserveExact { vec, .. }
            | Self::ShrinkTo { vec, .. }
            | Self::TryShrinkTo { vec, .. }
            | Self::GrowOne { vec }
            | Self::Push { vec, .. }
            | Self::PushMut { vec, .. }
            | Self::Pop { vec }
            | Self::IntoBoxedSlice { vec }
            | Self::Clear { vec }
            | Self::Truncate { vec, .. }
            | Self::SwapRemove { vec, .. }
            | Self::Resize { vec, .. } => Some(vec),
            Self::New
            | Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::SliceReverse { .. }
            | Self::SliceRevSwap { .. }
            | Self::SliceGetUnchecked { .. }
            | Self::TypedSwapNonoverlapping { .. }
            | Self::PtrCopy { .. } => None,
        }
    }

    /// Copies operand [`ValueId`]s into `buf` in original Rust argument order (zero allocation)
    /// and returns the populated prefix slice.
    #[inline]
    pub fn args_buf(self, buf: &mut [ValueId; 3]) -> &[ValueId] {
        match self {
            Self::New => &buf[..0],
            Self::WithCapacity { cap: a }
            | Self::FromElemZeroed { len: a }
            | Self::FromArray { array: a }
            | Self::Capacity { vec: a }
            | Self::AsPtr { vec: a }
            | Self::AsMutPtr { vec: a }
            | Self::AsSlice { vec: a }
            | Self::AsMutSlice { vec: a }
            | Self::GrowOne { vec: a }
            | Self::Pop { vec: a }
            | Self::IntoBoxedSlice { vec: a }
            | Self::Clear { vec: a }
            | Self::SliceReverse { slice: a } => {
                buf[0] = a;
                &buf[..1]
            }
            Self::ShrinkTo { vec: a, target: b }
            | Self::TryShrinkTo { vec: a, target: b }
            | Self::Push { vec: a, elem: b }
            | Self::PushMut { vec: a, elem: b }
            | Self::Truncate { vec: a, len: b }
            | Self::SwapRemove { vec: a, index: b }
            | Self::SliceGetUnchecked { slice: a, index: b }
            | Self::TypedSwapNonoverlapping { a, b } => {
                buf[0] = a;
                buf[1] = b;
                &buf[..2]
            }
            Self::Reserve {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::ReserveExact {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::TryReserve {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::TryReserveExact {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::Resize {
                vec: a,
                new_len: b,
                val: c,
            }
            | Self::SliceRevSwap { a, b, count: c } => {
                buf[0] = a;
                buf[1] = b;
                buf[2] = c;
                &buf[..3]
            }
            Self::PtrCopy {
                src,
                dst,
                count,
                volatile,
                ..
            } => {
                // Preserve original Rust intrinsic argument order:
                // `volatile_copy*` takes `(dst, src, count)`; `copy*` takes `(src, dst, count)`.
                if volatile {
                    buf[0] = dst;
                    buf[1] = src;
                } else {
                    buf[0] = src;
                    buf[1] = dst;
                }
                buf[2] = count;
                &buf[..3]
            }
        }
    }

    /// Invokes `f` with every [`ValueId`] operand read by this action, in Rust evaluation order.
    #[inline]
    pub fn for_each_use(self, mut f: impl FnMut(ValueId)) {
        let mut buf = [ValueId(0); 3];
        for &v in self.args_buf(&mut buf) {
            f(v);
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this action, in Rust evaluation order.
    #[inline]
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::New => {}
            Self::WithCapacity { cap: a }
            | Self::FromElemZeroed { len: a }
            | Self::FromArray { array: a }
            | Self::Capacity { vec: a }
            | Self::AsPtr { vec: a }
            | Self::AsMutPtr { vec: a }
            | Self::AsSlice { vec: a }
            | Self::AsMutSlice { vec: a }
            | Self::GrowOne { vec: a }
            | Self::Pop { vec: a }
            | Self::IntoBoxedSlice { vec: a }
            | Self::Clear { vec: a }
            | Self::SliceReverse { slice: a } => f(a),
            Self::ShrinkTo { vec: a, target: b }
            | Self::TryShrinkTo { vec: a, target: b }
            | Self::Push { vec: a, elem: b }
            | Self::PushMut { vec: a, elem: b }
            | Self::Truncate { vec: a, len: b }
            | Self::SwapRemove { vec: a, index: b }
            | Self::SliceGetUnchecked { slice: a, index: b }
            | Self::TypedSwapNonoverlapping { a, b } => {
                f(a);
                f(b);
            }
            Self::Reserve {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::ReserveExact {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::TryReserve {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::TryReserveExact {
                vec: a,
                used: b,
                additional: c,
            }
            | Self::Resize {
                vec: a,
                new_len: b,
                val: c,
            }
            | Self::SliceRevSwap { a, b, count: c } => {
                f(a);
                f(b);
                f(c);
            }
            Self::PtrCopy {
                src,
                dst,
                count,
                volatile,
                ..
            } => {
                if *volatile {
                    f(dst);
                    f(src);
                } else {
                    f(src);
                    f(dst);
                }
                f(count);
            }
        }
    }

    /// Whether this SoA operation may panic/unwind (and is therefore permitted inside
    /// [`super::RTerm::Invoke`]).
    #[inline]
    #[must_use]
    pub const fn may_unwind(self) -> bool {
        match self {
            Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::Reserve { .. }
            | Self::ReserveExact { .. }
            | Self::GrowOne { .. }
            | Self::Push { .. }
            | Self::PushMut { .. }
            | Self::SwapRemove { .. }
            | Self::Resize { .. } => true,
            Self::New
            | Self::Capacity { .. }
            | Self::AsPtr { .. }
            | Self::AsMutPtr { .. }
            | Self::AsSlice { .. }
            | Self::AsMutSlice { .. }
            | Self::TryReserve { .. }
            | Self::TryReserveExact { .. }
            | Self::ShrinkTo { .. }
            | Self::TryShrinkTo { .. }
            | Self::Pop { .. }
            | Self::IntoBoxedSlice { .. }
            | Self::Clear { .. }
            | Self::Truncate { .. }
            | Self::SliceReverse { .. }
            | Self::SliceRevSwap { .. }
            | Self::SliceGetUnchecked { .. }
            | Self::TypedSwapNonoverlapping { .. }
            | Self::PtrCopy { .. } => false,
        }
    }
}

/// First-class typed SSA operation on a committed Structure-of-Arrays (SoA) `Vec<T, Global>`,
/// SoA slice, or SoA element pointer.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SoaVecOp {
    pub meta: SoaVecMeta,
    pub action: SoaVecAction,
}

impl SoaVecOp {
    /// Human-readable operation name for diagnostics and verification errors.
    #[inline]
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        self.action.op_name()
    }

    /// Canonical [`StandardOperation`] for call-based actions, or `None` for intrinsic actions.
    #[inline]
    #[must_use]
    pub const fn std_op(&self) -> Option<StandardOperation> {
        self.action.std_op()
    }

    /// Canonical Rust intrinsic name for intrinsic-based actions, or `None` for call actions.
    #[inline]
    #[must_use]
    pub const fn intrinsic_name(&self) -> Option<&'static str> {
        self.action.intrinsic_name()
    }

    /// Whether this operation may panic/unwind (matches `self.effects().may_unwind()` identically).
    #[inline]
    #[must_use]
    pub const fn may_unwind(&self) -> bool {
        self.action.may_unwind()
    }

    /// Visits every [`TypeId`] referenced by this operation's metadata.
    #[inline]
    pub fn for_each_type(&self, mut f: impl FnMut(TypeId)) {
        if let Some(vec_ty) = self.meta.vec_ty {
            f(vec_ty);
        }
        f(self.meta.elem_ty);
    }

    /// Mutably visits every [`TypeId`] referenced by this operation's metadata.
    #[inline]
    pub fn visit_types_mut(&mut self, mut f: impl FnMut(&mut TypeId)) {
        if let Some(vec_ty) = &mut self.meta.vec_ty {
            f(vec_ty);
        }
        f(&mut self.meta.elem_ty);
    }
}
