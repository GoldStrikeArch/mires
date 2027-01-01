//! Typed SSA representation of universal flat native `alloc::vec::Vec<T, Global>` operations.
//!
//! [`NativeVecOp`] carries self-contained [`NativeVecMeta`] (ThinLTO-safe) alongside an exhaustive
//! [`NativeVecAction`] covering construction, pure queries/slice views, capacity management,
//! mutations, and drop-sensitive element operations. Both plain [`super::OpKind::NativeVec`] and
//! unwind-protected [`super::CallLikeThrowingOpKind::NativeVec`] /
//! [`super::ThrowingOpKind::NativeVec`] share this representation so every committed flat
//! `NativeVec` operation lowers through one verified SSA representation in both `dev` and
//! `release` builds.

use mires_object::jir::semantic::{StandardOperation, TypeId};

use super::{TypedArrayKind, ValueId};

/// JavaScript `Array` backing mode for a flat non-`TypedArray` [`NativeVecStorage::JsArray`].
///
/// Encoding sparse, packed, and bare modes as one exhaustive enum makes the illegal
/// `bare && !packed` state unrepresentable at compile time.
///
/// # Compile-time invariants
///
/// There are no separate correlated `packed` / `bare` booleans on [`NativeVecStorage::JsArray`]:
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::NativeVecStorage;
///
/// let _ = NativeVecStorage::JsArray {
///     packed: false,
///     bare: true,
///     tracked: false,
///     needs_drop: false,
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeVecArrayMode {
    /// Standard `{ buf: Array, len }` where `buf.length` tracks capacity (`>= len`).
    Sparse,
    /// Dense `{ buf: Array, len }` maintaining `buf.length === len` (`.push`/`.pop`).
    Packed,
    /// Wrapper-erased bare JS `Array` (`arr`, `.length`), implying packed semantics.
    Bare,
}

impl NativeVecArrayMode {
    /// Construct from resolved `(packed, bare)` flags, enforcing `bare => packed`.
    #[inline]
    #[must_use]
    pub const fn from_flags(packed: bool, bare: bool) -> Self {
        if packed && bare {
            Self::Bare
        } else if packed {
            Self::Packed
        } else {
            Self::Sparse
        }
    }

    /// Whether `buf.length === len` holds (`Packed` or `Bare`).
    #[inline]
    #[must_use]
    pub const fn is_packed(self) -> bool {
        matches!(self, Self::Packed | Self::Bare)
    }

    /// Whether the `{ buf, len }` wrapper is erased to a bare JS `Array`.
    #[inline]
    #[must_use]
    pub const fn is_bare(self) -> bool {
        matches!(self, Self::Bare)
    }
}

/// Exhaustive backing storage representation for a flat (non-SoA) universal `NativeVec`.
///
/// # Compile-time invariants
///
/// [`Self::Zst`] and [`Self::Utf16Str`] carry no array-mode or tracking fields:
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::NativeVecStorage;
///
/// let _ = NativeVecStorage::Zst { tracked: true };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeVecStorage {
    /// Zero-sized element (`{ buf: undefined, len }`, capacity = `u32::MAX`).
    Zst,
    /// Lossless UTF-16 JS `string` backing (`Utf16StrPlan`: `{ buf: string, len }`, `buf.length === len`).
    Utf16Str,
    /// Numeric ES2018 TypedArray (`{ buf: new <TA>(cap), len }`; never needs drop or tracking).
    TypedArray(TypedArrayKind),
    /// Plain JavaScript `Array` (`{ buf, len }` or bare JS `Array` when `mode == Bare`).
    JsArray {
        /// Sparse, packed (`buf.length === len`), or wrapper-erased bare JS `Array`.
        mode: NativeVecArrayMode,
        /// Whether indirect slot pointees require `__rt.nv_box_track_*` registration.
        tracked: bool,
        /// Whether popped elements require clearing the vacated slot to `undefined` for GC.
        needs_drop: bool,
    },
}

impl NativeVecStorage {
    /// Whether this flat `NativeVec` erases its `{ buf, len }` wrapper to a bare JS `Array`.
    #[inline]
    #[must_use]
    pub const fn is_bare_array(self) -> bool {
        matches!(
            self,
            Self::JsArray {
                mode: NativeVecArrayMode::Bare,
                ..
            }
        )
    }

    /// Whether this flat `NativeVec` uses packed JS `Array` storage (`buf.length === len`).
    #[inline]
    #[must_use]
    pub const fn is_packed_array(self) -> bool {
        matches!(
            self,
            Self::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            }
        )
    }

    /// Property name holding the element count on a JS value of this flat `NativeVec` storage.
    #[inline]
    #[must_use]
    pub const fn len_prop(self) -> &'static str {
        if self.is_bare_array() {
            "length"
        } else {
            "len"
        }
    }

    /// Overrides [`Self::Utf16Str`] with `TypedArray(TypedArrayKind::U16)` when a specific
    /// operation operates on a `Uint16Array`-backed `Vec<u16>`.
    #[inline]
    #[must_use]
    pub const fn with_u16_typed_array_override(self) -> Self {
        match self {
            Self::Utf16Str => Self::TypedArray(TypedArrayKind::U16),
            other => other,
        }
    }
}

/// Self-contained representation metadata carried on [`NativeVecOp`] (ThinLTO-safe).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NativeVecMeta {
    /// Peeled `alloc::vec::Vec<T, Global>` type.
    pub vec_ty: TypeId,
    /// Unpeeled element type `T`.
    pub elem_ty: TypeId,
    /// Committed flat storage layout (with value-local `Utf16Str` vs `TypedArray(U16)` resolved).
    pub storage: NativeVecStorage,
    /// `true` when dropping elements has zero observable side effects (governs `Clear`, `Truncate`,
    /// `Insert`, and `Resize` effect precision and unwind pruning).
    pub drop_is_noop: bool,
}

impl NativeVecMeta {
    /// Invokes `f` with every [`TypeId`] embedded in this metadata (`vec_ty` and `elem_ty`).
    #[inline]
    pub fn for_each_type(&self, mut f: impl FnMut(TypeId)) {
        f(self.vec_ty);
        f(self.elem_ty);
    }

    /// Mutably visits every [`TypeId`] embedded in this metadata (`vec_ty` and `elem_ty`).
    #[inline]
    pub fn visit_types_mut(&mut self, mut f: impl FnMut(&mut TypeId)) {
        f(&mut self.vec_ty);
        f(&mut self.elem_ty);
    }
}

/// Exhaustive typed action performed by a [`NativeVecOp`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeVecAction {
    // ── Constructors (produce `Vec<T>`) ───────────────────────────────────────────
    /// `Vec::new()` -> `Vec<T>`.
    New,
    /// `Vec::with_capacity(cap)` -> `Vec<T>`.
    WithCapacity { cap: ValueId },
    /// `vec![0; len]` (`from_elem_zeroed(len)`) -> `Vec<T>`.
    FromElemZeroed { len: ValueId },
    /// `Vec::from([T; N])` (`from_array(array)`) -> `Vec<T>`.
    FromArray { array: ValueId },
    /// `Vec::from_raw_parts(ptr, len, cap)` -> `Vec<T>`.
    FromRawParts {
        ptr: ValueId,
        len: ValueId,
        cap: ValueId,
    },
    /// `Vec::clone(&vec)` (inline non-reentrant clone) -> `Vec<T>`.
    Clone { vec: ValueId },
    /// `vec::from_elem(elem, len)` (inline non-reentrant clone) -> `Vec<T>`.
    FromElem { elem: ValueId, len: ValueId },
    /// `[T]::to_vec(slice)` (inline non-reentrant clone) -> `Vec<T>`.
    SliceToVec { slice: ValueId },
    /// `Vec::split_off(&mut vec, at)` -> `Vec<T>`.
    SplitOff { vec: ValueId, at: ValueId },

    // ── Pure-read queries and views (`READS_MEM`, never unwind) ──────────────────
    /// `Vec::len(&vec)` -> `usize`.
    Len { vec: ValueId },
    /// `Vec::is_empty(&vec)` -> `bool`.
    IsEmpty { vec: ValueId },
    /// `Vec::capacity(&vec)` -> `usize`.
    Capacity { vec: ValueId },
    /// `Vec::as_ptr(&vec)` -> `*const T`.
    AsPtr { vec: ValueId },
    /// `Vec::as_mut_ptr(&mut vec)` -> `*mut T`.
    AsMutPtr { vec: ValueId },
    /// `Vec::as_slice(&vec)` -> `&[T]` (unifies `NativeVecAsSlice` and `VecAsSlice`).
    AsSlice { vec: ValueId },
    /// `Vec::as_mut_slice(&mut vec)` -> `&mut [T]`.
    AsMutSlice { vec: ValueId },

    // ── Infallible mutations (never unwind) ──────────────────────────────────────
    /// `RawVec::try_reserve(&mut vec, used_len, additional)` -> `bool`.
    TryReserve {
        vec: ValueId,
        used_len: ValueId,
        additional: ValueId,
    },
    /// `RawVec::try_reserve_exact(&mut vec, used_len, additional)` -> `bool`.
    TryReserveExact {
        vec: ValueId,
        used_len: ValueId,
        additional: ValueId,
    },
    /// `RawVec::shrink_to(&mut vec, target_cap)` -> `()`.
    ShrinkTo { vec: ValueId, target_cap: ValueId },
    /// `RawVec::try_shrink_to(&mut vec, target_cap)` -> `bool`.
    TryShrinkTo { vec: ValueId, target_cap: ValueId },
    /// `Vec::shrink_to_fit(&mut vec)` -> `()`.
    ShrinkToFit { vec: ValueId },
    /// `Vec::pop(&mut vec)` -> `Option<T>`.
    Pop { vec: ValueId },
    /// `Vec::into_boxed_slice(vec)` (owned by-value `Vec`) -> `Box<[T]>`.
    IntoBoxedSlice { vec: ValueId },

    // ── Throwing/panicking non-reentrant mutations ───────────────────────────────
    /// `RawVec::reserve(&mut vec, used_len, additional)` -> `()`.
    Reserve {
        vec: ValueId,
        used_len: ValueId,
        additional: ValueId,
    },
    /// `RawVec::reserve_exact(&mut vec, used_len, additional)` -> `()`.
    ReserveExact {
        vec: ValueId,
        used_len: ValueId,
        additional: ValueId,
    },
    /// `RawVec::grow_one(&mut vec)` -> `()`.
    GrowOne { vec: ValueId },
    /// `Vec::push(&mut vec, elem)` -> `()`.
    Push { vec: ValueId, elem: ValueId },
    /// `Vec::push_mut(&mut vec, elem)` -> `&mut T`.
    PushMut { vec: ValueId, elem: ValueId },
    /// `Vec::remove(&mut vec, index)` -> `T`.
    Remove { vec: ValueId, index: ValueId },
    /// `Vec::swap_remove(&mut vec, index)` -> `T`.
    SwapRemove { vec: ValueId, index: ValueId },
    /// `Vec::append(&mut dst, &mut src)` -> `()`.
    Append { dst: ValueId, src: ValueId },
    /// `Vec::extend_from_slice(&mut vec, slice)` (inline non-reentrant clone) -> `()`.
    ExtendFromSlice { vec: ValueId, slice: ValueId },

    // ── Drop-sensitive mutations (precision governed by `meta.drop_is_noop`) ─────
    /// `Vec::clear(&mut vec)` -> `()`.
    Clear { vec: ValueId },
    /// `Vec::truncate(&mut vec, new_len)` -> `()`.
    Truncate { vec: ValueId, new_len: ValueId },
    /// `Vec::insert(&mut vec, index, elem)` -> `()`.
    Insert {
        vec: ValueId,
        index: ValueId,
        elem: ValueId,
    },
    /// `Vec::resize(&mut vec, new_len, fill)` -> `()`.
    Resize {
        vec: ValueId,
        new_len: ValueId,
        fill: ValueId,
    },
}

impl NativeVecAction {
    /// Whether this action defines an SSA result value (`true`) or is effect-only (`false`).
    #[inline]
    #[must_use]
    pub const fn produces_value(&self) -> bool {
        match self {
            Self::New
            | Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::FromRawParts { .. }
            | Self::Clone { .. }
            | Self::FromElem { .. }
            | Self::SliceToVec { .. }
            | Self::SplitOff { .. }
            | Self::Len { .. }
            | Self::IsEmpty { .. }
            | Self::Capacity { .. }
            | Self::AsPtr { .. }
            | Self::AsMutPtr { .. }
            | Self::AsSlice { .. }
            | Self::AsMutSlice { .. }
            | Self::TryReserve { .. }
            | Self::TryReserveExact { .. }
            | Self::TryShrinkTo { .. }
            | Self::Pop { .. }
            | Self::IntoBoxedSlice { .. }
            | Self::PushMut { .. }
            | Self::Remove { .. }
            | Self::SwapRemove { .. } => true,
            Self::ShrinkTo { .. }
            | Self::ShrinkToFit { .. }
            | Self::Reserve { .. }
            | Self::ReserveExact { .. }
            | Self::GrowOne { .. }
            | Self::Push { .. }
            | Self::Append { .. }
            | Self::ExtendFromSlice { .. }
            | Self::Clear { .. }
            | Self::Truncate { .. }
            | Self::Insert { .. }
            | Self::Resize { .. } => false,
        }
    }

    /// Canonical [`StandardOperation`] corresponding to this action (`AsSlice` maps to
    /// [`StandardOperation::NativeVecAsSlice`]).
    #[inline]
    #[must_use]
    pub const fn std_op(&self) -> StandardOperation {
        match self {
            Self::New => StandardOperation::NativeVecNew,
            Self::WithCapacity { .. } => StandardOperation::NativeVecWithCapacity,
            Self::FromElemZeroed { .. } => StandardOperation::NativeVecFromElemZeroed,
            Self::FromArray { .. } => StandardOperation::NativeVecFromArray,
            Self::FromRawParts { .. } => StandardOperation::NativeVecFromRawParts,
            Self::Clone { .. } => StandardOperation::VecClone,
            Self::FromElem { .. } => StandardOperation::VecFromElem,
            Self::SliceToVec { .. } => StandardOperation::SliceToVec,
            Self::SplitOff { .. } => StandardOperation::VecSplitOff,
            Self::Len { .. } => StandardOperation::VecLen,
            Self::IsEmpty { .. } => StandardOperation::VecIsEmpty,
            Self::Capacity { .. } => StandardOperation::NativeVecCapacity,
            Self::AsPtr { .. } => StandardOperation::NativeVecAsPtr,
            Self::AsMutPtr { .. } => StandardOperation::NativeVecAsMutPtr,
            Self::AsSlice { .. } => StandardOperation::NativeVecAsSlice,
            Self::AsMutSlice { .. } => StandardOperation::NativeVecAsMutSlice,
            Self::TryReserve { .. } => StandardOperation::NativeVecTryReserve,
            Self::TryReserveExact { .. } => StandardOperation::NativeVecTryReserveExact,
            Self::ShrinkTo { .. } => StandardOperation::NativeVecShrinkTo,
            Self::TryShrinkTo { .. } => StandardOperation::NativeVecTryShrinkTo,
            Self::ShrinkToFit { .. } => StandardOperation::VecShrinkToFit,
            Self::Pop { .. } => StandardOperation::NativeVecPop,
            Self::IntoBoxedSlice { .. } => StandardOperation::NativeVecIntoBoxedSlice,
            Self::Reserve { .. } => StandardOperation::NativeVecReserve,
            Self::ReserveExact { .. } => StandardOperation::NativeVecReserveExact,
            Self::GrowOne { .. } => StandardOperation::NativeVecGrowOne,
            Self::Push { .. } => StandardOperation::NativeVecPush,
            Self::PushMut { .. } => StandardOperation::NativeVecPushMut,
            Self::Remove { .. } => StandardOperation::VecRemove,
            Self::SwapRemove { .. } => StandardOperation::VecSwapRemove,
            Self::Append { .. } => StandardOperation::VecAppend,
            Self::ExtendFromSlice { .. } => StandardOperation::VecExtendFromSlice,
            Self::Clear { .. } => StandardOperation::VecClear,
            Self::Truncate { .. } => StandardOperation::VecTruncate,
            Self::Insert { .. } => StandardOperation::VecInsert,
            Self::Resize { .. } => StandardOperation::VecResize,
        }
    }

    /// Short diagnostic name for verifier errors and IR dumps.
    #[inline]
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        match self {
            Self::New => "NativeVec::New",
            Self::WithCapacity { .. } => "NativeVec::WithCapacity",
            Self::FromElemZeroed { .. } => "NativeVec::FromElemZeroed",
            Self::FromArray { .. } => "NativeVec::FromArray",
            Self::FromRawParts { .. } => "NativeVec::FromRawParts",
            Self::Clone { .. } => "NativeVec::Clone",
            Self::FromElem { .. } => "NativeVec::FromElem",
            Self::SliceToVec { .. } => "NativeVec::SliceToVec",
            Self::SplitOff { .. } => "NativeVec::SplitOff",
            Self::Len { .. } => "NativeVec::Len",
            Self::IsEmpty { .. } => "NativeVec::IsEmpty",
            Self::Capacity { .. } => "NativeVec::Capacity",
            Self::AsPtr { .. } => "NativeVec::AsPtr",
            Self::AsMutPtr { .. } => "NativeVec::AsMutPtr",
            Self::AsSlice { .. } => "NativeVec::AsSlice",
            Self::AsMutSlice { .. } => "NativeVec::AsMutSlice",
            Self::TryReserve { .. } => "NativeVec::TryReserve",
            Self::TryReserveExact { .. } => "NativeVec::TryReserveExact",
            Self::ShrinkTo { .. } => "NativeVec::ShrinkTo",
            Self::TryShrinkTo { .. } => "NativeVec::TryShrinkTo",
            Self::ShrinkToFit { .. } => "NativeVec::ShrinkToFit",
            Self::Pop { .. } => "NativeVec::Pop",
            Self::IntoBoxedSlice { .. } => "NativeVec::IntoBoxedSlice",
            Self::Reserve { .. } => "NativeVec::Reserve",
            Self::ReserveExact { .. } => "NativeVec::ReserveExact",
            Self::GrowOne { .. } => "NativeVec::GrowOne",
            Self::Push { .. } => "NativeVec::Push",
            Self::PushMut { .. } => "NativeVec::PushMut",
            Self::Remove { .. } => "NativeVec::Remove",
            Self::SwapRemove { .. } => "NativeVec::SwapRemove",
            Self::Append { .. } => "NativeVec::Append",
            Self::ExtendFromSlice { .. } => "NativeVec::ExtendFromSlice",
            Self::Clear { .. } => "NativeVec::Clear",
            Self::Truncate { .. } => "NativeVec::Truncate",
            Self::Insert { .. } => "NativeVec::Insert",
            Self::Resize { .. } => "NativeVec::Resize",
        }
    }

    /// Returns the primary `Vec` receiver operand (`&Vec`, `&mut Vec`, or by-value `Vec` for
    /// `IntoBoxedSlice`), or `None` for non-receiver constructors.
    #[inline]
    #[must_use]
    pub const fn vec_recv(&self) -> Option<ValueId> {
        match *self {
            Self::New
            | Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::FromRawParts { .. }
            | Self::FromElem { .. }
            | Self::SliceToVec { .. } => None,
            Self::Clone { vec }
            | Self::SplitOff { vec, .. }
            | Self::Len { vec }
            | Self::IsEmpty { vec }
            | Self::Capacity { vec }
            | Self::AsPtr { vec }
            | Self::AsMutPtr { vec }
            | Self::AsSlice { vec }
            | Self::AsMutSlice { vec }
            | Self::TryReserve { vec, .. }
            | Self::TryReserveExact { vec, .. }
            | Self::ShrinkTo { vec, .. }
            | Self::TryShrinkTo { vec, .. }
            | Self::ShrinkToFit { vec }
            | Self::Pop { vec }
            | Self::IntoBoxedSlice { vec }
            | Self::Reserve { vec, .. }
            | Self::ReserveExact { vec, .. }
            | Self::GrowOne { vec }
            | Self::Push { vec, .. }
            | Self::PushMut { vec, .. }
            | Self::Remove { vec, .. }
            | Self::SwapRemove { vec, .. }
            | Self::ExtendFromSlice { vec, .. }
            | Self::Clear { vec }
            | Self::Truncate { vec, .. }
            | Self::Insert { vec, .. }
            | Self::Resize { vec, .. } => Some(vec),
            Self::Append { dst, .. } => Some(dst),
        }
    }

    /// Writes this action's operands in canonical [`StandardOperation`] argument order into `buf`
    /// and returns the populated prefix slice with zero heap allocation.
    #[inline]
    pub fn args_buf<'b>(&self, buf: &'b mut [ValueId; 3]) -> &'b [ValueId] {
        match *self {
            Self::New => &buf[..0],
            Self::WithCapacity { cap: a }
            | Self::FromElemZeroed { len: a }
            | Self::FromArray { array: a }
            | Self::Clone { vec: a }
            | Self::SliceToVec { slice: a }
            | Self::Len { vec: a }
            | Self::IsEmpty { vec: a }
            | Self::Capacity { vec: a }
            | Self::AsPtr { vec: a }
            | Self::AsMutPtr { vec: a }
            | Self::AsSlice { vec: a }
            | Self::AsMutSlice { vec: a }
            | Self::ShrinkToFit { vec: a }
            | Self::Pop { vec: a }
            | Self::IntoBoxedSlice { vec: a }
            | Self::GrowOne { vec: a }
            | Self::Clear { vec: a } => {
                buf[0] = a;
                &buf[..1]
            }
            Self::FromElem { elem: a, len: b }
            | Self::SplitOff { vec: a, at: b }
            | Self::ShrinkTo {
                vec: a,
                target_cap: b,
            }
            | Self::TryShrinkTo {
                vec: a,
                target_cap: b,
            }
            | Self::Push { vec: a, elem: b }
            | Self::PushMut { vec: a, elem: b }
            | Self::Remove { vec: a, index: b }
            | Self::SwapRemove { vec: a, index: b }
            | Self::Append { dst: a, src: b }
            | Self::ExtendFromSlice { vec: a, slice: b }
            | Self::Truncate { vec: a, new_len: b } => {
                buf[0] = a;
                buf[1] = b;
                &buf[..2]
            }
            Self::FromRawParts {
                ptr: a,
                len: b,
                cap: c,
            }
            | Self::TryReserve {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::TryReserveExact {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::Reserve {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::ReserveExact {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::Insert {
                vec: a,
                index: b,
                elem: c,
            }
            | Self::Resize {
                vec: a,
                new_len: b,
                fill: c,
            } => {
                buf[0] = a;
                buf[1] = b;
                buf[2] = c;
                &buf[..3]
            }
        }
    }

    /// Invokes `f` with every [`ValueId`] operand read by this action, in canonical argument order.
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        let mut buf = [ValueId(0); 3];
        for &v in self.args_buf(&mut buf) {
            f(v);
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this action, in canonical argument order.
    #[inline]
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::New => {}
            Self::WithCapacity { cap: a }
            | Self::FromElemZeroed { len: a }
            | Self::FromArray { array: a }
            | Self::Clone { vec: a }
            | Self::SliceToVec { slice: a }
            | Self::Len { vec: a }
            | Self::IsEmpty { vec: a }
            | Self::Capacity { vec: a }
            | Self::AsPtr { vec: a }
            | Self::AsMutPtr { vec: a }
            | Self::AsSlice { vec: a }
            | Self::AsMutSlice { vec: a }
            | Self::ShrinkToFit { vec: a }
            | Self::Pop { vec: a }
            | Self::IntoBoxedSlice { vec: a }
            | Self::GrowOne { vec: a }
            | Self::Clear { vec: a } => f(a),
            Self::FromElem { elem: a, len: b }
            | Self::SplitOff { vec: a, at: b }
            | Self::ShrinkTo {
                vec: a,
                target_cap: b,
            }
            | Self::TryShrinkTo {
                vec: a,
                target_cap: b,
            }
            | Self::Push { vec: a, elem: b }
            | Self::PushMut { vec: a, elem: b }
            | Self::Remove { vec: a, index: b }
            | Self::SwapRemove { vec: a, index: b }
            | Self::Append { dst: a, src: b }
            | Self::ExtendFromSlice { vec: a, slice: b }
            | Self::Truncate { vec: a, new_len: b } => {
                f(a);
                f(b);
            }
            Self::FromRawParts {
                ptr: a,
                len: b,
                cap: c,
            }
            | Self::TryReserve {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::TryReserveExact {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::Reserve {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::ReserveExact {
                vec: a,
                used_len: b,
                additional: c,
            }
            | Self::Insert {
                vec: a,
                index: b,
                elem: c,
            }
            | Self::Resize {
                vec: a,
                new_len: b,
                fill: c,
            } => {
                f(a);
                f(b);
                f(c);
            }
        }
    }

    /// Whether executing this action under `meta` may raise a catchable unwind.
    ///
    /// Matches [`NativeVecOp::effects`]'s `MAY_UNWIND` bit identically and determines whether an
    /// `RTerm::Invoke` can be pruned to a plain [`super::OpKind::NativeVec`] or must stay an
    /// unwind-protected [`super::CallLikeThrowingOpKind::NativeVec`].
    #[inline]
    #[must_use]
    pub const fn may_unwind_with(&self, meta: &NativeVecMeta) -> bool {
        match self {
            Self::New
            | Self::FromRawParts { .. }
            | Self::Len { .. }
            | Self::IsEmpty { .. }
            | Self::Capacity { .. }
            | Self::AsPtr { .. }
            | Self::AsMutPtr { .. }
            | Self::AsSlice { .. }
            | Self::AsMutSlice { .. }
            | Self::TryReserve { .. }
            | Self::TryReserveExact { .. }
            | Self::ShrinkTo { .. }
            | Self::TryShrinkTo { .. }
            | Self::ShrinkToFit { .. }
            | Self::Pop { .. }
            | Self::IntoBoxedSlice { .. } => false,
            Self::Clear { .. } | Self::Truncate { .. } => !meta.drop_is_noop,
            Self::WithCapacity { .. }
            | Self::FromElemZeroed { .. }
            | Self::FromArray { .. }
            | Self::Clone { .. }
            | Self::FromElem { .. }
            | Self::SliceToVec { .. }
            | Self::SplitOff { .. }
            | Self::Reserve { .. }
            | Self::ReserveExact { .. }
            | Self::GrowOne { .. }
            | Self::Push { .. }
            | Self::PushMut { .. }
            | Self::Remove { .. }
            | Self::SwapRemove { .. }
            | Self::Append { .. }
            | Self::ExtendFromSlice { .. }
            | Self::Insert { .. }
            | Self::Resize { .. } => true,
        }
    }
}

/// First-class typed SSA operation on a committed universal flat `Vec<T, Global>`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NativeVecOp {
    /// Self-contained representation metadata (`vec_ty`, `elem_ty`, `storage`, `drop_is_noop`).
    pub meta: NativeVecMeta,
    /// Exhaustive typed operation and operands.
    pub action: NativeVecAction,
}

impl NativeVecOp {
    /// Short diagnostic name for verifier errors and IR dumps.
    #[inline]
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        self.action.op_name()
    }

    /// Canonical [`StandardOperation`] for this op.
    #[inline]
    #[must_use]
    pub const fn std_op(&self) -> StandardOperation {
        self.action.std_op()
    }

    /// Whether executing this operation may raise a catchable unwind.
    #[inline]
    #[must_use]
    pub const fn may_unwind(&self) -> bool {
        self.action.may_unwind_with(&self.meta)
    }

    /// Invokes `f` with every [`TypeId`] embedded in `self.meta`.
    #[inline]
    pub fn for_each_type(&self, f: impl FnMut(TypeId)) {
        self.meta.for_each_type(f);
    }

    /// Mutably visits every [`TypeId`] embedded in `self.meta`.
    #[inline]
    pub fn visit_types_mut(&mut self, f: impl FnMut(&mut TypeId)) {
        self.meta.visit_types_mut(f);
    }
}
