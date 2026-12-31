//! Typed SSA representation of native reference-counted handles (`Rc<T>`, `Arc<T>`, `Weak<T>`).
//!
//! [`NativeRcOp`] carries self-contained [`NativeRcMeta`] (ThinLTO-safe) alongside an exhaustive
//! [`NativeRcAction`] covering allocation, retain/release transitions, borrow/count queries, and
//! raw-pointer interoperability. Physical layout refinements (`TypedArrayKind`, `utf16_str`,
//! `fat_str`, intrusive guards against flat/SoA layouts) are resolved at Phase C emission.

use mires_object::jir::semantic::TypeId;

use super::ValueId;

/// Backing runtime tier of a committed [`super::OpKind::NativeRc`] operation.
///
/// # Compile-time invariants
///
/// [`Self::CountFree`] carries no refcount observation or raw-pointer-map flags:
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::NativeRcTier;
///
/// let _ = NativeRcTier::CountFree {
///     count_observed: false,
///     needs_raw_map: false,
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeRcTier {
    /// Count-free `rcfree` carrier (zero `$rc`, zero `$wc`, noop drop).
    ///
    /// The verifier forbids count-observing, `Weak`, mutable-detach, cyclic, and raw-recovery
    /// actions under this tier and requires `drop_is_noop == true` and `ephemeral_weak == false`.
    CountFree,
    /// Universal GC-native `{ $rc, $wc, $v }` (or fat `{ $p: cell, $m }`) with full strong+weak
    /// reference counts.
    Counted {
        /// `false` when whole-program `NativeRcPlan` proved no count or `Weak` observer exists.
        count_observed: bool,
        /// `true` when whole-program `NativeRcPlan` proved raw-pointer recovery is reachable.
        needs_raw_map: bool,
    },
    /// Intrusive `{ $rc, $wc, ...fields }` directly on an indirect Rust-ABI struct payload (no
    /// `$v` wrapper).
    ///
    /// The verifier forbids `GetMutUnchecked`, `DetachWeak`, `DowncastUnchecked`, and unsized
    /// pointees under this tier.
    Intrusive {
        /// `false` when whole-program `NativeRcPlan` proved no count or `Weak` observer exists.
        count_observed: bool,
        /// `true` when whole-program `NativeRcPlan` proved raw-pointer recovery is reachable.
        needs_raw_map: bool,
    },
}

impl NativeRcTier {
    /// Whether this operation uses the count-free `rcfree` carrier.
    #[inline]
    #[must_use]
    pub const fn is_count_free(self) -> bool {
        matches!(self, Self::CountFree)
    }

    /// Whether this operation uses the intrusive struct payload layout (`{ $rc, $wc, ...fields }`).
    #[inline]
    #[must_use]
    pub const fn is_intrusive(self) -> bool {
        matches!(self, Self::Intrusive { .. })
    }

    /// Whether strong/weak reference counts or `Weak` observers may observe this handle's counts.
    #[inline]
    #[must_use]
    pub const fn count_observed(self) -> bool {
        match self {
            Self::CountFree => false,
            Self::Counted { count_observed, .. } | Self::Intrusive { count_observed, .. } => {
                count_observed
            }
        }
    }

    /// Whether raw-pointer recovery (`from_raw` / `increment_strong_count` / `decrement_strong_count`)
    /// is reachable and requires `rc_raw_map` registration.
    #[inline]
    #[must_use]
    pub const fn needs_raw_map(self) -> bool {
        match self {
            Self::CountFree => false,
            Self::Counted { needs_raw_map, .. } | Self::Intrusive { needs_raw_map, .. } => {
                needs_raw_map
            }
        }
    }
}

/// Logical pointee shape carried on [`NativeRcMeta`].
///
/// Physical refinements (`TypedArrayKind`, `utf16_str`, `fat_str`, intrusive guards against
/// `PodFlat`/`FlatFields`/`SoA`/`SplitI64Fields`) are resolved at Phase C emission.
///
/// # Compile-time invariants
///
/// Only [`Self::Slice`] carries an element [`TypeId`]:
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::NativeRcPointeeShape;
/// use mires_object::jir::semantic::TypeId;
///
/// let _ = NativeRcPointeeShape::Sized { elem_ty: TypeId(1) };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeRcPointeeShape {
    /// Sized pointee `T: Sized`.
    Sized,
    /// Unsized slice pointee `[U]` with element type `elem_ty`.
    Slice { elem_ty: TypeId },
    /// Unsized string slice pointee `str`.
    Str,
    /// Unsized trait-object pointee `dyn Trait`.
    Dyn,
}

impl NativeRcPointeeShape {
    /// Element [`TypeId`] for [`Self::Slice`], or `None` for non-slice pointee shapes.
    #[inline]
    #[must_use]
    pub const fn elem_ty(self) -> Option<TypeId> {
        match self {
            Self::Slice { elem_ty } => Some(elem_ty),
            Self::Sized | Self::Str | Self::Dyn => None,
        }
    }

    /// Invokes `f` with any [`TypeId`] embedded in this pointee shape.
    #[inline]
    pub fn for_each_type(&self, mut f: impl FnMut(TypeId)) {
        match *self {
            Self::Slice { elem_ty } => f(elem_ty),
            Self::Sized | Self::Str | Self::Dyn => {}
        }
    }

    /// Mutably visits any [`TypeId`] embedded in this pointee shape.
    #[inline]
    pub fn visit_types_mut(&mut self, mut f: impl FnMut(&mut TypeId)) {
        match self {
            Self::Slice { elem_ty } => f(elem_ty),
            Self::Sized | Self::Str | Self::Dyn => {}
        }
    }
}

/// Self-contained representation metadata carried on [`NativeRcOp`] (ThinLTO-safe).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NativeRcMeta {
    /// Handle type (`Rc<T>`, `Arc<T>`, or `Weak<T>`), or `None` ONLY for pointee-only raw count
    /// operations (`IncStrong` / `DecStrong` taking `*const T`).
    pub handle_ty: Option<TypeId>,
    /// Pointee payload type `T` (unpeeled).
    pub pointee_ty: TypeId,
    /// Committed runtime reference-counting tier.
    pub tier: NativeRcTier,
    /// Logical pointee shape (`Sized`, `Slice`, `Str`, or `Dyn`).
    pub pointee: NativeRcPointeeShape,
    /// `true` when this op's payload drop is provably a no-op (used for `Drop`/`DecStrong`
    /// effect precision, `prune_invoke`, and verifier invariants).
    pub drop_is_noop: bool,
    /// `true` when `Downgrade` / `WeakDrop` was proven ephemeral (`ptr_eq`-only) and elides `$wc`.
    pub ephemeral_weak: bool,
}

impl NativeRcMeta {
    /// Whether this operation uses the count-free `rcfree` tier.
    #[inline]
    #[must_use]
    pub const fn is_count_free(&self) -> bool {
        self.tier.is_count_free()
    }

    /// Whether this operation uses the intrusive struct payload tier.
    #[inline]
    #[must_use]
    pub const fn is_intrusive(&self) -> bool {
        self.tier.is_intrusive()
    }

    /// Whether strong/weak reference counts or `Weak` observers may observe this handle's counts.
    #[inline]
    #[must_use]
    pub const fn count_observed(&self) -> bool {
        self.tier.count_observed()
    }

    /// Whether raw-pointer recovery is reachable and requires `rc_raw_map` registration.
    #[inline]
    #[must_use]
    pub const fn needs_raw_map(&self) -> bool {
        self.tier.needs_raw_map()
    }

    /// Invokes `f` with every [`TypeId`] embedded in this metadata (`handle_ty`, `pointee_ty`,
    /// and `Slice { elem_ty }`).
    #[inline]
    pub fn for_each_type(&self, mut f: impl FnMut(TypeId)) {
        if let Some(handle_ty) = self.handle_ty {
            f(handle_ty);
        }
        f(self.pointee_ty);
        self.pointee.for_each_type(f);
    }

    /// Mutably visits every [`TypeId`] embedded in this metadata (`handle_ty`, `pointee_ty`,
    /// and `Slice { elem_ty }`).
    #[inline]
    pub fn visit_types_mut(&mut self, mut f: impl FnMut(&mut TypeId)) {
        if let Some(handle_ty) = self.handle_ty.as_mut() {
            f(handle_ty);
        }
        f(&mut self.pointee_ty);
        self.pointee.visit_types_mut(f);
    }
}

/// Concrete action performed by [`super::OpKind::NativeRc`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum NativeRcAction {
    // -- Allocation / construction --
    /// Allocate a new strong handle containing `val` (`Rc::new` / `Arc::new`).
    New { val: ValueId },
    /// Allocate a slice handle by taking ownership of `vec` (`Rc::<[U]>::from(Vec<U>)`).
    FromVec { vec: ValueId },
    /// Allocate a slice handle by copying elements from `slice` (`Rc::<[U]>::from(&[U])`).
    FromSliceCopy { slice: ValueId },
    /// Allocate a string handle by copying `s: &str` (`Rc::<str>::from(&str)`).
    FromStr { s: ValueId },
    /// Allocate a string handle by taking ownership of `s: String` (`Rc::<str>::from(String)`).
    FromString { s: ValueId },
    /// Allocate an uninitialized cyclic cell and return its initial `Weak<T>`.
    NewCyclicAlloc,
    /// Initialize a cyclic `weak` cell with `val` and return the owning `Rc<T>`.
    NewCyclicInit { weak: ValueId, val: ValueId },
    /// Construct a dangling `Weak<T>` (`Weak::new`).
    WeakNew,

    // -- Retain / release / ownership transitions --
    /// Retain strong count and produce a cloned `Rc<T>` (`Rc::clone`).
    Clone { recv: ValueId },
    /// Release strong count and conditionally drop the payload (`Rc::drop`). Effect-only.
    Drop { recv: ValueId },
    /// Produce a `Weak<T>` from `&Rc<T>` (`Rc::downgrade`), eliding `$wc` when `ephemeral_weak`.
    Downgrade { recv: ValueId },
    /// Detach any weak references from `&mut Rc<T>` in place (`Rc::make_mut` slow path). Effect-only.
    DetachWeak { recv: ValueId },
    /// Consume `rc` and return `Ok(T)` if uniquely owned or `Err(rc)` otherwise (`Rc::try_unwrap`).
    TryTake { rc: ValueId },
    /// Downcast `Rc<dyn Any>` to `target_rc_ty` after a proven `TypeId` check.
    DowncastUnchecked { rc: ValueId, target_rc_ty: TypeId },
    /// Retain weak count (when `$wc > 0`) and produce a cloned `Weak<T>` (`Weak::clone`).
    WeakClone { recv: ValueId },
    /// Release weak count (`Weak::drop`), no-op when `ephemeral_weak`. Effect-only.
    WeakDrop { recv: ValueId },
    /// Conditionally retain strong count and return `Option<Rc<T>>` (`Weak::upgrade`).
    WeakUpgrade { recv: ValueId },

    // -- Borrow / query --
    /// Borrow `&T` from `&Rc<T>` (`Deref::deref`).
    Deref { recv: ValueId },
    /// Unchecked mutable borrow `&mut T` from `&mut Rc<T>` after uniqueness/detach check.
    GetMutUnchecked { recv: ValueId },
    /// Read strong reference count (`usize`) from `&Rc<T>`.
    StrongCount { recv: ValueId },
    /// Read weak reference count (`usize`) from `&Rc<T>`.
    WeakCount { recv: ValueId },
    /// Test whether `&Rc<T>` is uniquely owned (`$rc === 1 && $wc === 0`, `bool`).
    IsUnique { recv: ValueId },
    /// Compare two strong handles for allocation identity (`check_meta: false` for `Rc::ptr_eq`,
    /// `check_meta: true` for `RcSameAlloc`/metadata-sensitive equality).
    PtrEq {
        lhs: ValueId,
        rhs: ValueId,
        check_meta: bool,
    },
    /// Read strong reference count (`usize`) from `&Weak<T>`.
    WeakStrongCount { recv: ValueId },
    /// Read weak reference count (`usize`) from `&Weak<T>`.
    WeakWeakCount { recv: ValueId },
    /// Compare two weak handles for allocation identity (`Weak::ptr_eq`, `bool`).
    WeakPtrEq { lhs: ValueId, rhs: ValueId },

    // -- Raw pointer interop --
    /// Project `*const T` from `&Rc<T>` without consuming it (`Rc::as_ptr`).
    AsPtr { recv: ValueId },
    /// Consume `rc` and return `*const T` (`Rc::into_raw`).
    IntoRaw { rc: ValueId },
    /// Recover `Rc<T>` from raw pointer `ptr` (`Rc::from_raw`); aborts on invalid pointer.
    FromRaw { ptr: ValueId },
    /// Increment strong count via raw pointer `ptr` (`Rc::increment_strong_count`). Effect-only;
    /// aborts on invalid pointer.
    IncStrong { ptr: ValueId },
    /// Decrement strong count and conditionally drop via raw pointer `ptr`
    /// (`Rc::decrement_strong_count`). Effect-only; aborts on invalid pointer and may unwind if
    /// payload drop is non-noop.
    DecStrong { ptr: ValueId },
    /// Project `*const T` from `&Weak<T>` without consuming it (`Weak::as_ptr`).
    WeakAsPtr { recv: ValueId },
    /// Consume `weak` and return `*const T` (`Weak::into_raw`).
    WeakIntoRaw { weak: ValueId },
    /// Recover `Weak<T>` from raw pointer `ptr` (`Weak::from_raw`); aborts on invalid pointer.
    WeakFromRaw { ptr: ValueId },
}

impl NativeRcAction {
    /// Whether this action defines an SSA result value (`Some(false)` for effect-only actions
    /// `Drop`, `DetachWeak`, `IncStrong`, `DecStrong`, `WeakDrop`; `Some(true)` for all other 29
    /// variants).
    #[inline]
    #[must_use]
    pub const fn produces_value(&self) -> Option<bool> {
        match self {
            Self::Drop { .. }
            | Self::DetachWeak { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakDrop { .. } => Some(false),
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Clone { .. }
            | Self::Downgrade { .. }
            | Self::TryTake { .. }
            | Self::DowncastUnchecked { .. }
            | Self::WeakClone { .. }
            | Self::WeakUpgrade { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => Some(true),
        }
    }

    /// Invokes `f` with every [`ValueId`] operand read by this action, in operand order.
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match *self {
            Self::NewCyclicAlloc | Self::WeakNew => {}
            Self::New { val: v }
            | Self::FromVec { vec: v }
            | Self::FromSliceCopy { slice: v }
            | Self::FromStr { s: v }
            | Self::FromString { s: v }
            | Self::Clone { recv: v }
            | Self::Drop { recv: v }
            | Self::Downgrade { recv: v }
            | Self::DetachWeak { recv: v }
            | Self::TryTake { rc: v }
            | Self::DowncastUnchecked { rc: v, .. }
            | Self::WeakClone { recv: v }
            | Self::WeakDrop { recv: v }
            | Self::WeakUpgrade { recv: v }
            | Self::Deref { recv: v }
            | Self::GetMutUnchecked { recv: v }
            | Self::StrongCount { recv: v }
            | Self::WeakCount { recv: v }
            | Self::IsUnique { recv: v }
            | Self::WeakStrongCount { recv: v }
            | Self::WeakWeakCount { recv: v }
            | Self::AsPtr { recv: v }
            | Self::IntoRaw { rc: v }
            | Self::FromRaw { ptr: v }
            | Self::IncStrong { ptr: v }
            | Self::DecStrong { ptr: v }
            | Self::WeakAsPtr { recv: v }
            | Self::WeakIntoRaw { weak: v }
            | Self::WeakFromRaw { ptr: v } => f(v),
            Self::NewCyclicInit { weak, val } => {
                f(weak);
                f(val);
            }
            Self::PtrEq { lhs, rhs, .. } | Self::WeakPtrEq { lhs, rhs } => {
                f(lhs);
                f(rhs);
            }
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this action, in operand order.
    #[inline]
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::NewCyclicAlloc | Self::WeakNew => {}
            Self::New { val: v }
            | Self::FromVec { vec: v }
            | Self::FromSliceCopy { slice: v }
            | Self::FromStr { s: v }
            | Self::FromString { s: v }
            | Self::Clone { recv: v }
            | Self::Drop { recv: v }
            | Self::Downgrade { recv: v }
            | Self::DetachWeak { recv: v }
            | Self::TryTake { rc: v }
            | Self::DowncastUnchecked { rc: v, .. }
            | Self::WeakClone { recv: v }
            | Self::WeakDrop { recv: v }
            | Self::WeakUpgrade { recv: v }
            | Self::Deref { recv: v }
            | Self::GetMutUnchecked { recv: v }
            | Self::StrongCount { recv: v }
            | Self::WeakCount { recv: v }
            | Self::IsUnique { recv: v }
            | Self::WeakStrongCount { recv: v }
            | Self::WeakWeakCount { recv: v }
            | Self::AsPtr { recv: v }
            | Self::IntoRaw { rc: v }
            | Self::FromRaw { ptr: v }
            | Self::IncStrong { ptr: v }
            | Self::DecStrong { ptr: v }
            | Self::WeakAsPtr { recv: v }
            | Self::WeakIntoRaw { weak: v }
            | Self::WeakFromRaw { ptr: v } => f(v),
            Self::NewCyclicInit { weak, val } => {
                f(weak);
                f(val);
            }
            Self::PtrEq { lhs, rhs, .. } | Self::WeakPtrEq { lhs, rhs } => {
                f(lhs);
                f(rhs);
            }
        }
    }

    /// Invokes `f` with every [`TypeId`] embedded directly in this action (`DowncastUnchecked`).
    #[inline]
    pub fn for_each_type(&self, mut f: impl FnMut(TypeId)) {
        match *self {
            Self::DowncastUnchecked { target_rc_ty, .. } => f(target_rc_ty),
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Clone { .. }
            | Self::Drop { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => {}
        }
    }

    /// Mutably visits every [`TypeId`] embedded directly in this action (`DowncastUnchecked`).
    #[inline]
    pub fn visit_types_mut(&mut self, mut f: impl FnMut(&mut TypeId)) {
        match self {
            Self::DowncastUnchecked { target_rc_ty, .. } => f(target_rc_ty),
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Clone { .. }
            | Self::Drop { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => {}
        }
    }

    /// Whether this action is unconditionally read-only (never allocates, mutates refcounts or
    /// raw-pointer maps, or unwinds/aborts, regardless of [`NativeRcMeta`]).
    ///
    /// Prefer [`NativeRcOp::is_read_only`] when metadata is available, as it also accounts for
    /// `CountFree` `Clone`/`Drop`, `ephemeral_weak` `Downgrade`/`WeakDrop`, and `AsPtr`/`IntoRaw`
    /// without `needs_raw_map` or `Str`/`Dyn` identity caching.
    #[inline]
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        match self {
            Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::DowncastUnchecked { .. } => true,
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Clone { .. }
            | Self::Drop { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => false,
        }
    }

    /// Whether this action allocates a fresh handle cell without mutating an existing handle
    /// (`New`, `FromVec`, `FromSliceCopy`, `FromStr`, `FromString`, `NewCyclicAlloc`, `WeakNew`).
    ///
    /// Note that `FromVec`, `FromSliceCopy`, `FromStr`, and `FromString` read their source operand's
    /// memory (reflected by [`NativeRcOp::effects`] setting `READS_MEM | ALLOCATES`).
    #[inline]
    #[must_use]
    pub const fn is_alloc(&self) -> bool {
        match self {
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::WeakNew => true,
            Self::NewCyclicInit { .. }
            | Self::Clone { .. }
            | Self::Drop { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::DowncastUnchecked { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => false,
        }
    }

    /// Whether this action may unwind when its payload drop is not a no-op (`Drop`, `DecStrong`).
    #[inline]
    #[must_use]
    pub const fn may_unwind(&self) -> bool {
        match self {
            Self::Drop { .. } | Self::DecStrong { .. } => true,
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Clone { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::DowncastUnchecked { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => false,
        }
    }

    /// Whether this action may abort (`FromRaw`, `WeakFromRaw`, `IncStrong`, `DecStrong`, or
    /// non-noop `Drop`).
    #[inline]
    #[must_use]
    pub const fn may_abort(&self) -> bool {
        match self {
            Self::Drop { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakFromRaw { .. } => true,
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Clone { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::DowncastUnchecked { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. } => false,
        }
    }

    /// Whether this action may unwind or abort (conservative without [`NativeRcMeta`]).
    #[inline]
    #[must_use]
    pub const fn may_panic_or_abort(&self) -> bool {
        self.may_unwind() || self.may_abort()
    }

    /// Whether this action operates directly on a `Weak<T>` handle (`Weak*` variants).
    #[inline]
    #[must_use]
    pub const fn is_weak_action(&self) -> bool {
        match self {
            Self::WeakNew
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => true,
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::Clone { .. }
            | Self::Drop { .. }
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::DowncastUnchecked { .. }
            | Self::Deref { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::PtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. } => false,
        }
    }

    /// Whether this action is permitted under [`NativeRcTier::CountFree`].
    #[inline]
    #[must_use]
    pub const fn allowed_in_count_free(&self) -> bool {
        match self {
            Self::New { .. }
            | Self::FromVec { .. }
            | Self::FromSliceCopy { .. }
            | Self::FromStr { .. }
            | Self::FromString { .. }
            | Self::Clone { .. }
            | Self::Drop { .. }
            | Self::DowncastUnchecked { .. }
            | Self::Deref { .. }
            | Self::PtrEq { .. }
            | Self::AsPtr { .. }
            | Self::IntoRaw { .. } => true,
            Self::NewCyclicAlloc
            | Self::NewCyclicInit { .. }
            | Self::WeakNew
            | Self::Downgrade { .. }
            | Self::DetachWeak { .. }
            | Self::TryTake { .. }
            | Self::WeakClone { .. }
            | Self::WeakDrop { .. }
            | Self::WeakUpgrade { .. }
            | Self::GetMutUnchecked { .. }
            | Self::StrongCount { .. }
            | Self::WeakCount { .. }
            | Self::IsUnique { .. }
            | Self::WeakStrongCount { .. }
            | Self::WeakWeakCount { .. }
            | Self::WeakPtrEq { .. }
            | Self::FromRaw { .. }
            | Self::IncStrong { .. }
            | Self::DecStrong { .. }
            | Self::WeakAsPtr { .. }
            | Self::WeakIntoRaw { .. }
            | Self::WeakFromRaw { .. } => false,
        }
    }

    /// Human-readable static name for verifier diagnostics and IR dumps.
    #[inline]
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        match self {
            Self::New { .. } => "NativeRc::New",
            Self::FromVec { .. } => "NativeRc::FromVec",
            Self::FromSliceCopy { .. } => "NativeRc::FromSliceCopy",
            Self::FromStr { .. } => "NativeRc::FromStr",
            Self::FromString { .. } => "NativeRc::FromString",
            Self::NewCyclicAlloc => "NativeRc::NewCyclicAlloc",
            Self::NewCyclicInit { .. } => "NativeRc::NewCyclicInit",
            Self::WeakNew => "NativeRc::WeakNew",
            Self::Clone { .. } => "NativeRc::Clone",
            Self::Drop { .. } => "NativeRc::Drop",
            Self::Downgrade { .. } => "NativeRc::Downgrade",
            Self::DetachWeak { .. } => "NativeRc::DetachWeak",
            Self::TryTake { .. } => "NativeRc::TryTake",
            Self::DowncastUnchecked { .. } => "NativeRc::DowncastUnchecked",
            Self::WeakClone { .. } => "NativeRc::WeakClone",
            Self::WeakDrop { .. } => "NativeRc::WeakDrop",
            Self::WeakUpgrade { .. } => "NativeRc::WeakUpgrade",
            Self::Deref { .. } => "NativeRc::Deref",
            Self::GetMutUnchecked { .. } => "NativeRc::GetMutUnchecked",
            Self::StrongCount { .. } => "NativeRc::StrongCount",
            Self::WeakCount { .. } => "NativeRc::WeakCount",
            Self::IsUnique { .. } => "NativeRc::IsUnique",
            Self::PtrEq { .. } => "NativeRc::PtrEq",
            Self::WeakStrongCount { .. } => "NativeRc::WeakStrongCount",
            Self::WeakWeakCount { .. } => "NativeRc::WeakWeakCount",
            Self::WeakPtrEq { .. } => "NativeRc::WeakPtrEq",
            Self::AsPtr { .. } => "NativeRc::AsPtr",
            Self::IntoRaw { .. } => "NativeRc::IntoRaw",
            Self::FromRaw { .. } => "NativeRc::FromRaw",
            Self::IncStrong { .. } => "NativeRc::IncStrong",
            Self::DecStrong { .. } => "NativeRc::DecStrong",
            Self::WeakAsPtr { .. } => "NativeRc::WeakAsPtr",
            Self::WeakIntoRaw { .. } => "NativeRc::WeakIntoRaw",
            Self::WeakFromRaw { .. } => "NativeRc::WeakFromRaw",
        }
    }
}

/// Payload of [`super::OpKind::NativeRc`].
///
/// # Compile-time invariants
///
/// `NativeRc` is a plain SSA op and cannot inhabit [`super::ThrowingOpKind`] / [`super::InvokeOp`]:
///
/// ```compile_fail,E0599
/// use mires_jir_ssa::repr::{
///     NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape, NativeRcTier,
///     ThrowingOpKind,
/// };
/// use mires_object::jir::semantic::TypeId;
///
/// let op = NativeRcOp {
///     meta: NativeRcMeta {
///         handle_ty: Some(TypeId(1)),
///         pointee_ty: TypeId(2),
///         tier: NativeRcTier::CountFree,
///         pointee: NativeRcPointeeShape::Sized,
///         drop_is_noop: true,
///         ephemeral_weak: false,
///     },
///     action: NativeRcAction::WeakNew,
/// };
/// let _ = ThrowingOpKind::NativeRc(Box::new(op));
/// ```
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct NativeRcOp {
    pub meta: NativeRcMeta,
    pub action: NativeRcAction,
}

impl NativeRcOp {
    /// Whether this operation defines an SSA result value.
    #[inline]
    #[must_use]
    pub const fn produces_value(&self) -> Option<bool> {
        self.action.produces_value()
    }

    /// Invokes `f` with every [`ValueId`] operand read by this operation, in operand order.
    #[inline]
    pub fn for_each_use(&self, f: impl FnMut(ValueId)) {
        self.action.for_each_use(f);
    }

    /// Mutably visits every [`ValueId`] operand read by this operation, in operand order.
    #[inline]
    pub fn visit_values_mut(&mut self, f: impl FnMut(&mut ValueId)) {
        self.action.visit_values_mut(f);
    }

    /// Invokes `f` with every [`TypeId`] embedded in `self.meta` and `self.action`
    /// (`handle_ty`, `pointee_ty`, `Slice { elem_ty }`, and `DowncastUnchecked { target_rc_ty }`).
    #[inline]
    pub fn for_each_type(&self, mut f: impl FnMut(TypeId)) {
        self.meta.for_each_type(&mut f);
        self.action.for_each_type(f);
    }

    /// Mutably visits every [`TypeId`] embedded in `self.meta` and `self.action`
    /// (`handle_ty`, `pointee_ty`, `Slice { elem_ty }`, and `DowncastUnchecked { target_rc_ty }`).
    #[inline]
    pub fn visit_types_mut(&mut self, mut f: impl FnMut(&mut TypeId)) {
        self.meta.visit_types_mut(&mut f);
        self.action.visit_types_mut(f);
    }

    /// Whether this operation (accounting for [`Self::meta`]) has no effect barrier and performs
    /// no heap allocation (i.e. `NONE` or `READS_MEM` only).
    #[inline]
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        let fx = self.effects();
        !fx.is_effect_barrier() && !fx.allocates()
    }

    /// Whether this operation allocates a fresh handle cell without mutating an existing handle.
    #[inline]
    #[must_use]
    pub const fn is_alloc(&self) -> bool {
        self.action.is_alloc()
    }

    /// Whether this operation (accounting for [`Self::meta`]) may raise a catchable unwind.
    #[inline]
    #[must_use]
    pub const fn may_unwind(&self) -> bool {
        self.effects().may_unwind()
    }

    /// Whether this operation (accounting for [`Self::meta`]) may abort execution.
    #[inline]
    #[must_use]
    pub const fn may_abort(&self) -> bool {
        self.effects().may_abort()
    }

    /// Whether this operation (accounting for [`Self::meta`]) may unwind or abort.
    #[inline]
    #[must_use]
    pub const fn may_panic_or_abort(&self) -> bool {
        self.effects().may_panic_or_abort()
    }

    /// Whether this operation acts directly on a `Weak<T>` handle (`Weak*` actions).
    #[inline]
    #[must_use]
    pub const fn is_weak_action(&self) -> bool {
        self.action.is_weak_action()
    }

    /// Human-readable static name for verifier diagnostics and IR dumps.
    #[inline]
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        self.action.op_name()
    }
}
