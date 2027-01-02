//! Centralized, exhaustive effect classification for JIR-R SSA operations.
//!
//! [`OpEffects`] is the single source of truth for the context-free observable effects of every
//! [`OpKind`], [`NativeMapOp`], and [`NativeRcOp`]. Every match in this module is exhaustive with
//! no wildcard arm so adding a new IR op, binary/unary op, cast kind, drop glue, callee, call
//! semantic, native map action, or native Rc action forces an explicit effect classification at
//! compile time.
//!
//! [`Purity`] is the unified three-level reordering and observability lattice (`Const < Read <
//! Effect`) shared by interprocedural effect summaries (`mires-link::analysis::effects`) and
//! intra-block expression fusion (`mires-link::lower::fuse`).

use std::ops::{BitOr, BitOrAssign};

use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue, UnaryOp};

use super::{
    InvokeOp, NativeMapAction, NativeMapOp, NativeRcAction, NativeRcOp, NativeRcPointeeShape,
    NativeVecAction, NativeVecOp, Op, OpKind, RCallee, SoaVecAction, SoaVecOp,
};

/// Coarse observability and reordering purity lattice (`Const < Read < Effect`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Purity {
    /// Depends only on SSA value operands and frame-local storage; changes nothing.
    Const,
    /// May read memory, module-scope spill registers, or allocate unshared storage; writes none.
    Read,
    /// May write memory/spills, call hosts or unknown callees, unwind/abort, or otherwise be observed.
    Effect,
}

impl Purity {
    /// Whether evaluating `a` and `b` in either order produces the same observable result.
    #[inline]
    #[must_use]
    pub const fn commutes(a: Self, b: Self) -> bool {
        matches!(a, Self::Const)
            || matches!(b, Self::Const)
            || (matches!(a, Self::Read) && matches!(b, Self::Read))
    }

    /// Least upper bound (`max`) in the `Const < Read < Effect` lattice.
    #[inline]
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Effect, _) | (_, Self::Effect) => Self::Effect,
            (Self::Read, _) | (_, Self::Read) => Self::Read,
            (Self::Const, Self::Const) => Self::Const,
        }
    }
}

/// Compact bitset of conservative, context-free observable effects for one JIR-R operation.
///
/// Passes with richer context (frame-local storage, `TypeTable`, `Interns`, interprocedural
/// summaries, or program panic strategy) narrow operations whose [`Self::needs_context_refinement`]
/// or operand-specific properties permit finer conclusions, while failing closed on everything
/// else.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OpEffects(u16);

impl OpEffects {
    /// Zero observable side effects.
    pub const NONE: Self = Self(0);
    /// May read heap, cell, aggregate-storage, or runtime-tracked memory.
    pub const READS_MEM: Self = Self(1 << 0);
    /// May mutate heap, cell, or runtime-tracked memory.
    pub const WRITES_MEM: Self = Self(1 << 1);
    /// Mutates an SSA value operand's backing storage in place (`SetField`, `SetDiscriminant`).
    pub const MUTATES_OPERAND: Self = Self(1 << 2);
    /// Allocates fresh JavaScript heap storage (array, box/cell, collection, or runtime buffer).
    pub const ALLOCATES: Self = Self(1 << 3);
    /// May raise a catchable unwind or JavaScript exception.
    pub const MAY_UNWIND: Self = Self(1 << 4);
    /// May terminate execution via an uncatchable abort (`Assert` under `panic=abort`, capacity
    /// overflow, or opaque call).
    pub const MAY_ABORT: Self = Self(1 << 5);
    /// Reads a module-scope flat-ABI spill register (`SpillRead`).
    pub const READS_SPILL: Self = Self(1 << 6);
    /// Writes a module-scope flat-ABI spill register (`SpillWrite` or flat call).
    pub const WRITES_SPILL: Self = Self(1 << 7);
    /// May perform a host-visible / external JavaScript effect.
    pub const HOST_VISIBLE: Self = Self(1 << 8);
    /// Transfers control to an unrefined callee whose body/metadata must be consulted to narrow
    /// its effects.
    pub const CALLS_UNKNOWN: Self = Self(1 << 9);
    /// Must not be deleted merely because its SSA result (if any) has zero uses.
    pub const REQUIRED_WHEN_UNUSED: Self = Self(1 << 10);

    /// Conservative effect set for an unrefined call, intrinsic, host op, or non-empty drop glue.
    pub const OPAQUE_CALL: Self = Self::READS_MEM
        .union(Self::WRITES_MEM)
        .union(Self::ALLOCATES)
        .union(Self::MAY_UNWIND)
        .union(Self::MAY_ABORT)
        .union(Self::WRITES_SPILL)
        .union(Self::HOST_VISIBLE)
        .union(Self::CALLS_UNKNOWN)
        .union(Self::REQUIRED_WHEN_UNUSED);

    /// Effect bits that may mutate memory, operand storage, or module-scope spill registers.
    ///
    /// Excludes `MAY_UNWIND`, `MAY_ABORT`, and `REQUIRED_WHEN_UNUSED` so non-mutating traps such
    /// as [`OpKind::Assert`] and panicking `NativeMap::WithCapacity` report
    /// `may_mutate_memory() == false`.
    pub const MEM_WRITE_BARRIER: Self = Self::WRITES_MEM
        .union(Self::MUTATES_OPERAND)
        .union(Self::WRITES_SPILL)
        .union(Self::HOST_VISIBLE)
        .union(Self::CALLS_UNKNOWN);

    /// Effect bits that prevent reordering across reads or other effects ([`Purity::Effect`]).
    pub const EFFECT_BARRIER: Self = Self::MEM_WRITE_BARRIER
        .union(Self::MAY_UNWIND)
        .union(Self::MAY_ABORT)
        .union(Self::REQUIRED_WHEN_UNUSED);

    /// Effect bits that depend on prior writes to memory or module-scope spill registers.
    pub const READ_DEPENDENCY: Self = Self::READS_MEM.union(Self::READS_SPILL);

    /// Bitwise union (`self | other`).
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection (`self & other`).
    #[inline]
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bitwise difference (`self & !other`).
    #[inline]
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Whether every bit set in `other` is also set in `self` (`other ⊆ self`).
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Whether `self` and `other` share at least one set bit.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Whether no effect bits are set ([`Self::NONE`]).
    #[inline]
    #[must_use]
    pub const fn is_pure(self) -> bool {
        self.0 == 0
    }

    /// Whether [`Self::READS_MEM`] is set.
    #[inline]
    #[must_use]
    pub const fn reads_mem(self) -> bool {
        self.intersects(Self::READS_MEM)
    }

    /// Whether [`Self::WRITES_MEM`] is set.
    #[inline]
    #[must_use]
    pub const fn writes_mem(self) -> bool {
        self.intersects(Self::WRITES_MEM)
    }

    /// Whether [`Self::MUTATES_OPERAND`] is set.
    #[inline]
    #[must_use]
    pub const fn mutates_operand(self) -> bool {
        self.intersects(Self::MUTATES_OPERAND)
    }

    /// Whether [`Self::ALLOCATES`] is set.
    #[inline]
    #[must_use]
    pub const fn allocates(self) -> bool {
        self.intersects(Self::ALLOCATES)
    }

    /// Whether [`Self::MAY_UNWIND`] is set.
    #[inline]
    #[must_use]
    pub const fn may_unwind(self) -> bool {
        self.intersects(Self::MAY_UNWIND)
    }

    /// Whether [`Self::MAY_ABORT`] is set.
    #[inline]
    #[must_use]
    pub const fn may_abort(self) -> bool {
        self.intersects(Self::MAY_ABORT)
    }

    /// Whether either [`Self::MAY_UNWIND`] or [`Self::MAY_ABORT`] is set.
    #[inline]
    #[must_use]
    pub const fn may_panic_or_abort(self) -> bool {
        self.intersects(Self::MAY_UNWIND.union(Self::MAY_ABORT))
    }

    /// Whether [`Self::READS_SPILL`] is set.
    #[inline]
    #[must_use]
    pub const fn reads_spill(self) -> bool {
        self.intersects(Self::READS_SPILL)
    }

    /// Whether [`Self::WRITES_SPILL`] is set.
    #[inline]
    #[must_use]
    pub const fn writes_spill(self) -> bool {
        self.intersects(Self::WRITES_SPILL)
    }

    /// Whether [`Self::HOST_VISIBLE`] is set.
    #[inline]
    #[must_use]
    pub const fn host_visible(self) -> bool {
        self.intersects(Self::HOST_VISIBLE)
    }

    /// Whether [`Self::CALLS_UNKNOWN`] is set.
    #[inline]
    #[must_use]
    pub const fn calls_unknown(self) -> bool {
        self.intersects(Self::CALLS_UNKNOWN)
    }

    /// Whether [`Self::REQUIRED_WHEN_UNUSED`] is set.
    #[inline]
    #[must_use]
    pub const fn required_when_unused(self) -> bool {
        self.intersects(Self::REQUIRED_WHEN_UNUSED)
    }

    /// Whether the operation may mutate memory, operand storage, or spill registers.
    #[inline]
    #[must_use]
    pub const fn may_mutate_memory(self) -> bool {
        self.intersects(Self::MEM_WRITE_BARRIER)
    }

    /// Whether the operation is an effect barrier ([`Self::EFFECT_BARRIER`]).
    #[inline]
    #[must_use]
    pub const fn is_effect_barrier(self) -> bool {
        self.intersects(Self::EFFECT_BARRIER)
    }

    /// Whether interprocedural, intrinsic, or host metadata may narrow these conservative effects.
    #[inline]
    #[must_use]
    pub const fn needs_context_refinement(self) -> bool {
        self.intersects(Self::CALLS_UNKNOWN.union(Self::HOST_VISIBLE))
    }

    /// Maps this effect bitset onto the coarse [`Purity`] lattice.
    #[inline]
    #[must_use]
    pub const fn purity(self) -> Purity {
        if self.is_effect_barrier() {
            Purity::Effect
        } else if self.intersects(Self::READ_DEPENDENCY.union(Self::ALLOCATES)) {
            Purity::Read
        } else {
            Purity::Const
        }
    }
}

impl BitOr for OpEffects {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for OpEffects {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

const fn binary_op_effects(op: BinaryOp) -> OpEffects {
    match op {
        // Checked arithmetic emits explicit `OpKind::Assert` ops before dividing/overflowing;
        // raw `BinaryOp` variants themselves never unwind or abort in JIR-R.
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::AddWithOverflow
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::SubWithOverflow
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::MulWithOverflow
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::BitXor
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::Shl
        | BinaryOp::ShlUnchecked
        | BinaryOp::Shr
        | BinaryOp::ShrUnchecked
        | BinaryOp::Eq
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Ne
        | BinaryOp::Ge
        | BinaryOp::Gt
        | BinaryOp::Cmp => OpEffects::NONE,
        // `Offset` inspects pointer representation (`__rt.offset`), matching `Purity::Read`.
        BinaryOp::Offset => OpEffects::READS_MEM,
    }
}

const fn unary_op_effects(op: UnaryOp) -> OpEffects {
    match op {
        UnaryOp::Not | UnaryOp::Neg | UnaryOp::PtrMetadata => OpEffects::NONE,
    }
}

const fn cast_kind_effects(kind: CastKind) -> OpEffects {
    match kind {
        CastKind::IntToInt | CastKind::FloatToFloat | CastKind::IntToFloat | CastKind::Subtype => {
            OpEffects::NONE
        }
        CastKind::FloatToInt
        | CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance
        | CastKind::PointerCoercion
        | CastKind::DynUpcast { .. }
        | CastKind::PtrToPtr
        | CastKind::FnPtrToPtr
        | CastKind::Transmute => OpEffects::READS_MEM,
    }
}

const fn drop_glue_effects(glue: DropGlue) -> OpEffects {
    match glue {
        DropGlue::None => OpEffects::NONE,
        DropGlue::Direct(_) | DropGlue::Dynamic => OpEffects::OPAQUE_CALL,
    }
}

const fn call_effects(callee: &RCallee, semantic: &CallSemantic) -> OpEffects {
    match (callee, semantic) {
        // Only an ordinary `RCallee::Nop` lowers to nothing; `(RCallee::Nop, CallSemantic::Standard(..))`
        // (used by `fmt_kernel`) and other semantic-intercepted calls remain opaque until refined.
        (RCallee::Nop, CallSemantic::Ordinary) => OpEffects::NONE,
        (
            RCallee::Nop,
            CallSemantic::GlobalAllocator
            | CallSemantic::RawParts
            | CallSemantic::Host(_)
            | CallSemantic::Standard(_),
        )
        | (
            RCallee::Direct { .. }
            | RCallee::Foreign { .. }
            | RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Runtime { .. },
            CallSemantic::Ordinary
            | CallSemantic::GlobalAllocator
            | CallSemantic::RawParts
            | CallSemantic::Host(_)
            | CallSemantic::Standard(_),
        ) => OpEffects::OPAQUE_CALL,
    }
}

impl NativeMapOp {
    /// Conservative, context-free effects of this native collection operation.
    #[inline]
    #[must_use]
    pub const fn effects(&self) -> OpEffects {
        match &self.action {
            NativeMapAction::New => OpEffects::ALLOCATES,
            NativeMapAction::WithCapacity { .. } => {
                if self.may_panic() {
                    OpEffects::ALLOCATES
                        .union(OpEffects::MAY_UNWIND)
                        .union(OpEffects::MAY_ABORT)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                } else {
                    OpEffects::ALLOCATES
                }
            }
            NativeMapAction::SlotIsHit { .. } => OpEffects::NONE,
            NativeMapAction::Len { .. }
            | NativeMapAction::IsEmpty { .. }
            | NativeMapAction::Has { .. }
            | NativeMapAction::Probe { .. }
            | NativeMapAction::SlotReadVal { .. }
            | NativeMapAction::SlotReadRef { .. }
            | NativeMapAction::Tier1Field { .. } => OpEffects::READS_MEM,
            NativeMapAction::SlotWriteVal { .. } | NativeMapAction::Clear { .. } => {
                OpEffects::WRITES_MEM.union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            NativeMapAction::Insert { .. } | NativeMapAction::SetInsert { .. } => {
                OpEffects::READS_MEM
                    .union(OpEffects::WRITES_MEM)
                    .union(OpEffects::ALLOCATES)
                    .union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            NativeMapAction::Remove { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeMapAction::Reserve { .. } => {
                let base = OpEffects::READS_MEM
                    .union(OpEffects::WRITES_MEM)
                    .union(OpEffects::ALLOCATES)
                    .union(OpEffects::REQUIRED_WHEN_UNUSED);
                if self.may_panic() {
                    base.union(OpEffects::MAY_UNWIND)
                        .union(OpEffects::MAY_ABORT)
                } else {
                    base
                }
            }
        }
    }
}

impl NativeRcOp {
    /// Conservative, context-free observable effects of this native reference-counted operation.
    #[inline]
    #[must_use]
    pub const fn effects(&self) -> OpEffects {
        match &self.action {
            NativeRcAction::New { .. } => {
                if self.meta.is_intrusive() || self.meta.needs_raw_map() {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::ALLOCATES)
                } else {
                    OpEffects::ALLOCATES
                }
            }
            NativeRcAction::NewCyclicAlloc | NativeRcAction::WeakNew => OpEffects::ALLOCATES,
            NativeRcAction::FromVec { .. }
            | NativeRcAction::FromSliceCopy { .. }
            | NativeRcAction::FromStr { .. }
            | NativeRcAction::FromString { .. } => OpEffects::READS_MEM.union(OpEffects::ALLOCATES),
            NativeRcAction::GetMutUnchecked { .. } => {
                if matches!(self.meta.pointee, NativeRcPointeeShape::Str) {
                    OpEffects::READS_MEM.union(OpEffects::WRITES_MEM)
                } else {
                    OpEffects::READS_MEM
                }
            }
            NativeRcAction::Deref { .. }
            | NativeRcAction::StrongCount { .. }
            | NativeRcAction::WeakCount { .. }
            | NativeRcAction::IsUnique { .. }
            | NativeRcAction::PtrEq { .. }
            | NativeRcAction::WeakStrongCount { .. }
            | NativeRcAction::WeakWeakCount { .. }
            | NativeRcAction::WeakPtrEq { .. }
            | NativeRcAction::DowncastUnchecked { .. } => OpEffects::READS_MEM,
            NativeRcAction::AsPtr { .. }
            | NativeRcAction::IntoRaw { .. }
            | NativeRcAction::WeakAsPtr { .. }
            | NativeRcAction::WeakIntoRaw { .. } => {
                if self.meta.tier.needs_raw_map() {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                } else if matches!(
                    self.meta.pointee,
                    NativeRcPointeeShape::Str | NativeRcPointeeShape::Dyn
                ) {
                    OpEffects::READS_MEM.union(OpEffects::WRITES_MEM)
                } else {
                    OpEffects::READS_MEM
                }
            }
            NativeRcAction::Clone { .. } => {
                if self.meta.tier.is_count_free() {
                    OpEffects::READS_MEM
                } else {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                }
            }
            NativeRcAction::WeakClone { .. }
            | NativeRcAction::WeakUpgrade { .. }
            | NativeRcAction::TryTake { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeRcAction::Downgrade { .. } => {
                if self.meta.ephemeral_weak {
                    OpEffects::READS_MEM
                } else {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                }
            }
            NativeRcAction::WeakDrop { .. } => {
                if self.meta.ephemeral_weak {
                    OpEffects::NONE
                } else {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                }
            }
            NativeRcAction::NewCyclicInit { .. } | NativeRcAction::DetachWeak { .. } => {
                OpEffects::READS_MEM
                    .union(OpEffects::WRITES_MEM)
                    .union(OpEffects::ALLOCATES)
                    .union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            NativeRcAction::FromRaw { .. } | NativeRcAction::WeakFromRaw { .. } => {
                OpEffects::READS_MEM
                    .union(OpEffects::MAY_ABORT)
                    .union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            NativeRcAction::IncStrong { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeRcAction::Drop { .. } => {
                if self.meta.tier.is_count_free() {
                    OpEffects::NONE
                } else if self.meta.drop_is_noop {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                } else {
                    OpEffects::OPAQUE_CALL
                }
            }
            NativeRcAction::DecStrong { .. } => {
                if self.meta.drop_is_noop {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::MAY_ABORT)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                } else {
                    OpEffects::OPAQUE_CALL
                }
            }
        }
    }
}

impl NativeVecOp {
    /// Conservative, context-free observable effects of this native `Vec` operation.
    ///
    /// Every [`NativeVecAction`] variant is matched exhaustively so adding a new action forces an
    /// explicit effect classification at compile time. `effects().may_unwind()` matches
    /// [`Self::may_unwind`] identically.
    #[inline]
    #[must_use]
    pub const fn effects(&self) -> OpEffects {
        match self.action {
            NativeVecAction::New => OpEffects::ALLOCATES,
            NativeVecAction::Len { .. }
            | NativeVecAction::IsEmpty { .. }
            | NativeVecAction::Capacity { .. }
            | NativeVecAction::AsPtr { .. }
            | NativeVecAction::AsMutPtr { .. }
            | NativeVecAction::AsSlice { .. }
            | NativeVecAction::AsMutSlice { .. } => OpEffects::READS_MEM,
            NativeVecAction::Pop { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeVecAction::TryReserve { .. }
            | NativeVecAction::TryReserveExact { .. }
            | NativeVecAction::ShrinkTo { .. }
            | NativeVecAction::TryShrinkTo { .. }
            | NativeVecAction::ShrinkToFit { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeVecAction::IntoBoxedSlice { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::ALLOCATES),
            NativeVecAction::FromRawParts { .. } => OpEffects::READS_MEM
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeVecAction::WithCapacity { .. } | NativeVecAction::FromElemZeroed { .. } => {
                OpEffects::ALLOCATES
                    .union(OpEffects::MAY_UNWIND)
                    .union(OpEffects::MAY_ABORT)
                    .union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            NativeVecAction::FromArray { .. } => OpEffects::READS_MEM
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::MAY_UNWIND)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeVecAction::Reserve { .. }
            | NativeVecAction::ReserveExact { .. }
            | NativeVecAction::GrowOne { .. }
            | NativeVecAction::Push { .. }
            | NativeVecAction::PushMut { .. }
            | NativeVecAction::Remove { .. }
            | NativeVecAction::SwapRemove { .. }
            | NativeVecAction::SplitOff { .. }
            | NativeVecAction::Append { .. }
            | NativeVecAction::ExtendFromSlice { .. }
            | NativeVecAction::Clone { .. }
            | NativeVecAction::FromElem { .. }
            | NativeVecAction::SliceToVec { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::MAY_UNWIND)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            NativeVecAction::Clear { .. } | NativeVecAction::Truncate { .. } => {
                if self.meta.drop_is_noop {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                } else {
                    OpEffects::OPAQUE_CALL
                }
            }
            NativeVecAction::Insert { .. } | NativeVecAction::Resize { .. } => {
                if self.meta.drop_is_noop {
                    OpEffects::READS_MEM
                        .union(OpEffects::WRITES_MEM)
                        .union(OpEffects::ALLOCATES)
                        .union(OpEffects::MAY_UNWIND)
                        .union(OpEffects::MAY_ABORT)
                        .union(OpEffects::REQUIRED_WHEN_UNUSED)
                } else {
                    OpEffects::OPAQUE_CALL
                }
            }
        }
    }
}

impl SoaVecOp {
    /// Conservative, context-free observable effects of this SoA `Vec`/slice/pointer operation.
    ///
    /// Every [`SoaVecAction`] variant is matched exhaustively so adding a new action forces an
    /// explicit effect classification at compile time. `effects().may_unwind()` matches
    /// [`Self::may_unwind`] identically.
    #[inline]
    #[must_use]
    pub const fn effects(&self) -> OpEffects {
        match self.action {
            SoaVecAction::SliceGetUnchecked { .. } => OpEffects::NONE,
            SoaVecAction::New => OpEffects::ALLOCATES,
            SoaVecAction::Capacity { .. }
            | SoaVecAction::AsPtr { .. }
            | SoaVecAction::AsMutPtr { .. }
            | SoaVecAction::AsSlice { .. }
            | SoaVecAction::AsMutSlice { .. } => OpEffects::READS_MEM,
            SoaVecAction::IntoBoxedSlice { .. } => OpEffects::READS_MEM.union(OpEffects::ALLOCATES),
            SoaVecAction::WithCapacity { .. } | SoaVecAction::FromElemZeroed { .. } => {
                OpEffects::ALLOCATES
                    .union(OpEffects::MAY_UNWIND)
                    .union(OpEffects::MAY_ABORT)
                    .union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            SoaVecAction::FromArray { .. } => OpEffects::READS_MEM
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::MAY_UNWIND)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            SoaVecAction::TryReserve { .. }
            | SoaVecAction::TryReserveExact { .. }
            | SoaVecAction::ShrinkTo { .. }
            | SoaVecAction::TryShrinkTo { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            SoaVecAction::Reserve { .. }
            | SoaVecAction::ReserveExact { .. }
            | SoaVecAction::GrowOne { .. }
            | SoaVecAction::Push { .. }
            | SoaVecAction::PushMut { .. }
            | SoaVecAction::Resize { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::MAY_UNWIND)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            SoaVecAction::SwapRemove { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::MAY_UNWIND)
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            SoaVecAction::Pop { .. }
            | SoaVecAction::Clear { .. }
            | SoaVecAction::Truncate { .. }
            | SoaVecAction::SliceReverse { .. }
            | SoaVecAction::SliceRevSwap { .. }
            | SoaVecAction::TypedSwapNonoverlapping { .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            SoaVecAction::PtrCopy {
                volatile: false, ..
            } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            SoaVecAction::PtrCopy { volatile: true, .. } => OpEffects::READS_MEM
                .union(OpEffects::WRITES_MEM)
                .union(OpEffects::HOST_VISIBLE)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
        }
    }
}

impl OpKind {
    /// Conservative, context-free observable effects of this operation kind.
    #[inline]
    #[must_use]
    pub fn effects(&self) -> OpEffects {
        match self {
            Self::Const(_) | Self::Move(_) | Self::Aggregate { .. } | Self::VtableEq { .. } => {
                OpEffects::NONE
            }
            Self::Copy(_) | Self::Repeat { .. } => OpEffects::READS_MEM.union(OpEffects::ALLOCATES),
            Self::Field { .. }
            | Self::Discriminant(_)
            | Self::CellLoad(_)
            | Self::BorrowView { .. }
            | Self::RawView { .. }
            | Self::SliceView { .. }
            | Self::Deref(_) => OpEffects::READS_MEM,
            Self::SetField { .. } | Self::SetDiscriminant { .. } => OpEffects::WRITES_MEM
                .union(OpEffects::MUTATES_OPERAND)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            Self::CellAlloc(_) => OpEffects::WRITES_MEM
                .union(OpEffects::ALLOCATES)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            Self::CellStore { .. } | Self::StoreThrough { .. } => {
                OpEffects::WRITES_MEM.union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            Self::Binary { op, .. } => binary_op_effects(*op),
            Self::Unary { op, .. } => unary_op_effects(*op),
            Self::Cast { kind, .. } => cast_kind_effects(*kind),
            Self::Call {
                callee, semantic, ..
            } => call_effects(callee, semantic),
            Self::Intrinsic { .. } | Self::Host { .. } => OpEffects::OPAQUE_CALL,
            Self::Drop { glue, .. } => drop_glue_effects(*glue),
            Self::Assert { .. } => OpEffects::MAY_UNWIND
                .union(OpEffects::MAY_ABORT)
                .union(OpEffects::REQUIRED_WHEN_UNUSED),
            Self::SpillRead(_) => OpEffects::READS_SPILL,
            Self::SpillWrite { .. } => {
                OpEffects::WRITES_SPILL.union(OpEffects::REQUIRED_WHEN_UNUSED)
            }
            Self::NativeMap(op) => op.effects(),
            Self::NativeRc(op) => op.effects(),
            Self::NativeVec(op) => op.effects(),
            Self::SoaVec(op) => op.effects(),
        }
    }
}

impl Op {
    /// Conservative, context-free observable effects of this operation.
    #[inline]
    #[must_use]
    pub fn effects(&self) -> OpEffects {
        self.kind.effects()
    }
}

impl InvokeOp {
    /// Conservative, context-free observable effects of this unwind-protected operation.
    #[inline]
    #[must_use]
    pub fn effects(&self) -> OpEffects {
        self.as_op().effects()
    }
}

#[cfg(test)]
mod tests {
    use mires_object::jir::interns::{BytesId, StrId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DirectItemRef, DropGlue,
        HostPayload, ItemId, StandardOperation, TypeId, UnaryOp,
    };

    use super::{OpEffects, Purity};
    use crate::repr::{
        CallLikeThrowingOpKind, CellId, InvokeOp, NativeMapAction, NativeMapKey, NativeMapMeta,
        NativeMapOp, NativeMapStorage, Op, OpKind, RAssertMessage, RCallee, Root, SpillSlot,
        Tier1ArrayField, ValueId,
    };

    fn dummy_item() -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            instantiation: 3,
        }
    }

    fn dummy_direct() -> DirectItemRef {
        DirectItemRef {
            item: dummy_item(),
            link_name: StrId(1),
        }
    }

    fn map_op(checks_hash_capacity: bool, action: NativeMapAction) -> NativeMapOp {
        NativeMapOp {
            meta: NativeMapMeta {
                map_ty: TypeId(1),
                key_ty: TypeId(2),
                storage: NativeMapStorage::JsSet,
                checks_hash_capacity,
            },
            action,
        }
    }

    #[test]
    fn purity_lattice_and_commutes() {
        assert!(Purity::Const < Purity::Read);
        assert!(Purity::Read < Purity::Effect);
        assert_eq!(Purity::Const.join(Purity::Const), Purity::Const);
        assert_eq!(Purity::Const.join(Purity::Read), Purity::Read);
        assert_eq!(Purity::Read.join(Purity::Const), Purity::Read);
        assert_eq!(Purity::Read.join(Purity::Effect), Purity::Effect);
        assert_eq!(Purity::Effect.join(Purity::Const), Purity::Effect);

        assert!(Purity::commutes(Purity::Const, Purity::Const));
        assert!(Purity::commutes(Purity::Const, Purity::Read));
        assert!(Purity::commutes(Purity::Read, Purity::Const));
        assert!(Purity::commutes(Purity::Const, Purity::Effect));
        assert!(Purity::commutes(Purity::Effect, Purity::Const));
        assert!(Purity::commutes(Purity::Read, Purity::Read));
        assert!(!Purity::commutes(Purity::Read, Purity::Effect));
        assert!(!Purity::commutes(Purity::Effect, Purity::Read));
        assert!(!Purity::commutes(Purity::Effect, Purity::Effect));
    }

    #[test]
    fn bitset_algebra_and_bitor() {
        let a = OpEffects::READS_MEM | OpEffects::ALLOCATES;
        let mut b = OpEffects::ALLOCATES;
        b |= OpEffects::MAY_UNWIND;
        assert_eq!(a.intersection(b), OpEffects::ALLOCATES);
        assert_eq!(a.difference(b), OpEffects::READS_MEM);
        assert!(a.contains(OpEffects::READS_MEM));
        assert!(!a.contains(OpEffects::WRITES_MEM));
        assert!(OpEffects::NONE.is_pure());
        assert!(!a.is_pure());
        assert_eq!(a.purity(), Purity::Read);
        assert_eq!(b.purity(), Purity::Effect);
        assert!(b.may_panic_or_abort());
        assert!(!b.may_mutate_memory());
    }

    #[test]
    fn all_op_kind_variants_and_invariants() {
        let v0 = ValueId(0);
        let v1 = ValueId(1);
        let c0 = CellId(0);
        let ty = TypeId(1);
        let slot = SpillSlot::from_zero_based(0);

        // Pure (`NONE`, `Purity::Const`).
        for kind in [
            OpKind::Const(ConstTree::Unit),
            OpKind::Move(v0),
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields: vec![v0],
            },
            OpKind::VtableEq {
                fat: v0,
                vtable: StrId(0),
            },
            OpKind::Drop {
                root: Root::Value(v0),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            OpKind::Call {
                callee: RCallee::Nop,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        ] {
            let fx = kind.effects();
            assert_eq!(fx, OpEffects::NONE, "expected NONE for {kind:?}");
            assert!(fx.is_pure());
            assert_eq!(fx.purity(), Purity::Const);
            assert!(!fx.may_mutate_memory());
            assert!(!fx.is_effect_barrier());
            assert!(!fx.required_when_unused());
        }

        // Read-only memory / allocation ops (`Purity::Read`, non-mutating, non-barrier).
        for kind in [
            OpKind::Copy(v0),
            OpKind::Repeat { v: v0, count: 4 },
            OpKind::Field {
                base: v0,
                variant: None,
                field: 0,
            },
            OpKind::Discriminant(v0),
            OpKind::CellLoad(c0),
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            OpKind::RawView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: true,
            },
            OpKind::SliceView { ptr: v0, len: v1 },
            OpKind::Deref(v0),
        ] {
            let fx = kind.effects();
            assert_eq!(fx.purity(), Purity::Read, "expected Read for {kind:?}");
            assert!(fx.reads_mem());
            assert!(!fx.may_mutate_memory());
            assert!(!fx.is_effect_barrier());
            assert!(!fx.may_panic_or_abort());
        }
        assert!(OpKind::Copy(v0).effects().allocates());
        assert!(OpKind::Repeat { v: v0, count: 4 }.effects().allocates());

        // Spill ops.
        let spill_r = OpKind::SpillRead(slot).effects();
        assert_eq!(spill_r, OpEffects::READS_SPILL);
        assert!(spill_r.reads_spill());
        assert_eq!(spill_r.purity(), Purity::Read);
        assert!(!spill_r.is_effect_barrier());
        let spill_w = OpKind::SpillWrite { index: slot, v: v0 }.effects();
        assert!(spill_w.writes_spill());
        assert!(spill_w.may_mutate_memory());
        assert!(spill_w.is_effect_barrier());
        assert!(spill_w.required_when_unused());
        assert!(!spill_w.needs_context_refinement());

        // Mutating non-call ops.
        for kind in [
            OpKind::SetField {
                base: v0,
                variant: None,
                field: 0,
                v: v1,
            },
            OpKind::SetDiscriminant {
                base: v0,
                variant: 1,
            },
        ] {
            let fx = kind.effects();
            assert!(fx.mutates_operand());
            assert!(fx.writes_mem());
            assert!(fx.may_mutate_memory());
            assert!(fx.is_effect_barrier());
            assert!(fx.required_when_unused());
            assert!(!fx.needs_context_refinement());
        }
        let alloc_fx = OpKind::CellAlloc(c0).effects();
        assert!(alloc_fx.writes_mem() && alloc_fx.allocates() && alloc_fx.required_when_unused());
        assert!(alloc_fx.may_mutate_memory() && !alloc_fx.needs_context_refinement());
        for kind in [
            OpKind::CellStore { cell: c0, v: v0 },
            OpKind::StoreThrough { ptr: v0, v: v1 },
        ] {
            let fx = kind.effects();
            assert!(fx.writes_mem() && fx.may_mutate_memory() && fx.required_when_unused());
            assert!(!fx.needs_context_refinement());
            assert!(!fx.may_panic_or_abort());
        }

        // Assert: non-mutating effect barrier.
        let assert_kind = OpKind::Assert {
            cond: v0,
            expected: true,
            msg: RAssertMessage::NullPointer,
            track_caller: CallerLocation::None,
        };
        let assert_fx = assert_kind.effects();
        assert_eq!(
            assert_fx,
            OpEffects::MAY_UNWIND | OpEffects::MAY_ABORT | OpEffects::REQUIRED_WHEN_UNUSED
        );
        assert!(assert_fx.may_unwind());
        assert!(assert_fx.may_abort());
        assert!(assert_fx.may_panic_or_abort());
        assert!(assert_fx.is_effect_barrier());
        assert!(assert_fx.required_when_unused());
        assert!(!assert_fx.writes_mem());
        assert!(!assert_fx.may_mutate_memory());
        assert!(!assert_fx.needs_context_refinement());
        assert_eq!(assert_fx.purity(), Purity::Effect);

        // Opaque ops (`Intrinsic`, `Host`, non-None `Drop`) and `Op`/`InvokeOp` delegation.
        let intr = OpKind::Intrinsic {
            name: StrId(0),
            types: Vec::new(),
            fallback: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
        };
        let host = OpKind::Host {
            payload: HostPayload::Extern(BytesId(0)),
            args: Vec::new(),
        };
        let drop_direct = OpKind::Drop {
            root: Root::Cell(c0),
            path: Vec::new(),
            glue: DropGlue::Direct(dummy_direct()),
        };
        let drop_dyn = OpKind::Drop {
            root: Root::Cell(c0),
            path: Vec::new(),
            glue: DropGlue::Dynamic,
        };
        for kind in [intr, host, drop_direct, drop_dyn] {
            let fx = kind.effects();
            assert_eq!(fx, OpEffects::OPAQUE_CALL);
            assert!(fx.may_mutate_memory());
            assert!(fx.is_effect_barrier());
            assert!(fx.needs_context_refinement());
            assert!(fx.host_visible());
            assert!(fx.calls_unknown());
            assert!(fx.may_unwind());
            assert!(fx.may_abort());
        }

        let op = Op::effect(OriginId(0), assert_kind);
        assert_eq!(op.effects(), assert_fx);
        let invoke = InvokeOp::call_like(
            None,
            OriginId(0),
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Nop,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
            },
        );
        assert_eq!(invoke.effects(), OpEffects::OPAQUE_CALL);
    }

    #[test]
    fn binary_unary_cast_and_call_semantic_safety() {
        let v0 = ValueId(0);
        let v1 = ValueId(1);
        let ty = TypeId(1);

        // Div/Rem and unchecked/overflow binary ops never set MAY_UNWIND or MAY_ABORT.
        for bin in [
            BinaryOp::Add,
            BinaryOp::AddUnchecked,
            BinaryOp::AddWithOverflow,
            BinaryOp::Sub,
            BinaryOp::SubUnchecked,
            BinaryOp::SubWithOverflow,
            BinaryOp::Mul,
            BinaryOp::MulUnchecked,
            BinaryOp::MulWithOverflow,
            BinaryOp::Div,
            BinaryOp::Rem,
            BinaryOp::BitXor,
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::Shl,
            BinaryOp::ShlUnchecked,
            BinaryOp::Shr,
            BinaryOp::ShrUnchecked,
            BinaryOp::Eq,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Ne,
            BinaryOp::Ge,
            BinaryOp::Gt,
            BinaryOp::Cmp,
        ] {
            let fx = OpKind::Binary {
                op: bin,
                l: v0,
                r: v1,
                ty,
            }
            .effects();
            assert_eq!(fx, OpEffects::NONE, "expected NONE for {bin:?}");
            assert!(!fx.may_panic_or_abort());
        }
        let off_fx = OpKind::Binary {
            op: BinaryOp::Offset,
            l: v0,
            r: v1,
            ty,
        }
        .effects();
        assert_eq!(off_fx, OpEffects::READS_MEM);
        assert_eq!(off_fx.purity(), Purity::Read);

        for un in [UnaryOp::Not, UnaryOp::Neg, UnaryOp::PtrMetadata] {
            assert_eq!(
                OpKind::Unary { op: un, v: v0, ty }.effects(),
                OpEffects::NONE
            );
        }

        for pure_cast in [
            CastKind::IntToInt,
            CastKind::FloatToFloat,
            CastKind::IntToFloat,
            CastKind::Subtype,
        ] {
            assert_eq!(
                OpKind::Cast {
                    kind: pure_cast,
                    v: v0,
                    from: ty,
                    to: ty,
                }
                .effects(),
                OpEffects::NONE
            );
        }
        for read_cast in [
            CastKind::FloatToInt,
            CastKind::PointerExposeProvenance,
            CastKind::PointerWithExposedProvenance,
            CastKind::PointerCoercion,
            CastKind::DynUpcast { slot: None },
            CastKind::PtrToPtr,
            CastKind::FnPtrToPtr,
            CastKind::Transmute,
        ] {
            assert_eq!(
                OpKind::Cast {
                    kind: read_cast,
                    v: v0,
                    from: ty,
                    to: ty,
                }
                .effects(),
                OpEffects::READS_MEM
            );
        }

        // `(RCallee::Nop, CallSemantic::Standard(..))` MUST remain OPAQUE_CALL (fmt_kernel safety).
        let fmt_nop = OpKind::Call {
            callee: RCallee::Nop,
            args: vec![v0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
        };
        assert_eq!(fmt_nop.effects(), OpEffects::OPAQUE_CALL);
        assert_eq!(fmt_nop.effects().purity(), Purity::Effect);
        assert!(fmt_nop.effects().may_mutate_memory());
        assert!(fmt_nop.effects().needs_context_refinement());

        for non_ord_sem in [
            CallSemantic::GlobalAllocator,
            CallSemantic::RawParts,
            CallSemantic::Host(HostPayload::Extern(BytesId(0))),
            CallSemantic::Standard(StandardOperation::VecLen),
        ] {
            let nop_call = OpKind::Call {
                callee: RCallee::Nop,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: non_ord_sem,
            };
            assert_eq!(nop_call.effects(), OpEffects::OPAQUE_CALL);
        }
        for callee in [
            RCallee::Direct {
                item: dummy_item(),
                link_name: StrId(1),
            },
            RCallee::Foreign {
                definition: dummy_item().definition,
                symbol: StrId(1),
            },
            RCallee::Indirect {
                function: v0,
                signature: ty,
            },
            RCallee::Virtual {
                slot: 3,
                receiver: ty,
            },
            RCallee::Runtime {
                member: StrId(1),
                sysroot: true,
            },
        ] {
            let ord_call = OpKind::Call {
                callee,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            };
            assert_eq!(ord_call.effects(), OpEffects::OPAQUE_CALL);
        }
    }

    #[test]
    fn all_native_map_actions() {
        let m = ValueId(0);
        let k = NativeMapKey::Direct {
            val: ValueId(1),
            is_bool: false,
        };
        let v = ValueId(2);
        let s = ValueId(3);

        // SlotIsHit is strictly pure.
        assert_eq!(
            OpKind::NativeMap(Box::new(map_op(
                true,
                NativeMapAction::SlotIsHit { slot: s }
            )))
            .effects(),
            OpEffects::NONE
        );

        // Non-panicking allocations: ALLOCATES, Purity::Read, non-mutating.
        for action in [
            NativeMapAction::New,
            NativeMapAction::WithCapacity { cap: v },
        ] {
            let fx = map_op(false, action).effects();
            assert_eq!(fx, OpEffects::ALLOCATES);
            assert_eq!(fx.purity(), Purity::Read);
            assert!(!fx.may_mutate_memory());
            assert!(!fx.is_effect_barrier());
        }

        // Panicking WithCapacity: ALLOCATES | MAY_UNWIND | MAY_ABORT | REQUIRED_WHEN_UNUSED,
        // NOT WRITES_MEM (`may_mutate_memory() == false`).
        let wc_panic = map_op(true, NativeMapAction::WithCapacity { cap: v }).effects();
        assert_eq!(
            wc_panic,
            OpEffects::ALLOCATES
                | OpEffects::MAY_UNWIND
                | OpEffects::MAY_ABORT
                | OpEffects::REQUIRED_WHEN_UNUSED
        );
        assert!(!wc_panic.may_mutate_memory());
        assert!(wc_panic.is_effect_barrier());
        assert!(wc_panic.may_panic_or_abort());
        assert_eq!(wc_panic.purity(), Purity::Effect);

        // Read-only queries: READS_MEM, Purity::Read.
        for action in [
            NativeMapAction::Len { map: m },
            NativeMapAction::IsEmpty { map: m },
            NativeMapAction::Has { map: m, key: k },
            NativeMapAction::Probe { map: m, key: k },
            NativeMapAction::SlotReadVal { map: m, slot: s },
            NativeMapAction::SlotReadRef {
                map: m,
                slot: s,
                mutable: false,
            },
            NativeMapAction::Tier1Field {
                map: m,
                field: Tier1ArrayField::Ctrl,
            },
        ] {
            let fx = map_op(true, action).effects();
            assert_eq!(fx, OpEffects::READS_MEM);
            assert_eq!(fx.purity(), Purity::Read);
            assert!(!fx.may_mutate_memory());
            assert!(!fx.is_effect_barrier());
        }

        // Mutating non-panicking actions.
        for action in [
            NativeMapAction::SlotWriteVal {
                map: m,
                slot: s,
                val: v,
            },
            NativeMapAction::Insert {
                map: m,
                key: k,
                val: v,
            },
            NativeMapAction::SetInsert { map: m, key: k },
            NativeMapAction::Remove { map: m, key: k },
            NativeMapAction::Clear { map: m },
            NativeMapAction::Reserve {
                map: m,
                additional: v,
            },
        ] {
            let fx = map_op(false, action).effects();
            assert!(fx.writes_mem());
            assert!(fx.may_mutate_memory());
            assert!(fx.is_effect_barrier());
            assert!(fx.required_when_unused());
            assert!(!fx.may_panic_or_abort());
            assert!(!fx.needs_context_refinement());
        }

        // Panicking Reserve sets both mutation and panic bits.
        let res_panic = map_op(
            true,
            NativeMapAction::Reserve {
                map: m,
                additional: v,
            },
        )
        .effects();
        assert!(res_panic.may_mutate_memory());
        assert!(res_panic.may_unwind());
        assert!(res_panic.may_abort());
        assert!(res_panic.required_when_unused());
    }

    #[test]
    fn native_rc_new_get_mut_unchecked_and_raw_effects_are_sound() {
        use crate::repr::{
            NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape, NativeRcTier,
        };

        let v0 = ValueId(0);
        let mk = |tier, pointee, drop_is_noop, action| NativeRcOp {
            meta: NativeRcMeta {
                handle_ty: Some(TypeId(10)),
                pointee_ty: TypeId(1),
                tier,
                pointee,
                drop_is_noop,
                ephemeral_weak: false,
            },
            action,
        };
        let counted_plain = NativeRcTier::Counted {
            count_observed: true,
            needs_raw_map: false,
        };
        let counted_raw = NativeRcTier::Counted {
            count_observed: true,
            needs_raw_map: true,
        };
        let intrusive_plain = NativeRcTier::Intrusive {
            count_observed: true,
            needs_raw_map: false,
        };
        let count_free = NativeRcTier::CountFree;

        // Plain Counted / CountFree `New` only allocates.
        for tier in [counted_plain, count_free] {
            let fx = mk(
                tier,
                NativeRcPointeeShape::Sized,
                true,
                NativeRcAction::New { val: v0 },
            )
            .effects();
            assert_eq!(fx, OpEffects::ALLOCATES);
            assert!(!fx.may_mutate_memory());
        }

        // Intrusive or `needs_raw_map` `New` reads/mutates memory (intrusive header or `rc_bind`).
        for tier in [counted_raw, intrusive_plain] {
            let fx = mk(
                tier,
                NativeRcPointeeShape::Sized,
                true,
                NativeRcAction::New { val: v0 },
            )
            .effects();
            assert_eq!(
                fx,
                OpEffects::READS_MEM | OpEffects::WRITES_MEM | OpEffects::ALLOCATES
            );
            assert!(fx.may_mutate_memory());
            assert_eq!(fx.purity(), Purity::Effect);
        }

        // `GetMutUnchecked` is `READS_MEM` for non-`Str` pointees, but includes `WRITES_MEM` for
        // `Str` (normalizes `c.$v` via `bstr_bytes_mut`).
        let gmu_sized = mk(
            counted_plain,
            NativeRcPointeeShape::Sized,
            true,
            NativeRcAction::GetMutUnchecked { recv: v0 },
        )
        .effects();
        assert_eq!(gmu_sized, OpEffects::READS_MEM);
        assert!(!gmu_sized.may_mutate_memory());

        let gmu_str = mk(
            counted_plain,
            NativeRcPointeeShape::Str,
            true,
            NativeRcAction::GetMutUnchecked { recv: v0 },
        )
        .effects();
        assert_eq!(gmu_str, OpEffects::READS_MEM | OpEffects::WRITES_MEM);
        assert!(gmu_str.may_mutate_memory());
        assert_eq!(gmu_str.purity(), Purity::Effect);

        // `FromRaw` / `WeakFromRaw` read memory and may abort.
        for action in [
            NativeRcAction::FromRaw { ptr: v0 },
            NativeRcAction::WeakFromRaw { ptr: v0 },
        ] {
            let fx = mk(counted_raw, NativeRcPointeeShape::Sized, true, action).effects();
            assert_eq!(
                fx,
                OpEffects::READS_MEM | OpEffects::MAY_ABORT | OpEffects::REQUIRED_WHEN_UNUSED
            );
            assert!(fx.may_abort());
            assert!(!fx.may_unwind());
        }

        // `Drop` is opaque unless `drop_is_noop` or `CountFree`.
        let drop_opaque = mk(
            counted_plain,
            NativeRcPointeeShape::Sized,
            false,
            NativeRcAction::Drop { recv: v0 },
        )
        .effects();
        assert_eq!(drop_opaque, OpEffects::OPAQUE_CALL);
        let drop_noop = mk(
            counted_plain,
            NativeRcPointeeShape::Sized,
            true,
            NativeRcAction::Drop { recv: v0 },
        )
        .effects();
        assert!(!drop_noop.calls_unknown());
        assert!(drop_noop.writes_mem());
        let drop_free = mk(
            count_free,
            NativeRcPointeeShape::Sized,
            false,
            NativeRcAction::Drop { recv: v0 },
        )
        .effects();
        assert_eq!(drop_free, OpEffects::NONE);
    }
}
