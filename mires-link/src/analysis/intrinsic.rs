//! Typed linker-side classification of `OpKind::Intrinsic` names.
//!
//! Decodes interned intrinsic strings once per [`Interns`] via [`IntrinsicTable`] (or on demand
//! via [`IntrinsicId::from_interns`]) so analysis and optimization passes match exhaustive enum
//! variants instead of repeating ad-hoc string/prefix checks.

use mires_object::index_vec::IndexVec;

use crate::jir::interns::{Interns, StrId};

/// Coarse memory and control-flow effect class of an intrinsic.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MemEffect {
    /// Pure value, arithmetic, layout, or type-query computation with no memory access.
    Pure,
    /// Non-volatile, non-barrier memory read (`read_via_copy`, `compare_bytes`, `raw_eq`,
    /// `discriminant_value`, `atomic_load*`).
    ReadsMemory,
    /// Non-volatile memory write restricted to known destination pointer argument(s)
    /// (`copy`, `copy_nonoverlapping`, `write_bytes`, `write_via_move`,
    /// `typed_swap_nonoverlapping`).
    WritesTargetArgs,
    /// Volatile, nontemporal, or atomic memory write (`volatile_store`, `volatile_copy_*`,
    /// `volatile_set_memory`, `nontemporal_store`, `atomic_store*`, `atomic_<rmw>*`,
    /// `atomic_cxchg*`, or unknown `atomic_*`).
    WritesMemory,
    /// Control-flow, divergence, optimization barrier, volatile load, memory fence, or unknown
    /// intrinsic (fail-closed).
    ControlFlowOrBarrier,
}

/// Atomic operation kind for `atomic_*` intrinsics.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AtomicOpKind {
    Load,
    Store,
    Xchg,
    Xadd,
    Xsub,
    And,
    Nand,
    Or,
    Xor,
    Max,
    Min,
    Umax,
    Umin,
    CmpXchg,
    CmpXchgWeak,
    Fence,
    SingleThreadFence,
    Other,
}

/// Read-modify-write sub-operation for [`IntrinsicId::AtomicRmw`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AtomicRmwOp {
    Xchg,
    Xadd,
    Xsub,
    And,
    Nand,
    Or,
    Xor,
    Max,
    Min,
    Umax,
    Umin,
}

/// Sub-operation for [`IntrinsicId::WrappingArith`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum WrappingArithOp {
    Add,
    Sub,
    Mul,
}

/// Sub-operation for [`IntrinsicId::UncheckedArith`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum UncheckedArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
}

/// Sub-operation for [`IntrinsicId::SaturatingArith`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SaturatingArithOp {
    Add,
    Sub,
}

/// Sub-operation for [`IntrinsicId::OverflowingArith`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OverflowingArithOp {
    Add,
    Sub,
    Mul,
}

/// Arity and operand-shape class for [`IntrinsicId::BitOp`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BitOpKind {
    /// Unary integer bit-count / bit-permutation ops (`ctlz`, `ctlz_nonzero`, `cttz`,
    /// `cttz_nonzero`, `ctpop`, `bswap`, `bitreverse`).
    Unary,
    /// Binary integer rotate ops (`rotate_left`, `rotate_right`).
    Rotate,
    /// Binary `disjoint_bitor` (defined on integers and `bool`).
    DisjointBitOr,
    /// Binary `integer_min` / `integer_max`.
    MinMax,
}

/// Arity and totality class for [`IntrinsicId::FloatOp`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum FloatOpKind {
    /// Total 1-arg IEEE-754 float ops safe for DCE (`fabs*`, `sqrt*`, `floor*`, `ceil*`,
    /// `trunc*`, `round*`, `round_ties_even_*`).
    TotalUnary,
    /// Total 2-arg IEEE-754 float ops safe for DCE (`copysign*`, `minimum*`, `maximum*`).
    TotalBinary,
    /// Total 3-arg IEEE-754 float ops safe for DCE (`fma*`, `fmuladd*`).
    TotalTernary,
    /// Transcendental, algebraic/fast-math, or partial float ops (`sin*`, `cos*`, `exp*`, `log*`,
    /// `pow*`, `minimum_number_nsz_*`, `maximum_number_nsz_*`, `f*_fast`, `f*_algebraic`,
    /// `float_to_int_unchecked`).
    Other,
}

/// Canonical linker-side identity of a Rust compiler intrinsic.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum IntrinsicId {
    PtrOffsetFrom,
    PtrOffsetFromUnsigned,
    SubPtr,
    Transmute,
    TransmuteUnchecked,
    PtrGuaranteedCmp,
    PtrMetadata,
    PtrMask,
    AggregateRawPtr,
    SliceGetUnchecked,
    ReadViaCopy,
    Copy,
    CopyNonOverlapping,
    WriteBytes,
    WriteViaMove,
    TypedSwapNonOverlapping,
    VolatileLoad,
    VolatileStore,
    /// `volatile_copy_memory`, `volatile_copy_nonoverlapping_memory`, `volatile_set_memory`, or
    /// any unrecognized `volatile_*` / `unaligned_volatile_*` intrinsic (fail-closed).
    VolatileMemOp,
    NontemporalStore,
    AtomicLoad,
    AtomicStore,
    AtomicRmw(AtomicRmwOp),
    AtomicCmpXchg {
        weak: bool,
    },
    AtomicFence,
    AtomicSingleThreadFence,
    /// Any unrecognized `atomic_*` intrinsic (fail-closed).
    AtomicOther,
    CallerLocation,
    ColdPath,
    Prefetch,
    RustcPeek,
    Breakpoint,
    AssertInhabited,
    AssertZeroValid,
    AssertMemUninitializedValid,
    Assume,
    Likely,
    Unlikely,
    BlackBox,
    Forget,
    SelectUnpredictable,
    IsValStaticallyKnown,
    UbChecks,
    ContractChecks,
    OverflowChecks,
    CatchUnwind,
    ConstEvalSelect,
    Abort,
    Unreachable,
    SizeOf,
    AlignOf,
    PrefAlignOf,
    SizeOfVal,
    AlignOfVal,
    MinAlignOfVal,
    VtableSize,
    VtableAlign,
    NeedsDrop,
    TypeId,
    TypeIdEq,
    TypeName,
    ArithOffset,
    Offset,
    ExactDiv,
    ThreeWayCompare,
    CarryingMulAdd,
    UncheckedArith(UncheckedArithOp),
    WrappingArith(WrappingArithOp),
    SaturatingArith(SaturatingArithOp),
    OverflowingArith(OverflowingArithOp),
    BitOp(BitOpKind),
    FloatOp(FloatOpKind),
    CompareBytes,
    RawEq,
    DiscriminantValue,
    VariantCount,
    Unknown,
}

impl IntrinsicId {
    /// Classifies an intrinsic symbol name into its canonical [`IntrinsicId`].
    pub fn from_name(name: &str) -> Self {
        if let Some(rest) = name.strip_prefix("atomic_") {
            return classify_atomic(rest);
        }
        if name.starts_with("volatile_") || name.starts_with("unaligned_volatile_") {
            return match name {
                "volatile_load" | "unaligned_volatile_load" => Self::VolatileLoad,
                "volatile_store" | "unaligned_volatile_store" => Self::VolatileStore,
                _ => Self::VolatileMemOp,
            };
        }
        match name {
            "ptr_offset_from" => Self::PtrOffsetFrom,
            "ptr_offset_from_unsigned" => Self::PtrOffsetFromUnsigned,
            "sub_ptr" => Self::SubPtr,
            "transmute" => Self::Transmute,
            "transmute_unchecked" => Self::TransmuteUnchecked,
            "ptr_guaranteed_cmp" => Self::PtrGuaranteedCmp,
            "ptr_metadata" => Self::PtrMetadata,
            "ptr_mask" => Self::PtrMask,
            "aggregate_raw_ptr" => Self::AggregateRawPtr,
            "slice_get_unchecked" => Self::SliceGetUnchecked,
            "read_via_copy" => Self::ReadViaCopy,
            "copy" => Self::Copy,
            "copy_nonoverlapping" => Self::CopyNonOverlapping,
            "write_bytes" => Self::WriteBytes,
            "write_via_move" => Self::WriteViaMove,
            "typed_swap_nonoverlapping" => Self::TypedSwapNonOverlapping,
            "nontemporal_store" => Self::NontemporalStore,
            "caller_location" => Self::CallerLocation,
            "cold_path" => Self::ColdPath,
            "prefetch_read_data"
            | "prefetch_write_data"
            | "prefetch_read_instruction"
            | "prefetch_write_instruction" => Self::Prefetch,
            "rustc_peek" => Self::RustcPeek,
            "breakpoint" => Self::Breakpoint,
            "assert_inhabited" => Self::AssertInhabited,
            "assert_zero_valid" => Self::AssertZeroValid,
            "assert_mem_uninitialized_valid" => Self::AssertMemUninitializedValid,
            "assume" => Self::Assume,
            "likely" => Self::Likely,
            "unlikely" => Self::Unlikely,
            "black_box" => Self::BlackBox,
            "forget" => Self::Forget,
            "select_unpredictable" => Self::SelectUnpredictable,
            "is_val_statically_known" => Self::IsValStaticallyKnown,
            "ub_checks" => Self::UbChecks,
            "contract_checks" => Self::ContractChecks,
            "overflow_checks" | "overflow_checks_on" => Self::OverflowChecks,
            "catch_unwind" => Self::CatchUnwind,
            "const_eval_select" => Self::ConstEvalSelect,
            "abort" | "abort_immediate" => Self::Abort,
            "unreachable" => Self::Unreachable,
            "size_of" => Self::SizeOf,
            "align_of" | "min_align_of" => Self::AlignOf,
            "pref_align_of" => Self::PrefAlignOf,
            "size_of_val" => Self::SizeOfVal,
            "align_of_val" => Self::AlignOfVal,
            "min_align_of_val" => Self::MinAlignOfVal,
            "vtable_size" => Self::VtableSize,
            "vtable_align" => Self::VtableAlign,
            "needs_drop" => Self::NeedsDrop,
            "type_id" => Self::TypeId,
            "type_id_eq" => Self::TypeIdEq,
            "type_name" => Self::TypeName,
            "arith_offset" => Self::ArithOffset,
            "offset" => Self::Offset,
            "exact_div" => Self::ExactDiv,
            "three_way_compare" => Self::ThreeWayCompare,
            "carrying_mul_add" => Self::CarryingMulAdd,
            "unchecked_add" => Self::UncheckedArith(UncheckedArithOp::Add),
            "unchecked_sub" => Self::UncheckedArith(UncheckedArithOp::Sub),
            "unchecked_mul" => Self::UncheckedArith(UncheckedArithOp::Mul),
            "unchecked_div" => Self::UncheckedArith(UncheckedArithOp::Div),
            "unchecked_rem" => Self::UncheckedArith(UncheckedArithOp::Rem),
            "unchecked_shl" => Self::UncheckedArith(UncheckedArithOp::Shl),
            "unchecked_shr" => Self::UncheckedArith(UncheckedArithOp::Shr),
            "wrapping_add" => Self::WrappingArith(WrappingArithOp::Add),
            "wrapping_sub" => Self::WrappingArith(WrappingArithOp::Sub),
            "wrapping_mul" => Self::WrappingArith(WrappingArithOp::Mul),
            "saturating_add" => Self::SaturatingArith(SaturatingArithOp::Add),
            "saturating_sub" => Self::SaturatingArith(SaturatingArithOp::Sub),
            "add_with_overflow" => Self::OverflowingArith(OverflowingArithOp::Add),
            "sub_with_overflow" => Self::OverflowingArith(OverflowingArithOp::Sub),
            "mul_with_overflow" => Self::OverflowingArith(OverflowingArithOp::Mul),
            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop" | "bswap"
            | "bitreverse" => Self::BitOp(BitOpKind::Unary),
            "rotate_left" | "rotate_right" => Self::BitOp(BitOpKind::Rotate),
            "disjoint_bitor" => Self::BitOp(BitOpKind::DisjointBitOr),
            "integer_min" | "integer_max" => Self::BitOp(BitOpKind::MinMax),
            "fabsf32"
            | "fabsf64"
            | "sqrtf32"
            | "sqrtf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64" => Self::FloatOp(FloatOpKind::TotalUnary),
            "copysignf32" | "copysignf64" | "minimumf32" | "minimumf64" | "maximumf32"
            | "maximumf64" => Self::FloatOp(FloatOpKind::TotalBinary),
            "fmaf32" | "fmaf64" | "fmuladdf32" | "fmuladdf64" => {
                Self::FloatOp(FloatOpKind::TotalTernary)
            }
            "float_to_int_unchecked"
            | "sinf32"
            | "sinf64"
            | "cosf32"
            | "cosf64"
            | "expf32"
            | "expf64"
            | "exp2f32"
            | "exp2f64"
            | "logf32"
            | "logf64"
            | "log2f32"
            | "log2f64"
            | "log10f32"
            | "log10f64"
            | "powf32"
            | "powf64"
            | "powif32"
            | "powif64"
            | "minimum_number_nsz_f32"
            | "minimum_number_nsz_f64"
            | "maximum_number_nsz_f32"
            | "maximum_number_nsz_f64"
            | "fadd_fast"
            | "fadd_algebraic"
            | "fsub_fast"
            | "fsub_algebraic"
            | "fmul_fast"
            | "fmul_algebraic"
            | "fdiv_fast"
            | "fdiv_algebraic"
            | "frem_fast"
            | "frem_algebraic" => Self::FloatOp(FloatOpKind::Other),
            "compare_bytes" => Self::CompareBytes,
            "raw_eq" => Self::RawEq,
            "discriminant_value" => Self::DiscriminantValue,
            "variant_count" => Self::VariantCount,
            _ => Self::Unknown,
        }
    }

    /// Resolves `id` in `interns` and classifies it, returning `None` if `id` is out of bounds.
    #[inline]
    pub fn try_from_interns(interns: &Interns, id: StrId) -> Option<Self> {
        interns.str(id).map(Self::from_name)
    }

    /// Resolves `id` in `interns` and classifies it, defaulting to [`Self::Unknown`] if out of bounds.
    #[inline]
    pub fn from_interns(interns: &Interns, id: StrId) -> Self {
        Self::try_from_interns(interns, id).unwrap_or(Self::Unknown)
    }

    /// Exhaustive memory and control-flow effect classification.
    pub const fn mem_effect(self) -> MemEffect {
        match self {
            Self::PtrOffsetFrom
            | Self::PtrOffsetFromUnsigned
            | Self::SubPtr
            | Self::Transmute
            | Self::TransmuteUnchecked
            | Self::PtrGuaranteedCmp
            | Self::PtrMetadata
            | Self::PtrMask
            | Self::AggregateRawPtr
            | Self::SliceGetUnchecked
            | Self::CallerLocation
            | Self::ColdPath
            | Self::Prefetch
            | Self::RustcPeek
            | Self::Likely
            | Self::Unlikely
            | Self::Forget
            | Self::SelectUnpredictable
            | Self::IsValStaticallyKnown
            | Self::UbChecks
            | Self::ContractChecks
            | Self::OverflowChecks
            | Self::SizeOf
            | Self::AlignOf
            | Self::PrefAlignOf
            | Self::SizeOfVal
            | Self::AlignOfVal
            | Self::MinAlignOfVal
            | Self::VtableSize
            | Self::VtableAlign
            | Self::NeedsDrop
            | Self::TypeId
            | Self::TypeIdEq
            | Self::TypeName
            | Self::ArithOffset
            | Self::Offset
            | Self::ExactDiv
            | Self::ThreeWayCompare
            | Self::CarryingMulAdd
            | Self::UncheckedArith(_)
            | Self::WrappingArith(_)
            | Self::SaturatingArith(_)
            | Self::OverflowingArith(_)
            | Self::BitOp(_)
            | Self::FloatOp(_)
            | Self::VariantCount => MemEffect::Pure,
            Self::ReadViaCopy
            | Self::CompareBytes
            | Self::RawEq
            | Self::DiscriminantValue
            | Self::AtomicLoad => MemEffect::ReadsMemory,
            Self::Copy
            | Self::CopyNonOverlapping
            | Self::WriteBytes
            | Self::WriteViaMove
            | Self::TypedSwapNonOverlapping => MemEffect::WritesTargetArgs,
            Self::VolatileStore
            | Self::VolatileMemOp
            | Self::NontemporalStore
            | Self::AtomicStore
            | Self::AtomicRmw(_)
            | Self::AtomicCmpXchg { .. }
            | Self::AtomicOther => MemEffect::WritesMemory,
            Self::VolatileLoad
            | Self::AtomicFence
            | Self::AtomicSingleThreadFence
            | Self::Assume
            | Self::BlackBox
            | Self::Breakpoint
            | Self::AssertInhabited
            | Self::AssertZeroValid
            | Self::AssertMemUninitializedValid
            | Self::CatchUnwind
            | Self::ConstEvalSelect
            | Self::Abort
            | Self::Unreachable
            | Self::Unknown => MemEffect::ControlFlowOrBarrier,
        }
    }

    /// Returns the [`AtomicOpKind`] when this is an `atomic_*` intrinsic, or `None` otherwise.
    pub const fn atomic_op(self) -> Option<AtomicOpKind> {
        match self {
            Self::AtomicLoad => Some(AtomicOpKind::Load),
            Self::AtomicStore => Some(AtomicOpKind::Store),
            Self::AtomicRmw(op) => Some(match op {
                AtomicRmwOp::Xchg => AtomicOpKind::Xchg,
                AtomicRmwOp::Xadd => AtomicOpKind::Xadd,
                AtomicRmwOp::Xsub => AtomicOpKind::Xsub,
                AtomicRmwOp::And => AtomicOpKind::And,
                AtomicRmwOp::Nand => AtomicOpKind::Nand,
                AtomicRmwOp::Or => AtomicOpKind::Or,
                AtomicRmwOp::Xor => AtomicOpKind::Xor,
                AtomicRmwOp::Max => AtomicOpKind::Max,
                AtomicRmwOp::Min => AtomicOpKind::Min,
                AtomicRmwOp::Umax => AtomicOpKind::Umax,
                AtomicRmwOp::Umin => AtomicOpKind::Umin,
            }),
            Self::AtomicCmpXchg { weak: false } => Some(AtomicOpKind::CmpXchg),
            Self::AtomicCmpXchg { weak: true } => Some(AtomicOpKind::CmpXchgWeak),
            Self::AtomicFence => Some(AtomicOpKind::Fence),
            Self::AtomicSingleThreadFence => Some(AtomicOpKind::SingleThreadFence),
            Self::AtomicOther => Some(AtomicOpKind::Other),
            Self::PtrOffsetFrom
            | Self::PtrOffsetFromUnsigned
            | Self::SubPtr
            | Self::Transmute
            | Self::TransmuteUnchecked
            | Self::PtrGuaranteedCmp
            | Self::PtrMetadata
            | Self::PtrMask
            | Self::AggregateRawPtr
            | Self::SliceGetUnchecked
            | Self::ReadViaCopy
            | Self::Copy
            | Self::CopyNonOverlapping
            | Self::WriteBytes
            | Self::WriteViaMove
            | Self::TypedSwapNonOverlapping
            | Self::VolatileLoad
            | Self::VolatileStore
            | Self::VolatileMemOp
            | Self::NontemporalStore
            | Self::CallerLocation
            | Self::ColdPath
            | Self::Prefetch
            | Self::RustcPeek
            | Self::Breakpoint
            | Self::AssertInhabited
            | Self::AssertZeroValid
            | Self::AssertMemUninitializedValid
            | Self::Assume
            | Self::Likely
            | Self::Unlikely
            | Self::BlackBox
            | Self::Forget
            | Self::SelectUnpredictable
            | Self::IsValStaticallyKnown
            | Self::UbChecks
            | Self::ContractChecks
            | Self::OverflowChecks
            | Self::CatchUnwind
            | Self::ConstEvalSelect
            | Self::Abort
            | Self::Unreachable
            | Self::SizeOf
            | Self::AlignOf
            | Self::PrefAlignOf
            | Self::SizeOfVal
            | Self::AlignOfVal
            | Self::MinAlignOfVal
            | Self::VtableSize
            | Self::VtableAlign
            | Self::NeedsDrop
            | Self::TypeId
            | Self::TypeIdEq
            | Self::TypeName
            | Self::ArithOffset
            | Self::Offset
            | Self::ExactDiv
            | Self::ThreeWayCompare
            | Self::CarryingMulAdd
            | Self::UncheckedArith(_)
            | Self::WrappingArith(_)
            | Self::SaturatingArith(_)
            | Self::OverflowingArith(_)
            | Self::BitOp(_)
            | Self::FloatOp(_)
            | Self::CompareBytes
            | Self::RawEq
            | Self::DiscriminantValue
            | Self::VariantCount
            | Self::Unknown => None,
        }
    }

    /// Whether this intrinsic always terminates without trapping, aborting, unwinding, or invoking
    /// arbitrary user code (fails closed on division/remainder, `assume`, `black_box`, `abort`,
    /// `unreachable`, `catch_unwind`, `const_eval_select`, `FloatOp::Other`, and `Unknown`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "total-intrinsic predicate for SSA analyses and DCE"
        )
    )]
    pub const fn is_total(self) -> bool {
        match self {
            Self::PtrOffsetFrom
            | Self::PtrOffsetFromUnsigned
            | Self::SubPtr
            | Self::Transmute
            | Self::TransmuteUnchecked
            | Self::PtrGuaranteedCmp
            | Self::PtrMetadata
            | Self::PtrMask
            | Self::AggregateRawPtr
            | Self::SliceGetUnchecked
            | Self::ReadViaCopy
            | Self::Copy
            | Self::CopyNonOverlapping
            | Self::WriteBytes
            | Self::WriteViaMove
            | Self::TypedSwapNonOverlapping
            | Self::VolatileLoad
            | Self::VolatileStore
            | Self::VolatileMemOp
            | Self::NontemporalStore
            | Self::AtomicLoad
            | Self::AtomicStore
            | Self::AtomicRmw(_)
            | Self::AtomicCmpXchg { .. }
            | Self::AtomicFence
            | Self::AtomicSingleThreadFence
            | Self::CallerLocation
            | Self::ColdPath
            | Self::Prefetch
            | Self::RustcPeek
            | Self::Likely
            | Self::Unlikely
            | Self::Forget
            | Self::SelectUnpredictable
            | Self::IsValStaticallyKnown
            | Self::UbChecks
            | Self::ContractChecks
            | Self::OverflowChecks
            | Self::SizeOf
            | Self::AlignOf
            | Self::PrefAlignOf
            | Self::SizeOfVal
            | Self::AlignOfVal
            | Self::MinAlignOfVal
            | Self::VtableSize
            | Self::VtableAlign
            | Self::NeedsDrop
            | Self::TypeId
            | Self::TypeIdEq
            | Self::TypeName
            | Self::ArithOffset
            | Self::Offset
            | Self::ThreeWayCompare
            | Self::CarryingMulAdd
            | Self::WrappingArith(_)
            | Self::SaturatingArith(_)
            | Self::OverflowingArith(_)
            | Self::BitOp(_)
            | Self::FloatOp(
                FloatOpKind::TotalUnary | FloatOpKind::TotalBinary | FloatOpKind::TotalTernary,
            )
            | Self::CompareBytes
            | Self::RawEq
            | Self::DiscriminantValue
            | Self::VariantCount => true,
            Self::UncheckedArith(op) => {
                !matches!(op, UncheckedArithOp::Div | UncheckedArithOp::Rem)
            }
            Self::ExactDiv
            | Self::FloatOp(FloatOpKind::Other)
            | Self::AtomicOther
            | Self::Assume
            | Self::BlackBox
            | Self::Breakpoint
            | Self::AssertInhabited
            | Self::AssertZeroValid
            | Self::AssertMemUninitializedValid
            | Self::CatchUnwind
            | Self::ConstEvalSelect
            | Self::Abort
            | Self::Unreachable
            | Self::Unknown => false,
        }
    }

    /// Whether this intrinsic never writes memory and is neither a volatile op nor a barrier/call.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read-only effect query for SSA analyses")
    )]
    #[inline]
    pub const fn is_pure_read_only(self) -> bool {
        matches!(self.mem_effect(), MemEffect::Pure | MemEffect::ReadsMemory)
    }

    /// Whether this is any `atomic_*` intrinsic (including unrecognized `atomic_*` names).
    #[inline]
    pub const fn is_atomic(self) -> bool {
        self.atomic_op().is_some()
    }

    /// Whether this is any `volatile_*` or `unaligned_volatile_*` intrinsic.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "volatile predicate exercised by intrinsic tests and upcoming analysis migrations"
        )
    )]
    #[inline]
    pub const fn is_volatile(self) -> bool {
        matches!(
            self,
            Self::VolatileLoad | Self::VolatileStore | Self::VolatileMemOp
        )
    }

    /// Whether this intrinsic performs an atomic, volatile, or nontemporal memory write
    /// (fails closed on unrecognized `atomic_*` / `volatile_*` intrinsics).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "memory-write effect predicate exercised by intrinsic classifier tests"
        )
    )]
    #[inline]
    pub const fn is_atomic_or_volatile_write(self) -> bool {
        matches!(self.mem_effect(), MemEffect::WritesMemory)
    }

    /// Whether this intrinsic computes a pointer difference (`ptr_offset_from`,
    /// `ptr_offset_from_unsigned`, or `sub_ptr`).
    #[inline]
    pub const fn is_ptr_offset_from(self) -> bool {
        matches!(
            self,
            Self::PtrOffsetFrom | Self::PtrOffsetFromUnsigned | Self::SubPtr
        )
    }

    /// Whether this intrinsic advances a pointer (`offset` or `arith_offset`).
    #[inline]
    pub const fn is_ptr_offset(self) -> bool {
        matches!(self, Self::Offset | Self::ArithOffset)
    }

    /// Whether this intrinsic writes only through explicit destination pointer arguments
    /// (`copy`, `copy_nonoverlapping`, `write_bytes`, `write_via_move`,
    /// `typed_swap_nonoverlapping`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "destination-write query for SSA alias/purity analyses"
        )
    )]
    #[inline]
    pub const fn is_mem_write_to_dest(self) -> bool {
        matches!(self.mem_effect(), MemEffect::WritesTargetArgs)
    }

    /// Whether this intrinsic is `transmute` or `transmute_unchecked`.
    #[inline]
    pub const fn is_transmute(self) -> bool {
        matches!(self, Self::Transmute | Self::TransmuteUnchecked)
    }
}

fn classify_atomic(rest: &str) -> IntrinsicId {
    let head = rest.split('_').next().unwrap_or("");
    match head {
        "load" => IntrinsicId::AtomicLoad,
        "store" => IntrinsicId::AtomicStore,
        "xchg" => IntrinsicId::AtomicRmw(AtomicRmwOp::Xchg),
        "xadd" => IntrinsicId::AtomicRmw(AtomicRmwOp::Xadd),
        "xsub" => IntrinsicId::AtomicRmw(AtomicRmwOp::Xsub),
        "and" => IntrinsicId::AtomicRmw(AtomicRmwOp::And),
        "nand" => IntrinsicId::AtomicRmw(AtomicRmwOp::Nand),
        "or" => IntrinsicId::AtomicRmw(AtomicRmwOp::Or),
        "xor" => IntrinsicId::AtomicRmw(AtomicRmwOp::Xor),
        "max" => IntrinsicId::AtomicRmw(AtomicRmwOp::Max),
        "min" => IntrinsicId::AtomicRmw(AtomicRmwOp::Min),
        "umax" => IntrinsicId::AtomicRmw(AtomicRmwOp::Umax),
        "umin" => IntrinsicId::AtomicRmw(AtomicRmwOp::Umin),
        "cxchg" => IntrinsicId::AtomicCmpXchg { weak: false },
        "cxchgweak" => IntrinsicId::AtomicCmpXchg { weak: true },
        "fence" => IntrinsicId::AtomicFence,
        "singlethreadfence" => IntrinsicId::AtomicSingleThreadFence,
        _ => IntrinsicId::AtomicOther,
    }
}

/// Dense `StrId -> IntrinsicId` lookup table decoded once per [`Interns`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IntrinsicTable(IndexVec<StrId, IntrinsicId>);

impl IntrinsicTable {
    /// Decodes every interned string in `interns` into its [`IntrinsicId`] once.
    pub fn from_interns(interns: &Interns) -> Self {
        let mut table = IndexVec::with_capacity(interns.strings.len());
        for s in interns.strings.iter() {
            table.push(IntrinsicId::from_name(s));
        }
        Self(table)
    }

    /// Returns the pre-decoded [`IntrinsicId`] for `id`, or `None` if `id` is out of bounds.
    #[inline]
    pub fn try_get(&self, id: StrId) -> Option<IntrinsicId> {
        self.0.get(id).copied()
    }

    /// Returns the pre-decoded [`IntrinsicId`] for `id`, or [`IntrinsicId::Unknown`] if out of bounds.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "defaulting table lookup paired with try_get and exercised by unit tests"
        )
    )]
    #[inline]
    pub fn get(&self, id: StrId) -> IntrinsicId {
        self.try_get(id).unwrap_or(IntrinsicId::Unknown)
    }

    /// Number of interned string entries covered by this table.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard table length accessor")
    )]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether this table has no entries.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "standard table emptiness accessor paired with len()"
        )
    )]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_atomic_rmw_and_orderings() {
        for (name, expected_rmw) in [
            ("atomic_nand", AtomicRmwOp::Nand),
            ("atomic_nand_seqcst", AtomicRmwOp::Nand),
            ("atomic_nand_release", AtomicRmwOp::Nand),
            ("atomic_umax", AtomicRmwOp::Umax),
            ("atomic_umax_relaxed", AtomicRmwOp::Umax),
            ("atomic_umax_seqcst", AtomicRmwOp::Umax),
            ("atomic_umin", AtomicRmwOp::Umin),
            ("atomic_umin_acqrel", AtomicRmwOp::Umin),
            ("atomic_umin_seqcst", AtomicRmwOp::Umin),
            ("atomic_xadd_seqcst", AtomicRmwOp::Xadd),
            ("atomic_xsub_relaxed", AtomicRmwOp::Xsub),
            ("atomic_xchg_acqrel", AtomicRmwOp::Xchg),
            ("atomic_and_acquire", AtomicRmwOp::And),
            ("atomic_or_acqrel", AtomicRmwOp::Or),
            ("atomic_xor_relaxed", AtomicRmwOp::Xor),
            ("atomic_max_seqcst", AtomicRmwOp::Max),
            ("atomic_min_seqcst", AtomicRmwOp::Min),
        ] {
            let id = IntrinsicId::from_name(name);
            assert_eq!(id, IntrinsicId::AtomicRmw(expected_rmw), "{name}");
            assert_eq!(id.mem_effect(), MemEffect::WritesMemory, "{name}");
            assert!(id.is_atomic(), "{name}");
            assert!(id.is_atomic_or_volatile_write(), "{name}");
            assert!(!id.is_pure_read_only(), "{name}");
            assert!(id.is_total(), "{name}");
        }

        assert_eq!(
            IntrinsicId::from_name("atomic_load"),
            IntrinsicId::AtomicLoad
        );
        assert_eq!(
            IntrinsicId::from_name("atomic_load_relaxed"),
            IntrinsicId::AtomicLoad
        );
        assert_eq!(IntrinsicId::AtomicLoad.mem_effect(), MemEffect::ReadsMemory);
        assert!(!IntrinsicId::AtomicLoad.is_atomic_or_volatile_write());
        assert!(IntrinsicId::AtomicLoad.is_pure_read_only());

        assert_eq!(
            IntrinsicId::from_name("atomic_store_release"),
            IntrinsicId::AtomicStore
        );
        assert!(IntrinsicId::AtomicStore.is_atomic_or_volatile_write());

        assert_eq!(
            IntrinsicId::from_name("atomic_cxchg_seqcst_acquire"),
            IntrinsicId::AtomicCmpXchg { weak: false }
        );
        assert_eq!(
            IntrinsicId::from_name("atomic_cxchgweak_acqrel_relaxed"),
            IntrinsicId::AtomicCmpXchg { weak: true }
        );
        assert!(IntrinsicId::AtomicCmpXchg { weak: false }.is_atomic_or_volatile_write());

        assert_eq!(
            IntrinsicId::from_name("atomic_fence_seqcst"),
            IntrinsicId::AtomicFence
        );
        assert_eq!(
            IntrinsicId::AtomicFence.mem_effect(),
            MemEffect::ControlFlowOrBarrier
        );
        assert!(!IntrinsicId::AtomicFence.is_atomic_or_volatile_write());

        assert_eq!(
            IntrinsicId::from_name("atomic_singlethreadfence_acquire"),
            IntrinsicId::AtomicSingleThreadFence
        );
        assert_eq!(
            IntrinsicId::from_name("atomic_future_op_seqcst"),
            IntrinsicId::AtomicOther
        );
        assert!(IntrinsicId::AtomicOther.is_atomic());
        assert!(IntrinsicId::AtomicOther.is_atomic_or_volatile_write());
        assert!(!IntrinsicId::AtomicOther.is_total());
    }

    #[test]
    fn classifies_pointer_volatile_nontemporal_and_mem_writes() {
        for (name, expected) in [
            ("ptr_offset_from", IntrinsicId::PtrOffsetFrom),
            (
                "ptr_offset_from_unsigned",
                IntrinsicId::PtrOffsetFromUnsigned,
            ),
            ("sub_ptr", IntrinsicId::SubPtr),
        ] {
            let id = IntrinsicId::from_name(name);
            assert_eq!(id, expected);
            assert!(id.is_ptr_offset_from());
            assert_eq!(id.mem_effect(), MemEffect::Pure);
            assert!(id.is_pure_read_only());
        }

        assert_eq!(
            IntrinsicId::from_name("volatile_load"),
            IntrinsicId::VolatileLoad
        );
        assert_eq!(
            IntrinsicId::from_name("unaligned_volatile_load"),
            IntrinsicId::VolatileLoad
        );
        assert!(IntrinsicId::VolatileLoad.is_volatile());
        assert!(!IntrinsicId::VolatileLoad.is_atomic_or_volatile_write());
        assert_eq!(
            IntrinsicId::VolatileLoad.mem_effect(),
            MemEffect::ControlFlowOrBarrier
        );

        for name in [
            "volatile_store",
            "unaligned_volatile_store",
            "volatile_copy_memory",
            "volatile_copy_nonoverlapping_memory",
            "volatile_set_memory",
            "volatile_future_unknown",
            "unaligned_volatile_future",
            "nontemporal_store",
        ] {
            let id = IntrinsicId::from_name(name);
            assert!(id.is_atomic_or_volatile_write(), "{name}");
            assert_eq!(id.mem_effect(), MemEffect::WritesMemory, "{name}");
            assert!(!id.is_pure_read_only(), "{name}");
        }

        for (name, expected) in [
            ("copy", IntrinsicId::Copy),
            ("copy_nonoverlapping", IntrinsicId::CopyNonOverlapping),
            ("write_bytes", IntrinsicId::WriteBytes),
            ("write_via_move", IntrinsicId::WriteViaMove),
            (
                "typed_swap_nonoverlapping",
                IntrinsicId::TypedSwapNonOverlapping,
            ),
        ] {
            let id = IntrinsicId::from_name(name);
            assert_eq!(id, expected);
            assert!(id.is_mem_write_to_dest());
            assert_eq!(id.mem_effect(), MemEffect::WritesTargetArgs);
            assert!(!id.is_atomic_or_volatile_write());
        }
    }

    #[test]
    fn classifies_unknown_partial_and_intrinsic_table() {
        assert_eq!(
            IntrinsicId::from_name("not_a_real_intrinsic"),
            IntrinsicId::Unknown
        );
        assert_eq!(
            IntrinsicId::Unknown.mem_effect(),
            MemEffect::ControlFlowOrBarrier
        );
        assert!(!IntrinsicId::Unknown.is_total());
        assert!(!IntrinsicId::Unknown.is_pure_read_only());

        assert!(!IntrinsicId::from_name("exact_div").is_total());
        assert!(!IntrinsicId::from_name("unchecked_div").is_total());
        assert!(!IntrinsicId::from_name("unchecked_rem").is_total());
        assert!(IntrinsicId::from_name("unchecked_add").is_total());
        assert!(!IntrinsicId::from_name("assume").is_total());
        assert!(!IntrinsicId::from_name("black_box").is_total());
        assert!(!IntrinsicId::from_name("abort").is_total());
        assert!(!IntrinsicId::from_name("unreachable").is_total());
        assert!(!IntrinsicId::from_name("catch_unwind").is_total());
        assert!(!IntrinsicId::from_name("const_eval_select").is_total());

        let mut interns = Interns::new();
        assert!(IntrinsicTable::from_interns(&interns).is_empty());

        let s_copy = interns.intern_str("copy_nonoverlapping");
        let s_nand = interns.intern_str("atomic_nand_seqcst");
        let s_write = interns.intern_str("write_bytes");
        let s_unknown = interns.intern_str("ordinary_fn_symbol");

        let table = IntrinsicTable::from_interns(&interns);
        assert_eq!(table.len(), 4);
        assert!(!table.is_empty());
        assert_eq!(table.get(s_copy), IntrinsicId::CopyNonOverlapping);
        assert_eq!(table.get(s_nand), IntrinsicId::AtomicRmw(AtomicRmwOp::Nand));
        assert_eq!(table.get(s_write), IntrinsicId::WriteBytes);
        assert_eq!(table.get(s_unknown), IntrinsicId::Unknown);
        assert_eq!(table.try_get(s_unknown), Some(IntrinsicId::Unknown));
        assert_eq!(table.get(StrId(999)), IntrinsicId::Unknown);
        assert_eq!(table.try_get(StrId(999)), None);
    }

    #[test]
    fn classifies_hints_layout_validity_and_widening_intrinsics() {
        for (name, expected) in [
            ("cold_path", IntrinsicId::ColdPath),
            ("prefetch_read_data", IntrinsicId::Prefetch),
            ("prefetch_write_data", IntrinsicId::Prefetch),
            ("prefetch_read_instruction", IntrinsicId::Prefetch),
            ("prefetch_write_instruction", IntrinsicId::Prefetch),
            ("rustc_peek", IntrinsicId::RustcPeek),
            ("pref_align_of", IntrinsicId::PrefAlignOf),
            ("vtable_size", IntrinsicId::VtableSize),
            ("vtable_align", IntrinsicId::VtableAlign),
            ("three_way_compare", IntrinsicId::ThreeWayCompare),
            ("carrying_mul_add", IntrinsicId::CarryingMulAdd),
        ] {
            let id = IntrinsicId::from_name(name);
            assert_eq!(id, expected, "{name}");
            assert_eq!(id.mem_effect(), MemEffect::Pure, "{name}");
            assert!(id.is_total(), "{name}");
            assert!(id.is_pure_read_only(), "{name}");
        }

        for (name, expected) in [
            ("breakpoint", IntrinsicId::Breakpoint),
            ("assert_inhabited", IntrinsicId::AssertInhabited),
            ("assert_zero_valid", IntrinsicId::AssertZeroValid),
            (
                "assert_mem_uninitialized_valid",
                IntrinsicId::AssertMemUninitializedValid,
            ),
        ] {
            let id = IntrinsicId::from_name(name);
            assert_eq!(id, expected, "{name}");
            assert_eq!(id.mem_effect(), MemEffect::ControlFlowOrBarrier, "{name}");
            assert!(!id.is_total(), "{name}");
            assert!(!id.is_pure_read_only(), "{name}");
        }
    }
}
