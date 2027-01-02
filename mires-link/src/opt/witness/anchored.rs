//! IR-anchored witness verification ([`AnchoredWitness`]), shared [`WitnessCheckCx`],
//! memory-preservation checking, and lightweight structural checks for aligned-prefix and
//! hash-capacity-check elisions.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::{classify_pure_js_string_op, Purity, Summaries as EffectsSummaries};
use crate::analysis::field_effects::FieldEffects;
use crate::analysis::heap::{is_direct_global_vec_ty, is_global_vec_ty, is_vec_len_field};
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation, TypeId,
};
use crate::jir::types::{AdtKind, FieldIdx, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, Cfg, DefUse};
use super::bounds_check::check_bounds;
use super::bounds_eval::witness_upper_bound_at;
use super::loop_check::{check_loop_versioned, check_slice_cursor_loop};
use super::value_equiv::{
    elem_ptr_container_root, is_safe_ref_val, same_vec_container_root, vec_container_root_of_ref,
    vec_roots_provably_disjoint, VecContainerBase, VecContainerRoot, VecContainerStep,
    WitnessVecLen,
};
use super::{
    BoundsFact, CmpOp, GuardSite, RecordedWitnessError, Witness, WitnessFailure, WitnessFaultTarget,
};

/// IR-anchored witness tied to specific surviving [`Func`] blocks, values, or CFG structure.
///
/// Must be verified inside a [`super::WitnessedPass`] epoch *before* any pass that can renumber
/// blocks or values (such as DCE cleanup or value compaction).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnchoredWitness {
    /// A bounds-check `Assert` was deleted because a dominating or whole-program fact implies it.
    BoundsRemoved {
        block: RBlockId,
        index: ValueId,
        length: ValueId,
        fact: BoundsFact,
    },
    /// An unsigned aligned-prefix comparison was folded from `prefix = length - (length % k)`.
    AlignedPrefix {
        left: ValueId,
        right: ValueId,
        op: CmpOp,
        result: bool,
    },
    /// A raw-pointer slice iterator loop was lowered into a bounded integer cursor loop.
    SliceCursorLoop {
        preheader: RBlockId,
        header: RBlockId,
        direct: RBlockId,
        body: RBlockId,
        exit: RBlockId,
        source: ValueId,
        len: ValueId,
        bound_len: ValueId,
        cursor: ValueId,
        body_cursor: ValueId,
        next: ValueId,
    },
    /// A natural loop was versioned behind a pure invariant precondition chain into isomorphic
    /// `(fast_header, slow_header)` clones before `range` specializes the fast clone.
    LoopVersioned {
        guard_blocks: Vec<RBlockId>,
        fast_entry: RBlockId,
        fast_header: RBlockId,
        slow_entry: RBlockId,
        slow_header: RBlockId,
        block_pairs: Vec<(RBlockId, RBlockId)>,
    },
    /// A `NativeMapAction::WithCapacity` capacity-overflow check was elided because `cap <= 0x2fff_ffff`.
    HashCapacityCheckElided {
        block: RBlockId,
        cap: ValueId,
        cap_hi: u128,
    },
}

impl AnchoredWitness {
    /// Checks this IR-anchored witness's claim against `func`.
    #[cfg(test)]
    pub fn check(&self, func: &Func, table: &TypeTable) -> Result<(), WitnessFailure> {
        self.check_with_context(func, table, None)
    }

    /// Checks this IR-anchored witness's claim with optional whole-program [`ProgramBoundsFacts`].
    #[cfg(test)]
    pub fn check_with_context(
        &self,
        func: &Func,
        table: &TypeTable,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessFailure> {
        self.check_with_cx(&WitnessCheckCx::with_all_facts(
            func,
            table,
            None,
            arena_facts,
            None,
            None,
        ))
    }

    fn check_with_cx(&self, cx: &WitnessCheckCx<'_>) -> Result<(), WitnessFailure> {
        match self {
            Self::BoundsRemoved {
                block,
                index,
                length,
                fact,
            } => check_bounds(cx, *block, *index, *length, fact),
            Self::AlignedPrefix {
                left,
                right,
                op,
                result,
            } => check_aligned_prefix(cx, *left, *right, *op, *result),
            Self::SliceCursorLoop { .. } => check_slice_cursor_loop(cx, self),
            Self::LoopVersioned { .. } => check_loop_versioned(cx, self),
            Self::HashCapacityCheckElided { block, cap, cap_hi } => {
                check_hash_capacity_check_elided(cx, cx.arena_facts, *block, *cap, *cap_hi)
            }
        }
    }
}

/// Checks every IR-anchored [`AnchoredWitness`] against `func` and `table`.
pub fn check_anchored(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
) -> Result<(), RecordedWitnessError> {
    check_anchored_with_all_facts(witnesses, func, table, None, None, None, None)
}

/// Checks every IR-anchored [`AnchoredWitness`] with optional whole-program [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn check_anchored_with_context(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), RecordedWitnessError> {
    check_anchored_with_all_facts(witnesses, func, table, None, arena_facts, None, None)
}

/// Checks every IR-anchored [`AnchoredWitness`] with optional `Interns`, whole-program
/// [`ProgramBoundsFacts`], and interprocedural [`EffectsSummaries`].
#[cfg(test)]
pub fn check_anchored_with_effects(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
) -> Result<(), RecordedWitnessError> {
    check_anchored_with_all_facts(witnesses, func, table, interns, arena_facts, effects, None)
}

/// Checks every IR-anchored [`AnchoredWitness`] with optional `Interns`, whole-program
/// [`ProgramBoundsFacts`], interprocedural [`EffectsSummaries`], and whole-program
/// [`FieldEffects`].
pub fn check_anchored_with_all_facts(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    field_effects: Option<&FieldEffects>,
) -> Result<(), RecordedWitnessError> {
    if witnesses.is_empty() {
        return Ok(());
    }
    let cx =
        WitnessCheckCx::with_all_facts(func, table, interns, arena_facts, effects, field_effects);
    for witness in witnesses {
        witness
            .check_with_cx(&cx)
            .map_err(|cause| RecordedWitnessError {
                witness: Box::new(Witness::Anchored(witness.clone())),
                cause,
            })?;
    }
    Ok(())
}

/// Falsifies IR-anchored [`AnchoredWitness`] entries matching `target` for transactional fallback
/// tests.
pub(crate) fn corrupt_anchored(witnesses: &mut [AnchoredWitness], target: WitnessFaultTarget) {
    if !target.general && !target.slice_iter {
        return;
    }
    for witness in witnesses.iter_mut() {
        match witness {
            AnchoredWitness::SliceCursorLoop { header, .. } => {
                if target.slice_iter {
                    *header = RBlockId(u32::MAX);
                }
            }
            AnchoredWitness::BoundsRemoved { block, .. } => {
                if target.general {
                    *block = RBlockId(u32::MAX);
                }
            }
            AnchoredWitness::AlignedPrefix { result, .. } => {
                if target.general {
                    *result = !*result;
                }
            }
            AnchoredWitness::LoopVersioned { fast_header, .. } => {
                if target.general {
                    *fast_header = RBlockId(u32::MAX);
                }
            }
            AnchoredWitness::HashCapacityCheckElided { cap_hi, .. } => {
                if target.general {
                    *cap_hi = 0x3000_0000;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum GuardPolarity {
    Bool(bool),
    IntCase,
    IntDefault,
}

/// Operation location inside `Func` for memory-preservation verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct OpLoc {
    pub(super) block: RBlockId,
    /// Index in `block.all_ops()` (`usize::MAX` denotes end of block).
    pub(super) index: usize,
}

/// Parameters controlling `Vec`/slice length preservation across intervening operations.
#[derive(Clone, Copy, Debug)]
pub(super) struct VecLenCheck<'a> {
    /// `true` only when verifying `guard_len <= site_len` (monotone growth via `Vec::push` or
    /// `monotone_len_vecs` preserves the inequality).
    pub(super) allow_monotone_push: bool,
    pub(super) target_root: Option<&'a VecContainerRoot>,
    pub(super) target_vec_ty: Option<TypeId>,
    pub(super) target_elem_def: Option<DefinitionId>,
    pub(super) is_plain_slice: bool,
}

/// Precision mode for [`WitnessCheckCx::memory_preserved_between`].
#[derive(Clone, Copy, Debug)]
pub(super) enum MemoryCheckMode<'a> {
    /// Any memory write or non-read-only call invalidates.
    AnyWrite,
    /// Load of a specific local cell (`CellLoad(cell)`).
    CellLoad(CellId),
    /// Load of a tracked non-indexed place (`Deref(ptr)` with non-escaping/field-disjoint root).
    DisjointPlace(&'a VecContainerRoot),
    /// Preservation (or monotone growth) of a `Vec`/slice container length.
    VecOrSliceLen(VecLenCheck<'a>),
}

pub(super) fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Strictly memory-read-only `StandardOperation`s safe for both `same_ssa_value` and `AnyWrite`.
pub(super) fn is_witness_read_only_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecCapacity
            | StandardOperation::NativeVecCapacity
            | StandardOperation::VecAsSlice
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::VecIndex
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecIter
            | StandardOperation::StringLen
            | StandardOperation::NativeStrLen
            | StandardOperation::StringCapacity
            | StandardOperation::NativeStrCapacity
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::StrLen
            | StandardOperation::StrIsAscii
            | StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty
            | StandardOperation::RcDeref
            | StandardOperation::NativeRcDeref
    )
}

/// Non-allocating standard calls that cannot alter any `Vec` length and invoke no user callbacks,
/// even when a custom `#[global_allocator]` is installed.
fn is_witness_vec_len_preserving_non_alloc_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecCapacity
                | StandardOperation::NativeVecCapacity
                | StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::NativeVecAsPtr
                | StandardOperation::NativeVecAsMutPtr
                | StandardOperation::VecIndex
                | StandardOperation::VecIndexMut
                | StandardOperation::VecRangeIndex
                | StandardOperation::VecRangeIndexMut
                | StandardOperation::VecIter
                | StandardOperation::VecIterMut
                | StandardOperation::SliceSwap
                | StandardOperation::StringLen
                | StandardOperation::NativeStrLen
                | StandardOperation::StringCapacity
                | StandardOperation::NativeStrCapacity
                | StandardOperation::StringAsStr
                | StandardOperation::NativeStrAsStr
                | StandardOperation::StrLen
                | StandardOperation::StrIsAscii
                | StandardOperation::BTreeMapLen
                | StandardOperation::BTreeMapIsEmpty
                | StandardOperation::RcDeref
                | StandardOperation::NativeRcDeref
        )
    )
}

/// Capacity-changing `Vec` calls that preserve `Vec` length only under the default global
/// allocator (a custom `#[global_allocator]` may run arbitrary user code during reallocation).
fn is_witness_vec_len_preserving_alloc_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecReserve
                | StandardOperation::VecReserveExact
                | StandardOperation::NativeVecReserve
                | StandardOperation::NativeVecReserveExact
                | StandardOperation::NativeVecTryReserve
                | StandardOperation::NativeVecTryReserveExact
                | StandardOperation::VecShrinkToFit
                | StandardOperation::NativeVecShrinkTo
                | StandardOperation::NativeVecTryShrinkTo
        )
    )
}

/// Whether a `NativeRc` op cannot mutate any Rust-observable place/field or `Vec`/`String`/`Map`
/// metadata (safe across `AnyWrite` and `DisjointPlace`). Fails closed on non-noop `Drop`/
/// `DecStrong` and mutating cell/pointer-updating actions (`DetachWeak`, `TryTake`,
/// `NewCyclicInit`, `Str` `GetMutUnchecked`).
fn native_rc_preserves_reads(rc: &mires_jir_ssa::repr::NativeRcOp) -> bool {
    use mires_jir_ssa::repr::{NativeRcAction, NativeRcPointeeShape};

    match &rc.action {
        NativeRcAction::New { .. }
        | NativeRcAction::FromVec { .. }
        | NativeRcAction::FromSliceCopy { .. }
        | NativeRcAction::FromStr { .. }
        | NativeRcAction::FromString { .. }
        | NativeRcAction::NewCyclicAlloc
        | NativeRcAction::WeakNew
        | NativeRcAction::Clone { .. }
        | NativeRcAction::Downgrade { .. }
        | NativeRcAction::WeakClone { .. }
        | NativeRcAction::WeakDrop { .. }
        | NativeRcAction::WeakUpgrade { .. }
        | NativeRcAction::IncStrong { .. }
        | NativeRcAction::Deref { .. }
        | NativeRcAction::StrongCount { .. }
        | NativeRcAction::WeakCount { .. }
        | NativeRcAction::IsUnique { .. }
        | NativeRcAction::PtrEq { .. }
        | NativeRcAction::WeakStrongCount { .. }
        | NativeRcAction::WeakWeakCount { .. }
        | NativeRcAction::WeakPtrEq { .. }
        | NativeRcAction::DowncastUnchecked { .. }
        | NativeRcAction::AsPtr { .. }
        | NativeRcAction::IntoRaw { .. }
        | NativeRcAction::WeakAsPtr { .. }
        | NativeRcAction::WeakIntoRaw { .. }
        | NativeRcAction::FromRaw { .. }
        | NativeRcAction::WeakFromRaw { .. } => true,
        NativeRcAction::GetMutUnchecked { .. } => {
            !matches!(rc.meta.pointee, NativeRcPointeeShape::Str)
        }
        NativeRcAction::Drop { .. } | NativeRcAction::DecStrong { .. } => {
            rc.meta.drop_is_noop || rc.meta.tier.is_count_free()
        }
        NativeRcAction::DetachWeak { .. }
        | NativeRcAction::TryTake { .. }
        | NativeRcAction::NewCyclicInit { .. } => false,
    }
}

/// Non-allocating `NativeVecAction` variants that cannot alter any `Vec` length and invoke no
/// user callbacks, even when a custom `#[global_allocator]` is installed.
fn is_witness_vec_len_preserving_non_alloc_native_vec(
    action: &mires_jir_ssa::repr::NativeVecAction,
) -> bool {
    use mires_jir_ssa::repr::NativeVecAction as A;
    matches!(
        action,
        A::Len { .. }
            | A::IsEmpty { .. }
            | A::Capacity { .. }
            | A::AsSlice { .. }
            | A::AsMutSlice { .. }
            | A::AsPtr { .. }
            | A::AsMutPtr { .. }
    )
}

/// Capacity-changing `NativeVecAction` variants that preserve `Vec` length only under the default
/// global allocator.
fn is_witness_vec_len_preserving_alloc_native_vec(
    action: &mires_jir_ssa::repr::NativeVecAction,
) -> bool {
    use mires_jir_ssa::repr::NativeVecAction as A;
    matches!(
        action,
        A::Reserve { .. }
            | A::ReserveExact { .. }
            | A::TryReserve { .. }
            | A::TryReserveExact { .. }
            | A::ShrinkTo { .. }
            | A::TryShrinkTo { .. }
            | A::ShrinkToFit { .. }
    )
}

fn is_witness_vec_push_native_vec(action: &mires_jir_ssa::repr::NativeVecAction) -> bool {
    matches!(
        action,
        mires_jir_ssa::repr::NativeVecAction::Push { .. }
            | mires_jir_ssa::repr::NativeVecAction::PushMut { .. }
    )
}

fn is_witness_vec_non_dropping_len_mut_native_vec(
    action: &mires_jir_ssa::repr::NativeVecAction,
) -> bool {
    use mires_jir_ssa::repr::NativeVecAction as A;
    matches!(
        action,
        A::Pop { .. }
            | A::Remove { .. }
            | A::SwapRemove { .. }
            | A::Insert { .. }
            | A::SplitOff { .. }
    )
}

/// Strictly memory-read-only `SoaVecAction` variants (never mutate memory or invoke callbacks).
pub(super) fn is_witness_read_only_soa_vec(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    use mires_jir_ssa::repr::SoaVecAction as A;
    matches!(
        action,
        A::Capacity { .. } | A::AsSlice { .. } | A::AsPtr { .. } | A::SliceGetUnchecked { .. }
    )
}

/// Non-allocating `SoaVecAction` variants that cannot alter any `Vec` length and invoke no
/// user callbacks, even when a custom `#[global_allocator]` is installed.
fn is_witness_vec_len_preserving_non_alloc_soa_vec(
    action: &mires_jir_ssa::repr::SoaVecAction,
) -> bool {
    use mires_jir_ssa::repr::SoaVecAction as A;
    matches!(
        action,
        A::Capacity { .. }
            | A::AsSlice { .. }
            | A::AsMutSlice { .. }
            | A::AsPtr { .. }
            | A::AsMutPtr { .. }
            | A::SliceGetUnchecked { .. }
    )
}

/// Capacity-changing `SoaVecAction` variants that preserve `Vec` length only under the default
/// global allocator.
fn is_witness_vec_len_preserving_alloc_soa_vec(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    use mires_jir_ssa::repr::SoaVecAction as A;
    matches!(
        action,
        A::Reserve { .. }
            | A::ReserveExact { .. }
            | A::TryReserve { .. }
            | A::TryReserveExact { .. }
            | A::ShrinkTo { .. }
            | A::TryShrinkTo { .. }
            | A::GrowOne { .. }
    )
}

fn is_witness_vec_push_soa_vec(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    matches!(
        action,
        mires_jir_ssa::repr::SoaVecAction::Push { .. }
            | mires_jir_ssa::repr::SoaVecAction::PushMut { .. }
    )
}

fn is_witness_vec_non_dropping_len_mut_soa_vec(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    use mires_jir_ssa::repr::SoaVecAction as A;
    matches!(
        action,
        A::Pop { .. }
            | A::Clear { .. }
            | A::Truncate { .. }
            | A::SwapRemove { .. }
            | A::Resize { .. }
    )
}

fn is_witness_vec_push_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecPush
                | StandardOperation::VecPushMut
                | StandardOperation::NativeVecPush
                | StandardOperation::NativeVecPushMut
        )
    )
}

fn is_witness_vec_non_dropping_len_mut_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecPop
                | StandardOperation::NativeVecPop
                | StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
        )
    )
}

fn is_witness_pure_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_div"
            | "unchecked_rem"
            | "unchecked_shl"
            | "unchecked_shr"
            | "exact_div"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "integer_min"
            | "integer_max"
            | "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "aggregate_raw_ptr"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "ptr_mask"
            | "ptr_guaranteed_cmp"
            | "slice_get_unchecked"
            | "read_via_copy"
            | "transmute"
            | "transmute_unchecked"
            | "likely"
            | "unlikely"
            | "assume"
            | "black_box"
            | "cold_path"
            | "select_unpredictable"
            | "caller_location"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "size_of_val"
            | "min_align_of_val"
            | "align_of_val"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid"
    )
}

/// Iterative worklist check returning `true` when `ty` may contain a `Vec<T, Global>` (or, when
/// `include_refs` is `true`, a reference/raw pointer). Fails closed on unions/opaque/deep graphs.
pub(super) fn witness_type_may_contain_vec(
    table: &TypeTable,
    ty: TypeId,
    include_refs: bool,
) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut work: Vec<TypeId> = vec![ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if visited.len() > 64 {
            return true;
        }
        if is_global_vec_ty(table, cur) {
            return true;
        }
        let Some(desc) = table.get(cur) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {
                if include_refs {
                    return true;
                }
            }
            TypeKind::Str
            | TypeKind::Slice(_)
            | TypeKind::Opaque
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Coroutine(_) => return true,
            TypeKind::Pattern(inner) | TypeKind::Array { element: inner, .. } => {
                work.push(*inner);
            }
            TypeKind::Tuple(elems) => work.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                work.extend(upvars.iter().copied());
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } => work.extend(fields.iter().map(|f| f.ty)),
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        work.extend(v.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => return true,
            },
        }
    }
    false
}

/// Visits values read directly by `term` (return/throw payloads, switch scrutinees, and edge
/// target arguments) WITHOUT re-visiting `RTerm::Invoke::op`, which `block.all_ops()` already
/// inspects.
fn for_each_term_non_op_use(term: &RTerm, mut f: impl FnMut(ValueId)) {
    match term {
        RTerm::Goto(t) => {
            for &a in &t.args {
                f(a);
            }
        }
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            f(*scrut);
            for c in cases {
                for &a in &c.target.args {
                    f(a);
                }
            }
            for &a in &default.args {
                f(a);
            }
        }
        RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => f(*v),
        RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
        RTerm::Invoke { normal, unwind, .. } => {
            for &a in &normal.args {
                f(a);
            }
            for &a in &unwind.args {
                f(a);
            }
        }
    }
}

/// Result of entering a [`CycleSafeMemo`] query.
pub(super) enum MemoEnter<V> {
    /// Cached result valid at the caller's recursion depth.
    Hit(V),
    /// Key is already active on the current DFS stack; caller must return a conservative fallback.
    Cycle,
    /// Caller must compute the result and then unconditionally call [`CycleSafeMemo::exit`].
    Compute { frame_idx: usize },
}

/// Cycle-safe, depth-monotone memoization table for per-function witness queries.
///
/// Tracks an active DFS stack (`visiting`) and per-frame ancestor-cycle bitmasks (`frame_deps`)
/// so:
/// 1. Cyclic re-entries conservatively return a fallback without widening/narrowing unsoundly.
/// 2. Results tainted by cutting a cycle to a strict ancestor are stored only in `cycle` and
///    automatically evicted as soon as the deepest cut ancestor pops — preventing both
///    exponential blowup on cyclic diamonds and false-negative poisoning on independent queries.
/// 3. Results computed at `computed_at_depth <= query_depth` (with at least as much remaining
///    recursion budget) are reused directly.
pub(super) struct CycleSafeMemo<K: Ord + Copy, V: Copy> {
    perm: BTreeMap<K, (u8, V)>,
    cycle: BTreeMap<K, (u64, u8, V)>,
    visiting: BTreeMap<K, usize>,
    evict_at: Vec<Vec<K>>,
    frame_deps: Vec<(u64, bool)>,
}

impl<K: Ord + Copy, V: Copy> CycleSafeMemo<K, V> {
    pub(super) fn new() -> Self {
        Self {
            perm: BTreeMap::new(),
            cycle: BTreeMap::new(),
            visiting: BTreeMap::new(),
            evict_at: Vec::new(),
            frame_deps: Vec::new(),
        }
    }

    pub(super) fn enter(&mut self, key: K, depth: u8) -> MemoEnter<V> {
        if let Some(&hit_idx) = self.visiting.get(&key) {
            if let Some((deps, overflow)) = self.frame_deps.last_mut() {
                if hit_idx < 64 {
                    *deps |= 1u64 << hit_idx;
                } else {
                    *overflow = true;
                }
            }
            return MemoEnter::Cycle;
        }
        if let Some(&(cached_depth, val)) = self.perm.get(&key) {
            if cached_depth <= depth {
                return MemoEnter::Hit(val);
            }
        }
        if let Some(&(entry_deps, cached_depth, val)) = self.cycle.get(&key) {
            if cached_depth <= depth {
                if let Some((deps, _)) = self.frame_deps.last_mut() {
                    *deps |= entry_deps;
                }
                return MemoEnter::Hit(val);
            }
        }
        let frame_idx = self.evict_at.len();
        self.visiting.insert(key, frame_idx);
        self.evict_at.push(Vec::new());
        self.frame_deps.push((0, false));
        MemoEnter::Compute { frame_idx }
    }

    pub(super) fn exit(&mut self, key: K, frame_idx: usize, depth: u8, value: V) {
        self.visiting.remove(&key);
        debug_assert_eq!(self.evict_at.len(), frame_idx + 1);
        if let Some(to_evict) = self.evict_at.pop() {
            for k in to_evict {
                self.cycle.remove(&k);
            }
        }
        let (my_deps, my_overflow) = self.frame_deps.pop().unwrap_or((0, true));
        if my_overflow || frame_idx >= 64 {
            if let Some((_, parent_overflow)) = self.frame_deps.last_mut() {
                *parent_overflow = true;
            }
            return;
        }
        let strict_mask = (1u64 << frame_idx) - 1;
        let strict_anc_deps = my_deps & strict_mask;
        if strict_anc_deps == 0 {
            let should_write = self
                .perm
                .get(&key)
                .is_none_or(|&(prev_depth, _)| depth < prev_depth);
            if should_write {
                self.perm.insert(key, (depth, value));
            }
        } else {
            let deepest_anc = 63 - strict_anc_deps.leading_zeros() as usize;
            let should_write = self
                .cycle
                .get(&key)
                .is_none_or(|&(_, prev_depth, _)| depth < prev_depth);
            if should_write {
                self.cycle.insert(key, (strict_anc_deps, depth, value));
                self.evict_at[deepest_anc].push(key);
            }
            if let Some((parent_deps, _)) = self.frame_deps.last_mut() {
                *parent_deps |= strict_anc_deps;
            }
        }
    }
}

/// Unified key for mutually recursive unsigned/slice/signed bound queries in `bounds_eval`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum BoundsMemoKey {
    Unsigned {
        block: RBlockId,
        val: ValueId,
        skip_loop_param: Option<ValueId>,
        skip_all_loop_params: bool,
    },
    SliceLen {
        block: RBlockId,
        slice: ValueId,
        bits: u32,
        skip_loop_param: Option<ValueId>,
        skip_all_loop_params: bool,
    },
    Signed {
        block: RBlockId,
        val: ValueId,
        from_bits: u32,
        skip_param: Option<ValueId>,
    },
}

/// Unified cached result for [`BoundsMemoKey`].
#[derive(Clone, Copy, Debug)]
pub(super) enum BoundsMemoVal {
    Unsigned(Option<(u128, u128)>),
    SliceLen((u128, u128)),
    Signed(Option<(i128, i128)>),
}

/// Lazily computed per-function indices and cycle-safe memoization caches shared across a batch
/// of witness checks.
pub(super) struct WitnessCheckCx<'a> {
    pub(super) func: &'a Func,
    pub(super) table: &'a TypeTable,
    pub(super) interns: Option<&'a Interns>,
    pub(super) arena_facts: Option<&'a ProgramBoundsFacts>,
    pub(super) effects: Option<&'a EffectsSummaries>,
    pub(super) field_effects: Option<&'a FieldEffects>,
    cfg: OnceCell<Cfg>,
    def_use: OnceCell<DefUse>,
    non_escaped_cells: OnceCell<BTreeSet<CellId>>,
    len_immutable_vec_cells: OnceCell<BTreeSet<CellId>>,
    len_monotone_vec_cells: OnceCell<BTreeSet<CellId>>,
    len_preserved_vec_val_cache: RefCell<BTreeMap<(ValueId, bool), bool>>,
    mut_vec_header_borrow_tys: OnceCell<BTreeSet<TypeId>>,
    pub(super) bounds_memo: RefCell<CycleSafeMemo<BoundsMemoKey, BoundsMemoVal>>,
    pub(super) same_length_memo: RefCell<CycleSafeMemo<(ValueId, ValueId), bool>>,
    pub(super) container_len_origin_cache:
        RefCell<BTreeMap<(ValueId, bool), Option<WitnessVecLen>>>,
    pub(super) vec_dom_push_cache: RefCell<BTreeMap<ValueId, bool>>,
}

impl<'a> WitnessCheckCx<'a> {
    #[cfg(test)]
    pub(super) fn new(func: &'a Func, table: &'a TypeTable, interns: Option<&'a Interns>) -> Self {
        Self::with_all_facts(func, table, interns, None, None, None)
    }

    #[cfg(test)]
    pub(super) fn with_arena_facts(
        func: &'a Func,
        table: &'a TypeTable,
        interns: Option<&'a Interns>,
        arena_facts: Option<&'a ProgramBoundsFacts>,
    ) -> Self {
        Self::with_all_facts(func, table, interns, arena_facts, None, None)
    }

    pub(super) fn with_all_facts(
        func: &'a Func,
        table: &'a TypeTable,
        interns: Option<&'a Interns>,
        arena_facts: Option<&'a ProgramBoundsFacts>,
        effects: Option<&'a EffectsSummaries>,
        field_effects: Option<&'a FieldEffects>,
    ) -> Self {
        Self {
            func,
            table,
            interns,
            arena_facts,
            effects,
            field_effects,
            cfg: OnceCell::new(),
            def_use: OnceCell::new(),
            non_escaped_cells: OnceCell::new(),
            len_immutable_vec_cells: OnceCell::new(),
            len_monotone_vec_cells: OnceCell::new(),
            len_preserved_vec_val_cache: RefCell::new(BTreeMap::new()),
            mut_vec_header_borrow_tys: OnceCell::new(),
            bounds_memo: RefCell::new(CycleSafeMemo::new()),
            same_length_memo: RefCell::new(CycleSafeMemo::new()),
            container_len_origin_cache: RefCell::new(BTreeMap::new()),
            vec_dom_push_cache: RefCell::new(BTreeMap::new()),
        }
    }

    pub(super) fn cfg(&self) -> &Cfg {
        self.cfg.get_or_init(|| Cfg::of(self.func))
    }

    pub(super) fn def_use(&self) -> &DefUse {
        self.def_use.get_or_init(|| DefUse::of(self.func))
    }

    pub(super) fn non_escaped_cells(&self) -> &BTreeSet<CellId> {
        self.non_escaped_cells.get_or_init(|| {
            let mut escaped: BTreeSet<CellId> = BTreeSet::new();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    if let OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } = &op.kind
                    {
                        escaped.insert(*c);
                    }
                }
            }
            let mut out = BTreeSet::new();
            for (cid, _) in self.func.cells.iter_enumerated() {
                if !escaped.contains(&cid) {
                    out.insert(cid);
                }
            }
            out
        })
    }

    pub(super) fn is_non_escaped_cell(&self, cell: CellId) -> bool {
        self.non_escaped_cells().contains(&cell)
    }

    /// Local `Vec<T, Global>` cells stored at most once whose address never escapes through a raw
    /// pointer or a mutable borrow outside length-preserving operations (plus `Vec::push` when
    /// `allow_monotone_push` is `true`). External calls and unrelated pointer stores cannot shrink
    /// (or, when `!allow_monotone_push`, alter) the `Vec::len` header of such a cell.
    fn compute_len_preserved_vec_cells(&self, allow_monotone_push: bool) -> BTreeSet<CellId> {
        let mut borrows: BTreeMap<ValueId, CellId> = BTreeMap::new();
        let mut store_counts: BTreeMap<CellId, usize> = BTreeMap::new();
        let mut disqualified: BTreeSet<CellId> = BTreeSet::new();
        let is_immut_ref = |ty: TypeId| {
            matches!(
                self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: false, .. })
            )
        };
        let is_len_field_proj = |base_ty: TypeId, path: &[Proj]| {
            self.interns.is_some_and(|i| {
                matches!(
                    path,
                    [Proj::Field { field, .. }] | [Proj::Deref, Proj::Field { field, .. }]
                        if is_vec_len_field(self.table, i, base_ty, *field)
                )
            })
        };

        for block in &self.func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, .. }
                        if is_global_vec_ty(self.table, self.func.cells[*cell].ty) =>
                    {
                        let c = store_counts.entry(*cell).or_insert(0);
                        *c += 1;
                        if *c > 1 {
                            disqualified.insert(*cell);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable,
                    } if is_global_vec_ty(self.table, self.func.cells[*cell].ty) => {
                        if path.is_empty() {
                            if let Some(res) = op.result {
                                borrows.insert(res, *cell);
                            }
                        } else if *mutable {
                            disqualified.insert(*cell);
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } if is_global_vec_ty(self.table, self.func.cells[*cell].ty) => {
                        disqualified.insert(*cell);
                    }
                    _ => {}
                }
            }
        }

        // Propagate whole-cell borrows transitively through `Copy`/`Move`/whole-ref reborrows.
        loop {
            let before = borrows.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if borrows.contains_key(&res) {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => {
                            if let Some(&cid) = borrows.get(s) {
                                borrows.insert(res, cid);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            ..
                        } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                            if let Some(&cid) = borrows.get(s) {
                                borrows.insert(res, cid);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if borrows.len() == before {
                break;
            }
        }

        // Any use of a tracked borrow outside length-preserving ops, monotone pushes (when
        // permitted), immutable `&Vec` calls, len-field reads, or no-op drops disqualifies the
        // cell.
        for block in &self.func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty()
                        && is_direct_global_vec_ty(self.table, self.func.values[*v].ty) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } if matches!(path.as_slice(), [] | [Proj::Deref])
                        || (!mutable
                            && (is_immut_ref(self.func.values[*v].ty)
                                || is_len_field_proj(
                                    self.table
                                        .pointee(self.func.values[*v].ty)
                                        .unwrap_or(self.func.values[*v].ty),
                                    path,
                                ))) => {}
                    OpKind::Deref(v) if is_immut_ref(self.func.values[*v].ty) => {}
                    OpKind::Call { semantic, args, .. } => {
                        for &a in args {
                            if let Some(&cid) = borrows.get(&a) {
                                if !self.is_vec_len_preserving_call(semantic)
                                    && !is_immut_ref(self.func.values[a].ty)
                                    && !(allow_monotone_push && is_witness_vec_push_call(semantic))
                                {
                                    disqualified.insert(cid);
                                }
                            }
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        nv.action.for_each_use(|a| {
                            if let Some(&cid) = borrows.get(&a) {
                                if !self.is_vec_len_preserving_native_vec(&nv.action)
                                    && !is_immut_ref(self.func.values[a].ty)
                                    && !(allow_monotone_push
                                        && is_witness_vec_push_native_vec(&nv.action))
                                {
                                    disqualified.insert(cid);
                                }
                            }
                        });
                    }
                    OpKind::SoaVec(soa) => {
                        soa.action.for_each_use(|a| {
                            if let Some(&cid) = borrows.get(&a) {
                                if !self.is_vec_len_preserving_soa_vec(&soa.action)
                                    && !is_immut_ref(self.func.values[a].ty)
                                    && !(allow_monotone_push
                                        && is_witness_vec_push_soa_vec(&soa.action))
                                {
                                    disqualified.insert(cid);
                                }
                            }
                        });
                    }
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&cid) = borrows.get(&u) {
                                disqualified.insert(cid);
                            }
                        });
                    }
                }
            }
            for_each_term_non_op_use(&block.term, |u| {
                if let Some(&cid) = borrows.get(&u) {
                    disqualified.insert(cid);
                }
            });
        }

        let mut out = BTreeSet::new();
        for (cid, decl) in self.func.cells.iter_enumerated() {
            if is_global_vec_ty(self.table, decl.ty) && !disqualified.contains(&cid) {
                out.insert(cid);
            }
        }
        out
    }

    fn is_len_preserved_vec_cell(&self, cell: CellId, allow_monotone_push: bool) -> bool {
        if allow_monotone_push {
            self.len_monotone_vec_cells
                .get_or_init(|| self.compute_len_preserved_vec_cells(true))
                .contains(&cell)
        } else {
            self.len_immutable_vec_cells
                .get_or_init(|| self.compute_len_preserved_vec_cells(false))
                .contains(&cell)
        }
    }

    fn is_len_preserved_vec_val(&self, val: ValueId, allow_monotone_push: bool) -> bool {
        let root_val = self.peel(val);
        let key = (root_val, allow_monotone_push);
        if let Some(&cached) = self.len_preserved_vec_val_cache.borrow().get(&key) {
            return cached;
        }
        let res = self.compute_is_len_preserved_vec_val(root_val, allow_monotone_push);
        self.len_preserved_vec_val_cache
            .borrow_mut()
            .insert(key, res);
        res
    }

    fn compute_is_len_preserved_vec_val(
        &self,
        root_val: ValueId,
        allow_monotone_push: bool,
    ) -> bool {
        let Some(vty) = self.func.values.get(root_val).map(|d| d.ty) else {
            return false;
        };
        if !is_global_vec_ty(self.table, vty) {
            return false;
        }
        if self.def_kind(root_val).is_none()
            && !self
                .def_use()
                .param_site(root_val)
                .is_some_and(|(b, _)| b.0 == 0)
        {
            return false;
        }
        let is_immut_ref = |ty: TypeId| {
            matches!(
                self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: false, .. })
            )
        };
        let is_len_field_proj = |base_ty: TypeId, path: &[Proj]| {
            self.interns.is_some_and(|i| {
                matches!(
                    path,
                    [Proj::Field { field, .. }] | [Proj::Deref, Proj::Field { field, .. }]
                        if is_vec_len_field(self.table, i, base_ty, *field)
                )
            })
        };
        let mut root_aliases: BTreeSet<ValueId> = BTreeSet::new();
        root_aliases.insert(root_val);
        loop {
            let before = root_aliases.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if root_aliases.contains(&res) {
                        continue;
                    }
                    if matches!(&op.kind, OpKind::Copy(s) | OpKind::Move(s) if root_aliases.contains(s))
                    {
                        root_aliases.insert(res);
                    }
                }
            }
            if root_aliases.len() == before {
                break;
            }
        }
        let mut borrows: BTreeSet<ValueId> = BTreeSet::new();
        for block in &self.func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {}
                    OpKind::Field { .. } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if root_aliases.contains(v) && path.is_empty() => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } if root_aliases.contains(v) => {
                        if path.is_empty() {
                            if let Some(res) = op.result {
                                borrows.insert(res);
                            }
                        } else if *mutable {
                            return false;
                        }
                    }
                    _ => {
                        let mut root_escaped = false;
                        op.kind.for_each_use(|u| {
                            if root_aliases.contains(&u) {
                                root_escaped = true;
                            }
                        });
                        if root_escaped {
                            return false;
                        }
                    }
                }
            }
            if !matches!(&block.term, RTerm::Return(_)) {
                let mut root_escaped = false;
                for_each_term_non_op_use(&block.term, |u| {
                    if root_aliases.contains(&u) {
                        root_escaped = true;
                    }
                });
                if root_escaped {
                    return false;
                }
            }
        }
        loop {
            let before = borrows.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if borrows.contains(&res) {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if borrows.contains(s) => {
                            borrows.insert(res);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            ..
                        } if borrows.contains(s)
                            && matches!(path.as_slice(), [] | [Proj::Deref]) =>
                        {
                            borrows.insert(res);
                        }
                        _ => {}
                    }
                }
            }
            if borrows.len() == before {
                break;
            }
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } if matches!(path.as_slice(), [] | [Proj::Deref])
                        || (!mutable
                            && (is_immut_ref(self.func.values[*v].ty)
                                || is_len_field_proj(
                                    self.table
                                        .pointee(self.func.values[*v].ty)
                                        .unwrap_or(self.func.values[*v].ty),
                                    path,
                                ))) => {}
                    OpKind::Deref(v) if is_immut_ref(self.func.values[*v].ty) => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty()
                        && is_direct_global_vec_ty(self.table, self.func.values[*v].ty) => {}
                    OpKind::Call { semantic, args, .. } => {
                        for &a in args {
                            if borrows.contains(&a)
                                && !self.is_vec_len_preserving_call(semantic)
                                && !is_immut_ref(self.func.values[a].ty)
                                && !(allow_monotone_push && is_witness_vec_push_call(semantic))
                            {
                                return false;
                            }
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        let mut bad = false;
                        nv.action.for_each_use(|a| {
                            if borrows.contains(&a)
                                && !self.is_vec_len_preserving_native_vec(&nv.action)
                                && !is_immut_ref(self.func.values[a].ty)
                                && !(allow_monotone_push
                                    && is_witness_vec_push_native_vec(&nv.action))
                            {
                                bad = true;
                            }
                        });
                        if bad {
                            return false;
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        let mut bad = false;
                        soa.action.for_each_use(|a| {
                            if borrows.contains(&a)
                                && !self.is_vec_len_preserving_soa_vec(&soa.action)
                                && !is_immut_ref(self.func.values[a].ty)
                                && !(allow_monotone_push
                                    && is_witness_vec_push_soa_vec(&soa.action))
                            {
                                bad = true;
                            }
                        });
                        if bad {
                            return false;
                        }
                    }
                    _ => {
                        let mut escaped = false;
                        op.kind.for_each_use(|u| {
                            if borrows.contains(&u) {
                                escaped = true;
                            }
                        });
                        if escaped {
                            return false;
                        }
                    }
                }
            }
            let mut escaped = false;
            for_each_term_non_op_use(&block.term, |u| {
                if borrows.contains(&u) {
                    escaped = true;
                }
            });
            if escaped {
                return false;
            }
        }
        true
    }

    fn has_custom_allocator(&self) -> bool {
        // Fail closed when `field_effects` is absent or reports a custom `#[global_allocator]`.
        self.field_effects.is_none_or(|fe| fe.has_custom_allocator)
    }

    fn is_vec_len_preserving_call(&self, semantic: &CallSemantic) -> bool {
        is_witness_vec_len_preserving_non_alloc_call(semantic)
            || (!self.has_custom_allocator() && is_witness_vec_len_preserving_alloc_call(semantic))
    }

    fn is_vec_len_preserving_native_vec(
        &self,
        action: &mires_jir_ssa::repr::NativeVecAction,
    ) -> bool {
        is_witness_vec_len_preserving_non_alloc_native_vec(action)
            || (!self.has_custom_allocator()
                && is_witness_vec_len_preserving_alloc_native_vec(action))
    }

    fn is_vec_len_preserving_soa_vec(&self, action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
        is_witness_vec_len_preserving_non_alloc_soa_vec(action)
            || (!self.has_custom_allocator() && is_witness_vec_len_preserving_alloc_soa_vec(action))
    }

    pub(super) fn is_read_only_callee(&self, link_name: StrId) -> bool {
        self.interns
            .zip(self.effects)
            .and_then(|(i, e)| e.callee(i, link_name))
            .is_some_and(|summary| summary.purity <= Purity::Read)
    }

    pub(super) fn def_kind(&self, v: ValueId) -> Option<&'a OpKind> {
        self.def_use().def_kind(self.func, v)
    }

    pub(super) fn unsigned_bits(&self, v: ValueId) -> Option<u32> {
        match self
            .table
            .int_info(self.table.peeled(self.func.values.get(v)?.ty))
        {
            Some((false, bits)) => Some(bits),
            _ => None,
        }
    }

    pub(super) fn peel(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            match self.def_kind(v) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                }) if matches!(
                    (self.table.int_info(*from), self.table.int_info(*to)),
                    (Some((false, a)), Some((false, b))) if a == b
                ) =>
                {
                    v = *src;
                }
                None => {
                    let Some((blk, pos)) = self.def_use().param_site(v).filter(|(b, _)| b.0 != 0)
                    else {
                        break;
                    };
                    let mut incoming = self.cfg().preds[blk]
                        .iter()
                        .copied()
                        .filter(|&p| self.cfg().doms.is_reachable(p))
                        .flat_map(|p| self.func.blocks[p].term.edges())
                        .filter(|&(t, _)| t == blk)
                        .map(|(_, args)| args.get(pos).copied());
                    let Some(Some(first)) = incoming.find(|a| *a != Some(v)) else {
                        break;
                    };
                    if incoming.all(|a| a == Some(first) || a == Some(v)) {
                        v = first;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        v
    }

    pub(super) fn const_unsigned(&self, v: ValueId) -> Option<u128> {
        let peeled = self.peel(v);
        let bits = self.unsigned_bits(peeled)?;
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) = self.def_kind(peeled)? else {
            return None;
        };
        Some(mask_bits(mask(*raw, width.bytes()), bits))
    }

    /// Returns `true` iff every intervening operation on every CFG path from strictly after
    /// `from` to strictly before `to` (without re-executing `from`) preserves memory under `mode`.
    ///
    /// Requires `from` to dominate `to` (and `from.index <= to.index` when in the same block);
    /// fails closed otherwise.
    pub(super) fn memory_preserved_between(
        &self,
        from: OpLoc,
        to: OpLoc,
        mode: MemoryCheckMode<'_>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> bool {
        if self.func.blocks.get(from.block).is_none() || self.func.blocks.get(to.block).is_none() {
            return false;
        }
        if from.block == to.block {
            if from.index > to.index {
                return false;
            }
            let start = from.index.saturating_add(1);
            return self.func.blocks[from.block]
                .all_ops()
                .skip(start)
                .take(to.index.saturating_sub(start))
                .all(|op| self.op_preserves_memory(op, mode, arena_facts));
        }
        let doms = &self.cfg().doms;
        if !doms.dominates(RBlockId(0), from.block) || !doms.dominates(from.block, to.block) {
            return false;
        }
        // Check ops strictly after `from` in `from.block`.
        if !self.func.blocks[from.block]
            .all_ops()
            .skip(from.index.saturating_add(1))
            .all(|op| self.op_preserves_memory(op, mode, arena_facts))
        {
            return false;
        }
        // Check ops strictly before `to` in `to.block`.
        if !self.func.blocks[to.block]
            .all_ops()
            .take(to.index)
            .all(|op| self.op_preserves_memory(op, mode, arena_facts))
        {
            return false;
        }
        // Iterative backward BFS from `preds[to.block]` stopping at `from.block`. Every reachable
        // block on a path from `from.block` to `to.block` avoiding `from.block` is dominated by
        // `from.block`. If `to.block` reaches itself without passing through `from.block`, ops at
        // and after `to.index` in `to.block` also execute between `from` and a later visit to `to`.
        let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
        let mut queue: VecDeque<RBlockId> = VecDeque::new();
        for &pred in &self.cfg().preds[to.block] {
            if pred != from.block && doms.dominates(from.block, pred) && visited.insert(pred) {
                queue.push_back(pred);
            }
        }
        while let Some(bb) = queue.pop_front() {
            let ok = if bb == to.block {
                self.func.blocks[bb]
                    .all_ops()
                    .skip(to.index)
                    .all(|op| self.op_preserves_memory(op, mode, arena_facts))
            } else {
                self.func.blocks[bb]
                    .all_ops()
                    .all(|op| self.op_preserves_memory(op, mode, arena_facts))
            };
            if !ok {
                return false;
            }
            for &pred in &self.cfg().preds[bb] {
                if pred != from.block && doms.dominates(from.block, pred) && visited.insert(pred) {
                    queue.push_back(pred);
                }
            }
        }
        true
    }

    /// Returns `true` iff every operation from entry (`bb0` op 0) up to strictly before `to`
    /// preserves memory under `mode`.
    pub(super) fn memory_preserved_from_entry(
        &self,
        to: OpLoc,
        mode: MemoryCheckMode<'_>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> bool {
        let entry = RBlockId(0);
        if self.func.blocks.get(entry).is_none() || self.func.blocks.get(to.block).is_none() {
            return false;
        }
        if to.block == entry {
            return self.func.blocks[entry]
                .all_ops()
                .take(to.index)
                .all(|op| self.op_preserves_memory(op, mode, arena_facts));
        }
        // Check op 0 of entry explicitly, then reuse `memory_preserved_between` from op 0.
        if let Some(first_op) = self.func.blocks[entry].all_ops().next() {
            if !self.op_preserves_memory(first_op, mode, arena_facts) {
                return false;
            }
        }
        self.memory_preserved_between(
            OpLoc {
                block: entry,
                index: 0,
            },
            to,
            mode,
            arena_facts,
        )
    }

    fn op_preserves_memory(
        &self,
        op: &Op,
        mode: MemoryCheckMode<'_>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> bool {
        if !op.kind.effects().may_mutate_memory() {
            return true;
        }
        match mode {
            MemoryCheckMode::CellLoad(rc) => {
                if self.is_non_escaped_cell(rc) {
                    match &op.kind {
                        OpKind::CellAlloc(c) => *c != rc,
                        OpKind::CellStore { cell, .. } => *cell != rc,
                        OpKind::Drop {
                            root: Root::Cell(c),
                            glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                            ..
                        } => *c != rc,
                        _ => true,
                    }
                } else {
                    self.op_preserves_any_write(op)
                }
            }
            MemoryCheckMode::AnyWrite => self.op_preserves_any_write(op),
            MemoryCheckMode::DisjointPlace(rk) => self.op_preserves_disjoint_place(op, rk),
            MemoryCheckMode::VecOrSliceLen(check) => {
                self.op_preserves_vec_len(op, check, arena_facts)
            }
        }
    }

    fn op_preserves_disjoint_place(&self, op: &Op, rk: &VecContainerRoot) -> bool {
        let root_is_cell = |c: CellId| matches!(rk.base, VecContainerBase::Cell(rc) if rc == c);
        match &op.kind {
            OpKind::CellAlloc(c) => {
                !root_is_cell(*c)
                    && (self.is_non_escaped_cell(*c)
                        || (!rk.has_inner_deref()
                            && match rk.base {
                                VecContainerBase::Cell(_) => true,
                                VecContainerBase::Value(v) => self
                                    .def_use()
                                    .param_site(self.peel(v))
                                    .is_some_and(|(blk, _)| blk.0 == 0),
                            }))
            }
            OpKind::SetDiscriminant { base, .. } => {
                if let Some(wk) = vec_container_root_of_ref(self, *base) {
                    if vec_roots_provably_disjoint(self, &wk, rk) {
                        return true;
                    }
                }
                elem_ptr_container_root(self, *base)
                    .is_some_and(|vk| vec_roots_provably_disjoint(self, &vk, rk))
            }
            OpKind::CellStore { cell, .. } => {
                if root_is_cell(*cell) {
                    return false;
                }
                if self.is_non_escaped_cell(*cell) {
                    return true;
                }
                let ck = VecContainerRoot {
                    base: VecContainerBase::Cell(*cell),
                    steps: Vec::new(),
                };
                vec_roots_provably_disjoint(self, &ck, rk)
            }
            OpKind::SetField { base, field, .. } => {
                if let Some(mut wk) = vec_container_root_of_ref(self, *base) {
                    wk.steps.push(VecContainerStep::Field(*field));
                    if vec_roots_provably_disjoint(self, &wk, rk) {
                        return true;
                    }
                }
                elem_ptr_container_root(self, *base)
                    .is_some_and(|vk| vec_roots_provably_disjoint(self, &vk, rk))
            }
            OpKind::StoreThrough { ptr, v } => {
                let peeled_ptr = self.peel(*ptr);
                if matches!(self.def_kind(peeled_ptr), Some(OpKind::RawView { .. })) {
                    return false;
                }
                let is_elem_ptr = self.ptr_is_safe_elem_ptr(*ptr);
                let place_root = (is_safe_ref_val(self, peeled_ptr)
                    || matches!(self.def_kind(peeled_ptr), Some(OpKind::BorrowView { .. })))
                .then(|| vec_container_root_of_ref(self, *ptr))
                .flatten();
                let has_safe_place = is_elem_ptr || place_root.is_some();
                if self.safe_store_pointee(*ptr, *v, has_safe_place).is_none() {
                    return false;
                }
                if let Some(wk) = place_root {
                    if vec_roots_provably_disjoint(self, &wk, rk) {
                        return true;
                    }
                }
                if is_elem_ptr {
                    if let Some(vk) = elem_ptr_container_root(self, *ptr) {
                        if vec_roots_provably_disjoint(self, &vk, rk) {
                            return true;
                        }
                    }
                }
                false
            }
            _ => self.op_preserves_any_write(op),
        }
    }

    fn op_preserves_any_write(&self, op: &Op) -> bool {
        match &op.kind {
            OpKind::CellAlloc(c) => self.is_non_escaped_cell(*c),
            OpKind::CellStore { cell, .. } => self.is_non_escaped_cell(*cell),
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } => self.is_read_only_callee(target.link_name),
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                matches!(semantic, CallSemantic::Standard(std_op) if is_witness_read_only_std_op(*std_op))
                    || self.interns.is_some_and(|i| {
                        classify_pure_js_string_op(
                            self.func, self.table, i, semantic, args, op.result,
                        )
                        .is_some()
                    })
                    || (matches!(semantic, CallSemantic::Ordinary)
                        && match callee {
                            RCallee::Nop => true,
                            RCallee::Direct { link_name, .. } => {
                                self.is_read_only_callee(*link_name)
                            }
                            _ => false,
                        })
            }
            OpKind::Intrinsic { name, .. } => self
                .interns
                .and_then(|i| i.str(*name))
                .is_some_and(is_witness_pure_intrinsic),
            OpKind::NativeRc(rc) => native_rc_preserves_reads(rc),
            OpKind::NativeVec(nv) => is_witness_read_only_std_op(nv.action.std_op()),
            OpKind::SoaVec(soa) => {
                is_witness_read_only_soa_vec(&soa.action)
                    || (!self.has_custom_allocator() && !soa.effects().may_mutate_memory())
            }
            _ => false,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "mirrors range::bounds::op_is_len_safe 1-to-1 across Call, StoreThrough, SetField, and NativeVec"
    )]
    fn op_preserves_vec_len(
        &self,
        op: &Op,
        check: VecLenCheck<'_>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> bool {
        let target_has_inner_deref = check
            .target_root
            .is_none_or(VecContainerRoot::has_inner_deref);
        let root_stable = check.target_root.is_some_and(|r| {
            !r.has_inner_deref()
                || (matches!(r.base, VecContainerBase::Value(_))
                    && r.steps.as_slice() == [VecContainerStep::Deref])
        });
        let op_is_fe_resize_free = || -> bool {
            let (Some(fe), Some(vty)) = (self.field_effects, check.target_vec_ty) else {
                return false;
            };
            if !root_stable {
                return false;
            }
            let summary = fe.op_effect_summary(self.func, self.table, self.interns, op);
            !summary.may_call_external
                && summary.vec_resize.is_disjoint_from(self.table.peeled(vty))
        };
        let is_program_monotone_vec = check.allow_monotone_push
            && check.target_root.is_some_and(|r| !r.has_inner_deref())
            && check.target_elem_def.is_some_and(|def| {
                arena_facts.is_some_and(|af| af.monotone_len_vecs.contains(&def))
            });
        let root_matches_cell = |c: CellId| {
            check
                .target_root
                .is_some_and(|r| matches!(r.base, VecContainerBase::Cell(rc) if rc == c))
        };
        let target_len_immutable_local = check.target_root.is_some_and(|r| {
            r.steps.is_empty()
                && match r.base {
                    VecContainerBase::Cell(cid) => {
                        self.is_len_preserved_vec_cell(cid, check.allow_monotone_push)
                    }
                    VecContainerBase::Value(val) => {
                        self.is_len_preserved_vec_val(val, check.allow_monotone_push)
                    }
                }
        });
        let root_matches_val = |v: ValueId| {
            check.target_root.is_some_and(
                |r| matches!(r.base, VecContainerBase::Value(rv) if self.peel(rv) == self.peel(v)),
            )
        };

        match &op.kind {
            OpKind::CellAlloc(c) => {
                !root_matches_cell(*c)
                    && (self.is_non_escaped_cell(*c)
                        || target_len_immutable_local
                        || check.target_root.is_some_and(|r| {
                            !r.has_inner_deref()
                                && match r.base {
                                    VecContainerBase::Cell(_) => true,
                                    VecContainerBase::Value(v) => {
                                        r.steps.is_empty()
                                            || self
                                                .def_use()
                                                .param_site(self.peel(v))
                                                .is_some_and(|(blk, _)| blk.0 == 0)
                                    }
                                }
                        }))
            }
            OpKind::SetDiscriminant { .. } => true,
            OpKind::Drop {
                root,
                glue: DropGlue::Direct(target),
                ..
            } => {
                let drops_target = match root {
                    Root::Cell(c) => root_matches_cell(*c),
                    Root::Value(v) => root_matches_val(*v),
                };
                !drops_target
                    && (target_len_immutable_local
                        || self.is_read_only_callee(target.link_name)
                        || is_program_monotone_vec
                        || op_is_fe_resize_free())
            }
            OpKind::Drop {
                root,
                glue: DropGlue::Dynamic,
                ..
            } => {
                let drops_target = match root {
                    Root::Cell(c) => root_matches_cell(*c),
                    Root::Value(v) => root_matches_val(*v),
                };
                !drops_target && (target_len_immutable_local || is_program_monotone_vec)
            }
            OpKind::CellStore { cell, .. } => {
                if root_matches_cell(*cell) {
                    return false;
                }
                if target_len_immutable_local {
                    return true;
                }
                let cty = self.func.cells[*cell].ty;
                if let Some(tr) = check.target_root {
                    match tr.base {
                        VecContainerBase::Cell(rc)
                            if rc != *cell && !tr.steps.contains(&VecContainerStep::Deref) =>
                        {
                            true
                        }
                        VecContainerBase::Value(v) => {
                            (!tr.has_inner_deref()
                                && self
                                    .def_use()
                                    .param_site(self.peel(v))
                                    .is_some_and(|(blk, _)| blk.0 == 0))
                                || !witness_type_may_contain_vec(
                                    self.table,
                                    cty,
                                    tr.has_inner_deref(),
                                )
                        }
                        _ => {
                            self.is_non_escaped_cell(*cell)
                                && !witness_type_may_contain_vec(self.table, cty, true)
                        }
                    }
                } else {
                    (check.is_plain_slice || self.is_non_escaped_cell(*cell))
                        && !witness_type_may_contain_vec(self.table, cty, true)
                }
            }
            OpKind::SetField { base, field, .. } => {
                if target_len_immutable_local && !root_matches_val(*base) {
                    return true;
                }
                let base_ty = self.func.values[*base].ty;
                if is_global_vec_ty(self.table, base_ty) {
                    return false;
                }
                let fty = self
                    .table
                    .field(base_ty, None, FieldIdx(*field))
                    .map(|f| f.ty);
                fty.is_some_and(|t| {
                    !witness_type_may_contain_vec(self.table, t, target_has_inner_deref)
                })
            }
            OpKind::StoreThrough { ptr, v } => self.op_preserves_vec_len_store_through(
                *ptr,
                *v,
                check,
                target_len_immutable_local,
                target_has_inner_deref,
                op_is_fe_resize_free,
            ),
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                if target_len_immutable_local {
                    return true;
                }
                if self.is_vec_len_preserving_call(semantic)
                    || self.interns.is_some_and(|i| {
                        classify_pure_js_string_op(
                            self.func, self.table, i, semantic, args, op.result,
                        )
                        .is_some()
                    })
                    || (matches!(semantic, CallSemantic::Ordinary)
                        && match callee {
                            RCallee::Nop => true,
                            RCallee::Direct { link_name, .. } => {
                                self.is_read_only_callee(*link_name)
                            }
                            _ => false,
                        })
                {
                    return true;
                }
                if is_witness_vec_push_call(semantic) {
                    if check.allow_monotone_push {
                        return true;
                    }
                    if let (Some(tr), Some(&a0)) = (check.target_root, args.first()) {
                        if let Some(arg_root) = vec_container_root_of_ref(self, a0) {
                            return vec_roots_provably_disjoint(self, &arg_root, tr);
                        }
                    }
                    return false;
                }
                if is_witness_vec_non_dropping_len_mut_call(semantic) {
                    if is_program_monotone_vec {
                        return true;
                    }
                    if let (Some(tr), Some(&a0)) = (check.target_root, args.first()) {
                        if let Some(arg_root) = vec_container_root_of_ref(self, a0) {
                            return vec_roots_provably_disjoint(self, &arg_root, tr);
                        }
                    }
                    return false;
                }
                if op_is_fe_resize_free() {
                    return true;
                }
                is_program_monotone_vec
                    && matches!(
                        callee,
                        RCallee::Direct { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Indirect { .. }
                            | RCallee::Nop
                    )
                    && matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
            }
            OpKind::Intrinsic { name, .. } => self
                .interns
                .and_then(|i| i.str(*name))
                .is_some_and(is_witness_pure_intrinsic),
            OpKind::NativeMap(_) => target_len_immutable_local,
            OpKind::NativeRc(rc) => self.op_preserves_vec_len_native_rc(
                rc,
                check,
                target_len_immutable_local,
                is_program_monotone_vec,
                op_is_fe_resize_free,
            ),
            OpKind::NativeVec(nv) => {
                if target_len_immutable_local || self.is_vec_len_preserving_native_vec(&nv.action) {
                    return true;
                }
                if is_witness_vec_push_native_vec(&nv.action) {
                    if check.allow_monotone_push {
                        return true;
                    }
                    if let (Some(tr), Some(a0)) = (check.target_root, nv.action.vec_recv()) {
                        if let Some(arg_root) = vec_container_root_of_ref(self, a0) {
                            return vec_roots_provably_disjoint(self, &arg_root, tr);
                        }
                    }
                    return false;
                }
                if is_witness_vec_non_dropping_len_mut_native_vec(&nv.action) {
                    if is_program_monotone_vec {
                        return true;
                    }
                    if let (Some(tr), Some(a0)) = (check.target_root, nv.action.vec_recv()) {
                        if let Some(arg_root) = vec_container_root_of_ref(self, a0) {
                            return vec_roots_provably_disjoint(self, &arg_root, tr);
                        }
                    }
                    return false;
                }
                op_is_fe_resize_free() || is_program_monotone_vec
            }
            OpKind::SoaVec(soa) => {
                if target_len_immutable_local
                    || self.is_vec_len_preserving_soa_vec(&soa.action)
                    || (!self.has_custom_allocator() && !soa.effects().may_mutate_memory())
                {
                    return true;
                }
                if is_witness_vec_push_soa_vec(&soa.action) {
                    if check.allow_monotone_push {
                        return true;
                    }
                    if let (Some(tr), Some(a0)) = (check.target_root, soa.action.vec_recv()) {
                        if let Some(arg_root) = vec_container_root_of_ref(self, a0) {
                            return vec_roots_provably_disjoint(self, &arg_root, tr);
                        }
                    }
                    return false;
                }
                if is_witness_vec_non_dropping_len_mut_soa_vec(&soa.action) {
                    if is_program_monotone_vec {
                        return true;
                    }
                    if let (Some(tr), Some(a0)) = (check.target_root, soa.action.vec_recv()) {
                        if let Some(arg_root) = vec_container_root_of_ref(self, a0) {
                            return vec_roots_provably_disjoint(self, &arg_root, tr);
                        }
                    }
                    return false;
                }
                op_is_fe_resize_free() || is_program_monotone_vec
            }
            _ => false,
        }
    }

    fn op_preserves_vec_len_store_through(
        &self,
        ptr: ValueId,
        v: ValueId,
        check: VecLenCheck<'_>,
        target_len_immutable_local: bool,
        target_has_inner_deref: bool,
        op_is_fe_resize_free: impl FnOnce() -> bool,
    ) -> bool {
        if target_len_immutable_local {
            return true;
        }
        let peeled_ptr = self.peel(ptr);
        if matches!(self.def_kind(peeled_ptr), Some(OpKind::RawView { .. })) {
            return false;
        }
        let is_elem_ptr = self.ptr_is_safe_elem_ptr(ptr);
        let place_root = (is_safe_ref_val(self, peeled_ptr)
            || matches!(self.def_kind(peeled_ptr), Some(OpKind::BorrowView { .. })))
        .then(|| vec_container_root_of_ref(self, ptr))
        .flatten();
        let has_safe_place = is_elem_ptr || place_root.is_some();
        let Some(pointee_ty) = self.safe_store_pointee(ptr, v, has_safe_place) else {
            return false;
        };
        if check.is_plain_slice {
            return !witness_type_may_contain_vec(self.table, pointee_ty, true);
        }
        if is_elem_ptr {
            if let (Some(tr), Some(vk)) = (check.target_root, elem_ptr_container_root(self, ptr)) {
                if same_vec_container_root(self, &vk, tr)
                    || vec_roots_provably_disjoint(self, &vk, tr)
                {
                    return true;
                }
            }
            if !witness_type_may_contain_vec(self.table, pointee_ty, target_has_inner_deref) {
                return true;
            }
        }
        if let (Some(tr), Some(wr)) = (check.target_root, place_root.as_ref()) {
            if vec_roots_provably_disjoint(self, wr, tr) {
                return true;
            }
        }
        if !self.ptr_targets_vec_header(ptr)
            && !self.target_vec_has_mut_header_borrow(check.target_vec_ty)
            && !witness_type_may_contain_vec(self.table, pointee_ty, target_has_inner_deref)
        {
            return true;
        }
        op_is_fe_resize_free() && !self.ptr_targets_vec_header(ptr)
    }

    fn op_preserves_vec_len_native_rc(
        &self,
        rc: &mires_jir_ssa::repr::NativeRcOp,
        check: VecLenCheck<'_>,
        target_len_immutable_local: bool,
        is_program_monotone_vec: bool,
        op_is_fe_resize_free: impl FnOnce() -> bool,
    ) -> bool {
        use mires_jir_ssa::repr::NativeRcAction;

        match &rc.action {
            NativeRcAction::New { .. }
            | NativeRcAction::FromSliceCopy { .. }
            | NativeRcAction::FromStr { .. }
            | NativeRcAction::FromString { .. }
            | NativeRcAction::NewCyclicAlloc
            | NativeRcAction::NewCyclicInit { .. }
            | NativeRcAction::WeakNew
            | NativeRcAction::Clone { .. }
            | NativeRcAction::Downgrade { .. }
            | NativeRcAction::WeakClone { .. }
            | NativeRcAction::WeakDrop { .. }
            | NativeRcAction::WeakUpgrade { .. }
            | NativeRcAction::IncStrong { .. }
            | NativeRcAction::Deref { .. }
            | NativeRcAction::GetMutUnchecked { .. }
            | NativeRcAction::StrongCount { .. }
            | NativeRcAction::WeakCount { .. }
            | NativeRcAction::IsUnique { .. }
            | NativeRcAction::PtrEq { .. }
            | NativeRcAction::WeakStrongCount { .. }
            | NativeRcAction::WeakWeakCount { .. }
            | NativeRcAction::WeakPtrEq { .. }
            | NativeRcAction::DowncastUnchecked { .. }
            | NativeRcAction::AsPtr { .. }
            | NativeRcAction::IntoRaw { .. }
            | NativeRcAction::WeakAsPtr { .. }
            | NativeRcAction::WeakIntoRaw { .. }
            | NativeRcAction::FromRaw { .. }
            | NativeRcAction::WeakFromRaw { .. }
            | NativeRcAction::TryTake { .. } => true,
            NativeRcAction::FromVec { vec } => !check.target_root.is_some_and(
                |r| matches!(r.base, VecContainerBase::Value(rv) if self.peel(rv) == self.peel(*vec)),
            ),
            NativeRcAction::DetachWeak { .. } => {
                !check
                    .target_root
                    .is_none_or(VecContainerRoot::has_inner_deref)
                    || target_len_immutable_local
                    || is_program_monotone_vec
            }
            NativeRcAction::Drop { .. } | NativeRcAction::DecStrong { .. } => {
                rc.meta.drop_is_noop
                    || rc.meta.tier.is_count_free()
                    || target_len_immutable_local
                    || is_program_monotone_vec
                    || op_is_fe_resize_free()
            }
        }
    }

    /// Returns `true` when `ptr` is a safe indexed element pointer (`ElemPtr`) into an
    /// array/slice/Vec element buffer (never a `RawView`, never dereferencing through a stored
    /// pointer after indexing).
    pub(super) fn ptr_is_safe_elem_ptr(&self, ptr: ValueId) -> bool {
        let mut cur = self.peel(ptr);
        let mut saw_index = false;
        let mut crossed_outer_deref = false;
        for _ in 0..8 {
            match self.def_kind(cur) {
                Some(OpKind::Intrinsic { name, args, .. })
                    if self.interns.and_then(|i| i.str(*name)) == Some("slice_get_unchecked") =>
                {
                    return args
                        .first()
                        .and_then(|&a| self.func.values.get(a))
                        .is_some_and(|d| {
                            !self.table.crosses_transparent_union(d.ty)
                                && matches!(
                                    self.table.get(self.table.peeled(d.ty)).map(|td| &td.kind),
                                    Some(TypeKind::Reference { .. })
                                )
                        });
                }
                Some(OpKind::SoaVec(soa))
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
                    ) =>
                {
                    let mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } =
                        soa.action
                    else {
                        return false;
                    };
                    return self.func.values.get(slice).is_some_and(|d| {
                        !self.table.crosses_transparent_union(d.ty)
                            && matches!(
                                self.table.get(self.table.peeled(d.ty)).map(|td| &td.kind),
                                Some(TypeKind::Reference { .. })
                            )
                    });
                }
                Some(OpKind::BorrowView { root, path, .. }) => {
                    let mut root_is_concrete_ref = false;
                    if matches!(path.first(), Some(Proj::Deref)) {
                        match *root {
                            Root::Cell(c) => {
                                let ok = self.func.cells.get(c).is_some_and(|d| {
                                    !self.table.crosses_transparent_union(d.ty)
                                        && matches!(
                                            self.table
                                                .get(self.table.peeled(d.ty))
                                                .map(|td| &td.kind),
                                            Some(TypeKind::Reference { .. })
                                        )
                                });
                                if !ok {
                                    return false;
                                }
                                root_is_concrete_ref = true;
                            }
                            Root::Value(v) => {
                                let vp = self.peel(v);
                                let Some(d) = self.func.values.get(vp) else {
                                    return false;
                                };
                                if self.table.crosses_transparent_union(d.ty) {
                                    return false;
                                }
                                match self.table.get(self.table.peeled(d.ty)).map(|td| &td.kind) {
                                    Some(TypeKind::Reference { .. }) => {
                                        root_is_concrete_ref = true;
                                    }
                                    Some(TypeKind::RawPointer { .. }) => return false,
                                    // Synthetic JIR-R `BorrowView` carries the pointee type
                                    // directly; continue walking `vp` to validate its root.
                                    _ if matches!(
                                        self.def_kind(vp),
                                        Some(OpKind::BorrowView { .. })
                                    ) => {}
                                    _ => return false,
                                }
                            }
                        }
                    }
                    let mut local_index = false;
                    let mut local_inner_deref = false;
                    for (idx, step) in path.iter().enumerate() {
                        match step {
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                local_index = true;
                            }
                            Proj::Deref => {
                                if idx > 0 {
                                    local_inner_deref = true;
                                }
                                if local_index {
                                    return false;
                                }
                            }
                            Proj::Field { .. } | Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                        }
                    }
                    if local_index {
                        if crossed_outer_deref {
                            return false;
                        }
                        saw_index = true;
                    }
                    if local_inner_deref {
                        crossed_outer_deref = true;
                    }
                    match *root {
                        Root::Cell(_) => return saw_index,
                        Root::Value(v) => {
                            let vp = self.peel(v);
                            if matches!(self.def_kind(vp), Some(OpKind::RawView { .. })) {
                                return false;
                            }
                            if saw_index
                                && (root_is_concrete_ref
                                    || !matches!(path.first(), Some(Proj::Deref)))
                            {
                                return true;
                            }
                            cur = vp;
                        }
                    }
                }
                _ => return false,
            }
        }
        false
    }

    fn safe_store_pointee(
        &self,
        ptr: ValueId,
        val: ValueId,
        has_safe_place: bool,
    ) -> Option<TypeId> {
        let ptr_ty = self.func.values.get(ptr)?.ty;
        let val_ty = self.func.values.get(val)?.ty;
        if self.table.crosses_transparent_union(ptr_ty) {
            return None;
        }
        if let Some(TypeKind::Reference { pointee, .. }) =
            self.table.get(self.table.peeled(ptr_ty)).map(|d| &d.kind)
        {
            if !self.table.crosses_transparent_union(*pointee) {
                return Some(*pointee);
            }
            return None;
        }
        if has_safe_place
            && self.table.peeled(ptr_ty) == self.table.peeled(val_ty)
            && !matches!(
                self.table.get(self.table.peeled(ptr_ty)).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            )
        {
            return Some(ptr_ty);
        }
        None
    }

    fn mut_vec_header_borrow_tys(&self) -> &BTreeSet<TypeId> {
        self.mut_vec_header_borrow_tys.get_or_init(|| {
            let mut out = BTreeSet::new();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let (root, path) = match &op.kind {
                        OpKind::BorrowView {
                            root,
                            path,
                            mutable: true,
                        }
                        | OpKind::RawView { root, path, .. } => (root, path),
                        _ => continue,
                    };
                    let mut cur_ty = match *root {
                        Root::Cell(c) => self.func.cells.get(c).map(|d| d.ty),
                        Root::Value(v) => self.func.values.get(v).map(|d| d.ty),
                    };
                    for (idx, step) in path.iter().enumerate() {
                        if let Some(t) = cur_ty {
                            if is_global_vec_ty(self.table, t) && matches!(step, Proj::Field { .. })
                            {
                                out.insert(self.table.peeled(t));
                            }
                        }
                        cur_ty = match (cur_ty, step) {
                            (Some(t), Proj::Deref) => self.table.pointee(t).or_else(|| {
                                (idx == 0
                                    && matches!(
                                        *root,
                                        Root::Value(v)
                                            if matches!(
                                                self.def_kind(self.peel(v)),
                                                Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
                                            )
                                    ))
                                .then_some(t)
                            }),
                            (Some(_), Proj::Field { ty, .. }) => Some(*ty),
                            _ => None,
                        };
                    }
                }
            }
            out
        })
    }

    fn target_vec_has_mut_header_borrow(&self, target_vec_ty: Option<TypeId>) -> bool {
        let tys = self.mut_vec_header_borrow_tys();
        if tys.is_empty() {
            return false;
        }
        match target_vec_ty {
            Some(vty) => tys.contains(&self.table.peeled(vty)),
            None => true,
        }
    }

    fn ptr_targets_vec_header(&self, ptr: ValueId) -> bool {
        let mut cur = self.peel(ptr);
        for _ in 0..8 {
            let Some(OpKind::BorrowView { root, path, .. }) = self.def_kind(cur) else {
                return false;
            };
            let mut cur_ty = match *root {
                Root::Cell(c) => self.func.cells.get(c).map(|d| d.ty),
                Root::Value(v) => self.func.values.get(v).map(|d| d.ty),
            };
            for (idx, step) in path.iter().enumerate() {
                if let Some(t) = cur_ty {
                    if is_global_vec_ty(self.table, t) && matches!(step, Proj::Field { .. }) {
                        return true;
                    }
                }
                cur_ty = match (cur_ty, step) {
                    (Some(t), Proj::Deref) => self.table.pointee(t).or_else(|| {
                        (idx == 0
                            && matches!(
                                *root,
                                Root::Value(v)
                                    if matches!(
                                        self.def_kind(self.peel(v)),
                                        Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
                                    )
                            ))
                        .then_some(t)
                    }),
                    (Some(_), Proj::Field { ty, .. }) => Some(*ty),
                    _ => None,
                };
            }
            match *root {
                Root::Value(v) => cur = self.peel(v),
                Root::Cell(_) => return false,
            }
        }
        false
    }

    pub(super) fn established_polarities(
        &self,
        guard_block: RBlockId,
        cond: ValueId,
    ) -> Vec<GuardPolarity> {
        let mut out = Vec::new();
        let Some(block) = self.func.blocks.get(guard_block) else {
            return out;
        };
        for op in block.all_ops() {
            if let OpKind::Assert {
                cond: c, expected, ..
            } = &op.kind
            {
                if *c == cond {
                    out.push(GuardPolarity::Bool(*expected));
                }
            }
        }
        if guard_block.0 == 0 {
            return out;
        }
        let [pred] = self.cfg().preds[guard_block].as_slice() else {
            return out;
        };
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &self.func.blocks[*pred].term
        else {
            return out;
        };
        if *scrut != cond {
            return out;
        }
        let is_bool_scrut = matches!(
            self.table
                .get(self.table.peeled(*scrut_ty))
                .map(|d| &d.kind),
            Some(TypeKind::Bool)
        );
        let mut entering: Vec<Option<u128>> = cases
            .iter()
            .filter(|case| case.target.block == guard_block)
            .map(|case| Some(case.value))
            .collect();
        if default.block == guard_block {
            entering.push(None);
        }
        match entering.as_slice() {
            [Some(0)] => out.push(GuardPolarity::Bool(false)),
            [Some(1)] => out.push(GuardPolarity::Bool(true)),
            [None] if !cases.is_empty() && cases.iter().all(|case| case.value == 0) => {
                out.push(GuardPolarity::Bool(true));
            }
            [None]
                if is_bool_scrut
                    && !cases.is_empty()
                    && cases.iter().all(|case| case.value == 1) =>
            {
                out.push(GuardPolarity::Bool(false));
            }
            [Some(_)] => out.push(GuardPolarity::IntCase),
            [None] => out.push(GuardPolarity::IntDefault),
            _ => {}
        }
        out
    }

    pub(super) fn check_dominating_guard(
        &self,
        role: &'static str,
        guard: GuardSite,
        target_block: RBlockId,
    ) -> Result<Vec<GuardPolarity>, WitnessFailure> {
        if self.func.blocks.get(guard.block).is_none() {
            return Err(WitnessFailure::MissingBlock(guard.block));
        }
        let invalid = |detail| WitnessFailure::GuardInvalid {
            role,
            guard,
            detail,
        };
        if !self.cfg().doms.dominates(guard.block, target_block) {
            return Err(invalid("guard block does not dominate target block"));
        }
        let polarities = self.established_polarities(guard.block, guard.cond);
        if polarities.is_empty() {
            return Err(invalid("condition is not established at guard block"));
        }
        Ok(polarities)
    }
}

fn check_hash_capacity_check_elided(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    cap: ValueId,
    cap_hi: u128,
) -> Result<(), WitnessFailure> {
    const HASH_MAX_ITEMS_32: u128 = 0x2fff_ffff;
    let req = |ok: bool, msg| {
        ok.then_some(())
            .ok_or(WitnessFailure::HashCapacityCheck(msg))
    };
    if cx.func.blocks.get(block).is_none() {
        return Err(WitnessFailure::MissingBlock(block));
    }
    if (cap.0 as usize) >= cx.func.values.len() {
        return Err(WitnessFailure::OperandsOutOfRange);
    }
    let Some(bits) = cx.unsigned_bits(cap) else {
        return Err(WitnessFailure::HashCapacityCheck(
            "capacity operand is not an unsigned integer",
        ));
    };
    req(
        cap_hi <= HASH_MAX_ITEMS_32 && cap_hi <= width_max(bits),
        "claimed capacity upper bound exceeds 0x2fff_ffff or integer width",
    )?;
    req(
        !cx.const_unsigned(cap).is_some_and(|c| c > cap_hi),
        "constant capacity exceeds claimed cap_hi",
    )?;
    if cx
        .def_use()
        .param_site(cx.peel(cap))
        .is_some_and(|(b, _)| b.0 == 0)
    {
        req(
            witness_upper_bound_at(cx, arena_facts, block, cap)
                .is_some_and(|hi| hi <= HASH_MAX_ITEMS_32),
            "unconstrained entry parameter capacity is not proven <= 0x2fff_ffff",
        )?;
    }
    Ok(())
}

/// Checks algebraic polarity and operand validity for [`AnchoredWitness::AlignedPrefix`].
fn check_aligned_prefix(
    cx: &WitnessCheckCx<'_>,
    left: ValueId,
    right: ValueId,
    op: CmpOp,
    result: bool,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::AlignedPrefix(msg));
    let (Some(lb), Some(rb)) = (cx.unsigned_bits(left), cx.unsigned_bits(right)) else {
        return Err(WitnessFailure::AlignedPrefix(
            "operands are not unsigned integers",
        ));
    };
    req(lb == rb, "operand widths differ")?;
    let expected = match op {
        CmpOp::Le | CmpOp::Ge => true,
        CmpOp::Lt | CmpOp::Gt => false,
        CmpOp::Eq | CmpOp::Ne => {
            return Err(WitnessFailure::AlignedPrefix("unsupported comparison op"))
        }
    };
    req(expected == result, "polarity mismatch")?;
    for side in [left, right] {
        if let Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            r,
            ..
        }) = cx.def_kind(cx.peel(side))
        {
            if let Some(OpKind::Binary {
                op: BinaryOp::Rem,
                r: div,
                ..
            }) = cx.def_kind(cx.peel(*r))
            {
                req(
                    cx.const_unsigned(*div) != Some(0),
                    "remainder divisor is zero",
                )?;
            }
        }
    }
    Ok(())
}
