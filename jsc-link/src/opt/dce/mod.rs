//! `ast-dce` over JIR-R: constant switches, unreachable blocks, dead ops, trivial block params.
//!
//! Complements the SSA builder's `fold_runtime_checks` (which takes the decided edge of a
//! `SwitchInt` on a `RuntimeCheck` constant, eliminating dead check branches) by tidying up after
//! that fold and after partial escape analysis:
//!
//! 1. an integer comparison of two constants becomes a constant, an `Assert` whose constant
//!    condition says it can never fire is deleted, and a `Switch` on a constant scrutinee becomes a
//!    `Goto`;
//! 2. a block that immediately switches on the discriminant of its own parameter has every incoming
//!    edge whose argument's variant is statically known retargeted straight to the matching arm —
//!    the variant-per-path mechanism that lets the escape analysis scalarize an enum built under a
//!    condition and matched at the merge;
//! 3. blocks the entry no longer reaches are deleted and the rest renumbered densely;
//! 4. an op whose result is unused and whose [`crate::lower::fuse::Purity`] is `Const` or `Read`
//!    is deleted — never an `Effect` op, so a `Call`, a `Drop`, a store and a live `Assert` all
//!    stay, unless [`Options::pure_call`] vouches that a call's callee is pure;
//! 5. a block parameter whose incoming edges all pass one value (the parameter itself aside, so a
//!    loop-carried invariant counts) is replaced by that value; edges that pass the same constant
//!    *value* through different `Const` ops count as one value, materialized at the block's head.
//!
//! The rules run in that order and the whole thing iterates to a fixpoint, at most four times. Rule
//! 5 is what makes the escape analysis's optimistic per-field loop-header parameters affordable:
//! it adds one per field of every live object and this deletes the ones nothing varies.

mod checked_arith;
pub(crate) mod cleanup;
mod const_fold;
mod copy_elide;
pub(crate) mod jump_thread;
#[cfg(test)]
mod tests;

use rcgjs_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::repr::{Carrier, Dominators, Func, OpKind, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId, UnaryOp};
use crate::jir::types::{AdtKind, EnumTagLayout, TypeKind};
use crate::jir::TypeTable;

use super::cfg::Cfg;
use super::copy_elide::FreshOwnedTypeCache;
use super::witness::Witness;

/// The fixpoint bound. A round that changes nothing stops earlier.
const ROUNDS: usize = 4;

/// What the pass may do beyond its always-on floor.
///
/// Rules 1 and 3 — the constant folds, the settled asserts, and unreachable-block removal — run
/// unconditionally: they are the lane's reference-parity floor with the producer-baked baseline
/// text, which folded the same comparisons before its references were taken; a lane item that
/// kept them would reference panics the program no longer prepares. `RCGJS_JIR_PASSES` maps
/// `dce` to the deletions and the threading, and `constprop` to rule 5's constant-value merge.
#[derive(Clone, Copy, Default)]
pub struct Options<'a> {
    /// Disables rule 5's constant-value merge (leaving `constprop` out of `RCGJS_JIR_PASSES`).
    pub no_constant_params: bool,
    /// Disables the threading and the deletions (leaving `dce` out of `RCGJS_JIR_PASSES`).
    pub no_deletions: bool,
    /// Whether an unused-result `Call` may be deleted: the oracle says its callee never writes
    /// or observes anything (`Const`/`Read` purity from the effects summaries). `None` deletes
    /// no call, which is the pre-summary behavior.
    pub pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
}

/// Positive-polarity internal view of [`Options`], avoiding double negations across `opt::dce`.
#[derive(Clone, Copy)]
struct DcePolicy<'a> {
    fold_constant_params: bool,
    allow_deletions: bool,
    pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
}

/// Scoped knobs for speculative DCE runs (e.g. inline sizing probes) without changing [`Options`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DceScope {
    pub max_rounds: Option<usize>,
    pub skip_copy_elide: bool,
    pub skip_payload_merge: bool,
}

/// Per-subpass change summary returned by [`run_scoped_with`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DceRunOutcome {
    pub changed: bool,
    pub copy_elide_changed: bool,
    pub payload_merge_changed: bool,
}

impl<'a> Options<'a> {
    /// Constructs [`Options`] using positive-polarity flags.
    pub fn with_policy(
        fold_constant_params: bool,
        allow_deletions: bool,
        pure_call: Option<&'a dyn Fn(&RCallee) -> bool>,
    ) -> Self {
        Self {
            no_constant_params: !fold_constant_params,
            no_deletions: !allow_deletions,
            pure_call,
        }
    }

    fn policy(&self) -> DcePolicy<'a> {
        DcePolicy {
            fold_constant_params: !self.no_constant_params,
            allow_deletions: !self.no_deletions,
            pure_call: self.pure_call,
        }
    }
}

/// Classification of how a sub-pass modified the function, used to auto-invalidate [`CfgCache`]
/// whenever CFG edges or blocks changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use = "pass CfgMutation to CfgCache::record so CFG invalidation cannot be skipped"]
pub(crate) enum CfgMutation {
    Unchanged,
    OpsOnly,
    CfgChanged,
}

impl CfgMutation {
    pub(crate) const fn changed(self) -> bool {
        !matches!(self, Self::Unchanged)
    }

    pub(crate) const fn cfg_if(changed: bool) -> Self {
        if changed {
            Self::CfgChanged
        } else {
            Self::Unchanged
        }
    }
}

/// Lazily computed, CFG-invalidated cache of [`Cfg`] (wrapping [`Dominators`]) shared across
/// passes inside [`run_with`].
///
/// Passes that only inspect or rewrite ops, value types, block parameters, or edge arguments keep
/// the cache warm. Passes that may modify CFG edges or block membership return [`CfgMutation`] and
/// route it through [`CfgCache::record`] so invalidation cannot be forgotten.
pub(crate) struct CfgCache {
    cfg: Option<Cfg>,
}

impl CfgCache {
    pub(crate) fn new() -> Self {
        Self { cfg: None }
    }

    /// Returns the cached [`Cfg`], computing [`Cfg::of`] on first demand.
    pub(super) fn get(&mut self, func: &Func) -> &Cfg {
        self.cfg.get_or_insert_with(|| Cfg::of(func))
    }

    /// Returns the cached [`Dominators`], computing [`Cfg::of`] on first demand.
    pub(super) fn doms(&mut self, func: &Func) -> &Dominators {
        &self.get(func).doms
    }

    /// Returns the cached [`Cfg`] if already populated, without triggering computation.
    pub(super) fn get_cached(&self) -> Option<&Cfg> {
        self.cfg.as_ref()
    }

    /// Applies `mutation`, dropping the cached [`Cfg`] whenever edges or blocks changed, and
    /// returns whether the sub-pass made any change.
    pub(crate) fn record(&mut self, mutation: CfgMutation) -> bool {
        if matches!(mutation, CfgMutation::CfgChanged) {
            self.cfg = None;
        }
        mutation.changed()
    }
}

/// Compact single-pass bitflag summary of op and terminator kinds present in a [`Func`], used to
/// skip inapplicable sub-passes in [`run_with`] and [`prune_constant_cfg`] without rescanning IR.
#[derive(Clone, Copy, Default)]
pub(super) struct OpPresence(u32);

impl OpPresence {
    const DEREF: u32 = 1 << 0;
    const CONST_COMPOUND: u32 = 1 << 1;
    const DISCR: u32 = 1 << 2;
    const BITAND: u32 = 1 << 3;
    const BINARY: u32 = 1 << 4;
    const ADD_WITH_OVERFLOW: u32 = 1 << 5;
    const ASSERT: u32 = 1 << 6;
    const SWITCH: u32 = 1 << 7;
    const NON_ENTRY_PARAMS: u32 = 1 << 8;
    const COPY: u32 = 1 << 9;
    const PTR_ROUNDTRIP: u32 = 1 << 10;
    const AGGREGATE: u32 = 1 << 11;
    const VARIANT_FIELD: u32 = 1 << 12;
    const CELL_LOAD: u32 = 1 << 13;
    const CELL_STORE: u32 = 1 << 14;
    const MULTI_PTR_METADATA: u32 = 1 << 15;
    const PTR_METADATA: u32 = 1 << 16;
    const PTR_COERCION: u32 = 1 << 17;
    const INTRINSIC: u32 = 1 << 18;

    #[inline]
    pub(super) const fn has(self, flag: u32) -> bool {
        (self.0 & flag) != 0
    }

    pub(super) fn of(func: &Func) -> Self {
        let mut bits = 0u32;
        let mut ptr_meta_count = 0u8;
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id.0 != 0 && !block.params.is_empty() {
                bits |= Self::NON_ENTRY_PARAMS;
            }
            if matches!(block.term, RTerm::Switch { .. }) {
                bits |= Self::SWITCH;
            }
            for op in &block.plain_ops {
                match &op.kind {
                    OpKind::Deref(_) => bits |= Self::DEREF,
                    OpKind::Const(
                        ConstTree::Reference(_)
                        | ConstTree::ConstSlot { .. }
                        | ConstTree::Slice(_)
                        | ConstTree::Aggregate(_)
                        | ConstTree::Variant { .. },
                    ) => bits |= Self::CONST_COMPOUND,
                    OpKind::Discriminant(_) => bits |= Self::DISCR,
                    OpKind::Binary { op: bin_op, .. } => {
                        bits |= Self::BINARY;
                        match bin_op {
                            BinaryOp::BitAnd => bits |= Self::BITAND,
                            BinaryOp::AddWithOverflow => bits |= Self::ADD_WITH_OVERFLOW,
                            _ => {}
                        }
                    }
                    OpKind::Assert { .. } => bits |= Self::ASSERT,
                    OpKind::Copy(_) => bits |= Self::COPY,
                    OpKind::Cast {
                        kind:
                            kind
                            @ (CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerCoercion),
                        ..
                    } if op.result.is_some() => {
                        bits |= Self::PTR_ROUNDTRIP;
                        if matches!(kind, CastKind::PointerCoercion) {
                            bits |= Self::PTR_COERCION;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(_),
                        ..
                    } if op.result.is_some() => {
                        bits |= Self::PTR_ROUNDTRIP;
                    }
                    OpKind::Intrinsic { .. } => {
                        bits |= Self::INTRINSIC;
                    }
                    OpKind::Aggregate {
                        active_field: None, ..
                    } => bits |= Self::AGGREGATE,
                    OpKind::Field {
                        variant: Some(_), ..
                    } => bits |= Self::VARIANT_FIELD,
                    OpKind::CellLoad(_) => bits |= Self::CELL_LOAD,
                    OpKind::CellStore { .. } => bits |= Self::CELL_STORE,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        ..
                    } if op.result.is_some() => {
                        bits |= Self::PTR_METADATA;
                        if ptr_meta_count < 2 {
                            ptr_meta_count += 1;
                            if ptr_meta_count == 2 {
                                bits |= Self::MULTI_PTR_METADATA;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self(bits)
    }

    #[inline]
    pub(super) const fn has_discr(self) -> bool {
        self.has(Self::DISCR)
    }
}

/// Dense map of unpinned values built as a statically known enum variant `(TypeId, variant)`.
pub(super) struct BuiltUnpinned {
    by_val: IndexVec<ValueId, Option<(TypeId, u32)>>,
    any: bool,
}

impl BuiltUnpinned {
    #[inline]
    pub(super) const fn is_empty(&self) -> bool {
        !self.any
    }

    #[inline]
    pub(super) fn get(&self, v: ValueId) -> Option<(TypeId, u32)> {
        self.by_val.get(v).copied().flatten()
    }

    #[inline]
    pub(super) fn contains(&self, v: ValueId) -> bool {
        self.get(v).is_some()
    }
}

/// Lazily computed per-round facts (`OpPresence`, `pinned_values`, `built_unpinned`) shared across
/// DCE sub-passes and invalidated only when a sub-pass mutates `func`, alongside a `TypeTable`-keyed
/// [`FreshOwnedTypeCache`] reused across all rounds on the same immutable `TypeTable`.
pub(super) struct RoundCache {
    presence: Option<OpPresence>,
    pinned: Option<IndexVec<ValueId, bool>>,
    built: Option<BuiltUnpinned>,
    fresh_types: FreshOwnedTypeCache,
}

impl RoundCache {
    pub(super) fn new() -> Self {
        Self::with_fresh_cache(FreshOwnedTypeCache::default())
    }

    pub(super) fn with_fresh_cache(fresh_types: FreshOwnedTypeCache) -> Self {
        Self {
            presence: None,
            pinned: None,
            built: None,
            fresh_types,
        }
    }

    pub(super) fn into_fresh_cache(self) -> FreshOwnedTypeCache {
        self.fresh_types
    }

    pub(super) fn fresh_types(&mut self) -> &mut FreshOwnedTypeCache {
        &mut self.fresh_types
    }

    pub(super) fn invalidate(&mut self) {
        self.presence = None;
        self.pinned = None;
        self.built = None;
    }

    #[inline]
    pub(super) fn record(&mut self, changed: bool) -> bool {
        if changed {
            self.invalidate();
        }
        changed
    }

    #[inline]
    pub(super) fn presence(&mut self, func: &Func) -> OpPresence {
        *self.presence.get_or_insert_with(|| OpPresence::of(func))
    }

    pub(super) fn pinned(&mut self, func: &Func) -> &IndexVec<ValueId, bool> {
        self.pinned.get_or_insert_with(|| pinned_values(func))
    }

    pub(super) fn built(&mut self, func: &Func, table: &TypeTable) -> &BuiltUnpinned {
        let (_, built) = self.pinned_and_built(func, table);
        built
    }

    pub(super) fn pinned_and_built(
        &mut self,
        func: &Func,
        table: &TypeTable,
    ) -> (&IndexVec<ValueId, bool>, &BuiltUnpinned) {
        let pinned = self.pinned.get_or_insert_with(|| pinned_values(func));
        let built = self
            .built
            .get_or_insert_with(|| build_unpinned_from(func, table, pinned));
        (pinned, built)
    }
}

/// Always-on constant-CFG simplification used after compile-time `TypeId` folding so dead
/// type-specialized branches (`if TypeId::of::<A>() == TypeId::of::<B>()`) are pruned before
/// lowering and reachability in both `dev` and `release`.
pub(crate) fn prune_constant_cfg(func: &mut Func, table: &TypeTable) -> bool {
    let mut changed = false;
    let mut cfg = CfgCache::new();
    let mut cache = RoundCache::new();
    let mut witnesses = Vec::new();
    for _ in 0..ROUNDS {
        let mut round = false;
        let p = cache.presence(func);
        let can_fold_unsize_meta =
            p.has(OpPresence::PTR_METADATA) && p.has(OpPresence::PTR_COERCION);
        if p.has(OpPresence::BINARY) {
            round |= cache.record(const_fold::fold_constant_comparisons(
                func,
                table,
                &mut witnesses,
                can_fold_unsize_meta,
            ));
        } else if can_fold_unsize_meta {
            round |= cache.record(const_fold::fold_array_unsize_ptr_metadata(func, table));
        }
        if cache.presence(func).has(OpPresence::SWITCH) {
            let folded =
                const_fold::fold_constant_switches(func, table, &mut witnesses, &mut cache);
            round |= cache.record(cfg.record(folded));
        }
        round |= cache.record(cfg.record(jump_thread::remove_unreachable_blocks(func, &cfg)));
        if cache.presence(func).has(OpPresence::NON_ENTRY_PARAMS) {
            round |= cache.record(cleanup::remove_trivial_params(func, table, true));
        }
        changed |= round;
        if !round {
            break;
        }
    }
    cleanup::compact_values(func);
    changed
}

/// [`run_with`] under default options, discarding witnesses: the tests' spelling.
#[cfg(test)]
pub(crate) fn run(func: &mut Func, table: &TypeTable) -> bool {
    run_with(func, table, &Options::default(), &mut Vec::new())
}

/// Eliminates no-op `Intrinsic("forget")` ops and dead pure pointer/metadata intrinsics
/// (`offset`, `arith_offset`, `slice_get_unchecked`, `ptr_metadata`) in `plain_ops` so dead
/// wrapper structs (such as `core::array::from_fn`'s drop guard) and folded constant-array
/// pointer chains are swept by `remove_dead_ops` in the same DCE round.
fn sweep_pure_intrinsics(func: &mut Func, table: &TypeTable, interns: &Interns) -> bool {
    let mut has_dead_check = false;
    let mut changed = false;
    for block in &mut func.blocks {
        let mut drop_indices: Vec<usize> = Vec::new();
        for (idx, op) in block.plain_ops.iter_mut().enumerate() {
            let OpKind::Intrinsic { name, .. } = &op.kind else {
                continue;
            };
            match interns.str(*name) {
                Some("forget") => match op.result {
                    None => {
                        drop_indices.push(idx);
                        changed = true;
                    }
                    Some(res) => {
                        let res_def = func.values[res];
                        if res_def.carrier == Carrier::Baseline && table.is_zst(res_def.ty) {
                            op.kind = OpKind::Const(ConstTree::Unit);
                            changed = true;
                        }
                    }
                },
                Some("offset" | "arith_offset" | "slice_get_unchecked" | "ptr_metadata") => {
                    has_dead_check = true;
                }
                _ => {}
            }
        }
        for idx in drop_indices.into_iter().rev() {
            block.plain_ops.remove(idx);
        }
    }
    if !has_dead_check {
        return changed;
    }

    let mut used: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if let Some(slot) = used.get_mut(v) {
                    *slot = true;
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = used.get_mut(v) {
                *slot = true;
            }
        });
    }
    for block in &mut func.blocks {
        let before = block.plain_ops.len();
        block.plain_ops.retain(|op| {
            let OpKind::Intrinsic { name, .. } = &op.kind else {
                return true;
            };
            if !matches!(
                interns.str(*name),
                Some("offset" | "arith_offset" | "slice_get_unchecked" | "ptr_metadata")
            ) {
                return true;
            }
            op.result
                .is_some_and(|r| used.get(r).copied().unwrap_or(true))
        });
        changed |= block.plain_ops.len() != before;
    }
    changed
}

/// Runs `ast-dce` with pass options and a witness log for the rewrites that carry one.
pub fn run_with(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    witnesses: &mut Vec<Witness>,
) -> bool {
    let mut fresh_cache = FreshOwnedTypeCache::default();
    run_scoped_with_interns(
        func,
        table,
        None,
        options,
        DceScope::default(),
        &mut fresh_cache,
        witnesses,
    )
    .changed
}

/// Runs `ast-dce` with [`Interns`] access enabled for intrinsic-aware promoted constant folding
/// (`volatile_load`/`read_via_copy`/`offset`/`slice_get_unchecked`) and no-op `forget` sweeping.
pub fn run_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    options: &Options<'_>,
    witnesses: &mut Vec<Witness>,
) -> bool {
    let mut fresh_cache = FreshOwnedTypeCache::default();
    run_scoped_with_interns(
        func,
        table,
        Some(interns),
        options,
        DceScope::default(),
        &mut fresh_cache,
        witnesses,
    )
    .changed
}

/// Runs `ast-dce` with scoped round/sub-pass bounds and a caller-reusable [`FreshOwnedTypeCache`]
/// tied to `table`.
pub(crate) fn run_scoped_with(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    scope: DceScope,
    fresh_cache: &mut FreshOwnedTypeCache,
    witnesses: &mut Vec<Witness>,
) -> DceRunOutcome {
    run_scoped_with_interns(func, table, None, options, scope, fresh_cache, witnesses)
}

pub(crate) fn run_scoped_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    options: &Options<'_>,
    scope: DceScope,
    fresh_cache: &mut FreshOwnedTypeCache,
    witnesses: &mut Vec<Witness>,
) -> DceRunOutcome {
    let policy = options.policy();
    let mut cache = RoundCache::with_fresh_cache(std::mem::take(fresh_cache));
    let mut changed =
        if policy.allow_deletions && cache.presence(func).has(OpPresence::ADD_WITH_OVERFLOW) {
            cache.record(checked_arith::split_unsigned_checked_adds(func, table))
        } else {
            false
        };
    let mut copy_elide_changed = false;
    let mut payload_merge_changed = false;
    let mut cfg = CfgCache::new();
    let max_rounds = scope.max_rounds.unwrap_or(ROUNDS);
    for _ in 0..max_rounds {
        let mut round = false;
        if policy.allow_deletions {
            let p = cache.presence(func);
            if p.has(OpPresence::CONST_COMPOUND)
                && (p.has(OpPresence::DEREF) || (interns.is_some() && p.has(OpPresence::INTRINSIC)))
            {
                round |= cache.record(const_fold::fold_const_ref_derefs(func, table, interns));
            }
            if cache.presence(func).has(OpPresence::DISCR) {
                let step = const_fold::fold_constant_discriminants(func, table, &mut cache);
                round |= cache.record(step);
            }
            if !func.cells.is_empty() {
                let p = cache.presence(func);
                if p.has(OpPresence::CELL_LOAD) && p.has(OpPresence::CELL_STORE) {
                    round |= cache.record(copy_elide::forward_single_store_cells(
                        func, table, &mut cfg,
                    ));
                }
            }
            if cache.presence(func).has(OpPresence::PTR_ROUNDTRIP) {
                round |= cache.record(copy_elide::elide_ref_raw_roundtrips(func, table, &mut cfg));
            }
            if cache.presence(func).has(OpPresence::BITAND) {
                let step = const_fold::fold_bitand_and_aligned_ptrs(func, table, &mut cache);
                round |= cache.record(step);
            }
        }
        let p = cache.presence(func);
        let can_fold_unsize_meta =
            p.has(OpPresence::PTR_METADATA) && p.has(OpPresence::PTR_COERCION);
        if p.has(OpPresence::BINARY) {
            round |= cache.record(const_fold::fold_constant_comparisons(
                func,
                table,
                witnesses,
                can_fold_unsize_meta,
            ));
        } else if can_fold_unsize_meta {
            round |= cache.record(const_fold::fold_array_unsize_ptr_metadata(func, table));
        }
        if policy.allow_deletions {
            if cache.presence(func).has(OpPresence::ADD_WITH_OVERFLOW) {
                round |= cache.record(checked_arith::fold_signed_lt_step_overflow(
                    func, table, &mut cfg,
                ));
            }
            if !scope.skip_copy_elide && cache.presence(func).has(OpPresence::COPY) {
                let step =
                    copy_elide::elide_redundant_copies(func, table, &mut cfg, cache.fresh_types());
                copy_elide_changed |= step;
                round |= cache.record(step);
            }
            if cache.presence(func).has(OpPresence::MULTI_PTR_METADATA) {
                round |= cache.record(copy_elide::cse_ptr_metadata(func, table, &mut cfg));
            }
        }
        if cache.presence(func).has(OpPresence::ASSERT) {
            round |= cache.record(const_fold::remove_settled_asserts(func));
        }
        if cache.presence(func).has(OpPresence::SWITCH) {
            let folded = const_fold::fold_constant_switches(func, table, witnesses, &mut cache);
            round |= cache.record(cfg.record(folded));
        }
        if policy.allow_deletions {
            let p = cache.presence(func);
            if p.has(OpPresence::SWITCH)
                && p.has(OpPresence::NON_ENTRY_PARAMS)
                && p.has(OpPresence::DISCR)
            {
                let step = jump_thread::thread_variant_switches(
                    func, table, witnesses, &mut cfg, &mut cache,
                );
                round |= cache.record(step);
            }
            if !scope.skip_payload_merge {
                let p = cache.presence(func);
                if p.has(OpPresence::NON_ENTRY_PARAMS)
                    && p.has(OpPresence::AGGREGATE)
                    && p.has(OpPresence::VARIANT_FIELD)
                {
                    let step = jump_thread::split_payload_merges(func, table, &mut cfg, &mut cache);
                    payload_merge_changed |= step;
                    round |= cache.record(step);
                }
            }
        }
        round |= cache.record(cfg.record(jump_thread::remove_unreachable_blocks(func, &cfg)));
        if policy.allow_deletions {
            if let Some(interns) = interns {
                if cache.presence(func).has(OpPresence::INTRINSIC) {
                    round |= cache.record(sweep_pure_intrinsics(func, table, interns));
                }
            }
            round |= cache.record(cleanup::remove_dead_ops(func, policy.pure_call));
            if cache.presence(func).has(OpPresence::NON_ENTRY_PARAMS) {
                round |= cache.record(cleanup::remove_trivial_params(
                    func,
                    table,
                    policy.fold_constant_params,
                ));
            }
        }
        changed |= round;
        if !round {
            break;
        }
    }
    *fresh_cache = cache.into_fresh_cache();
    cleanup::compact_values(func);
    DceRunOutcome {
        changed,
        copy_elide_changed,
        payload_merge_changed,
    }
}

/// `bits` read as a signed integer of `width` bits, sign-extended to `i128`.
pub(super) fn signed_value(bits: u128, width: u32) -> i128 {
    if width == 0 || width >= 128 {
        return bits as i128;
    }
    let shift = 128 - width;
    ((bits << shift) as i128) >> shift
}

/// The values built as one statically known enum variant whose variant nothing can change behind
/// the ssa name: defined by an enum `Aggregate` or a variant/aggregate `Const` tree, on the
/// baseline carrier, and never used outside `Discriminant`/`Field`/`Copy`/edge arguments (a
/// borrow, a store, a call or a drop lets the storage be rewritten, so such a use pins the
/// value). A fieldless variant (`None`) is built as a `Const` tree rather than an `Aggregate`,
/// and the escape analysis's parameter rule already reads both forms.
///
/// Both the jump-threading and the constant-switch fold read a value's discriminant off this map.
pub(super) fn pinned_values(func: &Func) -> IndexVec<ValueId, bool> {
    let mut pinned: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    for (id, def) in func.values.iter_enumerated() {
        if def.carrier != Carrier::Baseline {
            pinned[id] = true;
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            if matches!(
                op.kind,
                OpKind::Discriminant(_) | OpKind::Field { .. } | OpKind::Copy(_)
            ) {
                continue;
            }
            op.kind.for_each_use(|v| {
                pinned[v] = true;
            });
        }
    }
    pinned
}

fn build_unpinned_from(
    func: &Func,
    table: &TypeTable,
    pinned: &IndexVec<ValueId, bool>,
) -> BuiltUnpinned {
    let mut by_val: IndexVec<ValueId, Option<(TypeId, u32)>> =
        IndexVec::from_elem(None, func.values.len());
    let mut any = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else {
                continue;
            };
            if pinned[result] {
                continue;
            }
            let ty = func.values[result].ty;
            let variant = match &op.kind {
                OpKind::Aggregate { variant, .. } => *variant,
                OpKind::Const(ConstTree::Variant { variant, .. })
                    if table.transparent_field(ty).is_none() =>
                {
                    *variant
                }
                OpKind::Const(ConstTree::Aggregate(_)) => 0,
                // A niche-encoded fieldless constant — `None` of `Option<&T>` — is a scalar
                // whose bit pattern names the variant, the same decode the printer spells.
                OpKind::Const(ConstTree::Scalar { bits, .. })
                    if table.transparent_field(ty).is_none() =>
                {
                    match scalar_variant(table, ty, *bits) {
                        Some(variant) => variant,
                        None => continue,
                    }
                }
                _ => continue,
            };
            by_val[result] = Some((ty, variant));
            any = true;
        }
    }
    BuiltUnpinned { by_val, any }
}

/// The variant a scalar constant at enum type names: the variant whose direct tag is the bit
/// pattern, or the niche decode — the same rules `lower/js/constant.rs::scalar_expr` prints by.
/// `None` for a non-enum type or a bit pattern no variant owns.
fn scalar_variant(table: &TypeTable, ty: TypeId, bits: u128) -> Option<u32> {
    let peeled = table.peeled(ty);
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum {
            variants,
            tag_layout,
            ..
        },
        ..
    }) = table.get(peeled).map(|descriptor| &descriptor.kind)
    else {
        return None;
    };
    match tag_layout {
        EnumTagLayout::Niche(niche) => Some(crate::lower::js::value::niche_variant(
            table, variants, niche, bits,
        )),
        EnumTagLayout::Direct(width) => variants
            .iter()
            .position(|variant| width.truncate(variant.logical_discr as u128) == bits)
            .map(|position| position as u32),
        EnumTagLayout::None => None,
    }
}

/// Rewrites every use of a value in `map` to what it maps to.
pub(super) fn substitute(func: &mut Func, map: &IndexVec<ValueId, Option<ValueId>>) {
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            if let Some(new) = map.get(*v).copied().flatten() {
                *v = new;
            }
        });
    }
}

#[cfg(test)]
mod scoped_tests {
    use std::num::NonZeroU64;

    use rcgjs_object::jir::interns::StrId;
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use rcgjs_object::jir::types::{
        AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        TypeDescriptor,
    };

    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::FuncBuilder;

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. } | TypeKind::Adt { .. });
        let needs_clone = is_indirect;
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        );
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone,
                crosses_transparent_union: false,
                transparent: None,
                peeled: tid,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn ptr_metadata_folds_without_binary_ops_and_dce_scope_controls_subpasses() {
        let mut tbl = TypeTable::new();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let arr_ty = TypeId(3);
        let ref_arr_ty = TypeId(4);
        let slice_ty = TypeId(5);
        let ref_slice_ty = TypeId(6);
        let pair_ty = TypeId(7);

        tbl.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        tbl.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        tbl.insert(mk_desc(
            3,
            TypeKind::Array {
                element: u8_ty,
                length: 16,
            },
            16,
        ));
        tbl.insert(mk_desc(
            4,
            TypeKind::Reference {
                pointee: arr_ty,
                mutable: false,
            },
            4,
        ));
        let mut slice_desc = mk_desc(5, TypeKind::Slice(u8_ty), 0);
        slice_desc.layout = LayoutFacts::unknown(false);
        tbl.insert(slice_desc);
        tbl.insert(mk_desc(
            6,
            TypeKind::Reference {
                pointee: slice_ty,
                mutable: false,
            },
            8,
        ));
        tbl.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 7,
                },
                args: Vec::new(),
                meta: AdtMeta::default(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: usize_ty,
                        offset: 0,
                    }],
                },
            },
            4,
        ));

        // 1. Unary-only function (zero `OpKind::Binary` ops): `PtrMetadata` of array-unsize
        //    coercion must fold in both `run_with` and `prune_constant_cfg`.
        let build_unary_only = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![ref_arr_ty],
                    result: usize_ty,
                },
            );
            let p = b.param(ref_arr_ty, OriginId(0));
            let slice = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p,
                    from: ref_arr_ty,
                    to: ref_slice_ty,
                },
                ref_slice_ty,
                OriginId(0),
            );
            let len = b.op(
                FuncBuilder::ENTRY,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: ref_slice_ty,
                },
                usize_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
            b.finish()
        };

        let mut f_run = build_unary_only();
        assert!(!OpPresence::of(&f_run).has(OpPresence::BINARY));
        assert!(OpPresence::of(&f_run).has(OpPresence::PTR_METADATA));
        assert!(run_with(
            &mut f_run,
            &tbl,
            &Options::default(),
            &mut Vec::new()
        ));
        f_run.verify(&tbl).expect("folded unary-only func verifies");
        assert!(f_run.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 })
            )
        }));

        let mut f_prune = build_unary_only();
        assert!(prune_constant_cfg(&mut f_prune, &tbl));
        f_prune
            .verify(&tbl)
            .expect("pruned unary-only func verifies");
        assert!(f_prune.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 })
            )));

        // 2. `DceScope::skip_copy_elide` skips copy elision while reusing `FreshOwnedTypeCache`.
        let build_fresh_copy = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![usize_ty],
                    result: pair_ty,
                },
            );
            let x = b.param(usize_ty, OriginId(0));
            let agg = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: pair_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                pair_ty,
                OriginId(0),
            );
            let cp = b.op(FuncBuilder::ENTRY, OpKind::Copy(agg), pair_ty, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cp)));
            b.finish()
        };

        let mut fresh_cache = FreshOwnedTypeCache::default();
        let mut f_skip = build_fresh_copy();
        let skipped = run_scoped_with(
            &mut f_skip,
            &tbl,
            &Options::default(),
            DceScope {
                max_rounds: Some(2),
                skip_copy_elide: true,
                skip_payload_merge: true,
            },
            &mut fresh_cache,
            &mut Vec::new(),
        );
        assert!(!skipped.copy_elide_changed);
        assert!(f_skip.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Copy(_))));

        let mut f_full = build_fresh_copy();
        let full = run_scoped_with(
            &mut f_full,
            &tbl,
            &Options::default(),
            DceScope {
                max_rounds: Some(2),
                skip_copy_elide: false,
                skip_payload_merge: false,
            },
            &mut fresh_cache,
            &mut Vec::new(),
        );
        assert!(full.copy_elide_changed);
        assert!(!f_full.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Copy(_))));
    }
}
