//! `ast-dce` over JIR-R: constant switches, unreachable blocks, dead ops, trivial block params.
//!
//! The JIR half of v1's `optimizer.rs`. The other half of the pass is already wired: the SSA
//! builder's `fold_runtime_checks` takes the decided edge of a `SwitchInt` on a `RuntimeCheck`
//! constant, which is what removes v1's 135 `if (false)` bodies from `core-tests/14_str`. This
//! module is what tidies up after that fold and after the escape analysis:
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

use std::collections::BTreeMap;

use rcgjs_object::index_vec::IndexVec;

use crate::jir::repr::{Carrier, Dominators, Func, OpKind, RCallee, ValueId};
use crate::jir::semantic::{ConstTree, TypeId};
use crate::jir::types::{AdtKind, EnumTagLayout, TypeKind};
use crate::jir::TypeTable;

use super::cfg::Cfg;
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

/// Always-on constant-CFG simplification used after compile-time `TypeId` folding so dead
/// type-specialized branches (`if TypeId::of::<A>() == TypeId::of::<B>()`) are pruned before
/// lowering and reachability in both `dev` and `release`.
pub(crate) fn prune_constant_cfg(func: &mut Func, table: &TypeTable) -> bool {
    let mut changed = false;
    let mut cfg = CfgCache::new();
    let mut witnesses = Vec::new();
    for _ in 0..ROUNDS {
        let mut round = false;
        round |= const_fold::fold_constant_comparisons(func, table, &mut witnesses);
        round |= cfg.record(const_fold::fold_constant_switches(
            func,
            table,
            &mut witnesses,
        ));
        round |= cfg.record(jump_thread::remove_unreachable_blocks(func, &cfg));
        round |= cleanup::remove_trivial_params(func, table, true);
        changed |= round;
        if !round {
            break;
        }
    }
    if changed || cleanup::has_orphaned_values(func) {
        cleanup::compact_values(func);
    }
    changed
}

/// [`run_with`] under default options, discarding witnesses: the tests' spelling.
#[cfg(test)]
pub(crate) fn run(func: &mut Func, table: &TypeTable) -> bool {
    run_with(func, table, &Options::default(), &mut Vec::new())
}

/// Runs `ast-dce` with pass options and a witness log for the rewrites that carry one.
pub fn run_with(
    func: &mut Func,
    table: &TypeTable,
    options: &Options<'_>,
    witnesses: &mut Vec<Witness>,
) -> bool {
    let policy = options.policy();
    let mut changed = if policy.allow_deletions {
        checked_arith::split_unsigned_checked_adds(func, table)
    } else {
        false
    };
    let mut cfg = CfgCache::new();
    for _ in 0..ROUNDS {
        let mut round = false;
        if policy.allow_deletions {
            round |= const_fold::fold_const_ref_derefs(func, table);
            round |= const_fold::fold_constant_discriminants(func, table);
            round |= copy_elide::forward_single_store_cells(func, table, &mut cfg);
            round |= copy_elide::elide_ref_raw_roundtrips(func, table, &mut cfg);
            round |= const_fold::fold_bitand_and_aligned_ptrs(func, table);
        }
        round |= const_fold::fold_constant_comparisons(func, table, witnesses);
        if policy.allow_deletions {
            round |= checked_arith::fold_signed_lt_step_overflow(func, table, &mut cfg);
            round |= copy_elide::elide_redundant_copies(func, table, &mut cfg);
            round |= copy_elide::cse_ptr_metadata(func, table, &mut cfg);
        }
        round |= const_fold::remove_settled_asserts(func);
        round |= cfg.record(const_fold::fold_constant_switches(func, table, witnesses));
        if policy.allow_deletions {
            round |= jump_thread::thread_variant_switches(func, table, witnesses, &mut cfg);
            round |= jump_thread::split_payload_merges(func, table, &mut cfg);
        }
        round |= cfg.record(jump_thread::remove_unreachable_blocks(func, &cfg));
        if policy.allow_deletions {
            round |= cleanup::remove_dead_ops(func, policy.pure_call);
            round |= cleanup::remove_trivial_params(func, table, policy.fold_constant_params);
        }
        changed |= round;
        if !round {
            break;
        }
    }
    if changed || cleanup::has_orphaned_values(func) {
        cleanup::compact_values(func);
    }
    changed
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

pub(super) fn built_unpinned(func: &Func, table: &TypeTable) -> BTreeMap<ValueId, (TypeId, u32)> {
    let pinned = pinned_values(func);
    let mut built: BTreeMap<ValueId, (TypeId, u32)> = BTreeMap::new();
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
            built.insert(result, (ty, variant));
        }
    }
    built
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
pub(super) fn substitute(func: &mut Func, map: &BTreeMap<ValueId, ValueId>) {
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            if let Some(&new) = map.get(v) {
                *v = new;
            }
        });
    }
}
