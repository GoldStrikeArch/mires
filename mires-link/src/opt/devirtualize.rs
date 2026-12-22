//! Devirtualization (local constant-target resolution + closed-world CHA + multi-target SSA PIC):
//!
//! Four shapes:
//!
//! * a [`RCallee::Indirect`] call whose function operand traces through `Copy`/`Move` to a constant
//!   function reference ([`ConstTree::Global`] at offset 0) or `ReifyFnPointer` coercion;
//! * a [`RCallee::Virtual`] call whose receiver traces through `Copy`/`Move`/`Subtype`/reborrow
//!   `BorrowView([Deref])` to the unsizing [`OpKind::Cast`] of a plain reference, so the vtable is
//!   the compile-time constant of one concrete type (supporting cross-crate targets by interning
//!   missing target names into the caller's shared [`Interns`] universe);
//! * closed-world monomorphic CHA for [`RCallee::Virtual`] and [`DropGlue::Dynamic`] when all live
//!   vtables for a closed principal collapse to one concrete target (or all-`None` no-op drop);
//! * multi-target or open-world guarded SSA PIC (`1..=4` live vtables, gated on
//!   [`DevirtConfig::ssa_pic`]): extracts `data = OpKind::Deref(fat)` and branches on
//!   [`OpKind::VtableEq`] into direct calls (or empty no-op blocks for `drop_in_place == None`),
//!   making the last arm unconditional in closed worlds (`complete == true`) and retaining the
//!   original virtual/dynamic dispatch in `default` when open (`complete == false`).
//!
//! Every CHA/PIC rewrite records [`VtablePicGuard`] entries verified against `Body::Vtable`
//! when `MIRES_WITNESS_CHECK` is active, and applies transactionally via
//! [`VerifiedFunc::apply_checked_with_interns`] and [`WitnessedPass`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, CallLikeThrowingOpKind, Carrier, Decision, Func, FuncStage, InvokeOp, Op, OpKind,
    Proj, RBlock, RBlockId, RCallee, RTerm, Root, SwitchCase, ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, GlobalReference,
    HostPayload, ItemId, TypeId, UnaryOp, VtableMethod,
};
use crate::jir::types::{AdtKind, FieldIdx, TypeKind, TypeTable};
use crate::jir::NonEmpty;
use crate::lower::js::unsize::VtableIndex;
use crate::ptr_key::{InternsKey, TypeTableKey};

use super::cfg::{Cfg, DefUse};
use super::tx::{Evidence, WitnessProof};
use super::witness::{self, VtablePicGuard, WitnessedPass};

/// Maximum number of distinct live vtables emitted as guarded PIC arms at one call/drop site.
pub(crate) const MAX_PIC_TARGETS: usize = 4;

/// Maximum live vtables collected per trait principal before per-site signature filtering
/// (e.g. `FnMut` shared across unrelated closure signatures).
pub(crate) const MAX_CHA_COLLECT_VTABLES: usize = 32;

/// Budget caps preventing SSA PIC block splitting from inflating huge callers across rounds.
const MAX_PIC_CALLER_BLOCKS: usize = 400;
const MAX_PIC_CALLER_OPS: usize = 3_000;
const MAX_PIC_CHECKS_PER_CALLER: usize = 8;
const MAX_NON_LOOP_PIC_CHECKS_PER_CALLER: usize = 4;
const MAX_MULTI_ARM_OPEN_PIC_CALLER_BLOCKS: usize = 64;
const MAX_MULTI_ARM_OPEN_PIC_CALLER_OPS: usize = 250;

/// Policy knobs for [`run_with_config`] and [`run_with_world_and_config`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DevirtConfig {
    /// Emit multi-target (2..=4) and open-world guarded (1..=4) SSA PIC (`OpKind::VtableEq`) for
    /// virtual calls and dynamic drops (`Profile::ReleaseSpeed`).
    pub ssa_pic: bool,
}

/// What the pass did, for the sidecar's `devirt` block.
#[derive(Clone, Debug, Default)]
pub struct DevirtStats {
    /// Call or dynamic-drop sites rewritten to direct calls, no-op drops, or SSA PIC.
    pub applied: u32,
    /// The functions that changed.
    pub items: BTreeSet<JsName>,
    /// Number of [`VtablePicGuard`] entries recorded across candidate rewrites.
    pub witnesses_recorded: u32,
    /// Number of candidate callers rolled back by witness failure.
    pub witnesses_failed: u32,
}

/// How a planned rewrite spells a link/vtable symbol name in the caller's [`Interns`].
#[derive(Clone)]
enum TargetName {
    Existing(StrId),
    Intern(String),
}

/// How a planned direct rewrite updates `args[0]` (the receiver).
#[derive(Clone, Copy)]
enum ReceiverRewrite {
    /// Indirect call: leave arguments unchanged.
    Keep,
    /// Known-cast virtual call: replace `args[0]` with the traced thin reference.
    ReplaceThin(ValueId),
    /// Closed-world CHA virtual call: insert `data = OpKind::Deref(fat)` (`ty = dyn_ty`, which
    /// lowers directly to `fat.$p`) right before the call and pass `data` as `args[0]`.
    DerefDyn { fat: ValueId, dyn_ty: TypeId },
}

/// Sequence guaranteed at compile time to carry at least two elements (`first`, `second`, and
/// zero or more `rest`), eliminating `len >= 2` guards and `.last().expect(...)` indexing.
#[derive(Clone, Debug, Eq, PartialEq)]
struct AtLeastTwo<T> {
    first: T,
    second: T,
    rest: Vec<T>,
}

impl<T> AtLeastTwo<T> {
    fn from_vec(vec: Vec<T>) -> Option<Self> {
        let mut iter = vec.into_iter();
        let first = iter.next()?;
        let second = iter.next()?;
        Some(Self {
            first,
            second,
            rest: iter.collect(),
        })
    }

    fn map<U>(self, mut f: impl FnMut(T) -> U) -> AtLeastTwo<U> {
        AtLeastTwo {
            first: f(self.first),
            second: f(self.second),
            rest: self.rest.into_iter().map(f).collect(),
        }
    }

    fn map_ref<U>(&self, mut f: impl FnMut(&T) -> U) -> AtLeastTwo<U> {
        AtLeastTwo {
            first: f(&self.first),
            second: f(&self.second),
            rest: self.rest.iter().map(f).collect(),
        }
    }

    /// Splits into `(checked_prefix, last_default)` where `checked_prefix` yields at least one
    /// element and `last_default` is the final element.
    fn split_last(&self) -> (impl Iterator<Item = &T>, &T) {
        match self.rest.split_last() {
            Some((last, middle)) => (
                Some(&self.first)
                    .into_iter()
                    .chain(Some(&self.second))
                    .chain(middle.iter()),
                last,
            ),
            None => (
                Some(&self.first).into_iter().chain(None).chain([].iter()),
                &self.second,
            ),
        }
    }
}

/// Dispatch mode and arm sequence for an SSA PIC rewrite.
///
/// Couples exhaustiveness with arm-count proof: exhaustive PICs carry [`AtLeastTwo`] arms (the
/// last arm becomes the unconditional `default`), while open-world guarded PICs carry [`NonEmpty`]
/// arms (every arm is checked before falling back to the original virtual/dynamic dispatch).
enum PicArms<A> {
    Exhaustive(AtLeastTwo<A>),
    Open(NonEmpty<A>),
}

impl<A> PicArms<A> {
    fn map<B>(self, mut f: impl FnMut(A) -> B) -> PicArms<B> {
        match self {
            Self::Exhaustive(arms) => PicArms::Exhaustive(arms.map(f)),
            Self::Open(arms) => PicArms::Open(NonEmpty::new(
                f(arms.first),
                arms.rest.into_iter().map(f).collect(),
            )),
        }
    }
}

/// One grouped dispatch arm in a virtual-call SSA PIC.
struct PicVirtualArm<N> {
    vtables: Vec<N>,
    item: ItemId,
    target: N,
}

/// One grouped dispatch arm in a dynamic-drop SSA PIC (`target == None` means no-op drop).
struct PicDropArm<N> {
    vtables: Vec<N>,
    target: Option<(ItemId, N)>,
}

/// One devirtualization rewrite, parameterized by symbol representation (`TargetName` while
/// planning, `StrId` after cross-crate interning).
enum DevirtRewrite<N> {
    DirectCall {
        block: RBlockId,
        op: usize,
        item: ItemId,
        target: N,
        receiver: ReceiverRewrite,
        witnesses: Vec<VtablePicGuard>,
    },
    NoopDynamicDrop {
        block: RBlockId,
        op: usize,
        witnesses: Vec<VtablePicGuard>,
    },
    DirectDynamicDrop {
        block: RBlockId,
        op: usize,
        fat: ValueId,
        dyn_ty: TypeId,
        item: ItemId,
        target: N,
        witnesses: Vec<VtablePicGuard>,
    },
    PicVirtual {
        block: RBlockId,
        op: usize,
        fat: ValueId,
        dyn_ty: TypeId,
        bool_ty: TypeId,
        arms: PicArms<PicVirtualArm<N>>,
        witnesses: Vec<VtablePicGuard>,
    },
    PicDynamicDrop {
        block: RBlockId,
        op: usize,
        fat: ValueId,
        dyn_ty: TypeId,
        bool_ty: TypeId,
        arms: PicArms<PicDropArm<N>>,
        witnesses: Vec<VtablePicGuard>,
    },
}

impl<N> DevirtRewrite<N> {
    fn map_syms<M>(self, mut f: impl FnMut(N) -> M) -> DevirtRewrite<M> {
        match self {
            Self::DirectCall {
                block,
                op,
                item,
                target,
                receiver,
                witnesses,
            } => DevirtRewrite::DirectCall {
                block,
                op,
                item,
                target: f(target),
                receiver,
                witnesses,
            },
            Self::NoopDynamicDrop {
                block,
                op,
                witnesses,
            } => DevirtRewrite::NoopDynamicDrop {
                block,
                op,
                witnesses,
            },
            Self::DirectDynamicDrop {
                block,
                op,
                fat,
                dyn_ty,
                item,
                target,
                witnesses,
            } => DevirtRewrite::DirectDynamicDrop {
                block,
                op,
                fat,
                dyn_ty,
                item,
                target: f(target),
                witnesses,
            },
            Self::PicVirtual {
                block,
                op,
                fat,
                dyn_ty,
                bool_ty,
                arms,
                witnesses,
            } => DevirtRewrite::PicVirtual {
                block,
                op,
                fat,
                dyn_ty,
                bool_ty,
                arms: arms.map(|arm| PicVirtualArm {
                    vtables: arm.vtables.into_iter().map(&mut f).collect(),
                    item: arm.item,
                    target: f(arm.target),
                }),
                witnesses,
            },
            Self::PicDynamicDrop {
                block,
                op,
                fat,
                dyn_ty,
                bool_ty,
                arms,
                witnesses,
            } => DevirtRewrite::PicDynamicDrop {
                block,
                op,
                fat,
                dyn_ty,
                bool_ty,
                arms: arms.map(|arm| PicDropArm {
                    vtables: arm.vtables.into_iter().map(&mut f).collect(),
                    target: arm.target.map(|(item, sym)| (item, f(sym))),
                }),
                witnesses,
            },
        }
    }

    fn witnesses(&self) -> &[VtablePicGuard] {
        match self {
            Self::DirectCall { witnesses, .. }
            | Self::NoopDynamicDrop { witnesses, .. }
            | Self::DirectDynamicDrop { witnesses, .. }
            | Self::PicVirtual { witnesses, .. }
            | Self::PicDynamicDrop { witnesses, .. } => witnesses,
        }
    }
}

type PlannedRewrite = DevirtRewrite<TargetName>;
type ResolvedRewrite = DevirtRewrite<StrId>;

/// Live vtable summary for one `dyn Trait` principal in the linked program.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ChaTargets {
    /// Up to [`MAX_CHA_COLLECT_VTABLES`] live vtables, canonically sorted by [`JsName`].
    ///
    /// When `complete` is `true`, no other vtable can reach this principal at runtime. When
    /// `complete` is `false`, unseen vtables may exist, so only guarded PIC with an unmodified
    /// fallback arm is sound. Individual PIC sites filter by signature and cap emitted arms at
    /// [`MAX_PIC_TARGETS`].
    Small {
        vtables: Vec<JsName>,
        complete: bool,
    },
    /// More than [`MAX_CHA_COLLECT_VTABLES`] live vtables exist for this principal.
    Overflow,
}

impl ChaTargets {
    pub(crate) fn vtables(&self) -> Option<(&[JsName], bool)> {
        match self {
            Self::Small { vtables, complete } if !vtables.is_empty() => Some((vtables, *complete)),
            _ => None,
        }
    }

    pub(crate) fn is_small(&self) -> bool {
        matches!(self, Self::Small { vtables, .. } if !vtables.is_empty())
    }
}

/// Per-principal vtable accumulator while scanning the live program.
enum ChaVtableSet {
    Small(BTreeSet<JsName>),
    Overflow,
}

/// Class Hierarchy Analysis (CHA) index over the linked program's live items.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChaIndex {
    pub(crate) targets: BTreeMap<DefinitionId, ChaTargets>,
}

/// Program-wide trait-object vtable facts for devirtualization and SSA PIC.
#[derive(Clone, Debug)]
pub(crate) enum WorldClosure {
    Open,
    Analyzed(ChaIndex),
}

impl WorldClosure {
    /// Constructs a [`WorldClosure`] from single-implementor closed-world unique vtables.
    #[cfg(test)]
    pub(crate) fn from_cha_vtables(unique_vtables: BTreeMap<DefinitionId, JsName>) -> Self {
        let targets = unique_vtables
            .into_iter()
            .map(|(principal, vtable)| {
                (
                    principal,
                    ChaTargets::Small {
                        vtables: vec![vtable],
                        complete: true,
                    },
                )
            })
            .collect();
        Self::from_cha_targets(targets)
    }

    /// Constructs a [`WorldClosure`] from per-principal [`ChaTargets`].
    pub(crate) fn from_cha_targets(targets: BTreeMap<DefinitionId, ChaTargets>) -> Self {
        if targets.values().any(ChaTargets::is_small) {
            Self::Analyzed(ChaIndex { targets })
        } else {
            Self::Open
        }
    }

    /// Returns the closed-world `dyn Trait` principals whose live vtables all have
    /// `drop_in_place == None`, suitable for feeding into `opt::prune_drops`.
    pub(crate) fn noop_dyn_drop_traits(
        &self,
        items: &BTreeMap<JsName, LinkItem>,
    ) -> BTreeSet<DefinitionId> {
        let Self::Analyzed(cha) = self else {
            return BTreeSet::new();
        };
        let mut out = BTreeSet::new();
        for (&principal, entry) in &cha.targets {
            let ChaTargets::Small {
                vtables,
                complete: true,
            } = entry
            else {
                continue;
            };
            if vtables.is_empty() {
                continue;
            }
            let all_noop = vtables.iter().all(|vt_name| {
                items
                    .get(vt_name)
                    .and_then(|item| item.jir.body())
                    .and_then(|body| body.as_vtable())
                    .is_some_and(|vb| vb.trait_ref == Some(principal) && vb.drop_in_place.is_none())
            });
            if all_noop {
                out.insert(principal);
            }
        }
        out
    }

    pub(crate) fn analyze<S>(
        items: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        live: &BTreeSet<JsName>,
    ) -> Self {
        if live.is_empty() {
            return Self::Open;
        }
        let mut vtables: BTreeMap<DefinitionId, ChaVtableSet> = BTreeMap::new();
        let mut disqualified: BTreeSet<DefinitionId> = BTreeSet::new();
        let mut global_incomplete = false;
        let mut memo = ChaDisqualifyMemo::default();

        for name in live {
            let Some(item) = items.get(name) else {
                global_incomplete = true;
                continue;
            };
            if !scan_live_item_for_cha(
                name,
                item,
                items,
                funcs,
                &mut vtables,
                &mut disqualified,
                &mut memo,
            ) {
                global_incomplete = true;
            }
        }

        let has_small = vtables
            .values()
            .any(|slot| matches!(slot, ChaVtableSet::Small(set) if !set.is_empty()));
        if !has_small {
            return Self::Open;
        }

        // Loop 2 only records completeness disqualifiers (`disqualified` or `global_incomplete`).
        // When `global_incomplete` is already true, every principal is already marked open
        // (`complete = false`), so scanning bodies cannot refine `targets`.
        if !global_incomplete {
            let mut live_funcs: Vec<(&LinkItem, &Func, &Interns)> = Vec::new();
            for (name, res) in funcs {
                if !live.contains(name) {
                    continue;
                }
                let Ok(func) = res else {
                    global_incomplete = true;
                    break;
                };
                let Some(item) = items.get(name) else {
                    global_incomplete = true;
                    break;
                };
                let Some(interns) = item.jir.interns() else {
                    global_incomplete = true;
                    break;
                };
                live_funcs.push((item, func.as_func(), interns));
            }

            if !global_incomplete {
                if live_funcs.len() < 32 || crate::par::num_threads() <= 1 {
                    for (item, func, interns) in live_funcs {
                        if !scan_func_for_cha(
                            item,
                            func,
                            interns,
                            live,
                            items,
                            &mut disqualified,
                            &mut memo,
                        ) {
                            global_incomplete = true;
                            break;
                        }
                    }
                } else {
                    let n_chunks = (crate::par::num_threads() * 2).clamp(1, live_funcs.len());
                    let chunk_size = live_funcs.len().div_ceil(n_chunks).max(1);
                    let chunks: Vec<std::ops::Range<usize>> = (0..live_funcs.len())
                        .step_by(chunk_size)
                        .map(|start| start..(start + chunk_size).min(live_funcs.len()))
                        .collect();
                    let aborted = AtomicBool::new(false);
                    let partials: Vec<Option<BTreeSet<DefinitionId>>> =
                        crate::par::map(&chunks, |range| {
                            let mut local_disq: BTreeSet<DefinitionId> = BTreeSet::new();
                            let mut local_memo = ChaDisqualifyMemo::default();
                            for &(item, func, interns) in &live_funcs[range.clone()] {
                                if aborted.load(Ordering::Relaxed) {
                                    return None;
                                }
                                if !scan_func_for_cha(
                                    item,
                                    func,
                                    interns,
                                    live,
                                    items,
                                    &mut local_disq,
                                    &mut local_memo,
                                ) {
                                    aborted.store(true, Ordering::Relaxed);
                                    return None;
                                }
                            }
                            Some(local_disq)
                        });
                    for partial in partials {
                        let Some(local_disq) = partial else {
                            global_incomplete = true;
                            break;
                        };
                        disqualified.extend(local_disq);
                    }
                }
            }
        }

        let targets = vtables
            .into_iter()
            .filter_map(|(principal, vset)| match vset {
                ChaVtableSet::Overflow => Some((principal, ChaTargets::Overflow)),
                ChaVtableSet::Small(set) if !set.is_empty() => Some((
                    principal,
                    ChaTargets::Small {
                        vtables: set.into_iter().collect(),
                        complete: !global_incomplete && !disqualified.contains(&principal),
                    },
                )),
                ChaVtableSet::Small(_) => None,
            })
            .collect();
        Self::from_cha_targets(targets)
    }
}

fn record_cha_vtable(
    vtables: &mut BTreeMap<DefinitionId, ChaVtableSet>,
    principal: DefinitionId,
    vtable_name: JsName,
) {
    match vtables.get_mut(&principal) {
        None => {
            let mut set = BTreeSet::new();
            set.insert(vtable_name);
            vtables.insert(principal, ChaVtableSet::Small(set));
        }
        Some(ChaVtableSet::Small(set)) => {
            set.insert(vtable_name);
            if set.len() > MAX_CHA_COLLECT_VTABLES {
                vtables.insert(principal, ChaVtableSet::Overflow);
            }
        }
        Some(ChaVtableSet::Overflow) => {}
    }
}

/// Per-`TypeTable` monotone visited cache for [`WorldClosure::analyze`].
///
/// Every call either inserts principals into `disqualified` or flags a missing descriptor, so once
/// a `TypeId` and its `TypeWalk::ThroughPointers` closure have been traversed in a `TypeTable`,
/// re-visiting it cannot discover any new `dyn` principal or missing descriptor.
#[derive(Default)]
struct ChaDisqualifyMemo<'a> {
    visited_by_table: HashMap<TypeTableKey<'a>, HashSet<TypeId>>,
    stack: Vec<TypeId>,
}

impl<'a> ChaDisqualifyMemo<'a> {
    fn table_visited(&mut self, types: &'a TypeTable) -> (&mut HashSet<TypeId>, &mut Vec<TypeId>) {
        (
            self.visited_by_table
                .entry(TypeTableKey::of(types))
                .or_default(),
            &mut self.stack,
        )
    }

    fn disqualify_dyn_principals(
        &mut self,
        ty: TypeId,
        types: &'a TypeTable,
        disqualified: &mut BTreeSet<DefinitionId>,
    ) -> bool {
        let (visited, stack) = self.table_visited(types);
        disqualify_dyn_principals_in_table(ty, types, visited, stack, disqualified)
    }
}

fn disqualify_dyn_principals_in_table(
    ty: TypeId,
    types: &TypeTable,
    visited: &mut HashSet<TypeId>,
    stack: &mut Vec<TypeId>,
    disqualified: &mut BTreeSet<DefinitionId>,
) -> bool {
    if !visited.insert(ty) {
        return true;
    }
    stack.clear();
    stack.push(ty);
    while let Some(cur) = stack.pop() {
        let Some(desc) = types.get(cur) else {
            stack.clear();
            return false;
        };
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        // Exact child traversal of `TypeTable::visit_types(_, TypeWalk::ThroughPointers, _)`:
        // descends through references/raw pointers and structural fields/variants/upvars while
        // skipping unstored `Adt::args`.
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(p), ..
            } => {
                disqualified.insert(*p);
            }
            TypeKind::Tuple(elements) => {
                for &elem in elements.iter().rev() {
                    push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for field in fields.iter().rev() {
                        push(field.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants.iter().rev() {
                        for field in variant.fields.iter().rev() {
                            push(field.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &upvar in upvars.iter().rev() {
                    push(upvar);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in coro.saved_locals.iter().rev() {
                    push(saved.ty);
                }
                for &upvar in coro.upvars.iter().rev() {
                    push(upvar);
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic {
                principal: None, ..
            }
            | TypeKind::Foreign(_) => {}
        }
    }
    true
}

/// Returns `true` if `ty` or any type reachable from it `ThroughPointers` contains a
/// `TypeKind::Dynamic` or a missing type descriptor (fail-closed).
fn type_carries_any_dyn(types: &TypeTable, root: TypeId) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    visited.insert(root);
    while let Some(cur) = stack.pop() {
        let Some(desc) = types.get(cur) else {
            return true;
        };
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } => return true,
            TypeKind::Tuple(elements) => {
                for &elem in elements {
                    push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for field in fields {
                        push(field.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        for field in &variant.fields {
                            push(field.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &upvar in upvars {
                    push(upvar);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in &coro.saved_locals {
                    push(saved.ty);
                }
                for &upvar in &coro.upvars {
                    push(upvar);
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
    false
}

/// Resolves the `dyn Trait` principal of `ty` when `ty` peels to `TypeKind::Dynamic` directly or is
/// an unsized struct whose tail resolves to `TypeKind::Dynamic` (e.g. `ArcInner<dyn T>`).
fn unsized_dyn_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut cur = ty;
    for _ in 0..16 {
        let peeled = types.peeled(cur);
        let desc = types.get(peeled)?;
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => return *principal,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !desc.layout.is_sized() => {
                cur = desc
                    .js
                    .unsized_tail()
                    .map(|tf| tf.ty)
                    .or_else(|| fields.last().map(|f| f.ty))?;
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` if any non-tail field along an unsized struct's tail chain carries any `dyn` type
/// (or a missing type descriptor). Used to ensure casting `dyn T -> ArcInner<dyn T>` cannot
/// synthesize unrelated `dyn` pointers inside header fields.
fn unsized_non_tail_carries_dyn(types: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..16 {
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } => return false,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !desc.layout.is_sized() => {
                let tail_idx = desc
                    .js
                    .unsized_tail()
                    .map(|tf| tf.field)
                    .or_else(|| fields.len().checked_sub(1).map(|i| FieldIdx(i as u32)));
                let Some(tail_idx) = tail_idx else {
                    return true;
                };
                for (i, field) in fields.iter_enumerated() {
                    if i != tail_idx && type_carries_any_dyn(types, field.ty) {
                        return true;
                    }
                }
                let Some(tail_field) = fields.get(tail_idx) else {
                    return true;
                };
                cur = tail_field.ty;
            }
            _ => return true,
        }
    }
    true
}

/// Whether `from -> to` preserves the exact same `dyn Trait` principal without forging or
/// substituting a vtable (`*const dyn T <-> *mut dyn T`, `&'a dyn T -> &'static dyn T`,
/// `*const ArcInner<dyn T> <-> *const dyn T`, transparent wrappers like `NonNull`/`Box`).
fn same_dyn_principal_cast(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_p = types.peeled(from);
    let to_p = types.peeled(to);
    if from_p == to_p {
        return true;
    }
    let (Some(from_pt), Some(to_pt)) = (types.pointee(from_p), types.pointee(to_p)) else {
        return false;
    };
    let from_pt_p = types.peeled(from_pt);
    let to_pt_p = types.peeled(to_pt);
    if from_pt_p == to_pt_p {
        return true;
    }
    if let (Some(p_from), Some(p_to)) = (
        unsized_dyn_principal(types, from_pt_p),
        unsized_dyn_principal(types, to_pt_p),
    ) {
        return p_from == p_to && !unsized_non_tail_carries_dyn(types, to_pt_p);
    }
    false
}

/// Whether a `CastKind::PtrToPtr` from `from` to `to` cannot forge a `dyn` vtable:
/// - preserves the exact same `dyn Trait` principal (`*const ArcInner<dyn T> <-> *const dyn T`,
///   `*const dyn T <-> *mut dyn T`, `&dyn T <-> *const dyn T`);
/// - or casts a sized pointer from a raw byte/ZST allocator pointer (`*mut u8 -> *mut T`,
///   `*mut () -> *mut T`) or between slice/array and its exact element type (`*mut [T] <-> *mut T`).
fn is_safe_ptr_to_ptr_for_cha(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if same_dyn_principal_cast(types, from, to) {
        return true;
    }
    let (Some(from_pt), Some(to_pt)) = (types.pointee(from), types.pointee(to)) else {
        return false;
    };
    let from_pt_p = types.peeled(from_pt);
    let to_pt_p = types.peeled(to_pt);
    // Unsized targets (`dyn Trait`, unsized structs) MUST satisfy `same_dyn_principal_cast` above.
    if !types.get(to_pt_p).is_some_and(|d| d.layout.is_sized()) {
        return false;
    }
    if types.byte_element(from_pt_p) || types.is_zst(from_pt_p) {
        return true;
    }
    // Slice / array <-> element pointer of the exact same peeled element type.
    if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
        types.get(from_pt_p).map(|d| &d.kind)
    {
        if types.peeled(*elem) == to_pt_p {
            return true;
        }
    }
    if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
        types.get(to_pt_p).map(|d| &d.kind)
    {
        if types.peeled(*elem) == from_pt_p {
            return true;
        }
    }
    false
}

/// Whether `ty` is a multi-payload union (`> 1` non-ZST fields) whose field reads/writes can
/// reinterpret bits across overlapping fields. Transparent 1-payload unions (`MaybeUninit<T>`)
/// return `false`.
fn is_multi_payload_union(types: &TypeTable, ty: TypeId) -> bool {
    for candidate in [ty, types.peeled(ty)] {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        }) = types.get(candidate).map(|d| &d.kind)
        {
            let non_zst = fields.iter().filter(|f| !types.is_zst(f.ty)).count();
            if non_zst > 1 {
                return true;
            }
        }
    }
    false
}

/// Whether constructing `OpKind::Aggregate { ty, .. }` can forge a `dyn` fat pointer:
/// `TypeKind::RawPointer` (`ptr::from_raw_parts`) or a multi-payload union.
fn is_forging_aggregate_ty(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. })
    ) || is_multi_payload_union(types, ty)
}

/// Typed compiler intrinsics that copy, move, query, or offset existing Rust values without ever
/// fabricating or substituting a `dyn Trait` vtable.
fn is_non_forging_cha_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "copy"
            | "copy_nonoverlapping"
            | "read_via_copy"
            | "write_via_move"
            | "forget"
            | "black_box"
            | "likely"
            | "unlikely"
            | "assume"
            | "size_of_val"
            | "min_align_of_val"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_guaranteed_cmp"
            | "is_val_statically_known"
            | "raw_eq"
    )
}

/// Verifies every `ConstTree::Dyn { vtable, .. }` inside `root` points to a known live
/// `ItemKind::Vtable` in `items` and `live`.
fn const_tree_dyn_vtables_all_live(
    root: &ConstTree,
    interns: &Interns,
    live: &BTreeSet<JsName>,
    items: &BTreeMap<JsName, LinkItem>,
) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Dyn { data, vtable, .. } => {
                let Some(vt_name) = interns.str(*vtable) else {
                    return false;
                };
                if !live.contains(vt_name)
                    || items
                        .get(vt_name)
                        .is_none_or(|it| it.kind != ItemKind::Vtable)
                {
                    return false;
                }
                stack.push(data.as_ref());
            }
            ConstTree::Reference(inner) => stack.push(inner.as_ref()),
            ConstTree::Aggregate(xs)
            | ConstTree::Slice(xs)
            | ConstTree::Variant { fields: xs, .. }
            | ConstTree::ConstSlot { elements: xs, .. } => {
                stack.extend(xs.iter());
            }
            _ => {}
        }
    }
    true
}

fn scan_live_item_for_cha<'a, S>(
    name: &JsName,
    item: &'a LinkItem,
    items: &'a BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    vtables: &mut BTreeMap<DefinitionId, ChaVtableSet>,
    disqualified: &mut BTreeSet<DefinitionId>,
    memo: &mut ChaDisqualifyMemo<'a>,
) -> bool {
    match item.kind {
        ItemKind::Vtable => {
            let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
                return false;
            };
            let Some(vtable) = body.as_vtable() else {
                return false;
            };
            if let Some(principal) = vtable.trait_ref {
                record_cha_vtable(vtables, principal, name.clone());
            }
            for method in &vtable.methods {
                if let VtableMethod::TraitVPtr(super_str) = method {
                    let Some(super_name) = interns.str(*super_str) else {
                        return false;
                    };
                    let Some(super_vtable) = items
                        .get(super_name)
                        .and_then(|it| it.jir.body())
                        .and_then(|b| b.as_vtable())
                    else {
                        return false;
                    };
                    if let Some(sup_p) = super_vtable.trait_ref {
                        disqualified.insert(sup_p);
                    }
                }
            }
            true
        }
        ItemKind::Fn => {
            if funcs.get(name).is_some_and(Result::is_ok) {
                return true;
            }
            // During post-repr Phase O, committed native stdlib bodies are temporarily lifted out
            // of `funcs`. They are standard container operations, not user trait implementations,
            // so verify their signature carries no unclosed `dyn` boundary and keep CHA active.
            let (Some(semantic), Some(sig), Some(interns)) = (
                item.jir.semantic(),
                item.jir.fn_signature(),
                item.jir.interns(),
            ) else {
                return false;
            };
            if !matches!(semantic, BodySemantic::Standard(_)) {
                return false;
            }
            for &arg_ty in &sig.arguments {
                if !memo.disqualify_dyn_principals(arg_ty, &interns.types, disqualified) {
                    return false;
                }
            }
            memo.disqualify_dyn_principals(sig.result, &interns.types, disqualified)
        }
        ItemKind::Import => {
            if !item.zombies.is_empty() {
                return false;
            }
            // A JS ESM import binding (`import { f as __imp } from "mod"`) cannot synthesize Rust
            // `dyn Trait` vtables on its own; calls into it pass through `CallSemantic::Host` or
            // `RCallee::Foreign`, which `scan_func_for_cha` disqualifies per-trait.
            if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                for &arg_ty in &sig.arguments {
                    if !memo.disqualify_dyn_principals(arg_ty, &interns.types, disqualified) {
                        return false;
                    }
                }
                return memo.disqualify_dyn_principals(sig.result, &interns.types, disqualified);
            }
            true
        }
        ItemKind::Static => {
            let is_boundary =
                item.linkage.is_exported() || item.linkage.is_root() || item.dts.is_some();
            if !is_boundary {
                return true;
            }
            let (Some(static_body), Some(interns)) = (
                item.jir.body().and_then(|b| b.as_static()),
                item.jir.interns(),
            ) else {
                return false;
            };
            memo.disqualify_dyn_principals(static_body.ty, &interns.types, disqualified)
        }
        ItemKind::Alloc | ItemKind::Const => true,
    }
}

fn is_js_boundary_item(item: &LinkItem) -> bool {
    item.linkage.is_exported()
        || item.linkage.is_root()
        || item.dts.is_some()
        || item.jir.semantic().is_some_and(|semantic| {
            matches!(
                semantic,
                BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        })
}

fn scan_func_for_cha<'a>(
    item: &LinkItem,
    func: &Func,
    interns: &'a Interns,
    live: &BTreeSet<JsName>,
    items: &'a BTreeMap<JsName, LinkItem>,
    disqualified: &mut BTreeSet<DefinitionId>,
    memo: &mut ChaDisqualifyMemo<'a>,
) -> bool {
    let types = &interns.types;
    let (visited, stack) = memo.table_visited(types);
    if is_js_boundary_item(item) {
        for &arg_ty in &func.sig.arguments {
            if !disqualify_dyn_principals_in_table(arg_ty, types, visited, stack, disqualified) {
                return false;
            }
        }
        if !disqualify_dyn_principals_in_table(func.sig.result, types, visited, stack, disqualified)
        {
            return false;
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Block(_)),
                    ..
                } => return false,
                OpKind::Const(tree) => {
                    if !const_tree_dyn_vtables_all_live(tree, interns, live, items) {
                        if let Some(res) = op.result {
                            let Some(ty) = func.ty(res) else {
                                return false;
                            };
                            if !disqualify_dyn_principals_in_table(
                                ty,
                                types,
                                visited,
                                stack,
                                disqualified,
                            ) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::DynUpcast { .. },
                    to,
                    ..
                } => {
                    if !disqualify_dyn_principals_in_table(*to, types, visited, stack, disqualified)
                    {
                        return false;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    from,
                    to,
                    ..
                } => {
                    if !is_safe_ptr_to_ptr_for_cha(types, *from, *to)
                        && !disqualify_dyn_principals_in_table(
                            *to,
                            types,
                            visited,
                            stack,
                            disqualified,
                        )
                    {
                        return false;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    from,
                    to,
                    ..
                } => {
                    if !same_dyn_principal_cast(types, *from, *to)
                        && !disqualify_dyn_principals_in_table(
                            *to,
                            types,
                            visited,
                            stack,
                            disqualified,
                        )
                    {
                        return false;
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if is_forging_aggregate_ty(types, *ty)
                        && !disqualify_dyn_principals_in_table(
                            *ty,
                            types,
                            visited,
                            stack,
                            disqualified,
                        )
                    {
                        return false;
                    }
                }
                OpKind::Field { base, .. } => {
                    let Some(base_ty) = func.ty(*base) else {
                        return false;
                    };
                    if is_multi_payload_union(types, base_ty) {
                        if let Some(res) = op.result {
                            let Some(res_ty) = func.ty(res) else {
                                return false;
                            };
                            if !disqualify_dyn_principals_in_table(
                                res_ty,
                                types,
                                visited,
                                stack,
                                disqualified,
                            ) {
                                return false;
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                    Some(iname) if is_non_forging_cha_intrinsic(iname) => {}
                    Some("transmute" | "transmute_unchecked") => {
                        if let Some(res) = op.result {
                            let Some(res_ty) = func.ty(res) else {
                                return false;
                            };
                            let same =
                                args.first()
                                    .and_then(|a| func.ty(*a))
                                    .is_some_and(|from_ty| {
                                        same_dyn_principal_cast(types, from_ty, res_ty)
                                    });
                            if !same
                                && !disqualify_dyn_principals_in_table(
                                    res_ty,
                                    types,
                                    visited,
                                    stack,
                                    disqualified,
                                )
                            {
                                return false;
                            }
                        }
                    }
                    _ => {
                        if let Some(res) = op.result {
                            let Some(ty) = func.ty(res) else {
                                return false;
                            };
                            if !disqualify_dyn_principals_in_table(
                                ty,
                                types,
                                visited,
                                stack,
                                disqualified,
                            ) {
                                return false;
                            }
                        }
                        for &arg in args {
                            let Some(ty) = func.ty(arg) else {
                                return false;
                            };
                            let mutable_ptr = matches!(
                                types.get(types.peeled(ty)).map(|d| &d.kind),
                                Some(
                                    TypeKind::Reference { mutable: true, .. }
                                        | TypeKind::RawPointer { mutable: true, .. }
                                )
                            );
                            if mutable_ptr
                                && !disqualify_dyn_principals_in_table(
                                    ty,
                                    types,
                                    visited,
                                    stack,
                                    disqualified,
                                )
                            {
                                return false;
                            }
                        }
                    }
                },
                OpKind::Host { args, .. }
                | OpKind::Call {
                    semantic: CallSemantic::Host(_),
                    args,
                    ..
                }
                | OpKind::Call {
                    callee: RCallee::Foreign { .. } | RCallee::Runtime { .. },
                    args,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let Some(ty) = func.ty(res) else {
                            return false;
                        };
                        if !disqualify_dyn_principals_in_table(
                            ty,
                            types,
                            visited,
                            stack,
                            disqualified,
                        ) {
                            return false;
                        }
                    }
                    for &arg in args {
                        let Some(ty) = func.ty(arg) else {
                            return false;
                        };
                        if !disqualify_dyn_principals_in_table(
                            ty,
                            types,
                            visited,
                            stack,
                            disqualified,
                        ) {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    true
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DevirtCandidateKind {
    Indirect,
    Virtual,
    DynamicDrop,
}

/// Classifies an op that [`plan`] can attempt to devirtualize.
fn op_devirt_candidate(op: &Op) -> Option<DevirtCandidateKind> {
    match &op.kind {
        OpKind::Call {
            callee,
            track_caller: CallerLocation::None | CallerLocation::NotTracked,
            semantic,
            ..
        } if !semantic.is_host() => match callee {
            RCallee::Indirect { .. } => Some(DevirtCandidateKind::Indirect),
            RCallee::Virtual { .. } => Some(DevirtCandidateKind::Virtual),
            _ => None,
        },
        OpKind::Drop {
            glue: DropGlue::Dynamic,
            ..
        } => Some(DevirtCandidateKind::DynamicDrop),
        _ => None,
    }
}

/// Fast O(|ops|) pre-filter checking whether `func` contains any eligible indirect/virtual call
/// or dynamic drop (in `plain_ops` or `RTerm::Invoke`).
fn func_has_devirt_candidate(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block
            .plain_ops
            .iter()
            .any(|op| op_devirt_candidate(op).is_some())
            || block
                .invoke_op()
                .is_some_and(|op| op_devirt_candidate(op.as_op()).is_some())
    })
}

/// Whether `func` contains any eligible [`RCallee::Virtual`] call or [`DropGlue::Dynamic`] drop
/// (the dispatch shapes that consult [`WorldClosure`]).
fn func_has_virtual_candidate(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        let is_dyn = |op: &Op| {
            matches!(
                op_devirt_candidate(op),
                Some(DevirtCandidateKind::Virtual | DevirtCandidateKind::DynamicDrop)
            )
        };
        block.plain_ops.iter().any(is_dyn) || block.invoke_op().is_some_and(|op| is_dyn(op.as_op()))
    })
}

/// Runs the pass over every `Ok` func with default config (closed-world monomorphic CHA + local
/// constant targets, no multi-target PIC splits).
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "default-config entry point used by unit tests")
)]
pub fn run<S: FuncStage>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    live: &BTreeSet<JsName>,
) -> DevirtStats {
    run_with_config(funcs, items, vtables, live, DevirtConfig::default())
}

/// Runs the pass over every `Ok` func with explicit [`DevirtConfig`].
pub(crate) fn run_with_config<S: FuncStage>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    live: &BTreeSet<JsName>,
    config: DevirtConfig,
) -> DevirtStats {
    let has_virtual = funcs
        .values()
        .filter_map(|res| res.as_ref().ok())
        .any(|func| func_has_virtual_candidate(func.as_func()));
    let world = if has_virtual {
        WorldClosure::analyze(items, funcs, live)
    } else {
        WorldClosure::Open
    };
    run_with_world_and_config(funcs, items, vtables, &world, None, config)
}

/// Runs devirtualization using a precomputed [`WorldClosure`] and default [`DevirtConfig`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-config wrapper kept for direct callers and tests"
    )
)]
pub(crate) fn run_with_world<S: FuncStage>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    world: &WorldClosure,
    target_callers: Option<&BTreeSet<JsName>>,
) -> DevirtStats {
    run_with_world_and_config(
        funcs,
        items,
        vtables,
        world,
        target_callers,
        DevirtConfig::default(),
    )
}

fn check_devirt_witness_epoch<S: FuncStage>(
    verified: VerifiedFunc<S>,
    caller_witnesses: Vec<VtablePicGuard>,
    items: &BTreeMap<JsName, LinkItem>,
    name: &JsName,
) -> Option<VerifiedFunc<S>> {
    let epoch = WitnessedPass::begin(verified);
    let evidence = Evidence::vtable_pic_or_structural(
        caller_witnesses,
        items,
        name.as_str(),
        "intra-function vtable origin devirtualization",
    );
    match evidence {
        Evidence::StructuralOnly(reason) => {
            debug_assert!(
                !reason.trim().is_empty(),
                "Evidence::StructuralOnly requires a non-empty justification"
            );
            Some(epoch.finish_unchanged())
        }
        Evidence::Witnessed(WitnessProof::VtablePic {
            witnesses,
            items: witness_items,
            caller,
        }) => {
            if !witness::enabled() {
                Some(epoch.finish_unchanged())
            } else {
                let guards: Vec<VtablePicGuard> = witnesses.into_iter().collect();
                epoch
                    .finish_and_check(|_, _| {
                        witness::check_vtable_pic_witnesses(&guards, witness_items)
                    })
                    .map_err(|err| {
                        if witness::strict_zero_failures() {
                            eprintln!("[witness] devirt failure ({caller}): {err}");
                        }
                        err
                    })
                    .ok()
            }
        }
        Evidence::Witnessed(_) => {
            unreachable!("vtable_pic_or_structural only produces WitnessProof::VtablePic")
        }
    }
}

/// Runs devirtualization using a precomputed [`WorldClosure`] and [`DevirtConfig`], restricted to
/// `target_callers` when `Some` (for Stage 2 ThinLTO partitions).
pub(crate) fn run_with_world_and_config<S: FuncStage>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &mut BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    world: &WorldClosure,
    target_callers: Option<&BTreeSet<JsName>>,
    config: DevirtConfig,
) -> DevirtStats {
    let mut stats = DevirtStats::default();
    let ok_funcs: Vec<(&JsName, &Func)> = match target_callers {
        Some(targets) => targets
            .iter()
            .filter_map(|name| {
                let (key, res) = funcs.get_key_value(name)?;
                Some((key, res.as_ref().ok()?.as_func()))
            })
            .collect(),
        None => funcs
            .iter()
            .filter_map(|(name, res)| Some((name, res.as_ref().ok()?.as_func())))
            .collect(),
    };
    if ok_funcs.is_empty() {
        return stats;
    }

    // Pre-filter to functions carrying at least one eligible indirect/virtual/dynamic-drop site.
    let candidates: Vec<(&JsName, &Func, &Interns)> = if ok_funcs.len() >= 64
        && crate::par::num_threads() > 1
    {
        let n_chunks = (crate::par::num_threads() * 4).clamp(1, ok_funcs.len());
        let chunk_size = ok_funcs.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<std::ops::Range<usize>> = (0..ok_funcs.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(ok_funcs.len()))
            .collect();
        crate::par::map(&chunks, |range| {
            let mut out = Vec::new();
            for &(name, func) in &ok_funcs[range.clone()] {
                if !func_has_devirt_candidate(func) {
                    continue;
                }
                if let Some(caller_interns) = items.get(name).and_then(|item| item.jir.interns()) {
                    out.push((name, func, caller_interns));
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        ok_funcs
            .into_iter()
            .filter_map(|(name, func)| {
                if !func_has_devirt_candidate(func) {
                    return None;
                }
                let caller_interns = items.get(name).and_then(|item| item.jir.interns())?;
                Some((name, func, caller_interns))
            })
            .collect()
    };
    if candidates.is_empty() {
        return stats;
    }

    // 1–4a. Plan read-only (`Decision`), resolve cross-crate symbols, apply/verify in parallel
    //       via `apply_checked_with_interns` + `WitnessedPass`, and identify which `items`
    //       positions need updated `Arc<Interns>` handles — all while `items` stays immutably
    //       borrowed so every `InternsKey<'_>` is dropped before `items` is mutated.
    let (committed_funcs, universe_updates) = {
        let planned_by_caller: Vec<(JsName, InternsKey<'_>, &Interns, NonEmpty<PlannedRewrite>)> =
            crate::par::map(&candidates, |&(name, func, caller_interns)| {
                match plan(func, caller_interns, funcs, items, vtables, world, config) {
                    Decision::Skip(()) => None,
                    Decision::Rewrite(rewrites) => Some((
                        name.clone(),
                        InternsKey::of(caller_interns),
                        caller_interns,
                        rewrites,
                    )),
                }
            })
            .into_iter()
            .flatten()
            .collect();
        if planned_by_caller.is_empty() {
            return stats;
        }

        // 2. Resolve any cross-crate target/vtable symbol names sequentially in canonical caller
        //    order by cloning each affected `Interns` universe once and appending missing strings.
        let mut pending_interns: BTreeMap<InternsKey<'_>, Interns> = BTreeMap::new();
        let mut resolved_by_caller: Vec<(JsName, InternsKey<'_>, bool, NonEmpty<ResolvedRewrite>)> =
            Vec::with_capacity(planned_by_caller.len());
        for (name, universe_key, base_interns, planned) in planned_by_caller {
            let mut needed_intern = false;
            let mut map_sym = |sym: TargetName| match sym {
                TargetName::Existing(id) => id,
                TargetName::Intern(target) => {
                    needed_intern = true;
                    let owned = pending_interns
                        .entry(universe_key)
                        .or_insert_with(|| base_interns.clone());
                    owned.intern_str(&target)
                }
            };
            let first = planned.first.map_syms(&mut map_sym);
            let rest = planned
                .rest
                .into_iter()
                .map(|rw| rw.map_syms(&mut map_sym))
                .collect();
            resolved_by_caller.push((
                name,
                universe_key,
                needed_intern,
                NonEmpty::new(first, rest),
            ));
        }

        // 3. Apply, verify against full caller `Interns` (preserving `CarrierPolicy` and
        //    validating `sigs`), and witness-check each caller transactionally in parallel.
        enum CallerOutcome<'a, S> {
            Skipped,
            WitnessFailed {
                witnesses_recorded: u32,
            },
            Committed {
                name: JsName,
                universe_key: InternsKey<'a>,
                needed_intern: bool,
                rewritten: Box<VerifiedFunc<S>>,
                applied_count: u32,
                witnesses_recorded: u32,
            },
        }
        let applied: Vec<CallerOutcome<'_, S>> = crate::par::map(
            &resolved_by_caller,
            |(name, universe_key, needed_intern, rewrites)| {
                let Some(func) = funcs.get(name).and_then(|r| r.as_ref().ok()) else {
                    return CallerOutcome::Skipped;
                };
                let Some(caller_interns) = pending_interns
                    .get(universe_key)
                    .or_else(|| items.get(name).and_then(|item| item.jir.interns()))
                else {
                    return CallerOutcome::Skipped;
                };
                let caller_witnesses: Vec<VtablePicGuard> = rewrites
                    .iter()
                    .flat_map(|rw| rw.witnesses().iter().cloned())
                    .collect();
                let witnesses_recorded = caller_witnesses.len() as u32;
                let (verified, applied_count) = match func.clone().apply_checked_with_interns(
                    caller_interns,
                    rewrites,
                    apply_rewrites,
                ) {
                    Ok((verified, Some(applied_count))) => (verified, applied_count),
                    Ok((_, None)) => return CallerOutcome::Skipped,
                    Err(boxed) => {
                        let (_, err) = *boxed;
                        if witness::strict_zero_failures() {
                            eprintln!("[devirt] invalid IR rolled back ({name}): {err}");
                        }
                        debug_assert!(false, "devirtualize produced invalid IR for {name}: {err}");
                        return CallerOutcome::WitnessFailed { witnesses_recorded };
                    }
                };
                match check_devirt_witness_epoch(verified, caller_witnesses, items, name) {
                    Some(rewritten) => CallerOutcome::Committed {
                        name: name.clone(),
                        universe_key: *universe_key,
                        needed_intern: *needed_intern,
                        rewritten: Box::new(rewritten),
                        applied_count,
                        witnesses_recorded,
                    },
                    None => CallerOutcome::WitnessFailed { witnesses_recorded },
                }
            },
        );
        let mut committed_universes: BTreeSet<InternsKey<'_>> = BTreeSet::new();
        let mut committed_funcs: Vec<(JsName, VerifiedFunc<S>, u32)> = Vec::new();
        for outcome in applied {
            match outcome {
                CallerOutcome::Skipped => {}
                CallerOutcome::WitnessFailed { witnesses_recorded } => {
                    stats.witnesses_recorded += witnesses_recorded;
                    stats.witnesses_failed += 1;
                }
                CallerOutcome::Committed {
                    name,
                    universe_key,
                    needed_intern,
                    rewritten,
                    applied_count,
                    witnesses_recorded,
                } => {
                    stats.witnesses_recorded += witnesses_recorded;
                    if needed_intern {
                        committed_universes.insert(universe_key);
                    }
                    committed_funcs.push((name, *rewritten, applied_count));
                }
            }
        }

        let universe_updates = if !committed_universes.is_empty() {
            let shared: BTreeMap<InternsKey<'_>, Arc<Interns>> = committed_universes
                .into_iter()
                .filter_map(|uk| Some((uk, Arc::new(pending_interns.remove(&uk)?))))
                .collect();
            items
                .values()
                .enumerate()
                .filter_map(|(idx, item)| {
                    let uk = InternsKey::of(item.jir.interns()?);
                    shared.get(&uk).map(|updated| (idx, Arc::clone(updated)))
                })
                .collect()
        } else {
            Vec::new()
        };
        (committed_funcs, universe_updates)
    };

    // 4b. Commit updated `Arc<Interns>` universes now that every `InternsKey<'_>` and immutable
    //     borrow of `items` has ended (preventing pointer-key ABA reuse at compile time), then
    //     install the verified `Func`s.
    if !universe_updates.is_empty() {
        let mut next = universe_updates.into_iter().peekable();
        for (idx, item) in items.values_mut().enumerate() {
            if let Some((_, updated)) = next.next_if(|&(target, _)| target == idx) {
                item.jir.use_shared_interns(updated);
            }
        }
    }
    for (name, rewritten, applied_count) in committed_funcs {
        stats.applied += applied_count;
        stats.items.insert(name.clone());
        funcs.insert(name, Ok(rewritten));
    }
    stats
}

/// Applies `rewrites` in reverse `(block, op)` order so splitting a block or inserting `Deref`
/// before a site never shifts earlier op indices in the same block.
fn apply_rewrites(rewritten: &mut Func, rewrites: &NonEmpty<ResolvedRewrite>) -> Option<u32> {
    let mut applied_count = 0u32;
    for rewrite in rewrites
        .rest
        .iter()
        .rev()
        .chain(std::iter::once(&rewrites.first))
    {
        match rewrite {
            DevirtRewrite::DirectCall {
                block: block_id,
                op: op_idx,
                item,
                target,
                receiver,
                ..
            } => {
                let block = &rewritten.blocks[*block_id];
                let is_invoke = *op_idx == block.plain_ops.len();
                let origin = if is_invoke {
                    let RTerm::Invoke { op, .. } = &block.term else {
                        continue;
                    };
                    op.origin
                } else {
                    let Some(op) = block.plain_ops.get(*op_idx) else {
                        continue;
                    };
                    op.origin
                };
                let deref_insert = match *receiver {
                    ReceiverRewrite::DerefDyn { fat, dyn_ty } => {
                        let data_val = rewritten.push_value(dyn_ty, Carrier::Baseline, origin);
                        Some((
                            data_val,
                            Op {
                                result: Some(data_val),
                                origin,
                                kind: OpKind::Deref(fat),
                            },
                        ))
                    }
                    ReceiverRewrite::Keep | ReceiverRewrite::ReplaceThin(_) => None,
                };
                let block = &mut rewritten.blocks[*block_id];
                let Some(mut call_op) = block.op_mut(*op_idx) else {
                    continue;
                };
                let Some(ThrowingOpMut::Call { callee, args, .. }) = call_op.as_throwing_mut()
                else {
                    continue;
                };
                *callee = RCallee::Direct {
                    item: *item,
                    link_name: *target,
                };
                match (*receiver, deref_insert) {
                    (ReceiverRewrite::Keep, _) => {}
                    (ReceiverRewrite::ReplaceThin(receiver_val), _) => {
                        args[0] = receiver_val;
                    }
                    (ReceiverRewrite::DerefDyn { .. }, Some((data_val, deref_op))) => {
                        args[0] = data_val;
                        if is_invoke {
                            block.plain_ops.push(deref_op);
                        } else {
                            block.plain_ops.insert(*op_idx, deref_op);
                        }
                    }
                    (ReceiverRewrite::DerefDyn { .. }, None) => continue,
                }
                applied_count += 1;
            }
            DevirtRewrite::NoopDynamicDrop {
                block: block_id,
                op: op_idx,
                ..
            } => {
                let block = &mut rewritten.blocks[*block_id];
                if *op_idx == block.plain_ops.len() {
                    let is_dyn_drop = matches!(
                        &block.term,
                        RTerm::Invoke { op, .. }
                            if op.result.is_none()
                                && matches!(
                                    op.kind,
                                    OpKind::Drop {
                                        glue: DropGlue::Dynamic,
                                        ..
                                    }
                                )
                    );
                    if !is_dyn_drop {
                        continue;
                    }
                    let old_term = std::mem::replace(&mut block.term, RTerm::Unreachable);
                    let RTerm::Invoke { normal, .. } = old_term else {
                        unreachable!()
                    };
                    block.term = RTerm::Goto(normal);
                    applied_count += 1;
                } else {
                    let Some(op) = block.plain_ops.get_mut(*op_idx) else {
                        continue;
                    };
                    let OpKind::Drop { glue, .. } = &mut op.kind else {
                        continue;
                    };
                    *glue = DropGlue::None;
                    applied_count += 1;
                }
            }
            DevirtRewrite::DirectDynamicDrop {
                block: block_id,
                op: op_idx,
                fat,
                dyn_ty,
                item,
                target,
                ..
            } => {
                let is_invoke = *op_idx == rewritten.blocks[*block_id].plain_ops.len();
                let origin = if is_invoke {
                    let RTerm::Invoke { op, .. } = &rewritten.blocks[*block_id].term else {
                        continue;
                    };
                    op.origin
                } else {
                    let Some(op) = rewritten.blocks[*block_id].plain_ops.get(*op_idx) else {
                        continue;
                    };
                    op.origin
                };
                let data_val = rewritten.push_value(*dyn_ty, Carrier::Baseline, origin);
                let deref_op = Op {
                    result: Some(data_val),
                    origin,
                    kind: OpKind::Deref(*fat),
                };
                let block = &mut rewritten.blocks[*block_id];
                if is_invoke {
                    let RTerm::Invoke { op, .. } = &mut block.term else {
                        continue;
                    };
                    **op = InvokeOp::call_like(
                        None,
                        origin,
                        CallLikeThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: *item,
                                link_name: *target,
                            },
                            args: vec![data_val],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    );
                    block.plain_ops.push(deref_op);
                } else {
                    let Some(op) = block.plain_ops.get_mut(*op_idx) else {
                        continue;
                    };
                    op.result = None;
                    op.kind = OpKind::Call {
                        callee: RCallee::Direct {
                            item: *item,
                            link_name: *target,
                        },
                        args: vec![data_val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    };
                    block.plain_ops.insert(*op_idx, deref_op);
                }
                applied_count += 1;
            }
            DevirtRewrite::PicVirtual {
                block: block_id,
                op: op_idx,
                fat,
                dyn_ty,
                bool_ty,
                arms,
                ..
            } => {
                if apply_pic_virtual(rewritten, *block_id, *op_idx, *fat, *dyn_ty, *bool_ty, arms) {
                    applied_count += 1;
                }
            }
            DevirtRewrite::PicDynamicDrop {
                block: block_id,
                op: op_idx,
                fat,
                dyn_ty,
                bool_ty,
                arms,
                ..
            } => {
                if apply_pic_dynamic_drop(
                    rewritten, *block_id, *op_idx, *fat, *dyn_ty, *bool_ty, arms,
                ) {
                    applied_count += 1;
                }
            }
        }
    }
    (applied_count > 0).then_some(applied_count)
}

fn apply_pic_virtual(
    func: &mut Func,
    block_id: RBlockId,
    op_idx: usize,
    fat: ValueId,
    dyn_ty: TypeId,
    bool_ty: TypeId,
    arms: &PicArms<PicVirtualArm<StrId>>,
) -> bool {
    let is_invoke = op_idx == func.blocks[block_id].plain_ops.len();
    let (orig_op, merge_block, orig_unwind) = if is_invoke {
        let old_term = std::mem::replace(&mut func.blocks[block_id].term, RTerm::Unreachable);
        let RTerm::Invoke { op, normal, unwind } = old_term else {
            func.blocks[block_id].term = old_term;
            return false;
        };
        let orig_res = op.result;
        let merge_id = func.blocks.push(RBlock {
            params: orig_res.into_iter().collect(),
            plain_ops: Vec::new(),
            term: RTerm::Goto(normal),
        });
        (op.into_op(), merge_id, Some(unwind))
    } else {
        if op_idx >= func.blocks[block_id].plain_ops.len() {
            return false;
        }
        let tail_ops = func.blocks[block_id].plain_ops.split_off(op_idx + 1);
        let Some(orig_op) = func.blocks[block_id].plain_ops.pop() else {
            func.blocks[block_id].plain_ops.extend(tail_ops);
            return false;
        };
        let old_term = std::mem::replace(&mut func.blocks[block_id].term, RTerm::Unreachable);
        let orig_res = orig_op.result;
        let merge_id = func.blocks.push(RBlock {
            params: orig_res.into_iter().collect(),
            plain_ops: tail_ops,
            term: old_term,
        });
        (orig_op, merge_id, None)
    };

    let origin = orig_op.origin;
    let orig_res_def = orig_op.result.map(|r| func.values[r]);
    let OpKind::Call {
        ref args,
        track_caller,
        ref semantic,
        ..
    } = orig_op.kind
    else {
        return false;
    };
    let orig_args = args.clone();
    let orig_semantic = semantic.clone();

    // Extract `data = fat.$p` once before the `VtableEq` check chain.
    let data_val = func.push_value(dyn_ty, Carrier::Baseline, origin);
    func.blocks[block_id].plain_ops.push(Op {
        result: Some(data_val),
        origin,
        kind: OpKind::Deref(fat),
    });

    let mut build_arm_block = |arm: &PicVirtualArm<StrId>| -> RBlockId {
        let arm_res = orig_res_def.map(|def| func.push_value(def.ty, def.carrier, origin));
        let mut arm_args = orig_args.clone();
        arm_args[0] = data_val;
        if let Some(unwind) = orig_unwind.as_ref() {
            let arm_normal = func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget::new(merge_block, arm_res.into_iter().collect())),
            });
            func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Invoke {
                    op: Box::new(InvokeOp::call_like(
                        arm_res,
                        origin,
                        CallLikeThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: arm.item,
                                link_name: arm.target,
                            },
                            args: arm_args,
                            track_caller,
                            semantic: orig_semantic.clone(),
                        },
                    )),
                    normal: BlockTarget::bare(arm_normal),
                    unwind: unwind.clone(),
                },
            })
        } else {
            func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: vec![Op {
                    result: arm_res,
                    origin,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: arm.item,
                            link_name: arm.target,
                        },
                        args: arm_args,
                        track_caller,
                        semantic: orig_semantic.clone(),
                    },
                }],
                term: RTerm::Goto(BlockTarget::new(merge_block, arm_res.into_iter().collect())),
            })
        }
    };

    let (checks, final_default) = match arms {
        PicArms::Exhaustive(arms) => {
            let arm_blocks = arms.map_ref(&mut build_arm_block);
            let (checked_arms, _) = arms.split_last();
            let (checked_blocks, &final_default) = arm_blocks.split_last();
            let mut checks = Vec::new();
            for (arm, &arm_blk) in checked_arms.zip(checked_blocks) {
                for &vt in &arm.vtables {
                    checks.push((vt, arm_blk));
                }
            }
            (checks, final_default)
        }
        PicArms::Open(arms) => {
            let arm_blocks: Vec<RBlockId> = arms.iter().map(&mut build_arm_block).collect();
            let fb_res = orig_res_def.map(|def| func.push_value(def.ty, def.carrier, origin));
            let mut fb_op = orig_op;
            fb_op.result = fb_res;
            let fallback_block = if let Some(unwind) = orig_unwind.as_ref() {
                let Ok(invoke_op) = InvokeOp::try_from_op(fb_op) else {
                    return false;
                };
                let fb_normal = func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Goto(BlockTarget::new(merge_block, fb_res.into_iter().collect())),
                });
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Invoke {
                        op: Box::new(invoke_op),
                        normal: BlockTarget::bare(fb_normal),
                        unwind: unwind.clone(),
                    },
                })
            } else {
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: vec![fb_op],
                    term: RTerm::Goto(BlockTarget::new(merge_block, fb_res.into_iter().collect())),
                })
            };
            let mut checks = Vec::new();
            for (arm, &arm_blk) in arms.iter().zip(&arm_blocks) {
                for &vt in &arm.vtables {
                    checks.push((vt, arm_blk));
                }
            }
            (checks, fallback_block)
        }
    };

    emit_vtable_eq_chain(func, block_id, fat, bool_ty, origin, &checks, final_default);
    true
}

fn apply_pic_dynamic_drop(
    func: &mut Func,
    block_id: RBlockId,
    op_idx: usize,
    fat: ValueId,
    dyn_ty: TypeId,
    bool_ty: TypeId,
    arms: &PicArms<PicDropArm<StrId>>,
) -> bool {
    let is_invoke = op_idx == func.blocks[block_id].plain_ops.len();
    let (orig_op, merge_block, orig_unwind) = if is_invoke {
        let old_term = std::mem::replace(&mut func.blocks[block_id].term, RTerm::Unreachable);
        let RTerm::Invoke { op, normal, unwind } = old_term else {
            func.blocks[block_id].term = old_term;
            return false;
        };
        if op.result.is_some() {
            return false;
        }
        let merge_id = func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Goto(normal),
        });
        (op.into_op(), merge_id, Some(unwind))
    } else {
        if op_idx >= func.blocks[block_id].plain_ops.len() {
            return false;
        }
        let tail_ops = func.blocks[block_id].plain_ops.split_off(op_idx + 1);
        let Some(orig_op) = func.blocks[block_id].plain_ops.pop() else {
            func.blocks[block_id].plain_ops.extend(tail_ops);
            return false;
        };
        let old_term = std::mem::replace(&mut func.blocks[block_id].term, RTerm::Unreachable);
        let merge_id = func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: tail_ops,
            term: old_term,
        });
        (orig_op, merge_id, None)
    };
    let origin = orig_op.origin;

    let mut build_arm_block = |arm: &PicDropArm<StrId>| -> RBlockId {
        match arm.target {
            None => merge_block,
            Some((item, target)) => {
                let data_val = func.push_value(dyn_ty, Carrier::Baseline, origin);
                let deref_op = Op {
                    result: Some(data_val),
                    origin,
                    kind: OpKind::Deref(fat),
                };
                if let Some(unwind) = orig_unwind.as_ref() {
                    let arm_normal = func.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: Vec::new(),
                        term: RTerm::Goto(BlockTarget::bare(merge_block)),
                    });
                    func.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: vec![deref_op],
                        term: RTerm::Invoke {
                            op: Box::new(InvokeOp::call_like(
                                None,
                                origin,
                                CallLikeThrowingOpKind::Call {
                                    callee: RCallee::Direct {
                                        item,
                                        link_name: target,
                                    },
                                    args: vec![data_val],
                                    track_caller: CallerLocation::None,
                                    semantic: CallSemantic::Ordinary,
                                },
                            )),
                            normal: BlockTarget::bare(arm_normal),
                            unwind: unwind.clone(),
                        },
                    })
                } else {
                    func.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: vec![
                            deref_op,
                            Op {
                                result: None,
                                origin,
                                kind: OpKind::Call {
                                    callee: RCallee::Direct {
                                        item,
                                        link_name: target,
                                    },
                                    args: vec![data_val],
                                    track_caller: CallerLocation::None,
                                    semantic: CallSemantic::Ordinary,
                                },
                            },
                        ],
                        term: RTerm::Goto(BlockTarget::bare(merge_block)),
                    })
                }
            }
        }
    };

    let (checks, final_default) = match arms {
        PicArms::Exhaustive(arms) => {
            let arm_blocks = arms.map_ref(&mut build_arm_block);
            let (checked_arms, _) = arms.split_last();
            let (checked_blocks, &final_default) = arm_blocks.split_last();
            let mut checks = Vec::new();
            for (arm, &arm_blk) in checked_arms.zip(checked_blocks) {
                for &vt in &arm.vtables {
                    checks.push((vt, arm_blk));
                }
            }
            (checks, final_default)
        }
        PicArms::Open(arms) => {
            let arm_blocks: Vec<RBlockId> = arms.iter().map(&mut build_arm_block).collect();
            let fallback_block = if let Some(unwind) = orig_unwind.as_ref() {
                let Ok(invoke_op) = InvokeOp::try_from_op(orig_op) else {
                    return false;
                };
                let fb_normal = func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Goto(BlockTarget::bare(merge_block)),
                });
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Invoke {
                        op: Box::new(invoke_op),
                        normal: BlockTarget::bare(fb_normal),
                        unwind: unwind.clone(),
                    },
                })
            } else {
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: vec![orig_op],
                    term: RTerm::Goto(BlockTarget::bare(merge_block)),
                })
            };
            let mut checks = Vec::new();
            for (arm, &arm_blk) in arms.iter().zip(&arm_blocks) {
                for &vt in &arm.vtables {
                    checks.push((vt, arm_blk));
                }
            }
            (checks, fallback_block)
        }
    };

    emit_vtable_eq_chain(func, block_id, fat, bool_ty, origin, &checks, final_default);
    true
}

fn emit_vtable_eq_chain(
    func: &mut Func,
    entry_block: RBlockId,
    fat: ValueId,
    bool_ty: TypeId,
    origin: crate::jir::OriginId,
    checks: &[(StrId, RBlockId)],
    final_default: RBlockId,
) {
    let mut cur_blk = entry_block;
    for (idx, &(vtable, target_blk)) in checks.iter().enumerate() {
        let next_default = if idx + 1 == checks.len() {
            final_default
        } else {
            func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Unreachable,
            })
        };
        let cond = func.push_value(bool_ty, Carrier::Baseline, origin);
        func.blocks[cur_blk].plain_ops.push(Op {
            result: Some(cond),
            origin,
            kind: OpKind::VtableEq { fat, vtable },
        });
        func.blocks[cur_blk].term = RTerm::Switch {
            scrut: cond,
            scrut_ty: bool_ty,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(target_blk),
            }],
            default: BlockTarget::bare(next_default),
        };
        cur_blk = next_default;
    }
}

/// Finds a canonical `TypeKind::Bool` `TypeId` already interned in `table`.
fn find_bool_ty(table: &TypeTable) -> Option<TypeId> {
    table.ids().find(|&id| {
        table
            .get(id)
            .is_some_and(|d| matches!(d.kind, TypeKind::Bool) && d.js.peeled == id)
    })
}

/// Resolves the type of place `(root, path)` in `func`.
fn resolve_place_ty(func: &Func, root: &Root, path: &[Proj], types: &TypeTable) -> Option<TypeId> {
    let mut ty = match *root {
        Root::Value(v) => func.values.get(v)?.ty,
        Root::Cell(c) => func.cells.get(c)?.ty,
    };
    for step in path {
        match *step {
            Proj::Deref => {
                ty = types.pointee(ty)?;
            }
            Proj::Field { ty: field_ty, .. } => {
                ty = field_ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let peeled = types.peeled(ty);
                ty = match types.get(peeled)?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                    _ => return None,
                };
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
        }
    }
    Some(ty)
}

/// Per-function context shared while planning devirtualization rewrites.
struct PlanCx<'a, S> {
    func: &'a Func,
    caller_interns: &'a Interns,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &'a BTreeMap<JsName, LinkItem>,
    vtables: &'a VtableIndex,
    world: &'a WorldClosure,
    config: DevirtConfig,
    bool_ty: Option<TypeId>,
    total_ops: usize,
    existing_vtable_eqs: usize,
    pic_budget_ok: bool,
    pic_checks_used: usize,
    def_use: DefUse,
    forwarded: HashMap<ValueId, ValueId>,
    cfg: Option<Cfg>,
    looping_blocks: Option<Vec<bool>>,
}

impl<'a, S> PlanCx<'a, S> {
    fn new(
        func: &'a Func,
        caller_interns: &'a Interns,
        funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        items: &'a BTreeMap<JsName, LinkItem>,
        vtables: &'a VtableIndex,
        world: &'a WorldClosure,
        config: DevirtConfig,
    ) -> Self {
        let def_use = DefUse::of(func);
        let incoming = Cfg::incoming_args(func);
        let mut forwarded: HashMap<ValueId, ValueId> = HashMap::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            let [args] = incoming[block_id.0 as usize].as_slice() else {
                continue;
            };
            for (position, param) in block.params.iter().enumerate() {
                if let Some(arg) = args.get(position) {
                    forwarded.insert(*param, *arg);
                }
            }
        }
        let mut total_ops = 0usize;
        let mut existing_vtable_eqs = 0usize;
        for block in &func.blocks {
            total_ops += block.plain_ops.len() + 1;
            for op in &block.plain_ops {
                if matches!(op.kind, OpKind::VtableEq { .. }) {
                    existing_vtable_eqs += 1;
                }
            }
        }
        let pic_budget_ok = config.ssa_pic
            && func.blocks.len() <= MAX_PIC_CALLER_BLOCKS
            && total_ops <= MAX_PIC_CALLER_OPS
            && existing_vtable_eqs < MAX_PIC_CHECKS_PER_CALLER;
        let bool_ty = pic_budget_ok
            .then(|| find_bool_ty(&caller_interns.types))
            .flatten();
        Self {
            func,
            caller_interns,
            funcs,
            items,
            vtables,
            world,
            config,
            bool_ty,
            total_ops,
            existing_vtable_eqs,
            pic_budget_ok,
            pic_checks_used: existing_vtable_eqs,
            def_use,
            forwarded,
            cfg: None,
            looping_blocks: None,
        }
    }

    fn cfg(&mut self) -> &Cfg {
        self.cfg.get_or_insert_with(|| Cfg::of(self.func))
    }

    fn is_looping_block(&mut self, block: RBlockId) -> bool {
        if self.looping_blocks.is_none() {
            let loops = self.cfg().looping_blocks();
            self.looping_blocks = Some(loops);
        }
        self.looping_blocks
            .as_ref()
            .and_then(|mask| mask.get(block.0 as usize).copied())
            .unwrap_or(false)
    }

    /// Collects vtable names already proven `fat.$m !== vtable` on dominating single-predecessor
    /// false-arms of `OpKind::VtableEq` switches so repeated devirtualization rounds never nest
    /// duplicate SSA PICs inside an open-world fallback arm.
    fn excluded_pic_vtables(&mut self, block: RBlockId, fat: ValueId) -> BTreeSet<&'a str> {
        let mut excluded = BTreeSet::new();
        if self.existing_vtable_eqs == 0 {
            return excluded;
        }
        let target_fat = peel_fat_value(self.func, &self.def_use, &self.forwarded, fat);
        let func = self.func;
        let def_use = &self.def_use;
        let forwarded = &self.forwarded;
        let caller_interns = self.caller_interns;
        let cfg = self.cfg.get_or_insert_with(|| Cfg::of(func));
        if !cfg.doms.is_reachable(block) {
            return excluded;
        }
        let mut cur = block;
        for _ in 0..=func.blocks.len() {
            let mut preds = cfg.reachable_preds(cur);
            if let (Some(pred), None) = (preds.next(), preds.next()) {
                if let Some((eq_fat, vt_str)) =
                    switch_false_vtable_eq(func, def_use, forwarded, caller_interns, pred, cur)
                {
                    if peel_fat_value(func, def_use, forwarded, eq_fat) == target_fat {
                        if let Some(vt_name) = caller_interns.str(vt_str) {
                            excluded.insert(vt_name);
                        }
                    }
                }
            }
            match cfg.doms.idom[cur] {
                Some(idom) if idom != cur => cur = idom,
                _ => break,
            }
        }
        excluded
    }

    fn can_emit_ssa_pic(
        &mut self,
        block: RBlockId,
        checks_needed: usize,
        matched_vtables: usize,
        exhaustive: bool,
    ) -> bool {
        if !self.pic_budget_ok || checks_needed == 0 || matched_vtables > MAX_PIC_TARGETS {
            return false;
        }
        let in_loop = self.is_looping_block(block);
        let limit = if in_loop {
            MAX_PIC_CHECKS_PER_CALLER
        } else {
            MAX_NON_LOOP_PIC_CHECKS_PER_CALLER
        };
        if self.pic_checks_used.saturating_add(checks_needed) > limit {
            return false;
        }
        // In large non-loop callers, skip multi-arm open-world SSA PIC splits and leave them to
        // Phase-C's compact ternary PIC (`emit_virtual_call`) rather than duplicating SSA blocks.
        if !exhaustive
            && matched_vtables > 1
            && !in_loop
            && (self.func.blocks.len() > MAX_MULTI_ARM_OPEN_PIC_CALLER_BLOCKS
                || self.total_ops > MAX_MULTI_ARM_OPEN_PIC_CALLER_OPS)
        {
            return false;
        }
        true
    }

    fn resolve(&self, mut v: ValueId) -> Option<&'a OpKind> {
        for _ in 0..64 {
            if let Some(def) = self.def_use.def_kind(self.func, v) {
                match def {
                    OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                    other => return Some(other),
                }
            } else {
                v = *self.forwarded.get(&v)?;
            }
        }
        None
    }

    fn is_dyn_ref(&self, ty: TypeId) -> bool {
        let table = &self.caller_interns.types;
        matches!(
            table.get(ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. })
                if matches!(table.get(*pointee).map(|d| &d.kind), Some(TypeKind::Dynamic { .. }))
        )
    }

    /// Resolves a virtual-call receiver through transparent copies, moves, subtype casts, and
    /// whole-trait-object reborrows (`&*fat` / `&mut dyn Trait -> &dyn Trait`) without peeling the
    /// unsizing `PointerCoercion` cast itself.
    fn resolve_virtual_receiver(&self, mut v: ValueId) -> Option<&'a OpKind> {
        for _ in 0..64 {
            if let Some(def) = self.def_use.def_kind(self.func, v) {
                match def {
                    OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: inner,
                        ..
                    } => v = *inner,
                    OpKind::BorrowView {
                        root: Root::Value(inner),
                        path,
                        ..
                    } if path.as_slice() == [Proj::Deref]
                        && self.is_dyn_ref(self.func.values[*inner].ty) =>
                    {
                        v = *inner;
                    }
                    other => return Some(other),
                }
            } else {
                v = *self.forwarded.get(&v)?;
            }
        }
        None
    }

    fn fn_target(&self, mut v: ValueId) -> Option<(ItemId, StrId)> {
        for _ in 0..64 {
            match self.resolve(v)? {
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(func_ref),
                    offset: 0,
                }) => return Some((func_ref.item, func_ref.link_name)),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: inner,
                    from,
                    ..
                } => {
                    if let Some(TypeKind::FnDef {
                        instance: Some(instance),
                        ..
                    }) = self.caller_interns.types.get(*from).map(|d| &d.kind)
                    {
                        return Some((instance.item, instance.link_name));
                    }
                    v = *inner;
                }
                OpKind::Cast {
                    kind: CastKind::FnPtrToPtr | CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                _ => return None,
            }
        }
        None
    }

    /// Whether the target named `name` is a body the lane built whose parameters align
    /// positionally with `args` arguments and that takes no trailing `Location`.
    fn aligned_by_name(&self, name: &str, args: usize, allow_spread: bool) -> Option<&'a Func> {
        let target = self.funcs.get(name)?.as_ref().ok()?.as_func();
        (!target.sig.abi.caller_location
            && (allow_spread || target.sig.abi.spread.is_none())
            && target.params().len() == args)
            .then_some(target)
    }

    fn aligned(&self, link_name: StrId, args: usize) -> Option<()> {
        let name = self.caller_interns.str(link_name)?;
        self.aligned_by_name(name, args, false).map(|_| ())
    }

    fn resolve_target_name(&self, target: &str) -> TargetName {
        match self.caller_interns.str_id(target) {
            Some(id) => TargetName::Existing(id),
            None => TargetName::Intern(target.to_owned()),
        }
    }

    /// The unique target of a virtual call whose receiver is the unsizing cast of a plain
    /// reference, plus the thin receiver value that replaces the fat pointer.
    fn virtual_target(
        &self,
        args: &[ValueId],
        slot: u32,
        receiver_ty: TypeId,
    ) -> Option<(ItemId, TargetName, ReceiverRewrite)> {
        let table = &self.caller_interns.types;
        let fat = *args.first()?;
        let OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v,
            from,
            ..
        } = self.resolve_virtual_receiver(fat)?
        else {
            return None;
        };
        let TypeKind::Reference {
            pointee,
            mutable: _,
        } = table.get(*from)?.kind
        else {
            return None;
        };
        if matches!(table.get(pointee)?.kind, TypeKind::Dynamic { .. }) {
            return None;
        }
        let TypeKind::Dynamic { principal, .. } = table.get(receiver_ty)?.kind else {
            return None;
        };
        let vtable_name = [pointee, table.peeled(pointee)]
            .iter()
            .find_map(|key| self.vtables.get(&(*key, principal)))?;
        let vtable = self.items.get(vtable_name.as_str())?;
        let vtable_body = vtable.jir.body()?.as_vtable()?;
        let VtableMethod::Method(method) = vtable_body.method_at_slot(slot)? else {
            return None;
        };
        let target = vtable.jir.interns()?.str(method.link_name)?;
        self.aligned_by_name(target, args.len(), false)?;
        let target_name = self.resolve_target_name(target);
        debug_assert!((v.0 as usize) < self.func.values.len());
        Some((method.item, target_name, ReceiverRewrite::ReplaceThin(*v)))
    }

    /// Validates one candidate vtable for a CHA/PIC virtual call at `slot`, checking carrier
    /// agreement, receiver concrete layout, and non-receiver argument/return type compatibility.
    fn validate_virtual_vtable(
        &self,
        vtable_name: &JsName,
        call_principal: DefinitionId,
        slot: u32,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Option<(ItemId, &'a str)> {
        let caller_table = &self.caller_interns.types;
        let vtable = self.items.get(vtable_name)?;
        let vtable_body = vtable.jir.body()?.as_vtable()?;
        if vtable_body.trait_ref != Some(call_principal) {
            return None;
        }
        let VtableMethod::Method(method) = vtable_body.method_at_slot(slot)? else {
            return None;
        };
        let target_str = vtable.jir.interns()?.str(method.link_name)?;
        let target_func = self.aligned_by_name(target_str, args.len(), self.config.ssa_pic)?;
        let target_param0 = *target_func.params().first()?;
        if target_func.values[target_param0].carrier != Carrier::Baseline {
            return None;
        }
        let callee_table = &self.items.get(target_str)?.jir.interns()?.types;
        for (&arg, &param) in args.iter().skip(1).zip(target_func.params().iter().skip(1)) {
            let arg_def = self.func.values[arg];
            let param_def = target_func.values[param];
            if arg_def.carrier != Carrier::Baseline
                || param_def.carrier != Carrier::Baseline
                || caller_table.peeled(arg_def.ty) != callee_table.peeled(param_def.ty)
            {
                return None;
            }
        }
        if let Some(res) = result {
            let res_def = self.func.values[res];
            if res_def.carrier != Carrier::Baseline
                || callee_table.is_zst(target_func.sig.result)
                || caller_table.peeled(res_def.ty) != callee_table.peeled(target_func.sig.result)
            {
                return None;
            }
            for block in &target_func.blocks {
                if let RTerm::Return(Some(ret_v)) = block.term {
                    if target_func.values[ret_v].carrier != Carrier::Baseline {
                        return None;
                    }
                }
            }
        }
        let callee_arg0_ty = *target_func.sig.arguments.first()?;
        let TypeKind::Reference {
            pointee: concrete_pt,
            ..
        } = callee_table.get(callee_table.peeled(callee_arg0_ty))?.kind
        else {
            return None;
        };
        if callee_table.peeled(concrete_pt) != callee_table.peeled(vtable_body.concrete) {
            return None;
        }
        let concrete_desc = callee_table.get(concrete_pt)?;
        if !concrete_desc.layout.is_sized() || concrete_desc.layout.is_zst() {
            return None;
        }
        Some((method.item, target_str))
    }

    /// Plans a closed-world CHA direct call OR multi-target/guarded SSA PIC for a virtual call.
    fn plan_cha_or_pic_virtual(
        &mut self,
        block: RBlockId,
        op: usize,
        args: &[ValueId],
        result: Option<ValueId>,
        slot: u32,
        receiver_ty: TypeId,
    ) -> Option<PlannedRewrite> {
        let caller_table = &self.caller_interns.types;
        let fat = *args.first()?;
        if self.func.values[fat].carrier != Carrier::Baseline {
            return None;
        }
        let TypeKind::Reference {
            pointee: dyn_ty, ..
        } = caller_table
            .get(caller_table.peeled(self.func.values[fat].ty))?
            .kind
        else {
            return None;
        };
        let TypeKind::Dynamic {
            principal: Some(fat_principal),
            ..
        } = caller_table.get(caller_table.peeled(dyn_ty))?.kind
        else {
            return None;
        };
        if caller_table.is_zst(dyn_ty) || caller_table.needs_clone(dyn_ty) {
            return None;
        }
        let TypeKind::Dynamic {
            principal: Some(call_principal),
            ..
        } = caller_table.get(caller_table.peeled(receiver_ty))?.kind
        else {
            return None;
        };
        if fat_principal != call_principal {
            return None;
        }
        let WorldClosure::Analyzed(cha) = self.world else {
            return None;
        };
        let (vtables, world_complete) = cha.targets.get(&call_principal)?.vtables()?;
        let excluded = self.excluded_pic_vtables(block, fat);

        // Validate each candidate vtable and group vtables resolving to the same target method.
        let mut grouped: Vec<(Vec<&JsName>, ItemId, &'a str)> = Vec::new();
        let mut witnesses: Vec<VtablePicGuard> = Vec::new();
        let mut all_matched = true;
        let mut matched_vtables = 0usize;
        for vt_name in vtables {
            if excluded.contains(vt_name.as_str()) {
                all_matched = false;
                continue;
            }
            let Some((item, target_str)) =
                self.validate_virtual_vtable(vt_name, call_principal, slot, args, result)
            else {
                all_matched = false;
                continue;
            };
            matched_vtables += 1;
            witnesses.push(VtablePicGuard {
                vtable: vt_name.clone(),
                slot,
                target: Some(JsName::new(target_str.to_owned())),
            });
            if let Some((vts, _, _)) = grouped.iter_mut().find(|(_, _, t)| *t == target_str) {
                vts.push(vt_name);
            } else {
                grouped.push((vec![vt_name], item, target_str));
            }
        }
        if grouped.is_empty() {
            return None;
        }
        let effective_complete = world_complete && all_matched;

        // Monomorphic closed-world CHA (even when multiple vtables share the exact same target fn).
        if effective_complete && grouped.len() == 1 {
            let (_, item, target_str) = grouped[0];
            return Some(DevirtRewrite::DirectCall {
                block,
                op,
                item,
                target: self.resolve_target_name(target_str),
                receiver: ReceiverRewrite::DerefDyn { fat, dyn_ty },
                witnesses,
            });
        }

        // Multi-target (2..=4) or open-world guarded (1..=4) SSA PIC.
        let (checks_needed, arms) = if effective_complete {
            // Place the arm with the most vtables last so `default` skips the most checks.
            grouped.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0[0].cmp(b.0[0])));
            let grouped = AtLeastTwo::from_vec(grouped)?;
            let checks_needed: usize = grouped.split_last().0.map(|(vts, _, _)| vts.len()).sum();
            if !self.can_emit_ssa_pic(block, checks_needed, matched_vtables, true) {
                return None;
            }
            let arms = grouped.map(|(vts, item, target_str)| PicVirtualArm {
                vtables: vts
                    .into_iter()
                    .map(|vt| self.resolve_target_name(vt.as_str()))
                    .collect(),
                item,
                target: self.resolve_target_name(target_str),
            });
            (checks_needed, PicArms::Exhaustive(arms))
        } else {
            let grouped = NonEmpty::from_vec(grouped)?;
            let checks_needed = matched_vtables;
            if !self.can_emit_ssa_pic(block, checks_needed, matched_vtables, false) {
                return None;
            }
            let map_arm = |(vts, item, target_str): (Vec<&JsName>, ItemId, &str)| PicVirtualArm {
                vtables: vts
                    .into_iter()
                    .map(|vt| self.resolve_target_name(vt.as_str()))
                    .collect(),
                item,
                target: self.resolve_target_name(target_str),
            };
            let arms = NonEmpty::new(
                map_arm(grouped.first),
                grouped.rest.into_iter().map(map_arm).collect(),
            );
            (checks_needed, PicArms::Open(arms))
        };
        let bool_ty = self.bool_ty?;
        self.pic_checks_used += checks_needed;
        Some(DevirtRewrite::PicVirtual {
            block,
            op,
            fat,
            dyn_ty,
            bool_ty,
            arms,
            witnesses,
        })
    }

    /// Validates one candidate vtable for `DropGlue::Dynamic` (`slot == 0`), returning
    /// `Some(None)` for a verified no-op drop (`drop_in_place == None`) or
    /// `Some(Some((item, target_str)))` for a verified concrete `drop_in_place` body.
    fn validate_drop_vtable(
        &self,
        vtable_name: &JsName,
        principal: DefinitionId,
    ) -> Option<Option<(ItemId, &'a str)>> {
        let vtable = self.items.get(vtable_name)?;
        let vtable_body = vtable.jir.body()?.as_vtable()?;
        if vtable_body.trait_ref != Some(principal) {
            return None;
        }
        let Some(drop_ref) = vtable_body.drop_in_place else {
            return Some(None);
        };
        let target_str = vtable.jir.interns()?.str(drop_ref.link_name)?;
        let target_func = self.aligned_by_name(target_str, 1, false)?;
        let param0 = *target_func.params().first()?;
        if target_func.values[param0].carrier != Carrier::Baseline {
            return None;
        }
        let callee_table = &self.items.get(target_str)?.jir.interns()?.types;
        if !callee_table.is_zst(target_func.sig.result) {
            return None;
        }
        let arg0_ty = *target_func.sig.arguments.first()?;
        let concrete_pt = callee_table.pointee(arg0_ty)?;
        if callee_table.peeled(concrete_pt) != callee_table.peeled(vtable_body.concrete) {
            return None;
        }
        let concrete_desc = callee_table.get(concrete_pt)?;
        if !concrete_desc.layout.is_sized() || concrete_desc.layout.is_zst() {
            return None;
        }
        Some(Some((drop_ref.item, target_str)))
    }

    /// Plans closed-world no-op elimination, monomorphic direct drop, or SSA PIC for
    /// `OpKind::Drop { root, path, glue: DropGlue::Dynamic }`.
    fn plan_cha_or_pic_dynamic_drop(
        &mut self,
        block: RBlockId,
        op: usize,
        root: &Root,
        path: &[Proj],
    ) -> Option<PlannedRewrite> {
        let caller_table = &self.caller_interns.types;
        let place_ty = resolve_place_ty(self.func, root, path, caller_table)?;
        let TypeKind::Dynamic {
            principal: Some(principal),
            ..
        } = caller_table.get(caller_table.peeled(place_ty))?.kind
        else {
            return None;
        };
        let WorldClosure::Analyzed(cha) = self.world else {
            return None;
        };
        let (vtables, world_complete) = cha.targets.get(&principal)?.vtables()?;

        // Check for closed-world all-noop dynamic drop first: works for ANY projected `(root, path)`.
        if world_complete {
            let mut all_noop = true;
            let mut noop_witnesses = Vec::with_capacity(vtables.len());
            for vt_name in vtables {
                let is_noop = self
                    .items
                    .get(vt_name)
                    .and_then(|item| item.jir.body())
                    .and_then(|body| body.as_vtable())
                    .is_some_and(|vb| {
                        vb.trait_ref == Some(principal) && vb.drop_in_place.is_none()
                    });
                if !is_noop {
                    all_noop = false;
                    break;
                }
                noop_witnesses.push(VtablePicGuard {
                    vtable: vt_name.clone(),
                    slot: 0,
                    target: None,
                });
            }
            if all_noop {
                return Some(DevirtRewrite::NoopDynamicDrop {
                    block,
                    op,
                    witnesses: noop_witnesses,
                });
            }
        }

        // Direct or PIC dynamic drop requires a fat-pointer `ValueId` (`Root::Value(fat)` + `[Proj::Deref]`).
        let (Root::Value(fat), [Proj::Deref]) = (*root, path) else {
            return None;
        };
        if self.func.values[fat].carrier != Carrier::Baseline {
            return None;
        }
        let dyn_ty = caller_table.pointee(self.func.values[fat].ty)?;
        if caller_table.is_zst(dyn_ty) || caller_table.needs_clone(dyn_ty) {
            return None;
        }

        let excluded = self.excluded_pic_vtables(block, fat);

        type DropArmGroup<'g> = (Vec<&'g JsName>, Option<(ItemId, &'g str)>);
        let mut grouped: Vec<DropArmGroup<'a>> = Vec::new();
        let mut witnesses: Vec<VtablePicGuard> = Vec::new();
        let mut all_matched = true;
        let mut matched_vtables = 0usize;
        for vt_name in vtables {
            if excluded.contains(vt_name.as_str()) {
                all_matched = false;
                continue;
            }
            let Some(drop_target) = self.validate_drop_vtable(vt_name, principal) else {
                all_matched = false;
                continue;
            };
            matched_vtables += 1;
            witnesses.push(VtablePicGuard {
                vtable: vt_name.clone(),
                slot: 0,
                target: drop_target.map(|(_, s)| JsName::new(s.to_owned())),
            });
            let match_key = drop_target.map(|(_, s)| s);
            if let Some((vts, _)) = grouped
                .iter_mut()
                .find(|(_, existing)| existing.map(|(_, s)| s) == match_key)
            {
                vts.push(vt_name);
            } else {
                grouped.push((vec![vt_name], drop_target));
            }
        }
        if grouped.is_empty() {
            return None;
        }
        let effective_complete = world_complete && all_matched;

        if effective_complete && grouped.len() == 1 {
            return match grouped[0].1 {
                None => Some(DevirtRewrite::NoopDynamicDrop {
                    block,
                    op,
                    witnesses,
                }),
                Some((item, target_str)) => Some(DevirtRewrite::DirectDynamicDrop {
                    block,
                    op,
                    fat,
                    dyn_ty,
                    item,
                    target: self.resolve_target_name(target_str),
                    witnesses,
                }),
            };
        }

        let (checks_needed, arms) = if effective_complete {
            // Place the largest arm (preferring no-op drop on tie) last as the unconditional `default`.
            grouped.sort_by(|a, b| {
                a.0.len()
                    .cmp(&b.0.len())
                    .then_with(|| a.1.is_none().cmp(&b.1.is_none()))
                    .then_with(|| a.0[0].cmp(b.0[0]))
            });
            let grouped = AtLeastTwo::from_vec(grouped)?;
            let checks_needed: usize = grouped.split_last().0.map(|(vts, _)| vts.len()).sum();
            if !self.can_emit_ssa_pic(block, checks_needed, matched_vtables, true) {
                return None;
            }
            let arms = grouped.map(|(vts, target)| PicDropArm {
                vtables: vts
                    .into_iter()
                    .map(|vt| self.resolve_target_name(vt.as_str()))
                    .collect(),
                target: target.map(|(item, s)| (item, self.resolve_target_name(s))),
            });
            (checks_needed, PicArms::Exhaustive(arms))
        } else {
            let grouped = NonEmpty::from_vec(grouped)?;
            let checks_needed = matched_vtables;
            if !self.can_emit_ssa_pic(block, checks_needed, matched_vtables, false) {
                return None;
            }
            let map_arm = |(vts, target): DropArmGroup<'_>| PicDropArm {
                vtables: vts
                    .into_iter()
                    .map(|vt| self.resolve_target_name(vt.as_str()))
                    .collect(),
                target: target.map(|(item, s)| (item, self.resolve_target_name(s))),
            };
            let arms = NonEmpty::new(
                map_arm(grouped.first),
                grouped.rest.into_iter().map(map_arm).collect(),
            );
            (checks_needed, PicArms::Open(arms))
        };
        let bool_ty = self.bool_ty?;
        self.pic_checks_used += checks_needed;
        Some(DevirtRewrite::PicDynamicDrop {
            block,
            op,
            fat,
            dyn_ty,
            bool_ty,
            arms,
            witnesses,
        })
    }
}

fn peel_fat_value(
    func: &Func,
    def_use: &DefUse,
    forwarded: &HashMap<ValueId, ValueId>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..64 {
        if let Some(def) = def_use.def_kind(func, v) {
            match def {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                _ => break,
            }
        } else if let Some(&arg) = forwarded.get(&v) {
            v = arg;
        } else {
            break;
        }
    }
    v
}

fn resolve_vtable_eq_scrut(
    func: &Func,
    def_use: &DefUse,
    forwarded: &HashMap<ValueId, ValueId>,
    mut v: ValueId,
) -> Option<(ValueId, StrId, bool)> {
    let mut negated = false;
    for _ in 0..16 {
        if let Some(def) = def_use.def_kind(func, v) {
            match def {
                OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v: inner,
                    ..
                } => {
                    negated = !negated;
                    v = *inner;
                }
                OpKind::VtableEq { fat, vtable } => return Some((*fat, *vtable, negated)),
                _ => return None,
            }
        } else if let Some(&arg) = forwarded.get(&v) {
            v = arg;
        } else {
            return None;
        }
    }
    None
}

fn switch_false_vtable_eq(
    func: &Func,
    def_use: &DefUse,
    forwarded: &HashMap<ValueId, ValueId>,
    caller_interns: &Interns,
    pred: RBlockId,
    cur: RBlockId,
) -> Option<(ValueId, StrId)> {
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &func.blocks[pred].term
    else {
        return None;
    };
    let (eq_fat, vtable, negated) = resolve_vtable_eq_scrut(func, def_use, forwarded, *scrut)?;
    let (false_val, true_val) = if negated {
        (1u128, 0u128)
    } else {
        (0u128, 1u128)
    };
    if cases
        .iter()
        .any(|c| c.value != false_val && c.target.block == cur)
    {
        return None;
    }
    let table = &caller_interns.types;
    let guaranteed_false = if default.block == cur {
        let is_bool = matches!(
            table.get(table.peeled(*scrut_ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        );
        is_bool && cases.iter().any(|c| c.value == true_val)
    } else {
        cases
            .iter()
            .any(|c| c.value == false_val && c.target.block == cur)
    };
    guaranteed_false.then_some((eq_fat, vtable))
}

/// Read-only devirtualization analysis over one function, returning [`Decision::Skip`] when no
/// site qualifies or [`Decision::Rewrite`] carrying the non-empty planned rewrites in block/op
/// order.
fn plan<S>(
    func: &Func,
    caller_interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    items: &BTreeMap<JsName, LinkItem>,
    vtables: &VtableIndex,
    world: &WorldClosure,
    config: DevirtConfig,
) -> Decision<(), NonEmpty<PlannedRewrite>> {
    let mut cx: Option<PlanCx<'_, S>> = None;
    let mut rewrites = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_index, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    track_caller: CallerLocation::None | CallerLocation::NotTracked,
                    semantic,
                } if !semantic.is_host() => {
                    let planned = match callee {
                        RCallee::Indirect { function, .. } => {
                            let cx = cx.get_or_insert_with(|| {
                                PlanCx::new(
                                    func,
                                    caller_interns,
                                    funcs,
                                    items,
                                    vtables,
                                    world,
                                    config,
                                )
                            });
                            cx.fn_target(*function).and_then(|(item, link_name)| {
                                cx.aligned(link_name, args.len())?;
                                Some(DevirtRewrite::DirectCall {
                                    block: block_id,
                                    op: op_index,
                                    item,
                                    target: TargetName::Existing(link_name),
                                    receiver: ReceiverRewrite::Keep,
                                    witnesses: Vec::new(),
                                })
                            })
                        }
                        RCallee::Virtual { slot, receiver } => {
                            let cx = cx.get_or_insert_with(|| {
                                PlanCx::new(
                                    func,
                                    caller_interns,
                                    funcs,
                                    items,
                                    vtables,
                                    world,
                                    config,
                                )
                            });
                            if let Some((item, target, receiver)) =
                                cx.virtual_target(args, *slot, *receiver)
                            {
                                Some(DevirtRewrite::DirectCall {
                                    block: block_id,
                                    op: op_index,
                                    item,
                                    target,
                                    receiver,
                                    witnesses: Vec::new(),
                                })
                            } else {
                                cx.plan_cha_or_pic_virtual(
                                    block_id, op_index, args, op.result, *slot, *receiver,
                                )
                            }
                        }
                        _ => None,
                    };
                    rewrites.extend(planned);
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Dynamic,
                } => {
                    let cx = cx.get_or_insert_with(|| {
                        PlanCx::new(func, caller_interns, funcs, items, vtables, world, config)
                    });
                    rewrites
                        .extend(cx.plan_cha_or_pic_dynamic_drop(block_id, op_index, root, path));
                }
                _ => {}
            }
        }
    }
    match NonEmpty::from_vec(rewrites) {
        Some(plan) => Decision::Rewrite(plan),
        None => Decision::Skip(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, Linkage};
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, Body, DirectItemRef, Signature};
    use crate::jir::types::{
        EnumMeta, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructMeta, TypeDescriptor,
    };
    use crate::jir::OriginId;
    use mires_object::index_vec::IndexVec;

    const O: OriginId = OriginId(0);
    const I32: TypeId = TypeId(1);
    const FN_PTR: TypeId = TypeId(10);
    const REF_I32: TypeId = TypeId(2);
    const DYN_TRAIT: TypeId = TypeId(3);
    const REF_DYN_TRAIT: TypeId = TypeId(4);
    const U32: TypeId = TypeId(5);
    const TRAIT_DEF: DefinitionId = DefinitionId {
        crate_id: 7,
        local_hash: 99,
    };

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn sig(args: usize) -> Signature {
        Signature {
            arguments: vec![I32; args],
            result: I32,
            abi: AbiSignature {
                parameters: args as u16,
                ..AbiSignature::default()
            },
        }
    }

    fn interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(I32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: FN_PTR,
            name: None,
            kind: TypeKind::FnPtr {
                sig: crate::jir::SigId(0),
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts::plain(FN_PTR),
        });
        interns
    }

    /// `fn g(x) { return x; }`
    fn identity() -> Func {
        let mut b = FuncBuilder::new(item(2), sig(1));
        let x = b.param(I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        b.finish()
    }

    /// `fn f(p) { return (CONST g)(p); }` — or, with `constant` false, through its own
    /// parameter, whose target no trace can name.
    fn calls_through_pointer(g: StrId, constant: bool) -> Func {
        let mut b = FuncBuilder::new(
            item(1),
            Signature {
                arguments: vec![I32, FN_PTR],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(I32, O);
        let fnptr = b.param(FN_PTR, O);
        let function = if constant {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(DirectItemRef {
                        item: item(2),
                        link_name: g,
                    }),
                    offset: 0,
                }),
                FN_PTR,
                O,
            )
        } else {
            fnptr
        };
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function,
                    signature: FN_PTR,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    }

    fn setup(
        constant: bool,
    ) -> (
        Interns,
        BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>>,
    ) {
        let mut interns = interns();
        let g = interns.intern_str("g");
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::new("g".to_owned()),
            Ok(identity()
                .into_verified(&interns.types)
                .expect("g verifies")),
        );
        funcs.insert(
            JsName::new("f".to_owned()),
            Ok(calls_through_pointer(g, constant)
                .into_verified(&interns.types)
                .expect("f verifies")),
        );
        (interns, funcs)
    }

    fn link_item(name: &str, kind: ItemKind, interns: Arc<Interns>) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: String::new(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_summary_with_interns(
                crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None)
                    .with_kind(kind),
                interns,
            ),
        }
    }

    fn devirt(
        interns: &Interns,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>>,
    ) -> DevirtStats {
        let shared = Arc::new(interns.clone());
        let mut items: BTreeMap<JsName, LinkItem> = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    link_item(name.as_str(), ItemKind::Fn, Arc::clone(&shared)),
                )
            })
            .collect();
        let live: BTreeSet<JsName> = items.keys().cloned().collect();
        let vtables = VtableIndex::new();
        run(funcs, &mut items, &vtables, &live)
    }

    #[test]
    fn a_constant_fn_pointer_call_becomes_direct() {
        let (interns, mut funcs) = setup(true);
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 1);
        let f = funcs
            .get(&JsName::new("f".to_owned()))
            .and_then(|f| f.as_ref().ok())
            .expect("f");
        let g = interns.str_id("g").unwrap().0;
        let direct = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if link_name.0 == g
            )
        });
        assert!(direct, "the dispatch was rewritten to a direct call");
    }

    #[test]
    fn a_non_unique_target_is_left_alone() {
        let (interns, mut funcs) = setup(false);
        let before = funcs.clone();
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 0);
        assert_eq!(
            funcs.get(&JsName::new("f".to_owned())),
            before.get(&JsName::new("f".to_owned())),
            "an unknown fn pointer keeps its indirect call"
        );
    }

    #[test]
    fn a_misaligned_target_is_left_alone() {
        // `g` takes one argument; the call passes two: the rewrite must not happen.
        let mut interns = interns();
        let g = interns.intern_str("g");
        let mut b = FuncBuilder::new(item(1), sig(3));
        let p = b.param(I32, O);
        let q = b.param(I32, O);
        let _ = b.param(I32, O);
        let function = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(DirectItemRef {
                    item: item(2),
                    link_name: g,
                }),
                offset: 0,
            }),
            FN_PTR,
            O,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function,
                    signature: FN_PTR,
                },
                args: vec![p, q],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::new("g".to_owned()),
            Ok(identity()
                .into_verified(&interns.types)
                .expect("g verifies")),
        );
        funcs.insert(
            JsName::new("f".to_owned()),
            Ok(b.finish()
                .into_verified(&interns.types)
                .expect("f verifies")),
        );
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 0);
    }

    #[test]
    fn translation_validation_devirtualize_preserves_semantics() {
        let (interns, mut funcs) = setup(true);
        let f_before = funcs
            .get(&JsName::new("f".to_owned()))
            .and_then(|r| r.as_ref().ok())
            .expect("f before")
            .clone();
        let g_func = funcs
            .get(&JsName::new("g".to_owned()))
            .and_then(|r| r.as_ref().ok())
            .expect("g")
            .clone();
        let stats = devirt(&interns, &mut funcs);
        assert_eq!(stats.applied, 1);
        let f_after = funcs
            .get(&JsName::new("f".to_owned()))
            .and_then(|r| r.as_ref().ok())
            .expect("f after")
            .clone();

        let g_str = interns.str_id("g").unwrap();
        let callees = BTreeMap::from([(g_str, g_func.as_func())]);
        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![
            Box::new(|_| {
                vec![
                    mires_interp::Value::from_int(0, mires_interp::IntWidth::W32, true),
                    mires_interp::Value::from_int(7, mires_interp::IntWidth::W32, true),
                ]
            }),
            Box::new(|_| {
                vec![
                    mires_interp::Value::from_int(
                        (-99_i32) as u32 as u128,
                        mires_interp::IntWidth::W32,
                        true,
                    ),
                    mires_interp::Value::from_int(123, mires_interp::IntWidth::W32, true),
                ]
            }),
        ];
        mires_interp::compare_funcs_resolved(
            &f_before,
            &f_after,
            &interns.types,
            &interns,
            &hooks,
            mires_interp::CalleeResolution::WithMaps {
                before: Some(&callees),
                after: Some(&callees),
                trace: mires_interp::ResolvedCallTrace::Keep,
            },
            &cases,
        )
        .expect("devirtualization must preserve observable JIR-R semantics");
    }

    fn dyn_interns() -> Interns {
        let mut interns = interns();
        let base_js = JsFacts::plain;
        interns.intern_type(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: base_js(REF_I32),
        });
        interns.intern_type(TypeDescriptor {
            id: DYN_TRAIT,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(TRAIT_DEF),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: base_js(DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_DYN_TRAIT,
            name: None,
            kind: TypeKind::Reference {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
            js: base_js(REF_DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..base_js(U32)
            },
        });
        interns
    }

    fn concrete_method_func() -> Func {
        let mut b = FuncBuilder::new(
            item(20),
            Signature {
                arguments: vec![REF_I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(REF_I32, O);
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    }

    fn make_vtable_item(
        name: &str,
        concrete: TypeId,
        method_item: ItemId,
        method_name: &str,
    ) -> LinkItem {
        let mut vt_interns = dyn_interns();
        let method_str = vt_interns.intern_str(method_name);
        let vt_interns = Arc::new(vt_interns);
        let mut vt = link_item(name, ItemKind::Vtable, Arc::clone(&vt_interns));
        let body = Body::Vtable(mires_object::jir::semantic::VtableBody {
            item: item(30),
            concrete,
            trait_ref: Some(TRAIT_DEF),
            drop_in_place: None,
            size: 4,
            align: std::num::NonZeroU64::new(4).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: method_item,
                link_name: method_str,
            })],
        });
        vt.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(body.item()),
            )
            .with_kind(ItemKind::Vtable),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            vt_interns,
        );
        vt
    }

    #[test]
    fn cross_crate_virtual_call_interns_target_into_caller() {
        // Caller's `Interns` does NOT intern `concrete_method` beforehand.
        let caller_interns = Arc::new(dyn_interns());
        assert!(!caller_interns.contains_str("concrete_method"));

        let mut b = FuncBuilder::new(
            item(10),
            Signature {
                arguments: vec![REF_I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let thin = b.param(REF_I32, O);
        let fat = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: thin,
                from: REF_I32,
                to: REF_DYN_TRAIT,
            },
            REF_DYN_TRAIT,
            O,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::new("caller".to_owned()),
            Ok(b.finish()
                .into_verified(&caller_interns.types)
                .expect("caller verifies")),
        );
        funcs.insert(
            JsName::new("concrete_method".to_owned()),
            Ok(concrete_method_func()
                .into_verified(&dyn_interns().types)
                .expect("concrete_method verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        items.insert(
            JsName::new("caller".to_owned()),
            link_item("caller", ItemKind::Fn, Arc::clone(&caller_interns)),
        );
        items.insert(
            JsName::new("concrete_method".to_owned()),
            link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::new("vt_i32".to_owned()),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        let mut vtables = VtableIndex::new();
        vtables.insert((I32, Some(TRAIT_DEF)), "vt_i32".to_owned());
        let live: BTreeSet<JsName> = items.keys().cloned().collect();

        let stats = run(&mut funcs, &mut items, &vtables, &live);
        assert_eq!(stats.applied, 1);

        let updated_interns = items
            .get("caller")
            .and_then(|it| it.jir.interns())
            .expect("updated caller interns");
        let caller = funcs.get("caller").unwrap().as_ref().unwrap();
        caller.verify(&updated_interns.types).expect("verifies");
        let direct_name =
            caller
                .blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .find_map(|op| match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } => Some((updated_interns.str(*link_name), args.clone())),
                    _ => None,
                });
        assert_eq!(direct_name, Some((Some("concrete_method"), vec![thin])));
    }

    #[test]
    fn closed_world_cha_devirtualizes_unique_vtable_and_unwraps_receiver() {
        let mut b = FuncBuilder::new(
            item(11),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(REF_DYN_TRAIT, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let cha_caller = b.finish();

        let run_case = |extra_vtable: bool, export_caller: bool| -> (DevirtStats, Func, Interns) {
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            let base_interns = dyn_interns();
            funcs.insert(
                JsName::new("caller".to_owned()),
                Ok(cha_caller
                    .clone()
                    .into_verified(&base_interns.types)
                    .expect("cha_caller verifies")),
            );
            funcs.insert(
                JsName::new("concrete_method".to_owned()),
                Ok(concrete_method_func()
                    .into_verified(&base_interns.types)
                    .expect("concrete_method verifies")),
            );

            let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            let mut caller_item = link_item("caller", ItemKind::Fn, Arc::new(dyn_interns()));
            if export_caller {
                caller_item.linkage = Linkage::exported("caller".into());
            }
            items.insert(JsName::new("caller".to_owned()), caller_item);
            items.insert(
                JsName::new("concrete_method".to_owned()),
                link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
            );
            items.insert(
                JsName::new("vt_i32".to_owned()),
                make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
            );
            if extra_vtable {
                items.insert(
                    JsName::new("vt_u32".to_owned()),
                    make_vtable_item("vt_u32", U32, item(21), "other_method"),
                );
            }
            let vtables = VtableIndex::new();
            let live: BTreeSet<JsName> = items.keys().cloned().collect();
            let stats = run(&mut funcs, &mut items, &vtables, &live);
            let out_func = funcs.remove("caller").unwrap().unwrap().into_inner();
            let out_interns = items.get("caller").unwrap().jir.interns().unwrap().clone();
            (stats, out_func, out_interns)
        };

        // Closed world with exactly one live vtable: devirtualizes via `OpKind::Deref(fat)`.
        let (stats, out_func, out_interns) = run_case(false, false);
        assert_eq!(stats.applied, 1);
        out_func
            .verify(&out_interns.types)
            .expect("CHA func verifies");
        let ops = &out_func.blocks[FuncBuilder::ENTRY].plain_ops;
        assert_eq!(ops.len(), 2);
        let data_val = match &ops[0].kind {
            OpKind::Deref(ptr) => {
                assert_eq!(*ptr, fat);
                ops[0].result.expect("deref result")
            }
            other => panic!("expected Deref(fat) before CHA call, got {other:?}"),
        };
        assert_eq!(out_func.values[data_val].ty, DYN_TRAIT);
        assert!(matches!(
            &ops[1].kind,
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } if out_interns.str(*link_name) == Some("concrete_method")
                && args.as_slice() == [data_val]
        ));

        // Multiple live vtables for the same principal: CHA must NOT fire.
        let (stats_multi, _, _) = run_case(true, false);
        assert_eq!(stats_multi.applied, 0);

        // Exported function accepting `&dyn Trait`: CHA must NOT fire.
        let (stats_export, _, _) = run_case(false, true);
        assert_eq!(stats_export.applied, 0);
    }

    #[test]
    fn cha_disqualify_memo_matches_through_pointers_walk_across_cycles_and_shared_table() {
        use crate::jir::types::{FieldDescriptor, FieldKey, TypeWalk, VariantDescriptor};

        const TRAIT_A: DefinitionId = TRAIT_DEF;
        const TRAIT_B: DefinitionId = DefinitionId {
            crate_id: 7,
            local_hash: 100,
        };
        const DYN_B: TypeId = TypeId(30);
        const NODE_PTR: TypeId = TypeId(31);
        const NODE_ENUM: TypeId = TypeId(32);
        const PHANTOM_B: TypeId = TypeId(33);
        const OUTER_STRUCT: TypeId = TypeId(34);
        const MISSING_TY: TypeId = TypeId(999);
        const REF_MISSING: TypeId = TypeId(35);

        let mut base = dyn_interns();
        let empty_js = JsFacts::plain;
        let v_rec = base.intern_str("Rec");
        let v_dyn = base.intern_str("Dyn");
        let s_phantom = base.intern_str("Phantom");
        let s_outer = base.intern_str("Outer");
        let f0 = base.intern_str("_0");

        base.intern_type(TypeDescriptor {
            id: DYN_B,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(TRAIT_B),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: empty_js(DYN_B),
        });
        base.intern_type(TypeDescriptor {
            id: NODE_PTR,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: NODE_ENUM,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: empty_js(NODE_PTR),
        });
        base.intern_type(TypeDescriptor {
            id: NODE_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 32,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_rec,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: NODE_PTR,
                                offset: 0,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_dyn,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: REF_DYN_TRAIT,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: crate::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::MIN),
            js: empty_js(NODE_ENUM),
        });
        // `Adt::args` carries `DYN_B`, which `TypeWalk::ThroughPointers` must NOT traverse.
        base.intern_type(TypeDescriptor {
            id: PHANTOM_B,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 33,
                },
                args: vec![DYN_B],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_phantom,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: empty_js(PHANTOM_B),
        });
        base.intern_type(TypeDescriptor {
            id: OUTER_STRUCT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 34,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: NODE_PTR,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: PHANTOM_B,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
            js: empty_js(OUTER_STRUCT),
        });
        base.intern_type(TypeDescriptor {
            id: REF_MISSING,
            name: None,
            kind: TypeKind::Reference {
                pointee: MISSING_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: empty_js(REF_MISSING),
        });

        let expected_for = |root: TypeId| -> (bool, BTreeSet<DefinitionId>) {
            let mut ok = true;
            let mut disq = BTreeSet::new();
            base.types
                .visit_types(root, TypeWalk::ThroughPointers, &mut |cur| {
                    if !ok {
                        return;
                    }
                    match base.types.get(cur).map(|d| &d.kind) {
                        None => ok = false,
                        Some(TypeKind::Dynamic {
                            principal: Some(p), ..
                        }) => {
                            disq.insert(*p);
                        }
                        _ => {}
                    }
                });
            (ok, disq)
        };

        let mut memo = ChaDisqualifyMemo::default();
        let mut disqualified = BTreeSet::new();
        let mut expected_all = BTreeSet::new();
        // Query in repeated/overlapping orders over the same `TypeTable`.
        for root in [PHANTOM_B, NODE_ENUM, OUTER_STRUCT, NODE_PTR, OUTER_STRUCT] {
            let (exp_ok, exp_disq) = expected_for(root);
            assert!(exp_ok);
            expected_all.extend(exp_disq);
            assert!(memo.disqualify_dyn_principals(root, &base.types, &mut disqualified));
        }
        assert_eq!(disqualified, expected_all);
        assert!(disqualified.contains(&TRAIT_A));
        assert!(!disqualified.contains(&TRAIT_B));

        // Missing descriptor must return `false` just like the unmemoized walk.
        let (exp_missing_ok, _) = expected_for(REF_MISSING);
        assert!(!exp_missing_ok);
        assert!(!memo.disqualify_dyn_principals(REF_MISSING, &base.types, &mut disqualified));
    }

    #[test]
    fn func_has_devirt_candidate_matches_plain_and_invoke_dispatches() {
        use crate::jir::repr::{BlockTarget, CallLikeThrowingOpKind};

        assert!(!func_has_devirt_candidate(&identity()));
        assert!(!func_has_virtual_candidate(&identity()));

        let mut base = dyn_interns();
        let g = base.intern_str("g");
        let indirect_plain = calls_through_pointer(g, true);
        assert!(func_has_devirt_candidate(&indirect_plain));
        assert!(!func_has_virtual_candidate(&indirect_plain));

        // Direct call only -> not a candidate.
        let mut direct_only = FuncBuilder::new(item(40), sig(1));
        let x = direct_only.param(I32, O);
        let r = direct_only.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: g,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        direct_only.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        assert!(!func_has_devirt_candidate(&direct_only.finish()));

        // Virtual call inside `RTerm::Invoke` -> candidate and virtual candidate.
        let mut invoke_virt = FuncBuilder::new(
            item(41),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = invoke_virt.param(REF_DYN_TRAIT, O);
        let normal = invoke_virt.block();
        let unwind = invoke_virt.block();
        let res = invoke_virt.invoke_op(
            FuncBuilder::ENTRY,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        invoke_virt.terminate(normal, RTerm::Return(Some(res)));
        invoke_virt.terminate(unwind, RTerm::Throw(None));
        let invoke_func = invoke_virt.finish();
        assert!(func_has_devirt_candidate(&invoke_func));
        assert!(func_has_virtual_candidate(&invoke_func));

        // Tracked caller location -> excluded from devirt candidates.
        let mut tracked = FuncBuilder::new(
            item(42),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat2 = tracked.param(REF_DYN_TRAIT, O);
        let r2 = tracked.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat2],
                track_caller: CallerLocation::Forward,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        tracked.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r2)));
        assert!(!func_has_devirt_candidate(&tracked.finish()));
    }

    #[test]
    fn parallel_devirt_and_cha_over_many_callers_preserves_deterministic_interns_and_stats() {
        // Build 80 functions (above both the 64-func pre-filter threshold and 32-func CHA parallel
        // threshold): 60 non-candidates, 10 indirect callers, and 10 CHA virtual callers sharing
        // one `Interns` universe without `concrete_method` pre-interned.
        let mut shared_interns_val = dyn_interns();
        let g_str = shared_interns_val.intern_str("g");
        let shared_interns = Arc::new(shared_interns_val);
        assert!(!shared_interns.contains_str("concrete_method"));

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();

        funcs.insert(
            JsName::new("g".to_owned()),
            Ok(identity()
                .into_verified(&shared_interns.types)
                .expect("g verifies")),
        );
        items.insert(
            JsName::new("g".to_owned()),
            link_item("g", ItemKind::Fn, Arc::clone(&shared_interns)),
        );
        funcs.insert(
            JsName::new("concrete_method".to_owned()),
            Ok(concrete_method_func()
                .into_verified(&shared_interns.types)
                .expect("concrete_method verifies")),
        );
        items.insert(
            JsName::new("concrete_method".to_owned()),
            link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::new("vt_i32".to_owned()),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        for i in 0..60u64 {
            let name = format!("plain_{i:03}");
            funcs.insert(
                JsName::new(name.clone()),
                Ok(identity()
                    .into_verified(&shared_interns.types)
                    .expect("plain verifies")),
            );
            items.insert(
                JsName::new(name.clone()),
                link_item(&name, ItemKind::Fn, Arc::clone(&shared_interns)),
            );
        }

        let mut expected_items = BTreeSet::new();
        for i in 0..10u64 {
            let name = format!("ind_{i:03}");
            expected_items.insert(JsName::new(name.clone()));
            funcs.insert(
                JsName::new(name.clone()),
                Ok(calls_through_pointer(g_str, true)
                    .into_verified(&shared_interns.types)
                    .expect("ind verifies")),
            );
            items.insert(
                JsName::new(name.clone()),
                link_item(&name, ItemKind::Fn, Arc::clone(&shared_interns)),
            );
        }

        for i in 0..10u64 {
            let name = format!("virt_{i:03}");
            expected_items.insert(JsName::new(name.clone()));
            let mut b = FuncBuilder::new(
                item(100 + i),
                Signature {
                    arguments: vec![REF_DYN_TRAIT],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let fat = b.param(REF_DYN_TRAIT, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    args: vec![fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            funcs.insert(
                JsName::new(name.clone()),
                Ok(b.finish()
                    .into_verified(&shared_interns.types)
                    .expect("virt verifies")),
            );
            items.insert(
                JsName::new(name.clone()),
                link_item(&name, ItemKind::Fn, Arc::clone(&shared_interns)),
            );
        }

        let live: BTreeSet<JsName> = items.keys().cloned().collect();
        let vtables = VtableIndex::new();
        let stats = run(&mut funcs, &mut items, &vtables, &live);
        assert_eq!(stats.applied, 20);
        assert_eq!(stats.items, expected_items);

        let expected_id = items
            .get("virt_000")
            .and_then(|it| it.jir.interns())
            .and_then(|ins| ins.str_id("concrete_method"))
            .expect("concrete_method interned into shared universe");
        for i in 0..10u64 {
            let name = format!("virt_{i:03}");
            let updated_interns = items.get(name.as_str()).unwrap().jir.interns().unwrap();
            assert_eq!(updated_interns.str_id("concrete_method"), Some(expected_id));
            let f = funcs.get(name.as_str()).unwrap().as_ref().unwrap();
            f.verify(&updated_interns.types)
                .expect("rewritten verifies");
            let has_direct = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } if *link_name == expected_id
                )
            });
            assert!(has_direct, "{name} should call concrete_method directly");
        }
    }

    fn make_cha_caller(item_id: u64) -> (Func, ValueId) {
        let mut b = FuncBuilder::new(
            item(item_id),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(REF_DYN_TRAIT, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        (b.finish(), fat)
    }

    #[test]
    fn from_cha_vtables_empty_is_open_and_preserves_local_devirt() {
        let world = WorldClosure::from_cha_vtables(BTreeMap::new());
        assert!(matches!(world, WorldClosure::Open));

        let mut base = dyn_interns();
        let g_str = base.intern_str("g");
        let shared = Arc::new(base);
        let (cha_caller, _) = make_cha_caller(200);

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::from("g"),
            Ok(identity().into_verified(&shared.types).expect("g verifies")),
        );
        funcs.insert(
            JsName::from("ind"),
            Ok(calls_through_pointer(g_str, true)
                .into_verified(&shared.types)
                .expect("ind verifies")),
        );
        funcs.insert(
            JsName::from("virt"),
            Ok(cha_caller
                .into_verified(&shared.types)
                .expect("virt verifies")),
        );
        funcs.insert(
            JsName::from("concrete_method"),
            Ok(concrete_method_func()
                .into_verified(&shared.types)
                .expect("concrete_method verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for name in ["g", "ind", "virt", "concrete_method"] {
            items.insert(
                JsName::from(name),
                link_item(name, ItemKind::Fn, Arc::clone(&shared)),
            );
        }
        items.insert(
            JsName::from("vt_i32"),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        let vtables = VtableIndex::new();
        let stats = run_with_world(&mut funcs, &mut items, &vtables, &world, None);
        assert_eq!(stats.applied, 1);
        assert_eq!(stats.items, BTreeSet::from([JsName::from("ind")]));
    }

    #[test]
    fn from_cha_vtables_and_run_with_world_scopes_to_target_callers() {
        let (cha_caller_a, fat_a) = make_cha_caller(201);
        let (cha_caller_b, _) = make_cha_caller(202);
        let base_interns = dyn_interns();

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::from("caller_a"),
            Ok(cha_caller_a
                .into_verified(&base_interns.types)
                .expect("caller_a verifies")),
        );
        funcs.insert(
            JsName::from("caller_b"),
            Ok(cha_caller_b
                .into_verified(&base_interns.types)
                .expect("caller_b verifies")),
        );
        funcs.insert(
            JsName::from("concrete_method"),
            Ok(concrete_method_func()
                .into_verified(&base_interns.types)
                .expect("concrete_method verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        items.insert(
            JsName::from("caller_a"),
            link_item("caller_a", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::from("caller_b"),
            link_item("caller_b", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::from("concrete_method"),
            link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
        );
        items.insert(
            JsName::from("vt_i32"),
            make_vtable_item("vt_i32", I32, item(20), "concrete_method"),
        );

        let world =
            WorldClosure::from_cha_vtables(BTreeMap::from([(TRAIT_DEF, JsName::from("vt_i32"))]));
        let vtables = VtableIndex::new();

        // Empty target set must be a strict no-op.
        let empty = BTreeSet::new();
        let empty_stats = run_with_world(&mut funcs, &mut items, &vtables, &world, Some(&empty));
        assert_eq!(empty_stats.applied, 0);
        assert!(empty_stats.items.is_empty());

        // Partition target set includes `caller_a` (and a non-function item name that is skipped)
        // while excluding `caller_b`.
        let targets = BTreeSet::from([JsName::from("caller_a"), JsName::from("vt_i32")]);
        let caller_b_before = funcs.get("caller_b").cloned();
        let stats = run_with_world(&mut funcs, &mut items, &vtables, &world, Some(&targets));
        assert_eq!(stats.applied, 1);
        assert_eq!(stats.items, BTreeSet::from([JsName::from("caller_a")]));

        let a_interns = items.get("caller_a").unwrap().jir.interns().unwrap();
        let a_func = funcs.get("caller_a").unwrap().as_ref().unwrap();
        a_func
            .verify(&a_interns.types)
            .expect("rewritten caller_a verifies");
        let ops = &a_func.blocks[FuncBuilder::ENTRY].plain_ops;
        assert_eq!(ops.len(), 2);
        let data_val = match &ops[0].kind {
            OpKind::Deref(ptr) => {
                assert_eq!(*ptr, fat_a);
                ops[0].result.expect("deref result")
            }
            other => panic!("expected Deref(fat) before CHA call, got {other:?}"),
        };
        assert!(matches!(
            &ops[1].kind,
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                ..
            } if a_interns.str(*link_name) == Some("concrete_method")
                && args.as_slice() == [data_val]
        ));

        // `caller_b` was outside `target_callers` and must remain untouched.
        assert_eq!(funcs.get("caller_b"), caller_b_before.as_ref());
    }

    #[test]
    fn run_with_world_fails_closed_on_undecoded_or_mismatched_cha_vtable() {
        const OTHER_TRAIT: DefinitionId = DefinitionId {
            crate_id: 7,
            local_hash: 101,
        };
        let (cha_caller, _) = make_cha_caller(203);
        let base_interns = dyn_interns();

        let make_state = |vtable_item: LinkItem| {
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            funcs.insert(
                JsName::from("caller"),
                Ok(cha_caller
                    .clone()
                    .into_verified(&base_interns.types)
                    .expect("caller verifies")),
            );
            funcs.insert(
                JsName::from("concrete_method"),
                Ok(concrete_method_func()
                    .into_verified(&base_interns.types)
                    .expect("concrete_method verifies")),
            );
            let mut items = BTreeMap::new();
            items.insert(
                JsName::from("caller"),
                link_item("caller", ItemKind::Fn, Arc::new(dyn_interns())),
            );
            items.insert(
                JsName::from("concrete_method"),
                link_item("concrete_method", ItemKind::Fn, Arc::new(dyn_interns())),
            );
            items.insert(JsName::from("vt_bad"), vtable_item);
            (funcs, items)
        };

        let world =
            WorldClosure::from_cha_vtables(BTreeMap::from([(TRAIT_DEF, JsName::from("vt_bad"))]));
        let targets = BTreeSet::from([JsName::from("caller")]);
        let vtables = VtableIndex::new();

        // 1. Undecoded vtable (summary-only, no body): fails closed.
        let (mut funcs_undecoded, mut items_undecoded) = make_state(link_item(
            "vt_bad",
            ItemKind::Vtable,
            Arc::new(dyn_interns()),
        ));
        let stats_undecoded = run_with_world(
            &mut funcs_undecoded,
            &mut items_undecoded,
            &vtables,
            &world,
            Some(&targets),
        );
        assert_eq!(stats_undecoded.applied, 0);

        // 2. Decoded vtable whose `trait_ref` does not match `TRAIT_DEF`: fails closed.
        let mut vt_interns = dyn_interns();
        let method_str = vt_interns.intern_str("concrete_method");
        let vt_interns = Arc::new(vt_interns);
        let mut mismatched = link_item("vt_bad", ItemKind::Vtable, Arc::clone(&vt_interns));
        let body = Body::Vtable(mires_object::jir::semantic::VtableBody {
            item: item(31),
            concrete: I32,
            trait_ref: Some(OTHER_TRAIT),
            drop_in_place: None,
            size: 4,
            align: std::num::NonZeroU64::new(4).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: item(20),
                link_name: method_str,
            })],
        });
        mismatched.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("vt_bad"),
                Some(body.item()),
            )
            .with_kind(ItemKind::Vtable),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            vt_interns,
        );
        let (mut funcs_mismatched, mut items_mismatched) = make_state(mismatched);
        let stats_mismatched = run_with_world(
            &mut funcs_mismatched,
            &mut items_mismatched,
            &vtables,
            &world,
            Some(&targets),
        );
        assert_eq!(stats_mismatched.applied, 0);
    }

    const BOOL_TY: TypeId = TypeId(6);
    const UNIT_TY: TypeId = TypeId(7);
    const REF_U32: TypeId = TypeId(8);
    const U64_TY: TypeId = TypeId(9);
    const REF_U64: TypeId = TypeId(11);
    const PTR_DYN_TRAIT: TypeId = TypeId(12);
    const MUT_PTR_DYN_TRAIT: TypeId = TypeId(13);
    const MUT_PTR_I32: TypeId = TypeId(14);
    const MUT_PTR_U32: TypeId = TypeId(15);
    const MUT_PTR_U64: TypeId = TypeId(16);

    fn pic_interns() -> Interns {
        let mut interns = dyn_interns();
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let base_js = JsFacts::plain;
        interns.intern_type(TypeDescriptor {
            id: BOOL_TY,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_js(BOOL_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: UNIT_TY,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: base_js(REF_U32),
        });
        interns.intern_type(TypeDescriptor {
            id: U64_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W64,
                }),
                ..base_js(U64_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U64,
            name: None,
            kind: TypeKind::Reference {
                pointee: U64_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: base_js(REF_U64),
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_DYN_TRAIT,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: base_js(PTR_DYN_TRAIT),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_PTR_DYN_TRAIT,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: DYN_TRAIT,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align4),
            js: base_js(MUT_PTR_DYN_TRAIT),
        });
        for (ptr_id, pt_id) in [
            (MUT_PTR_I32, I32),
            (MUT_PTR_U32, U32),
            (MUT_PTR_U64, U64_TY),
        ] {
            interns.intern_type(TypeDescriptor {
                id: ptr_id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: pt_id,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: base_js(ptr_id),
            });
        }
        interns
    }

    fn make_const_method(item_id: u64, recv_ty: TypeId, ret_val: i32) -> Func {
        let mut b = FuncBuilder::new(
            item(item_id),
            Signature {
                arguments: vec![recv_ty],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _self = b.param(recv_ty, O);
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: ret_val as u32 as u128,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        b.finish()
    }

    fn make_drop_glue_fn(item_id: u64, ptr_ty: TypeId) -> Func {
        let mut b = FuncBuilder::new(
            item(item_id),
            Signature {
                arguments: vec![ptr_ty],
                result: UNIT_TY,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = b.param(ptr_ty, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
    }

    fn make_vtable_item_full(
        name: &str,
        item_id: u64,
        concrete: TypeId,
        method: Option<(ItemId, &str)>,
        drop_glue: Option<(ItemId, &str)>,
    ) -> LinkItem {
        let mut vt_interns = pic_interns();
        let drop_in_place = drop_glue.map(|(drop_item, drop_name)| DirectItemRef {
            item: drop_item,
            link_name: vt_interns.intern_str(drop_name),
        });
        let methods = match method {
            Some((m_item, m_name)) => vec![VtableMethod::Method(DirectItemRef {
                item: m_item,
                link_name: vt_interns.intern_str(m_name),
            })],
            None => Vec::new(),
        };
        let vt_interns = Arc::new(vt_interns);
        let mut vt = link_item(name, ItemKind::Vtable, Arc::clone(&vt_interns));
        let body = Body::Vtable(mires_object::jir::semantic::VtableBody {
            item: item(item_id),
            concrete,
            trait_ref: Some(TRAIT_DEF),
            drop_in_place,
            size: 4,
            align: std::num::NonZeroU64::new(4).expect("non-zero"),
            methods,
        });
        vt.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(body.item()),
            )
            .with_kind(ItemKind::Vtable),
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            vt_interns,
        );
        vt
    }

    #[test]
    fn vtable_eq_interp_gvn_cse_and_dce_purity() {
        use crate::jir::repr::{BlockTarget, SwitchCase};

        let mut base = pic_interns();
        let vt_a = base.intern_str("vt_a");
        let vt_b = base.intern_str("vt_b");

        let mut b = FuncBuilder::new(
            item(300),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: BOOL_TY,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(REF_DYN_TRAIT, O);
        let scratch = b.cell(I32, true, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(scratch), O);
        let eq1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::VtableEq { fat, vtable: vt_a },
            BOOL_TY,
            O,
        );
        // Side-effectful store between identical `VtableEq` ops must NOT block GVN CSE.
        let one = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: scratch,
                v: one,
            },
            O,
        );
        let eq2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::VtableEq { fat, vtable: vt_a },
            BOOL_TY,
            O,
        );
        // Unused `VtableEq` must be deleted by DCE.
        let _dead = b.op(
            FuncBuilder::ENTRY,
            OpKind::VtableEq { fat, vtable: vt_b },
            BOOL_TY,
            O,
        );
        let t_blk = b.block();
        let f_blk = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: eq1,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::bare(1, t_blk)],
                default: BlockTarget::bare(f_blk),
            },
        );
        b.terminate(t_blk, RTerm::Return(Some(eq2)));
        b.terminate(f_blk, RTerm::Return(Some(eq1)));
        let mut func = b.finish();
        func.verify(&base.types).expect("initial func verifies");

        let eval_vtable = |f: &Func, vt: StrId| -> mires_interp::Value {
            let mut heap = mires_interp::Heap::new();
            let loc = heap.alloc(mires_interp::Value::from_int(
                7,
                mires_interp::IntWidth::W32,
                true,
            ));
            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let mut interp =
                mires_interp::ReprInterpreter::new(f, &base.types, &base, &hooks, &mut heap);
            interp
                .run(vec![mires_interp::Value::Dyn {
                    data: mires_interp::Location::root(loc),
                    vtable: vt,
                }])
                .expect("interp succeeds")
        };

        assert_eq!(eval_vtable(&func, vt_a), mires_interp::Value::Bool(true));
        assert_eq!(eval_vtable(&func, vt_b), mires_interp::Value::Bool(false));

        let gvn_changed = crate::opt::gvn::run(&mut func, &base.types, None);
        assert!(
            gvn_changed,
            "GVN must CSE identical VtableEq across a store"
        );
        let dce_changed = crate::opt::dce::run(&mut func, &base.types);
        assert!(dce_changed, "DCE must remove dead VtableEq");
        func.verify(&base.types)
            .expect("optimized VtableEq func verifies");

        let vtable_eq_count = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| matches!(op.kind, OpKind::VtableEq { .. }))
            .count();
        assert_eq!(
            vtable_eq_count, 1,
            "GVN + DCE must leave exactly 1 live VtableEq op"
        );
        assert_eq!(eval_vtable(&func, vt_a), mires_interp::Value::Bool(true));
        assert_eq!(eval_vtable(&func, vt_b), mires_interp::Value::Bool(false));
    }

    type PreAbiTestFuncs =
        BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>>;

    fn make_ssa_pic_test_world(
        include_c: bool,
        use_invoke: bool,
    ) -> (
        PreAbiTestFuncs,
        BTreeMap<JsName, LinkItem>,
        BTreeSet<JsName>,
    ) {
        use crate::jir::repr::{BlockTarget, CallLikeThrowingOpKind};

        let shared = Arc::new(pic_interns());
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        let caller = if use_invoke {
            let mut b = FuncBuilder::new(
                item(310),
                Signature {
                    arguments: vec![REF_DYN_TRAIT],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let fat = b.param(REF_DYN_TRAIT, O);
            let normal = b.block();
            let unwind = b.block();
            let res = b.invoke_op(
                FuncBuilder::ENTRY,
                CallLikeThrowingOpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    args: vec![fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
                BlockTarget::bare(normal),
                BlockTarget::bare(unwind),
            );
            b.terminate(normal, RTerm::Return(Some(res)));
            b.terminate(unwind, RTerm::Throw(None));
            b.finish()
        } else {
            make_cha_caller(310).0
        };

        funcs.insert(
            JsName::from("caller"),
            Ok(caller
                .into_verified(&shared.types)
                .expect("caller verifies")),
        );
        funcs.insert(
            JsName::from("fn_ac"),
            Ok(make_const_method(311, REF_I32, 11)
                .into_verified(&shared.types)
                .expect("fn_ac verifies")),
        );
        funcs.insert(
            JsName::from("fn_b"),
            Ok(make_const_method(312, REF_U32, 22)
                .into_verified(&shared.types)
                .expect("fn_b verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for name in ["caller", "fn_ac", "fn_b"] {
            items.insert(
                JsName::from(name),
                link_item(name, ItemKind::Fn, Arc::clone(&shared)),
            );
        }
        items.insert(
            JsName::from("vt_a"),
            make_vtable_item_full("vt_a", 320, I32, Some((item(311), "fn_ac")), None),
        );
        items.insert(
            JsName::from("vt_b"),
            make_vtable_item_full("vt_b", 321, U32, Some((item(312), "fn_b")), None),
        );
        if include_c {
            // `vt_c` shares `fn_ac` (with concrete `I32` receiver) to test target grouping.
            items.insert(
                JsName::from("vt_c"),
                make_vtable_item_full("vt_c", 322, I32, Some((item(311), "fn_ac")), None),
            );
        }
        let live: BTreeSet<JsName> = items.keys().cloned().collect();
        (funcs, items, live)
    }

    fn verify_exhaustive_grouped_ssa_pic() {
        let (mut funcs, mut items, live) = make_ssa_pic_test_world(true, false);
        let stats = run_with_config(
            &mut funcs,
            &mut items,
            &VtableIndex::new(),
            &live,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(stats.applied, 1);
        assert_eq!(stats.witnesses_recorded, 3);
        assert_eq!(stats.witnesses_failed, 0);

        let caller_ins = items.get("caller").unwrap().jir.interns().unwrap();
        let caller_fn = funcs.get("caller").unwrap().as_ref().unwrap();
        caller_fn
            .verify(&caller_ins.types)
            .expect("exhaustive PIC verifies");
        let vtable_eqs: Vec<&str> = caller_fn
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter_map(|op| match op.kind {
                OpKind::VtableEq { vtable, .. } => caller_ins.str(vtable),
                _ => None,
            })
            .collect();
        assert_eq!(
            vtable_eqs,
            vec!["vt_b"],
            "largest grouped arm [vt_a, vt_c] must be default, testing only vt_b"
        );
        assert!(
            !caller_fn.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { .. },
                        ..
                    }
                )
            }),
            "exhaustive SSA PIC must eliminate the virtual fallback"
        );

        // Evaluate the exhaustive SSA PIC directly in `mires-interp` across all 3 vtables!
        let fn_ac_id = caller_ins.str_id("fn_ac").expect("fn_ac interned");
        let fn_b_id = caller_ins.str_id("fn_b").expect("fn_b interned");
        let fn_ac_ref = funcs.get("fn_ac").unwrap().as_ref().unwrap().as_func();
        let fn_b_ref = funcs.get("fn_b").unwrap().as_ref().unwrap().as_func();
        let callees = BTreeMap::from([(fn_ac_id, fn_ac_ref), (fn_b_id, fn_b_ref)]);
        let mut eval_ins = caller_ins.clone();
        let vt_a_id = eval_ins.intern_str("vt_a");
        let vt_b_id = eval_ins.intern_str("vt_b");
        let vt_c_id = eval_ins.intern_str("vt_c");
        for (vt_sym, expected) in [(vt_a_id, 11u128), (vt_b_id, 22u128), (vt_c_id, 11u128)] {
            let mut heap = mires_interp::Heap::new();
            let loc = heap.alloc(mires_interp::Value::from_int(
                0,
                mires_interp::IntWidth::W32,
                true,
            ));
            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let mut interp = mires_interp::ReprInterpreter::new(
                caller_fn.as_func(),
                &eval_ins.types,
                &eval_ins,
                &hooks,
                &mut heap,
            )
            .with_callees(&callees);
            let got = interp
                .run(vec![mires_interp::Value::Dyn {
                    data: mires_interp::Location::root(loc),
                    vtable: vt_sym,
                }])
                .expect("PIC interp succeeds");
            assert_eq!(
                got,
                mires_interp::Value::from_int(expected, mires_interp::IntWidth::W32, true)
            );
        }
    }

    #[test]
    fn ssa_pic_multi_target_grouped_exhaustive_and_guarded_with_invoke_and_witness_fault() {
        // 1. Closed-world exhaustive 3-vtable PIC: `[vt_a, vt_c] -> fn_ac` becomes the
        //    unconditional default arm, emitting only 1 `VtableEq(vt_b)` and ZERO virtual calls!
        verify_exhaustive_grouped_ssa_pic();

        // 2. Open-world guarded 3-vtable PIC (`complete == false`): tests all 3 vtables and
        //    retains the original `RCallee::Virtual` fallback in `default`.
        let (mut funcs_open, mut items_open, _) = make_ssa_pic_test_world(true, false);
        let open_world = WorldClosure::from_cha_targets(BTreeMap::from([(
            TRAIT_DEF,
            ChaTargets::Small {
                vtables: vec![
                    JsName::from("vt_a"),
                    JsName::from("vt_b"),
                    JsName::from("vt_c"),
                ],
                complete: false,
            },
        )]));
        let open_stats = run_with_world_and_config(
            &mut funcs_open,
            &mut items_open,
            &VtableIndex::new(),
            &open_world,
            None,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(open_stats.applied, 1);
        assert_eq!(open_stats.witnesses_recorded, 3);
        assert_eq!(open_stats.witnesses_failed, 0);
        let open_ins = items_open.get("caller").unwrap().jir.interns().unwrap();
        let open_fn = funcs_open.get("caller").unwrap().as_ref().unwrap();
        open_fn
            .verify(&open_ins.types)
            .expect("guarded PIC verifies");
        let open_eq_count = open_fn
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| matches!(op.kind, OpKind::VtableEq { .. }))
            .count();
        assert_eq!(open_eq_count, 3, "open-world PIC must guard all 3 vtables");
        assert!(
            open_fn.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { .. },
                        ..
                    }
                )
            }),
            "open-world PIC must keep RCallee::Virtual fallback"
        );

        // 3. `RTerm::Invoke` virtual call with unwind edge + 2 vtables.
        let (mut funcs_inv, mut items_inv, live_inv) = make_ssa_pic_test_world(false, true);
        let inv_stats = run_with_config(
            &mut funcs_inv,
            &mut items_inv,
            &VtableIndex::new(),
            &live_inv,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(inv_stats.applied, 1);
        assert_eq!(inv_stats.witnesses_recorded, 2);
        assert_eq!(inv_stats.witnesses_failed, 0);
        let inv_ins = items_inv.get("caller").unwrap().jir.interns().unwrap();
        let inv_fn = funcs_inv.get("caller").unwrap().as_ref().unwrap();
        inv_fn.verify(&inv_ins.types).expect("Invoke PIC verifies");
        let direct_invokes = inv_fn
            .blocks
            .iter()
            .filter(|b| {
                matches!(
                    &b.term,
                    RTerm::Invoke { op, .. }
                        if matches!(
                            op.kind,
                            OpKind::Call {
                                callee: RCallee::Direct { .. },
                                ..
                            }
                        )
                )
            })
            .count();
        assert_eq!(
            direct_invokes, 2,
            "exhaustive 2-target Invoke PIC must emit 2 direct Invoke arms with unwind edges"
        );

        // 4. Witness fault injection rolls back cleanly with `witnesses_failed == 1`.
        let (mut funcs_fault, mut items_fault, live_fault) = make_ssa_pic_test_world(false, false);
        let caller_before = funcs_fault.get("caller").cloned();
        let _guard = crate::opt::witness::ScopedWitnessFault::new("all");
        let fault_stats = run_with_config(
            &mut funcs_fault,
            &mut items_fault,
            &VtableIndex::new(),
            &live_fault,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(fault_stats.applied, 0);
        assert_eq!(fault_stats.witnesses_failed, 1);
        assert_eq!(funcs_fault.get("caller"), caller_before.as_ref());
    }

    #[test]
    fn ssa_pic_any_type_id_inlines_and_constant_folds_to_zero_calls() {
        use std::borrow::Cow;

        let shared = Arc::new(pic_interns());
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::from("get_type_id"),
            Ok(make_cha_caller(330)
                .0
                .into_verified(&shared.types)
                .expect("caller verifies")),
        );
        funcs.insert(
            JsName::from("type_id_i32"),
            Ok(make_const_method(331, REF_I32, 0x1111)
                .into_verified(&shared.types)
                .expect("type_id_i32 verifies")),
        );
        funcs.insert(
            JsName::from("type_id_u32"),
            Ok(make_const_method(332, REF_U32, 0x2222)
                .into_verified(&shared.types)
                .expect("type_id_u32 verifies")),
        );

        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for name in ["get_type_id", "type_id_i32", "type_id_u32"] {
            items.insert(
                JsName::from(name),
                link_item(name, ItemKind::Fn, Arc::clone(&shared)),
            );
        }
        items.insert(
            JsName::from("vt_i32"),
            make_vtable_item_full("vt_i32", 333, I32, Some((item(331), "type_id_i32")), None),
        );
        items.insert(
            JsName::from("vt_u32"),
            make_vtable_item_full("vt_u32", 334, U32, Some((item(332), "type_id_u32")), None),
        );
        let live: BTreeSet<JsName> = items.keys().cloned().collect();

        // Step 1: Exhaustive SSA PIC turns `Any::type_id(&dyn Any)` into `VtableEq` + direct calls.
        let devirt_stats = run_with_config(
            &mut funcs,
            &mut items,
            &VtableIndex::new(),
            &live,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(devirt_stats.applied, 1);

        // Step 2: `opt::inline` inlines BOTH tiny `type_id_*` arms through `dyn_receiver_bridge_compatible`.
        let caller_ins = items
            .get("get_type_id")
            .unwrap()
            .jir
            .interns()
            .unwrap()
            .clone();
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|k| (k.clone(), &caller_ins)).collect();
        let graph = crate::analysis::callgraph::build(&funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, crate::opt::inline::Metadata<'_>> = funcs
            .keys()
            .map(|k| {
                (
                    k.clone(),
                    crate::opt::inline::Metadata {
                        universe: &caller_ins,
                        interns: Cow::Borrowed(&caller_ins),
                        origins: None,
                        header: None,
                        summary: None,
                    },
                )
            })
            .collect();
        let mut item_idx = crate::lower::js::host::ItemIndex::new();
        let mut sizes = BTreeMap::new();
        let est = |f: &Func| -> u64 {
            let ops: u64 = f.blocks.iter().map(|b| b.all_ops().count() as u64).sum();
            let calls: u64 = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                .count() as u64;
            ops + 50 * calls + 10
        };
        for (name, res) in &funcs {
            if let Ok(f) = res {
                sizes.insert(name.clone(), est(f.as_func()));
                item_idx.insert(
                    f.item,
                    crate::lower::js::host::ItemEntry {
                        name: name.as_str().to_owned(),
                        params: Some(f.sig.abi.parameters as usize),
                        result: Some(f.sig.result),
                        arguments: f.sig.arguments.clone(),
                        caller_location: f.sig.abi.caller_location,
                        caller_location_def: None,
                        is_core: false,
                        is_zst_closure_receiver: false,
                        standard: None,
                    },
                );
            }
        }
        let measure = |_: &JsName,
                       f: &VerifiedFunc<crate::jir::repr::PreAbi>,
                       md: &crate::opt::inline::Metadata<'_>| {
            let refs: BTreeSet<JsName> = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter_map(|op| match op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => md.interns.str(link_name).map(JsName::from),
                    _ => None,
                })
                .collect();
            Some((est(f.as_func()), refs))
        };
        let inline_stats = crate::opt::inline::run_with_config(
            &mut funcs,
            &mut metadata,
            crate::opt::inline::InlineConfig {
                graph: &graph,
                items: &item_idx,
                measure: &measure,
                sole_referrer: &|_, _| true,
                zombie_free: &|_| true,
                program_bytes: 1000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
        );
        assert_eq!(
            inline_stats.applied, 2,
            "both PIC arms (`type_id_i32` and `type_id_u32`) must inline into the caller"
        );

        // Step 3: DCE removes the dead receiver `Deref` + `CastKind::Subtype`, leaving ZERO calls!
        let mut folded = funcs.remove("get_type_id").unwrap().unwrap().into_inner();
        crate::opt::dce::run(&mut folded, &caller_ins.types);
        folded
            .verify(&caller_ins.types)
            .expect("folded PIC + inline + DCE verifies");
        assert!(
            !folded
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .any(|op| matches!(op.kind, OpKind::Call { .. })),
            "inlined Any::type_id SSA PIC must leave ZERO calls"
        );

        // Evaluate folded function in `mires-interp` with NO callees at all!
        let mut eval_ins = caller_ins.clone();
        let vt_i32_id = eval_ins.intern_str("vt_i32");
        let vt_u32_id = eval_ins.intern_str("vt_u32");
        for (vt_sym, expected) in [(vt_i32_id, 0x1111u128), (vt_u32_id, 0x2222u128)] {
            let mut heap = mires_interp::Heap::new();
            let loc = heap.alloc(mires_interp::Value::from_int(
                0,
                mires_interp::IntWidth::W32,
                true,
            ));
            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let mut interp = mires_interp::ReprInterpreter::new(
                &folded,
                &eval_ins.types,
                &eval_ins,
                &hooks,
                &mut heap,
            );
            let got = interp
                .run(vec![mires_interp::Value::Dyn {
                    data: mires_interp::Location::root(loc),
                    vtable: vt_sym,
                }])
                .expect("folded interp succeeds without any calls");
            assert_eq!(
                got,
                mires_interp::Value::from_int(expected, mires_interp::IntWidth::W32, true)
            );
        }
    }

    fn make_dyn_drop_caller(item_id: u64, use_invoke: bool) -> Func {
        use crate::jir::repr::{BlockTarget, ThrowingOpKind};

        let mut b = FuncBuilder::new(
            item(item_id),
            Signature {
                arguments: vec![MUT_PTR_DYN_TRAIT],
                result: UNIT_TY,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(MUT_PTR_DYN_TRAIT, O);
        if use_invoke {
            let normal = b.block();
            let unwind = b.block();
            b.invoke_effect(
                FuncBuilder::ENTRY,
                ThrowingOpKind::Drop {
                    root: Root::Value(fat),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Dynamic,
                },
                O,
                BlockTarget::bare(normal),
                BlockTarget::bare(unwind),
            );
            b.terminate(normal, RTerm::Return(None));
            b.terminate(unwind, RTerm::Throw(None));
        } else {
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(fat),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Dynamic,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        }
        b.finish()
    }

    fn verify_closed_world_all_noop_dyn_drops() {
        let shared = Arc::new(pic_interns());
        let mut funcs_noop: BTreeMap<
            JsName,
            Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
        > = BTreeMap::new();
        funcs_noop.insert(
            JsName::from("drop_plain"),
            Ok(make_dyn_drop_caller(340, false)
                .into_verified(&shared.types)
                .expect("drop_plain verifies")),
        );
        funcs_noop.insert(
            JsName::from("drop_invoke"),
            Ok(make_dyn_drop_caller(341, true)
                .into_verified(&shared.types)
                .expect("drop_invoke verifies")),
        );
        let mut items_noop = BTreeMap::new();
        for name in ["drop_plain", "drop_invoke"] {
            items_noop.insert(
                JsName::from(name),
                link_item(name, ItemKind::Fn, Arc::clone(&shared)),
            );
        }
        items_noop.insert(
            JsName::from("vt_a"),
            make_vtable_item_full("vt_a", 342, I32, None, None),
        );
        items_noop.insert(
            JsName::from("vt_b"),
            make_vtable_item_full("vt_b", 343, U32, None, None),
        );
        let live_noop: BTreeSet<JsName> = items_noop.keys().cloned().collect();

        // Check `WorldClosure::noop_dyn_drop_traits` + `prune_drops` integration first:
        // - `drop_plain` (ordinary caller): `DropGlue::Dynamic` site rewritten to `DropGlue::None`.
        // - `drop_glue_dyn` (`BodySemantic::DropGlue`): entire glue cleared to empty `Return(None)`.
        let mut items_for_prune = items_noop.clone();
        let mut funcs_for_prune = funcs_noop.clone();
        let dg_func = make_dyn_drop_caller(344, false);
        let dg_body = Body::Function(mires_object::jir::semantic::FnBody {
            item: item(344),
            semantic: mires_object::jir::semantic::BodySemantic::DropGlue {
                ty: DYN_TRAIT,
                loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
            },
            signature: dg_func.sig.clone(),
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
        });
        let mut dg_item = link_item("drop_glue_dyn", ItemKind::Fn, Arc::clone(&shared));
        dg_item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("drop_glue_dyn"),
                Some(item(344)),
            )
            .with_kind(ItemKind::Fn),
            dg_body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        items_for_prune.insert(JsName::from("drop_glue_dyn"), dg_item);
        funcs_for_prune.insert(
            JsName::from("drop_glue_dyn"),
            Ok(dg_func
                .into_verified(&shared.types)
                .expect("drop_glue_dyn verifies")),
        );
        let live_for_prune: BTreeSet<JsName> = items_for_prune.keys().cloned().collect();
        let world_noop = WorldClosure::analyze(&items_for_prune, &funcs_for_prune, &live_for_prune);
        let noop_traits = world_noop.noop_dyn_drop_traits(&items_for_prune);
        assert_eq!(noop_traits, BTreeSet::from([TRAIT_DEF]));
        let pruned = crate::opt::prune_drops::run_with_extra_noops_rcfree_and_dyn_noops(
            &items_for_prune,
            &mut funcs_for_prune,
            &crate::analysis::heap::HeapPlan::default(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            &noop_traits,
        );
        assert!(
            pruned.contains(&JsName::from("drop_glue_dyn")),
            "prune_drops must clear dynamic DropGlue whose trait is closed-world no-op"
        );
        assert!(
            funcs_for_prune
                .get("drop_glue_dyn")
                .unwrap()
                .as_ref()
                .unwrap()
                .blocks[FuncBuilder::ENTRY]
                .plain_ops
                .is_empty(),
            "cleared DropGlue body must be an empty return"
        );
        assert!(
            matches!(
                funcs_for_prune
                    .get("drop_plain")
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .blocks[FuncBuilder::ENTRY]
                    .plain_ops[0]
                    .kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ),
            "ordinary caller drop site must also rewrite DropGlue::Dynamic -> DropGlue::None"
        );

        // Now run `devirtualize` on `funcs_noop` directly: plain -> DropGlue::None, Invoke -> Goto(normal).
        let noop_stats = run_with_config(
            &mut funcs_noop,
            &mut items_noop,
            &VtableIndex::new(),
            &live_noop,
            DevirtConfig { ssa_pic: false },
        );
        assert_eq!(noop_stats.applied, 2);
        assert_eq!(noop_stats.witnesses_recorded, 4);
        assert_eq!(noop_stats.witnesses_failed, 0);
        assert!(matches!(
            funcs_noop
                .get("drop_plain")
                .unwrap()
                .as_ref()
                .unwrap()
                .blocks[FuncBuilder::ENTRY]
                .plain_ops[0]
                .kind,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
        ));
        assert!(matches!(
            funcs_noop
                .get("drop_invoke")
                .unwrap()
                .as_ref()
                .unwrap()
                .blocks[FuncBuilder::ENTRY]
                .term,
            RTerm::Goto(_)
        ));
    }

    #[test]
    fn dynamic_drop_ssa_pic_mixed_noop_and_closed_world_all_noop_with_prune_drops() {
        // 1. All-`None` closed world: eliminates both plain and Invoke `DropGlue::Dynamic` AND
        //    integrates cleanly with `prune_drops::run_with_extra_noops_rcfree_and_dyn_noops`!
        verify_closed_world_all_noop_dyn_drops();

        // 2. Mixed `Some(drop_b)` and `None` (`vt_a`, `vt_c`): exhaustive puts `[vt_a, vt_c]`
        //    (no-op) as default jumping straight to `merge`, emitting only 1 `VtableEq(vt_b)`
        //    calling `drop_b(fat.$p)` for both plain and Invoke drops!
        let make_mixed = || {
            let shared = Arc::new(pic_interns());
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            funcs.insert(
                JsName::from("drop_plain"),
                Ok(make_dyn_drop_caller(350, false)
                    .into_verified(&shared.types)
                    .expect("drop_plain verifies")),
            );
            funcs.insert(
                JsName::from("drop_invoke"),
                Ok(make_dyn_drop_caller(351, true)
                    .into_verified(&shared.types)
                    .expect("drop_invoke verifies")),
            );
            funcs.insert(
                JsName::from("drop_b"),
                Ok(make_drop_glue_fn(352, MUT_PTR_U32)
                    .into_verified(&shared.types)
                    .expect("drop_b verifies")),
            );
            let mut items = BTreeMap::new();
            for name in ["drop_plain", "drop_invoke", "drop_b"] {
                items.insert(
                    JsName::from(name),
                    link_item(name, ItemKind::Fn, Arc::clone(&shared)),
                );
            }
            items.insert(
                JsName::from("vt_a"),
                make_vtable_item_full("vt_a", 353, I32, None, None),
            );
            items.insert(
                JsName::from("vt_b"),
                make_vtable_item_full("vt_b", 354, U32, None, Some((item(352), "drop_b"))),
            );
            items.insert(
                JsName::from("vt_c"),
                make_vtable_item_full("vt_c", 355, U64_TY, None, None),
            );
            let live: BTreeSet<JsName> = items.keys().cloned().collect();
            (funcs, items, live)
        };

        let (mut funcs_ex, mut items_ex, live_ex) = make_mixed();
        let ex_stats = run_with_config(
            &mut funcs_ex,
            &mut items_ex,
            &VtableIndex::new(),
            &live_ex,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(ex_stats.applied, 2);
        assert_eq!(ex_stats.witnesses_recorded, 6);
        assert_eq!(ex_stats.witnesses_failed, 0);
        for caller_name in ["drop_plain", "drop_invoke"] {
            let ins = items_ex.get(caller_name).unwrap().jir.interns().unwrap();
            let f = funcs_ex.get(caller_name).unwrap().as_ref().unwrap();
            f.verify(&ins.types).expect("exhaustive drop PIC verifies");
            let eqs: Vec<&str> = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter_map(|op| match op.kind {
                    OpKind::VtableEq { vtable, .. } => ins.str(vtable),
                    _ => None,
                })
                .collect();
            assert_eq!(
                eqs,
                vec!["vt_b"],
                "{caller_name}: no-op [vt_a, vt_c] default must only test vt_b"
            );
            assert!(
                !f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::Dynamic,
                        ..
                    }
                )),
                "{caller_name}: exhaustive drop PIC must leave zero DropGlue::Dynamic"
            );
        }

        // 3. Open-world guarded mixed drop PIC: tests all 3 vtables (no-op arms jump straight to
        //    `merge`, `vt_b` calls `drop_b`, `default` keeps `DropGlue::Dynamic`).
        let (mut funcs_open, mut items_open, _) = make_mixed();
        let open_world = WorldClosure::from_cha_targets(BTreeMap::from([(
            TRAIT_DEF,
            ChaTargets::Small {
                vtables: vec![
                    JsName::from("vt_a"),
                    JsName::from("vt_b"),
                    JsName::from("vt_c"),
                ],
                complete: false,
            },
        )]));
        let open_stats = run_with_world_and_config(
            &mut funcs_open,
            &mut items_open,
            &VtableIndex::new(),
            &open_world,
            None,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(open_stats.applied, 2);
        assert_eq!(open_stats.witnesses_failed, 0);
        for caller_name in ["drop_plain", "drop_invoke"] {
            let ins = items_open.get(caller_name).unwrap().jir.interns().unwrap();
            let f = funcs_open.get(caller_name).unwrap().as_ref().unwrap();
            f.verify(&ins.types).expect("open-world drop PIC verifies");
            let eq_count = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter(|op| matches!(op.kind, OpKind::VtableEq { .. }))
                .count();
            assert_eq!(
                eq_count, 3,
                "{caller_name}: guarded PIC tests all 3 vtables"
            );
            assert!(
                f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::Dynamic,
                        ..
                    }
                )),
                "{caller_name}: open-world drop PIC keeps DropGlue::Dynamic fallback"
            );
        }
    }

    struct ChaAdversarialFixture {
        shared: Arc<Interns>,
        copy_intr: StrId,
        host_sec: StrId,
    }

    const ADV_OTHER_TRAIT: DefinitionId = DefinitionId {
        crate_id: 7,
        local_hash: 202,
    };
    const ADV_DYN_OTHER: TypeId = TypeId(40);
    const ADV_PTR_DYN_OTHER: TypeId = TypeId(41);
    const ADV_PAIR_USIZE: TypeId = TypeId(42);
    const ADV_SUBSCRIBER_STRUCT: TypeId = TypeId(43);
    const ADV_ARC_INNER_DYN: TypeId = TypeId(44);
    const ADV_PTR_ARC_INNER_DYN: TypeId = TypeId(45);
    const ADV_REF_DYN_OTHER: TypeId = TypeId(46);

    impl ChaAdversarialFixture {
        fn new() -> Self {
            use crate::jir::types::{FieldDescriptor, FieldKey, TransparentField};

            let mut base = pic_interns();
            let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
            let base_js = JsFacts::plain;
            let s_sub = base.intern_str("AnySubscriber");
            let s_arc_inner = base.intern_str("ArcInner");
            let f0 = base.intern_str("_0");
            let f1 = base.intern_str("_1");
            let copy_intr = base.intern_str("copy_nonoverlapping");
            let host_sec = base.intern_str("mires.host.test");

            base.intern_type(TypeDescriptor {
                id: ADV_DYN_OTHER,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(ADV_OTHER_TRAIT),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::default(),
                js: base_js(ADV_DYN_OTHER),
            });
            base.intern_type(TypeDescriptor {
                id: ADV_PTR_DYN_OTHER,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: ADV_DYN_OTHER,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: base_js(ADV_PTR_DYN_OTHER),
            });
            base.intern_type(TypeDescriptor {
                id: ADV_REF_DYN_OTHER,
                name: None,
                kind: TypeKind::Reference {
                    pointee: ADV_DYN_OTHER,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: base_js(ADV_REF_DYN_OTHER),
            });
            base.intern_type(TypeDescriptor {
                id: ADV_PAIR_USIZE,
                name: None,
                kind: TypeKind::Tuple(vec![U32, U32]),
                layout: LayoutFacts::sized(8, align4),
                js: base_js(ADV_PAIR_USIZE),
            });
            base.intern_type(TypeDescriptor {
                id: ADV_SUBSCRIBER_STRUCT,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 500,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_sub,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: U32,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(f1),
                                ty: REF_DYN_TRAIT,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(12, align4),
                js: base_js(ADV_SUBSCRIBER_STRUCT),
            });
            base.intern_type(TypeDescriptor {
                id: ADV_ARC_INNER_DYN,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 501,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_arc_inner,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: U32,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(f1),
                                ty: DYN_TRAIT,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::unknown(false),
                js: JsFacts {
                    shape: JsShape::UnsizedTail(TransparentField {
                        field: FieldIdx(1),
                        ty: DYN_TRAIT,
                    }),
                    ..base_js(ADV_ARC_INNER_DYN)
                },
            });
            base.intern_type(TypeDescriptor {
                id: ADV_PTR_ARC_INNER_DYN,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: ADV_ARC_INNER_DYN,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: base_js(ADV_PTR_ARC_INNER_DYN),
            });

            Self {
                shared: Arc::new(base),
                copy_intr,
                host_sec,
            }
        }

        fn analyze_with(&self, extra_fn: Option<Func>) -> WorldClosure {
            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();

            // Benign helper exercising Aggregate(AnySubscriber(u32, &dyn Trait)),
            // same-principal PtrToPtr (`*const ArcInner<dyn T> -> *const dyn T` and
            // `*const dyn T -> *mut dyn T`), and non-forging `copy_nonoverlapping`.
            let mut benign = FuncBuilder::new(
                item(360),
                Signature {
                    arguments: vec![U32, REF_DYN_TRAIT, ADV_PTR_ARC_INNER_DYN],
                    result: ADV_SUBSCRIBER_STRUCT,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let id_val = benign.param(U32, O);
            let fat_ref = benign.param(REF_DYN_TRAIT, O);
            let arc_ptr = benign.param(ADV_PTR_ARC_INNER_DYN, O);
            let dyn_const_ptr = benign.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: arc_ptr,
                    from: ADV_PTR_ARC_INNER_DYN,
                    to: PTR_DYN_TRAIT,
                },
                PTR_DYN_TRAIT,
                O,
            );
            let _dyn_mut_ptr = benign.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: dyn_const_ptr,
                    from: PTR_DYN_TRAIT,
                    to: MUT_PTR_DYN_TRAIT,
                },
                MUT_PTR_DYN_TRAIT,
                O,
            );
            benign.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: self.copy_intr,
                    types: vec![U32],
                    args: vec![id_val],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                O,
            );
            let agg = benign.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: ADV_SUBSCRIBER_STRUCT,
                    variant: 0,
                    active_field: None,
                    fields: vec![id_val, fat_ref],
                },
                ADV_SUBSCRIBER_STRUCT,
                O,
            );
            benign.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg)));

            funcs.insert(
                JsName::from("benign"),
                Ok(benign
                    .finish()
                    .into_verified(&self.shared.types)
                    .expect("benign verifies")),
            );
            items.insert(
                JsName::from("benign"),
                link_item("benign", ItemKind::Fn, Arc::clone(&self.shared)),
            );
            // Unrelated JS ESM `ItemKind::Import` must NOT disqualify closed-world CHA!
            let mut import_item = link_item(
                "js_import_binding",
                ItemKind::Import,
                Arc::clone(&self.shared),
            );
            import_item.synthesized = Some(mires_object::item::SynthesizedItem::ExternImport {
                exported_name: "foo".to_owned(),
                module: "js_sys".to_owned(),
            });
            import_item.jir = crate::item::LinkJir::Synthesized;
            items.insert(JsName::from("js_import_binding"), import_item);
            items.insert(
                JsName::from("vt_i32"),
                make_vtable_item_full(
                    "vt_i32",
                    361,
                    I32,
                    Some((item(20), "concrete_method")),
                    None,
                ),
            );
            if let Some(f) = extra_fn {
                funcs.insert(
                    JsName::from("adversary"),
                    Ok(f.into_verified(&self.shared.types)
                        .expect("adversary verifies")),
                );
                items.insert(
                    JsName::from("adversary"),
                    link_item("adversary", ItemKind::Fn, Arc::clone(&self.shared)),
                );
            }
            let live: BTreeSet<JsName> = items.keys().cloned().collect();
            WorldClosure::analyze(&items, &funcs, &live)
        }

        fn assert_fails_closed(&self, label: &str, adv: Func) {
            let world = self.analyze_with(Some(adv));
            let is_complete = match &world {
                WorldClosure::Open => false,
                WorldClosure::Analyzed(cha) => cha
                    .targets
                    .get(&TRAIT_DEF)
                    .is_some_and(|t| matches!(t, ChaTargets::Small { complete: true, .. })),
            };
            assert!(
                !is_complete,
                "adversarial `{label}` MUST fail closed (complete == false), got {world:?}"
            );
        }
    }

    #[test]
    fn closed_world_cha_preserves_through_aggregate_ptr_casts_import_and_fails_closed_adversarially(
    ) {
        use mires_object::jir::semantic::HostPayload;

        let fx = ChaAdversarialFixture::new();

        // 1. Clean baseline with Aggregate + same-principal PtrToPtr + copy_nonoverlapping + Import
        //    MUST preserve closed-world `complete == true`!
        let clean = fx.analyze_with(None);
        let WorldClosure::Analyzed(clean_cha) = &clean else {
            panic!("expected Analyzed WorldClosure, got {clean:?}");
        };
        assert_eq!(
            clean_cha.targets.get(&TRAIT_DEF),
            Some(&ChaTargets::Small {
                vtables: vec![JsName::from("vt_i32")],
                complete: true,
            }),
            "Aggregate, same-principal PtrToPtr, copy_nonoverlapping, and ItemKind::Import must preserve closed-world CHA"
        );

        let make_cast_adv = |id: u64, kind: CastKind, from: TypeId, to: TypeId| {
            let mut b = FuncBuilder::new(
                item(id),
                Signature {
                    arguments: vec![from],
                    result: to,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let src = b.param(from, O);
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind,
                    v: src,
                    from,
                    to,
                },
                to,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        // 2a. Adversarial `CastKind::DynUpcast` targeting `&dyn Trait`.
        fx.assert_fails_closed(
            "CastKind::DynUpcast",
            make_cast_adv(
                370,
                CastKind::DynUpcast { slot: Some(3) },
                ADV_REF_DYN_OTHER,
                REF_DYN_TRAIT,
            ),
        );
        // 2b. Adversarial mismatched `Transmute` from `(u32, u32)` to `*const dyn Trait`.
        fx.assert_fails_closed(
            "Transmute((u32, u32) -> *const dyn Trait)",
            make_cast_adv(371, CastKind::Transmute, ADV_PAIR_USIZE, PTR_DYN_TRAIT),
        );
        // 2c. Adversarial mismatched `Transmute` from `*const dyn OtherTrait` to `*const dyn Trait`.
        fx.assert_fails_closed(
            "Transmute(*const dyn OtherTrait -> *const dyn Trait)",
            make_cast_adv(372, CastKind::Transmute, ADV_PTR_DYN_OTHER, PTR_DYN_TRAIT),
        );

        // 2d. Adversarial `OpKind::Aggregate` of `TypeKind::RawPointer` (`ptr::from_raw_parts`).
        {
            let mut b = FuncBuilder::new(
                item(373),
                Signature {
                    arguments: vec![U32, U32],
                    result: PTR_DYN_TRAIT,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(U32, O);
            let m = b.param(U32, O);
            let raw = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: PTR_DYN_TRAIT,
                    variant: 0,
                    active_field: None,
                    fields: vec![p, m],
                },
                PTR_DYN_TRAIT,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
            fx.assert_fails_closed("Aggregate(RawPointer<dyn Trait>)", b.finish());
        }

        // 2e. Adversarial `CallSemantic::Host` returning `&dyn Trait`.
        {
            let mut b = FuncBuilder::new(
                item(374),
                Signature {
                    arguments: Vec::new(),
                    result: REF_DYN_TRAIT,
                    abi: AbiSignature::default(),
                },
            );
            let forged = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(375),
                        link_name: fx.host_sec,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: fx.host_sec,
                        def: item(375).definition,
                        helpers: Vec::new(),
                    }),
                },
                REF_DYN_TRAIT,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(forged)));
            fx.assert_fails_closed("CallSemantic::Host returning &dyn Trait", b.finish());
        }
    }

    fn count_plain_vtable_eqs(f: &Func) -> usize {
        f.blocks
            .iter()
            .flat_map(|blk| blk.plain_ops.iter())
            .filter(|op| matches!(op.kind, OpKind::VtableEq { .. }))
            .count()
    }

    fn make_single_vtable_open_pic_world(
        caller: Func,
        fn_id: u64,
        vt_id: u64,
    ) -> (PreAbiTestFuncs, BTreeMap<JsName, LinkItem>, WorldClosure) {
        let shared = Arc::new(pic_interns());
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        funcs.insert(
            JsName::from("caller"),
            Ok(caller
                .into_verified(&shared.types)
                .expect("caller verifies")),
        );
        funcs.insert(
            JsName::from("fn_a"),
            Ok(make_const_method(fn_id, REF_I32, 10)
                .into_verified(&shared.types)
                .expect("fn_a verifies")),
        );
        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        items.insert(
            JsName::from("caller"),
            link_item("caller", ItemKind::Fn, Arc::clone(&shared)),
        );
        items.insert(
            JsName::from("fn_a"),
            link_item("fn_a", ItemKind::Fn, Arc::clone(&shared)),
        );
        items.insert(
            JsName::from("vt_a"),
            make_vtable_item_full("vt_a", vt_id, I32, Some((item(fn_id), "fn_a")), None),
        );
        let open_world = WorldClosure::from_cha_targets(BTreeMap::from([(
            TRAIT_DEF,
            ChaTargets::Small {
                vtables: vec![JsName::from("vt_a")],
                complete: false,
            },
        )]));
        (funcs, items, open_world)
    }

    fn make_repeated_virtual_call_caller(item_id: u64, call_count: usize) -> Func {
        let mut b = FuncBuilder::new(
            item(item_id),
            Signature {
                arguments: vec![REF_DYN_TRAIT],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let fat = b.param(REF_DYN_TRAIT, O);
        let mut last = fat;
        for _ in 0..call_count {
            last = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    args: vec![fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
        }
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(last)));
        b.finish()
    }

    #[test]
    fn ssa_pic_cumulative_vtable_eq_cap_and_repeat_round_no_double_pic() {
        // 1. Non-loop caller with 6 open-world virtual calls (1 candidate vtable each):
        //    Round 1 caps at `MAX_NON_LOOP_PIC_CHECKS_PER_CALLER` (4); Round 2 adds 0 checks
        //    both because of the cumulative cap AND because already-PIC'd fallbacks exclude `vt_a`.
        {
            let (mut funcs, mut items, open_world) = make_single_vtable_open_pic_world(
                make_repeated_virtual_call_caller(400, 6),
                401,
                402,
            );

            let stats1 = run_with_world_and_config(
                &mut funcs,
                &mut items,
                &VtableIndex::new(),
                &open_world,
                None,
                DevirtConfig { ssa_pic: true },
            );
            assert_eq!(stats1.applied, MAX_NON_LOOP_PIC_CHECKS_PER_CALLER as u32);
            let eqs_after_r1 =
                count_plain_vtable_eqs(funcs[&JsName::from("caller")].as_ref().unwrap().as_func());
            assert_eq!(eqs_after_r1, MAX_NON_LOOP_PIC_CHECKS_PER_CALLER);

            let stats2 = run_with_world_and_config(
                &mut funcs,
                &mut items,
                &VtableIndex::new(),
                &open_world,
                None,
                DevirtConfig { ssa_pic: true },
            );
            assert_eq!(
                stats2.applied, 0,
                "repeat devirtualize round must not grow PIC checks past cumulative cap"
            );
            assert_eq!(
                count_plain_vtable_eqs(funcs[&JsName::from("caller")].as_ref().unwrap().as_func()),
                MAX_NON_LOOP_PIC_CHECKS_PER_CALLER
            );
        }

        // 2. Single open-world virtual call in a small caller: Round 1 emits 1 VtableEq, and
        //    Round 2 MUST emit 0 (fallback arm excludes `vt_a` even though budget still has room).
        {
            let (mut funcs, mut items, open_world) = make_single_vtable_open_pic_world(
                make_repeated_virtual_call_caller(410, 1),
                411,
                412,
            );

            let stats1 = run_with_world_and_config(
                &mut funcs,
                &mut items,
                &VtableIndex::new(),
                &open_world,
                None,
                DevirtConfig { ssa_pic: true },
            );
            assert_eq!(stats1.applied, 1);
            assert_eq!(
                count_plain_vtable_eqs(funcs[&JsName::from("caller")].as_ref().unwrap().as_func()),
                1
            );

            let stats2 = run_with_world_and_config(
                &mut funcs,
                &mut items,
                &VtableIndex::new(),
                &open_world,
                None,
                DevirtConfig { ssa_pic: true },
            );
            assert_eq!(
                stats2.applied, 0,
                "open-world fallback already dominated by VtableEq(vt_a) == false must not double-PIC"
            );
            assert_eq!(
                count_plain_vtable_eqs(funcs[&JsName::from("caller")].as_ref().unwrap().as_func()),
                1
            );
        }

        // 3. Large non-loop caller (> MAX_MULTI_ARM_OPEN_PIC_CALLER_BLOCKS): skips 2-arm open-world
        //    SSA PIC, while still allowing 1-arm open-world SSA PIC.
        {
            let shared = Arc::new(pic_interns());
            let mut b = FuncBuilder::new(
                item(420),
                Signature {
                    arguments: vec![REF_DYN_TRAIT],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let fat = b.param(REF_DYN_TRAIT, O);
            let mut cur = FuncBuilder::ENTRY;
            for _ in 0..=MAX_MULTI_ARM_OPEN_PIC_CALLER_BLOCKS {
                let next = b.block();
                b.terminate(cur, RTerm::Goto(BlockTarget::bare(next)));
                cur = next;
            }
            let res = b.op(
                cur,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    args: vec![fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(cur, RTerm::Return(Some(res)));
            let large_caller = b.finish();

            let mut funcs: BTreeMap<
                JsName,
                Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>,
            > = BTreeMap::new();
            funcs.insert(
                JsName::from("caller"),
                Ok(large_caller
                    .into_verified(&shared.types)
                    .expect("large caller verifies")),
            );
            funcs.insert(
                JsName::from("fn_a"),
                Ok(make_const_method(421, REF_I32, 10)
                    .into_verified(&shared.types)
                    .expect("fn_a verifies")),
            );
            funcs.insert(
                JsName::from("fn_b"),
                Ok(make_const_method(422, REF_U32, 20)
                    .into_verified(&shared.types)
                    .expect("fn_b verifies")),
            );
            let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            for n in ["caller", "fn_a", "fn_b"] {
                items.insert(
                    JsName::from(n),
                    link_item(n, ItemKind::Fn, Arc::clone(&shared)),
                );
            }
            items.insert(
                JsName::from("vt_a"),
                make_vtable_item_full("vt_a", 423, I32, Some((item(421), "fn_a")), None),
            );
            items.insert(
                JsName::from("vt_b"),
                make_vtable_item_full("vt_b", 424, U32, Some((item(422), "fn_b")), None),
            );
            let two_open = WorldClosure::from_cha_targets(BTreeMap::from([(
                TRAIT_DEF,
                ChaTargets::Small {
                    vtables: vec![JsName::from("vt_a"), JsName::from("vt_b")],
                    complete: false,
                },
            )]));
            let stats_two = run_with_world_and_config(
                &mut funcs,
                &mut items,
                &VtableIndex::new(),
                &two_open,
                None,
                DevirtConfig { ssa_pic: true },
            );
            assert_eq!(
                stats_two.applied, 0,
                "large non-loop caller must skip multi-arm open-world SSA PIC"
            );

            let one_open = WorldClosure::from_cha_targets(BTreeMap::from([(
                TRAIT_DEF,
                ChaTargets::Small {
                    vtables: vec![JsName::from("vt_a")],
                    complete: false,
                },
            )]));
            let stats_one = run_with_world_and_config(
                &mut funcs,
                &mut items,
                &VtableIndex::new(),
                &one_open,
                None,
                DevirtConfig { ssa_pic: true },
            );
            assert_eq!(
                stats_one.applied, 1,
                "large non-loop caller should keep 1-target open-world SSA PIC active"
            );
        }
    }

    #[test]
    fn cha_collects_more_than_four_vtables_and_filters_by_signature_to_pic_cap() {
        let shared = Arc::new(pic_interns());
        let make_binary_method = |id: u64, recv_ty: TypeId, arg_ty: TypeId, ret_val: i32| -> Func {
            let mut b = FuncBuilder::new(
                item(id),
                Signature {
                    arguments: vec![recv_ty, arg_ty],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let _self = b.param(recv_ty, O);
            let _arg = b.param(arg_ty, O);
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: ret_val as u32 as u128,
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };

        let make_caller = |id: u64, arg_ty: TypeId| -> Func {
            let mut b = FuncBuilder::new(
                item(id),
                Signature {
                    arguments: vec![REF_DYN_TRAIT, arg_ty],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let fat = b.param(REF_DYN_TRAIT, O);
            let arg = b.param(arg_ty, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_TRAIT,
                    },
                    args: vec![fat, arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<crate::jir::repr::PreAbi>, Decline>> =
            BTreeMap::new();
        let mut items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        funcs.insert(
            JsName::from("caller_i32"),
            Ok(make_caller(500, I32)
                .into_verified(&shared.types)
                .expect("caller_i32 verifies")),
        );
        funcs.insert(
            JsName::from("caller_u32"),
            Ok(make_caller(501, U32)
                .into_verified(&shared.types)
                .expect("caller_u32 verifies")),
        );
        for n in ["caller_i32", "caller_u32"] {
            items.insert(
                JsName::from(n),
                link_item(n, ItemKind::Fn, Arc::clone(&shared)),
            );
        }

        // 7 vtables for the same `TRAIT_DEF` (exceeding MAX_PIC_TARGETS = 4):
        // - 2 match `(self, i32) -> i32`
        // - 5 match `(self, u32) -> i32` (exceeding MAX_PIC_TARGETS = 4 even after filtering!)
        for (i, (vt_name, fn_name, arg_ty, concrete_ty, recv_ty)) in [
            ("vt_i0", "fn_i0", I32, I32, REF_I32),
            ("vt_i1", "fn_i1", I32, U32, REF_U32),
            ("vt_u0", "fn_u0", U32, I32, REF_I32),
            ("vt_u1", "fn_u1", U32, U32, REF_U32),
            ("vt_u2", "fn_u2", U32, U64_TY, REF_U64),
            ("vt_u3", "fn_u3", U32, I32, REF_I32),
            ("vt_u4", "fn_u4", U32, U32, REF_U32),
        ]
        .into_iter()
        .enumerate()
        {
            let fid = 510 + (i as u64) * 2;
            let vid = fid + 1;
            funcs.insert(
                JsName::from(fn_name),
                Ok(make_binary_method(fid, recv_ty, arg_ty, i as i32)
                    .into_verified(&shared.types)
                    .expect("method verifies")),
            );
            items.insert(
                JsName::from(fn_name),
                link_item(fn_name, ItemKind::Fn, Arc::clone(&shared)),
            );
            items.insert(
                JsName::from(vt_name),
                make_vtable_item_full(vt_name, vid, concrete_ty, Some((item(fid), fn_name)), None),
            );
        }

        let live: BTreeSet<JsName> = items.keys().cloned().collect();
        let world = WorldClosure::analyze(&items, &funcs, &live);
        let WorldClosure::Analyzed(cha) = &world else {
            panic!("expected Analyzed WorldClosure with 7 vtables, got {world:?}");
        };
        let (vts, complete) = cha
            .targets
            .get(&TRAIT_DEF)
            .and_then(ChaTargets::vtables)
            .expect("7 vtables must stay Small under MAX_CHA_COLLECT_VTABLES");
        assert_eq!(vts.len(), 7);
        assert!(complete);

        let stats = run_with_world_and_config(
            &mut funcs,
            &mut items,
            &VtableIndex::new(),
            &world,
            None,
            DevirtConfig { ssa_pic: true },
        );
        assert_eq!(
            stats.items,
            BTreeSet::from([JsName::from("caller_i32")]),
            "only the 2-match signature site should emit SSA PIC; the 5-match site must respect MAX_PIC_TARGETS"
        );
        let i32_eqs = funcs[&JsName::from("caller_i32")]
            .as_ref()
            .unwrap()
            .as_func()
            .blocks
            .iter()
            .flat_map(|b| b.plain_ops.iter())
            .filter(|op| matches!(op.kind, OpKind::VtableEq { .. }))
            .count();
        assert_eq!(i32_eqs, 2);
    }
}
