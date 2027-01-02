//! Coinductive no-op heap drop-glue pruning.
//!
//! Empties provably no-op `DropGlue(String)`, `DropGlue(Vec<T, Global>)`,
//! `DropGlue(RawVec<T, Global>)`, and coinductively pure composite/recursive `DropGlue` JIR `Func`
//! bodies (plus rewrites `OpKind::Drop` sites targeting them across all `funcs` to
//! `DropGlue::None`) right before post-repr `o_group_with_mode`, so `prune_invoke`, `witness`,
//! `inline`, `partial_escape`, and `dce` eliminate dead `try/catch` unwind landing pads and AST
//! teardown automatically.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    BlockTarget, Op, OpEffects, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root,
    ThrowingOpMut, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    DropGlueLoop, GlobalReference, StandardOperation, TypeId, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, PinnedBoundary, RepresentationCandidate, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::heap::HeapPlan;
use crate::analysis::intrinsic::{BitOpKind, IntrinsicId, UncheckedArithOp, WrappingArithOp};
use crate::analysis::vocab::{FnView, Types};
use crate::fast_hash::LookupSet;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, FuncStage, VerifiedFunc};
use crate::jir::Interns;
use crate::opt::cfg::{mask_bits, Cfg, DefUse};
use crate::opt::devirtualize::{ChaTargets, WorldClosure};

/// Runs no-op heap drop-glue pruning and dead pure drop-loop pruning over `funcs` in place,
/// returning the names of modified items.
#[cfg(test)]
pub fn run<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    run_with_extra_noops(table, funcs, heap, &BTreeSet::new())
}

/// Like [`run`], also seeding `extra_noop_drops` (e.g. `rcfree` / `cell_form` no-op drop glues
/// committed by `plan::rc_cell`) into the coinductive no-op fixpoint.
#[cfg(test)]
pub fn run_with_extra_noops<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    run_with_extra_noops_and_rcfree(table, funcs, heap, extra_noop_drops, &BTreeSet::new())
}

/// Like [`run_with_extra_noops`], also consulting `committed_rcfree` (`Rc`/`Arc` types lowered to
/// GC-managed `rcfree`) so `Vec<Rc<T>>` and structs containing `Rc<T>` drop glues and `OpKind::Drop`
/// sites prune cleanly.
pub fn run_with_extra_noops_and_rcfree<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
    committed_rcfree: &BTreeSet<mires_object::jir::TypeId>,
) -> BTreeSet<JsName> {
    run_with_extra_noops_rcfree_and_dyn_noops(
        table,
        funcs,
        heap,
        extra_noop_drops,
        committed_rcfree,
        &BTreeSet::new(),
    )
}

/// Like [`run_with_extra_noops_and_rcfree`], also treating `DropGlue::Dynamic` on trait principals
/// in `noop_dyn_drop_traits` (closed-world traits where every live vtable has `drop_in_place == None`)
/// as pure no-op drops and rewriting them to `DropGlue::None`.
pub fn run_with_extra_noops_rcfree_and_dyn_noops<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
    committed_rcfree: &BTreeSet<mires_object::jir::TypeId>,
    noop_dyn_drop_traits: &BTreeSet<DefinitionId>,
) -> BTreeSet<JsName> {
    run_with_extra_noops_rcfree_dyn_and_cache(
        table,
        funcs,
        heap,
        extra_noop_drops,
        committed_rcfree,
        noop_dyn_drop_traits,
        None,
        None,
    )
}

/// Restricts which functions [`run_with_scope`] mutates while still inspecting callee no-op
/// status and interprocedural RC summaries across all `funcs` for soundness.
#[derive(Clone, Copy)]
pub(crate) struct PruneDropsScope<'a> {
    /// Functions whose bodies may be rewritten by Pass 1 (`ClearOps`), Pass 3
    /// (`rewrite_noop_drop_sites`), Pass 3b (`elide_dead_region_rc_drops`), and Pass 4
    /// (`prune_dead_drop_loops`). All provably no-op `DropGlue` / `StdContainerDrop` bodies in
    /// `funcs` are always cleared in Passes 1–2 regardless of `mutate`.
    pub(crate) mutate: &'a BTreeSet<JsName>,
    /// When `true` (no pre-inline `prune_invoke` will inspect non-`mutate` callees before they
    /// are overwritten), skip scanning and rewriting non-`DropGlue` items outside `mutate` across
    /// Passes 1, 3, 3b, and 4.
    ///
    /// When `false` (pre-inline `prune_invoke` will inspect `funcs`), Pass 4
    /// (`prune_dead_drop_loops`, which only removes pure non-throwing loops) still skips items
    /// outside `mutate`, and Passes 1 & 3 skip rewriting `OpKind::Drop` sites on multi-block
    /// non-`mutate` functions whenever the target drop glue is already an empty-return `Ok`
    /// function in `funcs`.
    pub(crate) skip_non_mutate_drop_rewrites: bool,
}

/// Like [`run_with_extra_noops_rcfree_and_dyn_noops`], scoping drop-site and dead-loop mutations
/// to `scope` while preserving exact coinductive `DropGlue` analysis across all `funcs`.
pub(crate) fn run_with_scope<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
    committed_rcfree: &BTreeSet<mires_object::jir::TypeId>,
    noop_dyn_drop_traits: &BTreeSet<DefinitionId>,
    scope: Option<PruneDropsScope<'_>>,
) -> BTreeSet<JsName> {
    run_with_extra_noops_rcfree_dyn_cache_and_scope(
        table,
        funcs,
        heap,
        extra_noop_drops,
        committed_rcfree,
        noop_dyn_drop_traits,
        None,
        None,
        scope,
    )
}

/// Like [`run_with_extra_noops_rcfree_and_dyn_noops`], reusing cached per-function drop/CFG
/// metadata from `ram_cache` to skip drop-free and acyclic functions in O(1).
#[expect(
    clippy::too_many_arguments,
    reason = "coinductive drop pruner threads program tables, heap plan, extra no-ops, rcfree/dyn sets, and optional daemon cache"
)]
pub(crate) fn run_with_extra_noops_rcfree_dyn_and_cache<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
    committed_rcfree: &BTreeSet<mires_object::jir::TypeId>,
    noop_dyn_drop_traits: &BTreeSet<DefinitionId>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> BTreeSet<JsName> {
    run_with_extra_noops_rcfree_dyn_cache_and_scope(
        table,
        funcs,
        heap,
        extra_noop_drops,
        committed_rcfree,
        noop_dyn_drop_traits,
        ram_cache,
        digests,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "coinductive drop pruner threads program tables, heap plan, extra no-ops, rcfree/dyn sets, optional cache, and mutation scope"
)]
fn run_with_extra_noops_rcfree_dyn_cache_and_scope<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    heap: &HeapPlan,
    extra_noop_drops: &BTreeSet<JsName>,
    committed_rcfree: &BTreeSet<mires_object::jir::TypeId>,
    noop_dyn_drop_traits: &BTreeSet<DefinitionId>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    scope: Option<PruneDropsScope<'_>>,
) -> BTreeSet<JsName> {
    let (effective_dyn_noops, closed_world_dyn_vtable_drops) =
        discover_closed_world_dyn_drop_deps(table, funcs, noop_dyn_drop_traits);
    let mut pruner = DropPruner::new(
        table,
        heap,
        committed_rcfree,
        effective_dyn_noops,
        closed_world_dyn_vtable_drops,
    );
    let mut metas = build_prune_drops_fn_metas(table, funcs, ram_cache, digests, scope);
    let mut modified = BTreeSet::new();
    let noop_funcs = if pruner.enabled()
        || !extra_noop_drops.is_empty()
        || !pruner.noop_dyn_drop_traits.is_empty()
        || !pruner.closed_world_dyn_vtable_drops.is_empty()
    {
        let mut direct_noop = pruner.clear_direct_noops(funcs, &mut metas, &mut modified, scope);
        for name in extra_noop_drops {
            if let Some(Ok(func)) = funcs.get_mut(name) {
                let interns = table.get(name).and_then(|i| i.jir.interns());
                if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                    clear_to_empty_return(candidate);
                    Some(())
                }) {
                    *func = verified;
                    modified.insert(name.clone());
                    if let Some(m) = metas.get_mut(name) {
                        m.has_non_none_drop = false;
                        m.has_cycle = false;
                        m.is_empty_return = true;
                        m.direct_drop_targets.clear();
                        m.has_dyn_drop = false;
                    }
                }
            }
            direct_noop.insert(name.clone());
        }
        let noop_funcs =
            pruner.solve_coinductive_noops(funcs, direct_noop, &mut metas, &mut modified);
        let newly_noop_traits: Vec<DefinitionId> = pruner
            .closed_world_dyn_vtable_drops
            .iter()
            .filter_map(|(&principal, drops)| {
                drops
                    .iter()
                    .all(|d| noop_funcs.contains(d))
                    .then_some(principal)
            })
            .collect();
        pruner.noop_dyn_drop_traits.extend(newly_noop_traits);
        if !noop_funcs.is_empty() || !pruner.noop_dyn_drop_traits.is_empty() {
            pruner.rewrite_noop_drop_sites(funcs, &noop_funcs, &metas, &mut modified, scope);
        }
        noop_funcs
    } else {
        BTreeSet::new()
    };
    pruner.elide_dead_region_rc_drops(funcs, &metas, &mut modified, scope);
    pruner.elide_empty_native_vec_drops(funcs, &metas, &mut modified, scope);
    pruner.prune_dead_drop_loops(funcs, &noop_funcs, &metas, &mut modified, scope);
    modified
}

#[inline]
fn is_empty_return_func(func: &Func) -> bool {
    func.blocks.len() == 1
        && func.blocks[RBlockId(0)].op_count() == 0
        && matches!(func.blocks[RBlockId(0)].term, RTerm::Return(None))
}

fn compute_prune_drops_fn_meta(
    func: &Func,
    interns: &Interns,
    need_cycle: bool,
) -> crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta {
    use crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta;

    let is_empty_return = is_empty_return_func(func);
    let mut has_non_none_drop = false;
    let mut has_dyn_drop = false;
    let mut direct_drop_targets: BTreeSet<JsName> = BTreeSet::new();
    let mut maybe_has_cycle = false;

    for (bi, block) in func.blocks.iter_enumerated() {
        if need_cycle && !maybe_has_cycle {
            for (succ, _) in block.term.edges() {
                if succ.0 <= bi.0 {
                    maybe_has_cycle = true;
                    break;
                }
            }
        }
        for op in block.all_ops() {
            if let OpKind::Drop { glue, .. } = &op.kind {
                match glue {
                    DropGlue::None => {}
                    DropGlue::Direct(target) => {
                        has_non_none_drop = true;
                        if let Some(s) = interns.str(target.link_name) {
                            if !direct_drop_targets.contains(s) {
                                direct_drop_targets.insert(JsName::new(s.to_owned()));
                            }
                        }
                    }
                    DropGlue::Dynamic => {
                        has_non_none_drop = true;
                        has_dyn_drop = true;
                    }
                }
            }
        }
    }
    let has_cycle = need_cycle && maybe_has_cycle && Cfg::of(func).has_cycle();
    PruneDropsFnMeta {
        has_non_none_drop,
        has_cycle,
        is_empty_return,
        direct_drop_targets: direct_drop_targets.into_iter().collect(),
        has_dyn_drop,
    }
}

fn build_prune_drops_fn_metas<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    scope: Option<PruneDropsScope<'_>>,
) -> BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta> {
    use crate::link::thin_lto::stage2::post_o_cache::{combine_hash, PruneDropsFnMeta};
    use mires_object::jir::hash::Hash128;

    let skip_non_mutate_metas = scope.is_some_and(|sc| sc.skip_non_mutate_drop_rewrites);
    let fn_work: Vec<(&JsName, &Func, &Interns, bool)> = funcs
        .iter()
        .filter_map(|(name, res)| {
            let Ok(func) = res else { return None };
            if skip_non_mutate_metas && scope.is_some_and(|sc| !sc.mutate.contains(name)) {
                return None;
            }
            let interns = table.get(name)?.jir.interns()?;
            let need_cycle = ram_cache.is_some() || scope.is_none_or(|sc| sc.mutate.contains(name));
            Some((name, func.as_func(), interns, need_cycle))
        })
        .collect();
    let mut metas: BTreeMap<JsName, PruneDropsFnMeta> = BTreeMap::new();
    let mut misses: Vec<(usize, &Func, &Interns, bool, Option<Hash128>)> = Vec::new();

    if let (Some(cache), Some(d)) = (ram_cache, digests) {
        let keys: Vec<Option<Hash128>> = fn_work
            .iter()
            .map(|&(name, _, _, _)| {
                d.exact_of(name)
                    .map(|fh| combine_hash(b"mires.prune_drops.meta.v1\0", fh, Hash128::default()))
            })
            .collect();
        let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
        let hits = cache.get_prune_drops_meta_batch(&probe_keys);
        let mut hit_iter = hits.into_iter();
        for (idx, (&(name, func, interns, need_cycle), key_opt)) in
            fn_work.iter().zip(keys).enumerate()
        {
            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
            if let Some(meta) = hit {
                metas.insert(name.clone(), meta);
            } else {
                misses.push((idx, func, interns, need_cycle, key_opt));
            }
        }
    } else {
        for (idx, &(_, func, interns, need_cycle)) in fn_work.iter().enumerate() {
            misses.push((idx, func, interns, need_cycle, None));
        }
    }

    if !misses.is_empty() {
        let compute_one = |&(idx, func, interns, need_cycle, key_opt): &(
            usize,
            &Func,
            &Interns,
            bool,
            Option<Hash128>,
        )| {
            (
                idx,
                key_opt,
                compute_prune_drops_fn_meta(func, interns, need_cycle),
            )
        };
        let computed: Vec<(usize, Option<Hash128>, PruneDropsFnMeta)> =
            if misses.len() > 16 && crate::par::num_threads() > 1 {
                crate::par::map(&misses, compute_one)
            } else {
                misses.iter().map(compute_one).collect()
            };
        let mut to_insert: Vec<(Hash128, PruneDropsFnMeta)> = Vec::new();
        for (idx, key_opt, meta) in computed {
            let name = fn_work[idx].0;
            if let Some(k) = key_opt {
                to_insert.push((k, meta.clone()));
            }
            metas.insert(name.clone(), meta);
        }
        if let Some(cache) = ram_cache {
            if !to_insert.is_empty() {
                cache.insert_prune_drops_meta_batch(to_insert);
            }
        }
    }
    metas
}

/// Discovers closed-world `dyn Trait` vtable drop dependencies when `funcs` covers every
/// non-`Standard` function item in `table` (failing closed under ThinLTO partitions or missing
/// bodies). Traits whose live vtables all have `drop_in_place == None` join `noop_dyn_drop_traits`
/// immediately; traits whose live vtables have concrete `drop_in_place` targets enter the
/// coinductive no-op fixpoint so `Box<dyn Trait>` drops over pure `Vec`/`String`/`Box`
/// implementors also prune to `DropGlue::None`.
fn discover_closed_world_dyn_drop_deps<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    seeded_noop_dyn_traits: &BTreeSet<DefinitionId>,
) -> (BTreeSet<DefinitionId>, BTreeMap<DefinitionId, Vec<JsName>>) {
    let mut noop_traits = seeded_noop_dyn_traits.clone();
    let mut vtable_drops: BTreeMap<DefinitionId, Vec<JsName>> = BTreeMap::new();
    let has_vtables = table.values().any(|item| item.kind == ItemKind::Vtable);
    if !has_vtables {
        return (noop_traits, vtable_drops);
    }
    let all_non_std_fns_present = table.iter().all(|(name, item)| {
        item.kind != ItemKind::Fn
            || funcs.get(name).is_some_and(Result::is_ok)
            || matches!(item.jir.semantic(), Some(BodySemantic::Standard(_)))
    });
    if !all_non_std_fns_present {
        return (noop_traits, vtable_drops);
    }
    let all_live: BTreeSet<JsName> = table.keys().cloned().collect();
    let WorldClosure::Analyzed(cha) = WorldClosure::analyze(table, funcs, &all_live) else {
        return (noop_traits, vtable_drops);
    };
    for (&principal, entry) in &cha.targets {
        if noop_traits.contains(&principal) {
            continue;
        }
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
        let mut drops: Vec<JsName> = Vec::new();
        let mut ok = true;
        for vt_name in vtables {
            let Some(item) = table.get(vt_name) else {
                ok = false;
                break;
            };
            let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
                ok = false;
                break;
            };
            let Some(vb) = body.as_vtable() else {
                ok = false;
                break;
            };
            if vb.trait_def() != Some(principal) {
                ok = false;
                break;
            }
            if let Some(drop_ref) = &vb.drop_in_place {
                let Some(drop_str) = interns.str(drop_ref.link_name) else {
                    ok = false;
                    break;
                };
                drops.push(JsName::new(drop_str.to_owned()));
            }
        }
        if !ok {
            continue;
        }
        if drops.is_empty() {
            noop_traits.insert(principal);
        } else {
            drops.sort();
            drops.dedup();
            vtable_drops.insert(principal, drops);
        }
    }
    (noop_traits, vtable_drops)
}

/// A direct link-name target encountered while checking an op for drop-glue purity.
enum DirectTarget<'a> {
    Drop(&'a str),
    Call(&'a str),
}

fn resolve_drop_place_ty(
    func: &Func,
    root: &Root,
    path: &[Proj],
    types: &TypeTable,
) -> Option<TypeId> {
    let mut ty = match *root {
        Root::Value(v) => func.values.get(v)?.ty,
        Root::Cell(c) => func.cells.get(c)?.ty,
    };
    for step in path {
        match *step {
            Proj::Deref => {
                ty = types.pointee(ty).or_else(|| {
                    let desc = types.get(ty)?;
                    (desc.candidate() == RepresentationCandidate::Box)
                        .then(|| match &desc.kind {
                            TypeKind::Adt { args, .. } => args.first().copied(),
                            _ => None,
                        })
                        .flatten()
                })?;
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

/// Which typed-heap deallocation std-ops are proven no-ops under the current `HeapPlan`.
///
/// The illegal combination (`TypedDealloc` non-noop, `TypedDeallocRaw` noop) is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TypedDeallocNoop {
    None,
    TypedOnly,
    TypedAndRaw,
}

impl TypedDeallocNoop {
    const fn allows_typed(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn allows_raw(self) -> bool {
        matches!(self, Self::TypedAndRaw)
    }
}

/// Encapsulates heap-plan flags and item metadata for coinductive no-op drop-glue elimination.
struct DropPruner<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    heap: &'a HeapPlan,
    nstr: bool,
    nvec: bool,
    typed_dealloc: TypedDeallocNoop,
    committed_rcfree: &'a BTreeSet<TypeId>,
    noop_dyn_drop_traits: BTreeSet<DefinitionId>,
    closed_world_dyn_vtable_drops: BTreeMap<DefinitionId, Vec<JsName>>,
}

impl<'a> DropPruner<'a> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        heap: &'a HeapPlan,
        committed_rcfree: &'a BTreeSet<TypeId>,
        noop_dyn_drop_traits: BTreeSet<DefinitionId>,
        closed_world_dyn_vtable_drops: BTreeMap<DefinitionId, Vec<JsName>>,
    ) -> Self {
        let unregistered_typed =
            heap.is_unregistered_typed_heap() && !heap.has_vec_from_raw_disqualified();
        let typed_dealloc = if !unregistered_typed {
            TypedDeallocNoop::None
        } else if heap.raw_alloc_reachable() {
            TypedDeallocNoop::TypedOnly
        } else {
            TypedDeallocNoop::TypedAndRaw
        };
        Self {
            table,
            heap,
            nstr: heap.native_string_enabled(),
            nvec: heap.native_vec_enabled(),
            typed_dealloc,
            committed_rcfree,
            noop_dyn_drop_traits,
            closed_world_dyn_vtable_drops,
        }
    }

    fn dyn_drop_place_principal(
        func: &Func,
        root: &Root,
        path: &[Proj],
        types: &TypeTable,
    ) -> Option<DefinitionId> {
        let place_ty = resolve_drop_place_ty(func, root, path, types)?;
        match types.get(types.peeled(place_ty)).map(|d| &d.kind) {
            Some(TypeKind::Dynamic {
                principal: Some(p), ..
            }) => Some(p.def),
            _ => None,
        }
    }

    fn is_noop_dyn_drop_place(
        &self,
        func: &Func,
        root: &Root,
        path: &[Proj],
        types: &TypeTable,
    ) -> bool {
        if self.noop_dyn_drop_traits.is_empty() {
            return false;
        }
        Self::dyn_drop_place_principal(func, root, path, types)
            .is_some_and(|p| self.noop_dyn_drop_traits.contains(&p))
    }

    /// Returns `true` iff `ty` is `dyn Trait` or `Box<dyn Trait, Global>` (under unregistered
    /// typed-heap deallocation) for a closed-world trait in `self.noop_dyn_drop_traits`.
    fn is_noop_box_or_dyn_ty(&self, types: &TypeTable, ty: TypeId) -> bool {
        if self.noop_dyn_drop_traits.is_empty() {
            return false;
        }
        if matches!(
            types.get(types.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(p),
                ..
            }) if self.noop_dyn_drop_traits.contains(&p.def)
        ) {
            return true;
        }
        if !self.typed_dealloc.allows_typed() {
            return false;
        }
        let Some(desc) = types.get(ty) else {
            return false;
        };
        if desc.candidate() != RepresentationCandidate::Box
            || desc.allocator() != AllocatorIdentity::Global
            || desc.boundary() != PinnedBoundary::None
        {
            return false;
        }
        let TypeKind::Adt { args, .. } = &desc.kind else {
            return false;
        };
        let Some(&pointee) = args.first() else {
            return false;
        };
        matches!(
            types.get(types.peeled(pointee)).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(p),
                ..
            }) if self.noop_dyn_drop_traits.contains(&p.def)
        )
    }

    fn is_noop_box_or_dyn_drop_glue(&self, item: Option<&LinkItem>) -> bool {
        if self.noop_dyn_drop_traits.is_empty() {
            return false;
        }
        let Some(item) = item else {
            return false;
        };
        match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => item
                .jir
                .interns()
                .is_some_and(|interns| self.is_noop_box_or_dyn_ty(&interns.types, ty)),
            _ => false,
        }
    }

    fn enabled(&self) -> bool {
        self.nstr || self.nvec || self.typed_dealloc.allows_typed()
    }

    /// Per-`TypeId` conservative check whether dropping `ty` can execute any observable drop
    /// effect, consulting `heap.is_native_vec_ty(table, ty)` on every `Vec<T, Global>` and
    /// `committed_rcfree` on GC-managed `Rc`/`Arc` types.
    fn ty_effectively_needs_drop(&self, table: &TypeTable, ty: TypeId) -> bool {
        crate::analysis::heap::ty_effectively_needs_drop_for_heap(
            table,
            ty,
            self.heap,
            self.committed_rcfree,
        )
    }

    fn is_noop_native_vec_drop_glue(&self, item: Option<&LinkItem>) -> bool {
        if !self.nvec {
            return false;
        }
        if !self.heap.has_disqualified_vecs() {
            return crate::analysis::heap::is_noop_global_vec_drop_glue_with_rcfree(
                item,
                self.nstr,
                true,
                self.committed_rcfree,
            );
        }
        let Some(item) = item else {
            return false;
        };
        match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => item.jir.interns().is_some_and(|interns| {
                crate::analysis::heap::is_direct_global_vec_ty(&interns.types, ty)
                    && self.heap.is_native_vec_ty(&interns.types, ty)
                    && !self.ty_effectively_needs_drop(&interns.types, ty)
            }),
            _ => false,
        }
    }

    fn drop_targets_noop_native_vec(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: &Interns,
        root: &Root,
        path: &[Proj],
    ) -> bool {
        if !self.nvec {
            return false;
        }
        if !self.heap.has_disqualified_vecs() {
            return crate::analysis::heap::drop_targets_noop_native_vec_with_rcfree(
                func,
                crate::analysis::vocab::Types { table, interns },
                root,
                path,
                crate::analysis::heap::NoopVecDropPolicy {
                    native_string: self.nstr,
                    native_vec_no_raw: true,
                    committed_rcfree: self.committed_rcfree,
                },
            );
        }
        let Some(mut cur) = func.root_ty(*root) else {
            return false;
        };
        for proj in path {
            let peeled = table.peeled(cur);
            match proj {
                Proj::Deref => {
                    let Some(pt) = crate::lower::js::value::pointee_of(table, peeled) else {
                        return false;
                    };
                    cur = pt;
                }
                Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                Proj::Field { field, ty } => {
                    if crate::analysis::heap::is_direct_global_vec_ty(table, cur)
                        && self.heap.is_native_vec_ty(table, cur)
                        && !crate::analysis::heap::is_vec_len_field(table, interns, cur, *field)
                    {
                        return true;
                    }
                    cur = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let next = match table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            Some(*element)
                        }
                        _ => None,
                    };
                    let Some(next) = next else {
                        return false;
                    };
                    cur = next;
                }
            }
        }
        crate::analysis::heap::is_direct_global_vec_ty(table, cur)
            && self.heap.is_native_vec_ty(table, cur)
            && !self.ty_effectively_needs_drop(table, cur)
    }

    fn is_pure_std_op(&self, op: StandardOperation) -> bool {
        match op {
            StandardOperation::TypedDealloc | StandardOperation::BoxDrop => {
                self.typed_dealloc.allows_typed()
            }
            StandardOperation::TypedDeallocRaw => self.typed_dealloc.allows_raw(),
            StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecCapacity
            | StandardOperation::VecAsSlice
            | StandardOperation::VecLen
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrLen => true,
            _ => false,
        }
    }

    /// Coinductively checks whether `root_ty` has only finite-ownership structural drops
    /// (`Box`/`Vec`/`String`/`rcfree` `Rc`/`Arc`, plus plain ADTs/tuples/arrays/slices without
    /// custom `Drop` impls) whose deallocation is unobservable under the current [`HeapPlan`].
    ///
    /// Used to allow bounded CFG loops (e.g. inlined array/slice/tail-call drop loops) inside a
    /// `DropGlue` for recursive finite ownership trees like `struct Quad { kids: [Option<Box<Quad>>; 4] }`
    /// without ever admitting user `impl Drop { fn drop(&mut self) { loop {} } }` or cyclic `Rc`.
    fn ty_is_finite_structural_drop_tree(&self, table: &TypeTable, root_ty: TypeId) -> bool {
        let Some(root_desc) = table.get(root_ty) else {
            return false;
        };
        if !root_desc.layout.needs_drop() {
            return false;
        }
        let mut visited: BTreeSet<TypeId> = BTreeSet::new();
        let mut stack: Vec<TypeId> = vec![root_ty];
        while let Some(ty) = stack.pop() {
            if !visited.insert(ty) {
                continue;
            }
            let Some(desc) = table.get(ty) else {
                return false;
            };
            if !desc.layout.needs_drop() {
                continue;
            }
            if desc.layout.has_own_drop() {
                match desc.candidate() {
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc => {
                        let peeled = table.peeled(ty);
                        if !self.committed_rcfree.contains(&ty)
                            && !self.committed_rcfree.contains(&peeled)
                        {
                            return false;
                        }
                    }
                    RepresentationCandidate::Box => {
                        if desc.allocator() != AllocatorIdentity::Global
                            || desc.boundary() != PinnedBoundary::None
                            || !self.typed_dealloc.allows_typed()
                        {
                            return false;
                        }
                        let TypeKind::Adt { args, .. } = &desc.kind else {
                            return false;
                        };
                        let Some(&pointee) = args.first() else {
                            return false;
                        };
                        stack.push(pointee);
                    }
                    RepresentationCandidate::Vec => {
                        if desc.allocator() != AllocatorIdentity::Global
                            || desc.boundary() != PinnedBoundary::None
                        {
                            return false;
                        }
                        let vec_ok = (self.nvec && self.heap.is_native_vec_ty(table, ty))
                            || self.typed_dealloc.allows_raw();
                        if !vec_ok {
                            return false;
                        }
                        let TypeKind::Adt { args, .. } = &desc.kind else {
                            return false;
                        };
                        let Some(&elem) = args.first() else {
                            return false;
                        };
                        stack.push(elem);
                    }
                    RepresentationCandidate::String => {
                        if desc.boundary() != PinnedBoundary::None {
                            return false;
                        }
                        if !(self.nstr || self.typed_dealloc.allows_raw()) {
                            return false;
                        }
                    }
                    _ => return false,
                }
                continue;
            }
            // Do NOT peel `table.peeled(ty)` here: transparent/newtype-erased wrappers around
            // `Box<T>` peel transitively to `*const T`, hiding `Box<T>` and custom `Drop` in `T`.
            match &desc.kind {
                TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    for field in fields {
                        stack.push(field.ty);
                    }
                }
                TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } => {
                    for variant in variants {
                        for field in &variant.fields {
                            stack.push(field.ty);
                        }
                    }
                }
                TypeKind::Dynamic {
                    principal: Some(p), ..
                } if self.noop_dyn_drop_traits.contains(&p.def) => {}
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                }
                | TypeKind::Dynamic { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Opaque => return false,
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Str
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. } => {}
            }
        }
        true
    }

    fn is_stdlib_container_drop_impl(&self, item: &LinkItem) -> bool {
        if !self.nvec
            || item.linkage.is_exported()
            || item.kind != mires_object::object::ItemKind::Fn
        {
            return false;
        }
        if item.jir.semantic() != Some(BodySemantic::StdContainerDrop) {
            return false;
        }
        let Some(sig) = item.jir.fn_signature() else {
            return false;
        };
        let Some(interns) = item.jir.interns() else {
            return false;
        };
        interns.types.is_zst(sig.result)
    }

    /// Pass 1: empty directly known no-op String / POD-Vec `DropGlue`s and strip
    /// rustc-elaborated `.buf` / `String` `OpKind::Drop`s across `funcs` (respecting `scope`).
    fn clear_direct_noops<S: FuncStage>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        metas: &mut BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta>,
        modified: &mut BTreeSet<JsName>,
        scope: Option<PruneDropsScope<'_>>,
    ) -> BTreeSet<JsName> {
        let mut direct_noop: BTreeSet<JsName> = BTreeSet::new();
        let mut empty_ok_funcs: LookupSet<String> = LookupSet::default();
        let mut to_clear_bodies: Vec<JsName> = Vec::new();

        // Phase 1A: O(1) per-function classification for no-op DropGlue bodies and already-empty
        // return functions (always covers all `funcs` for coinductive DropGlue soundness).
        for (name, res) in funcs.iter() {
            let Ok(func) = res else { continue };
            let item = self.table.get(name);
            let is_noop_str = self.nstr && crate::analysis::heap::is_string_drop_glue(item);
            let is_noop_vec = self.is_noop_native_vec_drop_glue(item);
            let is_noop_box_dyn = self.is_noop_box_or_dyn_drop_glue(item);
            if is_noop_str || is_noop_vec || is_noop_box_dyn {
                to_clear_bodies.push(name.clone());
                continue;
            }
            let is_empty = metas.get(name).map_or_else(
                || is_empty_return_func(func.as_func()),
                |m| m.is_empty_return,
            );
            if is_empty {
                direct_noop.insert(name.clone());
                empty_ok_funcs.insert(name.as_str().to_owned());
            }
        }
        for name in to_clear_bodies {
            let interns = self.table.get(&name).and_then(|i| i.jir.interns());
            if let Some(Ok(func)) = funcs.get_mut(&name) {
                if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                    clear_to_empty_return(candidate);
                    Some(())
                }) {
                    *func = verified;
                    modified.insert(name.clone());
                    direct_noop.insert(name.clone());
                    empty_ok_funcs.insert(name.as_str().to_owned());
                    if let Some(m) = metas.get_mut(&name) {
                        m.has_non_none_drop = false;
                        m.has_cycle = false;
                        m.is_empty_return = true;
                        m.direct_drop_targets.clear();
                        m.has_dyn_drop = false;
                    }
                }
            }
        }

        // Phase 1B: strip rustc-elaborated `.buf` / `String` `OpKind::Drop`s.
        let op_work: Vec<(&JsName, &Func, bool)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let Ok(func) = res else { return None };
                if empty_ok_funcs.contains(name.as_str()) {
                    return None;
                }
                let in_mutate = scope.is_none_or(|sc| sc.mutate.contains(name));
                if !in_mutate && scope.is_some_and(|sc| sc.skip_non_mutate_drop_rewrites) {
                    return None;
                }
                if let Some(m) = metas.get(name) {
                    if !m.has_non_none_drop {
                        return None;
                    }
                }
                Some((name, func.as_func(), in_mutate))
            })
            .collect();
        if op_work.is_empty() {
            return direct_noop;
        }
        let scan_one = |&(name, func, in_mutate): &(&JsName, &Func, bool)| {
            let interns = self.table.get(name).and_then(|i| i.jir.interns())?;
            let skip_empty_direct_target = !in_mutate && func.blocks.len() > 1;
            let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
            for (bi, block) in func.blocks.iter_enumerated() {
                for (oi, op) in block.all_ops().enumerate() {
                    if let OpKind::Drop {
                        root,
                        path,
                        glue: DropGlue::Direct(target),
                    } = &op.kind
                    {
                        if skip_empty_direct_target
                            && interns
                                .str(target.link_name)
                                .is_some_and(|s| empty_ok_funcs.contains(s))
                        {
                            continue;
                        }
                        let noop = (self.nstr
                            && crate::analysis::heap::drop_targets_native_string(
                                func,
                                &interns.types,
                                root,
                                path,
                            ))
                            || self.drop_targets_noop_native_vec(
                                func,
                                &interns.types,
                                interns,
                                root,
                                path,
                            )
                            || resolve_drop_place_ty(func, root, path, &interns.types)
                                .is_some_and(|t| self.is_noop_box_or_dyn_ty(&interns.types, t));
                        if noop {
                            to_clear.push((bi, oi));
                        }
                    }
                }
            }
            (!to_clear.is_empty()).then(|| (name.clone(), to_clear))
        };
        type ClearOpSites = (JsName, Vec<(RBlockId, usize)>);
        let to_patch: Vec<Option<ClearOpSites>> =
            if op_work.len() > 32 && crate::par::num_threads() > 1 {
                crate::par::map(&op_work, scan_one)
            } else {
                op_work.iter().map(scan_one).collect()
            };
        for (name, to_clear) in to_patch.into_iter().flatten() {
            let interns = self.table.get(&name).and_then(|i| i.jir.interns());
            if let Some(Ok(func)) = funcs.get_mut(&name) {
                if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                    for (bi, oi) in to_clear {
                        if let Some(mut op) = candidate.blocks[bi].op_mut(oi) {
                            if let Some(ThrowingOpMut::Drop { glue, .. }) = op.as_throwing_mut() {
                                *glue = DropGlue::None;
                            }
                        }
                    }
                    Some(())
                }) {
                    *func = verified;
                    modified.insert(name);
                }
            }
        }
        direct_noop
    }

    /// Pass 2: coinductive greatest-fixpoint over all `DropGlue`s (and stdlib `Vec`/`IntoIter`/
    /// `DropGuard`/`RawVec` `Drop::drop` impls under `nvec`) in `funcs`.
    ///
    /// Every candidate starts optimistically no-op unless it contains an impure op, an
    /// unknown/impure call or invoke, a non-standard CFG loop (guards against inlined user
    /// `fn drop() { loop {} }`), a dynamic drop, or transitively calls/drops a live candidate.
    fn solve_coinductive_noops<S: FuncStage>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        direct_noop: BTreeSet<JsName>,
        metas: &mut BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta>,
        modified: &mut BTreeSet<JsName>,
    ) -> BTreeSet<JsName> {
        let cand_dg = self.candidate_drop_glues(funcs);
        let mut live: BTreeSet<JsName> = BTreeSet::new();
        let mut rev_deps: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();

        for name in &cand_dg {
            if direct_noop.contains(name) {
                continue;
            }
            let Ok(func) = &funcs[name] else { continue };
            match self.analyze_candidate(name, func, funcs, &direct_noop, &cand_dg) {
                None => {
                    live.insert(name.clone());
                }
                Some(deps) => {
                    for dep in deps {
                        rev_deps.entry(dep).or_default().push(name.clone());
                    }
                }
            }
        }

        let mut queue: VecDeque<JsName> = live.iter().cloned().collect();
        while let Some(cur) = queue.pop_front() {
            if let Some(callers) = rev_deps.get(&cur) {
                for caller in callers {
                    if live.insert(caller.clone()) {
                        queue.push_back(caller.clone());
                    }
                }
            }
        }

        let mut noop_funcs = direct_noop;
        for name in &cand_dg {
            if !live.contains(name) {
                let interns = self.table.get(name).and_then(|i| i.jir.interns());
                if let Some(Ok(func)) = funcs.get_mut(name) {
                    if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                        clear_to_empty_return(candidate);
                        Some(())
                    }) {
                        *func = verified;
                        modified.insert(name.clone());
                        noop_funcs.insert(name.clone());
                        if let Some(m) = metas.get_mut(name) {
                            m.has_non_none_drop = false;
                            m.has_cycle = false;
                            m.is_empty_return = true;
                            m.direct_drop_targets.clear();
                            m.has_dyn_drop = false;
                        }
                    }
                } else {
                    noop_funcs.insert(name.clone());
                }
            }
        }
        noop_funcs
    }

    fn candidate_drop_glues<S>(
        &self,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ) -> BTreeSet<JsName> {
        funcs
            .iter()
            .filter_map(|(name, res)| {
                if res.is_err() {
                    return None;
                }
                let item = self.table.get(name)?;
                let is_dg = matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
                if !is_dg && !self.is_stdlib_container_drop_impl(item) {
                    return None;
                }
                item.jir.interns()?;
                Some(name.clone())
            })
            .collect()
    }

    /// Checks one drop-glue candidate for local purity; returns `Some(deps)` on candidate
    /// drop-glues it depends on, or `None` if it is unconditionally live.
    fn analyze_candidate<S>(
        &self,
        name: &JsName,
        func: &Func,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        direct_noop: &BTreeSet<JsName>,
        cand_dg: &BTreeSet<JsName>,
    ) -> Option<Vec<JsName>> {
        let interns = self.table[name].jir.interns()?;
        let view = FnView::new(name, func, Types::from_interns(interns));
        let item = &self.table[view.name];
        let drop_info = match item.jir.semantic() {
            Some(BodySemantic::DropGlue { ty, loop_bound }) => Some((ty, loop_bound)),
            Some(BodySemantic::StdContainerDrop) if self.is_stdlib_container_drop_impl(item) => {
                None
            }
            _ => return None,
        };

        // Only allow CFG loops inside DropGlues / Drop::drop impls of known bounded standard
        // containers (`Vec<T, Global>`, `[T]`, `[T; N]`, `vec::into_iter::{IntoIter, DropGuard}`,
        // `RawVec`) or finite structural ownership trees (`Box`/`Vec`/`String`/`rcfree` ADTs
        // without custom `Drop`, e.g. recursive `Quad { kids: [Option<Box<Quad>>; 4] }`).
        if Cfg::of(view.func).has_cycle() {
            let known_bounded = match drop_info {
                Some((drop_ty, loop_bound)) => {
                    loop_bound == DropGlueLoop::BoundedStd
                        || crate::analysis::heap::is_direct_global_vec_ty(view.types.table, drop_ty)
                        || (view.types.table.peeled(drop_ty) == drop_ty
                            && matches!(
                                view.types.table.get(drop_ty).map(|d| &d.kind),
                                Some(TypeKind::Slice(_) | TypeKind::Array { .. })
                            ))
                        || (self.ty_is_finite_structural_drop_tree(view.types.table, drop_ty)
                            && view
                                .func
                                .blocks
                                .iter()
                                .any(|b| matches!(b.term, RTerm::Return(None))))
                }
                None => true,
            };
            if !known_bounded {
                return None;
            }
        }

        let mut deps: Vec<JsName> = Vec::new();
        for b in &view.func.blocks {
            for op in b.all_ops() {
                let ok = self.is_pure_drop_op(view.func, &op.kind, view.types.interns, |target| {
                    match target {
                        DirectTarget::Drop(s) => {
                            if direct_noop.contains(s) {
                                true
                            } else if let Some(dep) = cand_dg.get(s) {
                                deps.push(dep.clone());
                                true
                            } else {
                                false
                            }
                        }
                        DirectTarget::Call(s) => {
                            if direct_noop.contains(s) {
                                true
                            } else if let Some(dep) = cand_dg.get(s) {
                                deps.push(dep.clone());
                                true
                            } else {
                                let mut visiting = BTreeSet::new();
                                self.is_pure_acyclic_helper(s, funcs, direct_noop, 6, &mut visiting)
                            }
                        }
                    }
                });
                if !ok {
                    return None;
                }
            }
            let term_ok = matches!(
                &b.term,
                RTerm::Return(None)
                    | RTerm::Goto(_)
                    | RTerm::Switch { .. }
                    | RTerm::Invoke { .. }
                    | RTerm::Unreachable
                    | RTerm::Throw(None)
            );
            if !term_ok {
                return None;
            }
        }
        Some(deps)
    }

    /// Checks whether a non-DropGlue direct callee in `funcs` is a small pure acyclic
    /// accessor/dealloc helper (e.g. `Vec::as_mut_ptr`, `RawVecInner::current_memory`).
    fn is_pure_acyclic_helper<'b, S>(
        &'b self,
        target: &'b str,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        direct_noop: &BTreeSet<JsName>,
        depth: u8,
        visiting: &mut BTreeSet<&'b str>,
    ) -> bool {
        if depth == 0 || !visiting.insert(target) {
            return false;
        }
        let result = (|| {
            if direct_noop.contains(target) {
                return true;
            }
            let Some(item) = self.table.get(target) else {
                return false;
            };
            if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                if self.is_pure_std_op(op) {
                    return true;
                }
            }
            let Some(Ok(func)) = funcs.get(target) else {
                return false;
            };
            let Some(interns) = item.jir.interns() else {
                return false;
            };
            if func.blocks.len() > 12 || Cfg::of(func).has_cycle() {
                return false;
            }
            for block in &func.blocks {
                for op in block.all_ops() {
                    let ok = self.is_pure_drop_op(func, &op.kind, interns, |direct| match direct {
                        DirectTarget::Drop(s) => direct_noop.contains(s),
                        DirectTarget::Call(s) => {
                            self.is_pure_acyclic_helper(s, funcs, direct_noop, depth - 1, visiting)
                        }
                    });
                    if !ok {
                        return false;
                    }
                }
                let term_ok = matches!(
                    &block.term,
                    RTerm::Return(_)
                        | RTerm::Goto(_)
                        | RTerm::Switch { .. }
                        | RTerm::Invoke { .. }
                        | RTerm::Unreachable
                        | RTerm::Throw(None)
                );
                if !term_ok {
                    return false;
                }
            }
            true
        })();
        visiting.remove(target);
        result
    }

    /// Shared op-purity check for both drop-glue candidates and their pure acyclic helpers.
    fn is_pure_drop_op<'b>(
        &'b self,
        func: &Func,
        kind: &OpKind,
        interns: &'b Interns,
        mut on_direct: impl FnMut(DirectTarget<'b>) -> bool,
    ) -> bool {
        match kind {
            OpKind::CellAlloc(_) | OpKind::CellStore { .. } => true,
            OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
            OpKind::NativeMap(_) | OpKind::NativeRc(_) => false,
            OpKind::NativeVec(nv) => self.is_pure_std_op(nv.action.std_op()),
            OpKind::SoaVec(soa) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. } => true,
                _ => soa
                    .action
                    .std_op()
                    .is_some_and(|std_op| self.is_pure_std_op(std_op)),
            },
            OpKind::Intrinsic { name, .. } => {
                IntrinsicId::try_from_interns(interns, *name).is_some_and(is_pure_intrinsic)
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => true,
                DropGlue::Direct(target) => {
                    (self.nstr
                        && crate::analysis::heap::drop_targets_native_string(
                            func,
                            &interns.types,
                            root,
                            path,
                        ))
                        || self.drop_targets_noop_native_vec(
                            func,
                            &interns.types,
                            interns,
                            root,
                            path,
                        )
                        || resolve_drop_place_ty(func, root, path, &interns.types)
                            .is_some_and(|t| self.is_noop_box_or_dyn_ty(&interns.types, t))
                        || interns
                            .str(target.link_name)
                            .is_some_and(|s| on_direct(DirectTarget::Drop(s)))
                }
                DropGlue::Dynamic => {
                    self.is_noop_dyn_drop_place(func, root, path, &interns.types)
                        || Self::dyn_drop_place_principal(func, root, path, &interns.types)
                            .and_then(|p| self.closed_world_dyn_vtable_drops.get(&p))
                            .is_some_and(|drops| {
                                drops
                                    .iter()
                                    .all(|d| on_direct(DirectTarget::Drop(d.as_str())))
                            })
                }
            },
            OpKind::Call {
                callee, semantic, ..
            } => {
                if semantic.is_host() {
                    return false;
                }
                if let CallSemantic::Standard(op) = semantic {
                    if self.is_pure_std_op(*op) {
                        return true;
                    }
                }
                match callee {
                    RCallee::Nop => true,
                    RCallee::Runtime {
                        member,
                        sysroot: true,
                    } => interns.str(*member).is_some_and(is_pure_runtime_member),
                    RCallee::Direct { link_name, .. } => interns
                        .str(*link_name)
                        .is_some_and(|s| on_direct(DirectTarget::Call(s))),
                    _ => false,
                }
            }
            other => !other
                .effects()
                .intersects(OpEffects::EFFECT_BARRIER.union(OpEffects::READS_SPILL)),
        }
    }

    /// Pass 3: rewrite all `OpKind::Drop { glue: DropGlue::Direct(dg) }` targeting any proven
    /// no-op `DropGlue` across `funcs` (respecting `scope`) to `DropGlue::None`, unblocking
    /// `prune_invoke`, `partial_escape::unbox_cells`, and `dce`.
    fn rewrite_noop_drop_sites<S: FuncStage>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        noop_funcs: &BTreeSet<JsName>,
        metas: &BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta>,
        modified: &mut BTreeSet<JsName>,
        scope: Option<PruneDropsScope<'_>>,
    ) {
        let no_dyn_noops = self.noop_dyn_drop_traits.is_empty();
        let empty_ok_funcs: LookupSet<&str> =
            if scope.is_some_and(|sc| !sc.skip_non_mutate_drop_rewrites) {
                let mut set = LookupSet::default();
                for name in noop_funcs {
                    if funcs
                        .get(name)
                        .and_then(|r| r.as_ref().ok())
                        .is_some_and(|vf| is_empty_return_func(vf.as_func()))
                    {
                        set.insert(name.as_str());
                    }
                }
                set
            } else {
                LookupSet::default()
            };
        let candidates: Vec<(&JsName, &Func, &Interns, bool)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let Ok(func) = res else { return None };
                let in_mutate = scope.is_none_or(|sc| sc.mutate.contains(name));
                if !in_mutate && scope.is_some_and(|sc| sc.skip_non_mutate_drop_rewrites) {
                    return None;
                }
                let interns = self.table.get(name)?.jir.interns()?;
                let skip_empty_direct_target = !in_mutate && func.as_func().blocks.len() > 1;
                if let Some(m) = metas.get(name) {
                    if !m.has_non_none_drop {
                        return None;
                    }
                    if no_dyn_noops {
                        let any_relevant = m.direct_drop_targets.iter().any(|t| {
                            noop_funcs.contains(t)
                                && (!skip_empty_direct_target
                                    || !empty_ok_funcs.contains(t.as_str()))
                        });
                        if !any_relevant {
                            return None;
                        }
                    }
                }
                Some((name, func.as_func(), interns, skip_empty_direct_target))
            })
            .collect();
        if candidates.is_empty() {
            return;
        }
        let scan_one = |&(name, func, interns, skip_empty_direct_target): &(
            &JsName,
            &Func,
            &Interns,
            bool,
        )| {
            let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
            for (bi, block) in func.blocks.iter_enumerated() {
                for (oi, op) in block.all_ops().enumerate() {
                    match &op.kind {
                        OpKind::Drop {
                            root,
                            path,
                            glue: DropGlue::Direct(target),
                        } => {
                            let target_str = interns.str(target.link_name);
                            if skip_empty_direct_target
                                && target_str.is_some_and(|s| empty_ok_funcs.contains(s))
                            {
                                continue;
                            }
                            if target_str.is_some_and(|s| noop_funcs.contains(s))
                                || resolve_drop_place_ty(func, root, path, &interns.types)
                                    .is_some_and(|t| self.is_noop_box_or_dyn_ty(&interns.types, t))
                            {
                                to_clear.push((bi, oi));
                            }
                        }
                        OpKind::Drop {
                            root,
                            path,
                            glue: DropGlue::Dynamic,
                        } if self.is_noop_dyn_drop_place(func, root, path, &interns.types) => {
                            to_clear.push((bi, oi));
                        }
                        _ => {}
                    }
                }
            }
            (!to_clear.is_empty()).then(|| (name.clone(), to_clear))
        };
        type DropPatchEntry = (JsName, Vec<(RBlockId, usize)>);
        let to_patch: Vec<Option<DropPatchEntry>> =
            if candidates.len() > 16 && crate::par::num_threads() > 1 {
                crate::par::map(&candidates, scan_one)
            } else {
                candidates.iter().map(scan_one).collect()
            };
        for (name, to_clear) in to_patch.into_iter().flatten() {
            let interns = self.table.get(&name).and_then(|i| i.jir.interns());
            if let Some(Ok(func)) = funcs.get_mut(&name) {
                if let Some((verified, ())) = verify_mutated_func(func, interns, |candidate| {
                    for (bi, oi) in to_clear {
                        if let Some(mut op) = candidate.blocks[bi].op_mut(oi) {
                            if let Some(ThrowingOpMut::Drop { glue, .. }) = op.as_throwing_mut() {
                                *glue = DropGlue::None;
                            }
                        }
                    }
                    Some(())
                }) {
                    *func = verified;
                    modified.insert(name);
                }
            }
        }
    }

    /// Coinductively checks whether dropping `root_ty` has NO observable side effects except
    /// decrementing refcounts and GC-managed deallocation of non-`rcfree` `Rc`/`Arc` types
    /// returned in `Some(rc_types)`. Returns `None` if any custom `Drop`, `Weak`, non-global
    /// allocator, pinned boundary, union/opaque/closure, or non-noop `dyn` drop can run.
    fn collect_pure_drop_rc_types(
        &self,
        table: &TypeTable,
        root_ty: TypeId,
    ) -> Option<BTreeSet<TypeId>> {
        if !self.typed_dealloc.allows_typed() {
            return None;
        }
        let root_desc = table.get(root_ty)?;
        if !root_desc.layout.needs_drop() {
            return Some(BTreeSet::new());
        }
        let mut visited: BTreeSet<TypeId> = BTreeSet::new();
        let mut rc_types: BTreeSet<TypeId> = BTreeSet::new();
        let mut stack: Vec<TypeId> = vec![root_ty];
        while let Some(ty) = stack.pop() {
            if !visited.insert(ty) {
                continue;
            }
            let desc = table.get(ty)?;
            if !desc.layout.needs_drop() {
                continue;
            }
            if desc.layout.has_own_drop() {
                match desc.candidate() {
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc => {
                        if desc.allocator() != AllocatorIdentity::Global
                            || desc.boundary() != PinnedBoundary::None
                        {
                            return None;
                        }
                        let peeled = table.peeled(ty);
                        if self.committed_rcfree.contains(&ty)
                            || self.committed_rcfree.contains(&peeled)
                        {
                            continue;
                        }
                        let TypeKind::Adt { args, .. } = &desc.kind else {
                            return None;
                        };
                        let &pointee = args.first()?;
                        rc_types.insert(ty);
                        stack.push(pointee);
                    }
                    RepresentationCandidate::Box => {
                        if desc.allocator() != AllocatorIdentity::Global
                            || desc.boundary() != PinnedBoundary::None
                        {
                            return None;
                        }
                        let TypeKind::Adt { args, .. } = &desc.kind else {
                            return None;
                        };
                        stack.push(*args.first()?);
                    }
                    RepresentationCandidate::Vec => {
                        if desc.allocator() != AllocatorIdentity::Global
                            || desc.boundary() != PinnedBoundary::None
                        {
                            return None;
                        }
                        let vec_ok = (self.nvec && self.heap.is_native_vec_ty(table, ty))
                            || self.typed_dealloc.allows_raw();
                        if !vec_ok {
                            return None;
                        }
                        let TypeKind::Adt { args, .. } = &desc.kind else {
                            return None;
                        };
                        stack.push(*args.first()?);
                    }
                    RepresentationCandidate::String => {
                        if desc.boundary() != PinnedBoundary::None
                            || !(self.nstr || self.typed_dealloc.allows_raw())
                        {
                            return None;
                        }
                    }
                    _ => return None,
                }
                continue;
            }
            match &desc.kind {
                TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    for field in fields {
                        stack.push(field.ty);
                    }
                }
                TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } => {
                    for variant in variants {
                        for field in &variant.fields {
                            stack.push(field.ty);
                        }
                    }
                }
                TypeKind::Dynamic {
                    principal: Some(p), ..
                } if self.noop_dyn_drop_traits.contains(&p.def) => {}
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                }
                | TypeKind::Dynamic { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Opaque => return None,
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Str
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. } => {}
            }
        }
        Some(rc_types)
    }

    /// Pass 3b: elides `OpKind::Drop` ops on region-closed (non-escaping) `Rc`/`Arc` graphs in
    /// dead CFG regions from which no refcount-observing operation (`RcGetMut`, `RcMakeMut`,
    /// `RcStrongCount`, `RcTryUnwrap`, `RcClone`, or any callee observing refcounts on those types)
    /// is reachable.
    fn elide_dead_region_rc_drops<S: FuncStage>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        metas: &BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta>,
        modified: &mut BTreeSet<JsName>,
        scope: Option<PruneDropsScope<'_>>,
    ) {
        if !self.typed_dealloc.allows_typed() {
            return;
        }
        // Fast parallel scan: collect functions containing at least one candidate `Rc`/`Arc` drop,
        // skipping drop-free functions in O(1) via cached `PruneDropsFnMeta` (and skipping
        // non-`mutate` functions when `skip_non_mutate_drop_rewrites` is set).
        let skip_non_mutate = scope.is_some_and(|sc| sc.skip_non_mutate_drop_rewrites);
        let drop_work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let Ok(func) = res else { return None };
                if skip_non_mutate && scope.is_some_and(|sc| !sc.mutate.contains(name)) {
                    return None;
                }
                if metas.get(name).is_some_and(|m| !m.has_non_none_drop) {
                    return None;
                }
                let interns = self.table.get(name)?.jir.interns()?;
                Some((name, func.as_func(), interns))
            })
            .collect();
        let scan_rc_drops = |&(name, func, interns): &(&JsName, &Func, &Interns)| {
            let mut fn_rcs = BTreeSet::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let OpKind::Drop { root, path, glue } = &op.kind else {
                        continue;
                    };
                    if matches!(glue, DropGlue::None) {
                        continue;
                    }
                    let Some(place_ty) = resolve_drop_place_ty(func, root, path, &interns.types)
                    else {
                        continue;
                    };
                    if let Some(rcs) = self.collect_pure_drop_rc_types(&interns.types, place_ty) {
                        fn_rcs.extend(rcs);
                    }
                }
            }
            (!fn_rcs.is_empty()).then(|| (name.clone(), fn_rcs))
        };
        let candidate_funcs: BTreeMap<JsName, BTreeSet<TypeId>> =
            if drop_work.len() > 16 && crate::par::num_threads() > 1 {
                crate::par::map(&drop_work, scan_rc_drops)
                    .into_iter()
                    .flatten()
                    .collect()
            } else {
                drop_work.iter().filter_map(scan_rc_drops).collect()
            };
        if candidate_funcs.is_empty() {
            return;
        }

        let summaries = self.compute_rc_func_summaries(funcs);
        for (name, mut region_closed_rcs) in candidate_funcs {
            let Some(Ok(func)) = funcs.get(&name) else {
                continue;
            };
            let Some(interns) = self.table.get(&name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let Some(summary) = summaries.get(&name) else {
                continue;
            };
            if summary.escapes_all {
                continue;
            }
            // Exclude any `Rc`/`Arc` type mentioned in `F`'s parameter or return types (and fail
            // closed on all `Rc` types if params/return carry a wildcard type-erased boundary).
            let mut boundary = TypeRcMention::default();
            for &ty in func
                .sig
                .arguments
                .iter()
                .chain(std::iter::once(&func.sig.result))
            {
                boundary.merge(type_rc_mentions(&interns.types, ty));
            }
            if let Some(entry) = func.blocks.get(RBlockId(0)) {
                for &p in &entry.params {
                    if let Some(v) = func.values.get(p) {
                        boundary.merge(type_rc_mentions(&interns.types, v.ty));
                    }
                }
            }
            if boundary.wildcard {
                continue;
            }
            region_closed_rcs
                .retain(|r| !boundary.rcs.contains(r) && !summary.escapes_globally.contains(r));
            if region_closed_rcs.is_empty() {
                continue;
            }

            let to_clear = self.find_dead_region_rc_drops_in_func(
                func,
                interns,
                &summaries,
                &region_closed_rcs,
            );
            if !to_clear.is_empty() {
                if let Some(Ok(func_mut)) = funcs.get_mut(&name) {
                    if let Some((verified, ())) =
                        verify_mutated_func(func_mut, Some(interns), |candidate| {
                            for (bi, oi) in to_clear {
                                if let Some(mut op) = candidate.blocks[bi].op_mut(oi) {
                                    if let Some(ThrowingOpMut::Drop { glue, .. }) =
                                        op.as_throwing_mut()
                                    {
                                        *glue = DropGlue::None;
                                    }
                                }
                            }
                            Some(())
                        })
                    {
                        *func_mut = verified;
                        modified.insert(name);
                    }
                }
            }
        }
    }

    fn compute_rc_func_summaries<S>(
        &self,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ) -> BTreeMap<JsName, RcFuncSummary> {
        let mut summaries: BTreeMap<JsName, RcFuncSummary> = BTreeMap::new();
        let mut edges: BTreeMap<JsName, Vec<(JsName, TypeRcMention)>> = BTreeMap::new();
        let mut rev_edges: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();

        let rc_work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let Ok(func) = res else { return None };
                let interns = self.table.get(name)?.jir.interns()?;
                Some((name, func.as_func(), interns))
            })
            .collect();
        let scanned_rc = if rc_work.len() > 16 && crate::par::num_threads() > 1 {
            crate::par::map(&rc_work, |&(name, func, interns)| {
                let (local_summary, callee_deps) =
                    self.scan_func_local_rc_effects(func, interns, funcs);
                (name, local_summary, callee_deps)
            })
        } else {
            rc_work
                .iter()
                .map(|&(name, func, interns)| {
                    let (local_summary, callee_deps) =
                        self.scan_func_local_rc_effects(func, interns, funcs);
                    (name, local_summary, callee_deps)
                })
                .collect()
        };
        for (name, local_summary, callee_deps) in scanned_rc {
            for (callee, _) in &callee_deps {
                rev_edges
                    .entry(callee.clone())
                    .or_default()
                    .push(name.clone());
            }
            summaries.insert(name.clone(), local_summary);
            if !callee_deps.is_empty() {
                edges.insert(name.clone(), callee_deps);
            }
        }

        let mut queue: VecDeque<JsName> = summaries.keys().cloned().collect();
        let mut queued: BTreeSet<JsName> = summaries.keys().cloned().collect();
        while let Some(name) = queue.pop_front() {
            queued.remove(&name);
            let Some(deps) = edges.get(&name) else {
                continue;
            };
            let mut next = summaries[&name].clone();
            for (callee, call_mention) in deps {
                if let Some(cs) = summaries.get(callee) {
                    next.merge_callee(cs, call_mention);
                } else {
                    next.mark_escape_and_observe(call_mention);
                }
            }
            if next != summaries[&name] {
                summaries.insert(name.clone(), next);
                if let Some(callers) = rev_edges.get(&name) {
                    for caller in callers {
                        if queued.insert(caller.clone()) {
                            queue.push_back(caller.clone());
                        }
                    }
                }
            }
        }
        summaries
    }

    fn scan_func_local_rc_effects<S>(
        &self,
        func: &Func,
        interns: &Interns,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ) -> (RcFuncSummary, Vec<(JsName, TypeRcMention)>) {
        let types = &interns.types;
        let mut summary = RcFuncSummary::default();
        let mut deps: Vec<(JsName, TypeRcMention)> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                self.scan_op_rc_effects(func, op, interns, types, funcs, &mut summary, &mut deps);
            }
        }
        (summary, deps)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "op-level effect scan threads function, interns, type table, callee map, and output accumulators"
    )]
    fn scan_op_rc_effects<S>(
        &self,
        func: &Func,
        op: &Op,
        interns: &Interns,
        types: &TypeTable,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        summary: &mut RcFuncSummary,
        deps: &mut Vec<(JsName, TypeRcMention)>,
    ) {
        let op_result_mention = |op: &Op| -> TypeRcMention {
            op.result
                .and_then(|r| func.values.get(r))
                .map(|v| type_rc_mentions(types, v.ty))
                .unwrap_or_default()
        };
        let args_and_res_mention = |args: &[ValueId], op: &Op| -> TypeRcMention {
            let mut m = op_result_mention(op);
            for &a in args {
                if let Some(v) = func.values.get(a) {
                    m.merge(type_rc_mentions(types, v.ty));
                }
            }
            m
        };
        match &op.kind {
            OpKind::Const(tree) => {
                if const_tree_mentions_static(tree) {
                    summary.mark_escape_and_observe(&op_result_mention(op));
                }
            }
            OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                if let Some(v) = func.values.get(*base) {
                    if is_rc_or_arc_ty(types, v.ty) {
                        summary.escapes_globally.insert(v.ty);
                        summary.observes_rc.insert(v.ty);
                    }
                }
            }
            OpKind::Aggregate { ty, .. } => {
                if is_rc_or_arc_ty(types, *ty) {
                    summary.escapes_globally.insert(*ty);
                    summary.observes_rc.insert(*ty);
                }
            }
            OpKind::BorrowView { root, path, .. } => {
                if let Some(rc_ty) = path_projects_into_rc(func, root, path, types) {
                    summary.escapes_globally.insert(rc_ty);
                    summary.observes_rc.insert(rc_ty);
                }
            }
            OpKind::RawView { root, path, .. } => {
                if let Some(rc_ty) = path_projects_into_rc(func, root, path, types) {
                    summary.escapes_globally.insert(rc_ty);
                    summary.observes_rc.insert(rc_ty);
                }
                if let Some(pt) = resolve_drop_place_ty(func, root, path, types) {
                    summary.mark_escape_and_observe(&type_rc_mentions(types, pt));
                }
                summary.mark_escape_and_observe(&op_result_mention(op));
            }
            OpKind::Cast { kind, from, to, .. } => {
                if !matches!(
                    kind,
                    CastKind::Subtype
                        | CastKind::IntToInt
                        | CastKind::IntToFloat
                        | CastKind::FloatToInt
                        | CastKind::FloatToFloat
                ) {
                    let mut m = type_rc_mentions(types, *from);
                    m.merge(type_rc_mentions(types, *to));
                    summary.mark_escape_and_observe(&m);
                }
            }
            OpKind::Intrinsic { args, .. } | OpKind::Host { args, .. } => {
                summary.mark_escape_and_observe(&args_and_res_mention(args, op));
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => {}
                DropGlue::Direct(target) => {
                    if let Some(place_ty) = resolve_drop_place_ty(func, root, path, types) {
                        if self.collect_pure_drop_rc_types(types, place_ty).is_some() {
                            return;
                        }
                        let mention = type_rc_mentions(types, place_ty);
                        let target_name = interns.str(target.link_name);
                        if let Some(s) = target_name {
                            if let Some(item) = self.table.get(s) {
                                if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic()
                                {
                                    if item.jir.interns().is_some_and(|di| {
                                        self.collect_pure_drop_rc_types(&di.types, ty).is_some()
                                    }) {
                                        return;
                                    }
                                }
                            }
                            if let Some((k, Ok(_))) = funcs.get_key_value(s) {
                                if self.table.get(s).and_then(|i| i.jir.interns()).is_some() {
                                    deps.push((k.clone(), mention));
                                    return;
                                }
                            }
                        }
                        summary.mark_escape_and_observe(&mention);
                    } else {
                        summary.escapes_all = true;
                        summary.observes_all = true;
                    }
                }
                DropGlue::Dynamic => {
                    if !self.is_noop_dyn_drop_place(func, root, path, types) {
                        summary.escapes_all = true;
                        summary.observes_all = true;
                    }
                }
            },
            OpKind::NativeVec(nv) => {
                let mut buf = [ValueId(0); 3];
                let args = nv.action.args_buf(&mut buf);
                let call_mention = args_and_res_mention(args, op);
                let semantic = CallSemantic::Standard(nv.action.std_op());
                self.scan_call_rc_effects(
                    func,
                    &RCallee::Nop,
                    args,
                    &semantic,
                    call_mention,
                    interns,
                    types,
                    funcs,
                    summary,
                    deps,
                );
            }
            OpKind::SoaVec(soa) => {
                let mut buf = [ValueId(0); 3];
                let args = soa.action.args_buf(&mut buf);
                let call_mention = args_and_res_mention(args, op);
                if let Some(std_op) = soa.action.std_op() {
                    let semantic = CallSemantic::Standard(std_op);
                    self.scan_call_rc_effects(
                        func,
                        &RCallee::Nop,
                        args,
                        &semantic,
                        call_mention,
                        interns,
                        types,
                        funcs,
                        summary,
                        deps,
                    );
                } else {
                    summary.mark_escape_and_observe(&call_mention);
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                let call_mention = args_and_res_mention(args, op);
                self.scan_call_rc_effects(
                    func,
                    callee,
                    args,
                    semantic,
                    call_mention,
                    interns,
                    types,
                    funcs,
                    summary,
                    deps,
                );
            }
            _ => {}
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "call-level RC effect scan threads callee, args, type mentions, callee map, and output accumulators"
    )]
    fn scan_call_rc_effects<S>(
        &self,
        func: &Func,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
        call_mention: TypeRcMention,
        interns: &Interns,
        types: &TypeTable,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        summary: &mut RcFuncSummary,
        deps: &mut Vec<(JsName, TypeRcMention)>,
    ) {
        if semantic.is_host() || matches!(semantic, CallSemantic::RawParts) {
            summary.mark_escape_and_observe(&call_mention);
            return;
        }
        let direct_name = match callee {
            RCallee::Direct { link_name, .. } => interns.str(*link_name),
            _ => None,
        };
        let std_op = match semantic {
            CallSemantic::Standard(s) => Some(*s),
            CallSemantic::Ordinary => {
                direct_name
                    .and_then(|s| self.table.get(s))
                    .and_then(|item| match item.jir.semantic() {
                        Some(BodySemantic::Standard(s)) => Some(s),
                        _ => None,
                    })
            }
            CallSemantic::Host(_) | CallSemantic::GlobalAllocator | CallSemantic::RawParts => None,
        };
        if let Some(std_op) = std_op {
            match classify_rc_std_op(std_op) {
                RcStdOpEffect::PureNonEscaping => return,
                RcStdOpEffect::DropNonEscaping => {
                    let arg0_pure = args
                        .first()
                        .and_then(|&a| func.values.get(a))
                        .and_then(|v| {
                            let t = types.pointee(v.ty).unwrap_or(v.ty);
                            self.collect_pure_drop_rc_types(types, t)
                        })
                        .is_some();
                    if !arg0_pure {
                        summary.mark_escape_and_observe(&call_mention);
                    }
                    return;
                }
                RcStdOpEffect::ObservesRcNonEscaping { may_drop_arg0 } => {
                    let drop_ok = !may_drop_arg0
                        || args
                            .first()
                            .and_then(|&a| func.values.get(a))
                            .and_then(|v| {
                                let t = types.pointee(v.ty).unwrap_or(v.ty);
                                self.collect_pure_drop_rc_types(types, t)
                            })
                            .is_some();
                    if drop_ok {
                        summary.mark_observe(&call_mention);
                    } else {
                        summary.mark_escape_and_observe(&call_mention);
                    }
                    return;
                }
                RcStdOpEffect::MakeMutNonEscaping => {
                    summary.mark_observe(&call_mention);
                    if let Some(s) = direct_name {
                        if let Some(item) = self.table.get(s) {
                            for ref_name in &item.refs {
                                let Some(ref_item) = self.table.get(ref_name) else {
                                    continue;
                                };
                                if ref_item.kind != ItemKind::Fn
                                    || ref_item.jir.semantic() != Some(BodySemantic::Ordinary)
                                {
                                    continue;
                                }
                                let mut ref_mention = TypeRcMention::default();
                                if let (Some(sig), Some(ri)) =
                                    (ref_item.jir.fn_signature(), ref_item.jir.interns())
                                {
                                    for &ty in
                                        sig.arguments.iter().chain(std::iter::once(&sig.result))
                                    {
                                        ref_mention.merge(type_rc_mentions(&ri.types, ty));
                                    }
                                } else {
                                    ref_mention.wildcard = true;
                                }
                                if ref_mention.is_empty() {
                                    continue;
                                }
                                if funcs.get(ref_name).is_some_and(Result::is_ok)
                                    && self
                                        .table
                                        .get(ref_name)
                                        .and_then(|i| i.jir.interns())
                                        .is_some()
                                {
                                    deps.push((ref_name.clone(), ref_mention));
                                } else {
                                    summary.mark_escape_and_observe(&ref_mention);
                                }
                            }
                        }
                    }
                    return;
                }
                RcStdOpEffect::MayEscapeAndObserve => {
                    summary.mark_escape_and_observe(&call_mention);
                    return;
                }
            }
        }
        match callee {
            RCallee::Nop => {}
            RCallee::Runtime {
                member,
                sysroot: true,
            } if interns.str(*member).is_some_and(is_pure_runtime_member) => {}
            RCallee::Direct { .. } => {
                if let Some(s) = direct_name {
                    if let Some((k, Ok(_))) = funcs.get_key_value(s) {
                        if self.table.get(s).and_then(|i| i.jir.interns()).is_some() {
                            deps.push((k.clone(), call_mention));
                            return;
                        }
                    }
                }
                summary.mark_escape_and_observe(&call_mention);
            }
            _ => {
                summary.mark_escape_and_observe(&call_mention);
            }
        }
    }

    fn op_observed_rcs_for_region(
        &self,
        func: &Func,
        op: &Op,
        interns: &Interns,
        summaries: &BTreeMap<JsName, RcFuncSummary>,
        region_closed_rcs: &BTreeSet<TypeId>,
    ) -> BTreeSet<TypeId> {
        let types = &interns.types;
        let mut out = BTreeSet::new();
        let collect_filtered = |mention: &TypeRcMention, out: &mut BTreeSet<TypeId>| {
            if mention.wildcard {
                out.extend(region_closed_rcs.iter().copied());
            } else {
                for r in &mention.rcs {
                    if region_closed_rcs.contains(r) {
                        out.insert(*r);
                    }
                }
            }
        };
        let args_and_res_mention = |args: &[ValueId], op: &Op| -> TypeRcMention {
            let mut m = op
                .result
                .and_then(|r| func.values.get(r))
                .map(|v| type_rc_mentions(types, v.ty))
                .unwrap_or_default();
            for &a in args {
                if let Some(v) = func.values.get(a) {
                    m.merge(type_rc_mentions(types, v.ty));
                }
            }
            m
        };
        match &op.kind {
            OpKind::NativeVec(nv) => {
                let mut buf = [ValueId(0); 3];
                let args = nv.action.args_buf(&mut buf);
                let call_mention = args_and_res_mention(args, op);
                match classify_rc_std_op(nv.action.std_op()) {
                    RcStdOpEffect::PureNonEscaping => return out,
                    RcStdOpEffect::DropNonEscaping => {
                        let arg0_pure = nv.meta.drop_is_noop
                            || args
                                .first()
                                .and_then(|&a| func.values.get(a))
                                .and_then(|v| {
                                    let t = types.pointee(v.ty).unwrap_or(v.ty);
                                    self.collect_pure_drop_rc_types(types, t)
                                })
                                .is_some();
                        if !arg0_pure {
                            collect_filtered(&call_mention, &mut out);
                        }
                        return out;
                    }
                    RcStdOpEffect::ObservesRcNonEscaping { .. }
                    | RcStdOpEffect::MakeMutNonEscaping
                    | RcStdOpEffect::MayEscapeAndObserve => {
                        collect_filtered(&call_mention, &mut out);
                        return out;
                    }
                }
            }
            OpKind::SoaVec(soa) => {
                let mut buf = [ValueId(0); 3];
                let args = soa.action.args_buf(&mut buf);
                let call_mention = args_and_res_mention(args, op);
                match soa.action.std_op().map(classify_rc_std_op) {
                    // Every committed SoA element type is drop-free (enforced by `SoaPlan`).
                    Some(RcStdOpEffect::PureNonEscaping | RcStdOpEffect::DropNonEscaping) => {
                        return out;
                    }
                    Some(
                        RcStdOpEffect::ObservesRcNonEscaping { .. }
                        | RcStdOpEffect::MakeMutNonEscaping
                        | RcStdOpEffect::MayEscapeAndObserve,
                    )
                    | None => {
                        collect_filtered(&call_mention, &mut out);
                        return out;
                    }
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                let call_mention = args_and_res_mention(args, op);
                if semantic.is_host() || matches!(semantic, CallSemantic::RawParts) {
                    collect_filtered(&call_mention, &mut out);
                    return out;
                }
                let direct_name = match callee {
                    RCallee::Direct { link_name, .. } => interns.str(*link_name),
                    _ => None,
                };
                let std_op =
                    match semantic {
                        CallSemantic::Standard(s) => Some(*s),
                        CallSemantic::Ordinary => direct_name
                            .and_then(|s| self.table.get(s))
                            .and_then(|item| match item.jir.semantic() {
                                Some(BodySemantic::Standard(s)) => Some(s),
                                _ => None,
                            }),
                        CallSemantic::Host(_)
                        | CallSemantic::GlobalAllocator
                        | CallSemantic::RawParts => None,
                    };
                if let Some(std_op) = std_op {
                    match classify_rc_std_op(std_op) {
                        RcStdOpEffect::PureNonEscaping => return out,
                        RcStdOpEffect::DropNonEscaping => {
                            let arg0_pure = args
                                .first()
                                .and_then(|&a| func.values.get(a))
                                .and_then(|v| {
                                    let t = types.pointee(v.ty).unwrap_or(v.ty);
                                    self.collect_pure_drop_rc_types(types, t)
                                })
                                .is_some();
                            if !arg0_pure {
                                collect_filtered(&call_mention, &mut out);
                            }
                            return out;
                        }
                        RcStdOpEffect::ObservesRcNonEscaping { .. }
                        | RcStdOpEffect::MakeMutNonEscaping
                        | RcStdOpEffect::MayEscapeAndObserve => {
                            collect_filtered(&call_mention, &mut out);
                            return out;
                        }
                    }
                }
                match callee {
                    RCallee::Nop => {}
                    RCallee::Runtime {
                        member,
                        sysroot: true,
                    } if interns.str(*member).is_some_and(is_pure_runtime_member) => {}
                    RCallee::Direct { .. } => {
                        if let Some(s) = direct_name {
                            if let Some(cs) = summaries.get(s) {
                                for r in &cs.observes_rc {
                                    if region_closed_rcs.contains(r) {
                                        out.insert(*r);
                                    }
                                }
                                if cs.observes_all {
                                    collect_filtered(&call_mention, &mut out);
                                }
                                return out;
                            }
                        }
                        collect_filtered(&call_mention, &mut out);
                    }
                    _ => collect_filtered(&call_mention, &mut out),
                }
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => {}
                DropGlue::Direct(target) => {
                    if let Some(place_ty) = resolve_drop_place_ty(func, root, path, types) {
                        if self.collect_pure_drop_rc_types(types, place_ty).is_some() {
                            return out;
                        }
                        let mention = type_rc_mentions(types, place_ty);
                        if let Some(s) = interns.str(target.link_name) {
                            if let Some(cs) = summaries.get(s) {
                                for r in &cs.observes_rc {
                                    if region_closed_rcs.contains(r) {
                                        out.insert(*r);
                                    }
                                }
                                if cs.observes_all {
                                    collect_filtered(&mention, &mut out);
                                }
                                return out;
                            }
                        }
                        collect_filtered(&mention, &mut out);
                    } else {
                        out.extend(region_closed_rcs.iter().copied());
                    }
                }
                DropGlue::Dynamic => {
                    if !self.is_noop_dyn_drop_place(func, root, path, types) {
                        out.extend(region_closed_rcs.iter().copied());
                    }
                }
            },
            _ => {}
        }
        out
    }

    fn find_dead_region_rc_drops_in_func(
        &self,
        func: &Func,
        interns: &Interns,
        summaries: &BTreeMap<JsName, RcFuncSummary>,
        region_closed_rcs: &BTreeSet<TypeId>,
    ) -> Vec<(RBlockId, usize)> {
        let n_blocks = func.blocks.len();
        let mut live_in: Vec<BTreeSet<TypeId>> = vec![BTreeSet::new(); n_blocks];
        let mut live_out: Vec<BTreeSet<TypeId>> = vec![BTreeSet::new(); n_blocks];
        let block_obs: Vec<Vec<BTreeSet<TypeId>>> = func
            .blocks
            .iter()
            .map(|block| {
                block
                    .all_ops()
                    .map(|op| {
                        self.op_observed_rcs_for_region(
                            func,
                            op,
                            interns,
                            summaries,
                            region_closed_rcs,
                        )
                    })
                    .collect()
            })
            .collect();

        loop {
            let mut changed = false;
            for bi in (0..n_blocks).rev() {
                let bid = RBlockId(bi as u32);
                let mut out_set = BTreeSet::new();
                for (succ, _) in func.blocks[bid].term.edges() {
                    out_set.extend(live_in[succ.0 as usize].iter().copied());
                }
                let mut in_set = out_set.clone();
                for obs in &block_obs[bi] {
                    in_set.extend(obs.iter().copied());
                }
                if out_set != live_out[bi] || in_set != live_in[bi] {
                    live_out[bi] = out_set;
                    live_in[bi] = in_set;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            let mut cur_live = live_out[bi.0 as usize].clone();
            let ops: Vec<&Op> = block.all_ops().collect();
            for oi in (0..ops.len()).rev() {
                let op = ops[oi];
                if let OpKind::Drop { root, path, glue } = &op.kind {
                    if !matches!(glue, DropGlue::None) {
                        if let Some(place_ty) =
                            resolve_drop_place_ty(func, root, path, &interns.types)
                        {
                            if let Some(drop_rcs) =
                                self.collect_pure_drop_rc_types(&interns.types, place_ty)
                            {
                                if !drop_rcs.is_empty()
                                    && drop_rcs.is_subset(region_closed_rcs)
                                    && drop_rcs.is_disjoint(&cur_live)
                                {
                                    to_clear.push((bi, oi));
                                }
                            }
                        }
                    }
                }
                cur_live.extend(block_obs[bi.0 as usize][oi].iter().copied());
            }
        }
        to_clear
    }

    /// Pass 3c: elides `OpKind::Drop` on a native JS `Vec<T, Global>` when every path to the drop
    /// is dominated either by a check proving `len == 0` (`NativeVecLen == 0` /
    /// `NativeVecIsEmpty` / `.len == 0`) or by a fresh empty `Vec::new()` /
    /// `Vec::with_capacity(...)`, with no intervening mutation, mutable borrow, or raw-pointer
    /// alias on that path.
    fn elide_empty_native_vec_drops<S: FuncStage>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        metas: &BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta>,
        modified: &mut BTreeSet<JsName>,
        scope: Option<PruneDropsScope<'_>>,
    ) {
        if !self.nvec {
            return;
        }
        let skip_non_mutate = scope.is_some_and(|sc| sc.skip_non_mutate_drop_rewrites);
        for (name, res) in funcs.iter_mut() {
            let Ok(func) = res else { continue };
            if skip_non_mutate && scope.is_some_and(|sc| !sc.mutate.contains(name)) {
                continue;
            }
            if metas.get(name).is_some_and(|m| !m.has_non_none_drop) {
                continue;
            }
            let Some(interns) = self.table.get(name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let to_clear = self.find_empty_native_vec_drops_in_func(func, interns);
            if to_clear.is_empty() {
                continue;
            }
            if let Some((verified, ())) = verify_mutated_func(func, Some(interns), |candidate| {
                for (bi, oi) in to_clear {
                    if let Some(mut op) = candidate.blocks[bi].op_mut(oi) {
                        if let Some(ThrowingOpMut::Drop { glue, .. }) = op.as_throwing_mut() {
                            *glue = DropGlue::None;
                        }
                    }
                }
                Some(())
            }) {
                *func = verified;
                modified.insert(name.clone());
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dominance- and mutation-checked empty NativeVec drop_glue pruner covering len==0 guards and fresh Vec::new()"
    )]
    fn find_empty_native_vec_drops_in_func(
        &self,
        func: &Func,
        interns: &Interns,
    ) -> Vec<(RBlockId, usize)> {
        let table = &interns.types;
        // Fast scan: find candidate direct `OpKind::Drop` sites on native JS `Vec<T, Global>`
        // places with static field/downcast paths (no `Deref`, no dynamic `Index`, no union).
        let mut candidates: Vec<(RBlockId, usize, Root, Vec<Proj>, TypeId)> = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                let OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(_),
                } = &op.kind
                else {
                    continue;
                };
                if !path
                    .iter()
                    .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }))
                {
                    continue;
                }
                let Some(vec_ty) = resolve_drop_place_ty(func, root, path, table) else {
                    continue;
                };
                if !crate::analysis::heap::is_direct_global_vec_ty(table, vec_ty)
                    || !self.heap.is_native_vec_ty(table, vec_ty)
                {
                    continue;
                }
                // Reject crossing any union or transparent union along the projection path.
                let Some(mut cur_ty) = func.root_ty(*root) else {
                    continue;
                };
                let mut path_ok = !table.crosses_transparent_union(cur_ty)
                    && !matches!(
                        table.get(table.peeled(cur_ty)).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    );
                if path_ok {
                    for step in path {
                        if let Proj::Field { ty, .. } = *step {
                            cur_ty = ty;
                            if table.crosses_transparent_union(cur_ty)
                                || matches!(
                                    table.get(table.peeled(cur_ty)).map(|d| &d.kind),
                                    Some(TypeKind::Adt {
                                        kind: AdtKind::Union { .. },
                                        ..
                                    })
                                )
                            {
                                path_ok = false;
                                break;
                            }
                        }
                    }
                }
                if !path_ok {
                    continue;
                }
                candidates.push((bi, oi, *root, path.clone(), vec_ty));
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }

        let cfg = Cfg::of(func);
        let def_use = DefUse::of(func);

        // Peel pure `Copy`/`Move` chains on SSA values.
        let peel_val = |mut v: ValueId| -> ValueId {
            for _ in 0..8 {
                match def_use.def_kind(func, v) {
                    Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                    _ => break,
                }
            }
            v
        };

        let same_root = |a: Root, b: Root| -> bool {
            match (a, b) {
                (Root::Cell(ca), Root::Cell(cb)) => ca == cb,
                (Root::Value(va), Root::Value(vb)) => peel_val(va) == peel_val(vb),
                _ => false,
            }
        };

        // Check whether `v` is a constant scalar 0 or 1.
        let const_u128 = |v: ValueId| -> Option<u128> {
            match def_use.def_kind(func, peel_val(v)) {
                Some(OpKind::Const(ConstTree::Scalar { bits, .. })) => Some(*bits),
                _ => None,
            }
        };

        // Match a `(Root, &[Proj])` place produced by a `BorrowView` or `Field`/`CellLoad` chain.
        let match_val_to_place =
            |mut v: ValueId, target_root: Root, target_path: &[Proj]| -> bool {
                let mut rev_fields: Vec<(Option<u32>, u32)> = Vec::new();
                for _ in 0..8 {
                    v = peel_val(v);
                    if let Root::Value(tv) = target_root {
                        if v == peel_val(tv) {
                            break;
                        }
                    }
                    match def_use.def_kind(func, v) {
                        Some(OpKind::Field {
                            base,
                            variant,
                            field,
                        }) => {
                            rev_fields.push((*variant, *field));
                            v = *base;
                        }
                        Some(OpKind::CellLoad(c)) if target_root == Root::Cell(*c) => {
                            break;
                        }
                        _ => return false,
                    }
                }
                rev_fields.reverse();
                let mut expected: Vec<(Option<u32>, u32)> = Vec::new();
                let mut cur_var: Option<u32> = None;
                for step in target_path {
                    match *step {
                        Proj::Downcast { variant, .. } => cur_var = Some(variant),
                        Proj::Field { field, .. } => {
                            expected.push((cur_var.take(), field));
                        }
                        _ => return false,
                    }
                }
                rev_fields == expected
            };

        let match_ref_to_place = |ptr_v: ValueId,
                                  target_root: Root,
                                  target_path: &[Proj]|
         -> bool {
            let p = peel_val(ptr_v);
            match def_use.def_kind(func, p) {
                Some(OpKind::BorrowView {
                    root,
                    path,
                    mutable: false,
                }) if same_root(*root, target_root) && path.as_slice() == target_path => true,
                Some(OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    mutable: false,
                }) if path.is_empty() && match_val_to_place(*base, target_root, target_path) => {
                    true
                }
                _ => false,
            }
        };

        // Determine if an op proves `len == 0` (either as `len` integer or `is_empty` bool) for
        // `(target_root, target_path, vec_ty)`.
        enum LenCheckKind {
            /// Value equals `0` iff the Vec is empty.
            LenVal,
            /// Value is non-zero (`true`) iff the Vec is empty.
            IsEmptyBool,
        }
        let classify_len_obs = |op: &Op,
                                target_root: Root,
                                target_path: &[Proj],
                                vec_ty: TypeId|
         -> Option<LenCheckKind> {
            match &op.kind {
                OpKind::Call {
                    args,
                    semantic: CallSemantic::Standard(StandardOperation::VecLen),
                    ..
                } if args.len() == 1 && match_ref_to_place(args[0], target_root, target_path) => {
                    Some(LenCheckKind::LenVal)
                }
                OpKind::Call {
                    args,
                    semantic: CallSemantic::Standard(StandardOperation::VecIsEmpty),
                    ..
                } if args.len() == 1 && match_ref_to_place(args[0], target_root, target_path) => {
                    Some(LenCheckKind::IsEmptyBool)
                }
                OpKind::NativeVec(nv) => match nv.action {
                    mires_jir_ssa::repr::NativeVecAction::Len { vec }
                        if match_ref_to_place(vec, target_root, target_path) =>
                    {
                        Some(LenCheckKind::LenVal)
                    }
                    mires_jir_ssa::repr::NativeVecAction::IsEmpty { vec }
                        if match_ref_to_place(vec, target_root, target_path) =>
                    {
                        Some(LenCheckKind::IsEmptyBool)
                    }
                    _ => None,
                },
                OpKind::Field { base, field, .. }
                    if crate::analysis::heap::is_vec_len_field(table, interns, vec_ty, *field)
                        && match_val_to_place(*base, target_root, target_path) =>
                {
                    Some(LenCheckKind::LenVal)
                }
                OpKind::Deref(ptr) => {
                    let p = peel_val(*ptr);
                    if let Some(OpKind::BorrowView {
                        root,
                        path,
                        mutable: false,
                    }) = def_use.def_kind(func, p)
                    {
                        if same_root(*root, target_root)
                            && path.len() == target_path.len() + 1
                            && &path[..target_path.len()] == target_path
                            && matches!(
                                path.last(),
                                Some(Proj::Field { field, .. })
                                    if crate::analysis::heap::is_vec_len_field(
                                        table, interns, vec_ty, *field
                                    )
                            )
                        {
                            return Some(LenCheckKind::LenVal);
                        }
                    }
                    None
                }
                _ => None,
            }
        };

        // Determine if an SSA value represents a freshly constructed empty `Vec` (`Vec::new()` /
        // `Vec::with_capacity(_)` / `Aggregate` with `len == 0`).
        let is_fresh_empty_vec_val = |v: ValueId, vec_ty: TypeId| -> bool {
            let pv = peel_val(v);
            match def_use.def_kind(func, pv) {
                Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::NativeVecNew
                            | StandardOperation::NativeVecWithCapacity,
                        ),
                    ..
                }) => true,
                Some(OpKind::NativeVec(nv))
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::New
                            | mires_jir_ssa::repr::NativeVecAction::WithCapacity { .. }
                    ) =>
                {
                    true
                }
                Some(OpKind::SoaVec(soa))
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::New
                            | mires_jir_ssa::repr::SoaVecAction::WithCapacity { .. }
                    ) =>
                {
                    true
                }
                Some(OpKind::Aggregate {
                    ty,
                    active_field: None,
                    fields,
                    ..
                }) if table.peeled(*ty) == table.peeled(vec_ty) => {
                    fields.iter().enumerate().any(|(fi, &fv)| {
                        crate::analysis::heap::is_vec_len_field(table, interns, vec_ty, fi as u32)
                            && const_u128(fv) == Some(0)
                    })
                }
                _ => false,
            }
        };

        // Given `scrut` tested in `chk_bb`'s `Switch`, determine whether `scrut` proves
        // `(target_root, target_path)` is empty on a specific `case_is_empty` polarity:
        // returns `Some((obs_bb, obs_oi, zero_means_empty))` where `zero_means_empty == true`
        // means `scrut == 0` implies empty, and `false` means `scrut != 0` implies empty.
        let resolve_empty_scrut = |scrut: ValueId,
                                   target_root: Root,
                                   target_path: &[Proj],
                                   vec_ty: TypeId|
         -> Option<(RBlockId, usize, bool)> {
            let s = peel_val(scrut);
            let (s_bb, s_oi) = def_use.def_site(s)?;
            let s_op = func.blocks[s_bb].op(s_oi)?;
            if let Some(kind) = classify_len_obs(s_op, target_root, target_path, vec_ty) {
                return Some((s_bb, s_oi, matches!(kind, LenCheckKind::LenVal)));
            }
            match &s_op.kind {
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ..
                } => {
                    let iv = peel_val(*v);
                    let (i_bb, i_oi) = def_use.def_site(iv)?;
                    let i_op = func.blocks[i_bb].op(i_oi)?;
                    if matches!(
                        classify_len_obs(i_op, target_root, target_path, vec_ty),
                        Some(LenCheckKind::IsEmptyBool)
                    ) {
                        return Some((i_bb, i_oi, true));
                    }
                    None
                }
                OpKind::Binary { op: bin, l, r, ty } => {
                    let is_unsigned = matches!(table.int_info(*ty), Some((false, _)));
                    let check_pair = |val: ValueId, cst: ValueId, flipped: bool| {
                        if const_u128(cst) != Some(0) {
                            return None;
                        }
                        let pv = peel_val(val);
                        let (v_bb, v_oi) = def_use.def_site(pv)?;
                        let v_op = func.blocks[v_bb].op(v_oi)?;
                        let LenCheckKind::LenVal =
                            classify_len_obs(v_op, target_root, target_path, vec_ty)?
                        else {
                            return None;
                        };
                        let eff_bin = if flipped { flip_cmp(*bin) } else { *bin };
                        // `eff_bin` compares `len <op> 0`:
                        match eff_bin {
                            BinaryOp::Eq => Some((v_bb, v_oi, false)), // `len == 0` -> non-zero(true) means empty
                            BinaryOp::Ne => Some((v_bb, v_oi, true)), // `len != 0` -> zero(false) means empty
                            BinaryOp::Le if is_unsigned => Some((v_bb, v_oi, false)), // `len <= 0` -> true means empty
                            BinaryOp::Gt if is_unsigned => Some((v_bb, v_oi, true)), // `len > 0` -> false means empty
                            _ => None,
                        }
                    };
                    check_pair(*l, *r, false).or_else(|| check_pair(*r, *l, true))
                }
                _ => None,
            }
        };

        // Check that `target_root` has ZERO `RawView`s anywhere in `func`, and ZERO mutable
        // borrows (`BorrowView { mutable: true }`) that can escape across blocks or remain live.
        let root_has_safe_alias_discipline = |target_root: Root| -> bool {
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::RawView { root, .. } if same_root(*root, target_root) => {
                            return false;
                        }
                        OpKind::BorrowView {
                            root,
                            mutable: true,
                            ..
                        } if same_root(*root, target_root) => {
                            // Allow `&mut root` ONLY if every use of its result is a direct
                            // argument to a `Call` / `Intrinsic` or `StoreThrough` / `Deref`
                            // (never stored in a cell/aggregate/pointer or returned/passed across
                            // block parameters), so Rust's non-escaping borrow ends before any
                            // subsequent `&self` `len`/`is_empty` check.
                            let Some(bres) = op.result else {
                                return false;
                            };
                            for use_block in &func.blocks {
                                for use_op in use_block.all_ops() {
                                    let mut used = false;
                                    use_op.kind.for_each_use(|u| {
                                        if u == bres {
                                            used = true;
                                        }
                                    });
                                    if !used {
                                        continue;
                                    }
                                    let safe_use = matches!(
                                        &use_op.kind,
                                        OpKind::Call { .. }
                                            | OpKind::NativeVec(_)
                                            | OpKind::SoaVec(_)
                                            | OpKind::Deref(_)
                                            | OpKind::Drop {
                                                glue: DropGlue::None,
                                                ..
                                            }
                                    ) || matches!(
                                        &use_op.kind,
                                        OpKind::StoreThrough { ptr, v } if *ptr == bres && *v != bres
                                    );
                                    if !safe_use {
                                        return false;
                                    }
                                }
                                let mut term_used = false;
                                use_block.term.for_each_use(|u| {
                                    if u == bres {
                                        term_used = true;
                                    }
                                });
                                if term_used {
                                    return false;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            true
        };

        // Check that NO op strictly between `(start_bb, start_after_oi)` and `(drop_bb, drop_oi)`
        // along ANY CFG path can mutate `(target_root, target_path)`.
        let path_is_mutation_free = |start_bb: RBlockId,
                                     start_after_oi: Option<usize>,
                                     drop_bb: RBlockId,
                                     drop_oi: usize,
                                     target_root: Root,
                                     target_path: &[Proj]|
         -> bool {
            if !cfg.doms.dominates(start_bb, drop_bb) {
                return false;
            }
            // Collect all blocks on any path from `start_bb` to `drop_bb`.
            let mut on_path: BTreeSet<RBlockId> = BTreeSet::new();
            let mut work: Vec<RBlockId> = Vec::new();
            if drop_bb != start_bb {
                on_path.insert(drop_bb);
                work.push(drop_bb);
                while let Some(cur) = work.pop() {
                    for pred in cfg.reachable_preds(cur) {
                        if pred == start_bb {
                            continue;
                        }
                        if on_path.insert(pred) {
                            work.push(pred);
                        }
                    }
                }
            }

            let op_may_mutate_target = |op: &Op| -> bool {
                match &op.kind {
                    OpKind::CellStore { cell, .. } => target_root == Root::Cell(*cell),
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        same_root(Root::Value(*base), target_root)
                    }
                    OpKind::BorrowView {
                        root,
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView { root, .. } => same_root(*root, target_root),
                    OpKind::CellLoad(c) if target_root == Root::Cell(*c) => {
                        // A `CellLoad` is safe only if its result is NOT passed to a mutating op,
                        // mutable borrow, call, or drop targeting `target_path` (e.g. moving a
                        // sibling field `f.value` out of `f` while `f.issues` is dropped).
                        let Some(res) = op.result else {
                            return true;
                        };
                        let first_field = target_path.iter().find_map(|p| match *p {
                            Proj::Field { field, .. } => Some(field),
                            _ => None,
                        });
                        for b in &func.blocks {
                            for uop in b.all_ops() {
                                let mut used = false;
                                uop.kind.for_each_use(|u| {
                                    if u == res {
                                        used = true;
                                    }
                                });
                                if !used {
                                    continue;
                                }
                                let ok = match &uop.kind {
                                    OpKind::Field { base, field, .. } if *base == res => {
                                        first_field.is_some_and(|tf| *field != tf)
                                    }
                                    OpKind::Discriminant(base) if *base == res => true,
                                    OpKind::Drop {
                                        root: Root::Value(v),
                                        path,
                                        glue: DropGlue::None,
                                    } if *v == res && path.is_empty() => true,
                                    _ => false,
                                };
                                if !ok {
                                    return true;
                                }
                            }
                        }
                        false
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecLen
                                | StandardOperation::VecIsEmpty
                                | StandardOperation::VecCapacity
                                | StandardOperation::NativeVecCapacity,
                            ),
                        ..
                    } => false,
                    OpKind::Call { args, .. } | OpKind::Intrinsic { args, .. } => args.iter().any(
                        |&a| matches!(target_root, Root::Value(tv) if peel_val(a) == peel_val(tv)),
                    ),
                    OpKind::NativeVec(nv) => {
                        if matches!(
                            nv.action,
                            mires_jir_ssa::repr::NativeVecAction::Len { .. }
                                | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                                | mires_jir_ssa::repr::NativeVecAction::Capacity { .. }
                        ) {
                            false
                        } else {
                            let mut hits = false;
                            nv.action.for_each_use(|a| {
                                if matches!(target_root, Root::Value(tv) if peel_val(a) == peel_val(tv))
                                {
                                    hits = true;
                                }
                            });
                            hits
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if matches!(
                            soa.action,
                            mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                                | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
                        ) {
                            false
                        } else {
                            let mut hits = false;
                            soa.action.for_each_use(|a| {
                                if matches!(target_root, Root::Value(tv) if peel_val(a) == peel_val(tv))
                                {
                                    hits = true;
                                }
                            });
                            hits
                        }
                    }
                    OpKind::Host { .. } => true,
                    OpKind::Drop {
                        root,
                        glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                        ..
                    } => same_root(*root, target_root),
                    _ => false,
                }
            };

            // Check `start_bb` (from `start_after_oi + 1` up to `drop_oi` if same block, else end).
            let start_lo = start_after_oi.map_or(0, |i| i + 1);
            let start_hi = if start_bb == drop_bb {
                if start_lo > drop_oi {
                    return false;
                }
                drop_oi
            } else {
                func.blocks[start_bb].op_count()
            };
            for oi in start_lo..start_hi {
                if let Some(op) = func.blocks[start_bb].op(oi) {
                    if op_may_mutate_target(op) {
                        return false;
                    }
                }
            }
            for &bb in &on_path {
                let hi = if bb == drop_bb {
                    drop_oi
                } else {
                    func.blocks[bb].op_count()
                };
                for oi in 0..hi {
                    if let Some(op) = func.blocks[bb].op(oi) {
                        if op_may_mutate_target(op) {
                            return false;
                        }
                    }
                }
            }
            true
        };

        let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
        for (drop_bb, drop_oi, root, path, vec_ty) in candidates {
            if !cfg.doms.is_reachable(drop_bb) || !root_has_safe_alias_discipline(root) {
                continue;
            }

            // Proof A: Dominated by a `len == 0` / `is_empty()` branch edge `chk_bb -> empty_succ`.
            let mut proven_empty = false;
            let mut cur_dom = drop_bb;
            for _ in 0..func.blocks.len() {
                let preds: Vec<RBlockId> = cfg.reachable_preds(cur_dom).collect();
                if preds.len() == 1 {
                    let chk_bb = preds[0];
                    if let RTerm::Switch {
                        scrut,
                        cases,
                        default,
                        ..
                    } = &func.blocks[chk_bb].term
                    {
                        if let Some((obs_bb, obs_oi, zero_means_empty)) =
                            resolve_empty_scrut(*scrut, root, &path, vec_ty)
                        {
                            // Verify `chk_bb` routes ONLY the empty-proving branch to `cur_dom`.
                            let branch_proves_empty = if zero_means_empty {
                                // `scrut == 0` implies empty: `cur_dom` must be reached ONLY via
                                // `case 0` (never via default or any non-zero case).
                                cases
                                    .iter()
                                    .any(|c| c.value == 0 && c.target.block == cur_dom)
                                    && cases
                                        .iter()
                                        .all(|c| c.value == 0 || c.target.block != cur_dom)
                                    && default.block != cur_dom
                            } else {
                                // `scrut != 0` implies empty: `cur_dom` must NOT be reached by
                                // `case 0`, and if `default.block == cur_dom` then `case 0` must
                                // exist and target a different block.
                                let has_zero_case_elsewhere = cases
                                    .iter()
                                    .any(|c| c.value == 0 && c.target.block != cur_dom);
                                let zero_case_not_here = cases
                                    .iter()
                                    .all(|c| c.value != 0 || c.target.block != cur_dom);
                                let reached_here = default.block == cur_dom
                                    || cases
                                        .iter()
                                        .any(|c| c.value != 0 && c.target.block == cur_dom);
                                reached_here
                                    && zero_case_not_here
                                    && (default.block != cur_dom || has_zero_case_elsewhere)
                            };
                            if branch_proves_empty
                                && path_is_mutation_free(
                                    obs_bb,
                                    Some(obs_oi),
                                    drop_bb,
                                    drop_oi,
                                    root,
                                    &path,
                                )
                            {
                                proven_empty = true;
                                break;
                            }
                        }
                    }
                }
                let Some(idom) = cfg.doms.idom[cur_dom] else {
                    break;
                };
                if idom == cur_dom {
                    break;
                }
                cur_dom = idom;
            }

            // Proof B: Freshly constructed empty `Vec::new()` / `Vec::with_capacity(...)` (or
            // single-store `CellStore` of one, or field inside a fresh `Aggregate` struct) with
            // zero mutations along every path to `(drop_bb, drop_oi)`.
            if !proven_empty {
                let fresh_origin: Option<(RBlockId, usize)> = match (root, path.as_slice()) {
                    (Root::Value(v), []) if is_fresh_empty_vec_val(v, vec_ty) => {
                        def_use.def_site(peel_val(v))
                    }
                    (Root::Value(v), [Proj::Field { field, .. }]) => {
                        let pv = peel_val(v);
                        match def_use.def_kind(func, pv) {
                            Some(OpKind::Aggregate {
                                active_field: None,
                                fields,
                                ..
                            }) if fields
                                .get(*field as usize)
                                .is_some_and(|&fv| is_fresh_empty_vec_val(fv, vec_ty)) =>
                            {
                                def_use.def_site(pv)
                            }
                            _ => None,
                        }
                    }
                    (Root::Cell(c), []) => {
                        // Single dominating `CellStore(c, empty_vec)`.
                        let mut store: Option<(RBlockId, usize, ValueId)> = None;
                        let mut multi = false;
                        for (bi, blk) in func.blocks.iter_enumerated() {
                            for (oi, op) in blk.plain_ops.iter().enumerate() {
                                if let OpKind::CellStore { cell, v } = op.kind {
                                    if cell == c {
                                        if store.is_some() {
                                            multi = true;
                                        } else {
                                            store = Some((bi, oi, v));
                                        }
                                    }
                                }
                            }
                        }
                        if !multi {
                            store.and_then(|(bi, oi, v)| {
                                is_fresh_empty_vec_val(v, vec_ty).then_some((bi, oi))
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((orig_bb, orig_oi)) = fresh_origin {
                    if path_is_mutation_free(orig_bb, Some(orig_oi), drop_bb, drop_oi, root, &path)
                    {
                        proven_empty = true;
                    }
                }
            }

            if proven_empty {
                to_clear.push((drop_bb, drop_oi));
            }
        }
        to_clear
    }

    fn prune_dead_drop_loops<S: FuncStage>(
        &self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        noop_funcs: &BTreeSet<JsName>,
        metas: &BTreeMap<JsName, crate::link::thin_lto::stage2::post_o_cache::PruneDropsFnMeta>,
        modified: &mut BTreeSet<JsName>,
        scope: Option<PruneDropsScope<'_>>,
    ) {
        let cyclic_work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let Ok(func) = res else { return None };
                if scope.is_some_and(|sc| !sc.mutate.contains(name)) {
                    return None;
                }
                if metas.get(name).is_some_and(|m| !m.has_cycle) {
                    return None;
                }
                let interns = self.table.get(name)?.jir.interns()?;
                Some((name, func.as_func(), interns))
            })
            .collect();
        if cyclic_work.is_empty() {
            return;
        }
        let check_one = |&(name, func, interns): &(&JsName, &Func, &Interns)| {
            self.find_prunable_dead_loop(func, interns, noop_funcs)
                .is_some()
                .then(|| name.clone())
        };
        let prunable_names: Vec<JsName> = if cyclic_work.len() > 8 && crate::par::num_threads() > 1
        {
            crate::par::map(&cyclic_work, check_one)
                .into_iter()
                .flatten()
                .collect()
        } else {
            cyclic_work.iter().filter_map(check_one).collect()
        };
        for name in prunable_names {
            let Some(interns) = self.table.get(&name).and_then(|i| i.jir.interns()) else {
                continue;
            };
            let Some(Ok(func)) = funcs.get_mut(&name) else {
                continue;
            };
            if let Some((verified, witnesses)) =
                verify_mutated_func(func, Some(interns), |candidate| {
                    if !self.prune_dead_drop_loops_in_func(candidate, interns, noop_funcs) {
                        return None;
                    }
                    let mut witnesses = Vec::new();
                    crate::opt::dce::run_with(
                        candidate,
                        &interns.types,
                        &crate::opt::dce::Options::default(),
                        &mut witnesses,
                    );
                    Some(witnesses)
                })
            {
                let witnesses_ok = !crate::opt::witness::enabled()
                    || witnesses.is_empty()
                    || crate::opt::witness::check_closed(&witnesses, &interns.types).is_ok();
                if witnesses_ok {
                    *func = verified;
                    modified.insert(name);
                }
            }
        }
    }

    fn prune_dead_drop_loops_in_func(
        &self,
        func: &mut Func,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
    ) -> bool {
        let mut any_changed = false;
        while let Some((header, exit_target, exit_args)) =
            self.find_prunable_dead_loop(func, interns, noop_funcs)
        {
            func.blocks[header].plain_ops.clear();
            func.blocks[header].term = RTerm::Goto(BlockTarget::new(exit_target, exit_args));
            if header != RBlockId(0) && !func.blocks[header].params.is_empty() {
                func.blocks[header].params.clear();
                clear_incoming_args_to(func, header);
            }
            let _ = crate::opt::dce::jump_thread::remove_unreachable_blocks(
                func,
                &crate::opt::dce::CfgCache::new(),
            );
            crate::opt::dce::cleanup::compact_values(func);
            any_changed = true;
        }
        any_changed
    }

    fn find_prunable_dead_loop(
        &self,
        func: &Func,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
    ) -> Option<(RBlockId, RBlockId, Vec<ValueId>)> {
        let cfg = Cfg::of(func);
        let def_use = DefUse::of(func);
        let mut headers: Vec<RBlockId> = Vec::new();
        for &b in &cfg.doms.rpo {
            let has_backedge = cfg
                .reachable_preds(b)
                .any(|pred| cfg.doms.dominates(b, pred));
            if has_backedge {
                headers.push(b);
            }
        }
        for header in headers {
            if let Some((exit_target, exit_args)) =
                self.check_dead_loop(func, interns, noop_funcs, &cfg, &def_use, header)
            {
                return Some((header, exit_target, exit_args));
            }
        }
        None
    }

    fn check_dead_loop(
        &self,
        func: &Func,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
        cfg: &Cfg,
        def_use: &DefUse,
        header: RBlockId,
    ) -> Option<(RBlockId, Vec<ValueId>)> {
        let loop_blocks = cfg.natural_loop(header);
        if !loop_blocks.contains(&header) {
            return None;
        }

        // 1. Reducibility: every block in `L \ {header}` may only be entered from inside `L`.
        for &b in &loop_blocks {
            if b != header && cfg.reachable_preds(b).any(|p| !loop_blocks.contains(&p)) {
                return None;
            }
        }

        // 2. No nested cycles inside `L \ {header}` (innermost dead loops peel first).
        if has_cycle_in_subset(cfg, &loop_blocks, header) {
            return None;
        }

        // 3. Collect all backedges into `header` from inside `L`.
        let mut backedges: Vec<(RBlockId, &[ValueId])> = Vec::new();
        for &b in &loop_blocks {
            for (target, args) in func.blocks[b].term.edges() {
                if target == header {
                    backedges.push((b, args));
                }
            }
        }
        if backedges.is_empty() {
            return None;
        }

        // 4. Every op in `L` must be strictly side-effect-free & non-trapping, and every
        //    terminator in `L` must be `Goto` or `Switch` with one unique exit `(E, exit_args)`.
        let mut unique_exit: Option<(RBlockId, Vec<ValueId>)> = None;
        let mut defs_in_loop: BTreeSet<ValueId> = BTreeSet::new();
        for &b in &loop_blocks {
            let block = &func.blocks[b];
            for (pos, &p) in block.params.iter().enumerate() {
                let entry_invariant = b == RBlockId(0)
                    && backedges
                        .iter()
                        .all(|(_, args)| args.get(pos).copied() == Some(p));
                if !entry_invariant {
                    defs_in_loop.insert(p);
                }
            }
            for op in &block.plain_ops {
                if !self.is_pure_loop_op(func, &op.kind, interns, noop_funcs) {
                    return None;
                }
                if let Some(res) = op.result {
                    defs_in_loop.insert(res);
                }
            }
            if !matches!(block.term, RTerm::Goto(_) | RTerm::Switch { .. }) {
                return None;
            }
            for (target, args) in block.term.edges() {
                if !loop_blocks.contains(&target) {
                    match &unique_exit {
                        None => unique_exit = Some((target, args.to_vec())),
                        Some((et, ea)) if *et == target && ea.as_slice() == args => {}
                        Some(_) => return None,
                    }
                }
            }
        }
        let (exit_target, exit_args) = unique_exit?;

        // 5. Exit args and all blocks outside `L` must not reference any value defined inside `L`.
        if exit_args.iter().any(|v| defs_in_loop.contains(v)) {
            return None;
        }
        for &b in &cfg.doms.rpo {
            if loop_blocks.contains(&b) {
                continue;
            }
            let mut escapes = false;
            func.blocks[b].for_each_use(|v| {
                if defs_in_loop.contains(&v) {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }

        // 6. Prove termination via a unit-step modular integer induction variable on `header`.
        let term_ctx = LoopTerminationCtx {
            header,
            loop_blocks: &loop_blocks,
            backedges: &backedges,
            defs_in_loop: &defs_in_loop,
            exit_target,
        };
        if !prove_unit_step_termination(func, interns, cfg, def_use, &term_ctx) {
            return None;
        }

        Some((exit_target, exit_args))
    }

    /// Strict purity predicate for operations inside an arbitrary function's dead loop body
    /// (forbids all memory/cell writes, asserts, div/rem, live drops, and non-noop calls).
    fn is_pure_loop_op(
        &self,
        func: &Func,
        kind: &OpKind,
        interns: &Interns,
        noop_funcs: &BTreeSet<JsName>,
    ) -> bool {
        match kind {
            OpKind::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
            OpKind::NativeMap(_) | OpKind::NativeRc(_) => false,
            OpKind::NativeVec(nv) => self.is_pure_std_op(nv.action.std_op()),
            OpKind::SoaVec(soa) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. } => true,
                _ => soa
                    .action
                    .std_op()
                    .is_some_and(|std_op| self.is_pure_std_op(std_op)),
            },
            OpKind::Intrinsic { name, .. } => {
                IntrinsicId::try_from_interns(interns, *name).is_some_and(is_pure_intrinsic)
            }
            OpKind::Drop { root, path, glue } => match glue {
                DropGlue::None => true,
                DropGlue::Direct(target) => interns
                    .str(target.link_name)
                    .is_some_and(|s| noop_funcs.contains(s)),
                DropGlue::Dynamic => self.is_noop_dyn_drop_place(func, root, path, &interns.types),
            },
            OpKind::Call {
                callee, semantic, ..
            } => {
                if semantic.is_host() {
                    return false;
                }
                if let CallSemantic::Standard(op) = semantic {
                    if self.is_pure_std_op(*op) {
                        return true;
                    }
                }
                match callee {
                    RCallee::Nop => true,
                    RCallee::Runtime {
                        member,
                        sysroot: true,
                    } => interns.str(*member).is_some_and(is_pure_runtime_member),
                    RCallee::Direct { link_name, .. } => interns
                        .str(*link_name)
                        .is_some_and(|s| noop_funcs.contains(s)),
                    _ => false,
                }
            }
            other => !other
                .effects()
                .intersects(OpEffects::EFFECT_BARRIER.union(OpEffects::READS_SPILL)),
        }
    }
}

struct LoopTerminationCtx<'a> {
    header: RBlockId,
    loop_blocks: &'a BTreeSet<RBlockId>,
    backedges: &'a [(RBlockId, &'a [ValueId])],
    defs_in_loop: &'a BTreeSet<ValueId>,
    exit_target: RBlockId,
}

fn prove_unit_step_termination(
    func: &Func,
    interns: &Interns,
    cfg: &Cfg,
    def_use: &DefUse,
    loop_ctx: &LoopTerminationCtx<'_>,
) -> bool {
    let LoopTerminationCtx {
        header,
        loop_blocks,
        backedges,
        defs_in_loop,
        exit_target,
    } = *loop_ctx;
    let table = &interns.types;
    for (param_pos, &iv) in func.blocks[header].params.iter().enumerate() {
        let iv_ty = func.values[iv].ty;
        let Some((_, bits)) = table.int_info(iv_ty) else {
            continue;
        };
        if bits == 0 || bits > 64 {
            continue;
        }
        // Every backedge into `header` must advance `iv` by the exact same unit step (+1 or -1).
        let mut common_step: Option<i8> = None;
        let mut step_values: BTreeSet<ValueId> = BTreeSet::new();
        let mut all_unit = true;
        for &(_, args) in backedges {
            let Some(&next_val) = args.get(param_pos) else {
                all_unit = false;
                break;
            };
            let Some(step) = extract_unit_step(func, interns, def_use, next_val, iv, bits) else {
                all_unit = false;
                break;
            };
            if let Some(prev) = common_step {
                if prev != step {
                    all_unit = false;
                    break;
                }
            } else {
                common_step = Some(step);
            }
            step_values.insert(def_use.peel_copy_move(func, next_val));
        }
        let Some(step) = common_step.filter(|_| all_unit) else {
            continue;
        };
        // Find a Switch block inside `L` that executes on EVERY iteration and proves termination
        // against `iv` (or `iv_next` for single-step bottom-tested loops).
        let single_step_val = (step_values.len() == 1).then(|| *step_values.iter().next().unwrap());
        for &test_block in loop_blocks {
            if can_loop_bypass(cfg, loop_blocks, header, test_block) {
                continue;
            }
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[test_block].term
            else {
                continue;
            };
            let has_exit_edge = cases.iter().any(|case| case.target.block == exit_target)
                || default.block == exit_target;
            if !has_exit_edge {
                continue;
            }
            // Shape A: Switch directly on `iv` (or `iv_next`) with a representable constant case
            // exiting to `exit_target` (or `default` exiting with fewer than 2^bits loop cases).
            let peeled_scrut = def_use.peel_copy_move(func, *scrut);
            if *scrut_ty == iv_ty && (peeled_scrut == iv || single_step_val == Some(peeled_scrut)) {
                let max_val: u128 = if bits == 64 {
                    u128::from(u64::MAX)
                } else {
                    (1u128 << bits) - 1
                };
                let direct_case_exits = cases
                    .iter()
                    .any(|case| case.target.block == exit_target && case.value <= max_val);
                let default_exits = default.block == exit_target
                    && (bits >= 16 || (cases.len() as u128) < (1u128 << bits));
                if direct_case_exits || default_exits {
                    return true;
                }
            }

            // Shape B: Switch on a `Bool` comparison between `iv` (or `iv_next`) and a
            // loop-invariant integer `limit` of the same type `iv_ty`.
            if !matches!(
                table.get(table.peeled(*scrut_ty)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                continue;
            }
            let false_target = cases
                .iter()
                .find(|case| case.value == 0)
                .map_or(default.block, |case| case.target.block);
            let true_target = cases
                .iter()
                .find(|case| case.value == 1)
                .map_or(default.block, |case| case.target.block);
            let false_exits = false_target == exit_target;
            let true_exits = true_target == exit_target;
            let mut exit_on_true = match (true_exits, false_exits) {
                (true, false) => true,
                (false, true) => false,
                _ => continue,
            };

            let mut cond = *scrut;
            for _ in 0..16 {
                match def_use.def_kind(func, cond) {
                    Some(OpKind::Copy(inner) | OpKind::Move(inner)) => cond = *inner,
                    Some(OpKind::Unary {
                        op: UnaryOp::Not,
                        v,
                        ..
                    }) => {
                        cond = *v;
                        exit_on_true = !exit_on_true;
                    }
                    _ => break,
                }
            }
            let Some(OpKind::Binary {
                op: cmp_op,
                l,
                r,
                ty,
            }) = def_use.def_kind(func, cond)
            else {
                continue;
            };
            if *ty != iv_ty {
                continue;
            }
            let pl = def_use.peel_copy_move(func, *l);
            let pr = def_use.peel_copy_move(func, *r);
            let is_iv = |v: ValueId| v == iv || single_step_val == Some(v);
            let is_invariant = |v: ValueId| {
                !defs_in_loop.contains(&v)
                    || matches!(def_use.def_kind(func, v), Some(OpKind::Const(_)))
            };
            let normalized_op = if is_iv(pl) && is_invariant(pr) {
                *cmp_op
            } else if is_iv(pr) && is_invariant(pl) {
                flip_cmp(*cmp_op)
            } else {
                continue;
            };
            let exit_op = if exit_on_true {
                normalized_op
            } else {
                negate_cmp(normalized_op)
            };
            let terminates = match (exit_op, step) {
                // `gcd(1, 2^bits) == 1`: modular ±1 step visits every value in Z/2^bits Z, so it
                // always hits `limit` (`Eq`), always leaves `limit` in <= 1 step (`Ne`), always
                // hits `MAX >= limit` for `+1` (`Ge`), and always hits `MIN <= limit` for `-1` (`Le`).
                (BinaryOp::Eq | BinaryOp::Ne, 1 | -1) => true,
                (BinaryOp::Ge, 1) => true,
                (BinaryOp::Le, -1) => true,
                _ => false,
            };
            if terminates {
                return true;
            }
        }
    }
    false
}

fn flip_cmp(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::Le => BinaryOp::Ge,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::Ge => BinaryOp::Le,
        other => other,
    }
}

fn negate_cmp(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Eq => BinaryOp::Ne,
        BinaryOp::Ne => BinaryOp::Eq,
        BinaryOp::Lt => BinaryOp::Ge,
        BinaryOp::Le => BinaryOp::Gt,
        BinaryOp::Gt => BinaryOp::Le,
        BinaryOp::Ge => BinaryOp::Lt,
        other => other,
    }
}

fn const_unit_step(func: &Func, def_use: &DefUse, v: ValueId, bits: u32) -> Option<i8> {
    let v = def_use.peel_copy_move(func, v);
    let Some(OpKind::Const(ConstTree::Scalar { bits: raw, .. })) = def_use.def_kind(func, v) else {
        return None;
    };
    let all_ones = mask_bits(u128::MAX, bits);
    let masked = mask_bits(*raw, bits);
    if masked == 1 {
        Some(1)
    } else if bits >= 2 && masked == all_ones {
        Some(-1)
    } else {
        None
    }
}

/// Checks whether `val` computes `iv + 1` (`Some(1)`) or `iv - 1` (`Some(-1)`) in `bits`-bit
/// modular arithmetic.
fn extract_unit_step(
    func: &Func,
    interns: &Interns,
    def_use: &DefUse,
    val: ValueId,
    iv: ValueId,
    bits: u32,
) -> Option<i8> {
    let val = def_use.peel_copy_move(func, val);
    let kind = def_use.def_kind(func, val)?;
    match kind {
        OpKind::Binary {
            op: BinaryOp::Add,
            l,
            r,
            ..
        } => {
            if def_use.peel_copy_move(func, *l) == iv {
                const_unit_step(func, def_use, *r, bits)
            } else if def_use.peel_copy_move(func, *r) == iv {
                const_unit_step(func, def_use, *l, bits)
            } else {
                None
            }
        }
        OpKind::Binary {
            op: BinaryOp::Sub,
            l,
            r,
            ..
        } => {
            if def_use.peel_copy_move(func, *l) == iv {
                const_unit_step(func, def_use, *r, bits).map(|s| -s)
            } else {
                None
            }
        }
        OpKind::Field {
            base,
            variant: None,
            field: 0,
        } => match def_use.def_kind(func, def_use.peel_copy_move(func, *base))? {
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ..
            } => {
                if def_use.peel_copy_move(func, *l) == iv {
                    const_unit_step(func, def_use, *r, bits)
                } else if def_use.peel_copy_move(func, *r) == iv {
                    const_unit_step(func, def_use, *l, bits)
                } else {
                    None
                }
            }
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ..
            } => {
                if def_use.peel_copy_move(func, *l) == iv {
                    const_unit_step(func, def_use, *r, bits).map(|s| -s)
                } else {
                    None
                }
            }
            _ => None,
        },
        OpKind::Intrinsic { name, args, .. } if args.len() == 2 => {
            match IntrinsicId::try_from_interns(interns, *name)? {
                IntrinsicId::WrappingArith(WrappingArithOp::Add)
                | IntrinsicId::UncheckedArith(UncheckedArithOp::Add) => {
                    if def_use.peel_copy_move(func, args[0]) == iv {
                        const_unit_step(func, def_use, args[1], bits)
                    } else if def_use.peel_copy_move(func, args[1]) == iv {
                        const_unit_step(func, def_use, args[0], bits)
                    } else {
                        None
                    }
                }
                IntrinsicId::WrappingArith(WrappingArithOp::Sub)
                | IntrinsicId::UncheckedArith(UncheckedArithOp::Sub) => {
                    if def_use.peel_copy_move(func, args[0]) == iv {
                        const_unit_step(func, def_use, args[1], bits).map(|s| -s)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Returns `true` if `loop_blocks \ {header}` contains any directed cycle.
fn has_cycle_in_subset(cfg: &Cfg, loop_blocks: &BTreeSet<RBlockId>, header: RBlockId) -> bool {
    let mut color: BTreeMap<RBlockId, u8> = BTreeMap::new();
    for &start in loop_blocks {
        if start == header || color.get(&start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(RBlockId, usize)> = vec![(start, 0)];
        color.insert(start, 1);
        while let Some((node, edge_idx)) = stack.last_mut() {
            let n = *node;
            let succs = &cfg.doms.succs[n];
            if *edge_idx < succs.len() {
                let next = succs[*edge_idx];
                *edge_idx += 1;
                if next == header || !loop_blocks.contains(&next) {
                    continue;
                }
                match color.get(&next).copied().unwrap_or(0) {
                    1 => return true,
                    0 => {
                        color.insert(next, 1);
                        stack.push((next, 0));
                    }
                    _ => {}
                }
            } else {
                color.insert(n, 2);
                stack.pop();
            }
        }
    }
    false
}

/// Returns `true` if there is a directed path inside `loop_blocks` from `header` back to `header`
/// that does NOT visit `test_block`.
fn can_loop_bypass(
    cfg: &Cfg,
    loop_blocks: &BTreeSet<RBlockId>,
    header: RBlockId,
    test_block: RBlockId,
) -> bool {
    if test_block == header {
        return false;
    }
    let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
    let mut stack: Vec<RBlockId> = Vec::new();
    for &succ in &cfg.doms.succs[header] {
        if succ == header {
            return true;
        }
        if succ != test_block && loop_blocks.contains(&succ) && seen.insert(succ) {
            stack.push(succ);
        }
    }
    while let Some(cur) = stack.pop() {
        for &succ in &cfg.doms.succs[cur] {
            if succ == header {
                return true;
            }
            if succ != test_block && loop_blocks.contains(&succ) && seen.insert(succ) {
                stack.push(succ);
            }
        }
    }
    false
}

fn clear_incoming_args_to(func: &mut Func, target: RBlockId) {
    for block in &mut func.blocks {
        block.term.for_each_target_mut(|edge| {
            if edge.block == target {
                edge.args.clear();
            }
        });
    }
}

fn clear_to_empty_return(func: &mut Func) {
    func.blocks = empty_blocks(func);
    func.cells.clear();
    crate::opt::dce::cleanup::compact_values(func);
}

fn verify_mutated_func<S: FuncStage, T>(
    func: &VerifiedFunc<S>,
    interns: Option<&Interns>,
    mutate: impl FnOnce(&mut Func) -> Option<T>,
) -> Option<(VerifiedFunc<S>, T)> {
    let interns = interns?;
    func.clone()
        .try_apply_checked_with_interns(
            interns,
            (),
            |candidate, ()| mutate(candidate).ok_or(()),
            |_| (),
        )
        .ok()
}

fn empty_blocks(func: &Func) -> IndexVec<RBlockId, RBlock> {
    IndexVec::from(vec![RBlock {
        params: func
            .blocks
            .first()
            .map(|b| b.params.clone())
            .unwrap_or_default(),
        plain_ops: Vec::new(),
        term: RTerm::Return(None),
    }])
}

fn is_pure_runtime_member(m: &str) -> bool {
    matches!(
        m,
        "sfp"
            | "slice_from_parts"
            | "offset"
            | "offset_from"
            | "thin"
            | "addr"
            | "unwindow"
            | "unwindow_slice"
            | "prefix"
            | "unproject"
            | "erase"
            | "unref"
    )
}

fn is_pure_intrinsic(id: IntrinsicId) -> bool {
    matches!(
        id,
        IntrinsicId::ColdPath
            | IntrinsicId::Prefetch
            | IntrinsicId::Likely
            | IntrinsicId::Unlikely
            | IntrinsicId::Assume
            | IntrinsicId::Forget
            | IntrinsicId::WrappingArith(_)
            | IntrinsicId::BitOp(BitOpKind::MinMax)
            | IntrinsicId::UncheckedArith(
                UncheckedArithOp::Add | UncheckedArithOp::Sub | UncheckedArithOp::Mul
            )
            | IntrinsicId::ArithOffset
            | IntrinsicId::Offset
            | IntrinsicId::SubPtr
            | IntrinsicId::PtrOffsetFrom
            | IntrinsicId::PtrOffsetFromUnsigned
            | IntrinsicId::PtrMetadata
            | IntrinsicId::SizeOf
            | IntrinsicId::SizeOfVal
            | IntrinsicId::AlignOf
            | IntrinsicId::PrefAlignOf
            | IntrinsicId::AlignOfVal
            | IntrinsicId::MinAlignOfVal
            | IntrinsicId::NeedsDrop
            | IntrinsicId::DiscriminantValue
            | IntrinsicId::SelectUnpredictable
            | IntrinsicId::IsValStaticallyKnown
            | IntrinsicId::UbChecks
            | IntrinsicId::ContractChecks
            | IntrinsicId::OverflowChecks
    )
}

#[derive(Clone, Default, Eq, PartialEq)]
struct TypeRcMention {
    rcs: BTreeSet<TypeId>,
    wildcard: bool,
}

impl TypeRcMention {
    fn is_empty(&self) -> bool {
        !self.wildcard && self.rcs.is_empty()
    }

    fn merge(&mut self, other: Self) {
        self.wildcard |= other.wildcard;
        self.rcs.extend(other.rcs);
    }
}

#[derive(Clone, Default, Eq, PartialEq)]
struct RcFuncSummary {
    escapes_globally: BTreeSet<TypeId>,
    escapes_all: bool,
    observes_rc: BTreeSet<TypeId>,
    observes_all: bool,
}

impl RcFuncSummary {
    fn mark_observe(&mut self, m: &TypeRcMention) {
        if m.wildcard {
            self.observes_all = true;
        } else {
            self.observes_rc.extend(&m.rcs);
        }
    }

    fn mark_escape_and_observe(&mut self, m: &TypeRcMention) {
        if m.wildcard {
            self.escapes_all = true;
            self.observes_all = true;
        } else {
            self.escapes_globally.extend(&m.rcs);
            self.observes_rc.extend(&m.rcs);
        }
    }

    fn merge_callee(&mut self, callee: &Self, call_mention: &TypeRcMention) {
        self.escapes_globally.extend(&callee.escapes_globally);
        self.observes_rc.extend(&callee.observes_rc);
        if callee.escapes_all {
            if call_mention.wildcard {
                self.escapes_all = true;
            } else {
                self.escapes_globally.extend(&call_mention.rcs);
            }
        }
        if callee.observes_all {
            if call_mention.wildcard {
                self.observes_all = true;
            } else {
                self.observes_rc.extend(&call_mention.rcs);
            }
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RcStdOpEffect {
    PureNonEscaping,
    DropNonEscaping,
    ObservesRcNonEscaping { may_drop_arg0: bool },
    MakeMutNonEscaping,
    MayEscapeAndObserve,
}

fn classify_rc_std_op(op: StandardOperation) -> RcStdOpEffect {
    match op {
        StandardOperation::RcNew
        | StandardOperation::RcFromBox
        | StandardOperation::RcFromVec
        | StandardOperation::RcFromSliceCopy
        | StandardOperation::RcFromStr
        | StandardOperation::RcFromString
        | StandardOperation::RcDeref
        | StandardOperation::RcSameAlloc
        | StandardOperation::RcPtrEq
        | StandardOperation::BoxNew
        | StandardOperation::TypedAlloc
        | StandardOperation::TypedRealloc
        | StandardOperation::TypedDealloc
        | StandardOperation::TypedDeallocRaw
        | StandardOperation::VecNew
        | StandardOperation::VecWithCapacity
        | StandardOperation::VecLen
        | StandardOperation::VecCapacity
        | StandardOperation::VecPush
        | StandardOperation::VecPushMut
        | StandardOperation::VecReserve
        | StandardOperation::VecReserveExact
        | StandardOperation::VecShrinkToFit
        | StandardOperation::VecAsSlice
        | StandardOperation::VecAsMutSlice
        | StandardOperation::VecPop
        | StandardOperation::VecIsEmpty
        | StandardOperation::VecRemove
        | StandardOperation::VecSwapRemove
        | StandardOperation::VecIndex
        | StandardOperation::VecIndexMut
        | StandardOperation::VecRangeIndex
        | StandardOperation::VecRangeIndexMut
        | StandardOperation::VecIter
        | StandardOperation::VecIterMut
        | StandardOperation::VecInsert
        | StandardOperation::VecSplitOff
        | StandardOperation::VecAppend
        | StandardOperation::VecFromBoxArray
        | StandardOperation::VecReplace
        | StandardOperation::VecMemSwap
        | StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecCapacity
        | StandardOperation::NativeVecAsPtr
        | StandardOperation::NativeVecAsMutPtr
        | StandardOperation::NativeVecAsSlice
        | StandardOperation::NativeVecAsMutSlice
        | StandardOperation::NativeVecReserve
        | StandardOperation::NativeVecReserveExact
        | StandardOperation::NativeVecTryReserve
        | StandardOperation::NativeVecTryReserveExact
        | StandardOperation::NativeVecShrinkTo
        | StandardOperation::NativeVecTryShrinkTo
        | StandardOperation::NativeVecGrowOne
        | StandardOperation::NativeVecPush
        | StandardOperation::NativeVecPushMut
        | StandardOperation::NativeVecPop
        | StandardOperation::NativeVecIntoBoxedSlice
        | StandardOperation::StringAsStr
        | StandardOperation::NativeStrAsStr
        | StandardOperation::NativeStrLen => RcStdOpEffect::PureNonEscaping,
        StandardOperation::RcDrop
        | StandardOperation::BoxDrop
        | StandardOperation::VecDrop
        | StandardOperation::VecClear
        | StandardOperation::VecTruncate => RcStdOpEffect::DropNonEscaping,
        StandardOperation::RcClone
        | StandardOperation::RcGetMut
        | StandardOperation::RcStrongCount
        | StandardOperation::RcTryUnwrap
        | StandardOperation::VecFromElem
        | StandardOperation::VecExtendFromSlice
        | StandardOperation::VecClone => RcStdOpEffect::ObservesRcNonEscaping {
            may_drop_arg0: false,
        },
        StandardOperation::VecResize => RcStdOpEffect::ObservesRcNonEscaping {
            may_drop_arg0: true,
        },
        StandardOperation::RcMakeMut => RcStdOpEffect::MakeMutNonEscaping,
        _ => RcStdOpEffect::MayEscapeAndObserve,
    }
}

fn is_rc_or_arc_ty(types: &TypeTable, ty: TypeId) -> bool {
    types.get(ty).is_some_and(|d| {
        matches!(
            d.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
    })
}

fn path_projects_into_rc(
    func: &Func,
    root: &Root,
    path: &[Proj],
    types: &TypeTable,
) -> Option<TypeId> {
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
                if is_rc_or_arc_ty(types, ty) {
                    return Some(ty);
                }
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
    None
}

fn const_tree_mentions_static(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Static(_),
                ..
            }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => return true,
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Aggregate(xs)
            | ConstTree::Slice(xs)
            | ConstTree::Variant { fields: xs, .. }
            | ConstTree::ConstSlot { elements: xs, .. } => {
                stack.extend(xs.iter());
            }
            _ => {}
        }
    }
    false
}

fn type_rc_mentions(types: &TypeTable, root_ty: TypeId) -> TypeRcMention {
    let mut out = TypeRcMention::default();
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = types.get(cur) else {
            out.wildcard = true;
            continue;
        };
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) {
            out.rcs.insert(cur);
        }
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Vec
                | RepresentationCandidate::String
                | RepresentationCandidate::Box
        ) && desc.allocator() == AllocatorIdentity::Global
            && desc.boundary() == PinnedBoundary::None
        {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                stack.extend(args.iter().copied());
            }
            continue;
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { kind, args, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Union { fields, .. } => {
                        let non_zst = fields.iter().filter(|f| !types.is_zst(f.ty)).count();
                        if non_zst > 1 {
                            out.wildcard = true;
                        }
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Opaque => out.wildcard = true,
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                for l in &coro.saved_locals {
                    stack.push(l.ty);
                }
                stack.extend(coro.upvars.iter().copied());
            }
            TypeKind::Dynamic { .. } | TypeKind::Foreign(_) | TypeKind::Opaque => {
                out.wildcard = true;
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. } => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, Root, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
        TypeDescriptor,
    };
    use crate::jir::CallerLocation;
    use mires_object::index_vec::IndexVec;

    const NO_ORIGIN: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const CHECKED_U32: TypeId = TypeId(3);

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_str("wrapping_sub");
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: CHECKED_U32,
            name: None,
            kind: TypeKind::Tuple(vec![U32, BOOL]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: BOOL,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(CHECKED_U32)
            },
        });
        interns
    }

    static EMPTY_RCFREE: BTreeSet<TypeId> = BTreeSet::new();

    fn test_pruner<'a>(
        table: &'a BTreeMap<JsName, LinkItem>,
        heap: &'a HeapPlan,
    ) -> DropPruner<'a> {
        DropPruner::new(table, heap, &EMPTY_RCFREE, BTreeSet::new(), BTreeMap::new())
    }

    fn u32_const(v: u32) -> OpKind {
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(v),
            width: IntWidth::W32,
        })
    }

    fn make_builder(hash: u64, n_params: usize) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: n_params as u16,
                    ..AbiSignature::default()
                },
                arguments: vec![U32; n_params],
                result: U32,
            },
        )
    }

    #[test]
    fn prunes_dead_copy_drop_eq_add_loop_and_nested_loops() {
        let interns = test_interns();
        let empty_table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&empty_table, &heap);
        let noops = BTreeSet::new();

        // 1. Classic `for(;;){ if (r === end) break; Drop(None); r = r + 1 >>> 0; }`
        {
            let mut b = make_builder(1, 2);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let end = b.param(U32, NO_ORIGIN);
            let ret = b.param(U32, NO_ORIGIN);
            let elem_cell = b.cell(U32, true, NO_ORIGIN);
            b.effect(entry, OpKind::CellAlloc(elem_cell), NO_ORIGIN);
            let zero = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: end,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            b.effect(
                body,
                OpKind::Drop {
                    root: Root::Cell(elem_cell),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                NO_ORIGIN,
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(ret)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !Cfg::of(&func).has_cycle(),
                "dead eq/add loop must be pruned"
            );
        }

        // 2. Countdown loop using direct Switch on `n` (case 0 => exit) + `wrapping_sub(n, 1)`.
        {
            let mut b = make_builder(2, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let init = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![init])));

            let n = b.block_param(header, U32, NO_ORIGIN);
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let dec = b.op(
                body,
                OpKind::Intrinsic {
                    name: mires_object::jir::interns::StrId(0),
                    types: vec![U32],
                    fallback: None,
                    args: vec![n, one],
                    track_caller: CallerLocation::None,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![dec])));
            b.terminate(exit, RTerm::Return(Some(init)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !Cfg::of(&func).has_cycle(),
                "dead countdown loop must be pruned"
            );
        }

        // 3. Nested dead drop loops (`outer` containing `inner` with `AddWithOverflow` + `<`) peel
        //    inner-to-outer completely.
        {
            let mut b = make_builder(3, 2);
            let entry = FuncBuilder::ENTRY;
            let outer_h = b.block();
            let inner_h = b.block();
            let inner_body = b.block();
            let outer_latch = b.block();
            let exit = b.block();
            let n = b.param(U32, NO_ORIGIN);
            let m = b.param(U32, NO_ORIGIN);
            let z0 = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(outer_h, vec![z0])));

            let i = b.block_param(outer_h, U32, NO_ORIGIN);
            let outer_lt = b.op(
                outer_h,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                outer_h,
                RTerm::Switch {
                    scrut: outer_lt,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::new(inner_h, vec![z0]),
                },
            );

            let j = b.block_param(inner_h, U32, NO_ORIGIN);
            let inner_eq = b.op(
                inner_h,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: j,
                    r: m,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                inner_h,
                RTerm::Switch {
                    scrut: inner_eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, outer_latch)],
                    default: BlockTarget::bare(inner_body),
                },
            );
            let one_j = b.op(inner_body, u32_const(1), U32, NO_ORIGIN);
            let j_next = b.op(
                inner_body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: j,
                    r: one_j,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(
                inner_body,
                RTerm::Goto(BlockTarget::new(inner_h, vec![j_next])),
            );

            let one_i = b.op(outer_latch, u32_const(1), U32, NO_ORIGIN);
            let pair = b.op(
                outer_latch,
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l: i,
                    r: one_i,
                    ty: U32,
                },
                CHECKED_U32,
                NO_ORIGIN,
            );
            let i_next = b.op(
                outer_latch,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(
                outer_latch,
                RTerm::Goto(BlockTarget::new(outer_h, vec![i_next])),
            );
            b.terminate(exit, RTerm::Return(Some(n)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops));
            func.verify(&interns.types).expect("post verify");
            assert!(
                !Cfg::of(&func).has_cycle(),
                "nested dead drop loops must peel completely"
            );
        }
    }

    #[test]
    fn preserves_non_terminating_effectful_or_live_loops() {
        let interns = test_interns();
        let empty_table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&empty_table, &heap);
        let noops = BTreeSet::new();

        // 1. Potentially infinite `while r <= limit { r = r + 1 }` (infinite when limit == u32::MAX)
        {
            let mut b = make_builder(10, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let le = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Le,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: le,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(limit)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "while r <= limit (+1) can infinite-loop at u32::MAX and must stay"
            );
        }

        // 2. Step +2 with `Eq` (can skip `limit` and loop forever)
        {
            let mut b = make_builder(11, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let two = b.op(body, u32_const(2), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: two,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(limit)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "step +2 with Eq can miss odd limit and must stay"
            );
        }

        // 3. Loop with live unknown Call side effect
        {
            let mut b = make_builder(12, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            b.effect(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: mires_object::jir::interns::StrId(0),
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(limit)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "effectful loop must stay"
            );
        }

        // 4. Loop whose induction variable escapes to Return
        {
            let mut b = make_builder(13, 1);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let limit = b.param(U32, NO_ORIGIN);
            let z = b.op(entry, u32_const(0), U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![z])));

            let r = b.block_param(header, U32, NO_ORIGIN);
            let eq = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(exit, vec![r]))],
                    default: BlockTarget::bare(body),
                },
            );
            let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r,
                    r: one,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            let out = b.block_param(exit, U32, NO_ORIGIN);
            b.terminate(exit, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
                "loop whose value escapes via exit arg must stay"
            );
        }
    }

    #[test]
    fn translation_validation_dead_drop_loop_pruning_preserves_semantics() {
        let interns = test_interns();
        let table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&table, &heap);
        let noops = BTreeSet::new();

        // Build a pure dead `while r != limit { Drop(None); r += 1; }` loop that Pass 4 prunes.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let limit = b.param(U32, NO_ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));

        let r = b.block_param(header, U32, NO_ORIGIN);
        let eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: r,
                r: limit,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(limit)));

        let before = b.finish();
        before.verify(&interns.types).expect("pre verify");
        let mut after = before.clone();
        assert!(
            pruner.prune_dead_drop_loops_in_func(&mut after, &interns, &noops),
            "dead pure drop loop should be pruned"
        );
        after.verify(&interns.types).expect("post verify");

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![
            Box::new(|_| {
                vec![mires_interp::Value::from_int(
                    0,
                    mires_interp::IntWidth::W32,
                    false,
                )]
            }),
            Box::new(|_| {
                vec![mires_interp::Value::from_int(
                    1,
                    mires_interp::IntWidth::W32,
                    false,
                )]
            }),
            Box::new(|_| {
                vec![mires_interp::Value::from_int(
                    7,
                    mires_interp::IntWidth::W32,
                    false,
                )]
            }),
        ];
        mires_interp::compare_funcs(&before, &after, &interns.types, &interns, &hooks, &cases)
            .expect("dead drop loop pruning must preserve observable JIR-R semantics");
    }

    #[test]
    fn canonical_std_container_drop_and_bounded_drop_glue_prune_without_symbol_substrings() {
        use mires_object::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
        use mires_object::jir::origin::OriginTable;
        use mires_object::jir::semantic::{BasicBlock, Body, FnBody, Local, LocalRole, Terminator};
        use mires_object::object::ItemMap;

        const UNIT: TypeId = TypeId(99);
        let mut interns = test_interns();
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        let path_id = interns.intern_str("opaque");
        let interns_arc = std::sync::Arc::new(interns.clone());

        let make_loop_func = |hash: u64| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let exit = b.block();
            let cond = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(header)));
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(header),
                },
            );
            b.terminate(exit, RTerm::Return(None));
            b.finish()
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns)
                .expect("loop func verifies")
        };

        let make_item = |name: &str, hash: u64, semantic: BodySemantic| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Function(FnBody {
                item: item_id,
                semantic,
                signature: Signature {
                    arguments: vec![U32],
                    result: UNIT,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: UNIT,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
            });
            LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                // Deliberately opaque debug_path & crate_name: pruning must rely ONLY on
                // canonical BodySemantic tags, never symbol/path substrings.
                debug_path: "user::unrelated_name".to_owned(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir: LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::from(name),
                        Some(item_id),
                    ),
                    body,
                    OriginTable::empty(path_id),
                    std::sync::Arc::clone(&interns_arc),
                ),
            }
        };

        let std_drop_name = JsName::new("fn_a".to_owned());
        let bounded_dg_name = JsName::new("fn_b".to_owned());
        let general_dg_name = JsName::new("fn_c".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            std_drop_name.clone(),
            make_item("fn_a", 1, BodySemantic::StdContainerDrop),
        );
        table.insert(
            bounded_dg_name.clone(),
            make_item(
                "fn_b",
                2,
                BodySemantic::DropGlue {
                    ty: U32,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            general_dg_name.clone(),
            make_item("fn_c", 3, BodySemantic::drop_glue(U32)),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(std_drop_name.clone(), Ok(make_loop_func(1)));
        funcs.insert(bounded_dg_name.clone(), Ok(make_loop_func(2)));
        funcs.insert(general_dg_name.clone(), Ok(make_loop_func(3)));

        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let modified = run(&table, &mut funcs, &heap);
        assert!(
            modified.contains(&std_drop_name),
            "BodySemantic::StdContainerDrop must be pruned without path substrings"
        );
        assert!(
            modified.contains(&bounded_dg_name),
            "DropGlueLoop::BoundedStd must allow bounded cycle pruning without path substrings"
        );
        assert!(
            !modified.contains(&general_dg_name),
            "General DropGlue with a cycle must stay live"
        );
    }

    fn plain_js_facts(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn make_synthetic_link_item(
        name: &str,
        def: DefinitionId,
        unit_ty: TypeId,
        semantic: mires_object::jir::semantic::BodySemantic,
        path_id: mires_object::jir::StrId,
        interns: &std::sync::Arc<crate::jir::interns::Interns>,
    ) -> LinkItem {
        use crate::item::{ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{BasicBlock, Body, FnBody, Local, LocalRole, Terminator};
        use mires_object::jir::OriginTable;

        let item_id = ItemId {
            definition: def,
            instantiation: 0,
        };
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(item_id),
        )
        .with_kind(ItemKind::Fn);
        let body = Body::Function(FnBody {
            item: item_id,
            semantic,
            signature: Signature {
                arguments: vec![U32],
                result: unit_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: unit_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        });
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: String::new(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(path_id),
                std::sync::Arc::clone(interns),
            ),
        }
    }

    fn make_helper_guard_call_func(
        hash: u64,
        target_hash: u64,
        target_sym: mires_object::jir::StrId,
        unit_ty: TypeId,
        interns: &std::sync::Arc<crate::jir::interns::Interns>,
    ) -> VerifiedFunc<mires_jir_ssa::repr::PreAbi> {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: unit_ty,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let p = b.param(U32, NO_ORIGIN);
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: target_hash,
                        },
                        instantiation: 0,
                    },
                    link_name: target_sym,
                },
                args: vec![p],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(None));
        b.finish()
            .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(interns)
            .expect("call func verifies")
    }

    fn make_helper_guard_host_chain_func(
        hash: u64,
        extra_blocks: usize,
        host_sym: mires_object::jir::StrId,
        unit_ty: TypeId,
        interns: &std::sync::Arc<crate::jir::interns::Interns>,
    ) -> VerifiedFunc<mires_jir_ssa::repr::PreAbi> {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: unit_ty,
            },
        );
        let _p = b.param(U32, NO_ORIGIN);
        let mut prev = FuncBuilder::ENTRY;
        for _ in 0..extra_blocks {
            let next = b.block();
            b.terminate(prev, RTerm::Goto(BlockTarget::bare(next)));
            prev = next;
        }
        b.effect(
            prev,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 999,
                    },
                    symbol: host_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(prev, RTerm::Return(None));
        b.finish()
            .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(interns)
            .expect("host helper verifies")
    }

    #[test]
    fn drop_glue_helper_analysis_rejects_cycles_depth_overflow_and_large_helpers() {
        use mires_object::jir::semantic::{BodySemantic, DropGlueLoop};

        let mut interns = test_interns();
        const UNIT: TypeId = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js_facts(UNIT),
        });
        let path_id = interns.intern_str("helper_guards.rs");
        let s_rec_a = interns.intern_str("rec_a");
        let s_rec_b = interns.intern_str("rec_b");
        let s_loop_h = interns.intern_str("loop_helper");
        let s_big_h = interns.intern_str("big_helper");
        let s_host_sym = interns.intern_str("host_side_effect");
        let deep_names: Vec<_> = (0..=7)
            .map(|i| interns.intern_str(&format!("deep_{i}")))
            .collect();
        let interns_arc = std::sync::Arc::new(interns);

        let make_item = |name: &str, hash: u64, semantic: BodySemantic| {
            let mut item = make_synthetic_link_item(
                name,
                DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                UNIT,
                semantic,
                path_id,
                &interns_arc,
            );
            item.crate_name = "app".to_owned();
            item
        };
        let make_call_func = |hash: u64, target_hash: u64, target_sym| {
            make_helper_guard_call_func(hash, target_hash, target_sym, UNIT, &interns_arc)
        };

        // 1. Mutually recursive helpers (`rec_a <-> rec_b`) fail `!visiting.insert(target)`.
        // 2. Looping helper (`loop_helper`) fails `Cfg::of(func).has_cycle()`.
        // 3. Large (>12 blocks) helper calling a host effect (`big_helper`) fails `blocks.len() > 12`.
        // 4. Deep helper chain (>6 hops) ending in a host effect (`deep_0 -> ... -> deep_7`) fails `depth == 0`.
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();

        let dg_sem = BodySemantic::DropGlue {
            ty: U32,
            loop_bound: DropGlueLoop::General,
        };
        let n_dg_rec = JsName::new("dg_calls_rec".to_owned());
        let n_rec_a = JsName::new("rec_a".to_owned());
        let n_rec_b = JsName::new("rec_b".to_owned());
        table.insert(n_dg_rec.clone(), make_item("dg_calls_rec", 1, dg_sem));
        table.insert(
            n_rec_a.clone(),
            make_item("rec_a", 2, BodySemantic::Ordinary),
        );
        table.insert(
            n_rec_b.clone(),
            make_item("rec_b", 3, BodySemantic::Ordinary),
        );
        funcs.insert(n_dg_rec.clone(), Ok(make_call_func(1, 2, s_rec_a)));
        funcs.insert(n_rec_a, Ok(make_call_func(2, 3, s_rec_b)));
        funcs.insert(n_rec_b, Ok(make_call_func(3, 2, s_rec_a)));

        let n_dg_loop = JsName::new("dg_calls_loop".to_owned());
        let n_loop_h = JsName::new("loop_helper".to_owned());
        table.insert(n_dg_loop.clone(), make_item("dg_calls_loop", 10, dg_sem));
        table.insert(
            n_loop_h.clone(),
            make_item("loop_helper", 11, BodySemantic::Ordinary),
        );
        funcs.insert(n_dg_loop.clone(), Ok(make_call_func(10, 11, s_loop_h)));
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 11,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let h = b.block();
            let exit = b.block();
            let c = b.param(U32, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(h)));
            b.terminate(
                h,
                RTerm::Switch {
                    scrut: c,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(h),
                },
            );
            b.terminate(exit, RTerm::Return(None));
            funcs.insert(
                n_loop_h,
                Ok(b.finish()
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(&interns_arc)
                    .expect("loop helper verifies")),
            );
        }

        let n_dg_big = JsName::new("dg_calls_big".to_owned());
        let n_big_h = JsName::new("big_helper".to_owned());
        table.insert(n_dg_big.clone(), make_item("dg_calls_big", 20, dg_sem));
        table.insert(
            n_big_h.clone(),
            make_item("big_helper", 21, BodySemantic::Ordinary),
        );
        funcs.insert(n_dg_big.clone(), Ok(make_call_func(20, 21, s_big_h)));
        funcs.insert(
            n_big_h,
            Ok(make_helper_guard_host_chain_func(
                21,
                13,
                s_host_sym,
                UNIT,
                &interns_arc,
            )),
        );

        let n_dg_deep = JsName::new("dg_calls_deep".to_owned());
        table.insert(n_dg_deep.clone(), make_item("dg_calls_deep", 30, dg_sem));
        funcs.insert(n_dg_deep.clone(), Ok(make_call_func(30, 31, deep_names[0])));
        for i in 0..=7 {
            let name_str = format!("deep_{i}");
            let jname = JsName::new(name_str.clone());
            table.insert(
                jname.clone(),
                make_item(&name_str, 31 + i as u64, BodySemantic::Ordinary),
            );
            let func = if i < 7 {
                make_call_func(31 + i as u64, 32 + i as u64, deep_names[i + 1])
            } else {
                make_helper_guard_host_chain_func(31 + i as u64, 0, s_host_sym, UNIT, &interns_arc)
            };
            funcs.insert(jname, Ok(func));
        }

        let heap = HeapPlan::default();
        let modified = run(&table, &mut funcs, &heap);
        for kept in [&n_dg_rec, &n_dg_loop, &n_dg_big, &n_dg_deep] {
            assert!(
                !modified.contains(kept),
                "DropGlue `{kept}` calling unsafe/cyclic/deep helper must NOT be pruned"
            );
        }
    }

    #[test]
    fn dead_loop_pruner_rejects_host_call_even_with_nop_callee() {
        let mut interns = test_interns();
        let host_bytes = interns.intern_bytes(b"host_effect");
        let empty_table = BTreeMap::new();
        let heap = HeapPlan::default();
        let pruner = test_pruner(&empty_table, &heap);
        let noops = BTreeSet::new();

        // Even if `callee` is `RCallee::Nop` (which would otherwise pass the callee match),
        // `semantic.is_host()` MUST return `false` in `is_pure_loop_op`!
        let host_call_kind = OpKind::Call {
            callee: RCallee::Nop,
            args: Vec::new(),
            track_caller: CallerLocation::NotTracked,
            semantic: CallSemantic::Host(mires_object::jir::semantic::HostPayload::Extern(
                host_bytes,
            )),
        };
        let dummy_func = make_builder(76, 0).finish();
        assert!(
            !pruner.is_pure_loop_op(&dummy_func, &host_call_kind, &interns, &noops),
            "host call must never be treated as a pure loop op"
        );

        // End-to-end dead counted loop containing that host call must NOT be pruned.
        let mut b = make_builder(77, 2);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let end = b.param(U32, NO_ORIGIN);
        let ret = b.param(U32, NO_ORIGIN);
        let zero = b.op(entry, u32_const(0), U32, NO_ORIGIN);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));
        let r = b.block_param(header, U32, NO_ORIGIN);
        let eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: r,
                r: end,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, body)],
                default: BlockTarget::bare(exit),
            },
        );
        b.effect(body, host_call_kind, NO_ORIGIN);
        let one = b.op(body, u32_const(1), U32, NO_ORIGIN);
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r,
                r: one,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(ret)));
        let mut func = b.finish();
        assert!(
            !pruner.prune_dead_drop_loops_in_func(&mut func, &interns, &noops),
            "dead loop containing a host call must not be pruned"
        );
    }

    struct NativeVecDecouplingFixture {
        shared: std::sync::Arc<crate::jir::interns::Interns>,
        path_id: mires_object::jir::StrId,
        s_dg_vec_u32: mires_object::jir::StrId,
        s_dg_vec_u8: mires_object::jir::StrId,
        s_dg_vec_rc: mires_object::jir::StrId,
        s_typed_dealloc: mires_object::jir::StrId,
        s_impure: mires_object::jir::StrId,
    }

    fn build_native_vec_decoupling_fixture() -> NativeVecDecouplingFixture {
        use mires_object::jir::types::{DropKind, PointerForm};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const UNIT: TypeId = TypeId(10);
        const U8: TypeId = TypeId(11);
        const VEC_U32: TypeId = TypeId(12);
        const VEC_U8: TypeId = TypeId(13);
        const RC_U32: TypeId = TypeId(14);
        const VEC_RC: TypeId = TypeId(15);
        const PTR_VEC_U32: TypeId = TypeId(16);
        const PTR_VEC_U8: TypeId = TypeId(17);
        const PTR_VEC_RC: TypeId = TypeId(18);
        const PTR_U32: TypeId = TypeId(19);

        let align1 = NonZeroU64::new(1).unwrap();
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = test_interns();
        let path_id = interns.intern_str("test.rs");
        let s_vec = interns.intern_str("Vec");
        let s_rc = interns.intern_str("Rc");
        let s_dg_vec_u32 = interns.intern_str("dg_vec_u32");
        let s_dg_vec_u8 = interns.intern_str("dg_vec_u8");
        let s_dg_vec_rc = interns.intern_str("dg_vec_rc");
        let s_typed_dealloc = interns.intern_str("mires_typed_dealloc");
        let s_impure = interns.intern_str("external_impure_fn");

        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, align1),
            js: plain_js_facts(UNIT),
        });
        interns.types.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, align1),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                byte_element: true,
                ..plain_js_facts(U8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: RC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 14,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..plain_js_facts(RC_U32)
            },
        });
        let vec_meta = StructMeta {
            candidate: StructCandidate::Vec(HeapAllocator::Global),
            ..StructMeta::default()
        };
        for (vid, elem, h) in [
            (VEC_U32, U32, 12u64),
            (VEC_U8, U8, 13u64),
            (VEC_RC, RC_U32, 15u64),
        ] {
            interns.types.insert(TypeDescriptor {
                id: vid,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: h,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::new(),
                        meta: vec_meta,
                    },
                },
                layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..plain_js_facts(vid)
                },
            });
        }
        for (pid, pointee) in [
            (PTR_VEC_U32, VEC_U32),
            (PTR_VEC_U8, VEC_U8),
            (PTR_VEC_RC, VEC_RC),
            (PTR_U32, U32),
        ] {
            interns.types.insert(TypeDescriptor {
                id: pid,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..plain_js_facts(pid)
                },
            });
        }
        NativeVecDecouplingFixture {
            shared: Arc::new(interns),
            path_id,
            s_dg_vec_u32,
            s_dg_vec_u8,
            s_dg_vec_rc,
            s_typed_dealloc,
            s_impure,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-scenario decoupling unit test fixture"
    )]
    fn per_type_native_vec_and_unregistered_typed_dealloc_decoupled_from_global_raw_alloc() {
        use crate::analysis::heap::{HeapPlanExt, TypedHeapMode};
        use crate::jir::repr::PreAbi;

        const UNIT: TypeId = TypeId(10);
        const VEC_U32: TypeId = TypeId(12);
        const VEC_U8: TypeId = TypeId(13);
        const RC_U32: TypeId = TypeId(14);
        const VEC_RC: TypeId = TypeId(15);
        const PTR_VEC_U32: TypeId = TypeId(16);
        const PTR_VEC_U8: TypeId = TypeId(17);
        const PTR_VEC_RC: TypeId = TypeId(18);
        const PTR_U32: TypeId = TypeId(19);

        let fx = build_native_vec_decoupling_fixture();
        let ty_table = &fx.shared.types;
        let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
            make_synthetic_link_item(
                name,
                DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                UNIT,
                semantic,
                fx.path_id,
                &fx.shared,
            )
        };

        let mk_impure_dg = |hash: u64, ptr_ty: TypeId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ptr_ty],
                    result: UNIT,
                },
            );
            let _p = b.param(ptr_ty, NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_impure,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let mk_typed_dealloc_dg = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 504,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_U32],
                    result: UNIT,
                },
            );
            let p = b.param(PTR_U32, NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 598,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_typed_dealloc,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let mk_caller = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 505,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![VEC_U32, VEC_U8, VEC_RC],
                    result: UNIT,
                },
            );
            let vu32 = b.param(VEC_U32, NO_ORIGIN);
            let vu8 = b.param(VEC_U8, NO_ORIGIN);
            let vrc = b.param(VEC_RC, NO_ORIGIN);
            for (v, hash, ln) in [
                (vu32, 501, fx.s_dg_vec_u32),
                (vu8, 502, fx.s_dg_vec_u8),
                (vrc, 503, fx.s_dg_vec_rc),
            ] {
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Drop {
                        root: Root::Value(v),
                        path: Vec::new(),
                        glue: DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: hash,
                                },
                                instantiation: 0,
                            },
                            link_name: ln,
                        }),
                    },
                    NO_ORIGIN,
                );
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_u32 = JsName::new("dg_vec_u32".to_owned());
        let n_u8 = JsName::new("dg_vec_u8".to_owned());
        let n_rc = JsName::new("dg_vec_rc".to_owned());
        let n_box = JsName::new("dg_box".to_owned());
        let n_caller = JsName::new("caller".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_u32.clone(),
            mk_item(
                n_u32.as_str(),
                501,
                BodySemantic::DropGlue {
                    ty: VEC_U32,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            n_u8.clone(),
            mk_item(
                n_u8.as_str(),
                502,
                BodySemantic::DropGlue {
                    ty: VEC_U8,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            n_rc.clone(),
            mk_item(
                n_rc.as_str(),
                503,
                BodySemantic::DropGlue {
                    ty: VEC_RC,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            n_box.clone(),
            mk_item(
                n_box.as_str(),
                504,
                BodySemantic::DropGlue {
                    ty: U32,
                    loop_bound: DropGlueLoop::General,
                },
            ),
        );
        table.insert(
            n_caller.clone(),
            mk_item(n_caller.as_str(), 505, BodySemantic::Ordinary),
        );

        // Scenario 1: `non_rc_raw_alloc_reachable = true` (unrelated raw alloc),
        // `BlkRegistered` typed heap, `native_vec_enabled = true` with `VEC_U8` disqualified,
        // and `RC_U32` committed to `rcfree`.
        let mut heap_blk = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::BlkRegistered)
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let mut ext = HeapPlanExt::default();
        ext.vec_internally_accessed.insert(VEC_U8);
        heap_blk.set_ext(ext.clone());

        let mut funcs_blk = BTreeMap::new();
        funcs_blk.insert(n_u32.clone(), Ok(mk_impure_dg(501, PTR_VEC_U32)));
        funcs_blk.insert(n_u8.clone(), Ok(mk_impure_dg(502, PTR_VEC_U8)));
        funcs_blk.insert(n_rc.clone(), Ok(mk_impure_dg(503, PTR_VEC_RC)));
        funcs_blk.insert(n_box.clone(), Ok(mk_typed_dealloc_dg()));
        funcs_blk.insert(n_caller.clone(), Ok(mk_caller()));

        let rcfree: BTreeSet<TypeId> = [RC_U32].into_iter().collect();
        let mod_blk = run_with_extra_noops_and_rcfree(
            &table,
            &mut funcs_blk,
            &heap_blk,
            &BTreeSet::new(),
            &rcfree,
        );
        assert!(
            mod_blk.contains(&n_u32),
            "qualified NativeVec<u32> must prune even when non_rc_raw_alloc_reachable is true and Vec<u8> is disqualified"
        );
        assert!(
            mod_blk.contains(&n_rc),
            "qualified NativeVec<Rc<u32>> must prune when Rc<u32> is in committed_rcfree"
        );
        assert!(
            !mod_blk.contains(&n_u8),
            "disqualified Vec<u8> must NOT be pruned"
        );
        assert!(
            !mod_blk.contains(&n_box),
            "TypedDealloc under BlkRegistered must NOT be pruned"
        );
        let caller_ops = &funcs_blk[&n_caller].as_ref().unwrap().blocks[RBlockId(0)].plain_ops;
        assert!(matches!(
            caller_ops[0].kind,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
        ));
        assert!(matches!(
            caller_ops[1].kind,
            OpKind::Drop {
                glue: DropGlue::Direct(_),
                ..
            }
        ));
        assert!(matches!(
            caller_ops[2].kind,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
        ));

        // Scenario 2: `TypedHeapMode::Unregistered` (even with `non_rc_raw_alloc_reachable = true`)
        // prunes `TypedDealloc` cleanly!
        let mut heap_unreg = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::Unregistered)
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        heap_unreg.set_ext(ext);
        let mut funcs_unreg = BTreeMap::new();
        funcs_unreg.insert(n_box.clone(), Ok(mk_typed_dealloc_dg()));
        let mod_unreg = run_with_extra_noops_and_rcfree(
            &table,
            &mut funcs_unreg,
            &heap_unreg,
            &BTreeSet::new(),
            &BTreeSet::new(),
        );
        assert!(
            mod_unreg.contains(&n_box),
            "TypedDealloc under TypedHeapMode::Unregistered must prune"
        );
    }

    struct BoxedSliceDropFixture {
        shared: std::sync::Arc<crate::jir::interns::Interns>,
        path_id: mires_object::jir::StrId,
        s_size_of_val: mires_object::jir::StrId,
        s_align_of_val: mires_object::jir::StrId,
        s_dealloc_raw: mires_object::jir::StrId,
        s_dg_box_slice: mires_object::jir::StrId,
    }

    fn build_boxed_slice_drop_fixture() -> BoxedSliceDropFixture {
        use mires_object::jir::types::{DropKind, PointerForm, TransparentField};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const UNIT: TypeId = TypeId(700);
        const U8: TypeId = TypeId(701);
        const SLICE_U32: TypeId = TypeId(702);
        const PTR_SLICE_U32: TypeId = TypeId(703);
        const PTR_U8: TypeId = TypeId(704);
        const BOX_SLICE_U32: TypeId = TypeId(705);
        const REF_BOX_SLICE: TypeId = TypeId(706);

        let align1 = NonZeroU64::MIN;
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = test_interns();
        let path_id = interns.intern_str("box_slice_test");
        let s_size_of_val = interns.intern_str("size_of_val");
        let s_align_of_val = interns.intern_str("align_of_val");
        let s_dealloc_raw = interns.intern_str("alloc$alloc$mires_typed_dealloc_raw");
        let s_dg_box_slice = interns.intern_str("core$ptr$drop_glue$box_slice_u32");
        let s_box = interns.intern_str("Box");
        let s_ptr = interns.intern_str("ptr");

        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, align1),
            js: plain_js_facts(UNIT),
        });
        interns.types.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, align1),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                byte_element: true,
                ..plain_js_facts(U8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: plain_js_facts(SLICE_U32),
        });
        interns.types.insert(TypeDescriptor {
            id: PTR_SLICE_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: SLICE_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..plain_js_facts(PTR_SLICE_U32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: PTR_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js_facts(PTR_U8)
            },
        });
        let box_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: PTR_SLICE_U32,
            offset: 0,
        }]);
        interns.types.insert(TypeDescriptor {
            id: BOX_SLICE_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 705,
                },
                args: vec![SLICE_U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: box_fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, align4).with_drop(DropKind::Own),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: PTR_SLICE_U32,
                }),
                peeled: PTR_SLICE_U32,
                ..plain_js_facts(BOX_SLICE_U32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: REF_BOX_SLICE,
            name: None,
            kind: TypeKind::Reference {
                pointee: BOX_SLICE_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js_facts(REF_BOX_SLICE)
            },
        });
        BoxedSliceDropFixture {
            shared: Arc::new(interns),
            path_id,
            s_size_of_val,
            s_align_of_val,
            s_dealloc_raw,
            s_dg_box_slice,
        }
    }

    #[test]
    fn prunes_boxed_slice_drop_glue_with_align_of_val_and_typed_dealloc_raw() {
        use crate::analysis::heap::TypedHeapMode;
        use mires_jir_ssa::repr::PreAbi;
        use mires_object::jir::semantic::{CastKind, DirectItemRef};

        const UNIT: TypeId = TypeId(700);
        const SLICE_U32: TypeId = TypeId(702);
        const PTR_SLICE_U32: TypeId = TypeId(703);
        const PTR_U8: TypeId = TypeId(704);
        const BOX_SLICE_U32: TypeId = TypeId(705);
        const REF_BOX_SLICE: TypeId = TypeId(706);

        let fx = build_boxed_slice_drop_fixture();
        let ty_table = &fx.shared.types;
        let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
            make_synthetic_link_item(
                name,
                DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                UNIT,
                semantic,
                fx.path_id,
                &fx.shared,
            )
        };

        // Mirrors rustc's `drop_in_place::<Box<[u32]>>`:
        // `Deref(p0) -> Field(0) -> size_of_val + align_of_val -> Switch(size == 0) -> PtrToPtr -> TypedDeallocRaw`
        let mk_dg_box_slice = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 710,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![REF_BOX_SLICE],
                    result: UNIT,
                },
            );
            let p0 = b.param(REF_BOX_SLICE, NO_ORIGIN);
            let bv = b.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(p0),
                BOX_SLICE_U32,
                NO_ORIGIN,
            );
            let slice_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: bv,
                    variant: None,
                    field: 0,
                },
                PTR_SLICE_U32,
                NO_ORIGIN,
            );
            let sz = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: fx.s_size_of_val,
                    types: vec![SLICE_U32],
                    fallback: None,
                    args: vec![slice_ptr],
                    track_caller: CallerLocation::None,
                },
                U32,
                NO_ORIGIN,
            );
            let al = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: fx.s_align_of_val,
                    types: vec![SLICE_U32],
                    fallback: None,
                    args: vec![slice_ptr],
                    track_caller: CallerLocation::None,
                },
                U32,
                NO_ORIGIN,
            );
            let bb_dealloc = b.block();
            let bb_ret = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: sz,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, bb_ret)],
                    default: BlockTarget::bare(bb_dealloc),
                },
            );
            let raw_u8 = b.op(
                bb_dealloc,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice_ptr,
                    from: PTR_SLICE_U32,
                    to: PTR_U8,
                },
                PTR_U8,
                NO_ORIGIN,
            );
            b.effect(
                bb_dealloc,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 799,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_dealloc_raw,
                    },
                    args: vec![raw_u8, sz, al],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                },
                NO_ORIGIN,
            );
            b.terminate(bb_dealloc, RTerm::Goto(BlockTarget::bare(bb_ret)));
            b.terminate(bb_ret, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let mk_caller = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 711,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOX_SLICE_U32],
                    result: UNIT,
                },
            );
            let arg = b.param(BOX_SLICE_U32, NO_ORIGIN);
            let cell = b.cell(BOX_SLICE_U32, true, NO_ORIGIN);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: arg },
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 710,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_dg_box_slice,
                    }),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_dg = JsName::new("core$ptr$drop_glue$box_slice_u32".to_owned());
        let n_caller = JsName::new("caller_box_slice".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            n_dg.clone(),
            mk_item(
                n_dg.as_str(),
                710,
                BodySemantic::DropGlue {
                    ty: BOX_SLICE_U32,
                    loop_bound: DropGlueLoop::General,
                },
            ),
        );
        table.insert(
            n_caller.clone(),
            mk_item(n_caller.as_str(), 711, BodySemantic::Ordinary),
        );

        let heap_unreg = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let mut funcs = BTreeMap::new();
        funcs.insert(n_dg.clone(), Ok(mk_dg_box_slice()));
        funcs.insert(n_caller.clone(), Ok(mk_caller()));

        let modified = run(&table, &mut funcs, &heap_unreg);
        assert!(
            modified.contains(&n_dg),
            "Box<[u32]> drop_glue using align_of_val + size_of_val + TypedDeallocRaw must prune"
        );
        assert!(
            modified.contains(&n_caller),
            "caller Drop targeting pruned Box<[u32]> drop_glue must rewrite to DropGlue::None"
        );
        let pruned_dg = funcs[&n_dg].as_ref().unwrap().as_func();
        assert_eq!(pruned_dg.blocks.len(), 1);
        assert!(pruned_dg.blocks[RBlockId(0)].plain_ops.is_empty());
        assert!(
            funcs[&n_caller].as_ref().unwrap().as_func().blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .any(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ))
        );

        // Fail-closed: when `raw_alloc_reachable` is true, `TypedDeallocRaw` is NOT no-op.
        let heap_raw = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let mut funcs_raw = BTreeMap::new();
        funcs_raw.insert(n_dg.clone(), Ok(mk_dg_box_slice()));
        funcs_raw.insert(n_caller, Ok(mk_caller()));
        let mod_raw = run(&table, &mut funcs_raw, &heap_raw);
        assert!(
            !mod_raw.contains(&n_dg),
            "TypedDeallocRaw drop_glue must NOT prune when raw_alloc_reachable is true"
        );
    }

    struct VecBufDropFixture {
        interns: std::sync::Arc<crate::jir::interns::Interns>,
        path_id: mires_object::jir::StrId,
        s_raw_drop: mires_object::jir::StrId,
        s_dealloc: mires_object::jir::StrId,
        s_elem_drop: mires_object::jir::StrId,
    }

    fn build_vec_buf_drop_fixture() -> VecBufDropFixture {
        use mires_object::jir::types::{DropKind, PointerForm};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const UNIT: TypeId = TypeId(800);
        const RAW_VEC: TypeId = TypeId(801);
        const DROPPABLE: TypeId = TypeId(802);
        const VEC_OK: TypeId = TypeId(803);
        const PTR_VEC_OK: TypeId = TypeId(804);
        const VEC_DISQ: TypeId = TypeId(805);
        const PTR_VEC_DISQ: TypeId = TypeId(806);
        const PTR_U8: TypeId = TypeId(807);

        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let mut interns = test_interns();
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_vec = interns.intern_str("Vec");
        let s_raw_vec = interns.intern_str("RawVec");
        let s_droppable = interns.intern_str("Droppable");
        let s_raw_drop = interns.intern_str("core$ptr$drop_glue$raw_vec");
        let s_dealloc = interns.intern_str("mires_typed_dealloc");
        let s_elem_drop = interns.intern_str("core$ptr$drop_glue$droppable");
        let path_id = interns.intern_str("vec_buf_drop_test");

        let ind_js = |id| {
            let mut f = plain_js_facts(id);
            f.is_indirect = true;
            f.needs_clone = true;
            f
        };
        let thin_ref = |id| {
            let mut f = plain_js_facts(id);
            f.shape = JsShape::Pointer(PointerForm::Thin);
            f
        };

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js_facts(UNIT),
        });
        interns.intern_type(TypeDescriptor {
            id: RAW_VEC,
            name: Some(s_raw_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 801,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_raw_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8).with_drop(DropKind::Own),
            js: ind_js(RAW_VEC),
        });
        interns.intern_type(TypeDescriptor {
            id: DROPPABLE,
            name: Some(s_droppable),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 802,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_droppable,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: ind_js(DROPPABLE),
        });
        for (vid, pid) in [(VEC_OK, PTR_VEC_OK), (VEC_DISQ, PTR_VEC_DISQ)] {
            interns.intern_type(TypeDescriptor {
                id: vid,
                name: Some(s_vec),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 810,
                    },
                    args: vec![DROPPABLE],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: RAW_VEC,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: U32,
                                offset: 16,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(24, align8).with_drop(DropKind::Own),
                js: ind_js(vid),
            });
            interns.intern_type(TypeDescriptor {
                id: pid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vid,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, align8),
                js: thin_ref(pid),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: PTR_U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: plain_js_facts(PTR_U8),
        });
        VecBufDropFixture {
            interns: Arc::new(interns),
            path_id,
            s_raw_drop,
            s_dealloc,
            s_elem_drop,
        }
    }

    #[test]
    fn prunes_qualified_vec_buf_drop_while_preserving_from_raw_disqualified_vec_and_typed_dealloc()
    {
        use crate::analysis::heap::{HeapPlanExt, TypedHeapMode};
        use mires_jir_ssa::repr::PreAbi;
        use mires_object::jir::semantic::DirectItemRef;

        const UNIT: TypeId = TypeId(800);
        const RAW_VEC: TypeId = TypeId(801);
        const VEC_OK: TypeId = TypeId(803);
        const PTR_VEC_OK: TypeId = TypeId(804);
        const VEC_DISQ: TypeId = TypeId(805);
        const PTR_VEC_DISQ: TypeId = TypeId(806);
        const PTR_U8: TypeId = TypeId(807);

        let fx = build_vec_buf_drop_fixture();
        let ty_table = &fx.interns.types;
        let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
            let mut item = make_synthetic_link_item(
                name,
                DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                UNIT,
                semantic,
                fx.path_id,
                &fx.interns,
            );
            item.allocator_provider = mires_object::item::AllocatorProvider::Default;
            item
        };

        let mk_vec_dg = |hash: u64, ptr_ty: TypeId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ptr_ty],
                    result: UNIT,
                },
            );
            let v = b.param(ptr_ty, NO_ORIGIN);
            // Impure element drop keeps the Vec drop glue itself live, while `.buf` drop is
            // eligible for pruning on qualified `NativeVec`s only.
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 850,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_elem_drop,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(v),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RAW_VEC,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 820,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_raw_drop,
                    }),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let mk_raw_vec_dg = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 820,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_U8],
                    result: UNIT,
                },
            );
            let p = b.param(PTR_U8, NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 821,
                            },
                            instantiation: 0,
                        },
                        link_name: fx.s_dealloc,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_ok = JsName::new("core$ptr$drop_glue$vec_ok".to_owned());
        let n_disq = JsName::new("core$ptr$drop_glue$vec_disq".to_owned());
        let n_raw = JsName::new("core$ptr$drop_glue$raw_vec".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_ok.clone(),
            mk_item(
                n_ok.as_str(),
                830,
                BodySemantic::DropGlue {
                    ty: VEC_OK,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            n_disq.clone(),
            mk_item(
                n_disq.as_str(),
                831,
                BodySemantic::DropGlue {
                    ty: VEC_DISQ,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            ),
        );
        table.insert(
            n_raw.clone(),
            mk_item(
                n_raw.as_str(),
                820,
                BodySemantic::DropGlue {
                    ty: RAW_VEC,
                    loop_bound: DropGlueLoop::General,
                },
            ),
        );

        let mut heap = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::Unregistered)
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let mut ext = HeapPlanExt::default();
        ext.vec_from_raw_disqualified.insert(VEC_DISQ);
        heap.set_ext(ext);

        let mut funcs = BTreeMap::new();
        funcs.insert(n_ok.clone(), Ok(mk_vec_dg(830, PTR_VEC_OK)));
        funcs.insert(n_disq.clone(), Ok(mk_vec_dg(831, PTR_VEC_DISQ)));
        funcs.insert(n_raw.clone(), Ok(mk_raw_vec_dg()));

        let modified = run(&table, &mut funcs, &heap);
        assert!(
            modified.contains(&n_ok),
            "qualified Vec<Droppable> drop_glue must clear its RawVec .buf drop"
        );
        assert!(
            !modified.contains(&n_disq),
            "vec_from_raw_disqualified Vec drop_glue must preserve its RawVec .buf drop"
        );
        assert!(
            !modified.contains(&n_raw),
            "RawVec drop_glue calling TypedDealloc must NOT prune when vec_from_raw_disqualified is active"
        );
        assert!(
            funcs[&n_ok].as_ref().unwrap().blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .any(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )),
            "qualified Vec<Droppable> .buf drop must rewrite to DropGlue::None"
        );
        assert!(
            funcs[&n_disq].as_ref().unwrap().blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .any(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::Direct(_),
                        ..
                    }
                )),
            "disqualified Vec .buf drop must remain DropGlue::Direct"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests coinductive SCC pruning of recursive Quad { kids: [Option<Box<Quad>>; 4] } vs custom Drop"
    )]
    fn coinductive_scc_prunes_recursive_quad_box_tree_while_preserving_custom_drop() {
        use crate::analysis::heap::TypedHeapMode;
        use mires_jir_ssa::repr::PreAbi;
        use mires_object::jir::semantic::DirectItemRef;
        use mires_object::jir::types::{
            DropKind, EnumMeta, EnumTagLayout, VariantDescriptor, VariantIdx,
        };
        use std::num::NonZeroU64;
        use std::sync::Arc;

        let run_case = |custom_drop: bool| {
            const UNIT: TypeId = TypeId(900);
            const QUAD: TypeId = TypeId(901);
            const BOX_QUAD: TypeId = TypeId(902);
            const OPT_BOX_QUAD: TypeId = TypeId(903);
            const ARR_KIDS: TypeId = TypeId(904);
            const CUSTOM_LEAF: TypeId = TypeId(905);
            const PTR_QUAD: TypeId = TypeId(906);
            const PTR_BOX: TypeId = TypeId(907);
            const PTR_OPT: TypeId = TypeId(908);

            let mut interns = Interns::new();
            let path_id = interns.intern_str("quad_test::drop");
            let s_quad = interns.intern_str("Quad");
            let s_kids = interns.intern_str("kids");
            let s_leaf = interns.intern_str("leaf");
            let s_box = interns.intern_str("Box");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_f0 = interns.intern_str("_0");
            let s_dg_quad = interns.intern_str("dg_quad");
            let s_dg_opt = interns.intern_str("dg_opt_box_quad");
            let s_dg_box = interns.intern_str("dg_box_quad");
            let s_box_drop = interns.intern_str("box_drop_quad");
            let s_custom_side_effect = interns.intern_str("custom_drop_side_effect");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, NonZeroU64::MIN),
                js: JsFacts::plain(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: U32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(U32),
            });
            interns.intern_type(TypeDescriptor {
                id: BOOL,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts::plain(BOOL),
            });
            interns.intern_type(TypeDescriptor {
                id: CUSTOM_LEAF,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 905,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_leaf,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
                js: JsFacts::plain(CUSTOM_LEAF),
            });
            interns.intern_type(TypeDescriptor {
                id: BOX_QUAD,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 902,
                    },
                    args: vec![QUAD],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
                js: JsFacts::plain(BOX_QUAD),
            });
            interns.intern_type(TypeDescriptor {
                id: OPT_BOX_QUAD,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 903,
                    },
                    args: vec![BOX_QUAD],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: BOX_QUAD,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(OPT_BOX_QUAD),
            });
            interns.intern_type(TypeDescriptor {
                id: ARR_KIDS,
                name: None,
                kind: TypeKind::Array {
                    element: OPT_BOX_QUAD,
                    length: 4,
                },
                layout: LayoutFacts::sized(16, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(ARR_KIDS),
            });
            let mut quad_fields = vec![FieldDescriptor {
                key: FieldKey::Name(s_kids),
                ty: ARR_KIDS,
                offset: 0,
            }];
            if custom_drop {
                quad_fields.push(FieldDescriptor {
                    key: FieldKey::Name(s_leaf),
                    ty: CUSTOM_LEAF,
                    offset: 16,
                });
            }
            interns.intern_type(TypeDescriptor {
                id: QUAD,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 901,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_quad,
                        fields: IndexVec::from(quad_fields),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(20, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(QUAD)
                },
            });
            for (ptr_id, pointee) in [
                (PTR_QUAD, QUAD),
                (PTR_BOX, BOX_QUAD),
                (PTR_OPT, OPT_BOX_QUAD),
            ] {
                interns.intern_type(TypeDescriptor {
                    id: ptr_id,
                    name: None,
                    kind: TypeKind::RawPointer {
                        pointee,
                        mutable: true,
                    },
                    layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                    js: JsFacts::plain(ptr_id),
                });
            }
            let _ = VariantIdx(0);
            let interns = Arc::new(interns);
            let ty_table = &interns.types;

            let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
                let mut item = make_synthetic_link_item(
                    name,
                    DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    UNIT,
                    semantic,
                    path_id,
                    &interns,
                );
                item.allocator_provider = mires_object::item::AllocatorProvider::Default;
                item
            };

            let d_dg_quad = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 910,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_quad,
            };
            let d_dg_opt = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 911,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_opt,
            };
            let d_dg_box = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 912,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_box,
            };

            // 1. `dg_quad(ptr: *mut Quad)`: contains a CFG loop over `[Option<Box<Quad>>; 4]`
            //    calling `dg_opt_box_quad`, plus (when `custom_drop`) an impure custom drop call.
            let mut bq = FuncBuilder::new(
                d_dg_quad.item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_QUAD],
                    result: UNIT,
                },
            );
            let q_ptr = bq.param(PTR_QUAD, NO_ORIGIN);
            let b_loop = bq.block();
            let b_done = bq.block();
            let c0 = bq.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                NO_ORIGIN,
            );
            let idx_param = bq.block_param(b_loop, U32, NO_ORIGIN);
            bq.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget {
                    block: b_loop,
                    args: vec![c0],
                }),
            );
            bq.effect(
                b_loop,
                OpKind::Drop {
                    root: Root::Value(q_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ARR_KIDS,
                        },
                        Proj::Index(idx_param),
                    ],
                    glue: DropGlue::Direct(d_dg_opt),
                },
                NO_ORIGIN,
            );
            let c1 = bq.op(
                b_loop,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                NO_ORIGIN,
            );
            let next_i = bq.op(
                b_loop,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: idx_param,
                    r: c1,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            let c4 = bq.op(
                b_loop,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                NO_ORIGIN,
            );
            let done_cond = bq.op(
                b_loop,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: next_i,
                    r: c4,
                    ty: U32,
                },
                BOOL,
                NO_ORIGIN,
            );
            bq.terminate(
                b_loop,
                RTerm::Switch {
                    scrut: done_cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: b_loop,
                            args: vec![next_i],
                        },
                    }],
                    default: BlockTarget::bare(b_done),
                },
            );
            if custom_drop {
                bq.effect(
                    b_done,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 999,
                                },
                                instantiation: 0,
                            },
                            link_name: s_custom_side_effect,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    NO_ORIGIN,
                );
            }
            bq.terminate(b_done, RTerm::Return(None));

            // 2. `dg_opt_box_quad(ptr: *mut Option<Box<Quad>>)`: drops `Some(Box<Quad>)`.
            let mut bo = FuncBuilder::new(
                d_dg_opt.item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_OPT],
                    result: UNIT,
                },
            );
            let o_ptr = bo.param(PTR_OPT, NO_ORIGIN);
            bo.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(o_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: BOX_QUAD,
                        },
                    ],
                    glue: DropGlue::Direct(d_dg_box),
                },
                NO_ORIGIN,
            );
            bo.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            // 3. `dg_box_quad(ptr: *mut Box<Quad>)`: recursively drops `Quad` then calls `BoxDrop`.
            let mut bb = FuncBuilder::new(
                d_dg_box.item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_BOX],
                    result: UNIT,
                },
            );
            let b_ptr = bb.param(PTR_BOX, NO_ORIGIN);
            bb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(b_ptr),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(d_dg_quad),
                },
                NO_ORIGIN,
            );
            bb.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 913,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_drop,
                    },
                    args: vec![b_ptr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxDrop),
                },
                NO_ORIGIN,
            );
            bb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            // 4. `caller(q: Quad)`: drops `q` via `dg_quad`.
            let mut bc = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 914,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![QUAD],
                    result: UNIT,
                },
            );
            let cq = bc.param(QUAD, NO_ORIGIN);
            bc.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(cq),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_quad),
                },
                NO_ORIGIN,
            );
            bc.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            let n_quad = JsName::new("dg_quad".to_owned());
            let n_opt = JsName::new("dg_opt_box_quad".to_owned());
            let n_box = JsName::new("dg_box_quad".to_owned());
            let n_caller = JsName::new("caller".to_owned());

            let mut table = BTreeMap::new();
            table.insert(
                n_quad.clone(),
                mk_item(
                    "dg_quad",
                    910,
                    BodySemantic::DropGlue {
                        ty: QUAD,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            );
            table.insert(
                n_opt.clone(),
                mk_item(
                    "dg_opt_box_quad",
                    911,
                    BodySemantic::DropGlue {
                        ty: OPT_BOX_QUAD,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            );
            table.insert(
                n_box.clone(),
                mk_item(
                    "dg_box_quad",
                    912,
                    BodySemantic::DropGlue {
                        ty: BOX_QUAD,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            );
            table.insert(
                n_caller.clone(),
                mk_item("caller", 914, BodySemantic::Ordinary),
            );

            let mut funcs = BTreeMap::new();
            funcs.insert(
                n_quad,
                Ok(bq.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );
            funcs.insert(
                n_opt,
                Ok(bo.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );
            funcs.insert(
                n_box,
                Ok(bb.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );
            funcs.insert(
                n_caller,
                Ok(bc.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );

            let heap = HeapPlan::default()
                .with_typed_heap_mode(TypedHeapMode::Unregistered)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let modified = run(&table, &mut funcs, &heap);
            (modified, funcs)
        };

        // Positive: recursive `Quad { kids: [Option<Box<Quad>>; 4] }` SCC prunes completely!
        let (mod_ok, funcs_ok) = run_case(false);
        for name in ["dg_quad", "dg_opt_box_quad", "dg_box_quad", "caller"] {
            assert!(
                mod_ok.contains(name),
                "recursive Box<Quad> SCC member `{name}` must be pruned"
            );
        }
        for dg in ["dg_quad", "dg_opt_box_quad", "dg_box_quad"] {
            let f = funcs_ok[dg].as_ref().unwrap();
            assert_eq!(f.blocks.len(), 1, "{dg} must collapse to 1 empty block");
            assert_eq!(f.blocks[RBlockId(0)].op_count(), 0, "{dg} must have 0 ops");
            assert!(matches!(f.blocks[RBlockId(0)].term, RTerm::Return(None)));
        }
        assert!(
            funcs_ok["caller"].as_ref().unwrap().blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .all(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )),
            "caller OpKind::Drop on Quad must rewrite to DropGlue::None"
        );

        // Negative: custom Drop inside Quad keeps the ENTIRE SCC and caller drop live!
        let (mod_custom, funcs_custom) = run_case(true);
        assert!(
            mod_custom.is_empty(),
            "recursive Quad containing custom Drop must NOT prune any SCC member: {mod_custom:?}"
        );
        assert!(
            funcs_custom["caller"].as_ref().unwrap().blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .any(|op| matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::Direct(_),
                        ..
                    }
                )),
            "caller OpKind::Drop on Quad with custom Drop must stay DropGlue::Direct"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests positive dead-region Rc drop elision and 6 fail-closed negative scenarios"
    )]
    fn elides_dead_region_rc_drops_and_fails_closed() {
        use crate::analysis::heap::TypedHeapMode;
        use mires_jir_ssa::repr::{InvokeOp, PreAbi, ThrowingOpKind};
        use mires_object::jir::semantic::DirectItemRef;
        use mires_object::jir::types::DropKind;
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const UNIT: TypeId = TypeId(10);
        const RC_U32: TypeId = TypeId(11);
        const REF_RC: TypeId = TypeId(12);
        const MUT_REF_RC: TypeId = TypeId(13);
        const CUSTOM_VAL: TypeId = TypeId(14);
        const RC_CUSTOM: TypeId = TypeId(15);
        const PTR_RC: TypeId = TypeId(16);

        let mut interns = test_interns();
        let path_id = interns.intern_str("test_mod");
        let s_rc = interns.intern_str("Rc");
        let s_custom = interns.intern_str("CustomDrop");
        let s_f0 = interns.intern_str("_0");
        let s_rc_new = interns.intern_str("rc_new");
        let s_rc_get_mut = interns.intern_str("rc_get_mut");
        let s_rc_downgrade = interns.intern_str("rc_downgrade");
        let s_dg_rc = interns.intern_str("dg_rc");
        let s_dg_rc_custom = interns.intern_str("dg_rc_custom");
        let s_helper_get_mut = interns.intern_str("helper_get_mut");

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::MIN),
            js: JsFacts::plain(UNIT),
        });
        interns.intern_type(TypeDescriptor {
            id: CUSTOM_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 601,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_custom,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
            js: JsFacts::plain(CUSTOM_VAL),
        });
        for (id, inner_ty, hash) in [(RC_U32, U32, 602u64), (RC_CUSTOM, CUSTOM_VAL, 603)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: inner_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(id)
                },
            });
        }
        for (id, mutable) in [(REF_RC, false), (MUT_REF_RC, true)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: RC_U32,
                    mutable,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(id),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: PTR_RC,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: RC_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(PTR_RC),
        });

        let interns = Arc::new(interns);
        let ty_table = &interns.types;

        let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
            let mut item = make_synthetic_link_item(
                name,
                DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                UNIT,
                semantic,
                path_id,
                &interns,
            );
            item.allocator_provider = mires_object::item::AllocatorProvider::Default;
            item
        };
        let d_dg_rc = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 610,
                },
                instantiation: 0,
            },
            link_name: s_dg_rc,
        };
        let d_dg_rc_custom = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 611,
                },
                instantiation: 0,
            },
            link_name: s_dg_rc_custom,
        };
        let rc_new_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 612,
                },
                instantiation: 0,
            },
            link_name: s_rc_new,
        };
        let rc_get_mut_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 613,
                },
                instantiation: 0,
            },
            link_name: s_rc_get_mut,
        };
        let rc_downgrade_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 614,
                },
                instantiation: 0,
            },
            link_name: s_rc_downgrade,
        };
        let helper_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 615,
                },
                instantiation: 0,
            },
            link_name: s_helper_get_mut,
        };

        let drop_glues_of = |func: &Func| -> Vec<bool> {
            func.blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .filter_map(|op| match op.kind {
                    OpKind::Drop { glue, .. } => Some(matches!(glue, DropGlue::None)),
                    _ => None,
                })
                .collect()
        };

        // Helper `helper_get_mut(r: &mut Rc<u32>)`: non-escaping, observes refcount via RcGetMut.
        let build_helper = || {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 615,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![MUT_REF_RC],
                    result: UNIT,
                },
            );
            let r = b.param(MUT_REF_RC, NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_get_mut_callee,
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let run_single = |target_func: VerifiedFunc<PreAbi>,
                          typed_mode: TypedHeapMode,
                          include_helper: bool|
         -> (BTreeSet<JsName>, VerifiedFunc<PreAbi>) {
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            table.insert(
                JsName::new("target".to_owned()),
                mk_item("target", 620, BodySemantic::Ordinary),
            );
            funcs.insert(JsName::new("target".to_owned()), Ok(target_func));
            if include_helper {
                table.insert(
                    JsName::new("helper_get_mut".to_owned()),
                    mk_item("helper_get_mut", 615, BodySemantic::Ordinary),
                );
                funcs.insert(JsName::new("helper_get_mut".to_owned()), Ok(build_helper()));
            }
            let heap = HeapPlan::default()
                .with_typed_heap_mode(typed_mode)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let modified = run(&table, &mut funcs, &heap);
            let out = funcs
                .remove(&JsName::new("target".to_owned()))
                .unwrap()
                .unwrap();
            (modified, out)
        };

        // 1. Positive: non-escaping local `Rc<u32>` calls `Rc::get_mut` then drops at exit -> elided!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
            );
            let c0 = b.op(FuncBuilder::ENTRY, u32_const(42), U32, NO_ORIGIN);
            let rc_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_U32,
                NO_ORIGIN,
            );
            let cell = b.cell(RC_U32, true, NO_ORIGIN);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: rc_v },
                NO_ORIGIN,
            );
            let r_mut = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_RC,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_get_mut_callee,
                    args: vec![r_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
                },
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();

            let (modified, out) = run_single(vf.clone(), TypedHeapMode::Unregistered, false);
            assert!(modified.contains("target"));
            assert_eq!(drop_glues_of(&out), vec![true]);

            // Fail closed when TypedHeapMode::Off!
            let (mod_off, out_off) = run_single(vf, TypedHeapMode::Off, false);
            assert!(!mod_off.contains("target"));
            assert_eq!(drop_glues_of(&out_off), vec![false]);
        }

        // 2. Positive + Negative in one function: interprocedural helper calling `Rc::get_mut`
        //    after drop 1 (kept!) and before drop 2 at exit (elided!).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
            );
            let c0 = b.op(FuncBuilder::ENTRY, u32_const(7), U32, NO_ORIGIN);
            let rc_a = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_U32,
                NO_ORIGIN,
            );
            let cell = b.cell(RC_U32, true, NO_ORIGIN);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: rc_a },
                NO_ORIGIN,
            );
            // Drop 1 BEFORE `helper_get_mut` -> MUST STAY LIVE!
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(rc_a),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            let r_mut = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_RC,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: helper_callee,
                    args: vec![r_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            // Drop 2 AFTER `helper_get_mut` at exit -> MUST BE ELIDED!
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();

            let (modified, out) = run_single(vf, TypedHeapMode::Unregistered, true);
            assert!(modified.contains("target"));
            assert_eq!(
                drop_glues_of(&out),
                vec![false, true],
                "drop before helper_get_mut must stay live; exit drop after helper_get_mut must elide"
            );
        }

        // 3. Fail closed: `Rc<u32>` parameter (escapes caller) -> NOT elided.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![RC_U32],
                    result: UNIT,
                },
            );
            let p = b.param(RC_U32, NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();
            let (_, out) = run_single(vf, TypedHeapMode::Unregistered, false);
            assert_eq!(drop_glues_of(&out), vec![false]);
        }

        // 4. Fail closed: `Rc<u32>` returned -> NOT elided.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: RC_U32,
                },
            );
            let c0 = b.op(FuncBuilder::ENTRY, u32_const(1), U32, NO_ORIGIN);
            let r1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_U32,
                NO_ORIGIN,
            );
            let r2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_U32,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(r1),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r2)));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();
            let (_, out) = run_single(vf, TypedHeapMode::Unregistered, false);
            assert_eq!(drop_glues_of(&out), vec![false]);
        }

        // 5. Fail closed: custom Drop inside `Rc<CustomDrop>` -> NOT elided.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
            );
            let c0 = b.op(FuncBuilder::ENTRY, u32_const(1), U32, NO_ORIGIN);
            let rc_c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_CUSTOM,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(rc_c),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc_custom),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();
            let (_, out) = run_single(vf, TypedHeapMode::Unregistered, false);
            assert_eq!(drop_glues_of(&out), vec![false]);
        }

        // 6. Fail closed: `Weak` / unwhitelisted `Rc::downgrade` call -> NOT elided.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
            );
            let c0 = b.op(FuncBuilder::ENTRY, u32_const(1), U32, NO_ORIGIN);
            let rc_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_U32,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_downgrade_callee,
                    args: vec![rc_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(rc_v),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();
            let (_, out) = run_single(vf, TypedHeapMode::Unregistered, false);
            assert_eq!(drop_glues_of(&out), vec![false]);
        }

        // 7. Fail closed: `Rc::get_mut` reachable ONLY across an `Invoke` unwind edge -> NOT elided!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 620,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
            );
            let b_normal = b.block();
            let b_unwind = b.block();
            let c0 = b.op(FuncBuilder::ENTRY, u32_const(5), U32, NO_ORIGIN);
            let rc_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: rc_new_callee,
                    args: vec![c0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                RC_U32,
                NO_ORIGIN,
            );
            let cell = b.cell(RC_U32, true, NO_ORIGIN);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: rc_v },
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(rc_v),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_rc),
                },
                NO_ORIGIN,
            );
            let invoke_op = InvokeOp::effect(
                NO_ORIGIN,
                ThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 699,
                            },
                            instantiation: 0,
                        },
                        link_name: s_rc_new,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecNew),
                },
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Invoke {
                    op: Box::new(invoke_op),
                    normal: BlockTarget::bare(b_normal),
                    unwind: BlockTarget::bare(b_unwind),
                },
            );
            b.terminate(b_normal, RTerm::Return(None));
            let r_mut = b.op(
                b_unwind,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_RC,
                NO_ORIGIN,
            );
            b.effect(
                b_unwind,
                OpKind::Call {
                    callee: rc_get_mut_callee,
                    args: vec![r_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
                },
                NO_ORIGIN,
            );
            b.terminate(b_unwind, RTerm::Return(None));
            let vf = b.finish().into_verified::<PreAbi>(ty_table).unwrap();
            let (_, out) = run_single(vf, TypedHeapMode::Unregistered, false);
            assert_eq!(
                drop_glues_of(&out),
                vec![false],
                "drop before Invoke whose unwind pad observes RcGetMut must stay live"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests closed-world Box<dyn Trait> drop pruning across None, pure-String, custom-Drop, and open-world cases"
    )]
    fn prunes_closed_world_trivial_box_dyn_drops_and_fails_closed() {
        use crate::analysis::heap::TypedHeapMode;
        use mires_jir_ssa::repr::PreAbi;
        use mires_object::jir::semantic::{Body, DirectItemRef};
        use mires_object::jir::types::DropKind;
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const TRAIT_DEF: DefinitionId = DefinitionId {
            crate_id: 2,
            local_hash: 700,
        };
        const UNIT: TypeId = TypeId(20);
        const DYN_TY: TypeId = TypeId(21);
        const BOX_DYN: TypeId = TypeId(22);
        const PTR_BOX_DYN: TypeId = TypeId(23);
        const STR_TY: TypeId = TypeId(24);
        const WITH_STR: TypeId = TypeId(25);
        const PTR_WITH_STR: TypeId = TypeId(26);
        const CUSTOM_IMPL: TypeId = TypeId(27);
        const PTR_CUSTOM: TypeId = TypeId(28);
        const PTR_DYN: TypeId = TypeId(29);

        let run_case = |mode: u8| -> (BTreeSet<JsName>, bool) {
            // mode 0: closed-world `drop_in_place == None` -> prunes!
            // mode 1: closed-world `drop_in_place == Some(dg_with_str)` + native_string -> prunes!
            // mode 2: closed-world with one custom-Drop impl -> fails closed!
            // mode 3: open-world exported fn taking `Box<dyn Trait>` -> fails closed!
            let mut interns = test_interns();
            let path_id = interns.intern_str("test_mod");
            let s_box = interns.intern_str("Box");
            let s_str = interns.intern_str("String");
            let s_with_str = interns.intern_str("WithStr");
            let s_custom = interns.intern_str("CustomImpl");
            let s_f0 = interns.intern_str("_0");
            let s_dg_box_dyn = interns.intern_str("dg_box_dyn");
            let s_dg_with_str = interns.intern_str("dg_with_str");
            let s_dg_custom = interns.intern_str("dg_custom");
            let s_box_drop = interns.intern_str("box_drop");
            let s_side_effect = interns.intern_str("side_effect");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, NonZeroU64::MIN),
                js: JsFacts::plain(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: DYN_TY,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        TRAIT_DEF,
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(DYN_TY),
            });
            interns.intern_type(TypeDescriptor {
                id: PTR_DYN,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: DYN_TY,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(PTR_DYN),
            });
            interns.intern_type(TypeDescriptor {
                id: BOX_DYN,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 701,
                    },
                    args: vec![DYN_TY],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: PTR_DYN,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(BOX_DYN)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 702,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_str,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(STR_TY),
            });
            interns.intern_type(TypeDescriptor {
                id: WITH_STR,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 703,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_with_str,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: STR_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(WITH_STR),
            });
            interns.intern_type(TypeDescriptor {
                id: CUSTOM_IMPL,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 704,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_custom,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: U32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
                js: JsFacts::plain(CUSTOM_IMPL),
            });
            for (ptr_id, pointee) in [
                (PTR_BOX_DYN, BOX_DYN),
                (PTR_WITH_STR, WITH_STR),
                (PTR_CUSTOM, CUSTOM_IMPL),
            ] {
                interns.intern_type(TypeDescriptor {
                    id: ptr_id,
                    name: None,
                    kind: TypeKind::RawPointer {
                        pointee,
                        mutable: true,
                    },
                    layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                    js: JsFacts::plain(ptr_id),
                });
            }

            let interns = Arc::new(interns);
            let ty_table = &interns.types;

            let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
                let mut item = make_synthetic_link_item(
                    name,
                    DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    UNIT,
                    semantic,
                    path_id,
                    &interns,
                );
                item.allocator_provider = mires_object::item::AllocatorProvider::Default;
                item
            };

            let d_dg_box_dyn = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 710,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_box_dyn,
            };
            let d_dg_with_str = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 711,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_with_str,
            };
            let d_dg_custom = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 712,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_custom,
            };

            // `dg_box_dyn(p: *mut Box<dyn Trait>)`: `Drop(Dynamic, (*p).deref)` + `BoxDrop(p)`.
            let mut b_bd = FuncBuilder::new(
                d_dg_box_dyn.item,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_BOX_DYN],
                    result: UNIT,
                },
            );
            let p_bd = b_bd.param(PTR_BOX_DYN, NO_ORIGIN);
            b_bd.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p_bd),
                    path: vec![Proj::Deref, Proj::Deref],
                    glue: DropGlue::Dynamic,
                },
                NO_ORIGIN,
            );
            b_bd.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 713,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_drop,
                    },
                    args: vec![p_bd],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxDrop),
                },
                NO_ORIGIN,
            );
            b_bd.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            // `caller(x: Box<dyn Trait>)`: drops `x` via `dg_box_dyn`.
            let mut b_caller = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 714,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOX_DYN],
                    result: UNIT,
                },
            );
            let cx = b_caller.param(BOX_DYN, NO_ORIGIN);
            b_caller.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(cx),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_dg_box_dyn),
                },
                NO_ORIGIN,
            );
            b_caller.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            let mk_vtable = |name: &str,
                             hash: u64,
                             concrete: TypeId,
                             drop: Option<DirectItemRef>| {
                let mut item = mk_item(name, hash, BodySemantic::Ordinary);
                item.kind = ItemKind::Vtable;
                let vt_body = Body::Vtable(mires_object::jir::semantic::VtableBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: hash,
                        },
                        instantiation: 0,
                    },
                    concrete,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        TRAIT_DEF,
                    )),
                    drop_in_place: drop,
                    size: 4,
                    align: NonZeroU64::new(4).unwrap(),
                    methods: Vec::new(),
                });
                item.jir = crate::item::LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::new(name.to_owned()),
                        Some(vt_body.item()),
                    )
                    .with_kind(ItemKind::Vtable),
                    vt_body,
                    crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                    Arc::clone(&interns),
                );
                item
            };

            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            table.insert(
                JsName::new("dg_box_dyn".to_owned()),
                mk_item(
                    "dg_box_dyn",
                    710,
                    BodySemantic::DropGlue {
                        ty: BOX_DYN,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            );
            funcs.insert(
                JsName::new("dg_box_dyn".to_owned()),
                Ok(b_bd.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );

            let mut caller_item = mk_item("caller", 714, BodySemantic::Ordinary);
            if mode == 3 {
                // Export `caller(Box<dyn Trait>)` so `TRAIT_DEF` is open-world!
                caller_item.linkage =
                    mires_object::object::Linkage::exported(JsName::new("caller".to_owned()));
                let fn_body = Body::Function(mires_object::jir::semantic::FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 714,
                        },
                        instantiation: 0,
                    },
                    signature: Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![BOX_DYN],
                        result: UNIT,
                    },
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
                caller_item.jir = crate::item::LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::new("caller".to_owned()),
                        Some(fn_body.item()),
                    ),
                    fn_body,
                    crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                    Arc::clone(&interns),
                );
            }
            table.insert(JsName::new("caller".to_owned()), caller_item);
            funcs.insert(
                JsName::new("caller".to_owned()),
                Ok(b_caller.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );

            match mode {
                0 | 3 => {
                    table.insert(
                        JsName::new("vt_u32".to_owned()),
                        mk_vtable("vt_u32", 720, U32, None),
                    );
                }
                1 => {
                    // `dg_with_str` drops only a `String` field (no-op under `native_string_enabled`).
                    let mut b_ws = FuncBuilder::new(
                        d_dg_with_str.item,
                        Signature {
                            abi: AbiSignature {
                                parameters: 1,
                                ..AbiSignature::default()
                            },
                            arguments: vec![PTR_WITH_STR],
                            result: UNIT,
                        },
                    );
                    let p_ws = b_ws.param(PTR_WITH_STR, NO_ORIGIN);
                    b_ws.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Drop {
                            root: Root::Value(p_ws),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: STR_TY,
                                },
                            ],
                            glue: DropGlue::None,
                        },
                        NO_ORIGIN,
                    );
                    b_ws.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    table.insert(
                        JsName::new("dg_with_str".to_owned()),
                        mk_item(
                            "dg_with_str",
                            711,
                            BodySemantic::DropGlue {
                                ty: WITH_STR,
                                loop_bound: DropGlueLoop::General,
                            },
                        ),
                    );
                    funcs.insert(
                        JsName::new("dg_with_str".to_owned()),
                        Ok(b_ws.finish().into_verified::<PreAbi>(ty_table).unwrap()),
                    );
                    table.insert(
                        JsName::new("vt_with_str".to_owned()),
                        mk_vtable("vt_with_str", 721, WITH_STR, Some(d_dg_with_str)),
                    );
                }
                _ => {
                    let mut b_cu = FuncBuilder::new(
                        d_dg_custom.item,
                        Signature {
                            abi: AbiSignature {
                                parameters: 1,
                                ..AbiSignature::default()
                            },
                            arguments: vec![PTR_CUSTOM],
                            result: UNIT,
                        },
                    );
                    let _ = b_cu.param(PTR_CUSTOM, NO_ORIGIN);
                    b_cu.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 799,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_side_effect,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        NO_ORIGIN,
                    );
                    b_cu.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    table.insert(
                        JsName::new("dg_custom".to_owned()),
                        mk_item(
                            "dg_custom",
                            712,
                            BodySemantic::DropGlue {
                                ty: CUSTOM_IMPL,
                                loop_bound: DropGlueLoop::General,
                            },
                        ),
                    );
                    funcs.insert(
                        JsName::new("dg_custom".to_owned()),
                        Ok(b_cu.finish().into_verified::<PreAbi>(ty_table).unwrap()),
                    );
                    table.insert(
                        JsName::new("vt_u32".to_owned()),
                        mk_vtable("vt_u32", 720, U32, None),
                    );
                    table.insert(
                        JsName::new("vt_custom".to_owned()),
                        mk_vtable("vt_custom", 722, CUSTOM_IMPL, Some(d_dg_custom)),
                    );
                }
            }

            let heap = HeapPlan::default()
                .with_typed_heap_mode(TypedHeapMode::Unregistered)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None)
                .with_native_string(true);
            let modified = run(&table, &mut funcs, &heap);
            let caller_is_none = funcs["caller"].as_ref().unwrap().blocks[RBlockId(0)]
                .plain_ops
                .iter()
                .all(|op| {
                    matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                });
            (modified, caller_is_none)
        };

        // 1. Positive: closed-world `drop_in_place == None` prunes `dg_box_dyn` and `caller`.
        let (mod0, caller_none0) = run_case(0);
        assert!(mod0.contains("dg_box_dyn") && mod0.contains("caller") && caller_none0);

        // 2. Positive: closed-world `drop_in_place == Some(dg_with_str)` (pure String) prunes!
        let (mod1, caller_none1) = run_case(1);
        assert!(mod1.contains("dg_box_dyn") && mod1.contains("caller") && caller_none1);

        // 3. Negative: closed-world with one custom-Drop implementor fails closed!
        let (mod2, caller_none2) = run_case(2);
        assert!(!mod2.contains("dg_box_dyn") && !caller_none2);

        // 4. Negative: open-world exported fn taking `Box<dyn Trait>` fails closed!
        let (mod3, caller_none3) = run_case(3);
        assert!(!mod3.contains("dg_box_dyn") && !caller_none3);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs JIR fixtures covering positive len==0 and Vec::new() drop pruning plus post-check push and non-native negative controls"
    )]
    fn elides_empty_native_vec_drop_glue_on_len_zero_and_vec_new_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, DirectItemRef, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TypeDescriptor, TypeKind,
        };
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const O: OriginId = OriginId(0);
        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const BOOL: TypeId = TypeId(3);
        const ISSUE: TypeId = TypeId(4);
        const VEC_ISSUE: TypeId = TypeId(5);
        const REF_VEC: TypeId = TypeId(6);
        const MUT_REF_VEC: TypeId = TypeId(7);
        const PAYLOAD: TypeId = TypeId(8);

        let mut interns = Interns::new();
        let s_vec = interns.intern_str("Vec");
        let s_len = interns.intern_str("len");
        let s_buf = interns.intern_str("buf");
        let s_issue = interns.intern_str("Issue");
        let s_payload = interns.intern_str("Payload");
        let s_issues = interns.intern_str("issues");
        let s_dg = interns.intern_str("dg_vec_issue");
        let s_len_fn = interns.intern_str("vec_len");
        let s_new_fn = interns.intern_str("vec_new");
        let s_push_fn = interns.intern_str("vec_push");

        let mut mk_ty = |id: TypeId, kind: TypeKind, size: u64, needs_drop: bool, js: JsFacts| {
            let mut layout = LayoutFacts::sized(size, NonZeroU64::MIN);
            if needs_drop {
                layout.drop = mires_object::jir::types::DropKind::Own;
            }
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js,
            });
        };
        mk_ty(
            UNIT,
            TypeKind::Tuple(vec![]),
            0,
            false,
            plain_js_facts(UNIT),
        );
        let mut u32_js = plain_js_facts(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        mk_ty(
            U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            u32_js,
        );
        mk_ty(BOOL, TypeKind::Bool, 1, false, plain_js_facts(BOOL));
        mk_ty(
            ISSUE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 40,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_issue,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            plain_js_facts(ISSUE),
        );
        let mut vec_js = plain_js_facts(VEC_ISSUE);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        mk_ty(
            VEC_ISSUE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: vec![ISSUE],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
            vec_js,
        );
        let mut ref_js = plain_js_facts(REF_VEC);
        ref_js.shape = JsShape::Pointer(PointerForm::Thin);
        mk_ty(
            REF_VEC,
            TypeKind::Reference {
                pointee: VEC_ISSUE,
                mutable: false,
            },
            4,
            false,
            ref_js,
        );
        let mut mref_js = plain_js_facts(MUT_REF_VEC);
        mref_js.shape = JsShape::Pointer(PointerForm::Thin);
        mk_ty(
            MUT_REF_VEC,
            TypeKind::Reference {
                pointee: VEC_ISSUE,
                mutable: true,
            },
            4,
            false,
            mref_js,
        );
        let mut pay_js = plain_js_facts(PAYLOAD);
        pay_js.is_indirect = true;
        pay_js.needs_clone = true;
        mk_ty(
            PAYLOAD,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 80,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_payload,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_issues),
                        ty: VEC_ISSUE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            pay_js,
        );

        let interns = Arc::new(interns);
        let dg_ref = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            link_name: s_dg,
        };
        let len_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 902,
                },
                instantiation: 0,
            },
            link_name: s_len_fn,
        };
        let new_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 903,
                },
                instantiation: 0,
            },
            link_name: s_new_fn,
        };
        let push_callee = RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 904,
                },
                instantiation: 0,
            },
            link_name: s_push_fn,
        };

        let run_case = |mode: u8, native_vec: bool| -> bool {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 950 + u64::from(mode),
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PAYLOAD],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(PAYLOAD, O);
            let drop_bb = match mode {
                0 => {
                    // Positive A: dominated by `f.issues.len() == 0` -> pruned!
                    let bb_empty = b.block();
                    let bb_nonempty = b.block();
                    let r = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(p),
                            path: vec![Proj::Field {
                                field: 0,
                                ty: VEC_ISSUE,
                            }],
                            mutable: false,
                        },
                        REF_VEC,
                        O,
                    );
                    let len = b.op(
                        e,
                        OpKind::Call {
                            callee: len_callee,
                            args: vec![r],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::VecLen),
                        },
                        U32,
                        O,
                    );
                    let zero = b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                        U32,
                        O,
                    );
                    let is_zero = b.op(
                        e,
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: len,
                            r: zero,
                            ty: U32,
                        },
                        BOOL,
                        O,
                    );
                    b.terminate(
                        e,
                        RTerm::Switch {
                            scrut: is_zero,
                            scrut_ty: BOOL,
                            cases: vec![SwitchCase::bare(0, bb_nonempty)],
                            default: BlockTarget::bare(bb_empty),
                        },
                    );
                    b.effect(
                        bb_empty,
                        OpKind::Drop {
                            root: Root::Value(p),
                            path: vec![Proj::Field {
                                field: 0,
                                ty: VEC_ISSUE,
                            }],
                            glue: DropGlue::Direct(dg_ref),
                        },
                        O,
                    );
                    b.terminate(bb_empty, RTerm::Return(None));
                    b.terminate(bb_nonempty, RTerm::Return(None));
                    bb_empty
                }
                1 => {
                    // Positive B: freshly constructed `Vec::new()` with no push -> pruned!
                    let v = b.op(
                        e,
                        OpKind::Call {
                            callee: new_callee,
                            args: vec![],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                        },
                        VEC_ISSUE,
                        O,
                    );
                    b.effect(
                        e,
                        OpKind::Drop {
                            root: Root::Value(v),
                            path: vec![],
                            glue: DropGlue::Direct(dg_ref),
                        },
                        O,
                    );
                    b.terminate(e, RTerm::Return(None));
                    e
                }
                _ => {
                    // Negative: `Vec::push(&mut f.issues, ...)` AFTER `len == 0` check -> MUST KEEP!
                    let bb_empty = b.block();
                    let bb_nonempty = b.block();
                    let r = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(p),
                            path: vec![Proj::Field {
                                field: 0,
                                ty: VEC_ISSUE,
                            }],
                            mutable: false,
                        },
                        REF_VEC,
                        O,
                    );
                    let len = b.op(
                        e,
                        OpKind::Call {
                            callee: len_callee,
                            args: vec![r],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::VecLen),
                        },
                        U32,
                        O,
                    );
                    b.terminate(
                        e,
                        RTerm::Switch {
                            scrut: len,
                            scrut_ty: U32,
                            cases: vec![SwitchCase::bare(0, bb_empty)],
                            default: BlockTarget::bare(bb_nonempty),
                        },
                    );
                    let mr = b.op(
                        bb_empty,
                        OpKind::BorrowView {
                            root: Root::Value(p),
                            path: vec![Proj::Field {
                                field: 0,
                                ty: VEC_ISSUE,
                            }],
                            mutable: true,
                        },
                        MUT_REF_VEC,
                        O,
                    );
                    b.effect(
                        bb_empty,
                        OpKind::Call {
                            callee: push_callee,
                            args: vec![mr],
                            track_caller: mires_object::jir::origin::CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                        },
                        O,
                    );
                    b.effect(
                        bb_empty,
                        OpKind::Drop {
                            root: Root::Value(p),
                            path: vec![Proj::Field {
                                field: 0,
                                ty: VEC_ISSUE,
                            }],
                            glue: DropGlue::Direct(dg_ref),
                        },
                        O,
                    );
                    b.terminate(bb_empty, RTerm::Return(None));
                    b.terminate(bb_nonempty, RTerm::Return(None));
                    bb_empty
                }
            };
            let verified = b
                .finish()
                .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
                .expect("valid test func");
            let mut table = BTreeMap::new();
            table.insert(
                JsName::new("test_fn".to_owned()),
                make_synthetic_link_item(
                    "test_fn",
                    DefinitionId {
                        crate_id: 1,
                        local_hash: 999,
                    },
                    UNIT,
                    BodySemantic::Ordinary,
                    s_vec,
                    &interns,
                ),
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(JsName::new("test_fn".to_owned()), Ok(verified));
            let heap = HeapPlan::default().with_native_vec(native_vec);
            run(&table, &mut funcs, &heap);
            funcs["test_fn"].as_ref().unwrap().blocks[drop_bb]
                .plain_ops
                .iter()
                .any(|op| {
                    matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                })
        };

        assert!(
            run_case(0, true),
            "len == 0 dominated native Vec drop must prune to DropGlue::None"
        );
        assert!(
            run_case(1, true),
            "fresh Vec::new() native Vec drop must prune to DropGlue::None"
        );
        assert!(
            !run_case(0, false),
            "non-native Vec drop must fail closed even when len == 0"
        );
        assert!(
            !run_case(2, true),
            "native Vec mutated via push after len == 0 check must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies scoped prune_drops coinductive parity across both skip_non_mutate_drop_rewrites modes"
    )]
    fn scoped_prune_drops_preserves_exact_coinductive_noops_and_skips_non_mutate_rewrites() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, DirectItemRef, FnBody, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            DropKind, JsFacts, LayoutFacts, NominalAbi, StructCandidate, StructMeta, TypeDescriptor,
        };
        use mires_object::object::ItemKind;
        use std::num::NonZeroU64;
        use std::sync::Arc;

        use crate::analysis::heap::HeapPlan;
        use crate::item::{ItemMap, LinkJir, Linkage};
        use crate::jir::repr::PreAbi;

        const NO_ORIGIN: OriginId = OriginId(0);
        const UNIT: TypeId = TypeId(40);
        const STR_TY: TypeId = TypeId(41);
        const WRAP_TY: TypeId = TypeId(42);
        const PTR_WRAP: TypeId = TypeId(43);

        let build_fixture = || {
            let mut interns = test_interns();
            let s_str = interns.intern_str("String");
            let s_wrap = interns.intern_str("Wrap");
            let s_ext_str_dg = interns.intern_str("ext_str_dg");
            let s_dg_wrap = interns.intern_str("dg_wrap");
            let s_ro_helper = interns.intern_str("ro_helper");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, NonZeroU64::MIN),
                js: JsFacts::plain(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 801,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_str,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(STR_TY),
            });
            interns.intern_type(TypeDescriptor {
                id: WRAP_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 802,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_wrap,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(WRAP_TY),
            });
            interns.intern_type(TypeDescriptor {
                id: PTR_WRAP,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: WRAP_TY,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(PTR_WRAP),
            });

            let shared_interns = Arc::new(interns);
            let ty_table = &shared_interns.types;
            let mk_item = |name: &str, hash: u64, semantic: BodySemantic| {
                let item_id = ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                };
                LinkItem {
                    name: JsName::new(name.to_owned()),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: name.to_owned(),
                    crate_name: "test".to_owned(),
                    synthesized: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: mires_object::item::AllocatorProvider::Unknown,
                    jir: LinkJir::Decoded {
                        summary: Arc::new(ItemSummary::synthetic_available(
                            JsName::new(name.to_owned()),
                            Some(item_id),
                        )),
                        object: None,
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        body: Box::new(Body::Function(FnBody {
                            item: item_id,
                            locals: IndexVec::new(),
                            blocks: IndexVec::new(),
                            semantic,
                            signature: Signature {
                                arguments: Vec::new(),
                                result: UNIT,
                                abi: AbiSignature::default(),
                            },
                        })),
                        origins: None,
                    },
                }
            };

            let d_ext_str = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 899,
                    },
                    instantiation: 0,
                },
                link_name: s_ext_str_dg,
            };
            let d_dg_wrap = DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 810,
                    },
                    instantiation: 0,
                },
                link_name: s_dg_wrap,
            };

            // `ro_helper` (OUTSIDE `mutate`): drops a native `String` whose drop glue `ext_str_dg`
            // is NOT in `funcs`. Coinductive `dg_wrap` calls `ro_helper`, so `is_pure_drop_op`
            // must still recognize `ro_helper`'s native-String drop without mutating `ro_helper`.
            let mut b_helper = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 811,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![STR_TY],
                    result: UNIT,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let hp = b_helper.param(STR_TY, NO_ORIGIN);
            let hp_cell = b_helper.cell(STR_TY, false, NO_ORIGIN);
            b_helper.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(hp_cell), NO_ORIGIN);
            b_helper.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: hp_cell,
                    v: hp,
                },
                NO_ORIGIN,
            );
            b_helper.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(hp_cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(d_ext_str),
                },
                NO_ORIGIN,
            );
            b_helper.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            // `dg_wrap`: composite DropGlue calling `ro_helper`.
            let mut b_dg = FuncBuilder::new(
                d_dg_wrap.item,
                Signature {
                    arguments: vec![PTR_WRAP, STR_TY],
                    result: UNIT,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let _ = b_dg.param(PTR_WRAP, NO_ORIGIN);
            let dg_s = b_dg.param(STR_TY, NO_ORIGIN);
            b_dg.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 811,
                            },
                            instantiation: 0,
                        },
                        link_name: s_ro_helper,
                    },
                    args: vec![dg_s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                NO_ORIGIN,
            );
            b_dg.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

            // Multi-block caller helper (built identically for `work_caller` and `ro_caller`).
            let mk_caller = |hash: u64, include_ext_str_drop: bool| {
                let mut b = FuncBuilder::new(
                    ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: hash,
                        },
                        instantiation: 0,
                    },
                    Signature {
                        arguments: vec![WRAP_TY, STR_TY],
                        result: UNIT,
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                    },
                );
                let w = b.param(WRAP_TY, NO_ORIGIN);
                let s = b.param(STR_TY, NO_ORIGIN);
                let w_cell = b.cell(WRAP_TY, false, NO_ORIGIN);
                let s_cell = b.cell(STR_TY, false, NO_ORIGIN);
                b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(w_cell), NO_ORIGIN);
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore { cell: w_cell, v: w },
                    NO_ORIGIN,
                );
                b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(s_cell), NO_ORIGIN);
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore { cell: s_cell, v: s },
                    NO_ORIGIN,
                );
                let bb1 = b.block();
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Goto(BlockTarget::new(bb1, Vec::new())),
                );
                b.effect(
                    bb1,
                    OpKind::Drop {
                        root: Root::Cell(w_cell),
                        path: Vec::new(),
                        glue: DropGlue::Direct(d_dg_wrap),
                    },
                    NO_ORIGIN,
                );
                if include_ext_str_drop {
                    b.effect(
                        bb1,
                        OpKind::Drop {
                            root: Root::Cell(s_cell),
                            path: Vec::new(),
                            glue: DropGlue::Direct(d_ext_str),
                        },
                        NO_ORIGIN,
                    );
                }
                b.terminate(bb1, RTerm::Return(None));
                b.finish().into_verified::<PreAbi>(ty_table).unwrap()
            };

            let mut table = BTreeMap::new();
            table.insert(
                JsName::new("ro_helper".to_owned()),
                mk_item("ro_helper", 811, BodySemantic::Ordinary),
            );
            table.insert(
                JsName::new("dg_wrap".to_owned()),
                mk_item(
                    "dg_wrap",
                    810,
                    BodySemantic::DropGlue {
                        ty: WRAP_TY,
                        loop_bound: DropGlueLoop::General,
                    },
                ),
            );
            table.insert(
                JsName::new("work_caller".to_owned()),
                mk_item("work_caller", 812, BodySemantic::Ordinary),
            );
            table.insert(
                JsName::new("ro_caller_in_funcs".to_owned()),
                mk_item("ro_caller_in_funcs", 813, BodySemantic::Ordinary),
            );
            table.insert(
                JsName::new("ro_caller_ext_str".to_owned()),
                mk_item("ro_caller_ext_str", 814, BodySemantic::Ordinary),
            );

            let mut funcs = BTreeMap::new();
            funcs.insert(
                JsName::new("ro_helper".to_owned()),
                Ok(b_helper.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );
            funcs.insert(
                JsName::new("dg_wrap".to_owned()),
                Ok(b_dg.finish().into_verified::<PreAbi>(ty_table).unwrap()),
            );
            funcs.insert(
                JsName::new("work_caller".to_owned()),
                Ok(mk_caller(812, true)),
            );
            funcs.insert(
                JsName::new("ro_caller_in_funcs".to_owned()),
                Ok(mk_caller(813, false)),
            );
            funcs.insert(
                JsName::new("ro_caller_ext_str".to_owned()),
                Ok(mk_caller(814, true)),
            );
            (table, funcs)
        };

        let heap = HeapPlan::default().with_native_string(true);
        let mutate = BTreeSet::from([
            JsName::new("work_caller".to_owned()),
            JsName::new("dg_wrap".to_owned()),
        ]);

        // Unscoped reference run.
        let (table_ref, mut funcs_ref) = build_fixture();
        let mod_ref = run(&table_ref, &mut funcs_ref, &heap);
        assert!(mod_ref.contains("dg_wrap"));
        assert!(mod_ref.contains("work_caller"));

        // Mode A: `skip_non_mutate_drop_rewrites = true` (no pre-inline `prune_invoke`).
        let (table_a, mut funcs_a) = build_fixture();
        let mod_a = run_with_scope(
            &table_a,
            &mut funcs_a,
            &heap,
            &BTreeSet::new(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            Some(PruneDropsScope {
                mutate: &mutate,
                skip_non_mutate_drop_rewrites: true,
            }),
        );
        assert_eq!(funcs_a["dg_wrap"], funcs_ref["dg_wrap"]);
        assert_eq!(funcs_a["work_caller"], funcs_ref["work_caller"]);
        assert!(
            !mod_a.contains("ro_helper")
                && !mod_a.contains("ro_caller_in_funcs")
                && !mod_a.contains("ro_caller_ext_str"),
            "non-mutate callers must not be rewritten when skip_non_mutate_drop_rewrites=true: {mod_a:?}"
        );

        // Mode B: `skip_non_mutate_drop_rewrites = false` (pre-inline `prune_invoke` active).
        // `ro_caller_in_funcs` only drops `dg_wrap` (already empty-return in `funcs`), so it skips
        // rewrite while preserving exact `may_throw`; `ro_caller_ext_str` drops external
        // `ext_str_dg` (absent from `funcs`), so that op IS rewritten for `prune_invoke` soundness!
        let (table_b, mut funcs_b) = build_fixture();
        let mod_b = run_with_scope(
            &table_b,
            &mut funcs_b,
            &heap,
            &BTreeSet::new(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            Some(PruneDropsScope {
                mutate: &mutate,
                skip_non_mutate_drop_rewrites: false,
            }),
        );
        assert_eq!(funcs_b["dg_wrap"], funcs_ref["dg_wrap"]);
        assert_eq!(funcs_b["work_caller"], funcs_ref["work_caller"]);
        assert!(
            !mod_b.contains("ro_caller_in_funcs"),
            "multi-block non-mutate caller dropping only empty-return in-funcs glue skips rewrite"
        );
        assert!(
            mod_b.contains("ro_caller_ext_str"),
            "non-mutate caller dropping missing external String glue must rewrite for prune_invoke soundness"
        );
    }
}
