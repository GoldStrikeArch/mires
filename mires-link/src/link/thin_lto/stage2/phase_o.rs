//! Isolated per-partition Phase O optimization passes (`type_id_fold`, `prune_drops`,
//! `prune_invoke`, `devirtualize`, `inline`, `projection`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_jir_ssa::repr::{Func, OpKind, PreAbi, RBlockId, RCallee, RTerm, Root, VerifiedFunc};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginTable;
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    FnBody, ItemId, Signature,
};
use mires_object::jir::summary::{ItemSummary, ThinFlags};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use mires_object::object::{ItemKind, SectionId};

use crate::analysis::callgraph;
use crate::analysis::heap::TrackedSet;
use crate::daemon::{
    CachedInnerRoundSole, CachedPartitionPhaseO, CachedPhaseOSnapshot, PhaseOBoundary,
    PhaseODirtyFlags, PhaseOKey, PhaseOMemCache,
};
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{ItemMap, JsName, LinkItem, LinkJir, Linkage};
use crate::jir::decline::Decline;
use crate::link::compile::HeapSnapshot;
use crate::link::partition::cache::exe_fingerprint;
use crate::link::partition::{self, PartIdx};
use crate::opt::devirtualize::{DevirtConfig, DevirtStats, WorldClosure};
use crate::opt::inline::{
    BudgetReplayFail, InlineBudgetTrace, InlineConfig, InlineDecline, InlineIncrementalBudget,
    InlineIncrementalOutcome, InlineRunOpts, InlineStats, Metadata,
};
use crate::opt::pass_config::PassConfig;
use crate::opt::prune_drops::PruneDropsScope;
use crate::plan::ir_cost::estimate_inline_cost;
use crate::ptr_key::InternsKey;
use crate::rt_helper::ShimHelper;

use super::super::stage1::{ThinLtoPartitionSlice, ThinLtoPlan};
use super::{
    hash_bytes_lp, hash_func_canonical, hash_opt_hash, hash_str_lp, object_section_checksum,
    FreshTypeIndex, ObjectEnumReprHashCache, PartitionWork, PreAbiFuncMap, ThinLtoLowerEnv,
    ZERO_HASH,
};

pub(super) struct PartitionPreAbi {
    pub(super) part_idx: PartIdx,
    pub(super) funcs: PreAbiFuncMap,
}

pub(super) struct PartitionPhaseOOutput {
    pub(super) part_idx: PartIdx,
    pub(super) funcs: PreAbiFuncMap,
    pub(super) interns: BTreeMap<JsName, Arc<Interns>>,
    /// Subset of `interns` keys whose `Arc<Interns>` was restored from `PhaseOMemCache`
    /// (requiring eviction of any freshly decoded `LinkJir::Decoded` body before swapping).
    pub(super) cached_intern_items: BTreeSet<JsName>,
    pub(super) origins: BTreeMap<JsName, OriginTable>,
    pub(super) summaries: BTreeMap<JsName, ItemSummary>,
    pub(super) inline_stats: InlineStats,
    pub(super) devirt_stats: DevirtStats,
    pub(super) dce_items: BTreeSet<JsName>,
    pub(super) fmt_touched: BTreeSet<JsName>,
    pub(super) witnesses_recorded: u32,
    pub(super) witnesses_failed: u32,
}

// -------------------------------------------------------------------------------------------
// Step 3b: Partition-independent parallel Phase O
// -------------------------------------------------------------------------------------------

/// Optional daemon-RAM Phase-O cache context threaded through [`PhaseOConfig`].
pub(super) struct PhaseOCacheCtx<'a> {
    pub(super) cache: &'a PhaseOMemCache,
    pub(super) pre_o_mutated: &'a BTreeSet<JsName>,
    pub(super) opts_digest: Hash128,
    #[expect(
        dead_code,
        reason = "retained for stage2/misses.rs PhaseOCacheCtx construction compatibility"
    )]
    pub(super) heap_snapshot: &'a HeapSnapshot,
    pub(super) fmt_write_cha_digest: Hash128,
    pub(super) table_has_vtables: bool,
    pub(super) table_fn_count: usize,
    #[expect(
        dead_code,
        reason = "retained for stage2/misses.rs PhaseOCacheCtx construction compatibility"
    )]
    pub(super) item_to_part: &'a BTreeMap<JsName, PartIdx>,
    pub(super) fresh_type_index: &'a FreshTypeIndex,
}

pub(super) struct PhaseOConfig<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) built_funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) plan: &'a ThinLtoPlan,
    pub(super) env: &'a ThinLtoLowerEnv<'a>,
    pub(super) has_custom_allocator: bool,
    pub(super) skip_repr_bodies: &'a BTreeSet<JsName>,
    pub(super) run_partition_fmt_kernel: bool,
    pub(super) cache: Option<PhaseOCacheCtx<'a>>,
}

/// Bundled pass / profile mode for a single partition's Phase-O execution.
#[derive(Clone, Copy)]
struct PhaseORunMode {
    passes: PassConfig,
    devirt_config: DevirtConfig,
    speed_profile: bool,
}

/// Unpacked intermediate snapshot captured during Phase O prior to `interns_pool` deduplication.
struct RawPhaseOSnapshot {
    func: VerifiedFunc<PreAbi>,
    interns: Option<Arc<Interns>>,
    origins: Option<OriginTable>,
    summary: Option<ItemSummary>,
}

/// Compact bitflags encoding `keep_set` pass-activity predicates and replay mode for
/// [`IncrementalInlineCtx`].
#[derive(Clone, Copy, Default)]
struct IncInlineFlags(u8);

impl IncInlineFlags {
    const BUDGET_REPLAY: u8 = 1 << 0;
    const KEEP_R0_INLINE: u8 = 1 << 1;
    const KEEP_PRE_DEVIRT: u8 = 1 << 2;
    const KEEP_R0_DEVIRT: u8 = 1 << 3;
    const KEEP_R0_TRIGGERED_R1: u8 = 1 << 4;
    const KEEP_R1_MODIFIED: u8 = 1 << 5;

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    const fn with(self, bit: u8, cond: bool) -> Self {
        if cond {
            Self(self.0 | bit)
        } else {
            self
        }
    }
}

/// Optional incremental-inlining context passed when executing dirty-closure Phase O on a subset
/// `work_set` of `slice.items`, preserving full-partition byte budgets, sole-caller maps,
/// read-only `keep_set` post-inline callees, and per-level saturated-budget replay.
struct IncrementalInlineCtx<'a> {
    prev: &'a CachedPartitionPhaseO,
    keep_set: &'a BTreeSet<JsName>,
    read_only_callees: &'a BTreeSet<JsName>,
    changed_imports: &'a BTreeSet<JsName>,
    dirty_seeds: &'a BTreeSet<JsName>,
    reaching_imports: &'a BTreeSet<JsName>,
    replay_work_set: &'a BTreeSet<JsName>,
    cur_import_jir_deps: &'a BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_pre_bytes: &'a BTreeMap<JsName, u64>,
    cur_pre_refs: &'a BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    saturated_vec_drop_witnesses: &'a BTreeSet<JsName>,
    saturated_work_vec_glues: &'a BTreeSet<JsName>,
    same_partition_scope: bool,
    /// Exact full-partition byte counts and derived program budgets computed inside
    /// `run_partition_inline` for outer rounds `0` and `1` (matching full-partition execution
    /// bit-for-bit after `run_pre_inline_passes` and after outer round 0).
    actual_part_bytes: [Option<u64>; 2],
    actual_part_budget: [Option<u64>; 2],
    flags: IncInlineFlags,
    round_outcomes: [[Option<InlineIncrementalOutcome>; 3]; 2],
    bail_reason: Option<&'static str>,
    budget_replay_fail: Option<BudgetReplayFail>,
}

impl IncrementalInlineCtx<'_> {
    #[inline]
    fn bail(&mut self, reason: &'static str) {
        if self.bail_reason.is_none() {
            self.bail_reason = Some(reason);
        }
    }

    #[inline]
    const fn bailed(&self) -> bool {
        self.bail_reason.is_some()
    }
}

/// Per-run metrics and intermediate boundary snapshots captured for populating
/// [`CachedPartitionPhaseO`].
struct InlineCapture {
    pre_bytes: BTreeMap<JsName, u64>,
    post_bytes: BTreeMap<JsName, u64>,
    r1_pre_bytes: BTreeMap<JsName, u64>,
    r1_post_bytes: BTreeMap<JsName, u64>,
    import_pre_bytes: BTreeMap<JsName, u64>,
    import_r1_bytes: BTreeMap<JsName, u64>,
    pre_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    post_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    local_referrers: BTreeMap<JsName, Option<JsName>>,
    r1_local_referrers: Option<BTreeMap<JsName, Option<JsName>>>,
    inner_round_sole: [[Option<CachedInnerRoundSole>; 2]; 2],
    devirt_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    pre_devirt_items: BTreeSet<JsName>,
    r0_post_devirt_items: BTreeSet<JsName>,
    r0_inline_items: BTreeSet<JsName>,
    r0_trigger_items: BTreeSet<JsName>,
    r1_modified_items: BTreeSet<JsName>,
    boundary_raw: [BTreeMap<JsName, RawPhaseOSnapshot>; PhaseOBoundary::COUNT],
    inline_round_traces: [[Option<InlineBudgetTrace>; 3]; 2],
    round_direct_callees: [BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2],
    inner_round_direct_callees: [[BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2]; 2],
    live_vec_drops: BTreeMap<JsName, BTreeSet<JsName>>,
    part_bytes: u64,
    r1_part_bytes: Option<u64>,
    r1_part_budget_override: Option<u64>,
    max_site_charge: i64,
    had_multi_round: bool,
    ran_pre_inline_prune_invoke: bool,
}

impl Default for InlineCapture {
    fn default() -> Self {
        Self {
            pre_bytes: BTreeMap::new(),
            post_bytes: BTreeMap::new(),
            r1_pre_bytes: BTreeMap::new(),
            r1_post_bytes: BTreeMap::new(),
            import_pre_bytes: BTreeMap::new(),
            import_r1_bytes: BTreeMap::new(),
            pre_refs: BTreeMap::new(),
            post_refs: BTreeMap::new(),
            local_referrers: BTreeMap::new(),
            r1_local_referrers: None,
            inner_round_sole: std::array::from_fn(|_| [None, None]),
            devirt_callees: BTreeMap::new(),
            pre_devirt_items: BTreeSet::new(),
            r0_post_devirt_items: BTreeSet::new(),
            r0_inline_items: BTreeSet::new(),
            r0_trigger_items: BTreeSet::new(),
            r1_modified_items: BTreeSet::new(),
            boundary_raw: std::array::from_fn(|_| BTreeMap::new()),
            inline_round_traces: std::array::from_fn(|_| [None, None, None]),
            round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
            inner_round_direct_callees: std::array::from_fn(|_| [BTreeMap::new(), BTreeMap::new()]),
            live_vec_drops: BTreeMap::new(),
            part_bytes: 0,
            r1_part_bytes: None,
            r1_part_budget_override: None,
            max_site_charge: 0,
            had_multi_round: false,
            ran_pre_inline_prune_invoke: false,
        }
    }
}

#[inline]
pub(super) fn hash_item_kind(hasher: &mut Hasher128, kind: ItemKind) {
    let tag: u8 = match kind {
        ItemKind::Fn => 0,
        ItemKind::Static => 1,
        ItemKind::Vtable => 2,
        ItemKind::Alloc => 3,
        ItemKind::Const => 4,
        ItemKind::Import => 5,
    };
    hasher.write(&[tag]);
}

pub(super) fn hash_linkage(hasher: &mut Hasher128, linkage: &Linkage) {
    match linkage {
        Linkage::Internal => hasher.write(&[0]),
        Linkage::Fixed { name } => {
            hasher.write(&[1]);
            hash_str_lp(hasher, name.as_str());
        }
        Linkage::Rooted { name } => {
            hasher.write(&[2]);
            hash_str_lp(hasher, name.as_str());
        }
        Linkage::Exported { name, chunk } => {
            hasher.write(&[3]);
            hash_str_lp(hasher, name.as_str());
            match chunk {
                Some(c) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, c.as_str());
                }
                None => hasher.write(&[0]),
            }
        }
    }
}

#[inline]
fn hash_standard_op(hasher: &mut Hasher128, op: mires_object::jir::semantic::StandardOperation) {
    let mut buf = [0u8; 8];
    let slice = postcard::to_slice(&op, &mut buf).expect("StandardOperation fits in 8 bytes");
    hash_bytes_lp(hasher, slice);
}

pub(super) fn hash_body_semantic(hasher: &mut Hasher128, semantic: Option<BodySemantic>) {
    match semantic {
        None => hasher.write(&[0]),
        Some(BodySemantic::Ordinary) => hasher.write(&[1]),
        Some(BodySemantic::Standard(op)) => {
            hasher.write(&[2]);
            hash_standard_op(hasher, op);
        }
        Some(BodySemantic::DropGlue { ty, loop_bound }) => {
            hasher.write(&[3]);
            hasher.write(&ty.0.to_le_bytes());
            let mut buf = [0u8; 8];
            let slice =
                postcard::to_slice(&loop_bound, &mut buf).expect("DropGlueLoop fits in 8 bytes");
            hash_bytes_lp(hasher, slice);
        }
        Some(BodySemantic::PanicImpl) => hasher.write(&[4]),
        Some(BodySemantic::JsExport) => hasher.write(&[5]),
        Some(BodySemantic::JsExportOut) => hasher.write(&[6]),
        Some(BodySemantic::JsMarshalToJs) => hasher.write(&[7]),
        Some(BodySemantic::JsMarshalFromJs) => hasher.write(&[8]),
        Some(BodySemantic::JsCodecToJs) => hasher.write(&[9]),
        Some(BodySemantic::JsCodecFromJs) => hasher.write(&[10]),
        Some(BodySemantic::StdContainerDrop) => hasher.write(&[11]),
        Some(BodySemantic::JsExportUnchecked) => hasher.write(&[12]),
    }
}

fn hash_semantic_key(hasher: &mut Hasher128, key: &mires_object::jir::summary::SemanticKey) {
    hash_str_lp(hasher, key.link_name.as_str());
    match key.item {
        Some(id) => {
            hasher.write(&[1]);
            hasher.write(&id.definition.crate_id.to_le_bytes());
            hasher.write(&id.definition.local_hash.to_le_bytes());
            hasher.write(&id.instantiation.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

pub(super) fn hash_opt_abi_signature(hasher: &mut Hasher128, abi: Option<AbiSignature>) {
    match abi {
        None => hasher.write(&[0]),
        Some(sig) => {
            hasher.write(&[1]);
            hasher.write(&sig.parameters.to_le_bytes());
            match sig.spread {
                Some(sp) => {
                    hasher.write(&[1]);
                    hasher.write(&sp.local.0.to_le_bytes());
                    hasher.write(&sp.arity.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&[u8::from(sig.caller_location)]);
            let mut buf = [0u8; 4];
            let slice =
                postcard::to_slice(&sig.inline, &mut buf).expect("InlineHint fits in 4 bytes");
            hash_bytes_lp(hasher, slice);
        }
    }
}

fn is_drop_glue_sym(sym: &str, table: &BTreeMap<JsName, LinkItem>) -> bool {
    table.get(sym).is_some_and(|it| {
        if let Some(sem) = it.jir.semantic() {
            return matches!(sem, BodySemantic::DropGlue { .. });
        }
        it.jir
            .summary()
            .and_then(mires_object::jir::summary::ItemSummary::thin)
            .is_some_and(|thin| thin.drop_glue_ty().is_some())
    })
}

fn is_drop_glue_item(name: &JsName, table: &BTreeMap<JsName, LinkItem>) -> bool {
    is_drop_glue_sym(name.as_str(), table)
}

fn is_drop_glue_or_std_container_drop(name: &JsName, table: &BTreeMap<JsName, LinkItem>) -> bool {
    is_drop_glue_item(name, table)
        || table
            .get(name)
            .and_then(|it| it.jir.semantic())
            .is_some_and(|sem| matches!(sem, BodySemantic::StdContainerDrop))
}

#[inline]
fn is_empty_return_func(func: &Func) -> bool {
    func.blocks.len() == 1
        && func.blocks[RBlockId(0)].op_count() == 0
        && matches!(func.blocks[RBlockId(0)].term, RTerm::Return(None))
}

/// Conservative check for `prune_drops::elide_dead_region_rc_drops`: returns `true` only when
/// `func` contains a non-`None` `OpKind::Drop` whose root place type transitively mentions an
/// `Rc`/`Arc` candidate (or an opaque/dynamic/coroutine boundary that could contain one).
fn func_may_elide_rc_drop(func: &Func, interns: &Interns) -> bool {
    let mut stack: Vec<TypeId> = Vec::new();
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::Drop { root, glue, .. } = &op.kind else {
                continue;
            };
            if *glue == DropGlue::None {
                continue;
            }
            let root_ty = match *root {
                Root::Value(v) => func.values.get(v).map(|d| d.ty),
                Root::Cell(c) => func.cells.get(c).map(|d| d.ty),
            };
            if let Some(ty) = root_ty {
                if visited.insert(ty) {
                    stack.push(ty);
                }
            }
        }
    }
    while let Some(ty) = stack.pop() {
        let Some(desc) = interns.types.get(ty) else {
            return true;
        };
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) {
            return true;
        }
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Foreign(_) => {}
            TypeKind::Dynamic { .. } | TypeKind::Opaque | TypeKind::Coroutine(_) => return true,
            TypeKind::Pattern(inner)
            | TypeKind::Slice(inner)
            | TypeKind::Array { element: inner, .. }
            | TypeKind::Reference { pointee: inner, .. }
            | TypeKind::RawPointer { pointee: inner, .. } => push(*inner),
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                for &e in elems {
                    push(e);
                }
            }
            TypeKind::Adt { args, kind, .. } => {
                for &a in args {
                    push(a);
                }
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => return true,
                }
            }
        }
    }
    false
}

/// Resolves `name`'s exact outer-round-1 entering byte size from `prev` (diff-encoded against
/// `prev.item_pre_inline_bytes`).
#[inline]
fn prev_r1_pre_bytes(prev: &CachedPartitionPhaseO, name: &JsName) -> Option<u64> {
    prev.item_r1_pre_inline_bytes
        .get(name)
        .or_else(|| prev.item_pre_inline_bytes.get(name))
        .copied()
}

/// Scans splice-invariant pre-lowering JIR symbol dependencies directly from `func` + `interns`
/// (immune to `splice_hit_partitions` overwriting `LinkItem::refs` on cache-hit sibling
/// partitions with post-lowering JS refs and `$hc_*` hoisted constants).
fn scan_import_jir_deps(
    func: &Func,
    interns: &Interns,
    vtables: &crate::lower::js::unsize::VtableIndex,
) -> BTreeSet<JsName> {
    let mut deps = BTreeSet::new();
    let record_str = |deps: &mut BTreeSet<JsName>, s: Option<&str>| {
        if let Some(sym) = s {
            if !sym.is_empty() && !deps.contains(sym) {
                deps.insert(JsName::new(sym.to_owned()));
            }
        }
    };
    let record_callable_ty = |deps: &mut BTreeSet<JsName>, ty: TypeId| {
        let peeled = interns.types.peeled(ty);
        match interns.types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::FnDef {
                instance: Some(inst),
                ..
            }) => record_str(deps, interns.str(inst.link_name)),
            Some(TypeKind::Closure {
                fn_pointer_shim: Some(shim),
                ..
            }) => record_str(deps, interns.str(shim.link_name)),
            _ => {}
        }
    };
    let mut const_stack: Vec<&ConstTree> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            record_str(&mut deps, interns.str(*link_name));
                        }
                        RCallee::Foreign { symbol, .. } => {
                            record_str(&mut deps, interns.str(*symbol));
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop => {}
                    }
                    if let CallSemantic::Host(payload) = semantic {
                        for (_, helper) in payload.helpers() {
                            record_str(&mut deps, interns.str(helper.link_name));
                        }
                        for &arg in args {
                            if let Some(def) = func.values.get(arg) {
                                record_callable_ty(&mut deps, def.ty);
                            }
                        }
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    record_str(&mut deps, interns.str(target.link_name));
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    args,
                    ..
                } => {
                    if interns.str(*name) == Some("const_eval_select") {
                        if let Some(&rt_arg) = args.get(2) {
                            if let Some(def) = func.values.get(rt_arg) {
                                record_callable_ty(&mut deps, def.ty);
                            }
                        }
                    }
                    if let Some(fb) = fallback {
                        record_str(&mut deps, interns.str(fb.link_name));
                    }
                }
                OpKind::Host { payload, .. } => {
                    for (_, helper) in payload.helpers() {
                        record_str(&mut deps, interns.str(helper.link_name));
                    }
                }
                OpKind::Const(tree) => {
                    const_stack.push(tree);
                    while let Some(node) = const_stack.pop() {
                        match node {
                            ConstTree::Global { target, .. } => {
                                if let Some(ln) = target.link_name() {
                                    record_str(&mut deps, interns.str(ln));
                                }
                            }
                            ConstTree::Dyn { data, vtable, .. } => {
                                record_str(&mut deps, interns.str(*vtable));
                                const_stack.push(data);
                            }
                            ConstTree::StaticField { target, .. }
                            | ConstTree::StaticSlice { target, .. } => {
                                record_str(&mut deps, interns.str(target.link_name));
                            }
                            ConstTree::Reference(inner) => const_stack.push(inner),
                            ConstTree::Aggregate(fields)
                            | ConstTree::Variant { fields, .. }
                            | ConstTree::Slice(fields)
                            | ConstTree::ConstSlot {
                                elements: fields, ..
                            } => {
                                const_stack.extend(fields.iter());
                            }
                            ConstTree::Unit
                            | ConstTree::Scalar { .. }
                            | ConstTree::Str(_)
                            | ConstTree::Address(_)
                            | ConstTree::SliceAddress { .. } => {}
                        }
                    }
                }
                OpKind::VtableEq { vtable, .. } => {
                    record_str(&mut deps, interns.str(*vtable));
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                } => {
                    record_callable_ty(&mut deps, *from);
                    if let (Some(concrete), Some(to_pointee)) =
                        (interns.types.pointee(*from), interns.types.pointee(*to))
                    {
                        if let Some(TypeKind::Dynamic { principal, .. }) = interns
                            .types
                            .get(interns.types.peeled(to_pointee))
                            .map(|d| &d.kind)
                        {
                            let peeled = interns.types.peeled(concrete);
                            for key in [(concrete, *principal), (peeled, *principal)] {
                                if let Some(vt) = vtables.get(&key) {
                                    record_str(&mut deps, Some(vt.as_str()));
                                    break;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    deps
}

fn is_closure_callee_func(func: &Func, interns: &Interns) -> bool {
    let Some(&first_ty) = func.sig.arguments.first() else {
        return false;
    };
    let peeled = interns.types.peeled(first_ty);
    let target = match interns.types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            interns.types.peeled(*pointee)
        }
        _ => peeled,
    };
    matches!(
        interns.types.get(target).map(|d| &d.kind),
        Some(TypeKind::Closure { .. })
    )
}

/// Looks up `name`'s exact cached boundary snapshot at `boundary` by scanning forward through
/// `boundary..PhaseOBoundary::COUNT` (first stored delta is exact because `name` was unmodified
/// between `boundary` and that stored boundary; `None` means unmodified through `Final`).
fn lookup_keep_boundary_snapshot<'a>(
    prev: &'a CachedPartitionPhaseO,
    name: &JsName,
    boundary: PhaseOBoundary,
) -> Option<&'a CachedPhaseOSnapshot> {
    for slot in &prev.boundary_snapshots[boundary.index()..] {
        if let Some(snap) = slot.get(name) {
            return Some(snap);
        }
    }
    None
}

/// Returns `true` iff `name` was mutated in any boundary interval `from..to` in `prev`.
#[inline]
fn keep_mutated_in_range(
    prev: &CachedPartitionPhaseO,
    name: &JsName,
    from: PhaseOBoundary,
    to_exclusive: usize,
) -> bool {
    (from.index()..to_exclusive).any(|b| prev.boundary_snapshots[b].contains_key(name))
}

/// Borrows `name`'s exact `(&Func, &Interns)` at `boundary` from `prev` (or `cfg` when unmodified).
fn lookup_keep_func_and_interns<'a>(
    prev: &'a CachedPartitionPhaseO,
    cfg: &'a PhaseOConfig<'a>,
    name: &JsName,
    boundary: PhaseOBoundary,
) -> Option<(&'a Func, &'a Interns)> {
    if let Some(snap) = lookup_keep_boundary_snapshot(prev, name, boundary) {
        let interns = prev.interns_pool.get(snap.interns_idx as usize)?.as_ref();
        return Some((snap.func.as_func(), interns));
    }
    if prev.modified_items.contains(name) {
        let vf = prev.funcs.get(name)?.as_ref().ok()?;
        let &pool_idx = prev.item_interns.get(name)?;
        let interns = prev.interns_pool.get(pool_idx as usize)?.as_ref();
        return Some((vf.as_func(), interns));
    }
    let vf = cfg.built_funcs.get(name)?.as_ref().ok()?;
    let interns = cfg.table.get(name)?.jir.interns()?;
    Some((vf.as_func(), interns))
}

struct PreparedKeepCallee {
    name: JsName,
    func: Result<VerifiedFunc<PreAbi>, Decline>,
    interns: Option<Arc<Interns>>,
    origins: Option<OriginTable>,
    summary: Option<ItemSummary>,
}

fn prepare_keep_callee_load(
    name: &JsName,
    prev: &CachedPartitionPhaseO,
    cfg: &PhaseOConfig<'_>,
    boundary: PhaseOBoundary,
) -> Option<PreparedKeepCallee> {
    if let Some(snap) = lookup_keep_boundary_snapshot(prev, name, boundary) {
        let arc = prev.interns_pool.get(snap.interns_idx as usize)?;
        return Some(PreparedKeepCallee {
            name: name.clone(),
            func: Ok((*snap.func).clone()),
            interns: Some(Arc::clone(arc)),
            origins: snap.origins.as_ref().map(|o| (**o).clone()),
            summary: snap.summary.clone(),
        });
    }
    if prev.modified_items.contains(name) {
        let res = prev.funcs.get(name)?;
        let &pool_idx = prev.item_interns.get(name)?;
        let arc = prev.interns_pool.get(pool_idx as usize)?;
        return Some(PreparedKeepCallee {
            name: name.clone(),
            func: res.as_ref().map(|a| (**a).clone()).map_err(Clone::clone),
            interns: Some(Arc::clone(arc)),
            origins: prev.origins.get(name).map(|o| (**o).clone()),
            summary: prev.summaries.get(name).cloned(),
        });
    }
    // Unmodified in `prev`: reuse fresh `cfg.built_funcs` and `table[name].jir.interns()` so
    // callers in the same CGU stay on the zero-copy same-universe fast path.
    let res = cfg.built_funcs.get(name)?;
    Some(PreparedKeepCallee {
        name: name.clone(),
        func: res.clone(),
        interns: None,
        origins: None,
        summary: None,
    })
}

fn apply_prepared_keep_callee(state: &mut PartitionPhaseOState, prepared: PreparedKeepCallee) {
    let name = prepared.name;
    state.part_scope.insert(name.clone());
    state.funcs.insert(name.clone(), prepared.func);
    match prepared.interns {
        Some(arc) => {
            state.interns.insert(name.clone(), arc);
        }
        None => {
            state.interns.remove(&name);
        }
    }
    match prepared.origins {
        Some(orig) => {
            state.origins.insert(name.clone(), orig);
        }
        None => {
            state.origins.remove(&name);
        }
    }
    match prepared.summary {
        Some(sum) => {
            state.summaries.insert(name, sum);
        }
        None => {
            state.summaries.remove(&name);
        }
    }
}

fn load_keep_callee_into_state(
    state: &mut PartitionPhaseOState,
    name: &JsName,
    prev: &CachedPartitionPhaseO,
    cfg: &PhaseOConfig<'_>,
    boundary: PhaseOBoundary,
) -> bool {
    let Some(prepared) = prepare_keep_callee_load(name, prev, cfg, boundary) else {
        return false;
    };
    apply_prepared_keep_callee(state, prepared);
    true
}

fn load_keep_callees_batch(
    state: &mut PartitionPhaseOState,
    callees: &[&JsName],
    prev: &CachedPartitionPhaseO,
    cfg: &PhaseOConfig<'_>,
    boundary: PhaseOBoundary,
) -> bool {
    if callees.is_empty() {
        return true;
    }
    if callees.len() >= 16 && crate::par::num_threads() > 1 {
        let prepared: Vec<Option<PreparedKeepCallee>> = crate::par::map(callees, |&name| {
            prepare_keep_callee_load(name, prev, cfg, boundary)
        });
        if prepared.iter().any(Option::is_none) {
            return false;
        }
        for entry in prepared.into_iter().flatten() {
            apply_prepared_keep_callee(state, entry);
        }
        true
    } else {
        for &callee in callees {
            if !load_keep_callee_into_state(state, callee, prev, cfg, boundary) {
                return false;
            }
        }
        true
    }
}

/// Snapshots ONLY `own_fn_set` items matching `pred` (avoiding full-partition deep `Func` clones
/// on cold builds when only a small candidate subset can be mutated by a pass).
fn snapshot_matching_own_items(
    state: &PartitionPhaseOState,
    mut pred: impl FnMut(&JsName, &VerifiedFunc<PreAbi>) -> bool,
) -> BTreeMap<JsName, RawPhaseOSnapshot> {
    let mut out = BTreeMap::new();
    for name in &state.own_fn_set {
        if let Some(Ok(vf)) = state.funcs.get(name) {
            if pred(name, vf) {
                out.insert(
                    name.clone(),
                    RawPhaseOSnapshot {
                        func: vf.clone(),
                        interns: state.interns.get(name).map(Arc::clone),
                        origins: state.origins.get(name).cloned(),
                        summary: state.summaries.get(name).cloned(),
                    },
                );
            }
        }
    }
    out
}

/// Commits pre-pass snapshots from `candidates` into `cap.boundary_raw[boundary]` for every item
/// reported in `exact_mutated` (zero `Func` equality comparisons), or by diffing `candidates`
/// against `state` when `exact_mutated` is `None`. Returns the subset of committed names.
fn commit_candidates_to_boundary(
    cap: &mut InlineCapture,
    boundary: PhaseOBoundary,
    state: &PartitionPhaseOState,
    mut candidates: BTreeMap<JsName, RawPhaseOSnapshot>,
    exact_mutated: Option<&BTreeSet<JsName>>,
) -> BTreeSet<JsName> {
    let slot = &mut cap.boundary_raw[boundary.index()];
    let mut committed = BTreeSet::new();
    if let Some(mutated) = exact_mutated {
        for name in mutated {
            if !state.own_fn_set.contains(name) {
                continue;
            }
            committed.insert(name.clone());
            if !slot.contains_key(name) {
                if let Some(snap) = candidates.remove(name) {
                    slot.insert(name.clone(), snap);
                }
            }
        }
    } else {
        for (name, snap) in candidates {
            if state_differs_from_snapshot(state, &name, &snap) {
                committed.insert(name.clone());
                slot.entry(name).or_insert(snap);
            }
        }
    }
    committed
}

fn func_has_drop_op(func: &Func) -> bool {
    func.blocks
        .iter()
        .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Drop { .. })))
}

fn func_has_call_and_copy(func: &Func) -> bool {
    let mut has_call = false;
    let mut has_copy = false;
    for b in &func.blocks {
        for op in b.all_ops() {
            match op.kind {
                OpKind::Call { .. } if op.result.is_some() => has_call = true,
                OpKind::Copy(_) => has_copy = true,
                _ => {}
            }
            if has_call && has_copy {
                return true;
            }
        }
    }
    false
}

fn func_has_any_call(func: &Func) -> bool {
    func.blocks
        .iter()
        .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Call { .. })))
}

fn func_has_self_call(name: &JsName, func: &Func, interns: &Interns) -> bool {
    let target = name.as_str();
    func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if interns.str(link_name) == Some(target)
            )
        })
    })
}

fn state_differs_from_snapshot(
    state: &PartitionPhaseOState,
    name: &JsName,
    snap: &RawPhaseOSnapshot,
) -> bool {
    let func_changed = match state.funcs.get(name) {
        Some(Ok(vf)) => vf != &snap.func,
        _ => true,
    };
    if func_changed {
        return true;
    }
    let interns_changed = match (state.interns.get(name), &snap.interns) {
        (None, None) => false,
        (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
        _ => true,
    };
    if interns_changed {
        return true;
    }
    state.origins.get(name) != snap.origins.as_ref()
        || state.summaries.get(name) != snap.summary.as_ref()
}

fn record_devirt_callees_for_items(
    items: &BTreeSet<JsName>,
    state: &PartitionPhaseOState,
    cfg: &PhaseOConfig<'_>,
    out: &mut BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
) {
    for name in items {
        if !state.own_fn_set.contains(name) {
            continue;
        }
        let Some(Ok(vf)) = state.funcs.get(name) else {
            continue;
        };
        let Some(interns) = state
            .interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| cfg.table.get(name).and_then(|it| it.jir.interns()))
        else {
            continue;
        };
        let (callees, _) = scan_pre_o_func_edges(vf.as_func(), interns, cfg.table, cfg.built_funcs);
        if !callees.is_empty() {
            match out.entry(name.clone()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(Arc::new(callees));
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    Arc::make_mut(slot.get_mut()).extend(callees);
                }
            }
        }
    }
}

fn has_cross_universe_remap_decline(stats: &InlineStats) -> bool {
    stats.declined.contains_key(&InlineDecline::TypeBudget)
        || stats.declined.contains_key(&InlineDecline::OriginBudget)
        || stats.declined.contains_key(&InlineDecline::TypeConflict)
        || stats
            .declined
            .contains_key(&InlineDecline::ObjectIncompatible)
}

/// Matches `opt::inline::cost::CostModel::new` budget calculation exactly.
#[inline]
fn inline_program_budget(speed_profile: bool, program_bytes: u64) -> u64 {
    const SPEED_BUDGET_FLOOR: u64 = 24_576;
    const SIZE_BUDGET_DENOMINATOR: u64 = 2_000;
    const SIZE_BUDGET_FLOOR: u64 = 384;
    if speed_profile {
        (program_bytes / 2).max(SPEED_BUDGET_FLOOR)
    } else {
        (program_bytes / SIZE_BUDGET_DENOMINATOR).max(SIZE_BUDGET_FLOOR)
    }
}

fn type_mentions_dyn_trait_def(
    types: &TypeTable,
    roots: &[TypeId],
    trait_def: DefinitionId,
) -> bool {
    use mires_object::jir::types::AdtKind;

    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    for &root in roots {
        if visited.insert(root) {
            stack.push(root);
        }
    }
    while let Some(ty) = stack.pop() {
        let Some(desc) = types.get(ty) else {
            return true;
        };
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(p), ..
            } if p.def == trait_def => return true,
            TypeKind::Tuple(elems) => {
                for &elem in elems {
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
                    for f in fields {
                        push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &u in upvars {
                    push(u);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in &coro.saved_locals {
                    push(saved.ty);
                }
                for &u in &coro.upvars {
                    push(u);
                }
            }
            _ => {}
        }
    }
    false
}

/// Precomputes a deterministic digest of the exact `Option<FmtWriteCha>` outcome produced by
/// `fmt_kernel::dyn_write::analyze_fmt_write_cha` so `PhaseOMemCache` invalidates iff the
/// closed-world `dyn core::fmt::Write` CHA result changes, without false invalidations from
/// unrelated vtables, imports, or decoded/undecoded `core` items in `PartitionOnly` mode.
#[expect(
    clippy::too_many_lines,
    reason = "mirrors fmt_kernel::dyn_write::analyze_fmt_write_cha line-for-line in one self-contained digest helper"
)]
pub(super) fn compute_fmt_write_cha_digest(
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
) -> Hash128 {
    use mires_object::jir::semantic::{StandardOperation, VtableBody, VtableMethod};

    struct ChaVtableInfo<'a> {
        concrete: TypeId,
        trait_ref: Option<DefinitionId>,
        methods: Vec<Option<JsName>>,
        interns: Option<&'a Interns>,
        has_trait_vptr: bool,
    }

    let mut core_crate_ids: BTreeSet<u64> = BTreeSet::new();
    for (id, entry) in items {
        if entry.is_core {
            core_crate_ids.insert(id.definition.crate_id);
        }
    }
    for item in table.values() {
        if item.crate_name == "core" {
            if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                core_crate_ids.insert(id.definition.crate_id);
            }
        }
    }

    let is_auth_core = |link_item: &LinkItem| -> bool {
        if let Some(id) = link_item.jir.summary().and_then(|s| s.key.item) {
            if let Some(entry) = items.get(&id) {
                return entry.is_core;
            }
            if core_crate_ids.contains(&id.definition.crate_id) {
                return true;
            }
        }
        link_item.crate_name == "core"
    };

    let is_write_str = |method_item: &LinkItem| -> bool {
        if method_item
            .jir
            .summary()
            .and_then(|s| s.key.item)
            .and_then(|id| items.get(&id))
            .and_then(|e| e.standard)
            == Some(StandardOperation::StringFmtWriteStr)
        {
            return true;
        }
        let path = method_item.debug_path.as_str();
        path.ends_with("as core::fmt::Write>::write_str")
            || path.ends_with("as std::fmt::Write>::write_str")
            || (is_auth_core(method_item) && path.ends_with("as fmt::Write>::write_str"))
    };

    let is_write_fmt = |method_item: &LinkItem| -> bool {
        if method_item
            .jir
            .summary()
            .and_then(|s| s.key.item)
            .and_then(|id| items.get(&id))
            .and_then(|e| e.standard)
            == Some(StandardOperation::StringFmtWriteFmt)
        {
            return true;
        }
        let path = method_item.debug_path.as_str();
        matches!(
            path,
            "core::fmt::Write::write_fmt" | "std::fmt::Write::write_fmt"
        ) || path.ends_with("as core::fmt::Write>::write_fmt")
            || path.ends_with("as std::fmt::Write>::write_fmt")
            || (is_auth_core(method_item)
                && (path == "fmt::Write::write_fmt" || path.ends_with("as fmt::Write>::write_fmt")))
    };

    let is_default_write_fmt =
        |method_item: &LinkItem, vtable: &ChaVtableInfo<'_>, trait_def: DefinitionId| -> bool {
            if !is_auth_core(method_item) {
                return false;
            }
            match method_item.debug_path.as_str() {
                "core::fmt::Write::write_fmt"
                | "std::fmt::Write::write_fmt"
                | "fmt::Write::write_fmt"
                | "<core::fmt::Formatter<'_> as core::fmt::Write>::write_fmt"
                | "<std::fmt::Formatter<'_> as core::fmt::Write>::write_fmt"
                | "<fmt::Formatter<'_> as fmt::Write>::write_fmt"
                | "<core::fmt::Formatter as core::fmt::Write>::write_fmt"
                | "<std::fmt::Formatter as core::fmt::Write>::write_fmt"
                | "<fmt::Formatter as fmt::Write>::write_fmt" => true,
                "<&mut W as core::fmt::Write>::write_fmt"
                | "<&mut W as std::fmt::Write>::write_fmt"
                | "<&mut W as fmt::Write>::write_fmt" => {
                    let Some(vt_interns) = vtable.interns else {
                        return false;
                    };
                    let types = &vt_interns.types;
                    let Some(TypeKind::Reference {
                        mutable: true,
                        pointee,
                    }) = types.get(types.peeled(vtable.concrete)).map(|d| &d.kind)
                    else {
                        return false;
                    };
                    let Some(inner) = types.get(types.peeled(*pointee)) else {
                        return false;
                    };
                    inner.candidate() == RepresentationCandidate::String
                        || matches!(
                            inner.kind,
                            TypeKind::Dynamic {
                                principal: Some(p),
                                ..
                            } if p.def == trait_def
                        )
                }
                _ => false,
            }
        };

    let result: Option<(DefinitionId, u32, u32)> = (|| {
        let mut all_vtables = Vec::new();
        let mut candidate_defs = BTreeSet::new();
        for link_item in table.values() {
            if link_item.kind != ItemKind::Vtable {
                continue;
            }
            let info = if let Some(vt) = link_item.jir.body().and_then(Body::as_vtable) {
                let vt_interns = link_item.jir.interns()?;
                let mut methods = Vec::with_capacity(vt.methods.len());
                let mut has_trait_vptr = false;
                for entry in &vt.methods {
                    match entry {
                        VtableMethod::Method(direct) => {
                            let sym = vt_interns.str(direct.link_name)?;
                            methods.push(Some(JsName::new(sym.to_owned())));
                        }
                        VtableMethod::Vacant => methods.push(None),
                        VtableMethod::TraitVPtr(sym_id) => {
                            let sym = vt_interns.str(*sym_id)?;
                            if !table.contains_key(sym) {
                                return None;
                            }
                            has_trait_vptr = true;
                            methods.push(None);
                        }
                    }
                }
                ChaVtableInfo {
                    concrete: vt.concrete,
                    trait_ref: vt.trait_def(),
                    methods,
                    interns: Some(vt_interns),
                    has_trait_vptr,
                }
            } else {
                let fact = link_item
                    .jir
                    .summary()
                    .and_then(ItemSummary::thin)
                    .filter(|t| t.is_current_format())
                    .and_then(|t| t.as_vtable())?;
                ChaVtableInfo {
                    concrete: fact.concrete,
                    trait_ref: fact.trait_def(),
                    methods: fact.methods.clone(),
                    interns: link_item.jir.interns(),
                    has_trait_vptr: false,
                }
            };
            if info.trait_ref.is_none() && !info.methods.is_empty() {
                return None;
            }
            if let Some(def_id) = info.trait_ref {
                for method_name in info.methods.iter().flatten() {
                    if let Some(method_item) = table.get(method_name) {
                        if is_auth_core(method_item)
                            && (is_write_fmt(method_item) || is_write_str(method_item))
                        {
                            candidate_defs.insert(def_id);
                        }
                    }
                }
            }
            all_vtables.push(info);
        }
        if candidate_defs.len() != 1 {
            return None;
        }
        let trait_def = *candidate_defs.iter().next()?;
        let mut agreed_slots: Option<(u32, u32)> = None;
        for vtable in &all_vtables {
            if vtable.trait_ref != Some(trait_def) {
                continue;
            }
            if vtable.has_trait_vptr {
                return None;
            }
            let mut write_str_slot = None;
            let mut write_fmt_slot = None;
            for (idx, method_opt) in vtable.methods.iter().enumerate() {
                let Some(method_name) = method_opt else {
                    continue;
                };
                let method_item = table.get(method_name)?;
                let abs_slot = VtableBody::HEADER_SLOTS.checked_add(u32::try_from(idx).ok()?)?;
                if is_write_str(method_item) && write_str_slot.replace(abs_slot).is_some() {
                    return None;
                }
                if is_write_fmt(method_item)
                    && (!is_default_write_fmt(method_item, vtable, trait_def)
                        || write_fmt_slot.replace(abs_slot).is_some())
                {
                    return None;
                }
            }
            let (ws, wf) = (write_str_slot?, write_fmt_slot?);
            if ws == wf {
                return None;
            }
            match agreed_slots {
                None => agreed_slots = Some((ws, wf)),
                Some(prev) if prev != (ws, wf) => return None,
                Some(_) => {}
            }
        }
        let (ws, wf) = agreed_slots?;
        for link_item in table.values() {
            let is_export = link_item
                .jir
                .semantic()
                .is_some_and(BodySemantic::is_js_export);
            if !is_export && link_item.kind != ItemKind::Import {
                continue;
            }
            if let Some(thin) = link_item
                .jir
                .summary()
                .and_then(ItemSummary::thin)
                .filter(|t| t.is_current_format())
            {
                if thin.dyn_disqualified_traits().contains(&trait_def) {
                    return None;
                }
            } else if let Some(Body::Function(fn_body)) = link_item.jir.body() {
                let ins = link_item.jir.interns()?;
                if type_mentions_dyn_trait_def(&ins.types, &fn_body.signature.arguments, trait_def)
                    || type_mentions_dyn_trait_def(
                        &ins.types,
                        &[fn_body.signature.result],
                        trait_def,
                    )
                {
                    return None;
                }
            } else if is_export {
                return None;
            }
        }
        Some((trait_def, ws, wf))
    })();

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.fmt_write_cha.v2\0");
    match result {
        Some((trait_def, ws, wf)) => {
            hasher.write(&[1]);
            hasher.write(&trait_def.crate_id.to_le_bytes());
            hasher.write(&trait_def.local_hash.to_le_bytes());
            hasher.write(&ws.to_le_bytes());
            hasher.write(&wf.to_le_bytes());
            hasher.write(&(core_crate_ids.len() as u64).to_le_bytes());
            for cid in core_crate_ids {
                hasher.write(&cid.to_le_bytes());
            }
        }
        None => hasher.write(&[0]),
    }
    hasher.finish()
}

struct PartitionPhaseOState {
    own_fn_set: BTreeSet<JsName>,
    part_scope: BTreeSet<JsName>,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns: BTreeMap<JsName, Arc<Interns>>,
    origins: BTreeMap<JsName, OriginTable>,
    summaries: BTreeMap<JsName, ItemSummary>,
    inline_stats: InlineStats,
    devirt_stats: DevirtStats,
    dce_items: BTreeSet<JsName>,
    fmt_touched: BTreeSet<JsName>,
    witnesses_recorded: u32,
    witnesses_failed: u32,
    /// Items mutated during `run_pre_inline_passes` (passes 1, 2, 3b, 4a, 4b).
    pre_inline_mutated: BTreeSet<JsName>,
    /// True iff Pass 3a (`prune_invoke`) ran in `run_pre_inline_passes`.
    ran_pre_inline_prune_invoke: bool,
    /// True iff Pass 3a (`prune_invoke`) actually modified at least one function.
    pre_inline_invoke_modified: bool,
}

impl PartitionPhaseOState {
    fn any_own_invoke(&self) -> bool {
        self.own_fn_set.iter().any(|n| {
            self.funcs
                .get(n)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|f| f.has_invoke())
        })
    }

    fn part_scope_uses_type_id(&self, table: &BTreeMap<JsName, LinkItem>) -> bool {
        self.part_scope.iter().any(|name| {
            let thin_has_tid = table
                .get(name)
                .and_then(|it| it.jir.summary())
                .and_then(|s| s.thin())
                .is_some_and(|t| {
                    t.flags
                        .contains(crate::jir::summary::ThinFlags::HAS_TYPE_ID)
                });
            thin_has_tid
                || self
                    .funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .zip(
                        self.interns
                            .get(name)
                            .map(Arc::as_ref)
                            .or_else(|| table.get(name).and_then(|it| it.jir.interns())),
                    )
                    .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
        })
    }

    /// Runs `type_id_fold` with whole-program live vtable metadata and copy-on-write `self.interns`
    /// so cross-CGU `dyn core::any::Any::type_id == TypeId::of::<T>()` comparisons fold to
    /// `OpKind::VtableEq` even when `vt_T` is an undecoded `ThinSummaryKind::Vtable` or not yet
    /// interned in the caller's string table.
    ///
    /// Runs strictly AFTER `prune_drops` (which verifies against immutable `table` interns).
    fn run_partition_type_id_vtable_fold(
        &mut self,
        cfg: &PhaseOConfig<'_>,
        record_pre_inline: bool,
    ) -> BTreeSet<JsName> {
        if !self.part_scope_uses_type_id(cfg.table) {
            return BTreeSet::new();
        }
        let live_vtables: BTreeSet<JsName> = cfg
            .env
            .vtables
            .values()
            .map(|name| JsName::new(name.clone()))
            .collect();
        let may_split_fstr_vtables = cfg.plan.fat_str()
            || cfg.plan.b1_plan.passes().is_some_and(
                crate::link::thin_lto::stage1::WholeProgramB1Passes::may_run_fat_region,
            )
            || cfg.plan.str_prov.is_fat_decoupled();
        let touched = crate::opt::type_id_fold::fold_const_type_id_branches_with_interns(
            cfg.table,
            &self.part_scope,
            &mut self.interns,
            &mut self.funcs,
            crate::opt::type_id_fold::AnyVtableFoldConfig {
                may_split_fstr_vtables,
                live_vtables: Some(&live_vtables),
                items: Some(cfg.env.items),
            },
        );
        let mut own_changed = BTreeSet::new();
        for name in touched {
            if record_pre_inline {
                self.pre_inline_mutated.insert(name.clone());
            }
            if self.own_fn_set.contains(&name) {
                self.dce_items.insert(name.clone());
                own_changed.insert(name);
            }
        }
        own_changed
    }

    fn any_invoke_in(&self, scope: &BTreeSet<JsName>) -> bool {
        scope.iter().any(|n| {
            self.funcs
                .get(n)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|f| f.has_invoke())
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal pre-inline pass driver threading dirty-closure scope filters and capture"
    )]
    fn run_pre_inline_passes(
        &mut self,
        slice: &ThinLtoPartitionSlice,
        cfg: &PhaseOConfig<'_>,
        mode: &PhaseORunMode,
        known_any_type_id: Option<bool>,
        extra_keep_set: Option<&BTreeSet<JsName>>,
        drop_inline_targets: Option<&BTreeSet<JsName>>,
        atomic_collapse_scope: Option<&BTreeSet<JsName>>,
        mut capture: Option<&mut InlineCapture>,
    ) {
        let table = cfg.table;
        let plan = cfg.plan;
        let env = cfg.env;
        let run_inline = mode.passes.inline();
        let run_devirt = mode.passes.devirt();
        let run_dce = mode.passes.ssa_dce();

        // 1. Partition-local `type_id_fold` (always-on soundness floor, scoped strictly to `part_scope`).
        //    Runs without mutating `self.interns` before `prune_drops` (which verifies against `table` interns).
        {
            let _prof = crate::profile::scope("phase_o.pre.type_id");
            let (any_type_id, force_type_id_fold) = match known_any_type_id {
                Some(false) => (false, false),
                Some(true) => (true, true),
                None => (self.part_scope_uses_type_id(table), false),
            };
            if any_type_id {
                let folded = crate::opt::type_id_fold::fold_const_type_id_branches_tracking(
                    table,
                    &self.part_scope,
                    &mut self.funcs,
                    force_type_id_fold,
                );
                self.pre_inline_mutated.extend(folded);
            }
        }

        // 2. Partition-local no-op drop-glue pruning under active `native_string` / `native_vec` /
        //    `typed_heap` flags (depends strictly on `self.funcs` and `env.heap`).
        //    When Stage 1 needed exact Tier-A isolation (`plan.heap_iso_override.is_some()`), Stage 1
        //    facts do not record per-type `vec_from_raw_disqualified_types`; fail closed here and let
        //    whole-program `run_whole_program_post_o_refresh` prune with the exact post-O `HeapPlan`.
        let will_run_pre_prune_invoke =
            run_dce && self.any_invoke_in(drop_inline_targets.unwrap_or(&self.own_fn_set));
        if run_dce {
            let _prof = crate::profile::scope("phase_o.pre.prune_drops");
            let prune_heap = if plan.heap_iso_override.is_some()
                && (env.heap.native_vec_enabled() || env.heap.has_typed_heap())
            {
                Cow::Owned(env.heap.without_typed_heap_or_native_vec())
            } else {
                Cow::Borrowed(env.heap)
            };
            let noop_dyn_drops = if slice.relevant_cha.is_empty()
                || !self.funcs.values().any(|res| {
                    res.as_ref().ok().is_some_and(|vf| {
                        vf.as_func().blocks.iter().any(|b| {
                            b.all_ops().any(|op| {
                                matches!(
                                    op.kind,
                                    OpKind::Drop {
                                        glue: DropGlue::Dynamic,
                                        ..
                                    }
                                )
                            })
                        })
                    })
                }) {
                BTreeSet::new()
            } else {
                crate::opt::devirtualize::WorldClosure::from_cha_targets(slice.relevant_cha.clone())
                    .noop_dyn_drop_traits(table)
            };
            let prune_scope = atomic_collapse_scope.map(|mutate| PruneDropsScope {
                mutate,
                skip_non_mutate_drop_rewrites: !will_run_pre_prune_invoke,
            });
            let pruned_drops = crate::opt::prune_drops::run_with_scope(
                table,
                &mut self.funcs,
                prune_heap.as_ref(),
                &BTreeSet::new(),
                &BTreeSet::new(),
                &noop_dyn_drops,
                prune_scope,
            );
            for name in pruned_drops {
                self.pre_inline_mutated.insert(name.clone());
                if self.own_fn_set.contains(&name) {
                    self.dce_items.insert(name);
                }
            }
        }

        // 2b. Cross-CGU `Any::type_id` -> `OpKind::VtableEq` folding with whole-program live
        //     vtable summaries and copy-on-write `self.interns` (every subsequent pass reads
        //     `self.interns`).
        if env.opts.is_optimized() && known_any_type_id != Some(false) {
            let _ = self.run_partition_type_id_vtable_fold(cfg, true);
        }

        // 3. Pre-inline `prune_invoke` and single-threaded atomic `Ordering` switch collapse on
        //    `part_scope` (matching monolithic `o_group.rs` so imported `Arc`/`Weak` helpers shrink
        //    before inlining into `own_fn_set`).
        if run_dce {
            if self.any_invoke_in(drop_inline_targets.unwrap_or(&self.own_fn_set)) {
                let _prof = crate::profile::scope("phase_o.pre.prune_invoke");
                self.ran_pre_inline_prune_invoke = true;
                if let Some(cap) = capture.as_deref_mut() {
                    cap.ran_pre_inline_prune_invoke = true;
                }
                let pruned = run_partition_prune_invoke(
                    table,
                    &self.part_scope,
                    &self.interns,
                    &mut self.funcs,
                    plan.track_panic_unwind(),
                    cfg.has_custom_allocator,
                    env.opts.roots(),
                );
                if pruned.modified > 0 {
                    self.pre_inline_invoke_modified = true;
                }
                self.witnesses_recorded += pruned.witnesses_recorded;
                self.witnesses_failed += pruned.witnesses_failed;
            }
            if env.opts.is_optimized() {
                let _prof = crate::profile::scope("phase_o.pre.atomic");
                let collapse_scope = atomic_collapse_scope.unwrap_or(&self.part_scope);
                let (atomic_modified, rec, fail) = run_partition_pre_atomic_switch_collapse(
                    collapse_scope,
                    table,
                    &self.interns,
                    &mut self.funcs,
                );
                self.witnesses_recorded += rec;
                self.witnesses_failed += fail;
                for name in atomic_modified {
                    self.pre_inline_mutated.insert(name.clone());
                    if self.own_fn_set.contains(&name) {
                        self.dce_items.insert(name);
                    }
                }
                if run_inline {
                    let (simplified, rec, fail) =
                        run_partition_pre_simplify_compact_inline_always_wrappers(
                            collapse_scope,
                            table,
                            &self.interns,
                            &mut self.funcs,
                        );
                    self.witnesses_recorded += rec;
                    self.witnesses_failed += fail;
                    for name in simplified {
                        self.pre_inline_mutated.insert(name.clone());
                        if self.own_fn_set.contains(&name) {
                            self.dce_items.insert(name);
                        }
                    }
                }
            }
        }

        // 4. Pre-inline `devirtualize::run_with_world_and_config` using Stage 1 `slice.relevant_cha`,
        //    followed by pre-inline `drop_inline` (matching monolithic `o_group.rs`).
        if run_devirt {
            let _prof = crate::profile::scope("phase_o.pre.devirt");
            let pre_devirt =
                run_partition_devirt(slice, cfg, mode.devirt_config, self, extra_keep_set);
            if let Some(cap) = capture.as_deref_mut() {
                if !pre_devirt.items.is_empty() {
                    record_devirt_callees_for_items(
                        &pre_devirt.items,
                        self,
                        cfg,
                        &mut cap.devirt_callees,
                    );
                    for name in &pre_devirt.items {
                        if self.own_fn_set.contains(name) {
                            cap.pre_devirt_items.insert(name.clone());
                        }
                    }
                }
            }
            self.pre_inline_mutated
                .extend(pre_devirt.items.iter().cloned());
            self.devirt_stats.applied += pre_devirt.applied;
            self.devirt_stats.items.extend(pre_devirt.items);
            self.witnesses_recorded += pre_devirt.witnesses_recorded;
            self.witnesses_failed += pre_devirt.witnesses_failed;
        }
        if run_inline && env.opts.is_optimized() {
            let _prof = crate::profile::scope("phase_o.pre.drop_inline");
            if mode.speed_profile {
                if let Some(cap) = capture.as_deref_mut() {
                    seed_live_vec_drops_capture(self, cfg, &mut cap.live_vec_drops);
                }
            }
            let targets = drop_inline_targets.unwrap_or(&self.own_fn_set);
            let drop_inlined = crate::opt::drop_inline::run_with_interns(
                table,
                &mut self.interns,
                &mut self.funcs,
                Some(targets),
                mode.speed_profile,
            );
            if mode.speed_profile && !drop_inlined.is_empty() {
                if let Some(cap) = capture {
                    intersect_live_vec_drops_capture(
                        self,
                        cfg,
                        &mut cap.live_vec_drops,
                        Some(&drop_inlined),
                    );
                }
            }
            for name in drop_inlined {
                self.pre_inline_mutated.insert(name.clone());
                if self.own_fn_set.contains(&name) {
                    self.dce_items.insert(name);
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "sequential 2-round inline/devirt state machine with boundary snapshots and dirty-closure coordination"
    )]
    fn run_inline_devirt_rounds(
        &mut self,
        slice: &ThinLtoPartitionSlice,
        cfg: &PhaseOConfig<'_>,
        mode: &PhaseORunMode,
        mut inc_ctx: Option<&mut IncrementalInlineCtx<'_>>,
        capture: &mut Option<InlineCapture>,
        extra_keep_set: Option<&BTreeSet<JsName>>,
    ) {
        let table = cfg.table;
        let plan = cfg.plan;
        let env = cfg.env;
        let run_inline = mode.passes.inline();
        let run_devirt = mode.passes.devirt();
        let run_dce = mode.passes.ssa_dce();

        let max_rounds =
            if env.opts.is_optimized() && run_inline && mode.passes.multi_round_inline() {
                2
            } else {
                1
            };
        let inline_fat_str = if plan.str_prov.is_fat_decoupled() && env.opts.is_optimized() {
            false
        } else {
            env.fat_str
        };

        let mut cg_cache = callgraph::IncrementalCallgraph::default();
        let mut cg_dirty: BTreeSet<JsName> = BTreeSet::new();

        for round in 0..max_rounds {
            // In dirty-closure mode, capture pre-round structural DAG shapes for read-only
            // `keep_set` callees BEFORE overwriting `self.funcs` with their post-r0-i0 /
            // post-r1-i0 bodies so `build_inline_dag` matches a full partition build bit-for-bit.
            let mut ro_pre_shapes: Option<
                BTreeMap<JsName, crate::opt::inline::PreInlineCalleeShape>,
            > = None;
            if let Some(ctx) = inc_ctx.as_deref_mut() {
                let _prof = crate::profile::scope("phase_o.mid.ro_load");
                let mut shapes = BTreeMap::new();
                if round == 0 {
                    let to_load: Vec<&JsName> = ctx
                        .read_only_callees
                        .iter()
                        .filter(|callee| {
                            // Fast path: when `callee` was already loaded from `cfg.built_funcs`
                            // for pre-inline passes, was never modified in `prev`, and was not
                            // mutated by `run_pre_inline_passes` (remembering `prune_invoke` only
                            // mutates functions with `has_invoke() == true`), its entry in
                            // `self.funcs` is already exact.
                            let maybe_mutated_by_invoke = self.pre_inline_invoke_modified
                                && cfg
                                    .built_funcs
                                    .get(*callee)
                                    .and_then(|r| r.as_ref().ok())
                                    .is_some_and(|f| f.has_invoke());
                            let already_exact = !ctx.prev.modified_items.contains(*callee)
                                && self.funcs.contains_key(*callee)
                                && !self.pre_inline_mutated.contains(*callee)
                                && !maybe_mutated_by_invoke
                                && !self.interns.contains_key(*callee)
                                && !self.origins.contains_key(*callee)
                                && !self.summaries.contains_key(*callee);
                            !already_exact
                        })
                        .collect();
                    for &callee in &to_load {
                        if let Some(Ok(pre_vf)) = self
                            .funcs
                            .get(callee)
                            .or_else(|| cfg.built_funcs.get(callee))
                        {
                            shapes.insert(
                                callee.clone(),
                                crate::opt::inline::pre_inline_callee_shape(pre_vf.as_func()),
                            );
                        }
                    }
                    if !load_keep_callees_batch(
                        self,
                        &to_load,
                        ctx.prev,
                        cfg,
                        PhaseOBoundary::PostR0I0,
                    ) {
                        ctx.bail("ro_load_r0");
                        return;
                    }
                } else {
                    let to_load: Vec<&JsName> = ctx
                        .read_only_callees
                        .iter()
                        .filter(|callee| {
                            keep_mutated_in_range(
                                ctx.prev,
                                callee,
                                PhaseOBoundary::PreR0P6c,
                                PhaseOBoundary::PostR1I0.index(),
                            )
                        })
                        .collect();
                    for &callee in &to_load {
                        if let Some((pre_func, _)) = lookup_keep_func_and_interns(
                            ctx.prev,
                            cfg,
                            callee,
                            PhaseOBoundary::PreR1,
                        ) {
                            shapes.insert(
                                callee.clone(),
                                crate::opt::inline::pre_inline_callee_shape(pre_func),
                            );
                        }
                    }
                    if !load_keep_callees_batch(
                        self,
                        &to_load,
                        ctx.prev,
                        cfg,
                        PhaseOBoundary::PostR1I0,
                    ) {
                        ctx.bail("ro_load_r1");
                        return;
                    }
                    for &callee in &to_load {
                        cg_dirty.insert(callee.clone());
                    }
                }
                if !shapes.is_empty() {
                    ro_pre_shapes = Some(shapes);
                }
            }

            let round_inline_applied = if run_inline {
                let round_inline = run_partition_inline(
                    slice,
                    cfg,
                    inline_fat_str,
                    self,
                    round,
                    inc_ctx.as_deref_mut(),
                    ro_pre_shapes.as_ref(),
                    capture.as_mut(),
                    &mut cg_cache,
                    &mut cg_dirty,
                );
                if inc_ctx.as_ref().is_some_and(|ctx| ctx.bailed()) {
                    return;
                }
                if inc_ctx.is_some() && has_cross_universe_remap_decline(&round_inline) {
                    if let Some(ctx) = inc_ctx.as_deref_mut() {
                        ctx.bail("remap_decline");
                    }
                    return;
                }
                if let Some(cap) = capture.as_mut() {
                    if round == 0 {
                        for name in &round_inline.items {
                            if self.own_fn_set.contains(name) {
                                cap.r0_inline_items.insert(name.clone());
                                cap.r0_trigger_items.insert(name.clone());
                            }
                        }
                    } else {
                        for name in &round_inline.items {
                            if self.own_fn_set.contains(name) {
                                cap.r1_modified_items.insert(name.clone());
                            }
                        }
                        if round_inline.applied > 0 {
                            cap.had_multi_round = true;
                        }
                    }
                }
                self.witnesses_recorded += round_inline.witnesses_recorded;
                self.witnesses_failed += round_inline.witnesses_failed;
                let applied = round_inline.applied;
                self.inline_stats.merge(round_inline);
                applied
            } else {
                0
            };

            let keep_r0_inline = inc_ctx
                .as_ref()
                .is_some_and(|ctx| round == 0 && ctx.flags.has(IncInlineFlags::KEEP_R0_INLINE));
            let keep_pre_devirt = inc_ctx
                .as_ref()
                .is_some_and(|ctx| round == 0 && ctx.flags.has(IncInlineFlags::KEEP_PRE_DEVIRT));
            let keep_r0_devirt = inc_ctx
                .as_ref()
                .is_some_and(|ctx| round == 0 && ctx.flags.has(IncInlineFlags::KEEP_R0_DEVIRT));

            // In `prev`, Pass 6a/6b/6c ran on `keep_set` whenever ANY item in `P` (`keep_set` OR
            // `old_work_set`) inlined in round 0 (`!prev.r0_inline_items.is_empty()`).
            // - If `!prev_r0_inline && new_r0_inline`: `prev` skipped Pass 6a/6b/6c on `keep_set`
            //   while the new full run would run it -> fail closed.
            // - If `prev_r0_inline && !new_r0_inline`: `prev` ran Pass 6a/6b/6c on `keep_set` while
            //   the new full run would skip it -> fail closed iff `keep_set` was actually mutated
            //   by Pass 6a/6b (`PostR0Inline`) or Pass 6c (`PreR0P6c`) in `prev`.
            // - When both are `true` (e.g. `work_set` inlined in both `prev` and `cur`), `keep_set`
            //   is 100% valid even if `keep_r0_inline == false`!
            if round == 0 {
                if let Some(ctx) = inc_ctx.as_deref_mut() {
                    let prev_r0_inline = !ctx.prev.r0_inline_items.is_empty();
                    let new_r0_inline = round_inline_applied > 0 || keep_r0_inline;
                    if !prev_r0_inline && new_r0_inline {
                        ctx.bail("r0_keep_no_inline");
                        return;
                    }
                    if prev_r0_inline && !new_r0_inline {
                        let keep_mutated_r0_p6 = ctx.keep_set.iter().any(|k| {
                            ctx.prev.boundary_snapshots[PhaseOBoundary::PostR0Inline.index()]
                                .contains_key(k)
                                || ctx.prev.boundary_snapshots[PhaseOBoundary::PreR0P6c.index()]
                                    .contains_key(k)
                        });
                        if keep_mutated_r0_p6 {
                            ctx.bail("r0_keep_no_inline");
                            return;
                        }
                    }
                }
            }

            let eff_inline_applied = round_inline_applied > 0 || keep_r0_inline;
            let eff_pre_devirt = self.devirt_stats.applied > 0 || keep_pre_devirt;
            let p6a_boundary = if round == 0 {
                PhaseOBoundary::PostR0Inline
            } else {
                PhaseOBoundary::PostR1Inline
            };
            let p6c_boundary = if round == 0 {
                PhaseOBoundary::PreR0P6c
            } else {
                PhaseOBoundary::PreR1P6c
            };
            let p7_boundary = if round == 0 {
                PhaseOBoundary::PreR0P7
            } else {
                PhaseOBoundary::PreR1P7
            };

            let track_next_cg = round + 1 < max_rounds;

            // Fold any `Any::type_id == TypeId::of::<T>()` pairs exposed by inlining
            // `Any::is` / `Any::downcast_ref` / `TypeId::of`.
            let post_inline_tid_folded = if env.opts.is_optimized() && round_inline_applied > 0 {
                let tid_cands = capture.as_ref().and_then(|_| {
                    self.part_scope_uses_type_id(table)
                        .then(|| snapshot_matching_own_items(self, |_, _| true))
                });
                let touched = self.run_partition_type_id_vtable_fold(cfg, false);
                if !touched.is_empty() {
                    if track_next_cg {
                        cg_dirty.extend(touched.iter().cloned());
                    }
                    if let (Some(cap), Some(cands)) = (capture.as_mut(), tid_cands) {
                        let mutated = commit_candidates_to_boundary(
                            cap,
                            p6a_boundary,
                            self,
                            cands,
                            Some(&touched),
                        );
                        if round == 0 {
                            cap.r0_trigger_items.extend(mutated);
                        } else {
                            cap.r1_modified_items.extend(mutated);
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };

            let mut pruned_post_inline = post_inline_tid_folded;
            if run_dce
                && (eff_inline_applied || (round == 0 && eff_pre_devirt))
                && self.any_own_invoke()
            {
                let _prof = crate::profile::scope("phase_o.mid.prune_invoke");
                // Advance any read-only `keep_set` callee mutated in inner rounds 1..2 to its
                // exact `PostR{0,1}Inline` state before Pass 6a `prune_invoke`.
                if let Some(ctx) = inc_ctx.as_deref_mut() {
                    let from_b = if round == 0 {
                        PhaseOBoundary::PostR0I0
                    } else {
                        PhaseOBoundary::PostR1I0
                    };
                    let to_load: Vec<&JsName> = ctx
                        .read_only_callees
                        .iter()
                        .filter(|callee| {
                            keep_mutated_in_range(ctx.prev, callee, from_b, p6a_boundary.index())
                        })
                        .collect();
                    if !load_keep_callees_batch(self, &to_load, ctx.prev, cfg, p6a_boundary) {
                        ctx.bail("ro_r0_inner_later_p6a");
                        return;
                    }
                    if track_next_cg {
                        for &callee in &to_load {
                            cg_dirty.insert(callee.clone());
                        }
                    }
                }
                let pre_invoke_fns: Vec<JsName> = if track_next_cg {
                    self.funcs
                        .iter()
                        .filter(|(_, res)| res.as_ref().ok().is_some_and(|vf| vf.has_invoke()))
                        .map(|(name, _)| name.clone())
                        .collect()
                } else {
                    Vec::new()
                };
                let p6a_cands = capture
                    .as_ref()
                    .map(|_| snapshot_matching_own_items(self, |_, vf| vf.has_invoke()));
                let pruned = run_partition_prune_invoke(
                    table,
                    &self.part_scope,
                    &self.interns,
                    &mut self.funcs,
                    plan.track_panic_unwind(),
                    cfg.has_custom_allocator,
                    env.opts.roots(),
                );
                self.witnesses_recorded += pruned.witnesses_recorded;
                self.witnesses_failed += pruned.witnesses_failed;
                let p6a_modified = pruned.modified > 0;
                pruned_post_inline |= p6a_modified;
                if p6a_modified && track_next_cg {
                    cg_dirty.extend(pre_invoke_fns);
                }
                if let (Some(cap), Some(cands)) = (capture.as_mut(), p6a_cands) {
                    if p6a_modified {
                        let mutated =
                            commit_candidates_to_boundary(cap, p6a_boundary, self, cands, None);
                        if round == 0 {
                            cap.r0_trigger_items.extend(mutated);
                        } else {
                            cap.r1_modified_items.extend(mutated);
                        }
                    }
                }
            }

            let mut round_devirt_applied = 0u32;
            if run_devirt && eff_inline_applied {
                let _prof = crate::profile::scope("phase_o.mid.devirt");
                let p6b_cands = capture.as_ref().map(|_| {
                    snapshot_matching_own_items(self, |_, vf| func_has_devirt_site(vf.as_func()))
                });
                let post_devirt =
                    run_partition_devirt(slice, cfg, mode.devirt_config, self, extra_keep_set);
                if let Some(cap) = capture.as_mut() {
                    if let Some(cands) = p6b_cands {
                        if !post_devirt.items.is_empty() {
                            commit_candidates_to_boundary(
                                cap,
                                p6a_boundary,
                                self,
                                cands,
                                Some(&post_devirt.items),
                            );
                        }
                    }
                    if !post_devirt.items.is_empty() {
                        record_devirt_callees_for_items(
                            &post_devirt.items,
                            self,
                            cfg,
                            &mut cap.devirt_callees,
                        );
                        if round == 0 {
                            for name in &post_devirt.items {
                                if self.own_fn_set.contains(name) {
                                    cap.r0_post_devirt_items.insert(name.clone());
                                    cap.r0_trigger_items.insert(name.clone());
                                }
                            }
                        } else {
                            for name in &post_devirt.items {
                                if self.own_fn_set.contains(name) {
                                    cap.r1_modified_items.insert(name.clone());
                                }
                            }
                        }
                    }
                }
                if track_next_cg {
                    cg_dirty.extend(post_devirt.items.iter().cloned());
                }
                round_devirt_applied = post_devirt.applied;
                self.devirt_stats.applied += post_devirt.applied;
                self.devirt_stats.items.extend(post_devirt.items);
                self.witnesses_recorded += post_devirt.witnesses_recorded;
                self.witnesses_failed += post_devirt.witnesses_failed;
            }

            let eff_devirt_applied = round_devirt_applied > 0 || keep_r0_devirt;
            let will_run_p6c =
                run_inline && env.opts.is_optimized() && (eff_inline_applied || eff_devirt_applied);
            // Advance any read-only `keep_set` callee mutated in inner rounds 1..2 or Pass 6a/6b
            // to its exact `PreR{0,1}P6c` state before Pass 6c (`drop_inline`).
            if let Some(ctx) = inc_ctx.as_deref_mut() {
                let _prof = crate::profile::scope("phase_o.mid.ro_p6c_load");
                let from_b = if round == 0 {
                    PhaseOBoundary::PostR0I0
                } else {
                    PhaseOBoundary::PostR1I0
                };
                let to_load: Vec<&JsName> = ctx
                    .read_only_callees
                    .iter()
                    .filter(|callee| {
                        keep_mutated_in_range(ctx.prev, callee, from_b, p6c_boundary.index())
                    })
                    .collect();
                if !load_keep_callees_batch(self, &to_load, ctx.prev, cfg, p6c_boundary) {
                    ctx.bail("ro_drop_glue_r0_p6");
                    return;
                }
                if track_next_cg {
                    for &callee in &to_load {
                        cg_dirty.insert(callee.clone());
                    }
                }
            }

            let mut post_drop_inlined = false;
            if will_run_p6c {
                let _prof = crate::profile::scope("phase_o.mid.drop_inline");
                if mode.speed_profile {
                    if let Some(cap) = capture.as_mut() {
                        intersect_live_vec_drops_capture(self, cfg, &mut cap.live_vec_drops, None);
                    }
                }
                // Only drop glues in the transitive `OpKind::Drop` closure of `self.own_fn_set`
                // can ever be read by `drop_inline` on `self.own_fn_set`. If any such read-only
                // glue was mutated by Pass 6c in `prev`, co-run Pass 6c on those glues and
                // self-verify exact `PreR{0,1}P7` parity (failing closed on any discrepancy or
                // shared `Vec<NeedsDrop, Global>` interference under `ReleaseSpeed`).
                let mut mutated_dropped_glues: BTreeSet<JsName> = BTreeSet::new();
                let mut dynamic_p6c_witnesses: BTreeSet<JsName> = BTreeSet::new();
                if let Some(ctx) = inc_ctx.as_deref_mut() {
                    let mut work_drop_closure: BTreeSet<JsName> = BTreeSet::new();
                    let mut drop_queue: VecDeque<JsName> =
                        self.own_fn_set.iter().cloned().collect();
                    let scan_drops = |func: &Func,
                                      interns: &Interns,
                                      closure: &mut BTreeSet<JsName>,
                                      queue: &mut VecDeque<JsName>|
                     -> bool {
                        for block in &func.blocks {
                            for op in block.all_ops() {
                                if let OpKind::Drop {
                                    glue: DropGlue::Direct(target),
                                    ..
                                } = &op.kind
                                {
                                    let Some(sym) = interns.str(target.link_name) else {
                                        return false;
                                    };
                                    let target_name = JsName::new(sym.to_owned());
                                    if ctx.keep_set.contains(&target_name)
                                        && !self.funcs.contains_key(&target_name)
                                    {
                                        return false;
                                    }
                                    if closure.insert(target_name.clone()) {
                                        queue.push_back(target_name);
                                    }
                                }
                            }
                        }
                        true
                    };
                    while let Some(cur) = drop_queue.pop_front() {
                        if let Some(Ok(vf)) = self.funcs.get(&cur) {
                            let Some(interns) = self
                                .interns
                                .get(&cur)
                                .map(Arc::as_ref)
                                .or_else(|| table.get(&cur).and_then(|it| it.jir.interns()))
                            else {
                                ctx.bail("ro_drop_glue_r0_p6");
                                return;
                            };
                            if !scan_drops(
                                vf.as_func(),
                                interns,
                                &mut work_drop_closure,
                                &mut drop_queue,
                            ) {
                                ctx.bail("ro_drop_glue_r0_p6");
                                return;
                            }
                        }
                        if ctx.read_only_callees.contains(&cur) {
                            if let Some((p7_func, p7_interns)) =
                                lookup_keep_func_and_interns(ctx.prev, cfg, &cur, p7_boundary)
                            {
                                if !scan_drops(
                                    p7_func,
                                    p7_interns,
                                    &mut work_drop_closure,
                                    &mut drop_queue,
                                ) {
                                    ctx.bail("ro_drop_glue_r0_p6");
                                    return;
                                }
                            }
                        }
                    }
                    for g in &work_drop_closure {
                        if ctx.read_only_callees.contains(g)
                            && ctx.prev.boundary_snapshots[p6c_boundary.index()].contains_key(g)
                        {
                            mutated_dropped_glues.insert(g.clone());
                        }
                    }
                    if mode.speed_profile {
                        let mut closure_vec_glues: BTreeSet<JsName> = work_drop_closure
                            .iter()
                            .filter(|g| {
                                drop_glue_pointee_ty(g, table, cfg.built_funcs).is_some_and(
                                    |(ins, pt)| is_dropping_elem_global_vec_ty(&ins.types, pt),
                                )
                            })
                            .cloned()
                            .collect();
                        // Also scan direct `OpKind::Call` and `OpKind::Const` references to
                        // `Vec<NeedsDrop, Global>` drop glues across `self.own_fn_set` and
                        // `work_drop_closure`, matching `opt::drop_inline::collect_sole_caller_vec_drop_callees`'s
                        // `non_drop_refs` disqualification.
                        let scan_non_drop_vec_refs =
                            |func: &Func, interns: &Interns, out: &mut BTreeSet<JsName>| {
                                for block in &func.blocks {
                                    for op in block.all_ops() {
                                        match &op.kind {
                                            OpKind::Call {
                                                callee: RCallee::Direct { link_name, .. },
                                                ..
                                            } => {
                                                if let Some(sym) = interns.str(*link_name) {
                                                    if is_drop_glue_sym(sym, table) {
                                                        let cand = JsName::new(sym.to_owned());
                                                        collect_vec_drop_targets(
                                                            &cand,
                                                            table,
                                                            cfg.built_funcs,
                                                            out,
                                                        );
                                                    }
                                                }
                                            }
                                            OpKind::Const(tree) => {
                                                crate::analysis::std_index::visit_const_fn_names(
                                                    tree,
                                                    interns,
                                                    &mut |sym| {
                                                        if is_drop_glue_sym(sym, table) {
                                                            let cand = JsName::new(sym.to_owned());
                                                            collect_vec_drop_targets(
                                                                &cand,
                                                                table,
                                                                cfg.built_funcs,
                                                                out,
                                                            );
                                                        }
                                                    },
                                                );
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            };
                        for cur in self.own_fn_set.iter().chain(work_drop_closure.iter()) {
                            if let Some(Ok(vf)) = self.funcs.get(cur) {
                                if let Some(interns) = self
                                    .interns
                                    .get(cur)
                                    .map(Arc::as_ref)
                                    .or_else(|| table.get(cur).and_then(|it| it.jir.interns()))
                                {
                                    scan_non_drop_vec_refs(
                                        vf.as_func(),
                                        interns,
                                        &mut closure_vec_glues,
                                    );
                                }
                            }
                            if ctx.read_only_callees.contains(cur) {
                                if let Some((p7_func, p7_interns)) =
                                    lookup_keep_func_and_interns(ctx.prev, cfg, cur, p7_boundary)
                                {
                                    scan_non_drop_vec_refs(
                                        p7_func,
                                        p7_interns,
                                        &mut closure_vec_glues,
                                    );
                                }
                            }
                        }
                        if !closure_vec_glues.is_empty() {
                            // Inspect every `keep_set` item mutated anywhere in Phase O
                            // (`modified_items` or `[p6a_boundary..=PrePostPass]`) at exact
                            // `p6c_boundary` across ALL blocks via `func_may_reference_any`. Any
                            // `keep_set` item omitted from `p6c_changed_keep` is guaranteed
                            // identical at `p6c_boundary` to pre-O `built_funcs`, whose all blocks
                            // were already scanned into `prev.item_vec_drop_callees` (even blocks
                            // skipped by `ConstReachability` in `item_post_inline_refs`).
                            let need_boundary_check: LookupSet<&str> = closure_vec_glues
                                .iter()
                                .filter(|g| {
                                    !mutated_dropped_glues.is_empty()
                                        || !ctx.saturated_work_vec_glues.contains(*g)
                                })
                                .map(JsName::as_str)
                                .collect();
                            let mut p6c_boundary_keep_glues: BTreeSet<&JsName> = BTreeSet::new();
                            if !need_boundary_check.is_empty() {
                                let mut p6c_changed_keep: BTreeSet<&JsName> = BTreeSet::new();
                                for name in &ctx.prev.modified_items {
                                    if ctx.keep_set.contains(name)
                                        && !mutated_dropped_glues.contains(name)
                                    {
                                        p6c_changed_keep.insert(name);
                                    }
                                }
                                for b in p6a_boundary.index()..=PhaseOBoundary::PrePostPass.index()
                                {
                                    for name in ctx.prev.boundary_snapshots[b].keys() {
                                        if ctx.keep_set.contains(name)
                                            && !mutated_dropped_glues.contains(name)
                                        {
                                            p6c_changed_keep.insert(name);
                                        }
                                    }
                                }
                                for k in p6c_changed_keep {
                                    let Some((func, interns)) = lookup_keep_func_and_interns(
                                        ctx.prev,
                                        cfg,
                                        k,
                                        p6c_boundary,
                                    ) else {
                                        ctx.bail("ro_drop_glue_r0_p6");
                                        return;
                                    };
                                    if func_may_reference_any(func, interns, |s| {
                                        need_boundary_check.contains(s)
                                    }) {
                                        for g in &closure_vec_glues {
                                            if need_boundary_check.contains(g.as_str())
                                                && func_may_reference_any(func, interns, |s| {
                                                    s == g.as_str()
                                                })
                                            {
                                                p6c_boundary_keep_glues.insert(g);
                                            }
                                        }
                                    }
                                }
                            }
                            if !mutated_dropped_glues.is_empty() {
                                let has_keep_vec_conflict = !p6c_boundary_keep_glues.is_empty()
                                    || ctx.keep_set.iter().any(|k| {
                                        !mutated_dropped_glues.contains(k)
                                            && (ctx.prev.item_vec_drop_callees.get(k).is_some_and(
                                                |vds| {
                                                    vds.iter()
                                                        .any(|v| closure_vec_glues.contains(v))
                                                },
                                            ) || ctx
                                                .prev
                                                .item_post_inline_refs
                                                .get(k)
                                                .is_some_and(|refs| {
                                                    refs.iter()
                                                        .any(|r| closure_vec_glues.contains(r))
                                                })
                                                || table.get(k).is_some_and(|it| {
                                                    it.refs
                                                        .iter()
                                                        .any(|r| closure_vec_glues.contains(r))
                                                }))
                                    });
                                if has_keep_vec_conflict {
                                    ctx.bail("ro_drop_glue_r0_p6");
                                    return;
                                }
                            }
                            // Inlining inside `work_set` can expose a `Vec<NeedsDrop, Global>` drop
                            // glue that was not in pre-O `cur_vec_drop_callees` (and therefore not
                            // covered by `ctx.saturated_vec_drop_witnesses`). Ensure `drop_inline`
                            // cannot misclassify it as a sole-caller drop when `keep_set` also
                            // references it: attach a clean saturated witness (`>= 3` guaranteed
                            // live `keep_set` callers) or fail closed.
                            let mut vec_glue_cache: LookupMap<&JsName, bool> = LookupMap::default();
                            for g in &closure_vec_glues {
                                if ctx.saturated_work_vec_glues.contains(g) {
                                    continue;
                                }
                                let keep_references_g = p6c_boundary_keep_glues.contains(g)
                                    || ctx.keep_set.iter().any(|k| {
                                        !mutated_dropped_glues.contains(k)
                                            && (ctx
                                                .prev
                                                .item_vec_drop_callees
                                                .get(k)
                                                .is_some_and(|vds| vds.contains(g))
                                                || ctx
                                                    .prev
                                                    .item_live_vec_drops
                                                    .get(k)
                                                    .is_some_and(|vds| vds.contains(g))
                                                || ctx
                                                    .prev
                                                    .item_post_inline_refs
                                                    .get(k)
                                                    .is_some_and(|refs| refs.contains(g))
                                                || table
                                                    .get(k)
                                                    .is_some_and(|it| it.refs.contains(g)))
                                    });
                                if !keep_references_g {
                                    continue;
                                }
                                let live_keep_callers = ctx
                                    .keep_set
                                    .iter()
                                    .filter(|k| {
                                        ctx.prev
                                            .item_live_vec_drops
                                            .get(*k)
                                            .is_some_and(|vds| vds.contains(g))
                                    })
                                    .count();
                                let found_witness = if live_keep_callers >= 3 {
                                    ctx.prev.item_live_vec_drops.iter().find_map(
                                        |(cand, live_drops)| {
                                            if !ctx.keep_set.contains(cand)
                                                || ctx.read_only_callees.contains(cand)
                                                || self.funcs.contains_key(cand)
                                                || !live_drops.contains(g)
                                            {
                                                return None;
                                            }
                                            let item = table.get(cand)?;
                                            if is_replaced_drop_body_item(item)
                                                || !item.refs.contains(g)
                                                || item
                                                    .refs
                                                    .iter()
                                                    .any(|r| self.own_fn_set.contains(r))
                                            {
                                                return None;
                                            }
                                            let safe_refs = item.refs.iter().all(|r| {
                                                if r == g
                                                    || ctx.saturated_work_vec_glues.contains(r)
                                                    || !is_drop_glue_item(r, table)
                                                {
                                                    return true;
                                                }
                                                let is_vec =
                                                    if let Some(&cached) = vec_glue_cache.get(r) {
                                                        cached
                                                    } else {
                                                        let val = drop_glue_pointee_ty(
                                                            r,
                                                            table,
                                                            cfg.built_funcs,
                                                        )
                                                        .is_some_and(|(ins, pt)| {
                                                            is_dropping_elem_global_vec_ty(
                                                                &ins.types, pt,
                                                            )
                                                        });
                                                        vec_glue_cache.insert(r, val);
                                                        val
                                                    };
                                                !is_vec
                                            });
                                            safe_refs.then(|| cand.clone())
                                        },
                                    )
                                } else {
                                    None
                                };
                                if let Some(wit) = found_witness {
                                    dynamic_p6c_witnesses.insert(wit);
                                } else {
                                    ctx.bail("ro_drop_glue_r0_p6");
                                    return;
                                }
                            }
                        }
                    }
                }

                let extra_witnesses = inc_ctx
                    .as_deref()
                    .map(|ctx| ctx.saturated_vec_drop_witnesses)
                    .filter(|w| !w.is_empty());
                let p6c_targets: Cow<'_, BTreeSet<JsName>> = if mutated_dropped_glues.is_empty()
                    && extra_witnesses.is_none()
                    && dynamic_p6c_witnesses.is_empty()
                {
                    Cow::Borrowed(&self.own_fn_set)
                } else {
                    let mut targets = self.own_fn_set.clone();
                    targets.extend(mutated_dropped_glues.iter().cloned());
                    if let Some(witnesses) = extra_witnesses {
                        targets.extend(witnesses.iter().cloned());
                    }
                    targets.extend(dynamic_p6c_witnesses);
                    Cow::Owned(targets)
                };
                let p6c_cands = capture.as_ref().map(|_| {
                    snapshot_matching_own_items(self, |_, vf| func_has_drop_op(vf.as_func()))
                });
                let drop_inlined = crate::opt::drop_inline::run_with_interns(
                    table,
                    &mut self.interns,
                    &mut self.funcs,
                    Some(p6c_targets.as_ref()),
                    mode.speed_profile,
                );
                if mode.speed_profile && !drop_inlined.is_empty() {
                    if let Some(cap) = capture.as_mut() {
                        intersect_live_vec_drops_capture(
                            self,
                            cfg,
                            &mut cap.live_vec_drops,
                            Some(&drop_inlined),
                        );
                    }
                }
                if let Some(ctx) = inc_ctx.as_deref_mut() {
                    for g in &mutated_dropped_glues {
                        let actual = self
                            .funcs
                            .get(g)
                            .and_then(|r| r.as_ref().ok())
                            .map(VerifiedFunc::as_func);
                        let expected = lookup_keep_func_and_interns(ctx.prev, cfg, g, p7_boundary)
                            .map(|(f, _)| f);
                        if actual.is_none()
                            || actual != expected
                            || !load_keep_callee_into_state(self, g, ctx.prev, cfg, p7_boundary)
                        {
                            ctx.bail("ro_drop_glue_r0_p6");
                            return;
                        }
                    }
                }
                if track_next_cg {
                    cg_dirty.extend(drop_inlined.iter().cloned());
                    cg_dirty.extend(mutated_dropped_glues.iter().cloned());
                }
                let own_drop_inlined: BTreeSet<JsName> = if mutated_dropped_glues.is_empty() {
                    drop_inlined
                } else {
                    drop_inlined
                        .into_iter()
                        .filter(|name| self.own_fn_set.contains(name))
                        .collect()
                };
                if !own_drop_inlined.is_empty() {
                    post_drop_inlined = true;
                    if let Some(cap) = capture.as_mut() {
                        if let Some(cands) = p6c_cands {
                            commit_candidates_to_boundary(
                                cap,
                                p6c_boundary,
                                self,
                                cands,
                                Some(&own_drop_inlined),
                            );
                        }
                        if round == 0 {
                            cap.r0_trigger_items
                                .extend(own_drop_inlined.iter().cloned());
                        } else {
                            cap.r1_modified_items
                                .extend(own_drop_inlined.iter().cloned());
                        }
                    }
                    self.dce_items.extend(own_drop_inlined);
                }
            }

            if run_dce {
                let _prof = crate::profile::scope("phase_o.mid.projection");
                // Advance any read-only `keep_set` callee mutated by Pass 6c (`drop_inline`) to
                // its exact post-6c / pre-7 state (`PreR{0,1}P7`) before Pass 7 `projection::run`
                // inspects callee forwarding contracts.
                if let Some(ctx) = inc_ctx.as_deref_mut() {
                    let to_load: Vec<&JsName> = ctx
                        .read_only_callees
                        .iter()
                        .filter(|callee| {
                            ctx.prev.boundary_snapshots[p6c_boundary.index()].contains_key(*callee)
                        })
                        .collect();
                    if !load_keep_callees_batch(self, &to_load, ctx.prev, cfg, p7_boundary) {
                        ctx.bail("ro_drop_glue_r0_p6");
                        return;
                    }
                    if track_next_cg {
                        for &callee in &to_load {
                            cg_dirty.insert(callee.clone());
                        }
                    }
                }
                let skip_final_dirty_projection = inc_ctx.is_some()
                    && round + 1 == max_rounds
                    && !self.own_fn_set.iter().any(|name| {
                        self.funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok())
                            .is_some_and(|vf| func_has_call_and_copy(vf.as_func()))
                    });
                if !skip_final_dirty_projection {
                    let p7_cands = capture.as_ref().map(|_| {
                        snapshot_matching_own_items(self, |_, vf| {
                            func_has_call_and_copy(vf.as_func())
                        })
                    });
                    let interns_map =
                        build_part_interns_map(&self.part_scope, table, &self.interns);
                    let projection = crate::opt::projection::run(&mut self.funcs, &interns_map);
                    if track_next_cg {
                        cg_dirty.extend(projection.items.iter().cloned());
                    }
                    if let (Some(cap), Some(cands)) = (capture.as_mut(), p7_cands) {
                        if !projection.items.is_empty() {
                            commit_candidates_to_boundary(
                                cap,
                                p7_boundary,
                                self,
                                cands,
                                Some(&projection.items),
                            );
                            if round == 1 {
                                for name in &projection.items {
                                    if self.own_fn_set.contains(name) {
                                        cap.r1_modified_items.insert(name.clone());
                                    }
                                }
                            }
                        }
                    }
                    for name in projection.items {
                        if self.own_fn_set.contains(&name) {
                            self.dce_items.insert(name);
                        }
                    }
                }
            }

            let work_triggered_next = round_inline_applied > 0
                || round_devirt_applied > 0
                || pruned_post_inline
                || post_drop_inlined;
            let keep_triggered_next = inc_ctx.as_ref().is_some_and(|ctx| {
                round == 0 && ctx.flags.has(IncInlineFlags::KEEP_R0_TRIGGERED_R1)
            });
            let eff_continue =
                round + 1 < max_rounds && (work_triggered_next || keep_triggered_next);

            if let Some(ctx) = inc_ctx.as_deref_mut() {
                if round == 0 && round + 1 < max_rounds {
                    let prev_ran_r1 = ctx.prev.inline_round_traces[1][0].is_some();
                    if eff_continue && !prev_ran_r1 {
                        ctx.bail("new_r1_not_in_prev");
                        return;
                    }
                    if !eff_continue
                        && prev_ran_r1
                        && ctx.flags.has(IncInlineFlags::KEEP_R1_MODIFIED)
                    {
                        ctx.bail("prev_r1_skipped");
                        return;
                    }
                }
            }

            if eff_continue {
                continue;
            }
            break;
        }
    }

    fn run_post_inline_passes(
        &mut self,
        cfg: &PhaseOConfig<'_>,
        run_dce: bool,
        keep_fmt_touched: bool,
        inc_prev_and_ro: Option<(&CachedPartitionPhaseO, &BTreeSet<JsName>)>,
        mut capture: Option<&mut InlineCapture>,
    ) -> bool {
        // 8. Partition-local `fmt_kernel` (under `native_string_enabled && !fat_str`; when
        //    whole-program `FatStrRegion` is active, `fmt_kernel` runs after `compute_fat_region` so
        //    only `!R` items are committed).
        if cfg.run_partition_fmt_kernel {
            {
                let _prof = crate::profile::scope("phase_o.post.fmt_kernel");
                let p8a_cands = capture.as_ref().map(|_| {
                    snapshot_matching_own_items(self, |name, vf| {
                        !cfg.skip_repr_bodies.contains(name)
                            && matches!(
                                cfg.table.get(name).and_then(|it| it.jir.semantic()),
                                Some(
                                    BodySemantic::Ordinary
                                        | BodySemantic::JsExport
                                        | BodySemantic::JsExportUnchecked
                                )
                            )
                            && func_has_any_call(vf.as_func())
                    })
                });
                self.fmt_touched =
                    crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites_with_interns(
                        cfg.table,
                        &mut self.funcs,
                        &self.own_fn_set,
                        cfg.skip_repr_bodies,
                        cfg.env.items,
                        &self.interns,
                    );
                if let (Some(cap), Some(cands)) = (capture.as_deref_mut(), p8a_cands) {
                    if !self.fmt_touched.is_empty() {
                        commit_candidates_to_boundary(
                            cap,
                            PhaseOBoundary::PrePostPass,
                            self,
                            cands,
                            Some(&self.fmt_touched),
                        );
                    }
                }
            }
            if (!self.fmt_touched.is_empty() || keep_fmt_touched)
                && run_dce
                && self.any_own_invoke()
            {
                let _prof = crate::profile::scope("phase_o.post.prune_invoke");
                // Ensure Pass 8b `prune_invoke` sees every read-only `keep_set` callee with exact
                // post-Pass-8a `nothrow` behavior: Pass 8b (`prune_invoke`) and Pass 9 (`tail_call`)
                // preserve whether a callee can throw, so `prev.funcs` matches post-Pass-8a for
                // `fmt_touched` callees while untouched callees load exact `PrePostPass`.
                if let Some((prev, ro)) = inc_prev_and_ro {
                    let mut pre_post_to_load: Vec<&JsName> = Vec::new();
                    for callee in ro {
                        if prev.fmt_touched.contains(callee) {
                            let Some(res) = prev.funcs.get(callee) else {
                                return false;
                            };
                            self.funcs.insert(
                                callee.clone(),
                                res.as_ref().map(|a| (**a).clone()).map_err(Clone::clone),
                            );
                            if let Some(&idx) = prev.item_interns.get(callee) {
                                if let Some(arc) = prev.interns_pool.get(idx as usize) {
                                    self.interns.insert(callee.clone(), Arc::clone(arc));
                                }
                            }
                        } else if !prev.modified_items.contains(callee)
                            && self.funcs.contains_key(callee)
                        {
                            continue;
                        } else {
                            pre_post_to_load.push(callee);
                        }
                    }
                    if !load_keep_callees_batch(
                        self,
                        &pre_post_to_load,
                        prev,
                        cfg,
                        PhaseOBoundary::PrePostPass,
                    ) {
                        return false;
                    }
                }
                let p8b_cands = capture
                    .as_ref()
                    .map(|_| snapshot_matching_own_items(self, |_, vf| vf.has_invoke()));
                let pruned = run_partition_prune_invoke(
                    cfg.table,
                    &self.part_scope,
                    &self.interns,
                    &mut self.funcs,
                    cfg.plan.track_panic_unwind(),
                    cfg.has_custom_allocator,
                    cfg.env.opts.roots(),
                );
                self.witnesses_recorded += pruned.witnesses_recorded;
                self.witnesses_failed += pruned.witnesses_failed;
                if let (Some(cap), Some(cands)) = (capture.as_deref_mut(), p8b_cands) {
                    if pruned.modified > 0 {
                        commit_candidates_to_boundary(
                            cap,
                            PhaseOBoundary::PrePostPass,
                            self,
                            cands,
                            None,
                        );
                    }
                }
            }
        }

        // 9. Partition-local recursive `Box<T>` drop-glue loopification and self-tail-call elimination.
        {
            let _prof = crate::profile::scope("phase_o.post.drop_tco");
            let p9a_cands = capture.as_ref().map(|_| {
                snapshot_matching_own_items(self, |name, _| is_drop_glue_item(name, cfg.table))
            });
            let mut empty_repr = BTreeMap::new();
            let drop_tco = crate::opt::tail_call::eliminate_recursive_drop_glue_with_overrides(
                cfg.table,
                &mut self.funcs,
                &mut empty_repr,
                &mut self.interns,
                Some(&self.own_fn_set),
                crate::opt::tail_call::DropGlueTcoOptions {
                    has_custom_allocator: cfg.has_custom_allocator,
                    allow_cross_universe: true,
                },
            );
            if let (Some(cap), Some(cands)) = (capture.as_deref_mut(), p9a_cands) {
                if !drop_tco.funcs_transformed.is_empty() {
                    commit_candidates_to_boundary(
                        cap,
                        PhaseOBoundary::PrePostPass,
                        self,
                        cands,
                        Some(&drop_tco.funcs_transformed),
                    );
                }
            }
        }

        {
            let _prof = crate::profile::scope("phase_o.post.self_tco");
            let p9b_cands = capture.as_ref().map(|_| {
                snapshot_matching_own_items(self, |name, vf| {
                    self.interns
                        .get(name)
                        .map(Arc::as_ref)
                        .or_else(|| cfg.table.get(name).and_then(|it| it.jir.interns()))
                        .is_some_and(|interns| func_has_self_call(name, vf.as_func(), interns))
                })
            });
            let self_tco = crate::opt::tail_call::run_self_tail_calls(
                cfg.table,
                &mut self.funcs,
                Some(&self.interns),
                Some(&self.own_fn_set),
            );
            if let (Some(cap), Some(cands)) = (capture, p9b_cands) {
                if !self_tco.is_empty() {
                    commit_candidates_to_boundary(
                        cap,
                        PhaseOBoundary::PrePostPass,
                        self,
                        cands,
                        Some(&self_tco),
                    );
                }
            }
        }
        true
    }
}

/// Estimated IR work weight for a single function (`sum(op_count + 1)` across all blocks,
/// counting each block's ops plus its terminator so even terminator-only functions have positive
/// weight).
pub(super) fn func_op_weight(func: &Func) -> usize {
    func.blocks
        .iter()
        .map(|b| b.op_count().saturating_add(1))
        .fold(0usize, usize::saturating_add)
}

/// Returns slot indices `0..weights.len()` sorted descending by estimated work weight with
/// deterministic ascending slot-index tie-breaking (Longest Processing Time first).
pub(super) fn lpt_order(weights: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| weights[b].cmp(&weights[a]).then_with(|| a.cmp(&b)));
    order
}

/// Runs independent per-partition tasks in one LPT-sorted `crate::par::map` wave (relying on
/// cooperative depth-ordered nested work-stealing so idle workers immediately assist heavy
/// partitions' inner parallel passes) and returns results in exact original `0..weights.len()`
/// slot order.
pub(super) fn run_partition_tasks<R: Send>(
    weights: &[usize],
    run_one: impl Fn(usize) -> R + Sync,
) -> Vec<R> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || crate::par::num_threads() <= 1 {
        return (0..n).map(run_one).collect();
    }

    let order = lpt_order(weights);
    let wave_results: Vec<(usize, R)> = crate::par::map(&order, |&pos| (pos, run_one(pos)));
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for (pos, res) in wave_results {
        slots[pos] = Some(res);
    }
    slots
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition slot populated"))
        .collect()
}

pub(super) fn run_miss_partitions_phase_o(
    partitions: &IndexVec<PartIdx, PartitionWork>,
    miss_indices: &[PartIdx],
    cfg: &PhaseOConfig<'_>,
) -> Vec<PartitionPhaseOOutput> {
    if miss_indices.is_empty() {
        return Vec::new();
    }
    let weights: Vec<usize> = miss_indices
        .iter()
        .map(|&part_idx| {
            let work = &partitions[part_idx];
            let mut weight = 0usize;
            let mut has_own_fn = false;
            for name in &work.offered_items {
                if cfg.skip_repr_bodies.contains(name) {
                    continue;
                }
                if let Some(Ok(func)) = cfg.built_funcs.get(name) {
                    weight = weight.saturating_add(func_op_weight(func));
                    has_own_fn = true;
                }
            }
            if has_own_fn {
                for imp in &work.slice.inline_imports {
                    if cfg.skip_repr_bodies.contains(imp) {
                        continue;
                    }
                    if let Some(Ok(func)) = cfg.built_funcs.get(imp) {
                        weight = weight.saturating_add(func_op_weight(func));
                    }
                }
            }
            weight
        })
        .collect();
    run_partition_tasks(&weights, |pos| {
        let part_idx = miss_indices[pos];
        run_one_partition_phase_o(part_idx, &partitions[part_idx], cfg)
    })
}

struct PhaseOKeyBundle {
    full_key: PhaseOKey,
    env_key: Hash128,
    any_type_id: bool,
}

fn scope_has_type_id(
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
    pre_o_mutated: &BTreeSet<JsName>,
) -> bool {
    work.offered_items
        .iter()
        .chain(work.slice.inline_imports.iter())
        .any(|name| {
            if cfg.skip_repr_bodies.contains(name) {
                return false;
            }
            if !pre_o_mutated.contains(name) {
                if let Some(thin) = cfg
                    .table
                    .get(name)
                    .and_then(|it| it.jir.summary())
                    .and_then(|s| s.thin())
                    .filter(|t| t.is_current_format())
                {
                    return thin.flags.contains(ThinFlags::HAS_TYPE_ID);
                }
            }
            let thin_has_tid = cfg
                .table
                .get(name)
                .and_then(|it| it.jir.summary())
                .and_then(|s| s.thin())
                .is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID));
            thin_has_tid
                || cfg
                    .built_funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .zip(cfg.table.get(name).and_then(|it| it.jir.interns()))
                    .is_some_and(|(func, interns)| partition::func_uses_type_id(func, interns))
        })
}

fn hash_tracked_type_ids(hasher: &mut Hasher128, set: &TrackedSet<TypeId>) {
    match set {
        TrackedSet::All => hasher.write(&[1]),
        TrackedSet::Exact(tys) => {
            hasher.write(&[0]);
            hasher.write(&(tys.len() as u64).to_le_bytes());
            for &ty in tys {
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
}

fn compute_phase_o_keys(
    _part_idx: PartIdx,
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
    cache_ctx: &PhaseOCacheCtx<'_>,
) -> PhaseOKeyBundle {
    let slice = &work.slice;
    let plan = cfg.plan;
    let env = cfg.env;
    let passes = PassConfig::from_opts(env.opts);
    let load_origins = partition::needs_origins(env.opts);
    let any_type_id = scope_has_type_id(work, cfg, cache_ctx.pre_o_mutated);

    // Hash ONLY environment inputs actually consulted by Phase O passes 1–9 (full_key separately
    // mixes `slice.narrow_key`, which covers SSA-build / Stage-1 heap & repr slices).
    let mut env_hasher = Hasher128::new();
    env_hasher.write(b"mires.daemon.phase_o.env.v3\0");
    env_hasher.write(&exe_fingerprint().to_bytes());
    env_hasher.write(&cache_ctx.opts_digest.to_bytes());
    env_hasher.write(&[env.devirt_policy.cache_tag()]);
    hash_str_lp(&mut env_hasher, &slice.partition.crate_name);
    env_hasher.write(&slice.partition.bucket.to_le_bytes());

    let inline_fat_str = if plan.str_prov.is_fat_decoupled() && env.opts.is_optimized() {
        false
    } else {
        env.fat_str
    };
    env_hasher.write(&[
        u8::from(inline_fat_str),
        u8::from(plan.track_panic_unwind()),
        u8::from(cfg.has_custom_allocator),
        u8::from(cfg.run_partition_fmt_kernel),
        u8::from(crate::opt::witness::enabled()),
        u8::from(load_origins),
        u8::from(any_type_id),
    ]);
    if any_type_id && env.opts.is_optimized() {
        let may_split_fstr_vtables = plan.fat_str()
            || plan.b1_plan.passes().is_some_and(
                crate::link::thin_lto::stage1::WholeProgramB1Passes::may_run_fat_region,
            )
            || plan.str_prov.is_fat_decoupled();
        env_hasher.write(&[1, u8::from(may_split_fstr_vtables)]);
        env_hasher.write(&(env.vtables.len() as u64).to_le_bytes());
        for ((ty, trait_def), vt_name) in env.vtables {
            env_hasher.write(&ty.0.to_le_bytes());
            match trait_def {
                Some(key) => {
                    env_hasher.write(&[1]);
                    env_hasher.write(&key.def.crate_id.to_le_bytes());
                    env_hasher.write(&key.def.local_hash.to_le_bytes());
                    env_hasher.write(&key.args_hash.to_le_bytes());
                }
                None => env_hasher.write(&[0]),
            }
            hash_str_lp(&mut env_hasher, vt_name);
        }
    } else {
        env_hasher.write(&[0]);
    }

    // Pass 2 (`prune_drops`) is the ONLY Phase-O pass consulting `env.heap`, and reads strictly
    // these 6 flags plus `(vec_internally_accessed, vec_from_raw_disqualified)` when
    // `native_vec_enabled()` is active.
    if passes.ssa_dce() {
        let prune_heap = if plan.heap_iso_override.is_some()
            && (env.heap.native_vec_enabled() || env.heap.has_typed_heap())
        {
            Cow::Owned(env.heap.without_typed_heap_or_native_vec())
        } else {
            Cow::Borrowed(env.heap)
        };
        env_hasher.write(&[
            1,
            u8::from(prune_heap.is_unregistered_typed_heap()),
            u8::from(prune_heap.raw_alloc_reachable()),
            u8::from(prune_heap.native_string_enabled()),
            u8::from(prune_heap.native_vec_enabled()),
            u8::from(prune_heap.has_vec_from_raw_disqualified()),
            u8::from(prune_heap.has_disqualified_vecs()),
        ]);
        if prune_heap.native_vec_enabled() {
            match prune_heap.ext() {
                Some(ext) => {
                    env_hasher.write(&[1]);
                    hash_tracked_type_ids(&mut env_hasher, &ext.vec_internally_accessed);
                    hash_tracked_type_ids(&mut env_hasher, &ext.vec_from_raw_disqualified);
                }
                None => env_hasher.write(&[0]),
            }
        }
    } else {
        env_hasher.write(&[0]);
    }

    if cfg.run_partition_fmt_kernel {
        env_hasher.write(&cache_ctx.fmt_write_cha_digest.to_bytes());
    }

    match &plan.enum_repr.sentinel_none {
        Some(s) => {
            env_hasher.write(&[1]);
            hash_str_lp(&mut env_hasher, s.as_str());
        }
        None => env_hasher.write(&[0]),
    }
    match &plan.enum_repr.err_box_ctor {
        Some(s) => {
            env_hasher.write(&[1]);
            hash_str_lp(&mut env_hasher, s.as_str());
        }
        None => env_hasher.write(&[0]),
    }

    // Pre-O `repr.bodies` exclusion slice for `P ∪ imp`.
    let mut skip_in_p: Vec<&JsName> = work
        .offered_items
        .iter()
        .chain(slice.inline_imports.iter())
        .filter(|name| cfg.skip_repr_bodies.contains(*name))
        .collect();
    skip_in_p.sort_unstable();
    skip_in_p.dedup();
    env_hasher.write(&(skip_in_p.len() as u64).to_le_bytes());
    for name in skip_in_p {
        hash_str_lp(&mut env_hasher, name.as_str());
    }

    // CHA targets + target method/drop-glue signatures read by `run_partition_devirt` and
    // `prune_drops` (`noop_dyn_drops`).
    if passes.devirt() || passes.ssa_dce() {
        env_hasher.write(&(slice.relevant_cha.len() as u64).to_le_bytes());
        for (trait_def, target) in &slice.relevant_cha {
            env_hasher.write(&trait_def.crate_id.to_le_bytes());
            env_hasher.write(&trait_def.local_hash.to_le_bytes());
            match target.vtables() {
                Some((vts, complete)) => {
                    env_hasher.write(&[1, u8::from(complete)]);
                    env_hasher.write(&(vts.len() as u64).to_le_bytes());
                    for vt_name in vts {
                        hash_str_lp(&mut env_hasher, vt_name.as_str());
                        if let Some(vt_item) = cfg.table.get(vt_name) {
                            hash_opt_hash(
                                &mut env_hasher,
                                vt_item.jir.summary().and_then(ItemSummary::semantic_hash),
                            );
                            if passes.devirt() {
                                // Enumerate vtable targets decode-invariantly via `vt_item.refs`
                                // (falling back to decoded `VtableBody` / `ThinVtableFact` only
                                // when `refs` is empty in synthetic unit tests) so COLD (`Decoded`)
                                // and WARM (`Encoded`) produce identical `env_key`s.
                                let mut target_names: BTreeSet<JsName> = vt_item
                                    .refs
                                    .iter()
                                    .filter(|r| {
                                        cfg.table.get(*r).is_none_or(|it| it.kind == ItemKind::Fn)
                                    })
                                    .cloned()
                                    .collect();
                                if target_names.is_empty() {
                                    if let (Some(vt_body), Some(vt_interns)) = (
                                        vt_item.jir.body().and_then(Body::as_vtable),
                                        vt_item.jir.interns(),
                                    ) {
                                        for m in &vt_body.methods {
                                            if let mires_object::jir::semantic::VtableMethod::Method(
                                                t,
                                            ) = m
                                            {
                                                if let Some(sym) = vt_interns.str(t.link_name) {
                                                    target_names.insert(JsName::new(sym.to_owned()));
                                                }
                                            }
                                        }
                                        if let Some(dr) = vt_body.drop_in_place {
                                            if let Some(sym) = vt_interns.str(dr.link_name) {
                                                target_names.insert(JsName::new(sym.to_owned()));
                                            }
                                        }
                                    } else if let Some(tv) = vt_item
                                        .jir
                                        .summary()
                                        .and_then(ItemSummary::thin)
                                        .and_then(|t| t.as_vtable())
                                    {
                                        for m in tv.methods.iter().flatten() {
                                            target_names.insert(m.clone());
                                        }
                                    }
                                }
                                env_hasher.write(&(target_names.len() as u64).to_le_bytes());
                                for tname in target_names {
                                    hash_str_lp(&mut env_hasher, tname.as_str());
                                    match cfg.built_funcs.get(&tname) {
                                        Some(Ok(vf)) => {
                                            env_hasher.write(&[1]);
                                            hash_opt_abi_signature(
                                                &mut env_hasher,
                                                Some(vf.sig.abi),
                                            );
                                            env_hasher.write(
                                                &(vf.sig.arguments.len() as u64).to_le_bytes(),
                                            );
                                            for &arg_ty in &vf.sig.arguments {
                                                env_hasher.write(&arg_ty.0.to_le_bytes());
                                            }
                                            env_hasher.write(&vf.sig.result.0.to_le_bytes());
                                            env_hasher
                                                .write(&vf.item.definition.crate_id.to_le_bytes());
                                            env_hasher.write(
                                                &vf.item.definition.local_hash.to_le_bytes(),
                                            );
                                            env_hasher.write(&vf.item.instantiation.to_le_bytes());
                                        }
                                        Some(Err(d)) => {
                                            env_hasher.write(&[2]);
                                            hash_str_lp(&mut env_hasher, d.code());
                                        }
                                        None => env_hasher.write(&[0]),
                                    }
                                }
                            }
                        } else {
                            env_hasher.write(&[0]);
                        }
                    }
                }
                None => env_hasher.write(&[0]),
            }
        }
    }

    let env_key = env_hasher.finish();

    let mut full_hasher = Hasher128::new();
    full_hasher.write(b"mires.daemon.phase_o.v1\0");
    full_hasher.write(&slice.narrow_key.raw().to_bytes());
    full_hasher.write(&env_key.to_bytes());

    // Hash pre-O `built_funcs` mutations (e.g., `repr.ssa_bodies`, `random_state_dce`,
    // `unused_custom_panic_hook` folding) and Ok/Err presence for every item in `P ∪ imp`.
    let mut dummy_tys = BTreeSet::new();
    for name in work.offered_items.iter().chain(slice.inline_imports.iter()) {
        match cfg.built_funcs.get(name) {
            Some(Ok(vf)) => {
                if cache_ctx.pre_o_mutated.contains(name) {
                    full_hasher.write(&[2]);
                    hash_str_lp(&mut full_hasher, name.as_str());
                    if let Some(interns) = cfg.table.get(name).and_then(|it| it.jir.interns()) {
                        hash_func_canonical(
                            &mut full_hasher,
                            vf.as_func(),
                            interns,
                            load_origins,
                            &mut dummy_tys,
                        );
                    } else {
                        full_hasher.write(&[0]);
                    }
                } else {
                    full_hasher.write(&[1]);
                }
            }
            Some(Err(d)) => {
                full_hasher.write(&[3]);
                hash_str_lp(&mut full_hasher, d.code());
            }
            None => full_hasher.write(&[0]),
        }
    }

    PhaseOKeyBundle {
        full_key: PhaseOKey::from_hash(full_hasher.finish()),
        env_key,
        any_type_id,
    }
}

fn compute_phase_o_item_fn_key_with_enum_hash(
    name: &JsName,
    item: &LinkItem,
    cfg: &PhaseOConfig<'_>,
    pre_o_mutated: &BTreeSet<JsName>,
    enum_hash: Hash128,
    include_refs: bool,
) -> Option<Hash128> {
    let summary = item.jir.summary()?;
    let semantic_hash = summary.semantic_hash()?;
    let thin = summary.thin().filter(|t| t.has_canonical_hashes())?;
    let load_origins = partition::needs_origins(cfg.env.opts);

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.phase_o.item.v2\0");
    hash_str_lp(&mut hasher, name.as_str());
    hash_item_kind(&mut hasher, item.kind);
    hash_linkage(&mut hasher, &item.linkage);
    hash_semantic_key(&mut hasher, &summary.key);
    hasher.write(&summary.class().0.to_le_bytes());
    hash_str_lp(&mut hasher, &item.crate_name);
    hash_str_lp(&mut hasher, &item.debug_path);
    if include_refs {
        hasher.write(&[1]);
        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for r in &item.refs {
            hash_str_lp(&mut hasher, r.as_str());
        }
    } else {
        hasher.write(&[0]);
    }
    hasher.write(&[u8::from(item.zombies.is_empty())]);
    hasher.write(&semantic_hash.to_bytes());
    hasher.write(&thin.types_hash.to_bytes());
    hasher.write(&enum_hash.to_bytes());
    if load_origins {
        hasher.write(&[1]);
        hasher.write(&thin.origin_full_hash.to_bytes());
    } else if thin.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS) {
        hasher.write(&[2]);
        hasher.write(&thin.origin_full_hash.to_bytes());
    } else {
        hasher.write(&[0]);
    }
    if pre_o_mutated.contains(name) {
        if let (Some(Ok(vf)), Some(interns)) = (cfg.built_funcs.get(name), item.jir.interns()) {
            hasher.write(&[1]);
            let mut dummy_tys = BTreeSet::new();
            hash_func_canonical(
                &mut hasher,
                vf.as_func(),
                interns,
                load_origins,
                &mut dummy_tys,
            );
        } else {
            return None;
        }
    } else {
        hasher.write(&[0]);
    }
    Some(hasher.finish())
}

fn compute_phase_o_item_fn_key(
    name: &JsName,
    item: &LinkItem,
    cfg: &PhaseOConfig<'_>,
    pre_o_mutated: &BTreeSet<JsName>,
    enum_cache: &mut ObjectEnumReprHashCache<'_>,
    include_refs: bool,
) -> Option<Hash128> {
    let object = partition::backing_object(&item.jir)?;
    let enum_hash = enum_cache.hash_for_object(object)?;
    compute_phase_o_item_fn_key_with_enum_hash(
        name,
        item,
        cfg,
        pre_o_mutated,
        enum_hash,
        include_refs,
    )
}

fn compute_phase_o_ext_dep_key(
    dep: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.phase_o.ext_dep.v3\0");
    hash_str_lp(&mut hasher, dep.name.as_str());
    hash_item_kind(&mut hasher, dep.kind);
    hash_linkage(&mut hasher, &dep.linkage);
    hash_str_lp(&mut hasher, &dep.crate_name);
    hash_str_lp(&mut hasher, &dep.debug_path);
    hasher.write(&[u8::from(dep.zombies.is_empty())]);
    if let Some(summary) = dep.jir.summary() {
        hasher.write(&[1]);
        hash_semantic_key(&mut hasher, &summary.key);
        hash_opt_abi_signature(&mut hasher, summary.abi());
        hasher.write(&summary.class().0.to_le_bytes());
        let sem_hash = summary.semantic_hash();
        hash_opt_hash(&mut hasher, sem_hash);
        if let Some(thin) = summary.thin().filter(|t| t.has_canonical_hashes()) {
            hasher.write(&[1]);
            hasher.write(&thin.types_hash.to_bytes());
        } else {
            hasher.write(&[0]);
        }
        // `summary.semantic_hash()` already hashes `BodySemantic` (including `StandardOperation`
        // and `DropGlue`). When `sem_hash` is present, avoid consulting decode-dependent
        // `dep.jir.semantic()` or `items[id].standard` so COLD (`Decoded`) and WARM (`Encoded`
        // sibling partitions) produce identical keys.
        if sem_hash.is_some() {
            hasher.write(&[1]);
            if let Some(dg_ty) = summary.thin().and_then(|t| t.drop_glue_ty()) {
                hasher.write(&[1]);
                hasher.write(&dg_ty.0.to_le_bytes());
            } else {
                hasher.write(&[0]);
            }
        } else {
            hasher.write(&[0]);
            hash_body_semantic(&mut hasher, dep.jir.semantic());
            if let Some(id) = summary.key.item {
                match items.get(&id).and_then(|e| e.standard) {
                    Some(std_op) => {
                        hasher.write(&[1]);
                        hash_standard_op(&mut hasher, std_op);
                    }
                    None => hasher.write(&[0]),
                }
            }
        }
    } else {
        hasher.write(&[0]);
        hash_body_semantic(&mut hasher, dep.jir.semantic());
    }
    let dep_has_sem_hash = dep
        .jir
        .summary()
        .and_then(ItemSummary::semantic_hash)
        .is_some();
    if (dep.kind == ItemKind::Vtable || dep.kind == ItemKind::Static) && !dep_has_sem_hash {
        hasher.write(&(dep.refs.len() as u64).to_le_bytes());
        for r in &dep.refs {
            hash_str_lp(&mut hasher, r.as_str());
        }
    }
    hasher.finish()
}

/// Exact predicate matching `opt::drop_inline::is_dropping_elem_global_vec_ty`: `true` iff `ty`
/// is `Vec<T, Global>` where element `T` genuinely needs drop.
fn is_dropping_elem_global_vec_ty(types: &TypeTable, ty: TypeId) -> bool {
    let check = |t: TypeId| {
        let Some(desc) = types.get(t) else {
            return false;
        };
        if desc.candidate() != RepresentationCandidate::Vec
            || desc.allocator() != AllocatorIdentity::Global
        {
            return false;
        }
        let TypeKind::Adt { args, .. } = &desc.kind else {
            return false;
        };
        args.first()
            .and_then(|&elem_ty| types.get(elem_ty))
            .is_some_and(|ed| ed.layout.needs_drop())
    };
    check(ty) || check(types.peeled(ty))
}

fn drop_glue_pointee_ty<'a>(
    name: &JsName,
    table: &'a BTreeMap<JsName, LinkItem>,
    built_funcs: &PreAbiFuncMap,
) -> Option<(&'a Interns, TypeId)> {
    let item = table.get(name)?;
    let interns = item.jir.interns()?;
    if let Some(Ok(vf)) = built_funcs.get(name) {
        if let Some(&p0_ty) = vf.sig.arguments.first() {
            if let Some(pt) = interns.types.pointee(p0_ty) {
                return Some((interns, pt));
            }
        }
    }
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        return Some((interns, ty));
    }
    None
}

/// Collects genuine `Vec<NeedsDrop, Global>` drop glues directly dropped by `root_glue`, following
/// up to 4 hops of 1-block pure wrapper drop glues (matching `opt::drop_inline` Tier-A wrapper
/// collapse + Tier-B `sole_vec_drop` policy) while ignoring unrelated `String`/`Option`/struct
/// drop glues.
fn collect_vec_drop_targets(
    root_glue: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &PreAbiFuncMap,
    out: &mut BTreeSet<JsName>,
) {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root_glue.clone());
    queue.push_back((root_glue.clone(), 0u8));
    while let Some((cur, depth)) = queue.pop_front() {
        if let Some((interns, pt)) = drop_glue_pointee_ty(&cur, table, built_funcs) {
            if is_dropping_elem_global_vec_ty(&interns.types, pt) {
                out.insert(cur);
                continue;
            }
        }
        if depth >= 4 {
            continue;
        }
        let (Some(Ok(vf)), Some(interns)) = (
            built_funcs.get(&cur),
            table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let func = vf.as_func();
        if func.blocks.len() != 1 || !func.cells.is_empty() {
            continue;
        }
        for op in func.blocks[RBlockId(0)].all_ops() {
            if let OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } = &op.kind
            {
                if let Some(sym) = interns.str(target.link_name) {
                    if is_drop_glue_sym(sym, table) {
                        let next = JsName::new(sym.to_owned());
                        if visited.insert(next.clone()) {
                            queue.push_back((next, depth + 1));
                        }
                    }
                }
            }
        }
    }
}

/// Scans `func` once for direct `OpKind::Drop { Direct(g) }` sites targeting a `Vec<NeedsDrop,
/// Global>` drop glue `g != caller_name`, caching per-glue classification in `vec_glue_cache`.
fn scan_direct_live_vec_drops(
    caller_name: &JsName,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &PreAbiFuncMap,
    vec_glue_cache: &mut LookupMap<JsName, bool>,
) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } = &op.kind
            {
                if let Some(sym) = interns.str(target.link_name) {
                    if sym != caller_name.as_str() && is_drop_glue_sym(sym, table) {
                        let target_js = JsName::new(sym.to_owned());
                        let is_vec = if let Some(&cached) = vec_glue_cache.get(&target_js) {
                            cached
                        } else {
                            let val = drop_glue_pointee_ty(&target_js, table, built_funcs)
                                .is_some_and(|(ins, pt)| {
                                    is_dropping_elem_global_vec_ty(&ins.types, pt)
                                });
                            vec_glue_cache.insert(target_js.clone(), val);
                            val
                        };
                        if is_vec {
                            out.insert(target_js);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Seeds `live_vec_drops` right before Pass 4b (`drop_inline`) under `ReleaseSpeed`.
fn seed_live_vec_drops_capture(
    state: &PartitionPhaseOState,
    cfg: &PhaseOConfig<'_>,
    out: &mut BTreeMap<JsName, BTreeSet<JsName>>,
) {
    out.clear();
    let mut vec_glue_cache: LookupMap<JsName, bool> = LookupMap::default();
    for name in &state.own_fn_set {
        let Some(Ok(vf)) = state.funcs.get(name) else {
            continue;
        };
        let Some(interns) = state
            .interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| cfg.table.get(name).and_then(|it| it.jir.interns()))
        else {
            continue;
        };
        let drops = scan_direct_live_vec_drops(
            name,
            vf.as_func(),
            interns,
            cfg.table,
            cfg.built_funcs,
            &mut vec_glue_cache,
        );
        if !drops.is_empty() {
            out.insert(name.clone(), drops);
        }
    }
}

/// Intersects `live_vec_drops` with fresh direct `Vec<NeedsDrop, Global>` drop targets at a
/// subsequent `drop_inline` boundary (Pass 4b exit, Pass 6c entry/exit) so only drops guaranteed
/// live across EVERY `drop_inline` invocation survive.
fn intersect_live_vec_drops_capture(
    state: &PartitionPhaseOState,
    cfg: &PhaseOConfig<'_>,
    live_vec_drops: &mut BTreeMap<JsName, BTreeSet<JsName>>,
    subset: Option<&BTreeSet<JsName>>,
) {
    if live_vec_drops.is_empty() {
        return;
    }
    let mut vec_glue_cache: LookupMap<JsName, bool> = LookupMap::default();
    let mut to_remove: Vec<JsName> = Vec::new();
    for (name, prev_set) in live_vec_drops.iter_mut() {
        if subset.is_some_and(|s| !s.contains(name)) {
            continue;
        }
        let Some(Ok(vf)) = state.funcs.get(name) else {
            to_remove.push(name.clone());
            continue;
        };
        let Some(interns) = state
            .interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| cfg.table.get(name).and_then(|it| it.jir.interns()))
        else {
            to_remove.push(name.clone());
            continue;
        };
        let cur_set = scan_direct_live_vec_drops(
            name,
            vf.as_func(),
            interns,
            cfg.table,
            cfg.built_funcs,
            &mut vec_glue_cache,
        );
        prev_set.retain(|g| cur_set.contains(g));
        if prev_set.is_empty() {
            to_remove.push(name.clone());
        }
    }
    for name in to_remove {
        live_vec_drops.remove(&name);
    }
}

/// Returns `true` iff `item` would take the `is_replaced_drop_body` branch inside
/// `opt::drop_inline::collect_sole_caller_vec_drop_callees` when absent from `funcs`.
fn is_replaced_drop_body_item(item: &LinkItem) -> bool {
    use mires_object::jir::semantic::StandardOperation;
    item.kind == ItemKind::Fn
        && matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::Standard(
                    StandardOperation::RcDrop
                        | StandardOperation::VecDrop
                        | StandardOperation::BoxDrop
                ) | BodySemantic::DropGlue { .. }
            )
        )
}

/// Scans `func` once for (1) direct call / drop-glue callees and (2) genuine `Vec<NeedsDrop,
/// Global>` drop glues (for `drop_inline` `sole_vec_drop` caller->caller coupling).
fn scan_pre_o_func_edges(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    built_funcs: &PreAbiFuncMap,
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let mut callees = BTreeSet::new();
    let mut vec_drops = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(sym) = interns.str(*link_name) {
                        let name = JsName::new(sym.to_owned());
                        if is_drop_glue_sym(sym, table) {
                            collect_vec_drop_targets(&name, table, built_funcs, &mut vec_drops);
                        }
                        callees.insert(name);
                    }
                }
                OpKind::Const(tree) => {
                    crate::analysis::std_index::visit_const_fn_names(tree, interns, &mut |sym| {
                        if is_drop_glue_sym(sym, table) {
                            let name = JsName::new(sym.to_owned());
                            collect_vec_drop_targets(&name, table, built_funcs, &mut vec_drops);
                        }
                    });
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(sym) = interns.str(target.link_name) {
                        let name = JsName::new(sym.to_owned());
                        callees.insert(name.clone());
                        if is_drop_glue_sym(sym, table) {
                            collect_vec_drop_targets(&name, table, built_funcs, &mut vec_drops);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (callees, vec_drops)
}

fn output_from_cached_phase_o(
    part_idx: PartIdx,
    cached: &CachedPartitionPhaseO,
) -> PartitionPhaseOOutput {
    let mut interns = BTreeMap::new();
    let mut cached_intern_items = BTreeSet::new();
    for (name, &pool_idx) in &cached.item_interns {
        if let Some(arc) = cached.interns_pool.get(pool_idx as usize) {
            interns.insert(name.clone(), Arc::clone(arc));
            cached_intern_items.insert(name.clone());
        }
    }
    let par_ok = crate::par::num_threads() > 1;
    let funcs: PreAbiFuncMap = if par_ok && cached.funcs.len() >= 64 {
        type CachedFuncEntry<'a> = (&'a JsName, &'a Result<Arc<VerifiedFunc<PreAbi>>, Decline>);
        let entries: Vec<CachedFuncEntry<'_>> = cached.funcs.iter().collect();
        crate::par::map(&entries, |&(k, v)| {
            (
                k.clone(),
                v.as_ref().map(|a| (**a).clone()).map_err(Clone::clone),
            )
        })
        .into_iter()
        .collect()
    } else {
        cached
            .funcs
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_ref().map(|a| (**a).clone()).map_err(Clone::clone),
                )
            })
            .collect()
    };
    let origins: BTreeMap<JsName, OriginTable> = if par_ok && cached.origins.len() >= 64 {
        let entries: Vec<(&JsName, &Arc<OriginTable>)> = cached.origins.iter().collect();
        crate::par::map(&entries, |&(k, v)| (k.clone(), (**v).clone()))
            .into_iter()
            .collect()
    } else {
        cached
            .origins
            .iter()
            .map(|(k, v)| (k.clone(), (**v).clone()))
            .collect()
    };
    PartitionPhaseOOutput {
        part_idx,
        funcs,
        interns,
        cached_intern_items,
        origins,
        summaries: cached.summaries.clone(),
        inline_stats: cached.inline_stats.clone(),
        devirt_stats: cached.devirt_stats.clone(),
        dce_items: cached.dce_items.clone(),
        fmt_touched: cached.fmt_touched.clone(),
        witnesses_recorded: cached.witnesses_recorded,
        witnesses_failed: cached.witnesses_failed,
    }
}

struct InternsPoolBuilder {
    pool: Vec<Arc<Interns>>,
    by_obj: BTreeMap<(Option<Hash128>, Option<Hash128>), u32>,
    // Keep all pool `Arc`s alive for the entire lifetime of this builder so `Arc::as_ptr`
    // keys inside this local scope cannot suffer ABA reuse.
    by_ptr: LookupMap<usize, u32>,
}

impl InternsPoolBuilder {
    fn new() -> Self {
        Self {
            pool: Vec::new(),
            by_obj: BTreeMap::new(),
            by_ptr: LookupMap::default(),
        }
    }

    fn intern_arc(&mut self, arc: Arc<Interns>) -> u32 {
        let ptr = Arc::as_ptr(&arc) as usize;
        if let Some(&idx) = self.by_ptr.get(&ptr) {
            return idx;
        }
        let idx = self.pool.len() as u32;
        self.pool.push(arc);
        self.by_ptr.insert(ptr, idx);
        idx
    }

    fn intern_arc_ref(&mut self, arc: &Arc<Interns>) -> u32 {
        let ptr = Arc::as_ptr(arc) as usize;
        if let Some(&idx) = self.by_ptr.get(&ptr) {
            return idx;
        }
        let idx = self.pool.len() as u32;
        self.pool.push(Arc::clone(arc));
        self.by_ptr.insert(ptr, idx);
        idx
    }

    fn intern_item(
        &mut self,
        name: &JsName,
        table: &BTreeMap<JsName, LinkItem>,
        override_arc: Option<&Arc<Interns>>,
    ) -> Option<u32> {
        if let Some(arc) = override_arc {
            return Some(self.intern_arc_ref(arc));
        }
        let item = table.get(name)?;
        let existing_arc = match &item.jir {
            LinkJir::SummaryOnly {
                linked_interns: Some(arc),
                ..
            }
            | LinkJir::Encoded {
                linked_interns: Some(arc),
                ..
            }
            | LinkJir::Decoded {
                linked_interns: Some(arc),
                ..
            }
            | LinkJir::EvictedFn {
                linked_interns: Some(arc),
                ..
            } => Some(arc),
            _ => None,
        };
        if let Some(arc) = existing_arc {
            return Some(self.intern_arc_ref(arc));
        }
        let obj = partition::backing_object(&item.jir)?;
        let key = (
            object_section_checksum(obj, SectionId::Interns),
            object_section_checksum(obj, SectionId::Summaries),
        );
        if let Some(&idx) = self.by_obj.get(&key) {
            return Some(idx);
        }
        let ins = obj.interns().ok()?;
        let idx = self.intern_arc(Arc::new(ins.clone()));
        self.by_obj.insert(key, idx);
        Some(idx)
    }

    fn into_pool(self) -> Vec<Arc<Interns>> {
        self.pool
    }
}

struct PrecomputedPhaseOKeys {
    item_fn_keys: BTreeMap<JsName, Hash128>,
    import_fn_keys: BTreeMap<JsName, Hash128>,
    import_jir_deps: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    ext_dep_keys: BTreeMap<JsName, Hash128>,
}

fn pack_raw_snapshots(
    raw: BTreeMap<JsName, RawPhaseOSnapshot>,
    table: &BTreeMap<JsName, LinkItem>,
    pool_builder: &mut InternsPoolBuilder,
    load_origins: bool,
) -> Option<BTreeMap<JsName, CachedPhaseOSnapshot>> {
    let mut out = BTreeMap::new();
    for (name, snap) in raw {
        let interns_idx = pool_builder.intern_item(&name, table, snap.interns.as_ref())?;
        let origins = snap
            .origins
            .or_else(|| {
                load_origins
                    .then(|| table.get(&name).and_then(|it| it.jir.origins()).cloned())
                    .flatten()
            })
            .map(Arc::new);
        out.insert(
            name,
            CachedPhaseOSnapshot {
                func: Arc::new(snap.func),
                interns_idx,
                origins,
                summary: snap.summary,
            },
        );
    }
    Some(out)
}

fn populate_cached_phase_o_origins(
    work: &PartitionWork,
    table: &BTreeMap<JsName, LinkItem>,
    out_origins: &BTreeMap<JsName, OriginTable>,
    load_origins: bool,
    reuse_prev: Option<(&CachedPartitionPhaseO, &LookupSet<&str>)>,
) -> Option<BTreeMap<JsName, Arc<OriginTable>>> {
    let mut origins: BTreeMap<JsName, Arc<OriginTable>> = BTreeMap::new();
    if let Some((prev, keep)) = reuse_prev {
        for (name, arc) in &prev.origins {
            if keep.contains(name.as_str()) {
                origins.insert(name.clone(), Arc::clone(arc));
            }
        }
    }
    for (name, orig) in out_origins {
        if reuse_prev.is_some_and(|(_, keep)| keep.contains(name.as_str())) {
            continue;
        }
        origins.insert(name.clone(), Arc::new(orig.clone()));
    }
    if load_origins {
        for name in &work.offered_items {
            if reuse_prev.is_some_and(|(_, keep)| keep.contains(name.as_str()))
                || origins.contains_key(name)
            {
                continue;
            }
            if let Some(orig) = table.get(name).and_then(|it| it.jir.origins()) {
                origins.insert(name.clone(), Arc::new(orig.clone()));
            }
        }
    } else {
        // Persist a CGU-matched `OriginTable` for every `MAY_READ_ORIGIN_SPANS` item so cached
        // `interns_pool` hits never lazily decode `Origins` from a newer rebuilt CGU's `Object`.
        for name in &work.offered_items {
            if reuse_prev.is_some_and(|(_, keep)| keep.contains(name.as_str()))
                || origins.contains_key(name)
            {
                continue;
            }
            let Some(item) = table.get(name) else {
                continue;
            };
            let Some(summary) = item.jir.summary() else {
                continue;
            };
            let Some(thin) = summary.thin() else {
                continue;
            };
            if !thin.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS) {
                continue;
            }
            if let Some(orig) = item.jir.origins() {
                origins.insert(name.clone(), Arc::new(orig.clone()));
            } else if summary.origin_blob().is_some() {
                let obj = item.jir.object()?;
                let orig = obj.origins(summary).ok()??;
                origins.insert(name.clone(), Arc::new(orig));
            }
        }
    }
    Some(origins)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper assembling full dirty-closure Phase-O cache snapshot"
)]
fn build_cached_phase_o_entry(
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
    pre_o_mutated: &BTreeSet<JsName>,
    keys: &PhaseOKeyBundle,
    out: &PartitionPhaseOOutput,
    own_fn_set: &BTreeSet<JsName>,
    capture: InlineCapture,
    speed_profile: bool,
    had_declined_or_repr_body: bool,
    reuse_from_prev: Option<(
        &CachedPartitionPhaseO,
        &BTreeSet<JsName>,
        PrecomputedPhaseOKeys,
    )>,
) -> Option<CachedPartitionPhaseO> {
    if out.witnesses_failed > 0 {
        return None;
    }
    let slice = &work.slice;
    let load_origins = partition::needs_origins(cfg.env.opts);
    let mut enum_cache = ObjectEnumReprHashCache::new(&cfg.plan.enum_repr);

    let (item_fn_keys, import_fn_keys, import_jir_deps, ext_dep_keys, prev_ref, keep_ref) =
        match reuse_from_prev {
            Some((prev, keep, pre)) => (
                pre.item_fn_keys,
                pre.import_fn_keys,
                pre.import_jir_deps,
                pre.ext_dep_keys,
                Some(prev),
                Some(keep),
            ),
            None => {
                let mut item_fn_keys = BTreeMap::new();
                let mut ext_dep_keys = BTreeMap::new();
                for name in own_fn_set {
                    let item = cfg.table.get(name)?;
                    let fn_key = compute_phase_o_item_fn_key(
                        name,
                        item,
                        cfg,
                        pre_o_mutated,
                        &mut enum_cache,
                        true,
                    )?;
                    item_fn_keys.insert(name.clone(), fn_key);
                    for r in &item.refs {
                        if !own_fn_set.contains(r) && !ext_dep_keys.contains_key(r) {
                            ext_dep_keys.insert(
                                r.clone(),
                                cfg.table.get(r).map_or(ZERO_HASH, |dep| {
                                    compute_phase_o_ext_dep_key(dep, cfg.env.items)
                                }),
                            );
                        }
                    }
                }
                let mut import_fn_keys = BTreeMap::new();
                let mut import_jir_deps: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
                for imp in &slice.inline_imports {
                    if let Some(item) = cfg.table.get(imp) {
                        let fn_key = compute_phase_o_item_fn_key(
                            imp,
                            item,
                            cfg,
                            pre_o_mutated,
                            &mut enum_cache,
                            false,
                        )?;
                        import_fn_keys.insert(imp.clone(), fn_key);
                        let deps: Arc<BTreeSet<JsName>> = if let (Some(Ok(vf)), Some(interns)) =
                            (cfg.built_funcs.get(imp), item.jir.interns())
                        {
                            Arc::new(scan_import_jir_deps(vf.as_func(), interns, cfg.env.vtables))
                        } else {
                            Arc::new(item.refs.clone())
                        };
                        for r in deps.iter() {
                            if !own_fn_set.contains(r) && !ext_dep_keys.contains_key(r) {
                                ext_dep_keys.insert(
                                    r.clone(),
                                    cfg.table.get(r).map_or(ZERO_HASH, |dep| {
                                        compute_phase_o_ext_dep_key(dep, cfg.env.items)
                                    }),
                                );
                            }
                        }
                        import_jir_deps.insert(imp.clone(), deps);
                    }
                }
                (
                    item_fn_keys,
                    import_fn_keys,
                    import_jir_deps,
                    ext_dep_keys,
                    None,
                    None,
                )
            }
        };

    let keep_lookup: Option<LookupSet<&str>> = keep_ref.map(|keep| {
        let mut set = LookupSet::with_capacity(keep.len());
        for k in keep {
            set.insert(k.as_str());
        }
        set
    });

    let mut item_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut item_vec_drop_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut modified_items = BTreeSet::new();

    for name in own_fn_set {
        let reused_keep = prev_ref
            .zip(keep_lookup.as_ref())
            .filter(|(_, keep)| keep.contains(name.as_str()))
            .map(|(prev, _)| prev);
        if let Some(prev) = reused_keep {
            if let Some(callees) = prev.item_pre_o_callees.get(name) {
                item_pre_o_callees.insert(name.clone(), Arc::clone(callees));
            }
            if let Some(vd) = prev.item_vec_drop_callees.get(name) {
                item_vec_drop_callees.insert(name.clone(), Arc::clone(vd));
            }
            if prev.modified_items.contains(name) {
                modified_items.insert(name.clone());
            }
        } else {
            let item = cfg.table.get(name)?;
            if let (Some(Ok(vf)), Some(interns)) = (cfg.built_funcs.get(name), item.jir.interns()) {
                let (callees, vec_drops) =
                    scan_pre_o_func_edges(vf.as_func(), interns, cfg.table, cfg.built_funcs);
                if !callees.is_empty() {
                    item_pre_o_callees.insert(name.clone(), Arc::new(callees));
                }
                if !vec_drops.is_empty() {
                    item_vec_drop_callees.insert(name.clone(), Arc::new(vec_drops));
                }
            }
            let mutated = out.funcs.get(name) != cfg.built_funcs.get(name)
                || out.interns.contains_key(name)
                || out.origins.contains_key(name)
                || out.summaries.contains_key(name);
            if mutated {
                modified_items.insert(name.clone());
            }
        }
    }

    let mut pool_builder = InternsPoolBuilder::new();
    let prev_pool_remap: Option<Vec<u32>> = prev_ref.map(|prev| {
        prev.interns_pool
            .iter()
            .map(|arc| pool_builder.intern_arc_ref(arc))
            .collect()
    });
    let mut item_interns: BTreeMap<JsName, u32> = BTreeMap::new();
    for name in &work.offered_items {
        if cfg.skip_repr_bodies.contains(name) {
            continue;
        }
        if let (Some(prev), Some(keep), Some(remap)) =
            (prev_ref, keep_lookup.as_ref(), prev_pool_remap.as_ref())
        {
            if keep.contains(name.as_str()) {
                if let Some(&old_idx) = prev.item_interns.get(name) {
                    if let Some(&new_idx) = remap.get(old_idx as usize) {
                        item_interns.insert(name.clone(), new_idx);
                        continue;
                    }
                }
            }
        }
        if let Some(idx) = pool_builder.intern_item(name, cfg.table, out.interns.get(name)) {
            item_interns.insert(name.clone(), idx);
        }
    }

    let mut boundary_snapshots: [BTreeMap<JsName, CachedPhaseOSnapshot>; PhaseOBoundary::COUNT] =
        std::array::from_fn(|_| BTreeMap::new());
    for (b, raw_map) in capture.boundary_raw.into_iter().enumerate() {
        boundary_snapshots[b] =
            pack_raw_snapshots(raw_map, cfg.table, &mut pool_builder, load_origins)?;
    }

    // Carry over cached intermediate boundary snapshots for `keep_set` items directly from `prev`,
    // remapping their dense `interns_idx` in O(1) via `prev_pool_remap`.
    if let (Some(prev), Some(keep), Some(remap)) =
        (prev_ref, keep_lookup.as_ref(), prev_pool_remap.as_ref())
    {
        for (b, prev_map) in prev.boundary_snapshots.iter().enumerate() {
            for (name, snap) in prev_map {
                if keep.contains(name.as_str()) {
                    let &idx = remap.get(snap.interns_idx as usize)?;
                    boundary_snapshots[b].insert(
                        name.clone(),
                        CachedPhaseOSnapshot {
                            func: Arc::clone(&snap.func),
                            interns_idx: idx,
                            origins: snap.origins.as_ref().map(Arc::clone),
                            summary: snap.summary.clone(),
                        },
                    );
                }
            }
        }
    }
    let interns_pool = pool_builder.into_pool();
    let origins = populate_cached_phase_o_origins(
        work,
        cfg.table,
        &out.origins,
        load_origins,
        prev_ref.zip(keep_lookup.as_ref()),
    )?;

    // Store per-round direct callees ONLY where they differ from `item_pre_o_callees` to keep
    // snapshot memory tiny while enabling O(|work_set|) Tarjan order verification.
    let mut item_round_direct_callees: [BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2] =
        [BTreeMap::new(), BTreeMap::new()];
    for (r, captured_round) in capture.round_direct_callees.into_iter().enumerate() {
        for (name, callees) in captured_round {
            let pre = item_pre_o_callees.get(&name);
            let same = match pre {
                Some(p) => Arc::ptr_eq(p, &callees) || p == &callees,
                None => callees.is_empty(),
            };
            if !same {
                item_round_direct_callees[r].insert(name, callees);
            }
        }
    }

    let mut item_inner_round_direct_callees: [[BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2]; 2] =
        std::array::from_fn(|_| [BTreeMap::new(), BTreeMap::new()]);
    for (r, outer_arr) in capture.inner_round_direct_callees.into_iter().enumerate() {
        for (ir_idx, captured_inner) in outer_arr.into_iter().enumerate() {
            if !capture.inline_round_traces[r][ir_idx + 1]
                .as_ref()
                .is_some_and(|t| t.hit_program_budget)
            {
                continue;
            }
            for (name, callees) in captured_inner {
                let pre = item_pre_o_callees.get(&name);
                let same = match pre {
                    Some(p) => Arc::ptr_eq(p, &callees) || p == &callees,
                    None => callees.is_empty(),
                };
                if !same {
                    item_inner_round_direct_callees[r][ir_idx].insert(name, callees);
                }
            }
        }
    }

    let part_budget = inline_program_budget(speed_profile, capture.part_bytes);
    let r1_part_budget = capture
        .r1_part_bytes
        .map(|b| inline_program_budget(speed_profile, b))
        .or(capture.r1_part_budget_override);
    let mut item_r1_pre_inline_bytes: BTreeMap<JsName, u64> = BTreeMap::new();
    if r1_part_budget.is_some() {
        for (name, b) in capture.r1_pre_bytes {
            if capture.pre_bytes.get(&name).copied() != Some(b) {
                item_r1_pre_inline_bytes.insert(name, b);
            }
        }
    }
    let item_r1_post_inline_bytes = if r1_part_budget.is_some() {
        capture.r1_post_bytes
    } else {
        BTreeMap::new()
    };
    // Exact monotonic peak `CostModel::growth` across rounds (`charge >= 0` everywhere, so
    // `growth(Keep) <= growth(Keep ∪ OldWork)` holds strictly for any subset `Keep`).
    let inline_growth = out.inline_stats.max_round_growth.max(0);

    let mut dirty_flags = PhaseODirtyFlags::empty();
    dirty_flags.set(
        PhaseODirtyFlags::INLINE_BUDGET_REJECTED,
        out.inline_stats.hit_program_budget,
    );
    dirty_flags.set(
        PhaseODirtyFlags::MULTI_ROUND_INLINE,
        capture.had_multi_round,
    );
    dirty_flags.set(PhaseODirtyFlags::HAS_TYPE_ID, keys.any_type_id);
    dirty_flags.set(
        PhaseODirtyFlags::HAS_RELEVANT_CHA,
        !slice.relevant_cha.is_empty(),
    );
    dirty_flags.set(
        PhaseODirtyFlags::HAS_DECLINED_OR_REPR_BODY,
        had_declined_or_repr_body,
    );
    dirty_flags.set(
        PhaseODirtyFlags::PRE_INLINE_PRUNE_INVOKE,
        capture.ran_pre_inline_prune_invoke,
    );

    let mut item_live_vec_drops: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    if speed_profile {
        if let (Some(prev), Some(keep)) = (prev_ref, keep_lookup.as_ref()) {
            for (k, vds) in &prev.item_live_vec_drops {
                if keep.contains(k.as_str()) {
                    item_live_vec_drops.insert(k.clone(), Arc::clone(vds));
                }
            }
        }
        for (w, vds) in capture.live_vec_drops {
            if !vds.is_empty()
                && own_fn_set.contains(&w)
                && !keep_lookup
                    .as_ref()
                    .is_some_and(|keep| keep.contains(w.as_str()))
            {
                item_live_vec_drops.insert(w, Arc::new(vds));
            }
        }
    }

    let cached_funcs: BTreeMap<JsName, Result<Arc<VerifiedFunc<PreAbi>>, Decline>> = out
        .funcs
        .iter()
        .map(|(name, res)| {
            let reused = prev_ref
                .zip(keep_lookup.as_ref())
                .filter(|(_, keep)| keep.contains(name.as_str()))
                .and_then(|(prev, _)| prev.funcs.get(name));
            if let Some(prev_res) = reused {
                (
                    name.clone(),
                    prev_res.as_ref().map(Arc::clone).map_err(Clone::clone),
                )
            } else {
                (
                    name.clone(),
                    res.as_ref()
                        .map(|vf| Arc::new(vf.clone()))
                        .map_err(Clone::clone),
                )
            }
        })
        .collect();

    Some(CachedPartitionPhaseO {
        funcs: cached_funcs,
        interns_pool,
        item_interns,
        origins,
        summaries: out.summaries.clone(),
        inline_stats: out.inline_stats.clone(),
        devirt_stats: out.devirt_stats.clone(),
        dce_items: out.dce_items.clone(),
        fmt_touched: out.fmt_touched.clone(),
        witnesses_recorded: out.witnesses_recorded,
        witnesses_failed: out.witnesses_failed,
        env_key: keys.env_key,
        item_fn_keys,
        import_fn_keys,
        ext_dep_keys,
        local_only_callees: slice.local_only_callees.clone(),
        imported_sole_callers: slice.imported_sole_callers.clone(),
        item_local_referrers: capture.local_referrers,
        r1_local_referrers: capture.r1_local_referrers,
        inner_round_sole: capture.inner_round_sole,
        item_pre_inline_bytes: capture.pre_bytes,
        item_post_inline_bytes: capture.post_bytes,
        item_r1_pre_inline_bytes,
        item_r1_post_inline_bytes,
        import_pre_inline_bytes: capture.import_pre_bytes,
        import_r1_inline_bytes: capture.import_r1_bytes,
        import_jir_deps,
        item_pre_inline_refs: capture.pre_refs,
        item_post_inline_refs: capture.post_refs,
        item_pre_o_callees,
        item_devirt_callees: capture.devirt_callees,
        item_vec_drop_callees,
        item_live_vec_drops,
        modified_items,
        boundary_snapshots,
        r0_inline_items: capture.r0_inline_items,
        r0_trigger_items: capture.r0_trigger_items,
        r1_modified_items: capture.r1_modified_items,
        pre_devirt_items: capture.pre_devirt_items,
        r0_post_devirt_items: capture.r0_post_devirt_items,
        inline_round_traces: capture.inline_round_traces,
        item_round_direct_callees,
        item_inner_round_direct_callees,
        part_budget,
        r1_part_budget,
        max_site_charge: capture.max_site_charge,
        inline_growth,
        dirty_flags,
    })
}

struct DirtyClosurePlan {
    work_set: BTreeSet<JsName>,
    keep_set: BTreeSet<JsName>,
    read_only_callees: BTreeSet<JsName>,
    changed_imports: BTreeSet<JsName>,
    dirty_seeds: BTreeSet<JsName>,
    /// Subset of `slice.inline_imports \ own_fn_set` that can transitively call `work_set`
    /// (and therefore may be dynamically woken by `work_set` during inlining).
    reaching_imports: BTreeSet<JsName>,
    /// `work_set ∪ reaching_imports`, used consistently across budget replay, post-budget
    /// verification, and merged trace accounting.
    replay_work_set: BTreeSet<JsName>,
    /// Clean `keep_set \ read_only_callees` witness callers passed into `drop_inline`'s
    /// `target_callers` (absent from `work_state.funcs`) so `collect_sole_caller_vec_drop_callees`
    /// records `non_drop_refs` for every saturated `Vec<NeedsDrop, Global>` drop glue (`>= 3` live
    /// `keep_set` callers) without pulling its co-callers into `work_set`.
    saturated_vec_drop_witnesses: BTreeSet<JsName>,
    saturated_work_vec_glues: BTreeSet<JsName>,
    work_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_item_fn_keys: BTreeMap<JsName, Hash128>,
    cur_import_fn_keys: BTreeMap<JsName, Hash128>,
    cur_import_jir_deps: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_ext_dep_keys: BTreeMap<JsName, Hash128>,
    cur_pre_bytes: BTreeMap<JsName, u64>,
    cur_pre_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_local_referrers: BTreeMap<JsName, Option<JsName>>,
    part_bytes_full: u64,
    new_part_budget: u64,
    budget_replay_mode: bool,
    same_partition_scope: bool,
}

/// Computes the sound dirty-closure work set and full-partition reference/budget invariants for an
/// edited partition against `prev`, returning `None` whenever any gate cannot be proven.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal dirty-closure planner checking all fail-closed soundness and budget gates in one pass"
)]
fn compute_dirty_closure_plan(
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
    cache_ctx: &PhaseOCacheCtx<'_>,
    keys: &PhaseOKeyBundle,
    prev: &CachedPartitionPhaseO,
    own_fn_set: &BTreeSet<JsName>,
    cur_had_declined_or_repr_body: bool,
    mode: &PhaseORunMode,
) -> Option<DirtyClosurePlan> {
    let slice = &work.slice;
    let speed_profile = mode.speed_profile;
    let _ = cur_had_declined_or_repr_body;
    if prev.env_key != keys.env_key {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.env_key");
        return None;
    }
    if !mode.passes.o_group() || own_fn_set.len() < 2 {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.small_or_opt");
        return None;
    }
    let approx_scope_len = own_fn_set.len() + slice.inline_imports.len();
    if cache_ctx.table_has_vtables && approx_scope_len >= cache_ctx.table_fn_count {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.all_vtables");
        return None;
    }
    // `fmt_kernel::analyze_fmt_write_cha` inspects `funcs.values().any(Result::is_err)`; fail
    // closed when `fmt_kernel` runs on a partition containing a declined offered function.
    if cfg.run_partition_fmt_kernel
        && work.offered_items.iter().any(|n| {
            !cfg.skip_repr_bodies.contains(n) && cfg.built_funcs.get(n).is_some_and(Result::is_err)
        })
    {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.fmt_err");
        return None;
    }

    let same_own_fns = own_fn_set.len() == prev.item_fn_keys.len()
        && own_fn_set.iter().all(|n| prev.item_fn_keys.contains_key(n));
    let budget_replay_mode = prev
        .dirty_flags
        .contains(PhaseODirtyFlags::INLINE_BUDGET_REJECTED);
    if budget_replay_mode {
        // Under a saturated program budget, require identical partition membership so Tarjan SCC
        // order for `keep_set` is preserved, and require an outer-round-0 trace from `prev`.
        // Per-round `fixup_callers` and inner-round traces are checked soundly per `work_set`
        // inside `run_partition_inline` and `run_inline_dag_incremental`.
        if !same_own_fns {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_items");
            return None;
        }
        if prev.inline_round_traces[0][0].is_none() {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_no_trace");
            return None;
        }
    }

    let mut enum_cache = ObjectEnumReprHashCache::new(&cfg.plan.enum_repr);
    let empty_renames: BTreeMap<String, String> = BTreeMap::new();
    let par_ok = crate::par::num_threads() > 1;
    let mut own_fn_lookup: LookupSet<&str> = LookupSet::with_capacity(own_fn_set.len());
    for name in own_fn_set {
        own_fn_lookup.insert(name.as_str());
    }

    // Pre-resolve backing object enum hashes sequentially (O(1) per cached object), then hash
    // per-item keys in parallel for large partitions.
    let mut own_work: Vec<(&JsName, &LinkItem, Hash128)> = Vec::with_capacity(own_fn_set.len());
    for name in own_fn_set {
        let Some(item) = cfg.table.get(name) else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.item_key");
            return None;
        };
        let Some(object) = partition::backing_object(&item.jir) else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.item_key");
            return None;
        };
        let Some(enum_hash) = enum_cache.hash_for_object(object) else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.item_key");
            return None;
        };
        own_work.push((name, item, enum_hash));
    }
    let own_keys_vec: Vec<Option<Hash128>> = if par_ok && own_work.len() >= 64 {
        crate::par::map(&own_work, |&(name, item, enum_hash)| {
            compute_phase_o_item_fn_key_with_enum_hash(
                name,
                item,
                cfg,
                cache_ctx.pre_o_mutated,
                enum_hash,
                true,
            )
        })
    } else {
        own_work
            .iter()
            .map(|&(name, item, enum_hash)| {
                compute_phase_o_item_fn_key_with_enum_hash(
                    name,
                    item,
                    cfg,
                    cache_ctx.pre_o_mutated,
                    enum_hash,
                    true,
                )
            })
            .collect()
    };

    // Compute per-item fingerprints, reusing cached callees / pre-inline cost for unchanged items.
    let mut cur_item_fn_keys: BTreeMap<JsName, Hash128> = BTreeMap::new();
    let mut cur_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut cur_vec_drop_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut cur_pre_bytes: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut cur_pre_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut dirty_seeds: BTreeSet<JsName> = BTreeSet::new();
    // Deduplicate external dependency keys with O(1) `&str` lookup (zero `JsName` clones on hits).
    let mut ext_dep_cache: LookupMap<&str, (Hash128, bool)> = LookupMap::default();
    let mut cur_ext_dep_keys: BTreeMap<JsName, Hash128> = BTreeMap::new();

    for (&(name, item, _), key_opt) in own_work.iter().zip(own_keys_vec) {
        let Some(fn_key) = key_opt else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.item_key");
            return None;
        };
        cur_item_fn_keys.insert(name.clone(), fn_key);
        let unchanged = prev.item_fn_keys.get(name) == Some(&fn_key)
            && prev.funcs.contains_key(name)
            && prev.item_pre_inline_bytes.contains_key(name)
            && prev.item_pre_inline_refs.contains_key(name);

        if unchanged {
            if let Some(callees) = prev.item_pre_o_callees.get(name) {
                cur_pre_o_callees.insert(name.clone(), Arc::clone(callees));
            }
            if let Some(vd) = prev.item_vec_drop_callees.get(name) {
                cur_vec_drop_callees.insert(name.clone(), Arc::clone(vd));
            }
            cur_pre_bytes.insert(name.clone(), prev.item_pre_inline_bytes[name]);
            cur_pre_refs.insert(name.clone(), Arc::clone(&prev.item_pre_inline_refs[name]));
        } else {
            dirty_seeds.insert(name.clone());
            let vf = cfg.built_funcs.get(name)?.as_ref().ok()?;
            let interns = item.jir.interns()?;
            let (callees, vec_drops) =
                scan_pre_o_func_edges(vf.as_func(), interns, cfg.table, cfg.built_funcs);
            if !callees.is_empty() {
                cur_pre_o_callees.insert(name.clone(), Arc::new(callees));
            }
            if !vec_drops.is_empty() {
                cur_vec_drop_callees.insert(name.clone(), Arc::new(vec_drops));
            }
            let (bytes, mut refs) =
                estimate_inline_cost(vf.as_func(), interns, &empty_renames, cfg.env.opts);
            // `prev.item_pre_inline_refs` was captured AFTER `run_pre_inline_passes` (`prune_drops`,
            // `drop_inline`, etc.), whereas `built_funcs[name]` is BEFORE `run_pre_inline_passes`.
            // Strip refs that were already present pre-O in `prev.item_pre_o_callees[name]` yet
            // eliminated by `run_pre_inline_passes` in `prev` so unchanged sole-referrer sets do
            // not falsely expand `work_set`; `run_partition_inline` verifies exact post-pre-inline
            // `local_referrers` against `prev.item_local_referrers` and fails closed on any drift.
            if let (Some(prev_pre_o), Some(prev_post_pre)) = (
                prev.item_pre_o_callees.get(name),
                prev.item_pre_inline_refs.get(name),
            ) {
                refs.retain(|r| !(prev_pre_o.contains(r) && !prev_post_pre.contains(r)));
            }
            cur_pre_bytes.insert(name.clone(), bytes);
            cur_pre_refs.insert(name.clone(), Arc::new(refs));
        }

        let mut ext_changed = false;
        for r in &item.refs {
            if !own_fn_lookup.contains(r.as_str()) {
                let changed = if let Some(&(_, ch)) = ext_dep_cache.get(r.as_str()) {
                    ch
                } else {
                    let dep_key = cfg.table.get(r).map_or(ZERO_HASH, |dep| {
                        compute_phase_o_ext_dep_key(dep, cfg.env.items)
                    });
                    let ch = prev.ext_dep_keys.get(r) != Some(&dep_key);
                    ext_dep_cache.insert(r.as_str(), (dep_key, ch));
                    cur_ext_dep_keys.insert(r.clone(), dep_key);
                    ch
                };
                ext_changed |= changed;
            }
        }
        if ext_changed {
            dirty_seeds.insert(name.clone());
        }
    }

    // Check inline imports for additions, removals, or edits using splice-invariant keys and
    // JIR dependency sets (immune to `splice_hit_partitions` overwriting `LinkItem::refs`).
    let mut imp_work: Vec<(&JsName, &LinkItem, Hash128)> =
        Vec::with_capacity(slice.inline_imports.len());
    for imp in &slice.inline_imports {
        let Some(item) = cfg.table.get(imp) else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.imp_key");
            return None;
        };
        let Some(object) = partition::backing_object(&item.jir) else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.imp_key");
            return None;
        };
        let Some(enum_hash) = enum_cache.hash_for_object(object) else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.imp_key");
            return None;
        };
        imp_work.push((imp, item, enum_hash));
    }
    let imp_keys_vec: Vec<Option<Hash128>> = if par_ok && imp_work.len() >= 64 {
        crate::par::map(&imp_work, |&(imp, item, enum_hash)| {
            compute_phase_o_item_fn_key_with_enum_hash(
                imp,
                item,
                cfg,
                cache_ctx.pre_o_mutated,
                enum_hash,
                false,
            )
        })
    } else {
        imp_work
            .iter()
            .map(|&(imp, item, enum_hash)| {
                compute_phase_o_item_fn_key_with_enum_hash(
                    imp,
                    item,
                    cfg,
                    cache_ctx.pre_o_mutated,
                    enum_hash,
                    false,
                )
            })
            .collect()
    };

    let mut cur_import_fn_keys: BTreeMap<JsName, Hash128> = BTreeMap::new();
    let mut cur_import_jir_deps: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut changed_imports: BTreeSet<JsName> = BTreeSet::new();
    for (&(imp, item, _), key_opt) in imp_work.iter().zip(imp_keys_vec) {
        let Some(fn_key) = key_opt else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.imp_key");
            return None;
        };
        cur_import_fn_keys.insert(imp.clone(), fn_key);
        let mut imp_changed = prev.import_fn_keys.get(imp) != Some(&fn_key);
        let imp_deps: Arc<BTreeSet<JsName>> = if !imp_changed {
            if let Some(cached_deps) = prev.import_jir_deps.get(imp) {
                Arc::clone(cached_deps)
            } else if let (Some(Ok(vf)), Some(interns)) =
                (cfg.built_funcs.get(imp), item.jir.interns())
            {
                Arc::new(scan_import_jir_deps(vf.as_func(), interns, cfg.env.vtables))
            } else {
                Arc::new(item.refs.clone())
            }
        } else if let (Some(Ok(vf)), Some(interns)) = (cfg.built_funcs.get(imp), item.jir.interns())
        {
            Arc::new(scan_import_jir_deps(vf.as_func(), interns, cfg.env.vtables))
        } else {
            Arc::new(item.refs.clone())
        };
        for r in imp_deps.iter() {
            if !own_fn_lookup.contains(r.as_str()) {
                let changed = if let Some(&(_, ch)) = ext_dep_cache.get(r.as_str()) {
                    ch
                } else {
                    let (table_key, dep_key) = match cfg.table.get_key_value(r) {
                        Some((tk, dep)) => (
                            Some(tk.as_str()),
                            compute_phase_o_ext_dep_key(dep, cfg.env.items),
                        ),
                        None => (None, ZERO_HASH),
                    };
                    let ch = prev.ext_dep_keys.get(r) != Some(&dep_key);
                    if let Some(tk) = table_key {
                        ext_dep_cache.insert(tk, (dep_key, ch));
                    }
                    cur_ext_dep_keys.insert(r.clone(), dep_key);
                    ch
                };
                if changed {
                    imp_changed = true;
                }
            }
        }
        cur_import_jir_deps.insert(imp.clone(), imp_deps);
        if imp_changed {
            changed_imports.insert(imp.clone());
        }
    }
    for old_imp in prev.import_fn_keys.keys() {
        if !cur_import_fn_keys.contains_key(old_imp) {
            changed_imports.insert(old_imp.clone());
        }
    }

    let part_bytes_full: u64 = own_fn_set
        .iter()
        .map(|name| {
            cur_pre_bytes
                .get(name)
                .copied()
                .unwrap_or_else(|| cfg.table.get(name).map_or(0, |it| it.js.len() as u64))
        })
        .sum();
    let new_part_budget = inline_program_budget(speed_profile, part_bytes_full);
    if budget_replay_mode && new_part_budget != prev.part_budget {
        const SIZE_WAVE_BUDGET_THRESHOLD: u64 = 8_192;
        let use_waves_for = |b: u64| !speed_profile || b < SIZE_WAVE_BUDGET_THRESHOLD;
        if use_waves_for(prev.part_budget) != use_waves_for(new_part_budget) {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_changed");
            return None;
        }
        // Promote any item whose recorded outer-round-0 per-item wave budget decision crosses
        // `new_part_budget` into `dirty_seeds` BEFORE expanding `work_set`, so only those
        // boundary-crossing items (and their callers) re-run under `new_part_budget` while the
        // rest of `keep_set` stays provably budget-invariant. Outer-round-1 traces have their own
        // distinct post-R0 byte budget and are verified against exact R1 `part_bytes` inside
        // `run_partition_inline`.
        let nb = new_part_budget as i64;
        for trace in prev.inline_round_traces[0].iter().flatten() {
            for level in &trace.level_items {
                for entry in level {
                    if !own_fn_set.contains(&entry.name) {
                        continue;
                    }
                    let crosses = entry.start_growth + entry.delta > nb
                        || (entry.max_accepted != i64::MIN && entry.max_accepted > nb)
                        || (entry.min_rejected != i64::MAX && entry.min_rejected <= nb);
                    if crosses {
                        dirty_seeds.insert(entry.name.clone());
                    }
                }
            }
        }
    }

    let same_partition_scope = same_own_fns
        && changed_imports.is_empty()
        && cur_import_fn_keys.len() == prev.import_fn_keys.len()
        && cur_import_fn_keys
            .keys()
            .all(|k| prev.import_fn_keys.contains_key(k));

    let mut forced_expand_vec_glues: BTreeSet<JsName> = BTreeSet::new();
    let (
        cur_local_referrers,
        work_set,
        reaching_imports,
        keep_set,
        read_only_callees,
        saturated_vec_drop_witnesses,
        saturated_work_vec_glues,
    ) = loop {
        let DirtyClosureExpansion {
            local_referrers: cur_local_referrers,
            work_set,
            reaching_imports,
            saturated_work_vec_glues,
        } = expand_dirty_closure_work_set(
            slice,
            cfg.table,
            prev,
            own_fn_set,
            &cur_pre_o_callees,
            &cur_import_jir_deps,
            &cur_vec_drop_callees,
            &cur_pre_refs,
            dirty_seeds.clone(),
            &changed_imports,
            speed_profile,
            &forced_expand_vec_glues,
        );

        // Early work-ratio bailout: if dirty closure covers >= 75% of the partition, fail closed
        // before cloning or running `work_set` so we never pay for `work_set` + full fallback.
        if work_set.len() * 4 >= own_fn_set.len() * 3 {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.work_ratio");
            return None;
        }

        let keep_set: BTreeSet<JsName> = own_fn_set
            .iter()
            .filter(|n| !work_set.contains(*n))
            .cloned()
            .collect();
        let mut keep_lookup: LookupSet<&str> = LookupSet::with_capacity(keep_set.len());
        for k in &keep_set {
            keep_lookup.insert(k.as_str());
        }

        // Transitive forward callees strictly inside `keep_set` needed read-only during Phase O
        // (closed over pre-O callees, `inline_imports` JIR deps, post-inline refs, and devirt
        // callees so every callee referenced by `work_set`, pre-inlined/woken `inline_imports`,
        // or cached post-Pass-7 `keep_set` bodies is present in `work_state`).
        let mut read_only_callees: BTreeSet<JsName> = BTreeSet::new();
        let mut fwd_queue: VecDeque<JsName> = work_set.iter().cloned().collect();
        let mut seen_fwd_imports: BTreeSet<JsName> = BTreeSet::new();
        for imp in &reaching_imports {
            if seen_fwd_imports.insert(imp.clone()) {
                fwd_queue.push_back(imp.clone());
            }
        }
        while let Some(cur) = fwd_queue.pop_front() {
            if let Some(callees) = cur_pre_o_callees.get(&cur) {
                for callee in callees.iter() {
                    if keep_lookup.contains(callee.as_str()) {
                        if read_only_callees.insert(callee.clone()) {
                            fwd_queue.push_back(callee.clone());
                        }
                    } else if cur_import_jir_deps.contains_key(callee)
                        && seen_fwd_imports.insert(callee.clone())
                    {
                        fwd_queue.push_back(callee.clone());
                    }
                }
            }
            if let Some(deps) = cur_import_jir_deps.get(&cur) {
                for dep in deps.iter() {
                    if keep_lookup.contains(dep.as_str()) {
                        if read_only_callees.insert(dep.clone()) {
                            fwd_queue.push_back(dep.clone());
                        }
                    } else if cur_import_jir_deps.contains_key(dep)
                        && seen_fwd_imports.insert(dep.clone())
                    {
                        fwd_queue.push_back(dep.clone());
                    }
                }
            }
            if keep_lookup.contains(cur.as_str()) {
                if let Some(post_refs) = prev.item_post_inline_refs.get(&cur) {
                    for r in post_refs.iter() {
                        if keep_lookup.contains(r.as_str()) {
                            if read_only_callees.insert(r.clone()) {
                                fwd_queue.push_back(r.clone());
                            }
                        } else if cur_import_jir_deps.contains_key(r)
                            && seen_fwd_imports.insert(r.clone())
                        {
                            fwd_queue.push_back(r.clone());
                        }
                    }
                }
                if let Some(devirt_callees) = prev.item_devirt_callees.get(&cur) {
                    for r in devirt_callees.iter() {
                        if keep_lookup.contains(r.as_str()) {
                            if read_only_callees.insert(r.clone()) {
                                fwd_queue.push_back(r.clone());
                            }
                        } else if cur_import_jir_deps.contains_key(r)
                            && seen_fwd_imports.insert(r.clone())
                        {
                            fwd_queue.push_back(r.clone());
                        }
                    }
                }
            }
        }

        if saturated_work_vec_glues.is_empty() {
            break (
                cur_local_referrers,
                work_set,
                reaching_imports,
                keep_set,
                read_only_callees,
                BTreeSet::new(),
                BTreeSet::new(),
            );
        }

        // For every saturated `Vec<NeedsDrop, Global>` drop glue (`>= 3` guaranteed live callers in
        // `keep_set`), pick one clean witness `k_wit ∈ keep_set \ read_only_callees` whose
        // `table[k_wit].refs` mentions `g`, is not a replaced drop body, references no item in
        // `work_set`, and references no non-saturated `Vec<NeedsDrop, Global>` drop glue. Any
        // saturated glue lacking such a witness falls back to co-caller expansion cleanly.
        let mut vec_glue_cache: LookupMap<&JsName, bool> = LookupMap::default();
        let mut witnesses: BTreeSet<JsName> = BTreeSet::new();
        let mut lacking_witness: Vec<JsName> = Vec::new();
        for g in &saturated_work_vec_glues {
            let mut found: Option<JsName> = None;
            for (cand, live_drops) in &prev.item_live_vec_drops {
                if !keep_set.contains(cand)
                    || read_only_callees.contains(cand)
                    || !live_drops.contains(g)
                {
                    continue;
                }
                let Some(item) = cfg.table.get(cand) else {
                    continue;
                };
                if is_replaced_drop_body_item(item)
                    || !item.refs.contains(g)
                    || item.refs.iter().any(|r| work_set.contains(r))
                {
                    continue;
                }
                let safe_refs = item.refs.iter().all(|r| {
                    if saturated_work_vec_glues.contains(r) || !is_drop_glue_item(r, cfg.table) {
                        return true;
                    }
                    let is_vec = if let Some(&cached) = vec_glue_cache.get(r) {
                        cached
                    } else {
                        let val = drop_glue_pointee_ty(r, cfg.table, cfg.built_funcs).is_some_and(
                            |(ins, pt)| is_dropping_elem_global_vec_ty(&ins.types, pt),
                        );
                        vec_glue_cache.insert(r, val);
                        val
                    };
                    !is_vec
                });
                if safe_refs {
                    found = Some(cand.clone());
                    break;
                }
            }
            if let Some(wit) = found {
                witnesses.insert(wit);
            } else {
                lacking_witness.push(g.clone());
            }
        }
        if lacking_witness.is_empty() {
            break (
                cur_local_referrers,
                work_set,
                reaching_imports,
                keep_set,
                read_only_callees,
                witnesses,
                saturated_work_vec_glues,
            );
        }
        forced_expand_vec_glues.extend(lacking_witness);
    };

    if budget_replay_mode && new_part_budget != prev.part_budget {
        let all_keep_allow = prev.inline_round_traces[0]
            .iter()
            .flatten()
            .all(|trace| trace.allows_budget_for_keep(new_part_budget, &keep_set));
        if !all_keep_allow {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_changed");
            return None;
        }
    }

    // Under `SpeedFirst`, a >2 KiB modified closure callee in `keep_set` called directly by
    // `work_set` could have been omitted from `hard_edges` in `run_inline_dag_full` (seeing its
    // pre-inline body in parallel) yet still inlined via `SPEED_HOT_LOOP_CLOSURE_FOOTPRINT`; fail
    // closed for that rare shape.
    if speed_profile {
        for w in &work_set {
            if let Some(callees) = cur_pre_o_callees.get(w) {
                for callee in callees.iter() {
                    if read_only_callees.contains(callee)
                        && prev.inline_stats.items.contains(callee)
                        && prev
                            .item_pre_inline_bytes
                            .get(callee)
                            .is_some_and(|&b| b > 2_048)
                    {
                        if let (Some(Ok(vf)), Some(interns)) = (
                            cfg.built_funcs.get(callee),
                            cfg.table.get(callee).and_then(|it| it.jir.interns()),
                        ) {
                            if is_closure_callee_func(vf.as_func(), interns) {
                                crate::daemon::record_daemon_profile_hit(
                                    "daemon.phase_o_bail.large_closure_callee",
                                );
                                return None;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut work_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    for w in &work_set {
        if let Some(callees) = cur_pre_o_callees.remove(w) {
            work_pre_o_callees.insert(w.clone(), callees);
        }
    }
    let mut replay_work_set = work_set.clone();
    replay_work_set.extend(reaching_imports.iter().cloned());

    Some(DirtyClosurePlan {
        work_set,
        keep_set,
        read_only_callees,
        changed_imports,
        dirty_seeds,
        reaching_imports,
        replay_work_set,
        saturated_vec_drop_witnesses,
        saturated_work_vec_glues,
        work_pre_o_callees,
        cur_item_fn_keys,
        cur_import_fn_keys,
        cur_import_jir_deps,
        cur_ext_dep_keys,
        cur_pre_bytes,
        cur_pre_refs,
        cur_local_referrers,
        part_bytes_full,
        new_part_budget,
        budget_replay_mode,
        same_partition_scope,
    })
}

struct DirtyClosureExpansion {
    local_referrers: BTreeMap<JsName, Option<JsName>>,
    work_set: BTreeSet<JsName>,
    reaching_imports: BTreeSet<JsName>,
    saturated_work_vec_glues: BTreeSet<JsName>,
}

/// Propagates `dirty_seeds` to fixpoint strictly upward along reverse call edges (including
/// previously devirtualized edges and transitive `slice.inline_imports` callers), sole-referrer
/// transitions, and `drop_inline` `sole_vec_drop` co-caller coupling under `ReleaseSpeed`.
///
/// Never forward-promotes clean callees: `work_set` is strictly upward-closed (no `Keep -> Work`
/// or `Keep -> Import -> Work` call path exists), so every clean callee in `keep_set` finishes
/// before `work_set` in bottom-up DAG order and is loaded read-only at its exact cached boundary
/// snapshot. Also returns `reaching_imports` (`slice.inline_imports \ own_fn_set` able to reach
/// `work_set` transitively).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal graph-closure helper over precomputed callee, import, and ref maps"
)]
fn expand_dirty_closure_work_set(
    slice: &ThinLtoPartitionSlice,
    table: &BTreeMap<JsName, LinkItem>,
    prev: &CachedPartitionPhaseO,
    own_fn_set: &BTreeSet<JsName>,
    cur_pre_o_callees: &BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_import_jir_deps: &BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_vec_drop_callees: &BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    cur_pre_refs: &BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    mut dirty_seeds: BTreeSet<JsName>,
    changed_imports: &BTreeSet<JsName>,
    speed_profile: bool,
    forced_expand_vec_glues: &BTreeSet<JsName>,
) -> DirtyClosureExpansion {
    // Build callee -> callers reverse index over `cur`, `prev`, previously devirtualized edges,
    // and `slice.inline_imports` JIR dependencies so reverse reachability is closed through
    // `Keep -> Import -> Work` paths as well as direct `Keep -> Work` edges.
    let mut rev_callers: LookupMap<&str, Vec<&JsName>> = LookupMap::default();
    for (caller, callees) in cur_pre_o_callees {
        for callee in callees.iter() {
            rev_callers.entry(callee.as_str()).or_default().push(caller);
        }
    }
    for (caller, callees) in &prev.item_pre_o_callees {
        if own_fn_set.contains(caller)
            && !cur_pre_o_callees
                .get(caller)
                .is_some_and(|cur| Arc::ptr_eq(cur, callees))
        {
            for callee in callees.iter() {
                rev_callers.entry(callee.as_str()).or_default().push(caller);
            }
        }
    }
    for (caller, callees) in &prev.item_devirt_callees {
        if own_fn_set.contains(caller) {
            for callee in callees.iter() {
                rev_callers.entry(callee.as_str()).or_default().push(caller);
            }
        }
    }
    for (imp, deps) in cur_import_jir_deps {
        if !own_fn_set.contains(imp) && slice.inline_imports.contains(imp) {
            for callee in deps.iter() {
                rev_callers.entry(callee.as_str()).or_default().push(imp);
            }
        }
    }
    for (imp, deps) in &prev.import_jir_deps {
        if !own_fn_set.contains(imp)
            && slice.inline_imports.contains(imp)
            && !cur_import_jir_deps
                .get(imp)
                .is_some_and(|cur| Arc::ptr_eq(cur, deps))
        {
            for callee in deps.iter() {
                rev_callers.entry(callee.as_str()).or_default().push(imp);
            }
        }
    }

    // Callers of any changed inline import are dirty (propagating through multi-hop imports too).
    {
        let mut imp_dirty_queue: VecDeque<&JsName> = changed_imports.iter().collect();
        let mut seen_dirty_imp: BTreeSet<&str> =
            changed_imports.iter().map(JsName::as_str).collect();
        while let Some(imp) = imp_dirty_queue.pop_front() {
            if let Some(callers) = rev_callers.get(imp.as_str()) {
                for &caller in callers {
                    if own_fn_set.contains(caller) {
                        dirty_seeds.insert(caller.clone());
                    } else if slice.inline_imports.contains(caller)
                        && seen_dirty_imp.insert(caller.as_str())
                    {
                        imp_dirty_queue.push_back(caller);
                    }
                }
            }
        }
    }

    // Check `local_only_callees`, `imported_sole_callers`, and `local_referrers` changes.
    let (cur_local_referrers, _) = compute_partition_sole_maps(slice, cur_pre_refs, table, None);
    for name in own_fn_set {
        let local_changed =
            prev.local_only_callees.contains(name) != slice.local_only_callees.contains(name);
        let ref_changed = prev.item_local_referrers.get(name) != cur_local_referrers.get(name);
        if local_changed || ref_changed {
            dirty_seeds.insert(name.clone());
            if let Some(Some(old_sole)) = prev.item_local_referrers.get(name) {
                if own_fn_set.contains(old_sole) {
                    dirty_seeds.insert(old_sole.clone());
                }
            }
            if let Some(Some(new_sole)) = cur_local_referrers.get(name) {
                if own_fn_set.contains(new_sole) {
                    dirty_seeds.insert(new_sole.clone());
                }
            }
            if let Some(callers) = rev_callers.get(name.as_str()) {
                for &c in callers {
                    if own_fn_set.contains(c) {
                        dirty_seeds.insert(c.clone());
                    }
                }
            }
        }
    }
    for imp in slice
        .imported_sole_callers
        .keys()
        .chain(prev.imported_sole_callers.keys())
    {
        if prev.imported_sole_callers.get(imp) != slice.imported_sole_callers.get(imp) {
            if let Some(old_owner) = prev.imported_sole_callers.get(imp) {
                if own_fn_set.contains(old_owner) {
                    dirty_seeds.insert(old_owner.clone());
                }
            }
            if let Some(new_owner) = slice.imported_sole_callers.get(imp) {
                if own_fn_set.contains(new_owner) {
                    dirty_seeds.insert(new_owner.clone());
                }
            }
            if let Some(callers) = rev_callers.get(imp.as_str()) {
                for &c in callers {
                    if own_fn_set.contains(c) {
                        dirty_seeds.insert(c.clone());
                    }
                }
            }
        }
    }

    // Build `vec_drop_callers` index and live `keep_set` caller counts for `drop_inline`
    // `sole_vec_drop` coupling under `ReleaseSpeed`. A `Vec<NeedsDrop, Global>` drop glue `g`
    // with `>= 3` guaranteed live callers remaining outside `work_set` can never satisfy
    // `drop_counts[g] <= 2` in `collect_sole_caller_vec_drop_callees`, so its co-callers do not
    // couple unless `keep_live_vec_drop_count[g]` drops below 3 or `forced_expand_vec_glues`
    // requests fallback expansion.
    let mut vec_drop_callers: LookupMap<&str, Vec<&JsName>> = LookupMap::default();
    let mut keep_live_vec_drop_count: LookupMap<&str, usize> = LookupMap::default();
    let mut touched_vec_glues: BTreeSet<&JsName> = BTreeSet::new();
    let mut expanded_vec_glues: BTreeSet<JsName> = BTreeSet::new();
    if speed_profile {
        for (caller, vds) in cur_vec_drop_callees {
            for g in vds.iter() {
                vec_drop_callers.entry(g.as_str()).or_default().push(caller);
            }
        }
        for (caller, vds) in &prev.item_vec_drop_callees {
            if own_fn_set.contains(caller)
                && !cur_vec_drop_callees
                    .get(caller)
                    .is_some_and(|cur| Arc::ptr_eq(cur, vds))
            {
                for g in vds.iter() {
                    vec_drop_callers.entry(g.as_str()).or_default().push(caller);
                }
            }
        }
        for (caller, live_vds) in &prev.item_live_vec_drops {
            if own_fn_set.contains(caller) {
                for g in live_vds.iter() {
                    *keep_live_vec_drop_count.entry(g.as_str()).or_default() += 1;
                }
            }
        }
    }

    // Removed items invalidate their old callers and touch any shared Vec drop glues.
    for old_name in prev.item_fn_keys.keys() {
        if !own_fn_set.contains(old_name) {
            if let Some(callers) = rev_callers.get(old_name.as_str()) {
                for &c in callers {
                    if own_fn_set.contains(c) {
                        dirty_seeds.insert(c.clone());
                    }
                }
            }
            if speed_profile {
                if let Some(vds) = prev.item_vec_drop_callees.get(old_name) {
                    for g in vds.iter() {
                        touched_vec_glues.insert(g);
                    }
                }
            }
        }
    }

    // Propagate dirty closure strictly upward to fixpoint:
    // (a) reverse call edges inside `P` (including previously devirtualized edges and paths
    //     through `slice.inline_imports`),
    // (b) `drop_inline` `sole_vec_drop` co-callers under `ReleaseSpeed` ONLY for Vec drop glues
    //     that drop below 3 guaranteed live `keep_set` callers (or are in `forced_expand_vec_glues`).
    let mut work_set: BTreeSet<JsName> = BTreeSet::new();
    let mut reaching_imports: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    let enqueue_node = |seed_name: &JsName,
                        work_set: &mut BTreeSet<JsName>,
                        reaching_imports: &mut BTreeSet<JsName>,
                        queue: &mut VecDeque<JsName>,
                        keep_counts: &mut LookupMap<&str, usize>,
                        touched: &BTreeSet<&JsName>,
                        expanded: &mut BTreeSet<JsName>,
                        vec_callers: &LookupMap<&str, Vec<&JsName>>| {
        let mut pending: Vec<&JsName> = vec![seed_name];
        while let Some(name) = pending.pop() {
            if own_fn_set.contains(name) {
                if !work_set.insert(name.clone()) {
                    continue;
                }
                queue.push_back(name.clone());
                if speed_profile {
                    if let Some(live_vds) = prev.item_live_vec_drops.get(name) {
                        for g in live_vds.iter() {
                            if let Some(cnt) = keep_counts.get_mut(g.as_str()) {
                                *cnt = cnt.saturating_sub(1);
                                if *cnt < 3 && touched.contains(g) && expanded.insert(g.clone()) {
                                    if let Some(co) = vec_callers.get(g.as_str()) {
                                        pending.extend(co.iter().copied());
                                    }
                                }
                            }
                        }
                    }
                }
            } else if slice.inline_imports.contains(name) && reaching_imports.insert(name.clone()) {
                queue.push_back(name.clone());
            }
        }
    };

    for seed in dirty_seeds {
        enqueue_node(
            &seed,
            &mut work_set,
            &mut reaching_imports,
            &mut queue,
            &mut keep_live_vec_drop_count,
            &touched_vec_glues,
            &mut expanded_vec_glues,
            &vec_drop_callers,
        );
    }
    if speed_profile {
        let initial_touched: Vec<&JsName> = touched_vec_glues.iter().copied().collect();
        for g in initial_touched {
            let unsaturated = forced_expand_vec_glues.contains(g)
                || keep_live_vec_drop_count
                    .get(g.as_str())
                    .copied()
                    .unwrap_or(0)
                    < 3;
            if unsaturated && expanded_vec_glues.insert(g.clone()) {
                if let Some(co) = vec_drop_callers.get(g.as_str()) {
                    for &other in co {
                        enqueue_node(
                            other,
                            &mut work_set,
                            &mut reaching_imports,
                            &mut queue,
                            &mut keep_live_vec_drop_count,
                            &touched_vec_glues,
                            &mut expanded_vec_glues,
                            &vec_drop_callers,
                        );
                    }
                }
            }
        }
    }

    while let Some(cur) = queue.pop_front() {
        if let Some(callers) = rev_callers.get(cur.as_str()) {
            for &caller in callers {
                enqueue_node(
                    caller,
                    &mut work_set,
                    &mut reaching_imports,
                    &mut queue,
                    &mut keep_live_vec_drop_count,
                    &touched_vec_glues,
                    &mut expanded_vec_glues,
                    &vec_drop_callers,
                );
            }
        }
        if speed_profile && own_fn_set.contains(&cur) {
            for vds in [
                cur_vec_drop_callees.get(&cur),
                prev.item_vec_drop_callees.get(&cur),
            ]
            .into_iter()
            .flatten()
            {
                for g in vds.iter() {
                    touched_vec_glues.insert(g);
                    let unsaturated = forced_expand_vec_glues.contains(g)
                        || keep_live_vec_drop_count
                            .get(g.as_str())
                            .copied()
                            .unwrap_or(0)
                            < 3;
                    if unsaturated && expanded_vec_glues.insert(g.clone()) {
                        if let Some(co) = vec_drop_callers.get(g.as_str()) {
                            for &other in co {
                                enqueue_node(
                                    other,
                                    &mut work_set,
                                    &mut reaching_imports,
                                    &mut queue,
                                    &mut keep_live_vec_drop_count,
                                    &touched_vec_glues,
                                    &mut expanded_vec_glues,
                                    &vec_drop_callers,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let saturated_work_vec_glues: BTreeSet<JsName> = if speed_profile {
        touched_vec_glues
            .into_iter()
            .filter(|g| !expanded_vec_glues.contains(*g))
            .cloned()
            .collect()
    } else {
        BTreeSet::new()
    };

    DirtyClosureExpansion {
        local_referrers: cur_local_referrers,
        work_set,
        reaching_imports,
        saturated_work_vec_glues,
    }
}

/// Sound post-devirt verification for dirty-closure Phase O: if devirtualization fired on any
/// function in `work_set`, ensures no newly introduced direct call or drop target couples into
/// `keep_set`, an `imported_sole_callers` owner in `keep_set`, or a `Vec<NeedsDrop, Global>` drop
/// glue shared with a `keep_set` caller.
fn devirt_introduced_keep_conflict(
    work_state: &PartitionPhaseOState,
    plan: &DirtyClosurePlan,
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    prev: &CachedPartitionPhaseO,
    speed_profile: bool,
) -> bool {
    if work_state.devirt_stats.applied == 0 {
        return false;
    }
    let mut keep_vec_drops: Option<BTreeSet<&JsName>> = None;
    for name in &work_state.devirt_stats.items {
        let Some(Ok(vf)) = work_state.funcs.get(name) else {
            continue;
        };
        let Some(interns) = work_state
            .interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| cfg.table.get(name).and_then(|it| it.jir.interns()))
        else {
            return true;
        };
        let pre_callees = plan.work_pre_o_callees.get(name);
        let (cur_callees, cur_vec_drops) =
            scan_pre_o_func_edges(vf.as_func(), interns, cfg.table, cfg.built_funcs);
        for target in cur_callees {
            if pre_callees.is_some_and(|pre| pre.contains(&target)) {
                continue;
            }
            if plan.keep_set.contains(&target) {
                return true;
            }
            if slice
                .imported_sole_callers
                .get(&target)
                .is_some_and(|owner| plan.keep_set.contains(owner))
            {
                return true;
            }
        }
        if speed_profile && !cur_vec_drops.is_empty() {
            let keep_vds = keep_vec_drops.get_or_insert_with(|| {
                let mut set = BTreeSet::new();
                for k in &plan.keep_set {
                    if let Some(vds) = prev.item_vec_drop_callees.get(k) {
                        set.extend(vds.iter());
                    }
                }
                set
            });
            let pre_vds = prev.item_vec_drop_callees.get(name);
            for vd in &cur_vec_drops {
                if !pre_vds.is_some_and(|p| p.contains(vd)) && keep_vds.contains(vd) {
                    return true;
                }
            }
        }
    }
    false
}

/// Filters `slice.inline_imports` to the exact subset transitively reachable from
/// `work_set ∪ read_only_callees` (including via vtables and `relevant_cha`), plus any import
/// referencing `work_set` (preserving `dynamic_external_eligible` / mutual-SCC checks).
fn collect_reachable_dirty_imports(
    slice: &ThinLtoPartitionSlice,
    table: &BTreeMap<JsName, LinkItem>,
    prev: &CachedPartitionPhaseO,
    plan: &DirtyClosurePlan,
) -> BTreeSet<JsName> {
    let mut reachable_imports: BTreeSet<JsName> = BTreeSet::new();
    if slice.inline_imports.is_empty() || plan.work_set.is_empty() {
        return reachable_imports;
    }
    let mut imp_queue: VecDeque<JsName> = VecDeque::new();
    let mut visited_vtables: BTreeSet<JsName> = BTreeSet::new();
    for w in &plan.work_set {
        imp_queue.push_back(w.clone());
    }
    for ro in &plan.read_only_callees {
        imp_queue.push_back(ro.clone());
    }
    for imp in &plan.reaching_imports {
        if reachable_imports.insert(imp.clone()) {
            imp_queue.push_back(imp.clone());
        }
    }
    for imp in &slice.inline_imports {
        if reachable_imports.contains(imp) {
            continue;
        }
        let touches_work = plan.cur_import_jir_deps.get(imp).map_or_else(
            || {
                table
                    .get(imp)
                    .is_some_and(|it| it.refs.iter().any(|r| plan.work_set.contains(r)))
            },
            |deps| deps.iter().any(|r| plan.work_set.contains(r)),
        );
        if touches_work && reachable_imports.insert(imp.clone()) {
            imp_queue.push_back(imp.clone());
        }
    }
    for target in slice.relevant_cha.values() {
        if let Some((vts, _)) = target.vtables() {
            for vt in vts {
                if visited_vtables.insert(vt.clone()) {
                    imp_queue.push_back(vt.clone());
                }
            }
        }
    }
    let visit_edge = |target: &JsName,
                      reachable: &mut BTreeSet<JsName>,
                      vtables: &mut BTreeSet<JsName>,
                      queue: &mut VecDeque<JsName>| {
        if slice.inline_imports.contains(target) {
            if reachable.insert(target.clone()) {
                queue.push_back(target.clone());
            }
        } else if table
            .get(target)
            .is_some_and(|it| it.kind == ItemKind::Vtable)
            && vtables.insert(target.clone())
        {
            queue.push_back(target.clone());
        }
    };
    while let Some(cur) = imp_queue.pop_front() {
        if let Some(callees) = plan.work_pre_o_callees.get(&cur) {
            for target in callees.iter() {
                visit_edge(
                    target,
                    &mut reachable_imports,
                    &mut visited_vtables,
                    &mut imp_queue,
                );
            }
        }
        if plan.read_only_callees.contains(&cur) {
            for set in [
                prev.item_pre_o_callees.get(&cur),
                prev.item_post_inline_refs.get(&cur),
                prev.item_devirt_callees.get(&cur),
            ]
            .into_iter()
            .flatten()
            {
                for target in set.iter() {
                    visit_edge(
                        target,
                        &mut reachable_imports,
                        &mut visited_vtables,
                        &mut imp_queue,
                    );
                }
            }
        }
        if let Some(imp_deps) = plan.cur_import_jir_deps.get(&cur) {
            for target in imp_deps.iter() {
                visit_edge(
                    target,
                    &mut reachable_imports,
                    &mut visited_vtables,
                    &mut imp_queue,
                );
            }
        } else if let Some(item) = table.get(&cur) {
            for target in &item.refs {
                visit_edge(
                    target,
                    &mut reachable_imports,
                    &mut visited_vtables,
                    &mut imp_queue,
                );
            }
        }
    }
    reachable_imports
}

fn record_inc_inline_bail_profile(reason: &str, budget_replay_fail: Option<BudgetReplayFail>) {
    match reason {
        "keep_ambig" => crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.keep_ambig"),
        "budget_replay" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_replay");
            if let Some(sub) = budget_replay_fail {
                crate::daemon::record_daemon_profile_hit(sub.as_profile_key());
            }
        }
        "budget_changed" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_changed")
        }
        "budget_tarjan" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.budget_tarjan")
        }
        "ro_load_r0" => crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_load_r0"),
        "ro_r1_after_i0" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_r1_after_i0")
        }
        "ro_load_r1" => crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_load_r1"),
        "remap_decline" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.remap_decline")
        }
        "r0_keep_no_inline" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.r0_keep_no_inline")
        }
        "ro_r0_inner_later_p6a" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_r0_inner_later_p6a")
        }
        "ro_drop_glue_r0_p6" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_drop_glue_r0_p6")
        }
        "new_r1_not_in_prev" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.new_r1_not_in_prev")
        }
        "prev_r1_skipped" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.prev_r1_skipped")
        }
        "ro_r0_inner_later" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_r0_inner_later")
        }
        "inner_later_budget" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.inner_later_budget")
        }
        "sole_ref_changed" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.sole_ref_changed")
        }
        "imp_keep_mod" => {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.imp_keep_mod")
        }
        _ => crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.inc_round"),
    }
}

/// Computes the minimal `read_only_callees` subset needed by Passes 1–4b (`type_id_fold`,
/// `prune_drops`, `prune_invoke`, `atomic`, `devirtualize`, `drop_inline`):
/// - Returns `None` (caller loads all `plan.read_only_callees`) whenever any function in
///   `pre_drop_inline_targets` has an `Invoke` (`prune_invoke`), or when `elide_dead_region_rc_drops`
///   is active and any pre-inline function carries a drop with an `Rc`/`Arc` type in scope.
/// - Otherwise returns `Some(narrowed)` containing ONLY: (1) `DropGlue`/`StdContainerDrop` items,
///   (2) up to 6-hop helpers called by drop glues (`prune_drops::is_pure_acyclic_helper`),
///   (3) empty-return helpers (`prune_drops::direct_noop`), and (4) 0-arg functions when
///   `any_type_id` is true (`type_id_fold` only summarizes 0-arg functions).
fn select_pre_inline_ro_callees(
    plan: &DirtyClosurePlan,
    prev: &CachedPartitionPhaseO,
    cfg: &PhaseOConfig<'_>,
    mode: &PhaseORunMode,
    any_type_id: bool,
    pre_drop_inline_targets: &BTreeSet<JsName>,
    reachable_imports: &BTreeSet<JsName>,
) -> Option<BTreeSet<JsName>> {
    let has_pre_invoke = pre_drop_inline_targets.iter().any(|name| {
        cfg.built_funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .is_some_and(|f| f.has_invoke())
    });
    if has_pre_invoke {
        return None;
    }

    let mut narrowed: BTreeSet<JsName> = BTreeSet::new();
    let mut dg_helper_queue: VecDeque<(JsName, u8)> = VecDeque::new();
    for name in &plan.read_only_callees {
        if is_drop_glue_or_std_container_drop(name, cfg.table) {
            if narrowed.insert(name.clone()) {
                dg_helper_queue.push_back((name.clone(), 0));
            }
            continue;
        }
        if let Some(Ok(vf)) = cfg.built_funcs.get(name) {
            let func = vf.as_func();
            if is_empty_return_func(func) || (any_type_id && func.params().is_empty()) {
                narrowed.insert(name.clone());
            }
        }
    }
    for name in plan.work_set.iter().chain(reachable_imports.iter()) {
        if is_drop_glue_or_std_container_drop(name, cfg.table) {
            dg_helper_queue.push_back((name.clone(), 0));
        }
    }
    while let Some((cur, depth)) = dg_helper_queue.pop_front() {
        if depth >= 6 {
            continue;
        }
        let callees_opt = plan
            .work_pre_o_callees
            .get(&cur)
            .or_else(|| prev.item_pre_o_callees.get(&cur))
            .or_else(|| plan.cur_import_jir_deps.get(&cur));
        if let Some(callees) = callees_opt {
            for callee in callees.iter() {
                if plan.read_only_callees.contains(callee) && narrowed.insert(callee.clone()) {
                    dg_helper_queue.push_back((callee.clone(), depth + 1));
                }
            }
        }
    }

    let rc_elision_active = mode.passes.ssa_dce()
        && cfg.plan.heap_iso_override.is_none()
        && cfg.env.heap.is_unregistered_typed_heap()
        && !cfg.env.heap.has_vec_from_raw_disqualified();
    if rc_elision_active {
        let may_elide_rc = plan
            .work_set
            .iter()
            .chain(narrowed.iter())
            .chain(reachable_imports.iter())
            .any(|name| {
                cfg.built_funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .zip(cfg.table.get(name).and_then(|it| it.jir.interns()))
                    .is_some_and(|(vf, ins)| func_may_elide_rc_drop(vf.as_func(), ins))
            });
        if may_elide_rc {
            return None;
        }
    }
    Some(narrowed)
}

/// Attempts sound dirty-closure incremental Phase O on an edited partition using `prev` from
/// `PhaseOMemCache::get_latest_for_partition`. Returns `None` (failing closed to full partition
/// Phase O) whenever any soundness or budget-headroom gate cannot be statically proven.
#[expect(
    clippy::too_many_arguments,
    reason = "internal dirty-closure Phase-O runner receiving precomputed keys, cache context, and mode"
)]
fn try_run_dirty_closure_phase_o(
    part_idx: PartIdx,
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
    cache_ctx: &PhaseOCacheCtx<'_>,
    keys: &PhaseOKeyBundle,
    prev: &CachedPartitionPhaseO,
    own_fn_set: &BTreeSet<JsName>,
    cur_had_declined_or_repr_body: bool,
    mode: &PhaseORunMode,
) -> Option<(PartitionPhaseOOutput, CachedPartitionPhaseO)> {
    let slice = &work.slice;
    let plan = {
        let _prof = crate::profile::scope("phase_o.dirty_plan");
        compute_dirty_closure_plan(
            work,
            cfg,
            cache_ctx,
            keys,
            prev,
            own_fn_set,
            cur_had_declined_or_repr_body,
            mode,
        )
    }?;

    // Full `read_only_callees` at their exact cached post-r0-i0 state are loaded at Boundary A
    // right before `run_inline_devirt_rounds`.
    let (pre_drop_inline_targets, atomic_collapse_scope, mut work_state) = {
        let _prof = crate::profile::scope("phase_o.dirty_setup");
        let read_only_drop_glues: BTreeSet<JsName> = plan
            .read_only_callees
            .iter()
            .filter(|name| is_drop_glue_item(name, cfg.table))
            .cloned()
            .collect();
        let reachable_imports = collect_reachable_dirty_imports(slice, cfg.table, prev, &plan);
        let mut pre_drop_inline_targets = plan.work_set.clone();
        pre_drop_inline_targets.extend(read_only_drop_glues.iter().cloned());
        let narrowed_pre_ro = select_pre_inline_ro_callees(
            &plan,
            prev,
            cfg,
            mode,
            keys.any_type_id,
            &pre_drop_inline_targets,
            &reachable_imports,
        );
        // Append clean `keep_set \ read_only_callees` witnesses AFTER `select_pre_inline_ro_callees`
        // so `drop_inline`'s `collect_sole_caller_vec_drop_callees` marks saturated `Vec` drop glues
        // in `non_drop_refs` without pulling witness bodies into `work_funcs`.
        pre_drop_inline_targets.extend(plan.saturated_vec_drop_witnesses.iter().cloned());

        let mut work_scope: BTreeSet<JsName> = BTreeSet::new();
        let mut atomic_collapse_scope: BTreeSet<JsName> = BTreeSet::new();
        let mut to_clone: Vec<(&JsName, &Result<VerifiedFunc<PreAbi>, Decline>)> = Vec::new();
        for name in &plan.work_set {
            if let Some(res) = cfg.built_funcs.get(name) {
                work_scope.insert(name.clone());
                atomic_collapse_scope.insert(name.clone());
                to_clone.push((name, res));
            }
        }
        let pre_ro_iter: Box<dyn Iterator<Item = &JsName>> = match &narrowed_pre_ro {
            None => Box::new(plan.read_only_callees.iter()),
            Some(narrowed) => Box::new(narrowed.iter()),
        };
        for name in pre_ro_iter {
            if let Some(res) = cfg.built_funcs.get(name) {
                if work_scope.insert(name.clone()) {
                    if read_only_drop_glues.contains(name) {
                        atomic_collapse_scope.insert(name.clone());
                    }
                    to_clone.push((name, res));
                }
            }
        }
        for imp in &reachable_imports {
            if work_scope.contains(imp) || cfg.skip_repr_bodies.contains(imp) {
                continue;
            }
            if let Some(res @ Ok(_)) = cfg.built_funcs.get(imp) {
                work_scope.insert(imp.clone());
                atomic_collapse_scope.insert(imp.clone());
                to_clone.push((imp, res));
            }
        }
        let work_funcs: PreAbiFuncMap = if to_clone.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&to_clone, |&(name, res)| (name.clone(), res.clone()))
                .into_iter()
                .collect()
        } else {
            to_clone
                .into_iter()
                .map(|(name, res)| (name.clone(), res.clone()))
                .collect()
        };

        let work_state = PartitionPhaseOState {
            own_fn_set: plan.work_set.clone(),
            part_scope: work_scope,
            funcs: work_funcs,
            interns: BTreeMap::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
            pre_inline_mutated: BTreeSet::new(),
            ran_pre_inline_prune_invoke: false,
            pre_inline_invoke_modified: false,
        };
        (pre_drop_inline_targets, atomic_collapse_scope, work_state)
    };

    let keep_r0_inline_applied = prev
        .r0_inline_items
        .iter()
        .any(|k| plan.keep_set.contains(k));
    let keep_pre_devirt_applied = prev
        .pre_devirt_items
        .iter()
        .any(|k| plan.keep_set.contains(k));
    let keep_r0_devirt_applied = prev
        .r0_post_devirt_items
        .iter()
        .any(|k| plan.keep_set.contains(k));
    let keep_r0_triggered_r1 = prev
        .r0_trigger_items
        .iter()
        .any(|k| plan.keep_set.contains(k));
    let keep_r1_modified = prev
        .r1_modified_items
        .iter()
        .any(|k| plan.keep_set.contains(k));
    let keep_fmt_touched = prev.fmt_touched.iter().any(|k| plan.keep_set.contains(k));

    let mut inc_ctx = IncrementalInlineCtx {
        prev,
        keep_set: &plan.keep_set,
        read_only_callees: &plan.read_only_callees,
        changed_imports: &plan.changed_imports,
        dirty_seeds: &plan.dirty_seeds,
        reaching_imports: &plan.reaching_imports,
        replay_work_set: &plan.replay_work_set,
        cur_import_jir_deps: &plan.cur_import_jir_deps,
        cur_pre_bytes: &plan.cur_pre_bytes,
        cur_pre_refs: &plan.cur_pre_refs,
        saturated_vec_drop_witnesses: &plan.saturated_vec_drop_witnesses,
        saturated_work_vec_glues: &plan.saturated_work_vec_glues,
        actual_part_bytes: [None, None],
        actual_part_budget: [None, None],
        same_partition_scope: plan.same_partition_scope,
        flags: IncInlineFlags::default()
            .with(IncInlineFlags::BUDGET_REPLAY, plan.budget_replay_mode)
            .with(IncInlineFlags::KEEP_R0_INLINE, keep_r0_inline_applied)
            .with(IncInlineFlags::KEEP_PRE_DEVIRT, keep_pre_devirt_applied)
            .with(IncInlineFlags::KEEP_R0_DEVIRT, keep_r0_devirt_applied)
            .with(IncInlineFlags::KEEP_R0_TRIGGERED_R1, keep_r0_triggered_r1)
            .with(IncInlineFlags::KEEP_R1_MODIFIED, keep_r1_modified),
        round_outcomes: std::array::from_fn(|_| [None, None, None]),
        bail_reason: None,
        budget_replay_fail: None,
    };
    let mut work_capture = Some(InlineCapture::default());

    if !plan.work_set.is_empty() {
        let _prof = crate::profile::scope("phase_o.dirty_run");
        work_state.run_pre_inline_passes(
            slice,
            cfg,
            mode,
            Some(keys.any_type_id),
            Some(&plan.keep_set),
            Some(&pre_drop_inline_targets),
            Some(&atomic_collapse_scope),
            work_capture.as_mut(),
        );
        if devirt_introduced_keep_conflict(&work_state, &plan, slice, cfg, prev, mode.speed_profile)
        {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.pre_devirt_conflict");
            return None;
        }
        work_state.run_inline_devirt_rounds(
            slice,
            cfg,
            mode,
            Some(&mut inc_ctx),
            &mut work_capture,
            Some(&plan.keep_set),
        );
        if let Some(reason) = inc_ctx.bail_reason {
            record_inc_inline_bail_profile(reason, inc_ctx.budget_replay_fail);
            return None;
        }
        if devirt_introduced_keep_conflict(&work_state, &plan, slice, cfg, prev, mode.speed_profile)
        {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.post_devirt_conflict");
            return None;
        }
        if !work_state.run_post_inline_passes(
            cfg,
            mode.passes.ssa_dce(),
            keep_fmt_touched,
            Some((prev, &plan.read_only_callees)),
            work_capture.as_mut(),
        ) {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.ro_post_pass");
            return None;
        }
    }

    if work_state.witnesses_failed > 0 {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.work_witness");
        return None;
    }

    let work_cap = work_capture.unwrap_or_default();
    let actual_part_bytes = inc_ctx.actual_part_bytes;
    let actual_part_budget = inc_ctx.actual_part_budget;
    let work_growth = verify_dirty_closure_post_budget(
        &plan,
        prev,
        &inc_ctx.round_outcomes,
        actual_part_budget,
        &work_cap,
        &work_state.inline_stats,
    )?;

    let round_outcomes = inc_ctx.round_outcomes;
    let _prof_merge = crate::profile::scope("phase_o.merge");
    merge_dirty_closure_phase_o(
        part_idx,
        work,
        cfg,
        cache_ctx,
        keys,
        prev,
        own_fn_set,
        cur_had_declined_or_repr_body,
        mode.speed_profile,
        plan,
        work_state,
        work_cap,
        round_outcomes,
        actual_part_bytes,
        actual_part_budget,
        work_growth,
    )
}

fn merge_budget_trace_for_round(
    prev_trace: Option<&InlineBudgetTrace>,
    inc_outcome: Option<InlineIncrementalOutcome>,
    work_trace: Option<InlineBudgetTrace>,
    keep_set: &BTreeSet<JsName>,
    replay_work_set: &BTreeSet<JsName>,
    new_part_budget: u64,
) -> Option<InlineBudgetTrace> {
    let Some(prev_t) = prev_trace else {
        return work_trace;
    };
    let mut item_level = BTreeMap::new();
    for (name, &lvl) in &prev_t.item_level {
        if !replay_work_set.contains(name) {
            item_level.insert(name.clone(), lvl);
        }
    }
    let mut item_growth_delta = BTreeMap::new();
    let mut keep_total_growth = 0i64;
    for (name, &delta) in &prev_t.item_growth_delta {
        if !replay_work_set.contains(name) && delta > 0 {
            item_growth_delta.insert(name.clone(), delta);
            keep_total_growth += delta;
        }
    }
    let prev_work_growth: i64 = replay_work_set
        .iter()
        .filter_map(|w| prev_t.item_growth_delta.get(w).copied())
        .sum();

    if let Some(out) = inc_outcome {
        for (name, lvl) in out.work_item_levels {
            if lvl > 0 {
                item_level.insert(name, lvl);
            }
        }
        for (name, delta) in out.work_item_growth_delta {
            if delta > 0 {
                item_growth_delta.insert(name, delta);
            }
        }
        let final_growth = keep_total_growth + out.work_growth;
        let post_wave_growth = prev_t
            .post_wave_growth
            .saturating_sub(prev_work_growth)
            .saturating_add(out.work_growth);
        let (item_callees_hash, item_hard_edges_hash, item_fn_ptrs_hash) =
            if !out.merged_level_items.is_empty() {
                let mut ch: BTreeMap<JsName, Hash128> = prev_t
                    .item_callees_hash
                    .iter()
                    .filter(|(k, _)| !replay_work_set.contains(*k))
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                ch.extend(out.work_callees_hash);
                let mut heh: BTreeMap<JsName, Hash128> = prev_t
                    .item_hard_edges_hash
                    .iter()
                    .filter(|(k, _)| !replay_work_set.contains(*k))
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                heh.extend(out.work_hard_edges_hash);
                let mut fph: BTreeMap<JsName, Hash128> = prev_t
                    .item_fn_ptrs_hash
                    .iter()
                    .filter(|(k, _)| !replay_work_set.contains(*k))
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                fph.extend(out.work_fn_ptrs_hash);
                (ch, heh, fph)
            } else {
                (BTreeMap::new(), BTreeMap::new(), BTreeMap::new())
            };
        return Some(InlineBudgetTrace {
            used_waves: prev_t.used_waves,
            budget: new_part_budget,
            level_growth: out.merged_level_growth,
            level_items: out.merged_level_items,
            item_callees_hash,
            item_hard_edges_hash,
            item_fn_ptrs_hash,
            level_max_accepted: out.merged_level_max_accepted,
            level_min_rejected: out.merged_level_min_rejected,
            fixup_max_accepted: out.merged_fixup_max_accepted,
            fixup_min_rejected: out.merged_fixup_min_rejected,
            max_accepted_budget_after: out.max_accepted_budget_after.max(final_growth),
            min_rejected_budget_after: out.min_rejected_budget_after,
            item_level,
            item_growth_delta,
            post_wave_growth,
            final_growth,
            hit_program_budget: prev_t.hit_program_budget || final_growth >= new_part_budget as i64,
            fixup_callers: prev_t.fixup_callers.clone(),
            fixup_shrunk_callees: prev_t.fixup_shrunk_callees.clone(),
        });
    }

    if let Some(wt) = work_trace {
        for (name, lvl) in wt.item_level {
            if replay_work_set.contains(&name) && lvl > 0 {
                item_level.insert(name, lvl);
            }
        }
        let mut work_growth = 0i64;
        for (name, delta) in wt.item_growth_delta {
            if replay_work_set.contains(&name) && delta > 0 {
                item_growth_delta.insert(name, delta);
                work_growth += delta;
            }
        }
        let final_growth = keep_total_growth + work_growth;
        let post_wave_growth = prev_t
            .post_wave_growth
            .saturating_sub(prev_work_growth)
            .saturating_add(wt.post_wave_growth);
        let same_work_growth = work_growth == prev_work_growth;
        let level_growth = if same_work_growth {
            prev_t.level_growth.clone()
        } else {
            vec![(0, post_wave_growth)]
        };
        let keep_shift = (work_growth - prev_work_growth).max(0);
        let max_accepted_budget_after = prev_t
            .max_accepted_budget_after
            .saturating_add(keep_shift)
            .max(
                wt.max_accepted_budget_after
                    .saturating_add(keep_total_growth),
            )
            .max(final_growth);
        let min_rejected_budget_after = prev_t
            .min_rejected_budget_after
            .min(wt.min_rejected_budget_after);
        let (level_max_accepted, level_min_rejected) = if same_work_growth && prev_t.used_waves {
            let mut lmax = prev_t.level_max_accepted.clone();
            for (lvl, m) in wt.level_max_accepted {
                let shifted = m.saturating_add(keep_total_growth);
                lmax.entry(lvl)
                    .and_modify(|cur| *cur = (*cur).max(shifted))
                    .or_insert(shifted);
            }
            let mut lmin = prev_t.level_min_rejected.clone();
            for (lvl, r) in wt.level_min_rejected {
                lmin.entry(lvl)
                    .and_modify(|cur| *cur = (*cur).min(r))
                    .or_insert(r);
            }
            (lmax, lmin)
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };
        let mut fixup_callers: BTreeSet<JsName> = prev_t
            .fixup_callers
            .iter()
            .filter(|n| keep_set.contains(*n))
            .cloned()
            .collect();
        fixup_callers.extend(wt.fixup_callers);
        let mut fixup_shrunk_callees: BTreeSet<JsName> = prev_t
            .fixup_shrunk_callees
            .iter()
            .filter(|n| keep_set.contains(*n))
            .cloned()
            .collect();
        fixup_shrunk_callees.extend(wt.fixup_shrunk_callees);
        return Some(InlineBudgetTrace {
            used_waves: prev_t.used_waves && same_work_growth,
            budget: new_part_budget,
            level_growth,
            level_items: Vec::new(),
            item_callees_hash: BTreeMap::new(),
            item_hard_edges_hash: BTreeMap::new(),
            item_fn_ptrs_hash: BTreeMap::new(),
            level_max_accepted,
            level_min_rejected,
            fixup_max_accepted: prev_t
                .fixup_max_accepted
                .map(|m| m.saturating_add(keep_shift)),
            fixup_min_rejected: prev_t.fixup_min_rejected,
            max_accepted_budget_after,
            min_rejected_budget_after,
            item_level,
            item_growth_delta,
            post_wave_growth,
            final_growth,
            hit_program_budget: prev_t.hit_program_budget || wt.hit_program_budget,
            fixup_callers,
            fixup_shrunk_callees,
        });
    }

    Some(prev_t.clone())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper merging Keep snapshot and fresh Work Phase-O output into next snapshot"
)]
fn merge_dirty_closure_phase_o(
    part_idx: PartIdx,
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
    cache_ctx: &PhaseOCacheCtx<'_>,
    keys: &PhaseOKeyBundle,
    prev: &CachedPartitionPhaseO,
    own_fn_set: &BTreeSet<JsName>,
    cur_had_declined_or_repr_body: bool,
    speed_profile: bool,
    plan: DirtyClosurePlan,
    mut work_state: PartitionPhaseOState,
    mut work_cap: InlineCapture,
    mut round_outcomes: [[Option<InlineIncrementalOutcome>; 3]; 2],
    actual_part_bytes: [Option<u64>; 2],
    actual_part_budget: [Option<u64>; 2],
    work_growth: i64,
) -> Option<(PartitionPhaseOOutput, CachedPartitionPhaseO)> {
    let DirtyClosurePlan {
        work_set,
        keep_set,
        changed_imports,
        replay_work_set,
        cur_item_fn_keys,
        cur_import_fn_keys,
        cur_import_jir_deps,
        cur_ext_dep_keys,
        cur_pre_bytes,
        cur_pre_refs,
        cur_local_referrers,
        part_bytes_full,
        new_part_budget,
        budget_replay_mode,
        ..
    } = plan;

    // Merge `Keep` (from `prev`) + `Work` (fresh) + non-`own_fn_set` offered items (declined /
    // `repr.bodies` excluded from Phase O). Parallelize deep cloning of `keep_set` `VerifiedFunc`s
    // and `OriginTable`s across worker threads.
    let mut merged_interns: BTreeMap<JsName, Arc<Interns>> = BTreeMap::new();
    let mut cached_intern_items: BTreeSet<JsName> = BTreeSet::new();
    let mut merged_summaries: BTreeMap<JsName, ItemSummary> = BTreeMap::new();

    type KeepClonedEntry = (
        JsName,
        Option<Result<VerifiedFunc<PreAbi>, Decline>>,
        Option<OriginTable>,
    );
    let cloned_keep: Vec<KeepClonedEntry> = {
        let _prof = crate::profile::scope("phase_o.merge.keep_clone");
        let keep_vec: Vec<&JsName> = keep_set.iter().collect();
        if keep_vec.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&keep_vec, |&k| {
                let func = prev
                    .funcs
                    .get(k)
                    .map(|res| res.as_ref().map(|a| (**a).clone()).map_err(Clone::clone));
                let orig = prev.origins.get(k).map(|o| (**o).clone());
                (k.clone(), func, orig)
            })
        } else {
            keep_vec
                .iter()
                .map(|&k| {
                    let func = prev
                        .funcs
                        .get(k)
                        .map(|res| res.as_ref().map(|a| (**a).clone()).map_err(Clone::clone));
                    let orig = prev.origins.get(k).map(|o| (**o).clone());
                    (k.clone(), func, orig)
                })
                .collect()
        }
    };

    let _prof_meta = crate::profile::scope("phase_o.merge.meta");
    let mut keep_lookup: LookupSet<&str> = LookupSet::with_capacity(keep_set.len());
    for k in &keep_set {
        keep_lookup.insert(k.as_str());
    }

    let mut merged_funcs: PreAbiFuncMap = BTreeMap::new();
    let mut merged_origins: BTreeMap<JsName, OriginTable> = BTreeMap::new();
    for (k, func_opt, orig_opt) in cloned_keep {
        if let Some(res) = func_opt {
            merged_funcs.insert(k.clone(), res);
        }
        if let Some(orig) = orig_opt {
            merged_origins.insert(k.clone(), orig);
        }
        if let Some(&pool_idx) = prev.item_interns.get(&k) {
            if let Some(arc) = prev.interns_pool.get(pool_idx as usize) {
                merged_interns.insert(k.clone(), Arc::clone(arc));
                cached_intern_items.insert(k.clone());
            }
        }
        if let Some(sum) = prev.summaries.get(&k) {
            merged_summaries.insert(k, sum.clone());
        }
    }
    for name in &work.offered_items {
        if !own_fn_set.contains(name) {
            if let Some(res) = cfg.built_funcs.get(name) {
                merged_funcs.insert(name.clone(), res.clone());
            }
        }
    }
    for w in &work_set {
        if let Some(res) = work_state.funcs.remove(w) {
            merged_funcs.insert(w.clone(), res);
        }
        if let Some(arc) = work_state.interns.remove(w) {
            merged_interns.insert(w.clone(), arc);
        }
        if let Some(orig) = work_state.origins.remove(w) {
            merged_origins.insert(w.clone(), orig);
        }
        if let Some(sum) = work_state.summaries.remove(w) {
            merged_summaries.insert(w.clone(), sum);
        }
    }

    let merge_set = |prev_set: &BTreeSet<JsName>, work_set_part: BTreeSet<JsName>| {
        let mut out: BTreeSet<JsName> = prev_set
            .iter()
            .filter(|n| keep_lookup.contains(n.as_str()))
            .cloned()
            .collect();
        out.extend(work_set_part);
        out
    };

    let dce_items = merge_set(&prev.dce_items, work_state.dce_items);
    let fmt_touched = merge_set(&prev.fmt_touched, work_state.fmt_touched);
    let devirt_items = merge_set(&prev.devirt_stats.items, work_state.devirt_stats.items);
    let devirt_stats = DevirtStats {
        applied: prev
            .devirt_stats
            .applied
            .saturating_add(work_state.devirt_stats.applied),
        items: devirt_items,
        witnesses_recorded: prev
            .devirt_stats
            .witnesses_recorded
            .saturating_add(work_state.devirt_stats.witnesses_recorded),
        witnesses_failed: 0,
    };

    let keep_r1 = if work_set.is_empty() {
        prev.r1_part_budget.is_some()
    } else {
        actual_part_budget[1].is_some()
    };
    let merged_traces: [[Option<InlineBudgetTrace>; 3]; 2] = std::array::from_fn(|r| {
        if r == 1 && !keep_r1 {
            return [None, None, None];
        }
        let round_budget = actual_part_budget[r].unwrap_or_else(|| {
            if r == 0 {
                new_part_budget
            } else {
                prev.r1_part_budget.unwrap_or(new_part_budget)
            }
        });
        std::array::from_fn(|ir| {
            merge_budget_trace_for_round(
                prev.inline_round_traces[r][ir].as_ref(),
                round_outcomes[r][ir].take(),
                work_cap.inline_round_traces[r][ir].take(),
                &keep_set,
                &replay_work_set,
                round_budget,
            )
        })
    });

    let inline_items = merge_set(
        &prev.inline_stats.items,
        work_state.inline_stats.items.clone(),
    );
    let combined_growth = merged_traces
        .iter()
        .flatten()
        .flatten()
        .map(|t| t.final_growth)
        .max()
        .unwrap_or_else(|| {
            if budget_replay_mode {
                prev.inline_growth
            } else {
                prev.inline_growth.saturating_add(work_growth)
            }
        });
    let merged_hit_budget = budget_replay_mode
        || merged_traces
            .iter()
            .flatten()
            .flatten()
            .any(|t| t.hit_program_budget);
    let mut inline_stats = prev.inline_stats.clone();
    inline_stats.merge(work_state.inline_stats);
    inline_stats.items = inline_items;
    inline_stats.hit_program_budget = merged_hit_budget;
    inline_stats.max_round_growth = combined_growth;

    let merged_out = PartitionPhaseOOutput {
        part_idx,
        funcs: merged_funcs,
        interns: merged_interns,
        cached_intern_items,
        origins: merged_origins,
        summaries: merged_summaries,
        inline_stats,
        devirt_stats,
        dce_items,
        fmt_touched,
        witnesses_recorded: prev
            .witnesses_recorded
            .saturating_add(work_state.witnesses_recorded),
        witnesses_failed: 0,
    };

    let mut merged_post_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    for k in &keep_set {
        if let Some(r) = prev
            .item_post_inline_refs
            .get(k)
            .or_else(|| prev.item_pre_inline_refs.get(k))
        {
            merged_post_refs.insert(k.clone(), Arc::clone(r));
        }
    }
    for w in &work_set {
        if let Some(r) = work_cap
            .post_refs
            .get(w)
            .or_else(|| work_cap.pre_refs.get(w))
            .or_else(|| cur_pre_refs.get(w))
        {
            merged_post_refs.insert(w.clone(), Arc::clone(r));
        }
    }
    let mut merged_post_bytes: BTreeMap<JsName, u64> = prev
        .item_post_inline_bytes
        .iter()
        .filter(|(k, _)| keep_lookup.contains(k.as_str()))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    for (w, b) in work_cap.post_bytes {
        if work_set.contains(&w) {
            merged_post_bytes.insert(w, b);
        }
    }
    let mut merged_import_pre_bytes: BTreeMap<JsName, u64> = prev
        .import_pre_inline_bytes
        .iter()
        .filter(|(k, _)| cur_import_fn_keys.contains_key(*k) && !changed_imports.contains(*k))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    for (imp, b) in work_cap.import_pre_bytes {
        if cur_import_fn_keys.contains_key(&imp) {
            merged_import_pre_bytes.insert(imp, b);
        }
    }
    let mut merged_import_r1_bytes: BTreeMap<JsName, u64> = prev
        .import_r1_inline_bytes
        .iter()
        .filter(|(k, _)| cur_import_fn_keys.contains_key(*k) && !changed_imports.contains(*k))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    for (imp, b) in work_cap.import_r1_bytes {
        if cur_import_fn_keys.contains_key(&imp) {
            merged_import_r1_bytes.insert(imp, b);
        }
    }
    let mut merged_devirt_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = prev
        .item_devirt_callees
        .iter()
        .filter(|(k, _)| keep_lookup.contains(k.as_str()))
        .map(|(k, v)| (k.clone(), Arc::clone(v)))
        .collect();
    for (w, callees) in work_cap.devirt_callees {
        if work_set.contains(&w) {
            merged_devirt_callees.insert(w, callees);
        }
    }
    let mut merged_round_direct_callees: [BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2] =
        [BTreeMap::new(), BTreeMap::new()];
    for r in 0..2 {
        for (k, callees) in &prev.item_round_direct_callees[r] {
            if keep_lookup.contains(k.as_str()) {
                merged_round_direct_callees[r].insert(k.clone(), Arc::clone(callees));
            }
        }
        for (w, callees) in std::mem::take(&mut work_cap.round_direct_callees[r]) {
            if work_set.contains(&w) {
                merged_round_direct_callees[r].insert(w, callees);
            }
        }
    }
    let mut merged_inner_round_direct_callees: [[BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2]; 2] =
        std::array::from_fn(|_| [BTreeMap::new(), BTreeMap::new()]);
    for r in 0..2 {
        for ir_idx in 0..2 {
            for (k, callees) in &prev.item_inner_round_direct_callees[r][ir_idx] {
                if keep_lookup.contains(k.as_str()) {
                    merged_inner_round_direct_callees[r][ir_idx]
                        .insert(k.clone(), Arc::clone(callees));
                }
            }
            for (w, callees) in std::mem::take(&mut work_cap.inner_round_direct_callees[r][ir_idx])
            {
                if work_set.contains(&w) {
                    merged_inner_round_direct_callees[r][ir_idx].insert(w, callees);
                }
            }
        }
    }

    let mut merged_pre_bytes: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut merged_pre_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    for k in &keep_set {
        if let Some(&b) = prev.item_pre_inline_bytes.get(k) {
            merged_pre_bytes.insert(k.clone(), b);
        } else if let Some(&b) = cur_pre_bytes.get(k) {
            merged_pre_bytes.insert(k.clone(), b);
        }
        if let Some(r) = prev.item_pre_inline_refs.get(k) {
            merged_pre_refs.insert(k.clone(), Arc::clone(r));
        } else if let Some(r) = cur_pre_refs.get(k) {
            merged_pre_refs.insert(k.clone(), Arc::clone(r));
        }
    }
    for w in &work_set {
        if let Some(&b) = work_cap.pre_bytes.get(w).or_else(|| cur_pre_bytes.get(w)) {
            merged_pre_bytes.insert(w.clone(), b);
        }
        if let Some(r) = work_cap.pre_refs.get(w).or_else(|| cur_pre_refs.get(w)) {
            merged_pre_refs.insert(w.clone(), Arc::clone(r));
        }
    }
    let merged_local_referrers = if !work_cap.local_referrers.is_empty() {
        work_cap.local_referrers
    } else {
        cur_local_referrers
    };
    let merged_r1_local_referrers = if !keep_r1 {
        None
    } else if work_cap.r1_local_referrers.is_some() {
        work_cap.r1_local_referrers
    } else {
        prev.r1_local_referrers.clone()
    };
    let mut merged_inner_round_sole: [[Option<CachedInnerRoundSole>; 2]; 2] =
        std::array::from_fn(|_| [None, None]);
    for r in 0..2 {
        if r == 1 && !keep_r1 {
            continue;
        }
        for ir_idx in 0..2 {
            if work_set.is_empty() {
                merged_inner_round_sole[r][ir_idx] = prev.inner_round_sole[r][ir_idx].clone();
                continue;
            }
            let prev_sole = prev.inner_round_sole[r][ir_idx].as_ref();
            let work_sole = work_cap.inner_round_sole[r][ir_idx].take();
            let mut merged_liveness: BTreeMap<JsName, bool> = BTreeMap::new();
            if let Some(ps) = prev_sole {
                for (k, &live) in &ps.candidate_liveness {
                    if keep_lookup.contains(k.as_str()) {
                        merged_liveness.insert(k.clone(), live);
                    }
                }
            }
            if let Some(mut ws) = work_sole {
                for (w, live) in ws.candidate_liveness {
                    if work_set.contains(&w) {
                        merged_liveness.insert(w, live);
                    }
                }
                if !merged_liveness.is_empty() {
                    ws.candidate_liveness = merged_liveness;
                    merged_inner_round_sole[r][ir_idx] = Some(ws);
                }
            } else if !merged_liveness.is_empty() {
                if let Some(ps) = prev_sole {
                    merged_inner_round_sole[r][ir_idx] = Some(CachedInnerRoundSole {
                        local_referrers: ps.local_referrers.clone(),
                        imported_sole: ps.imported_sole.clone(),
                        candidate_liveness: merged_liveness,
                    });
                }
            }
        }
    }

    let mut merged_r1_pre_bytes: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut merged_r1_post_bytes: BTreeMap<JsName, u64> = BTreeMap::new();
    if keep_r1 {
        for k in &keep_set {
            if let Some(b) = prev_r1_pre_bytes(prev, k) {
                merged_r1_pre_bytes.insert(k.clone(), b);
            }
            if let Some(&b) = prev.item_r1_post_inline_bytes.get(k) {
                merged_r1_post_bytes.insert(k.clone(), b);
            }
        }
        for w in &work_set {
            if let Some(&b) = work_cap.r1_pre_bytes.get(w) {
                merged_r1_pre_bytes.insert(w.clone(), b);
            }
            if let Some(&b) = work_cap.r1_post_bytes.get(w) {
                merged_r1_post_bytes.insert(w.clone(), b);
            }
        }
    }

    let merged_capture = InlineCapture {
        pre_bytes: merged_pre_bytes,
        post_bytes: merged_post_bytes,
        r1_pre_bytes: merged_r1_pre_bytes,
        r1_post_bytes: merged_r1_post_bytes,
        import_pre_bytes: merged_import_pre_bytes,
        import_r1_bytes: merged_import_r1_bytes,
        pre_refs: merged_pre_refs,
        post_refs: merged_post_refs,
        local_referrers: merged_local_referrers,
        r1_local_referrers: merged_r1_local_referrers,
        inner_round_sole: merged_inner_round_sole,
        devirt_callees: merged_devirt_callees,
        pre_devirt_items: merge_set(&prev.pre_devirt_items, work_cap.pre_devirt_items),
        r0_post_devirt_items: merge_set(&prev.r0_post_devirt_items, work_cap.r0_post_devirt_items),
        r0_inline_items: merge_set(&prev.r0_inline_items, work_cap.r0_inline_items),
        r0_trigger_items: merge_set(&prev.r0_trigger_items, work_cap.r0_trigger_items),
        r1_modified_items: if keep_r1 {
            merge_set(&prev.r1_modified_items, work_cap.r1_modified_items)
        } else {
            BTreeSet::new()
        },
        boundary_raw: work_cap.boundary_raw,
        inline_round_traces: merged_traces,
        round_direct_callees: merged_round_direct_callees,
        inner_round_direct_callees: merged_inner_round_direct_callees,
        live_vec_drops: work_cap.live_vec_drops,
        part_bytes: actual_part_bytes[0].unwrap_or(part_bytes_full),
        r1_part_bytes: actual_part_bytes[1],
        r1_part_budget_override: if work_set.is_empty() {
            prev.r1_part_budget
        } else {
            actual_part_budget[1]
        },
        max_site_charge: prev.max_site_charge.max(work_cap.max_site_charge),
        had_multi_round: prev
            .dirty_flags
            .contains(PhaseODirtyFlags::MULTI_ROUND_INLINE)
            || work_cap.had_multi_round,
        ran_pre_inline_prune_invoke: prev
            .dirty_flags
            .contains(PhaseODirtyFlags::PRE_INLINE_PRUNE_INVOKE)
            || work_cap.ran_pre_inline_prune_invoke,
    };

    let precomputed = PrecomputedPhaseOKeys {
        item_fn_keys: cur_item_fn_keys,
        import_fn_keys: cur_import_fn_keys,
        import_jir_deps: cur_import_jir_deps,
        ext_dep_keys: cur_ext_dep_keys,
    };
    drop(_prof_meta);
    let mut next_cached = {
        let _prof = crate::profile::scope("phase_o.cache_build");
        build_cached_phase_o_entry(
            work,
            cfg,
            cache_ctx.pre_o_mutated,
            keys,
            &merged_out,
            own_fn_set,
            merged_capture,
            speed_profile,
            cur_had_declined_or_repr_body,
            Some((prev, &keep_set, precomputed)),
        )
    }?;
    // Preserve our proven tight combined monotonic growth bound across consecutive edits.
    next_cached.inline_growth = combined_growth;
    Some((merged_out, next_cached))
}

fn run_one_partition_phase_o(
    part_idx: PartIdx,
    work: &PartitionWork,
    cfg: &PhaseOConfig<'_>,
) -> PartitionPhaseOOutput {
    let slice = &work.slice;
    let keys = cfg.cache.as_ref().map(|cache_ctx| {
        let _prof = crate::profile::scope("phase_o.keys");
        compute_phase_o_keys(part_idx, work, cfg, cache_ctx)
    });

    if let (Some(cache_ctx), Some(keys)) = (cfg.cache.as_ref(), keys.as_ref()) {
        if let Some(cached) = cache_ctx.cache.get(keys.full_key) {
            if !cached
                .interns_pool
                .iter()
                .any(|u| cache_ctx.fresh_type_index.conflicts_with(u))
            {
                let _prof = crate::profile::scope("phase_o.hit_restore");
                return output_from_cached_phase_o(part_idx, &cached);
            }
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.type_conflict");
        }
    }

    // Scan offered items without cloning `VerifiedFunc` bodies yet so a dirty-closure partial hit
    // never pays to clone and discard every clean `keep_set` body in the partition.
    let mut own_fn_set: BTreeSet<JsName> = BTreeSet::new();
    let mut had_declined_or_repr_body = false;
    for name in &work.offered_items {
        if let Some(res) = cfg.built_funcs.get(name) {
            if cfg.skip_repr_bodies.contains(name) || res.is_err() {
                had_declined_or_repr_body = true;
                continue;
            }
            own_fn_set.insert(name.clone());
        }
    }
    if own_fn_set.is_empty() {
        let mut part_funcs: PreAbiFuncMap = BTreeMap::new();
        for name in &work.offered_items {
            if let Some(res) = cfg.built_funcs.get(name) {
                part_funcs.insert(name.clone(), res.clone());
            }
        }
        return PartitionPhaseOOutput {
            part_idx,
            funcs: part_funcs,
            interns: BTreeMap::new(),
            cached_intern_items: BTreeSet::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
        };
    }

    let passes = PassConfig::from_opts(cfg.env.opts);
    let speed_profile = matches!(
        cfg.env.opts.profile(),
        Some(crate::opts::Profile::ReleaseSpeed)
    );
    let mode = PhaseORunMode {
        passes,
        devirt_config: DevirtConfig {
            ssa_pic: speed_profile && cfg.env.devirt_policy.allows_whole_program(),
        },
        speed_profile,
    };

    if let (Some(cache_ctx), Some(keys)) = (cfg.cache.as_ref(), keys.as_ref()) {
        if let Some(prev) = cache_ctx.cache.get_latest_for_partition(&slice.partition) {
            if prev
                .interns_pool
                .iter()
                .any(|u| cache_ctx.fresh_type_index.conflicts_with(u))
            {
                crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.type_conflict");
            } else if let Some((merged_out, next_cached)) = try_run_dirty_closure_phase_o(
                part_idx,
                work,
                cfg,
                cache_ctx,
                keys,
                &prev,
                &own_fn_set,
                had_declined_or_repr_body,
                &mode,
            ) {
                cache_ctx.cache.record_partial_hit();
                cache_ctx.cache.insert(
                    slice.partition.clone(),
                    keys.full_key,
                    Arc::new(next_cached),
                );
                return merged_out;
            }
        } else {
            crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.no_prev");
        }
    }

    // Full Phase O fallback: clone offered items + `inline_imports` (in parallel for large
    // partitions) and hold `skip_repr_bodies` separately to restore after Phase O completes.
    let mut excluded_repr_funcs: PreAbiFuncMap = BTreeMap::new();
    let mut part_scope: BTreeSet<JsName> = own_fn_set.clone();
    let mut to_clone: Vec<(&JsName, &Result<VerifiedFunc<PreAbi>, Decline>)> =
        Vec::with_capacity(work.offered_items.len() + slice.inline_imports.len());
    for name in &work.offered_items {
        if let Some(res) = cfg.built_funcs.get(name) {
            if cfg.skip_repr_bodies.contains(name) {
                excluded_repr_funcs.insert(name.clone(), res.clone());
                continue;
            }
            to_clone.push((name, res));
        }
    }
    for imp in &slice.inline_imports {
        if own_fn_set.contains(imp) || cfg.skip_repr_bodies.contains(imp) {
            continue;
        }
        if let Some(res @ Ok(_)) = cfg.built_funcs.get(imp) {
            part_scope.insert(imp.clone());
            to_clone.push((imp, res));
        }
    }
    let part_funcs: PreAbiFuncMap = if to_clone.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&to_clone, |&(name, res)| (name.clone(), res.clone()))
            .into_iter()
            .collect()
    } else {
        to_clone
            .into_iter()
            .map(|(name, res)| (name.clone(), res.clone()))
            .collect()
    };

    let mut state = PartitionPhaseOState {
        own_fn_set: own_fn_set.clone(),
        part_scope,
        funcs: part_funcs,
        interns: BTreeMap::new(),
        origins: BTreeMap::new(),
        summaries: BTreeMap::new(),
        inline_stats: InlineStats::default(),
        devirt_stats: DevirtStats::default(),
        dce_items: BTreeSet::new(),
        fmt_touched: BTreeSet::new(),
        witnesses_recorded: 0,
        witnesses_failed: 0,
        pre_inline_mutated: BTreeSet::new(),
        ran_pre_inline_prune_invoke: false,
        pre_inline_invoke_modified: false,
    };

    let mut capture = cfg.cache.as_ref().map(|_| InlineCapture::default());
    state.run_pre_inline_passes(
        slice,
        cfg,
        &mode,
        keys.as_ref().map(|k| k.any_type_id),
        None,
        None,
        None,
        capture.as_mut(),
    );
    state.run_inline_devirt_rounds(slice, cfg, &mode, None, &mut capture, None);
    let post_ok =
        state.run_post_inline_passes(cfg, mode.passes.ssa_dce(), false, None, capture.as_mut());
    debug_assert!(post_ok, "full run_post_inline_passes never fails closed");

    // Discard read-only `inline_imports` clones: retain ONLY this partition's own offered items,
    // restoring any excluded `repr.bodies` entries so ownership stays complete.
    let offered_set: BTreeSet<&JsName> = work.offered_items.iter().collect();
    state.funcs.retain(|name, _| offered_set.contains(name));
    state.funcs.extend(excluded_repr_funcs);
    state.interns.retain(|name, _| offered_set.contains(name));
    state.origins.retain(|name, _| offered_set.contains(name));
    state.summaries.retain(|name, _| offered_set.contains(name));

    let out = PartitionPhaseOOutput {
        part_idx,
        funcs: state.funcs,
        interns: state.interns,
        cached_intern_items: BTreeSet::new(),
        origins: state.origins,
        summaries: state.summaries,
        inline_stats: state.inline_stats,
        devirt_stats: state.devirt_stats,
        dce_items: state.dce_items,
        fmt_touched: state.fmt_touched,
        witnesses_recorded: state.witnesses_recorded,
        witnesses_failed: state.witnesses_failed,
    };

    if let (Some(cache_ctx), Some(keys)) = (cfg.cache.as_ref(), keys.as_ref()) {
        let cached = {
            let _prof = crate::profile::scope("phase_o.cache_build");
            build_cached_phase_o_entry(
                work,
                cfg,
                cache_ctx.pre_o_mutated,
                keys,
                &out,
                &own_fn_set,
                capture.unwrap_or_default(),
                mode.speed_profile,
                had_declined_or_repr_body,
                None,
            )
        };
        if let Some(cached) = cached {
            cache_ctx
                .cache
                .insert(slice.partition.clone(), keys.full_key, Arc::new(cached));
        }
    }

    out
}

pub(super) fn build_part_interns_map<'a>(
    scope: &BTreeSet<JsName>,
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: &'a BTreeMap<JsName, Arc<Interns>>,
) -> BTreeMap<JsName, &'a Interns> {
    scope
        .iter()
        .filter_map(|name| {
            let interns = part_interns
                .get(name)
                .map(Arc::as_ref)
                .or_else(|| table.get(name)?.jir.interns())?;
            Some((name.clone(), interns))
        })
        .collect()
}

pub(super) fn light_interns_shell(
    item: &LinkItem,
    override_interns: Option<&Arc<Interns>>,
) -> LinkItem {
    let jir = match (override_interns, &item.jir) {
        (
            Some(arc),
            LinkJir::Decoded { summary, .. }
            | LinkJir::EvictedFn { summary, .. }
            | LinkJir::Encoded { summary, .. }
            | LinkJir::SummaryOnly { summary, .. },
        ) => LinkJir::SummaryOnly {
            summary: summary.clone(),
            linked_interns: Some(Arc::clone(arc)),
        },
        (
            None,
            LinkJir::Decoded {
                summary,
                object: Some(obj),
                linked_interns,
                ..
            }
            | LinkJir::EvictedFn {
                summary,
                object: obj,
                linked_interns,
                ..
            },
        ) => LinkJir::Encoded {
            summary: summary.clone(),
            object: Arc::clone(obj),
            linked_interns: linked_interns.clone(),
        },
        (
            None,
            LinkJir::Decoded {
                summary,
                object: None,
                linked_interns,
                ..
            },
        ) => LinkJir::SummaryOnly {
            summary: summary.clone(),
            linked_interns: linked_interns.clone(),
        },
        (
            None,
            LinkJir::Encoded {
                summary,
                object,
                linked_interns,
            },
        ) => LinkJir::Encoded {
            summary: summary.clone(),
            object: Arc::clone(object),
            linked_interns: linked_interns.clone(),
        },
        (
            None,
            LinkJir::SummaryOnly {
                summary,
                linked_interns,
            },
        ) => LinkJir::SummaryOnly {
            summary: summary.clone(),
            linked_interns: linked_interns.clone(),
        },
        (_, LinkJir::Synthesized) => LinkJir::Synthesized,
    };
    LinkItem {
        name: item.name.clone(),
        kind: item.kind,
        js: String::new(),
        refs: item.refs.clone(),
        zombies: item.zombies.clone(),
        linkage: item.linkage.clone(),
        debug_path: item.debug_path.clone(),
        crate_name: item.crate_name.clone(),
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: item.allocator_provider,
        synthesized: item.synthesized.clone(),
        jir,
    }
}

pub(super) fn fresh_sentinel_name(base: &str, avoid: &BTreeMap<JsName, LinkItem>) -> JsName {
    let mut candidate = JsName::new(base.to_owned());
    let mut seq = 0u32;
    while avoid.contains_key(&candidate) {
        seq += 1;
        candidate = JsName::new(format!("{base}_{seq}"));
    }
    candidate
}

/// Runs `opt::prune_invoke::run_checked` strictly over one partition's `part_funcs`, injecting
/// conservative open-world sentinels so indirect calls, virtual calls, dynamic drops, custom
/// allocators, and whole-program unwinding panics stay 100% sound and partition-independent.
pub(super) fn run_partition_prune_invoke(
    table: &BTreeMap<JsName, LinkItem>,
    part_scope: &BTreeSet<JsName>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    track_panic_unwind: bool,
    has_custom_allocator: bool,
    roots: &[String],
) -> crate::opt::prune_invoke::PruneInvokeStats {
    let mut prune_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut prune_live: BTreeSet<JsName> = BTreeSet::new();

    for name in part_scope {
        let Some(item) = table.get(name) else {
            continue;
        };
        let is_panic_impl =
            item.kind == ItemKind::Fn && item.jir.semantic() == Some(BodySemantic::PanicImpl);
        let entry = if is_panic_impl {
            let mut cloned = item.clone();
            if let Some(arc) = part_interns.get(name) {
                cloned.jir.use_shared_interns(Arc::clone(arc));
            }
            cloned
        } else {
            light_interns_shell(item, part_interns.get(name))
        };
        prune_table.insert(name.clone(), entry);
        prune_live.insert(name.clone());
    }

    // Open-world sentinels force `IndirectScope::Unbounded` and `VtableScope::Unknown`, making
    // `prune_invoke` unconditionally independent of sibling partitions.
    let open_fn = fresh_sentinel_name("$__thin_lto_open_fn", &prune_table);
    prune_table.insert(
        open_fn.clone(),
        LinkItem {
            name: open_fn.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "thin_lto open fn sentinel".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: if has_custom_allocator {
                AllocatorProvider::Custom
            } else {
                AllocatorProvider::Unknown
            },
            jir: LinkJir::Synthesized,
        },
    );
    prune_live.insert(open_fn);

    let open_vtable = fresh_sentinel_name("$__thin_lto_open_vtable", &prune_table);
    prune_table.insert(
        open_vtable.clone(),
        LinkItem {
            name: open_vtable.clone(),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "thin_lto open vtable sentinel".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::Synthesized,
        },
    );
    prune_live.insert(open_vtable);

    if track_panic_unwind {
        let panic_name = fresh_sentinel_name("$__thin_lto_unwinding_panic", &prune_table);
        let summary = ItemSummary::synthetic_available(panic_name.clone(), None);
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: u64::MAX - 3,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::PanicImpl,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
        });
        prune_table.insert(
            panic_name.clone(),
            LinkItem {
                name: panic_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::from([JsName::new(ShimHelper::JsPanicError.js_name().to_owned())]),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "thin_lto unwinding panic sentinel".to_owned(),
                crate_name: "generated".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir: LinkJir::Decoded {
                    summary: std::sync::Arc::new(summary),
                    object: None,
                    linked_interns: None,
                    body: Box::new(body),
                    origins: None,
                },
            },
        );
        prune_live.insert(panic_name);
    }

    crate::opt::prune_invoke::run_checked(&prune_table, part_funcs, &prune_live, roots)
}

/// Collapses single-threaded atomic `Ordering` switches across `part_scope` before inlining
/// (matching monolithic `o_group.rs::run_pre_inline_atomic_switch_collapse`).
pub(super) fn run_partition_pre_atomic_switch_collapse(
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> (BTreeSet<JsName>, u32, u32) {
    let check_witnesses = crate::opt::witness::enabled();
    let mut modified = BTreeSet::new();
    let mut witnesses_recorded = 0u32;
    let mut witnesses_failed = 0u32;
    for name in part_scope {
        let Some(Ok(func)) = part_funcs.get(name) else {
            continue;
        };
        let Some(interns) = part_interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| table.get(name).and_then(|it| it.jir.interns()))
        else {
            continue;
        };
        if !crate::opt::dce::func_has_switch_and_atomic_intrinsic(func.as_func(), interns) {
            continue;
        }
        let mut witnesses = Vec::new();
        let Ok((verified, Ok(()), _)) = func.clone().try_pass_tracked_with_interns(interns, |fm| {
            if crate::opt::dce::pre_inline_collapse_atomic_switches(
                fm.raw_mut(),
                &interns.types,
                interns,
                &mut witnesses,
            ) {
                Ok(())
            } else {
                Err(())
            }
        }) else {
            continue;
        };
        witnesses_recorded += witnesses.len() as u32;
        if check_witnesses && !witnesses.is_empty() {
            if let Err(err) = crate::opt::witness::check_closed(&witnesses, &interns.types) {
                if crate::opt::witness::strict_zero_failures() {
                    eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                }
                witnesses_failed += 1;
                continue;
            }
        }
        modified.insert(name.clone());
        part_funcs.insert(name.clone(), Ok(verified));
    }
    (modified, witnesses_recorded, witnesses_failed)
}

/// Simplifies compact multi-block `#[inline(always)]` wrappers across `part_scope` (including
/// read-only `inline_imports` clones) before inlining, collapsing redundant MIR `Goto` chains so
/// ThinLTO inliner cost probes match monolithic post-DCE sizes (e.g. straight-line host-extern
/// forwarding wrappers such as `Object.assign(b, a); return b`).
pub(super) fn run_partition_pre_simplify_compact_inline_always_wrappers(
    part_scope: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    part_funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> (BTreeSet<JsName>, u32, u32) {
    const MAX_BLOCKS: usize = 16;
    const MAX_OPS: usize = 64;

    let no_constant_params = !crate::opt::pass_config::JirPassMask::from_env()
        .contains(crate::opt::pass_config::JirPass::Constprop);
    let check_witnesses = crate::opt::witness::enabled();
    let dce_options = crate::opt::dce::Options {
        no_constant_params,
        no_deletions: false,
        pure_call: None,
    };
    let mut modified = BTreeSet::new();
    let mut witnesses_recorded = 0u32;
    let mut witnesses_failed = 0u32;
    for name in part_scope {
        let Some(Ok(func)) = part_funcs.get(name) else {
            continue;
        };
        let raw = func.as_func();
        if !raw.sig.abi.inline.is_always()
            || raw.blocks.len() <= 1
            || raw.blocks.len() > MAX_BLOCKS
            || raw.has_invoke()
            || raw.blocks.iter().map(|b| b.op_count()).sum::<usize>() > MAX_OPS
        {
            continue;
        }
        let Some(interns) = part_interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| table.get(name).and_then(|it| it.jir.interns()))
        else {
            continue;
        };
        let mut witnesses = Vec::new();
        let blocks_before = raw.blocks.len();
        let Ok((verified, changed, _)) =
            func.clone().try_pass_tracked_with_interns(interns, |fm| {
                crate::opt::cfg::collapse_forwarders(fm.raw_mut());
                let dce_changed = crate::opt::dce::run_tracked_with_interns(
                    fm,
                    &interns.types,
                    interns,
                    &dce_options,
                    &mut witnesses,
                );
                dce_changed || fm.as_func().blocks.len() != blocks_before
            })
        else {
            continue;
        };
        if !changed {
            continue;
        }
        witnesses_recorded += witnesses.len() as u32;
        if check_witnesses && !witnesses.is_empty() {
            if let Err(err) = crate::opt::witness::check_closed(&witnesses, &interns.types) {
                if crate::opt::witness::strict_zero_failures() {
                    eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                }
                witnesses_failed += 1;
                continue;
            }
        }
        modified.insert(name.clone());
        part_funcs.insert(name.clone(), Ok(verified));
    }
    (modified, witnesses_recorded, witnesses_failed)
}

fn func_has_devirt_site(func: &Func) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Virtual { .. } | RCallee::Indirect { .. },
                    ..
                } | OpKind::Drop {
                    glue: DropGlue::Dynamic,
                    ..
                }
            )
        })
    })
}

fn any_own_devirt_site(own_fn_set: &BTreeSet<JsName>, part_funcs: &PreAbiFuncMap) -> bool {
    own_fn_set.iter().any(|name| {
        part_funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .is_some_and(|f| func_has_devirt_site(f.as_func()))
    })
}

/// Runs `devirtualize::run_with_world_and_config` strictly on `own_fn_set` using
/// `slice.relevant_cha`, temporarily exposing CHA/PIC target method and drop-glue signatures
/// (and, during dirty-closure incremental runs, candidate `keep_set` targets of local vtables or
/// function-pointer constants) and removing non-scope targets immediately afterwards so downstream
/// inlining never touches targets outside `part_scope`.
fn run_partition_devirt(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    config: DevirtConfig,
    state: &mut PartitionPhaseOState,
    extra_keep_set: Option<&BTreeSet<JsName>>,
) -> DevirtStats {
    if !any_own_devirt_site(&state.own_fn_set, &state.funcs) {
        return DevirtStats::default();
    }
    let table = cfg.table;
    let built_funcs = cfg.built_funcs;
    let vtables = cfg.env.vtables;
    let own_fn_set = &state.own_fn_set;
    let part_scope = &state.part_scope;
    let part_funcs = &mut state.funcs;
    let part_interns = &mut state.interns;
    let mut devirt_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for name in part_scope {
        if let Some(item) = table.get(name) {
            devirt_items.insert(
                name.clone(),
                light_interns_shell(item, part_interns.get(name)),
            );
        }
    }

    let relevant_vtables = || {
        slice
            .relevant_cha
            .values()
            .filter_map(|t| t.vtables().map(|(vts, _)| vts))
            .flatten()
    };

    // Include decoded vtables from `slice.items`, `slice.external_deps`, direct refs of
    // `slice.inline_imports` (post-inline devirt), and `slice.relevant_cha`.
    for vname in slice
        .items
        .iter()
        .chain(slice.external_deps.iter())
        .chain(relevant_vtables())
    {
        if devirt_items.contains_key(vname) {
            continue;
        }
        if let Some(item) = table.get(vname) {
            if item.kind == ItemKind::Vtable {
                devirt_items.insert(vname.clone(), item.clone());
            }
        }
    }
    for imp in &slice.inline_imports {
        let Some(imp_item) = table.get(imp) else {
            continue;
        };
        for dep in &imp_item.refs {
            if devirt_items.contains_key(dep) {
                continue;
            }
            if let Some(item) = table.get(dep) {
                if item.kind == ItemKind::Vtable {
                    devirt_items.insert(dep.clone(), item.clone());
                }
            }
        }
    }

    // Temporarily expose CHA/PIC vtable method and drop-glue `Func`s (for signature alignment
    // checks only) and record which ones are outside `part_scope` so we remove them immediately
    // after devirt.
    let mut temp_cha_targets: Vec<JsName> = Vec::new();
    for vtable_name in relevant_vtables() {
        let Some(vtable_item) = devirt_items.get(vtable_name) else {
            continue;
        };
        let Some(vtable_body) = vtable_item.jir.body().and_then(Body::as_vtable) else {
            continue;
        };
        let Some(vtable_interns) = vtable_item.jir.interns() else {
            continue;
        };
        let mut target_names: Vec<JsName> = Vec::new();
        for method in &vtable_body.methods {
            if let mires_object::jir::semantic::VtableMethod::Method(target) = method {
                if let Some(sym) = vtable_interns.str(target.link_name) {
                    target_names.push(JsName::new(sym.to_owned()));
                }
            }
        }
        if let Some(drop_ref) = vtable_body.drop_in_place {
            if let Some(sym) = vtable_interns.str(drop_ref.link_name) {
                target_names.push(JsName::new(sym.to_owned()));
            }
        }
        for target_name in target_names {
            if !devirt_items.contains_key(&target_name) {
                if let Some(item) = table.get(&target_name) {
                    devirt_items.insert(
                        target_name.clone(),
                        light_interns_shell(item, part_interns.get(&target_name)),
                    );
                }
            }
            if !part_funcs.contains_key(&target_name) {
                if let Some(Ok(func)) = built_funcs.get(&target_name) {
                    part_funcs.insert(target_name.clone(), Ok(func.clone()));
                    temp_cha_targets.push(target_name);
                }
            }
        }
    }

    // During dirty-closure runs where `own_fn_set` (`work_set`) contains a virtual/indirect call
    // or dynamic drop, temporarily expose any `keep_set` targets referenced by loaded vtables or
    // `work_set` function-pointer constants (plus 1-hop `VTableShim` forwarding callees) so
    // `devirtualize` sees the exact same signatures as a full-partition run.
    if let Some(keep_set) = extra_keep_set {
        let any_devirt_site = own_fn_set.iter().any(|name| {
            part_funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|f| func_has_devirt_site(f.as_func()))
        });
        if any_devirt_site {
            let mut keep_targets: BTreeSet<JsName> = BTreeSet::new();
            for item in devirt_items.values() {
                if item.kind != ItemKind::Vtable {
                    continue;
                }
                let (Some(vt_body), Some(vt_interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) else {
                    continue;
                };
                for method in &vt_body.methods {
                    if let mires_object::jir::semantic::VtableMethod::Method(target) = method {
                        if let Some(sym) = vt_interns.str(target.link_name) {
                            if keep_set.contains(sym) {
                                keep_targets.insert(JsName::new(sym.to_owned()));
                            }
                        }
                    }
                }
                if let Some(drop_ref) = vt_body.drop_in_place {
                    if let Some(sym) = vt_interns.str(drop_ref.link_name) {
                        if keep_set.contains(sym) {
                            keep_targets.insert(JsName::new(sym.to_owned()));
                        }
                    }
                }
            }
            for w in own_fn_set {
                let Some(Ok(vf)) = part_funcs.get(w) else {
                    continue;
                };
                let Some(interns) = part_interns
                    .get(w)
                    .map(Arc::as_ref)
                    .or_else(|| table.get(w).and_then(|it| it.jir.interns()))
                else {
                    continue;
                };
                for block in &vf.as_func().blocks {
                    for op in block.all_ops() {
                        if let OpKind::Const(tree) = &op.kind {
                            crate::analysis::std_index::visit_const_fn_names(
                                tree,
                                interns,
                                &mut |sym| {
                                    if keep_set.contains(sym) {
                                        keep_targets.insert(JsName::new(sym.to_owned()));
                                    }
                                },
                            );
                        }
                    }
                }
            }
            // Follow 1-hop direct callees of single-block `VTableShim` targets in `keep_set`.
            let mut shim_extra: Vec<JsName> = Vec::new();
            for target_name in &keep_targets {
                let (Some(Ok(vf)), Some(interns)) = (
                    built_funcs.get(target_name),
                    table.get(target_name).and_then(|it| it.jir.interns()),
                ) else {
                    continue;
                };
                if vf.as_func().blocks.len() != 1 {
                    continue;
                }
                for op in vf.as_func().blocks[RBlockId(0)].all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        if let Some(sym) = interns.str(*link_name) {
                            if keep_set.contains(sym) && !keep_targets.contains(sym) {
                                shim_extra.push(JsName::new(sym.to_owned()));
                            }
                        }
                    }
                }
            }
            keep_targets.extend(shim_extra);
            for target_name in keep_targets {
                if !devirt_items.contains_key(&target_name) {
                    if let Some(item) = table.get(&target_name) {
                        devirt_items.insert(
                            target_name.clone(),
                            light_interns_shell(item, part_interns.get(&target_name)),
                        );
                    }
                }
                if !part_funcs.contains_key(&target_name) {
                    if let Some(Ok(func)) = built_funcs.get(&target_name) {
                        part_funcs.insert(target_name.clone(), Ok(func.clone()));
                        temp_cha_targets.push(target_name);
                    }
                }
            }
        }
    }

    let world = if cfg.env.devirt_policy.allows_whole_program() {
        WorldClosure::from_cha_targets(slice.relevant_cha.clone())
    } else {
        WorldClosure::Open
    };
    let stats = crate::opt::devirtualize::run_with_world_and_config(
        part_funcs,
        &mut devirt_items,
        vtables,
        &world,
        Some(own_fn_set),
        config,
    );

    // Strip temporary CHA targets immediately so they can never be inlined if not in `inline_imports`.
    for temp in temp_cha_targets {
        part_funcs.remove(&temp);
    }

    // Capture any updated `Arc<Interns>` for modified own functions.
    for name in &stats.items {
        if !own_fn_set.contains(name) {
            continue;
        }
        if let Some(item) = devirt_items.get(name) {
            match &item.jir {
                LinkJir::SummaryOnly {
                    linked_interns: Some(arc),
                    ..
                }
                | LinkJir::Encoded {
                    linked_interns: Some(arc),
                    ..
                }
                | LinkJir::Decoded {
                    linked_interns: Some(arc),
                    ..
                }
                | LinkJir::EvictedFn {
                    linked_interns: Some(arc),
                    ..
                } => {
                    part_interns.insert(name.clone(), Arc::clone(arc));
                }
                _ => {}
            }
        }
    }

    stats
}

pub(super) fn compute_live_partition_items<S: std::borrow::Borrow<BTreeSet<JsName>>>(
    slice: &ThinLtoPartitionSlice,
    own_refs: &BTreeMap<JsName, S>,
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    if slice.local_only_callees.is_empty() {
        return slice.items.iter().cloned().collect();
    }
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for item_name in &slice.items {
        if !slice.local_only_callees.contains(item_name) && live.insert(item_name.clone()) {
            queue.push_back(item_name.clone());
        }
    }
    while let Some(cur) = queue.pop_front() {
        let refs_iter: Box<dyn Iterator<Item = &JsName>> = if let Some(refs) = own_refs.get(&cur) {
            Box::new(refs.borrow().iter())
        } else if let Some(item) = table.get(&cur) {
            Box::new(item.refs.iter())
        } else {
            continue;
        };
        for target in refs_iter {
            if slice.local_only_callees.contains(target) && live.insert(target.clone()) {
                queue.push_back(target.clone());
            }
        }
    }
    live
}

pub(super) fn compute_partition_sole_maps<S: std::borrow::Borrow<BTreeSet<JsName>>>(
    slice: &ThinLtoPartitionSlice,
    own_refs: &BTreeMap<JsName, S>,
    table: &BTreeMap<JsName, LinkItem>,
    live_items: Option<&BTreeSet<JsName>>,
) -> (BTreeMap<JsName, Option<JsName>>, BTreeMap<JsName, JsName>) {
    let track_local = !slice.local_only_callees.is_empty();
    let track_imported = live_items.is_some() && !slice.imported_sole_callers.is_empty();
    let mut local_referrers_fast: LookupMap<&str, Option<&JsName>> = LookupMap::default();
    let mut live_imp_refs_fast: LookupMap<&str, Option<&JsName>> = LookupMap::default();

    if track_local || track_imported {
        let mut local_set: LookupSet<&str> = LookupSet::with_capacity(if track_local {
            slice.local_only_callees.len()
        } else {
            0
        });
        if track_local {
            for c in &slice.local_only_callees {
                local_set.insert(c.as_str());
            }
        }
        let mut imported_set: LookupSet<&str> = LookupSet::with_capacity(if track_imported {
            slice.imported_sole_callers.len()
        } else {
            0
        });
        if track_imported {
            for c in slice.imported_sole_callers.keys() {
                imported_set.insert(c.as_str());
            }
        }
        for item_name in &slice.items {
            if live_items.is_some_and(|live| !live.contains(item_name)) {
                continue;
            }
            let refs_iter: Box<dyn Iterator<Item = &JsName>> =
                if let Some(refs) = own_refs.get(item_name) {
                    Box::new(refs.borrow().iter())
                } else if let Some(item) = table.get(item_name) {
                    Box::new(item.refs.iter())
                } else {
                    continue;
                };
            for target in refs_iter {
                if target == item_name {
                    continue;
                }
                let t = target.as_str();
                if track_local && local_set.contains(t) {
                    if let Some(slot) = local_referrers_fast.get_mut(t) {
                        if *slot != Some(item_name) {
                            *slot = None;
                        }
                    } else if let Some(key) = slice.local_only_callees.get(t) {
                        local_referrers_fast.insert(key.as_str(), Some(item_name));
                    }
                }
                if track_imported && imported_set.contains(t) {
                    if let Some(slot) = live_imp_refs_fast.get_mut(t) {
                        if *slot != Some(item_name) {
                            *slot = None;
                        }
                    } else if let Some((key, _)) = slice.imported_sole_callers.get_key_value(t) {
                        live_imp_refs_fast.insert(key.as_str(), Some(item_name));
                    }
                }
            }
        }
    }

    let mut local_referrers: BTreeMap<JsName, Option<JsName>> = BTreeMap::new();
    if track_local {
        for c in &slice.local_only_callees {
            if let Some(&owner) = local_referrers_fast.get(c.as_str()) {
                local_referrers.insert(c.clone(), owner.cloned());
            }
        }
    }

    let imported_sole = match live_items {
        None => slice.imported_sole_callers.clone(),
        Some(live) => {
            let mut eff = BTreeMap::new();
            for (callee, orig_owner) in &slice.imported_sole_callers {
                if live.contains(orig_owner) {
                    match live_imp_refs_fast.get(callee.as_str()) {
                        None => {
                            eff.insert(callee.clone(), orig_owner.clone());
                        }
                        Some(Some(only)) if *only == orig_owner => {
                            eff.insert(callee.clone(), orig_owner.clone());
                        }
                        _ => {}
                    }
                } else if let Some(Some(only)) = live_imp_refs_fast.get(callee.as_str()) {
                    eff.insert(callee.clone(), (*only).clone());
                }
            }
            eff
        }
    };

    (local_referrers, imported_sole)
}

pub(super) fn direct_import_calls(
    func: &Func,
    interns: &Interns,
    inline_imports: &BTreeSet<JsName>,
    own_fn_set: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut calls = BTreeSet::new();
    if func.blocks.is_empty() || inline_imports.is_empty() {
        return calls;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(block_id) = stack.pop() {
        let block = &func.blocks[block_id];
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = &op.kind
            {
                if let Some(callee) = interns.str(*link_name) {
                    if inline_imports.contains(callee) && !own_fn_set.contains(callee) {
                        calls.insert(JsName::new(callee.to_owned()));
                    }
                }
            }
        }
        block.term.for_each_succ(|succ| {
            let idx = succ.index();
            if idx < visited.len() && !visited[idx] {
                visited[idx] = true;
                stack.push(succ);
            }
        });
    }
    calls
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper recording pre-inline capture metrics and proven single-site charge bound"
)]
fn record_inline_capture_pre_metrics(
    cap: &mut InlineCapture,
    slice: &ThinLtoPartitionSlice,
    own_fn_set: &BTreeSet<JsName>,
    graph: &callgraph::Callgraph,
    sizes: &BTreeMap<JsName, u64>,
    own_refs: &BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    local_referrers: &BTreeMap<JsName, Option<JsName>>,
    imported_sole: &BTreeMap<JsName, JsName>,
    part_bytes: u64,
    speed_profile: bool,
) {
    cap.part_bytes = part_bytes;
    cap.local_referrers = local_referrers.clone();
    for name in own_fn_set {
        if let Some(&b) = sizes.get(name) {
            cap.pre_bytes.insert(name.clone(), b);
        }
        if let Some(r) = own_refs.get(name) {
            cap.pre_refs.insert(name.clone(), Arc::clone(r));
        }
    }
    // Proven upper bound on single-site `CostModel::growth` charge:
    // - `SpeedFirst`: sole-caller sites have `net <= 256`; non-sole called callees have
    //   `charge <= callee_bytes + 256`.
    // - `SizeFirst`: `effective_callee_bytes == callee_bytes`, so sole-caller sites have
    //   `net = delta - callee_bytes <= 0` (`charge == 0`); non-sole called callees have
    //   `charge <= callee_bytes.max(24)`.
    let mut called_by_own: BTreeSet<&JsName> = BTreeSet::new();
    for caller in own_fn_set {
        if let Some(callees) = graph.callees.get(caller) {
            called_by_own.extend(callees.iter());
        }
    }
    let mut max_charge: i64 = if speed_profile { 256 } else { 0 };
    for (callee, &callee_bytes) in sizes {
        if !called_by_own.contains(callee) {
            continue;
        }
        let is_sole_callee = (slice.local_only_callees.contains(callee)
            && local_referrers
                .get(callee)
                .and_then(Option::as_ref)
                .is_some())
            || imported_sole.contains_key(callee);
        if !is_sole_callee {
            let bound = if speed_profile {
                (callee_bytes.min(131_072) as i64).saturating_add(256)
            } else {
                (callee_bytes.min(131_072) as i64).max(24)
            };
            max_charge = max_charge.max(bound);
        }
    }
    cap.max_site_charge = cap.max_site_charge.max(max_charge);
}

fn find_next_round_import_callers(
    recheck: &BTreeSet<JsName>,
    own_fn_set: &BTreeSet<JsName>,
    changed_items: &BTreeSet<JsName>,
    part_funcs: &PreAbiFuncMap,
    interns_map: &BTreeMap<JsName, &Interns>,
    inline_imports: &BTreeSet<JsName>,
    seen_import_calls: &mut BTreeMap<JsName, BTreeSet<JsName>>,
) -> Vec<JsName> {
    let mut next_candidates: Vec<JsName> = Vec::new();
    for caller in recheck {
        if !own_fn_set.contains(caller) || !changed_items.contains(caller) {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (part_funcs.get(caller), interns_map.get(caller))
        else {
            continue;
        };
        let new_calls = direct_import_calls(func.as_func(), interns, inline_imports, own_fn_set);
        if new_calls.is_empty() {
            continue;
        }
        let prev = seen_import_calls.get(caller);
        let exposed_new_import_call = new_calls
            .iter()
            .any(|target| prev.is_none_or(|old| !old.contains(target)));
        if exposed_new_import_call {
            seen_import_calls
                .entry(caller.clone())
                .or_default()
                .extend(new_calls);
            next_candidates.push(caller.clone());
        }
    }
    next_candidates
}

struct PartitionInlineInit {
    graph: callgraph::Callgraph,
    sizes: BTreeMap<JsName, u64>,
    read_only_post_sizes: Option<BTreeMap<JsName, u64>>,
    own_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    seen_import_calls: BTreeMap<JsName, BTreeSet<JsName>>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper initializing partition inline state with incremental callgraph cache"
)]
fn init_partition_inline_state(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    state: &PartitionPhaseOState,
    opts: &crate::opts::Opts,
    empty_renames: &BTreeMap<String, String>,
    inc_ctx: Option<&IncrementalInlineCtx<'_>>,
    outer_round: usize,
    cg_cache: &mut callgraph::IncrementalCallgraph,
    cg_dirty: &mut BTreeSet<JsName>,
) -> PartitionInlineInit {
    let _prof = crate::profile::scope("phase_o.inline_init");
    let table = cfg.table;
    let has_inline_imports = !slice.inline_imports.is_empty();
    let interns_map = build_part_interns_map(&state.part_scope, table, &state.interns);
    let graph = {
        let _prof = crate::profile::scope("phase_o.inline.cg_update");
        let g = cg_cache.sync_and_build(&state.funcs, &interns_map, cg_dirty);
        cg_dirty.clear();
        #[cfg(test)]
        debug_assert_eq!(g, callgraph::build(&state.funcs, &interns_map));
        g
    };
    let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut read_only_post_sizes: Option<BTreeMap<JsName, u64>> = inc_ctx.map(|_| BTreeMap::new());
    let mut own_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
    let mut seen_import_calls: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();

    // Compute which `inline_imports` in `state.funcs` can transitively reach any item in this
    // partition (`own_fn_set ∪ keep_set`) or any `changed_imports` so completely independent
    // unchanged imports can reuse cached byte sizes even when `pre.has_invoke() == true`.
    let imports_reaching_part_or_changed: BTreeSet<&JsName> = if let Some(ctx) = inc_ctx {
        if has_inline_imports {
            let mut rev_imp: LookupMap<&str, Vec<&JsName>> = LookupMap::default();
            let mut tainted: BTreeSet<&JsName> = BTreeSet::new();
            let mut queue: VecDeque<&JsName> = VecDeque::new();
            for imp in state.funcs.keys() {
                if !slice.inline_imports.contains(imp) || state.own_fn_set.contains(imp) {
                    continue;
                }
                if ctx.changed_imports.contains(imp) {
                    if tainted.insert(imp) {
                        queue.push_back(imp);
                    }
                    continue;
                }
                let refs_opt = ctx
                    .cur_import_jir_deps
                    .get(imp)
                    .map(Arc::as_ref)
                    .or_else(|| table.get(imp).map(|it| &it.refs));
                if let Some(refs) = refs_opt {
                    let mut touches_part = false;
                    for r in refs {
                        if state.own_fn_set.contains(r)
                            || ctx.keep_set.contains(r)
                            || ctx.changed_imports.contains(r)
                        {
                            touches_part = true;
                            break;
                        }
                        if slice.inline_imports.contains(r) {
                            rev_imp.entry(r.as_str()).or_default().push(imp);
                        }
                    }
                    if touches_part && tainted.insert(imp) {
                        queue.push_back(imp);
                    }
                }
            }
            while let Some(cur) = queue.pop_front() {
                if let Some(callers) = rev_imp.get(cur.as_str()) {
                    for &caller in callers {
                        if tainted.insert(caller) {
                            queue.push_back(caller);
                        }
                    }
                }
            }
            tainted
        } else {
            BTreeSet::new()
        }
    } else {
        BTreeSet::new()
    };

    let mut to_measure: Vec<(&JsName, &Func, &Interns)> = Vec::new();
    let mut to_measure_ro_pair: Vec<(&JsName, &Func, &Interns, &Func, &Interns)> = Vec::new();
    for (name, res) in &state.funcs {
        let (Ok(func), Some(&interns)) = (res, interns_map.get(name)) else {
            continue;
        };
        // Fast path for unmutated `work_set` items, read-only `keep_set` callees, and unchanged
        // `inline_imports` in dirty-closure mode: reuse cached exact byte sizes instead of running
        // `estimate_inline_cost` on hundreds of clean items.
        if let Some(ctx) = inc_ctx {
            if state.own_fn_set.contains(name) {
                let unmutated_r0 = outer_round == 0
                    && !ctx.dirty_seeds.contains(name)
                    && !state.pre_inline_mutated.contains(name)
                    && !ctx.prev.modified_items.contains(name)
                    && (!state.pre_inline_invoke_modified
                        || cfg
                            .built_funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok())
                            .is_some_and(|pre| !pre.has_invoke()));
                if unmutated_r0 {
                    if let (Some(&b), Some(r)) =
                        (ctx.cur_pre_bytes.get(name), ctx.cur_pre_refs.get(name))
                    {
                        sizes.insert(name.clone(), b);
                        own_refs.insert(name.clone(), Arc::clone(r));
                        if has_inline_imports {
                            let calls = direct_import_calls(
                                func.as_func(),
                                interns,
                                &slice.inline_imports,
                                &state.own_fn_set,
                            );
                            if !calls.is_empty() {
                                seen_import_calls.insert(name.clone(), calls);
                            }
                        }
                        continue;
                    }
                }
            } else if ctx.read_only_callees.contains(name) {
                if outer_round == 0 {
                    if let Some(&pre_b) = ctx.prev.item_pre_inline_bytes.get(name) {
                        let post_b = ctx
                            .prev
                            .item_post_inline_bytes
                            .get(name)
                            .copied()
                            .unwrap_or(pre_b);
                        sizes.insert(name.clone(), pre_b);
                        if post_b != pre_b {
                            if let Some(map) = read_only_post_sizes.as_mut() {
                                map.insert(name.clone(), post_b);
                            }
                        }
                        continue;
                    }
                } else if ctx.prev.r1_part_budget.is_some() {
                    if let Some(pre_b) = prev_r1_pre_bytes(ctx.prev, name) {
                        let post_b = ctx
                            .prev
                            .item_r1_post_inline_bytes
                            .get(name)
                            .copied()
                            .unwrap_or(pre_b);
                        sizes.insert(name.clone(), pre_b);
                        if post_b != pre_b {
                            if let Some(map) = read_only_post_sizes.as_mut() {
                                map.insert(name.clone(), post_b);
                            }
                        }
                        continue;
                    }
                } else if ctx.prev.boundary_snapshots[PhaseOBoundary::PreR1.index()]
                    .contains_key(name)
                {
                    // Callee was mutated in outer-round-1 inner-round-0: `build_inline_dag`
                    // needs its exact `PreR1` size while workers need its exact `PostR1I0`
                    // size.
                    if let Some((pre_func, pre_interns)) =
                        lookup_keep_func_and_interns(ctx.prev, cfg, name, PhaseOBoundary::PreR1)
                    {
                        to_measure_ro_pair.push((
                            name,
                            pre_func,
                            pre_interns,
                            func.as_func(),
                            interns,
                        ));
                        continue;
                    }
                } else if !keep_mutated_in_range(
                    ctx.prev,
                    name,
                    PhaseOBoundary::PostR0I0,
                    PhaseOBoundary::PostR1I0.index(),
                ) {
                    if let Some(&pre_b) = ctx.prev.item_pre_inline_bytes.get(name) {
                        let post_b = ctx
                            .prev
                            .item_post_inline_bytes
                            .get(name)
                            .copied()
                            .unwrap_or(pre_b);
                        sizes.insert(name.clone(), post_b);
                        continue;
                    }
                }
            } else if slice.inline_imports.contains(name)
                && !imports_reaching_part_or_changed.contains(name)
                && cfg
                    .built_funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok())
                    .is_some_and(|pre| {
                        if outer_round == 0 {
                            !pre.has_invoke()
                                || state.ran_pre_inline_prune_invoke
                                    == ctx
                                        .prev
                                        .dirty_flags
                                        .contains(PhaseODirtyFlags::PRE_INLINE_PRUNE_INVOKE)
                        } else {
                            !pre.has_invoke() && !func_has_call_and_copy(pre.as_func())
                        }
                    })
            {
                let cached_b = if outer_round == 0 {
                    ctx.prev.import_pre_inline_bytes.get(name)
                } else {
                    ctx.prev
                        .import_r1_inline_bytes
                        .get(name)
                        .or_else(|| ctx.prev.import_pre_inline_bytes.get(name))
                };
                if let Some(&b) = cached_b {
                    sizes.insert(name.clone(), b);
                    continue;
                }
            }
        }
        to_measure.push((name, func.as_func(), interns));
    }

    struct MeasuredInlineCost {
        name: JsName,
        bytes: u64,
        refs: BTreeSet<JsName>,
        calls: Option<BTreeSet<JsName>>,
    }

    let measure_one = |&(name, func, interns): &(&JsName, &Func, &Interns)| {
        let (bytes, refs) = estimate_inline_cost(func, interns, empty_renames, opts);
        let calls = if has_inline_imports && state.own_fn_set.contains(name) {
            let c = direct_import_calls(func, interns, &slice.inline_imports, &state.own_fn_set);
            (!c.is_empty()).then_some(c)
        } else {
            None
        };
        MeasuredInlineCost {
            name: name.clone(),
            bytes,
            refs,
            calls,
        }
    };

    let measured: Vec<MeasuredInlineCost> =
        if to_measure.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&to_measure, measure_one)
        } else {
            to_measure.iter().map(measure_one).collect()
        };

    if !to_measure_ro_pair.is_empty() {
        let measure_pair = |&(name, pre_f, pre_i, post_f, post_i): &(
            &JsName,
            &Func,
            &Interns,
            &Func,
            &Interns,
        )| {
            let (pre_b, _) = estimate_inline_cost(pre_f, pre_i, empty_renames, opts);
            let (post_b, _) = estimate_inline_cost(post_f, post_i, empty_renames, opts);
            (name.clone(), pre_b, post_b)
        };
        let pairs: Vec<(JsName, u64, u64)> =
            if to_measure_ro_pair.len() >= 8 && crate::par::num_threads() > 1 {
                crate::par::map(&to_measure_ro_pair, measure_pair)
            } else {
                to_measure_ro_pair.iter().map(measure_pair).collect()
            };
        for (name, pre_b, post_b) in pairs {
            sizes.insert(name.clone(), pre_b);
            if post_b != pre_b {
                if let Some(map) = read_only_post_sizes.as_mut() {
                    map.insert(name, post_b);
                }
            }
        }
    }

    for item in measured {
        if state.own_fn_set.contains(&item.name) {
            own_refs.insert(item.name.clone(), Arc::new(item.refs));
            if let Some(c) = item.calls {
                seen_import_calls.insert(item.name.clone(), c);
            }
        }
        sizes.insert(item.name, item.bytes);
    }
    PartitionInlineInit {
        graph,
        sizes,
        read_only_post_sizes: read_only_post_sizes.filter(|m| !m.is_empty()),
        own_refs,
        seen_import_calls,
    }
}

fn collect_inline_round_metadata<'a>(
    part_scope: &BTreeSet<JsName>,
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: &'a BTreeMap<JsName, Arc<Interns>>,
    part_origins: &'a BTreeMap<JsName, OriginTable>,
    part_summaries: &'a BTreeMap<JsName, ItemSummary>,
    load_origins: bool,
) -> BTreeMap<JsName, Metadata<'a>> {
    let mut metadata: BTreeMap<JsName, Metadata<'a>> = BTreeMap::new();
    for name in part_scope {
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(interns) = part_interns
            .get(name)
            .map(Arc::as_ref)
            .or_else(|| item.jir.interns())
        else {
            continue;
        };
        let origins = if load_origins {
            part_origins
                .get(name)
                .or_else(|| item.jir.origins())
                .map(Cow::Borrowed)
        } else {
            None
        };
        let summary = part_summaries
            .get(name)
            .or_else(|| item.jir.summary())
            .map(Cow::Borrowed);
        metadata.insert(
            name.clone(),
            Metadata {
                universe: interns,
                interns: Cow::Borrowed(interns),
                origins,
                header: item.jir.header(),
                summary,
            },
        );
    }
    metadata
}

fn callable_type_matches(
    ty: TypeId,
    interns: &Interns,
    pred: &mut impl FnMut(&str) -> bool,
) -> bool {
    let table = &interns.types;
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::FnDef {
            instance: Some(inst),
            ..
        }) => interns.str(inst.link_name).is_some_and(pred),
        Some(TypeKind::Closure {
            fn_pointer_shim: Some(shim),
            ..
        }) => interns.str(shim.link_name).is_some_and(pred),
        _ => false,
    }
}

fn const_tree_matches_any(
    root: &ConstTree,
    interns: &Interns,
    pred: &mut impl FnMut(&str) -> bool,
) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global { target, .. } => {
                if target
                    .link_name()
                    .and_then(|s| interns.str(s))
                    .is_some_and(&mut *pred)
                {
                    return true;
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if interns.str(target.link_name).is_some_and(&mut *pred) {
                    return true;
                }
            }
            ConstTree::Dyn { data, vtable, .. } => {
                if interns.str(*vtable).is_some_and(&mut *pred) {
                    return true;
                }
                stack.push(data.as_ref());
            }
            ConstTree::Reference(inner) => stack.push(inner.as_ref()),
            ConstTree::Aggregate(items)
            | ConstTree::Variant { fields: items, .. }
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                for item in items {
                    stack.push(item);
                }
            }
            _ => {}
        }
    }
    false
}

/// Conservative O(|ops|) pre-filter over every symbol source `plan::ir_cost::estimate_inline_cost`
/// can insert into its `refs` set (excluding `"__rt"`). Returns `false` only when
/// `estimate_inline_cost` is guaranteed to emit no ref matching `pred`.
fn func_may_reference_any(
    func: &Func,
    interns: &Interns,
    mut pred: impl FnMut(&str) -> bool,
) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            if interns.str(*link_name).is_some_and(&mut pred) {
                                return true;
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            if interns.str(*symbol).is_some_and(&mut pred) {
                                return true;
                            }
                        }
                        _ => {}
                    }
                    if let CallSemantic::Host(payload) = semantic {
                        for (_, helper) in payload.helpers() {
                            if interns.str(helper.link_name).is_some_and(&mut pred) {
                                return true;
                            }
                        }
                        for &arg in args {
                            if let Some(def) = func.values.get(arg) {
                                if callable_type_matches(def.ty, interns, &mut pred) {
                                    return true;
                                }
                            }
                        }
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if interns.str(target.link_name).is_some_and(&mut pred) {
                        return true;
                    }
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    args,
                    ..
                } => {
                    if interns.str(*name) == Some("const_eval_select") {
                        if let Some(&rt_arg) = args.get(2) {
                            if let Some(def) = func.values.get(rt_arg) {
                                if callable_type_matches(def.ty, interns, &mut pred) {
                                    return true;
                                }
                            }
                        }
                    }
                    if let Some(fb) = fallback {
                        if interns.str(fb.link_name).is_some_and(&mut pred) {
                            return true;
                        }
                    }
                }
                OpKind::Host { payload, .. } => {
                    for (_, helper) in payload.helpers() {
                        if interns.str(helper.link_name).is_some_and(&mut pred) {
                            return true;
                        }
                    }
                }
                OpKind::Const(tree) => {
                    if const_tree_matches_any(tree, interns, &mut pred) {
                        return true;
                    }
                }
                OpKind::VtableEq { vtable, .. } => {
                    if interns.str(*vtable).is_some_and(&mut pred) {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    ..
                } => {
                    if callable_type_matches(*from, interns, &mut pred) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn local_referrers_match_for_keep(
    prev: &BTreeMap<JsName, Option<JsName>>,
    cur: &BTreeMap<JsName, Option<JsName>>,
    slice: &ThinLtoPartitionSlice,
    keep_set: &BTreeSet<JsName>,
) -> bool {
    for c in &slice.local_only_callees {
        let old_ref = prev.get(c);
        let new_ref = cur.get(c);
        if old_ref != new_ref {
            let touches_keep = keep_set.contains(c)
                || old_ref
                    .and_then(Option::as_ref)
                    .is_some_and(|o| keep_set.contains(o))
                || new_ref
                    .and_then(Option::as_ref)
                    .is_some_and(|o| keep_set.contains(o));
            if touches_keep {
                return false;
            }
        }
    }
    true
}

fn imported_sole_match_for_keep(
    prev: &BTreeMap<JsName, JsName>,
    cur: &BTreeMap<JsName, JsName>,
    slice: &ThinLtoPartitionSlice,
    keep_set: &BTreeSet<JsName>,
) -> bool {
    for imp in slice.imported_sole_callers.keys() {
        let old_ref = prev.get(imp);
        let new_ref = cur.get(imp);
        if old_ref != new_ref {
            let touches_keep = old_ref.is_some_and(|o| keep_set.contains(o))
                || new_ref.is_some_and(|o| keep_set.contains(o));
            if touches_keep {
                return false;
            }
        }
    }
    true
}

fn inner_sole_touches_keep(prev_sole: &CachedInnerRoundSole, keep_set: &BTreeSet<JsName>) -> bool {
    prev_sole
        .candidate_liveness
        .keys()
        .any(|k| keep_set.contains(k))
}

fn verify_inner_round_sole_for_keep(
    prev_sole: &CachedInnerRoundSole,
    live_items: &BTreeSet<JsName>,
    cur_local: &BTreeMap<JsName, Option<JsName>>,
    cur_imported: &BTreeMap<JsName, JsName>,
    slice: &ThinLtoPartitionSlice,
    keep_set: &BTreeSet<JsName>,
) -> bool {
    for (k, &was_live) in &prev_sole.candidate_liveness {
        if keep_set.contains(k) && live_items.contains(k) != was_live {
            return false;
        }
    }
    local_referrers_match_for_keep(&prev_sole.local_referrers, cur_local, slice, keep_set)
        && imported_sole_match_for_keep(&prev_sole.imported_sole, cur_imported, slice, keep_set)
}

/// Merges cached `Keep` refs into `own_refs` for a dirty-closure inline round at exact entering
/// boundary `entering_boundary` (`None` = pre-inline R0-I0; `Some(b)` = exact boundary `b`,
/// recomputing refs ONLY for `keep_set` items mutated between `b` and Pass 8 that actually
/// mention a relevant sole-caller / liveness candidate).
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper resolving exact Keep refs at an intermediate PhaseOBoundary"
)]
fn merge_keep_refs_for_inline_round(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    empty_renames: &BTreeMap<String, String>,
    ctx: &mut IncrementalInlineCtx<'_>,
    own_fn_set: &BTreeSet<JsName>,
    own_refs: &mut BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    entering_boundary: Option<PhaseOBoundary>,
    overwrite: bool,
    need_liveness: bool,
    check_keep_sole: bool,
) -> bool {
    let _prof = crate::profile::scope("phase_o.inline.keep_refs");
    if slice.local_only_callees.is_empty() && slice.imported_sole_callers.is_empty() {
        return true;
    }
    for k in ctx.keep_set {
        let refs = if entering_boundary.is_some() {
            ctx.prev
                .item_post_inline_refs
                .get(k)
                .or_else(|| ctx.prev.item_pre_inline_refs.get(k))
        } else {
            ctx.prev.item_pre_inline_refs.get(k)
        };
        if let Some(refs) = refs {
            if overwrite {
                own_refs.insert(k.clone(), Arc::clone(refs));
            } else {
                own_refs
                    .entry(k.clone())
                    .or_insert_with(|| Arc::clone(refs));
            }
        }
    }
    let Some(boundary) = entering_boundary else {
        return true;
    };
    // Narrow the target symbol set checked against `boundary_changed_keep`:
    // - When `check_keep_sole` is set, verify partition-wide sole maps for `keep_set` too, so
    //   include all `local_only_callees` (and `imported_sole_callers` when `need_liveness`).
    // - When `!need_liveness && !check_keep_sole`, only `local_only_callees` referenced by
    //   `own_fn_set` can be queried by running callers.
    let mut relevant_targets: LookupSet<&str> = LookupSet::default();
    if need_liveness {
        if !check_keep_sole {
            let has_relevant = own_fn_set.iter().any(|caller| {
                own_refs.get(caller).is_some_and(|refs| {
                    refs.iter().any(|r| {
                        slice.local_only_callees.contains(r)
                            || slice.imported_sole_callers.contains_key(r)
                    })
                })
            });
            if !has_relevant {
                return true;
            }
        }
        for c in &slice.local_only_callees {
            relevant_targets.insert(c.as_str());
        }
        for c in slice.imported_sole_callers.keys() {
            relevant_targets.insert(c.as_str());
        }
    } else if check_keep_sole {
        for c in &slice.local_only_callees {
            relevant_targets.insert(c.as_str());
        }
        if relevant_targets.is_empty() {
            return true;
        }
    } else {
        for caller in own_fn_set {
            if let Some(refs) = own_refs.get(caller) {
                for r in refs.iter() {
                    if let Some(key) = slice.local_only_callees.get(r) {
                        relevant_targets.insert(key.as_str());
                    }
                }
            }
        }
        if relevant_targets.is_empty() {
            return true;
        }
    }

    let mut boundary_changed_keep: BTreeSet<&JsName> = BTreeSet::new();
    for b in boundary.index()..PhaseOBoundary::PrePostPass.index() {
        for name in ctx.prev.boundary_snapshots[b].keys() {
            if ctx.keep_set.contains(name) {
                boundary_changed_keep.insert(name);
            }
        }
    }
    if boundary_changed_keep.is_empty() {
        return true;
    }

    let empty_refs: Arc<BTreeSet<JsName>> = Arc::new(BTreeSet::new());
    let mut to_eval: Vec<(&JsName, &Func, &Interns)> = Vec::new();
    for k in boundary_changed_keep {
        let Some((func, interns)) = lookup_keep_func_and_interns(ctx.prev, cfg, k, boundary) else {
            ctx.bail("keep_ambig");
            return false;
        };
        if func_may_reference_any(func, interns, |s| relevant_targets.contains(s)) {
            to_eval.push((k, func, interns));
        } else {
            // Guaranteed empty intersection with `relevant_targets`: overwrite any stale
            // post-inline refs with empty refs so sole-referrer counts stay 100% exact.
            own_refs.insert(k.clone(), Arc::clone(&empty_refs));
        }
    }
    if !to_eval.is_empty() {
        let opts = cfg.env.opts;
        let evaluated: Vec<(JsName, Arc<BTreeSet<JsName>>)> = if to_eval.len() >= 8
            && crate::par::num_threads() > 1
        {
            crate::par::map(&to_eval, |&(k, func, interns)| {
                let (_, exact_refs) = estimate_inline_cost(func, interns, empty_renames, opts);
                (k.clone(), Arc::new(exact_refs))
            })
        } else {
            to_eval
                .iter()
                .map(|&(k, func, interns)| {
                    let (_, exact_refs) = estimate_inline_cost(func, interns, empty_renames, opts);
                    (k.clone(), Arc::new(exact_refs))
                })
                .collect()
        };
        for (k, refs) in evaluated {
            own_refs.insert(k, refs);
        }
    }
    true
}

/// Verifies that every `w ∈ work_set` has the exact same direct call edges into `keep_set` as in
/// `prev` for `(outer_round, inner_round)`, proving `callgraph::build` preserves `keep_set`'s
/// Tarjan SCC order under saturated budgets.
fn work_keep_callgraph_edges_match_prev(
    work_set: &BTreeSet<JsName>,
    keep_set: &BTreeSet<JsName>,
    graph: &callgraph::Callgraph,
    prev: &CachedPartitionPhaseO,
    outer_round: usize,
    inner_round: usize,
) -> bool {
    for w in work_set {
        let cur_keep: BTreeSet<&JsName> = graph
            .callees
            .get(w)
            .into_iter()
            .flatten()
            .filter(|c| keep_set.contains(*c))
            .collect();
        let prev_all = if inner_round == 0 {
            prev.item_round_direct_callees
                .get(outer_round)
                .and_then(|m| m.get(w))
                .or_else(|| prev.item_pre_o_callees.get(w))
        } else {
            prev.item_inner_round_direct_callees
                .get(outer_round)
                .and_then(|arr| arr.get(inner_round - 1))
                .and_then(|m| m.get(w))
                .or_else(|| prev.item_pre_o_callees.get(w))
        };
        let prev_keep: BTreeSet<&JsName> = prev_all
            .into_iter()
            .flat_map(|s| s.iter())
            .filter(|c| keep_set.contains(*c))
            .collect();
        if cur_keep != prev_keep {
            return false;
        }
    }
    true
}

/// Verifies post-run inline budget safety across all `(outer_round, inner_round)` pairs after a
/// dirty-closure Phase O execution, returning the worst-case `work_growth` delta on success.
fn verify_dirty_closure_post_budget(
    plan: &DirtyClosurePlan,
    prev: &CachedPartitionPhaseO,
    round_outcomes: &[[Option<crate::opt::inline::InlineIncrementalOutcome>; 3]; 2],
    actual_part_budget: [Option<u64>; 2],
    work_cap: &InlineCapture,
    work_inline_stats: &InlineStats,
) -> Option<i64> {
    let round_budget_for = |r: usize| -> u64 {
        actual_part_budget[r].unwrap_or_else(|| {
            if r == 0 {
                plan.new_part_budget
            } else {
                prev.r1_part_budget.unwrap_or(plan.new_part_budget)
            }
        })
    };
    let prev_round_budget_for = |r: usize| -> u64 {
        if r == 0 {
            prev.part_budget
        } else {
            prev.r1_part_budget.unwrap_or(prev.part_budget)
        }
    };

    if plan.budget_replay_mode {
        for r in 0..2 {
            let r_budget = round_budget_for(r);
            for ir in 0..3 {
                if round_outcomes[r][ir].is_none() {
                    let wt = work_cap.inline_round_traces[r][ir].as_ref();
                    let pt = prev.inline_round_traces[r][ir].as_ref();
                    if wt.is_none() && pt.is_none() {
                        continue;
                    }
                    if wt.is_some_and(|wt| wt.hit_program_budget) {
                        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.work_budget");
                        return None;
                    }
                    // Fail closed even when `wt == None` (e.g. `work_set` converged early or did
                    // not execute round `(r, ir)`): a shrunk `r_budget` below `prev_keep_g` or a
                    // changed budget crossing `pt`'s recorded accept/reject window invalidates
                    // reusing `keep_set`'s cached round result.
                    if let Some(pt) = pt {
                        if pt.hit_program_budget && !pt.allows_budget(r_budget) {
                            crate::daemon::record_daemon_profile_hit(
                                "daemon.phase_o_bail.post_budget",
                            );
                            return None;
                        }
                    }
                    let prev_keep_g = pt.map_or(0, |pt| {
                        let pw: i64 = plan
                            .replay_work_set
                            .iter()
                            .filter_map(|w| pt.item_growth_delta.get(w).copied())
                            .sum();
                        pt.final_growth.saturating_sub(pw)
                    });
                    let work_g = wt.map_or(0, |wt| wt.final_growth.max(0));
                    if prev_keep_g.saturating_add(work_g) >= r_budget as i64 {
                        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.post_budget");
                        return None;
                    }
                }
            }
        }
        return Some(
            round_outcomes
                .iter()
                .flatten()
                .flatten()
                .map(|o| o.work_growth)
                .max()
                .unwrap_or(0),
        );
    }

    if work_inline_stats.hit_program_budget {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.work_budget");
        return None;
    }
    let wg = work_inline_stats.max_round_growth.max(0);
    // When `prev` recorded per-round traces, subtract `prev_work_growth` from each round's
    // `final_growth` instead of double-counting `replay_work_set`'s previous growth into
    // `prev.inline_growth + wg`. Because `CostModel::growth` is monotonic (`charge >= 0`) and
    // neither `prev` nor `work` hit program budget, `prev_keep_g + work_g < r_budget` proves
    // every accepted site stays strictly below that outer round's exact `r_budget` in a full run.
    let has_prev_traces = prev
        .inline_round_traces
        .iter()
        .flatten()
        .any(Option::is_some);
    let budget_ok = if has_prev_traces {
        let mut all_ok = true;
        'rounds: for r in 0..2 {
            let r_budget = round_budget_for(r);
            let prev_r_budget = prev_round_budget_for(r);
            for ir in 0..3 {
                let prev_keep_g = prev.inline_round_traces[r][ir].as_ref().map_or(0, |pt| {
                    let pw: i64 = plan
                        .replay_work_set
                        .iter()
                        .filter_map(|w| pt.item_growth_delta.get(w).copied())
                        .sum();
                    pt.final_growth.saturating_sub(pw)
                });
                let work_g = work_cap.inline_round_traces[r][ir]
                    .as_ref()
                    .map_or(0, |wt| wt.final_growth.max(0));
                if prev_keep_g == 0 && work_g == 0 {
                    continue;
                }
                let round_ok = (work_g == 0
                    && work_inline_stats.declined_budget == 0
                    && r_budget >= prev_r_budget)
                    || prev_keep_g.saturating_add(work_g) < r_budget as i64;
                if !round_ok {
                    all_ok = false;
                    break 'rounds;
                }
            }
        }
        all_ok
    } else {
        let r0_budget = round_budget_for(0);
        (wg == 0 && work_inline_stats.declined_budget == 0 && r0_budget >= prev.part_budget)
            || (prev.inline_growth.saturating_add(wg) < r0_budget as i64)
    };
    if !budget_ok {
        crate::daemon::record_daemon_profile_hit("daemon.phase_o_bail.post_budget");
        return None;
    }
    Some(wg)
}

enum AdvanceInlineRoundOutcome {
    Done,
    Bailed,
    NextRound {
        next_round: usize,
        post_boundary: PhaseOBoundary,
        ro_to_load: Vec<JsName>,
    },
}

struct DeferredInlineAdvance {
    round: usize,
    applied: u32,
    recheck: BTreeSet<JsName>,
    changed_items: BTreeSet<JsName>,
    measurements: BTreeMap<JsName, (u64, BTreeSet<JsName>)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared inner-round transition helper coordinating liveness, incremental callgraph, sole maps, and read-only boundary reloads"
)]
fn advance_inline_round_state(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    own_fn_set: &BTreeSet<JsName>,
    funcs: &PreAbiFuncMap,
    interns_map: &BTreeMap<JsName, &Interns>,
    opts: &crate::opts::Opts,
    empty_renames: &BTreeMap<String, String>,
    outer_round: usize,
    max_inline_rounds: usize,
    has_inline_imports: bool,
    capture: &mut Option<&mut InlineCapture>,
    deferred: DeferredInlineAdvance,
    sizes: &mut BTreeMap<JsName, u64>,
    own_refs: &mut BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    seen_import_calls: &mut BTreeMap<JsName, BTreeSet<JsName>>,
    graph: &mut callgraph::Callgraph,
    local_referrers: &mut BTreeMap<JsName, Option<JsName>>,
    imported_sole: &mut BTreeMap<JsName, JsName>,
    eligible: &mut BTreeSet<JsName>,
    inc_ctx: &mut Option<&mut IncrementalInlineCtx<'_>>,
    cg_cache: &mut callgraph::IncrementalCallgraph,
    cg_dirty: &mut BTreeSet<JsName>,
    verified_inner_sole: &mut [bool],
) -> AdvanceInlineRoundOutcome {
    let DeferredInlineAdvance {
        round,
        applied,
        recheck,
        changed_items,
        mut measurements,
    } = deferred;
    let flush_own_refs_on_done =
        |measurements: BTreeMap<JsName, (u64, BTreeSet<JsName>)>,
         changed_items: &BTreeSet<JsName>,
         own_refs: &mut BTreeMap<JsName, Arc<BTreeSet<JsName>>>| {
            if capture.is_none() && inc_ctx.is_none() {
                return;
            }
            for name in changed_items {
                if !own_fn_set.contains(name) || measurements.contains_key(name) {
                    continue;
                }
                if let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) {
                    let (_, refs) =
                        estimate_inline_cost(func.as_func(), interns, empty_renames, opts);
                    own_refs.insert(name.clone(), Arc::new(refs));
                }
            }
            for (name, (_, refs)) in measurements {
                if own_fn_set.contains(&name) {
                    own_refs.insert(name, Arc::new(refs));
                }
            }
        };
    let can_continue =
        round + 1 < max_inline_rounds && applied > 0 && !recheck.is_empty() && has_inline_imports;
    if !can_continue {
        flush_own_refs_on_done(measurements, &changed_items, own_refs);
        return AdvanceInlineRoundOutcome::Done;
    }

    // Only re-run owned callers that actually changed in the previous round AND exposed a
    // brand-new direct call edge to an imported callee (`slice.inline_imports \ own_fn_set`,
    // e.g. 2- or 3-hop transitive cross-partition chains `A -> B -> C`). Round 0's bottom-up
    // Tarjan DAG already converges local-to-local chains within `own_fn_set`.
    let any_changed_recheck = recheck
        .iter()
        .any(|caller| own_fn_set.contains(caller) && changed_items.contains(caller));
    if !any_changed_recheck {
        flush_own_refs_on_done(measurements, &changed_items, own_refs);
        return AdvanceInlineRoundOutcome::Done;
    }

    let next_candidates = find_next_round_import_callers(
        &recheck,
        own_fn_set,
        &changed_items,
        funcs,
        interns_map,
        &slice.inline_imports,
        seen_import_calls,
    );
    if next_candidates.is_empty() {
        flush_own_refs_on_done(measurements, &changed_items, own_refs);
        return AdvanceInlineRoundOutcome::Done;
    }

    // Fill in any modified caller missing from `measurements` before updating `own_refs` and
    // recomputing partition liveness / sole-caller ownership for the follow-up round.
    for name in &changed_items {
        if measurements.contains_key(name) {
            continue;
        }
        if let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) {
            measurements.insert(
                name.clone(),
                estimate_inline_cost(func.as_func(), interns, empty_renames, opts),
            );
        }
    }

    for (name, (bytes, refs)) in measurements {
        sizes.insert(name.clone(), bytes);
        if own_fn_set.contains(&name) {
            own_refs.insert(name, Arc::new(refs));
        }
    }

    let next_round = round + 1;
    let (enter_boundary, post_boundary) = match (outer_round, next_round) {
        (0, 1) => (PhaseOBoundary::PostR0I0, PhaseOBoundary::PostR0I1),
        (0, 2) => (PhaseOBoundary::PostR0I1, PhaseOBoundary::PostR0Inline),
        (1, 1) => (PhaseOBoundary::PostR1I0, PhaseOBoundary::PostR1I1),
        _ => (PhaseOBoundary::PostR1I1, PhaseOBoundary::PostR1Inline),
    };

    let check_keep_sole = capture.is_some()
        || inc_ctx.as_deref().is_some_and(|ctx| {
            outer_round < 2
                && next_round > 0
                && next_round <= 2
                && ctx.prev.inner_round_sole[outer_round][next_round - 1]
                    .as_ref()
                    .is_some_and(|ps| inner_sole_touches_keep(ps, ctx.keep_set))
        });

    if let Some(ctx) = inc_ctx.as_deref_mut() {
        if !merge_keep_refs_for_inline_round(
            slice,
            cfg,
            empty_renames,
            ctx,
            own_fn_set,
            own_refs,
            Some(enter_boundary),
            true,
            true,
            check_keep_sole,
        ) {
            return AdvanceInlineRoundOutcome::Bailed;
        }
    }

    let (next_local, next_imported) = {
        let _prof = crate::profile::scope("phase_o.inline.sole_maps");
        let live_items = compute_live_partition_items(slice, own_refs, cfg.table);
        let track_inner_sole = outer_round < 2 && next_round > 0 && next_round <= 2;
        let candidate_liveness: BTreeMap<JsName, bool> = if track_inner_sole && capture.is_some() {
            next_candidates
                .iter()
                .map(|name| (name.clone(), live_items.contains(name)))
                .collect()
        } else {
            BTreeMap::new()
        };
        let next_eligible: BTreeSet<JsName> = next_candidates
            .into_iter()
            .filter(|name| live_items.contains(name))
            .collect();
        let need_maps = !next_eligible.is_empty()
            || (track_inner_sole && (capture.is_some() || check_keep_sole));
        let (nl, ni) = if need_maps {
            compute_partition_sole_maps(slice, own_refs, cfg.table, Some(&live_items))
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };
        if track_inner_sole {
            if let Some(ctx) = inc_ctx.as_deref_mut() {
                if let Some(prev_sole) =
                    ctx.prev.inner_round_sole[outer_round][next_round - 1].as_ref()
                {
                    if inner_sole_touches_keep(prev_sole, ctx.keep_set)
                        && !verify_inner_round_sole_for_keep(
                            prev_sole,
                            &live_items,
                            &nl,
                            &ni,
                            slice,
                            ctx.keep_set,
                        )
                    {
                        ctx.bail("sole_ref_changed");
                        return AdvanceInlineRoundOutcome::Bailed;
                    }
                }
            }
            if let Some(cap) = capture.as_deref_mut() {
                cap.inner_round_sole[outer_round][next_round - 1] = Some(CachedInnerRoundSole {
                    local_referrers: nl.clone(),
                    imported_sole: ni.clone(),
                    candidate_liveness,
                });
            }
            if let Some(slot) = verified_inner_sole.get_mut(next_round) {
                *slot = true;
            }
        }
        if next_eligible.is_empty() {
            return AdvanceInlineRoundOutcome::Done;
        }
        *eligible = next_eligible;
        (nl, ni)
    };

    // Update `graph` incrementally at exact `enter_boundary` bodies BEFORE advancing read-only
    // `keep_set` callees to `post_boundary` so `Callgraph` and Tarjan checks match a full run.
    *graph = {
        let _prof = crate::profile::scope("phase_o.inline.cg_update");
        let g = cg_cache.sync_and_build(funcs, interns_map, cg_dirty);
        cg_dirty.clear();
        #[cfg(test)]
        debug_assert_eq!(g, callgraph::build(funcs, interns_map));
        g
    };
    *local_referrers = next_local;
    *imported_sole = next_imported;

    let mut ro_to_load: Vec<JsName> = Vec::new();
    if let Some(ctx) = inc_ctx.as_deref_mut() {
        if outer_round < 2
            && next_round < 3
            && ctx.prev.inline_round_traces[outer_round][next_round]
                .as_ref()
                .is_some_and(|t| t.hit_program_budget)
            && !work_keep_callgraph_edges_match_prev(
                own_fn_set,
                ctx.keep_set,
                graph,
                ctx.prev,
                outer_round,
                next_round,
            )
        {
            ctx.bail("budget_tarjan");
            return AdvanceInlineRoundOutcome::Bailed;
        }

        let snap_slot = &ctx.prev.boundary_snapshots[enter_boundary.index()];
        if !snap_slot.is_empty() {
            for callee in ctx.read_only_callees {
                if snap_slot.contains_key(callee) {
                    ro_to_load.push(callee.clone());
                }
            }
        }
    }

    AdvanceInlineRoundOutcome::NextRound {
        next_round,
        post_boundary,
        ro_to_load,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper loading inner-round boundary read-only callees and measuring post sizes"
)]
fn apply_inner_round_ro_reloads(
    state: &mut PartitionPhaseOState,
    ro_to_load: &[JsName],
    post_boundary: PhaseOBoundary,
    ctx: &mut IncrementalInlineCtx<'_>,
    cfg: &PhaseOConfig<'_>,
    empty_renames: &BTreeMap<String, String>,
    opts: &crate::opts::Opts,
    sizes: &BTreeMap<JsName, u64>,
    read_only_post_sizes: &mut Option<BTreeMap<JsName, u64>>,
    reloaded_ro_pre_shapes: &mut Option<BTreeMap<JsName, crate::opt::inline::PreInlineCalleeShape>>,
    cg_dirty: &mut BTreeSet<JsName>,
) -> bool {
    if ro_to_load.is_empty() {
        return true;
    }
    let mut shapes = BTreeMap::new();
    for callee in ro_to_load {
        if let Some(Ok(pre_vf)) = state
            .funcs
            .get(callee)
            .or_else(|| cfg.built_funcs.get(callee))
        {
            shapes.insert(
                callee.clone(),
                crate::opt::inline::pre_inline_callee_shape(pre_vf.as_func()),
            );
        }
    }
    *reloaded_ro_pre_shapes = (!shapes.is_empty()).then_some(shapes);
    let refs: Vec<&JsName> = ro_to_load.iter().collect();
    if !load_keep_callees_batch(state, &refs, ctx.prev, cfg, post_boundary) {
        ctx.bail("ro_r0_inner_later");
        return false;
    }
    for callee in ro_to_load {
        cg_dirty.insert(callee.clone());
    }
    let to_measure: Vec<(&JsName, &Func, &Interns)> = ro_to_load
        .iter()
        .filter_map(|callee| {
            let vf = state.funcs.get(callee)?.as_ref().ok()?;
            let interns = state
                .interns
                .get(callee)
                .map(Arc::as_ref)
                .or_else(|| cfg.table.get(callee).and_then(|it| it.jir.interns()))?;
            Some((callee, vf.as_func(), interns))
        })
        .collect();
    let measured: Vec<(JsName, u64)> = if to_measure.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&to_measure, |&(callee, func, interns)| {
            let (post_b, _) = estimate_inline_cost(func, interns, empty_renames, opts);
            (callee.clone(), post_b)
        })
    } else {
        to_measure
            .iter()
            .map(|&(callee, func, interns)| {
                let (post_b, _) = estimate_inline_cost(func, interns, empty_renames, opts);
                (callee.clone(), post_b)
            })
            .collect()
    };
    let mut next_ro_sizes: BTreeMap<JsName, u64> = BTreeMap::new();
    for (callee, post_b) in measured {
        if sizes.get(&callee).copied() != Some(post_b) {
            next_ro_sizes.insert(callee, post_b);
        }
    }
    if !next_ro_sizes.is_empty() {
        *read_only_post_sizes = Some(next_ro_sizes);
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal partition-inline driver threading incremental replay, budget tracing, metadata reuse, and zero-clone snapshot capture"
)]
fn run_partition_inline(
    slice: &ThinLtoPartitionSlice,
    cfg: &PhaseOConfig<'_>,
    inline_fat_str: bool,
    state: &mut PartitionPhaseOState,
    outer_round: usize,
    mut inc_ctx: Option<&mut IncrementalInlineCtx<'_>>,
    read_only_pre_shapes: Option<&BTreeMap<JsName, crate::opt::inline::PreInlineCalleeShape>>,
    mut capture: Option<&mut InlineCapture>,
    cg_cache: &mut callgraph::IncrementalCallgraph,
    cg_dirty: &mut BTreeSet<JsName>,
) -> InlineStats {
    const MAX_INLINE_ROUNDS: usize = 3;

    let table = cfg.table;
    let env = cfg.env;
    let empty_renames: BTreeMap<String, String> = BTreeMap::new();
    let opts = env.opts;
    let max_inline_rounds = if PassConfig::from_opts(opts).multi_round_inline() {
        MAX_INLINE_ROUNDS
    } else {
        1
    };
    let has_inline_imports = !slice.inline_imports.is_empty();
    let load_origins = partition::needs_origins(opts);

    let PartitionInlineInit {
        mut graph,
        mut sizes,
        mut read_only_post_sizes,
        mut own_refs,
        mut seen_import_calls,
    } = init_partition_inline_state(
        slice,
        cfg,
        state,
        opts,
        &empty_renames,
        inc_ctx.as_deref(),
        outer_round,
        cg_cache,
        cg_dirty,
    );

    if let Some(cap) = capture.as_deref_mut() {
        if outer_round < 2 {
            for name in &state.own_fn_set {
                if let Some(callees) = graph.callees.get(name) {
                    cap.round_direct_callees[outer_round]
                        .insert(name.clone(), Arc::new(callees.clone()));
                }
            }
            for imp in &slice.inline_imports {
                if let Some(&b) = sizes.get(imp) {
                    if outer_round == 0 {
                        cap.import_pre_bytes.insert(imp.clone(), b);
                    } else if cap.import_pre_bytes.get(imp).copied() != Some(b) {
                        cap.import_r1_bytes.insert(imp.clone(), b);
                    }
                }
            }
        }
    }

    // Merge cached `Keep` refs when running dirty-closure incremental Phase O so
    // `compute_partition_sole_maps` sees exact full-partition referrer counts.
    if let Some(ctx) = inc_ctx.as_deref_mut() {
        let enter_b = (outer_round > 0).then_some(PhaseOBoundary::PreR1);
        if !merge_keep_refs_for_inline_round(
            slice,
            cfg,
            &empty_renames,
            ctx,
            &state.own_fn_set,
            &mut own_refs,
            enter_b,
            false,
            false,
            outer_round > 0,
        ) {
            return InlineStats::default();
        }
    }

    // Under saturated-budget replay for this outer round's inner round 0, verify `work_set`'s
    // direct callgraph edges into `keep_set` match `prev` so `keep_set` preserves Tarjan order.
    if let Some(ctx) = inc_ctx.as_deref_mut() {
        let round_hit_budget = outer_round < 2
            && ctx.prev.inline_round_traces[outer_round][0]
                .as_ref()
                .is_some_and(|t| t.hit_program_budget);
        if round_hit_budget
            && !work_keep_callgraph_edges_match_prev(
                &state.own_fn_set,
                ctx.keep_set,
                &graph,
                ctx.prev,
                outer_round,
                0,
            )
        {
            ctx.bail("budget_tarjan");
            return InlineStats::default();
        }
        // Check `reaching_imports`: fail closed if any reaching import calls a `keep_set` callee
        // that was modified in `prev` for this outer round (since `keep_set` does not run to wake
        // that import dynamically), or if outer round 1's modified reaching import exposes a new
        // edge into `keep_set` under saturated-budget replay.
        let prev_round_mod = if outer_round == 0 {
            &ctx.prev.r0_inline_items
        } else {
            &ctx.prev.r1_modified_items
        };
        for imp in ctx.reaching_imports {
            if let Some(callees) = graph.callees.get(imp) {
                if callees
                    .iter()
                    .any(|c| ctx.keep_set.contains(c) && prev_round_mod.contains(c))
                {
                    ctx.bail("imp_keep_mod");
                    return InlineStats::default();
                }
                if outer_round == 1
                    && round_hit_budget
                    && state.inline_stats.items.contains(imp)
                    && callees.iter().any(|c| ctx.keep_set.contains(c))
                {
                    ctx.bail("budget_tarjan");
                    return InlineStats::default();
                }
            }
        }
    }

    // Partition-local byte budget denominator: strictly independent of sibling partitions, and
    // computed fresh per outer round (`outer_round == 0` uses post-pre-inline sizes; `outer_round
    // == 1` uses post-R0 sizes) so dirty-closure replay matches full-partition execution bit-for-bit.
    let speed_profile = matches!(opts.profile(), Some(crate::opts::Profile::ReleaseSpeed));
    let part_bytes: u64 = match inc_ctx.as_deref_mut() {
        Some(ctx) => {
            let work_bytes: u64 = state
                .own_fn_set
                .iter()
                .map(|name| {
                    sizes
                        .get(name)
                        .copied()
                        .unwrap_or_else(|| table.get(name).map_or(0, |it| it.js.len() as u64))
                })
                .sum();
            let keep_bytes: u64 = if outer_round == 0 {
                ctx.keep_set
                    .iter()
                    .map(|k| {
                        ctx.prev
                            .item_pre_inline_bytes
                            .get(k)
                            .copied()
                            .unwrap_or_else(|| table.get(k).map_or(0, |it| it.js.len() as u64))
                    })
                    .sum()
            } else {
                if ctx.prev.r1_part_budget.is_none() {
                    ctx.bail("new_r1_not_in_prev");
                    return InlineStats::default();
                }
                ctx.keep_set
                    .iter()
                    .map(|k| {
                        prev_r1_pre_bytes(ctx.prev, k)
                            .unwrap_or_else(|| table.get(k).map_or(0, |it| it.js.len() as u64))
                    })
                    .sum()
            };
            let pb = work_bytes.saturating_add(keep_bytes);
            let actual_budget = inline_program_budget(speed_profile, pb);
            if outer_round < 2 {
                ctx.actual_part_bytes[outer_round] = Some(pb);
                ctx.actual_part_budget[outer_round] = Some(actual_budget);
                let prev_round_budget = if outer_round == 0 {
                    ctx.prev.part_budget
                } else {
                    ctx.prev.r1_part_budget.unwrap_or(ctx.prev.part_budget)
                };
                if actual_budget != prev_round_budget
                    && ctx.prev.inline_round_traces[outer_round]
                        .iter()
                        .flatten()
                        .any(|t| t.hit_program_budget)
                {
                    const SIZE_WAVE_BUDGET_THRESHOLD: u64 = 8_192;
                    let use_waves_for = |b: u64| !speed_profile || b < SIZE_WAVE_BUDGET_THRESHOLD;
                    if use_waves_for(prev_round_budget) != use_waves_for(actual_budget) {
                        ctx.bail("budget_changed");
                        return InlineStats::default();
                    }
                }
            }
            pb
        }
        None => state
            .own_fn_set
            .iter()
            .map(|name| {
                sizes
                    .get(name)
                    .copied()
                    .unwrap_or_else(|| table.get(name).map_or(0, |it| it.js.len() as u64))
            })
            .sum(),
    };
    let actual_budget = inline_program_budget(speed_profile, part_bytes);

    let (mut local_referrers, mut imported_sole) = {
        let _prof = crate::profile::scope("phase_o.inline.sole_maps");
        compute_partition_sole_maps(slice, &own_refs, table, None)
    };
    let zombie_free = |name: &JsName| table.get(name).is_some_and(|item| item.zombies.is_empty());

    // Soundness check for outer rounds 0 and 1: verify that actual entering `local_referrers`
    // agrees with `prev`'s cached `local_referrers` for every `local_only_callee` touching
    // `keep_set`.
    if let Some(ctx) = inc_ctx.as_deref_mut() {
        let matches = if outer_round == 0 {
            local_referrers_match_for_keep(
                &ctx.prev.item_local_referrers,
                &local_referrers,
                slice,
                ctx.keep_set,
            )
        } else if outer_round == 1 {
            ctx.prev.r1_local_referrers.as_ref().is_some_and(|prev_r1| {
                local_referrers_match_for_keep(prev_r1, &local_referrers, slice, ctx.keep_set)
            })
        } else {
            false
        };
        if !matches {
            ctx.bail("sole_ref_changed");
            return InlineStats::default();
        }
    }

    if outer_round == 0 {
        if let Some(cap) = capture.as_deref_mut() {
            record_inline_capture_pre_metrics(
                cap,
                slice,
                &state.own_fn_set,
                &graph,
                &sizes,
                &own_refs,
                &local_referrers,
                &imported_sole,
                part_bytes,
                speed_profile,
            );
        }
    } else if outer_round == 1 {
        if let Some(cap) = capture.as_deref_mut() {
            cap.r1_part_bytes = Some(part_bytes);
            cap.r1_local_referrers = Some(local_referrers.clone());
            for name in &state.own_fn_set {
                if let Some(&b) = sizes.get(name) {
                    cap.r1_pre_bytes.insert(name.clone(), b);
                }
            }
        }
    }

    let mut eligible = state.own_fn_set.clone();
    let mut total_stats = InlineStats::default();
    let mut ran_inner = [false; MAX_INLINE_ROUNDS];
    let mut verified_inner_sole = [false; MAX_INLINE_ROUNDS];
    let mut round = 0usize;
    let mut reloaded_ro_pre_shapes: Option<
        BTreeMap<JsName, crate::opt::inline::PreInlineCalleeShape>,
    > = None;

    // Two-level epoch loop: `metadata` borrows `&state.interns/origins/summaries` immutably while
    // mutating `&mut state.funcs` directly, reusing the full 1,000+-entry `metadata` map across
    // consecutive inner rounds whenever `shared_interns` is empty and no `read_only_callee` needs
    // to reload at an intermediate boundary.
    while round < max_inline_rounds {
        let mut metadata = {
            let _prof = crate::profile::scope("phase_o.inline.meta");
            collect_inline_round_metadata(
                &state.part_scope,
                table,
                &state.interns,
                &state.origins,
                &state.summaries,
                load_origins,
            )
        };
        let mut epoch_interns_map: Option<BTreeMap<JsName, &Interns>> = None;
        let mut dirty_meta_items: BTreeSet<JsName> = BTreeSet::new();
        let mut pending_new_interns: Vec<(JsName, Arc<Interns>)> = Vec::new();
        let mut pending_deferred_advance: Option<DeferredInlineAdvance> = None;
        let mut pending_ro_reloads: Option<(Vec<JsName>, PhaseOBoundary)> = None;
        let mut done_all_rounds = false;
        let mut bailed_early = false;

        while round < max_inline_rounds {
            ran_inner[round] = true;
            let pre_mut_boundary = match (outer_round, round) {
                (0, 0) => None,
                (0, 1) => Some(PhaseOBoundary::PostR0I0),
                (0, 2) => Some(PhaseOBoundary::PostR0I1),
                (1, 0) => Some(PhaseOBoundary::PreR1),
                (1, 1) => Some(PhaseOBoundary::PostR1I0),
                (1, 2) => Some(PhaseOBoundary::PostR1I1),
                _ => None,
            };
            let record_pre_mutation = capture.is_some() && pre_mut_boundary.is_some();

            // When reusing `metadata` across inner rounds in the same epoch, preserve pre-round
            // owned origins/summaries for the tiny set of items already modified earlier in this
            // epoch so `pre_mut_boundary` records exact post-(round-1) snapshots.
            let pre_round_meta: BTreeMap<JsName, (Option<OriginTable>, Option<ItemSummary>)> =
                if record_pre_mutation && !dirty_meta_items.is_empty() {
                    dirty_meta_items
                        .iter()
                        .filter_map(|name| {
                            let m = metadata.get(name)?;
                            let orig = match &m.origins {
                                Some(Cow::Owned(o)) => Some(o.clone()),
                                _ => state.origins.get(name).cloned(),
                            };
                            let sum = match &m.summary {
                                Some(Cow::Owned(s)) => Some(s.clone()),
                                _ => state.summaries.get(name).cloned(),
                            };
                            Some((name.clone(), (orig, sum)))
                        })
                        .collect()
                } else {
                    BTreeMap::new()
                };

            let run_out = {
                let sole = |callee: &JsName, caller: &JsName| -> bool {
                    (slice.local_only_callees.contains(callee)
                        && local_referrers.get(callee).and_then(Option::as_ref) == Some(caller))
                        || imported_sole.get(callee) == Some(caller)
                };
                let measure_imported =
                    |name: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
                        let item = table.get(name)?;
                        item.jir.summary()?;
                        item.jir.body_ref()?;
                        Some(estimate_inline_cost(
                            func.as_func(),
                            &meta.interns,
                            &empty_renames,
                            opts,
                        ))
                    };

                // Build the round's `dirty_work_set`: `work_set` plus any `reaching_imports`
                // present in `graph.callees` (so waking a reaching import at a strictly higher
                // wave level runs it at its exact wave position instead of bailing with
                // `DynamicExternal`). Initial `eligible_callers` stays `work_set` so
                // `reaching_imports` still wake strictly on caller modification, matching
                // full-partition execution bit-for-bit.
                let round_replay_work_set: Option<BTreeSet<JsName>> =
                    inc_ctx.as_deref().map(|ctx| {
                        let mut ws = state.own_fn_set.clone();
                        for imp in ctx.reaching_imports {
                            if graph.callees.contains_key(imp) {
                                ws.insert(imp.clone());
                            }
                        }
                        ws
                    });

                let incremental_budget = if outer_round < 2 && round < 3 {
                    inc_ctx.as_deref().and_then(|ctx| {
                        let prev_trace =
                            ctx.prev.inline_round_traces[outer_round][round].as_ref()?;
                        if !prev_trace.hit_program_budget {
                            return None;
                        }
                        let replay_ws = round_replay_work_set.as_ref().unwrap_or(&state.own_fn_set);
                        let prev_work_growth: i64 = replay_ws
                            .iter()
                            .filter_map(|w| prev_trace.item_growth_delta.get(w).copied())
                            .sum();
                        Some(InlineIncrementalBudget {
                            prev_trace,
                            prev_work_growth,
                            same_partition_scope: ctx.same_partition_scope,
                        })
                    })
                } else {
                    None
                };

                let prev_item_levels =
                    if incremental_budget.is_none() && outer_round < 2 && round < 3 {
                        inc_ctx.as_deref().and_then(|ctx| {
                            if !ctx.same_partition_scope {
                                return None;
                            }
                            let pt = ctx.prev.inline_round_traces[outer_round][round].as_ref()?;
                            if pt.used_waves && (round == 0 || !pt.level_growth.is_empty()) {
                                Some(&pt.item_level)
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    };

                crate::opt::inline::run_with_shared_interns_filtered_opts(
                    &mut state.funcs,
                    &mut metadata,
                    InlineConfig {
                        graph: &graph,
                        items: env.items,
                        measure: &measure_imported,
                        sole_referrer: &sole,
                        zombie_free: &zombie_free,
                        program_bytes: part_bytes,
                        sizes: &sizes,
                        allow_std_post_repr: true,
                        profile: opts.profile(),
                        call_retargets: None,
                        fat_str: inline_fat_str,
                    },
                    InlineRunOpts {
                        eligible_callers: Some(std::mem::take(&mut eligible)),
                        dirty_work_set: round_replay_work_set.as_ref(),
                        read_only_post_sizes: read_only_post_sizes.as_ref(),
                        read_only_callees: inc_ctx.as_deref().map(|ctx| ctx.read_only_callees),
                        read_only_pre_shapes: if round == 0 {
                            read_only_pre_shapes
                        } else {
                            reloaded_ro_pre_shapes.as_ref()
                        },
                        prev_item_levels,
                        record_budget_trace: outer_round < 2
                            && round < 3
                            && capture.is_some()
                            && incremental_budget.is_none(),
                        incremental_budget,
                        record_pre_mutation,
                    },
                )
            };

            let _prof_apply = crate::profile::scope("phase_o.inline.round_apply");
            let mut round_stats = run_out.stats;
            let round_trace = run_out.budget_trace;
            let inc_outcome = run_out.incremental_outcome;
            let pre_mutation_funcs = run_out.pre_mutation_funcs;

            // Mark every mutated function dirty in `cg_dirty` (even if we break after this round)
            // so skipped-inner-round checks and outer round 1 see exact edges.
            for name in &round_stats.items {
                cg_dirty.insert(name.clone());
                if let Some(m) = metadata.get(name) {
                    if matches!(m.origins, Some(Cow::Owned(_)))
                        || matches!(m.summary, Some(Cow::Owned(_)))
                    {
                        dirty_meta_items.insert(name.clone());
                    }
                }
            }

            // Record zero-clone pre-mutation boundary snapshots BEFORE applying updated interns,
            // origins, and summaries to `state`. Deliberately skip `new_interns` because CGU
            // universe upgrades are append-only monotonic supersets that leave unmutated
            // functions' IR identical.
            if let (Some(cap), Some(boundary)) = (capture.as_deref_mut(), pre_mut_boundary) {
                let slot = &mut cap.boundary_raw[boundary.index()];
                for (name, old_vf) in pre_mutation_funcs {
                    if state.own_fn_set.contains(&name) && !slot.contains_key(&name) {
                        let (origins, summary) = if let Some((o, s)) = pre_round_meta.get(&name) {
                            (o.clone(), s.clone())
                        } else {
                            (
                                state.origins.get(&name).cloned(),
                                state.summaries.get(&name).cloned(),
                            )
                        };
                        slot.insert(
                            name.clone(),
                            RawPhaseOSnapshot {
                                func: old_vf,
                                interns: state.interns.get(&name).map(Arc::clone),
                                origins,
                                summary,
                            },
                        );
                    }
                }
                for name in &round_stats.items {
                    if state.own_fn_set.contains(name)
                        && !slot.contains_key(name)
                        && dirty_meta_items.contains(name)
                    {
                        if let Some(Ok(vf)) = state.funcs.get(name) {
                            let (origins, summary) = if let Some((o, s)) = pre_round_meta.get(name)
                            {
                                (o.clone(), s.clone())
                            } else {
                                (
                                    state.origins.get(name).cloned(),
                                    state.summaries.get(name).cloned(),
                                )
                            };
                            slot.insert(
                                name.clone(),
                                RawPhaseOSnapshot {
                                    func: vf.clone(),
                                    interns: state.interns.get(name).map(Arc::clone),
                                    origins,
                                    summary,
                                },
                            );
                        }
                    }
                }
            }

            if outer_round < 2 && round < 3 {
                if let Some(out) = inc_outcome {
                    if !out.verified_exact {
                        if let Some(ctx) = inc_ctx.as_deref_mut() {
                            ctx.budget_replay_fail = out.fail_reason;
                            ctx.bail("budget_replay");
                        }
                        bailed_early = true;
                        break;
                    }
                    if let Some(ctx) = inc_ctx.as_deref_mut() {
                        ctx.round_outcomes[outer_round][round] = Some(out);
                    }
                    if round > 0 {
                        if let Some(cap) = capture.as_deref_mut() {
                            for name in &state.own_fn_set {
                                if let Some(callees) = graph.callees.get(name) {
                                    cap.inner_round_direct_callees[outer_round][round - 1]
                                        .insert(name.clone(), Arc::new(callees.clone()));
                                }
                            }
                        }
                    }
                }
                if let (Some(cap), Some(mut trace)) = (capture.as_deref_mut(), round_trace) {
                    if round > 0 && trace.hit_program_budget {
                        for name in &state.own_fn_set {
                            if let Some(callees) = graph.callees.get(name) {
                                cap.inner_round_direct_callees[outer_round][round - 1]
                                    .insert(name.clone(), Arc::new(callees.clone()));
                            }
                        }
                    } else if round > 0 {
                        // Compact non-budget-hit inner-round traces to keep RAM negligible.
                        trace.item_level.clear();
                        trace.level_growth.clear();
                        trace.level_max_accepted.clear();
                        trace.level_min_rejected.clear();
                    }
                    cap.inline_round_traces[outer_round][round] = Some(trace);
                }
                if outer_round == 0 && round == 0 {
                    if let Some(cap) = capture.as_deref_mut() {
                        for (name, &(bytes, _)) in &round_stats.measurements {
                            if state.own_fn_set.contains(name)
                                && cap.pre_bytes.get(name).copied() != Some(bytes)
                            {
                                cap.post_bytes.insert(name.clone(), bytes);
                            }
                        }
                    }
                } else if outer_round == 1 && round == 0 {
                    if let Some(cap) = capture.as_deref_mut() {
                        for (name, &(bytes, _)) in &round_stats.measurements {
                            if state.own_fn_set.contains(name)
                                && cap.r1_pre_bytes.get(name).copied() != Some(bytes)
                            {
                                cap.r1_post_bytes.insert(name.clone(), bytes);
                            }
                        }
                    }
                }
            }

            // For inner rounds > 0 that did NOT use wave budget replay, check budget headroom
            // immediately against `prev`'s keep growth for that exact inner round and outer-round
            // budget.
            if round > 0 && outer_round < 2 {
                if let Some(ctx) = inc_ctx.as_deref_mut() {
                    if ctx.round_outcomes[outer_round][round].is_none()
                        && ctx.flags.has(IncInlineFlags::BUDGET_REPLAY)
                    {
                        let prev_keep_g = ctx.prev.inline_round_traces[outer_round][round]
                            .as_ref()
                            .map_or(0, |pt| {
                                let pw: i64 = ctx
                                    .replay_work_set
                                    .iter()
                                    .filter_map(|w| pt.item_growth_delta.get(w).copied())
                                    .sum();
                                pt.final_growth.saturating_sub(pw)
                            });
                        if round_stats.hit_program_budget
                            || prev_keep_g.saturating_add(round_stats.max_round_growth.max(0))
                                >= actual_budget as i64
                        {
                            ctx.bail("inner_later_budget");
                            bailed_early = true;
                            break;
                        }
                    }
                }
            }

            // Fold previous round's `read_only_post_sizes` into `sizes` so `sizes` reflects exact
            // end-of-`round` byte sizes entering `round + 1`.
            if let Some(applied_ro) = read_only_post_sizes.take() {
                for (name, bytes) in applied_ro {
                    sizes.insert(name, bytes);
                }
            }

            let applied = round_stats.applied;
            if round > 0 && applied > 0 {
                if let Some(cap) = capture.as_deref_mut() {
                    cap.had_multi_round = true;
                }
            }
            let recheck = std::mem::take(&mut round_stats.recheck_next_round);
            let measurements = std::mem::take(&mut round_stats.measurements);
            let can_continue = round + 1 < max_inline_rounds
                && applied > 0
                && !recheck.is_empty()
                && has_inline_imports;
            let changed_items = if can_continue || capture.is_some() || inc_ctx.is_some() {
                round_stats.items.clone()
            } else {
                BTreeSet::new()
            };
            total_stats.merge(round_stats);
            drop(_prof_apply);

            let deferred = DeferredInlineAdvance {
                round,
                applied,
                recheck,
                changed_items,
                measurements,
            };

            if !run_out.shared_interns.is_empty() {
                for (name, meta) in &metadata {
                    let uk = InternsKey::of(meta.universe).as_usize();
                    if let Some(shared) = run_out.shared_interns.get(&uk) {
                        pending_new_interns.push((name.clone(), Arc::clone(shared)));
                    }
                }
                pending_deferred_advance = Some(deferred);
                break;
            }

            let im = epoch_interns_map.get_or_insert_with(|| {
                build_part_interns_map(&state.part_scope, table, &state.interns)
            });
            match advance_inline_round_state(
                slice,
                cfg,
                &state.own_fn_set,
                &state.funcs,
                im,
                opts,
                &empty_renames,
                outer_round,
                max_inline_rounds,
                has_inline_imports,
                &mut capture,
                deferred,
                &mut sizes,
                &mut own_refs,
                &mut seen_import_calls,
                &mut graph,
                &mut local_referrers,
                &mut imported_sole,
                &mut eligible,
                &mut inc_ctx,
                cg_cache,
                cg_dirty,
                &mut verified_inner_sole,
            ) {
                AdvanceInlineRoundOutcome::Done => {
                    done_all_rounds = true;
                    break;
                }
                AdvanceInlineRoundOutcome::Bailed => {
                    bailed_early = true;
                    break;
                }
                AdvanceInlineRoundOutcome::NextRound {
                    next_round,
                    post_boundary,
                    ro_to_load,
                } => {
                    round = next_round;
                    if !ro_to_load.is_empty() {
                        pending_ro_reloads = Some((ro_to_load, post_boundary));
                        break;
                    }
                    // Neither `shared_interns` nor any `read_only_callee` changed: reuse
                    // `metadata` and `epoch_interns_map` directly in `round + 1`!
                }
            }
        }

        // Flush ONLY modified `dirty_meta_items` out of `metadata` before dropping it.
        let mut flushed_origins: Vec<(JsName, OriginTable)> = Vec::new();
        let mut flushed_summaries: Vec<(JsName, ItemSummary)> = Vec::new();
        for name in dirty_meta_items {
            if let Some(meta) = metadata.remove(&name) {
                if let Some(Cow::Owned(orig)) = meta.origins {
                    flushed_origins.push((name.clone(), orig));
                }
                if let Some(Cow::Owned(sum)) = meta.summary {
                    flushed_summaries.push((name, sum));
                }
            }
        }
        drop(epoch_interns_map);
        drop(metadata);

        for (name, shared) in pending_new_interns {
            state.interns.insert(name, shared);
        }
        for (name, orig) in flushed_origins {
            state.origins.insert(name, orig);
        }
        for (name, sum) in flushed_summaries {
            state.summaries.insert(name, sum);
        }

        if bailed_early {
            return total_stats;
        }
        if let Some(deferred) = pending_deferred_advance {
            let im = build_part_interns_map(&state.part_scope, table, &state.interns);
            match advance_inline_round_state(
                slice,
                cfg,
                &state.own_fn_set,
                &state.funcs,
                &im,
                opts,
                &empty_renames,
                outer_round,
                max_inline_rounds,
                has_inline_imports,
                &mut capture,
                deferred,
                &mut sizes,
                &mut own_refs,
                &mut seen_import_calls,
                &mut graph,
                &mut local_referrers,
                &mut imported_sole,
                &mut eligible,
                &mut inc_ctx,
                cg_cache,
                cg_dirty,
                &mut verified_inner_sole,
            ) {
                AdvanceInlineRoundOutcome::Done => break,
                AdvanceInlineRoundOutcome::Bailed => return total_stats,
                AdvanceInlineRoundOutcome::NextRound {
                    next_round,
                    post_boundary,
                    ro_to_load,
                } => {
                    round = next_round;
                    if !ro_to_load.is_empty() {
                        if let Some(ctx) = inc_ctx.as_deref_mut() {
                            if !apply_inner_round_ro_reloads(
                                state,
                                &ro_to_load,
                                post_boundary,
                                ctx,
                                cfg,
                                &empty_renames,
                                opts,
                                &sizes,
                                &mut read_only_post_sizes,
                                &mut reloaded_ro_pre_shapes,
                                cg_dirty,
                            ) {
                                return total_stats;
                            }
                        }
                    }
                }
            }
        } else if let Some((ro_to_load, post_boundary)) = pending_ro_reloads {
            if let Some(ctx) = inc_ctx.as_deref_mut() {
                if !apply_inner_round_ro_reloads(
                    state,
                    &ro_to_load,
                    post_boundary,
                    ctx,
                    cfg,
                    &empty_renames,
                    opts,
                    &sizes,
                    &mut read_only_post_sizes,
                    &mut reloaded_ro_pre_shapes,
                    cg_dirty,
                ) {
                    return total_stats;
                }
            }
        }
        if done_all_rounds {
            break;
        }
    }

    // If `work_set` skipped inner round `ir` (`1` or `2`), verify BOTH:
    // 1. Dynamic `sole_maps` (`local_referrers`, `imported_sole`) and `live_items` eligibility
    //    whenever `prev` had any `keep_set` candidate in `(outer_round, ir)`.
    // 2. Budget and Tarjan edge invariants whenever `prev` hit program budget in `(outer_round, ir)`.
    if let Some(ctx) = inc_ctx {
        if outer_round < 2 {
            let mut cur_graph: Option<callgraph::Callgraph> = None;
            for (ir, &did_run) in ran_inner.iter().enumerate().take(max_inline_rounds).skip(1) {
                if did_run {
                    continue;
                }
                if !verified_inner_sole[ir] {
                    if let Some(prev_sole) = ctx.prev.inner_round_sole[outer_round][ir - 1].as_ref()
                    {
                        if inner_sole_touches_keep(prev_sole, ctx.keep_set) {
                            let enter_boundary = match (outer_round, ir) {
                                (0, 1) => PhaseOBoundary::PostR0I0,
                                (0, 2) => PhaseOBoundary::PostR0I1,
                                (1, 1) => PhaseOBoundary::PostR1I0,
                                _ => PhaseOBoundary::PostR1I1,
                            };
                            if !merge_keep_refs_for_inline_round(
                                slice,
                                cfg,
                                &empty_renames,
                                ctx,
                                &state.own_fn_set,
                                &mut own_refs,
                                Some(enter_boundary),
                                true,
                                true,
                                true,
                            ) {
                                return total_stats;
                            }
                            let (live_items, next_local, next_imported) = {
                                let _prof = crate::profile::scope("phase_o.inline.sole_maps");
                                let live =
                                    compute_live_partition_items(slice, &own_refs, cfg.table);
                                let (nl, ni) = compute_partition_sole_maps(
                                    slice,
                                    &own_refs,
                                    cfg.table,
                                    Some(&live),
                                );
                                (live, nl, ni)
                            };
                            if !verify_inner_round_sole_for_keep(
                                prev_sole,
                                &live_items,
                                &next_local,
                                &next_imported,
                                slice,
                                ctx.keep_set,
                            ) {
                                ctx.bail("sole_ref_changed");
                                return total_stats;
                            }
                            if let Some(cap) = capture.as_deref_mut() {
                                cap.inner_round_sole[outer_round][ir - 1] =
                                    Some(CachedInnerRoundSole {
                                        local_referrers: next_local,
                                        imported_sole: next_imported,
                                        candidate_liveness: BTreeMap::new(),
                                    });
                            }
                        }
                    }
                }
                let Some(pt) = ctx.prev.inline_round_traces[outer_round][ir].as_ref() else {
                    continue;
                };
                if !pt.hit_program_budget {
                    continue;
                }
                let prev_work_growth: i64 = ctx
                    .replay_work_set
                    .iter()
                    .filter_map(|w| pt.item_growth_delta.get(w).copied())
                    .sum();
                let work_in_fixup = ctx
                    .replay_work_set
                    .iter()
                    .any(|w| pt.fixup_callers.contains(w));
                if prev_work_growth != 0 || work_in_fixup {
                    ctx.bail("inner_later_budget");
                    return total_stats;
                }
                let prev_round_budget = if outer_round == 0 {
                    ctx.prev.part_budget
                } else {
                    ctx.prev.r1_part_budget.unwrap_or(ctx.prev.part_budget)
                };
                if actual_budget != prev_round_budget
                    && !pt.allows_budget_for_keep(actual_budget, ctx.keep_set)
                {
                    ctx.bail("budget_changed");
                    return total_stats;
                }
                let g = cur_graph.get_or_insert_with(|| {
                    let _prof = crate::profile::scope("phase_o.inline.cg_update");
                    let im = build_part_interns_map(&state.part_scope, table, &state.interns);
                    let synced = cg_cache.sync_and_build(&state.funcs, &im, cg_dirty);
                    cg_dirty.clear();
                    #[cfg(test)]
                    debug_assert_eq!(synced, callgraph::build(&state.funcs, &im));
                    synced
                });
                if !work_keep_callgraph_edges_match_prev(
                    &state.own_fn_set,
                    ctx.keep_set,
                    g,
                    ctx.prev,
                    outer_round,
                    ir,
                ) {
                    ctx.bail("budget_tarjan");
                    return total_stats;
                }
                if let Some(cap) = capture.as_deref_mut() {
                    for name in &state.own_fn_set {
                        if let Some(callees) = g.callees.get(name) {
                            cap.inner_round_direct_callees[outer_round][ir - 1]
                                .insert(name.clone(), Arc::new(callees.clone()));
                        }
                    }
                }
            }
        }
    }

    if let Some(cap) = capture {
        for name in &state.own_fn_set {
            if let Some(r) = own_refs.get(name) {
                cap.post_refs.insert(name.clone(), Arc::clone(r));
            }
        }
    }

    total_stats
}

#[cfg(test)]
mod pre_simplify_tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{CallSemantic, HostPayload, InlineHint};
    use mires_object::jir::types::{IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

    #[test]
    fn wave8_pre_simplify_compact_inline_always_wrappers_collapses_goto_chains() {
        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).expect("non-zero");
        let t_obj = TypeId(1);
        interns.types.insert(TypeDescriptor {
            id: t_obj,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_obj),
        });
        let s_marker_fn = interns.intern_str("mires$host$marker$h0123456789abcdef");
        let s_marker_sec = interns.intern_str("mires.host.rawfromjs");
        let s_assign_fn = interns.intern_str("mires_react$__private$assign$h0123456789abcdef");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");

        let mk_wrapper = |hint: InlineHint, with_invoke: bool, extra_blocks: usize| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 42,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: hint,
                    },
                    arguments: vec![t_obj, t_obj],
                    result: t_obj,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_src = b.param(t_obj, OriginId(0));
            let p_dst = b.param(t_obj, OriginId(0));
            let mut cur_bb = e;
            let mut cur_src = p_src;
            for step in 0..extra_blocks {
                let next_bb = b.block();
                if step == 0 && with_invoke {
                    let uw_bb = b.block();
                    b.terminate(uw_bb, RTerm::Unreachable);
                    cur_src = b.invoke_op(
                        cur_bb,
                        mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100 + step as u64,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_marker_fn,
                            },
                            args: vec![cur_src],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Marker {
                                section: s_marker_sec,
                                def: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 100,
                                },
                                helpers: Vec::new(),
                            }),
                        },
                        t_obj,
                        OriginId(0),
                        BlockTarget::bare(next_bb),
                        BlockTarget::bare(uw_bb),
                    );
                } else {
                    cur_src = b.op(
                        cur_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100 + step as u64,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_marker_fn,
                            },
                            args: vec![cur_src],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Marker {
                                section: s_marker_sec,
                                def: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 100,
                                },
                                helpers: Vec::new(),
                            }),
                        },
                        t_obj,
                        OriginId(0),
                    );
                    b.terminate(cur_bb, RTerm::Goto(BlockTarget::bare(next_bb)));
                }
                cur_bb = next_bb;
            }
            let _ = b.op(
                cur_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: s_assign_fn,
                    },
                    args: vec![p_dst, cur_src],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                },
                t_obj,
                OriginId(0),
            );
            b.terminate(cur_bb, RTerm::Return(Some(p_dst)));
            b.finish()
        };

        let shared = Arc::new(interns);
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let empty_renames = BTreeMap::new();
        let table = BTreeMap::new();

        let n_ok = JsName::from("spread_always");
        let n_hint = JsName::from("spread_hint");
        let n_invoke = JsName::from("spread_invoke");
        let n_huge = JsName::from("spread_many_blocks");

        let f_ok = mk_wrapper(InlineHint::Always, false, 4);
        let f_hint = mk_wrapper(InlineHint::Hint, false, 4);
        let f_invoke = mk_wrapper(InlineHint::Always, true, 4);
        let f_huge = mk_wrapper(InlineHint::Always, false, 18);

        let before_bytes = estimate_inline_cost(&f_ok, &shared, &empty_renames, &opts).0;
        let mut part_funcs = BTreeMap::new();
        let mut part_interns = BTreeMap::new();
        let mut part_scope = BTreeSet::new();
        for (name, func) in [
            (n_ok.clone(), f_ok),
            (n_hint.clone(), f_hint),
            (n_invoke.clone(), f_invoke),
            (n_huge.clone(), f_huge),
        ] {
            let vf = func
                .into_verified::<PreAbi>(&shared.types)
                .expect("verifies");
            part_scope.insert(name.clone());
            part_interns.insert(name.clone(), Arc::clone(&shared));
            part_funcs.insert(name, Ok(vf));
        }

        let (modified, _, failed) = run_partition_pre_simplify_compact_inline_always_wrappers(
            &part_scope,
            &table,
            &part_interns,
            &mut part_funcs,
        );
        assert_eq!(failed, 0);
        assert!(
            modified.contains(&n_ok),
            "compact 5-block #[inline(always)] wrapper must be pre-simplified"
        );
        assert!(
            !modified.contains(&n_hint)
                && !modified.contains(&n_invoke)
                && !modified.contains(&n_huge),
            "non-#[inline(always)], invoke-bearing, and >16-block functions MUST be skipped"
        );
        let after_fn = part_funcs[&n_ok].as_ref().expect("ok").as_func();
        assert_eq!(
            after_fn.blocks.len(),
            1,
            "straight-line Goto chain must collapse to 1 block"
        );
        let after_bytes = estimate_inline_cost(after_fn, &shared, &empty_renames, &opts).0;
        assert!(
            after_bytes < before_bytes,
            "collapsed wrapper must have strictly smaller inline cost ({after_bytes} < {before_bytes})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpt_order_sorts_descending_with_deterministic_slot_tiebreak() {
        assert!(lpt_order(&[]).is_empty());
        assert_eq!(lpt_order(&[500]), vec![0]);
        assert_eq!(
            lpt_order(&[12, 20, 5_000, 15, 20, 8]),
            vec![2, 1, 4, 3, 0, 5]
        );
        assert_eq!(lpt_order(&[200; 10]), (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn run_partition_tasks_matches_sequential_slot_order_across_shapes() {
        let shapes = vec![
            vec![],
            vec![(500usize, 20usize)],
            vec![(12, 3), (5_000, 120), (20, 4), (15, 2)],
            vec![(200, 25); 10],
            vec![(2_000, 50), (1_500, 40), (10, 2), (10, 2)],
        ];
        for entries in shapes {
            let weights: Vec<usize> = entries.iter().map(|&(w, _)| w).collect();
            let expected: Vec<(usize, usize)> = entries
                .iter()
                .enumerate()
                .map(|(pos, &(_, fn_count))| {
                    let inner: Vec<usize> = (0..fn_count).map(|i| pos * 1000 + i).collect();
                    let sum: usize = inner.iter().map(|&x| x * 3 + 1).sum();
                    (pos, sum)
                })
                .collect();
            let got = run_partition_tasks(&weights, |pos| {
                let inner: Vec<usize> = (0..entries[pos].1).map(|i| pos * 1000 + i).collect();
                let mapped = crate::par::map(&inner, |&x| x * 3 + 1);
                (pos, mapped.into_iter().sum::<usize>())
            });
            assert_eq!(got, expected);
        }
    }

    fn mk_vec_drop_test_interns() -> Interns {
        use crate::jir::semantic::DefinitionId;
        use crate::jir::types::{
            AdtKind, DropKind, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::default();
        interns.intern_type(TypeDescriptor {
            id: TypeId(9),
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(TypeId(9)),
        });
        let mut u8_js = JsFacts::plain(TypeId(1));
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        interns.intern_type(TypeDescriptor {
            id: TypeId(1),
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: u8_js,
        });
        let mut drop_layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        drop_layout.drop = DropKind::Own;
        let mk_def = |h| DefinitionId {
            crate_id: 1,
            local_hash: h,
        };
        let mk_struct =
            |id: TypeId, h: u64, args: Vec<TypeId>, candidate: StructCandidate| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: mk_def(h),
                    args,
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: StructMeta {
                            candidate,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: drop_layout,
                js: JsFacts::plain(id),
            };
        interns.intern_type(mk_struct(TypeId(2), 100, Vec::new(), StructCandidate::None));
        interns.intern_type(mk_struct(
            TypeId(3),
            101,
            vec![TypeId(2)],
            StructCandidate::Vec(HeapAllocator::Global),
        ));
        interns.intern_type(mk_struct(
            TypeId(4),
            102,
            vec![TypeId(1)],
            StructCandidate::Vec(HeapAllocator::Global),
        ));
        interns.intern_type(mk_struct(TypeId(5), 103, Vec::new(), StructCandidate::None));
        for (ptr_ty, pointee) in [
            (TypeId(6), TypeId(3)),
            (TypeId(7), TypeId(4)),
            (TypeId(8), TypeId(5)),
        ] {
            interns.intern_type(TypeDescriptor {
                id: ptr_ty,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(ptr_ty),
            });
        }
        interns
    }

    #[test]
    fn scan_pre_o_func_edges_records_only_dropping_global_vec_drop_glues() {
        use crate::jir::repr::{FuncBuilder, OpKind, RTerm, Root};
        use crate::jir::semantic::{
            AbiSignature, DefinitionId, DirectItemRef, DropGlue, ItemId, Signature,
        };
        use mires_object::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
        use mires_object::jir::origin::OriginId;
        use mires_object::object::ItemMap;

        const O: OriginId = OriginId(0);
        const PTR_VEC_DROP: TypeId = TypeId(6);
        const PTR_VEC_U8: TypeId = TypeId(7);
        const PTR_PLAIN: TypeId = TypeId(8);
        const UNIT: TypeId = TypeId(9);

        let mk_interns = mk_vec_drop_test_interns;

        let mk_item = |name: &str, interns: Interns| LinkItem {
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
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::default(),
            jir: LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(JsName::from(name), None).with_thin(Some(
                    mires_object::jir::summary::ThinSummary::new(
                        mires_object::jir::summary::ThinFlags::empty(),
                        16,
                        mires_object::jir::summary::ThinSummaryKind::Function(
                            mires_object::jir::summary::ThinFnSummary {
                                inline_hint: mires_object::jir::semantic::InlineHint::None,
                                block_count: 1,
                                op_count: 1,
                                param_count: 1,
                                call_edges: Vec::new(),
                                dyn_disqualified_traits: Vec::new(),
                                enum_escape_types: Vec::new(),
                                drop_glue_ty: Some(TypeId(1)),
                            },
                        ),
                    ),
                )),
                Arc::new(interns),
            ),
        };
        let mk_id = |h| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_empty_glue = |h: u64, ptr_ty: TypeId, interns: &Interns| {
            let mut b = FuncBuilder::new(
                mk_id(h),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ptr_ty],
                    result: UNIT,
                },
            );
            let _ = b.param(ptr_ty, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("glue verifies")
        };

        let g_vec_drop = JsName::new("core$ptr$drop_glue$vec_drop".to_owned());
        let g_vec_u8 = JsName::new("core$ptr$drop_glue$vec_u8".to_owned());
        let g_plain = JsName::new("core$ptr$drop_glue$plain".to_owned());
        let g_wrapper = JsName::new("core$ptr$drop_glue$wrap".to_owned());

        let i_vd = mk_interns();
        let i_vu = mk_interns();
        let i_pl = mk_interns();
        let mut i_wrap = mk_interns();
        let s_vd_in_wrap = i_wrap.intern_str(g_vec_drop.as_str());

        let mut built_funcs: PreAbiFuncMap = BTreeMap::new();
        built_funcs.insert(
            g_vec_drop.clone(),
            Ok(mk_empty_glue(1, PTR_VEC_DROP, &i_vd)),
        );
        built_funcs.insert(g_vec_u8.clone(), Ok(mk_empty_glue(2, PTR_VEC_U8, &i_vu)));
        built_funcs.insert(g_plain.clone(), Ok(mk_empty_glue(3, PTR_PLAIN, &i_pl)));

        // 1-block wrapper drop glue forwarding to `g_vec_drop`.
        let mut wb = FuncBuilder::new(
            mk_id(4),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![PTR_PLAIN],
                result: UNIT,
            },
        );
        let wp = wb.param(PTR_PLAIN, O);
        wb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(wp),
                path: vec![mires_jir_ssa::repr::Proj::Deref],
                glue: DropGlue::Direct(DirectItemRef {
                    item: mk_id(1),
                    link_name: s_vd_in_wrap,
                }),
            },
            O,
        );
        wb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        built_funcs.insert(
            g_wrapper.clone(),
            Ok(wb
                .finish()
                .into_verified::<PreAbi>(&i_wrap.types)
                .expect("wrapper verifies")),
        );

        let mut table = BTreeMap::new();
        table.insert(g_vec_drop.clone(), mk_item(g_vec_drop.as_str(), i_vd));
        table.insert(g_vec_u8.clone(), mk_item(g_vec_u8.as_str(), i_vu));
        table.insert(g_plain.clone(), mk_item(g_plain.as_str(), i_pl));
        table.insert(g_wrapper.clone(), mk_item(g_wrapper.as_str(), i_wrap));

        // Caller drops all four glues.
        let mut caller_interns = mk_interns();
        let mut cb = FuncBuilder::new(
            mk_id(5),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![PTR_PLAIN],
                result: UNIT,
            },
        );
        let cp = cb.param(PTR_PLAIN, O);
        for (h, g) in [
            (1u64, &g_vec_drop),
            (2, &g_vec_u8),
            (3, &g_plain),
            (4, &g_wrapper),
        ] {
            let sym = caller_interns.intern_str(g.as_str());
            cb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(cp),
                    path: vec![mires_jir_ssa::repr::Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_id(h),
                        link_name: sym,
                    }),
                },
                O,
            );
        }
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let caller_func = cb.finish();

        let (callees, vec_drops) =
            scan_pre_o_func_edges(&caller_func, &caller_interns, &table, &built_funcs);
        assert_eq!(
            callees,
            BTreeSet::from([
                g_vec_drop.clone(),
                g_vec_u8.clone(),
                g_plain.clone(),
                g_wrapper.clone(),
            ])
        );
        // Only `Vec<NeedsDrop, Global>` (direct or reached through 1-block wrapper) is recorded!
        assert_eq!(vec_drops, BTreeSet::from([g_vec_drop]));
    }

    #[test]
    fn boundary_snapshot_forward_scan_returns_exact_intermediate_state() {
        let j = |s: &str| JsName::new(s.to_owned());
        let target = j("callee");
        let mut empty_interns = Interns::default();
        empty_interns.intern_type(mires_object::jir::types::TypeDescriptor {
            id: TypeId(0),
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: mires_object::jir::types::LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: mires_object::jir::types::JsFacts::plain(TypeId(0)),
        });
        let empty_interns = Arc::new(empty_interns);
        let mk_vf = |local_hash: u64| {
            let mut b = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: Vec::new(),
                    result: TypeId(0),
                    abi: AbiSignature::default(),
                },
            );
            b.terminate(RBlockId(0), mires_jir_ssa::repr::RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&empty_interns.types)
                .expect("valid test func")
        };
        let snap_r0i0 = CachedPhaseOSnapshot {
            func: Arc::new(mk_vf(1)),
            interns_idx: 0,
            origins: None,
            summary: None,
        };
        let snap_p6 = CachedPhaseOSnapshot {
            func: Arc::new(mk_vf(2)),
            interns_idx: 0,
            origins: None,
            summary: None,
        };
        let mut boundary_snapshots: [BTreeMap<JsName, CachedPhaseOSnapshot>;
            PhaseOBoundary::COUNT] = std::array::from_fn(|_| BTreeMap::new());
        boundary_snapshots[PhaseOBoundary::PostR0I0.index()].insert(target.clone(), snap_r0i0);
        boundary_snapshots[PhaseOBoundary::PostR0Inline.index()].insert(target.clone(), snap_p6);
        let prev = CachedPartitionPhaseO {
            funcs: BTreeMap::from([(target.clone(), Ok(Arc::new(mk_vf(3))))]),
            interns_pool: vec![Arc::clone(&empty_interns)],
            item_interns: BTreeMap::from([(target.clone(), 0)]),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
            env_key: ZERO_HASH,
            item_fn_keys: BTreeMap::new(),
            import_fn_keys: BTreeMap::new(),
            ext_dep_keys: BTreeMap::new(),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            item_local_referrers: BTreeMap::new(),
            r1_local_referrers: None,
            inner_round_sole: std::array::from_fn(|_| [None, None]),
            item_pre_inline_bytes: BTreeMap::new(),
            item_post_inline_bytes: BTreeMap::new(),
            item_r1_pre_inline_bytes: BTreeMap::new(),
            item_r1_post_inline_bytes: BTreeMap::new(),
            import_pre_inline_bytes: BTreeMap::new(),
            import_r1_inline_bytes: BTreeMap::new(),
            import_jir_deps: BTreeMap::new(),
            item_pre_inline_refs: BTreeMap::new(),
            item_post_inline_refs: BTreeMap::new(),
            item_pre_o_callees: BTreeMap::new(),
            item_devirt_callees: BTreeMap::new(),
            item_vec_drop_callees: BTreeMap::new(),
            item_live_vec_drops: BTreeMap::new(),
            modified_items: BTreeSet::from([target.clone()]),
            boundary_snapshots,
            r0_inline_items: BTreeSet::new(),
            r0_trigger_items: BTreeSet::new(),
            r1_modified_items: BTreeSet::new(),
            pre_devirt_items: BTreeSet::new(),
            r0_post_devirt_items: BTreeSet::new(),
            inline_round_traces: std::array::from_fn(|_| [None, None, None]),
            item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
            item_inner_round_direct_callees: std::array::from_fn(|_| {
                [BTreeMap::new(), BTreeMap::new()]
            }),
            part_budget: 0,
            r1_part_budget: None,
            max_site_charge: 0,
            inline_growth: 0,
            dirty_flags: PhaseODirtyFlags::empty(),
        };

        assert_eq!(
            lookup_keep_boundary_snapshot(&prev, &target, PhaseOBoundary::PostR0I0)
                .unwrap()
                .func
                .item
                .definition
                .local_hash,
            1
        );
        // PostR0I1 was not mutated before PostR0Inline, so forward-scan resolves to PostR0Inline.
        assert_eq!(
            lookup_keep_boundary_snapshot(&prev, &target, PhaseOBoundary::PostR0I1)
                .unwrap()
                .func
                .item
                .definition
                .local_hash,
            2
        );
        assert_eq!(
            lookup_keep_boundary_snapshot(&prev, &target, PhaseOBoundary::PostR0Inline)
                .unwrap()
                .func
                .item
                .definition
                .local_hash,
            2
        );
        // After PostR0Inline, no later boundary was mutated -> None (falls back to `prev.funcs`).
        assert!(lookup_keep_boundary_snapshot(&prev, &target, PhaseOBoundary::PreR0P6c).is_none());
        assert!(keep_mutated_in_range(
            &prev,
            &target,
            PhaseOBoundary::PostR0I0,
            PhaseOBoundary::PostR0Inline.index(),
        ));
        assert!(!keep_mutated_in_range(
            &prev,
            &target,
            PhaseOBoundary::PreR0P6c,
            PhaseOBoundary::PrePostPass.index(),
        ));
    }

    #[test]
    fn inline_stats_merge_preserves_exact_max_round_growth() {
        let mut a = InlineStats {
            max_round_growth: 120,
            ..InlineStats::default()
        };
        let b = InlineStats {
            max_round_growth: 450,
            ..InlineStats::default()
        };
        let c = InlineStats {
            max_round_growth: 80,
            ..InlineStats::default()
        };
        a.merge(b);
        assert_eq!(a.max_round_growth, 450);
        a.merge(c);
        assert_eq!(a.max_round_growth, 450);
    }

    #[test]
    fn expand_dirty_closure_does_not_forward_promote_clean_modified_callees() {
        let j = |s: &str| JsName::new(s.to_owned());
        let shared_leaf = j("shared_leaf");
        let shared_mid = j("shared_mid");
        let dirty_entry = j("dirty_entry");
        let mut items = vec![shared_leaf.clone(), shared_mid.clone(), dirty_entry.clone()];
        for i in 0..16 {
            items.push(j(&format!("clean_caller_{i}")));
        }
        let own_fn_set: BTreeSet<JsName> = items.iter().cloned().collect();
        let slice = ThinLtoPartitionSlice {
            partition: crate::link::partition::PartitionId {
                crate_name: "fanin".to_owned(),
                bucket: 0,
            },
            items,
            inline_imports: BTreeSet::new(),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            relevant_cha: BTreeMap::new(),
            external_deps: BTreeSet::new(),
            narrow_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
            full_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
        };

        let mut cur_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
        cur_pre_o_callees.insert(shared_mid.clone(), Arc::new(BTreeSet::from([shared_leaf])));
        cur_pre_o_callees.insert(
            dirty_entry.clone(),
            Arc::new(BTreeSet::from([shared_mid.clone()])),
        );
        for i in 0..16 {
            cur_pre_o_callees.insert(
                j(&format!("clean_caller_{i}")),
                Arc::new(BTreeSet::from([shared_mid.clone()])),
            );
        }
        let cur_pre_refs = cur_pre_o_callees.clone();
        let cur_vec_drop_callees = BTreeMap::new();

        let prev = CachedPartitionPhaseO {
            funcs: BTreeMap::new(),
            interns_pool: Vec::new(),
            item_interns: BTreeMap::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
            env_key: ZERO_HASH,
            item_fn_keys: BTreeMap::new(),
            import_fn_keys: BTreeMap::new(),
            ext_dep_keys: BTreeMap::new(),
            item_pre_o_callees: cur_pre_o_callees.clone(),
            item_vec_drop_callees: BTreeMap::new(),
            item_live_vec_drops: BTreeMap::new(),
            item_pre_inline_bytes: BTreeMap::new(),
            item_post_inline_bytes: BTreeMap::new(),
            item_r1_pre_inline_bytes: BTreeMap::new(),
            item_r1_post_inline_bytes: BTreeMap::new(),
            import_pre_inline_bytes: BTreeMap::new(),
            import_r1_inline_bytes: BTreeMap::new(),
            import_jir_deps: BTreeMap::new(),
            item_pre_inline_refs: cur_pre_refs.clone(),
            item_post_inline_refs: BTreeMap::new(),
            item_local_referrers: BTreeMap::new(),
            r1_local_referrers: None,
            inner_round_sole: std::array::from_fn(|_| [None, None]),
            item_devirt_callees: BTreeMap::new(),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            modified_items: BTreeSet::from([shared_mid.clone()]),
            boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
            r0_inline_items: BTreeSet::from([shared_mid]),
            r0_trigger_items: BTreeSet::new(),
            r1_modified_items: BTreeSet::new(),
            pre_devirt_items: BTreeSet::new(),
            r0_post_devirt_items: BTreeSet::new(),
            inline_round_traces: std::array::from_fn(|_| [None, None, None]),
            item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
            item_inner_round_direct_callees: std::array::from_fn(|_| {
                [BTreeMap::new(), BTreeMap::new()]
            }),
            part_budget: 0,
            r1_part_budget: None,
            inline_growth: 0,
            max_site_charge: 0,
            dirty_flags: PhaseODirtyFlags::empty(),
        };

        let DirtyClosureExpansion { work_set, .. } = expand_dirty_closure_work_set(
            &slice,
            &BTreeMap::new(),
            &prev,
            &own_fn_set,
            &cur_pre_o_callees,
            &BTreeMap::new(),
            &cur_vec_drop_callees,
            &cur_pre_refs,
            BTreeSet::from([dirty_entry.clone()]),
            &BTreeSet::new(),
            true,
            &BTreeSet::new(),
        );
        // Strictly upward-closed: `shared_mid` is clean (even though it was modified in `prev`),
        // so it must NOT be forward-promoted and none of the 16 clean callers may enter `work_set`.
        assert_eq!(work_set, BTreeSet::from([dirty_entry]));
    }

    #[test]
    fn expand_dirty_closure_skips_saturated_vec_drop_co_callers_and_expands_unsaturated() {
        let j = |s: &str| JsName::new(s.to_owned());
        let g_sat = j("core$ptr$drop_glue$vec_sat");
        let g_unsat = j("core$ptr$drop_glue$vec_unsat");
        let dirty = j("dirty_fn");
        let sat_callers: Vec<JsName> = (0..4)
            .map(|i| j(&format!("keep_sat_dropper_{i}")))
            .collect();
        let unsat_co = j("keep_unsat_dropper");

        let mut own_fn_set = BTreeSet::from([dirty.clone(), unsat_co.clone()]);
        own_fn_set.extend(sat_callers.iter().cloned());

        let mut cur_vec_drop_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
        cur_vec_drop_callees.insert(dirty.clone(), Arc::new(BTreeSet::from([g_sat.clone()])));
        for c in &sat_callers {
            cur_vec_drop_callees.insert(c.clone(), Arc::new(BTreeSet::from([g_sat.clone()])));
        }
        cur_vec_drop_callees.insert(
            unsat_co.clone(),
            Arc::new(BTreeSet::from([g_unsat.clone()])),
        );

        let mut item_live_vec_drops: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
        item_live_vec_drops.insert(dirty.clone(), Arc::new(BTreeSet::from([g_sat.clone()])));
        for c in &sat_callers {
            item_live_vec_drops.insert(c.clone(), Arc::new(BTreeSet::from([g_sat.clone()])));
        }
        item_live_vec_drops.insert(
            unsat_co.clone(),
            Arc::new(BTreeSet::from([g_unsat.clone()])),
        );

        let slice = ThinLtoPartitionSlice {
            partition: crate::link::partition::PartitionId {
                crate_name: "test".to_owned(),
                bucket: 0,
            },
            items: own_fn_set.iter().cloned().collect(),
            inline_imports: BTreeSet::new(),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            relevant_cha: BTreeMap::new(),
            external_deps: BTreeSet::new(),
            narrow_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
            full_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
        };
        let prev = CachedPartitionPhaseO {
            funcs: BTreeMap::new(),
            interns_pool: Vec::new(),
            item_interns: BTreeMap::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
            env_key: ZERO_HASH,
            item_fn_keys: BTreeMap::new(),
            import_fn_keys: BTreeMap::new(),
            ext_dep_keys: BTreeMap::new(),
            item_pre_o_callees: BTreeMap::new(),
            item_vec_drop_callees: cur_vec_drop_callees.clone(),
            item_live_vec_drops,
            item_pre_inline_bytes: BTreeMap::new(),
            item_post_inline_bytes: BTreeMap::new(),
            item_r1_pre_inline_bytes: BTreeMap::new(),
            item_r1_post_inline_bytes: BTreeMap::new(),
            import_pre_inline_bytes: BTreeMap::new(),
            import_r1_inline_bytes: BTreeMap::new(),
            import_jir_deps: BTreeMap::new(),
            item_pre_inline_refs: BTreeMap::new(),
            item_post_inline_refs: BTreeMap::new(),
            item_local_referrers: BTreeMap::new(),
            r1_local_referrers: None,
            inner_round_sole: std::array::from_fn(|_| [None, None]),
            item_devirt_callees: BTreeMap::new(),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            modified_items: BTreeSet::new(),
            boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
            r0_inline_items: BTreeSet::new(),
            r0_trigger_items: BTreeSet::new(),
            r1_modified_items: BTreeSet::new(),
            pre_devirt_items: BTreeSet::new(),
            r0_post_devirt_items: BTreeSet::new(),
            inline_round_traces: std::array::from_fn(|_| [None, None, None]),
            item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
            item_inner_round_direct_callees: std::array::from_fn(|_| {
                [BTreeMap::new(), BTreeMap::new()]
            }),
            part_budget: 0,
            r1_part_budget: None,
            inline_growth: 0,
            max_site_charge: 0,
            dirty_flags: PhaseODirtyFlags::empty(),
        };

        // 1. Saturated `g_sat` has 4 guaranteed live keep_set callers (>= 3): NONE of `sat_callers`
        //    may be pulled into `work_set`, and `g_sat` is reported in `saturated_work_vec_glues`.
        let DirtyClosureExpansion {
            work_set: ws_sat,
            saturated_work_vec_glues: sat_glues,
            ..
        } = expand_dirty_closure_work_set(
            &slice,
            &BTreeMap::new(),
            &prev,
            &own_fn_set,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &cur_vec_drop_callees,
            &BTreeMap::new(),
            BTreeSet::from([dirty.clone()]),
            &BTreeSet::new(),
            true,
            &BTreeSet::new(),
        );
        assert_eq!(ws_sat, BTreeSet::from([dirty.clone()]));
        assert_eq!(sat_glues, BTreeSet::from([g_sat.clone()]));

        // 2. If `dirty` drops `g_unsat` (only 1 live keep_set caller < 3), `unsat_co` MUST be
        //    pulled into `work_set`!
        let mut cur_with_unsat = cur_vec_drop_callees.clone();
        cur_with_unsat.insert(
            dirty.clone(),
            Arc::new(BTreeSet::from([g_sat.clone(), g_unsat])),
        );
        let DirtyClosureExpansion {
            work_set: ws_unsat,
            saturated_work_vec_glues: sat_glues2,
            ..
        } = expand_dirty_closure_work_set(
            &slice,
            &BTreeMap::new(),
            &prev,
            &own_fn_set,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &cur_with_unsat,
            &BTreeMap::new(),
            BTreeSet::from([dirty.clone()]),
            &BTreeSet::new(),
            true,
            &BTreeSet::new(),
        );
        assert_eq!(ws_unsat, BTreeSet::from([dirty.clone(), unsat_co]));
        assert_eq!(sat_glues2, BTreeSet::from([g_sat]));

        // 3. When 2 of the 4 `sat_callers` are ALSO dirty (leaving only 2 < 3 in keep_set),
        //    `g_sat` drops below 3 live keep callers and MUST expand the remaining 2 `sat_callers`!
        let DirtyClosureExpansion {
            work_set: ws_drop_below_3,
            saturated_work_vec_glues: sat_glues3,
            ..
        } = expand_dirty_closure_work_set(
            &slice,
            &BTreeMap::new(),
            &prev,
            &own_fn_set,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &cur_vec_drop_callees,
            &BTreeMap::new(),
            BTreeSet::from([
                dirty.clone(),
                sat_callers[0].clone(),
                sat_callers[1].clone(),
            ]),
            &BTreeSet::new(),
            true,
            &BTreeSet::new(),
        );
        let expected_all_sat: BTreeSet<JsName> =
            std::iter::once(dirty).chain(sat_callers).collect();
        assert_eq!(ws_drop_below_3, expected_all_sat);
        assert!(sat_glues3.is_empty());
    }

    #[test]
    fn expand_dirty_closure_propagates_through_inline_imports_and_tracks_reaching_imports() {
        let j = |s: &str| JsName::new(s.to_owned());
        let dirty_fn = j("dirty_fn");
        let keep_via_imp = j("keep_via_imp");
        let keep_unrelated = j("keep_unrelated");
        let imp_mid = j("imp_mid");
        let imp_root = j("imp_root");
        let imp_unrelated = j("imp_unrelated");

        let own_fn_set = BTreeSet::from([
            dirty_fn.clone(),
            keep_via_imp.clone(),
            keep_unrelated.clone(),
        ]);
        let slice = ThinLtoPartitionSlice {
            partition: crate::link::partition::PartitionId {
                crate_name: "imp_closure".to_owned(),
                bucket: 0,
            },
            items: own_fn_set.iter().cloned().collect(),
            inline_imports: BTreeSet::from([
                imp_mid.clone(),
                imp_root.clone(),
                imp_unrelated.clone(),
            ]),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            relevant_cha: BTreeMap::new(),
            external_deps: BTreeSet::new(),
            narrow_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
            full_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
        };

        // Graph: `keep_via_imp -> imp_mid -> dirty_fn`, `imp_root -> dirty_fn`,
        // `keep_unrelated -> imp_unrelated`.
        let mut cur_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
        cur_pre_o_callees.insert(
            keep_via_imp.clone(),
            Arc::new(BTreeSet::from([imp_mid.clone()])),
        );
        cur_pre_o_callees.insert(
            keep_unrelated,
            Arc::new(BTreeSet::from([imp_unrelated.clone()])),
        );
        let mut cur_import_jir_deps: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
        cur_import_jir_deps.insert(
            imp_mid.clone(),
            Arc::new(BTreeSet::from([dirty_fn.clone()])),
        );
        cur_import_jir_deps.insert(
            imp_root.clone(),
            Arc::new(BTreeSet::from([dirty_fn.clone()])),
        );
        cur_import_jir_deps.insert(imp_unrelated, Arc::new(BTreeSet::new()));

        let prev = CachedPartitionPhaseO {
            funcs: BTreeMap::new(),
            interns_pool: Vec::new(),
            item_interns: BTreeMap::new(),
            origins: BTreeMap::new(),
            summaries: BTreeMap::new(),
            inline_stats: InlineStats::default(),
            devirt_stats: DevirtStats::default(),
            dce_items: BTreeSet::new(),
            fmt_touched: BTreeSet::new(),
            witnesses_recorded: 0,
            witnesses_failed: 0,
            env_key: ZERO_HASH,
            item_fn_keys: BTreeMap::new(),
            import_fn_keys: BTreeMap::new(),
            ext_dep_keys: BTreeMap::new(),
            local_only_callees: BTreeSet::new(),
            imported_sole_callers: BTreeMap::new(),
            item_local_referrers: BTreeMap::new(),
            r1_local_referrers: None,
            inner_round_sole: std::array::from_fn(|_| [None, None]),
            item_pre_inline_bytes: BTreeMap::new(),
            item_post_inline_bytes: BTreeMap::new(),
            item_r1_pre_inline_bytes: BTreeMap::new(),
            item_r1_post_inline_bytes: BTreeMap::new(),
            import_pre_inline_bytes: BTreeMap::new(),
            import_r1_inline_bytes: BTreeMap::new(),
            import_jir_deps: cur_import_jir_deps.clone(),
            item_pre_inline_refs: BTreeMap::new(),
            item_post_inline_refs: BTreeMap::new(),
            item_pre_o_callees: cur_pre_o_callees.clone(),
            item_devirt_callees: BTreeMap::new(),
            item_vec_drop_callees: BTreeMap::new(),
            item_live_vec_drops: BTreeMap::new(),
            modified_items: BTreeSet::new(),
            boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
            r0_inline_items: BTreeSet::new(),
            r0_trigger_items: BTreeSet::new(),
            r1_modified_items: BTreeSet::new(),
            pre_devirt_items: BTreeSet::new(),
            r0_post_devirt_items: BTreeSet::new(),
            inline_round_traces: std::array::from_fn(|_| [None, None, None]),
            item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
            item_inner_round_direct_callees: std::array::from_fn(|_| {
                [BTreeMap::new(), BTreeMap::new()]
            }),
            part_budget: 0,
            r1_part_budget: None,
            max_site_charge: 0,
            inline_growth: 0,
            dirty_flags: PhaseODirtyFlags::empty(),
        };

        let DirtyClosureExpansion {
            work_set,
            reaching_imports,
            ..
        } = expand_dirty_closure_work_set(
            &slice,
            &BTreeMap::new(),
            &prev,
            &own_fn_set,
            &cur_pre_o_callees,
            &cur_import_jir_deps,
            &BTreeMap::new(),
            &BTreeMap::new(),
            BTreeSet::from([dirty_fn.clone()]),
            &BTreeSet::new(),
            false,
            &BTreeSet::new(),
        );
        assert_eq!(
            work_set,
            BTreeSet::from([dirty_fn, keep_via_imp]),
            "keep_via_imp calling dirty_fn through imp_mid MUST join work_set; keep_unrelated must not"
        );
        assert_eq!(
            reaching_imports,
            BTreeSet::from([imp_mid, imp_root]),
            "both imp_mid and imp_root must be tracked in reaching_imports"
        );
    }

    mod dirty_closure_e2e {
        use std::collections::{BTreeMap, BTreeSet};
        use std::fs;
        use std::num::NonZeroU64;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            write_object, ItemKind, JirItem, JsItem, JsItemPayload, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{
            CallerLocation, Origin, OriginId, OriginKind, OriginTable,
        };
        use mires_object::jir::semantic::{
            AbiSignature, BasicBlock, BinaryOp, BlockId, Body, BodySemantic, Call, CallSemantic,
            Callee, Constant, DefinitionId, DirectItemRef, FnBody, InlineHint, ItemId, Local,
            LocalId, LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement,
            StatementKind, Terminator, Unwind,
        };
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::opts::{Opts, Profile, RawOpts};

        use crate::daemon::{LinkCaches, PhaseODirtyFlags};
        use crate::item::JsName;
        use crate::link::partition::PartitionId;
        use crate::manifest::{Manifest, MANIFEST_VERSION};

        const U32: TypeId = TypeId(10);

        fn temp_dir(tag: &str) -> PathBuf {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "mires-phase-o-inc-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            if dir.exists() {
                fs::remove_dir_all(&dir).expect("clean stale temp dir");
            }
            fs::create_dir_all(&dir).expect("create temp dir");
            dir
        }

        fn u32_desc() -> TypeDescriptor {
            TypeDescriptor {
                id: U32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(U32)
                },
            }
        }

        fn fn_id(crate_id: u64, h: u64) -> ItemId {
            ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            }
        }

        fn copy_local(l: u32) -> Operand {
            Operand {
                kind: OperandKind::Copy(Place {
                    local: LocalId(l),
                    projection: Vec::new(),
                    ty: U32,
                }),
                ty: U32,
            }
        }

        fn const_u32(v: u32) -> Operand {
            Operand {
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: u128::from(v),
                    width: IntWidth::W32,
                }),
                ty: U32,
            }
        }

        fn mk_origins(path_id: mires_object::jir::interns::StrId, body: &Body) -> OriginTable {
            let stmt_count: usize = body
                .function_blocks()
                .iter()
                .map(|b| b.statements.len())
                .sum();
            let mk = |kind| Origin {
                kind,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            };
            OriginTable {
                origins: IndexVec::from(vec![
                    mk(OriginKind::Statement),
                    mk(OriginKind::Terminator),
                    mk(OriginKind::Local),
                ]),
                statements: vec![OriginId(0); stmt_count],
                terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
                locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
                item_path: path_id,
                root: None,
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "test fixture helper building synthetic arithmetic-chain JIR functions"
        )]
        fn mk_add_chain_fn(
            crate_id: u64,
            local_hash: u64,
            sym: &str,
            steps: u32,
            seed: u32,
            inline: InlineHint,
            linkage: Linkage,
            ins: &mut Interns,
        ) -> JsItem {
            let path = format!("test::{sym}");
            let path_id = ins.intern_str(&path);
            let mut locals = vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ];
            let mut stmts = Vec::with_capacity(steps as usize + 1);
            let mut cur = 1u32;
            for s in 0..steps {
                let dst = locals.len() as u32;
                locals.push(Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                });
                stmts.push(Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(dst),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: if s % 2 == 0 {
                                BinaryOp::Add
                            } else {
                                BinaryOp::BitXor
                            },
                            left: copy_local(cur),
                            right: const_u32(seed.wrapping_add(s * 7 + 1)),
                        },
                    },
                });
                cur = dst;
            }
            stmts.push(Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Use(copy_local(cur)),
                },
            });
            let body = Body::Function(FnBody {
                item: fn_id(crate_id, local_hash),
                locals: IndexVec::from(locals),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: stmts,
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline,
                    },
                },
            });
            let origins = mk_origins(path_id, &body);
            JsItem::new_jir(
                JsName::new(sym.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                linkage,
                path,
                JsItemPayload::encoded(JirItem { body, origins }),
            )
        }

        fn mk_caller_fn(
            crate_id: u64,
            local_hash: u64,
            sym: &str,
            callees: &[(u64, &str)],
            inline: InlineHint,
            linkage: Linkage,
            ins: &mut Interns,
        ) -> JsItem {
            let path = format!("test::{sym}");
            let path_id = ins.intern_str(&path);
            let mut locals = vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ];
            let mut blocks = Vec::with_capacity(callees.len() + 1);
            let mut refs = BTreeSet::new();
            let mut cur = 1u32;
            for (idx, &(ch, csym)) in callees.iter().enumerate() {
                refs.insert(JsName::new(csym.to_owned()));
                let dst = locals.len() as u32;
                locals.push(Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                });
                let link_name = ins.intern_str(csym);
                blocks.push(BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_id(crate_id, ch),
                            link_name,
                        }),
                        arguments: vec![copy_local(cur)],
                        destination: Place {
                            local: LocalId(dst),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId((idx + 1) as u32)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                });
                cur = dst;
            }
            blocks.push(BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(copy_local(cur)),
                    },
                }],
                terminator: Terminator::Return,
            });
            let body = Body::Function(FnBody {
                item: fn_id(crate_id, local_hash),
                locals: IndexVec::from(locals),
                blocks: IndexVec::from(blocks),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline,
                    },
                },
            });
            let origins = mk_origins(path_id, &body);
            JsItem::new_jir(
                JsName::new(sym.to_owned()),
                ItemKind::Fn,
                refs,
                Vec::new(),
                linkage,
                path,
                JsItemPayload::encoded(JirItem { body, origins }),
            )
        }

        fn make_profile_opts(profile: Profile, cache_dir: Option<PathBuf>) -> Opts {
            let mut raw = RawOpts::default();
            raw.apply_profile(profile);
            raw.runtime = mires_object::opts::RuntimeMode::None;
            raw.cache_dir = cache_dir;
            raw.validate().expect("valid opts")
        }

        #[test]
        fn dirty_closure_partial_hit_with_clean_modified_callee_is_bit_exact() {
            let dir = temp_dir("fanin_clean_mod");
            let obj_path = dir.join("fanin.o");
            let cache_dir = dir.join("cache");
            let opts = make_profile_opts(Profile::ReleaseSpeed, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSpeed, None);

            let build_obj = |edited_seed: u32| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let mut items = Vec::new();
                // `shared_leaf` is inlined into `shared_mid` during Phase O -> `shared_mid` is in
                // `prev.modified_items`!
                items.push(mk_add_chain_fn(
                    70,
                    1,
                    "shared_leaf$h1",
                    2,
                    11,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                ));
                items.push(mk_caller_fn(
                    70,
                    2,
                    "shared_mid$h1",
                    &[(1, "shared_leaf$h1")],
                    InlineHint::None,
                    Linkage::internal(),
                    &mut ins,
                ));
                // 8 clean exported callers of `shared_mid` — if `shared_mid` were forward-promoted,
                // all 8 would enter `work_set` and trigger `work_ratio` bailout!
                for i in 0..8u64 {
                    let cname = format!("clean_entry_{i}");
                    items.push(mk_caller_fn(
                        70,
                        10 + i,
                        &cname,
                        &[(2, "shared_mid$h1")],
                        InlineHint::None,
                        Linkage::exported(JsName::new(cname.clone())),
                        &mut ins,
                    ));
                }
                items.push(mk_add_chain_fn(
                    70,
                    30,
                    "edited_leaf$h1",
                    1,
                    edited_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                ));
                items.push(mk_caller_fn(
                    70,
                    31,
                    "edited_entry",
                    &[(2, "shared_mid$h1"), (30, "edited_leaf$h1")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("edited_entry".to_owned())),
                    &mut ins,
                ));
                write_object(
                    &items,
                    "crate_fanin",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
                let out_js = dir.join(out_name);
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_fanin".to_owned(),
                    objects: vec![obj_path.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts: o.clone(),
                };
                assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                fs::read_to_string(&out_js).expect("read js")
            };

            let caches = LinkCaches::new();
            fs::write(&obj_path, build_obj(7)).expect("write v1");
            let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);

            // Edit `edited_leaf$h1` (7 -> 99): `work_set` must stay `{edited_leaf, edited_entry}`
            // and load `shared_mid` as a read-only post-Pass-7 callee -> partial hit + bit-exact!
            fs::write(&obj_path, build_obj(99)).expect("write v2");
            let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "dirty-closure Phase O with read-only modified callee must be bit-exact"
            );
            assert_ne!(cold_v1, warm_v2);
            assert!(
                caches.phase_o_parts.stats().partial_hits > 0,
                "expected dirty-closure partial hit without work_ratio bail, got {:?}",
                caches.phase_o_parts.stats()
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "end-to-end ReleaseSize saturated-budget test building loop-virtualizable JIR fixtures"
        )]
        fn dirty_closure_partial_hit_release_size_saturated_budget_is_bit_exact() {
            use mires_object::jir::semantic::Projection;
            use mires_object::jir::types::PointerForm;

            const REF_U32: TypeId = TypeId(11);

            let dir = temp_dir("release_size_budget");
            let obj_path = dir.join("budget.o");
            let cache_dir = dir.join("cache");
            let opts = make_profile_opts(Profile::ReleaseSize, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSize, None);

            let ref_u32_desc = || TypeDescriptor {
                id: REF_U32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: U32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(REF_U32)
                },
            };

            let mk_ref_helper = |local_hash: u64, sym: &str, seed: u32, ins: &mut Interns| {
                let path = format!("test::{sym}");
                let path_id = ins.intern_str(&path);
                let mut locals = vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ];
                let mut stmts = vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: vec![Projection::Deref],
                                ty: U32,
                            }),
                            ty: U32,
                        }),
                    },
                }];
                let mut cur = 2u32;
                for s in 0..8u32 {
                    let dst = locals.len() as u32;
                    locals.push(Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    });
                    stmts.push(Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(dst),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: if s % 2 == 0 {
                                    BinaryOp::Add
                                } else {
                                    BinaryOp::BitXor
                                },
                                left: copy_local(cur),
                                right: const_u32(seed.wrapping_add(s * 13 + 3)),
                            },
                        },
                    });
                    cur = dst;
                }
                stmts.push(Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(copy_local(cur)),
                    },
                });
                let body = Body::Function(FnBody {
                    item: fn_id(71, local_hash),
                    locals: IndexVec::from(locals),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: stmts,
                        terminator: Terminator::Return,
                    }]),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![REF_U32],
                        result: U32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                });
                let origins = mk_origins(path_id, &body);
                JsItem::new_jir(
                    JsName::new(sym.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    Vec::new(),
                    Linkage::internal(),
                    path,
                    JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            // Caller with a self-looping block calling `helper(&x)` (`Criterion::LoopVirtualizable`
            // under `SizeFirst`, spending positive net growth against `BUDGET_FLOOR = 384`).
            let mk_loop_caller =
                |local_hash: u64, sym: &str, ch: u64, csym: &str, ins: &mut Interns| {
                    let path = format!("test::{sym}");
                    let path_id = ins.intern_str(&path);
                    let link_name = ins.intern_str(csym);
                    let body = Body::Function(FnBody {
                        item: fn_id(71, local_hash),
                        locals: IndexVec::from(vec![
                            Local {
                                role: LocalRole::Return,
                                ty: U32,
                            },
                            Local {
                                role: LocalRole::Argument,
                                ty: REF_U32,
                            },
                            Local {
                                role: LocalRole::Temporary,
                                ty: U32,
                            },
                        ]),
                        blocks: IndexVec::from(vec![
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Goto(BlockId(1)),
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Call(Call {
                                    callee: Callee::Direct(DirectItemRef {
                                        item: fn_id(71, ch),
                                        link_name,
                                    }),
                                    arguments: vec![Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(1),
                                            projection: Vec::new(),
                                            ty: REF_U32,
                                        }),
                                        ty: REF_U32,
                                    }],
                                    destination: Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    target: Some(BlockId(2)),
                                    unwind: Unwind::Continue,
                                    track_caller: CallerLocation::None,
                                    semantic: CallSemantic::Ordinary,
                                }),
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Switch {
                                    discriminant: copy_local(2),
                                    targets: vec![(0, BlockId(3))],
                                    otherwise: BlockId(1),
                                },
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: vec![Statement {
                                    kind: StatementKind::Assign {
                                        destination: Place {
                                            local: LocalId(0),
                                            projection: Vec::new(),
                                            ty: U32,
                                        },
                                        value: Rvalue::Use(copy_local(2)),
                                    },
                                }],
                                terminator: Terminator::Return,
                            },
                        ]),
                        semantic: BodySemantic::Ordinary,
                        signature: Signature {
                            arguments: vec![REF_U32],
                            result: U32,
                            abi: AbiSignature {
                                parameters: 1,
                                spread: None,
                                caller_location: false,
                                inline: InlineHint::None,
                            },
                        },
                    });
                    let origins = mk_origins(path_id, &body);
                    JsItem::new_jir(
                        JsName::new(sym.to_owned()),
                        ItemKind::Fn,
                        BTreeSet::from([JsName::new(csym.to_owned())]),
                        Vec::new(),
                        Linkage::exported(JsName::new(sym.to_owned())),
                        path,
                        JsItemPayload::encoded(JirItem { body, origins }),
                    )
                };

            let build_obj = |edited_seed: u32| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                ins.intern_type(ref_u32_desc());
                let mut items = Vec::new();
                // 10 loop-virtualizable helpers called from 2 loop callers each (20 sites at
                // DAG level 1) easily saturate `SizeFirst`'s `BUDGET_FLOOR = 384`!
                for i in 0..10u64 {
                    let hname = format!("helper_{i}$h1");
                    items.push(mk_ref_helper(10 + i, &hname, (i as u32) * 5 + 1, &mut ins));
                    for c in 0..2u64 {
                        let cname = format!("clean_caller_{i}_{c}");
                        items.push(mk_loop_caller(
                            100 + i * 2 + c,
                            &cname,
                            10 + i,
                            &hname,
                            &mut ins,
                        ));
                    }
                }
                // An edited chain independent of the saturated loop helpers, exercising
                // `budget_replay_mode` under `INLINE_BUDGET_REJECTED`!
                items.push(mk_add_chain_fn(
                    71,
                    300,
                    "edited_leaf$h1",
                    1,
                    edited_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                ));
                items.push(mk_caller_fn(
                    71,
                    301,
                    "edited_top",
                    &[(300, "edited_leaf$h1")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("edited_top".to_owned())),
                    &mut ins,
                ));
                write_object(
                    &items,
                    "crate_budget",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
                let out_js = dir.join(out_name);
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_budget".to_owned(),
                    objects: vec![obj_path.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts: o.clone(),
                };
                assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                fs::read_to_string(&out_js).expect("read js")
            };

            let caches = LinkCaches::new();
            fs::write(&obj_path, build_obj(13)).expect("write v1");
            let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);

            let pid = PartitionId {
                crate_name: "crate_budget".to_owned(),
                bucket: 0,
            };
            let snap_v1 = caches
                .phase_o_parts
                .get_latest_for_partition(&pid)
                .expect("crate_budget cached in phase_o_parts");
            assert!(
                snap_v1
                    .dirty_flags
                    .contains(PhaseODirtyFlags::INLINE_BUDGET_REJECTED),
                "test fixture must saturate ReleaseSize ProgramBudget (growth={}, budget={})",
                snap_v1.inline_growth,
                snap_v1.part_budget
            );

            // Edit 1 (13 -> 97): must succeed via saturated-budget replay + be 100% bit-exact!
            fs::write(&obj_path, build_obj(97)).expect("write v2");
            let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "ReleaseSize saturated-budget dirty-closure edit 1 must be bit-exact"
            );
            assert_ne!(cold_v1, warm_v2);
            let hits_after_v2 = caches.phase_o_parts.stats().partial_hits;
            assert!(
                hits_after_v2 > 0,
                "expected ReleaseSize partial hit under INLINE_BUDGET_REJECTED, got {:?}",
                caches.phase_o_parts.stats()
            );

            // Edit 2 (97 -> 211): consecutive partial hit verifies merged budget trace stays valid!
            fs::write(&obj_path, build_obj(211)).expect("write v3");
            let warm_v3 = link_with("warm_v3.js", &opts, Some(&caches));
            let uncached_v3 = link_with("uncached_v3.js", &uncached_opts, None);
            assert_eq!(
                warm_v3, uncached_v3,
                "ReleaseSize saturated-budget dirty-closure edit 2 must be bit-exact"
            );
            assert!(
                caches.phase_o_parts.stats().partial_hits > hits_after_v2,
                "expected consecutive ReleaseSize partial hit, got {:?}",
                caches.phase_o_parts.stats()
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        fn dirty_closure_partial_hit_with_ro_r0_inner_later_callee_is_bit_exact() {
            let dir = temp_dir("ro_r0_inner_later");
            let dep_path = dir.join("dep.o");
            let app_path = dir.join("app.o");
            let cache_dir = dir.join("cache");
            let opts = make_profile_opts(Profile::ReleaseSpeed, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSpeed, None);

            // Dependency crate: `dep_leaf$h1` is an `inline_import` eligible for inner round 1.
            let mut dep_ins = Interns::new();
            dep_ins.intern_type(u32_desc());
            let dep_leaf = mk_add_chain_fn(
                80,
                1,
                "dep_leaf$h1",
                2,
                17,
                InlineHint::Always,
                Linkage::internal(),
                &mut dep_ins,
            );
            let dep_entry = mk_caller_fn(
                80,
                2,
                "dep_anchor",
                &[(1, "dep_leaf$h1")],
                InlineHint::None,
                Linkage::exported(JsName::new("dep_anchor".to_owned())),
                &mut dep_ins,
            );
            fs::write(
                &dep_path,
                write_object(
                    &[dep_leaf, dep_entry],
                    "crate_dep",
                    &ObjectIdentity::default(),
                    dep_ins,
                    &BTreeMap::new(),
                ),
            )
            .expect("write dep.o");

            let mk_cross_caller = |crate_id: u64,
                                   local_hash: u64,
                                   sym: &str,
                                   callees: &[(u64, u64, &str)],
                                   inline: InlineHint,
                                   linkage: Linkage,
                                   ins: &mut Interns|
             -> JsItem {
                let path = format!("test::{sym}");
                let path_id = ins.intern_str(&path);
                let mut locals = vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ];
                let mut blocks = Vec::with_capacity(callees.len() + 1);
                let mut refs = BTreeSet::new();
                let mut cur = 1u32;
                for (idx, &(cid, ch, csym)) in callees.iter().enumerate() {
                    refs.insert(JsName::new(csym.to_owned()));
                    let dst = locals.len() as u32;
                    locals.push(Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    });
                    let link_name = ins.intern_str(csym);
                    blocks.push(BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: fn_id(cid, ch),
                                link_name,
                            }),
                            arguments: vec![copy_local(cur)],
                            destination: Place {
                                local: LocalId(dst),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId((idx + 1) as u32)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    });
                    cur = dst;
                }
                blocks.push(BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(copy_local(cur)),
                        },
                    }],
                    terminator: Terminator::Return,
                });
                let body = Body::Function(FnBody {
                    item: fn_id(crate_id, local_hash),
                    locals: IndexVec::from(locals),
                    blocks: IndexVec::from(blocks),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![U32],
                        result: U32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline,
                        },
                    },
                });
                let origins = mk_origins(path_id, &body);
                JsItem::new_jir(
                    JsName::new(sym.to_owned()),
                    ItemKind::Fn,
                    refs,
                    Vec::new(),
                    linkage,
                    path,
                    JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            // App crate:
            // - `dep_bridge$h1` calls `dep_leaf$h1` (`crate_dep` import) + is `InlineHint::Always`.
            // - `clean_mid$h1` (`InlineHint::Never`) calls `dep_bridge$h1` (inlined in r0-i0,
            //   exposing `dep_leaf$h1` which gets inlined in r0-i1 -> populates
            //   `boundary_snapshots[PostR0I0]`).
            // - 8 clean exported callers call `clean_mid$h1` so `clean_mid$h1` stays in `keep_set`.
            // - `edited_entry` calls `clean_mid$h1` (`read_only_callees`), `dep_bridge$h1` (so
            //   `edited_entry` ALSO enters r0-i1!), and `edited_leaf$h1`.
            let build_app = |edited_seed: u32| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let mut items = Vec::new();
                items.push(mk_cross_caller(
                    81,
                    1,
                    "dep_bridge$h1",
                    &[(80, 1, "dep_leaf$h1")],
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                ));
                items.push(mk_cross_caller(
                    81,
                    2,
                    "clean_mid$h1",
                    &[(81, 1, "dep_bridge$h1")],
                    InlineHint::Never,
                    Linkage::internal(),
                    &mut ins,
                ));
                for i in 0..8u64 {
                    let cname = format!("clean_entry_{i}");
                    items.push(mk_cross_caller(
                        81,
                        10 + i,
                        &cname,
                        &[(81, 2, "clean_mid$h1")],
                        InlineHint::None,
                        Linkage::exported(JsName::new(cname.clone())),
                        &mut ins,
                    ));
                }
                items.push(mk_add_chain_fn(
                    81,
                    30,
                    "edited_leaf$h1",
                    1,
                    edited_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                ));
                items.push(mk_cross_caller(
                    81,
                    31,
                    "edited_entry",
                    &[
                        (81, 2, "clean_mid$h1"),
                        (81, 1, "dep_bridge$h1"),
                        (81, 30, "edited_leaf$h1"),
                    ],
                    InlineHint::None,
                    Linkage::exported(JsName::new("edited_entry".to_owned())),
                    &mut ins,
                ));
                write_object(
                    &items,
                    "crate_app",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
                let out_js = dir.join(out_name);
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_app".to_owned(),
                    objects: vec![dep_path.clone(), app_path.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts: o.clone(),
                };
                assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                fs::read_to_string(&out_js).expect("read js")
            };

            let caches = LinkCaches::new();
            fs::write(&app_path, build_app(5)).expect("write v1");
            let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);

            // Edit `edited_leaf$h1` (5 -> 42): must hit dirty-closure Phase O even when
            // `read_only_callees` contains `clean_mid$h1` and `edited_entry` enters inner rounds!
            fs::write(&app_path, build_app(42)).expect("write v2");
            let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "dirty-closure Phase O with r0-inner-later read-only callee must be bit-exact"
            );
            assert_ne!(cold_v1, warm_v2);
            assert!(
                caches.phase_o_parts.stats().partial_hits > 0,
                "expected dirty-closure partial hit without ro_r0_inner_later bail, got {:?}",
                caches.phase_o_parts.stats()
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "end-to-end ReleaseSize test exercising saturated budget + post-wave fixup_callers"
        )]
        fn dirty_closure_partial_hit_release_size_with_fixup_callers_is_bit_exact() {
            use mires_object::jir::semantic::Projection;
            use mires_object::jir::types::PointerForm;

            const REF_U32: TypeId = TypeId(11);

            let dir = temp_dir("release_size_fixup");
            let obj_path = dir.join("fixup.o");
            let cache_dir = dir.join("cache");
            let opts = make_profile_opts(Profile::ReleaseSize, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSize, None);

            let ref_u32_desc = || TypeDescriptor {
                id: REF_U32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: U32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(REF_U32)
                },
            };

            // Large shared callee (`> 512` bytes pre-inline so its callers defer it into
            // `deferred_callers_of`): calls `const_zero$h1` (`InlineHint::Always`) and switches on
            // the result, folding away a giant dead arithmetic arm so it shrinks `<= 512` bytes
            // and triggers `fixup_callers` on its callers!
            let mk_shrinking_callee = |ins: &mut Interns| -> JsItem {
                let sym = "shrinking_callee$h1";
                let path = format!("test::{sym}");
                let path_id = ins.intern_str(&path);
                let cz_link = ins.intern_str("const_zero$h1");
                let mut locals = vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ];
                let mut dead_stmts = Vec::new();
                let mut cur = 1u32;
                for s in 0..80u32 {
                    let dst = locals.len() as u32;
                    locals.push(Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    });
                    dead_stmts.push(Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(dst),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: if s % 2 == 0 {
                                    BinaryOp::Add
                                } else {
                                    BinaryOp::BitXor
                                },
                                left: copy_local(cur),
                                right: const_u32(s * 17 + 5),
                            },
                        },
                    });
                    cur = dst;
                }
                dead_stmts.push(Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(copy_local(cur)),
                    },
                });
                let blocks = IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: fn_id(72, 1),
                                link_name: cz_link,
                            }),
                            arguments: vec![copy_local(1)],
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Switch {
                            discriminant: copy_local(2),
                            targets: vec![(0, BlockId(2))],
                            otherwise: BlockId(3),
                        },
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_local(1),
                                    right: const_u32(3),
                                },
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: dead_stmts,
                        terminator: Terminator::Return,
                    },
                ]);
                let body = Body::Function(FnBody {
                    item: fn_id(72, 2),
                    locals: IndexVec::from(locals),
                    blocks,
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![U32],
                        result: U32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                });
                let origins = mk_origins(path_id, &body);
                JsItem::new_jir(
                    JsName::new(sym.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::from([JsName::new("const_zero$h1".to_owned())]),
                    Vec::new(),
                    Linkage::internal(),
                    path,
                    JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            let mk_const_zero = |ins: &mut Interns| -> JsItem {
                let sym = "const_zero$h1";
                let path = format!("test::{sym}");
                let path_id = ins.intern_str(&path);
                let body = Body::Function(FnBody {
                    item: fn_id(72, 1),
                    locals: IndexVec::from(vec![
                        Local {
                            role: LocalRole::Return,
                            ty: U32,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: U32,
                        },
                    ]),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(const_u32(0)),
                            },
                        }],
                        terminator: Terminator::Return,
                    }]),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![U32],
                        result: U32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::Always,
                        },
                    },
                });
                let origins = mk_origins(path_id, &body);
                JsItem::new_jir(
                    JsName::new(sym.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    Vec::new(),
                    Linkage::internal(),
                    path,
                    JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            let mk_ref_helper = |local_hash: u64, sym: &str, seed: u32, ins: &mut Interns| {
                let path = format!("test::{sym}");
                let path_id = ins.intern_str(&path);
                let mut locals = vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ];
                let mut stmts = vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: vec![Projection::Deref],
                                ty: U32,
                            }),
                            ty: U32,
                        }),
                    },
                }];
                let mut cur = 2u32;
                for s in 0..8u32 {
                    let dst = locals.len() as u32;
                    locals.push(Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    });
                    stmts.push(Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(dst),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: if s % 2 == 0 {
                                    BinaryOp::Add
                                } else {
                                    BinaryOp::BitXor
                                },
                                left: copy_local(cur),
                                right: const_u32(seed.wrapping_add(s * 13 + 3)),
                            },
                        },
                    });
                    cur = dst;
                }
                stmts.push(Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(copy_local(cur)),
                    },
                });
                let body = Body::Function(FnBody {
                    item: fn_id(72, local_hash),
                    locals: IndexVec::from(locals),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: stmts,
                        terminator: Terminator::Return,
                    }]),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![REF_U32],
                        result: U32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                });
                let origins = mk_origins(path_id, &body);
                JsItem::new_jir(
                    JsName::new(sym.to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    Vec::new(),
                    Linkage::internal(),
                    path,
                    JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            let mk_loop_caller =
                |local_hash: u64, sym: &str, ch: u64, csym: &str, ins: &mut Interns| {
                    let path = format!("test::{sym}");
                    let path_id = ins.intern_str(&path);
                    let link_name = ins.intern_str(csym);
                    let body = Body::Function(FnBody {
                        item: fn_id(72, local_hash),
                        locals: IndexVec::from(vec![
                            Local {
                                role: LocalRole::Return,
                                ty: U32,
                            },
                            Local {
                                role: LocalRole::Argument,
                                ty: REF_U32,
                            },
                            Local {
                                role: LocalRole::Temporary,
                                ty: U32,
                            },
                        ]),
                        blocks: IndexVec::from(vec![
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Goto(BlockId(1)),
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Call(Call {
                                    callee: Callee::Direct(DirectItemRef {
                                        item: fn_id(72, ch),
                                        link_name,
                                    }),
                                    arguments: vec![Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(1),
                                            projection: Vec::new(),
                                            ty: REF_U32,
                                        }),
                                        ty: REF_U32,
                                    }],
                                    destination: Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    target: Some(BlockId(2)),
                                    unwind: Unwind::Continue,
                                    track_caller: CallerLocation::None,
                                    semantic: CallSemantic::Ordinary,
                                }),
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Switch {
                                    discriminant: copy_local(2),
                                    targets: vec![(0, BlockId(3))],
                                    otherwise: BlockId(1),
                                },
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: vec![Statement {
                                    kind: StatementKind::Assign {
                                        destination: Place {
                                            local: LocalId(0),
                                            projection: Vec::new(),
                                            ty: U32,
                                        },
                                        value: Rvalue::Use(copy_local(2)),
                                    },
                                }],
                                terminator: Terminator::Return,
                            },
                        ]),
                        semantic: BodySemantic::Ordinary,
                        signature: Signature {
                            arguments: vec![REF_U32],
                            result: U32,
                            abi: AbiSignature {
                                parameters: 1,
                                spread: None,
                                caller_location: false,
                                inline: InlineHint::None,
                            },
                        },
                    });
                    let origins = mk_origins(path_id, &body);
                    JsItem::new_jir(
                        JsName::new(sym.to_owned()),
                        ItemKind::Fn,
                        BTreeSet::from([JsName::new(csym.to_owned())]),
                        Vec::new(),
                        Linkage::exported(JsName::new(sym.to_owned())),
                        path,
                        JsItemPayload::encoded(JirItem { body, origins }),
                    )
                };

            let build_obj = |edited_seed: u32, fixup_caller_seed: u32| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                ins.intern_type(ref_u32_desc());
                let mut items = vec![
                    mk_const_zero(&mut ins),
                    mk_shrinking_callee(&mut ins),
                    // 2 callers of `shrinking_callee$h1` (non-sole so it is deferred in `build_inline_dag`
                    // and populates `fixup_callers` when `shrinking_callee$h1` shrinks <= 512 bytes!).
                    mk_add_chain_fn(
                        72,
                        3,
                        "fixup_seed$h1",
                        1,
                        fixup_caller_seed,
                        InlineHint::Always,
                        Linkage::internal(),
                        &mut ins,
                    ),
                    mk_caller_fn(
                        72,
                        4,
                        "fixup_caller_a",
                        &[(2, "shrinking_callee$h1"), (3, "fixup_seed$h1")],
                        InlineHint::None,
                        Linkage::exported(JsName::new("fixup_caller_a".to_owned())),
                        &mut ins,
                    ),
                    mk_caller_fn(
                        72,
                        5,
                        "fixup_caller_b",
                        &[(2, "shrinking_callee$h1")],
                        InlineHint::None,
                        Linkage::exported(JsName::new("fixup_caller_b".to_owned())),
                        &mut ins,
                    ),
                ];
                // 10 loop-virtualizable helpers saturate ReleaseSize's program budget.
                for i in 0..10u64 {
                    let hname = format!("helper_{i}$h1");
                    items.push(mk_ref_helper(10 + i, &hname, (i as u32) * 5 + 1, &mut ins));
                    for c in 0..2u64 {
                        let cname = format!("clean_caller_{i}_{c}");
                        items.push(mk_loop_caller(
                            100 + i * 2 + c,
                            &cname,
                            10 + i,
                            &hname,
                            &mut ins,
                        ));
                    }
                }
                items.push(mk_add_chain_fn(
                    72,
                    300,
                    "edited_leaf$h1",
                    1,
                    edited_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                ));
                items.push(mk_caller_fn(
                    72,
                    301,
                    "edited_top",
                    &[(300, "edited_leaf$h1")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("edited_top".to_owned())),
                    &mut ins,
                ));
                write_object(
                    &items,
                    "crate_fixup",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
                let out_js = dir.join(out_name);
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_fixup".to_owned(),
                    objects: vec![obj_path.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts: o.clone(),
                };
                assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                fs::read_to_string(&out_js).expect("read js")
            };

            let caches = LinkCaches::new();
            fs::write(&obj_path, build_obj(13, 1)).expect("write v1");
            let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);

            let pid = PartitionId {
                crate_name: "crate_fixup".to_owned(),
                bucket: 0,
            };
            let snap_v1 = caches
                .phase_o_parts
                .get_latest_for_partition(&pid)
                .expect("crate_fixup cached");
            assert!(
                snap_v1
                    .dirty_flags
                    .contains(PhaseODirtyFlags::INLINE_BUDGET_REJECTED),
                "fixture must saturate ReleaseSize budget"
            );
            let r0_trace = snap_v1.inline_round_traces[0][0]
                .as_ref()
                .expect("r0 trace recorded");
            assert!(
                r0_trace.had_fixup_callers(),
                "fixture must trigger post-wave fixup_callers on shrunk deferred callee"
            );

            // Edit unrelated `edited_leaf$h1` (13 -> 97): disjoint from `fixup_callers` and
            // `fixup_shrunk_callees`, so MUST hit dirty-closure partial hit + be 100% bit-exact!
            fs::write(&obj_path, build_obj(97, 1)).expect("write v2");
            let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "ReleaseSize saturated budget with disjoint fixup_callers must be bit-exact"
            );
            let hits_after_v2 = caches.phase_o_parts.stats().partial_hits;
            assert!(
                hits_after_v2 > 0,
                "expected partial hit despite disjoint fixup_callers, got {:?}",
                caches.phase_o_parts.stats()
            );

            // Edit `fixup_seed$h1` (whose caller `fixup_caller_a` IS in `fixup_callers`!): MUST
            // fail closed and still match uncached 100% bit-exactly!
            fs::write(&obj_path, build_obj(97, 55)).expect("write v3");
            let warm_v3 = link_with("warm_v3.js", &opts, Some(&caches));
            let uncached_v3 = link_with("uncached_v3.js", &uncached_opts, None);
            assert_eq!(
                warm_v3, uncached_v3,
                "editing a function inside fixup_callers must fail closed and match uncached"
            );
            assert_eq!(
                caches.phase_o_parts.stats().partial_hits,
                hits_after_v2,
                "editing a fixup_caller must fail closed without recording a partial hit"
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        fn phase_o_env_key_ignores_non_phase_o_heap_and_byte_view_fields() {
            use super::{
                compute_phase_o_keys, PhaseOCacheCtx, PhaseOConfig, PhaseOMemCache, ZERO_HASH,
            };
            use crate::analysis::byte_views::ByteViewPlan;
            use crate::analysis::heap::{HeapPlan, RawAllocReach, TrackedSet, TypedHeapMode};
            use crate::item::LinkItem;
            use crate::link::compile::HeapSnapshot;
            use crate::link::partition::PartIdx;
            use crate::link::thin_lto::stage1::{
                solve_stage1_with_str_prov_mode, ThinLtoPartitionSlice,
            };
            use crate::link::thin_lto::stage2::{PartitionWork, PreAbiFuncMap, ThinLtoLowerEnv};
            use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
            use crate::lower::js::unsize::VtableIndex;
            use crate::plan::enum_repr::EnumReprPlan;
            use crate::plan::flat_fields::FlatFieldsPlan;
            use crate::plan::flat_i64_array::FlatI64ArrayPlan;
            use crate::plan::pod_flat::PodFlatPlan;
            use mires_object::index_vec::Idx;
            use mires_object::jir::hash::Hash128;

            let opts = make_profile_opts(Profile::ReleaseFast, None);
            let table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            let built_funcs: PreAbiFuncMap = BTreeMap::new();
            let skip_repr_bodies: BTreeSet<JsName> = BTreeSet::new();
            let pre_o_mutated: BTreeSet<JsName> = BTreeSet::new();
            let item_to_part: BTreeMap<JsName, PartIdx> = BTreeMap::new();
            let items = ItemIndex::default();
            let drop_glue = DropGlueIndex::default();
            let vec_oob = VecOobAssertIndex::default();
            let vtables = VtableIndex::default();
            let pod_flat = PodFlatPlan::default();
            let flat_i64 = FlatI64ArrayPlan::default();
            let flat_fields = FlatFieldsPlan::default();
            let enum_repr = EnumReprPlan::default();
            let plan = solve_stage1_with_str_prov_mode(
                &table,
                &[],
                &opts,
                None,
                crate::analysis::str_provenance::StrProvenanceMode::Auto,
            );
            let cache = PhaseOMemCache::new();
            let work = PartitionWork {
                slice: ThinLtoPartitionSlice {
                    partition: PartitionId {
                        crate_name: "crate_fast".to_owned(),
                        bucket: 3,
                    },
                    items: vec![JsName::new("f".to_owned())],
                    inline_imports: BTreeSet::new(),
                    local_only_callees: BTreeSet::new(),
                    imported_sole_callers: BTreeMap::new(),
                    relevant_cha: BTreeMap::new(),
                    external_deps: BTreeSet::new(),
                    narrow_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
                    full_key: crate::link::partition::FullKey::from_hash(ZERO_HASH),
                },
                offered_items: vec![JsName::new("f".to_owned())],
            };

            let compute = |heap: &HeapPlan, bv: ByteViewPlan, snap: &HeapSnapshot| -> Hash128 {
                let env = ThinLtoLowerEnv {
                    opts: &opts,
                    devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                    items: &items,
                    drop_glue: &drop_glue,
                    vec_oob_asserts: &vec_oob,
                    vtables: &vtables,
                    byte_views: bv,
                    heap,
                    pod_flat: &pod_flat,
                    flat_i64_array: &flat_i64,
                    flat_fields: &flat_fields,
                    erased_cast_facts: None,
                    enum_repr: &enum_repr,
                    fat_str: false,
                    track_panic_unwind: false,
                };
                let fresh_type_index = super::FreshTypeIndex::default();
                let cfg = PhaseOConfig {
                    table: &table,
                    built_funcs: &built_funcs,
                    plan: &plan,
                    env: &env,
                    has_custom_allocator: false,
                    skip_repr_bodies: &skip_repr_bodies,
                    run_partition_fmt_kernel: false,
                    cache: Some(PhaseOCacheCtx {
                        cache: &cache,
                        pre_o_mutated: &pre_o_mutated,
                        opts_digest: Hash128::of(b"opts"),
                        heap_snapshot: snap,
                        fmt_write_cha_digest: ZERO_HASH,
                        table_has_vtables: false,
                        table_fn_count: 10,
                        item_to_part: &item_to_part,
                        fresh_type_index: &fresh_type_index,
                    }),
                };
                compute_phase_o_keys(PartIdx::new(0), &work, &cfg, cfg.cache.as_ref().unwrap())
                    .env_key
            };

            let heap_base = HeapPlan::default()
                .with_typed_heap_mode(TypedHeapMode::Unregistered)
                .with_raw_alloc_reach(RawAllocReach::None);
            let heap_unrelated =
                heap_base
                    .clone()
                    .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([DefinitionId {
                        crate_id: 99,
                        local_hash: 1234,
                    }])));
            let snap_a = HeapSnapshot {
                plain_box_only: false,
                has_int_to_ptr: false,
                ..HeapSnapshot::default()
            };
            let snap_b = HeapSnapshot {
                plain_box_only: true,
                has_int_to_ptr: true,
                ..HeapSnapshot::default()
            };

            let k_base = compute(&heap_base, ByteViewPlan::DirectInline, &snap_a);
            let k_unrelated = compute(&heap_unrelated, ByteViewPlan::RawByteDerefs, &snap_b);
            assert_eq!(
                k_base, k_unrelated,
                "Phase O env_key must ignore boxed_defs, byte_views, and HeapSnapshot changes"
            );

            // Flipping `native_vec` (actually read by Pass 2 `prune_drops`) MUST invalidate!
            let heap_nvec = heap_base.with_native_vec(true);
            let k_nvec = compute(&heap_nvec, ByteViewPlan::DirectInline, &snap_a);
            assert_ne!(
                k_base, k_nvec,
                "Phase O env_key must invalidate when prune_drops HeapPlan flags change"
            );
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "end-to-end origin-span and key-preservation integration test"
        )]
        fn may_read_origin_spans_preserves_keys_and_origins_across_cgu_interns_change() {
            use crate::link::thin_lto::stage2::{
                compute_pre_abi_fn_key, object_section_checksum, ObjectEnumReprHashCache,
            };
            use mires_object::item::read_object;
            use mires_object::jir::origin::{SourceFact, SourceFactId};
            use mires_object::jir::semantic::AssertMessage;
            use mires_object::jir::summary::{ItemSummary, ThinFlags};
            use mires_object::object::SectionId;

            const BOOL_TY: TypeId = TypeId(2);
            let bool_desc = || TypeDescriptor {
                id: BOOL_TY,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, NonZeroU64::MIN),
                js: JsFacts::plain(BOOL_TY),
            };

            let dir = temp_dir("may_read_origin_spans");
            let obj_path = dir.join("origins.o");
            let cache_dir = dir.join("cache");
            let opts = make_profile_opts(Profile::ReleaseSpeed, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSpeed, None);

            // Build a single CGU with:
            // - 6 clean `MAY_READ_ORIGIN_SPANS` functions (`clean_loc_0..5`) containing a
            //   `Terminator::Assert` (div-by-zero check) whose resolved `(file, line, col)` panic
            //   span is read from `OriginTable` during JS lowering,
            // - 1 edited sibling function `edited_entry` whose string/origin payload changes
            //   between v1 and v2 (shifting BOTH `SectionId::Interns` and `SectionId::Origins`
            //   checksums and numeric `StrId`/`SourceFactId` indices while keeping every
            //   `clean_loc_*`'s resolved `(file, line, col)` identical!).
            let build_obj = |edited_seed: u32, extra_interns: bool| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                ins.intern_type(bool_desc());
                if extra_interns {
                    // Shift every subsequent StrId & SourceFactId in v2 so `SectionId::Interns`
                    // and `SectionId::Origins` checksums AND numeric indices ALL change!
                    let _ = ins.intern_str("shifted_comment_padding_string_v2");
                    let pad_file = ins.intern_str("pad.rs");
                    let _ = ins.intern_source_fact(SourceFact {
                        file: pad_file,
                        line: 999,
                        col: 1,
                    });
                }

                let mut items = Vec::new();
                // Put all items in the same 2-segment module prefix (`crate_origins::shared::*`)
                // so `ReleaseFast` places all 6 untouched `MAY_READ_ORIGIN_SPANS` functions and
                // the edited sibling in the same partition (`bucket: 0`), exercising dirty-closure
                // Phase O across a CGU `Interns`/`Origins` checksum & index shift!
                let mut clean_leaf = mk_add_chain_fn(
                    90,
                    2,
                    "clean_leaf$h1",
                    1,
                    5,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                );
                clean_leaf.debug_path = "crate_origins::shared::clean_leaf$h1".to_owned();
                items.push(clean_leaf);
                let mut helper = mk_caller_fn(
                    90,
                    1,
                    "shared_helper$h1",
                    &[(2, "clean_leaf$h1")],
                    InlineHint::Never,
                    Linkage::internal(),
                    &mut ins,
                );
                helper.debug_path = "crate_origins::shared::shared_helper$h1".to_owned();
                items.push(helper);
                let helper_sym = ins.intern_str("shared_helper$h1");
                let file_id = ins.intern_str("src/lib.rs");
                for i in 0..6u32 {
                    let sym = format!("clean_loc_{i}");
                    let path = format!("crate_origins::shared::{sym}");
                    let path_id = ins.intern_str(&path);
                    let sf_id: SourceFactId = ins.intern_source_fact(SourceFact {
                        file: file_id,
                        line: 10 + i,
                        col: 5,
                    });
                    let body = Body::Function(FnBody {
                        item: fn_id(90, 10 + u64::from(i)),
                        locals: IndexVec::from(vec![
                            Local {
                                role: LocalRole::Return,
                                ty: U32,
                            },
                            Local {
                                role: LocalRole::Argument,
                                ty: U32,
                            },
                            Local {
                                role: LocalRole::Temporary,
                                ty: BOOL_TY,
                            },
                            Local {
                                role: LocalRole::Temporary,
                                ty: U32,
                            },
                        ]),
                        blocks: IndexVec::from(vec![
                            BasicBlock {
                                cleanup: false,
                                statements: vec![Statement {
                                    kind: StatementKind::Assign {
                                        destination: Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: BOOL_TY,
                                        },
                                        value: Rvalue::Binary {
                                            op: BinaryOp::Eq,
                                            left: copy_local(1),
                                            right: const_u32(0),
                                        },
                                    },
                                }],
                                terminator: Terminator::Assert {
                                    condition: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(2),
                                            projection: Vec::new(),
                                            ty: BOOL_TY,
                                        }),
                                        ty: BOOL_TY,
                                    },
                                    expected: false,
                                    message: AssertMessage::DivisionByZero(copy_local(1)),
                                    target: BlockId(1),
                                    unwind: Unwind::Continue,
                                    track_caller: CallerLocation::None,
                                },
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: Vec::new(),
                                terminator: Terminator::Call(Call {
                                    callee: Callee::Direct(DirectItemRef {
                                        item: fn_id(90, 1),
                                        link_name: helper_sym,
                                    }),
                                    arguments: vec![copy_local(1)],
                                    destination: Place {
                                        local: LocalId(3),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    target: Some(BlockId(2)),
                                    unwind: Unwind::Continue,
                                    track_caller: CallerLocation::None,
                                    semantic: CallSemantic::Ordinary,
                                }),
                            },
                            BasicBlock {
                                cleanup: false,
                                statements: vec![Statement {
                                    kind: StatementKind::Assign {
                                        destination: Place {
                                            local: LocalId(0),
                                            projection: Vec::new(),
                                            ty: U32,
                                        },
                                        value: Rvalue::Binary {
                                            op: BinaryOp::Add,
                                            left: copy_local(3),
                                            right: const_u32(i + 1),
                                        },
                                    },
                                }],
                                terminator: Terminator::Return,
                            },
                        ]),
                        semantic: BodySemantic::Ordinary,
                        signature: Signature {
                            arguments: vec![U32],
                            result: U32,
                            abi: AbiSignature {
                                parameters: 1,
                                spread: None,
                                caller_location: false,
                                inline: InlineHint::None,
                            },
                        },
                    });
                    let mut origins = mk_origins(path_id, &body);
                    let site_oid = OriginId(origins.origins.len() as u32);
                    origins.origins.push(Origin {
                        kind: OriginKind::Statement,
                        source: Some(sf_id),
                        local_name: None,
                        inline_stack: Vec::new(),
                    });
                    origins.terminators[BlockId(0)] = site_oid;
                    items.push(JsItem::new_jir(
                        JsName::new(sym.clone()),
                        ItemKind::Fn,
                        BTreeSet::from([JsName::new("shared_helper$h1".to_owned())]),
                        Vec::new(),
                        Linkage::exported(JsName::new(sym)),
                        path,
                        JsItemPayload::encoded(JirItem { body, origins }),
                    ));
                }

                let mut edited_leaf = mk_add_chain_fn(
                    90,
                    98,
                    "edited_leaf$h1",
                    2,
                    edited_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                );
                edited_leaf.debug_path = "crate_origins::shared::edited_leaf$h1".to_owned();
                items.push(edited_leaf);
                let mut edited_entry = mk_caller_fn(
                    90,
                    99,
                    "edited_entry",
                    &[(1, "shared_helper$h1"), (98, "edited_leaf$h1")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("edited_entry".to_owned())),
                    &mut ins,
                );
                edited_entry.debug_path = "crate_origins::shared::edited_entry".to_owned();
                items.push(edited_entry);

                write_object(
                    &items,
                    "crate_origins",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            // 1. Directly verify `compute_pre_abi_fn_key` stays identical across CGU Interns +
            //    Origins checksum/index shift while flagging `requires_origins() == true`.
            let bytes_v1 = build_obj(7, false);
            let bytes_v2 = build_obj(42, true);
            let ro_v1 = read_object(&bytes_v1).expect("read v1").expect("is object");
            let ro_v2 = read_object(&bytes_v2).expect("read v2").expect("is object");
            let item_v1 = ro_v1
                .items
                .into_iter()
                .find(|it| it.name.as_str() == "clean_loc_0")
                .expect("clean_loc_0 v1");
            let item_v2 = ro_v2
                .items
                .into_iter()
                .find(|it| it.name.as_str() == "clean_loc_0")
                .expect("clean_loc_0 v2");
            let obj_v1 = item_v1.jir.object().expect("v1 obj");
            let obj_v2 = item_v2.jir.object().expect("v2 obj");
            assert_ne!(
                object_section_checksum(obj_v1, SectionId::Interns),
                object_section_checksum(obj_v2, SectionId::Interns),
                "test requires distinct CGU Interns checksums"
            );
            assert_ne!(
                object_section_checksum(obj_v1, SectionId::Origins),
                object_section_checksum(obj_v2, SectionId::Origins),
                "test requires distinct CGU Origins checksums"
            );
            assert!(
                item_v1
                    .jir
                    .summary()
                    .and_then(ItemSummary::thin)
                    .is_some_and(|t| t.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS)),
                "clean_loc_0 must carry ThinFlags::MAY_READ_ORIGIN_SPANS"
            );
            let enum_repr = crate::plan::enum_repr::EnumReprPlan::default();
            let mut enum_cache = ObjectEnumReprHashCache::new(&enum_repr);
            let k1 =
                compute_pre_abi_fn_key(&item_v1, &opts, &mut enum_cache).expect("v1 pre-abi key");
            let k2 =
                compute_pre_abi_fn_key(&item_v2, &opts, &mut enum_cache).expect("v2 pre-abi key");
            assert!(k1.requires_origins());
            assert_eq!(
                k1, k2,
                "MAY_READ_ORIGIN_SPANS pre-abi key must survive CGU Interns/Origins shifts"
            );

            // 2. End-to-end warm link across the CGU shift: must hit Phase O dirty closure,
            //    retain CGU-matched `OriginTable` in `CachedPartitionPhaseO.origins`, and produce
            //    100% bit-exact JS output vs. uncached!
            let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
                let out_js = dir.join(out_name);
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_origins".to_owned(),
                    objects: vec![obj_path.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts: o.clone(),
                };
                assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                fs::read_to_string(&out_js).expect("read js")
            };

            let caches = LinkCaches::new();
            fs::write(&obj_path, &bytes_v1).expect("write v1");
            let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);

            let pid = PartitionId {
                crate_name: "crate_origins".to_owned(),
                bucket: 0,
            };
            let snap_v1 = caches
                .phase_o_parts
                .get_latest_for_partition(&pid)
                .expect("v1 cached");
            assert!(
                snap_v1
                    .origins
                    .contains_key(&JsName::new("clean_loc_0".to_owned())),
                "CachedPartitionPhaseO must persist CGU-matched origins for MAY_READ_ORIGIN_SPANS; funcs={:?}, origins={:?}",
                snap_v1.funcs.keys().collect::<Vec<_>>(),
                snap_v1.origins.keys().collect::<Vec<_>>(),
            );

            fs::write(&obj_path, &bytes_v2).expect("write v2");
            let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "warm link after CGU Interns/Origins shift must be bit-exact"
            );
            assert_ne!(cold_v1, warm_v2);
            assert!(
                caches.phase_o_parts.stats().partial_hits > 0,
                "expected dirty-closure partial hit for MAY_READ_ORIGIN_SPANS CGU shift, got {:?}",
                caches.phase_o_parts.stats()
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        /// Regression test for Review 2 #5 (`stale2.sh`): when a nominal type `Q` in an edited
        /// CGU changes its `LayoutFacts::drop` (`DropKind::None` -> `DropKind::Own`) while an
        /// unchanged exported caller `go$rs` in the same CGU does not mention `Q` in its own body,
        /// `go$rs` keeps the exact same `PreAbiFnKey`. `FreshTypeIndex` MUST detect that the
        /// cached `Arc<Interns>` carries a stale `TypeDescriptor` for `Q`, evict/re-decode `go$rs`
        /// from the fresh CGU, and allow Phase O to inline `app$go` into `go$rs` without
        /// `InlineDecline::TypeConflict` — matching clean uncached output bit-for-bit, and still
        /// hitting `PreAbiFuncMemCache` cleanly on subsequent body-only edits.
        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "end-to-end 3-step daemon RAM cache regression test for stale TypeDescriptor conflict"
        )]
        fn pre_abi_and_phase_o_caches_invalidate_stale_interns_on_type_drop_kind_edit_without_inline_type_conflict(
        ) {
            use crate::link::thin_lto::stage2::{
                compute_pre_abi_fn_key, FreshTypeIndex, ObjectEnumReprHashCache,
            };
            use mires_object::item::read_object;
            use mires_object::jir::types::{
                AdtKind, FieldDescriptor, FieldKey, LayoutShape, NominalAbi, PinnedBoundary,
                StructMeta,
            };
            use mires_object::jir::DropKind;

            const Q_TY: TypeId = TypeId(77);

            let dir = temp_dir("stale_drop_kind_type_conflict");
            let obj_v1_path = dir.join("app_v1.o");
            let obj_v2_path = dir.join("app_v2.o");
            let obj_v3_path = dir.join("app_v3.o");
            let cache_dir = dir.join("cache");
            let opts = make_profile_opts(Profile::ReleaseSpeed, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSpeed, None);

            let build_obj = |q_has_drop: bool, go_addend: u32| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let q_name = ins.intern_str("Q");
                let f0 = ins.intern_str("a");
                let f1 = ins.intern_str("b");
                // 2-field struct so `EnumReprPlan::newtype_erasures` never touches `Q_TY` and
                // `PreAbiFnKey(go$rs)` stays 100% identical across `DropKind::None -> Own`.
                ins.intern_type(TypeDescriptor {
                    id: Q_TY,
                    name: Some(q_name),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 91,
                            local_hash: 700,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: q_name,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0),
                                    ty: U32,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(f1),
                                    ty: U32,
                                    offset: 4,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                    layout: LayoutFacts {
                        shape: LayoutShape::Sized {
                            size: 8,
                            align: NonZeroU64::new(4).expect("non-zero align"),
                        },
                        drop: if q_has_drop {
                            DropKind::Own
                        } else {
                            DropKind::None
                        },
                    },
                    js: JsFacts::plain(Q_TY),
                });

                // `app$go$h1(x: u32) -> u32`: touches `Q_TY` via a local so its `thin.types_hash`
                // changes when `Q` gains `DropKind::Own`.
                let go_path = "app::go".to_owned();
                let go_path_id = ins.intern_str(&go_path);
                let go_body = Body::Function(FnBody {
                    item: fn_id(91, 1),
                    locals: IndexVec::from(vec![
                        Local {
                            role: LocalRole::Return,
                            ty: U32,
                        },
                        Local {
                            role: LocalRole::Argument,
                            ty: U32,
                        },
                        Local {
                            role: LocalRole::Temporary,
                            ty: Q_TY,
                        },
                    ]),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: vec![
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: Q_TY,
                                    },
                                    value: Rvalue::Aggregate {
                                        kind: mires_object::jir::semantic::AggregateKind::Adt {
                                            definition: DefinitionId {
                                                crate_id: 91,
                                                local_hash: 700,
                                            },
                                            variant: mires_object::jir::types::VariantIdx(0),
                                            active_field: None,
                                        },
                                        result: Q_TY,
                                        operands: vec![copy_local(1), copy_local(1)],
                                    },
                                },
                            },
                            Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(0),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    value: Rvalue::Binary {
                                        op: BinaryOp::Add,
                                        left: copy_local(1),
                                        right: const_u32(go_addend),
                                    },
                                },
                            },
                        ],
                        terminator: Terminator::Return,
                    }]),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![U32],
                        result: U32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                });
                let go_origins = mk_origins(go_path_id, &go_body);
                let app_go = JsItem::new_jir(
                    JsName::new("app$go$h1".to_owned()),
                    ItemKind::Fn,
                    BTreeSet::new(),
                    Vec::new(),
                    Linkage::internal(),
                    go_path,
                    JsItemPayload::encoded(JirItem {
                        body: go_body,
                        origins: go_origins,
                    }),
                );

                // `go$rs(x: u32) -> u32`: exported wrapper calling `app$go$h1`; mentions ONLY
                // `U32` so its `PreAbiFnKey` stays identical across `q_has_drop` edits.
                let mut go_rs = mk_caller_fn(
                    91,
                    2,
                    "go$rs",
                    &[(1, "app$go$h1")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("go$rs".to_owned())),
                    &mut ins,
                );
                go_rs.debug_path = "app::go$rs".to_owned();

                // Add 8 unchanged exported sibling items so the partition reaches
                // `REPR_MICRO_SHARD_MIN_ITEMS` (8) and Stage 1b micro-shards `go$rs` as a shard
                // HIT — leaving `go$rs` `LinkJir::Encoded` so Stage 1c/Stage 2 hydrates it from
                // `PreAbiFuncMemCache` (reproducing `stale2.sh` faithfully!).
                let mut items = vec![app_go, go_rs];
                for i in 0..8u32 {
                    let sym = format!("pad_fn_{i}");
                    let mut pad = mk_add_chain_fn(
                        91,
                        10 + u64::from(i),
                        &sym,
                        1,
                        i + 3,
                        InlineHint::None,
                        Linkage::exported(JsName::new(sym.clone())),
                        &mut ins,
                    );
                    pad.debug_path = format!("app::{sym}");
                    items.push(pad);
                }

                write_object(
                    &items,
                    "app",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let bytes_v1 = build_obj(false, 1);
            let bytes_v2 = build_obj(true, 2);
            let bytes_v3 = build_obj(true, 100_000);

            // Confirm `go$rs` has the exact same `PreAbiFnKey` in v1 and v2 while `FreshTypeIndex`
            // detects the `TypeDescriptor` conflict on `Q_TY` across the two universes.
            let ro_v1 = read_object(&bytes_v1).expect("read v1").expect("obj");
            let ro_v2 = read_object(&bytes_v2).expect("read v2").expect("obj");
            let go_rs_v1 = ro_v1
                .items
                .iter()
                .find(|it| it.name.as_str() == "go$rs")
                .expect("go$rs v1");
            let go_rs_v2 = ro_v2
                .items
                .iter()
                .find(|it| it.name.as_str() == "go$rs")
                .expect("go$rs v2");
            let enum_repr = crate::plan::enum_repr::EnumReprPlan::default();
            let mut enum_cache = ObjectEnumReprHashCache::new(&enum_repr);
            assert_eq!(
                compute_pre_abi_fn_key(go_rs_v1, &opts, &mut enum_cache),
                compute_pre_abi_fn_key(go_rs_v2, &opts, &mut enum_cache),
                "test requires identical PreAbiFnKey on unchanged go$rs across DropKind edit"
            );
            let mut decoded_v2_table: BTreeMap<JsName, crate::item::LinkItem> = ro_v2
                .items
                .into_iter()
                .map(|mut it| {
                    it.jir.decode().expect("decode v2");
                    (it.name.clone(), it)
                })
                .collect();
            let fti =
                FreshTypeIndex::from_decoded_table(&decoded_v2_table, &BTreeSet::new(), false);
            assert!(
                fti.conflicts_with(go_rs_v1.jir.interns().expect("v1 interns")),
                "FreshTypeIndex must flag stale Q DropKind::None vs fresh DropKind::Own"
            );
            let ro_v3 = read_object(&bytes_v3).expect("read v3").expect("obj");
            assert!(
                !fti.conflicts_with(ro_v3.items[0].jir.interns().expect("v3 interns")),
                "FreshTypeIndex must NOT flag matching TypeDescriptors across v2 and v3"
            );
            decoded_v2_table.clear();

            fs::write(&obj_v1_path, &bytes_v1).expect("write v1");
            fs::write(&obj_v2_path, &bytes_v2).expect("write v2");
            fs::write(&obj_v3_path, &bytes_v3).expect("write v3");

            let link_with =
                |out_name: &str, obj: &PathBuf, o: &Opts, caches: Option<&LinkCaches>| -> String {
                    let out_js = dir.join(out_name);
                    let manifest = Manifest {
                        version: MANIFEST_VERSION,
                        crate_name: "app".to_owned(),
                        objects: vec![obj.clone()],
                        sources: Vec::new(),
                        crate_type: "cdylib".to_owned(),
                        output: Some(out_js.clone()),
                        rlibs: Vec::new(),
                        opts: o.clone(),
                    };
                    assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                    fs::read_to_string(&out_js).expect("read js")
                };

            let caches = LinkCaches::new();

            // Step 1: v1 (no Drop on Q) populates `PreAbiFuncMemCache` + `PhaseOMemCache`.
            let cold_v1 = link_with("cold_v1.js", &obj_v1_path, &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &obj_v1_path, &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);
            assert!(
                !cold_v1.contains("app$go$h1"),
                "v1 clean must inline app$go$h1 into go$rs:\n{cold_v1}"
            );
            assert!(
                caches.pre_abi_fns.len() > 0,
                "v1 cold must populate PreAbiFuncMemCache, stats={:?}",
                caches.pre_abi_fns.stats()
            );

            // Step 2: v2 (Q gains `DropKind::Own`) MUST match uncached bit-for-bit and still
            // inline `app$go$h1` into `go$rs` (no `InlineDecline::TypeConflict`!).
            let warm_v2 = link_with("warm_v2.js", &obj_v2_path, &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &obj_v2_path, &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "warm daemon output after Q gains DropKind::Own must match uncached bit-for-bit"
            );
            assert_ne!(cold_v1, warm_v2, "v2 edit must change emitted JS");
            assert!(
                !warm_v2.contains("app$go$h1"),
                "warm v2 must inline app$go$h1 into go$rs without TypeConflict:\n{warm_v2}"
            );

            // Step 3: v3 (body-only edit to `app$go$h1`, `Q` keeps `DropKind::Own`) MUST match
            // uncached bit-for-bit AND hit `PreAbiFuncMemCache` for `go$rs` without false eviction!
            let hits_before_v3 = caches.pre_abi_fns.stats().hits;
            let warm_v3 = link_with("warm_v3.js", &obj_v3_path, &opts, Some(&caches));
            let uncached_v3 = link_with("uncached_v3.js", &obj_v3_path, &uncached_opts, None);
            assert_eq!(
                warm_v3, uncached_v3,
                "warm daemon output on step 3 body edit must match uncached bit-for-bit"
            );
            assert_ne!(
                warm_v2, warm_v3,
                "step 3 edit must actually change the emitted JS"
            );
            assert!(
                caches.pre_abi_fns.stats().hits > hits_before_v3,
                "step 3 body-only edit must hit refreshed PreAbiFuncMemCache for go$rs, stats={:?}",
                caches.pre_abi_fns.stats()
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        fn fmt_write_cha_digest_is_decode_independent_across_core_and_imports() {
            use super::compute_fmt_write_cha_digest;
            use crate::item::LinkItem;
            use crate::lower::js::host::ItemIndex;
            use mires_object::item::read_object;

            let mk_cgu_bytes = |extra_str: Option<&str>| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                if let Some(s) = extra_str {
                    let _ = ins.intern_str(s);
                }
                let core_fn = mk_add_chain_fn(
                    1,
                    1,
                    "core$helper$h1",
                    1,
                    3,
                    InlineHint::None,
                    Linkage::internal(),
                    &mut ins,
                );
                write_object(
                    &[core_fn],
                    "core",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let b1 = mk_cgu_bytes(None);
            let b2 = mk_cgu_bytes(Some("extra_intern_in_rebuilt_cgu"));

            let build_table = |bytes: &[u8], decode_core: bool| -> BTreeMap<JsName, LinkItem> {
                let ro = read_object(bytes).expect("read obj").expect("is object");
                let mut table = BTreeMap::new();
                for mut item in ro.items {
                    if decode_core && item.jir.has_body() {
                        item.jir.ensure_decoded_fn().expect("decode body");
                    }
                    table.insert(item.name.clone(), item);
                }
                // Include an `ItemKind::Import` sharing the rebuilt CGU's `Object`.
                let imp_name = JsName::new("host$import$h1".to_owned());
                if let Some(sample) = table.values().next().cloned() {
                    let mut imp = sample;
                    imp.name = imp_name.clone();
                    imp.kind = ItemKind::Import;
                    imp.debug_path = "host::import".to_owned();
                    table.insert(imp_name, imp);
                }
                table
            };

            let items = ItemIndex::default();
            let d_cold = compute_fmt_write_cha_digest(&build_table(&b1, true), &items);
            let d_warm = compute_fmt_write_cha_digest(&build_table(&b2, false), &items);
            assert_eq!(
                d_cold, d_warm,
                "fmt_write_cha_digest must stay identical when core transitions Decoded -> Encoded and unrelated Imports rebuild"
            );
        }

        #[test]
        fn compute_phase_o_ext_dep_key_is_decode_independent_across_semantics() {
            use super::compute_phase_o_ext_dep_key;
            use crate::lower::js::host::{ItemEntry, ItemIndex};
            use mires_object::item::{read_object, FnBodyHeader};
            use mires_object::jir::semantic::{DropGlueLoop, StandardOperation};

            let mut ins = Interns::new();
            ins.intern_type(u32_desc());
            let mk_fn_with_sem =
                |local_hash: u64, sym: &str, semantic: BodySemantic, ins: &mut Interns| -> JsItem {
                    let path = format!("sib::{sym}");
                    let path_id = ins.intern_str(&path);
                    let body = Body::Function(FnBody {
                        item: fn_id(1, local_hash),
                        locals: IndexVec::from(vec![
                            Local {
                                role: LocalRole::Return,
                                ty: U32,
                            },
                            Local {
                                role: LocalRole::Argument,
                                ty: U32,
                            },
                        ]),
                        blocks: IndexVec::from(vec![BasicBlock {
                            cleanup: false,
                            statements: vec![Statement {
                                kind: StatementKind::Assign {
                                    destination: Place {
                                        local: LocalId(0),
                                        projection: Vec::new(),
                                        ty: U32,
                                    },
                                    value: Rvalue::Use(copy_local(1)),
                                },
                            }],
                            terminator: Terminator::Return,
                        }]),
                        semantic,
                        signature: Signature {
                            arguments: vec![U32],
                            result: U32,
                            abi: AbiSignature {
                                parameters: 1,
                                spread: None,
                                caller_location: false,
                                inline: InlineHint::None,
                            },
                        },
                    });
                    let origins = mk_origins(path_id, &body);
                    JsItem::new_jir(
                        JsName::new(sym.to_owned()),
                        ItemKind::Fn,
                        BTreeSet::new(),
                        Vec::new(),
                        Linkage::exported(JsName::new(sym.to_owned())),
                        path,
                        JsItemPayload::encoded(JirItem { body, origins }),
                    )
                };

            let fn_ord = mk_fn_with_sem(1, "sib$ordinary$h1", BodySemantic::Ordinary, &mut ins);
            let fn_std = mk_fn_with_sem(
                2,
                "sib$std_len$h2",
                BodySemantic::Standard(StandardOperation::StringLen),
                &mut ins,
            );
            let fn_drop = mk_fn_with_sem(
                3,
                "sib$drop_glue$h3",
                BodySemantic::DropGlue {
                    ty: U32,
                    loop_bound: DropGlueLoop::General,
                },
                &mut ins,
            );

            let obj_bytes = write_object(
                &[fn_ord, fn_std, fn_drop],
                "sib_crate",
                &ObjectIdentity::default(),
                ins,
                &BTreeMap::new(),
            );
            let ro_enc = read_object(&obj_bytes).expect("read").expect("obj");
            let ro_dec = read_object(&obj_bytes).expect("read").expect("obj");
            let ro_evict = read_object(&obj_bytes).expect("read").expect("obj");

            let mut enc_table = BTreeMap::new();
            for it in ro_enc.items {
                enc_table.insert(it.name.clone(), it);
            }
            let mut dec_table = BTreeMap::new();
            let mut populated_items = ItemIndex::default();
            for mut it in ro_dec.items {
                it.jir.decode().expect("decode fn");
                if let Some(id) = it.jir.summary().and_then(|s| s.key.item) {
                    let std_op = match it.jir.semantic() {
                        Some(BodySemantic::Standard(op)) => Some(op),
                        _ => None,
                    };
                    populated_items.insert(
                        id,
                        ItemEntry {
                            name: it.name.as_str().to_owned(),
                            params: Some(1),
                            result: Some(U32),
                            arguments: vec![U32],
                            caller_location: false,
                            caller_location_def: None,
                            is_core: false,
                            is_zst_closure_receiver: false,
                            standard: std_op,
                        },
                    );
                }
                dec_table.insert(it.name.clone(), it);
            }
            let mut evict_table = BTreeMap::new();
            for mut it in ro_evict.items {
                it.jir.decode().expect("decode fn");
                assert!(it.jir.evict_fn_body(|body, _| FnBodyHeader {
                    item: body.item,
                    semantic: body.semantic,
                    signature: body.signature.clone(),
                    caller_location_tys: Vec::new(),
                    has_host_block_or_extern: false,
                    boundary_call_tys: Vec::new(),
                    boundary_host_helpers: Vec::new(),
                    std_call_crates: Vec::new(),
                }));
                evict_table.insert(it.name.clone(), it);
            }

            let empty_items = ItemIndex::default();
            for name in ["sib$ordinary$h1", "sib$std_len$h2", "sib$drop_glue$h3"] {
                let jn = JsName::new(name.to_owned());
                assert!(enc_table[&jn].jir.semantic().is_none());
                assert!(dec_table[&jn].jir.semantic().is_some());
                assert!(evict_table[&jn].jir.semantic().is_some());
                let k_warm = compute_phase_o_ext_dep_key(&enc_table[&jn], &empty_items);
                let k_cold = compute_phase_o_ext_dep_key(&dec_table[&jn], &populated_items);
                let k_evict = compute_phase_o_ext_dep_key(&evict_table[&jn], &populated_items);
                assert_eq!(
                    k_warm, k_cold,
                    "ext_dep_key for `{name}` must be 100% invariant between COLD (Decoded + populated ItemIndex) and WARM (Encoded + sparse ItemIndex)"
                );
                assert_eq!(
                    k_warm, k_evict,
                    "ext_dep_key for `{name}` must be 100% invariant for EvictedFn"
                );
            }
        }

        #[test]
        fn verify_dirty_closure_post_budget_does_not_double_count_prev_work_growth() {
            use super::super::ZERO_HASH;
            use super::{verify_dirty_closure_post_budget, DirtyClosurePlan, InlineCapture};
            use crate::daemon::CachedPartitionPhaseO;
            use crate::opt::devirtualize::DevirtStats;
            use crate::opt::inline::{InlineBudgetTrace, InlineStats};

            let j = |s: &str| JsName::new(s.to_owned());
            let keep_a = j("keep_a");
            let work_a = j("work_a");

            let mut prev_trace = InlineBudgetTrace {
                used_waves: true,
                budget: 1_000,
                final_growth: 700,
                hit_program_budget: false,
                ..InlineBudgetTrace::default()
            };
            prev_trace.item_growth_delta.insert(keep_a.clone(), 300);
            prev_trace.item_growth_delta.insert(work_a.clone(), 400);

            let mut traces: [[Option<InlineBudgetTrace>; 3]; 2] =
                std::array::from_fn(|_| [None, None, None]);
            traces[0][0] = Some(prev_trace);

            let prev = CachedPartitionPhaseO {
                funcs: BTreeMap::new(),
                interns_pool: Vec::new(),
                item_interns: BTreeMap::new(),
                origins: BTreeMap::new(),
                summaries: BTreeMap::new(),
                inline_stats: InlineStats::default(),
                devirt_stats: DevirtStats::default(),
                dce_items: BTreeSet::new(),
                fmt_touched: BTreeSet::new(),
                witnesses_recorded: 0,
                witnesses_failed: 0,
                env_key: ZERO_HASH,
                item_fn_keys: BTreeMap::new(),
                import_fn_keys: BTreeMap::new(),
                ext_dep_keys: BTreeMap::new(),
                local_only_callees: BTreeSet::new(),
                imported_sole_callers: BTreeMap::new(),
                item_local_referrers: BTreeMap::new(),
                r1_local_referrers: None,
                inner_round_sole: std::array::from_fn(|_| [None, None]),
                item_pre_inline_bytes: BTreeMap::new(),
                item_post_inline_bytes: BTreeMap::new(),
                item_r1_pre_inline_bytes: BTreeMap::new(),
                item_r1_post_inline_bytes: BTreeMap::new(),
                import_pre_inline_bytes: BTreeMap::new(),
                import_r1_inline_bytes: BTreeMap::new(),
                import_jir_deps: BTreeMap::new(),
                item_pre_inline_refs: BTreeMap::new(),
                item_post_inline_refs: BTreeMap::new(),
                item_pre_o_callees: BTreeMap::new(),
                item_devirt_callees: BTreeMap::new(),
                item_vec_drop_callees: BTreeMap::new(),
                item_live_vec_drops: BTreeMap::new(),
                modified_items: BTreeSet::new(),
                boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
                r0_inline_items: BTreeSet::new(),
                r0_trigger_items: BTreeSet::new(),
                r1_modified_items: BTreeSet::new(),
                pre_devirt_items: BTreeSet::new(),
                r0_post_devirt_items: BTreeSet::new(),
                inline_round_traces: traces,
                item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
                item_inner_round_direct_callees: std::array::from_fn(|_| {
                    [BTreeMap::new(), BTreeMap::new()]
                }),
                part_budget: 1_000,
                r1_part_budget: None,
                max_site_charge: 0,
                inline_growth: 700,
                dirty_flags: PhaseODirtyFlags::empty(),
            };

            let plan = DirtyClosurePlan {
                work_set: BTreeSet::from([work_a.clone()]),
                keep_set: BTreeSet::from([keep_a]),
                read_only_callees: BTreeSet::new(),
                changed_imports: BTreeSet::new(),
                dirty_seeds: BTreeSet::from([work_a.clone()]),
                reaching_imports: BTreeSet::new(),
                replay_work_set: BTreeSet::from([work_a]),
                saturated_vec_drop_witnesses: BTreeSet::new(),
                saturated_work_vec_glues: BTreeSet::new(),
                work_pre_o_callees: BTreeMap::new(),
                cur_item_fn_keys: BTreeMap::new(),
                cur_import_fn_keys: BTreeMap::new(),
                cur_import_jir_deps: BTreeMap::new(),
                cur_ext_dep_keys: BTreeMap::new(),
                cur_pre_bytes: BTreeMap::new(),
                cur_pre_refs: BTreeMap::new(),
                cur_local_referrers: BTreeMap::new(),
                part_bytes_full: 2_000_000,
                new_part_budget: 1_000,
                budget_replay_mode: false,
                same_partition_scope: true,
            };

            let round_outcomes = std::array::from_fn(|_| [None, None, None]);

            // Old formula `prev.inline_growth (700) + wg (400) = 1100 >= 1000` falsely bailed;
            // true combined growth is `prev_keep_g (300) + work_g (400) = 700 < 1000` -> succeeds!
            let mut cap_ok = InlineCapture::default();
            cap_ok.inline_round_traces[0][0] = Some(InlineBudgetTrace {
                final_growth: 400,
                ..InlineBudgetTrace::default()
            });
            let stats_ok = InlineStats {
                max_round_growth: 400,
                ..InlineStats::default()
            };
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &plan,
                    &prev,
                    &round_outcomes,
                    [Some(1_000), None],
                    &cap_ok,
                    &stats_ok
                ),
                Some(400),
                "post_budget must not double-count prev_work_growth"
            );

            // True overflow (`300 + 750 = 1050 >= 1000`) MUST still fail closed!
            let mut cap_over = InlineCapture::default();
            cap_over.inline_round_traces[0][0] = Some(InlineBudgetTrace {
                final_growth: 750,
                ..InlineBudgetTrace::default()
            });
            let stats_over = InlineStats {
                max_round_growth: 750,
                ..InlineStats::default()
            };
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &plan,
                    &prev,
                    &round_outcomes,
                    [Some(1_000), None],
                    &cap_over,
                    &stats_over
                ),
                None,
                "true combined growth >= new_part_budget must fail closed"
            );
        }

        #[test]
        fn r0_keep_no_inline_succeeds_when_prev_r0_inlined_in_work_only() {
            let dir = temp_dir("r0_work_only_inline");
            let obj_path = dir.join("r0_work_only.o");
            let cache_dir = dir.join("cache");
            // Use `ReleaseSize` (`CrateCoalesced` bucket 0) so all 5 items share one partition:
            // - `keep_a`, `keep_b`, `keep_c` do NOT inline in round 0 (`keep_r0_inline == false`).
            // - `work_caller` inlines `tiny_leaf` in round 0 (`prev.r0_inline_items == {work_caller}`).
            let opts = make_profile_opts(Profile::ReleaseSize, Some(cache_dir));
            let uncached_opts = make_profile_opts(Profile::ReleaseSize, None);

            let build_obj = |work_seed: u32| -> Vec<u8> {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let keep_a = mk_add_chain_fn(
                    7,
                    1,
                    "keep_a",
                    2,
                    11,
                    InlineHint::None,
                    Linkage::exported(JsName::new("keep_a".to_owned())),
                    &mut ins,
                );
                let keep_b = mk_add_chain_fn(
                    7,
                    2,
                    "keep_b",
                    2,
                    22,
                    InlineHint::None,
                    Linkage::exported(JsName::new("keep_b".to_owned())),
                    &mut ins,
                );
                let keep_c = mk_add_chain_fn(
                    7,
                    3,
                    "keep_c",
                    2,
                    33,
                    InlineHint::None,
                    Linkage::exported(JsName::new("keep_c".to_owned())),
                    &mut ins,
                );
                let tiny_leaf = mk_add_chain_fn(
                    7,
                    4,
                    "tiny_leaf",
                    1,
                    work_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                );
                let work_caller = mk_caller_fn(
                    7,
                    5,
                    "work_caller",
                    &[(4, "tiny_leaf")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("work_caller".to_owned())),
                    &mut ins,
                );
                write_object(
                    &[keep_a, keep_b, keep_c, tiny_leaf, work_caller],
                    "crate_r0_work",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
                let out_js = dir.join(out_name);
                let manifest = Manifest {
                    version: MANIFEST_VERSION,
                    crate_name: "crate_r0_work".to_owned(),
                    objects: vec![obj_path.clone()],
                    sources: Vec::new(),
                    crate_type: "cdylib".to_owned(),
                    output: Some(out_js.clone()),
                    rlibs: Vec::new(),
                    opts: o.clone(),
                };
                assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
                fs::read_to_string(&out_js).expect("read js")
            };

            let caches = LinkCaches::new();
            fs::write(&obj_path, build_obj(101)).expect("write v1");
            let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
            let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
            assert_eq!(cold_v1, uncached_v1);

            let pid = PartitionId {
                crate_name: "crate_r0_work".to_owned(),
                bucket: 0,
            };
            let snap_v1 = caches
                .phase_o_parts
                .get_latest_for_partition(&pid)
                .expect("v1 cached");
            assert!(
                snap_v1
                    .r0_inline_items
                    .contains(&JsName::new("work_caller".to_owned())),
                "work_caller must inline tiny_leaf in r0: {:?}",
                snap_v1.r0_inline_items
            );
            assert!(
                !snap_v1
                    .r0_inline_items
                    .contains(&JsName::new("keep_a".to_owned())),
                "keep_a must not inline in r0"
            );

            // Edit `work_caller` (101 -> 202): previously bailed with `r0_keep_no_inline` because
            // `keep_r0_inline == false`; must now succeed via dirty-closure partial hit and match
            // uncached 100% bit-exactly!
            fs::write(&obj_path, build_obj(202)).expect("write v2");
            let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
            let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
            assert_eq!(
                warm_v2, uncached_v2,
                "warm link with work-only r0 inlining must be 100% bit-exact"
            );
            assert_ne!(cold_v1, warm_v2);
            assert!(
                caches.phase_o_parts.stats().partial_hits > 0,
                "expected dirty-closure partial hit instead of r0_keep_no_inline bailout, got {:?}",
                caches.phase_o_parts.stats()
            );

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        fn verify_dirty_closure_post_budget_respects_distinct_r1_budget() {
            use super::super::ZERO_HASH;
            use super::{verify_dirty_closure_post_budget, DirtyClosurePlan, InlineCapture};
            use crate::daemon::CachedPartitionPhaseO;
            use crate::opt::devirtualize::DevirtStats;
            use crate::opt::inline::{InlineBudgetTrace, InlineStats};

            let j = |s: &str| JsName::new(s.to_owned());
            let keep_a = j("keep_a");
            let work_a = j("work_a");

            // Case 1 (Task 1 soundness): outer round 0 has budget 1276, outer round 1 shrinks to
            // budget 609. In outer round 1, `prev_keep_g (575) + work_g (45) = 620 >= 609` MUST
            // fail closed even though `620 < 1276`!
            let mut r1_trace = InlineBudgetTrace {
                used_waves: true,
                budget: 609,
                final_growth: 575,
                hit_program_budget: false,
                ..InlineBudgetTrace::default()
            };
            r1_trace.item_growth_delta.insert(keep_a.clone(), 575);
            let mut traces: [[Option<InlineBudgetTrace>; 3]; 2] =
                std::array::from_fn(|_| [None, None, None]);
            traces[1][0] = Some(r1_trace);

            let prev_shrink = CachedPartitionPhaseO {
                funcs: BTreeMap::new(),
                interns_pool: Vec::new(),
                item_interns: BTreeMap::new(),
                origins: BTreeMap::new(),
                summaries: BTreeMap::new(),
                inline_stats: InlineStats::default(),
                devirt_stats: DevirtStats::default(),
                dce_items: BTreeSet::new(),
                fmt_touched: BTreeSet::new(),
                witnesses_recorded: 0,
                witnesses_failed: 0,
                env_key: ZERO_HASH,
                item_fn_keys: BTreeMap::new(),
                import_fn_keys: BTreeMap::new(),
                ext_dep_keys: BTreeMap::new(),
                local_only_callees: BTreeSet::new(),
                imported_sole_callers: BTreeMap::new(),
                item_local_referrers: BTreeMap::new(),
                r1_local_referrers: None,
                inner_round_sole: std::array::from_fn(|_| [None, None]),
                item_pre_inline_bytes: BTreeMap::new(),
                item_post_inline_bytes: BTreeMap::new(),
                item_r1_pre_inline_bytes: BTreeMap::new(),
                item_r1_post_inline_bytes: BTreeMap::new(),
                import_pre_inline_bytes: BTreeMap::new(),
                import_r1_inline_bytes: BTreeMap::new(),
                import_jir_deps: BTreeMap::new(),
                item_pre_inline_refs: BTreeMap::new(),
                item_post_inline_refs: BTreeMap::new(),
                item_pre_o_callees: BTreeMap::new(),
                item_devirt_callees: BTreeMap::new(),
                item_vec_drop_callees: BTreeMap::new(),
                item_live_vec_drops: BTreeMap::new(),
                modified_items: BTreeSet::new(),
                boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
                r0_inline_items: BTreeSet::new(),
                r0_trigger_items: BTreeSet::new(),
                r1_modified_items: BTreeSet::new(),
                pre_devirt_items: BTreeSet::new(),
                r0_post_devirt_items: BTreeSet::new(),
                inline_round_traces: traces,
                item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
                item_inner_round_direct_callees: std::array::from_fn(|_| {
                    [BTreeMap::new(), BTreeMap::new()]
                }),
                part_budget: 1_276,
                r1_part_budget: Some(609),
                max_site_charge: 0,
                inline_growth: 575,
                dirty_flags: PhaseODirtyFlags::empty(),
            };
            let plan = DirtyClosurePlan {
                work_set: BTreeSet::from([work_a.clone()]),
                keep_set: BTreeSet::from([keep_a]),
                read_only_callees: BTreeSet::new(),
                changed_imports: BTreeSet::new(),
                dirty_seeds: BTreeSet::from([work_a.clone()]),
                reaching_imports: BTreeSet::new(),
                replay_work_set: BTreeSet::from([work_a]),
                saturated_vec_drop_witnesses: BTreeSet::new(),
                saturated_work_vec_glues: BTreeSet::new(),
                work_pre_o_callees: BTreeMap::new(),
                cur_item_fn_keys: BTreeMap::new(),
                cur_import_fn_keys: BTreeMap::new(),
                cur_import_jir_deps: BTreeMap::new(),
                cur_ext_dep_keys: BTreeMap::new(),
                cur_pre_bytes: BTreeMap::new(),
                cur_pre_refs: BTreeMap::new(),
                cur_local_referrers: BTreeMap::new(),
                part_bytes_full: 2_552_000,
                new_part_budget: 1_276,
                budget_replay_mode: false,
                same_partition_scope: true,
            };
            let round_outcomes = std::array::from_fn(|_| [None, None, None]);
            let mut cap_r1 = InlineCapture::default();
            cap_r1.inline_round_traces[1][0] = Some(InlineBudgetTrace {
                final_growth: 45,
                ..InlineBudgetTrace::default()
            });
            let stats_r1 = InlineStats {
                max_round_growth: 45,
                ..InlineStats::default()
            };
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &plan,
                    &prev_shrink,
                    &round_outcomes,
                    [Some(1_276), Some(609)],
                    &cap_r1,
                    &stats_r1,
                ),
                None,
                "r1 combined growth 620 >= r1_budget 609 must fail closed even when < r0_budget 1276"
            );

            // Case 2 (Task 3a precision): outer round 0 has budget 384, outer round 1 expands to
            // budget 886. `prev_keep_g (575) + work_g (45) = 620 < 886` MUST succeed!
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &plan,
                    &prev_shrink,
                    &round_outcomes,
                    [Some(384), Some(886)],
                    &cap_r1,
                    &stats_r1,
                ),
                Some(45),
                "r1 combined growth 620 < r1_budget 886 must succeed even when >= r0_budget 384"
            );

            // Case 3 (P1-10): `budget_replay_mode = true` with `round_outcomes[1][0] == None` and
            // `work_cap.inline_round_traces[1][0] == None`: if `r1_budget` shrank to `<= prev_keep_g`
            // (575), `verify_dirty_closure_post_budget` MUST fail closed (`None`) instead of skipping
            // the check because `wt` is `None`.
            let mut replay_plan = plan;
            replay_plan.budget_replay_mode = true;
            let empty_cap = InlineCapture::default();
            let zero_stats = InlineStats::default();
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &replay_plan,
                    &prev_shrink,
                    &round_outcomes,
                    [Some(1_276), Some(575)],
                    &empty_cap,
                    &zero_stats,
                ),
                None,
                "budget_replay_mode must fail closed when wt == None and prev_keep_g (575) >= r1_budget (575)"
            );
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &replay_plan,
                    &prev_shrink,
                    &round_outcomes,
                    [Some(1_276), Some(576)],
                    &empty_cap,
                    &zero_stats,
                ),
                Some(0),
                "budget_replay_mode succeeds when wt == None, !pt.hit_program_budget, and prev_keep_g (575) < r1_budget (576)"
            );
            // Also verify `pt.hit_program_budget = true` bails when `r1_budget` crosses
            // `pt.min_rejected_budget_after` even with `wt == None`.
            let mut prev_hit = prev_shrink;
            prev_hit.inline_round_traces[1][0] = Some(InlineBudgetTrace {
                hit_program_budget: true,
                final_growth: 575,
                max_accepted_budget_after: 575,
                min_rejected_budget_after: 620,
                ..InlineBudgetTrace::default()
            });
            assert_eq!(
                verify_dirty_closure_post_budget(
                    &replay_plan,
                    &prev_hit,
                    &round_outcomes,
                    [Some(1_276), Some(620)],
                    &empty_cap,
                    &zero_stats,
                ),
                None,
                "budget_replay_mode must fail closed when wt == None and r1_budget (620) crosses min_rejected (620)"
            );
        }

        #[test]
        fn import_fn_key_and_ext_dep_key_are_invariant_to_spliced_link_item_refs() {
            use super::super::{ObjectEnumReprHashCache, ThinLtoLowerEnv};
            use super::{compute_phase_o_ext_dep_key, compute_phase_o_item_fn_key};
            use crate::analysis::byte_views::ByteViewPlan;
            use crate::analysis::heap::HeapPlan;
            use crate::item::LinkItem;
            use crate::link::thin_lto::stage1::solve_stage1_with_str_prov_mode;
            use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
            use crate::lower::js::unsize::VtableIndex;
            use crate::plan::enum_repr::EnumReprPlan;
            use crate::plan::flat_fields::FlatFieldsPlan;
            use crate::plan::flat_i64_array::FlatI64ArrayPlan;
            use crate::plan::pod_flat::PodFlatPlan;
            use mires_object::item::read_object;

            let mut ins = Interns::new();
            ins.intern_type(u32_desc());
            let callee = mk_add_chain_fn(
                9,
                1,
                "imp_leaf",
                1,
                7,
                InlineHint::Always,
                Linkage::exported(JsName::new("imp_leaf".to_owned())),
                &mut ins,
            );
            let caller = mk_caller_fn(
                9,
                2,
                "imp_caller",
                &[(1, "imp_leaf")],
                InlineHint::None,
                Linkage::exported(JsName::new("imp_caller".to_owned())),
                &mut ins,
            );
            let obj_bytes = write_object(
                &[callee, caller],
                "imp_crate",
                &ObjectIdentity::default(),
                ins,
                &BTreeMap::new(),
            );
            let ro = read_object(&obj_bytes).expect("read").expect("obj");
            let mut cold_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            for it in ro.items {
                cold_table.insert(it.name.clone(), it);
            }
            let imp_name = JsName::new("imp_caller".to_owned());
            let mut spliced_item = cold_table[&imp_name].clone();
            // Simulate `splice_hit_partitions` overwriting `item.refs` with post-lowering JS refs
            // (dropping inlined `imp_leaf` and adding a synthesized `$hc_0` hoisted constant).
            spliced_item.refs.clear();
            spliced_item.refs.insert(JsName::new("$hc_0".to_owned()));

            let opts = make_profile_opts(Profile::ReleaseSpeed, None);
            let plan = solve_stage1_with_str_prov_mode(
                &BTreeMap::new(),
                &[],
                &opts,
                None,
                crate::analysis::str_provenance::StrProvenanceMode::Auto,
            );
            let env_items = ItemIndex::default();
            let drop_glue = DropGlueIndex::default();
            let vec_oob = VecOobAssertIndex::default();
            let vtables = VtableIndex::default();
            let heap = HeapPlan::default();
            let pod_flat = PodFlatPlan::default();
            let flat_i64 = FlatI64ArrayPlan::default();
            let flat_fields = FlatFieldsPlan::default();
            let enum_repr = EnumReprPlan::default();
            let env = ThinLtoLowerEnv {
                opts: &opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                items: &env_items,
                drop_glue: &drop_glue,
                vec_oob_asserts: &vec_oob,
                vtables: &vtables,
                byte_views: ByteViewPlan::default(),
                heap: &heap,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64,
                flat_fields: &flat_fields,
                erased_cast_facts: None,
                enum_repr: &enum_repr,
                fat_str: false,
                track_panic_unwind: false,
            };
            let built_funcs = BTreeMap::new();
            let skip_repr = BTreeSet::new();
            let cfg = super::PhaseOConfig {
                table: &cold_table,
                built_funcs: &built_funcs,
                skip_repr_bodies: &skip_repr,
                plan: &plan,
                env: &env,
                has_custom_allocator: false,
                run_partition_fmt_kernel: false,
                cache: None,
            };
            let pre_mut = BTreeSet::new();
            let mut ec1 = ObjectEnumReprHashCache::new(&plan.enum_repr);
            let mut ec2 = ObjectEnumReprHashCache::new(&plan.enum_repr);
            let k_cold = compute_phase_o_item_fn_key(
                &imp_name,
                &cold_table[&imp_name],
                &cfg,
                &pre_mut,
                &mut ec1,
                false,
            )
            .expect("cold key");
            let k_spliced = compute_phase_o_item_fn_key(
                &imp_name,
                &spliced_item,
                &cfg,
                &pre_mut,
                &mut ec2,
                false,
            )
            .expect("spliced key");
            assert_eq!(
                k_cold, k_spliced,
                "inline_import fn_key (include_refs=false) must stay invariant when splice_hit_partitions rewrites LinkItem::refs"
            );

            // Also verify `compute_phase_o_ext_dep_key` ignores mutated `dep.refs` on `Static`
            // / `Vtable` items whenever `semantic_hash` is present.
            let mut static_cold = cold_table[&imp_name].clone();
            static_cold.kind = ItemKind::Static;
            let mut static_spliced = static_cold.clone();
            static_spliced.refs.clear();
            static_spliced.refs.insert(JsName::new("$hc_0".to_owned()));
            assert_eq!(
                compute_phase_o_ext_dep_key(&static_cold, &env_items),
                compute_phase_o_ext_dep_key(&static_spliced, &env_items),
                "ext_dep_key must ignore spliced refs when semantic_hash is present"
            );
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "regression test verifying Post-Round-7 inner_round_direct_callees persistence across both replayed and skipped inner rounds"
        )]
        fn post_round_7_inner_round_direct_callees_preserved_across_budget_replay_and_skipped_inner_round(
        ) {
            use super::super::{PreAbiFuncMap, ThinLtoLowerEnv, ZERO_HASH};
            use super::{
                run_partition_inline, IncInlineFlags, IncrementalInlineCtx, InlineCapture,
                PartitionPhaseOState, PhaseOConfig,
            };
            use crate::analysis::byte_views::ByteViewPlan;
            use crate::analysis::callgraph;
            use crate::analysis::heap::HeapPlan;
            use crate::daemon::{CachedPartitionPhaseO, PhaseODirtyFlags};
            use crate::item::LinkItem;
            use crate::link::partition::cache::FullKey;
            use crate::link::thin_lto::stage1::{
                solve_stage1_with_str_prov_mode, ThinLtoPartitionSlice,
            };
            use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
            use crate::lower::js::unsize::VtableIndex;
            use crate::opt::devirtualize::DevirtStats;
            use crate::opt::inline::{InlineBudgetTrace, InlineStats};
            use crate::plan::enum_repr::EnumReprPlan;
            use crate::plan::flat_fields::FlatFieldsPlan;
            use crate::plan::flat_i64_array::FlatI64ArrayPlan;
            use crate::plan::pod_flat::PodFlatPlan;
            use mires_object::item::read_object;
            use std::sync::Arc;

            let j = |s: &str| JsName::new(s.to_owned());

            // Helper building a self-contained partition + `prev` snapshot exercising either:
            // - `replayed_inner = true`: `work_caller -> imp_mid` (`#[inline(always)]`), where
            //   `imp_mid` calls `keep_leaf` (`#[inline(never)]`) + `imp_leaf` (`#[inline(always)]`).
            //   Inner round 0 inlines `imp_mid` into `work_caller`, exposing `imp_leaf` AND
            //   `keep_leaf` -> inner round 1 ACTUALLY RUNS under `budget_replay` (`round == 1`)!
            // - `replayed_inner = false`: `work_caller -> local_mid` (`#[inline(always)]`), where
            //   `local_mid` calls `keep_leaf` (`#[inline(never)]`) with NO new import call ->
            //   inner round 0 inlines `local_mid` exposing `keep_leaf`, and inner round 1 is
            //   SKIPPED (`did_run == false`) while `prev.inline_round_traces[0][1]` hit budget!
            let run_scenario = |replayed_inner: bool| {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let keep_leaf = mk_add_chain_fn(
                    11,
                    1,
                    "keep_leaf",
                    2,
                    5,
                    InlineHint::Never,
                    Linkage::exported(j("keep_leaf")),
                    &mut ins,
                );
                let imp_leaf = mk_caller_fn(
                    11,
                    2,
                    "imp_leaf",
                    &[(1, "keep_leaf")],
                    InlineHint::None,
                    Linkage::internal(),
                    &mut ins,
                );
                let mid = if replayed_inner {
                    mk_caller_fn(
                        11,
                        3,
                        "imp_mid",
                        &[(1, "keep_leaf"), (2, "imp_leaf")],
                        InlineHint::Always,
                        Linkage::internal(),
                        &mut ins,
                    )
                } else {
                    mk_caller_fn(
                        11,
                        3,
                        "local_mid",
                        &[(1, "keep_leaf")],
                        InlineHint::Always,
                        Linkage::internal(),
                        &mut ins,
                    )
                };
                let work_caller = mk_caller_fn(
                    11,
                    4,
                    "work_caller",
                    &[(
                        3,
                        if replayed_inner {
                            "imp_mid"
                        } else {
                            "local_mid"
                        },
                    )],
                    InlineHint::None,
                    Linkage::exported(j("work_caller")),
                    &mut ins,
                );
                let obj_bytes = write_object(
                    &[keep_leaf, imp_leaf, mid, work_caller],
                    "crate_pr7",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                );
                let ro = read_object(&obj_bytes).expect("read").expect("obj");
                let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
                let mut built_funcs: PreAbiFuncMap = BTreeMap::new();
                for mut it in ro.items {
                    it.jir.decode().expect("decode");
                    let interns = it.jir.interns().unwrap();
                    let vf = crate::lower::ssa::build(
                        it.jir.body().unwrap(),
                        it.jir.origins(),
                        &interns.types,
                        interns,
                    )
                    .expect("build ssa");
                    built_funcs.insert(it.name.clone(), Ok(vf));
                    table.insert(it.name.clone(), it);
                }

                let own_fn_set: BTreeSet<JsName> = if replayed_inner {
                    BTreeSet::from([j("work_caller")])
                } else {
                    BTreeSet::from([j("work_caller"), j("local_mid")])
                };
                let keep_set: BTreeSet<JsName> = BTreeSet::from([j("keep_leaf")]);
                let read_only_callees: BTreeSet<JsName> = BTreeSet::from([j("keep_leaf")]);
                let inline_imports: BTreeSet<JsName> = if replayed_inner {
                    BTreeSet::from([j("imp_mid"), j("imp_leaf")])
                } else {
                    BTreeSet::from([j("imp_leaf")])
                };
                let mut part_items: BTreeSet<JsName> = own_fn_set.clone();
                part_items.extend(keep_set.iter().cloned());

                let opts = make_profile_opts(Profile::ReleaseSize, None);
                let plan = solve_stage1_with_str_prov_mode(
                    &BTreeMap::new(),
                    &[],
                    &opts,
                    None,
                    crate::analysis::str_provenance::StrProvenanceMode::Auto,
                );
                let env_items = ItemIndex::default();
                let drop_glue = DropGlueIndex::default();
                let vec_oob = VecOobAssertIndex::default();
                let vtables = VtableIndex::default();
                let heap = HeapPlan::default();
                let pod_flat = PodFlatPlan::default();
                let flat_i64 = FlatI64ArrayPlan::default();
                let flat_fields = FlatFieldsPlan::default();
                let enum_repr = EnumReprPlan::default();
                let env = ThinLtoLowerEnv {
                    opts: &opts,
                    devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                    items: &env_items,
                    drop_glue: &drop_glue,
                    vec_oob_asserts: &vec_oob,
                    vtables: &vtables,
                    byte_views: ByteViewPlan::default(),
                    heap: &heap,
                    pod_flat: &pod_flat,
                    flat_i64_array: &flat_i64,
                    flat_fields: &flat_fields,
                    erased_cast_facts: None,
                    enum_repr: &enum_repr,
                    fat_str: false,
                    track_panic_unwind: false,
                };
                let skip_repr = BTreeSet::new();
                let cfg = PhaseOConfig {
                    table: &table,
                    built_funcs: &built_funcs,
                    skip_repr_bodies: &skip_repr,
                    plan: &plan,
                    env: &env,
                    has_custom_allocator: false,
                    run_partition_fmt_kernel: false,
                    cache: None,
                };
                let mut local_only_callees = BTreeSet::new();
                let mut imported_sole_callers = BTreeMap::new();
                if replayed_inner {
                    imported_sole_callers.insert(j("imp_mid"), j("work_caller"));
                    imported_sole_callers.insert(j("imp_leaf"), j("work_caller"));
                } else {
                    local_only_callees.insert(j("local_mid"));
                }
                let slice = ThinLtoPartitionSlice {
                    partition: PartitionId {
                        crate_name: "crate_pr7".to_owned(),
                        bucket: 0,
                    },
                    items: part_items.into_iter().collect(),
                    inline_imports,
                    external_deps: BTreeSet::new(),
                    local_only_callees,
                    imported_sole_callers,
                    relevant_cha: BTreeMap::new(),
                    narrow_key: FullKey::from_hash(ZERO_HASH),
                    full_key: FullKey::from_hash(ZERO_HASH),
                };

                // Seed `prev` as if Run 1 hit program budget in inner round 1 `(outer=0, ir=1)`
                // where `work_caller` had `pre_o_callees = {mid}` (no `keep_leaf`), and after
                // inner round 0 inlined `mid`, entering inner round 1 `work_caller` directly
                // called `keep_leaf` (stored in `item_inner_round_direct_callees[0][0]`).
                let mut r0_trace = InlineBudgetTrace {
                    used_waves: true,
                    budget: 384,
                    level_growth: vec![(0, 0), (0, 0)],
                    hit_program_budget: false,
                    ..InlineBudgetTrace::default()
                };
                r0_trace.item_level.insert(j("work_caller"), 1);
                let r1_inner_trace = InlineBudgetTrace {
                    used_waves: true,
                    budget: 384,
                    level_growth: vec![(0, 0), (0, 0)],
                    post_wave_growth: 0,
                    final_growth: 0,
                    max_accepted_budget_after: 0,
                    min_rejected_budget_after: i64::MAX,
                    hit_program_budget: true,
                    ..InlineBudgetTrace::default()
                };
                let mut traces: [[Option<InlineBudgetTrace>; 3]; 2] =
                    std::array::from_fn(|_| [None, None, None]);
                traces[0][0] = Some(r0_trace);
                traces[0][1] = Some(r1_inner_trace);

                let mut pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
                pre_o_callees.insert(
                    j("work_caller"),
                    Arc::new(BTreeSet::from([j(if replayed_inner {
                        "imp_mid"
                    } else {
                        "local_mid"
                    })])),
                );
                if !replayed_inner {
                    pre_o_callees
                        .insert(j("local_mid"), Arc::new(BTreeSet::from([j("keep_leaf")])));
                }
                let mut inner_callees: [[BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2]; 2] =
                    std::array::from_fn(|_| [BTreeMap::new(), BTreeMap::new()]);
                let mut expected_ir1_callees = BTreeSet::from([j("keep_leaf")]);
                if replayed_inner {
                    expected_ir1_callees.insert(j("imp_leaf"));
                }
                inner_callees[0][0]
                    .insert(j("work_caller"), Arc::new(expected_ir1_callees.clone()));
                if !replayed_inner {
                    inner_callees[0][0]
                        .insert(j("local_mid"), Arc::new(BTreeSet::from([j("keep_leaf")])));
                }

                let mut item_pre_bytes = BTreeMap::new();
                item_pre_bytes.insert(j("keep_leaf"), 64);

                let make_prev = |ir_callees: [[BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2]; 2]| {
                    CachedPartitionPhaseO {
                        funcs: BTreeMap::new(),
                        interns_pool: Vec::new(),
                        item_interns: BTreeMap::new(),
                        origins: BTreeMap::new(),
                        summaries: BTreeMap::new(),
                        inline_stats: InlineStats::default(),
                        devirt_stats: DevirtStats::default(),
                        dce_items: BTreeSet::new(),
                        fmt_touched: BTreeSet::new(),
                        witnesses_recorded: 0,
                        witnesses_failed: 0,
                        env_key: ZERO_HASH,
                        item_fn_keys: BTreeMap::new(),
                        import_fn_keys: BTreeMap::new(),
                        ext_dep_keys: BTreeMap::new(),
                        local_only_callees: BTreeSet::new(),
                        imported_sole_callers: BTreeMap::new(),
                        item_local_referrers: BTreeMap::new(),
                        r1_local_referrers: None,
                        inner_round_sole: std::array::from_fn(|_| [None, None]),
                        item_pre_inline_bytes: item_pre_bytes.clone(),
                        item_post_inline_bytes: BTreeMap::new(),
                        item_r1_pre_inline_bytes: BTreeMap::new(),
                        item_r1_post_inline_bytes: BTreeMap::new(),
                        import_pre_inline_bytes: BTreeMap::new(),
                        import_r1_inline_bytes: BTreeMap::new(),
                        import_jir_deps: BTreeMap::new(),
                        item_pre_inline_refs: BTreeMap::new(),
                        item_post_inline_refs: BTreeMap::new(),
                        item_pre_o_callees: pre_o_callees.clone(),
                        item_devirt_callees: BTreeMap::new(),
                        item_vec_drop_callees: BTreeMap::new(),
                        item_live_vec_drops: BTreeMap::new(),
                        modified_items: BTreeSet::new(),
                        boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
                        r0_inline_items: BTreeSet::new(),
                        r0_trigger_items: BTreeSet::new(),
                        r1_modified_items: BTreeSet::new(),
                        pre_devirt_items: BTreeSet::new(),
                        r0_post_devirt_items: BTreeSet::new(),
                        inline_round_traces: traces.clone(),
                        item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
                        item_inner_round_direct_callees: ir_callees,
                        part_budget: 384,
                        r1_part_budget: None,
                        max_site_charge: 0,
                        inline_growth: 0,
                        dirty_flags: PhaseODirtyFlags::INLINE_BUDGET_REJECTED,
                    }
                };

                let run_once =
                    |prev: &CachedPartitionPhaseO| -> (InlineCapture, Option<&'static str>, bool) {
                        let mut state = PartitionPhaseOState {
                            own_fn_set: own_fn_set.clone(),
                            part_scope: built_funcs.keys().cloned().collect(),
                            funcs: built_funcs.clone(),
                            interns: BTreeMap::new(),
                            origins: BTreeMap::new(),
                            summaries: BTreeMap::new(),
                            inline_stats: InlineStats::default(),
                            devirt_stats: DevirtStats::default(),
                            dce_items: BTreeSet::new(),
                            fmt_touched: BTreeSet::new(),
                            witnesses_recorded: 0,
                            witnesses_failed: 0,
                            pre_inline_mutated: BTreeSet::new(),
                            ran_pre_inline_prune_invoke: false,
                            pre_inline_invoke_modified: false,
                        };
                        let empty_set = BTreeSet::new();
                        let empty_deps = BTreeMap::new();
                        let empty_bytes = BTreeMap::new();
                        let empty_refs = BTreeMap::new();
                        let mut inc_ctx = IncrementalInlineCtx {
                            prev,
                            keep_set: &keep_set,
                            read_only_callees: &read_only_callees,
                            changed_imports: &empty_set,
                            dirty_seeds: &own_fn_set,
                            reaching_imports: &empty_set,
                            replay_work_set: &own_fn_set,
                            cur_import_jir_deps: &empty_deps,
                            cur_pre_bytes: &empty_bytes,
                            cur_pre_refs: &empty_refs,
                            saturated_vec_drop_witnesses: &empty_set,
                            saturated_work_vec_glues: &empty_set,
                            same_partition_scope: true,
                            actual_part_bytes: [None, None],
                            actual_part_budget: [None, None],
                            flags: IncInlineFlags::default()
                                .with(IncInlineFlags::BUDGET_REPLAY, true),
                            round_outcomes: std::array::from_fn(|_| [None, None, None]),
                            bail_reason: None,
                            budget_replay_fail: None,
                        };
                        let mut cap = InlineCapture::default();
                        let mut cg_cache = callgraph::IncrementalCallgraph::default();
                        let mut cg_dirty = BTreeSet::new();
                        let _ = run_partition_inline(
                            &slice,
                            &cfg,
                            false,
                            &mut state,
                            0,
                            Some(&mut inc_ctx),
                            None,
                            Some(&mut cap),
                            &mut cg_cache,
                            &mut cg_dirty,
                        );
                        let ran_ir1_replay = inc_ctx.round_outcomes[0][1].is_some();
                        (cap, inc_ctx.bail_reason, ran_ir1_replay)
                    };

                // Run 2 against Run 1's cached `prev`.
                let prev_v1 = make_prev(inner_callees);
                let (cap_v2, bail_v2, ran_ir1_v2) = run_once(&prev_v1);
                assert_eq!(
                    bail_v2, None,
                    "Run 2 (replayed_inner={replayed_inner}) must succeed without bailout"
                );
                assert_eq!(
                    ran_ir1_v2, replayed_inner,
                    "expected replayed_inner={replayed_inner} to exercise exact branch"
                );
                let captured_v2 = cap_v2.inner_round_direct_callees[0][0]
                    .get(&j("work_caller"))
                    .expect(
                        "Run 2 must preserve cap.inner_round_direct_callees[0][0][work_caller]",
                    );
                assert!(
                    captured_v2.contains(&j("keep_leaf")),
                    "captured inner-round callees must contain keep_leaf: {captured_v2:?}"
                );

                // Run 3 against Run 2's merged `item_inner_round_direct_callees` MUST NOT bail
                // with `budget_tarjan`!
                let prev_v2 = make_prev(cap_v2.inner_round_direct_callees);
                let (_, bail_v3, ran_ir1_v3) = run_once(&prev_v2);
                assert_eq!(
                    bail_v3, None,
                    "Run 3 (replayed_inner={replayed_inner}) must not bail with budget_tarjan"
                );
                assert_eq!(ran_ir1_v3, replayed_inner);

                // Negative check: dropping `item_inner_round_direct_callees` (the pre-fix bug)
                // WOULD fail `work_keep_callgraph_edges_match_prev` with `budget_tarjan`!
                let broken_prev =
                    make_prev(std::array::from_fn(|_| [BTreeMap::new(), BTreeMap::new()]));
                let (_, bail_broken, _) = run_once(&broken_prev);
                assert_eq!(
                    bail_broken,
                    Some("budget_tarjan"),
                    "omitting inner_round_direct_callees must trigger budget_tarjan"
                );
            };

            run_scenario(true);
            run_scenario(false);
        }

        #[test]
        fn multi_inner_round_metadata_reuse_and_incremental_cg_match_uncached_bit_identically() {
            let dir = temp_dir("multi_inner_reuse");
            let imp_obj = dir.join("crate_imp.o");
            let main_obj = dir.join("crate_main.o");

            // Build `crate_imp` with a 3-hop inline chain `imp_a -> imp_b -> imp_c` so
            // `crate_main::work_entry` calling `imp_a` triggers inner rounds 0 -> 1 -> 2,
            // exercising incremental callgraph updates and metadata epoch reuse across rounds.
            let build_imp = || {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let imp_c = mk_add_chain_fn(
                    21,
                    1,
                    "imp_c",
                    1,
                    7,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                );
                let imp_b = mk_caller_fn(
                    21,
                    2,
                    "imp_b",
                    &[(1, "imp_c")],
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                );
                let imp_a = mk_caller_fn(
                    21,
                    3,
                    "imp_a",
                    &[(2, "imp_b")],
                    InlineHint::Always,
                    Linkage::exported(JsName::new("imp_a".to_owned())),
                    &mut ins,
                );
                write_object(
                    &[imp_c, imp_b, imp_a],
                    "crate_imp",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };
            let build_main = |work_seed: u32| {
                let mut ins = Interns::new();
                ins.intern_type(u32_desc());
                let keep_a = mk_add_chain_fn(
                    22,
                    1,
                    "keep_a",
                    3,
                    13,
                    InlineHint::None,
                    Linkage::exported(JsName::new("keep_a".to_owned())),
                    &mut ins,
                );
                let keep_b = mk_add_chain_fn(
                    22,
                    2,
                    "keep_b",
                    3,
                    29,
                    InlineHint::None,
                    Linkage::exported(JsName::new("keep_b".to_owned())),
                    &mut ins,
                );
                let work_leaf = mk_add_chain_fn(
                    22,
                    3,
                    "work_leaf",
                    1,
                    work_seed,
                    InlineHint::Always,
                    Linkage::internal(),
                    &mut ins,
                );
                let work_entry = mk_caller_fn(
                    22,
                    4,
                    "work_entry",
                    &[(3, "work_leaf"), (3, "imp_a")],
                    InlineHint::None,
                    Linkage::exported(JsName::new("work_entry".to_owned())),
                    &mut ins,
                );
                write_object(
                    &[keep_a, keep_b, work_leaf, work_entry],
                    "crate_main",
                    &ObjectIdentity::default(),
                    ins,
                    &BTreeMap::new(),
                )
            };

            fs::write(&imp_obj, build_imp()).expect("write imp");

            for (tag, profile) in [
                ("speed", Profile::ReleaseSpeed),
                ("size", Profile::ReleaseSize),
            ] {
                let cache_dir = dir.join(format!("cache_{tag}"));
                let opts = make_profile_opts(profile, Some(cache_dir));
                let uncached_opts = make_profile_opts(profile, None);
                let caches = LinkCaches::new();

                let link_with = |out_name: &str, o: &Opts, c: Option<&LinkCaches>| -> String {
                    let out_js = dir.join(out_name);
                    let manifest = Manifest {
                        version: MANIFEST_VERSION,
                        crate_name: "crate_main".to_owned(),
                        objects: vec![imp_obj.clone(), main_obj.clone()],
                        sources: Vec::new(),
                        crate_type: "cdylib".to_owned(),
                        output: Some(out_js.clone()),
                        rlibs: Vec::new(),
                        opts: o.clone(),
                    };
                    assert_eq!(crate::link::run_with_caches(&manifest, None, c), 0);
                    fs::read_to_string(&out_js).expect("read js")
                };

                for (step, seed) in [(1usize, 101u32), (2, 202), (3, 303)] {
                    fs::write(&main_obj, build_main(seed)).expect("write main");
                    let cached_js =
                        link_with(&format!("{tag}_cached_{step}.js"), &opts, Some(&caches));
                    let uncached_js =
                        link_with(&format!("{tag}_uncached_{step}.js"), &uncached_opts, None);
                    assert_eq!(
                        cached_js, uncached_js,
                        "profile={tag} step={step}: cached multi-inner-round output must match uncached bit-exactly"
                    );
                }
                assert!(
                    caches.phase_o_parts.stats().partial_hits >= 2,
                    "profile={tag}: expected >= 2 partial hits across Runs 2 and 3, got {:?}",
                    caches.phase_o_parts.stats()
                );
            }

            fs::remove_dir_all(&dir).expect("clean dir");
        }

        #[test]
        fn func_may_reference_any_is_exact_superset_of_estimate_inline_cost_refs() {
            use super::func_may_reference_any;
            use crate::plan::ir_cost::estimate_inline_cost;
            use mires_object::item::read_object;

            let mut ins = Interns::new();
            ins.intern_type(u32_desc());
            let callee = mk_add_chain_fn(
                31,
                1,
                "target_callee",
                1,
                3,
                InlineHint::None,
                Linkage::internal(),
                &mut ins,
            );
            let caller = mk_caller_fn(
                31,
                2,
                "ref_caller",
                &[(1, "target_callee")],
                InlineHint::None,
                Linkage::exported(JsName::new("ref_caller".to_owned())),
                &mut ins,
            );
            let obj_bytes = write_object(
                &[callee, caller],
                "crate_ref_filter",
                &ObjectIdentity::default(),
                ins,
                &BTreeMap::new(),
            );
            let ro = read_object(&obj_bytes).expect("read").expect("obj");
            let opts = make_profile_opts(Profile::ReleaseSpeed, None);
            let empty_renames = BTreeMap::new();
            for mut it in ro.items {
                it.jir.decode().expect("decode");
                let interns = it.jir.interns().unwrap();
                let vf = crate::lower::ssa::build(
                    it.jir.body().unwrap(),
                    it.jir.origins(),
                    &interns.types,
                    interns,
                )
                .expect("ssa");
                let (_, refs) = estimate_inline_cost(vf.as_func(), interns, &empty_renames, &opts);
                for r in &refs {
                    if r.as_str() == "__rt" {
                        continue;
                    }
                    assert!(
                        func_may_reference_any(vf.as_func(), interns, |s| s == r.as_str()),
                        "func_may_reference_any must return true for every ref `{r}` emitted by estimate_inline_cost"
                    );
                }
                assert!(
                    !func_may_reference_any(vf.as_func(), interns, |s| s == "nonexistent_symbol"),
                    "func_may_reference_any must return false for absent symbol"
                );
            }
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "regression test verifying outer-round-1 and inner-round dynamic sole-referrer and liveness bailouts"
        )]
        fn outer_round_1_and_inner_round_sole_referrer_changes_bail_with_sole_ref_changed() {
            use super::super::{PreAbiFuncMap, ThinLtoLowerEnv, ZERO_HASH};
            use super::{
                run_partition_inline, IncInlineFlags, IncrementalInlineCtx, InlineCapture,
                PartitionPhaseOState, PhaseOConfig,
            };
            use crate::analysis::byte_views::ByteViewPlan;
            use crate::analysis::callgraph;
            use crate::analysis::heap::HeapPlan;
            use crate::daemon::{CachedInnerRoundSole, CachedPartitionPhaseO, PhaseODirtyFlags};
            use crate::item::LinkItem;
            use crate::link::partition::cache::FullKey;
            use crate::link::thin_lto::stage1::{
                solve_stage1_with_str_prov_mode, ThinLtoPartitionSlice,
            };
            use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
            use crate::lower::js::unsize::VtableIndex;
            use crate::opt::devirtualize::DevirtStats;
            use crate::opt::inline::InlineStats;
            use crate::plan::enum_repr::EnumReprPlan;
            use crate::plan::flat_fields::FlatFieldsPlan;
            use crate::plan::flat_i64_array::FlatI64ArrayPlan;
            use crate::plan::pod_flat::PodFlatPlan;
            use mires_object::item::read_object;
            use std::sync::Arc;

            let j = |s: &str| JsName::new(s.to_owned());
            let opts = make_profile_opts(Profile::ReleaseSpeed, None);

            // Partition items:
            // - `local_helper`: local-only callee (`local_only_callees`)
            // - `keep_caller`: clean caller calling `local_helper` (stays in `keep_set`)
            // - `work_caller`: dirty caller calling `local_helper` (in `work_set`)
            let mut ins = Interns::new();
            ins.intern_type(u32_desc());
            let local_helper = mk_add_chain_fn(
                41,
                1,
                "local_helper",
                2,
                5,
                InlineHint::Never,
                Linkage::internal(),
                &mut ins,
            );
            let keep_caller = mk_caller_fn(
                41,
                2,
                "keep_caller",
                &[(1, "local_helper")],
                InlineHint::None,
                Linkage::exported(j("keep_caller")),
                &mut ins,
            );
            let work_caller = mk_caller_fn(
                41,
                3,
                "work_caller",
                &[(1, "local_helper")],
                InlineHint::None,
                Linkage::exported(j("work_caller")),
                &mut ins,
            );
            let obj_bytes = write_object(
                &[local_helper, keep_caller, work_caller],
                "crate_sole_r1",
                &ObjectIdentity::default(),
                ins,
                &BTreeMap::new(),
            );
            let ro = read_object(&obj_bytes).expect("read").expect("obj");
            let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            let mut built_funcs: PreAbiFuncMap = BTreeMap::new();
            for mut it in ro.items {
                it.jir.decode().expect("decode");
                let interns = it.jir.interns().unwrap();
                let vf = crate::lower::ssa::build(
                    it.jir.body().unwrap(),
                    it.jir.origins(),
                    &interns.types,
                    interns,
                )
                .expect("ssa");
                built_funcs.insert(it.name.clone(), Ok(vf));
                table.insert(it.name.clone(), it);
            }

            let plan = solve_stage1_with_str_prov_mode(
                &BTreeMap::new(),
                &[],
                &opts,
                None,
                crate::analysis::str_provenance::StrProvenanceMode::Auto,
            );
            let env_items = ItemIndex::default();
            let drop_glue = DropGlueIndex::default();
            let vec_oob = VecOobAssertIndex::default();
            let vtables = VtableIndex::default();
            let heap = HeapPlan::default();
            let pod_flat = PodFlatPlan::default();
            let flat_i64 = FlatI64ArrayPlan::default();
            let flat_fields = FlatFieldsPlan::default();
            let enum_repr = EnumReprPlan::default();
            let env = ThinLtoLowerEnv {
                opts: &opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                items: &env_items,
                drop_glue: &drop_glue,
                vec_oob_asserts: &vec_oob,
                vtables: &vtables,
                byte_views: ByteViewPlan::default(),
                heap: &heap,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64,
                flat_fields: &flat_fields,
                erased_cast_facts: None,
                enum_repr: &enum_repr,
                fat_str: false,
                track_panic_unwind: false,
            };
            let skip_repr_bodies = BTreeSet::new();
            let cfg = PhaseOConfig {
                table: &table,
                built_funcs: &built_funcs,
                skip_repr_bodies: &skip_repr_bodies,
                plan: &plan,
                env: &env,
                has_custom_allocator: false,
                run_partition_fmt_kernel: false,
                cache: None,
            };
            let slice = ThinLtoPartitionSlice {
                partition: PartitionId {
                    crate_name: "crate_sole_r1".to_owned(),
                    bucket: 0,
                },
                items: vec![j("keep_caller"), j("local_helper"), j("work_caller")],
                inline_imports: BTreeSet::from([j("imp_callee")]),
                local_only_callees: BTreeSet::from([j("local_helper")]),
                imported_sole_callers: BTreeMap::from([(j("imp_callee"), j("work_caller"))]),
                relevant_cha: BTreeMap::new(),
                external_deps: BTreeSet::new(),
                narrow_key: FullKey::from_hash(ZERO_HASH),
                full_key: FullKey::from_hash(ZERO_HASH),
            };

            let own_fn_set = BTreeSet::from([j("work_caller")]);
            let keep_set = BTreeSet::from([j("keep_caller"), j("local_helper")]);
            let read_only_callees = BTreeSet::from([j("local_helper")]);
            let mut item_pre_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>> = BTreeMap::new();
            item_pre_refs.insert(
                j("keep_caller"),
                Arc::new(BTreeSet::from([j("local_helper")])),
            );
            item_pre_refs.insert(j("local_helper"), Arc::new(BTreeSet::new()));
            let mut item_pre_bytes = BTreeMap::new();
            item_pre_bytes.insert(j("keep_caller"), 64);
            item_pre_bytes.insert(j("local_helper"), 64);

            let make_prev =
                |r1_local_referrers: Option<BTreeMap<JsName, Option<JsName>>>,
                 inner_round_sole: [[Option<CachedInnerRoundSole>; 2]; 2]| {
                    CachedPartitionPhaseO {
                        funcs: BTreeMap::new(),
                        interns_pool: Vec::new(),
                        item_interns: BTreeMap::new(),
                        origins: BTreeMap::new(),
                        summaries: BTreeMap::new(),
                        inline_stats: InlineStats::default(),
                        devirt_stats: DevirtStats::default(),
                        dce_items: BTreeSet::new(),
                        fmt_touched: BTreeSet::new(),
                        witnesses_recorded: 0,
                        witnesses_failed: 0,
                        env_key: ZERO_HASH,
                        item_fn_keys: BTreeMap::new(),
                        import_fn_keys: BTreeMap::new(),
                        ext_dep_keys: BTreeMap::new(),
                        local_only_callees: slice.local_only_callees.clone(),
                        imported_sole_callers: slice.imported_sole_callers.clone(),
                        item_local_referrers: BTreeMap::from([(j("local_helper"), None)]),
                        r1_local_referrers,
                        inner_round_sole,
                        item_pre_inline_bytes: item_pre_bytes.clone(),
                        item_post_inline_bytes: BTreeMap::new(),
                        item_r1_pre_inline_bytes: BTreeMap::new(),
                        item_r1_post_inline_bytes: BTreeMap::new(),
                        import_pre_inline_bytes: BTreeMap::new(),
                        import_r1_inline_bytes: BTreeMap::new(),
                        import_jir_deps: BTreeMap::new(),
                        item_pre_inline_refs: item_pre_refs.clone(),
                        item_post_inline_refs: item_pre_refs.clone(),
                        item_pre_o_callees: BTreeMap::new(),
                        item_devirt_callees: BTreeMap::new(),
                        item_vec_drop_callees: BTreeMap::new(),
                        item_live_vec_drops: BTreeMap::new(),
                        modified_items: BTreeSet::new(),
                        boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
                        r0_inline_items: BTreeSet::new(),
                        r0_trigger_items: BTreeSet::new(),
                        r1_modified_items: BTreeSet::new(),
                        pre_devirt_items: BTreeSet::new(),
                        r0_post_devirt_items: BTreeSet::new(),
                        inline_round_traces: std::array::from_fn(|_| [None, None, None]),
                        item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
                        item_inner_round_direct_callees: std::array::from_fn(|_| {
                            [BTreeMap::new(), BTreeMap::new()]
                        }),
                        part_budget: 24_576,
                        r1_part_budget: Some(24_576),
                        max_site_charge: 0,
                        inline_growth: 0,
                        dirty_flags: PhaseODirtyFlags::empty(),
                    }
                };

            let run_round =
                |outer_round: usize, prev: &CachedPartitionPhaseO| -> Option<&'static str> {
                    let mut state = PartitionPhaseOState {
                        own_fn_set: own_fn_set.clone(),
                        part_scope: BTreeSet::from([j("work_caller"), j("local_helper")]),
                        funcs: BTreeMap::from([
                            (j("work_caller"), built_funcs[&j("work_caller")].clone()),
                            (j("local_helper"), built_funcs[&j("local_helper")].clone()),
                        ]),
                        interns: BTreeMap::new(),
                        origins: BTreeMap::new(),
                        summaries: BTreeMap::new(),
                        inline_stats: InlineStats::default(),
                        devirt_stats: DevirtStats::default(),
                        dce_items: BTreeSet::new(),
                        fmt_touched: BTreeSet::new(),
                        witnesses_recorded: 0,
                        witnesses_failed: 0,
                        pre_inline_mutated: BTreeSet::new(),
                        ran_pre_inline_prune_invoke: false,
                        pre_inline_invoke_modified: false,
                    };
                    let empty_set = BTreeSet::new();
                    let empty_deps = BTreeMap::new();
                    let empty_bytes = BTreeMap::new();
                    let empty_refs = BTreeMap::new();
                    let mut inc_ctx = IncrementalInlineCtx {
                        prev,
                        keep_set: &keep_set,
                        read_only_callees: &read_only_callees,
                        changed_imports: &empty_set,
                        dirty_seeds: &own_fn_set,
                        reaching_imports: &empty_set,
                        replay_work_set: &own_fn_set,
                        cur_import_jir_deps: &empty_deps,
                        cur_pre_bytes: &empty_bytes,
                        cur_pre_refs: &empty_refs,
                        saturated_vec_drop_witnesses: &empty_set,
                        saturated_work_vec_glues: &empty_set,
                        same_partition_scope: true,
                        actual_part_bytes: [None, None],
                        actual_part_budget: [None, None],
                        flags: IncInlineFlags::default(),
                        round_outcomes: std::array::from_fn(|_| [None, None, None]),
                        bail_reason: None,
                        budget_replay_fail: None,
                    };
                    let mut cap = InlineCapture::default();
                    let mut cg_cache = callgraph::IncrementalCallgraph::default();
                    let mut cg_dirty = BTreeSet::new();
                    let _ = run_partition_inline(
                        &slice,
                        &cfg,
                        false,
                        &mut state,
                        outer_round,
                        Some(&mut inc_ctx),
                        None,
                        Some(&mut cap),
                        &mut cg_cache,
                        &mut cg_dirty,
                    );
                    inc_ctx.bail_reason
                };

            // 1. Outer round 1: `prev` had `local_helper` sole-referred by `keep_caller` at R1,
            //    while `cur` has BOTH `keep_caller` and `work_caller` referring to `local_helper`
            //    (`None`). Must fail closed with `sole_ref_changed`!
            let prev_r1_drift = make_prev(
                Some(BTreeMap::from([(
                    j("local_helper"),
                    Some(j("keep_caller")),
                )])),
                std::array::from_fn(|_| [None, None]),
            );
            assert_eq!(
                run_round(1, &prev_r1_drift),
                Some("sole_ref_changed"),
                "outer round 1 local_referrers drift touching keep_set must bail with sole_ref_changed"
            );

            // 2. Outer round 1 matching `r1_local_referrers` (`None`) succeeds without bailout.
            let prev_r1_match = make_prev(
                Some(BTreeMap::from([(j("local_helper"), None)])),
                std::array::from_fn(|_| [None, None]),
            );
            assert_eq!(
                run_round(1, &prev_r1_match),
                None,
                "matching outer round 1 local_referrers must not bail"
            );

            // 3. Skipped inner round `(0, 1)`: `prev` ran `(0, 1)` on `keep_caller` while
            //    `local_helper` was sole-referred by `keep_caller`; `cur` skips `(0, 1)` in
            //    `work_set`, yet `work_caller` now also refers to `local_helper` (or flips
            //    `keep_caller` liveness / `imported_sole`). Must bail with `sole_ref_changed`!
            let mut ir_sole_local_drift: [[Option<CachedInnerRoundSole>; 2]; 2] =
                std::array::from_fn(|_| [None, None]);
            ir_sole_local_drift[0][0] = Some(CachedInnerRoundSole {
                local_referrers: BTreeMap::from([(j("local_helper"), Some(j("keep_caller")))]),
                imported_sole: BTreeMap::from([(j("imp_callee"), j("work_caller"))]),
                candidate_liveness: BTreeMap::from([(j("keep_caller"), true)]),
            });
            let prev_ir_local_drift = make_prev(None, ir_sole_local_drift);
            assert_eq!(
                run_round(0, &prev_ir_local_drift),
                Some("sole_ref_changed"),
                "skipped inner round local_referrers drift touching keep_set must bail"
            );

            let mut ir_sole_imp_drift: [[Option<CachedInnerRoundSole>; 2]; 2] =
                std::array::from_fn(|_| [None, None]);
            ir_sole_imp_drift[0][0] = Some(CachedInnerRoundSole {
                local_referrers: BTreeMap::from([(j("local_helper"), None)]),
                imported_sole: BTreeMap::from([(j("imp_callee"), j("keep_caller"))]),
                candidate_liveness: BTreeMap::from([(j("keep_caller"), true)]),
            });
            let prev_ir_imp_drift = make_prev(None, ir_sole_imp_drift);
            assert_eq!(
                run_round(0, &prev_ir_imp_drift),
                Some("sole_ref_changed"),
                "skipped inner round imported_sole drift touching keep_set must bail"
            );

            let mut ir_sole_live_drift: [[Option<CachedInnerRoundSole>; 2]; 2] =
                std::array::from_fn(|_| [None, None]);
            ir_sole_live_drift[0][0] = Some(CachedInnerRoundSole {
                local_referrers: BTreeMap::from([(j("local_helper"), None)]),
                imported_sole: BTreeMap::from([(j("imp_callee"), j("work_caller"))]),
                candidate_liveness: BTreeMap::from([(j("keep_caller"), false)]),
            });
            let prev_ir_live_drift = make_prev(None, ir_sole_live_drift);
            assert_eq!(
                run_round(0, &prev_ir_live_drift),
                Some("sole_ref_changed"),
                "skipped inner round keep_set liveness flip must bail"
            );
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "regression test verifying dead work_set candidate_liveness survives Done exit when prev also has a keep_set candidate"
        )]
        fn dead_work_candidate_liveness_preserved_when_advance_exits_done() {
            use super::super::{PreAbiFuncMap, ThinLtoLowerEnv, ZERO_HASH};
            use super::{
                run_partition_inline, IncInlineFlags, IncrementalInlineCtx, InlineCapture,
                PartitionPhaseOState, PhaseOConfig,
            };
            use crate::analysis::byte_views::ByteViewPlan;
            use crate::analysis::callgraph;
            use crate::analysis::heap::HeapPlan;
            use crate::daemon::{CachedInnerRoundSole, CachedPartitionPhaseO, PhaseODirtyFlags};
            use crate::item::LinkItem;
            use crate::link::partition::cache::FullKey;
            use crate::link::thin_lto::stage1::{
                solve_stage1_with_str_prov_mode, ThinLtoPartitionSlice,
            };
            use crate::lower::js::host::{DropGlueIndex, ItemIndex, VecOobAssertIndex};
            use crate::lower::js::unsize::VtableIndex;
            use crate::opt::devirtualize::DevirtStats;
            use crate::opt::inline::InlineStats;
            use crate::plan::enum_repr::EnumReprPlan;
            use crate::plan::flat_fields::FlatFieldsPlan;
            use crate::plan::flat_i64_array::FlatI64ArrayPlan;
            use crate::plan::pod_flat::PodFlatPlan;
            use mires_object::item::read_object;
            use std::sync::Arc;

            let j = |s: &str| JsName::new(s.to_owned());
            let opts = make_profile_opts(Profile::ReleaseSpeed, None);

            // `dead_work` is in `local_only_callees` with zero live callers (`live_items == false`).
            // In inner round 0, `dead_work` inlines `mid_always` and exposes a brand-new direct
            // call to `imp_leaf` (in `slice.inline_imports`), so `advance_inline_round_state`
            // enters inner round 1 with `next_candidates = { dead_work }`, records
            // `candidate_liveness = { dead_work: false }`, and exits `Done` (`next_eligible` empty).
            // The post-loop skipped-inner-round check MUST NOT overwrite `candidate_liveness` with
            // empty even when `prev.inner_round_sole[0][0]` contains `keep_cand: true`!
            let mut ins = Interns::new();
            ins.intern_type(u32_desc());
            let imp_leaf = mk_caller_fn(
                42,
                1,
                "imp_leaf",
                &[(4, "keep_cand")],
                InlineHint::None,
                Linkage::exported(j("imp_leaf")),
                &mut ins,
            );
            let mid_always = mk_caller_fn(
                42,
                2,
                "mid_always",
                &[(1, "imp_leaf")],
                InlineHint::Always,
                Linkage::internal(),
                &mut ins,
            );
            let dead_work = mk_caller_fn(
                42,
                3,
                "dead_work",
                &[(2, "mid_always")],
                InlineHint::None,
                Linkage::internal(),
                &mut ins,
            );
            let keep_cand = mk_add_chain_fn(
                42,
                4,
                "keep_cand",
                2,
                11,
                InlineHint::Never,
                Linkage::exported(j("keep_cand")),
                &mut ins,
            );
            let obj_bytes = write_object(
                &[imp_leaf, mid_always, dead_work, keep_cand],
                "crate_dead_cand",
                &ObjectIdentity::default(),
                ins,
                &BTreeMap::new(),
            );
            let ro = read_object(&obj_bytes).expect("read").expect("obj");
            let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            let mut built_funcs: PreAbiFuncMap = BTreeMap::new();
            for mut it in ro.items {
                it.jir.decode().expect("decode");
                let interns = it.jir.interns().unwrap();
                let vf = crate::lower::ssa::build(
                    it.jir.body().unwrap(),
                    it.jir.origins(),
                    &interns.types,
                    interns,
                )
                .expect("ssa");
                built_funcs.insert(it.name.clone(), Ok(vf));
                table.insert(it.name.clone(), it);
            }

            let plan = solve_stage1_with_str_prov_mode(
                &BTreeMap::new(),
                &[],
                &opts,
                None,
                crate::analysis::str_provenance::StrProvenanceMode::Auto,
            );
            let env_items = ItemIndex::default();
            let drop_glue = DropGlueIndex::default();
            let vec_oob = VecOobAssertIndex::default();
            let vtables = VtableIndex::default();
            let heap = HeapPlan::default();
            let pod_flat = PodFlatPlan::default();
            let flat_i64 = FlatI64ArrayPlan::default();
            let flat_fields = FlatFieldsPlan::default();
            let enum_repr = EnumReprPlan::default();
            let env = ThinLtoLowerEnv {
                opts: &opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                items: &env_items,
                drop_glue: &drop_glue,
                vec_oob_asserts: &vec_oob,
                vtables: &vtables,
                byte_views: ByteViewPlan::default(),
                heap: &heap,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64,
                flat_fields: &flat_fields,
                erased_cast_facts: None,
                enum_repr: &enum_repr,
                fat_str: false,
                track_panic_unwind: false,
            };
            let skip_repr_bodies = BTreeSet::new();
            let cfg = PhaseOConfig {
                table: &table,
                built_funcs: &built_funcs,
                skip_repr_bodies: &skip_repr_bodies,
                plan: &plan,
                env: &env,
                has_custom_allocator: false,
                run_partition_fmt_kernel: false,
                cache: None,
            };
            let slice = ThinLtoPartitionSlice {
                partition: PartitionId {
                    crate_name: "crate_dead_cand".to_owned(),
                    bucket: 0,
                },
                items: vec![j("dead_work"), j("keep_cand")],
                inline_imports: BTreeSet::from([j("mid_always"), j("imp_leaf")]),
                local_only_callees: BTreeSet::from([j("dead_work")]),
                imported_sole_callers: BTreeMap::new(),
                relevant_cha: BTreeMap::new(),
                external_deps: BTreeSet::new(),
                narrow_key: FullKey::from_hash(ZERO_HASH),
                full_key: FullKey::from_hash(ZERO_HASH),
            };
            let own_fn_set = BTreeSet::from([j("dead_work")]);
            let keep_set = BTreeSet::from([j("keep_cand")]);
            let read_only_callees = BTreeSet::new();

            let mut prev_inner_sole: [[Option<CachedInnerRoundSole>; 2]; 2] =
                std::array::from_fn(|_| [None, None]);
            prev_inner_sole[0][0] = Some(CachedInnerRoundSole {
                local_referrers: BTreeMap::new(),
                imported_sole: BTreeMap::new(),
                candidate_liveness: BTreeMap::from([(j("keep_cand"), true)]),
            });
            let prev = CachedPartitionPhaseO {
                funcs: BTreeMap::new(),
                interns_pool: Vec::new(),
                item_interns: BTreeMap::new(),
                origins: BTreeMap::new(),
                summaries: BTreeMap::new(),
                inline_stats: InlineStats::default(),
                devirt_stats: DevirtStats::default(),
                dce_items: BTreeSet::new(),
                fmt_touched: BTreeSet::new(),
                witnesses_recorded: 0,
                witnesses_failed: 0,
                env_key: ZERO_HASH,
                item_fn_keys: BTreeMap::new(),
                import_fn_keys: BTreeMap::new(),
                ext_dep_keys: BTreeMap::new(),
                local_only_callees: slice.local_only_callees.clone(),
                imported_sole_callers: BTreeMap::new(),
                item_local_referrers: BTreeMap::new(),
                r1_local_referrers: None,
                inner_round_sole: prev_inner_sole,
                item_pre_inline_bytes: BTreeMap::from([(j("keep_cand"), 64)]),
                item_post_inline_bytes: BTreeMap::new(),
                item_r1_pre_inline_bytes: BTreeMap::new(),
                item_r1_post_inline_bytes: BTreeMap::new(),
                import_pre_inline_bytes: BTreeMap::new(),
                import_r1_inline_bytes: BTreeMap::new(),
                import_jir_deps: BTreeMap::new(),
                item_pre_inline_refs: BTreeMap::from([(j("keep_cand"), Arc::new(BTreeSet::new()))]),
                item_post_inline_refs: BTreeMap::from([(
                    j("keep_cand"),
                    Arc::new(BTreeSet::new()),
                )]),
                item_pre_o_callees: BTreeMap::new(),
                item_devirt_callees: BTreeMap::new(),
                item_vec_drop_callees: BTreeMap::new(),
                item_live_vec_drops: BTreeMap::new(),
                modified_items: BTreeSet::new(),
                boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
                r0_inline_items: BTreeSet::new(),
                r0_trigger_items: BTreeSet::new(),
                r1_modified_items: BTreeSet::new(),
                pre_devirt_items: BTreeSet::new(),
                r0_post_devirt_items: BTreeSet::new(),
                inline_round_traces: std::array::from_fn(|_| [None, None, None]),
                item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
                item_inner_round_direct_callees: std::array::from_fn(|_| {
                    [BTreeMap::new(), BTreeMap::new()]
                }),
                part_budget: 24_576,
                r1_part_budget: None,
                max_site_charge: 0,
                inline_growth: 0,
                dirty_flags: PhaseODirtyFlags::empty(),
            };

            let mut state = PartitionPhaseOState {
                own_fn_set: own_fn_set.clone(),
                part_scope: BTreeSet::from([j("dead_work"), j("mid_always"), j("imp_leaf")]),
                funcs: BTreeMap::from([
                    (j("dead_work"), built_funcs[&j("dead_work")].clone()),
                    (j("mid_always"), built_funcs[&j("mid_always")].clone()),
                    (j("imp_leaf"), built_funcs[&j("imp_leaf")].clone()),
                ]),
                interns: BTreeMap::new(),
                origins: BTreeMap::new(),
                summaries: BTreeMap::new(),
                inline_stats: InlineStats::default(),
                devirt_stats: DevirtStats::default(),
                dce_items: BTreeSet::new(),
                fmt_touched: BTreeSet::new(),
                witnesses_recorded: 0,
                witnesses_failed: 0,
                pre_inline_mutated: BTreeSet::new(),
                ran_pre_inline_prune_invoke: false,
                pre_inline_invoke_modified: false,
            };
            let empty_set = BTreeSet::new();
            let empty_deps = BTreeMap::new();
            let empty_bytes = BTreeMap::new();
            let empty_refs = BTreeMap::new();
            let mut inc_ctx = IncrementalInlineCtx {
                prev: &prev,
                keep_set: &keep_set,
                read_only_callees: &read_only_callees,
                changed_imports: &empty_set,
                dirty_seeds: &own_fn_set,
                reaching_imports: &empty_set,
                replay_work_set: &own_fn_set,
                cur_import_jir_deps: &empty_deps,
                cur_pre_bytes: &empty_bytes,
                cur_pre_refs: &empty_refs,
                saturated_vec_drop_witnesses: &empty_set,
                saturated_work_vec_glues: &empty_set,
                same_partition_scope: true,
                actual_part_bytes: [None, None],
                actual_part_budget: [None, None],
                flags: IncInlineFlags::default(),
                round_outcomes: std::array::from_fn(|_| [None, None, None]),
                bail_reason: None,
                budget_replay_fail: None,
            };
            let mut cap = InlineCapture::default();
            let mut cg_cache = callgraph::IncrementalCallgraph::default();
            let mut cg_dirty = BTreeSet::new();
            let _ = run_partition_inline(
                &slice,
                &cfg,
                false,
                &mut state,
                0,
                Some(&mut inc_ctx),
                None,
                Some(&mut cap),
                &mut cg_cache,
                &mut cg_dirty,
            );
            assert_eq!(inc_ctx.bail_reason, None);
            let captured = cap.inner_round_sole[0][0]
                .as_ref()
                .expect("advance_inline_round_state must record inner_round_sole[0][0]");
            assert_eq!(
                captured.candidate_liveness.get(&j("dead_work")),
                Some(&false),
                "post-loop skipped-inner-round check must preserve dead_work -> false in candidate_liveness: {:?}",
                captured.candidate_liveness
            );
        }
    }
}
