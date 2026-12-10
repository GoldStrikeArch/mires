//! Phase O: interprocedural summaries, cost-guided inlining, devirtualization,
//! projection cleanup, invoke pruning, and summary-driven pure-call DCE.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::callgraph::{self, Callgraph};
use crate::analysis::effects::{self, Summaries};
use crate::analysis::heap::{HeapIncrementalSets, HeapPlan};
use crate::analysis::type_escape::InternsKey;
use crate::item::{write_program, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::origin::OriginTable;
use crate::jir::repr::{
    Carrier, Func, OpKind, PassResult, PreAbi, Proj, RAssertMessage, RCallee, RTerm, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, DefinitionId, DropGlue, StandardOperation,
    TypeId,
};
use crate::jir::summary::ItemSummary;
use crate::jir::types::{RepresentationCandidate, TypeDescriptor, TypeKind, TypeTable};
use crate::jir::Interns;
use crate::opt::inline::{InlineConfig, Metadata};
use crate::opt::pipeline::OPass;
use crate::plan::ir_cost::{cost_mode, estimate_inline_cost, AnalyticalCostMode};

use super::driver::{lower_input, Ctx, TableUndoLog};
use super::report::OGroup;

pub(super) fn merge_o_stats(dst: &mut OGroup, src: OGroup) {
    dst.inline.applied += src.inline.applied;
    dst.inline.cross_object_applied += src.inline.cross_object_applied;
    dst.inline.declined_budget += src.inline.declined_budget;
    for (reason, count) in src.inline.declined {
        *dst.inline.declined.entry(reason).or_default() += count;
    }
    dst.inline.bytes_before += src.inline.bytes_before;
    dst.inline.bytes_after += src.inline.bytes_after;
    dst.inline.items.extend(src.inline.items);
    dst.devirt.applied += src.devirt.applied;
    dst.devirt.items.extend(src.devirt.items);
    dst.dce_items.extend(src.dce_items);
    dst.witnesses_recorded += src.witnesses_recorded;
    dst.witnesses_failed += src.witnesses_failed;
}

/// Persistent measurement cache carried from pre-repr `o_group` into post-repr `o_group_with_mode`
/// so unchanged functions are not re-measured when only a handful of items changed in between.
pub(super) struct OGroupCache {
    round_state: InlineRoundState,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    summaries: Summaries,
    range_asserts: u64,
    range_comparisons: u64,
}

impl OGroupCache {
    pub(super) fn mark_dirty(&mut self, names: impl IntoIterator<Item = JsName>) {
        self.round_state.dirty_items.extend(names);
    }

    pub(super) fn into_effects_and_range(self) -> (Summaries, u64, u64) {
        (self.summaries, self.range_asserts, self.range_comparisons)
    }

    fn sync_analyses(
        &mut self,
        byte_views: ByteViewPlan,
        heap: &HeapPlan,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) {
        if self.byte_views == byte_views && &self.heap == heap {
            return;
        }
        // Analytical inline sizing depends solely on `(Func, Interns, renames, Opts)` and not on
        // `ByteViewPlan`/`HeapPlan`, so analysis refreshes need not invalidate cached sizes.
        if cost_mode() == AnalyticalCostMode::Analytical {
            self.byte_views = byte_views;
            self.heap = heap.clone();
            return;
        }
        let (old_globals, old_sets) = self.heap.split_cache_key();
        let (new_globals, new_sets) = heap.split_cache_key();
        if self.round_state.dirty_items.is_all()
            || self.byte_views != byte_views
            || old_globals != new_globals
        {
            self.byte_views = byte_views;
            self.heap = heap.clone();
            self.round_state.dirty_items.mark_all();
            return;
        }
        if let Some(dirty) = self.round_state.dirty_items.as_items_mut() {
            let HeapIncrementalSets {
                typed_heap_mode: old_typed_mode,
                native_string_enabled: old_nstr,
                native_vec_enabled: old_nvec,
                raw_alloc_reach: old_raw_alloc,
                boxed_defs: old_boxed_defs,
                raw_field_projected_defs: old_raw_defs,
                smi_u32_fields: old_smi_u32,
                packed_arr_vec_types: old_packed_vecs,
                identity_free_array_params: old_id_free,
            } = old_sets;
            let HeapIncrementalSets {
                typed_heap_mode: new_typed_mode,
                native_string_enabled: new_nstr,
                native_vec_enabled: new_nvec,
                raw_alloc_reach: new_raw_alloc,
                boxed_defs: new_boxed_defs,
                raw_field_projected_defs: new_raw_defs,
                smi_u32_fields: new_smi_u32,
                packed_arr_vec_types: new_packed_vecs,
                identity_free_array_params: new_id_free,
            } = new_sets;
            let mode_diff = HeapModeDiff {
                native_str_changed: old_nstr != new_nstr,
                native_vec_changed: old_nvec != new_nvec,
                typed_heap_or_raw_changed: old_typed_mode != new_typed_mode
                    || old_raw_alloc != new_raw_alloc,
            };
            let changed_defs: HashSet<DefinitionId> = old_boxed_defs
                .symmetric_difference(new_boxed_defs)
                .chain(old_raw_defs.symmetric_difference(new_raw_defs))
                .copied()
                .collect();
            let changed_tys: HashSet<TypeId> = old_packed_vecs
                .symmetric_difference(new_packed_vecs)
                .copied()
                .chain(
                    old_smi_u32
                        .symmetric_difference(new_smi_u32)
                        .map(|(ty, _)| *ty),
                )
                .collect();
            let mut changed_id_free_fns: HashSet<&str> = HashSet::new();
            for (name, mask) in old_id_free {
                if new_id_free.get(name) != Some(mask) {
                    changed_id_free_fns.insert(name.as_str());
                }
            }
            for (name, mask) in new_id_free {
                if old_id_free.get(name) != Some(mask) {
                    changed_id_free_fns.insert(name.as_str());
                }
            }
            if !changed_defs.is_empty()
                || !changed_tys.is_empty()
                || !changed_id_free_fns.is_empty()
                || mode_diff.any()
            {
                let mut affected_by_universe: HashMap<InternsKey, HashSet<TypeId>> = HashMap::new();
                for (name, res) in funcs {
                    if dirty.contains(name) {
                        continue;
                    }
                    if changed_id_free_fns.contains(name.as_str()) {
                        dirty.insert(name.clone());
                        continue;
                    }
                    let Ok(func) = res else {
                        continue;
                    };
                    let Some(item) = table.get(name) else {
                        dirty.insert(name.clone());
                        continue;
                    };
                    let Some(interns) = item.jir.interns() else {
                        dirty.insert(name.clone());
                        continue;
                    };
                    let uk = InternsKey::of(interns);
                    let affected_tys = affected_by_universe.entry(uk).or_insert_with(|| {
                        if changed_defs.is_empty() && changed_tys.is_empty() && !mode_diff.any() {
                            HashSet::new()
                        } else {
                            affected_types_in_table(
                                &interns.types,
                                &changed_defs,
                                &changed_tys,
                                mode_diff,
                            )
                        }
                    });
                    if func_affected_by_heap_diff(
                        func,
                        item,
                        interns,
                        affected_tys,
                        &changed_id_free_fns,
                        mode_diff,
                    ) {
                        dirty.insert(name.clone());
                    }
                }
            }
        }
        self.byte_views = byte_views;
        self.heap = heap.clone();
    }
}

/// Which incrementally-diffable [`HeapPlan`] mode flags changed between analysis snapshots.
#[derive(Clone, Copy, Default)]
struct HeapModeDiff {
    native_str_changed: bool,
    native_vec_changed: bool,
    typed_heap_or_raw_changed: bool,
}

impl HeapModeDiff {
    const fn any(self) -> bool {
        self.native_str_changed || self.native_vec_changed || self.typed_heap_or_raw_changed
    }
}

fn for_each_child_type(desc: &TypeDescriptor, mut f: impl FnMut(TypeId)) {
    if desc.js.peeled != desc.id {
        f(desc.js.peeled);
    }
    if let Some(transparent) = desc.js.transparent {
        f(transparent.ty);
    }
    match &desc.kind {
        TypeKind::Tuple(elements) => {
            for &elem in elements {
                f(elem);
            }
        }
        TypeKind::Array { element, .. } | TypeKind::Slice(element) | TypeKind::Pattern(element) => {
            f(*element)
        }
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => f(*pointee),
        TypeKind::Adt { args, kind, .. } => {
            for &arg in args {
                f(arg);
            }
            match kind {
                crate::jir::types::AdtKind::Struct { fields, .. }
                | crate::jir::types::AdtKind::Union { fields, .. } => {
                    for field in fields {
                        f(field.ty);
                    }
                }
                crate::jir::types::AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        for field in &variant.fields {
                            f(field.ty);
                        }
                    }
                }
                crate::jir::types::AdtKind::Opaque => {}
            }
        }
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            for &upvar in upvars {
                f(upvar);
            }
        }
        TypeKind::Coroutine(coro) => {
            for &upvar in &coro.upvars {
                f(upvar);
            }
            for saved in coro.saved_locals.iter() {
                f(saved.ty);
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
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
}

fn affected_types_in_table(
    table: &TypeTable,
    changed_defs: &HashSet<DefinitionId>,
    changed_tys: &HashSet<TypeId>,
    mode_diff: HeapModeDiff,
) -> HashSet<TypeId> {
    let mut affected = HashSet::new();
    let mut queue: Vec<TypeId> = Vec::new();
    for desc in table.iter() {
        let direct = changed_tys.contains(&desc.id)
            || changed_tys.contains(&desc.js.peeled)
            || matches!(&desc.kind, TypeKind::Adt { def, .. } if changed_defs.contains(def))
            || (mode_diff.native_str_changed
                && desc.candidate() == RepresentationCandidate::String)
            || ((mode_diff.native_vec_changed || mode_diff.typed_heap_or_raw_changed)
                && crate::analysis::heap::is_direct_global_vec_ty(table, desc.id))
            || (mode_diff.typed_heap_or_raw_changed
                && desc.candidate() == RepresentationCandidate::Box);
        if direct && affected.insert(desc.id) {
            queue.push(desc.id);
        }
    }
    if queue.is_empty() {
        return affected;
    }
    let mut parents: HashMap<TypeId, Vec<TypeId>> = HashMap::new();
    for desc in table.iter() {
        for_each_child_type(desc, |child| {
            parents.entry(child).or_default().push(desc.id);
        });
    }
    while let Some(ty) = queue.pop() {
        if let Some(enclosing) = parents.get(&ty) {
            for &parent in enclosing {
                if affected.insert(parent) {
                    queue.push(parent);
                }
            }
        }
    }
    affected
}

fn func_affected_by_heap_diff(
    func: &Func,
    item: &LinkItem,
    interns: &Interns,
    affected_tys: &HashSet<TypeId>,
    changed_id_free_fns: &HashSet<&str>,
    mode_diff: HeapModeDiff,
) -> bool {
    if mode_diff.any() {
        match item.jir.semantic() {
            Some(
                BodySemantic::JsExportOut
                | BodySemantic::JsMarshalToJs
                | BodySemantic::JsMarshalFromJs
                | BodySemantic::JsCodecToJs
                | BodySemantic::JsCodecFromJs,
            ) => return true,
            Some(BodySemantic::DropGlue { .. }) if mode_diff.typed_heap_or_raw_changed => {
                return true;
            }
            _ => {}
        }
        if mode_diff.native_str_changed
            && func
                .values
                .iter()
                .any(|v| matches!(v.carrier, Carrier::HostString))
        {
            return true;
        }
    }
    if !affected_tys.is_empty()
        && (affected_tys.contains(&func.sig.result)
            || func
                .sig
                .arguments
                .iter()
                .any(|ty| affected_tys.contains(ty))
            || func.values.iter().any(|v| affected_tys.contains(&v.ty))
            || func.cells.iter().any(|c| affected_tys.contains(&c.ty)))
    {
        return true;
    }
    if affected_tys.is_empty() && changed_id_free_fns.is_empty() && !mode_diff.any() {
        return false;
    }
    for block in &func.blocks {
        if let RTerm::Switch { scrut_ty, .. } = &block.term {
            if affected_tys.contains(scrut_ty) {
                return true;
            }
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => {
                    if affected_tys.contains(ty)
                        || (mode_diff.typed_heap_or_raw_changed
                            && matches!(
                                interns
                                    .types
                                    .get(interns.types.peeled(*ty))
                                    .map(|d| &d.kind),
                                Some(TypeKind::RawPointer { .. })
                            ))
                    {
                        return true;
                    }
                }
                OpKind::Binary { op, ty, .. } => {
                    if affected_tys.contains(ty)
                        || (mode_diff.typed_heap_or_raw_changed && *op == BinaryOp::Offset)
                    {
                        return true;
                    }
                }
                OpKind::Unary { ty, .. } => {
                    if affected_tys.contains(ty) {
                        return true;
                    }
                }
                OpKind::Cast { kind, from, to, .. } => {
                    if affected_tys.contains(from)
                        || affected_tys.contains(to)
                        || (mode_diff.typed_heap_or_raw_changed
                            && matches!(
                                kind,
                                CastKind::PtrToPtr
                                    | CastKind::PointerCoercion
                                    | CastKind::Transmute
                            ))
                    {
                        return true;
                    }
                }
                OpKind::Intrinsic { types, .. } => {
                    if mode_diff.typed_heap_or_raw_changed
                        || types.iter().any(|ty| affected_tys.contains(ty))
                    {
                        return true;
                    }
                }
                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                    if mode_diff.typed_heap_or_raw_changed
                        || path.iter().any(
                            |p| matches!(p, Proj::Field { ty, .. } if affected_tys.contains(ty)),
                        )
                    {
                        return true;
                    }
                }
                OpKind::Drop { path, glue, .. } => {
                    if mode_diff.typed_heap_or_raw_changed
                        || ((mode_diff.native_vec_changed || mode_diff.native_str_changed)
                            && matches!(glue, DropGlue::Dynamic))
                        || path.iter().any(
                            |p| matches!(p, Proj::Field { ty, .. } if affected_tys.contains(ty)),
                        )
                    {
                        return true;
                    }
                }
                OpKind::Deref(_) | OpKind::StoreThrough { .. } | OpKind::SliceView { .. } => {
                    if mode_diff.typed_heap_or_raw_changed {
                        return true;
                    }
                }
                OpKind::SetField { v, .. } if mode_diff.typed_heap_or_raw_changed => {
                    if func
                        .values
                        .get(*v)
                        .is_some_and(|val| interns.types.is_indirect(val.ty))
                    {
                        return true;
                    }
                }
                OpKind::Host { .. }
                    if mode_diff.native_vec_changed || mode_diff.typed_heap_or_raw_changed =>
                {
                    return true;
                }
                OpKind::CellStore { cell, .. } if mode_diff.typed_heap_or_raw_changed => {
                    if let Some(cell_def) = func.cells.get(*cell) {
                        if cell_def.boxed && interns.types.is_indirect(cell_def.ty) {
                            return true;
                        }
                    }
                }
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if let RCallee::Direct { link_name, .. } = callee {
                        if !changed_id_free_fns.is_empty()
                            && interns
                                .str(*link_name)
                                .is_some_and(|callee| changed_id_free_fns.contains(callee))
                        {
                            return true;
                        }
                    }
                    if mode_diff.any() {
                        if (mode_diff.native_vec_changed || mode_diff.typed_heap_or_raw_changed)
                            && semantic.is_host()
                        {
                            return true;
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if mode_diff.native_str_changed
                                && (std_op.is_native_string()
                                    || matches!(
                                        std_op,
                                        StandardOperation::StringAsStr
                                            | StandardOperation::StrToLowercase
                                            | StandardOperation::StrToUppercase
                                    )
                                    || crate::lower::semantic_ops::fmt_kernel::is_format_machinery(
                                        *std_op,
                                    ))
                            {
                                return true;
                            }
                            if mode_diff.native_vec_changed
                                && (std_op.is_native_vec()
                                    || std_op.is_native_string()
                                    || matches!(
                                        std_op,
                                        StandardOperation::VecAsSlice
                                            | StandardOperation::VecAsMutSlice
                                            | StandardOperation::VecResize
                                    ))
                            {
                                return true;
                            }
                            if mode_diff.typed_heap_or_raw_changed
                                && (std_op.is_typed_heap()
                                    || std_op.is_native_vec()
                                    || std_op.is_native_string()
                                    || std_op.is_str())
                            {
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Phase O: the interprocedural group over the whole `funcs` map.
///
/// Summaries first ([`crate::analysis::effects`]), then the inliner and the devirtualizer, then
/// `summary_check::enforce` demotes what the rewrites staled, then one dce run per func with the
/// pure-call oracle the surviving summaries answer. Every rewrite is verified and witness-checked;
/// a failure reverts that item's rewrite and the link goes on. `RCGJS_JIR_PASSES` selects the
/// group's members exactly as it does the per-item passes.
pub(super) fn o_group(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
    undo: Option<&mut TableUndoLog>,
) -> (OGroup, Option<OGroupCache>) {
    let mut cache = None;
    let group = o_group_with_cache(table, funcs, ctx, live, false, &mut cache, undo);
    (group, cache)
}

/// Pass toggles and immutable configuration shared across one Phase O execution.
struct OGroupCx<'a> {
    ctx: &'a Ctx<'a>,
    live: &'a BTreeSet<JsName>,
    allow_std_post_repr: bool,
    run_inline: bool,
    run_devirt: bool,
    run_dce: bool,
}

/// Cardinality of distinct live non-self referrers to one target item.
#[derive(Clone, Debug, Eq, PartialEq)]
enum ReferrerCount {
    /// Exactly one distinct live caller/item references the target.
    Single(JsName),
    /// Two or more distinct live items reference the target.
    Multiple,
}

impl ReferrerCount {
    fn record(map: &mut BTreeMap<JsName, Self>, target: JsName, referrer: &JsName) {
        map.entry(target)
            .and_modify(|entry| *entry = Self::Multiple)
            .or_insert_with(|| Self::Single(referrer.clone()));
    }

    fn sole_caller(&self) -> Option<&JsName> {
        match self {
            Self::Single(caller) => Some(caller),
            Self::Multiple => None,
        }
    }
}

/// Snapshot of round-0 inlining inputs used to restrict round-1 evaluation strictly to callers
/// whose body, callees, recursion status, or sole-referrer status changed.
struct InlineRoundSnapshot {
    referrers: BTreeMap<JsName, ReferrerCount>,
    recursive: BTreeSet<JsName>,
    recheck_callers: BTreeSet<JsName>,
    post_dirty: BTreeSet<JsName>,
    hit_program_budget: bool,
}

fn recursive_nodes(graph: &Callgraph) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    for scc in &graph.sccs {
        if scc.len() > 1 {
            out.extend(scc.iter().cloned());
        }
    }
    for (caller, callees) in &graph.callees {
        if callees.contains(caller) {
            out.insert(caller.clone());
        }
    }
    out
}

fn compute_round_eligible(
    prev: &InlineRoundSnapshot,
    referrers: &BTreeMap<JsName, ReferrerCount>,
    cur_recursive: &BTreeSet<JsName>,
    graph: &Callgraph,
) -> BTreeSet<JsName> {
    // Round 0 already visited the call graph bottom-up (callees before callers), so callers of
    // functions modified only during Round-0 inlining already observed the updated callee bodies.
    // Round 1 therefore only needs to revisit:
    // 1. callers that inlined a non-leaf callee or shrank (`prev.recheck_callers`),
    // 2. items modified by post-inline invoke pruning / devirt / projection (`prev.post_dirty`)
    //    and their direct callers,
    // 3. items whose recursion status changed and their direct callers, and
    // 4. callers whose callees gained or lost sole-referrer status.
    let mut eligible = prev.recheck_callers.clone();
    eligible.extend(prev.post_dirty.iter().cloned());
    let mut changed_callees = prev.post_dirty.clone();
    for name in prev.recursive.symmetric_difference(cur_recursive) {
        eligible.insert(name.clone());
        changed_callees.insert(name.clone());
    }
    for (caller, callees) in &graph.callees {
        if callees.iter().any(|c| changed_callees.contains(c)) {
            eligible.insert(caller.clone());
        }
    }
    for (callee, cur) in referrers {
        if let Some(caller) = cur.sole_caller() {
            if prev.referrers.get(callee) != Some(cur) {
                eligible.insert(caller.clone());
            }
        }
    }
    for (callee, old) in &prev.referrers {
        if let Some(caller) = old.sole_caller() {
            if referrers.get(callee) != Some(old) {
                eligible.insert(caller.clone());
            }
        }
    }
    eligible
}

/// Owned cross-object origin/summary payload edits produced for one caller by an inlining round.
enum MetadataPayload {
    Origins(OriginTable),
    Summary(ItemSummary),
    Both {
        origins: OriginTable,
        summary: ItemSummary,
    },
}

/// Owned cross-object origin/summary metadata edit for one caller item.
struct MetadataUpdate {
    name: JsName,
    payload: MetadataPayload,
}

/// Which items require re-measurement before the next inlining round.
enum DirtySet {
    /// Every item must be measured (initial state or after a global analysis change).
    All,
    /// Only the listed items have stale measurements.
    Items(BTreeSet<JsName>),
}

impl DirtySet {
    fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    fn mark_all(&mut self) {
        *self = Self::All;
    }

    fn clear(&mut self) {
        *self = Self::Items(BTreeSet::new());
    }

    fn contains(&self, name: &JsName) -> bool {
        match self {
            Self::All => true,
            Self::Items(items) => items.contains(name),
        }
    }

    fn extend(&mut self, names: impl IntoIterator<Item = JsName>) {
        if let Self::Items(items) = self {
            items.extend(names);
        }
    }

    fn as_items_mut(&mut self) -> Option<&mut BTreeSet<JsName>> {
        match self {
            Self::All => None,
            Self::Items(items) => Some(items),
        }
    }
}

/// Cached per-item measurements and rename map carried across O-group inlining rounds.
struct InlineRoundState {
    inline_renames: BTreeMap<String, String>,
    cached_sizes: BTreeMap<JsName, u64>,
    cached_refs: BTreeMap<JsName, BTreeSet<JsName>>,
    dirty_items: DirtySet,
}

impl InlineRoundState {
    fn new(
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        opts: &crate::opts::Opts,
    ) -> Self {
        let inline_renames =
            if cost_mode() == AnalyticalCostMode::Analytical && !opts.link.minify.renames_items() {
                BTreeMap::new()
            } else {
                // Use the same reserved/public-name policy as final emission. One deterministic name map
                // is shared by every probe in this group, so symbol length cannot masquerade as a body win.
                let items: Vec<_> = live.iter().filter_map(|name| table.get(name)).collect();
                let (program, _) = write_program("", &items);
                crate::minify::item_renames(&program, &items)
            };
        Self {
            inline_renames,
            cached_sizes: BTreeMap::new(),
            cached_refs: BTreeMap::new(),
            dirty_items: DirtySet::All,
        }
    }

    fn mark_dirty(&mut self, names: impl IntoIterator<Item = JsName>) {
        self.dirty_items.extend(names);
    }

    /// Re-measures dirty (or all initial) functions, updating `cached_sizes`/`cached_refs`, and
    /// returns the total measured program byte budget denominator.
    fn measure_dirty(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        ctx: &Ctx<'_>,
    ) -> u64 {
        let mut work: Vec<(&JsName, &VerifiedFunc<PreAbi>)> = Vec::new();
        for (name, func) in funcs {
            if !self.dirty_items.contains(name) {
                continue;
            }
            match func {
                Ok(func) => work.push((name, func)),
                Err(_) => {
                    self.cached_sizes.remove(name);
                    self.cached_refs.remove(name);
                }
            }
        }
        // Measure largest functions first so dynamic work-stealing avoids tail-straggler stalls
        // when a large function sits late in alphabetical `BTreeMap` order.
        work.sort_by_key(|(_, func)| std::cmp::Reverse(func.blocks.len()));
        let inline_renames = &self.inline_renames;
        let use_analytical = cost_mode() == AnalyticalCostMode::Analytical;
        let measured_items = crate::par::map(&work, |&(name, func)| {
            let measured = table.get(name).and_then(|item| {
                if use_analytical {
                    let interns = item.jir.interns()?;
                    item.jir.summary()?;
                    item.jir.body_ref()?;
                    Some(estimate_inline_cost(
                        func.as_func(),
                        interns,
                        inline_renames,
                        ctx.opts,
                    ))
                } else {
                    let input = lower_input(
                        name,
                        item,
                        ctx,
                        crate::lower::LoweringPhase::InlineSizingProbe,
                    )?;
                    crate::plan::cost::measure_inline_item(&input, func, inline_renames)
                }
            });
            (name, measured)
        });
        for (name, measured) in measured_items {
            match measured {
                Some((bytes, refs)) => {
                    self.cached_sizes.insert(name.clone(), bytes);
                    self.cached_refs.insert(name.clone(), refs);
                }
                None => {
                    self.cached_sizes.remove(name);
                    self.cached_refs.remove(name);
                }
            }
        }
        let mut program: u64 = 0;
        for name in funcs.keys() {
            if let Some(&bytes) = self.cached_sizes.get(name) {
                program += bytes;
            } else {
                program += table.get(name).map_or(0, |item| item.js.len() as u64);
            }
        }
        self.dirty_items.clear();
        program
    }

    /// Recomputes live reachability and reference counts from post-O measured refs so the
    /// sole-referrer oracle does not stay anchored to stale pre-opt `item.refs`.
    fn compute_sole_referrers(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        roots: &[String],
    ) -> BTreeMap<JsName, ReferrerCount> {
        let mut effective_live = BTreeSet::new();
        let mut work: Vec<JsName> = table
            .iter()
            .filter(|(name, item)| {
                live.contains(*name)
                    && (item.linkage.is_root() || roots.iter().any(|r| r == name.as_str()))
            })
            .map(|(name, _)| name.clone())
            .collect();
        while let Some(cur) = work.pop() {
            if !live.contains(&cur) || !effective_live.insert(cur.clone()) {
                continue;
            }
            if let Some(refs) = self.cached_refs.get(&cur) {
                work.extend(refs.iter().cloned());
            } else if let Some(item) = table.get(&cur) {
                work.extend(item.refs.iter().cloned());
            }
        }
        let mut referrers: BTreeMap<JsName, ReferrerCount> = BTreeMap::new();
        for (name, item) in table {
            if !effective_live.contains(name) {
                continue;
            }
            let refs_set = self.cached_refs.get(name).unwrap_or(&item.refs);
            for target in refs_set {
                if target == name {
                    continue;
                }
                ReferrerCount::record(&mut referrers, target.clone(), name);
            }
        }
        referrers
    }

    /// Commits shared cross-object `Arc<Interns>` universes and per-caller origin/summary edits
    /// back into `table`, recording displaced values into `undo` when supplied.
    fn apply_metadata_updates(
        table: &mut BTreeMap<JsName, LinkItem>,
        shared_interns: BTreeMap<usize, Arc<Interns>>,
        updates: Vec<MetadataUpdate>,
        mut undo: Option<&mut TableUndoLog>,
    ) {
        if !shared_interns.is_empty() {
            for item in table.values_mut() {
                let Some(uk) = item.jir.interns().map(InternsKey::of) else {
                    continue;
                };
                if let Some(shared) = shared_interns.get(&uk.as_usize()) {
                    item.jir.use_shared_interns(Arc::clone(shared));
                }
            }
        }
        for update in updates {
            let item = table
                .get_mut(&update.name)
                .expect("inlined caller remains in the item table");
            let (origins, summary) = match update.payload {
                MetadataPayload::Origins(origins) => (Some(origins), None),
                MetadataPayload::Summary(summary) => (None, Some(summary)),
                MetadataPayload::Both { origins, summary } => (Some(origins), Some(summary)),
            };
            if let Some(origins) = origins {
                let can_redecode = item.jir.can_redecode_origins_from_object();
                if let Some(prev) = item.jir.replace_origins(origins) {
                    if let Some(log) = undo.as_deref_mut() {
                        log.record_origins(&update.name, prev, can_redecode);
                    }
                }
            }
            if let Some(summary) = summary {
                if let Some(prev) = item.jir.replace_summary(summary) {
                    if let Some(log) = undo.as_deref_mut() {
                        log.record_summary(&update.name, prev);
                    }
                }
            }
        }
    }

    /// Runs one inlining round, updating `group.inline` and `table` metadata, and returning the
    /// number of inlined sites, the set of modified callers needing re-measurement, and a snapshot
    /// for incremental follow-up rounds.
    fn run_inline_round(
        &mut self,
        targets: InlineRoundTargets<'_>,
        ocx: &OGroupCx<'_>,
        graph: &Callgraph,
        prev_round: Option<&InlineRoundSnapshot>,
    ) -> (u32, BTreeSet<JsName>, InlineRoundSnapshot) {
        let InlineRoundTargets {
            table,
            funcs,
            group,
            undo,
        } = targets;
        let program = crate::profile::time("o.inline_measure_dirty", || {
            self.measure_dirty(table, funcs, ocx.ctx)
        });
        let referrers = crate::profile::time("o.inline_sole_referrers", || {
            self.compute_sole_referrers(table, ocx.live, &ocx.ctx.opts.link.roots)
        });
        let cur_recursive = recursive_nodes(graph);
        let eligible_callers = prev_round
            .filter(|prev| !prev.hit_program_budget)
            .map(|prev| compute_round_eligible(prev, &referrers, &cur_recursive, graph));
        let (
            applied,
            dirty,
            measurements,
            recheck_callers,
            hit_program_budget,
            shared_interns,
            updates,
        ) = {
            let sole = |callee: &JsName, caller: &JsName| -> bool {
                table
                    .get(callee)
                    .is_some_and(|item| !item.linkage.is_root())
                    && !ocx
                        .ctx
                        .opts
                        .link
                        .roots
                        .iter()
                        .any(|root| root == callee.as_str())
                    && referrers.get(callee).and_then(ReferrerCount::sole_caller) == Some(caller)
            };
            let zombie_free =
                |name: &JsName| table.get(name).is_some_and(|item| item.zombies.is_empty());
            let mut metadata: BTreeMap<_, _> = table
                .iter()
                .filter_map(|(name, item)| {
                    let interns = item.jir.interns()?;
                    Some((
                        name.clone(),
                        Metadata {
                            universe: interns,
                            interns: Cow::Borrowed(interns),
                            origins: item.jir.origins().map(Cow::Borrowed),
                            header: item.jir.header(),
                            summary: item.jir.summary().map(Cow::Borrowed),
                        },
                    ))
                })
                .collect();
            let use_analytical = cost_mode() == AnalyticalCostMode::Analytical;
            let measure_imported =
                |name: &JsName, func: &VerifiedFunc<PreAbi>, metadata: &Metadata<'_>| {
                    let item = table.get(name)?;
                    if use_analytical {
                        item.jir.summary()?;
                        item.jir.body_ref()?;
                        Some(estimate_inline_cost(
                            func.as_func(),
                            &metadata.interns,
                            &self.inline_renames,
                            ocx.ctx.opts,
                        ))
                    } else {
                        let mut input = lower_input(
                            name,
                            item,
                            ocx.ctx,
                            crate::lower::LoweringPhase::InlineSizingProbe,
                        )?;
                        input.interns = &metadata.interns;
                        input.table = &metadata.interns.types;
                        input.origins = metadata.origins.as_deref();
                        if let Some(summary) = metadata.summary.as_deref() {
                            input.summary = summary;
                        }
                        crate::plan::cost::measure_inline_item_precleaned(
                            &input,
                            func,
                            &self.inline_renames,
                        )
                    }
                };
            let (round_inline, shared_interns) = crate::profile::time("o.inline_run", || {
                crate::opt::inline::run_with_shared_interns_filtered(
                    funcs,
                    &mut metadata,
                    InlineConfig {
                        graph,
                        items: ocx.ctx.items,
                        measure: &measure_imported,
                        sole_referrer: &sole,
                        zombie_free: &zombie_free,
                        program_bytes: program,
                        sizes: &self.cached_sizes,
                        allow_std_post_repr: ocx.allow_std_post_repr,
                        profile: ocx.ctx.opts.link.profile,
                        call_retargets: None,
                        fat_str: ocx.ctx.fat_str,
                    },
                    eligible_callers,
                )
            });
            let applied = round_inline.applied;
            let hit_program_budget = round_inline.hit_program_budget;
            let recheck_callers = round_inline.recheck_next_round;
            let dirty: BTreeSet<JsName> = round_inline
                .items
                .iter()
                .filter(|name| !round_inline.measurements.contains_key(*name))
                .cloned()
                .collect();
            let measurements = round_inline.measurements;
            group.inline.applied += round_inline.applied;
            group.inline.cross_object_applied += round_inline.cross_object_applied;
            group.inline.declined_budget += round_inline.declined_budget;
            for (reason, count) in round_inline.declined {
                *group.inline.declined.entry(reason).or_default() += count;
            }
            group.inline.bytes_before += round_inline.bytes_before;
            group.inline.bytes_after += round_inline.bytes_after;
            group.inline.witnesses_recorded += round_inline.witnesses_recorded;
            group.inline.witnesses_failed += round_inline.witnesses_failed;
            group.inline.items.extend(round_inline.items);
            let updates = extract_metadata_updates(metadata);
            (
                applied,
                dirty,
                measurements,
                recheck_callers,
                hit_program_budget,
                shared_interns,
                updates,
            )
        };
        for (name, (bytes, refs)) in measurements {
            self.cached_sizes.insert(name.clone(), bytes);
            self.cached_refs.insert(name, refs);
        }
        crate::profile::time("o.inline_apply_meta", || {
            Self::apply_metadata_updates(table, shared_interns, updates, undo);
        });
        let snapshot = InlineRoundSnapshot {
            referrers,
            recursive: cur_recursive,
            recheck_callers,
            post_dirty: BTreeSet::new(),
            hit_program_budget,
        };
        (applied, dirty, snapshot)
    }
}

/// Mutable tables and accounting targets passed into [`InlineRoundState::run_inline_round`].
struct InlineRoundTargets<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    funcs: &'a mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    group: &'a mut OGroup,
    undo: Option<&'a mut TableUndoLog>,
}

fn extract_metadata_updates(metadata: BTreeMap<JsName, Metadata<'_>>) -> Vec<MetadataUpdate> {
    metadata
        .into_iter()
        .filter_map(|(name, metadata)| {
            let origins = match metadata.origins {
                Some(Cow::Owned(origins)) => Some(origins),
                _ => None,
            };
            let summary = match metadata.summary {
                Some(Cow::Owned(summary)) => Some(summary),
                _ => None,
            };
            let payload = match (origins, summary) {
                (Some(origins), Some(summary)) => MetadataPayload::Both { origins, summary },
                (Some(origins), None) => MetadataPayload::Origins(origins),
                (None, Some(summary)) => MetadataPayload::Summary(summary),
                (None, None) => return None,
            };
            Some(MetadataUpdate { name, payload })
        })
        .collect()
}

fn invoke_counts(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> BTreeMap<JsName, usize> {
    funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?;
            let count = func
                .blocks
                .iter()
                .filter(|b| matches!(b.term, RTerm::Invoke { .. }))
                .count();
            (count > 0).then(|| (name.clone(), count))
        })
        .collect()
}

fn diff_pruned_invokes(
    before: &BTreeMap<JsName, usize>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    dirty: &mut BTreeSet<JsName>,
) {
    for (name, &prev) in before {
        let now = funcs
            .get(name)
            .and_then(|res| res.as_ref().ok())
            .map_or(0, |f| {
                f.blocks
                    .iter()
                    .filter(|b| matches!(b.term, RTerm::Invoke { .. }))
                    .count()
            });
        if now != prev {
            dirty.insert(name.clone());
        }
    }
}

fn func_has_bounds_check(func: &Func) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                }
            )
        })
    })
}

/// Counters recorded on an accepted pre-`prune_invoke` range elision rewrite.
struct RangeElisionStats {
    asserts_removed: u32,
    comparisons_folded: u32,
}

/// Per-function outcome of a verified, witness-checked parallel JIR pass.
enum PassOutcome<Extra = ()> {
    /// Pass made no IR changes.
    Unchanged,
    /// Pass modified IR, but post-pass verification failed and the rewrite was rolled back.
    VerifyFailed { witnesses_recorded: u32 },
    /// Pass modified IR, but witness checking failed and the rewrite was rolled back.
    WitnessFailed { witnesses_recorded: u32 },
    /// Pass succeeded, verified, and passed witness checks.
    Rewritten {
        name: JsName,
        func: Box<VerifiedFunc<PreAbi>>,
        witnesses_recorded: u32,
        extra: Extra,
    },
}

/// Runs `opt/range` (with optional interprocedural `effects`), transactional witness verification,
/// and cleanup `dce` on functions containing `BoundsCheck` asserts right before `prune_invoke`, so
/// proven-safe bounds checks do not force `DirectThrow(UnwindingAssert)` and keep `RTerm::Invoke`.
fn run_pre_prune_range(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    effects: Option<&Summaries>,
    subset: Option<&BTreeSet<JsName>>,
    group: &mut OGroup,
    cache: &mut OGroupCache,
) -> BTreeSet<JsName> {
    let no_constant_params = !OPass::Constprop.enabled();
    let check_witnesses = crate::opt::witness::enabled();
    let fault = check_witnesses
        .then(crate::opt::witness::env_witness_fault)
        .flatten();
    let outcomes = {
        let work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                if subset.is_some_and(|only| !only.contains(name)) {
                    return None;
                }
                let interns = interns_map.get(name).copied()?;
                let func = res.as_ref().ok()?.as_func();
                func_has_bounds_check(func).then_some((name, func, interns))
            })
            .collect();
        if work.is_empty() {
            return BTreeSet::new();
        }
        crate::par::map(&work, |&(name, func, interns)| {
            let mut rewritten = func.clone();
            let mut range_witnesses = Vec::new();
            let range_stats = crate::opt::range::run_with_interns_facts_and_effects(
                &mut rewritten,
                &interns.types,
                interns,
                None,
                effects,
                &mut range_witnesses,
            );
            if !range_stats.changed() {
                return PassOutcome::Unchanged;
            }
            let mut witnesses_recorded = range_witnesses.len() as u32;
            let carriers = crate::opt::observed_carriers(&rewritten);
            let Ok(verified) = rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
            else {
                return PassOutcome::VerifyFailed { witnesses_recorded };
            };
            // Check `BoundsRemoved` witnesses before cleanup DCE renumbers blocks or values.
            if check_witnesses && !range_witnesses.is_empty() {
                if let Some(target) = fault {
                    crate::opt::pipeline::corrupt_witnesses(&mut range_witnesses, target);
                }
                if let Err(err) = crate::opt::witness::check_all_with_effects(
                    &range_witnesses,
                    &verified,
                    &interns.types,
                    Some(interns),
                    None,
                    effects,
                ) {
                    if crate::opt::witness::strict_zero_failures() {
                        eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                    }
                    return PassOutcome::WitnessFailed { witnesses_recorded };
                }
            }
            let dce_options = crate::opt::dce::Options {
                no_constant_params,
                no_deletions: false,
                pure_call: None,
            };
            let mut cleanup_witnesses = Vec::new();
            let verified = match verified.try_pass(
                &interns.types,
                crate::opt::observed_carriers,
                |raw| {
                    if crate::opt::dce::run_with_interns(
                        raw,
                        &interns.types,
                        interns,
                        &dce_options,
                        &mut cleanup_witnesses,
                    ) {
                        PassResult::Changed(true)
                    } else {
                        PassResult::Unchanged(false)
                    }
                },
                |_| (),
            ) {
                Ok((verified, dce_changed)) => {
                    if dce_changed {
                        witnesses_recorded += cleanup_witnesses.len() as u32;
                        if check_witnesses && !cleanup_witnesses.is_empty() {
                            if let Some(target) = fault {
                                crate::opt::pipeline::corrupt_witnesses(
                                    &mut cleanup_witnesses,
                                    target,
                                );
                            }
                            if let Err(err) = crate::opt::witness::check_all(
                                &cleanup_witnesses,
                                &verified,
                                &interns.types,
                            ) {
                                if crate::opt::witness::strict_zero_failures() {
                                    eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                                }
                                return PassOutcome::WitnessFailed { witnesses_recorded };
                            }
                        }
                    }
                    verified
                }
                Err(()) => {
                    witnesses_recorded += cleanup_witnesses.len() as u32;
                    return PassOutcome::VerifyFailed { witnesses_recorded };
                }
            };
            PassOutcome::Rewritten {
                name: name.clone(),
                func: Box::new(verified),
                witnesses_recorded,
                extra: RangeElisionStats {
                    asserts_removed: range_stats.asserts_removed,
                    comparisons_folded: range_stats.comparisons_folded,
                },
            }
        })
    };
    let mut modified = BTreeSet::new();
    for outcome in outcomes {
        match outcome {
            PassOutcome::Unchanged => {}
            PassOutcome::VerifyFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
            }
            PassOutcome::WitnessFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
                group.witnesses_failed += 1;
            }
            PassOutcome::Rewritten {
                name,
                func,
                witnesses_recorded,
                extra,
            } => {
                group.witnesses_recorded += witnesses_recorded;
                cache.range_asserts += u64::from(extra.asserts_removed);
                cache.range_comparisons += u64::from(extra.comparisons_folded);
                modified.insert(name.clone());
                group.dce_items.insert(name.clone());
                funcs.insert(name, Ok(*func));
            }
        }
    }
    modified
}

/// Runs post-inline range elision, invoke pruning, devirtualization, and projection cleanup for one
/// O-group round, refreshing `graph` when edges change.
fn run_post_inline_passes(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ocx: &OGroupCx<'_>,
    inlined_callers: &BTreeSet<JsName>,
    graph: &mut Callgraph,
    group: &mut OGroup,
    cache: &mut OGroupCache,
) -> (bool, u32, BTreeSet<JsName>) {
    let mut dirty = BTreeSet::new();
    let has_inlined = !inlined_callers.is_empty();
    if ocx.run_dce
        && has_inlined
        && ocx.ctx.opts.is_optimized()
        && OPass::Range.enabled()
        && funcs
            .values()
            .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
    {
        let interns_map = collect_interns_map(table);
        let range_dirty = crate::profile::time("o.post_inline_range", || {
            run_pre_prune_range(
                funcs,
                &interns_map,
                None,
                Some(inlined_callers),
                group,
                cache,
            )
        });
        dirty.extend(range_dirty);
    }
    let invokes_before = if ocx.run_dce && has_inlined {
        invoke_counts(funcs)
    } else {
        BTreeMap::new()
    };
    let pruned_post_inline = if ocx.run_dce && has_inlined {
        let pruned = crate::profile::time("o.post_prune_invoke", || {
            crate::opt::prune_invoke::run_checked(table, funcs, ocx.live, &ocx.ctx.opts.link.roots)
        });
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if pruned.modified > 0 {
            diff_pruned_invokes(&invokes_before, funcs, &mut dirty);
            true
        } else {
            false
        }
    } else {
        false
    };
    if pruned_post_inline {
        let interns_map = collect_interns_map(table);
        *graph = callgraph::build(funcs, &interns_map);
        let options = effects::options_for_program(table, funcs);
        let summaries = crate::profile::time("o.effects_post_prune", || {
            effects::compute_with_options(funcs, &interns_map, graph, options)
        });
        group.summaries_items = summaries.len() as u32;
    }
    let mut round_devirt_applied = 0u32;
    if ocx.run_devirt {
        let post_devirt = crate::profile::time("o.post_devirt", || {
            crate::opt::devirtualize::run(funcs, table, ocx.ctx.vtables, ocx.live)
        });
        round_devirt_applied = post_devirt.applied;
        dirty.extend(post_devirt.items.iter().cloned());
        group.devirt.applied += post_devirt.applied;
        group.devirt.items.extend(post_devirt.items);
    }
    let interns_map = collect_interns_map(table);
    if ocx.run_dce {
        let projection = crate::profile::time("o.post_projection", || {
            crate::opt::projection::run(funcs, &interns_map)
        });
        dirty.extend(projection.items.iter().cloned());
        group.dce_items.extend(projection.items);
    }
    if has_inlined || round_devirt_applied > 0 {
        *graph = callgraph::build(funcs, &interns_map);
    }
    (pruned_post_inline, round_devirt_applied, dirty)
}

/// Runs whole-map DCE with the summary-driven pure-call oracle (`Const`/`Read`,
/// non-unwinding, zombie-free callees with unused results are deletable).
fn run_summary_pure_call_dce(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    summaries: &Summaries,
    group: &mut OGroup,
) -> BTreeSet<JsName> {
    let no_constant_params = !OPass::Constprop.enabled();
    let check_witnesses = crate::opt::witness::enabled();
    let outcomes: Vec<PassOutcome> = {
        let work: Vec<(&JsName, &Func, &Interns)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let interns = interns_map.get(name).copied()?;
                let func = res.as_ref().ok()?.as_func();
                Some((name, func, interns))
            })
            .collect();
        crate::par::map(&work, |&(name, func, interns)| {
            let oracle = |callee: &crate::jir::repr::RCallee| match callee {
                crate::jir::repr::RCallee::Direct { link_name, .. } => {
                    // An item with recorded zombies owes its compile-time diagnostics: deleting
                    // the call would drop the item and silence them, purity notwithstanding.
                    let diagnosed = interns
                        .str(*link_name)
                        .and_then(|callee_name| table.get(callee_name))
                        .is_some_and(|item| !item.zombies.is_empty());
                    !diagnosed
                        && summaries
                            .callee(interns, *link_name)
                            .is_some_and(effects::Summary::is_deletable_when_unused)
                }
                _ => false,
            };
            let options = crate::opt::dce::Options {
                no_constant_params,
                no_deletions: false,
                pure_call: Some(&oracle),
            };
            let mut rewritten = func.clone();
            let mut witnesses = Vec::new();
            if !crate::opt::dce::run_with_interns(
                &mut rewritten,
                &interns.types,
                interns,
                &options,
                &mut witnesses,
            ) {
                return PassOutcome::Unchanged;
            }
            let witnesses_recorded = witnesses.len() as u32;
            let carriers = crate::opt::observed_carriers(&rewritten);
            let Ok(verified) = rewritten.into_verified_carriers::<PreAbi>(&interns.types, carriers)
            else {
                return PassOutcome::VerifyFailed { witnesses_recorded };
            };
            let checked = if !check_witnesses {
                true
            } else {
                match crate::opt::witness::check_all(&witnesses, &verified, &interns.types) {
                    Ok(()) => true,
                    Err(err) => {
                        if crate::opt::witness::strict_zero_failures() {
                            eprintln!("[witness] failure ({}): {err:?}", name.as_str());
                        }
                        false
                    }
                }
            };
            if !checked {
                return PassOutcome::WitnessFailed { witnesses_recorded };
            }
            PassOutcome::Rewritten {
                name: name.clone(),
                func: Box::new(verified),
                witnesses_recorded,
                extra: (),
            }
        })
    };
    let mut modified = BTreeSet::new();
    for outcome in outcomes {
        match outcome {
            PassOutcome::Unchanged => {}
            PassOutcome::VerifyFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
            }
            PassOutcome::WitnessFailed { witnesses_recorded } => {
                group.witnesses_recorded += witnesses_recorded;
                group.witnesses_failed += 1;
            }
            PassOutcome::Rewritten {
                name,
                func,
                witnesses_recorded,
                extra: (),
            } => {
                group.witnesses_recorded += witnesses_recorded;
                modified.insert(name.clone());
                group.dce_items.insert(name.clone());
                funcs.insert(name, Ok(*func));
            }
        }
    }
    modified
}

fn collect_interns_map(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<JsName, &Interns> {
    table
        .iter()
        .filter_map(|(name, item)| Some((name.clone(), item.jir.interns()?)))
        .collect()
}

#[cfg(test)]
pub(super) fn o_group_with_mode(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
    allow_std_post_repr: bool,
) -> OGroup {
    let mut cache = None;
    o_group_with_cache(
        table,
        funcs,
        ctx,
        live,
        allow_std_post_repr,
        &mut cache,
        None,
    )
}

pub(super) fn o_group_with_cache(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ctx: &Ctx<'_>,
    live: &BTreeSet<JsName>,
    allow_std_post_repr: bool,
    cache: &mut Option<OGroupCache>,
    mut undo: Option<&mut TableUndoLog>,
) -> OGroup {
    let mut group = OGroup::default();
    let ocx = OGroupCx {
        ctx,
        live,
        allow_std_post_repr,
        run_inline: OPass::Inline.enabled(),
        run_devirt: OPass::Devirt.enabled(),
        run_dce: OPass::Dce.enabled(),
    };
    if !(ocx.run_inline || ocx.run_devirt || ocx.run_dce) {
        return group;
    }
    let mut pre_dirty = BTreeSet::new();
    if ocx.run_dce {
        let track = cache.is_some();
        let invokes_before = if track {
            invoke_counts(funcs)
        } else {
            BTreeMap::new()
        };
        let pruned = crate::profile::time("o.prune_invoke_pre", || {
            crate::opt::prune_invoke::run_checked(table, funcs, live, &ctx.opts.link.roots)
        });
        group.witnesses_recorded += pruned.witnesses_recorded;
        group.witnesses_failed += pruned.witnesses_failed;
        if track && pruned.modified > 0 {
            diff_pruned_invokes(&invokes_before, funcs, &mut pre_dirty);
        }
    }
    if allow_std_post_repr && ocx.run_devirt && ctx.opts.is_optimized() {
        let pre_devirt = crate::profile::time("o.pre_devirt", || {
            crate::opt::devirtualize::run(funcs, table, ctx.vtables, live)
        });
        pre_dirty.extend(pre_devirt.items.iter().cloned());
        group.devirt.applied += pre_devirt.applied;
        group.devirt.items.extend(pre_devirt.items);
    }
    let mut graph = {
        let interns_map = collect_interns_map(table);
        let graph =
            crate::profile::time("o.callgraph_pre", || callgraph::build(funcs, &interns_map));
        let options = effects::options_for_program(table, funcs);
        let summaries = crate::profile::time("o.effects_pre", || {
            effects::compute_with_options(funcs, &interns_map, &graph, options)
        });
        group.summaries_items = summaries.len() as u32;
        graph
    };

    let speed_post_repr = allow_std_post_repr && ctx.opts.is_optimized();
    let mut active_cache = match cache.take() {
        Some(mut existing) => {
            existing.sync_analyses(ctx.byte_views, ctx.heap, table, funcs);
            existing.mark_dirty(pre_dirty);
            existing
        }
        None => OGroupCache {
            round_state: crate::profile::time("o.inline_state_new", || {
                InlineRoundState::new(table, live, ctx.opts)
            }),
            byte_views: ctx.byte_views,
            heap: ctx.heap.clone(),
            summaries: Summaries::default(),
            range_asserts: 0,
            range_comparisons: 0,
        },
    };
    let max_rounds = if speed_post_repr && ocx.run_inline {
        2
    } else {
        1
    };
    let mut prev_round: Option<InlineRoundSnapshot> = None;
    for round in 0..max_rounds {
        let (round_inline_applied, mut round_dirty, mut snapshot) = if ocx.run_inline {
            let (a, d, s) = active_cache.round_state.run_inline_round(
                InlineRoundTargets {
                    table,
                    funcs,
                    group: &mut group,
                    undo: undo.as_deref_mut(),
                },
                &ocx,
                &graph,
                prev_round.as_ref(),
            );
            (a, d, Some(s))
        } else {
            (0, BTreeSet::new(), None)
        };
        let (pruned_post_inline, round_devirt_applied, post_dirty) = run_post_inline_passes(
            table,
            funcs,
            &ocx,
            &round_dirty,
            &mut graph,
            &mut group,
            &mut active_cache,
        );
        if let Some(snap) = snapshot.as_mut() {
            snap.post_dirty = post_dirty.clone();
        }
        round_dirty.extend(post_dirty);
        active_cache.round_state.mark_dirty(round_dirty);
        prev_round = snapshot;
        if round + 1 < max_rounds
            && (round_inline_applied > 0 || round_devirt_applied > 0 || pruned_post_inline)
        {
            continue;
        }
        break;
    }

    let interns_map = collect_interns_map(table);
    // Recompute summaries directly after inline/devirt rewrites.
    let graph = crate::profile::time("o.callgraph_post", || callgraph::build(funcs, &interns_map));
    let options = effects::options_for_program(table, funcs);
    let summaries = crate::profile::time("o.effects_post", || {
        effects::compute_with_options(funcs, &interns_map, &graph, options)
    });
    group.summaries_validated = summaries.len() as u32;
    group.summaries_top = summaries.iter().filter(|(_, s)| s.is_top()).count() as u32;

    if ocx.run_dce {
        let dce_dirty = crate::profile::time("o.summary_dce", || {
            run_summary_pure_call_dce(table, funcs, &interns_map, &summaries, &mut group)
        });
        active_cache.mark_dirty(dce_dirty);
        if ctx.opts.is_optimized()
            && OPass::Range.enabled()
            && funcs
                .values()
                .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
        {
            let range_dirty = crate::profile::time("o.pre_prune_range", || {
                run_pre_prune_range(
                    funcs,
                    &interns_map,
                    Some(&summaries),
                    None,
                    &mut group,
                    &mut active_cache,
                )
            });
            active_cache.mark_dirty(range_dirty);
        }
        if funcs
            .values()
            .any(|res| res.as_ref().is_ok_and(|f| f.has_invoke()))
        {
            let invokes_before = invoke_counts(funcs);
            let pruned = crate::profile::time("o.prune_invoke_post", || {
                crate::opt::prune_invoke::run_checked(table, funcs, live, &ctx.opts.link.roots)
            });
            group.witnesses_recorded += pruned.witnesses_recorded;
            group.witnesses_failed += pruned.witnesses_failed;
            if pruned.modified > 0 {
                let mut post_dirty = BTreeSet::new();
                diff_pruned_invokes(&invokes_before, funcs, &mut post_dirty);
                active_cache.mark_dirty(post_dirty);
            }
        }
    }
    active_cache.summaries = summaries;
    *cache = Some(active_cache);
    // The `RCGJS_REPR_DEBUG_FUNC` precedent, for the group's rewrites.
    if let Ok(filter) = std::env::var("RCGJS_O_DEBUG_FUNC") {
        for (name, func) in funcs.iter() {
            if name.as_str().contains(&filter) {
                if let Ok(func) = func {
                    eprintln!("o-func: {} = {func:#?}", name.as_str());
                }
            }
        }
    }
    group
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::opts::{LinkOpts, MinifyMode, Opts};

    fn dummy_item(name: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: format!("function {name}() {{ return 1; }}\n"),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: format!("test::{name}"),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    #[test]
    fn inline_round_state_skips_item_renames_when_item_minification_is_disabled() {
        let item_name = JsName::new("helper$h0123456789abcdef".to_owned());
        let table = BTreeMap::from([(item_name.clone(), dummy_item(item_name.as_str()))]);
        let live = BTreeSet::from([item_name.clone()]);

        let opts_off = Opts::from_link(LinkOpts {
            minify: MinifyMode::Off,
            ..LinkOpts::default()
        });
        let opts_locals = Opts::from_link(LinkOpts {
            minify: MinifyMode::Locals,
            ..LinkOpts::default()
        });
        let opts_all = Opts::from_link(LinkOpts {
            minify: MinifyMode::All,
            ..LinkOpts::default()
        });

        let state_off = InlineRoundState::new(&table, &live, &opts_off);
        let state_locals = InlineRoundState::new(&table, &live, &opts_locals);
        let state_all = InlineRoundState::new(&table, &live, &opts_all);

        assert!(state_all.inline_renames.contains_key(item_name.as_str()));
        if cost_mode() == AnalyticalCostMode::Analytical {
            assert!(state_off.inline_renames.is_empty());
            assert!(state_locals.inline_renames.is_empty());
        } else {
            assert!(state_off.inline_renames.contains_key(item_name.as_str()));
            assert!(state_locals.inline_renames.contains_key(item_name.as_str()));
        }
    }
}
