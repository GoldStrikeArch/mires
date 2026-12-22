//! Post-representation `drop_glue` inlining and forwarding-wrapper collapse.
//!
//! Runs after `prune_drops`, before `o_group`, and again after `opt::inline` / `post_devirt` so
//! live `OpKind::Drop { glue: DropGlue::Direct(..) }` sites stop acting as opaque escape/call
//! barriers:
//!
//! 1. **Tier A (all optimized profiles, cross-crate):** Collapses pure forwarding/field-drop
//!    `drop_glue` wrappers (`drop_A(p) { drop_B(p); }` or `drop_A(p) { drop_B(&mut p.f0); ... }`,
//!    up to 8 drops) directly into caller `OpKind::Drop` ops, eliminating wrapper calls and
//!    `{$b, $o}` field-view allocations.
//! 2. **Tier B (`ReleaseSpeed`, cross-crate with transactional type/intern import):** Splices
//!    small, non-recursive `drop_glue` bodies (`<= 12` blocks, `<= 48` ops, including 2-way
//!    `Switch` enum drop glues and `RTerm::Invoke { op: Drop }` sites) whose pointer parameter
//!    `p0` is used strictly through `[Proj::Deref, ...]` views/drops, safe pre-mutation
//!    `Deref(p0)` reads, or direct calls taking reference-typed `p0` (materialized locally as a
//!    `BorrowView` right before that call) without introducing any `RawView`. Standalone
//!    container/allocator drop glues (`Box<T, Global>`, `TypedDealloc*`, `size_of_val`/
//!    `align_of_val`) are left intact for `prune_drops`, `soa_vec`, and `utf16_str`. Missing
//!    cross-crate types/strings/sigs/source-facts are imported transactionally into the caller's
//!    `Interns` with full rollback on conflict or verification failure. This exposes RAII guard
//!    destructors (`RwLockReadGuard`, `RwLockWriteGuard`, `RefMut`, `Ref`, `Rc`, `Arc`,
//!    `Option<T>`, etc.) directly to `opt::inline` and `opt::partial_escape`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_object::index_vec::Idx;
use mires_object::object::Header;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{BytesId, Interns, SigId, StrId};
use crate::jir::origin::{CallerLocation, OriginId, SourceFactId};
use crate::jir::repr::{
    BlockTarget, CarrierCommit, CarrierPolicy, Func, FuncStage, Op, OpKind, OpMut, Proj, RBlock,
    RBlockId, RCallee, RTerm, Root, ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, ConstTree, DirectItemRef, DropGlue, DropGlueLoop, GlobalReference,
    ItemId, StandardOperation, StaticStep, TypeId,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, ExportFieldDefault, ExportFieldPolicy, ExportSchema,
    FieldDescriptor, FieldIdx, FieldKey, RepresentationCandidate, SigAbi, SpecializedEnumRepr,
    TypeDescriptor, TypeKind, TypeTable, VariantDescriptor, VariantIdx,
};
use crate::opt::graft::{
    append_callee_cells, redirect_grafted_throws_to_unwind, remap_block_target, remap_invoke_op,
    remap_op_values, remap_term, Callee, CalleeInvokePolicy, CalleeMap, GraftConfig, GraftMaps,
    InnerInvokeUnwind, UnmappedCalleeId,
};
use crate::ptr_key::InternsKey;

const MAX_WRAPPER_DROPS: usize = 8;
const MAX_WRAPPER_ROUNDS: usize = 4;
const MAX_TIER_B_ROUNDS: usize = 3;
const MAX_SPLICE_BLOCKS: usize = 12;
const MAX_SPLICE_OPS: usize = 48;
const MAX_CALLER_BLOCKS: usize = 400;
const MAX_CALLER_OPS: usize = 3_000;
const MAX_SPLICES_PER_CALLER: usize = 16;
const MAX_IMPORT_TYPES: usize = 4096;

/// One inner field-drop emitted by a pure forwarding `drop_glue` wrapper.
#[derive(Clone, Debug)]
struct WrapperDropStep {
    /// Field indices after the leading `Proj::Deref` on `p0`.
    fields: Vec<u32>,
    glue: WrapperDropGlue,
}

#[derive(Clone, Debug)]
enum WrapperDropGlue {
    None,
    Direct { item: ItemId, link_name: String },
}

/// Summary of an eligible `drop_glue` callee.
#[derive(Clone, Debug)]
enum DropCalleeKind {
    /// Pure 1-block wrapper forwarding to 0..=4 inner `OpKind::Drop` ops.
    Wrapper(Vec<WrapperDropStep>),
    /// Small multi-block `drop_glue` body eligible for Tier-B splicing under `ReleaseSpeed`.
    SmallBody {
        uses_deref_p0: bool,
        pointee_ty: TypeId,
    },
}

/// Runs `drop_inline` on a whole-program `&mut BTreeMap<JsName, LinkItem>` (monolithic driver).
///
/// Returns the set of caller names modified.
pub fn run<S: FuncStage>(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    speed: bool,
) -> BTreeSet<JsName> {
    let mut part_interns: BTreeMap<JsName, Arc<Interns>> = BTreeMap::new();
    let modified = run_with_interns(table, &mut part_interns, funcs, Some(live), speed);
    if !part_interns.is_empty() {
        let universe_updates: Vec<(usize, Arc<Interns>)> = {
            let mut by_universe: BTreeMap<InternsKey<'_>, Arc<Interns>> = BTreeMap::new();
            for (name, updated) in &part_interns {
                if let Some(uk) = table
                    .get(name)
                    .and_then(|i| i.jir.interns())
                    .map(InternsKey::of)
                {
                    by_universe.insert(uk, Arc::clone(updated));
                }
            }
            table
                .values()
                .enumerate()
                .filter_map(|(idx, item)| {
                    let uk = InternsKey::of(item.jir.interns()?);
                    by_universe
                        .get(&uk)
                        .map(|updated| (idx, Arc::clone(updated)))
                })
                .collect()
        };
        // All `InternsKey<'_>` values and immutable borrows of `table` have ended here, so
        // replacing `Arc<Interns>` allocations below cannot cause pointer-key ABA reuse.
        if !universe_updates.is_empty() {
            let mut next = universe_updates.into_iter().peekable();
            for (idx, item) in table.values_mut().enumerate() {
                if let Some((_, updated)) = next.next_if(|&(target, _)| target == idx) {
                    item.jir.use_shared_interns(updated);
                }
            }
        }
    }
    modified
}

/// Runs `drop_inline` with caller `Interns` overrides stored in `part_interns` (ThinLTO Stage 2).
///
/// Returns the set of caller names modified.
pub(crate) fn run_with_interns<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    target_callers: Option<&BTreeSet<JsName>>,
    speed: bool,
) -> BTreeSet<JsName> {
    let mut all_modified = BTreeSet::new();
    for round in 0..MAX_WRAPPER_ROUNDS {
        let allow_tier_b = speed && round < MAX_TIER_B_ROUNDS;
        let round_modified =
            run_one_round(table, part_interns, funcs, target_callers, allow_tier_b);
        if round_modified.is_empty() {
            break;
        }
        all_modified.extend(round_modified);
    }
    all_modified
}

fn lookup_interns<'a>(
    name: &JsName,
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: &'a BTreeMap<JsName, Arc<Interns>>,
) -> Option<&'a Interns> {
    part_interns
        .get(name)
        .map(Arc::as_ref)
        .or_else(|| table.get(name).and_then(|i| i.jir.interns()))
}

fn headers_compatible(caller: Option<&Header>, callee: Option<&Header>) -> bool {
    match (caller, callee) {
        (Some(a), Some(b)) => {
            a.jir_schema == b.jir_schema
                && a.rustc_version_hash == b.rustc_version_hash
                && a.data_layout == b.data_layout
        }
        _ => true,
    }
}

fn run_one_round<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    target_callers: Option<&BTreeSet<JsName>>,
    allow_tier_b: bool,
) -> BTreeSet<JsName> {
    // 1. Classify all candidate `drop_glue` callees present in `funcs`.
    let mut candidates: BTreeMap<JsName, DropCalleeKind> = BTreeMap::new();
    for (name, res) in funcs.iter() {
        let Ok(vfunc) = res else {
            continue;
        };
        let Some(interns) = lookup_interns(name, table, part_interns) else {
            continue;
        };
        if let Some(kind) =
            classify_drop_callee(name, vfunc.as_func(), interns, table, allow_tier_b)
        {
            candidates.insert(name.clone(), kind);
        }
    }
    if candidates.is_empty() {
        return BTreeSet::new();
    }

    // 2. Determine callers to scan in deterministic order.
    let caller_names: Vec<JsName> = match target_callers {
        Some(targets) => targets
            .iter()
            .filter(|n| funcs.get(*n).is_some_and(Result::is_ok))
            .cloned()
            .collect(),
        None => funcs
            .iter()
            .filter(|(_, r)| r.is_ok())
            .map(|(n, _)| n.clone())
            .collect(),
    };

    let mut modified = BTreeSet::new();
    let to_update: Vec<(JsName, Arc<Interns>)> = {
        let mut pending_interns: BTreeMap<InternsKey<'_>, Interns> = BTreeMap::new();
        let mut updated_callers_by_universe: BTreeMap<InternsKey<'_>, Vec<JsName>> =
            BTreeMap::new();

        for caller_name in caller_names {
            let Some(Ok(caller_vfunc)) = funcs.get(&caller_name) else {
                continue;
            };
            let caller_func = caller_vfunc.as_func();
            let Some(base_interns) = lookup_interns(&caller_name, table, part_interns) else {
                continue;
            };
            let caller_uk = InternsKey::of(base_interns);
            let caller_interns_ref = pending_interns.get(&caller_uk).unwrap_or(base_interns);

            if !caller_references_any_candidate(caller_func, caller_interns_ref, &candidates) {
                continue;
            }

            let mut working_interns = Cow::Borrowed(caller_interns_ref);
            let mut interns_dirty = false;
            let mut rewritten = caller_func.clone();
            let mut spliced_policy = caller_vfunc.carrier_policy();

            let program = DropInlineProgram {
                table,
                part_interns,
                funcs,
                candidates: &candidates,
            };
            let mut rewrite_ctx = CallerRewriteCtx {
                caller_name: &caller_name,
                caller: &mut rewritten,
                caller_interns: &mut working_interns,
                interns_dirty: &mut interns_dirty,
                spliced_policy: &mut spliced_policy,
                caller_header: table.get(&caller_name).and_then(|i| i.jir.header()),
            };
            if rewrite_ctx.rewrite(&program).is_some() {
                if let Ok((verified, (), _)) =
                    caller_vfunc.clone().try_commit_carriers_with_interns(
                        working_interns.as_ref(),
                        CarrierCommit::new(spliced_policy),
                        |fm| {
                            *fm.raw_mut() = rewritten;
                        },
                    )
                {
                    if interns_dirty {
                        if let Cow::Owned(updated) = working_interns {
                            pending_interns.insert(caller_uk, updated);
                            updated_callers_by_universe
                                .entry(caller_uk)
                                .or_default()
                                .push(caller_name.clone());
                        }
                    }
                    funcs.insert(caller_name.clone(), Ok(verified));
                    modified.insert(caller_name);
                }
            }
        }

        // 3. Collect updated shared `Interns` universes while `table` and `part_interns` remain
        //    immutably borrowed, dropping all `InternsKey<'_>` values before mutating `part_interns`.
        let mut to_update: Vec<(JsName, Arc<Interns>)> = Vec::new();
        if !updated_callers_by_universe.is_empty() {
            let shared: BTreeMap<InternsKey<'_>, Arc<Interns>> = updated_callers_by_universe
                .keys()
                .filter_map(|uk| Some((*uk, Arc::new(pending_interns.remove(uk)?))))
                .collect();
            for name in funcs.keys() {
                if let Some(uk) = lookup_interns(name, table, part_interns).map(InternsKey::of) {
                    if let Some(arc) = shared.get(&uk) {
                        to_update.push((name.clone(), Arc::clone(arc)));
                    }
                }
            }
        }
        to_update
    };
    for (name, arc) in to_update {
        part_interns.insert(name, arc);
    }

    modified
}

fn caller_references_any_candidate(
    func: &Func,
    interns: &Interns,
    candidates: &BTreeMap<JsName, DropCalleeKind>,
) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            let OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } = &op.kind
            else {
                return false;
            };
            interns
                .str(target.link_name)
                .is_some_and(|s| candidates.contains_key(s))
        })
    })
}

fn collect_p0_aliases(func: &Func, p0: ValueId) -> BTreeSet<ValueId> {
    let mut aliases = BTreeSet::new();
    aliases.insert(p0);
    loop {
        let mut grew = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if let (Some(res), OpKind::Copy(src) | OpKind::Move(src)) = (op.result, &op.kind) {
                    if aliases.contains(src) && aliases.insert(res) {
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    aliases
}

fn is_direct_raw_alloc_call(callee: &RCallee, interns: &Interns) -> bool {
    match callee {
        RCallee::Runtime { member, .. } => matches!(
            interns.str(*member).unwrap_or(""),
            "alloc" | "alloc_zeroed" | "realloc" | "dealloc"
        ),
        RCallee::Foreign { symbol, .. } => {
            let sym = interns.str(*symbol).unwrap_or("");
            (sym.contains("__rust_alloc") && !sym.contains("__rust_alloc_error_handler"))
                || sym.contains("__rust_realloc")
                || sym.contains("__rust_dealloc")
        }
        RCallee::Direct { link_name, .. } => {
            let name = interns.str(*link_name).unwrap_or("");
            (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
                || name.contains("__rust_realloc")
                || name.contains("__rust_dealloc")
                || name.starts_with("alloc$alloc$alloc$")
                || name.starts_with("alloc$alloc$alloc_zeroed$")
                || name.starts_with("alloc$alloc$realloc$")
                || name.starts_with("alloc$alloc$dealloc$")
                || (name.starts_with("alloc$alloc$")
                    && (name.contains("alloc_impl")
                        || name.contains("grow_impl")
                        || name.contains("_allocate$")
                        || name.contains("_grow$")))
                || (name.starts_with("alloc$raw_vec$") && name.contains("deallocate"))
        }
        _ => false,
    }
}

fn term_edges_use_any(term: &RTerm, aliases: &BTreeSet<ValueId>) -> bool {
    match term {
        RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => aliases.contains(v),
        RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => false,
        RTerm::Goto(target) => target.args.iter().any(|v| aliases.contains(v)),
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            aliases.contains(scrut)
                || cases
                    .iter()
                    .any(|c| c.target.args.iter().any(|v| aliases.contains(v)))
                || default.args.iter().any(|v| aliases.contains(v))
        }
        RTerm::Invoke { normal, unwind, .. } => {
            normal.args.iter().any(|v| aliases.contains(v))
                || unwind.args.iter().any(|v| aliases.contains(v))
        }
    }
}

fn is_forbidden_std_drop_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::TypedDealloc
            | StandardOperation::TypedDeallocRaw
            | StandardOperation::BoxDrop
            | StandardOperation::TypedAlloc
            | StandardOperation::TypedRealloc
            | StandardOperation::BoxNew
            | StandardOperation::VecDrop
            | StandardOperation::StringDrop
            | StandardOperation::BTreeMapDrop
    )
}

fn is_standalone_container_drop_ty(table: &TypeTable, mut ty: TypeId) -> bool {
    if crate::analysis::utf16_str::is_u16_rc_slice_ty(table, ty) {
        return true;
    }
    for _ in 0..8 {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        let is_global_container = match desc.candidate() {
            RepresentationCandidate::Box
            | RepresentationCandidate::Vec
            | RepresentationCandidate::BTreeMap => desc.allocator() == AllocatorIdentity::Global,
            RepresentationCandidate::String => true,
            _ => false,
        };
        if is_global_container {
            return true;
        }
        let Some(inner) = desc.js.transparent else {
            return false;
        };
        if inner.ty == ty {
            return false;
        }
        ty = inner.ty;
        if crate::analysis::utf16_str::is_u16_rc_slice_ty(table, ty) {
            return true;
        }
    }
    false
}

fn is_mut_or_effect_for_p0(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::BorrowView { mutable: true, .. }
            | OpKind::RawView { mutable: true, .. }
            | OpKind::Drop { .. }
            | OpKind::Call { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::SetField { .. }
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellStore { .. }
            | OpKind::Intrinsic { .. }
    )
}

/// Returns `true` iff every `Deref(p0_alias)` executes at most once on the unique single-entry
/// prefix starting at `bb0` (following linear `Goto` chains to blocks with predecessor count 1)
/// strictly before any mutating or effectful op.
fn all_deref_p0_pre_mut_entry(func: &Func, aliases: &BTreeSet<ValueId>) -> bool {
    let n = func.blocks.len();
    let mut pred_count = vec![0u32; n];
    for block in &func.blocks {
        block.term.for_each_succ(|succ| {
            if let Some(slot) = pred_count.get_mut(succ.0 as usize) {
                *slot = slot.saturating_add(1);
            }
        });
    }
    if pred_count[0] != 0 {
        return false;
    }

    let mut safe_prefix_end: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cur = RBlockId(0);
    loop {
        let bi = cur.0 as usize;
        if safe_prefix_end.contains_key(&bi) {
            break;
        }
        let block = &func.blocks[cur];
        let first_mut_pos = block
            .all_ops()
            .position(|op| is_mut_or_effect_for_p0(&op.kind));
        match first_mut_pos {
            Some(pos) => {
                safe_prefix_end.insert(bi, pos);
                break;
            }
            None => {
                safe_prefix_end.insert(bi, block.op_count());
                let RTerm::Goto(target) = &block.term else {
                    break;
                };
                let next_idx = target.block.0 as usize;
                if next_idx >= n || pred_count[next_idx] != 1 {
                    break;
                }
                cur = target.block;
            }
        }
    }

    for (bi, block) in func.blocks.iter().enumerate() {
        for (oi, op) in block.all_ops().enumerate() {
            if matches!(&op.kind, OpKind::Deref(v) if aliases.contains(v))
                && !safe_prefix_end.get(&bi).is_some_and(|&limit| oi < limit)
            {
                return false;
            }
        }
    }
    true
}

struct DropBodyValidator<'a> {
    self_name: &'a JsName,
    interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    aliases: &'a BTreeSet<ValueId>,
    p0_ref_mutable: Option<bool>,
    uses_deref_p0: bool,
    has_mut_borrow_of_p0: bool,
}

impl DropBodyValidator<'_> {
    fn validate_op(&mut self, op: &Op) -> bool {
        match &op.kind {
            OpKind::Host { .. } | OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => return false,
            OpKind::Call {
                callee,
                track_caller,
                semantic,
                ..
            } => {
                if semantic.is_host()
                    || matches!(track_caller, CallerLocation::Forward)
                    || matches!(semantic, CallSemantic::Standard(std_op) if is_forbidden_std_drop_op(*std_op))
                    || is_direct_raw_alloc_call(callee, self.interns)
                {
                    return false;
                }
                match callee {
                    RCallee::Direct { link_name, .. } => {
                        let Some(target_name) = self.interns.str(*link_name) else {
                            return false;
                        };
                        if target_name == self.self_name.as_str() {
                            return false;
                        }
                        if self.table.get(target_name).is_some_and(|item| {
                            matches!(item.jir.semantic(), Some(BodySemantic::StdContainerDrop))
                                || matches!(
                                    item.jir.semantic(),
                                    Some(BodySemantic::Standard(std_op)) if is_forbidden_std_drop_op(std_op)
                                )
                        }) {
                            return false;
                        }
                    }
                    RCallee::Nop | RCallee::Runtime { .. } => {}
                    RCallee::Indirect { .. }
                    | RCallee::Virtual { .. }
                    | RCallee::Foreign { .. } => {
                        return false;
                    }
                }
            }
            OpKind::Intrinsic {
                name, track_caller, ..
            } => {
                // Keep unsized layout intrinsics (`size_of_val`/`align_of_val`/`min_align_of_val`)
                // inside standalone drop glues so `prune_drops`/`soa_vec`/`utf16_str` recognize them.
                if matches!(track_caller, CallerLocation::Forward)
                    || matches!(
                        self.interns.str(*name),
                        Some(
                            "caller_location" | "size_of_val" | "align_of_val" | "min_align_of_val"
                        )
                    )
                {
                    return false;
                }
            }
            OpKind::Assert { track_caller, .. } => {
                if matches!(track_caller, CallerLocation::Forward) {
                    return false;
                }
            }
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } if self.interns.str(target.link_name) == Some(self.self_name.as_str()) => {
                return false;
            }
            _ => {}
        }

        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if self.aliases.contains(src) => true,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable,
            } if self.aliases.contains(v) => {
                if !matches!(path.first(), Some(Proj::Deref)) || path_uses_any(path, self.aliases) {
                    return false;
                }
                if *mutable {
                    self.has_mut_borrow_of_p0 = true;
                }
                true
            }
            OpKind::Drop {
                root: Root::Value(v),
                path,
                ..
            } if self.aliases.contains(v) => {
                matches!(path.first(), Some(Proj::Deref)) && !path_uses_any(path, self.aliases)
            }
            OpKind::Deref(v) if self.aliases.contains(v) => {
                self.uses_deref_p0 = true;
                true
            }
            OpKind::Call {
                callee: RCallee::Direct { .. },
                args,
                ..
            } if args.iter().any(|v| self.aliases.contains(v)) => {
                // Only reference-typed `p0` (`&mut T`/`&T`) can materialize cleanly as `BorrowView`
                // right before the call without introducing `RawView` or mismatching slot ABI.
                let Some(mutable) = self.p0_ref_mutable else {
                    return false;
                };
                if mutable {
                    self.has_mut_borrow_of_p0 = true;
                }
                true
            }
            other => {
                let mut bad = false;
                other.for_each_use(|v| {
                    if self.aliases.contains(&v) {
                        bad = true;
                    }
                });
                !bad
            }
        }
    }
}

fn classify_drop_callee(
    name: &JsName,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    allow_tier_b: bool,
) -> Option<DropCalleeKind> {
    if func.blocks.is_empty() || func.sig.arguments.len() != 1 {
        return None;
    }
    let entry_params = &func.blocks[RBlockId(0)].params;
    if entry_params.len() != 1 {
        return None;
    }
    let p0 = entry_params[0];
    let p0_ty = func.values[p0].ty;
    let p0_ref_mutable = match &interns.types.get(p0_ty)?.kind {
        TypeKind::Reference { mutable, .. } => Some(*mutable),
        _ => None,
    };
    let pointee_ty = match &interns.types.get(interns.types.peeled(p0_ty))?.kind {
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. } => *pointee,
        _ => return None,
    };

    let aliases = collect_p0_aliases(func, p0);

    let callee_item = table.get(name);
    if crate::analysis::heap::is_raw_vec_drop_glue(callee_item)
        || matches!(
            callee_item.and_then(|item| item.jir.semantic()),
            Some(BodySemantic::DropGlue {
                loop_bound: DropGlueLoop::BoundedStd,
                ..
            })
        )
    {
        return None;
    }

    // Check Tier A: single-block pure forwarding/field-drop wrapper.
    if func.blocks.len() == 1
        && func.cells.is_empty()
        && matches!(func.blocks[RBlockId(0)].term, RTerm::Return(_))
    {
        if let Some(steps) = try_classify_wrapper(name, func, interns, &aliases) {
            return Some(DropCalleeKind::Wrapper(steps));
        }
    }

    if !allow_tier_b {
        return None;
    }
    if is_standalone_container_drop_ty(&interns.types, pointee_ty) {
        return None;
    }
    if func.blocks.len() > MAX_SPLICE_BLOCKS {
        return None;
    }
    let total_ops: usize = func.blocks.iter().map(|b| b.op_count()).sum();
    if total_ops > MAX_SPLICE_OPS {
        return None;
    }

    let mut validator = DropBodyValidator {
        self_name: name,
        interns,
        table,
        aliases: &aliases,
        p0_ref_mutable,
        uses_deref_p0: false,
        has_mut_borrow_of_p0: false,
    };

    for block in &func.blocks {
        match &block.term {
            RTerm::Throw(Some(_)) => return None,
            RTerm::Return(_)
            | RTerm::Unreachable
            | RTerm::Goto(_)
            | RTerm::Switch { .. }
            | RTerm::Invoke { .. }
            | RTerm::Throw(None) => {}
        }
        if term_edges_use_any(&block.term, &aliases) {
            return None;
        }

        for op in block.all_ops() {
            if !validator.validate_op(op) {
                return None;
            }
        }
    }

    // If `Deref(p0)` is combined with a mutable borrow or mutable call taking `p0`, allow only
    // when every `Deref(p0)` executes once at entry strictly before any mutation/effect (e.g.
    // `Option<T>` discriminant or `Arc::drop` strong-count fast path); otherwise fail closed.
    if validator.uses_deref_p0
        && validator.has_mut_borrow_of_p0
        && !all_deref_p0_pre_mut_entry(func, &aliases)
    {
        return None;
    }

    Some(DropCalleeKind::SmallBody {
        uses_deref_p0: validator.uses_deref_p0,
        pointee_ty,
    })
}

fn path_uses_any(path: &[Proj], aliases: &BTreeSet<ValueId>) -> bool {
    path.iter().any(|p| match p {
        Proj::Index(v) => aliases.contains(v),
        Proj::Deref
        | Proj::Field { .. }
        | Proj::Downcast { .. }
        | Proj::ConstantIndex { .. }
        | Proj::Subslice { .. } => false,
    })
}

/// Validated projection step for materializing a pre-mutation `Deref(p0)` load along a caller drop
/// path without introducing `RawView` or panicking on unresolved pointer types.
#[derive(Clone, Copy, Debug)]
enum DerefLoadStep {
    Field {
        variant: Option<u32>,
        field: u32,
        ty: TypeId,
    },
    Deref {
        pointee_ty: TypeId,
    },
}

/// Proves that `path` from `root` supports direct value loading without `RawView`, returning the
/// resolved sequence of typed [`DerefLoadStep`]s.
fn resolve_deref_load_plan(
    caller: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<Vec<DerefLoadStep>> {
    let mut cur_ty = caller.root_ty(root)?;
    let mut pending_downcast: Option<u32> = None;
    let mut steps = Vec::with_capacity(path.len());
    for &proj in path {
        match proj {
            Proj::Deref => {
                if pending_downcast.is_some() {
                    return None;
                }
                let pointee_ty = match &table.get(table.peeled(cur_ty))?.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        *pointee
                    }
                    _ => return None,
                };
                steps.push(DerefLoadStep::Deref { pointee_ty });
                cur_ty = pointee_ty;
            }
            Proj::Downcast { variant } => {
                if pending_downcast.is_some() {
                    return None;
                }
                pending_downcast = Some(variant);
            }
            Proj::Field { field, ty } => {
                steps.push(DerefLoadStep::Field {
                    variant: pending_downcast.take(),
                    field,
                    ty,
                });
                cur_ty = ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => return None,
        }
    }
    pending_downcast.is_none().then_some(steps)
}

/// Validated Tier-B drop site ready for body splicing.
struct TierBSiteMatch {
    callee_name: JsName,
    drop_root: Root,
    drop_path: Vec<Proj>,
    drop_origin: OriginId,
    deref_plan: Option<Vec<DerefLoadStep>>,
}

fn try_classify_wrapper(
    self_name: &JsName,
    func: &Func,
    interns: &Interns,
    aliases: &BTreeSet<ValueId>,
) -> Option<Vec<WrapperDropStep>> {
    let block = &func.blocks[RBlockId(0)];
    let mut steps = Vec::new();
    for op in &block.plain_ops {
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {}
            OpKind::Drop {
                root: Root::Value(v),
                path,
                glue,
            } if aliases.contains(v) => {
                if !matches!(path.first(), Some(Proj::Deref)) {
                    return None;
                }
                let mut fields = Vec::with_capacity(path.len().saturating_sub(1));
                for proj in &path[1..] {
                    match proj {
                        Proj::Field { field, .. } => fields.push(*field),
                        _ => return None,
                    }
                }
                let mapped_glue = match glue {
                    DropGlue::None => WrapperDropGlue::None,
                    DropGlue::Direct(target) => {
                        let s = interns.str(target.link_name)?;
                        if s == self_name.as_str() {
                            return None;
                        }
                        WrapperDropGlue::Direct {
                            item: target.item,
                            link_name: s.to_owned(),
                        }
                    }
                    DropGlue::Dynamic => return None,
                };
                steps.push(WrapperDropStep {
                    fields,
                    glue: mapped_glue,
                });
                if steps.len() > MAX_WRAPPER_DROPS {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(steps)
}

#[derive(Clone, Copy)]
enum DropSiteKind {
    Plain(usize),
    Invoke,
}

struct DropInlineProgram<'a, S: FuncStage> {
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: &'a BTreeMap<JsName, Arc<Interns>>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    candidates: &'a BTreeMap<JsName, DropCalleeKind>,
}

struct CallerRewriteCtx<'a, 'b> {
    caller_name: &'a JsName,
    caller: &'a mut Func,
    caller_interns: &'a mut Cow<'b, Interns>,
    interns_dirty: &'a mut bool,
    spliced_policy: &'a mut CarrierPolicy,
    caller_header: Option<&'a Header>,
}

impl CallerRewriteCtx<'_, '_> {
    fn rewrite<S: FuncStage>(&mut self, program: &DropInlineProgram<'_, S>) -> Option<u32> {
        let mut changed = 0u32;

        // Pass 1: Collapse Tier-A pure forwarding wrappers in place (no CFG changes).
        let block_count = self.caller.blocks.len();
        for bi in 0..block_count {
            let block_id = RBlockId(bi as u32);
            changed += self.collapse_block_tier_a_wrappers(block_id, program.candidates);
        }

        // Pass 2: Splice Tier-B small drop_glue bodies (handling `RTerm::Invoke { op: Drop }` first
        // so `plain_ops` indices stay valid, then back-to-front across `plain_ops`).
        let caller_ops: usize = self.caller.blocks.iter().map(|b| b.op_count()).sum();
        if self.caller.blocks.len() <= MAX_CALLER_BLOCKS && caller_ops <= MAX_CALLER_OPS {
            let mut splices_done = 0usize;
            let orig_blocks = self.caller.blocks.len();
            'blocks: for bi in 0..orig_blocks {
                let block_id = RBlockId(bi as u32);
                let orig_ops = self.caller.blocks[block_id].plain_ops.len();

                if splices_done >= MAX_SPLICES_PER_CALLER {
                    break 'blocks;
                }
                if let RTerm::Invoke { op, .. } = &self.caller.blocks[block_id].term {
                    if let Some(site) = match_tier_b_site(
                        self.caller_name,
                        self.caller,
                        op.as_op(),
                        self.caller_interns,
                        program.candidates,
                    ) {
                        if self.try_splice_tier_b_site(
                            block_id,
                            DropSiteKind::Invoke,
                            &site,
                            program,
                        ) {
                            splices_done += 1;
                            changed += 1;
                        }
                    }
                }

                for oi in (0..orig_ops).rev() {
                    if splices_done >= MAX_SPLICES_PER_CALLER {
                        break 'blocks;
                    }
                    let Some(site) = match_tier_b_site(
                        self.caller_name,
                        self.caller,
                        &self.caller.blocks[block_id].plain_ops[oi],
                        self.caller_interns,
                        program.candidates,
                    ) else {
                        continue;
                    };
                    if self.try_splice_tier_b_site(
                        block_id,
                        DropSiteKind::Plain(oi),
                        &site,
                        program,
                    ) {
                        splices_done += 1;
                        changed += 1;
                    }
                }
            }
        }

        (changed > 0).then_some(changed)
    }

    fn collapse_block_tier_a_wrappers(
        &mut self,
        block_id: RBlockId,
        candidates: &BTreeMap<JsName, DropCalleeKind>,
    ) -> u32 {
        let mut changed = 0u32;
        // Handle 0-step or 1-step wrapper on `RTerm::Invoke { op: Drop }`.
        if let RTerm::Invoke { op, .. } = &self.caller.blocks[block_id].term {
            if let OpKind::Drop {
                root,
                path,
                glue: DropGlue::Direct(target),
            } = &op.as_op().kind
            {
                if let Some(DropCalleeKind::Wrapper(steps)) = self
                    .caller_interns
                    .str(target.link_name)
                    .and_then(|s| candidates.get(s))
                {
                    if steps.is_empty() {
                        if let RTerm::Invoke { normal, .. } = &self.caller.blocks[block_id].term {
                            let target = normal.clone();
                            self.caller.blocks[block_id].term = RTerm::Goto(target);
                            changed += 1;
                        }
                    } else if steps.len() == 1 {
                        if let Some(place_ty) =
                            resolve_place_ty(self.caller, &self.caller_interns.types, *root, path)
                        {
                            if let Some((extra_path, new_glue)) = instantiate_wrapper_step(
                                &steps[0],
                                place_ty,
                                self.caller_interns,
                                self.interns_dirty,
                            ) {
                                if let RTerm::Invoke { op, .. } =
                                    &mut self.caller.blocks[block_id].term
                                {
                                    if let ThrowingOpMut::Drop {
                                        path: p_mut,
                                        glue: g_mut,
                                        ..
                                    } = op.as_throwing_mut()
                                    {
                                        p_mut.extend(extra_path);
                                        *g_mut = new_glue;
                                        changed += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Handle plain-op wrappers (0..=MAX_WRAPPER_DROPS steps).
        let mut new_ops: Option<Vec<Op>> = None;
        let orig_len = self.caller.blocks[block_id].plain_ops.len();
        for oi in 0..orig_len {
            let expanded = {
                let op = &self.caller.blocks[block_id].plain_ops[oi];
                if let OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } = &op.kind
                {
                    let step_match = self
                        .caller_interns
                        .str(target.link_name)
                        .and_then(|s| candidates.get(s))
                        .and_then(|kind| match kind {
                            DropCalleeKind::Wrapper(steps) => Some(steps),
                            DropCalleeKind::SmallBody { .. } => None,
                        });
                    if let Some(steps) = step_match {
                        resolve_place_ty(self.caller, &self.caller_interns.types, *root, path)
                            .and_then(|place_ty| {
                                let mut out = Vec::with_capacity(steps.len());
                                for step in steps {
                                    let (extra_path, new_glue) = instantiate_wrapper_step(
                                        step,
                                        place_ty,
                                        self.caller_interns,
                                        self.interns_dirty,
                                    )?;
                                    let mut full_path = path.clone();
                                    full_path.extend(extra_path);
                                    out.push(Op {
                                        result: None,
                                        kind: OpKind::Drop {
                                            root: *root,
                                            path: full_path,
                                            glue: new_glue,
                                        },
                                        origin: op.origin,
                                    });
                                }
                                Some(out)
                            })
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(ops_out) = expanded {
                if new_ops.is_none() {
                    let mut prefix = Vec::with_capacity(orig_len + ops_out.len());
                    prefix.extend_from_slice(&self.caller.blocks[block_id].plain_ops[..oi]);
                    new_ops = Some(prefix);
                }
                if let Some(vec) = &mut new_ops {
                    vec.extend(ops_out);
                }
                changed += 1;
            } else if let Some(vec) = &mut new_ops {
                vec.push(self.caller.blocks[block_id].plain_ops[oi].clone());
            }
        }
        if let Some(ops) = new_ops {
            self.caller.blocks[block_id].plain_ops = ops;
        }
        changed
    }

    fn try_splice_tier_b_site<S: FuncStage>(
        &mut self,
        block_id: RBlockId,
        site_kind: DropSiteKind,
        site: &TierBSiteMatch,
        program: &DropInlineProgram<'_, S>,
    ) -> bool {
        let Some(Ok(callee_vfunc)) = program.funcs.get(&site.callee_name) else {
            return false;
        };
        let Some(callee_interns) =
            lookup_interns(&site.callee_name, program.table, program.part_interns)
        else {
            return false;
        };
        let callee_header = program
            .table
            .get(&site.callee_name)
            .and_then(|i| i.jir.header());
        if !headers_compatible(self.caller_header, callee_header) {
            return false;
        }
        let Some(remapped_callee) = prepare_drop_callee(
            callee_vfunc.as_func(),
            callee_interns,
            self.caller_interns,
            self.interns_dirty,
            site.drop_origin,
        ) else {
            return false;
        };
        let target = DropSpliceTarget {
            block_id,
            site_kind,
            drop_root: site.drop_root,
            drop_path: &site.drop_path,
            deref_plan: site.deref_plan.as_deref(),
        };
        if try_splice_drop_body(
            self.caller,
            &self.caller_interns.types,
            target,
            remapped_callee,
        )
        .is_none()
        {
            return false;
        }
        *self.spliced_policy = self.spliced_policy.union(callee_vfunc.carrier_policy());
        true
    }
}

fn match_tier_b_site(
    caller_name: &JsName,
    caller: &Func,
    op: &Op,
    caller_interns: &Interns,
    candidates: &BTreeMap<JsName, DropCalleeKind>,
) -> Option<TierBSiteMatch> {
    let OpKind::Drop {
        root,
        path,
        glue: DropGlue::Direct(target),
    } = &op.kind
    else {
        return None;
    };
    let target_name = caller_interns.str(target.link_name)?;
    if target_name == caller_name.as_str() {
        return None;
    }
    let DropCalleeKind::SmallBody {
        uses_deref_p0,
        pointee_ty,
    } = candidates.get(target_name)?
    else {
        return None;
    };
    let deref_plan = if *uses_deref_p0 {
        Some(resolve_deref_load_plan(
            caller,
            &caller_interns.types,
            *root,
            path,
        )?)
    } else {
        None
    };
    if drop_path_crosses_standalone_container_field(caller, &caller_interns.types, *root, path) {
        return None;
    }
    let place_ty = resolve_place_ty(caller, &caller_interns.types, *root, path)?;
    if place_ty != *pointee_ty {
        return None;
    }
    Some(TierBSiteMatch {
        callee_name: JsName::new(target_name.to_owned()),
        drop_root: *root,
        drop_path: path.clone(),
        drop_origin: op.origin,
        deref_plan,
    })
}

fn instantiate_wrapper_step(
    step: &WrapperDropStep,
    mut cur_ty: TypeId,
    caller_interns: &mut Cow<'_, Interns>,
    interns_dirty: &mut bool,
) -> Option<(Vec<Proj>, DropGlue)> {
    let mut extra_path = Vec::with_capacity(step.fields.len());
    for &field_idx in &step.fields {
        let field_ty = step_struct_field_ty(&caller_interns.types, cur_ty, field_idx)?;
        extra_path.push(Proj::Field {
            field: field_idx,
            ty: field_ty,
        });
        cur_ty = field_ty;
    }
    let glue = match &step.glue {
        WrapperDropGlue::None => DropGlue::None,
        WrapperDropGlue::Direct { item, link_name } => {
            let str_id = intern_str_cow(caller_interns, link_name, interns_dirty);
            DropGlue::Direct(DirectItemRef {
                item: *item,
                link_name: str_id,
            })
        }
    };
    Some((extra_path, glue))
}

fn intern_str_cow(interns: &mut Cow<'_, Interns>, text: &str, dirty: &mut bool) -> StrId {
    if let Some(existing) = interns.str_id(text) {
        return existing;
    }
    *dirty = true;
    interns.to_mut().intern_str(text)
}

fn step_struct_field_ty(table: &TypeTable, ty: TypeId, field: u32) -> Option<TypeId> {
    let desc = table.get(ty)?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
            ..
        } => fields.get(FieldIdx(field)).map(|f| f.ty),
        TypeKind::Tuple(elems) => elems.get(field as usize).copied(),
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            upvars.get(field as usize).copied()
        }
        _ => None,
    }
}

fn resolve_place_ty(func: &Func, table: &TypeTable, root: Root, path: &[Proj]) -> Option<TypeId> {
    let mut ty = match root {
        Root::Value(v) => func.values.get(v)?.ty,
        Root::Cell(c) => func.cells.get(c)?.ty,
    };
    let mut active_variant: Option<u32> = None;
    for proj in path {
        match proj {
            Proj::Deref => {
                active_variant = None;
                ty = match &table.get(table.peeled(ty))?.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        *pointee
                    }
                    _ => return None,
                };
            }
            Proj::Downcast { variant } => {
                active_variant = Some(*variant);
            }
            Proj::Field { field, ty: fty } => {
                // Confirm `fty` matches the field descriptor when available.
                let expected = if let Some(var) = active_variant.take() {
                    match &table.get(ty)?.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => {
                            variants
                                .get(VariantIdx(var))?
                                .fields
                                .get(FieldIdx(*field))?
                                .ty
                        }
                        _ => return None,
                    }
                } else {
                    step_struct_field_ty(table, ty, *field)?
                };
                if expected != *fty {
                    return None;
                }
                ty = *fty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                active_variant = None;
                ty = match &table.get(table.peeled(ty))?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => {
                return None;
            }
        }
    }
    if active_variant.is_some() {
        return None;
    }
    Some(ty)
}

fn drop_path_crosses_standalone_container_field(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> bool {
    let mut ty = match root {
        Root::Value(v) => match func.values.get(v) {
            Some(def) => def.ty,
            None => return true,
        },
        Root::Cell(c) => match func.cells.get(c) {
            Some(def) => def.ty,
            None => return true,
        },
    };
    let mut active_variant: Option<u32> = None;
    for proj in path {
        match proj {
            Proj::Deref => {
                active_variant = None;
                let Some(desc) = table.get(table.peeled(ty)) else {
                    return true;
                };
                ty = match &desc.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        *pointee
                    }
                    _ => return true,
                };
            }
            Proj::Downcast { variant } => {
                active_variant = Some(*variant);
            }
            Proj::Field { field, ty: fty } => {
                if is_standalone_container_drop_ty(table, ty)
                    || is_standalone_container_drop_ty(table, table.peeled(ty))
                {
                    return true;
                }
                let expected = if let Some(var) = active_variant.take() {
                    match table.get(ty).map(|d| &d.kind) {
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        }) => variants
                            .get(VariantIdx(var))
                            .and_then(|v| v.fields.get(FieldIdx(*field)))
                            .map(|f| f.ty),
                        _ => None,
                    }
                } else {
                    step_struct_field_ty(table, ty, *field)
                };
                let Some(expected) = expected else {
                    return true;
                };
                if expected != *fty {
                    return true;
                }
                ty = *fty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                active_variant = None;
                let Some(desc) = table.get(table.peeled(ty)) else {
                    return true;
                };
                ty = match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => *element,
                    _ => return true,
                };
            }
            Proj::Subslice { .. } => {
                return true;
            }
        }
    }
    false
}

/// Validates that all types transitively referenced by a same-universe callee exist in `interns`
/// and contain no `TypeKind::Opaque`.
fn validate_same_universe_types(body: &Func, interns: &Interns) -> bool {
    let mut pending = Vec::new();
    let mut seen = BTreeSet::new();
    {
        let mut push = |id: TypeId| {
            if seen.insert(id) {
                pending.push(id);
            }
        };
        for &ty in &body.sig.arguments {
            push(ty);
        }
        push(body.sig.result);
        for v in &body.values {
            push(v.ty);
        }
        for c in &body.cells {
            push(c.ty);
        }
        for block in &body.blocks {
            if let RTerm::Switch { scrut_ty, .. } = block.term {
                push(scrut_ty);
            }
            for op in block.all_ops() {
                collect_op_direct_types(&op.kind, &mut push);
            }
        }
    }
    while let Some(id) = pending.pop() {
        if seen.len() > MAX_IMPORT_TYPES {
            return false;
        }
        let Some(desc) = interns.ty(id) else {
            return false;
        };
        if !visit_type_children(interns, desc, &mut |child| {
            if seen.insert(child) {
                pending.push(child);
            }
        }) {
            return false;
        }
    }
    true
}

fn collect_const_types(tree: &ConstTree, push: &mut impl FnMut(TypeId)) {
    match tree {
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for field in fields {
                collect_const_types(field, push);
            }
        }
        ConstTree::Reference(inner) => collect_const_types(inner, push),
        ConstTree::Dyn { data, concrete, .. } => {
            collect_const_types(data, push);
            push(*concrete);
        }
        ConstTree::Global {
            target: GlobalReference::Type(ty),
            ..
        } => push(*ty),
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {}
    }
}

fn collect_op_direct_types(kind: &OpKind, push: &mut impl FnMut(TypeId)) {
    match kind {
        OpKind::Const(tree) => collect_const_types(tree, push),
        OpKind::Aggregate { ty, .. } | OpKind::Binary { ty, .. } | OpKind::Unary { ty, .. } => {
            push(*ty);
        }
        OpKind::Cast { from, to, .. } => {
            push(*from);
            push(*to);
        }
        OpKind::BorrowView { path, .. }
        | OpKind::RawView { path, .. }
        | OpKind::Drop { path, .. } => {
            for step in path {
                if let Proj::Field { ty, .. } = step {
                    push(*ty);
                }
            }
        }
        OpKind::Call { callee, .. } => match callee {
            RCallee::Indirect { signature, .. } => push(*signature),
            RCallee::Virtual { receiver, .. } => push(*receiver),
            _ => {}
        },
        OpKind::Intrinsic { types, .. } => {
            for &ty in types {
                push(ty);
            }
        }
        OpKind::NativeMap(op) => {
            push(op.meta.map_ty);
            push(op.meta.key_ty);
            if let Some(v) = op.meta.val_ty() {
                push(v);
            }
        }
        _ => {}
    }
}

fn visit_type_children(
    interns: &Interns,
    desc: &TypeDescriptor,
    push: &mut impl FnMut(TypeId),
) -> bool {
    match &desc.kind {
        TypeKind::Tuple(fields) | TypeKind::CoroutineClosure { upvars: fields, .. } => {
            for &f in fields {
                push(f);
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
                AdtKind::Opaque => {}
            }
        }
        TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig } => {
            let Some(s) = interns.sig(*sig) else {
                return false;
            };
            for &input in &s.inputs {
                push(input);
            }
            push(s.output);
        }
        TypeKind::Closure { upvars, .. } => {
            for &u in upvars {
                push(u);
            }
        }
        TypeKind::Coroutine(coro) => {
            for &u in &coro.upvars {
                push(u);
            }
            for saved in &coro.saved_locals {
                push(saved.ty);
            }
        }
        TypeKind::Opaque => return false,
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
    push(desc.js.peeled);
    for field in [desc.js.transparent, desc.js.unsized_tail()]
        .into_iter()
        .flatten()
    {
        push(field.ty);
    }
    for field in desc.js.positional_fields() {
        push(field.ty);
    }
    true
}

/// Transactional cross-universe metadata/type importer for Tier-B drop splicing.
struct DropRemap<'s, 't> {
    source: &'s Interns,
    target: &'t mut Interns,
    pending: Vec<TypeId>,
    seen: BTreeSet<TypeId>,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
    copied_location: bool,
}

impl<'s, 't> DropRemap<'s, 't> {
    fn new(source: &'s Interns, target: &'t mut Interns) -> Self {
        Self {
            source,
            target,
            pending: Vec::new(),
            seen: BTreeSet::new(),
            new_types: Vec::new(),
            new_specialized_enum_reprs: Vec::new(),
            new_export_schemas: Vec::new(),
            copied_location: false,
        }
    }

    fn map_str(&mut self, id: StrId) -> Option<StrId> {
        let text = self.source.str(id)?;
        Some(self.target.intern_str(text))
    }

    #[expect(
        dead_code,
        reason = "reserved for completeness with Interns byte-pool remapping"
    )]
    fn map_bytes(&mut self, id: BytesId) -> Option<BytesId> {
        let bytes = self.source.bytes(id)?;
        Some(self.target.intern_bytes(bytes))
    }

    fn map_fact(&mut self, id: SourceFactId) -> Option<SourceFactId> {
        let mut fact = self.source.source_fact(id)?.clone();
        fact.file = self.map_str(fact.file)?;
        Some(self.target.intern_source_fact(fact))
    }

    fn map_sig(&mut self, id: SigId) -> Option<SigId> {
        let mut sig = self.source.sig(id)?.clone();
        for &ty in &sig.inputs {
            self.need_type(ty);
        }
        self.need_type(sig.output);
        if let SigAbi::Other(name) = &mut sig.abi {
            *name = self.map_str(*name)?;
        }
        Some(self.target.intern_sig(sig))
    }

    fn need_type(&mut self, id: TypeId) {
        if self.seen.insert(id) {
            self.pending.push(id);
        }
    }

    fn need_location_type(&mut self) {
        if self.copied_location {
            return;
        }
        self.copied_location = true;
        for desc in self.source.types.iter() {
            let is_location = matches!(
                &desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { name, fields, .. },
                    ..
                } if fields.len() >= 3 && self.source.str(*name) == Some("Location")
            );
            if is_location && self.target.ty(desc.id).is_none() {
                self.need_type(desc.id);
            }
        }
    }

    fn remap_direct(&mut self, item: &mut DirectItemRef) -> Option<()> {
        item.link_name = self.map_str(item.link_name)?;
        Some(())
    }

    fn remap_static_steps(&mut self, steps: &mut [StaticStep]) -> Option<()> {
        for step in steps {
            if let StaticStep::Field(name) = step {
                *name = self.map_str(*name)?;
            }
        }
        Some(())
    }

    fn remap_const_tree(&mut self, tree: &mut ConstTree) -> Option<()> {
        match tree {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => Some(()),
            ConstTree::Str(id) => {
                *id = self.map_str(*id)?;
                Some(())
            }
            ConstTree::Global { target, .. } => {
                match target {
                    GlobalReference::Function(f) => {
                        f.link_name = self.map_str(f.link_name)?;
                    }
                    GlobalReference::Static(s) => {
                        s.link_name = self.map_str(s.link_name)?;
                    }
                    GlobalReference::Type(ty) => {
                        self.need_type(*ty);
                    }
                }
                Some(())
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                self.remap_const_tree(data)?;
                self.need_type(*concrete);
                *vtable = self.map_str(*vtable)?;
                Some(())
            }
            ConstTree::StaticField { target, path } => {
                target.link_name = self.map_str(target.link_name)?;
                self.remap_static_steps(std::slice::from_mut(&mut path.first))?;
                self.remap_static_steps(&mut path.rest)
            }
            ConstTree::StaticSlice { target, path, .. } => {
                target.link_name = self.map_str(target.link_name)?;
                self.remap_static_steps(path)
            }
            ConstTree::ConstSlot { elements, .. } => {
                for elem in elements {
                    self.remap_const_tree(elem)?;
                }
                Some(())
            }
            ConstTree::Reference(inner) => self.remap_const_tree(inner),
            ConstTree::Slice(items) | ConstTree::Aggregate(items) => {
                for item in items {
                    self.remap_const_tree(item)?;
                }
                Some(())
            }
            ConstTree::Variant { fields, .. } => {
                for field in fields {
                    self.remap_const_tree(field)?;
                }
                Some(())
            }
        }
    }

    fn remap_callee(&mut self, callee: &mut RCallee) -> Option<()> {
        match callee {
            RCallee::Direct { link_name, .. } => *link_name = self.map_str(*link_name)?,
            RCallee::Foreign { symbol, .. } => *symbol = self.map_str(*symbol)?,
            RCallee::Indirect { signature, .. } => self.need_type(*signature),
            RCallee::Virtual { receiver, .. } => self.need_type(*receiver),
            RCallee::Runtime { member, .. } => *member = self.map_str(*member)?,
            RCallee::Nop => {}
        }
        Some(())
    }

    fn remap_path(&mut self, path: &[Proj]) {
        for step in path {
            if let Proj::Field { ty, .. } = step {
                self.need_type(*ty);
            }
        }
    }

    fn remap_throwing(&mut self, throwing: ThrowingOpMut<'_>) -> Option<()> {
        match throwing {
            ThrowingOpMut::Drop { path, glue, .. } => {
                self.remap_path(path);
                if let DropGlue::Direct(target) = glue {
                    self.remap_direct(target)?;
                }
            }
            ThrowingOpMut::Call {
                callee,
                track_caller,
                semantic,
                ..
            } => {
                if semantic.is_host() {
                    return None;
                }
                self.remap_callee(callee)?;
                if matches!(track_caller, CallerLocation::Site(_)) {
                    self.need_location_type();
                }
                *track_caller = track_caller
                    .try_map_site(|id| self.map_fact(id).ok_or(()))
                    .ok()?;
            }
            ThrowingOpMut::Intrinsic {
                name,
                types,
                fallback,
                track_caller,
                ..
            } => {
                *name = self.map_str(*name)?;
                for &ty in types.iter() {
                    self.need_type(ty);
                }
                if let Some(item) = fallback {
                    self.remap_direct(item)?;
                }
                if matches!(track_caller, CallerLocation::Site(_)) {
                    self.need_location_type();
                }
                *track_caller = track_caller
                    .try_map_site(|id| self.map_fact(id).ok_or(()))
                    .ok()?;
            }
            ThrowingOpMut::Assert { track_caller, .. } => {
                self.need_location_type();
                *track_caller = track_caller
                    .try_map_site(|id| self.map_fact(id).ok_or(()))
                    .ok()?;
            }
            ThrowingOpMut::Host { .. } => return None,
        }
        Some(())
    }

    fn remap_func(&mut self, body: &mut Func) -> Option<()> {
        for &ty in &body.sig.arguments {
            self.need_type(ty);
        }
        self.need_type(body.sig.result);
        for v in &body.values {
            self.need_type(v.ty);
        }
        for c in &body.cells {
            self.need_type(c.ty);
        }
        for block in &mut body.blocks {
            if let RTerm::Switch { scrut_ty, .. } = block.term {
                self.need_type(scrut_ty);
            }
            for op in block.all_ops_mut() {
                match op {
                    OpMut::Invoke(invoke) => self.remap_throwing(invoke.as_throwing_mut())?,
                    OpMut::Plain(op) => {
                        if let Some(throwing) = op.kind.as_throwing_mut() {
                            self.remap_throwing(throwing)?;
                        } else {
                            match &mut op.kind {
                                OpKind::Const(tree) => self.remap_const_tree(tree)?,
                                OpKind::VtableEq { vtable, .. } => {
                                    *vtable = self.map_str(*vtable)?;
                                }
                                OpKind::Aggregate { ty, .. }
                                | OpKind::Binary { ty, .. }
                                | OpKind::Unary { ty, .. } => self.need_type(*ty),
                                OpKind::Cast { from, to, .. } => {
                                    self.need_type(*from);
                                    self.need_type(*to);
                                }
                                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                                    self.remap_path(path);
                                }
                                OpKind::NativeMap(op) => {
                                    self.need_type(op.meta.map_ty);
                                    self.need_type(op.meta.key_ty);
                                    if let Some(v) = op.meta.val_ty() {
                                        self.need_type(v);
                                    }
                                }
                                OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => return None,
                                OpKind::Copy(_)
                                | OpKind::Move(_)
                                | OpKind::Repeat { .. }
                                | OpKind::Field { .. }
                                | OpKind::SetField { .. }
                                | OpKind::Discriminant(_)
                                | OpKind::SetDiscriminant { .. }
                                | OpKind::CellAlloc(_)
                                | OpKind::CellLoad(_)
                                | OpKind::CellStore { .. }
                                | OpKind::SliceView { .. }
                                | OpKind::Deref(_)
                                | OpKind::StoreThrough { .. } => {}
                                OpKind::Call { .. }
                                | OpKind::Intrinsic { .. }
                                | OpKind::Host { .. }
                                | OpKind::Drop { .. }
                                | OpKind::Assert { .. } => {
                                    unreachable!("handled via as_throwing_mut")
                                }
                            }
                        }
                    }
                }
            }
        }
        Some(())
    }

    fn remap_fields(&mut self, fields: &mut [FieldDescriptor]) -> Option<()> {
        for field in fields {
            self.need_type(field.ty);
            if let FieldKey::Name(name) = &mut field.key {
                *name = self.map_str(*name)?;
            }
        }
        Some(())
    }

    fn remap_variants(&mut self, variants: &mut [VariantDescriptor]) -> Option<()> {
        for variant in variants {
            variant.name = self.map_str(variant.name)?;
            self.remap_fields(variant.fields.as_mut_slice())?;
        }
        Some(())
    }

    fn remap_type_descriptor(&mut self, ty: &mut TypeDescriptor) -> Option<()> {
        ty.name = match ty.name {
            Some(id) => Some(self.map_str(id)?),
            None => None,
        };
        match &mut ty.kind {
            TypeKind::Tuple(fields) | TypeKind::CoroutineClosure { upvars: fields, .. } => {
                for &f in fields.iter() {
                    self.need_type(f);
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
            } => self.need_type(*element),
            TypeKind::Adt { args, kind, .. } => {
                for &a in args.iter() {
                    self.need_type(a);
                }
                match kind {
                    AdtKind::Struct { name, fields, .. } | AdtKind::Union { name, fields, .. } => {
                        *name = self.map_str(*name)?;
                        self.remap_fields(fields.as_mut_slice())?;
                    }
                    AdtKind::Enum {
                        variants, tag_key, ..
                    } => {
                        self.remap_variants(variants.as_mut_slice())?;
                        *tag_key = match *tag_key {
                            Some(id) => Some(self.map_str(id)?),
                            None => None,
                        };
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::FnDef { sig, instance, .. } => {
                *sig = self.map_sig(*sig)?;
                if let Some(item) = instance {
                    self.remap_direct(item)?;
                }
            }
            TypeKind::FnPtr { sig } => *sig = self.map_sig(*sig)?,
            TypeKind::Closure {
                upvars,
                fn_pointer_shim,
                ..
            } => {
                for &u in upvars.iter() {
                    self.need_type(u);
                }
                if let Some(item) = fn_pointer_shim {
                    self.remap_direct(item)?;
                }
            }
            TypeKind::Coroutine(coro) => {
                for &u in &coro.upvars {
                    self.need_type(u);
                }
                for saved in &mut coro.saved_locals {
                    saved.key = self.map_str(saved.key)?;
                    self.need_type(saved.ty);
                }
            }
            TypeKind::Opaque => return None,
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
        self.need_type(ty.js.peeled);
        for field in [ty.js.transparent, ty.js.unsized_tail()]
            .into_iter()
            .flatten()
        {
            self.need_type(field.ty);
        }
        if let Some(fields) = ty.js.positional_fields_mut() {
            self.remap_fields(fields.as_mut_slice())?;
        }
        Some(())
    }

    fn remap_export_schema(&mut self, schema: &ExportSchema) -> Option<ExportSchema> {
        let variant_names = schema
            .variant_names()
            .iter()
            .map(|&(v_idx, name)| Some((v_idx, self.map_str(name)?)))
            .collect::<Option<Vec<_>>>()?;
        let fields = schema
            .fields()
            .iter()
            .map(|&(v_idx, f_idx, policy)| {
                let remapped = match policy {
                    ExportFieldPolicy::Omit { default_fn } => ExportFieldPolicy::Omit {
                        default_fn: match default_fn {
                            Some(mut d) => {
                                self.remap_direct(&mut d)?;
                                Some(d)
                            }
                            None => None,
                        },
                    },
                    ExportFieldPolicy::Wire {
                        rename,
                        default,
                        skip_if_none,
                    } => ExportFieldPolicy::Wire {
                        rename: match rename {
                            Some(s) => Some(self.map_str(s)?),
                            None => None,
                        },
                        default: match default {
                            ExportFieldDefault::Required => ExportFieldDefault::Required,
                            ExportFieldDefault::Default(default_fn) => {
                                ExportFieldDefault::Default(match default_fn {
                                    Some(mut d) => {
                                        self.remap_direct(&mut d)?;
                                        Some(d)
                                    }
                                    None => None,
                                })
                            }
                        },
                        skip_if_none,
                    },
                };
                Some((v_idx, f_idx, remapped))
            })
            .collect::<Option<Vec<_>>>()?;
        ExportSchema::try_new(variant_names, fields).ok()
    }

    fn import_types(&mut self) -> Option<()> {
        while let Some(id) = self.pending.pop() {
            if self.seen.len() > MAX_IMPORT_TYPES {
                return None;
            }
            let source_ty = self.source.ty(id)?;
            let source_spec = self.source.types.specialized_enum_repr(id);
            if matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. })) {
                match (
                    self.source.types.sentinel_none(),
                    self.target.types.sentinel_none(),
                ) {
                    (Some(a), Some(b)) if a != b => return None,
                    _ => {}
                }
            }
            if matches!(source_spec, Some(SpecializedEnumRepr::ErrBox { .. })) {
                match (
                    self.source.types.err_box_ctor(),
                    self.target.types.err_box_ctor(),
                ) {
                    (Some(a), Some(b)) if a != b => return None,
                    _ => {}
                }
            }
            let mut ty = source_ty.clone();
            self.remap_type_descriptor(&mut ty)?;
            if let Some(existing) = self.target.ty(id) {
                ty.name = existing.name;
                if &ty != existing || source_spec != self.target.types.specialized_enum_repr(id) {
                    return None;
                }
            } else {
                self.new_types.push(ty);
                if let Some(spec) = source_spec {
                    self.new_specialized_enum_reprs.push((id, spec));
                }
            }
            if let Some(schema) = self.source.export_schema(id) {
                if self.target.export_schema(id).is_none() {
                    let remapped = self.remap_export_schema(schema)?;
                    self.new_export_schemas.push((id, remapped));
                }
            }
        }
        Some(())
    }

    fn commit(self, added_export_schemas: &mut Vec<TypeId>) {
        let sentinel_none = self.source.types.sentinel_none().map(str::to_owned);
        let err_box_ctor = self.source.types.err_box_ctor().map(str::to_owned);
        for ty in self.new_types {
            self.target.intern_type(ty);
        }
        for (id, spec) in self.new_specialized_enum_reprs {
            if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
                if let Some(sentinel) = &sentinel_none {
                    if self.target.types.sentinel_none().is_none() {
                        self.target.types.set_sentinel_none(Some(sentinel.clone()));
                    }
                }
            }
            if matches!(spec, SpecializedEnumRepr::ErrBox { .. }) {
                if let Some(ctor) = &err_box_ctor {
                    if self.target.types.err_box_ctor().is_none() {
                        self.target.types.set_err_box_ctor(Some(ctor.clone()));
                    }
                }
            }
            self.target.types.set_specialized_enum_repr(id, spec);
        }
        for (id, schema) in self.new_export_schemas {
            self.target.intern_export_schema(id, schema);
            added_export_schemas.push(id);
        }
    }
}

fn stamp_origin(body: &mut Func, drop_origin: OriginId) {
    for v in &mut body.values {
        v.origin = drop_origin;
    }
    for c in &mut body.cells {
        c.origin = drop_origin;
    }
    for mut op in body.blocks.iter_mut().flat_map(|b| b.all_ops_mut()) {
        *op.origin_mut() = drop_origin;
    }
}

fn prepare_drop_callee(
    callee: &Func,
    callee_interns: &Interns,
    caller_interns: &mut Cow<'_, Interns>,
    dirty: &mut bool,
    drop_origin: OriginId,
) -> Option<Func> {
    if InternsKey::of(callee_interns) == InternsKey::of(caller_interns.as_ref()) {
        if !validate_same_universe_types(callee, caller_interns.as_ref()) {
            return None;
        }
        let mut cloned = callee.clone();
        stamp_origin(&mut cloned, drop_origin);
        return Some(cloned);
    }

    let mut cloned = callee.clone();
    stamp_origin(&mut cloned, drop_origin);

    let target = caller_interns.to_mut();
    let mark = target.checkpoint_full();
    let mut added_export_schemas: Vec<TypeId> = Vec::new();
    let ok = {
        let mut remap = DropRemap::new(callee_interns, target);
        if remap.remap_func(&mut cloned).is_some() && remap.import_types().is_some() {
            remap.commit(&mut added_export_schemas);
            true
        } else {
            false
        }
    };
    if !ok {
        target.rollback_full(mark, &added_export_schemas);
        return None;
    }
    let mutated = target.strings.len() != mark.strings()
        || target.bytes.len() != mark.bytes()
        || target.sigs.len() != mark.sigs()
        || target.source_facts.len() != mark.source_facts()
        || target.types.len() != mark.types()
        || !added_export_schemas.is_empty()
        || (mark.sentinel_was_none() && target.types.sentinel_none().is_some())
        || (mark.err_box_was_none() && target.types.err_box_ctor().is_some());
    if mutated {
        *dirty = true;
    }
    Some(cloned)
}

fn is_noop_rethrow_block(func: &Func, block: RBlockId) -> bool {
    func.blocks
        .get(block)
        .is_some_and(|b| b.plain_ops.is_empty() && matches!(b.term, RTerm::Throw(None)))
}

fn rewrite_p0_path_tail(
    drop_path: &[Proj],
    tail: &[Proj],
    val_map: &CalleeMap<ValueId>,
) -> Result<Vec<Proj>, UnmappedCalleeId> {
    let mut full_path = Vec::with_capacity(drop_path.len() + tail.len());
    full_path.extend_from_slice(drop_path);
    for step in tail {
        let mut s = *step;
        if let Proj::Index(idx) = &mut s {
            *idx = val_map.require(Callee(*idx))?;
        }
        full_path.push(s);
    }
    Ok(full_path)
}

fn op_may_throw_under_invoke(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call { .. }
            | OpKind::Drop {
                glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                ..
            }
            | OpKind::Host { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Assert { .. }
    )
}

fn materialize_p0_call_arg(
    caller: &mut Func,
    out_ops: &mut Vec<Op>,
    drop_root: Root,
    drop_path: &[Proj],
    p0_ty: TypeId,
    mutable: bool,
    origin: OriginId,
) -> ValueId {
    let arg_val = caller.values.push(crate::jir::repr::ValueDef {
        ty: p0_ty,
        carrier: crate::jir::repr::Carrier::Baseline,
        origin,
    });
    out_ops.push(Op {
        result: Some(arg_val),
        kind: OpKind::BorrowView {
            root: drop_root,
            path: drop_path.to_vec(),
            mutable,
        },
        origin,
    });
    arg_val
}

#[derive(Clone, Copy)]
struct DropSpliceTarget<'a> {
    block_id: RBlockId,
    site_kind: DropSiteKind,
    drop_root: Root,
    drop_path: &'a [Proj],
    deref_plan: Option<&'a [DerefLoadStep]>,
}

struct DropBodySplicer<'a> {
    caller: &'a mut Func,
    target: DropSpliceTarget<'a>,
    p0_ty: TypeId,
    p0_ref_mutable: Option<bool>,
    aliases: BTreeSet<Callee<ValueId>>,
    noop_rethrow_blocks: BTreeSet<Callee<RBlockId>>,
    continuation: RBlockId,
    is_invoke_site: bool,
    needs_invoke_redirect: bool,
    callee_invoke_noop_rewrites: Vec<RBlockId>,
}

impl DropBodySplicer<'_> {
    fn allocate_value_map(&mut self, callee: &Func) -> Option<CalleeMap<ValueId>> {
        // Build a dense checked `CalleeMap<ValueId>` allocating caller `ValueId`s only for kept
        // block parameters and kept op results (never leaving dead `p0`/alias/substituted-`Deref`
        // slots in `caller.values`, and failing loudly if any unmapped callee value is referenced).
        let mut val_map = CalleeMap::<ValueId>::empty(callee.values.len());
        for (callee_bi, block) in callee.blocks.iter().enumerate() {
            if callee_bi > 0 {
                for &param in &block.params {
                    let def = *callee.values.get(param)?;
                    let fresh = self.caller.values.push(def);
                    val_map.insert(Callee(param), fresh);
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src)
                        if self.aliases.contains(&Callee(*src)) => {}
                    OpKind::Deref(v) if self.aliases.contains(&Callee(*v)) => {
                        if self.target.drop_path.is_empty() {
                            if let Root::Value(rv) = self.target.drop_root {
                                val_map.insert(Callee(res), rv);
                                continue;
                            }
                        }
                        let def = *callee.values.get(res)?;
                        let fresh = self.caller.values.push(def);
                        val_map.insert(Callee(res), fresh);
                    }
                    _ => {
                        let def = *callee.values.get(res)?;
                        let fresh = self.caller.values.push(def);
                        val_map.insert(Callee(res), fresh);
                    }
                }
            }
        }
        Some(val_map)
    }

    fn emit_deref_load_plan(
        &mut self,
        op: Op,
        rewritten_ops: &mut Vec<Op>,
        values: &CalleeMap<ValueId>,
    ) -> Option<()> {
        let Some(orig_res) = op.result else {
            return Some(());
        };
        let final_res = values.require(Callee(orig_res)).ok()?;
        let steps = self.target.deref_plan?;
        let mut cur = match self.target.drop_root {
            Root::Value(rv) => rv,
            Root::Cell(rc) => {
                let cell_def = self.caller.cells[rc];
                let loaded = self.caller.values.push(crate::jir::repr::ValueDef {
                    ty: cell_def.ty,
                    carrier: crate::jir::repr::Carrier::Baseline,
                    origin: op.origin,
                });
                rewritten_ops.push(Op {
                    result: Some(loaded),
                    kind: OpKind::CellLoad(rc),
                    origin: op.origin,
                });
                loaded
            }
        };
        for (idx, &step) in steps.iter().enumerate() {
            let is_last = idx + 1 == steps.len();
            match step {
                DerefLoadStep::Field { variant, field, ty } => {
                    let dst = if is_last {
                        final_res
                    } else {
                        self.caller.values.push(crate::jir::repr::ValueDef {
                            ty,
                            carrier: crate::jir::repr::Carrier::Baseline,
                            origin: op.origin,
                        })
                    };
                    rewritten_ops.push(Op {
                        result: Some(dst),
                        kind: OpKind::Field {
                            base: cur,
                            variant,
                            field,
                        },
                        origin: op.origin,
                    });
                    cur = dst;
                }
                DerefLoadStep::Deref { pointee_ty } => {
                    let dst = if is_last {
                        final_res
                    } else {
                        self.caller.values.push(crate::jir::repr::ValueDef {
                            ty: pointee_ty,
                            carrier: crate::jir::repr::Carrier::Baseline,
                            origin: op.origin,
                        })
                    };
                    rewritten_ops.push(Op {
                        result: Some(dst),
                        kind: OpKind::Deref(cur),
                        origin: op.origin,
                    });
                    cur = dst;
                }
            }
        }
        Some(())
    }

    fn rewrite_plain_op(
        &mut self,
        mut op: Op,
        rewritten_ops: &mut Vec<Op>,
        maps: &GraftMaps,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if self.aliases.contains(&Callee(*src)) => {
                return Some(());
            }
            OpKind::Deref(v) if self.aliases.contains(&Callee(*v)) => {
                if self.target.drop_path.is_empty() {
                    if matches!(self.target.drop_root, Root::Value(_)) {
                        return Some(());
                    }
                    let Root::Cell(rc) = self.target.drop_root else {
                        return None;
                    };
                    op.kind = OpKind::CellLoad(rc);
                    if let Some(res) = &mut op.result {
                        maps.values.try_remap(res).ok()?;
                    }
                    rewritten_ops.push(op);
                    return Some(());
                }
                return self.emit_deref_load_plan(op, rewritten_ops, &maps.values);
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable,
            } if self.aliases.contains(&Callee(*v)) => {
                let tail = path.get(1..)?;
                let full_path =
                    rewrite_p0_path_tail(self.target.drop_path, tail, &maps.values).ok()?;
                op.kind = OpKind::BorrowView {
                    root: self.target.drop_root,
                    path: full_path,
                    mutable: *mutable,
                };
                if let Some(res) = &mut op.result {
                    maps.values.try_remap(res).ok()?;
                }
                rewritten_ops.push(op);
                return Some(());
            }
            OpKind::Drop {
                root: Root::Value(v),
                path,
                glue,
            } if self.aliases.contains(&Callee(*v)) => {
                let tail = path.get(1..)?;
                let full_path =
                    rewrite_p0_path_tail(self.target.drop_path, tail, &maps.values).ok()?;
                op.kind = OpKind::Drop {
                    root: self.target.drop_root,
                    path: full_path,
                    glue: *glue,
                };
                if self.is_invoke_site && op_may_throw_under_invoke(&op.kind) {
                    self.needs_invoke_redirect = true;
                }
                rewritten_ops.push(op);
                return Some(());
            }
            OpKind::Call {
                callee: RCallee::Direct { .. },
                args,
                ..
            } if args.iter().any(|v| self.aliases.contains(&Callee(*v))) => {
                let mutable = self.p0_ref_mutable?;
                let arg_val = materialize_p0_call_arg(
                    self.caller,
                    rewritten_ops,
                    self.target.drop_root,
                    self.target.drop_path,
                    self.p0_ty,
                    mutable,
                    op.origin,
                );
                if let Some(res) = &mut op.result {
                    maps.values.try_remap(res).ok()?;
                }
                if let OpKind::Call { args, .. } = &mut op.kind {
                    for arg in args.iter_mut() {
                        *arg = if self.aliases.contains(&Callee(*arg)) {
                            arg_val
                        } else {
                            maps.values.require(Callee(*arg)).ok()?
                        };
                    }
                }
                if self.is_invoke_site && op_may_throw_under_invoke(&op.kind) {
                    self.needs_invoke_redirect = true;
                }
                rewritten_ops.push(op);
                return Some(());
            }
            _ => {}
        }
        remap_op_values(&mut op, &maps.values, &maps.cells).ok()?;
        if self.is_invoke_site && op_may_throw_under_invoke(&op.kind) {
            self.needs_invoke_redirect = true;
        }
        rewritten_ops.push(op);
        Some(())
    }

    fn rewrite_term(
        &mut self,
        callee_bi: usize,
        term: RTerm,
        plain_ops: &mut Vec<Op>,
        maps: &GraftMaps,
    ) -> Option<RTerm> {
        match term {
            RTerm::Invoke {
                mut op,
                mut normal,
                mut unwind,
            } => {
                let raw_unwind_id = Callee(unwind.block);
                let invoke_origin = op.as_op().origin;
                let mut rewrote_p0_op = false;
                let mut remap_p0_call_result = false;
                match op.as_throwing_mut() {
                    ThrowingOpMut::Drop { root, path, .. } => {
                        if let Root::Value(v) = *root {
                            if self.aliases.contains(&Callee(v)) {
                                let tail = path.get(1..)?;
                                let full_path =
                                    rewrite_p0_path_tail(self.target.drop_path, tail, &maps.values)
                                        .ok()?;
                                *root = self.target.drop_root;
                                *path = full_path;
                                rewrote_p0_op = true;
                            }
                        }
                    }
                    ThrowingOpMut::Call {
                        callee: RCallee::Direct { .. },
                        args,
                        ..
                    } if args.iter().any(|v| self.aliases.contains(&Callee(*v))) => {
                        let mutable = self.p0_ref_mutable?;
                        let arg_val = materialize_p0_call_arg(
                            self.caller,
                            plain_ops,
                            self.target.drop_root,
                            self.target.drop_path,
                            self.p0_ty,
                            mutable,
                            invoke_origin,
                        );
                        for arg in args.iter_mut() {
                            *arg = if self.aliases.contains(&Callee(*arg)) {
                                arg_val
                            } else {
                                maps.values.require(Callee(*arg)).ok()?
                            };
                        }
                        rewrote_p0_op = true;
                        remap_p0_call_result = true;
                    }
                    _ => {}
                }
                if remap_p0_call_result {
                    if let Some(res) = op.result_mut() {
                        maps.values.try_remap(res).ok()?;
                    }
                } else if !rewrote_p0_op {
                    remap_invoke_op(&mut op, &maps.values, &maps.cells).ok()?;
                }
                remap_block_target(&mut normal, &maps.values, &maps.blocks).ok()?;
                remap_block_target(&mut unwind, &maps.values, &maps.blocks).ok()?;
                if self.is_invoke_site {
                    self.needs_invoke_redirect = true;
                    if self.noop_rethrow_blocks.contains(&raw_unwind_id) {
                        let mapped_cur =
                            maps.blocks.require(Callee(RBlockId::new(callee_bi))).ok()?;
                        self.callee_invoke_noop_rewrites.push(mapped_cur);
                    }
                    Some(RTerm::Invoke { op, normal, unwind })
                } else if self.noop_rethrow_blocks.contains(&raw_unwind_id) {
                    // Plain caller drop site: a no-op rethrow `Invoke` unwinds straight out.
                    plain_ops.push(op.into_op());
                    Some(RTerm::Goto(normal))
                } else {
                    Some(RTerm::Invoke { op, normal, unwind })
                }
            }
            other => {
                let (remapped, is_rethrow) = remap_term(
                    other,
                    plain_ops,
                    maps,
                    GraftConfig {
                        continuation: self.continuation,
                        pass_return_value: false,
                        invoke_policy: CalleeInvokePolicy::KeepUnwind,
                    },
                )
                .ok()?;
                if self.is_invoke_site && is_rethrow {
                    self.needs_invoke_redirect = true;
                }
                Some(remapped)
            }
        }
    }

    fn graft_blocks(&mut self, callee: Func, maps: &GraftMaps) -> Option<RBlockId> {
        let entry = maps.blocks.require(Callee(RBlockId(0))).ok()?;
        self.caller.blocks.reserve(callee.blocks.len() + 1);
        for (callee_bi, mut source) in callee.blocks.into_iter().enumerate() {
            if callee_bi == 0 {
                source.params.clear();
            } else {
                maps.values.try_remap_slice(&mut source.params).ok()?;
            }
            let mut rewritten_ops = Vec::with_capacity(source.plain_ops.len());
            for op in source.plain_ops {
                self.rewrite_plain_op(op, &mut rewritten_ops, maps)?;
            }
            source.plain_ops = rewritten_ops;
            source.term = self.rewrite_term(callee_bi, source.term, &mut source.plain_ops, maps)?;
            self.caller.blocks.push(source);
        }
        Some(entry)
    }
}

/// Splices a verified small `drop_glue` body over a plain `OpKind::Drop` or `RTerm::Invoke { op:
/// Drop }` site in `caller.blocks[block_id]`, rewriting every use of `p0` directly onto
/// `(drop_root, drop_path)` with zero `RawView`s and checked [`CalleeMap`] remapping.
///
/// Fails closed (rolling back all appended values/cells/blocks atomically) if any callee ID is
/// unmapped or any site invariant fails.
fn try_splice_drop_body(
    caller: &mut Func,
    table: &TypeTable,
    target: DropSpliceTarget<'_>,
    callee: Func,
) -> Option<()> {
    let site_block = caller.blocks.get(target.block_id)?;
    match target.site_kind {
        DropSiteKind::Plain(at) => {
            if at >= site_block.plain_ops.len() {
                return None;
            }
        }
        DropSiteKind::Invoke => {
            if !matches!(site_block.term, RTerm::Invoke { .. }) {
                return None;
            }
        }
    }
    let p0 = *callee.params().first()?;
    let p0_ty = callee.values.get(p0)?.ty;
    let p0_ref_mutable = match table.get(p0_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { mutable, .. }) => Some(*mutable),
        _ => None,
    };
    let aliases: BTreeSet<Callee<ValueId>> = collect_p0_aliases(&callee, p0)
        .into_iter()
        .map(Callee)
        .collect();

    let orig_values = caller.values.len();
    let orig_cells = caller.cells.len();
    let orig_blocks = caller.blocks.len();
    let continuation = RBlockId::new(orig_blocks + callee.blocks.len());
    let noop_rethrow_blocks: BTreeSet<Callee<RBlockId>> = callee
        .blocks
        .iter_enumerated()
        .filter_map(|(id, _)| is_noop_rethrow_block(&callee, id).then_some(Callee(id)))
        .collect();

    let cell_map = append_callee_cells(caller, &callee);
    let block_map = CalleeMap::<RBlockId>::contiguous(callee.blocks.len(), orig_blocks);

    let mut splicer = DropBodySplicer {
        caller,
        target,
        p0_ty,
        p0_ref_mutable,
        aliases,
        noop_rethrow_blocks,
        continuation,
        is_invoke_site: matches!(target.site_kind, DropSiteKind::Invoke),
        needs_invoke_redirect: false,
        callee_invoke_noop_rewrites: Vec::new(),
    };
    let graft_res = splicer.allocate_value_map(&callee).and_then(|val_map| {
        let maps = GraftMaps {
            values: val_map,
            cells: cell_map,
            blocks: block_map,
        };
        splicer.graft_blocks(callee, &maps)
    });
    let needs_invoke_redirect = splicer.needs_invoke_redirect;
    let callee_invoke_noop_rewrites = splicer.callee_invoke_noop_rewrites;

    let Some(entry) = graft_res else {
        caller.values.truncate(orig_values);
        caller.cells.truncate(orig_cells);
        caller.blocks.truncate(orig_blocks);
        return None;
    };

    let (rest, cont_term, invoke_unwind) = match target.site_kind {
        DropSiteKind::Plain(at) => {
            let rest = caller.blocks[target.block_id].plain_ops.split_off(at + 1);
            let _drop_op = caller.blocks[target.block_id].plain_ops.pop()?;
            let old_term = std::mem::replace(
                &mut caller.blocks[target.block_id].term,
                RTerm::Goto(BlockTarget::bare(entry)),
            );
            (rest, old_term, None)
        }
        DropSiteKind::Invoke => {
            let old_term = std::mem::replace(
                &mut caller.blocks[target.block_id].term,
                RTerm::Goto(BlockTarget::bare(entry)),
            );
            let RTerm::Invoke { normal, unwind, .. } = old_term else {
                caller.blocks[target.block_id].term = old_term;
                caller.values.truncate(orig_values);
                caller.cells.truncate(orig_cells);
                caller.blocks.truncate(orig_blocks);
                return None;
            };
            (Vec::new(), RTerm::Goto(normal), Some(unwind))
        }
    };
    let pushed_cont = caller.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: rest,
        term: cont_term,
    });
    debug_assert_eq!(pushed_cont, continuation);

    if let Some(unwind) = invoke_unwind {
        if needs_invoke_redirect {
            redirect_grafted_throws_to_unwind(
                caller,
                entry,
                continuation,
                &unwind,
                InnerInvokeUnwind::ReplaceSelected(&callee_invoke_noop_rewrites),
                op_may_throw_under_invoke,
            );
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, BinaryOp, InlineHint, Signature};
    use mires_object::jir::types::{
        DropKind, EnumMeta, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TypeDescriptor,
    };

    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::jir::repr::{FuncBuilder, PreAbi};
    use crate::jir::semantic::DefinitionId;
    use crate::jir::types::TypeTable;

    const U32: TypeId = TypeId(1);
    const UNIT: TypeId = TypeId(2);
    const GUARD: TypeId = TypeId(3);
    const OUTER: TypeId = TypeId(4);
    const PTR_GUARD: TypeId = TypeId(5);
    const PTR_OUTER: TypeId = TypeId(6);
    const REF_U32: TypeId = TypeId(7);
    const PTR_U32: TypeId = TypeId(8);
    const O: OriginId = OriginId(0);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::default();
        let s_f0 = interns.intern_str("lock");
        let s_guard = interns.intern_str("Guard");
        let s_inner = interns.intern_str("inner");
        let s_outer = interns.intern_str("Outer");
        let align4 = NonZeroU64::new(4).unwrap();
        let align1 = NonZeroU64::new(1).unwrap();

        let t = &mut interns.types;
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        t.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, align1),
            js: base_js(UNIT),
        });
        let mut ref_u32_js = base_js(REF_U32);
        ref_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_u32_js,
        });
        let mut ptr_u32_js = base_js(PTR_U32);
        ptr_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: PTR_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_u32_js,
        });

        let guard_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: REF_U32,
            offset: 0,
        }]);
        let mut guard_js = base_js(GUARD);
        guard_js.is_indirect = true;
        guard_js.needs_clone = true;
        t.insert(TypeDescriptor {
            id: GUARD,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_guard,
                    fields: guard_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: guard_js,
        });

        let outer_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_inner),
            ty: GUARD,
            offset: 0,
        }]);
        let mut outer_js = base_js(OUTER);
        outer_js.is_indirect = true;
        outer_js.needs_clone = true;
        t.insert(TypeDescriptor {
            id: OUTER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: outer_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Structural),
            js: outer_js,
        });

        let mut ptr_guard_js = base_js(PTR_GUARD);
        ptr_guard_js.shape = JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: PTR_GUARD,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: GUARD,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_guard_js,
        });

        let mut ptr_outer_js = base_js(PTR_OUTER);
        ptr_outer_js.shape = JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: PTR_OUTER,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: OUTER,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_outer_js,
        });

        interns
    }

    fn make_item_id(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        }
    }

    fn make_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: args,
            result,
        }
    }

    fn make_link_item(name: &str, interns: Arc<Interns>) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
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
                    .with_kind(ItemKind::Fn),
                interns,
            ),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds multi-function RAII guard drop-inlining fixture enabling PEA"
    )]
    fn collapses_wrapper_and_splices_raii_guard_drop_enabling_pea() {
        let mut interns = test_interns();
        let s_drop_guard = interns.intern_str("core$ptr$drop_glue$guard");
        let s_drop_outer = interns.intern_str("core$ptr$drop_glue$outer");
        let shared = Arc::new(interns);
        let ty_table: &TypeTable = &shared.types;

        // `drop_outer(p: *mut Outer) { Drop((*p).inner, drop_guard) }`
        let drop_outer = {
            let mut b = FuncBuilder::new(make_item_id(100), make_sig(vec![PTR_OUTER], UNIT));
            let p = b.param(PTR_OUTER, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: GUARD,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(101),
                        link_name: s_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // `drop_guard(p: *mut Guard) { *((*p).lock) = *((*p).lock) - 1; }`
        let drop_guard = {
            let mut b = FuncBuilder::new(make_item_id(101), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            let g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
            let lock_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let cur = b.op(FuncBuilder::ENTRY, OpKind::Deref(lock_ref), U32, O);
            let one = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let next = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: cur,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough {
                    ptr: lock_ref,
                    v: next,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // `caller(lock: &mut u32) -> u32 { let g = Guard { lock }; let o = Outer { inner: g }; let v = *o.inner.lock; drop(o); v }`
        let caller = {
            let mut b = FuncBuilder::new(make_item_id(102), make_sig(vec![REF_U32], U32));
            let lock = b.param(REF_U32, O);
            let g = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: GUARD,
                    variant: 0,
                    active_field: None,
                    fields: vec![lock],
                },
                GUARD,
                O,
            );
            let o = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: OUTER,
                    variant: 0,
                    active_field: None,
                    fields: vec![g],
                },
                OUTER,
                O,
            );
            let o_in = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: o,
                    variant: None,
                    field: 0,
                },
                GUARD,
                O,
            );
            let o_lock = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: o_in,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(o_lock), U32, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(o),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(100),
                        link_name: s_drop_outer,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_outer = JsName::new("core$ptr$drop_glue$outer".to_owned());
        let n_guard = JsName::new("core$ptr$drop_glue$guard".to_owned());
        let n_caller = JsName::new("caller".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_outer.clone(),
            make_link_item(n_outer.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_guard.clone(),
            make_link_item(n_guard.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_caller.clone(),
            make_link_item(n_caller.as_str(), Arc::clone(&shared)),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(n_outer.clone(), Ok(drop_outer));
        funcs.insert(n_guard.clone(), Ok(drop_guard));
        funcs.insert(n_caller.clone(), Ok(caller));

        let live: BTreeSet<JsName> = [n_outer, n_guard, n_caller.clone()].into_iter().collect();

        // 1. In size mode (`speed = false`): collapses `drop_outer` wrapper -> `Drop(o.inner, drop_guard)`.
        let mut table_size = table.clone();
        let mut funcs_size = funcs.clone();
        let mod_size = run(&mut table_size, &mut funcs_size, &live, false);
        assert!(mod_size.contains(&n_caller));
        let f_size = funcs_size
            .get(&n_caller)
            .unwrap()
            .as_ref()
            .unwrap()
            .as_func();
        assert!(f_size.blocks[RBlockId(0)].plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Drop { path, glue: DropGlue::Direct(t), .. }
                    if path.len() == 1 && t.link_name == s_drop_guard
            )
        }));

        // 2. Direct Guard drop in speed mode (`speed = true`): splices `drop_guard` AND enables PEA
        //    to scalarize `Guard` completely!
        let caller_direct = {
            let mut b = FuncBuilder::new(make_item_id(103), make_sig(vec![REF_U32], U32));
            let lock = b.param(REF_U32, O);
            let g = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: GUARD,
                    variant: 0,
                    active_field: None,
                    fields: vec![lock],
                },
                GUARD,
                O,
            );
            let g_lock = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(g_lock), U32, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(101),
                        link_name: s_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };
        let n_direct = JsName::new("caller_direct".to_owned());
        table.insert(
            n_direct.clone(),
            make_link_item(n_direct.as_str(), Arc::clone(&shared)),
        );
        funcs.insert(n_direct.clone(), Ok(caller_direct));
        let mut live2 = live;
        live2.insert(n_direct.clone());

        let mod_speed = run(&mut table, &mut funcs, &live2, true);
        assert!(mod_speed.contains(&n_direct));
        let mut f_direct = funcs
            .get(&n_direct)
            .unwrap()
            .as_ref()
            .unwrap()
            .as_func()
            .clone();
        assert!(
            !f_direct.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Drop { .. }))),
            "spliced RAII guard drop should remove OpKind::Drop"
        );
        // Run PEA right after: `Guard` aggregate must disappear completely!
        let pea_stats = crate::opt::partial_escape::run(&mut f_direct, ty_table);
        f_direct
            .verify(ty_table)
            .expect("post-drop-inline+PEA verifies");
        assert_eq!(
            pea_stats.scalarized, 1,
            "Guard should be scalarized away after drop_inline"
        );
        assert!(
            !f_direct.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. }))),
            "Guard Aggregate allocation must vanish completely"
        );
    }

    #[test]
    fn refuses_self_recursive_or_escaping_p0_drop_glue() {
        let mut interns = test_interns();
        let s_rec = interns.intern_str("core$ptr$drop_glue$rec");
        let shared = Arc::new(interns);
        let ty_table: &TypeTable = &shared.types;

        // Self-recursive drop must NOT be classified as eligible.
        let rec_drop = {
            let mut b = FuncBuilder::new(make_item_id(200), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(200),
                        link_name: s_rec,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let empty_table = BTreeMap::new();
        assert!(classify_drop_callee(
            &JsName::new(s_rec.0.to_string()),
            &rec_drop,
            &shared,
            &empty_table,
            true
        )
        .is_some());
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$rec".to_owned()),
                &rec_drop,
                &shared,
                &empty_table,
                true
            )
            .is_none(),
            "self-recursive drop_glue must be rejected"
        );

        // `p0` escaping into `RawView` must be rejected.
        let raw_drop = {
            let mut b = FuncBuilder::new(make_item_id(201), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            let _rv = b.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: REF_U32,
                        },
                    ],
                    mutable: true,
                },
                PTR_U32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let _ = ty_table;
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$raw".to_owned()),
                &raw_drop,
                &shared,
                &empty_table,
                true
            )
            .is_none(),
            "drop_glue exposing RawView on p0 must be rejected"
        );
    }

    const XCRATE_INTERNAL_CELL: TypeId = TypeId(40);
    const XCRATE_REF_INTERNAL_CELL: TypeId = TypeId(41);

    fn build_xcrate_callee_fixture() -> (Arc<Interns>, VerifiedFunc<PreAbi>) {
        let align4 = NonZeroU64::new(4).unwrap();
        // Callee crate has `XCRATE_INTERNAL_CELL` and `XCRATE_REF_INTERNAL_CELL` missing from
        // caller's TypeTable, plus extra padding strings so StrId indices differ across universes.
        let mut callee_interns = test_interns();
        let _pad = callee_interns.intern_str("different_crate_pad_str");
        let s_cell_name = callee_interns.intern_str("UnsafeCell");
        let s_cell_val = callee_interns.intern_str("value");
        let s_callee_helper = callee_interns.intern_str("std$sync$cold_wake");
        let cell_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_cell_val),
            ty: U32,
            offset: 0,
        }]);
        let mut cell_js = base_js(XCRATE_INTERNAL_CELL);
        cell_js.is_indirect = true;
        cell_js.needs_clone = true;
        callee_interns.types.insert(TypeDescriptor {
            id: XCRATE_INTERNAL_CELL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 40,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell_name,
                    fields: cell_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: cell_js,
        });
        let mut ref_cell_js = base_js(XCRATE_REF_INTERNAL_CELL);
        ref_cell_js.shape = JsShape::Pointer(PointerForm::Slot);
        callee_interns.types.insert(TypeDescriptor {
            id: XCRATE_REF_INTERNAL_CELL,
            name: None,
            kind: TypeKind::Reference {
                pointee: XCRATE_INTERNAL_CELL,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_cell_js,
        });
        let callee_arc = Arc::new(callee_interns);

        // Cross-crate `drop_guard` references `XCRATE_INTERNAL_CELL` and
        // `XCRATE_REF_INTERNAL_CELL` (absent in caller) plus calls a helper in a cold branch.
        let mut b = FuncBuilder::new(make_item_id(301), make_sig(vec![PTR_GUARD], UNIT));
        let p = b.param(PTR_GUARD, O);
        let g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
        let lock_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: g,
                variant: None,
                field: 0,
            },
            REF_U32,
            O,
        );
        let cell_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: crate::jir::semantic::CastKind::Transmute,
                v: lock_ref,
                from: REF_U32,
                to: XCRATE_REF_INTERNAL_CELL,
            },
            XCRATE_REF_INTERNAL_CELL,
            O,
        );
        let u32_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(cell_ref),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            REF_U32,
            O,
        );
        let cur = b.op(FuncBuilder::ENTRY, OpKind::Deref(u32_ref), U32, O);
        let one = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: cur,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: u32_ref,
                v: next,
            },
            O,
        );
        let bb_wake = b.block();
        let bb_done = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: next,
                scrut_ty: U32,
                cases: vec![crate::jir::repr::SwitchCase::bare(0, bb_wake)],
                default: BlockTarget::bare(bb_done),
            },
        );
        b.effect(
            bb_wake,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: make_item_id(399),
                    link_name: s_callee_helper,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: crate::jir::semantic::CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(bb_wake, RTerm::Goto(BlockTarget::bare(bb_done)));
        b.terminate(bb_done, RTerm::Return(None));
        let drop_guard = b
            .finish()
            .into_verified::<PreAbi>(&callee_arc.types)
            .unwrap();
        (callee_arc, drop_guard)
    }

    #[test]
    fn cross_crate_tier_b_imports_missing_internal_types_and_rejects_conflicts() {
        let mut caller_interns = test_interns();
        let s_caller_drop_guard = caller_interns.intern_str("core$ptr$drop_glue$guard_xcrate");
        let caller_arc = Arc::new(caller_interns);
        let (callee_arc, drop_guard) = build_xcrate_callee_fixture();

        let caller = {
            let mut b = FuncBuilder::new(make_item_id(302), make_sig(vec![REF_U32], U32));
            let lock = b.param(REF_U32, O);
            let g = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: GUARD,
                    variant: 0,
                    active_field: None,
                    fields: vec![lock],
                },
                GUARD,
                O,
            );
            let g_lock = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(g_lock), U32, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(301),
                        link_name: s_caller_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            b.finish()
                .into_verified::<PreAbi>(&caller_arc.types)
                .unwrap()
        };

        let n_guard = JsName::new("core$ptr$drop_glue$guard_xcrate".to_owned());
        let n_caller = JsName::new("xcrate_caller".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            n_guard.clone(),
            make_link_item(n_guard.as_str(), Arc::clone(&callee_arc)),
        );
        table.insert(
            n_caller.clone(),
            make_link_item(n_caller.as_str(), Arc::clone(&caller_arc)),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(n_guard.clone(), Ok(drop_guard));
        funcs.insert(n_caller.clone(), Ok(caller));
        let live: BTreeSet<JsName> = [n_guard.clone(), n_caller.clone()].into_iter().collect();

        assert!(caller_arc.ty(XCRATE_INTERNAL_CELL).is_none());
        let modified = run(&mut table, &mut funcs, &live, true);
        assert!(
            modified.contains(&n_caller),
            "cross-crate Tier-B drop_glue with missing internal types must splice"
        );
        let updated_interns = table[&n_caller].jir.interns().unwrap();
        assert!(updated_interns.ty(XCRATE_INTERNAL_CELL).is_some());
        assert!(updated_interns.ty(XCRATE_REF_INTERNAL_CELL).is_some());
        assert!(updated_interns.str_id("std$sync$cold_wake").is_some());

        let mut f_caller = funcs[&n_caller].as_ref().unwrap().as_func().clone();
        f_caller
            .verify(&updated_interns.types)
            .expect("cross-crate spliced caller must verify against updated TypeTable");
        assert!(
            !f_caller
                .blocks
                .iter()
                .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Drop { .. }))),
            "OpKind::Drop must be eliminated after cross-crate splice"
        );

        let pea_stats = crate::opt::partial_escape::run(&mut f_caller, &updated_interns.types);
        f_caller
            .verify(&updated_interns.types)
            .expect("PEA after cross-crate drop splice verifies");
        assert_eq!(pea_stats.scalarized, 1, "Guard must scalarize after splice");

        // Negative: conflicting TypeDescriptor under the same TypeId must fail closed.
        let mut bad_caller_interns = (*caller_arc).clone();
        bad_caller_interns.types.insert(TypeDescriptor {
            id: XCRATE_INTERNAL_CELL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: base_js(XCRATE_INTERNAL_CELL),
        });
        let bad_arc = Arc::new(bad_caller_interns);
        let mut bad_table = BTreeMap::new();
        bad_table.insert(
            n_guard.clone(),
            make_link_item(n_guard.as_str(), Arc::clone(&callee_arc)),
        );
        bad_table.insert(
            n_caller.clone(),
            make_link_item(n_caller.as_str(), Arc::clone(&bad_arc)),
        );
        let mut bad_funcs = BTreeMap::new();
        bad_funcs.insert(
            n_guard.clone(),
            Ok(funcs[&n_guard].as_ref().unwrap().clone()),
        );
        let orig_caller = {
            let mut b = FuncBuilder::new(make_item_id(303), make_sig(vec![REF_U32], U32));
            let lock = b.param(REF_U32, O);
            let g = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: GUARD,
                    variant: 0,
                    active_field: None,
                    fields: vec![lock],
                },
                GUARD,
                O,
            );
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(lock), U32, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(301),
                        link_name: s_caller_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            b.finish().into_verified::<PreAbi>(&bad_arc.types).unwrap()
        };
        bad_funcs.insert(n_caller.clone(), Ok(orig_caller));
        let bad_mod = run(&mut bad_table, &mut bad_funcs, &live, true);
        assert!(
            !bad_mod.contains(&n_caller),
            "conflicting TypeDescriptor across crates must fail closed and roll back"
        );
    }

    #[test]
    fn splices_two_way_switch_option_drop_and_invoke_drop_site() {
        use mires_object::jir::types::{EnumTagLayout, VariantDescriptor, WireEnumRepr};

        const U8: TypeId = TypeId(50);
        const OPT_GUARD: TypeId = TypeId(51);
        const PTR_OPT_GUARD: TypeId = TypeId(52);

        let align4 = NonZeroU64::new(4).unwrap();
        let align1 = NonZeroU64::new(1).unwrap();
        let mut interns = test_interns();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_drop_guard = interns.intern_str("core$ptr$drop_glue$guard_opt");
        let s_drop_opt = interns.intern_str("core$ptr$drop_glue$opt_guard");
        let s_cold_panic = interns.intern_str("core$panicking$cold");

        let mut u8_js = base_js(U8);
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        interns.types.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, align1),
            js: u8_js,
        });
        let mut opt_js = base_js(OPT_GUARD);
        opt_js.is_indirect = true;
        opt_js.needs_clone = true;
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(TypeDescriptor {
            id: OPT_GUARD,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 51,
                },
                args: vec![GUARD],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: GUARD,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4).with_drop(DropKind::Structural),
            js: opt_js,
        });
        let mut ptr_opt_js = base_js(PTR_OPT_GUARD);
        ptr_opt_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: PTR_OPT_GUARD,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: OPT_GUARD,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_opt_js,
        });
        let shared = Arc::new(interns);
        let ty_table = &shared.types;

        // `drop_guard` has a throwing cold call so splicing at an `RTerm::Invoke` site must wrap
        // it into an `RTerm::Invoke` wired to the caller's unwind pad.
        let drop_guard = {
            let mut b = FuncBuilder::new(make_item_id(401), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            let g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
            let lock_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let cur = b.op(FuncBuilder::ENTRY, OpKind::Deref(lock_ref), U32, O);
            let bb_cold = b.block();
            let bb_ok = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: cur,
                    scrut_ty: U32,
                    cases: vec![crate::jir::repr::SwitchCase::bare(0, bb_cold)],
                    default: BlockTarget::bare(bb_ok),
                },
            );
            b.effect(
                bb_cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item_id(499),
                        link_name: s_cold_panic,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: crate::jir::semantic::CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(bb_cold, RTerm::Goto(BlockTarget::bare(bb_ok)));
            b.terminate(bb_ok, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // 2-way `Switch` drop glue for `Option<Guard>`:
        // `bb0: d = Discriminant(*p); switch(d) { 1 => drop((*p as Some).0, drop_guard), _ => ret }`
        let drop_opt = {
            let mut b = FuncBuilder::new(make_item_id(402), make_sig(vec![PTR_OPT_GUARD], UNIT));
            let p = b.param(PTR_OPT_GUARD, O);
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), OPT_GUARD, O);
            let discr = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(val), U8, O);
            let bb_some = b.block();
            let bb_none = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: U8,
                    cases: vec![crate::jir::repr::SwitchCase::bare(1, bb_some)],
                    default: BlockTarget::bare(bb_none),
                },
            );
            b.effect(
                bb_some,
                OpKind::Drop {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: GUARD,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(401),
                        link_name: s_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(bb_some, RTerm::Return(None));
            b.terminate(bb_none, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // Caller drops `opt: Option<Guard>` via `RTerm::Invoke { op: Drop, normal, unwind }`!
        let caller = {
            let mut b = FuncBuilder::new(make_item_id(403), make_sig(vec![OPT_GUARD], UNIT));
            let opt = b.param(OPT_GUARD, O);
            let bb_normal = b.block();
            let bb_unwind = b.block();
            b.invoke_effect(
                FuncBuilder::ENTRY,
                crate::jir::repr::ThrowingOpKind::Drop {
                    root: Root::Value(opt),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(402),
                        link_name: s_drop_opt,
                    }),
                },
                O,
                BlockTarget::bare(bb_normal),
                BlockTarget::bare(bb_unwind),
            );
            b.terminate(bb_normal, RTerm::Return(None));
            b.terminate(bb_unwind, RTerm::Throw(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_guard = JsName::new("core$ptr$drop_glue$guard_opt".to_owned());
        let n_opt = JsName::new("core$ptr$drop_glue$opt_guard".to_owned());
        let n_caller = JsName::new("invoke_opt_caller".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_guard.clone(),
            make_link_item(n_guard.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_opt.clone(),
            make_link_item(n_opt.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_caller.clone(),
            make_link_item(n_caller.as_str(), Arc::clone(&shared)),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(n_guard.clone(), Ok(drop_guard));
        funcs.insert(n_opt.clone(), Ok(drop_opt));
        funcs.insert(n_caller.clone(), Ok(caller));
        let live: BTreeSet<JsName> = [n_guard, n_opt, n_caller.clone()].into_iter().collect();

        let modified = run(&mut table, &mut funcs, &live, true);
        assert!(modified.contains(&n_caller));
        let f_caller = funcs[&n_caller].as_ref().unwrap().as_func();
        f_caller
            .verify(ty_table)
            .expect("spliced Option<Guard> Invoke drop must pass full SSA + EH verification");
        assert!(
            !f_caller
                .blocks
                .iter()
                .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Drop { .. }))),
            "both Option<Guard> 2-way switch and inner Guard drop must splice across rounds"
        );
        assert!(
            f_caller.blocks.iter().any(|b| matches!(
                &b.term,
                RTerm::Invoke { op, .. } if matches!(op.as_op().kind, OpKind::Call { .. })
            )),
            "callee Call inside spliced Invoke drop must remain unwind-protected via RTerm::Invoke"
        );
    }

    #[test]
    fn tier_a_collapses_six_field_wrapper_drops() {
        const SIX: TypeId = TypeId(60);
        const PTR_SIX: TypeId = TypeId(61);
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = test_interns();
        let s_six = interns.intern_str("SixFields");
        let s_drop_guard = interns.intern_str("core$ptr$drop_glue$guard_six");
        let s_drop_six = interns.intern_str("core$ptr$drop_glue$six");
        let fields = IndexVec::from(
            (0..6u32)
                .map(|i| FieldDescriptor {
                    key: FieldKey::Index(i),
                    ty: GUARD,
                    offset: u64::from(i) * 4,
                })
                .collect::<Vec<_>>(),
        );
        let mut six_js = base_js(SIX);
        six_js.is_indirect = true;
        six_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: SIX,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 60,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_six,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align4).with_drop(DropKind::Structural),
            js: six_js,
        });
        let mut ptr_six_js = base_js(PTR_SIX);
        ptr_six_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: PTR_SIX,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: SIX,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_six_js,
        });
        let shared = Arc::new(interns);
        let ty_table = &shared.types;

        let drop_six = {
            let mut b = FuncBuilder::new(make_item_id(501), make_sig(vec![PTR_SIX], UNIT));
            let p = b.param(PTR_SIX, O);
            for i in 0..6u32 {
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Drop {
                        root: Root::Value(p),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: i,
                                ty: GUARD,
                            },
                        ],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: make_item_id(502),
                            link_name: s_drop_guard,
                        }),
                    },
                    O,
                );
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };
        let caller = {
            let mut b = FuncBuilder::new(make_item_id(503), make_sig(vec![SIX], UNIT));
            let x = b.param(SIX, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(x),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(501),
                        link_name: s_drop_six,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_six = JsName::new("core$ptr$drop_glue$six".to_owned());
        let n_caller = JsName::new("caller_six".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            n_six.clone(),
            make_link_item(n_six.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_caller.clone(),
            make_link_item(n_caller.as_str(), Arc::clone(&shared)),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(n_six.clone(), Ok(drop_six));
        funcs.insert(n_caller.clone(), Ok(caller));
        let live: BTreeSet<JsName> = [n_six, n_caller.clone()].into_iter().collect();

        let modified = run(&mut table, &mut funcs, &live, false);
        assert!(modified.contains(&n_caller));
        let f_caller = funcs[&n_caller].as_ref().unwrap().as_func();
        let drop_count = f_caller.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Drop {
                        glue: DropGlue::Direct(t),
                        ..
                    } if t.link_name == s_drop_guard
                )
            })
            .count();
        assert_eq!(drop_count, 6, "Tier A must expand 6-field wrapper drops");
    }

    #[test]
    fn refuses_box_and_alloc_or_layout_intrinsic_drop_glues() {
        use mires_object::jir::types::TransparentField;

        const BOX_U32: TypeId = TypeId(70);
        const REF_BOX_U32: TypeId = TypeId(71);
        const REF_GUARD: TypeId = TypeId(72);

        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = test_interns();
        let s_box = interns.intern_str("Box");
        let s_ptr = interns.intern_str("ptr");
        let s_dealloc_raw = interns.intern_str("alloc$alloc$mires_typed_dealloc_raw");
        let s_size_of_val = interns.intern_str("size_of_val");
        let s_align_of_val = interns.intern_str("align_of_val");
        let s_helper = interns.intern_str("user$drop_slow");

        let box_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: PTR_U32,
            offset: 0,
        }]);
        interns.types.insert(TypeDescriptor {
            id: BOX_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 70,
                },
                args: vec![U32],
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
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: PTR_U32,
                }),
                peeled: PTR_U32,
                ..base_js(BOX_U32)
            },
        });
        let mut ref_box_js = base_js(REF_BOX_U32);
        ref_box_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: REF_BOX_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: BOX_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_box_js,
        });
        interns.types.insert(TypeDescriptor {
            id: REF_GUARD,
            name: None,
            kind: TypeKind::Reference {
                pointee: GUARD,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: base_js(REF_GUARD),
        });
        let shared = Arc::new(interns);
        let empty_table = BTreeMap::new();

        // 1. `CallSemantic::Standard(StandardOperation::TypedDeallocRaw)` must be rejected.
        let dealloc_raw_dg = {
            let mut b = FuncBuilder::new(make_item_id(601), make_sig(vec![REF_GUARD], UNIT));
            let p = b.param(REF_GUARD, O);
            let g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item_id(699),
                        link_name: s_dealloc_raw,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$dealloc_raw".to_owned()),
                &dealloc_raw_dg,
                &shared,
                &empty_table,
                true,
            )
            .is_none(),
            "drop_glue calling StandardOperation::TypedDeallocRaw must be rejected"
        );

        // 2. `Intrinsic("size_of_val")` and `Intrinsic("align_of_val")` must be rejected.
        for (idx, intr_name) in [(602u64, s_size_of_val), (603u64, s_align_of_val)] {
            let layout_dg = {
                let mut b = FuncBuilder::new(make_item_id(idx), make_sig(vec![REF_GUARD], UNIT));
                let p = b.param(REF_GUARD, O);
                let g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: g,
                        variant: None,
                        field: 0,
                    },
                    REF_U32,
                    O,
                );
                let _sz = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_name,
                        types: vec![U32],
                        fallback: None,
                        args: vec![r],
                        track_caller: CallerLocation::None,
                    },
                    U32,
                    O,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                b.finish()
            };
            assert!(
                classify_drop_callee(
                    &JsName::new(format!("core$ptr$drop_glue$layout_{idx}")),
                    &layout_dg,
                    &shared,
                    &empty_table,
                    true,
                )
                .is_none(),
                "drop_glue calling size_of_val/align_of_val must be rejected"
            );
        }

        // 3. Global `Box<T, Global>` drop_glue must be rejected by Tier B even without alloc calls.
        let box_dg = {
            let mut b = FuncBuilder::new(make_item_id(604), make_sig(vec![REF_BOX_U32], UNIT));
            let p = b.param(REF_BOX_U32, O);
            let bv = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), BOX_U32, O);
            let _ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: bv,
                    variant: None,
                    field: 0,
                },
                PTR_U32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$global_box".to_owned()),
                &box_dg,
                &shared,
                &empty_table,
                true,
            )
            .is_none(),
            "global Box drop_glue must stay standalone and never Tier-B splice"
        );

        // 4. Passing a RawPointer-typed `p0` directly to `Call` must fail closed.
        let raw_p0_call = {
            let mut b = FuncBuilder::new(make_item_id(605), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item_id(698),
                        link_name: s_helper,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$raw_p0_call".to_owned()),
                &raw_p0_call,
                &shared,
                &empty_table,
                true,
            )
            .is_none(),
            "passing RawPointer p0 to Direct Call must fail closed"
        );

        // 5. Reading `Deref(p0)` AFTER a mutable `Call(helper, [p0])` must fail closed.
        let post_mut_deref = {
            let mut b = FuncBuilder::new(make_item_id(606), make_sig(vec![REF_GUARD], UNIT));
            let p = b.param(REF_GUARD, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item_id(698),
                        link_name: s_helper,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let _g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$post_mut_deref".to_owned()),
                &post_mut_deref,
                &shared,
                &empty_table,
                true,
            )
            .is_none(),
            "Deref(p0) after mutable Call(p0) must fail closed"
        );
    }

    const TEST_ARC_TY: TypeId = TypeId(80);
    const TEST_REF_ARC: TypeId = TypeId(81);
    const TEST_ARC_HOLDER: TypeId = TypeId(82);

    struct ArcDropTestFixture {
        shared: Arc<Interns>,
        s_drop_arc: StrId,
        s_drop_arc_inv: StrId,
        s_drop_slow: StrId,
    }

    impl ArcDropTestFixture {
        fn new() -> Self {
            use mires_object::jir::types::TransparentField;

            let align4 = NonZeroU64::new(4).unwrap();
            let mut interns = test_interns();
            let s_arc = interns.intern_str("Arc");
            let s_ptr = interns.intern_str("ptr");
            let s_holder = interns.intern_str("Holder");
            let s_inner = interns.intern_str("inner");
            let s_drop_arc = interns.intern_str("core$ptr$drop_glue$arc_like");
            let s_drop_arc_inv = interns.intern_str("core$ptr$drop_glue$arc_like_inv");
            let s_drop_slow = interns.intern_str("alloc$rcs$arc$drop_slow");

            let arc_fields = IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Name(s_ptr),
                ty: REF_U32,
                offset: 0,
            }]);
            interns.types.insert(TypeDescriptor {
                id: TEST_ARC_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 80,
                    },
                    args: vec![U32],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_arc,
                        fields: arc_fields,
                        meta: StructMeta {
                            candidate: StructCandidate::Arc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
                js: JsFacts {
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: REF_U32,
                    }),
                    peeled: REF_U32,
                    ..base_js(TEST_ARC_TY)
                },
            });
            let mut ref_arc_js = base_js(TEST_REF_ARC);
            ref_arc_js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id: TEST_REF_ARC,
                name: None,
                kind: TypeKind::Reference {
                    pointee: TEST_ARC_TY,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: ref_arc_js,
            });
            let holder_fields = IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Name(s_inner),
                ty: TEST_ARC_TY,
                offset: 0,
            }]);
            let mut holder_js = base_js(TEST_ARC_HOLDER);
            holder_js.is_indirect = true;
            holder_js.needs_clone = true;
            interns.types.insert(TypeDescriptor {
                id: TEST_ARC_HOLDER,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 82,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_holder,
                        fields: holder_fields,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Structural),
                js: holder_js,
            });
            Self {
                shared: Arc::new(interns),
                s_drop_arc,
                s_drop_arc_inv,
                s_drop_slow,
            }
        }

        // Mirrors sized `Arc<T>::drop` (`bb0: Goto(bb1)` -> `bb1: Deref(p0)` + strong dec + `Switch`
        // -> cold `bb2: Call(drop_slow, [p0])` -> `bb3: Return`).
        fn build_drop_arc(&self, item_hash: u64, invoke_slow: bool) -> VerifiedFunc<PreAbi> {
            let mut b =
                FuncBuilder::new(make_item_id(item_hash), make_sig(vec![TEST_REF_ARC], UNIT));
            let p0 = b.param(TEST_REF_ARC, O);
            let bb_body = b.block();
            let bb_slow = b.block();
            let bb_ret = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_body)));

            let arc_val = b.op(bb_body, OpKind::Deref(p0), TEST_ARC_TY, O);
            let strong_ref = b.op(
                bb_body,
                OpKind::Field {
                    base: arc_val,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let old = b.op(bb_body, OpKind::Deref(strong_ref), U32, O);
            let one = b.op(
                bb_body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let next = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: old,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                bb_body,
                OpKind::StoreThrough {
                    ptr: strong_ref,
                    v: next,
                },
                O,
            );
            b.terminate(
                bb_body,
                RTerm::Switch {
                    scrut: old,
                    scrut_ty: U32,
                    cases: vec![crate::jir::repr::SwitchCase::bare(1, bb_slow)],
                    default: BlockTarget::bare(bb_ret),
                },
            );

            let p0_alias = b.op(bb_slow, OpKind::Copy(p0), TEST_REF_ARC, O);
            if invoke_slow {
                let bb_unw = b.block();
                let bb_slow_ok = b.block();
                b.invoke_effect(
                    bb_slow,
                    crate::jir::repr::ThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: make_item_id(799),
                            link_name: self.s_drop_slow,
                        },
                        args: vec![p0_alias],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                    BlockTarget::bare(bb_slow_ok),
                    BlockTarget::bare(bb_unw),
                );
                b.terminate(bb_slow_ok, RTerm::Goto(BlockTarget::bare(bb_ret)));
                b.terminate(bb_unw, RTerm::Throw(None));
            } else {
                b.effect(
                    bb_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: make_item_id(799),
                            link_name: self.s_drop_slow,
                        },
                        args: vec![p0_alias],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
                b.terminate(bb_slow, RTerm::Goto(BlockTarget::bare(bb_ret)));
            }
            b.terminate(bb_ret, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&self.shared.types)
                .unwrap()
        }
    }

    #[test]
    fn splices_arc_like_drop_glue_with_cold_direct_call_taking_p0() {
        let fx = ArcDropTestFixture::new();
        let ty_table = &fx.shared.types;

        // Caller 1: drops a local `ArcLike` stored in a `Cell`.
        let caller_cell = {
            let mut b = FuncBuilder::new(make_item_id(703), make_sig(vec![TEST_ARC_TY], UNIT));
            let arg = b.param(TEST_ARC_TY, O);
            let cell = b.cell(TEST_ARC_TY, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: arg }, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(701),
                        link_name: fx.s_drop_arc,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // Caller 2: drops `holder.inner` via struct field projection.
        let caller_field = {
            let mut b = FuncBuilder::new(make_item_id(704), make_sig(vec![TEST_ARC_HOLDER], UNIT));
            let h = b.param(TEST_ARC_HOLDER, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(h),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: TEST_ARC_TY,
                    }],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(701),
                        link_name: fx.s_drop_arc,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // Caller 3: unwind-protected `RTerm::Invoke { op: Drop }` targeting invoke-bearing `Arc::drop`.
        let caller_invoke = {
            let mut b = FuncBuilder::new(make_item_id(705), make_sig(vec![TEST_ARC_HOLDER], UNIT));
            let h = b.param(TEST_ARC_HOLDER, O);
            let bb_ok = b.block();
            let bb_unw = b.block();
            b.invoke_effect(
                FuncBuilder::ENTRY,
                crate::jir::repr::ThrowingOpKind::Drop {
                    root: Root::Value(h),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: TEST_ARC_TY,
                    }],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(702),
                        link_name: fx.s_drop_arc_inv,
                    }),
                },
                O,
                BlockTarget::bare(bb_ok),
                BlockTarget::bare(bb_unw),
            );
            b.terminate(bb_ok, RTerm::Return(None));
            b.terminate(bb_unw, RTerm::Throw(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_drop_arc = JsName::new("core$ptr$drop_glue$arc_like".to_owned());
        let n_drop_arc_inv = JsName::new("core$ptr$drop_glue$arc_like_inv".to_owned());
        let n_cell = JsName::new("caller_arc_cell".to_owned());
        let n_field = JsName::new("caller_arc_field".to_owned());
        let n_invoke = JsName::new("caller_arc_invoke".to_owned());

        let mut table = BTreeMap::new();
        for name in [&n_drop_arc, &n_drop_arc_inv, &n_cell, &n_field, &n_invoke] {
            table.insert(
                name.clone(),
                make_link_item(name.as_str(), Arc::clone(&fx.shared)),
            );
        }
        let mut funcs = BTreeMap::new();
        funcs.insert(n_drop_arc.clone(), Ok(fx.build_drop_arc(701, false)));
        funcs.insert(n_drop_arc_inv.clone(), Ok(fx.build_drop_arc(702, true)));
        funcs.insert(n_cell.clone(), Ok(caller_cell));
        funcs.insert(n_field.clone(), Ok(caller_field));
        funcs.insert(n_invoke.clone(), Ok(caller_invoke));
        let live: BTreeSet<JsName> = [
            n_drop_arc,
            n_drop_arc_inv,
            n_cell.clone(),
            n_field.clone(),
            n_invoke.clone(),
        ]
        .into_iter()
        .collect();

        let modified = run(&mut table, &mut funcs, &live, true);
        for caller_name in [&n_cell, &n_field, &n_invoke] {
            assert!(
                modified.contains(caller_name),
                "{caller_name} must splice Arc::drop fast path"
            );
            let f = funcs[caller_name].as_ref().unwrap().as_func();
            f.verify(ty_table)
                .expect("spliced Arc::drop caller must pass full SSA verification");
            assert!(
                !f.blocks
                    .iter()
                    .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Drop { .. }))),
                "{caller_name}: OpKind::Drop must be eliminated"
            );
            assert!(
                !f.blocks.iter().any(|b| b
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::RawView { .. }))),
                "{caller_name}: splicing Arc::drop must not introduce any RawView"
            );
            // BorrowView must be materialized ONLY in the cold block containing `drop_slow`,
            // never in entry/hot blocks!
            let borrow_blocks: Vec<RBlockId> = f
                .blocks
                .iter_enumerated()
                .filter_map(|(bid, b)| {
                    b.plain_ops
                        .iter()
                        .any(|op| {
                            matches!(op.kind, OpKind::BorrowView { mutable: true, .. })
                                && op.result.is_some_and(|r| f.values[r].ty == TEST_REF_ARC)
                        })
                        .then_some(bid)
                })
                .collect();
            assert_eq!(
                borrow_blocks.len(),
                1,
                "{caller_name}: expected exactly one cold BorrowView for drop_slow"
            );
            let cold_block = &f.blocks[borrow_blocks[0]];
            assert!(
                cold_block.all_ops().any(|op| matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } if *link_name == fx.s_drop_slow && args.len() == 1
                )),
                "{caller_name}: BorrowView must live in the same cold block as Call(drop_slow)"
            );
        }
        let f_inv = funcs[&n_invoke].as_ref().unwrap().as_func();
        assert!(
            f_inv.blocks.iter().any(|b| matches!(
                &b.term,
                RTerm::Invoke { op, .. } if matches!(
                    &op.as_op().kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } if *link_name == fx.s_drop_slow
                )
            )),
            "Invoke-site Arc::drop must keep drop_slow inside RTerm::Invoke"
        );
    }

    fn make_link_item_with_semantic(
        name: &str,
        debug_path: &str,
        semantic: BodySemantic,
        interns: Arc<Interns>,
    ) -> LinkItem {
        let body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: make_item_id(1),
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic,
                signature: make_sig(Vec::new(), UNIT),
            });
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(body.item()),
        )
        .with_kind(ItemKind::Fn);
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: String::new(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(StrId(0)),
                interns,
            ),
        }
    }

    struct ContainerDropTestFixture {
        interns: Arc<Interns>,
        s_raw_vec_dg: StrId,
        s_splicable_dg: StrId,
        s_raw_vec_dealloc: StrId,
        s_vec_drop_impl: StrId,
        s_ordinary_helper: StrId,
    }

    const TEST_RAW_VEC: TypeId = TypeId(90);
    const TEST_REF_RAW_VEC: TypeId = TypeId(91);
    const TEST_PTR_RAW_VEC: TypeId = TypeId(92);
    const TEST_VEC_GUARD: TypeId = TypeId(93);
    const TEST_PTR_VEC_GUARD: TypeId = TypeId(94);
    const TEST_REF_VEC_GUARD: TypeId = TypeId(95);
    const TEST_STRING_TY: TypeId = TypeId(96);
    const TEST_WRAPPER_TY: TypeId = TypeId(97);

    fn build_container_drop_test_fixture() -> ContainerDropTestFixture {
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = test_interns();
        let s_raw_vec = interns.intern_str("RawVec");
        let s_ptr = interns.intern_str("ptr");
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_string = interns.intern_str("String");
        let s_vec_field = interns.intern_str("vec");
        let s_wrapper = interns.intern_str("OrdinaryWrapper");
        let s_field = interns.intern_str("f");

        let s_raw_vec_dg = interns.intern_str("core$ptr$drop_in_place$alloc$raw_vec$RawVec$guard");
        let s_splicable_dg = interns.intern_str("core$ptr$drop_glue$generic_field");
        let s_raw_vec_dealloc = interns.intern_str("alloc$raw_vec$impl_8_deallocate$h1");
        let s_vec_drop_impl = interns.intern_str("alloc$vec$Vec$drop$guard");
        let s_ordinary_helper = interns.intern_str("user$ordinary_drop_helper");

        let insert_struct = |t: &mut TypeTable,
                             id: TypeId,
                             args: Vec<TypeId>,
                             name: StrId,
                             fields: Vec<FieldDescriptor>,
                             meta: StructMeta,
                             drop: DropKind| {
            let mut js = base_js(id);
            js.is_indirect = true;
            js.needs_clone = true;
            t.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: id.0 as u64,
                    },
                    args,
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(fields),
                        meta,
                    },
                },
                layout: LayoutFacts::sized(8, align4).with_drop(drop),
                js,
            });
        };
        let insert_ptr = |t: &mut TypeTable, id: TypeId, pointee: TypeId, is_ref: bool| {
            let mut js = base_js(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            t.insert(TypeDescriptor {
                id,
                name: None,
                kind: if is_ref {
                    TypeKind::Reference {
                        pointee,
                        mutable: true,
                    }
                } else {
                    TypeKind::RawPointer {
                        pointee,
                        mutable: true,
                    }
                },
                layout: LayoutFacts::sized(4, align4),
                js,
            });
        };

        insert_struct(
            &mut interns.types,
            TEST_RAW_VEC,
            vec![GUARD],
            s_raw_vec,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_ptr),
                ty: PTR_U32,
                offset: 0,
            }],
            StructMeta::default(),
            DropKind::Own,
        );
        insert_ptr(&mut interns.types, TEST_REF_RAW_VEC, TEST_RAW_VEC, true);
        insert_ptr(&mut interns.types, TEST_PTR_RAW_VEC, TEST_RAW_VEC, false);
        insert_struct(
            &mut interns.types,
            TEST_VEC_GUARD,
            vec![GUARD],
            s_vec,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_buf),
                    ty: TEST_RAW_VEC,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 4,
                },
            ],
            StructMeta {
                candidate: StructCandidate::Vec(HeapAllocator::Global),
                ..StructMeta::default()
            },
            DropKind::Own,
        );
        insert_ptr(
            &mut interns.types,
            TEST_PTR_VEC_GUARD,
            TEST_VEC_GUARD,
            false,
        );
        insert_ptr(&mut interns.types, TEST_REF_VEC_GUARD, TEST_VEC_GUARD, true);
        insert_struct(
            &mut interns.types,
            TEST_STRING_TY,
            Vec::new(),
            s_string,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_vec_field),
                ty: TEST_RAW_VEC,
                offset: 0,
            }],
            StructMeta {
                candidate: StructCandidate::String,
                ..StructMeta::default()
            },
            DropKind::Structural,
        );
        insert_struct(
            &mut interns.types,
            TEST_WRAPPER_TY,
            Vec::new(),
            s_wrapper,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_field),
                ty: TEST_RAW_VEC,
                offset: 0,
            }],
            StructMeta::default(),
            DropKind::Structural,
        );

        ContainerDropTestFixture {
            interns: Arc::new(interns),
            s_raw_vec_dg,
            s_splicable_dg,
            s_raw_vec_dealloc,
            s_vec_drop_impl,
            s_ordinary_helper,
        }
    }

    impl ContainerDropTestFixture {
        fn mk_raw_vec_drop_body(&self, item_hash: u64, callee_str: StrId) -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                make_item_id(item_hash),
                make_sig(vec![TEST_PTR_RAW_VEC], UNIT),
            );
            let p0 = b.param(TEST_PTR_RAW_VEC, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                TEST_REF_RAW_VEC,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item_id(999),
                        link_name: callee_str,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&self.interns.types)
                .unwrap()
        }

        fn mk_vec_drop_glue(&self, item_hash: u64, buf_glue: StrId) -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                make_item_id(item_hash),
                make_sig(vec![TEST_PTR_VEC_GUARD], UNIT),
            );
            let p0 = b.param(TEST_PTR_VEC_GUARD, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(p0),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                TEST_REF_VEC_GUARD,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item_id(998),
                        link_name: self.s_vec_drop_impl,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecDrop),
                },
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p0),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: TEST_RAW_VEC,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(901),
                        link_name: buf_glue,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&self.interns.types)
                .unwrap()
        }

        fn mk_partial_field_caller(
            &self,
            item_hash: u64,
            arg_ty: TypeId,
            glue_str: StrId,
        ) -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(make_item_id(item_hash), make_sig(vec![arg_ty], UNIT));
            let arg = b.param(arg_ty, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(arg),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: TEST_RAW_VEC,
                    }],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(902),
                        link_name: glue_str,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&self.interns.types)
                .unwrap()
        }
    }

    #[test]
    fn refuses_raw_vec_and_container_field_drop_tier_b_splices() {
        let fx = build_container_drop_test_fixture();
        let shared = &fx.interns;
        let ty_table = &shared.types;

        let raw_vec_dg = fx.mk_raw_vec_drop_body(901, fx.s_raw_vec_dealloc);
        let splicable_dg = fx.mk_raw_vec_drop_body(902, fx.s_ordinary_helper);
        let bounded_std_dg = fx.mk_raw_vec_drop_body(903, fx.s_ordinary_helper);

        let n_raw_vec_dg =
            JsName::new("core$ptr$drop_in_place$alloc$raw_vec$RawVec$guard".to_owned());
        let n_splicable_dg = JsName::new("core$ptr$drop_glue$generic_field".to_owned());
        let n_bounded_std_dg = JsName::new("core$ptr$drop_glue$into_iter_guard".to_owned());
        let n_vec_dg = JsName::new("core$ptr$drop_in_place$alloc$vec$Vec$guard".to_owned());
        let n_vec_dg_splicable =
            JsName::new("core$ptr$drop_in_place$alloc$vec$Vec$guard_splicable".to_owned());
        let n_caller_vec_buf = JsName::new("caller_partial_vec_buf".to_owned());
        let n_caller_str_vec = JsName::new("caller_partial_str_vec".to_owned());
        let n_caller_ordinary = JsName::new("caller_ordinary_field".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_raw_vec_dg.clone(),
            make_link_item_with_semantic(
                n_raw_vec_dg.as_str(),
                "core::ptr::drop_in_place::<alloc::raw_vec::RawVec<Guard>>",
                BodySemantic::drop_glue(TEST_RAW_VEC),
                Arc::clone(shared),
            ),
        );
        table.insert(
            n_splicable_dg.clone(),
            make_link_item_with_semantic(
                n_splicable_dg.as_str(),
                "core::ptr::drop_in_place::<user::Field>",
                BodySemantic::drop_glue(TEST_RAW_VEC),
                Arc::clone(shared),
            ),
        );
        table.insert(
            n_bounded_std_dg.clone(),
            make_link_item_with_semantic(
                n_bounded_std_dg.as_str(),
                "core::ptr::drop_in_place::<alloc::vec::into_iter::DropGuard<Guard>>",
                BodySemantic::DropGlue {
                    ty: TEST_RAW_VEC,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
                Arc::clone(shared),
            ),
        );
        for name in [&n_vec_dg, &n_vec_dg_splicable] {
            table.insert(
                name.clone(),
                make_link_item_with_semantic(
                    name.as_str(),
                    "core::ptr::drop_in_place::<alloc::vec::Vec<Guard>>",
                    BodySemantic::drop_glue(TEST_VEC_GUARD),
                    Arc::clone(shared),
                ),
            );
        }
        for name in [&n_caller_vec_buf, &n_caller_str_vec, &n_caller_ordinary] {
            table.insert(
                name.clone(),
                make_link_item(name.as_str(), Arc::clone(shared)),
            );
        }

        // (c) `classify_drop_callee` must reject `raw_vec_dg` (via both `is_raw_vec_drop_glue`
        //     and `alloc$raw_vec$...deallocate`) and `DropGlueLoop::BoundedStd`, while accepting
        //     the ordinary non-container control callee.
        assert!(
            classify_drop_callee(&n_raw_vec_dg, raw_vec_dg.as_func(), shared, &table, true)
                .is_none()
        );
        assert!(classify_drop_callee(
            &n_raw_vec_dg,
            raw_vec_dg.as_func(),
            shared,
            &BTreeMap::new(),
            true,
        )
        .is_none());
        assert!(
            classify_drop_callee(&n_raw_vec_dg, splicable_dg.as_func(), shared, &table, true)
                .is_none()
        );
        assert!(classify_drop_callee(
            &n_bounded_std_dg,
            bounded_std_dg.as_func(),
            shared,
            &table,
            true,
        )
        .is_none());
        assert!(matches!(
            classify_drop_callee(
                &n_splicable_dg,
                splicable_dg.as_func(),
                shared,
                &table,
                true
            ),
            Some(DropCalleeKind::SmallBody { .. })
        ));

        let mut funcs = BTreeMap::new();
        funcs.insert(n_raw_vec_dg.clone(), Ok(raw_vec_dg));
        funcs.insert(n_splicable_dg.clone(), Ok(splicable_dg));
        funcs.insert(n_bounded_std_dg.clone(), Ok(bounded_std_dg));
        funcs.insert(
            n_vec_dg.clone(),
            Ok(fx.mk_vec_drop_glue(904, fx.s_raw_vec_dg)),
        );
        funcs.insert(
            n_vec_dg_splicable.clone(),
            Ok(fx.mk_vec_drop_glue(905, fx.s_splicable_dg)),
        );
        funcs.insert(
            n_caller_vec_buf.clone(),
            Ok(fx.mk_partial_field_caller(906, TEST_VEC_GUARD, fx.s_splicable_dg)),
        );
        funcs.insert(
            n_caller_str_vec.clone(),
            Ok(fx.mk_partial_field_caller(907, TEST_STRING_TY, fx.s_splicable_dg)),
        );
        funcs.insert(
            n_caller_ordinary.clone(),
            Ok(fx.mk_partial_field_caller(908, TEST_WRAPPER_TY, fx.s_splicable_dg)),
        );
        let live: BTreeSet<JsName> = [
            n_raw_vec_dg,
            n_splicable_dg,
            n_bounded_std_dg,
            n_vec_dg.clone(),
            n_vec_dg_splicable.clone(),
            n_caller_vec_buf.clone(),
            n_caller_str_vec.clone(),
            n_caller_ordinary.clone(),
        ]
        .into_iter()
        .collect();

        let modified = run(&mut table, &mut funcs, &live, true);

        // (a) `DropGlue(Vec<Guard, Global>)` and (b) non-`DropGlue` partial drops on `v.buf` or
        //     `s.vec` must never Tier-B splice, while the ordinary struct field control splices.
        for name in [
            &n_vec_dg,
            &n_vec_dg_splicable,
            &n_caller_vec_buf,
            &n_caller_str_vec,
        ] {
            assert!(
                !modified.contains(name),
                "{name} must not Tier-B splice Drop through standalone container field"
            );
            let f = funcs[name].as_ref().unwrap().as_func();
            assert!(
                f.blocks
                    .iter()
                    .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Drop { .. }))),
                "{name} must keep OpKind::Drop intact"
            );
        }
        assert!(modified.contains(&n_caller_ordinary));
        let f_ord = funcs[&n_caller_ordinary].as_ref().unwrap().as_func();
        f_ord
            .verify(ty_table)
            .expect("spliced control caller must pass SSA verification");
        assert!(!f_ord
            .blocks
            .iter()
            .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Drop { .. }))));
    }
}
